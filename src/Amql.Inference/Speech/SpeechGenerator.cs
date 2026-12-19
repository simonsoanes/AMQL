using Amql.Vindex3;

namespace Amql.Inference.Speech;

/// <summary>A decoder fed rows of its input space: each call appends rows at the next positions and
/// returns the last row's logits (from the decoder's own head) and its final-normed state.</summary>
public interface IRowDecoder : IDisposable
{
    (float[] Logits, float[] Hidden) Feed(IReadOnlyList<float[]> rows);

    /// <summary>Forgets every row fed (a fresh sequence at position 0).</summary>
    void Reset();

    /// <summary>Head <paramref name="k"/> of the plan's code heads over the last row fed, when the decoder holds
    /// them itself (<see cref="GpuRowDecoder.UseCodeHeads"/>); null for the caller to apply them. Valid until the next call.</summary>
    float[]? CodeLogits(int k) => null;
}

/// <summary>The reference's sampling: for the first code, a repetition penalty over the codes said,
/// the end held back for the first frames and every control id above the codebook suppressed but the
/// end; then temperature, top-k, top-p and a draw. Greedy takes the largest instead of drawing.</summary>
public sealed record SpeechSampling(bool Sample = true, float Temperature = 0.9f, int TopK = 50, float TopP = 1f,
    float RepetitionPenalty = 1.05f, bool DepthSample = true, float DepthTemperature = 0.9f, int DepthTopK = 50, float DepthTopP = 1f,
    int MaxFrames = 2048, int Seed = 0)
{
    public static SpeechSampling Greedy => new(Sample: false, DepthSample: false);
}

/// <summary>A row decoder on the CPU runtime.</summary>
public sealed class CpuRowDecoder(ComponentOpPlan plan, OperandStore store) : IRowDecoder
{
    private readonly GenericRuntime _runtime = new(plan, store);
    private int _position;

    public (float[] Logits, float[] Hidden) Feed(IReadOnlyList<float[]> rows)
    {
        int width = rows[0].Length;
        var data = new float[rows.Count * width];
        for (int r = 0; r < rows.Count; r++)
        {
            rows[r].CopyTo(data, r * width);
        }
        var x = new Tensor2D(data, rows.Count, width);
        var positions = Enumerable.Range(_position, rows.Count).ToArray();
        var keys = Enumerable.Range(0, _position + rows.Count).ToArray();
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            x = _runtime.RunLayerInternal(x, l, positions, keys, appendKv: true);
        }
        _position += rows.Count;
        var last = new Tensor2D(x.Row(rows.Count - 1).ToArray(), 1, width);
        // Both normalise in place: each gets its own copy.
        var hidden = _runtime.FinalNorm(last.Clone()).Row(0).ToArray();
        return (_runtime.FinalNormAndHead(last).Row(0).ToArray(), hidden);
    }

    public void Reset()
    {
        _runtime.ResetKvCache();
        _position = 0;
    }

    public void Dispose()
    {
    }
}

/// <summary>A row decoder on a device engine: each feed is a prompt slice whose rows all come as given vectors.</summary>
public sealed class GpuRowDecoder : IRowDecoder
{
    private readonly GpuEngine _engine;
    private readonly GpuSequence _seq;

    public GpuRowDecoder(GpuEngine engine)
    {
        _engine = engine;
        _engine.KeepHidden = true;
        _seq = engine.NewSequence();
    }

    public (float[] Logits, float[] Hidden) Feed(IReadOnlyList<float[]> rows)
    {
        if (rows.Count == 1 && _seq.Position > 0 && _engine.StepsRows)
        {
            // One row after the first: a captured step, replayed (GpuEngine.RowStep.cs).
            var stepped = _engine.StepRow(_seq, rows[0]);
            return (stepped, _engine.HostHidden(0).ToArray());
        }
        int width = rows[0].Length, at = _seq.Position;
        var features = new float[rows.Count * width];
        for (int r = 0; r < rows.Count; r++)
        {
            rows[r].CopyTo(features, r * width);
        }
        _seq.Images = [new ImageSpan(at, rows.Count, features)];
        var ids = Enumerable.Range(at, rows.Count).Select(p => -1 - p).ToArray();
        var logits = _engine.Prefill(_seq, ids);
        return (logits, _engine.HostPrefillHidden().ToArray());
    }

    public void Reset() => _engine.Reset(_seq);

    private bool _heads;

    /// <summary>Puts <paramref name="plan"/>'s code heads on the device, so <see cref="CodeLogits"/> applies them there.</summary>
    public GpuRowDecoder UseCodeHeads(SpeechPlan plan)
    {
        _engine.UseSideHeads(plan.CodeHeads, plan.CodebookSize);
        _heads = true;
        return this;
    }

    public float[]? CodeLogits(int k) => _heads ? _engine.SideHead(k) : null;

    public void Dispose() => _engine.Release(_seq);
}

/// <summary>
/// Says a speech generator's frames: the prompt through the main decoder, then frame by frame the
/// first code from its head, the other codes from the depth decoder (restarted each frame on the
/// main decoder's state and the first code's row), and the frame's row back into the main decoder.
/// </summary>
public sealed class SpeechGenerator(SpeechPlan plan, IRowDecoder main, IRowDecoder depth)
{
    /// <summary>Frames of codes (<see cref="SpeechPlan.CodesPerFrame"/> each), handed to
    /// <paramref name="onFrame"/> as each is said; stops at the end code, the frame limit, or when it returns false.</summary>
    public List<int[]> Generate(List<float[]> promptRows, List<float[]> trailing, SpeechSampling sampling, Func<int[], bool>? onFrame = null,
        CancellationToken cancel = default) =>
        Generate(promptRows, i => i < trailing.Count ? trailing[i] : null, sampling, onFrame, cancel);

    /// <summary>As above, the text rows riding on the frames given as they are needed: <paramref name="trailingAt"/>(i)
    /// is the row for the frame after frame i, or null once the text is done (the text pad then). It may wait
    /// for a text model that is still saying them.</summary>
    public List<int[]> Generate(List<float[]> promptRows, Func<int, float[]?> trailingAt, SpeechSampling sampling, Func<int[], bool>? onFrame = null,
        CancellationToken cancel = default)
    {
        var random = new Random(sampling.Seed);
        var pad = plan.TextRow(plan.Prompt.TextPad);
        var frames = new List<int[]>();
        var said = new HashSet<int>();
        main.Reset();
        var (logits, hidden) = main.Feed(promptRows);
        while (frames.Count < sampling.MaxFrames)
        {
            cancel.ThrowIfCancellationRequested();
            int first = FirstCode(logits, said, frames.Count, sampling, random);
            if (first == plan.Prompt.End)
            {
                break;
            }
            said.Add(first);
            var frame = new int[plan.CodesPerFrame];
            frame[0] = first;
            depth.Reset();
            var (_, state) = depth.Feed([hidden, plan.CodecRow(first).ToArray()]);
            for (int k = 0; k < plan.CodesPerFrame - 1; k++)
            {
                if (k > 0)
                {
                    (_, state) = depth.Feed([plan.CodeRow(k - 1, frame[k]).ToArray()]);
                }
                frame[k + 1] = Draw(depth.CodeLogits(k) ?? plan.CodeLogits(k, state), sampling.DepthSample, sampling.DepthTemperature,
                    sampling.DepthTopK, sampling.DepthTopP, random);
            }
            frames.Add(frame);
            if (onFrame is not null && !onFrame(frame))
            {
                break;
            }
            var text = trailingAt(frames.Count - 1) ?? pad;
            (logits, hidden) = main.Feed([plan.FrameRow(frame, text)]);
        }
        return frames;
    }

    /// <summary>
    /// Runs <paramref name="frames"/> (another implementation's) through both decoders and gives the
    /// top code of every head's raw logits in the order they are read: per frame the main decoder's,
    /// then the depth decoder's for codes 1 onward; last, the main decoder's after the final frame.
    /// </summary>
    public List<int> TeacherForced(List<float[]> promptRows, List<float[]> trailing, IReadOnlyList<int[]> frames,
        Action<float[]>? onLogits = null)
    {
        var pad = plan.TextRow(plan.Prompt.TextPad);
        var tops = new List<int>();
        main.Reset();
        var (logits, hidden) = main.Feed(promptRows);
        for (int f = 0; f < frames.Count; f++)
        {
            var frame = frames[f];
            tops.Add(ArgMax(logits));
            onLogits?.Invoke(logits);
            depth.Reset();
            var (_, state) = depth.Feed([hidden, plan.CodecRow(frame[0]).ToArray()]);
            for (int k = 0; k < plan.CodesPerFrame - 1; k++)
            {
                if (k > 0)
                {
                    (_, state) = depth.Feed([plan.CodeRow(k - 1, frame[k]).ToArray()]);
                }
                var codeLogits = (depth.CodeLogits(k) ?? plan.CodeLogits(k, state)).ToArray();
                tops.Add(ArgMax(codeLogits));
                onLogits?.Invoke(codeLogits);
            }
            var text = f < trailing.Count ? trailing[f] : pad;
            (logits, hidden) = main.Feed([plan.FrameRow(frame, text)]);
        }
        tops.Add(ArgMax(logits));
        onLogits?.Invoke(logits);
        return tops;
    }

    /// <summary>The <paramref name="k"/>-th largest of <paramref name="x"/>, ties counted (as a descending sort's
    /// element k - 1), by selection on a copy.</summary>
    private static float KthLargest(float[] x, int k)
    {
        var a = (float[])x.Clone();
        int lo = 0, hi = a.Length - 1, want = k - 1;
        while (lo < hi)
        {
            float pivot = a[(lo + hi) >>> 1];
            int i = lo, j = hi;
            while (i <= j)
            {
                while (a[i] > pivot)
                {
                    i++;
                }
                while (a[j] < pivot)
                {
                    j--;
                }
                if (i <= j)
                {
                    (a[i], a[j]) = (a[j], a[i]);
                    i++;
                    j--;
                }
            }
            if (want <= j)
            {
                hi = j;
            }
            else if (want >= i)
            {
                lo = i;
            }
            else
            {
                return a[want];
            }
        }
        return a[want];
    }

    private static int ArgMax(float[] x)
    {
        int best = 0;
        for (int i = 1; i < x.Length; i++)
        {
            if (x[i] > x[best])
            {
                best = i;
            }
        }
        return best;
    }

    private int FirstCode(float[] logits, HashSet<int> said, int frames, SpeechSampling s, Random random)
    {
        var x = (float[])logits.Clone();
        if (s.RepetitionPenalty != 1f)
        {
            foreach (int t in said)
            {
                x[t] = x[t] < 0 ? x[t] * s.RepetitionPenalty : x[t] / s.RepetitionPenalty;
            }
        }
        for (int i = plan.CodebookSize; i < x.Length; i++)
        {
            if (i != plan.Prompt.End || frames < plan.Prompt.MinFrames)
            {
                x[i] = float.NegativeInfinity;
            }
        }
        return Draw(x, s.Sample, s.Temperature, s.TopK, s.TopP, random);
    }

    /// <summary>The largest, or a draw after temperature, top-k (ties kept) and top-p.</summary>
    public static int Draw(float[] logits, bool sample, float temperature, int topK, float topP, Random random)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > logits[best])
            {
                best = i;
            }
        }
        if (!sample)
        {
            return best;
        }
        var scaled = new float[logits.Length];
        for (int i = 0; i < scaled.Length; i++)
        {
            scaled[i] = logits[i] / temperature;
        }
        if (topK > 0 && topK < scaled.Length)
        {
            float kth = KthLargest(scaled, topK);
            for (int i = 0; i < scaled.Length; i++)
            {
                if (scaled[i] < kth)
                {
                    scaled[i] = float.NegativeInfinity;
                }
            }
        }
        float max = float.NegativeInfinity;
        foreach (float v in scaled)
        {
            max = Math.Max(max, v);
        }
        var p = new double[scaled.Length];
        double sum = 0;
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = float.IsNegativeInfinity(scaled[i]) ? 0.0 : Math.Exp(scaled[i] - max);
            sum += p[i];
        }
        if (topP < 1f)
        {
            var order = Enumerable.Range(0, p.Length).OrderByDescending(i => p[i]).ToArray();
            double kept = 0;
            var keep = new bool[p.Length];
            foreach (int i in order)
            {
                keep[i] = true;
                kept += p[i] / sum;
                if (kept >= topP)
                {
                    break;
                }
            }
            sum = 0;
            for (int i = 0; i < p.Length; i++)
            {
                p[i] = keep[i] ? p[i] : 0;
                sum += p[i];
            }
        }
        double u = random.NextDouble() * sum;
        for (int i = 0; i < p.Length; i++)
        {
            u -= p[i];
            if (u <= 0 && p[i] > 0)
            {
                return i;
            }
        }
        return best;
    }
}
