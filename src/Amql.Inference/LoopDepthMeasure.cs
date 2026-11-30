using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>A model opened at one count of its loop's passes, read position by position.</summary>
public interface ILoopDepthReader : IDisposable
{
    /// <summary>Feeds <paramref name="ids"/> from a fresh sequence and calls
    /// <paramref name="each"/> with every position (from <paramref name="from"/>), its
    /// logits and, with <paramref name="passes"/>, the loop's output after each pass
    /// there ([pass][hidden], pass 0 first).</summary>
    void Read(int[] ids, int from, bool passes, Action<int, float[], float[][]?> each);
}

/// <summary>
/// The runs <c>distil loop-depth</c> makes: the same token sequences through the
/// model at each count of passes, the trained count first, into a
/// <see cref="LoopDepthReport"/>. The loop's output after each pass is read in the
/// run with the most passes (a pass's output does not depend on the passes after it).
/// </summary>
public static class LoopDepthMeasure
{
    /// <param name="open">Opens the model at a plan (one count of passes).</param>
    /// <param name="sequences">The token sequences and the first position of each
    /// to keep; called once, with the trained count's reader (to write replies with).</param>
    public static LoopDepthReport Run(ComponentOpPlan plan, int[] counts, int top, Func<ComponentOpPlan, ILoopDepthReader> open,
        Func<ILoopDepthReader, IReadOnlyList<(int[] Ids, int From)>> sequences, Action<string>? progress = null)
    {
        var loop = plan.DepthLoop ?? throw new InvalidOperationException("the model has no loop");
        int trained = loop.Passes;
        counts = counts.Append(trained).Distinct().Order().ToArray();
        int most = counts[^1];
        var order = counts.Where(c => c != trained).Prepend(trained).ToArray();
        IReadOnlyList<(int[] Ids, int From)> text = [];
        var refIds = new List<int[]>();
        var refLogProbs = new List<float[]>();
        var share = new List<float>();
        var choices = counts.ToDictionary(c => c, _ => new List<int>());
        var kl = counts.ToDictionary(c => c, _ => new List<double>());
        var change = Enumerable.Range(0, most + 1).Select(_ => new List<double>()).ToArray();
        var cosine = Enumerable.Range(0, most + 1).Select(_ => new List<double>()).ToArray();
        foreach (int count in order)
        {
            using var reader = open(LoopDepth.WithPasses(plan, count));
            if (count == trained)
            {
                text = sequences(reader);
            }
            int row = 0;
            foreach (var (ids, from) in text)
            {
                reader.Read(ids, from, count == most, (_, logits, outputs) =>
                {
                    if (count == trained)
                    {
                        var (topIds, topLp) = LoopDepthReport.Top(logits, top);
                        refIds.Add(topIds);
                        refLogProbs.Add(topLp);
                        share.Add(MathF.Exp(topLp[0]));
                        choices[count].Add(topIds[0]);
                        kl[count].Add(0);
                    }
                    else
                    {
                        choices[count].Add(ArgMax(logits));
                        kl[count].Add(LoopDepthReport.TruncatedKl(refIds[row], refLogProbs[row], logits));
                    }
                    if (outputs is not null)
                    {
                        for (int k = 0; k <= most; k++)
                        {
                            bool measured = k >= 2 && k <= outputs.Length;
                            change[k].Add(measured ? LoopDepth.RelativeChange(outputs[k - 1], outputs[k - 2]) : double.NaN);
                            cosine[k].Add(measured ? LoopDepth.Cosine(outputs[k - 1], outputs[k - 2]) : double.NaN);
                        }
                    }
                    row++;
                });
            }
            progress?.Invoke($"{count} passes: {row} positions read");
        }
        int n = choices[trained].Count;
        return new LoopDepthReport
        {
            Trained = trained,
            Counts = counts,
            Reference = choices[trained].ToArray(),
            ReferenceShare = share.ToArray(),
            Choices = counts.Select(c => choices[c].ToArray()).ToArray(),
            Kl = counts.Select(c => kl[c].ToArray()).ToArray(),
            Change = change.Select(c => c.Count == n ? c.ToArray() : Enumerable.Repeat(double.NaN, n).ToArray()).ToArray(),
            Cosine = cosine.Select(c => c.Count == n ? c.ToArray() : Enumerable.Repeat(double.NaN, n).ToArray()).ToArray(),
            Outside = plan.Layers.Count - (loop.End - loop.Start),
            Core = loop.End - loop.Start,
        };
    }

    private static int ArgMax(float[] x)
    {
        int best = 0;
        for (int i = 1; i < x.Length; i++)
        {
            if (x[i] > x[best]) best = i;
        }
        return best;
    }

    /// <summary>The planned CPU path, a token at a time (the reference; slow on a real model).</summary>
    public sealed class CpuReader(ComponentOpPlan plan, OperandStore store) : ILoopDepthReader
    {
        private readonly GenericRuntime _runtime = new(plan, store) { LoopExit = null };
        private readonly int[] _ends = LoopDepth.PassEnds(plan);

        public GenericRuntime Runtime => _runtime;

        public void Read(int[] ids, int from, bool passes, Action<int, float[], float[][]?> each)
        {
            _runtime.ResetSession();
            var outputs = new float[_ends.Length][];
            _runtime.VisitOutputCapture = passes
                ? (v, h) =>
                {
                    int pass = Array.IndexOf(_ends, v);
                    if (pass >= 0) outputs[pass] = h;
                }
                : null;
            try
            {
                for (int t = 0; t < ids.Length; t++)
                {
                    var logits = _runtime.FinalNormAndHead(_runtime.StepForward(ids[t])).Row(0).ToArray();
                    if (t >= from)
                    {
                        each(t, logits, passes ? outputs.ToArray() : null);
                    }
                }
            }
            finally
            {
                _runtime.VisitOutputCapture = null;
            }
        }

        public void Dispose()
        {
        }
    }

    /// <summary>The device engine's visit path: a sequence fed in pieces of
    /// <paramref name="piece"/> rows (every row's logits, each visit's outputs read
    /// back from the piece's own buffers).</summary>
    public sealed class GpuReader : ILoopDepthReader
    {
        private readonly DecodeSession _session;
        private readonly int[] _ends;
        private readonly int _piece;

        public GpuEngine Engine { get; }

        public GpuReader(ComponentOpPlan plan, OperandStore store, int piece)
        {
            _session = new DecodeSession(plan, store);
            _session.Prefill(new[] { 0 });
            Engine = _session.DeviceEngine() ?? throw new UnsupportedOperatorException(
                $"the loop's depth is read on the GPU engine here ({_session.GpuRefusal}); --cpu reads it on the planned CPU path");
            Engine.LoopExit = null;
            _ends = LoopDepth.PassEnds(plan);
            _piece = Math.Clamp(piece, 1, GpuEngine.DepthChunk);
        }

        public void Read(int[] ids, int from, bool passes, Action<int, float[], float[][]?> each)
        {
            var seq = Engine.NewSequence();
            try
            {
                for (int at = 0; at < ids.Length; at += _piece)
                {
                    int n = Math.Min(_piece, ids.Length - at);
                    var logits = Engine.PrefillAll(seq, ids.AsSpan(at, n));
                    float[][][]? outputs = passes ? _ends.Select(e => Engine.VisitOutput(e, n)).ToArray() : null;
                    for (int j = 0; j < n; j++)
                    {
                        if (at + j >= from)
                        {
                            each(at + j, logits[j], outputs?.Select(o => o[j]).ToArray());
                        }
                    }
                }
            }
            finally
            {
                Engine.Release(seq);
            }
        }

        public void Dispose() => _session.Dispose();
    }
}
