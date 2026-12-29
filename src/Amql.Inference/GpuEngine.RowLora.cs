using System.Runtime.InteropServices;

namespace Amql.Inference;

// ── A LoRA's own path on the device, chosen per sequence (docs/dynamic-prefix-learning-adapters.md, "The seam") ──
//
// A LoRA merged into the weights (GpuEngine.Patch.cs) changes them for every sequence. One loaded here stays
// beside them: its factors A and B are device buffers of their own, and at each layer it updates the rows of
// the sequences that run it get scale · B · (A · act) added to the down-projection's output, act being the
// FFN intermediate the down-projection has just read (still in _ffn). The base product stays one shared GEMM
// over every row; only the low-rank addend is per sequence. The addend lands where the merged weight's
// output would: before the shared expert's gate, before a gated residual's write, or on the residual itself
// where the down-projection's epilogue has already joined it.
//
// The rows of a pass that run the same adapter are one launch: a lone sequence's rows, a run of neighbouring
// rows in a batch step, a segment of a shared prefill or verify. Which rows run which adapter is fixed when a
// pass is captured, so SetLora drops the captured graphs; the factors are read through their device buffers
// at every launch, so UpdateLora (the trainer's step) needs no new capture.

/// <summary>A LoRA held on a <see cref="GpuEngine"/> beside its weights (<see cref="GpuEngine.LoadLora"/>),
/// run by the sequences it is set on (<see cref="GpuEngine.SetLora"/>).</summary>
public sealed class DeviceLora
{
    internal sealed class Site
    {
        public IntPtr A, B;
        public int Rank, Inter;
        public float Scale;
    }

    internal DeviceLora(string name, Site?[] sites)
    {
        Name = name;
        Sites = sites;
    }

    public string Name { get; }

    /// <summary>By layer: the update there, or null.</summary>
    internal Site?[] Sites { get; }

    internal bool Freed;

    /// <summary>The layers it updates.</summary>
    public IReadOnlyList<int> Layers => Enumerable.Range(0, Sites.Length).Where(i => Sites[i] is not null).ToList();

    /// <summary>Device bytes its factors take.</summary>
    public long Bytes { get; internal set; }
}

/// <summary>What <see cref="GpuEngine.PrefillCapturing"/> kept of a prompt's rows <c>[From, From + Rows)</c>:
/// what a LoRA's gradient is formed from, read where the forward pass computed it.</summary>
public sealed class FfnCaptured
{
    /// <summary>By layer: the down-projection's input, rows × intermediate.</summary>
    public Dictionary<int, float[]> Acts { get; } = new();

    /// <summary>By layer with a shared expert: the FFN's input, rows × hidden (its gate reads it).</summary>
    public Dictionary<int, float[]> Inputs { get; } = new();

    /// <summary>By layer of a multi-stream residual: the FFN's write gates, rows × streams.</summary>
    public Dictionary<int, float[]> WriteGates { get; } = new();

    /// <summary>The residual after the last layer, before the final norm or read: rows × (streams · hidden).</summary>
    public float[] Final { get; internal set; } = [];

    /// <summary>By layer asked for (<c>leaving</c>): the residual as that layer leaves it, rows × (streams · hidden).</summary>
    public Dictionary<int, float[]> Leaving { get; } = new();
}

public sealed partial class GpuEngine
{
    private readonly List<DeviceLora> _loras = new();

    // The layer whose FFN is running and the pass's sequences, for the hooks below (-1 outside a main-model
    // layer: the MTP drafter runs Layer with no index and takes no adapter).
    private int _loraLayer = -1;
    private GpuSequence[]? _loraSeqs;

    /// <summary>Why this engine runs no LoRA beside its weights, or null when it does.</summary>
    public string? RowLoraRefusal =>
        _visits is not null ? "a model run by visit (a looped stack) has no per-row FFN seam"
        : _shard is not null ? "a distributed model's FFN runs on its nodes, which have no per-row seam yet"
        : null;

    /// <summary>The LoRAs loaded beside the weights.</summary>
    public IReadOnlyList<DeviceLora> Loras => _loras;

    /// <summary>
    /// Uploads a LoRA's factors beside the weights: nothing runs it until <see cref="SetLora"/> names it for a
    /// sequence. Every target must be the down-projection of a layer's site (<see cref="LoraSites.Of"/>); the
    /// update is scaled by <paramref name="weight"/>.
    /// </summary>
    public DeviceLora LoadLora(string name, IReadOnlyList<LoraTargetWeights> targets, double weight = 1.0)
    {
        if (RowLoraRefusal is { } refusal)
        {
            throw new InvalidOperationException(refusal);
        }
        var layers = RowLoraPath.Layers(_plan, targets, weight);
        var sites = new DeviceLora.Site?[_layers.Length];
        var lora = new DeviceLora(name, sites);
        try
        {
            foreach (var (at, l) in layers)
            {
                if (l.Rank < 1 || l.Rank > MaxLoraRank)
                {
                    throw new InvalidDataException($"LoRA '{name}': layer {at}'s rank {l.Rank} is outside [1, {MaxLoraRank}]");
                }
                sites[at] = new DeviceLora.Site
                {
                    A = UploadFloats(l.A), B = UploadFloats(l.B), Rank = l.Rank, Inter = l.Site.Ffn.IntermediateSize, Scale = (float)l.Scale,
                };
                lora.Bytes += ((long)l.A.Length + l.B.Length) * 4;
            }
        }
        catch
        {
            FreeSites(lora);
            throw;
        }
        _loras.Add(lora);
        return lora;
    }

    /// <summary>The widest LoRA the device seam runs (the kernel holds A · act in shared memory).</summary>
    public const int MaxLoraRank = 64;

    /// <summary>Writes new factors over a loaded LoRA's, in place: the same layers at the same ranks. Sequences
    /// that run it read them from the next pass; nothing is captured again.</summary>
    public void UpdateLora(DeviceLora lora, IReadOnlyList<LoraTargetWeights> targets, double weight = 1.0)
    {
        LiveLora(lora);
        var layers = RowLoraPath.Layers(_plan, targets, weight);
        if (layers.Count != lora.Layers.Count || layers.Any(l => lora.Sites[l.Key] is not { } s || s.Rank != l.Value.Rank))
        {
            throw new ArgumentException($"LoRA '{lora.Name}': an update keeps its layers and ranks", nameof(targets));
        }
        foreach (var (at, l) in layers)
        {
            var site = lora.Sites[at]!;
            Upload(site.A, l.A);
            Upload(site.B, l.B);
            if (site.Scale != (float)l.Scale)
            {
                site.Scale = (float)l.Scale;
                _graphReady = false;   // the scale is an argument a captured launch holds
            }
        }
    }

    /// <summary>Frees a loaded LoRA's factors. No sequence may still run it.</summary>
    public void FreeLora(DeviceLora lora)
    {
        if (lora.Freed || !_loras.Remove(lora))
        {
            return;
        }
        if (_sequences.Any(s => ReferenceEquals(s.Lora, lora)) || ReferenceEquals(_main.Lora, lora))
        {
            _loras.Add(lora);
            throw new InvalidOperationException($"LoRA '{lora.Name}' is still run by a sequence");
        }
        _graphReady = false;   // no captured pass keeps the buffers' addresses
        Check(Native.amqe_sync(_engine), "lora");
        FreeSites(lora);
    }

    private void FreeSites(DeviceLora lora)
    {
        lora.Freed = true;
        foreach (var site in lora.Sites)
        {
            if (site is not null)
            {
                Free(site.A);
                Free(site.B);
            }
        }
    }

    private void LiveLora(DeviceLora lora)
    {
        if (lora.Freed || !_loras.Contains(lora))
        {
            throw new ObjectDisposedException($"LoRA '{lora.Name}'", "the LoRA is not loaded on this engine");
        }
    }

    /// <summary>The LoRA <paramref name="seq"/> runs from its next pass on, or null for the weights alone. What
    /// the sequence already holds (its KV rows, its recurrent state) was computed with the one it ran then: a
    /// caller that changes it mid-sequence means to.</summary>
    public void SetLora(GpuSequence seq, DeviceLora? lora)
    {
        if (ReferenceEquals(seq.Lora, lora))
        {
            return;
        }
        if (lora is not null)
        {
            LiveLora(lora);
            if (seq.Passes > 1)
            {
                throw new UnsupportedOperatorException("a sequence's own LoRA beside a loop's further passes");
            }
        }
        seq.Lora = lora;
        _graphReady = false;   // which rows run which adapter is part of a captured pass
    }

    /// <summary>The LoRA the sequence runs, or null.</summary>
    public static DeviceLora? LoraOf(GpuSequence seq) => seq.Lora;

    // The FFN's down-projection has just written `y` (rows × hidden) from _ffn (rows × inter): the rows of
    // each sequence that runs a LoRA with an update at this layer get its addend, times `mul` (the scale the
    // down-projection's own output has already been through on its way into y).
    private void RowLora(IntPtr y, int inter, int rows, float mul)
    {
        if (_loras.Count == 0 || _loraLayer < 0 || _loraSeqs is not { } seqs)
        {
            return;
        }
        bool segmented = Segmented;
        bool batch = seqs.Length > 1 && !segmented;
        int count = segmented || batch ? seqs.Length : 1;
        for (int s = 0; s < count;)
        {
            var lora = seqs[s].Lora;
            int start = segmented ? SegAt(s) : batch ? s : 0;
            int n = segmented ? SegRows(s, rows) : batch ? 1 : rows;
            int next = s + 1;
            // Neighbours that run the same adapter share the launch.
            while (next < count && ReferenceEquals(seqs[next].Lora, lora) && (segmented ? SegAt(next) : next) == start + n)
            {
                n += segmented ? SegRows(next, rows) : 1;
                next++;
            }
            s = next;
            if (lora?.Sites[_loraLayer] is not { } site || n <= 0)
            {
                continue;
            }
            if (site.Inter != inter)
            {
                throw new InvalidOperationException($"layer {_loraLayer}: the LoRA's update reads {site.Inter} values a row, the FFN gives {inter}");
            }
            Check(RowLoraNative.amqe_lora_add(_engine, y + (nint)((long)start * _hidden * 4), _ffn + (nint)((long)start * inter * 4),
                site.A, site.B, n, _hidden, inter, site.Rank, site.Scale * mul), "lora");
        }
    }

    // ── what a LoRA's gradient reads, kept on the device as the pass computes it ──────────────────────────

    private sealed class CaptureState
    {
        public required HashSet<int> Layers;
        public int From, Rows;        // sequence positions
        public readonly Dictionary<int, (IntPtr Ptr, int Width)> Acts = new(), Inputs = new(), Gates = new(), Leaving = new();
        public IntPtr Final;
    }

    private CaptureState? _capture;

    /// <summary>
    /// <see cref="Prefill(GpuSequence, ReadOnlySpan{int})"/>, keeping for the prompt's rows
    /// <c>[from, from + rows)</c> (counted from the prompt's first token) what a LoRA's gradient at
    /// <paramref name="layers"/> reads: each layer's down-projection input, its FFN input where a shared
    /// expert's gate reads it, its write gates in a multi-stream residual, and the residual after the last layer;
    /// and the residual as each layer of <paramref name="leaving"/> leaves it. They are copied device to device as
    /// the pass runs and read back once at its end.
    /// </summary>
    public FfnCaptured PrefillCapturing(GpuSequence seq, ReadOnlySpan<int> tokens, IReadOnlyCollection<int> layers, int from, int rows,
        IReadOnlyCollection<int>? leaving = null)
    {
        if (RowLoraRefusal is { } refusal)
        {
            throw new InvalidOperationException(refusal);
        }
        if (from < 0 || rows < 1 || from + rows > tokens.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(rows), $"rows [{from}, {from + rows}) are outside the prompt's {tokens.Length}");
        }
        var state = new CaptureState { Layers = layers.ToHashSet(), From = seq.Position + from, Rows = rows };
        var owned = new List<IntPtr>();
        IntPtr Take(long floats)
        {
            var p = Alloc(floats * 4);
            owned.Add(p);
            return p;
        }
        try
        {
            foreach (int at in state.Layers)
            {
                var site = LoraSites.Of(_plan, at, out string? why) ?? throw new ArgumentException($"layer {at} has no LoRA site: {why}", nameof(layers));
                int inter = site.Ffn.IntermediateSize;
                state.Acts[at] = (Take((long)rows * inter), inter);
                if (site.Gate is not null)
                {
                    state.Inputs[at] = (Take((long)rows * _hidden), _hidden);
                }
                if (_streams > 1)
                {
                    state.Gates[at] = (Take((long)rows * _streams), _streams);
                }
            }
            foreach (int at in leaving ?? [])
            {
                if (at < 0 || at >= _layers.Length)
                {
                    throw new ArgumentOutOfRangeException(nameof(leaving), $"no layer {at}");
                }
                state.Leaving[at] = (Take((long)rows * _resWidth), _resWidth);
            }
            state.Final = Take((long)rows * _resWidth);
            _capture = state;
            try
            {
                Prefill(seq, tokens);
            }
            finally
            {
                _capture = null;
            }
            var kept = new FfnCaptured();
            float[] Read((IntPtr Ptr, int Width) b)
            {
                var host = new float[(long)rows * b.Width];
                Download(host, b.Ptr);
                return host;
            }
            foreach (var (at, b) in state.Acts)
            {
                kept.Acts[at] = Read(b);
            }
            foreach (var (at, b) in state.Inputs)
            {
                kept.Inputs[at] = Read(b);
            }
            foreach (var (at, b) in state.Gates)
            {
                kept.WriteGates[at] = Read(b);
            }
            foreach (var (at, b) in state.Leaving)
            {
                kept.Leaving[at] = Read(b);
            }
            kept.Final = Read((state.Final, _resWidth));
            return kept;
        }
        finally
        {
            foreach (var p in owned)
            {
                Free(p);
            }
        }
    }

    // Copies the chunk's rows that fall in the capture's range from `source` (the chunk's rows × width) into
    // the capture's buffer. A lone sequence's pass only: its first row stands at the sequence's position.
    private void CaptureRows((IntPtr Ptr, int Width) into, IntPtr source, int rows)
    {
        if (_capture is not { } c || _loraSeqs is not { Length: 1 } seqs || Segmented)
        {
            return;
        }
        int first = seqs[0].Position;
        int lo = Math.Max(first, c.From), hi = Math.Min(first + rows, c.From + c.Rows);
        if (hi <= lo)
        {
            return;
        }
        long bytes = (long)into.Width * 4;
        Check(Native.amqe_copy_async(_engine, into.Ptr + (nint)((lo - c.From) * bytes), source + (nint)((lo - first) * bytes),
            (nuint)((hi - lo) * bytes), 3), "capture");
    }

    private void CaptureSite(IntPtr input, int rows)
    {
        if (_capture is not { } c || !c.Layers.Contains(_loraLayer))
        {
            return;
        }
        CaptureRows(c.Acts[_loraLayer], _ffn, rows);
        if (input != IntPtr.Zero && c.Inputs.TryGetValue(_loraLayer, out var b))
        {
            CaptureRows(b, input, rows);
        }
    }

    private void CaptureWriteGates(IntPtr gates, int rows)
    {
        if (_capture is { } c && c.Gates.TryGetValue(_loraLayer, out var b))
        {
            CaptureRows(b, gates, rows);
        }
    }

    /// <summary>A shared expert's gate vector at <paramref name="layer"/> as the engine holds it (hidden floats; the
    /// row's scale is sigmoid(gate · FFN input), GenericRuntime.SharedExpertScale), or null when it has none.</summary>
    public float[]? SharedGateVector(int layer)
    {
        if (_layers[layer].Moe?.SharedGateW is not { } gw || gw == IntPtr.Zero)
        {
            return null;
        }
        var host = new float[_hidden];
        Download(host, gw);
        return host;
    }

    // The residual as layer `i` leaves it, where the capture asks for that layer's.
    private void CaptureLeaving(int i, int rows)
    {
        if (_capture is { } c && c.Leaving.TryGetValue(i, out var b))
        {
            CaptureRows(b, _x, rows);
        }
    }

    private void CaptureFinal(GpuSequence[] seqs, int rows)
    {
        if (_capture is { } c)
        {
            _loraSeqs = seqs;
            CaptureRows((c.Final, _resWidth), _x, rows);
        }
    }

    private static class RowLoraNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)]
        public static extern int amqe_lora_add(IntPtr e, IntPtr y, IntPtr act, IntPtr a, IntPtr b, int rows, int hidden, int inter, int rank, float scale);
    }
}
