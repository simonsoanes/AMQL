using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

// ── A LoRA's loss and gradient on the device (docs/dynamic-prefix-learning-adapters.md, "GPU training") ──────
//
// PrefillCapturing reads back what a LoRA's gradient is formed from, and the trainer forms it on the host. Here
// it stays on the device: after the capturing pass over an example (its sequence running the LoRA being trained),
// the completion's rows go through the final norm (or a multi-stream residual's final read) and the head, the
// cross-entropy gives each row's loss and argmax, and with a gradient asked for, the gradient on the logits goes
// back through the head and the final norm or read to the residual, and from there into each site's dA and dB,
// summed on the device over every pass until they are read. Only each row's loss and argmax come back per pass.
//
// The formulas are the host's (LoraTrainer.HeadLossGrad, LoraGrads, MixerReadBackward), which stay the
// independent reference: the last layer's gradient is exact; a lower layer's is the direct residual path; a
// multi-stream residual's write gates and a shared expert's gate are applied exactly. The head runs at f32: its
// rows read as stored (amqe_lt_rows) and multiplied in an f32 GEMM without reduced precision (amqe_lt_gemm), so
// the loss a finite difference reads is not rounded to FP16 or BF16 on the way; the residual it reads is the
// serving pass's own. Kernels: native/amql_cuda/amql_lora_train.cu.

/// <summary>What one capturing pass gave for the completion's rows: each row's cross-entropy and the token
/// the model puts first there (the row's argmax, as a greedy decode picks it).</summary>
public sealed record LoraPassResult(double[] RowLoss, int[] ArgMax)
{
    /// <summary>The summed loss over the rows.</summary>
    public double Loss => RowLoss.Sum();

    /// <summary>The first row whose argmax is not its target, or -1 when every one is.</summary>
    public int FirstWrong(ReadOnlySpan<int> targets)
    {
        for (int r = 0; r < ArgMax.Length; r++)
        {
            if (ArgMax[r] != targets[r])
            {
                return r;
            }
        }
        return -1;
    }
}

/// <summary>A LoRA being trained on a <see cref="GpuEngine"/>: its gradient accumulators and the scratch its
/// passes use (<see cref="GpuEngine.BeginLoraTraining"/>, freed by <see cref="GpuEngine.EndLoraTraining"/>).</summary>
public sealed class LoraTraining
{
    internal sealed class SiteGrad
    {
        public int Layer, Rank, Inter;
        public IntPtr DA, DB;
        public IntPtr GateW;   // a shared expert's gate, or zero
    }

    internal LoraTraining(DeviceLora lora) => Lora = lora;

    public DeviceLora Lora { get; }
    internal readonly List<SiteGrad> Sites = new();

    // Where kept residual rows that live in host memory are uploaded to, or kept into (GpuEngine.LoraLower.cs).
    internal IntPtr LowerStage;
    internal long LowerStageBytes;
    internal readonly List<IntPtr> Owned = new();
    internal IntPtr Normed, Logits, Tile, DNormed, Dx, G, U, GU, Targets, RowLoss, ArgMax;
    internal IntPtr MixDown, MixUp, MixScratch;
    internal IntPtr Head32;   // the whole head at f32 where it fits one tile, else zero
    internal int ChunkRows, TileRows;
    internal bool Ended;

    // The capture buffers, kept from pass to pass and grown when a pass has more rows.
    internal int CaptureRows;
    internal readonly Dictionary<int, IntPtr> Acts = new(), Inputs = new(), Gates = new();
    internal IntPtr Final;

    /// <summary>Device bytes held.</summary>
    public long Bytes { get; internal set; }
}

public sealed partial class GpuEngine
{
    /// <summary>Why this engine cannot form a LoRA's loss and gradient itself, or null when it can.</summary>
    public string? LoraTrainingRefusal =>
        RowLoraRefusal
        ?? (_head is null ? "the engine holds no output head" : null)
        ?? ((_shard?.Full.Output ?? _plan.Output)?.LogitSoftcapping is not null ? "logit softcapping is not supported by the LoRA trainer's backward pass" : null)
        ?? (_finalMixer is null && _finalNormKind != 0 ? "the LoRA trainer's backward pass needs an RMSNorm final norm" : null)
        ?? (_finalMixer is null && _finalNormB != IntPtr.Zero ? "the LoRA trainer's backward pass needs a final norm without a bias" : null);

    // Rows of the completion the head and the backward pass take at a time, and head rows read per tile.
    private const int LoraChunkRows = 64;
    private const long LoraTileBytes = 64L << 20;

    /// <summary>
    /// Starts training <paramref name="lora"/> on this engine: zeroed gradient accumulators for each of its sites,
    /// and the scratch a pass uses (about <see cref="LoraTraining.Bytes"/>; the head is read a tile of up to 64 MiB
    /// at a time, and the logits of up to 64 rows are held at once).
    /// </summary>
    public LoraTraining BeginLoraTraining(DeviceLora lora)
    {
        if (LoraTrainingRefusal is { } refusal)
        {
            throw new InvalidOperationException(refusal);
        }
        LiveLora(lora);
        var t = new LoraTraining(lora);
        IntPtr Take(long bytes)
        {
            var p = Alloc(bytes);
            t.Owned.Add(p);
            t.Bytes += bytes;
            return p;
        }
        try
        {
            int rows = Math.Min(LoraChunkRows, _chunkRows);
            t.ChunkRows = rows;
            long vocab = _vocab;
            t.TileRows = (int)Math.Clamp(LoraTileBytes / ((long)_hidden * 4), 1, vocab);
            int maxRank = 1;
            foreach (int at in lora.Layers)
            {
                var site = lora.Sites[at]!;
                maxRank = Math.Max(maxRank, site.Rank);
                var plan = LoraSites.Of(_plan, at, out string? why) ?? throw new InvalidOperationException($"layer {at} has no LoRA site: {why}");
                var g = new LoraTraining.SiteGrad
                {
                    Layer = at, Rank = site.Rank, Inter = site.Inter,
                    DA = Take((long)site.Rank * site.Inter * 4), DB = Take((long)_hidden * site.Rank * 4),
                    GateW = plan.Gate is null ? IntPtr.Zero
                        : _layers[at].Moe?.SharedGateW is { } gw && gw != IntPtr.Zero ? gw
                        : throw new InvalidOperationException($"layer {at}: the shared expert's gate is not on the device"),
                };
                t.Sites.Add(g);
            }
            t.Normed = Take((long)rows * _hidden * 4);
            t.Logits = Take((long)rows * vocab * 4);
            t.DNormed = Take((long)rows * _hidden * 4);
            t.Dx = Take((long)rows * _resWidth * 4);
            t.G = Take((long)rows * _hidden * 4);
            t.U = Take((long)rows * maxRank * 4);
            t.GU = Take((long)rows * maxRank * 4);
            t.Targets = Take((long)rows * 4);
            t.RowLoss = Take((long)rows * 8);
            t.ArgMax = Take((long)rows * 4);
            if (t.TileRows >= vocab)
            {
                // A head that fits one tile is read once.
                t.Head32 = Take(vocab * _hidden * 4);
                Check(LoraGradNative.amqe_lt_rows(_engine, _head.Ptr, _head.Type, _head.Scales, _head.RowScale, 0, (int)vocab, _hidden, t.Head32), "lora head");
            }
            else
            {
                t.Tile = Take((long)t.TileRows * _hidden * 4);
            }
            if (_finalMixer is { } h)
            {
                int width = h.Streams * _hidden;
                t.MixDown = Take((long)h.Lowrank * width * 4);
                t.MixUp = Take((long)width * h.Lowrank * 4);
                t.MixScratch = Take((long)rows * 2 * width * 4);
                Check(LoraGradNative.amqe_lt_rows(_engine, h.Down.Ptr, h.Down.Type, h.Down.Scales, h.Down.RowScale, 0, h.Lowrank, width, t.MixDown), "lora mixer down");
                Check(LoraGradNative.amqe_lt_rows(_engine, h.Up.Ptr, h.Up.Type, h.Up.Scales, h.Up.RowScale, 0, width, h.Lowrank, t.MixUp), "lora mixer up");
            }
            ClearLoraGrads(t);
            return t;
        }
        catch
        {
            FreeTraining(t);
            throw;
        }
    }

    /// <summary>Zeroes the summed gradients.</summary>
    public void ClearLoraGrads(LoraTraining t)
    {
        LiveTraining(t);
        foreach (var s in t.Sites)
        {
            Upload(s.DA, new float[(long)s.Rank * s.Inter]);
            Upload(s.DB, new float[(long)_hidden * s.Rank]);
        }
    }

    /// <summary>The summed gradients by layer, as <see cref="LoraPass"/> added them since the last
    /// <see cref="ClearLoraGrads"/>: dA rank × inter and dB hidden × rank, row-major, unnormalised.</summary>
    public Dictionary<int, (float[] A, float[] B)> ReadLoraGrads(LoraTraining t)
    {
        LiveTraining(t);
        var grads = new Dictionary<int, (float[] A, float[] B)>();
        foreach (var s in t.Sites)
        {
            var a = new float[(long)s.Rank * s.Inter];
            var b = new float[(long)_hidden * s.Rank];
            Download(a, s.DA);
            Download(b, s.DB);
            grads[s.Layer] = (a, b);
        }
        return grads;
    }

    /// <summary>Frees what <see cref="BeginLoraTraining"/> holds. The LoRA itself stays loaded.</summary>
    public void EndLoraTraining(LoraTraining t)
    {
        if (t.Ended)
        {
            return;
        }
        Check(Native.amqe_sync(_engine), "lora training");
        FreeTraining(t);
    }

    private void FreeTraining(LoraTraining t)
    {
        t.Ended = true;
        foreach (var p in t.Owned)
        {
            Free(p);
        }
        t.Owned.Clear();
        if (t.LowerStage != IntPtr.Zero)
        {
            Free(t.LowerStage);
            t.LowerStage = IntPtr.Zero;
            t.LowerStageBytes = 0;
        }
        FreeCapture(t);
    }

    private void FreeCapture(LoraTraining t)
    {
        foreach (var p in t.Acts.Values.Concat(t.Inputs.Values).Concat(t.Gates.Values).Append(t.Final))
        {
            if (p != IntPtr.Zero)
            {
                Free(p);
            }
        }
        t.Acts.Clear();
        t.Inputs.Clear();
        t.Gates.Clear();
        t.Final = IntPtr.Zero;
        t.CaptureRows = 0;
    }

    private static void LiveTraining(LoraTraining t)
    {
        if (t.Ended)
        {
            throw new ObjectDisposedException("LoRA training", "the training state has been freed");
        }
    }

    /// <summary>
    /// One teacher-forced pass of an example: <see cref="Prefill(GpuSequence, ReadOnlySpan{int})"/> of
    /// <paramref name="tokens"/> on <paramref name="seq"/> (which must run <c>t.Lora</c>, from its current
    /// position), then for the rows <c>[from, from + targets.Length)</c> (counted from the first token) the loss of
    /// each row's target and its argmax. With <paramref name="grad"/>, the gradient of the summed loss times
    /// <paramref name="weight"/> is added into each site's dA and dB. The sequence holds the tokens afterwards.
    /// With <paramref name="lower"/>, the pass keeps the residual entering their layer (<paramref name="lowerStart"/>
    /// false) or starts there from them (true; GpuEngine.LoraLower.cs): the layers below are then not run, and the
    /// sequence's state below that layer is stale for these rows until it is rewound or reset.
    /// </summary>
    public LoraPassResult LoraPass(GpuSequence seq, LoraTraining t, ReadOnlySpan<int> tokens, int from, ReadOnlySpan<int> targets,
        double weight, bool grad, LoraLowerRows? lower = null, bool lowerStart = false)
    {
        LiveTraining(t);
        LiveLora(t.Lora);
        if (!ReferenceEquals(seq.Lora, t.Lora))
        {
            throw new InvalidOperationException($"the sequence does not run LoRA '{t.Lora.Name}'");
        }
        int rows = targets.Length;
        if (from < 0 || rows < 1 || from + rows > tokens.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(targets), $"rows [{from}, {from + rows}) are outside the prompt's {tokens.Length}");
        }
        foreach (int v in targets)
        {
            if ((uint)v >= (uint)_vocab)
            {
                throw new ArgumentOutOfRangeException(nameof(targets), $"target {v} is outside the vocabulary of {_vocab}");
            }
        }

        // The forward pass, keeping the completion's rows on the device.
        EnsureCapture(t, rows);
        var state = new CaptureState { Layers = t.Sites.Select(s => s.Layer).ToHashSet(), From = seq.Position + from, Rows = rows, Final = t.Final };
        foreach (var s in t.Sites)
        {
            state.Acts[s.Layer] = (t.Acts[s.Layer], s.Inter);
            if (t.Inputs.TryGetValue(s.Layer, out var input))
            {
                state.Inputs[s.Layer] = (input, _hidden);
            }
            if (t.Gates.TryGetValue(s.Layer, out var gates))
            {
                state.Gates[s.Layer] = (gates, _streams);
            }
        }
        // With kept rows: the pass keeps the residual entering their layer, or starts there (GpuEngine.LoraLower.cs).
        if (lower is not null)
            BeginLower(t, lower, tokens.Length, lowerStart);
        _capture = state;
        try
        {
            Prefill(seq, tokens);
            if (lower is not null && !lowerStart)
                Kept(t, lower);
        }
        finally
        {
            _capture = null;
            EndLower();
        }

        var output = _shard?.Full.Output ?? _plan.Output!;
        float mult = (float)(output.Multiplier ?? 1.0);
        var rowLoss = new double[rows];
        var argmax = new int[rows];
        var targetArray = targets.ToArray();
        for (int c0 = 0; c0 < rows; c0 += t.ChunkRows)
        {
            int n = Math.Min(t.ChunkRows, rows - c0);
            IntPtr x = t.Final + (nint)((long)c0 * _resWidth * 4);

            // Final norm or read, then the logits at f32.
            if (_finalMixer is { } mixer)
            {
                HyperRead(mixer, x, n, t.Normed, _hyInj);
            }
            else
            {
                ApplyNorm((_finalNormW, _finalNormB, _finalNormOff, _finalNormEps, _finalNormKind), x, t.Normed, n);
            }
            ForHeadTiles(t, (v0, count, tile) =>
                Gemm(false, true, n, count, _hidden, 1f, t.Normed, _hidden, tile, _hidden, 0f, t.Logits + (nint)((long)v0 * 4), _vocab, "lora logits"));

            Upload(t.Targets, targetArray[c0..(c0 + n)]);
            Check(LoraGradNative.amqe_lt_xent(_engine, t.Logits, n, _vocab, _vocab, t.Targets, mult, (float)weight, 1e-9, grad ? 1 : 0,
                t.RowLoss, t.ArgMax), "lora loss");
            var lossChunk = new double[n];
            var argChunk = new int[n];
            Download(lossChunk, t.RowLoss);
            Download(argChunk, t.ArgMax);
            Array.Copy(lossChunk, 0, rowLoss, c0, n);
            Array.Copy(argChunk, 0, argmax, c0, n);
            if (!grad)
            {
                continue;
            }

            // Back through the head (dNormed = dLogits · W) and the final norm or read to the residual.
            ForHeadTiles(t, (v0, count, tile) =>
                Gemm(false, false, n, _hidden, count, 1f, t.Logits + (nint)((long)v0 * 4), _vocab, tile, _hidden,
                    v0 == 0 ? 0f : 1f, t.DNormed, _hidden, "lora head backward"));
            if (_finalMixer is { } h)
            {
                Check(LoraGradNative.amqe_lt_mixer_bwd(_engine, x, n, h.Streams, _hidden, h.Lowrank, h.NormW, h.NormOff, h.NormEps,
                    t.MixDown, t.MixUp, t.DNormed, t.Dx, t.MixScratch), "lora read backward");
            }
            else
            {
                Check(LoraGradNative.amqe_lt_rms_bwd(_engine, x, t.DNormed, t.Dx, n, _hidden, _hidden, _finalNormW, _finalNormOff, _finalNormEps),
                    "lora norm backward");
            }

            // Each site: its output's gradient from the residual's, then dB += s·Gᵀ·(act·Aᵀ), dA += s·(G·B)ᵀ·act.
            foreach (var s in t.Sites)
            {
                var site = t.Lora.Sites[s.Layer]!;
                IntPtr act = t.Acts[s.Layer] + (nint)((long)c0 * s.Inter * 4);
                IntPtr g = t.Dx;
                if (_streams > 1)
                {
                    // Σ_s gate_s · dx_s: a 1 × S by S × hidden product a row.
                    IntPtr gates = t.Gates[s.Layer] + (nint)((long)c0 * _streams * 4);
                    Gemm(false, false, 1, _hidden, _streams, 1f, gates, _streams, t.Dx, _hidden, 0f, t.G, _hidden, "lora write gates",
                        strideA: _streams, strideB: _resWidth, strideC: _hidden, batch: n);
                    g = t.G;
                }
                if (s.GateW != IntPtr.Zero)
                {
                    if (g != t.G)
                    {
                        Check(Native.amqe_copy_async(_engine, t.G, g, (nuint)((long)n * _hidden * 4), 3), "lora shared gate");
                        g = t.G;
                    }
                    IntPtr input = t.Inputs[s.Layer] + (nint)((long)c0 * _hidden * 4);
                    Check(Native.amqe_gate_rows(_engine, t.G, s.GateW, input, n, _hidden), "lora shared gate");
                }
                int rank = s.Rank, inter = s.Inter;
                Gemm(false, true, n, rank, inter, 1f, act, inter, site.A, inter, 0f, t.U, rank, "lora u");
                Gemm(false, false, n, rank, _hidden, 1f, g, _hidden, site.B, rank, 0f, t.GU, rank, "lora gu");
                Gemm(true, false, _hidden, rank, n, site.Scale, g, _hidden, t.U, rank, 1f, s.DB, rank, "lora dB");
                Gemm(true, false, rank, inter, n, site.Scale, t.GU, rank, act, inter, 1f, s.DA, inter, "lora dA");
            }
        }
        return new LoraPassResult(rowLoss, argmax);
    }

    // The head's rows at f32, a tile at a time: the whole head when it fits one, else read again each call.
    private void ForHeadTiles(LoraTraining t, Action<int, int, IntPtr> body)
    {
        if (t.Head32 != IntPtr.Zero)
        {
            body(0, _vocab, t.Head32);
            return;
        }
        for (int v0 = 0; v0 < _vocab; v0 += t.TileRows)
        {
            int count = Math.Min(t.TileRows, _vocab - v0);
            Check(LoraGradNative.amqe_lt_rows(_engine, _head.Ptr, _head.Type, _head.Scales, _head.RowScale, v0, count, _hidden, t.Tile), "lora head rows");
            body(v0, count, t.Tile);
        }
    }

    private void Gemm(bool transA, bool transB, int m, int n, int k, float alpha, IntPtr a, int lda, IntPtr b, int ldb, float beta,
        IntPtr c, int ldc, string what, long strideA = 0, long strideB = 0, long strideC = 0, int batch = 1) =>
        Check(LoraGradNative.amqe_lt_gemm(_engine, transA ? 1 : 0, transB ? 1 : 0, m, n, k, alpha, a, lda, strideA, b, ldb, strideB,
            beta, c, ldc, strideC, batch), what);

    // The capture buffers for a pass of `rows` completion rows.
    private void EnsureCapture(LoraTraining t, int rows)
    {
        if (t.CaptureRows >= rows)
        {
            return;
        }
        FreeCapture(t);
        foreach (var s in t.Sites)
        {
            t.Acts[s.Layer] = Alloc((long)rows * s.Inter * 4);
            if (s.GateW != IntPtr.Zero)
            {
                t.Inputs[s.Layer] = Alloc((long)rows * _hidden * 4);
            }
            if (_streams > 1)
            {
                t.Gates[s.Layer] = Alloc((long)rows * _streams * 4);
            }
        }
        t.Final = Alloc((long)rows * _resWidth * 4);
        t.CaptureRows = rows;
    }

    private static class LoraGradNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)]
        public static extern int amqe_lt_gemm(IntPtr e, int transA, int transB, int m, int n, int k, float alpha,
            IntPtr a, int lda, long strideA, IntPtr b, int ldb, long strideB, float beta, IntPtr c, int ldc, long strideC, int batch);

        [DllImport(Lib)]
        public static extern int amqe_lt_rows(IntPtr e, IntPtr w, int wType, IntPtr scales, IntPtr rowScale, long first, int rows, int cols, IntPtr output);

        [DllImport(Lib)]
        public static extern int amqe_lt_xent(IntPtr e, IntPtr z, int rows, int vocab, long ld, IntPtr targets, float mult, float weight,
            double drop, int grad, IntPtr loss, IntPtr argmax);

        [DllImport(Lib)]
        public static extern int amqe_lt_rms_bwd(IntPtr e, IntPtr x, IntPtr dy, IntPtr dx, int rows, int width, int group,
            IntPtr w, float off, float eps);

        [DllImport(Lib)]
        public static extern int amqe_lt_mixer_bwd(IntPtr e, IntPtr x, int rows, int streams, int hidden, int low,
            IntPtr nw, float off, float eps, IntPtr down, IntPtr up, IntPtr dRead, IntPtr dx, IntPtr scratch);
    }
}
