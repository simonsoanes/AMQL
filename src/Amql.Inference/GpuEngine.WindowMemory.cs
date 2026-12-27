using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// A stack of doubly-stochastic stream sites round window-and-memory attention
/// and clamped routed experts on the device: <see cref="WindowMemoryForward"/>'s
/// walk (the one the managed runtime runs) over <see cref="DeviceRowOps"/>, whose
/// operations are the engine's own kernels and those of
/// native/amql_cuda/amql_window_memory.cu.
/// <para>
/// It is a form of the visit path (GpuEngine.Visits.cs), so what that path refuses
/// (forks, drafts and verifies, saved marks, profiles) is refused here by the same
/// words. What a sequence carries is its <see cref="WindowMemorySequence"/>, f32
/// rows that grow as it reads; everything else a pass uses is scratch that is
/// written before it is read. A batch step walks its sequences' tokens as rows of
/// one pass, so each weight is read once for all of them. Two marks a sequence.
/// </para>
/// <para>
/// Steps are not captured as graphs: which rows a memory layer writes changes from
/// token to token. N-gram rows are hashed and read by the host and uploaded, in
/// steps and prompts alike, so a table takes no device memory.
/// </para>
/// </summary>
public sealed partial class GpuEngine
{
    /// <summary>The device side of a stream-mixed plan: every operand uploaded, and the walk's operations.</summary>
    private sealed class WalkDevice
    {
        public required StreamMixStack Stack { get; init; }
        public required DeviceRowOps Ops { get; init; }
        public required WindowMemoryForward Walk { get; init; }
        public DepthMat Embed;
        public DeviceMatrix Head = null!;
        public (IntPtr W, IntPtr B, float Off, float Eps, int Kind) FinalNorm;
        public float? Softcap;
        public int History;   // tokens before a pass that its n-grams reach back to
    }

    /// <summary>Rows of a prompt chunk on this path (<see cref="MoeChunkRows"/>). The logits do not depend on it.</summary>
    internal int WalkChunkRows { get; set; } = MoeChunkRows;

    /// <summary>For tests: called with (layer, pass row, memory entries) and (layer, pass row, experts); each call waits for the device.</summary>
    internal void TraceWalk(Action<int, int, int[]>? selection, Action<int, int, int[]>? routing)
    {
        var walk = _visits?.Walk ?? throw new NotSupportedException("only a stack of mixed streams is walked");
        walk.Walk.SelectionTrace = selection;
        walk.Walk.RoutingTrace = routing;
    }

    /// <summary>The operations alone, over a pass of these tokens, for tests that hold each against the managed one.</summary>
    internal RowOps WalkOps(int[] tokens, IReadOnlyList<WindowMemoryForward.Segment> segments)
    {
        var ops = _visits?.Walk?.Ops ?? throw new NotSupportedException("only a stack of mixed streams is walked");
        (ops.Tokens, ops.Segments) = (tokens, segments);
        return ops;
    }

    /// <summary>Why this path cannot run the plan, or null when it can: what its kernels do not take, by name.</summary>
    private static string? WindowMemoryUnsupported(ComponentOpPlan plan)
    {
        var stack = plan.StreamMix!;
        var g = stack.Attention;
        if (plan.Embedding is not { Scale: null, Norm: null } || plan.Output is not { Multiplier: null } output || output.HiddenSize != plan.HiddenSize)
        {
            return "an embedding scale or norm, or an output multiplier, beside mixed residual streams";
        }
        if (plan.FinalNorm is not { Kind: NormType.RmsNorm, Bias: null } || plan.ResidualScale != 1.0 || plan.Layers.Any(l => l.StreamMix is null))
        {
            return "a final norm other than RMS, a residual scale or layers of another kind beside mixed residual streams";
        }
        if (stack.Streams > 8)
        {
            return $"{stack.Streams} doubly-stochastic streams (the kernel takes 8)";
        }
        if ((g.Window + g.SelectTopK) * 4L > 40 * 1024 || g.SelectHeads * (long)g.SelectHeadDim * 4 > 40 * 1024)
        {
            return "a window and memory list, or selection queries, past the attention kernels' shared memory";
        }
        foreach (var layer in plan.Layers.Select(l => l.StreamMix!))
        {
            var ffn = layer.Ffn;
            if (ffn.Experts > 2048 || ffn.TopK > 128)
            {
                return $"layer {layer.Layer}: {ffn.Experts} experts, {ffn.TopK} a token (the routing kernel takes 2048 and 128)";
            }
            if (ffn.Intermediate % 32 != 0 || stack.HiddenSize % 32 != 0)
            {
                return $"layer {layer.Layer}: experts whose widths are not whole blocks of 32";
            }
            if (layer.Attention.Select is { MakesCandidates: true, UsesCandidates: true })
            {
                return $"layer {layer.Layer}: a selection that both makes and reads candidate blocks";
            }
            if (layer.Ngram is { Surface.ConvKernel: > 0 })
            {
                return $"layer {layer.Layer}: an n-gram convolution on mixed residual streams";
            }
        }
        return null;
    }

    private void BuildWindowMemory(ComponentOpPlan plan, WeightLoader weights, StreamMixStack stack)
    {
        var ops = new DeviceRowOps(this, weights);
        var embed = plan.Embedding!;
        var output = plan.Output!;
        var walk = new WalkDevice
        {
            Stack = stack,
            Ops = ops,
            Walk = new WindowMemoryForward(stack, ops),
            Embed = DepthMatrix(weights, embed.Table, embed.VocabSize, embed.HiddenSize),
            Head = Matrix(weights, output.Projection, output.StoredRows, output.HiddenSize, project: true),
            FinalNorm = Norm(weights, plan.FinalNorm!),
            Softcap = output.LogitSoftcapping,
            History = plan.Layers.Max(l => (l.StreamMix!.Ngram?.Surface.NgramSize ?? 1) - 1),
        };
        foreach (var layer in stack.Layers)
        {
            ops.Upload(layer);
        }
        var empty = new DepthScratch();
        _visits = new VisitDevice
        {
            Layers = [], Schedule = plan.Schedule, SlotLayer = [], Vocab = output.VocabSize, Walk = walk, Base = empty, W = empty,
            Logits = Alloc((long)MaxBatch * output.VocabSize * 4),
        };
        PlaceExpertStacks();
    }

    private DepthSequence NewWalkSequence(WalkDevice walk)
    {
        if (KvFormatCode(ResolveKvFormat(null, _askedKvFormat, _plan.KvFormat)) != KvF32)
        {
            KvFormatRefusal = "window and memory rows are kept as f32 (the container's grid is applied to their values)";
        }
        // The rows grow as the sequence reads: there is no capacity to run out of but the device's.
        return new DepthSequence { Slots = [], Format = KvF32, Capacity = int.MaxValue, Walk = new WindowMemorySequence(walk.Stack.Layers.Count) };
    }

    private void ReleaseWalk(DepthSequence s)
    {
        if (s.Walk is { } rows && _visits?.Walk is { } walk)
        {
            s.Mark?.Walk?.Free(walk.Ops);
            s.Earlier?.Walk?.Free(walk.Ops);
            s.Mark = s.Earlier = null;
            rows.Free(walk.Ops);
        }
    }

    private static void ResetWalk(DepthSequence s)
    {
        s.Walk?.Reset();
        s.WalkBroken = false;
    }

    /// <summary>The sequence's own bytes: its rows and its marks'.</summary>
    private static void CountWalk(DepthSequence s) => s.Bytes = s.Walk!.Bytes + (s.Mark?.Walk?.Bytes ?? 0) + (s.Earlier?.Walk?.Bytes ?? 0);

    /// <summary>The bytes of a sequence of this many positions: a window a layer, and each memory's entries and keys.
    /// (Buffers double as they grow, so a sequence that grew by steps holds up to twice its entries.)</summary>
    private static long WalkSequenceBytes(WalkDevice walk, int positions)
    {
        var g = walk.Stack.Attention;
        return 4L * (walk.Stack.Layers.Count * 4L * g.Window * g.HeadDim +
                     walk.Stack.Layers.Where(l => l.Attention.Make is not null)
                         .Sum(l => (long)positions / l.Attention.Make!.Ratio * (g.HeadDim + g.SelectHeadDim)));
    }

    private void MarkWalk(DepthSequence s, DepthMark mark)
    {
        var ops = _visits!.Walk!.Ops;
        if (s.WalkBroken)
        {
            throw BrokenWalk();
        }
        mark.Walk?.Free(ops);
        mark.Walk = null;
        mark.Walk = s.Walk!.Take(ops);
        ops.Sync("mark");
        CountWalk(s);
    }

    private void RewindWalk(DepthSequence s, DepthMark mark)
    {
        s.Walk!.Restore(mark.Walk ?? throw new InvalidOperationException("the sequence has no mark"), _visits!.Walk!.Ops);
        s.WalkBroken = false;
    }

    private static InvalidOperationException BrokenWalk() =>
        new("a pass over this sequence failed part of the way: reset it, or rewind it to a mark");

    // ── passes ────────────────────────────────────────────────────────────────

    /// <summary>One token for each of the sequences, as rows of one pass; sequence i's logits are <see cref="HostLogits"/>(i).</summary>
    private void WalkStep(IReadOnlyList<GpuSequence> seqs, ReadOnlySpan<int> tokens, bool logits = true)
    {
        WalkPass(seqs.Select((s, i) => (s, i, 1)).ToArray(), tokens, logits ? seqs.Count : 0, null);
    }

    private float[][] WalkPrefill(GpuSequence seq, ReadOnlySpan<int> tokens, bool every, bool produceLogits)
    {
        var result = new float[every ? tokens.Length : 1][];
        int rows = Math.Max(1, WalkChunkRows);
        LastPromptChunk = rows;
        for (int done = 0; done < tokens.Length;)
        {
            int count = Math.Min(rows, tokens.Length - done), from = every ? done : 0;
            bool last = produceLogits && done + count == tokens.Length;
            WalkPass([(seq, 0, count)], tokens.Slice(done, count), every ? count : last ? 1 : 0, (first, n) =>
            {
                for (int i = 0; i < n; i++)
                {
                    result[from + first + i] = HostLogits(i).ToArray();
                }
            });
            done += count;
        }
        return result;
    }

    /// <summary>
    /// The tokens as rows of one pass: each sequence's rows follow its position. The last
    /// <paramref name="scored"/> rows' logits go to the host's rows from 0, <see cref="MaxBatch"/> at a time,
    /// with <paramref name="scoredRows"/> called on each lot (its first scored row and its count).
    /// </summary>
    private void WalkPass((GpuSequence Seq, int Row, int Count)[] parts, ReadOnlySpan<int> tokens, int scored, Action<int, int>? scoredRows)
    {
        var vd = _visits!;
        var walk = vd.Walk!;
        var ops = walk.Ops;
        int rows = tokens.Length, streams = walk.Stack.Streams;
        if (ResidualTap is not null || AttentionTap is not null || MixerInputTap is not null || _gramLayer >= 0 || _steering is not null)
        {
            throw new UnsupportedOperatorException("taps, calibration and steering are not wired into a stack of mixed residual streams on the device");
        }
        foreach (var part in parts)
        {
            if (part.Seq.Depth!.WalkBroken)
            {
                throw BrokenWalk();
            }
        }
        foreach (int token in tokens)
        {
            if ((uint)token >= (uint)_plan.Embedding!.VocabSize)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), $"token {token} is outside the vocabulary of {_plan.Embedding.VocabSize}");
            }
        }
        try
        {
            ops.Tokens = tokens.ToArray();
            var ids = ops.Scratch(rows, 1);
            ops.UploadInts(ids, tokens);
            var embedded = ops.Scratch(rows, _hidden);
            var table = walk.Embed;
            Check(DepthNative.amqe_embed_rows(_engine, ref table, ids.Device, IntPtr.Zero, 0, 0f, embedded.Device, rows), "embed");
            var x = ops.Scratch(rows, walk.Stack.Width);
            Check(StreamNative.amqe_repeat_streams(_engine, embedded.Device, x.Device, rows, streams, _hidden), "streams");
            ops.Release(embedded);
            ops.Release(ids);
            ops.Segments = parts.Select(p => new WindowMemoryForward.Segment(p.Seq.Depth!.Walk!, p.Row, p.Count)).ToArray();
            walk.Walk.Begin(ops.Segments);
            for (int l = 0; l < walk.Stack.Layers.Count; l++)
            {
                var y = walk.Walk.Layer(l, x);
                ops.Release(x);
                x = y;
            }
            RowBuf? state = null;
            if (scored > 0)
            {
                state = walk.Walk.Final(x.At(rows - scored), scored);
                var n = walk.FinalNorm;
                Check(Native.amqe_norm(_engine, state.Device, _hidden, state.Device, _hidden, scored, _hidden, n.W, n.Off, n.B, n.Eps, n.Kind), "final norm");
            }
            walk.Walk.Advance();
            // The head a few rows at a time, on the kernel a step takes: never a widened copy of it.
            for (int first = 0; first < scored; first += MaxBatch)
            {
                int count = Math.Min(MaxBatch, scored - first);
                Linear(walk.Head, state!.At(first).Device, _hidden, count, vd.Logits, vd.Vocab, IntPtr.Zero, n: vd.Vocab, what: "head");
                if (walk.Softcap is { } cap)
                {
                    Check(DepthNative.amqe_softcap(_engine, vd.Logits, (long)count * vd.Vocab, cap), "softcap");
                }
                Check(Native.amqe_copy_async(_engine, _hostLogits, vd.Logits, (nuint)((long)count * vd.Vocab * 4), 2), "logits");
                ops.Sync("logits");
                _lastRows = count;
                scoredRows?.Invoke(first, count);
            }
            ops.Sync("pass");
            foreach (var (seq, row, count) in parts)
            {
                var s = seq.Depth!;
                seq.Position += count;
                // The tokens the next pass's n-grams reach back to; −1 stands before the start.
                var before = s.Walk!.TokenHistory.Length == walk.History ? s.Walk.TokenHistory : Enumerable.Repeat(-1, walk.History).ToArray();
                s.Walk.TokenHistory = before.Concat(tokens.Slice(row, count).ToArray()).TakeLast(walk.History).ToArray();
                CountWalk(s);
            }
        }
        catch
        {
            foreach (var part in parts)
            {
                part.Seq.Depth!.WalkBroken = true;
            }
            Native.amqe_sync(_engine);
            throw;
        }
        finally
        {
            walk.Walk.End();
        }
    }

    // ── the operations ────────────────────────────────────────────────────────

    /// <summary>
    /// <see cref="RowOps"/> over device buffers. Launches run in the stream's order, so a buffer
    /// released to the pool may be written by a later launch while an earlier one still reads it.
    /// </summary>
    private sealed class DeviceRowOps(GpuEngine engine, WeightLoader weights) : RowOps
    {
        private const long StagingBytes = 8L << 20;
        private const long SelectBytes = 64L << 20;   // scores held at once by a selection
        private const int GroupFrom = 16;             // rows from which experts are read for several rows together
        private const int GroupInts = 10;

        private readonly Dictionary<OperandRef, DeviceMatrix> _matrices = new();
        private readonly Dictionary<OperandRef, IntPtr> _vectors = new();
        private readonly Dictionary<float[], IntPtr> _frequencies = new(ReferenceEqualityComparer.Instance);
        private readonly Dictionary<ClampedExpertsOp, (ExpertBank Up, ExpertBank Down)> _experts = new();
        private readonly Dictionary<NgramEmbeddingOp, (NgramHashing.Layout Layout, int[]? Classes)> _ngrams = new();

        private readonly List<(IntPtr Ptr, long Bytes, long Pass)> _free = new();
        private readonly Dictionary<IntPtr, long> _live = new();
        private long _liveBytes, _peakBytes, _pass;
        private IntPtr _staging;
        private long _stagingAt;

        private IntPtr Engine => engine._engine;

        /// <summary>The pass's tokens, row by row: what its n-gram layers hash.</summary>
        public int[] Tokens { get; set; } = [];

        /// <summary>Whose rows they are.</summary>
        public IReadOnlyList<WindowMemoryForward.Segment> Segments { get; set; } = [];

        // ── operands ──

        public void Upload(StreamMixLayerOp layer)
        {
            foreach (var site in new[] { layer.MixerSite, layer.FfnSite })
            {
                Bind(site.Projection);
                Bind(site.Base, (2 + layer.Streams) * layer.Streams);
                Bind(site.Scale, 3);
                Bind(site.Norm, layer.Stack.HiddenSize);
            }
            var a = layer.Attention;
            var g = layer.Stack.Attention;
            foreach (var p in new[] { a.QueryDown, a.QueryUp, a.Latent, a.OutputGroups, a.Output, a.Make?.Values, a.Make?.Gates, a.Make?.Key,
                         a.Select?.Query, a.Select?.HeadWeights })
            {
                Bind(p);
            }
            Bind(a.QueryNorm, g.QueryRank);
            Bind(a.LatentNorm, g.HeadDim);
            Bind(a.Sink, g.Heads);
            if (a.Make is { } make)
            {
                Bind(make.Norm, g.HeadDim);
                Bind(make.KeyNorm, g.SelectHeadDim);
            }
            _frequencies[a.Frequencies] = engine.UploadFloats(a.Frequencies);
            var f = layer.Ffn;
            foreach (var p in new[] { f.Router, f.SharedGate, f.SharedUp, f.SharedDown })
            {
                Bind(p);
            }
            if (f.SelectionBias is { } bias)
            {
                Bind(bias, f.Experts);
            }
            _experts[f] = (engine.LatentExpertStack(weights, f.GateUp, true, f.Experts, 2 * f.Intermediate, layer.Stack.HiddenSize),
                engine.LatentExpertStack(weights, f.Down, false, f.Experts, layer.Stack.HiddenSize, f.Intermediate));
            if (layer.Ngram is { } n)
            {
                _matrices[n.KeyProj] = engine.Matrix(weights, n.KeyProj, n.Width, n.Surface.EmbedDim, project: true);
                _matrices[n.ValueProj] = engine.Matrix(weights, n.ValueProj, n.HiddenSize, n.Surface.EmbedDim, project: true);
                Bind(n.NormKey, n.Width);
                Bind(n.NormQuery, n.Width);
                _ngrams[n] = (NgramHashing.For(n.Surface, n.PleIndex), n.TokenClass is { } table
                    ? Array.ConvertAll(weights.Vector(table, engine._plan.Embedding!.VocabSize), v => (int)v) : null);
            }
        }

        private void Bind(ProductOp? op)
        {
            if (op is not null)
            {
                _matrices[op.Weight] = engine.Matrix(weights, op.Weight, op.Rows, op.Cols, project: true);
            }
        }

        private void Bind(OperandRef vector, int width) => _vectors[vector] = engine.Vector(weights, vector, width);

        // ── buffers ──

        private IntPtr Take(long bytes)
        {
            bytes = (Math.Max(bytes, 4) + 4095) / 4096 * 4096;
            // The smallest free buffer that holds it, unless that is far too large to be tied up by it.
            int best = -1;
            for (int i = 0; i < _free.Count; i++)
            {
                if (_free[i].Bytes >= bytes && _free[i].Bytes <= Math.Max(4 * bytes, 1 << 16) && (best < 0 || _free[i].Bytes < _free[best].Bytes))
                {
                    best = i;
                }
            }
            IntPtr ptr;
            if (best >= 0)
            {
                (ptr, bytes, _) = _free[best];
                _free.RemoveAt(best);
            }
            else
            {
                ptr = AllocOrTrim(bytes);
            }
            _live[ptr] = bytes;
            _liveBytes += bytes;
            _peakBytes = Math.Max(_peakBytes, _liveBytes);
            return ptr;
        }

        private IntPtr AllocOrTrim(long bytes)
        {
            try
            {
                return engine.Alloc(bytes);
            }
            catch (CudaException) when (_free.Count > 0)
            {
                Trim(_ => true);
                return engine.Alloc(bytes);
            }
        }

        private void Trim(Func<long, bool> unused)
        {
            Sync("scratch");
            foreach (var (ptr, _, _) in _free.Where(f => unused(f.Pass)))
            {
                engine.Free(ptr);
            }
            _free.RemoveAll(f => unused(f.Pass));
        }

        private void Give(IntPtr ptr)
        {
            if (_live.Remove(ptr, out long bytes))
            {
                _liveBytes -= bytes;
                _free.Add((ptr, bytes, _pass));
            }
        }

        public override RowBuf Scratch(int rows, int width) => new() { Device = Take((long)rows * width * 4), Rows = rows, Width = width };

        public override void Release(RowBuf buffer) => Give(buffer.Device);

        public override void EndPass()
        {
            foreach (var ptr in _live.Keys.ToArray())
            {
                Give(ptr);
            }
            // Buffers of pass sizes no longer seen are given back once they outweigh the largest pass.
            if (_free.Sum(f => f.Bytes) > _peakBytes + _peakBytes / 2)
            {
                long pass = _pass;
                Trim(p => p < pass);
            }
            _pass++;
        }

        public override RowBuf Keep(int rows, int width) => new() { Device = AllocOrTrim((long)rows * width * 4), Rows = rows, Width = width };

        public override void Free(RowBuf buffer)
        {
            if (buffer.Device != IntPtr.Zero)
            {
                Sync("free");
                engine.Free(buffer.Device);
                buffer.Device = IntPtr.Zero;
            }
        }

        public void Sync(string what)
        {
            Check(Native.amqe_sync(Engine), what);
            _stagingAt = 0;
        }

        public void FreeStaging()
        {
            if (_staging != IntPtr.Zero)
            {
                Native.amqe_host_free(_staging);
                _staging = IntPtr.Zero;
            }
        }

        // Values cross in pinned memory that is not written again before the stream has read it.
        private unsafe void Send(IntPtr target, ReadOnlySpan<byte> bytes)
        {
            if (_staging == IntPtr.Zero)
            {
                Check(Native.amqe_host_alloc(out _staging, (nuint)StagingBytes), "host alloc");
            }
            while (bytes.Length > 0)
            {
                if (_stagingAt >= StagingBytes)
                {
                    Sync("upload");
                }
                int n = (int)Math.Min(bytes.Length, StagingBytes - _stagingAt);
                var at = _staging + (nint)_stagingAt;
                bytes[..n].CopyTo(new Span<byte>((void*)at, n));
                Check(Native.amqe_copy_async(Engine, target, at, (nuint)n, 1), "upload");
                _stagingAt += (n + 63) / 64 * 64;
                target += n;
                bytes = bytes[n..];
            }
        }

        public override void Upload(RowBuf target, ReadOnlySpan<float> values) => Send(target.Device, MemoryMarshal.AsBytes(values));

        public void UploadInts(RowBuf target, ReadOnlySpan<int> values) => Send(target.Device, MemoryMarshal.AsBytes(values));

        public override void Download(RowBuf source, Span<float> values) => Fetch(source.Device, MemoryMarshal.AsBytes(values));

        private unsafe void Fetch(IntPtr source, Span<byte> bytes)
        {
            fixed (byte* to = bytes)
            {
                Check(Native.amqe_download(Engine, (IntPtr)to, source, (nuint)bytes.Length), "download");   // waits for the stream
            }
            _stagingAt = 0;
        }

        public override void Copy(RowBuf source, RowBuf target, int rows)
        {
            if (rows > 0)
            {
                Check(Native.amqe_copy_async(Engine, target.Device, source.Device, (nuint)((long)rows * source.Width * 4), 3), "copy");
            }
        }

        // ── products and norms ──

        // The rows and columns of w from row `first`, as a matrix of its own.
        private static DeviceMatrix Slice(DeviceMatrix w, int first, int rows)
        {
            long at = (long)first * w.Cols;
            long bytes = w.Type switch { BF16 => at * 2, F32 => at * 4, NVFP4 or MXFP4 => at / 2, _ => at };
            return new DeviceMatrix
            {
                Ptr = w.Ptr + (nint)bytes, Type = w.Type, Rows = rows, Cols = w.Cols,
                Scales = w.Scales == IntPtr.Zero ? IntPtr.Zero : w.Scales + (nint)(at / (w.Type == NVFP4 ? 16 : 32)),
                RowScale = w.RowScale == IntPtr.Zero ? IntPtr.Zero : w.RowScale + first * 4,
            };
        }

        // The batched path rounds what it reads to BF16. That is exact for inputs already on an FP8 grid;
        // any other input keeps its f32 values.
        private void Multiply(DeviceMatrix w, IntPtr x, int ldx, int rows, IntPtr y, int ldy, bool rounded)
        {
            bool f32 = !(rounded && w.Type == WMxfp8);
            IntPtr raw = rows >= GemmFrom ? Take((long)rows * w.Rows * 4) : IntPtr.Zero;
            if (f32)
            {
                Check(Native.amqe_set_prefill_f32(Engine, 1), "precision");
            }
            try
            {
                Check(Native.amqe_linear(Engine, w.Ptr, w.Type, w.Rows, w.Cols, x, ldx, rows, y, ldy, IntPtr.Zero, IntPtr.Zero, ldy, 1f, 0, 0, raw,
                    IntPtr.Zero, 0f, IntPtr.Zero, 0f, 0, w.Scales, w.RowScale), "product");
            }
            finally
            {
                if (f32)
                {
                    Native.amqe_set_prefill_f32(Engine, engine._exactPrefill ? 1 : 0);
                }
            }
            if (raw != IntPtr.Zero)
            {
                Give(raw);
            }
        }

        public override void Product(ProductOp op, RowBuf x, RowBuf y, int rows) =>
            Multiply(_matrices[op.Weight], x.Device, x.Width, rows, y.Device, y.Width, op.RoundInput);

        public override void GroupedProduct(ProductOp op, RowBuf x, RowBuf y, int rows, int groups)
        {
            var w = _matrices[op.Weight];
            int each = op.Rows / groups;
            for (int g = 0; g < groups; g++)
            {
                Multiply(Slice(w, g * each, each), x.Device + (nint)(g * 4L * op.Cols), x.Width, rows, y.Device + (nint)(g * 4L * each), y.Width, op.RoundInput);
            }
        }

        public override void Norm(OperandRef weight, int width, double eps, RowBuf x, RowBuf y, int rows) =>
            Check(Native.amqe_norm(Engine, x.Device, x.Width, y.Device, y.Width, rows, width, _vectors[weight], 0f, IntPtr.Zero, (float)eps, 0), "norm");

        public override void Round(RowBuf x, int rows, int width, BlockQuantSpec spec) =>
            Check(WindowNative.amqe_round_blocks(Engine, x.Device, (long)rows * width, spec.Block, ActivationQuant.Kind(spec)), "round");

        public override void Rotate(RowBuf x, int rows, int groups, int groupWidth, int tail, float[] frequencies, RowBuf positions, bool inverse) =>
            Check(WindowNative.amqe_rotate_pairs(Engine, x.Device, rows, groups, groupWidth, tail, _frequencies[frequencies], positions.Device,
                inverse ? 1 : 0), "rotary");

        // ── streams ──

        public override void MixCoefficients(MixSiteOp site, StreamMixStack stack, RowBuf x, RowBuf projected, RowBuf read, RowBuf write, RowBuf mix, int rows) =>
            Check(WindowNative.amqe_mix_coefficients(Engine, x.Device, projected.Device, _vectors[site.Base], _vectors[site.Scale], rows, stack.Streams,
                stack.HiddenSize, (float)stack.NormEps, stack.Iterations, stack.Eps, read.Device, write.Device, mix.Device), "mix coefficients");

        public override void StreamRead(RowBuf x, RowBuf read, RowBuf output, int rows, int streams, int hidden) =>
            Check(WindowNative.amqe_stream_read_rows(Engine, x.Device, read.Device, output.Device, rows, streams, hidden), "stream read");

        public override void StreamWrite(RowBuf branch, RowBuf x, RowBuf write, RowBuf mix, RowBuf y, int rows, int streams, int hidden) =>
            Check(WindowNative.amqe_stream_mix_write(Engine, branch.Device, x.Device, write.Device, mix.Device, y.Device, rows, streams, hidden), "stream write");

        // ── attention ──

        public override void Attend(RowBuf q, int rows, int heads, int dim, RowBuf window, int first, int span, RowBuf? memory,
            RowBuf? lists, int listed, OperandRef sink, float scale, RowBuf output) =>
            Check(WindowNative.amqe_attend_rows(Engine, q.Device, rows, heads, dim, window.Device, first, span, memory?.Device ?? IntPtr.Zero,
                lists?.Device ?? IntPtr.Zero, listed, _vectors[sink], scale, output.Device), "attention");

        public override void Select(RowBuf q, RowBuf headWeights, int rows, int heads, int dim, RowBuf? keys, long position, int ratio,
            float weightScale, RowBuf? within, RowBuf? blocks, int blockSize, RowBuf lists)
        {
            long places = Math.Max(1, within is not null ? (long)within.Width * blockSize : (position + rows) / ratio);
            long row = places + (blocks is null ? 0 : (places + blockSize - 1) / blockSize);
            long room = Math.Clamp(SelectBytes / 4 / row, 1, rows) * row;
            var scores = Take(room * 4);
            Check(WindowNative.amqe_select_keys(Engine, q.Device, headWeights.Device, rows, heads, dim, keys?.Device ?? IntPtr.Zero, position, ratio,
                weightScale, within?.Device ?? IntPtr.Zero, within?.Width ?? 0, blocks?.Device ?? IntPtr.Zero, blocks?.Width ?? 0, blockSize,
                scores, room, lists.Width, lists.Device), "selection");
            Give(scores);
        }

        public override void Pool(RowBuf values, RowBuf gates, int groups, int ratio, int width, RowBuf output) =>
            Check(WindowNative.amqe_pool_softmax(Engine, values.Device, gates.Device, groups, ratio, width, output.Device), "pooling");

        // ── experts ──

        public override void Route(ClampedExpertsOp op, RowBuf logits, RowBuf indices, RowBuf expertWeights, int rows) =>
            Check(WindowNative.amqe_route_sqrt_softplus(Engine, logits.Device, op.SelectionBias is { } b ? _vectors[b] : IntPtr.Zero, rows, op.Experts,
                op.TopK, op.RouteScale, indices.Device, expertWeights.Device), "routing");

        public override void Experts(ClampedExpertsOp op, RowBuf x, RowBuf indices, RowBuf expertWeights, RowBuf y, int rows, BlockQuantSpec? middle)
        {
            int pairs = rows * op.TopK, inter = op.Intermediate, hidden = y.Width;
            var idx = Take(pairs * 4L);
            Check(WindowNative.amqe_values_to_ints(Engine, indices.Device, idx, pairs), "experts");
            var bank = _experts[op];
            var (up, down, chosen) = engine.ExpertOperands(bank.Up, bank.Down, idx, op.TopK, rows);
            int[] sizes = [pairs, 0, 0, 0];
            var groups = IntPtr.Zero;
            if (rows >= GroupFrom)
            {
                var host = new int[pairs];
                Fetch(chosen, MemoryMarshal.AsBytes(host.AsSpan()));
                var (list, counts) = GroupPairs(host);
                sizes = counts;
                groups = Take(list.Length * 4L);
                Send(groups, MemoryMarshal.AsBytes(list.AsSpan()));
            }
            var mid = Scratch(pairs, inter);
            Check(WindowNative.amqe_clamped_experts_up(Engine, up.Ptr, up.Scales, up.Type, x.Device, expertWeights.Device, chosen, groups, sizes,
                op.TopK, inter, hidden, op.Limit, mid.Device), "experts up");
            if (middle is not null)
            {
                Round(mid, pairs, inter, middle);
            }
            var parts = Take((long)pairs * hidden * 4);
            Check(WindowNative.amqe_clamped_experts_down(Engine, down.Ptr, down.Scales, down.Type, mid.Device, chosen, groups, sizes, inter, hidden, parts),
                "experts down");
            Check(WindowNative.amqe_sum_parts(Engine, parts, rows, op.TopK, hidden, y.Device), "experts");
            Release(mid);
            foreach (var p in new[] { idx, groups, parts })
            {
                if (p != IntPtr.Zero)
                {
                    Give(p);
                }
            }
        }

        /// <summary>The pairs of each expert in groups of up to 8, as [expert, count, 8 pairs] records: the groups of one pair
        /// first, then those of 2, of 3 or 4 and of 5 to 8, and how many of each.</summary>
        internal static (int[] List, int[] Sizes) GroupPairs(int[] experts)
        {
            var classes = new List<int>[] { [], [], [], [] };
            foreach (var expert in Enumerable.Range(0, experts.Length).GroupBy(p => experts[p]))
            {
                foreach (var group in expert.Chunk(8))
                {
                    var to = classes[group.Length switch { 1 => 0, 2 => 1, <= 4 => 2, _ => 3 }];
                    to.Add(expert.Key);
                    to.Add(group.Length);
                    to.AddRange(group);
                    to.AddRange(Enumerable.Repeat(0, 8 - group.Length));
                }
            }
            return (classes.SelectMany(c => c).ToArray(), classes.Select(c => c.Count / GroupInts).ToArray());
        }

        public override void ClampedSwiglu(RowBuf gate, RowBuf up, RowBuf output, int rows, int width, float limit) =>
            Check(WindowNative.amqe_clamped_swiglu(Engine, gate.Device, up.Device, output.Device, (long)rows * width, limit), "swiglu");

        public override void Add(RowBuf y, RowBuf z, int rows) =>
            Check(Native.amqe_add_scaled(Engine, y.Device, z.Device, 1f, (long)rows * y.Width), "add");

        // ── n-grams ──

        /// <summary>GenericRuntime.RunNgramEmbedding without a convolution: the rows hashed and read here, the rest on the device.</summary>
        public override void NgramAdd(NgramEmbeddingOp op, int layer, RowBuf x, int rows)
        {
            var (layout, classes) = _ngrams[op];
            var surface = op.Surface;
            int heads = surface.NgramHeads, reach = surface.NgramSize - 1, embedDim = surface.EmbedDim;
            var ids = new long[rows * heads];
            foreach (var seg in Segments)
            {
                var history = new int[reach + seg.Count];
                var before = seg.Sequence.TokenHistory;
                for (int i = 0; i < history.Length; i++)
                {
                    int token = i >= reach ? Tokens[seg.Row + i - reach] : i + before.Length >= reach ? before[i + before.Length - reach] : -1;
                    history[i] = token < 0 ? surface.EosTokenId : classes is null ? token : classes[token];
                }
                for (int r = 0; r < seg.Count; r++)
                {
                    NgramHashing.Rows(layout, surface, history.AsSpan(0, reach + r), history[reach + r], ids.AsSpan((seg.Row + r) * heads, heads));
                }
            }
            var values = new float[(long)rows * embedDim];
            int width = op.RowWidth;
            foreach (var shard in Enumerable.Range(0, ids.Length).GroupBy(i => ShardAt(op.ShardStarts, ids[i])))
            {
                var at = shard.ToArray();
                var local = Array.ConvertAll(at, i => ids[i] - op.ShardStarts[shard.Key]);
                if (at.Length == ids.Length)
                {
                    weights.ReadRows(op.Shards[shard.Key], local, values);
                    break;
                }
                var read = new float[(long)at.Length * width];
                weights.ReadRows(op.Shards[shard.Key], local, read);
                for (int k = 0; k < at.Length; k++)
                {
                    read.AsSpan(k * width, width).CopyTo(values.AsSpan(at[k] * width, width));
                }
            }
            int wide = op.Width, hidden = op.HiddenSize;
            float off = op.NormWeightOffset, eps = (float)op.Eps;
            var embedded = Scratch(rows, embedDim);
            Upload(embedded, values);
            if (op.InputQuant is { } grid)
            {
                Round(embedded, rows, embedDim, grid);
            }
            var key = Scratch(rows, wide);
            Multiply(_matrices[op.KeyProj], embedded.Device, embedDim, rows, key.Device, wide, op.InputQuant is not null);
            Check(Native.amqe_norm_grouped(Engine, key.Device, wide, key.Device, wide, rows, wide, hidden, _vectors[op.NormKey], off, eps), "n-gram key norm");
            var value = Scratch(rows, hidden);
            Multiply(_matrices[op.ValueProj], embedded.Device, embedDim, rows, value.Device, hidden, op.InputQuant is not null);
            var query = Scratch(rows, wide);
            Check(Native.amqe_norm_grouped(Engine, x.Device, wide, query.Device, wide, rows, wide, hidden, _vectors[op.NormQuery], off, eps), "n-gram query norm");
            var gated = Scratch(rows, wide);
            Check(NgramGate(key, query, value, gated, rows, op.Streams, hidden), "n-gram gate");
            Add(x, gated, rows);
            foreach (var b in new[] { embedded, key, value, query, gated })
            {
                Release(b);
            }
        }

        private int NgramGate(RowBuf key, RowBuf query, RowBuf value, RowBuf gated, int rows, int streams, int hidden) =>
            Native.amqe_ngram_gate(Engine, key.Device, query.Device, value.Device, gated.Device, rows, streams, hidden);

        private static int ShardAt(IReadOnlyList<long> starts, long row)
        {
            int at = starts.Count - 1;
            while (at > 0 && starts[at] > row)
            {
                at--;
            }
            return at;
        }
    }

    private static class WindowNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)] public static extern int amqe_mix_coefficients(IntPtr e, IntPtr x, IntPtr projected, IntPtr offsets, IntPtr scale, int rows,
            int streams, int hidden, float normEps, int iterations, float eps, IntPtr read, IntPtr write, IntPtr mix);
        [DllImport(Lib)] public static extern int amqe_stream_read_rows(IntPtr e, IntPtr x, IntPtr read, IntPtr output, int rows, int streams, int hidden);
        [DllImport(Lib)] public static extern int amqe_stream_mix_write(IntPtr e, IntPtr branch, IntPtr x, IntPtr write, IntPtr mix, IntPtr y, int rows,
            int streams, int hidden);
        [DllImport(Lib)] public static extern int amqe_round_blocks(IntPtr e, IntPtr x, long count, int block, int kind);
        [DllImport(Lib)] public static extern int amqe_rotate_pairs(IntPtr e, IntPtr x, int rows, int groups, int groupWidth, int tail,
            IntPtr frequencies, IntPtr positions, int inverse);
        [DllImport(Lib)] public static extern int amqe_attend_rows(IntPtr e, IntPtr q, int rows, int heads, int dim, IntPtr window, int first, int span,
            IntPtr memory, IntPtr lists, int listed, IntPtr sink, float scale, IntPtr output);
        [DllImport(Lib)] public static extern int amqe_select_keys(IntPtr e, IntPtr q, IntPtr w, int rows, int heads, int d, IntPtr keys, long position,
            int ratio, float wScale, IntPtr within, int withinBlocks, IntPtr blocks, int topBlocks, int blockSize, IntPtr scores, long room, int topK,
            IntPtr lists);
        [DllImport(Lib)] public static extern int amqe_pool_softmax(IntPtr e, IntPtr values, IntPtr gates, int groups, int ratio, int width, IntPtr output);
        [DllImport(Lib)] public static extern int amqe_route_sqrt_softplus(IntPtr e, IntPtr logits, IntPtr bias, int rows, int experts, int topK,
            float routeScale, IntPtr idx, IntPtr wt);
        [DllImport(Lib)] public static extern int amqe_values_to_ints(IntPtr e, IntPtr x, IntPtr output, long n);
        [DllImport(Lib)] public static extern int amqe_clamped_experts_up(IntPtr e, IntPtr w, IntPtr scales, int type, IntPtr x, IntPtr wt, IntPtr idx,
            IntPtr groups, int[] sizes, int topK, int inter, int hidden, float limit, IntPtr middle);
        [DllImport(Lib)] public static extern int amqe_clamped_experts_down(IntPtr e, IntPtr w, IntPtr scales, int type, IntPtr middle, IntPtr idx,
            IntPtr groups, int[] sizes, int inter, int hidden, IntPtr parts);
        [DllImport(Lib)] public static extern int amqe_sum_parts(IntPtr e, IntPtr parts, int rows, int count, int width, IntPtr output);
        [DllImport(Lib)] public static extern int amqe_clamped_swiglu(IntPtr e, IntPtr gate, IntPtr up, IntPtr output, long n, float limit);
    }
}
