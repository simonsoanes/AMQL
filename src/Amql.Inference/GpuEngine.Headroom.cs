namespace Amql.Inference;

// Room under --gpu-memory for what comes after the weights.
//
// The expert stacks are placed when every other weight is built and nothing else is: the prompt scratch,
// the native library's own, and every running reply's state and caches come later. A fixed reserve (an eighth
// of the cap) was smaller than those on a wide model with long prompt chunks: the load filled the cap and the
// first request failed. Under a cap the reserve is now what the engine is going to allocate, from the figures
// it allocates by. Without a cap, and where device memory is the host's, nothing here applies.
public sealed partial class GpuEngine
{
    /// <summary>Positions of KV cache each reply of a full batch is given room for, in the format's exact rows where
    /// it keeps some (about three times as many NVFP4 rows). Longer replies draw on the working reserve.</summary>
    internal const int PlannedPositions = 4096;

    // What this engine allocates past its weights; null where no cap sizes it.
    private DeviceNeeds? _needs;

    // What placement keeps free for it; 0 where the fixed reserves apply.
    private long _servingReserve;

    /// <summary>What the engine was estimated to allocate past its weights, and the room kept for it (for tests).</summary>
    internal (DeviceNeeds? Needs, long Reserve) ServingRoom => (_needs, _servingReserve);

    /// <summary>The rows of a local engine's prompt chunks (a model read whole has its own: GpuEngine.Whole.cs).</summary>
    private int LocalChunkRows() => _plan.PromptChunkRows ?? (_moePairs > 0 ? LocalMoeRows() : ChunkRows);

    private ScratchWidths Widths() => new()
    {
        Hidden = _hidden, Residual = _resWidth, Streams = _streams, Lowrank = _maxLowrank,
        Projection = _projWidth, Query = _qWidth, Context = _ctxWidth, Conv = _convWidth, Value = _gdnWidth, Key = _keyWidth,
        ValueHeads = _vHeads, Ffn = _ffnWidth, Gated = _plan.Layers.Any(l => l.Attention is { OutputGate: true }) || _mtp is not null,
        NgramHeads = _ngHeads, NgramEmbed = _ngEmbedDim,
        Picks = _moePairs, Experts = _moeExperts, ExpertInter = _moeInter,
    };

    /// <summary>Before the expert stacks are placed, under a cap on a device with memory of its own: what is still to
    /// be allocated. An <c>AMQL_GPU_RESERVE_GB</c> that was set stands, and the load then only warns.</summary>
    private void PlanServingRoom()
    {
        if (DeviceBudget.Cap is not { } cap || DeviceBudget.CountWeightsOnly || NgramNative.amqe_device_integrated() != 0)
        {
            return;
        }
        int rows = _plan.ReadsWhole ? WholeRowsFor(false) : LocalChunkRows();
        var needs = new DeviceNeeds(ServingScratchBytes(rows) + PlannedSequenceBytes(1024, rows, running: false), GrownScratchBytes(rows),
            PlannedSequenceBytes(PlannedPositions, rows, running: true), MaxBatch);
        _needs = needs;
        if (Environment.GetEnvironmentVariable("AMQL_GPU_RESERVE_GB") is not { Length: > 0 })
        {
            _servingReserve = needs.Reserve(DeviceBudget.WorkingReserve(cap));
        }
    }

    // The buffers the constructor makes once the weights are placed.
    private long ServingScratchBytes(int rows)
    {
        long bytes = new PromptScratch(Widths(), rows).Total;
        IntPtr Count(long size)
        {
            bytes += DeviceNeeds.Granted(size);
            return IntPtr.Zero;
        }
        Count((HasDrafter ? (long)MaxBatch * (MaxDrafts + 1) : MaxBatch) * _vocab * 4);
        IndexScratch(rows, Count);
        if (_layers.Any(l => l.Index is not null))
        {
            long ld = PlannedPositions / _ixRatioMin + 1;
            Count(Math.Clamp(IxScoreBudget / ld, MaxBatch, rows) * ld * 4);
        }
        _block?.Scratch(this, rows, Count);
        if (HasDrafter)
        {
            Count(rows * MtpWidth * 4L);
            if (_mtp is not null)
            {
                Count(_mtp.Streams ? rows * (MtpWidth + 2L * _hidden) * 4 : rows * 2L * _hidden * 4);
            }
            Count((long)_vocab * 4);
        }
        return bytes;
    }

    // What the native library makes on the first prompts and keeps. It counts against the cap though no managed
    // allocation shows it.
    private long GrownScratchBytes(int rows)
    {
        var w = Widths();
        long widest = Math.Max(Math.Max(Math.Max(w.Hidden, w.Value), Math.Max(w.Context, w.Ffn)), w.Residual);
        long bytes = DeviceNeeds.Granted(rows * widest * 2);   // activations as BF16
        // A dense 4- or 8-bit matrix decodes into scratch where the dense cache has no room for it.
        long decoded = 0;
        foreach (var l in _layers)
        {
            foreach (var m in new[] { l.Qkv, l.O, l.In, l.Out, l.Up, l.Down, l.Moe?.SharedGateUp, l.Moe?.SharedDown })
            {
                if (m is { Type: NVFP4 or MXFP4 or MXFP8 })
                {
                    decoded = Math.Max(decoded, (long)m.Rows * m.Cols * 4);
                }
            }
        }
        bytes += decoded > 0 ? DeviceNeeds.Granted(decoded) : 0;
        bytes += _plan.Layers.Select(l => l.LinearAttention).OfType<LinearAttentionOp>()
            .Select(a => DeviceNeeds.RecurrentPromptBytes(rows, a.NumVHeads, a.HeadKDim, a.HeadVDim)).DefaultIfEmpty(0).Max();
        // Block-sparse layers attend in tiles of a few megabytes, and exact rows of the common widths without scratch.
        bytes += _plan.Layers.Select(l => l.Attention).OfType<AttentionOp>()
            .Where(a => a.Indexer is null && ((_kvFp4 && !_kvAllF16) || a.HeadDim is not (64 or 128 or 256)))
            .Select(a => DeviceNeeds.AttentionPromptBytes(rows,
                a.Window is { } window ? Math.Min(Math.Max(PlannedPositions, rows), window + rows) : Math.Max(PlannedPositions, rows),
                a.NumQHeads, a.NumKvHeads, a.HeadDim))
            .DefaultIfEmpty(0).Max();
        return bytes + DeviceNeeds.ExpertPromptBytes(rows, w);
    }

    /// <summary>What a sequence takes at <paramref name="positions"/> positions. A running one holds its state three
    /// times (itself, its mark, a verify's snapshot with what each row did to it) and the drafter's rows too.</summary>
    private long PlannedSequenceBytes(int positions, int rows, bool running)
    {
        long bytes = 0;
        void Add(long size, int count = 1) => bytes += size > 0 ? count * DeviceNeeds.Granted(size) : 0;
        int held = running ? 2 : 1, capacity = GrownCapacity(0, positions);
        for (int i = 0; i < _layers.Length; i++)
        {
            var l = _layers[i];
            if (l.Plan.Attention is { } attn)
            {
                if (attn.Window is not null)
                {
                    Add(WinBytes(i, Math.Min(capacity, 2 * WinKeep + rows)), 2);
                    Add(running ? WinBytes(i, WinKeep) : 0, 2);
                }
                else
                {
                    Add(MixedBytes(capacity, AllRows, f16: true, _kvRow[i], _kvRowF32[i]), 2);
                }
            }
            if (l.Index is { } ix)
            {
                Add(IndexKeyBytes(ix, capacity));
                Add(IndexBlockBytes(ix, capacity));
                Add(ix.Op.HeadDim * 4L);   // its rotary frequencies
            }
            if (l.StateBytes > 0)
            {
                Add(l.StateBytes, held);
                Add(l.ConvHistoryBytes, held);
                if (running)
                {
                    Add(SnapStateBytes(l));
                    Add(MaxDrafts * l.ConvHistoryBytes);
                }
            }
            if (l.Ngram is { } ng)
            {
                Add(ng.TokBytes + ng.ConvBytes, held);
                Add(running ? MaxDrafts * (ng.TokBytes + ng.ConvBytes) : 0);
            }
        }
        if (_mtp is not null)
        {
            Add(MixedBytes(capacity, AllRows, f16: true, _mtpKvRow, _mtpKvRowF32), 2);
            if (_mtp.Layer?.Index is { } mix)
            {
                Add(IndexKeyBytes(mix, capacity));
                Add(IndexBlockBytes(mix, capacity));
                Add(mix.Op.HeadDim * 4L);   // its rotary frequencies
            }
        }
        if (HasDrafter)
        {
            Add(MtpWidth * 4L, held);
        }
        if (running && _block is { } d)
        {
            Add(BlockKvRow(d) * d.Capacity, 2 * d.Layers.Length);
            Add(64L * d.TapWidth * 4);   // WaitingTaps
        }
        return bytes;
    }
}
