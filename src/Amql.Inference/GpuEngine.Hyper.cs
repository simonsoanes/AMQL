using Amql.Vindex3;

namespace Amql.Inference;

// ── the multi-stream gated residual (hyper-connections) on the device ──────
//
// Qwen4 (qwen4_exp, Qwen3.8-Flash-Next) carries its residual as several parallel
// streams: each sub-block reads a gated mean of them and writes back into every
// stream with its own gate, and a final mixer reads them in place of the final
// norm. The mathematics is GenericRuntime.HyperConnection.cs's, to rounding;
// the kernels are native/amql_cuda/amql_hyper.cu. The residual buffer (_x) is
// streams·hidden wide; every operator still reads and writes hidden-wide rows,
// so the projections, attention and experts are the ordinary ones.

public sealed partial class GpuEngine
{
    /// <summary>The residual's stream count (1 without a gated residual) and width.</summary>
    private int _streams = 1, _resWidth;

    // A step's few rows (decode, batch decode, a verify's drafts) read in two
    // multi-block launches instead of seven (amql_hyper.cu): the norm fused into the
    // down projection, the inject rows riding along, the gated mean in the up
    // projection's epilogue. AMQL_HYPER_FUSED=0 runs the seven-launch path.
    internal static bool HyperFusedRead { get; set; } = Environment.GetEnvironmentVariable("AMQL_HYPER_FUSED") != "0";

    // The mixer's gated write riding in the FFN's two-launch read is opt-in
    // (AMQL_HYPER_FUSED_WRITE=1): bit-identical, but no measurable gain on the real
    // 35B (163.1 vs 163.0 tok/s, a launch of 0.75 µs at 40 sites a step).
    internal static bool HyperFusedWrite { get; set; } = Environment.GetEnvironmentVariable("AMQL_HYPER_FUSED_WRITE") == "1";

    // The write-gate dot kernel is opt-in (AMQL_HYPER_INJECT=1): it matches the tiny
    // fixtures but diverges from the cuBLAS GEMM on the real 35B at width 8192 (the
    // real-container shared-prefill test catches it), so the GEMM stays the default
    // until that is found. The fused decode read's own inject phase is validated.
    private static readonly bool HyperInjectKernel = Environment.GetEnvironmentVariable("AMQL_HYPER_INJECT") == "1";

    /// <summary>A prompt pass's down projection and write gates in one GEMM over the normed streams,
    /// which both read: one rounding of the rows and one read of them, not two
    /// (<c>AMQL_HYPER_STACK=0</c> runs them apart). Settable for the parity tests.</summary>
    internal static bool HyperStackedRead { get; set; } = Environment.GetEnvironmentVariable("AMQL_HYPER_STACK") != "0";

    /// <summary>Reads that ran the stacked GEMM (for tests).</summary>
    internal long HyperStackedReads { get; private set; }

    /// <summary>A prompt pass's gated read in three passes over the residual, with the gated write before
    /// it fused in (<c>amqe_hyper_read_rows</c>; <c>AMQL_HYPER_ROWS=0</c> runs the separate launches).
    /// Settable for the parity tests.</summary>
    internal static bool HyperRowsRead { get; set; } = Environment.GetEnvironmentVariable("AMQL_HYPER_ROWS") != "0";

    /// <summary>Reads that ran the three passes (for tests).</summary>
    internal long HyperRowsReads { get; private set; }

    /// <summary>A prompt pass's gated write at a layer's end waits for the next layer's read, which takes it
    /// in the same pass over the residual (<c>AMQL_HYPER_DEFER=0</c> writes at once). Settable for the parity tests.</summary>
    internal static bool HyperDeferredWrite { get; set; } = Environment.GetEnvironmentVariable("AMQL_HYPER_DEFER") != "0";

    /// <summary>Writes that waited for the next layer's read (for tests).</summary>
    internal long HyperDeferredWrites { get; private set; }

    private bool _hyDefer;       // the running layer's last write may wait for the next layer's read
    private IntPtr _hyPending;   // the branch whose write waits (its gates are in _hyInj), or zero

    // The hyper read's scratch: the grouped-normed streams, the up-projection's
    // gates, the low-rank mix and the per-stream write gates.
    private IntPtr _hyNormed, _hyGates, _hyMix, _hyInj;
    private long _hyGatesFloats;   // _hyGates' size: the two-launch read's scratch
    private int _maxLowrank;

    /// <summary>The final read in place of the final norm, or null.</summary>
    private HyperDevice? _finalMixer;

    /// <summary>One gated residual read/write site: its norms and low-rank mix.</summary>
    private sealed class HyperDevice
    {
        public required HyperConnectionOp Op { get; init; }
        public required IntPtr NormW { get; init; }
        public required float NormOff { get; init; }
        public required float NormEps { get; init; }
        public required DeviceMatrix Down { get; init; }
        public required DeviceMatrix Up { get; init; }
        public DeviceMatrix? Inject { get; init; }

        /// <summary>Down's rows then Inject's in one buffer, which the two are views of; null where they are held apart.</summary>
        public DeviceMatrix? Stacked { get; init; }
        public int Streams => Op.Streams;
        public int Lowrank => Op.Lowrank;
    }

    private DeviceMatrix HyperMatrix(WeightLoader weights, OperandRef operand, int rows, int cols) =>
        Fp8Hyper ? Matrix8(weights, operand, rows, cols, int8: false, project: true, linear: false)
                 : Matrix(weights, operand, rows, cols, project: true);

    private HyperDevice UploadHyper(WeightLoader weights, HyperConnectionOp op)
    {
        _maxLowrank = Math.Max(_maxLowrank, op.Lowrank);
        // Both BF16 as stored: one buffer, down's rows first, and each a view of its own rows, so
        // the few-row reads take them as before. Quantised forms stay apart.
        DeviceMatrix? stacked = null, down = null, inject = null;
        if (op.Inject is { } gates && !Fp8Hyper && (_stackFormat ?? WeightFormat) == GpuWeightFormat.Fp16 &&
            weights.DtypeOf(op.Down) == Amql.Safetensors.Dtype.BF16 && weights.DtypeOf(gates) == Amql.Safetensors.Dtype.BF16)
        {
            stacked = Concat(weights, op.Width, (op.Down, op.Lowrank), (gates, op.Streams));
            long rowBytes = (long)op.Width * (stacked.Type == F32 ? 4 : 2);   // F32 where a patch changed either
            down = new DeviceMatrix { Ptr = stacked.Ptr, Type = stacked.Type, Rows = op.Lowrank, Cols = op.Width };
            inject = new DeviceMatrix { Ptr = stacked.Ptr + (nint)(op.Lowrank * rowBytes), Type = stacked.Type, Rows = op.Streams, Cols = op.Width };
        }
        return new HyperDevice
        {
            Op = op,
            NormW = Vector(weights, op.Norm, op.Width),
            NormOff = op.NormWeightOffset,
            NormEps = (float)op.Eps,
            Stacked = stacked,
            Down = down ?? HyperMatrix(weights, op.Down, op.Lowrank, op.Width),
            Up = HyperMatrix(weights, op.Up, op.Width, op.Lowrank),
            Inject = inject is not null ? inject : op.Inject is { } inj ? HyperMatrix(weights, inj, op.Streams, op.Width) : null,
        };
    }

    /// <summary>
    /// The gated read: normalise each stream, gate it with a low-rank mix of all
    /// of them, and average into one hidden-wide row in <paramref name="read"/>.
    /// With an inject weight, also the per-stream write gates in <paramref name="inject"/>.
    /// With <paramref name="branch"/>, the gated write before it first
    /// (<c>x_s += branch · inject_s</c>, the old gates), fused into the read where it can be.
    /// </summary>
    private void HyperRead(HyperDevice h, IntPtr x, int rows, IntPtr read, IntPtr inject, IntPtr branch = default)
    {
        int streams = h.Streams, hidden = _hidden, width = streams * hidden;
        if (rows >= GemmFrom && HyperRowsRead && h.Stacked is { } rowsBoth)
        {
            int rc = Native.amqe_hyper_read_rows(_engine, x, width, rows, streams, hidden, h.Lowrank,
                h.NormW, h.NormOff, h.NormEps, rowsBoth.Ptr, rowsBoth.Type, h.Up.Ptr, h.Up.Type,
                read, inject, branch, _hyMix, _hyGates);
            if (rc != -100)
            {
                Check(rc, "hyper read");
                HyperRowsReads++;
                return;
            }
        }
        // A step's few rows: the whole read in two launches (amql_hyper.cu), the
        // seven below as two GEMVs. A shape they do not take falls through.
        if (branch != IntPtr.Zero && !HyperFusedWrite)
        {
            HyperWrite(x, branch, inject, rows);
            branch = IntPtr.Zero;
        }
        if (rows <= 8 && HyperFusedRead)
        {
            int rc = Native.amqe_hyper_read(_engine, x, width, rows, streams, hidden, h.Lowrank,
                h.NormW, h.NormOff, h.NormEps,
                h.Down.Ptr, h.Down.Type, h.Down.Scales, h.Down.RowScale,
                h.Up.Ptr, h.Up.Type, h.Up.Scales, h.Up.RowScale,
                h.Inject?.Ptr ?? IntPtr.Zero, h.Inject?.Type ?? -1, h.Inject?.Scales ?? IntPtr.Zero, h.Inject?.RowScale ?? IntPtr.Zero,
                read, inject, branch, _hyGates, _hyGatesFloats);
            if (rc == 0)
            {
                return;
            }
            if (rc != -100)
            {
                Check(rc, "hyper read");
            }
        }
        if (branch != IntPtr.Zero)
        {
            HyperWrite(x, branch, inject, rows);
        }
        Check(Native.amqe_norm_grouped(_engine, x, width, _hyNormed, width, rows, width, hidden,
            h.NormW, h.NormOff, h.NormEps), "hyper norm");
        if (h.Stacked is { } both && HyperStackedRead && rows >= GemmFrom)
        {
            // [rows x (lowrank + streams)]: the write gates' columns copied out, then the mix's
            // activation over the whole buffer (nothing reads what it leaves in theirs).
            int wide = h.Lowrank + streams;
            Linear(both, _hyNormed, width, rows, _hyMix, wide, IntPtr.Zero, what: "hyper down");
            Check(Native.amqe_copy_rows(_engine, inject, (nuint)(streams * 4), _hyMix + h.Lowrank * 4, (nuint)(wide * 4),
                (nuint)(streams * 4), rows), "hyper inject");
            Check(Native.amqe_act_scaled(_engine, inject, (long)rows * streams, 1f / streams, 4, 2f), "hyper inject gates");
            Check(Native.amqe_act_scaled(_engine, _hyMix, (long)rows * wide, 1f / streams, 1, 1f), "hyper mix");
            Linear(h.Up, _hyMix, wide, rows, _hyGates, width, IntPtr.Zero, what: "hyper up");
            Check(Native.amqe_hyper_mix(_engine, _hyNormed, _hyGates, read, rows, streams, hidden), "hyper read");
            HyperStackedReads++;
            return;
        }
        Linear(h.Down, _hyNormed, width, rows, _hyMix, h.Lowrank, IntPtr.Zero, what: "hyper down");
        Check(Native.amqe_act_scaled(_engine, _hyMix, (long)rows * h.Lowrank, 1f / streams, 1, 1f), "hyper mix");
        Linear(h.Up, _hyMix, h.Lowrank, rows, _hyGates, width, IntPtr.Zero, what: "hyper up");
        if (h.Inject is not null)
        {
            // The write gates: a dot a (row, stream), not a four-row cuBLAS GEMM.
            int rc = HyperInjectKernel
                ? Native.amqe_hyper_inject(_engine, _hyNormed, width, rows, streams, hidden,
                    h.Inject.Ptr, h.Inject.Type, h.Inject.Scales, h.Inject.RowScale, inject)
                : -100;
            if (rc != 0)
            {
                if (rc != -100)
                {
                    Check(rc, "hyper inject");
                }
                Linear(h.Inject, _hyNormed, width, rows, inject, streams, IntPtr.Zero, what: "hyper inject");
                Check(Native.amqe_act_scaled(_engine, inject, (long)rows * streams, 1f / streams, 4, 2f), "hyper inject gates");
            }
        }
        Check(Native.amqe_hyper_mix(_engine, _hyNormed, _hyGates, read, rows, streams, hidden), "hyper read");
    }

    /// <summary>The gated write: <c>x_s += branch · inject_s</c> on every stream.</summary>
    private void HyperWrite(IntPtr x, IntPtr branch, IntPtr inject, int rows)
    {
        Check(Native.amqe_hyper_write(_engine, x, _resWidth, branch, inject, rows, _streams, _hidden), "hyper write");
    }

    /// <summary>A layer's last gated write: done here, or left to the next layer's read.</summary>
    private void HyperWriteLast(IntPtr branch, int rows)
    {
        if (_hyDefer)
        {
            _hyPending = branch;
            HyperDeferredWrites++;
            return;
        }
        HyperWrite(_x, branch, _hyInj, rows);
    }

    /// <summary>Whether layer <paramref name="i"/>'s last write may wait: the next thing to touch the residual
    /// or the write's buffers is the next layer's gated read. Not before an n-gram embedding, which joins the
    /// residual first, nor with anything that looks at the residual between the two.</summary>
    private bool HyperMayDefer(int i, int rows) =>
        HyperDeferredWrite && HyperRowsRead && rows >= GemmFrom &&
        i + 1 < Math.Min(_layers.Length, _toLayer) && _layers[i].FfnHc?.Stacked is not null &&
        _layers[i + 1] is { Ngram: null, MixerHc.Stacked: not null } &&
        _steering is null && ResidualTap is null && PrefillResidualSink is null && _capture is null &&
        _gramLayer < 0 && _lowerLayer < 0;

    /// <summary>Why a multi-stream plan cannot run on the engine, or null. The
    /// gated residual replaces every norm site: a layer that keeps norms, a
    /// parallel block, an output scale or experts beside a dense FFN is a form
    /// qwen4_exp does not have, refused by name.</summary>
    private static string? HyperRefusal(ComponentOpPlan plan)
    {
        if (plan.ResidualScale != 1.0)
        {
            return "residual scaling beside a multi-stream gated residual";
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var layer = plan.Layers[l];
            if (layer.MixerHyperConnection is null && layer.FfnHyperConnection is null)
            {
                continue;   // a worker's share: the coordinator holds the gated residual
            }
            if (layer.MixerHyperConnection is null || layer.FfnHyperConnection is null)
            {
                return $"layer {l}: a layer without its gated residual in a multi-stream stack";
            }
            if (layer.PreAttentionNorm is not null || layer.PostAttentionNorm is not null ||
                layer.PreFfnNorm is not null || layer.PostFfnNorm is not null)
            {
                return $"layer {l}: norms beside a multi-stream gated residual";
            }
            if (layer.ParallelResidual)
            {
                return $"layer {l}: a parallel block beside a multi-stream gated residual";
            }
            if (layer.OutputScale is not null)
            {
                return $"layer {l}: an output scale beside a multi-stream gated residual";
            }
            if (layer.Ffn?.Routed?.Hybrid is not null)
            {
                return $"layer {l}: experts beside a dense FFN in a multi-stream stack";
            }
        }
        return null;
    }
}
