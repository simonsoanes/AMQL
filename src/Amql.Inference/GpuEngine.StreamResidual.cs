using System.Runtime.InteropServices;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// A multi-stream residual with static gates (<see cref="StreamResidualLayerOp"/>)
/// on the engine's visit path, with the operators that occur under one: op for op
/// what <see cref="GenericRuntime"/> runs on the CPU (GenericRuntime.StreamResidual.cs).
/// Such a plan is layer-major on the CPU (<see cref="ComponentOpPlan.RunsByVisit"/>
/// is false); here it takes the visit path (<see cref="TakesVisitPath"/>), each
/// layer visited once, for that path's sequences, steps, batches and marks.
/// <para>
/// The residual is one buffer of [rows x streams x hidden] a chunk, written in
/// place by every site. Existing kernels do the projections, norms, stream
/// repeat, routing, causal convolution and the attention over a row's chosen
/// keys (<c>amqe_block_attention</c>, a block being one key);
/// <c>native/amql_cuda/amql_streams.cu</c> has the rest.
/// </para>
/// <para>
/// A sequence owns, per cache slot: keys and values by position and, for an
/// indexed layer, the indexer's keys by position; for a delta-steps layer the
/// convolution's history and the rule's state, both carried state its marks
/// copy. An indexed layer's rows are f32 whatever cache format is asked for,
/// which is what the block kernel reads on this path.
/// </para>
/// </summary>
public sealed partial class GpuEngine
{
    /// <summary>Whether the device engine runs this plan on its visit path: one that runs by visit
    /// everywhere, or a multi-stream residual with static gates, which only that path has.</summary>
    internal static bool TakesVisitPath(ComponentOpPlan plan) => plan.RunsByVisit || HasStaticStreams(plan) || plan.StreamMix is not null;

    private static bool HasStaticStreams(ComponentOpPlan plan) =>
        plan.FinalRead is not null || plan.Layers.Any(l => l.StreamResidual is not null);

    // Rows whose keys are chosen and attended in one go, and rows whose experts run in one go: both bound scratch.
    private const int IndexRows = 64, ExpertRows = 128;

    // Floats of indexer scores a chunk's scratch holds: a row a visible key, so also the longest indexed sequence.
    private const long IndexScoreFloats = 1L << 24;

    private readonly record struct StreamNorm(IntPtr W, IntPtr B, float Off, float Eps, int Kind);

    private sealed class StreamSiteDevice
    {
        public IntPtr Read, Write, Keep;   // [streams]: sigmoid(read), 2·sigmoid(write), the retention factor (zero: 1)
        public StreamNorm Norm;
    }

    private sealed class StreamLayerDevice
    {
        public required StreamSiteDevice Mixer { get; init; }
        public StreamSiteDevice? Ffn, ExpertRead;

        // Linear attention with several delta-rule steps.
        public LinearAttentionOp? Delta;
        public DepthMat DQkv, DGate, DStrength, DDecay, DOut;
        public IntPtr DConv, DRate, DBias, DNorm;

        // The token indexer of a softmax layer.
        public TokenIndexerOp? Indexer;
        public DepthMat IxQ, IxK, IxW;
        public StreamNorm IxQNorm, IxKNorm;

        // A dense FFN, or the always-on expert beside routed ones.
        public DepthMat? Up, Down;
        public float Clamp;

        public StreamLatentExpertsOp? Experts;
        public DepthMat Router, LatentDown, LatentUp;
        public IntPtr SelectionBias;
        public StreamNorm LatentNorm;
        public ExpertBank? ExpertUp, ExpertDown;   // on the device, in host memory or on disk
    }

    private sealed class StreamScratch
    {
        public IntPtr X, ExpertIn, Qkv, Z, Beta, A, O, Wide;
        public IntPtr IxIn, IxQ, IxK, IxW, Scores, Sel, Part;
        public IntPtr Latent, Mixed, Logits, Idx, Wt, Hidden;
    }

    /// <summary>Why the visit path cannot run this plan of static-gated streams, or null when it can.</summary>
    private static string? StreamUnsupported(ComponentOpPlan plan)
    {
        if (plan.FinalRead is not { } final || plan.FinalMixer is not null || plan.Layers.Any(l => l.StreamResidual is null))
        {
            return "a multi-stream residual with static gates on some layers only";
        }
        if (plan.RunsByVisit || plan.Diffusion is not null || plan.ResidualScale != 1.0)
        {
            return "a multi-stream residual with static gates beside a loop, a block residual, a residual scale or masked diffusion";
        }
        if (plan.Embedding is not { } embed || plan.Output is not { } output)
        {
            return "no embedding or output head";
        }
        if (embed.Scale is not null || embed.Norm is not null)
        {
            return "an embedding scale or norm before a multi-stream residual";
        }
        if (output.HiddenSize != plan.HiddenSize || embed.HiddenSize != plan.HiddenSize || final.HiddenSize != plan.HiddenSize || plan.HiddenSize % 8 != 0)
        {
            return $"a head, embedding or final read whose width is not the residual's {plan.HiddenSize}, a multiple of 8";
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            if (StreamLayerRefusal(plan.Layers[l]) is { } why)
            {
                return $"layer {l} of a multi-stream residual: {why}";
            }
        }
        return null;
    }

    private static string? StreamLayerRefusal(LayerPlan layer)
    {
        if (layer.Attention is { } attn)
        {
            if (attn.Position is not PositionNone || !attn.Causal || attn.Window is not null || attn.IsConditioned || attn.OutputGate || attn.VFromK ||
                attn.HeadGate is not null || attn.Indexer is not null || attn.QNorm is not null || attn.KNorm is not null ||
                attn.ParameterFreeQkNorm.Q || attn.ParameterFreeQkNorm.K || attn.ParameterFreeQkNorm.V || attn.LogitSoftcapping is not null ||
                attn.QBias is not null || attn.KBias is not null || attn.VBias is not null || attn.OBias is not null)
            {
                return "softmax attention other than plain causal attention without positions";
            }
            if (attn.TokenIndexer is not null ? attn.HeadDim is < 8 or (> 256 and not 512) || attn.HeadDim % 8 != 0 : attn.HeadDim > 128 || attn.HeadDim % 4 != 0)
            {
                return $"attention head dim {attn.HeadDim} (up to 128, or 256 where a token indexer selects the keys)";
            }
            if (attn.NumQHeads % attn.NumKvHeads != 0)
            {
                return $"{attn.NumQHeads} query heads over {attn.NumKvHeads} key heads";
            }
        }
        else if (layer.LinearAttention is { } lin)
        {
            if (!lin.GateBeforeNorm || lin.SigmoidGate)
            {
                return "linear attention that norms before its gate, or gates by a sigmoid";
            }
            if (lin.ConvKernel is < 1 or > 16 || lin.HeadVDim > 1024 || lin.NumVHeads % lin.NumKHeads != 0)
            {
                return $"linear attention with a kernel of {lin.ConvKernel}, value heads of {lin.HeadVDim} or {lin.NumVHeads} value heads over {lin.NumKHeads} key heads";
            }
        }
        else
        {
            return "no softmax or linear attention";
        }
        if (layer.Ffn?.Routed is not null)
        {
            return "routed experts at hidden width";
        }
        if (layer.Ffn?.Dense is { } dense && DenseRefusal(dense) is { } why)
        {
            return why;
        }
        if (layer.StreamResidual!.LatentExperts is { } ex)
        {
            if (ex.NumExperts > 512 || ex.TopK > 32 || ex.RoutingPolicy != ExpertRoutingPolicy.SigmoidNormalisedOverSelected)
            {
                return $"{ex.NumExperts} latent experts, top {ex.TopK}, routed by {ex.RoutingPolicy} (up to 512, top 32, by normalised sigmoid scores)";
            }
            if (ex.Activation != Activation.ClampedReluSquared || ex.LatentSize % 8 != 0 || ex.IntermediateSize % 8 != 0)
            {
                return $"latent experts with activation {ex.Activation}, {ex.IntermediateSize} wide over {ex.LatentSize} (a clamped squared ReLU, multiples of 8)";
            }
            if (ex.Shared is { } shared && DenseRefusal(shared) is { } sharedWhy)
            {
                return sharedWhy;
            }
        }
        return null;
    }

    private static string? DenseRefusal(DenseFfnOp dense) =>
        dense.Activation != Activation.ClampedReluSquared || dense.IsGated ? $"an FFN with activation {dense.Activation}{(dense.IsGated ? ", gated" : "")}"
        : dense.UpBias is not null || dense.DownBias is not null || dense.GateBias is not null ? "an FFN with a bias"
        : dense.IntermediateSize % 8 != 0 ? $"an FFN {dense.IntermediateSize} wide (a multiple of 8)" : null;

    // ── upload ────────────────────────────────────────────────────────────────

    private StreamNorm StreamNormOf(WeightLoader weights, NormOp norm)
    {
        var (w, b, off, eps, kind) = Norm(weights, norm);
        return new StreamNorm(w, b, off, eps, kind);
    }

    private StreamSiteDevice UploadStreamSite(WeightLoader weights, StreamSiteOp op)
    {
        // The gates as the CPU path makes them: f64, then f32.
        IntPtr Gates(OperandRef logits, Func<float, double> gate) =>
            UploadFloats(weights.Vector(logits, op.Streams).Take(op.Streams).Select(v => (float)gate(v)).ToArray());
        return new StreamSiteDevice
        {
            Read = Gates(op.ReadLogit, v => 1.0 / (1.0 + Math.Exp(-v))),
            Write = op.WriteLogit is { } write ? Gates(write, v => 2.0 / (1.0 + Math.Exp(-v))) : IntPtr.Zero,
            Keep = op.RetentionLogit is { } keep ? Gates(keep, v => 1.0 - op.MaxForget / (1.0 + Math.Exp(v))) : IntPtr.Zero,
            Norm = StreamNormOf(weights, op.Norm),
        };
    }

    private DepthLayer UploadStreamLayer(WeightLoader weights, LayerPlan lp)
    {
        int d = _hidden;
        var op = lp.StreamResidual!;
        var S = new StreamLayerDevice
        {
            Mixer = UploadStreamSite(weights, op.Mixer),
            Ffn = op.Ffn is { } ffnSite ? UploadStreamSite(weights, ffnSite) : null,
            ExpertRead = op.ExpertRead is { } read ? UploadStreamSite(weights, read) : null,
        };
        var L = new DepthLayer { Plan = lp, Stream = S, QkClip = float.PositiveInfinity, RelClip = float.PositiveInfinity };
        if (lp.Attention is { } attn)
        {
            L.Heads = attn.NumQHeads;
            L.KvHeads = attn.NumKvHeads;
            L.HeadDim = attn.HeadDim;
            L.Scale = (float)attn.ScoreScale;
            L.VEps = (float)attn.ParameterFreeQkNormEps;
            L.Wq = DepthMatrix(weights, attn.QProj, attn.QDim, d);
            L.Wk = DepthMatrix(weights, attn.KProj, attn.KvDim, d);
            L.Wv = DepthMatrix(weights, attn.VProj, attn.KvDim, d);
            L.Wo = DepthMatrix(weights, attn.OProj, d, attn.QDim);
            if (attn.TokenIndexer is { } ix)
            {
                S.Indexer = ix;
                S.IxQ = DepthMatrix(weights, ix.Q, ix.Heads * ix.HeadDim, d);
                S.IxK = DepthMatrix(weights, ix.K, ix.HeadDim, d);
                S.IxW = DepthMatrix(weights, ix.HeadWeights, ix.Heads, d);
                S.IxQNorm = StreamNormOf(weights, ix.QInputNorm);
                S.IxKNorm = StreamNormOf(weights, ix.KNorm);
            }
        }
        else
        {
            var lin = lp.LinearAttention!;
            S.Delta = lin;
            S.DQkv = DepthMatrix(weights, lin.InProjQkv, lin.ConvDim, d);
            S.DGate = DepthMatrix(weights, lin.InProjZ, lin.ValueDim, d);
            S.DStrength = DepthMatrix(weights, lin.InProjB, lin.NumVHeads * lin.DeltaSteps, d);
            S.DDecay = DepthMatrix(weights, lin.InProjA, lin.NumVHeads, d);
            S.DOut = DepthMatrix(weights, lin.OutProj, d, lin.ValueDim);
            S.DConv = Vector(weights, lin.Conv1d, lin.ConvDim * lin.ConvKernel);
            S.DRate = Vector(weights, lin.ALog, lin.NumVHeads);
            S.DBias = Vector(weights, lin.DtBias, lin.NumVHeads);
            S.DNorm = Vector(weights, lin.NormWeight, lin.ValueDim);
        }
        if ((op.LatentExperts is { } e ? e.Shared : lp.Ffn?.Dense) is { } dense)
        {
            S.Up = DepthMatrix(weights, dense.Up, dense.IntermediateSize, d);
            S.Down = DepthMatrix(weights, dense.Down, d, dense.IntermediateSize);
            S.Clamp = (float)dense.ActivationClamp!.Value;
        }
        if (op.LatentExperts is { } ex)
        {
            S.Experts = ex;
            S.Router = DepthMatrix(weights, ex.Router, ex.NumExperts, d);
            S.SelectionBias = ex.SelectionBias is { } bias ? Vector(weights, bias, ex.NumExperts) : IntPtr.Zero;
            S.LatentDown = DepthMatrix(weights, ex.LatentDown, ex.LatentSize, d);
            S.LatentUp = DepthMatrix(weights, ex.LatentUp, d, ex.LatentSize);
            S.LatentNorm = StreamNormOf(weights, ex.LatentNorm);
            S.ExpertUp = LatentExpertStack(weights, ex.Up, true, ex.NumExperts, ex.IntermediateSize, ex.LatentSize);
            S.ExpertDown = LatentExpertStack(weights, ex.Down, false, ex.NumExperts, ex.LatentSize, ex.IntermediateSize);
        }
        return L;
    }

    /// <summary>A stack of experts in one tensor as stored: MXFP4 (FP4 elements, an E8M0 exponent per 32) or plain;
    /// placed once every other weight is (GpuEngine.HostExperts.cs).</summary>
    private ExpertBank LatentExpertStack(WeightLoader weights, PackedOperand operand, bool up, int experts, int rows, int cols)
    {
        var store = weights.Store;
        var e = operand.Elements;
        var dtype = store.DtypeOf(e.ObjectId, e.TensorName);
        long elements = (long)experts * rows * cols;
        Action<long, IntPtr, int> Reader(OperandRef r) => store.MappedReader(r.ObjectId, r.TensorName);
        if (dtype == Dtype.FP4 && operand.Amax is null && operand.Denominator is null && operand.Scale is { } scale)
        {
            if (cols % 32 != 0 || store.DtypeOf(scale.ObjectId, scale.TensorName) is not (Dtype.U8 or Dtype.F8_E8M0) ||
                store.StoredLength(scale.ObjectId, scale.TensorName) != (long)experts * rows * cols / 32 ||
                store.StoredLength(e.ObjectId, e.TensorName) != (long)experts * rows * cols / 2)
            {
                throw new ContainerException($"{e.TensorName}: MXFP4 needs rows of whole blocks of 32 and an E8M0 exponent for each");
            }
            return PendExperts(new ExpertBank
            {
                Experts = experts, Bytes = elements / 2 + elements / 32,
                Build = () => new DeviceMatrix { Ptr = UploadStored(store, e), Scales = UploadStored(store, scale), Type = MXFP4, Rows = experts * rows, Cols = cols },
                Stored = new StoredExperts(new DeviceMatrix { Ptr = IntPtr.Zero, Type = MXFP4, Rows = experts * rows, Cols = cols, Scales = IntPtr.Zero },
                    Reader(e), elements / 2 / experts, Reader(scale), elements / 32 / experts),
            }, up, weights, e, rows, cols);
        }
        if (dtype is Dtype.FP4 or Dtype.F8_E4M3)
        {
            throw new InvalidOperationException($"{e.TensorName}: experts in one tensor stored {dtype.Label()} other than MXFP4 have no device kernel");
        }
        int type = dtype == Dtype.BF16 ? BF16 : F32;   // anything else is widened to f32 as it loads
        long bytes = elements * (type == BF16 ? 2 : 4);
        return PendExperts(new ExpertBank
        {
            Experts = experts, Bytes = bytes,
            Build = () =>
            {
                var plain = DepthExpertStack(weights, operand, experts, rows, cols);
                return new DeviceMatrix { Ptr = plain.W, Type = plain.Type, Rows = experts * rows, Cols = cols };
            },
            Stored = dtype is Dtype.BF16 or Dtype.F32
                ? new StoredExperts(new DeviceMatrix { Ptr = IntPtr.Zero, Type = type, Rows = experts * rows, Cols = cols }, Reader(e), bytes / experts, null, 0)
                : null,
        }, up, weights, e, rows, cols);
    }

    private StreamScratch? NewStreamScratch(long rows, Func<long, IntPtr> alloc)
    {
        var vd = _visits!;
        if (vd.StreamRead is null)
        {
            return null;
        }
        var layers = vd.Layers.Select(l => (Device: l, Stream: l.Stream!)).ToArray();
        long Most(Func<StreamLayerDevice, long> of) => layers.Max(l => of(l.Stream));
        long d = _hidden;
        var deltas = Most(s => s.Delta is null ? 0 : 1) > 0;
        long heads = Most(s => s.Delta?.NumVHeads ?? 0), indexed = Most(s => s.Indexer is null ? 0 : 1);
        return new StreamScratch
        {
            X = alloc(rows * _plan.ResidualWidth * 4),
            ExpertIn = alloc(Most(s => s.Experts is null ? 0 : rows * d * 4)),
            Qkv = alloc(rows * Most(s => s.Delta?.ConvDim ?? 0) * 4),
            Z = alloc(rows * Most(s => s.Delta?.ValueDim ?? 0) * 4),
            Beta = alloc(rows * Most(s => s.Delta is { } o ? o.NumVHeads * (long)o.DeltaSteps : 0) * 4),
            A = alloc(deltas ? rows * heads * 4 : 0),
            O = alloc(rows * Most(s => s.Delta?.ValueDim ?? 0) * 4),
            Wide = alloc(rows * Most(s => s.Up?.Rows ?? 0) * 4),
            IxIn = alloc(indexed * rows * d * 4),
            IxQ = alloc(rows * Most(s => s.Indexer is { } i ? i.Heads * (long)i.HeadDim : 0) * 4),
            IxK = alloc(rows * Most(s => s.Indexer?.HeadDim ?? 0) * 4),
            IxW = alloc(rows * Most(s => s.Indexer?.Heads ?? 0) * 4),
            Scores = alloc(indexed * IndexScoreFloats * 4),
            Sel = alloc(IndexRows * Most(s => s.Indexer?.TopK ?? 0) * 4),
            Part = alloc(layers.Max(l => l.Stream.Indexer is { } i
                ? IndexNative.amqe_block_attention_part(IndexRows, l.Device.Heads, l.Device.HeadDim, i.TopK, 1) : 0) * 4),
            Latent = alloc(rows * Most(s => s.Experts?.LatentSize ?? 0) * 4),
            Mixed = alloc(rows * Most(s => s.Experts?.LatentSize ?? 0) * 4),
            Logits = alloc(rows * Most(s => s.Experts?.NumExperts ?? 0) * 4),
            Idx = alloc(rows * Most(s => s.Experts?.TopK ?? 0) * 4),
            Wt = alloc(rows * Most(s => s.Experts?.TopK ?? 0) * 4),
            Hidden = alloc(ExpertRows * Most(s => s.Experts is { } x ? x.TopK * (long)x.IntermediateSize : 0) * 4),
        };
    }

    // ── a sequence's state ────────────────────────────────────────────────────

    /// <summary>A slot's state beside its keys and values: a delta-steps layer's carried state, an indexed layer's keys by position.</summary>
    private void AllocStreamSlot(DepthSequence s, DepthSlot slot, DepthLayer L)
    {
        if (L.Stream?.Delta is { } delta)
        {
            slot.DeltaHistBytes = 4L * delta.ConvDim * Math.Max(1, delta.ConvKernel - 1);
            slot.DeltaStateBytes = 4L * delta.NumVHeads * delta.HeadKDim * delta.HeadVDim;
            slot.DeltaHist = SeqCarried(s, slot.DeltaHistBytes);
            slot.DeltaState = SeqCarried(s, slot.DeltaStateBytes);
        }
        if (L.Stream?.Indexer is { } ix)
        {
            slot.IndexKeys = SeqAlloc(s, (long)slot.Kv.Cap * ix.HeadDim * 4);
        }
    }

    /// <summary>An indexed slot's keys moved with its cache rows to <paramref name="rows"/> (the stream is waited for by the caller).</summary>
    private void GrowIndexKeys(DepthSequence s, DepthSlot slot, DepthLayer L, int rows, long position)
    {
        if (L.Stream?.Indexer is not { } ix)
        {
            return;
        }
        long row = ix.HeadDim * 4L;
        var old = slot.IndexKeys;
        var grown = SeqAlloc(s, rows * row);
        long bytes = Math.Min(position, slot.Kv.Cap) * row;
        if (bytes > 0)
        {
            Check(Native.amqe_copy_async(_engine, grown, old, (nuint)bytes, 3), "grow");
        }
        Check(Native.amqe_sync(_engine), "grow");
        SeqFree(s, old);
        s.Bytes -= slot.Kv.Cap * row;
        slot.IndexKeys = grown;
    }

    // ── a forward pass ────────────────────────────────────────────────────────

    /// <summary>The read of a site: the gated sum of the streams, normed.</summary>
    private void StreamReadInto(IntPtr x, StreamSiteDevice site, IntPtr output, int T)
    {
        Check(StreamNative.amqe_stream_read(_engine, x, T, _plan.ResidualStreams, _hidden, site.Read, output), "stream read");
        StreamNormInPlace(output, site.Norm, T, _hidden);
    }

    private void StreamNormInPlace(IntPtr x, in StreamNorm n, int T, int width) =>
        Check(Native.amqe_norm(_engine, x, width, x, width, T, width, n.W, n.Off, n.B, n.Eps, n.Kind), "norm");

    private void StreamWriteFrom(IntPtr x, StreamSiteDevice site, IntPtr branch, int T) =>
        Check(StreamNative.amqe_stream_write(_engine, x, T, _plan.ResidualStreams, _hidden, branch, site.Write, site.Keep), "stream write");

    /// <summary>One layer for T rows, over the streams at <paramref name="x"/> in place. Mirrors GenericRuntime.RunStreamLayer.</summary>
    private IntPtr StreamVisit(DepthLayer L, DepthSlot slot, IntPtr x, int T, int position, int visitIndex)
    {
        var w = _visits!.W;
        var sc = w.S!;
        var S = L.Stream!;
        if (S.ExpertRead is { } expertRead)
        {
            StreamReadInto(x, expertRead, sc.ExpertIn, T);   // the streams as the layer receives them
        }
        StreamReadInto(x, S.Mixer, w.Nq, T);
        if (S.Delta is { } delta)
        {
            StreamDelta(S, delta, slot, w.Nq, w.Attn, T, visitIndex);
        }
        else
        {
            StreamAttention(L, slot, w.Nq, w.Attn, T, position, visitIndex);
        }
        StreamWriteFrom(x, S.Mixer, w.Attn, T);
        if (S.Ffn is { } ffn)
        {
            StreamReadInto(x, ffn, w.FfnIn, T);
            if (S.Experts is { } experts)
            {
                StreamExperts(S, experts, S.ExpertRead is null ? w.FfnIn : sc.ExpertIn, w.FfnGated, T);
                if (S.Up is not null)
                {
                    StreamDense(S, w.FfnIn, w.Res, T);
                    Affine(w.FfnGated, IntPtr.Zero, IntPtr.Zero, w.Res, IntPtr.Zero, w.FfnGated, T, _hidden);
                }
            }
            else
            {
                StreamDense(S, w.FfnIn, w.FfnGated, T);
            }
            StreamWriteFrom(x, ffn, w.FfnGated, T);
        }
        return x;
    }

    private void StreamDense(StreamLayerDevice S, IntPtr x, IntPtr output, int T)
    {
        var up = S.Up!.Value;
        IntPtr wide = _visits!.W.S!.Wide;
        Proj(T, (up, x, wide));
        Check(StreamNative.amqe_clamped_relu_squared(_engine, wide, (long)T * up.Rows, S.Clamp), "clamped relu squared");
        Proj(T, (S.Down!.Value, wide, output));
    }

    /// <summary>The delta rule over a fused [q | k x steps | v x steps] projection, head-major.</summary>
    private void StreamDelta(StreamLayerDevice S, LinearAttentionOp op, DepthSlot slot, IntPtr x, IntPtr output, int T, int visitIndex)
    {
        var sc = _visits!.W.S!;
        int heads = op.NumVHeads, m = op.DeltaSteps, conv = op.ConvDim, kw = op.KeyDim, vw = op.ValueDim;
        Proj(T, (S.DQkv, x, sc.Qkv), (S.DGate, x, sc.Z), (S.DStrength, x, sc.Beta), (S.DDecay, x, sc.A));
        Check(BranchNative.amqe_causal_conv_silu(_engine, sc.Qkv, conv, T, conv, S.DConv, op.ConvKernel, slot.DeltaHist, sc.Qkv, conv), "delta conv");
        Check(BranchNative.amqe_decay_gates(_engine, sc.A, heads, sc.Beta, m * heads, T, heads, m * heads, S.DRate, S.DBias,
            sc.A, heads, sc.Beta, m * heads), "decay and write strength");
        Check(DeltaStepsNative.amqe_delta_steps(_engine, sc.Qkv, conv, At(sc.Qkv, kw), conv, At(sc.Qkv, kw + (long)m * kw), conv,
            sc.A, heads, sc.Beta, m * heads, T, m, op.NumKHeads, heads, op.HeadKDim, op.HeadVDim, 1, 0, slot.DeltaState, IntPtr.Zero, sc.O, vw), "delta steps");
        Check(DeltaStepsNative.amqe_gated_group_norm(_engine, sc.O, vw, sc.Z, vw, T, vw, op.HeadVDim, S.DNorm, (float)op.NormEps, sc.O, vw),
            "gated group norm");
        TapMixerInput(visitIndex, sc.O, vw, T);
        Proj(T, (S.DOut, sc.O, output));
    }

    private void StreamAttention(DepthLayer L, DepthSlot slot, IntPtr x, IntPtr output, int T, int position, int visitIndex)
    {
        var w = _visits!.W;
        IntPtr pos = At(w.Tokens, w.Rows);
        Proj(T, (L.Wq, x, w.Q), (L.Wk, x, w.K), (L.Wv, x, w.V));
        if (L.Stream!.Indexer is { } ix)
        {
            IndexedAttention(L, L.Stream, ix, slot, x, pos, T, position);
        }
        else
        {
            PlainAttention(L, slot, pos, T);
        }
        TapMixerInput(visitIndex, w.Tmp, L.Wo.Cols, T);
        Proj(T, (L.Wo, w.Tmp, output));
    }

    /// <summary>Attention over the keys the layer's indexer picks for each row (every visible key while there are
    /// no more than it keeps), from w.Q over this slot's f32 rows into w.Tmp.</summary>
    private void IndexedAttention(DepthLayer L, StreamLayerDevice S, TokenIndexerOp ix, DepthSlot slot, IntPtr x, IntPtr pos, int T, int position)
    {
        var w = _visits!.W;
        var sc = w.S!;
        int hd = ix.HeadDim, qw = ix.Heads * hd, d = _hidden;
        Check(StreamNative.amqe_rows_put(_engine, w.K, T, slot.C, slot.Kv.K, pos), "keys");
        Check(StreamNative.amqe_rows_put(_engine, w.V, T, slot.C, slot.Kv.V, pos), "values");
        var qn = S.IxQNorm;
        Check(Native.amqe_norm(_engine, x, d, sc.IxIn, d, T, d, qn.W, qn.Off, qn.B, qn.Eps, qn.Kind), "indexer query norm");
        Proj(T, (S.IxQ, sc.IxIn, sc.IxQ), (S.IxK, x, sc.IxK), (S.IxW, x, sc.IxW));
        StreamNormInPlace(sc.IxK, S.IxKNorm, T, hd);
        Check(StreamNative.amqe_rows_put(_engine, sc.IxK, T, hd, slot.IndexKeys, pos), "indexer keys");
        // A step's graph is replayed at every position its slot holds, so its scores span the slot.
        long span = T == 1 ? slot.Kv.Cap : (long)position + T;
        if (span > IndexScoreFloats)
        {
            throw new InvalidOperationException($"a token indexer over {span} positions (the engine's scratch takes {IndexScoreFloats})");
        }
        int group = (int)Math.Min(IndexRows, IndexScoreFloats / span);
        float scale = (float)(1.0 / Math.Sqrt(hd) / Math.Sqrt(ix.Heads));
        for (int r0 = 0; r0 < T; r0 += group)
        {
            int n = Math.Min(group, T - r0);
            Check(StreamNative.amqe_token_select(_engine, At(sc.IxQ, (long)r0 * qw), qw, At(sc.IxW, (long)r0 * ix.Heads), ix.Heads, ix.Heads, hd,
                slot.IndexKeys, pos, r0, n, ix.TopK, scale, sc.Scores, span, sc.Sel), "token select");
            long at = (long)r0 * L.Heads * L.HeadDim;
            Check(IndexNative.amqe_block_attention(_engine, At(w.Q, at), slot.Kv.K, slot.Kv.V, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, At(w.Tmp, at),
                pos, IntPtr.Zero, r0, n, L.Heads, L.KvHeads, L.HeadDim, L.Scale, 0f, sc.Sel, ix.TopK, 1, sc.Part), "attention over selected keys");
        }
    }

    private void StreamExperts(StreamLayerDevice S, StreamLatentExpertsOp op, IntPtr x, IntPtr output, int T)
    {
        var sc = _visits!.W.S!;
        int latent = op.LatentSize, k = op.TopK;
        Proj(T, (S.Router, x, sc.Logits), (S.LatentDown, x, sc.Latent));
        Check(StreamNative.amqe_route_sigmoid_selected(_engine, sc.Logits, S.SelectionBias, op.NumExperts, k, (float)op.RouteScale, sc.Idx, sc.Wt, T), "routing");
        // Experts off the device are brought there first (GpuEngine.HostExperts.cs): idx then names their places.
        var (up, down, idx) = ExpertOperands(S.ExpertUp!, S.ExpertDown!, sc.Idx, k, T);
        for (int r0 = 0; r0 < T; r0 += ExpertRows)
        {
            int n = Math.Min(ExpertRows, T - r0);
            Check(StreamNative.amqe_latent_experts(_engine, At(sc.Latent, (long)r0 * latent), latent, n, At(idx, (long)r0 * k), At(sc.Wt, (long)r0 * k), k,
                up.Ptr, up.Scales, up.Type, down.Ptr, down.Scales, down.Type,
                op.IntermediateSize, latent, (float)op.ActivationClamp!.Value, sc.Hidden, At(sc.Mixed, (long)r0 * latent), latent), "latent experts");
        }
        StreamNormInPlace(sc.Mixed, S.LatentNorm, T, latent);
        Proj(T, (S.LatentUp, sc.Mixed, output));
    }

    private static class StreamNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)] public static extern int amqe_repeat_streams(IntPtr e, IntPtr x, IntPtr output, int rows, int streams, int hidden);
        [DllImport(Lib)] public static extern int amqe_stream_read(IntPtr e, IntPtr x, int rows, int streams, int hidden, IntPtr coef, IntPtr output);
        [DllImport(Lib)] public static extern int amqe_stream_write(IntPtr e, IntPtr x, int rows, int streams, int hidden, IntPtr branch, IntPtr write, IntPtr keep);
        [DllImport(Lib)] public static extern int amqe_clamped_relu_squared(IntPtr e, IntPtr x, long n, float clamp);
        [DllImport(Lib)] public static extern int amqe_rows_put(IntPtr e, IntPtr x, int rows, int cols, IntPtr dst, IntPtr pos);
        [DllImport(Lib)] public static extern int amqe_token_select(IntPtr e, IntPtr q, int ldq, IntPtr w, int ldw, int heads, int d,
            IntPtr keys, IntPtr pos, int row0, int rows, int topK, float wScale, IntPtr scores, long ldScores, IntPtr sel);
        [DllImport(Lib)] public static extern int amqe_route_sigmoid_selected(IntPtr e, IntPtr logits, IntPtr bias, int experts, int topK,
            float routeScale, IntPtr idx, IntPtr wt, int rows);
        [DllImport(Lib)] public static extern int amqe_latent_experts(IntPtr e, IntPtr z, int ldz, int rows, IntPtr idx, IntPtr wts, int topK,
            IntPtr up, IntPtr upScales, int upType, IntPtr down, IntPtr downScales, int downType,
            int inter, int latent, float clamp, IntPtr hidden, IntPtr output, int ldo);
    }
}
