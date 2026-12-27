using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Single-branch layers and the state loop with pass conditioning on the
/// engine's visit path (<see cref="BranchLayerOp"/>, <see cref="StateLoopOp"/>):
/// op for op what <see cref="GenericRuntime"/> runs on the CPU
/// (GenericRuntime.Branches.cs), over the visit path's projections, norms,
/// position-free attention and cache slots, the elementwise kernels of
/// <c>native/amql_cuda/amql_branch.cu</c> and the delta-steps kernels of
/// <c>native/amql_cuda/amql_streams.cu</c>.
/// <para>
/// The conditioning is constant for a pass count, so it is worked out on the
/// host when the engine is built and uploaded as vectors: per layer and pass
/// vector the scale (1 + S·c), shift, adapter gate and branch gate (1 + G·c);
/// for the loop the re-entry scale, shift and input mix, and the exit gate with
/// its first-pass 1 added. A sequence owns every state: keys and values, a
/// delta layer's convolution history and state, per cache slot; the loop's
/// carried state lives in the chunk's rows, like the residual.
/// </para>
/// </summary>
public sealed partial class GpuEngine
{
    /// <summary>A single-branch layer's device side beside the visit path's own fields.</summary>
    private sealed class BranchDevice
    {
        public bool Attention;
        public DepthMat? Up, Down;
        public Activation Activation;
        public DeltaStepsOp? Delta;
        public DepthMat DGate, DValue, DKey, DQuery, DStrength, DDecay, DOut;
        public IntPtr DConv, DRate, DBias, DNorm;

        // Pass conditioning, [vectors][width] each; zero when the layer has none.
        public IntPtr Scale, Shift, Gate, AdapterGate;
        public DepthMat? AdapterDown, AdapterUp;
        public int AdapterRank;
    }

    private sealed class StateLoopDevice
    {
        public required StateLoopOp Op { get; init; }
        public IntPtr EntryNorm, EntryScale, EntryShift, EntryMix, ExitGate, UpdateBias, UpdateGain;
        public float EntryEps;
        public DepthMat Update;
    }

    /// <summary>A chunk's scratch for branch layers.</summary>
    private sealed class BranchScratch
    {
        public IntPtr Wide, Rank, Up, Z, V, K, Q, Beta, A, O, P;
        public IntPtr[] PassIn = [], Entry = [], State = [];
    }

    /// <summary>Why the visit path cannot run this plan of single-branch layers, or null when it can.</summary>
    private static string? BranchUnsupported(ComponentOpPlan plan)
    {
        if (GenericRuntime.BranchPathRefusal(plan) is { } refusal)
        {
            return refusal;
        }
        if (plan.Embedding!.Scale is not null || plan.Embedding.Norm is not null)
        {
            return "an embedding scale or norm before single-branch layers";
        }
        if (plan.Output!.HiddenSize != plan.HiddenSize || plan.Embedding.HiddenSize != plan.HiddenSize || plan.Output.LogitSoftcapping is not null)
        {
            return "head width differs from the residual, or a logit softcap";
        }
        if (plan.FinalNorm!.WeightOffset != 0f)
        {
            return "a final norm with a weight offset";
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var layer = plan.Layers[l];
            if (layer.Branch!.Norm.WeightOffset != 0f)
            {
                return $"layer {l}: a norm with a weight offset";
            }
            if (layer.Attention is { } attn)
            {
                if (attn.HeadDim > 128 || attn.HeadDim % 4 != 0)
                {
                    return $"layer {l}: attention head dim {attn.HeadDim} (the visit path takes up to 128, a multiple of 4)";
                }
                if (attn.IsConditioned || attn.Window is not null || attn.KeyConv is not null || attn.ValueConv is not null ||
                    attn.Sink is not null || attn.RelativeBias is not null || attn.QueryChannelScale is not null ||
                    attn.QkClip is not null || attn.LogScaling is not null || attn.OutputGateProjection is not null ||
                    attn.ParameterFreeQkNorm.V)
                {
                    return $"layer {l}: conditioned attention in a single-branch layer";
                }
            }
            if (layer.Branch.DeltaSteps is { } delta && (delta.ConvKernel > 16 || delta.ValueDim > 1024))
            {
                return $"layer {l}: a delta-steps mixer with a kernel of {delta.ConvKernel} or value heads of {delta.ValueDim}";
            }
            if (layer.Ffn?.Dense is { } dense && dense.Activation is not (Activation.ReluSquared or Activation.Relu or Activation.Silu))
            {
                return $"layer {l}: a single-branch FFN with activation {dense.Activation}";
            }
        }
        return null;
    }

    /// <summary><c>W·c + b</c> for every pass vector, [vectors][width], with <paramref name="plus"/> added per vector.</summary>
    private static float[] HeadTable(WeightLoader weights, ConditionHead head, float[][] vectors, Func<int, float>? plus = null)
    {
        int cond = vectors[0].Length;
        var w = weights.Vector(head.Weight, head.Width * cond);
        var b = weights.Vector(head.Bias, head.Width);
        var table = new float[vectors.Length * head.Width];
        for (int v = 0; v < vectors.Length; v++)
        {
            float add = plus?.Invoke(v) ?? 0f;
            for (int i = 0; i < head.Width; i++)
            {
                double sum = 0;
                for (int j = 0; j < cond; j++)
                {
                    sum += (double)w[i * cond + j] * vectors[v][j];
                }
                // As the CPU path: the head in f32, then the constant.
                table[v * head.Width + i] = (float)(add + (double)((float)sum + b[i]));
            }
        }
        return table;
    }

    private float[][]? _branchVectors;

    private DepthLayer UploadBranchLayer(WeightLoader weights, LayerPlan lp)
    {
        int d = _hidden;
        var branch = lp.Branch!;
        var B = new BranchDevice();
        var L = new DepthLayer { Plan = lp, Branch = B };
        L.QNorm = L.KNorm = L.VNorm = L.FfnNorm = Vector(weights, branch.Norm.Weight, branch.Norm.Width);
        L.AttnEps = L.FfnEps = (float)branch.Norm.Eps;
        L.QkClip = L.RelClip = float.PositiveInfinity;
        if (lp.Attention is { } attn)
        {
            int hd = attn.HeadDim;
            B.Attention = true;
            L.Heads = attn.NumQHeads;
            L.KvHeads = attn.NumKvHeads;
            L.HeadDim = hd;
            L.Scale = Math.Abs(attn.ScoreScale - 1.0 / Math.Sqrt(hd)) < 1e-12 ? 1f / MathF.Sqrt(hd) : (float)attn.ScoreScale;
            L.VEps = (float)attn.ParameterFreeQkNormEps;
            L.Wq = DepthMatrix(weights, attn.QProj, attn.QDim, d);
            L.Wk = DepthMatrix(weights, attn.KProj, attn.KvDim, d);
            L.Wv = DepthMatrix(weights, attn.VProj, attn.KvDim, d);
            L.Wo = DepthMatrix(weights, attn.OProj, d, attn.QDim);
        }
        else if (branch.DeltaSteps is { } delta)
        {
            B.Delta = delta;
            B.DGate = DepthMatrix(weights, delta.Gate, delta.ValueWidth, d);
            B.DValue = DepthMatrix(weights, delta.Value, delta.Steps * delta.ValueWidth, d);
            B.DKey = DepthMatrix(weights, delta.Key, delta.Steps * delta.KeyWidth, d);
            B.DQuery = DepthMatrix(weights, delta.Query, delta.KeyWidth, d);
            B.DStrength = DepthMatrix(weights, delta.Strength, delta.Steps * delta.ValueHeads, d);
            B.DDecay = DepthMatrix(weights, delta.Decay, delta.ValueHeads, d);
            B.DOut = DepthMatrix(weights, delta.Out, d, delta.ValueWidth);
            B.DConv = Vector(weights, delta.Conv, delta.ConvChannels * delta.ConvKernel);
            B.DRate = Vector(weights, delta.DecayRate, delta.ValueHeads);
            B.DBias = Vector(weights, delta.DecayBias, delta.ValueHeads);
            B.DNorm = Vector(weights, delta.OutNorm, delta.ValueWidth);
        }
        else
        {
            var dense = lp.Ffn!.Dense!;
            B.Up = DepthMatrix(weights, dense.Up, dense.IntermediateSize, d);
            B.Down = DepthMatrix(weights, dense.Down, d, dense.IntermediateSize);
            B.Activation = dense.Activation;
        }
        if (branch.Modulation is { } mod)
        {
            var vectors = _branchVectors ??= GenericRuntime.PassVectors(_plan.StateLoop!, weights.Rows);
            B.Scale = UploadFloats(HeadTable(weights, mod.Scale, vectors, _ => 1f));
            B.Shift = UploadFloats(HeadTable(weights, mod.Shift, vectors));
            B.Gate = UploadFloats(HeadTable(weights, mod.Gate, vectors, _ => 1f));
            if (mod.AdapterDown is { } down)
            {
                B.AdapterRank = mod.AdapterRank;
                B.AdapterDown = DepthMatrix(weights, down, mod.AdapterRank, d);
                B.AdapterUp = DepthMatrix(weights, mod.AdapterUp!, d, mod.AdapterRank);
                B.AdapterGate = UploadFloats(HeadTable(weights, mod.AdapterGate!, vectors));
            }
        }
        return L;
    }

    private StateLoopDevice? UploadStateLoop(ComponentOpPlan plan, WeightLoader weights)
    {
        if (plan.StateLoop is not { } loop)
        {
            return null;
        }
        int d = _hidden;
        var vectors = _branchVectors ??= GenericRuntime.PassVectors(loop, weights.Rows);
        var gain = weights.Vector(loop.UpdateGain, d).Select(g => (float)(g > 20 ? g : Math.Log(1.0 + Math.Exp(g)))).ToArray();
        return new StateLoopDevice
        {
            Op = loop,
            EntryNorm = Vector(weights, loop.EntryNorm.Weight, d),
            EntryEps = (float)loop.EntryNorm.Eps,
            EntryScale = UploadFloats(HeadTable(weights, loop.EntryScale, vectors, _ => 1f)),
            EntryShift = UploadFloats(HeadTable(weights, loop.EntryShift, vectors)),
            EntryMix = loop.EntryInputMix is { } mix ? UploadFloats(HeadTable(weights, mix, vectors)) : IntPtr.Zero,
            ExitGate = UploadFloats(HeadTable(weights, loop.ExitGate, vectors, v => v == 0 ? 1f : 0f)),
            Update = DepthMatrix(weights, loop.Update, d, d),
            UpdateBias = Vector(weights, loop.UpdateBias, d),
            UpdateGain = UploadFloats(gain),
        };
    }

    /// <summary>The branch scratch's widths over the layers: (wide, rank, value, steps·value, steps·key, key, steps·heads, heads).</summary>
    private int[] BranchWidths()
    {
        var w = new int[8];
        foreach (var L in _visits!.Layers)
        {
            if (L.Branch is not { } B)
            {
                continue;
            }
            w[0] = Math.Max(w[0], B.Up?.Rows ?? 0);
            w[1] = Math.Max(w[1], B.AdapterRank);
            if (B.Delta is { } delta)
            {
                w[2] = Math.Max(w[2], delta.ValueWidth);
                w[3] = Math.Max(w[3], delta.Steps * delta.ValueWidth);
                w[4] = Math.Max(w[4], delta.Steps * delta.KeyWidth);
                w[5] = Math.Max(w[5], delta.KeyWidth);
                w[6] = Math.Max(w[6], delta.Steps * delta.ValueHeads);
                w[7] = Math.Max(w[7], delta.ValueHeads);
            }
        }
        return w;
    }

    private BranchScratch? NewBranchScratch(long rows, Func<long, IntPtr> alloc)
    {
        var vd = _visits!;
        if (vd.Layers.All(l => l.Branch is null))
        {
            return null;
        }
        int d = _hidden;
        var w = BranchWidths();
        int passes = vd.StateLoop?.Op.Passes ?? 0;
        return new BranchScratch
        {
            Wide = alloc(rows * w[0] * 4),
            Rank = alloc(rows * w[1] * 4),
            Up = alloc(rows * d * 4),
            Z = alloc(rows * w[2] * 4),
            V = alloc(rows * w[3] * 4),
            K = alloc(rows * w[4] * 4),
            Q = alloc(rows * w[5] * 4),
            Beta = alloc(rows * w[6] * 4),
            A = alloc(rows * w[7] * 4),
            O = alloc(rows * w[2] * 4),
            P = alloc(rows * d * 4),
            PassIn = Enumerable.Range(0, passes).Select(_ => alloc(rows * d * 4)).ToArray(),
            Entry = Enumerable.Range(0, passes).Select(_ => alloc(rows * d * 4)).ToArray(),
            State = Enumerable.Range(0, passes).Select(_ => alloc(rows * d * 4)).ToArray(),
        };
    }

    /// <summary>A delta-steps slot's own state: the convolution's history and the rule's state, zero at the start.</summary>
    private void AllocBranchSlot(DepthSequence s, DepthSlot slot, DepthLayer L)
    {
        if (L.Branch?.Delta is { } delta)
        {
            slot.DeltaHistBytes = 4L * delta.ConvChannels * Math.Max(1, delta.ConvKernel - 1);
            slot.DeltaStateBytes = 4L * delta.ValueHeads * delta.KeyDim * delta.ValueDim;
            slot.DeltaHist = SeqCarried(s, slot.DeltaHistBytes);
            slot.DeltaState = SeqCarried(s, slot.DeltaStateBytes);
        }
    }

    /// <summary>A sequence starting again: its recurrences' carried state (not written before it is read) back to zero.</summary>
    private void ZeroBranchState(DepthSequence s)
    {
        foreach (var slot in s.Slots)
        {
            if (slot.DeltaState != IntPtr.Zero)
            {
                Check(Native.amqe_memset(_engine, slot.DeltaHist, 0, (nuint)slot.DeltaHistBytes), "zero");
                Check(Native.amqe_memset(_engine, slot.DeltaState, 0, (nuint)slot.DeltaStateBytes), "zero");
            }
        }
    }

    private void Affine(IntPtr x, IntPtr a, IntPtr b, IntPtr y, IntPtr c, IntPtr output, int T, int d) =>
        Check(BranchNative.amqe_rows_affine(_engine, x, a, b, y, c, output, T, d), "rows affine");

    /// <summary>The pass vector a visit is conditioned on, or -1 for a layer before the loop.</summary>
    private static int PassVector(StateLoopOp? loop, LayerVisit visit) =>
        loop is null || visit.Layer < loop.Start ? -1 : visit.Layer < loop.End ? visit.Pass : loop.Passes - 1;

    /// <summary>What a pass of the loop starts from: the state and the loop's input, through the conditioned re-entry after the first.</summary>
    private void BranchLoopEntry(StateLoopDevice sl, DepthWalk walk, LayerVisit visit, int T)
    {
        var bs = _visits!.W.B!;
        int d = _hidden, pass = visit.Pass;
        if (pass == 0)
        {
            walk.LoopIn = walk.H;
            walk.State = walk.H;
        }
        walk.PassIn = bs.PassIn[pass];
        Affine(walk.State, IntPtr.Zero, IntPtr.Zero, walk.LoopIn, IntPtr.Zero, walk.PassIn, T, d);
        walk.H = walk.PassIn;
        if (pass > 0)
        {
            Norms(T, sl.EntryEps, (walk.PassIn, sl.EntryNorm, bs.Entry[pass]));
            Affine(bs.Entry[pass], At(sl.EntryScale, (long)pass * d), At(sl.EntryShift, (long)pass * d),
                sl.EntryMix == IntPtr.Zero ? IntPtr.Zero : walk.LoopIn, sl.EntryMix == IntPtr.Zero ? IntPtr.Zero : At(sl.EntryMix, (long)pass * d),
                bs.Entry[pass], T, d);
            walk.H = bs.Entry[pass];
        }
    }

    /// <summary>The end of a pass: the gated state update, blended in by the exit gate.</summary>
    private void BranchLoopExit(StateLoopDevice sl, DepthWalk walk, LayerVisit visit, int T)
    {
        var bs = _visits!.W.B!;
        int d = _hidden, pass = visit.Pass;
        Proj(T, (sl.Update, walk.PassIn, bs.P));
        Check(BranchNative.amqe_state_blend(_engine, walk.State, walk.H, bs.P, sl.UpdateBias, sl.UpdateGain,
            At(sl.ExitGate, (long)pass * d), bs.State[pass], T, d), "state update");
        walk.State = bs.State[pass];
        walk.H = walk.State;
    }

    /// <summary>One visit of a single-branch layer for T rows: the pre-norm, its
    /// conditioning, the branch, the (gated) residual join. Mirrors GenericRuntime.RunBranchLayer.</summary>
    private IntPtr BranchVisit(DepthLayer L, DepthSlot slot, IntPtr h, IntPtr output, int T, int vector, int visitIndex)
    {
        var vd = _visits!;
        var B = L.Branch!;
        var bs = vd.W.B!;
        int d = _hidden;
        IntPtr n = vd.W.Nq;
        Norms(T, L.AttnEps, (h, L.QNorm, n));
        bool conditioned = vector >= 0 && B.Scale != IntPtr.Zero;
        if (conditioned)
        {
            Affine(n, At(B.Scale, (long)vector * d), At(B.Shift, (long)vector * d), IntPtr.Zero, IntPtr.Zero, n, T, d);
            if (B.AdapterDown is { } down)
            {
                Proj(T, (down, n, bs.Rank));
                Affine(bs.Rank, At(B.AdapterGate, (long)vector * B.AdapterRank), IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, bs.Rank, T, B.AdapterRank);
                Proj(T, (B.AdapterUp!.Value, bs.Rank, bs.Up));
                Affine(n, IntPtr.Zero, IntPtr.Zero, bs.Up, IntPtr.Zero, n, T, d);
            }
        }

        IntPtr branch = vd.W.Attn;
        if (B.Attention)
        {
            Proj(T, (L.Wq, n, vd.W.Q), (L.Wk, n, vd.W.K), (L.Wv, n, vd.W.V));
            PlainAttention(L, slot, At(vd.W.Tokens, vd.W.Rows), T);
            TapMixerInput(visitIndex, vd.W.Tmp, L.Wo.Cols, T);
            Proj(T, (L.Wo, vd.W.Tmp, branch));
        }
        else if (B.Delta is { } delta)
        {
            DeltaStepsDevice(B, delta, slot, n, branch, T, visitIndex);
        }
        else
        {
            var up = B.Up!.Value;
            Proj(T, (up, n, bs.Wide));
            long count = (long)T * up.Rows;
            if (B.Activation == Activation.ReluSquared)
            {
                Check(BranchNative.amqe_rows_relu_squared(_engine, bs.Wide, count), "relu squared");
            }
            else
            {
                Check(BranchNative.amqe_rows_activate(_engine, bs.Wide, count, B.Activation == Activation.Relu ? 3 : 0), "activation");
            }
            Proj(T, (B.Down!.Value, bs.Wide, branch));
        }
        Affine(branch, conditioned ? At(B.Gate, (long)vector * d) : IntPtr.Zero, IntPtr.Zero, h, IntPtr.Zero, output, T, d);
        return output;
    }

    /// <summary>Causal attention without positions over every key so far: the projected keys and values into the
    /// slot's rows, then the queries at W.Q over them into W.Tmp.</summary>
    private void PlainAttention(DepthLayer L, DepthSlot slot, IntPtr pos, int T)
    {
        var w = _visits!.W;
        var kv = slot.Kv;
        Check(DepthNative.amqe_step_prep(_engine, w.Q, IntPtr.Zero, L.HeadDim, L.QkClip,
            IntPtr.Zero, IntPtr.Zero, 0, L.RelClip, L.Heads, 0, 0, 0f,
            ref kv, w.K, w.V, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero,
            0, 0, slot.C, L.HeadDim, 0, L.KvHeads, T, L.QkClip, 0, L.VEps, pos), "queries, keys and values");
        int splits = DepthNative.amqe_depth_attention_splits(kv.Cap, kv.Ring);
        if (T > 1)
        {
            splits = Math.Min(splits, DepthRowSplits);
        }
        Check(DepthNative.amqe_depth_attention_merged(_engine, w.Q, IntPtr.Zero, IntPtr.Zero, w.Rb, ref kv, DepthPartOf(),
            L.Heads, L.KvHeads, L.HeadDim, 0, 0, 0, splits, L.Scale, T, 0, pos,
            w.SplitCounts, IntPtr.Zero, 0, IntPtr.Zero, w.Tmp), "attention");
    }

    /// <summary>The delta-steps mixer for T rows (see <c>DeltaStepsSurface</c>): six projections, the causal
    /// convolution over [v | k | q] with this slot's history, the rule on this slot's state, the gated group norm
    /// and the output projection.</summary>
    private void DeltaStepsDevice(BranchDevice B, DeltaStepsOp op, DepthSlot slot, IntPtr x, IntPtr output, int T, int visitIndex)
    {
        var bs = _visits!.W.B!;
        int vw = op.ValueWidth, kw = op.KeyWidth, m = op.Steps, heads = op.ValueHeads, kernel = op.ConvKernel, hl = Math.Max(1, kernel - 1);
        Proj(T, (B.DGate, x, bs.Z), (B.DValue, x, bs.V), (B.DKey, x, bs.K), (B.DQuery, x, bs.Q), (B.DStrength, x, bs.Beta), (B.DDecay, x, bs.A));
        // The convolution's channels are [v x steps | k x steps | q]: each part with its rows of the weight and history.
        long at = 0;
        foreach (var (buffer, width) in new[] { (bs.V, m * vw), (bs.K, m * kw), (bs.Q, kw) })
        {
            Check(BranchNative.amqe_causal_conv_silu(_engine, buffer, width, T, width, At(B.DConv, at * kernel), kernel,
                At(slot.DeltaHist, at * hl), buffer, width), "delta conv");
            at += width;
        }
        Check(BranchNative.amqe_decay_gates(_engine, bs.A, heads, bs.Beta, m * heads, T, heads, m * heads, B.DRate, B.DBias,
            bs.A, heads, bs.Beta, m * heads), "decay and write strength");
        Check(DeltaStepsNative.amqe_delta_steps(_engine, bs.Q, kw, bs.K, m * kw, bs.V, m * vw, bs.A, heads, bs.Beta, m * heads,
            T, m, op.KeyGroups, heads, op.KeyDim, op.ValueDim, 0, 0, slot.DeltaState, IntPtr.Zero, bs.O, vw), "delta steps");
        Check(DeltaStepsNative.amqe_gated_group_norm(_engine, bs.O, vw, bs.Z, vw, T, vw, op.NormGroup, B.DNorm, (float)op.NormEps, bs.O, vw),
            "gated group norm");
        TapMixerInput(visitIndex, bs.O, vw, T);
        Proj(T, (B.DOut, bs.O, output));
    }

    private static class BranchNative
    {
        private const string Lib = "amql_cuda";

        [DllImport(Lib)] public static extern int amqe_rows_affine(IntPtr e, IntPtr x, IntPtr a, IntPtr b, IntPtr y, IntPtr c, IntPtr output, int rows, int d);
        [DllImport(Lib)] public static extern int amqe_rows_relu_squared(IntPtr e, IntPtr x, long n);
        [DllImport(Lib)] public static extern int amqe_rows_activate(IntPtr e, IntPtr x, long n, int act);
        [DllImport(Lib)] public static extern int amqe_causal_conv_silu(IntPtr e, IntPtr x, int ldx, int rows, int channels, IntPtr w, int kernel,
            IntPtr history, IntPtr output, int ldo);
        [DllImport(Lib)] public static extern int amqe_state_blend(IntPtr e, IntPtr state, IntPtr x, IntPtr p, IntPtr bias, IntPtr gain,
            IntPtr exitGate, IntPtr output, int rows, int d);

        [DllImport(Lib)] public static extern int amqe_decay_gates(IntPtr e, IntPtr a, int lda, IntPtr b, int ldb, int rows, int heads, int betaCols,
            IntPtr rate, IntPtr bias, IntPtr g, int ldg, IntPtr beta, int ldbeta);
    }
}
