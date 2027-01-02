using System.Text.Json;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>A batch of equal-length token sequences and what each position should predict.</summary>
public sealed class TokenBatch
{
    /// <summary>[Batch·Seq] input ids, sequence after sequence.</summary>
    public required int[] Ids { get; init; }

    /// <summary>[Batch·Seq] the token each position predicts; −1 where nothing is learned.</summary>
    public required int[] Targets { get; init; }

    public required int Batch { get; init; }
    public required int Seq { get; init; }

    /// <summary>
    /// On-policy training (<see cref="OnPolicyDistiller"/>): [Batch·Seq] the advantage of each target token, held
    /// fixed (no gradient flows through it). Null trains on cross-entropy. With it the loss of a target row is the
    /// importance-weighted policy gradient's surrogate, −A·exp(log π(target) − <see cref="SampleLogprobs"/>).
    /// </summary>
    public float[]? Advantages { get; init; }

    /// <summary>[Batch·Seq] the log-probability the sampler gave each target token when it drew it (the behaviour
    /// policy); required with <see cref="Advantages"/>.</summary>
    public float[]? SampleLogprobs { get; init; }

    /// <summary>The loss over the target tokens' log-probabilities taken together (preference and reward training), in
    /// place of cross-entropy; it has its own normaliser. Null: none. Not with <see cref="Advantages"/>.</summary>
    public IRowObjective? Objective { get; init; }

    public int TargetCount => Targets.Count(t => t >= 0);

    /// <summary>Every sequence is a chat exchange (<see cref="TrainSequence.Chat"/>).</summary>
    public bool Chat { get; init; }
}

/// <summary>
/// A decoder built from the same <see cref="ComponentOpPlan"/> the inference
/// runtime executes, made of differentiable operations. Each layer computes what
/// <see cref="GenericRuntime"/> computes, in the same order, from the same
/// weights; <see cref="Unsupported"/> names the operators it cannot yet train.
/// </summary>
public sealed partial class TrainableModel : IDisposable
{
    private readonly ComponentOpPlan _plan;
    private readonly IBackend _b;
    private readonly Dictionary<string, RopeTable> _ropes = new();
    private readonly Dictionary<string, IndexTensor> _maps = new();
    private readonly Dictionary<(int, int), IndexTensor> _positions = new();
    private readonly int _maxSeq;

    // The first layer loaded at the start (TrainableModel.Loop.cs): the embedding and the layers below it are not
    // touched then, and are read only if something runs them.
    private readonly int _loadFrom;

    private bool _disposed;
    private readonly OperandStore _store;

    public TrainableModel(ComponentOpPlan plan, OperandStore store, IBackend backend, TrainSelection selection,
        int maxSeq, WeightPatch? startPatch = null, bool nvfp4Aware = false, Nvfp4NativeSettings? nvfp4Native = null,
        bool streamed = false, Func<OperandRef, int, int, bool, WeightPatchEntry?, GpuEngine.FrozenBuffer?>? borrow = null,
        long frozenCacheBytes = 0, int loadFrom = 0)
    {
        if (loadFrom < 0 || loadFrom > plan.Layers.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(loadFrom), $"loading from layer {loadFrom} of {plan.Layers.Count}");
        }
        _loadFrom = loadFrom;
        var refusals = Unsupported(plan, store, nvfp4Native is not null);
        if (refusals.Count > 0)
        {
            throw new UnsupportedOperatorException("training does not cover this model yet: " + string.Join("; ", refusals));
        }
        _plan = plan;
        _b = backend;
        _maxSeq = maxSeq;
        _store = store;
        // Streamed (TrainableModel.Stream.cs): the weights as shells, read when the stream first needs them.
        Parameters = new ParameterSet(store, backend, selection, startPatch, nvfp4Aware, nvfp4Native)
        {
            Deferred = streamed,
            Borrow = !streamed && backend is CudaBackend ? borrow : null,
        };
        if (!streamed && !plan.RunsByVisit && frozenCacheBytes > 0)
        {
            _frozenEnd = plan.Layers.Count;
            _frozenBudget = frozenCacheBytes;
            Parameters.ObserveLoad = key =>
            {
                if (_frozenEnd > 0 && selection.Trains(key)) LimitFrozenPrefix(Parameters.Scope);
            };
        }
        LoadAll();
        Parameters.ObserveLoad = null;
        Parameters.Scope = "outer";
    }

    public ParameterSet Parameters { get; }
    public ComponentOpPlan Plan => _plan;
    public IBackend Backend => _b;

    /// <summary>Recompute each layer in the backward pass instead of keeping its activations.</summary>
    public bool RecomputeLayers { get; set; } = true;

    /// <summary>Rows of logits computed at once by the head (bounds the [rows, vocab] buffer).</summary>
    public int HeadChunkRows { get; set; } = 0;

    // ── what is covered ──────────────────────────────────────────────────

    public static List<string> Unsupported(ComponentOpPlan plan) => Unsupported(plan, null, nvfp4Native: false);

    /// <summary>What this model cannot train; with <paramref name="nvfp4Native"/> (and the store, to read the stored
    /// formats) a packed expert stack stored as NVFP4 trains as its codes.</summary>
    public static List<string> Unsupported(ComponentOpPlan plan, OperandStore? store, bool nvfp4Native)
    {
        var why = new List<string>();
        if (plan.Embedding is null) why.Add("no embedding");
        if (plan.Output is null) why.Add("no output head");
        if (plan.FinalMixer is not null && HyperRefusal(plan) is { } hyper) why.Add(hyper);
        if (plan.FinalNorm is null && plan.FinalMixer is null) why.Add("no final norm");
        if (plan.Diffusion is not null) why.Add("masked diffusion");
        if (plan.RunsByVisit)
        {
            // A depth loop, a block residual or a row-exact operator: the visit path
            // (TrainableModel.Visits.cs), which takes what the runtime's row path takes.
            if (plan.Diffusion is null && VisitRefusal(plan, store, nvfp4Native) is { } visit) why.Add(visit);
            return why.Distinct().ToList();
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var layer = plan.Layers[l];
            if (layer.MixerHyperConnection is not null && plan.FinalMixer is null) why.Add($"layer {l}: hyper-connections without the final read");
            if (layer.Ffn?.Routed is { } routed && ExpertRefusal(routed, store, nvfp4Native) is { } experts) why.Add($"layer {l}: {experts}");
            if (layer.Attention is { } a)
            {
                if (a.Position is PositionUnresolved u) why.Add($"layer {l}: position policy '{u.Kind}'");
            }
            if (layer.Ffn?.Dense is { Activation: Activation.Relu, IsGated: true }) why.Add($"layer {l}: gated ReLU");
        }
        return why.Distinct().ToList();
    }

    // ── weights ──────────────────────────────────────────────────────────

    private Var W(OperandRef r, int rows, int cols) => Parameters.Get(r, rows, cols);
    private Var? Wo(OperandRef? r, int rows, int cols) => r is null ? null : Parameters.Get(r, rows, cols);

    /// <summary>A weight read whole by something other than a projection (an embedding, the head, a convolution kernel):
    /// never held as NVFP4 codes (<see cref="ParameterSet.GetWidened"/>). Every read of it, its first touch included,
    /// goes through here.</summary>
    private Var Wd(OperandRef r, int rows, int cols) => Parameters.GetWidened(r, rows, cols);
    private Var? Wdo(OperandRef? r, int rows, int cols) => r is null ? null : Parameters.GetWidened(r, rows, cols);

    /// <summary>Touches every weight once so they are all on the backend before the first step.</summary>
    private void LoadAll()
    {
        var p = _plan;
        var e = p.Embedding!;
        // The unit each weight belongs to under streaming (TrainableModel.Stream.cs), by where it is first touched.
        Parameters.Scope = EmbedUnit;
        if (_loadFrom == 0)
        {
            Wd(e.Table, e.VocabSize, e.HiddenSize);
            if (e.NormWeight is { } nw) W(nw, 1, e.HiddenSize);
        }
        for (int l = _loadFrom; l < p.Layers.Count; l++)
        {
            Parameters.Scope = LayerUnit(l);
            LoadLayer(p.Layers[l]);
        }
        Parameters.Scope = "outer";
        if (p.RunsByVisit)
        {
            LoadVisitWeights();
        }
        LoadHyperWeights();
        Parameters.Scope = FinalUnit;
        if (p.FinalNorm is { } fn) NormWeights(fn);
        var o = p.Output!;
        Parameters.Scope = HeadUnit;
        Wd(o.Projection, o.StoredRows, o.HiddenSize);
        // Tables read by rows and the head keep f32 moments under a compact --optimizer-state (Parameter.FullMoments).
        Parameters.KeepFullMoments(e.Table);
        Parameters.KeepFullMoments(o.Projection);
    }

    /// <summary>Touches the weights of one layer: its norms and its operators.</summary>
    private void LoadLayer(LayerPlan layer)
    {
        int hidden = _plan.HiddenSize;
        foreach (var n in new[] { layer.PreAttentionNorm, layer.PostAttentionNorm, layer.PreFfnNorm, layer.PostFfnNorm })
        {
            if (n is not null) NormWeights(n);
        }
        if (layer.Attention is { } a)
        {
            W(a.QProj, a.QProjWidth, hidden);
            W(a.KProj, a.KvDim, hidden);
            W(a.VProj, a.KvDim, hidden);
            W(a.OProj, hidden, a.QDim);
            Wo(a.QBias, 1, a.QProjWidth);
            Wo(a.KBias, 1, a.KvDim);
            Wo(a.VBias, 1, a.KvDim);
            Wo(a.OBias, 1, hidden);
            if (a.QNorm is { } qn) NormWeights(qn);
            if (a.KNorm is { } kn) NormWeights(kn);
            Wo(a.HeadGate, a.NumQHeads, hidden);
            if (a.Indexer is { } ix) LoadIndexerWeights(ix, hidden);
        }
        if (layer.LinearAttention is { } la)
        {
            W(la.InProjQkv, la.ConvDim, la.HiddenSize);
            W(la.InProjZ, la.ValueDim, la.HiddenSize);
            W(la.InProjB, la.NumVHeads, la.HiddenSize);
            W(la.InProjA, la.NumVHeads, la.HiddenSize);
            Wd(la.Conv1d, la.ConvDim, la.ConvKernel);
            W(la.ALog, 1, la.NumVHeads);
            W(la.DtBias, 1, la.NumVHeads);
            W(la.NormWeight, 1, la.HeadVDim);
            W(la.OutProj, la.HiddenSize, la.ValueDim);
        }
        if (layer.Conv is { } c)
        {
            W(c.InProj, 3 * c.ConvDim, c.HiddenSize);
            Wd(c.ConvWeight, c.ConvDim, c.KernelSize);
            Wdo(c.ConvBias, 1, c.ConvDim);
            W(c.OutProj, c.HiddenSize, c.ConvDim);
        }
        if (layer.Ffn?.Dense is { } d)
        {
            Wo(d.Gate, d.IntermediateSize, hidden);
            W(d.Up, d.IntermediateSize, hidden);
            W(d.Down, hidden, d.IntermediateSize);
            Wo(d.GateBias, 1, d.IntermediateSize);
            Wo(d.UpBias, 1, d.IntermediateSize);
            Wo(d.DownBias, 1, hidden);
        }
        if (layer.Ffn?.Routed is { } routed)
        {
            LoadExpertWeights(routed);
        }
        // A layer's output scale (gemma 4's layer_scalar): touched here like every other weight, so it is made (with
        // its moments, and its unit under streaming) before the first step. Trained, it is differentiated (OutputScale).
        if (layer.OutputScale is { } scale)
        {
            W(scale, 1, 1);
        }
    }

    /// <summary>
    /// x times a layer's one-value output scale. Trained, the scale is a differentiated operand (spread across a row,
    /// then each row times it: ∂s = Σ dy·x), so it takes a gradient and is stepped like any weight; frozen, it is read
    /// as a constant. Either way the product is the same float multiply.
    /// </summary>
    /// <summary>
    /// Tests: for each trained output scale, Σ|dy·x| over its backward (the magnitudes its gradient Σ dy·x sums),
    /// accumulated while set. A scale whose terms cancel (one feeding a norm that ignores its input's scale) has a
    /// gradient far below them, and its rounding error is a fraction of these, not of the gradient.
    /// </summary>
    internal Dictionary<string, double>? ScaleMagnitudes { get; set; }

    private Var OutputScale(Tape tape, Var x, OperandRef os)
    {
        var s = W(os, 1, 1);
        var y = OutputScale(tape, x, s);
        if (ScaleMagnitudes is { } magnitudes && s.RequiresGrad)
        {
            // Recorded after the product, so it runs before the product's backward frees dy; on the scale (a
            // parameter, whose gradient is never freed), so the tape runs it.
            string key = os.ObjectId + "/" + os.TensorName;
            tape.Record(s, () =>
            {
                if (y.Grad is null)
                {
                    return;
                }
                var dy = y.Grad.ToArray();
                var xv = x.Value.ToArray();
                double sum = 0;
                for (int i = 0; i < dy.Length; i++)
                {
                    sum += Math.Abs((double)dy[i] * xv[i]);
                }
                magnitudes[key] = magnitudes.GetValueOrDefault(key) + sum;
            });
        }
        return y;
    }

    internal static Var OutputScale(Tape tape, Var x, Var scale) =>
        scale.RequiresGrad
            ? Ops.MulRow(tape, x, Ops.BroadcastCol(tape, scale, x.Cols))
            : Ops.Scale(tape, x, scale.Value.ToArray()[0]);

    private (Var W, Var? Bias) NormWeights(NormOp n) => (W(n.Weight, 1, n.Width), Wo(n.Bias, 1, n.Width));

    // ── index maps and tables ────────────────────────────────────────────

    private IndexTensor Map(string key, Func<int[]> build)
    {
        if (!_maps.TryGetValue(key, out var map))
        {
            map = _b.Indices(build());
            _maps[key] = map;
        }
        return map;
    }

    private IndexTensor Range(int start, int width) =>
        Map($"range:{start}:{width}", () => Enumerable.Range(start, width).ToArray());

    /// <summary>The q (block 0) or gate (block 1) half of each head of a [q|gate]-interleaved projection.</summary>
    private IndexTensor HeadHalf(int heads, int headDim, int block) =>
        Map($"half:{heads}:{headDim}:{block}", () =>
        {
            var m = new int[heads * headDim];
            for (int h = 0; h < heads; h++)
                for (int d = 0; d < headDim; d++)
                    m[h * headDim + d] = h * 2 * headDim + block * headDim + d;
            return m;
        });

    /// <summary>Columns [start, start + heads·dim) with each head repeated <paramref name="ratio"/> times.</summary>
    private IndexTensor RepeatHeads(int start, int heads, int dim, int ratio) =>
        Map($"repeat:{start}:{heads}:{dim}:{ratio}", () =>
        {
            var m = new int[heads * ratio * dim];
            for (int o = 0; o < m.Length; o++)
            {
                int outHead = o / dim;
                m[o] = start + (outHead / ratio) * dim + o % dim;
            }
            return m;
        });

    /// <summary>Each head's scalar spread over its <paramref name="headDim"/> columns.</summary>
    private IndexTensor SpreadHeads(int heads, int headDim) =>
        Map($"spread:{heads}:{headDim}", () => Enumerable.Range(0, heads * headDim).Select(i => i / headDim).ToArray());

    private IndexTensor Positions(int batch, int seq)
    {
        if (!_positions.TryGetValue((batch, seq), out var t))
        {
            t = _b.Indices(Enumerable.Range(0, batch * seq).Select(i => i % seq).ToArray());
            _positions[(batch, seq)] = t;
        }
        return t;
    }

    private RopeTable? RopeFor(PositionPolicy policy, int headDim, bool interleaved)
    {
        if (policy is PositionNone)
        {
            return null;
        }
        string key = JsonSerializer.Serialize(policy) + $"|{headDim}|{interleaved}";
        if (!_ropes.TryGetValue(key, out var table))
        {
            table = RopeTable.Build(_b, policy, headDim, interleaved, _maxSeq);
            _ropes[key] = table;
        }
        return table;
    }

    // ── forward ──────────────────────────────────────────────────────────

    /// <summary>The hidden state after the final norm, [Batch·Seq, hidden].</summary>
    public Var Hidden(Tape tape, TokenBatch batch)
    {
        if (batch.Seq > _maxSeq)
        {
            throw new ArgumentException($"sequence of {batch.Seq} exceeds the model's training length {_maxSeq}");
        }
        if (Choices is { } choices)
        {
            choices.Next = 0;
        }
        if (_virtual is { Tuning: Amql.Inference.VirtualTuning.Prompt } prompt)
        {
            return PromptHidden(tape, batch, prompt);   // TrainableModel.VirtualTokens.cs
        }
        int first = _shard is null && Stream is null && Hooks is null && Choices is null ? _frozenEnd : 0;
        var x = first == 0 ? EmbedBatch(tape, batch) : FrozenInput(tape, batch);
        return AbovePrefix(tape, batch, x, first);
    }

    private Var EmbedBatch(Tape tape, TokenBatch batch)
    {
        var ids = tape.Own(_b.Indices(batch.Ids));
        var e = _plan.Embedding!;
        // Streamed: the embedding resident for this (its gradient again once the backward pass has left layer 0).
        var embedScope = Stream?.OpenEmbedding();
        var x = Ops.Rows(tape, Wd(e.Table, e.VocabSize, e.HiddenSize), ids);
        if (e.Norm is { } en)
        {
            var nw = Wo(e.NormWeight, 1, e.HiddenSize);
            x = Ops.Norm(tape, x, en.Kind == NormType.LayerNorm ? NormKind.Layer : NormKind.Rms, e.HiddenSize, nw, 0f, null, en.Eps);
        }
        if (e.Scale is { } scale)
        {
            x = Ops.Scale(tape, x, (float)scale);
        }
        embedScope?.Dispose();
        return x;
    }

    private Var AbovePrefix(Tape tape, TokenBatch batch, Var x, int first)
    {
        var p = _plan;
        if (_shard is not null)
        {
            // Tensor parallel (TrainableModel.Shard.cs): the layers across the nodes.
            return ShardHidden(tape, x, batch);
        }
        if (p.RunsByVisit)
        {
            x = Visits(tape, x, batch);
            // A pass that stops at a tap (TrainableModel.Persona.cs) ends at that tap's residual.
            return _stoppedAtTap ? x : Norm(tape, x, p.FinalNorm!, p.HiddenSize);
        }
        if (p.FinalMixer is not null)
        {
            return HyperStack(tape, x, batch, batch.Ids, first);
        }
        for (int l = first; l < p.Layers.Count; l++)
        {
            int layer = l;
            x = Stream is not null ? StreamedLayer(tape, x, layer, (t, input) => Layer(t, input, layer, batch.Batch, batch.Seq, batch.Ids))
                : RecomputeLayers
                ? Ops.Recompute(tape, x, (t, input) => Layer(t, input, layer, batch.Batch, batch.Seq, batch.Ids))
                : Layer(tape, x, layer, batch.Batch, batch.Seq, batch.Ids);
            // Tap l (TrainableModel.Persona.cs): nothing at all unless hooks are set.
            if (Hooks is not null)
            {
                x = AtTap(tape, x, l);
                if (_stoppedAtTap)
                {
                    return x;
                }
            }
        }
        return Norm(tape, x, p.FinalNorm!, p.HiddenSize);
    }

    private Var Norm(Tape tape, Var x, NormOp n, int width)
    {
        var (w, bias) = NormWeights(n);
        return Ops.Norm(tape, x, n.Kind == NormType.LayerNorm ? NormKind.Layer : NormKind.Rms, width, w, n.WeightOffset, bias, n.Eps);
    }

    private Var Residual(Tape tape, Var x, Var branch) =>
        Ops.Add(tape, branch, x, (float)_plan.ResidualScale, 1f);

    private Var Layer(Tape tape, Var x, int l, int batch, int seq, int[]? ids = null)
    {
        var lp = _plan.Layers[l];
        int hidden = _plan.HiddenSize;
        if (lp.Ngram is { } ngram)
        {
            // An n-gram embedding added to a plain residual (TrainableModel.Hyper.cs computes it).
            x = Ops.Add(tape, x, NgramEmbedding(tape, x, ngram, ids ?? throw new InvalidOperationException(
                $"layer {l}: the n-gram embedding reads token ids, and this pass has none"), batch, seq));
        }
        var h = lp.PreAttentionNorm is { } pre ? Norm(tape, x, pre, hidden) : x;
        Var mix = Mixer(tape, h, lp, batch, seq);
        MixerProbe?.Invoke(l, h, mix);
        if (lp.PostAttentionNorm is { } post)
        {
            mix = Norm(tape, mix, post, hidden);
        }
        bool parallel = lp.ParallelResidual;
        if (!parallel)
        {
            x = Residual(tape, x, mix);
        }
        if (lp.Ffn is { IsPresent: true } ffn)
        {
            var hf = parallel ? h : lp.PreFfnNorm is { } pf ? Norm(tape, x, pf, hidden) : x;
            var f = ffn.Dense is { } dense ? DenseFfn(tape, hf, dense)
                : ffn.Routed!.Hybrid is { } hybrid ? HybridFfn(tape, hf, x, ffn.Routed, hybrid)
                : RoutedFfn(tape, ffn.Routed, hf, null);
            if (lp.PostFfnNorm is { } pfn)
            {
                f = Norm(tape, f, pfn, hidden);
            }
            x = parallel ? Residual(tape, x, Ops.Add(tape, mix, f)) : Residual(tape, x, f);
        }
        else if (parallel)
        {
            x = Residual(tape, x, mix);
        }
        if (lp.OutputScale is { } os)
        {
            x = OutputScale(tape, x, os);
        }
        return x;
    }

    /// <summary>
    /// Called with each layer's mixer input (after its input norm) and the mixer's output (before any output norm), in
    /// the layer-major path: for capturing what a mixer computes (attention transfer, <c>convert-mixer</c>). Read the
    /// values inside the call; the tape may free them afterwards.
    /// </summary>
    public Action<int, Var, Var>? MixerProbe { get; set; }

    /// <summary>Layer <paramref name="layer"/>'s token mixer alone on <paramref name="h"/> ([batch·seq, hidden], its
    /// input norm already applied): what <see cref="Hidden"/> adds to the residual before any output norm.</summary>
    public Var MixerOf(Tape tape, Var h, int layer, int batch, int seq) => Mixer(tape, h, _plan.Layers[layer], batch, seq);

    /// <summary>The token mixer the layer carries: linear attention, a short conv or softmax attention.</summary>
    private Var Mixer(Tape tape, Var h, LayerPlan lp, int batch, int seq) =>
        lp.LinearAttention is { } la ? LinearAttention(tape, h, la, batch, seq)
            : lp.Conv is { } conv ? ShortConv(tape, h, conv, batch, seq)
            : SoftmaxAttention(tape, h, lp.Attention!, batch, seq);

    private Var DenseFfn(Tape tape, Var x, DenseFfnOp d)
    {
        int hidden = _plan.HiddenSize;
        var act = d.Activation switch
        {
            Activation.Silu => ActKind.Silu,
            Activation.Gelu or Activation.GeluTanh => ActKind.GeluTanh,
            Activation.Relu => ActKind.Relu,
            _ => throw new UnsupportedOperatorException($"activation {d.Activation}"),
        };
        var up = Ops.Linear(tape, x, W(d.Up, d.IntermediateSize, hidden), Wo(d.UpBias, 1, d.IntermediateSize));
        Var inner = d.Gate is { } gate
            ? Ops.Glu(tape, act, Ops.Linear(tape, x, W(gate, d.IntermediateSize, hidden), Wo(d.GateBias, 1, d.IntermediateSize)), up)
            : Ops.Act(tape, act, up);
        return Ops.Linear(tape, inner, W(d.Down, hidden, d.IntermediateSize), Wo(d.DownBias, 1, hidden));
    }

    private Var SoftmaxAttention(Tape tape, Var h, AttentionOp a, int batch, int seq)
    {
        int hidden = _plan.HiddenSize;
        var qRaw = Ops.Linear(tape, h, W(a.QProj, a.QProjWidth, hidden), Wo(a.QBias, 1, a.QProjWidth));
        var k = Ops.Linear(tape, h, W(a.KProj, a.KvDim, hidden), Wo(a.KBias, 1, a.KvDim));
        var v = Ops.Linear(tape, h, W(a.VProj, a.KvDim, hidden), Wo(a.VBias, 1, a.KvDim));
        Var q = qRaw;
        Var? gate = null;
        if (a.OutputGate)
        {
            q = Ops.GatherCols(tape, qRaw, HeadHalf(a.NumQHeads, a.HeadDim, 0));
            gate = Ops.GatherCols(tape, qRaw, HeadHalf(a.NumQHeads, a.HeadDim, 1));
        }
        if (a.QNorm is { } qn)
        {
            q = Ops.Norm(tape, q, NormKind.Rms, qn.Width == a.HeadDim ? a.HeadDim : q.Cols, W(qn.Weight, 1, qn.Width), qn.WeightOffset, null, qn.Eps);
        }
        if (a.KNorm is { } kn)
        {
            k = Ops.Norm(tape, k, NormKind.Rms, kn.Width == a.HeadDim ? a.HeadDim : k.Cols, W(kn.Weight, 1, kn.Width), kn.WeightOffset, null, kn.Eps);
        }
        var pf = a.ParameterFreeQkNorm;
        int Width(Var t) => a.QkNormScope == QkNormScope.PerHead ? a.HeadDim : t.Cols;
        if (pf.Q) q = Ops.Norm(tape, q, NormKind.Rms, Width(q), null, 0f, null, a.ParameterFreeQkNormEps);
        if (pf.K) k = Ops.Norm(tape, k, NormKind.Rms, Width(k), null, 0f, null, a.ParameterFreeQkNormEps);
        if (pf.V && !a.VFromK) v = Ops.Norm(tape, v, NormKind.Rms, Width(v), null, 0f, null, a.ParameterFreeQkNormEps);
        if (RopeFor(a.Position, a.HeadDim, a.RopeInterleaved) is { } rope)
        {
            var positions = AttentionPositions(batch, seq);   // shifted by P under a prefix (TrainableModel.VirtualTokens.cs)
            q = Ops.Rope(tape, q, rope, positions, a.NumQHeads);
            k = Ops.Rope(tape, k, rope, positions, a.NumKvHeads);
        }
        if (a.VFromK)
        {
            v = k;
        }
        var shape = new AttentionShape(batch, seq, a.NumQHeads, a.NumKvHeads, a.HeadDim, (float)a.ScoreScale,
            a.LogitSoftcapping ?? 0f, a.Causal, a.Window is { } w ? checked((int)w) : 0);
        KvProbe?.Invoke(_attentionLayers?[a] ?? _plan.Layers.FindIndex(lp => ReferenceEquals(lp.Attention, a)), k.Value, v.Value);
        // A prefix's keys and values before the sequence's own (TrainableModel.VirtualTokens.cs); nothing otherwise.
        (k, v, shape) = WithPrefix(tape, a, k, v, shape);
        // Block-sparse attention: the keys the indexer keeps, as a bias of −∞ on the rest (under a prefix only while
        // every key is kept: CheckSparsePrefix, TrainableModel.VirtualTokens.cs).
        if (a.Indexer is { } sparse)
        {
            CheckSparsePrefix(sparse, seq);
        }
        var o = a.Indexer is { } ix && SparseMask(tape, h, ix, a.NumQHeads, batch, seq) is { } kept
            ? Ops.AttentionEx(tape, q, k, v, shape, kept, seq, null)
            : Ops.Attention(tape, q, k, v, shape);
        if (gate is not null)
        {
            o = Ops.Mul(tape, o, Ops.Act(tape, ActKind.Sigmoid, gate));
        }
        if (a.HeadGate is { } hg)
        {
            var perHead = Ops.Act(tape, ActKind.Sigmoid, Ops.Linear(tape, h, W(hg, a.NumQHeads, hidden)));
            o = Ops.Mul(tape, o, Ops.GatherCols(tape, perHead, SpreadHeads(a.NumQHeads, a.HeadDim)));
        }
        return Ops.Linear(tape, o, W(a.OProj, hidden, a.QDim), Wo(a.OBias, 1, hidden));
    }

    private Var LinearAttention(Tape tape, Var h, LinearAttentionOp op, int batch, int seq)
    {
        int n = h.Rows;
        var mixed = Ops.Linear(tape, h, W(op.InProjQkv, op.ConvDim, op.HiddenSize));
        var z = Ops.Linear(tape, h, W(op.InProjZ, op.ValueDim, op.HiddenSize));
        var bProj = Ops.Linear(tape, h, W(op.InProjB, op.NumVHeads, op.HiddenSize));
        var aProj = Ops.Linear(tape, h, W(op.InProjA, op.NumVHeads, op.HiddenSize));
        var walked = Ops.CausalConv(tape, mixed, Wd(op.Conv1d, op.ConvDim, op.ConvKernel), null, batch, seq, op.ConvKernel, silu: true);
        int ratio = op.NumVHeads / op.NumKHeads;
        var q = Ops.GatherCols(tape, walked, RepeatHeads(0, op.NumKHeads, op.HeadKDim, ratio));
        var k = Ops.GatherCols(tape, walked, RepeatHeads(op.KeyDim, op.NumKHeads, op.HeadKDim, ratio));
        var v = Ops.GatherCols(tape, walked, Range(2 * op.KeyDim, op.ValueDim));
        q = Ops.L2Norm(tape, q, op.HeadKDim, GatedDeltaKernel.QkL2NormEps);
        k = Ops.L2Norm(tape, k, op.HeadKDim, GatedDeltaKernel.QkL2NormEps);
        var (g, beta) = Ops.DeltaGates(tape, aProj, bProj, W(op.ALog, 1, op.NumVHeads), W(op.DtBias, 1, op.NumVHeads), op.NumVHeads);
        var shape = new DeltaShape(batch, seq, op.NumVHeads, op.HeadKDim, op.HeadVDim, (float)(1.0 / Math.Sqrt(op.HeadKDim)),
            Math.Min(64, seq));
        var core = Ops.Delta(tape, q, k, v, g, beta, shape);
        var gated = Ops.GatedRmsNorm(tape,
            Ops.Reshape(tape, core, n * op.NumVHeads, op.HeadVDim),
            Ops.Reshape(tape, z, n * op.NumVHeads, op.HeadVDim),
            W(op.NormWeight, 1, op.HeadVDim), op.HeadVDim, op.NormEps, op.SigmoidGate);
        return Ops.Linear(tape, Ops.Reshape(tape, gated, n, op.ValueDim), W(op.OutProj, op.HiddenSize, op.ValueDim));
    }

    private Var ShortConv(Tape tape, Var h, ConvOp op, int batch, int seq)
    {
        int d = op.ConvDim;
        var bcx = Ops.Linear(tape, h, W(op.InProj, 3 * d, op.HiddenSize));
        var bGate = Ops.GatherCols(tape, bcx, Range(0, d));
        var cGate = Ops.GatherCols(tape, bcx, Range(d, d));
        var xs = Ops.GatherCols(tape, bcx, Range(2 * d, d));
        var conv = Ops.CausalConv(tape, Ops.Mul(tape, bGate, xs), Wd(op.ConvWeight, d, op.KernelSize), Wdo(op.ConvBias, 1, d),
            batch, seq, op.KernelSize, silu: false);
        return Ops.Linear(tape, Ops.Mul(tape, cGate, conv), W(op.OutProj, op.HiddenSize, d));
    }

    // ── head and loss ────────────────────────────────────────────────────

    /// <summary>|log r| = |log π_θ − log π_sampler| over the policy-gradient rows scored since the last
    /// <see cref="ResetPolicyLogRatios"/>: how far the sampler's log-probabilities are from the trainer's (0 when the
    /// sampler holds the weights trained and computes as the trainer does).</summary>
    public (double SumAbs, double MaxAbs, int Count) PolicyLogRatios { get; private set; }

    public void ResetPolicyLogRatios() => PolicyLogRatios = default;

    /// <summary>The logits of every row: for checking against inference, not for training.</summary>
    public float[] Logits(TokenBatch batch)
    {
        using var tape = new Tape(_b) { Recording = false };
        using var micro = Stream?.OpenMicro(backward: false);
        var hidden = Hidden(tape, batch);
        var o = _plan.Output!;
        var logits = Ops.Linear(tape, hidden, Wd(o.Projection, o.StoredRows, o.HiddenSize), outRows: o.VocabSize);
        if (o.Multiplier is { } m)
        {
            logits = Ops.Scale(tape, logits, (float)m);
        }
        if (o.LogitSoftcapping is { } cap)
        {
            logits = Ops.Softcap(tape, logits, cap);
        }
        return logits.Value.ToArray();
    }

    /// <summary>
    /// The mean next-token loss over the batch's target positions, each weighted by
    /// <paramref name="rowWeight"/> (1 / the step's target count for an exact mean
    /// over micro-batches). With <paramref name="backward"/> the gradients of every
    /// trained weight are added to; the returned value is Σ weight·loss. The loss is
    /// cross-entropy, or with <see cref="TokenBatch.Advantages"/> the policy-gradient
    /// surrogate (see <see cref="PolicyRowWeights"/>).
    /// </summary>
    public double Step(TokenBatch batch, float rowWeight, bool backward)
    {
        var o = _plan.Output!;
        var rows = new List<int>();
        var targets = new List<int>();
        if ((batch.Advantages is null) != (batch.SampleLogprobs is null) ||
            (batch.Advantages is { } a && (a.Length != batch.Targets.Length || batch.SampleLogprobs!.Length != batch.Targets.Length)))
        {
            throw new ArgumentException("advantages and sample log-probabilities come together, one per position");
        }
        if (batch.Objective is not null && batch.Advantages is not null)
        {
            throw new ArgumentException("a batch has advantages or an objective of its own, not both");
        }
        for (int i = 0; i < batch.Targets.Length; i++)
        {
            if (batch.Targets[i] >= 0)
            {
                if (batch.Targets[i] >= o.VocabSize)
                {
                    throw new ArgumentException($"target token {batch.Targets[i]} is outside the {o.VocabSize}-token vocabulary");
                }
                rows.Add(i);
                targets.Add(batch.Targets[i]);
            }
        }
        float[]? advantages = batch.Advantages is { } adv ? rows.Select(i => adv[i]).ToArray() : null;
        float[]? sampled = batch.SampleLogprobs is { } lp ? rows.Select(i => lp[i]).ToArray() : null;
        if (rows.Count == 0)
        {
            return 0;
        }
        using var tape = new Tape(_b) { Recording = backward };
        // Streamed (TrainableModel.Stream.cs): the micro-batch's outer weights (final norm, head) held through it.
        using var micro = Stream?.OpenMicro(backward);
        var hidden = Hidden(tape, batch);
        using var pick = _b.Indices(rows.ToArray());
        var selected = Ops.Rows(tape, hidden, pick);
        var head = Wd(o.Projection, o.StoredRows, o.HiddenSize);
        var (loss, dSelected) = HeadLoss(selected.Value, head, o, targets.ToArray(), rowWeight, backward && (selected.RequiresGrad || head.RequiresGrad),
            advantages, sampled, batch.Objective);
        Stream?.HeadDone(Parameters.Find(o.Projection.ObjectId + "/" + o.Projection.TensorName)!, loss);
        if (backward && dSelected is not null && selected.RequiresGrad)
        {
            tape.Backward(selected, rootGrad: dSelected);
        }
        dSelected?.Dispose();
        return loss;
    }

    /// <summary>
    /// The head and the cross-entropy, a chunk of rows at a time so the [rows, vocab]
    /// logits never exist at once. With <paramref name="grad"/> the head's weight
    /// gradient is added here and the gradient on the hidden rows is returned.
    /// </summary>
    private (double Loss, Tensor? DHidden) HeadLoss(Tensor hidden, Var head, OutputOp o, int[] targets, float rowWeight, bool grad,
        float[]? advantages = null, float[]? sampled = null, IRowObjective? objective = null)
    {
        int n = hidden.Rows;
        int d = hidden.Cols;
        int vocab = o.VocabSize;
        int chunk = HeadChunkRows > 0 ? HeadChunkRows : Math.Max(1, Math.Min(n, (int)Math.Max(1, (64L << 20) / vocab)));
        Tensor? dHidden = grad ? _b.Zeros(n, d) : null;
        double total = 0;
        float multiplier = (float)(o.Multiplier ?? 1.0);
        float[]? rowWeights = null;
        if (objective is not null)
        {
            // Every row's log-probability before any row's gradient (TrainableModel.Objective.cs): one more pass of the head.
            rowWeights = new float[n];
            total = objective.Weigh(TargetNll(hidden, head, o, targets, chunk), rowWeights);
            if (!grad)
            {
                return (total, null);
            }
        }
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            using var logits = _b.Alloc(cn, vocab);
            _b.Gemm(false, true, cn, vocab, d, multiplier, hidden, (long)r0 * d, d, head.Value, 0, d, 0f, logits, 0, vocab);
            Tensor? capped = null;
            if (o.LogitSoftcapping is { } cap)
            {
                capped = _b.Alloc(cn, vocab);
                _b.Softcap(cap, logits, capped);
                _b.Copy(capped, logits);
            }
            using var t = _b.Indices(targets.AsSpan(r0, cn));
            using var w = _b.Alloc(cn, 1);
            using var loss = _b.Alloc(cn, 1);
            if (rowWeights is not null)
            {
                _b.Upload(w, rowWeights.AsSpan(r0, cn).ToArray());
                _b.CrossEntropy(logits, t, w, loss);
            }
            else if (advantages is null)
            {
                _b.Fill(w, rowWeight);
                _b.CrossEntropy(logits, t, w, loss);
                total += _b.Sum(loss) * rowWeight;
            }
            else
            {
                // The trainer's own log-probability of each target first (cross-entropy on a copy, weight 1), then
                // each row's weight from it, then cross-entropy again for the gradient at those weights.
                using (var probe = _b.Alloc(cn, vocab))
                {
                    _b.Copy(logits, probe);
                    _b.Fill(w, 1f);
                    _b.CrossEntropy(probe, t, w, loss);
                }
                var nll = loss.ToArray();
                var (weights, rowsLoss) = PolicyRowWeights(nll, advantages.AsSpan(r0, cn), sampled!.AsSpan(r0, cn), rowWeight);
                for (int i = 0; i < cn; i++)
                {
                    double logRatio = Math.Abs(-(double)nll[i] - sampled[r0 + i]);
                    PolicyLogRatios = (PolicyLogRatios.SumAbs + logRatio, Math.Max(PolicyLogRatios.MaxAbs, logRatio), PolicyLogRatios.Count + 1);
                }
                total += rowsLoss;
                if (grad)
                {
                    _b.Upload(w, weights);
                    _b.CrossEntropy(logits, t, w, loss);
                }
            }
            if (grad)
            {
                // logits now holds the gradient on the (capped) logits.
                if (capped is not null)
                {
                    using var dRaw = _b.Zeros(cn, vocab);
                    _b.SoftcapBackward(o.LogitSoftcapping!.Value, capped, logits, dRaw);
                    _b.Copy(dRaw, logits);
                }
                if (head.RequiresGrad)
                {
                    _b.Gemm(true, false, vocab, d, cn, multiplier, logits, 0, vocab, hidden, (long)r0 * d, d, 1f, head.Grad!, 0, d);
                }
                _b.Gemm(false, false, cn, d, vocab, multiplier, logits, 0, vocab, head.Value, 0, d, 0f, dHidden!, (long)r0 * d, d);
            }
            capped?.Dispose();
        }
        return (total, dHidden);
    }

    /// <summary>
    /// The importance-weighted policy gradient over a chunk of target rows (the "importance_sampling" loss of on-policy
    /// distillation, Lu et al. 2025). For row t with the trainer's log-probability ℓ_t = −<paramref name="nll"/>[t] of
    /// its target, the sampler's s_t and the advantage A_t (fixed): ratio r_t = exp(ℓ_t − s_t), loss_t = −c·A_t·r_t with
    /// c = <paramref name="rowWeight"/>. Its derivative in ℓ_t is −c·A_t·r_t, and ℓ_t = −CE_t, so the gradient on the
    /// logits is cross-entropy's at row weight c·A_t·r_t: the weights returned. Sampled from the weights being
    /// trained, r_t = 1 and the gradient is −c·A_t·∇ℓ_t, the plain policy gradient.
    /// </summary>
    internal static (float[] Weights, double Loss) PolicyRowWeights(ReadOnlySpan<float> nll, ReadOnlySpan<float> advantages,
        ReadOnlySpan<float> sampled, float rowWeight)
    {
        var weights = new float[nll.Length];
        double loss = 0;
        for (int i = 0; i < nll.Length; i++)
        {
            double ratio = Math.Exp(-(double)nll[i] - sampled[i]);
            double w = (double)rowWeight * advantages[i] * ratio;
            weights[i] = (float)w;
            loss -= w;
        }
        return (weights, loss);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;   // a caller that frees the device early (train-loop --check) and its using block
        }
        _disposed = true;
        foreach (var r in _ropes.Values) r.Dispose();
        foreach (var m in _maps.Values) m.Dispose();
        foreach (var p in _positions.Values) p.Dispose();
        foreach (var c in _constants.Values) c.Dispose();
        _frozenCache.Clear();
        _frozenOrder.Clear();
        Parameters.Dispose();
    }
}
