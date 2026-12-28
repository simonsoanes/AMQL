using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train.Block;

/// <summary>One sequence and the positions in it a step drafts from.</summary>
public sealed class BlockExample
{
    /// <summary>The sequence's tokens: after a position in the model's reply, its own greedy choices.</summary>
    public required int[] Tokens { get; init; }

    /// <summary>[tokens, taps × hidden]: what the drafter reads at each position (<c>block-data</c>).</summary>
    public required float[] Taps { get; init; }

    /// <summary>Positions whose token is a block's first row: the block drafts the tokens after
    /// it, so each needs <c>block − 1</c> tokens after it in the sequence.</summary>
    public required int[] Anchors { get; init; }

    /// <summary>
    /// The model's own top token at each position given the tokens before it (entry i is its choice
    /// for position i; entry 0 is unused), or null when <see cref="Tokens"/> are the model's greedy
    /// choices already (a greedy reply). Row j of an anchor at s is scored against Predicted[s + j],
    /// and counts only if the model agreed with the text at s + 1 … s + j − 1: only then is the text
    /// before it the model's own greedy path, which is what a verify would have kept.
    /// </summary>
    public int[]? Predicted { get; init; }

    /// <summary>
    /// [tokens, hidden]: the model's final-normed hidden state at each position (row i, through the model's head,
    /// is its distribution for position i + 1), or null. The distributional losses (<see cref="BlockTokenLoss"/>
    /// other than cross-entropy) need it: row j of an anchor at s is scored against the model's distribution from
    /// row s + j − 1.
    /// </summary>
    public float[]? Hidden { get; init; }
}

/// <summary>
/// Trains a block drafter (<see cref="BlockDraftPolicy"/>) as the engine runs it
/// (<c>GpuEngine.BlockDraft</c>): the taps of every position before an anchor through <c>fc</c>
/// and the hidden norm are the context, each layer's keys and values made from them (k-normed
/// and turned at their positions); the block (the anchor's token, then mask tokens, through the
/// model's embedding) goes through the layers, each attention and MLP between the two halves of
/// its two-tap convolution, and attends causally to the last window of context and to itself; the
/// rows after the first go through the final norm and the model's head. The loss is each row's
/// cross-entropy against the model's own choice there, row j weighted by exp(−(j − 1)/γ) and by
/// whether it is valid (<see cref="BlockExample.Predicted"/>), normalised by the weight left.
///
/// It is made of the training library's operations only. One anchor's attention is its block's
/// queries against the keys of its last window of context then of its block, causal and
/// windowed with the queries at the end (<see cref="AttentionShape.Queries"/>): exactly what a
/// draft attends to, with scores of block × (context + block) a head. Anchors with the same
/// context length run as one batch.
/// </summary>
public sealed class BlockDrafterTrainer : IDisposable
{
    private readonly IBackend _b;
    private readonly BlockDraftPolicy _p;
    private readonly int _h, _hd, _qDim, _kvDim, _groups, _tapWidth, _vocab;
    private readonly Tensor _head;
    private readonly float _headMultiplier;
    private readonly float? _softcap;
    private readonly Func<int[], float[]> _embedRows;
    private readonly RopeTable _rope;
    private readonly IndexTensor _first2, _last2, _stage0, _stage1, _qCols, _gateCols;
    private readonly List<BlockParameter> _params = new();
    private readonly Dictionary<string, BlockParameter> _byName = new(StringComparer.Ordinal);
    private int _step;

    /// <summary>Row j's weight (j ≥ 1) is exp(−(j − 1)/<see cref="Decay"/>); infinity weighs all alike.</summary>
    public double Decay { get; init; } = 7.0;

    /// <summary>How a block's rows are weighed (<see cref="BlockWeighting"/>): <see cref="Decay"/>'s fixed decay, or
    /// D-PACE's weights from each row's chance of being kept (the drafter's probability of the model's choice, or
    /// 1 − TV against the model's distribution), recomputed every step and constant to the gradient.</summary>
    public BlockWeighting Weighting { get; init; } = BlockWeighting.Decay;

    /// <summary>D-PACE's smoothing α: a row's chance q enters its weight as (1 − α) q + α.</summary>
    public double WeightAlpha { get; init; } = 0.5;

    /// <summary>What each row is scored by (<see cref="BlockTokenLoss"/>). All but cross-entropy need
    /// <see cref="BlockExample.Hidden"/>.</summary>
    public BlockTokenLoss TokenLoss { get; init; } = BlockTokenLoss.CrossEntropy;

    /// <summary>LK-λ's η: λ = exp(−η α).</summary>
    public double LkEta { get; init; } = 3.0;

    /// <summary>Tests: each drafted row's weight before the validity mask and the normalisation, in place of
    /// <see cref="Weighting"/>'s (row r = anchor r / (block − 1), row r % (block − 1) + 1).</summary>
    internal float[]? FixedRowWeights { get; set; }

    /// <summary>Tests: the last run's row weights before the validity mask and the normalisation.</summary>
    internal float[]? LastRowWeights { get; private set; }

    /// <summary>How the engine stores the drafter's keys and values (its KV format): they are rounded
    /// so here, after the key norm and rotation, as the engine rounds them when it writes its cache.</summary>
    public KvRounding KvFormat { get; init; } = KvRounding.F32;

    public IReadOnlyList<BlockParameter> Parameters => _params;

    /// <param name="weights">The drafter's tensors by name (<c>drafter.block</c>'s), as f32.</param>
    /// <param name="head">The model's output head, [vocab, hidden].</param>
    /// <param name="embedRows">The model's embedding of each token (scaled as the model scales it), [n, hidden].</param>
    /// <param name="positions">The longest sequence a step will see, plus a block.</param>
    /// <param name="bf16Head">Holds the head as BF16 on a CUDA backend (half the memory; its products then
    /// read their other operand as BF16 too). The CPU backend keeps it f32.</param>
    public BlockDrafterTrainer(IBackend backend, BlockDraftPolicy policy, int hidden, int tapLayers, IReadOnlyDictionary<string, float[]> weights,
        float[] head, int vocab, double? headMultiplier, float? softcap, Func<int[], float[]> embedRows, int layers, int positions, bool bf16Head = false)
    {
        _b = backend;
        _p = policy;
        _h = hidden;
        _hd = policy.HeadDim;
        _qDim = policy.Heads * policy.HeadDim;
        _kvDim = policy.KvHeads * policy.HeadDim;
        _groups = hidden / policy.ConvGroup;
        _tapWidth = tapLayers * hidden;
        _vocab = vocab;
        _headMultiplier = (float)(headMultiplier ?? 1.0);
        _softcap = softcap;
        _embedRows = embedRows;
        if (policy.Rank != 0)
        {
            throw new ArgumentException("training a block drafter with a pair table is not supported (rank 0 only)");
        }
        _head = backend.Alloc(vocab, hidden);
        backend.Upload(_head, head);
        if (bf16Head && backend is CudaBackend gpu)
        {
            gpu.Pack(_head);
        }
        int rotary = policy.RotaryDim ?? policy.HeadDim;
        _rope = RopeTable.Build(backend, new PositionPartialRope { Theta = policy.RopeTheta, RotaryFactor = (double)rotary / policy.HeadDim },
            policy.HeadDim, policy.RopeInterleaved, positions);
        _first2 = backend.Indices([0, 1]);
        _last2 = backend.Indices([2, 3]);
        // The engine's per-row taps are [stage][tap][group]; the convolution reads [group][tap].
        int g = _groups;
        _stage0 = backend.Indices(Enumerable.Range(0, 2 * g).Select(i => (i % 2) * g + i / 2).ToArray());
        _stage1 = backend.Indices(Enumerable.Range(0, 2 * g).Select(i => 2 * g + (i % 2) * g + i / 2).ToArray());
        // A gated query projection interleaves each head's queries and gate.
        _qCols = backend.Indices(Enumerable.Range(0, _qDim).Select(i => (i / _hd) * 2 * _hd + i % _hd).ToArray());
        _gateCols = backend.Indices(Enumerable.Range(0, _qDim).Select(i => (i / _hd) * 2 * _hd + _hd + i % _hd).ToArray());

        int qProj = policy.OutputGate ? 2 * _qDim : _qDim, inter = policy.Intermediate;
        Add("fc.weight", weights, hidden, _tapWidth);
        Add("hidden_norm.weight", weights, 1, hidden);
        Add("norm.weight", weights, 1, hidden);
        for (int i = 0; i < layers; i++)
        {
            string p = $"layers.{i}.";
            Add(p + "input_layernorm.weight", weights, 1, hidden);
            Add(p + "post_attention_layernorm.weight", weights, 1, hidden);
            Add(p + "self_attn.q_proj.weight", weights, qProj, hidden);
            Add(p + "self_attn.k_proj.weight", weights, _kvDim, hidden);
            Add(p + "self_attn.v_proj.weight", weights, _kvDim, hidden);
            Add(p + "self_attn.o_proj.weight", weights, hidden, _qDim);
            Add(p + "self_attn.q_norm.weight", weights, 1, _hd);
            Add(p + "self_attn.k_norm.weight", weights, 1, _hd);
            Add(p + "mlp.gate_proj.weight", weights, inter, hidden);
            Add(p + "mlp.up_proj.weight", weights, inter, hidden);
            Add(p + "mlp.down_proj.weight", weights, hidden, inter);
            foreach (string conv in new[] { "attention_conv", "mlp_conv" })
            {
                Add(p + conv + ".base_kernel", weights, 4, hidden);
                Add(p + conv + ".kernel_projection.weight", weights, 4 * _groups, hidden);
            }
        }
        _layers = layers;
    }

    private readonly int _layers;

    private void Add(string name, IReadOnlyDictionary<string, float[]> weights, int rows, int cols)
    {
        if (!weights.TryGetValue(name, out var values))
        {
            throw new ArgumentException($"the drafter has no tensor '{name}'");
        }
        if (values.LongLength != (long)rows * cols)
        {
            throw new ArgumentException($"the drafter's '{name}' holds {values.LongLength} values, not {rows} x {cols}");
        }
        var value = _b.Alloc(rows, cols);
        _b.Upload(value, values);
        var p = new BlockParameter
        {
            Name = name,
            Var = new Var(value, true, _b.Zeros(rows, cols)),
            M = _b.Zeros(rows, cols),
            V = _b.Zeros(rows, cols),
        };
        _params.Add(p);
        _byName[name] = p;
    }

    private Var W(string name) => _byName[name].Var;

    /// <summary>
    /// The mean weighted loss over the example's drafted rows; with <paramref name="backward"/> the
    /// parameters' gradients of that loss, times <paramref name="scale"/>, are added to theirs.
    /// </summary>
    public double Run(BlockExample ex, bool backward, float scale = 1f) => Run(ex, backward, scale, null, null);

    /// <summary>The loss, as <see cref="Run(BlockExample, bool, float)"/> without a gradient, and for
    /// each anchor how many of its drafts (each row's best token) match the model's own choices
    /// before the first that does not: what a verify would keep.</summary>
    public (double Loss, int[] Kept) Evaluate(BlockExample ex)
    {
        var kept = new int[ex.Anchors.Length];
        double loss = Run(ex, false, 1f, kept, null);
        return (loss, kept);
    }

    /// <summary>Each anchor's drafts: the best token of each row after the block's first, [anchors, block − 1].</summary>
    public int[] Drafts(BlockExample ex)
    {
        var drafts = new int[ex.Anchors.Length * (_p.Block - 1)];
        Run(ex, false, 1f, new int[ex.Anchors.Length], drafts);
        return drafts;
    }

    private double Run(BlockExample ex, bool backward, float scale, int[]? kept, int[]? drafts = null)
    {
        int n = ex.Tokens.Length, a = ex.Anchors.Length, block = _p.Block, rows = a * block, window = _p.Window;
        if (a == 0)
        {
            return 0;
        }
        if (ex.Taps.LongLength != (long)n * _tapWidth)
        {
            throw new ArgumentException($"the example's taps are {ex.Taps.LongLength} values, not {n} x {_tapWidth}");
        }
        if (ex.Predicted is { } predicted && predicted.Length != n)
        {
            throw new ArgumentException($"the example's model choices are {predicted.Length}, not one for each of its {n} tokens");
        }
        foreach (int s in ex.Anchors)
        {
            if (s < 1 || s + block - 1 >= n)
            {
                throw new ArgumentException($"anchor {s} needs context before it and {block - 1} tokens after it in a sequence of {n}");
            }
        }
        var own = new List<IDisposable>();
        IndexTensor Idx(int[] v)
        {
            var t = _b.Indices(v);
            own.Add(t);
            return t;
        }
        try
        {
            using var tape = new Tape(_b) { Recording = backward };
            float eps = (float)_p.NormEps;
            Var Rms(Var x, string weight, int width) => Ops.Norm(tape, x, NormKind.Rms, width, W(weight), 0f, null, eps);

            // The context: every position's taps, through fc and the hidden norm.
            var tapsT = _b.Alloc(n, _tapWidth);
            _b.Upload(tapsT, ex.Taps);
            var u = Rms(Ops.Linear(tape, tape.Leaf(tapsT, false), W("fc.weight")), "hidden_norm.weight", _h);
            var ctxPos = Idx(Enumerable.Range(0, n).ToArray());

            // The block: the anchor's token then mask tokens, at the anchor's position on.
            var tokens = new int[rows];
            var blockPos = new int[rows];
            for (int i = 0; i < a; i++)
            {
                for (int j = 0; j < block; j++)
                {
                    tokens[i * block + j] = j == 0 ? ex.Tokens[ex.Anchors[i]] : _p.MaskToken;
                    blockPos[i * block + j] = ex.Anchors[i] + j;
                }
            }
            var embedded = _b.Alloc(rows, _h);
            _b.Upload(embedded, _embedRows(tokens));
            var x = tape.Leaf(embedded, false);
            var posB = Idx(blockPos);

            // Each anchor's attention: its block's queries against the keys and values of its last
            // window of context, then of its block, from a table of the context's rows then the block's.
            var byContext = Enumerable.Range(0, a).GroupBy(i => Math.Min(ex.Anchors[i], window)).OrderBy(g => g.Key).ToList();
            var plans = byContext.Select(g =>
            {
                int c = g.Key, len = c + block;
                var members = g.ToArray();
                var kIds = new int[members.Length * len];
                var blockRows = new int[members.Length * block];
                for (int m = 0; m < members.Length; m++)
                {
                    int i = members[m], s = ex.Anchors[i];
                    for (int r = 0; r < len; r++)
                    {
                        kIds[m * len + r] = r < c ? s - c + r : n + i * block + (r - c);
                    }
                    for (int j = 0; j < block; j++)
                    {
                        blockRows[m * block + j] = i * block + j;
                    }
                }
                return (Count: members.Length, Len: len, K: Idx(kIds), Rows: Idx(blockRows));
            }).ToList();
            var ctxRows = Idx(Enumerable.Range(0, n).ToArray());
            var blockInTable = Idx(Enumerable.Range(n, rows).ToArray());

            Var Kv(Var keys) => Ops.KvRound(tape, keys, KvFormat, _p.KvHeads, _hd);

            Var Conv(Var input, string conv, IndexTensor taps, IndexTensor stage, Var dyn) =>
                Ops.DynamicConv(tape, input, Ops.Rows(tape, W(conv + ".base_kernel"), taps), Ops.GatherCols(tape, dyn, stage), a, block, 2, _groups);

            for (int l = 0; l < _layers; l++)
            {
                string p = $"layers.{l}.";
                // The context's keys and values for this layer.
                var kc = Kv(Ops.Rope(tape, Rms(Ops.Linear(tape, u, W(p + "self_attn.k_proj.weight")), p + "self_attn.k_norm.weight", _hd), _rope, ctxPos, _p.KvHeads));
                var vc = Kv(Ops.Linear(tape, u, W(p + "self_attn.v_proj.weight")));

                // The attention, between the two halves of its convolution.
                var h1 = Rms(x, p + "input_layernorm.weight", _h);
                var dyn = Ops.Linear(tape, h1, W(p + "attention_conv.kernel_projection.weight"));
                var hc = Conv(h1, p + "attention_conv", _first2, _stage0, dyn);
                var qf = Ops.Linear(tape, hc, W(p + "self_attn.q_proj.weight"));
                var q = _p.OutputGate ? Ops.GatherCols(tape, qf, _qCols) : qf;
                q = Ops.Rope(tape, Rms(q, p + "self_attn.q_norm.weight", _hd), _rope, posB, _p.Heads);
                var kb = Kv(Ops.Rope(tape, Rms(Ops.Linear(tape, hc, W(p + "self_attn.k_proj.weight")), p + "self_attn.k_norm.weight", _hd), _rope, posB, _p.KvHeads));
                var vb = Kv(Ops.Linear(tape, hc, W(p + "self_attn.v_proj.weight")));
                var kTable = Ops.ScatterRows(tape, [(kc, ctxRows), (kb, blockInTable)], n + rows, _kvDim);
                var vTable = Ops.ScatterRows(tape, [(vc, ctxRows), (vb, blockInTable)], n + rows, _kvDim);
                var parts = new List<(Var, IndexTensor)>();
                foreach (var plan in plans)
                {
                    var shape = new AttentionShape(plan.Count, plan.Len, _p.Heads, _p.KvHeads, _hd,
                        (float)(_p.ScoreScale ?? 1.0 / Math.Sqrt(_hd)), 0f, true, window) { Queries = block };
                    var o = Ops.Attention(tape, Ops.Rows(tape, q, plan.Rows), Ops.Rows(tape, kTable, plan.K), Ops.Rows(tape, vTable, plan.K), shape);
                    parts.Add((o, plan.Rows));
                }
                var ctx = Ops.ScatterRows(tape, parts, rows, _qDim);
                if (_p.OutputGate)
                {
                    ctx = Ops.Mul(tape, ctx, Ops.Act(tape, ActKind.Sigmoid, Ops.GatherCols(tape, qf, _gateCols)));
                }
                var attn = Ops.Linear(tape, ctx, W(p + "self_attn.o_proj.weight"));
                x = Ops.Add(tape, x, Conv(attn, p + "attention_conv", _last2, _stage1, dyn));

                // The MLP, likewise.
                var h2 = Rms(x, p + "post_attention_layernorm.weight", _h);
                var dm = Ops.Linear(tape, h2, W(p + "mlp_conv.kernel_projection.weight"));
                var hm = Conv(h2, p + "mlp_conv", _first2, _stage0, dm);
                var act = Ops.Glu(tape, ActKind.Silu, Ops.Linear(tape, hm, W(p + "mlp.gate_proj.weight")), Ops.Linear(tape, hm, W(p + "mlp.up_proj.weight")));
                x = Ops.Add(tape, x, Conv(Ops.Linear(tape, act, W(p + "mlp.down_proj.weight")), p + "mlp_conv", _last2, _stage1, dm));
            }

            // The rows after each block's first, through the final norm and the head.
            int each = block - 1, drafted = a * each;
            var pick = new int[drafted];
            var targets = new int[drafted];
            var valid = new bool[drafted];
            var teacherAt = new int[drafted];
            for (int i = 0; i < a; i++)
            {
                // Row j counts only while the model agreed with the text at every row before it.
                bool agreed = true;
                for (int j = 1; j < block; j++)
                {
                    int r = i * each + (j - 1), at = ex.Anchors[i] + j;
                    pick[r] = i * block + j;
                    targets[r] = ex.Predicted is { } choice ? choice[at] : ex.Tokens[at];
                    teacherAt[r] = at - 1;
                    valid[r] = agreed;
                    agreed &= targets[r] == ex.Tokens[at];
                }
            }
            var y = Rms(Ops.Rows(tape, x, Idx(pick)), "norm.weight", _h);
            var best = kept is null ? null : new int[drafted];
            bool soft = TokenLoss != BlockTokenLoss.CrossEntropy;
            using var teacher = soft ? TeacherRows(ex, teacherAt) : null;

            // Each row's own loss and chance of being kept first when the weights depend on them; then the weights.
            bool twoPass = soft || Weighting != BlockWeighting.Decay || FixedRowWeights is not null;
            var rowLoss = new double[drafted];
            var accepted = new double[drafted];
            if (twoPass)
            {
                if (soft)
                {
                    SoftLoss(y.Value, teacher!, null, false, 1f, rowLoss, accepted, best);
                }
                else
                {
                    HeadLoss(y.Value, targets, Enumerable.Repeat(1f, drafted).ToArray(), false, 1f, best, rowLoss);
                    for (int r = 0; r < drafted; r++)
                    {
                        accepted[r] = Math.Exp(-rowLoss[r]);
                    }
                }
            }
            var weights = new float[drafted];
            double total = 0;
            for (int i = 0; i < a; i++)
            {
                var w = BlockLosses.PositionWeights(Weighting, accepted.AsSpan(i * each, each), valid.AsSpan(i * each, each), WeightAlpha, Decay);
                for (int k = 0; k < each; k++)
                {
                    int r = i * each + k;
                    double raw = FixedRowWeights is { } fixedW ? (valid[r] ? fixedW[r] : 0) : w[k];
                    weights[r] = (float)raw;
                    total += raw;
                }
            }
            LastRowWeights = (float[])weights.Clone();
            for (int r = 0; r < drafted; r++)
            {
                weights[r] = total > 0 ? (float)(weights[r] / total) : 0f;
            }
            double loss;
            Tensor? dy;
            if (!twoPass)
            {
                (loss, dy) = HeadLoss(y.Value, targets, weights, backward, scale, best);
            }
            else
            {
                loss = 0;
                for (int r = 0; r < drafted; r++)
                {
                    loss += weights[r] * rowLoss[r];
                }
                dy = !backward ? null
                    : soft ? SoftLoss(y.Value, teacher!, weights, true, scale, null, null, null)
                    : HeadLoss(y.Value, targets, weights, true, scale).DHidden;
            }
            if (best is not null)
            {
                if (drafts is not null)
                {
                    Array.Copy(best, drafts, best.Length);
                }
                for (int i = 0; i < a; i++)
                {
                    int k = 0;
                    while (k < each && valid[i * each + k] && best[i * each + k] == targets[i * each + k])
                    {
                        k++;
                    }
                    kept![i] = k;
                }
            }
            if (backward)
            {
                tape.Backward(y, rootGrad: dy);
            }
            dy?.Dispose();
            return loss;
        }
        finally
        {
            foreach (var d in own)
            {
                d.Dispose();
            }
        }
    }

    /// <summary>Σ weight × cross-entropy through the frozen head, a few rows at a time; with
    /// <paramref name="grad"/> the gradient on the rows (times <paramref name="scale"/>).</summary>
    private (double Loss, Tensor? DHidden) HeadLoss(Tensor hidden, int[] targets, float[] weights, bool grad, float scale, int[]? best = null,
        double[]? rowLoss = null)
    {
        int n = hidden.Rows, d = hidden.Cols;
        int chunk = Math.Max(1, (int)Math.Min(n, (64L << 20) / _vocab));
        Tensor? dHidden = grad ? _b.Zeros(n, d) : null;
        double total = 0;
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            using var logits = _b.Alloc(cn, _vocab);
            _b.Gemm(false, true, cn, _vocab, d, _headMultiplier, hidden, (long)r0 * d, d, _head, 0, d, 0f, logits, 0, _vocab);
            Tensor? capped = null;
            if (_softcap is { } cap)
            {
                capped = _b.Alloc(cn, _vocab);
                _b.Softcap(cap, logits, capped);
                _b.Copy(capped, logits);
            }
            if (best is not null)
            {
                using var arg = _b.Alloc(cn, 1);
                _b.RowArgmax(logits, arg);
                var host = arg.ToArray();
                for (int i = 0; i < cn; i++)
                {
                    best[r0 + i] = (int)host[i];
                }
            }
            using var t = _b.Indices(targets.AsSpan(r0, cn));
            using var w = _b.Alloc(cn, 1);
            using var loss = _b.Alloc(cn, 1);
            _b.Upload(w, weights.AsSpan(r0, cn));
            _b.CrossEntropy(logits, t, w, loss);
            // The loss is each row's own (the weight scales only the gradient).
            var nll = loss.ToArray();
            for (int i = 0; i < cn; i++)
            {
                total += (double)nll[i] * weights[r0 + i];
                if (rowLoss is not null)
                {
                    rowLoss[r0 + i] = nll[i];
                }
            }
            if (grad)
            {
                if (capped is not null)
                {
                    using var dRaw = _b.Zeros(cn, _vocab);
                    _b.SoftcapBackward(_softcap!.Value, capped, logits, dRaw);
                    _b.Copy(dRaw, logits);
                }
                _b.Gemm(false, false, cn, d, _vocab, _headMultiplier * scale, logits, 0, _vocab, _head, 0, d, 1f, dHidden!, (long)r0 * d, d);
            }
            capped?.Dispose();
        }
        return (total, dHidden);
    }

    /// <summary>The model's hidden rows each drafted row is scored against, on the backend.</summary>
    private Tensor TeacherRows(BlockExample ex, int[] at)
    {
        var hidden = ex.Hidden ?? throw new ArgumentException($"{TokenLoss} scores rows against the model's distribution: the example needs its Hidden rows");
        if (hidden.LongLength != (long)ex.Tokens.Length * _h)
        {
            throw new ArgumentException($"the example's hidden rows are {hidden.LongLength} values, not {ex.Tokens.Length} x {_h}");
        }
        var rows = new float[(long)at.Length * _h];
        for (int r = 0; r < at.Length; r++)
        {
            Array.Copy(hidden, (long)at[r] * _h, rows, (long)r * _h, _h);
        }
        var t = _b.Alloc(at.Length, _h);
        _b.Upload(t, rows);
        return t;
    }

    /// <summary>Logits of <paramref name="cn"/> hidden rows from <paramref name="r0"/>, as the model's head gives
    /// them (multiplier, then softcap); the uncapped values too when there is a softcap (for its backward).</summary>
    private (Tensor Logits, Tensor? Capped) HeadLogits(Tensor hidden, int r0, int cn)
    {
        int d = hidden.Cols;
        var logits = _b.Alloc(cn, _vocab);
        _b.Gemm(false, true, cn, _vocab, d, _headMultiplier, hidden, (long)r0 * d, d, _head, 0, d, 0f, logits, 0, _vocab);
        if (_softcap is not { } cap)
        {
            return (logits, null);
        }
        var capped = _b.Alloc(cn, _vocab);
        _b.Softcap(cap, logits, capped);
        _b.Copy(capped, logits);
        return (logits, capped);
    }

    /// <summary>
    /// Σ weight × each row's distributional loss (<see cref="TokenLoss"/>) against the model's distribution from
    /// <paramref name="teacher"/>'s rows, a few rows at a time, each row worked out in double precision on the host
    /// (<see cref="BlockLosses.Row"/>). Without <paramref name="weights"/> each row counts once; with
    /// <paramref name="grad"/> (and weights) the gradient on the drafter's rows, times <paramref name="scale"/>.
    /// </summary>
    private Tensor? SoftLoss(Tensor hidden, Tensor teacher, float[]? weights, bool grad, float scale, double[]? rowLoss, double[]? accepted, int[]? best)
    {
        int n = hidden.Rows, d = hidden.Cols;
        int chunk = Math.Max(1, (int)Math.Min(n, (64L << 20) / _vocab));
        Tensor? dHidden = grad ? _b.Zeros(n, d) : null;
        var options = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, ComputeBudget.Cores) };
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            var (logits, capped) = HeadLogits(hidden, r0, cn);
            var (model, modelCapped) = HeadLogits(teacher, r0, cn);
            modelCapped?.Dispose();
            try
            {
                if (best is not null)
                {
                    using var arg = _b.Alloc(cn, 1);
                    _b.RowArgmax(logits, arg);
                    var host = arg.ToArray();
                    for (int i = 0; i < cn; i++)
                    {
                        best[r0 + i] = (int)host[i];
                    }
                }
                var z = logits.ToArray();
                var t = model.ToArray();
                var g = grad ? new float[z.Length] : null;
                int start = r0;
                Parallel.For(0, cn, options, i =>
                {
                    float w = weights is null ? 1f : weights[start + i];
                    if (grad && w == 0f)
                    {
                        return;   // its gradient stays zero
                    }
                    var span = new ReadOnlySpan<float>(z, i * _vocab, _vocab);
                    double l = BlockLosses.Row(TokenLoss, span, new ReadOnlySpan<float>(t, i * _vocab, _vocab),
                        grad ? new Span<float>(g, i * _vocab, _vocab) : Span<float>.Empty, w * scale, LkEta, out double acc);
                    if (rowLoss is not null) rowLoss[start + i] = l;
                    if (accepted is not null) accepted[start + i] = acc;
                });
                if (grad)
                {
                    _b.Upload(logits, g);
                    if (capped is not null)
                    {
                        using var dRaw = _b.Zeros(cn, _vocab);
                        _b.SoftcapBackward(_softcap!.Value, capped, logits, dRaw);
                        _b.Copy(dRaw, logits);
                    }
                    _b.Gemm(false, false, cn, d, _vocab, _headMultiplier, logits, 0, _vocab, _head, 0, d, 1f, dHidden!, (long)r0 * d, d);
                }
            }
            finally
            {
                logits.Dispose();
                capped?.Dispose();
                model.Dispose();
            }
        }
        return dHidden;
    }

    /// <summary>
    /// The model's top token for each of <paramref name="rows"/> final-normed hidden rows ([rows, hidden],
    /// as the model's head reads them), through the head this trainer holds: what a prefill's every
    /// row would choose, for <see cref="BlockExample.Predicted"/>.
    /// </summary>
    public int[] Predict(ReadOnlySpan<float> hidden, int rows)
    {
        if (hidden.Length != (long)rows * _h)
        {
            throw new ArgumentException($"{hidden.Length} values are not {rows} rows of {_h}");
        }
        var result = new int[rows];
        int chunk = Math.Max(1, (int)Math.Min(rows, (64L << 20) / _vocab));
        for (int r0 = 0; r0 < rows; r0 += chunk)
        {
            int cn = Math.Min(chunk, rows - r0);
            using var x = _b.Alloc(cn, _h);
            _b.Upload(x, hidden.Slice(r0 * _h, cn * _h));
            using var logits = _b.Alloc(cn, _vocab);
            // A positive multiplier and a softcap (increasing) do not move the largest logit.
            _b.Gemm(false, true, cn, _vocab, _h, _headMultiplier, x, 0, _h, _head, 0, _h, 0f, logits, 0, _vocab);
            using var arg = _b.Alloc(cn, 1);
            _b.RowArgmax(logits, arg);
            var host = arg.ToArray();
            for (int i = 0; i < cn; i++)
            {
                result[r0 + i] = (int)host[i];
            }
        }
        return result;
    }

    /// <summary>The square root of Σ‖gradient‖².</summary>
    public double GradNorm() => Math.Sqrt(_params.Sum(p => _b.SumSquares(p.Var.Grad!)));

    /// <summary>One AdamW step from the gradients collected, then the gradients cleared. A gradient
    /// whose norm is over <paramref name="clip"/> (when positive) is scaled down to it first.</summary>
    public void Update(float lr, float clip = 1f, float beta1 = 0.9f, float beta2 = 0.95f, float eps = 1e-8f, float weightDecay = 0f)
    {
        _step++;
        double norm = GradNorm();
        if (clip > 0 && norm > clip)
        {
            float s = (float)(clip / norm);
            foreach (var p in _params)
            {
                _b.Axpby(0f, p.Var.Grad!, s, p.Var.Grad!);
            }
        }
        float bias1 = (float)(1 - Math.Pow(beta1, _step)), bias2 = (float)(1 - Math.Pow(beta2, _step));
        foreach (var p in _params)
        {
            _b.AdamW(p.Var.Value, p.Var.Grad!, p.M, p.V, lr, beta1, beta2, eps, weightDecay, bias1, bias2);
            _b.Fill(p.Var.Grad!, 0f);
        }
    }

    public void ZeroGrads()
    {
        foreach (var p in _params)
        {
            _b.Fill(p.Var.Grad!, 0f);
        }
    }

    /// <summary>The block's rows (the policy's block).</summary>
    public int Block => _p.Block;

    /// <summary>Updates taken so far.</summary>
    public int Steps => _step;

    /// <summary>
    /// Writes every tensor's value and AdamW moments and the step count to <paramref name="folder"/>
    /// (one file, replaced whole), so a run can resume at a step boundary (<see cref="LoadState"/>).
    /// </summary>
    public void SaveState(string folder)
    {
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "drafter-state.bin");
        using (var w = new BinaryWriter(File.Create(path + ".new")))
        {
            w.Write("amql-block-drafter-state-1");
            w.Write(_step);
            w.Write(_params.Count);
            foreach (var p in _params)
            {
                w.Write(p.Name);
                foreach (var t in new[] { p.Var.Value, p.M, p.V })
                {
                    var values = t.ToArray();
                    w.Write(values.LongLength);
                    w.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
                }
            }
        }
        File.Move(path + ".new", path, overwrite: true);
    }

    /// <summary>Reads what <see cref="SaveState"/> wrote; the drafter's shape must be the same.</summary>
    public void LoadState(string folder)
    {
        using var r = new BinaryReader(File.OpenRead(Path.Combine(folder, "drafter-state.bin")));
        if (r.ReadString() != "amql-block-drafter-state-1")
        {
            throw new InvalidDataException("not a block drafter state");
        }
        int step = r.ReadInt32(), count = r.ReadInt32();
        if (count != _params.Count)
        {
            throw new InvalidDataException($"the state holds {count} tensors, the drafter {_params.Count}");
        }
        for (int i = 0; i < count; i++)
        {
            string name = r.ReadString();
            var p = _byName.TryGetValue(name, out var found) ? found : throw new InvalidDataException($"the drafter has no tensor '{name}'");
            foreach (var t in new[] { p.Var.Value, p.M, p.V })
            {
                long n = r.ReadInt64();
                if (n != t.Length)
                {
                    throw new InvalidDataException($"'{name}' holds {n} values in the state, {t.Length} in the drafter");
                }
                var values = new float[n];
                r.BaseStream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
                _b.Upload(t, values);
            }
        }
        _step = step;
    }

    /// <summary>The drafter's tensors as trained, by name.</summary>
    public Dictionary<string, float[]> Weights() => _params.ToDictionary(p => p.Name, p => p.Var.Value.ToArray(), StringComparer.Ordinal);

    public void Dispose()
    {
        foreach (var p in _params)
        {
            p.Dispose();
        }
        _head.Dispose();
        _rope.Dispose();
        foreach (var t in new[] { _first2, _last2, _stage0, _stage1, _qCols, _gateCols })
        {
            t.Dispose();
        }
    }
}

/// <summary>One trained tensor of a block drafter, its gradient and its optimiser moments.</summary>
public sealed class BlockParameter : IDisposable
{
    public required string Name { get; init; }
    public required Var Var { get; init; }
    public required Tensor M { get; init; }
    public required Tensor V { get; init; }

    public void Dispose()
    {
        Var.Value.Dispose();
        Var.Grad?.Dispose();
        M.Dispose();
        V.Dispose();
    }
}
