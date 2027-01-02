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
    internal Tensor? ResidentTaps { get; init; }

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
public sealed partial class BlockDrafterTrainer : IDisposable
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

    /// <summary>
    /// The path selector's share of the loss (a drafter with a pair table, <see cref="BlockDraftPolicy.Rank"/> &gt; 0):
    /// each valid row whose model choice is among the drafter's top <see cref="BlockDraftPolicy.TopK"/> adds this
    /// times its weight times the cross-entropy over those candidates of S(a, b) = U(b) + ⟨A(a) ⊙ H(h), B(b)⟩,
    /// a the model's choice before the row (the anchor's token for row 1), U the drafter's own logits and h its
    /// final-normed row. Zero leaves the selector out (its tensors are then not updated). Set between steps (a
    /// warm-up and ramp).
    /// </summary>
    public double SelectorWeight { get; set; } = 1.0;

    /// <summary>The selector's loss reaches its own tensors only. Otherwise (SpecForge's default, coupled) it also
    /// reaches the drafter through h and through the unary scores U.</summary>
    public bool SelectorStopGradient { get; init; }

    /// <summary>Tests: each drafted row's weight before the validity mask and the normalisation, in place of
    /// <see cref="Weighting"/>'s (row r = anchor r / (block − 1), row r % (block − 1) + 1).</summary>
    internal float[]? FixedRowWeights { get; set; }

    /// <summary>Tests: the last run's row weights before the validity mask and the normalisation.</summary>
    internal float[]? LastRowWeights { get; private set; }

    /// <summary>The last run's own loss at each drafted row (row r = anchor r / (block − 1), row r % (block − 1) + 1),
    /// whatever its weight, and whether the row counted (the model agreed with the text at every row before it,
    /// unless <see cref="MaskAfterMismatch"/> is off). For studying a drafter; training reads neither.</summary>
    public double[]? LastRowLosses { get; private set; }

    /// <inheritdoc cref="LastRowLosses"/>
    public bool[]? LastRowCounted { get; private set; }

    /// <summary>The last run's selector loss: its weighted cross-entropy over the candidates, before
    /// <see cref="SelectorWeight"/>; 0 when the selector was not trained in it.</summary>
    public double LastSelectorLoss { get; private set; }

    /// <summary>Rows the selector's loss looked at (counted, weighted), and those of them whose target was among the
    /// head's top k: the selector learns only from the second. Running totals over every pass, forward-only ones
    /// included; the caller resets them. A statistic only.</summary>
    public long SelectorRowsSeen { get; set; }
    public long SelectorRowsInTop { get; set; }

    /// <summary>Whether a row counts only while the model agreed with the text at every row before it (the
    /// default); off, every row is scored against the model's choice there, given the text before it.</summary>
    public bool MaskAfterMismatch { get; set; } = true;

    /// <summary>Whether drafts (<see cref="Drafts"/>, <see cref="Evaluate"/>) follow the path selector, as the engine
    /// walks it, when the drafter has one (the default); off, each row's own best token.</summary>
    public bool DraftWithSelector { get; set; } = true;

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
    /// <param name="forwardOnly">Holds the weights alone, with no gradients and no optimiser state: for scoring a drafter
    /// (<see cref="Evaluate"/>, <see cref="Drafts"/>, <see cref="LoadWeights"/>); <see cref="Update"/> then refuses.</param>
    public BlockDrafterTrainer(IBackend backend, BlockDraftPolicy policy, int hidden, int tapLayers, IReadOnlyDictionary<string, float[]> weights,
        float[] head, int vocab, double? headMultiplier, float? softcap, Func<int[], float[]> embedRows, int layers, int positions, bool bf16Head = false,
        bool forwardOnly = false, BlockTeacher? teacher = null)
        : this(backend, policy, hidden, tapLayers, name => weights.TryGetValue(name, out var values)
            ? values : throw new ArgumentException($"the drafter has no tensor '{name}'"), head, vocab, headMultiplier,
            softcap, embedRows, layers, positions, bf16Head, forwardOnly, teacher) { }

    /// <summary>Load one parameter at a time so the host need not retain a widened copy of the stack.</summary>
    public BlockDrafterTrainer(IBackend backend, BlockDraftPolicy policy, int hidden, int tapLayers, Func<string, float[]> load,
        float[] head, int vocab, double? headMultiplier, float? softcap, Func<int[], float[]> embedRows, int layers, int positions,
        bool bf16Head = false, bool forwardOnly = false, BlockTeacher? teacher = null)
    {
        if (teacher is { TileRows: <= 0 }) throw new ArgumentOutOfRangeException(nameof(teacher));
        _b = backend;
        ForwardOnly = forwardOnly;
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
        _teacher = teacher;
        _head = backend.Alloc(teacher is null ? vocab : Math.Min(vocab, teacher.TileRows), hidden);
        if (teacher is null) backend.Upload(_head, head);
        if (teacher is null && bf16Head && backend is CudaBackend gpu)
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

        foreach (var (name, rows, cols) in ParameterShapes(policy, hidden, tapLayers, vocab, layers))
        {
            Add(name, load(name), rows, cols);
        }
        _layers = layers;
    }

    /// <summary>The drafter's trained tensors, by name, with their shapes as the trainer holds them: the one list the
    /// trainer is built from and its memory plan (<see cref="BlockDrafterMemory"/>) counts.</summary>
    public static IEnumerable<(string Name, int Rows, int Cols)> ParameterShapes(BlockDraftPolicy policy, int hidden, int tapLayers, int vocab, int layers)
    {
        int hd = policy.HeadDim, qDim = policy.Heads * hd, kvDim = policy.KvHeads * hd, groups = hidden / policy.ConvGroup;
        int qProj = policy.OutputGate ? 2 * qDim : qDim, inter = policy.Intermediate;
        yield return ("fc.weight", hidden, tapLayers * hidden);
        yield return ("hidden_norm.weight", 1, hidden);
        yield return ("norm.weight", 1, hidden);
        for (int i = 0; i < layers; i++)
        {
            string p = $"layers.{i}.";
            yield return (p + "input_layernorm.weight", 1, hidden);
            yield return (p + "post_attention_layernorm.weight", 1, hidden);
            yield return (p + "self_attn.q_proj.weight", qProj, hidden);
            yield return (p + "self_attn.k_proj.weight", kvDim, hidden);
            yield return (p + "self_attn.v_proj.weight", kvDim, hidden);
            yield return (p + "self_attn.o_proj.weight", hidden, qDim);
            yield return (p + "self_attn.q_norm.weight", 1, hd);
            yield return (p + "self_attn.k_norm.weight", 1, hd);
            yield return (p + "mlp.gate_proj.weight", inter, hidden);
            yield return (p + "mlp.up_proj.weight", inter, hidden);
            yield return (p + "mlp.down_proj.weight", hidden, inter);
            foreach (string conv in new[] { "attention_conv", "mlp_conv" })
            {
                yield return (p + conv + ".base_kernel", 4, hidden);
                yield return (p + conv + ".kernel_projection.weight", 4 * groups, hidden);
            }
        }
        if (policy.Rank > 0)
        {
            // The path selector (DFlash 2's pair-score lattice): S(a, b) = U(b) + ⟨A(a) ⊙ H(h), B(b)⟩.
            yield return (SelectorProjection, policy.Rank, hidden);
            yield return (SelectorPredecessors, vocab, policy.Rank);
            yield return (SelectorSuccessors, vocab, policy.Rank);
        }
    }

    /// <summary>Whether the trainer holds the weights alone (<c>forwardOnly</c>): it scores, it does not step.</summary>
    public bool ForwardOnly { get; }

    /// <summary>Bytes of the device tensors the trainer holds between steps: each parameter with its gradient and
    /// optimiser state, the head and the rotary table. What <see cref="BlockDrafterMemory.Of"/>'s parameter part counts.</summary>
    public long HeldBytes => _params.Sum(p => new[] { p.Var.Value, p.Var.Grad, p.M, p.V, p.RowV, p.RowW }.Sum(t => t is null ? 0L : 4L * t.Length))
        + (_head.Packed != IntPtr.Zero ? 2L : 4L) * _head.Length + 4L * (_rope.Self.Length + _rope.Other.Length);

    internal const string SelectorProjection = "candidate_selector.hidden_projection.weight";
    internal const string SelectorPredecessors = "candidate_selector.predecessor_codebook";
    internal const string SelectorSuccessors = "candidate_selector.successor_codebook";

    private readonly int _layers;

    private void Add(string name, float[] values, int rows, int cols)
    {
        if (values.LongLength != (long)rows * cols)
        {
            throw new ArgumentException($"the drafter's '{name}' holds {values.LongLength} values, not {rows} x {cols}");
        }
        var value = _b.Alloc(rows, cols);
        _b.Upload(value, values);
        var p = ForwardOnly
            ? new BlockParameter { Name = name, Var = new Var(value, false) }
            : new BlockParameter
            {
                Name = name,
                Var = new Var(value, true, _b.Zeros(rows, cols)),
                M = _b.Zeros(rows, cols),
                // Optimizer is set after construction. Only vectors are certain to need AdamW's V.
                V = rows >= 2 && cols >= 2 ? null : _b.Zeros(rows, cols),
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

    /// <summary>The drafter's own loss (as <see cref="Run(BlockExample, bool, float)"/> without a gradient, less the
    /// selector's term), the selector's loss apart (<see cref="LastSelectorLoss"/>, unweighted, 0 without a selector),
    /// and for each anchor how many of its drafts (each row's best token) match the model's own choices before the
    /// first that does not: what a verify would keep. Apart, so a held-out curve means one thing whatever
    /// <see cref="SelectorWeight"/> stands at.</summary>
    public (double Loss, double Selector, int[] Kept) Evaluate(BlockExample ex)
    {
        var kept = new int[ex.Anchors.Length];
        double loss = Run(ex, false, 1f, kept, null);
        double selector = LastSelectorLoss;
        return (loss - SelectorWeight * selector, selector, kept);
    }

    /// <summary>Each anchor's drafts: the best token of each row after the block's first, [anchors, block − 1].</summary>
    public int[] Drafts(BlockExample ex)
    {
        var drafts = new int[ex.Anchors.Length * (_p.Block - 1)];
        Run(ex, false, 1f, new int[ex.Anchors.Length], drafts);
        return drafts;
    }

    /// <summary>Each anchor's drafts, as <see cref="Drafts"/>, and each drafted row's margin: its best logit less
    /// its second (as the head gives them, before any selector).</summary>
    public (int[] Drafts, float[] Margins) DraftsWithMargins(BlockExample ex)
    {
        var drafts = new int[ex.Anchors.Length * (_p.Block - 1)];
        _margins = new float[drafts.Length];
        try
        {
            Run(ex, false, 1f, new int[ex.Anchors.Length], drafts);
            return (drafts, _margins);
        }
        finally
        {
            _margins = null;
        }
    }

    private float[]? _margins;

    /// <summary>
    /// The trainer's drafts and margins for a long example, a group of anchors at a time, each over only the tokens
    /// its window reaches: [first anchor − window, last anchor + block). The drafter attends no further back and its
    /// rotary scores depend on positions' differences only, so the drafts are the same as over the whole sequence,
    /// with the trainer's memory that of a short one.
    /// </summary>
    public (int[] Drafts, float[] Margins) CroppedDraftsWithMargins(BlockExample ex)
    {
        int window = _p.Window, block = _p.Block;
        if (ex.Tokens.Length <= 2 * window)
        {
            return DraftsWithMargins(ex);
        }
        int each = block - 1, width = ex.Taps.Length / ex.Tokens.Length;
        var drafts = new int[ex.Anchors.Length * each];
        var margins = new float[drafts.Length];
        for (int a0 = 0; a0 < ex.Anchors.Length;)
        {
            int a1 = a0;
            while (a1 + 1 < ex.Anchors.Length && ex.Anchors[a1 + 1] - ex.Anchors[a0] < window) a1++;
            int from = Math.Max(0, ex.Anchors[a0] - window), to = Math.Min(ex.Tokens.Length, ex.Anchors[a1] + block);
            int hidden = ex.Hidden is { } h ? h.Length / ex.Tokens.Length : 0;
            var part = new BlockExample
            {
                Tokens = ex.Tokens[from..to],
                Taps = ex.Taps.AsSpan(from * width, (to - from) * width).ToArray(),
                Anchors = ex.Anchors[a0..(a1 + 1)].Select(x => x - from).ToArray(),
                Predicted = ex.Predicted?[from..to],
                Hidden = ex.Hidden is { } hv ? hv.AsSpan(from * hidden, (to - from) * hidden).ToArray() : null,
            };
            var (d, m) = DraftsWithMargins(part);
            Array.Copy(d, 0, drafts, a0 * each, d.Length);
            Array.Copy(m, 0, margins, a0 * each, m.Length);
            a0 = a1 + 1;
        }
        return (drafts, margins);
    }

    private double Run(BlockExample ex, bool backward, float scale, int[]? kept, int[]? drafts = null)
    {
        LastSelectorLoss = 0;
        if (ex.Anchors.Length == 0)
        {
            return 0;
        }
        Check(ex);
        var own = new List<IDisposable>();
        try
        {
            using var contextTape = new Tape(_b) { Recording = backward };
            var context = Context(contextTape, ex, own);
            double loss = Blocks(contextTape, context, ex, backward, scale, kept, drafts);
            if (backward)
            {
                contextTape.BackwardFromGrads();
            }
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

    /// <summary>
    /// <see cref="Run(BlockExample, bool, float)"/> with a gradient for a sequence's anchors, <paramref name="chunk"/>
    /// anchors at a time against one context: the sequence's taps go through <c>fc</c> and each layer's keys and values
    /// once, every chunk's blocks attend to them, and their gradients are gathered and run back through the context
    /// once. Each chunk's loss is its own mean, counted by its share of the anchors (as a step counts its examples);
    /// the result is that mean. <see cref="LastRowLosses"/> and the like are the last chunk's. It equals the chunks run
    /// apart (each by <see cref="Run(BlockExample, bool, float)"/> with the same shares); it equals one Run over every
    /// anchor only when each anchor's row weights add up alike, which masked rows (the agreement mask, or a weighting by
    /// the weight left) need not, since each chunk is normalised over its own rows.
    /// </summary>
    public double RunSequence(BlockExample ex, int chunk, float scale = 1f)
    {
        int a = ex.Anchors.Length;
        if (a == 0)
        {
            return 0;
        }
        if (chunk < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(chunk), chunk, "a chunk is at least one anchor");
        }
        Check(ex);
        var own = new List<IDisposable>();
        try
        {
            using var contextTape = new Tape(_b);
            var context = Context(contextTape, ex, own);
            double loss = 0;
            for (int a0 = 0; a0 < a; a0 += chunk)
            {
                var part = new BlockExample
                {
                    Tokens = ex.Tokens, Taps = ex.Taps, Anchors = ex.Anchors[a0..Math.Min(a, a0 + chunk)], Predicted = ex.Predicted, Hidden = ex.Hidden,
                };
                float share = (float)part.Anchors.Length / a;
                loss += share * Blocks(contextTape, context, part, true, scale * share, null, null);
            }
            contextTape.BackwardFromGrads();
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

    /// <summary>A sequence's context as every layer reads it: the taps through <c>fc</c> and the hidden norm, and each
    /// layer's keys and values over its positions.</summary>
    private sealed record BlockContext(Var[] Keys, Var[] Values, IndexTensor Rows);

    private void Check(BlockExample ex)
    {
        int n = ex.Tokens.Length, block = _p.Block;
        if ((ex.ResidentTaps?.Length ?? ex.Taps.LongLength) != (long)n * _tapWidth)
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
    }

    private BlockContext Context(Tape tape, BlockExample ex, List<IDisposable> own)
    {
        int n = ex.Tokens.Length;
        IndexTensor Idx(int[] v)
        {
            var t = _b.Indices(v);
            own.Add(t);
            return t;
        }
        float eps = (float)_p.NormEps;
        Var Rms(Var x, string weight, int width) => Ops.Norm(tape, x, NormKind.Rms, width, W(weight), 0f, null, eps);

        // Every position's taps, through fc and the hidden norm.
        var taps = ex.ResidentTaps is { } resident
            ? tape.Input(resident, false)
            : tape.Leaf(_b.Alloc(n, _tapWidth), false);
        if (ex.ResidentTaps is null) _b.Upload(taps.Value, ex.Taps);
        var u = Rms(Ops.Linear(tape, taps, W("fc.weight")), "hidden_norm.weight", _h);
        var ctxPos = Idx(Enumerable.Range(0, n).ToArray());
        var keys = new Var[_layers];
        var values = new Var[_layers];
        for (int l = 0; l < _layers; l++)
        {
            string p = $"layers.{l}.";
            keys[l] = Ops.KvRound(tape, Ops.Rope(tape, Rms(Ops.Linear(tape, u, W(p + "self_attn.k_proj.weight")), p + "self_attn.k_norm.weight", _hd), _rope, ctxPos, _p.KvHeads),
                KvFormat, _p.KvHeads, _hd);
            values[l] = Ops.KvRound(tape, Ops.Linear(tape, u, W(p + "self_attn.v_proj.weight")), KvFormat, _p.KvHeads, _hd);
        }
        return new BlockContext(keys, values, ctxPos);
    }

    /// <summary>The blocks of <paramref name="ex"/>'s anchors against <paramref name="context"/>, on a tape whose
    /// gradients for the context's values are gathered on <paramref name="contextTape"/>: the loss, and with
    /// <paramref name="backward"/> the gradients (times <paramref name="scale"/>) run back as far as the context.</summary>
    private double Blocks(Tape contextTape, BlockContext context, BlockExample ex, bool backward, float scale, int[]? kept, int[]? drafts)
    {
        // Every pass with a gradient comes through here (Run, RunSequence and the draws across sequences).
        if (backward && ForwardOnly)
        {
            throw new InvalidOperationException("a forward-only drafter keeps no gradients");
        }
        int n = ex.Tokens.Length, a = ex.Anchors.Length, block = _p.Block, rows = a * block, window = _p.Window;
        var own = new List<IDisposable>();
        IndexTensor Idx(int[] v)
        {
            var t = _b.Indices(v);
            own.Add(t);
            return t;
        }
        try
        {
            using var tape = new Tape(_b) { Recording = backward, Parent = contextTape };
            float eps = (float)_p.NormEps;
            Var Rms(Var x, string weight, int width) => Ops.Norm(tape, x, NormKind.Rms, width, W(weight), 0f, null, eps);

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
            if (_teacher is null) _b.Upload(embedded, _embedRows(tokens));
            else _teacher.Embed(tokens, embedded);
            var x = tape.Leaf(embedded, false);
            var posB = Idx(blockPos);

            // Each anchor's attention: its block's queries against the keys and values of its last
            // window of context, then of its block, from a table of the context's rows then the block's.
            var byContext = Enumerable.Range(0, a).GroupBy(i => Math.Min(ex.Anchors[i], window)).OrderBy(g => g.Key).ToList();
            var plans = (FusedAttention ? [] : byContext).Select(g =>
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
            var ctxRows = context.Rows;
            var blockInTable = Idx(Enumerable.Range(n, rows).ToArray());
            var anchorIdx = FusedAttention ? Idx(ex.Anchors) : null;

            Var Kv(Var keys) => Ops.KvRound(tape, keys, KvFormat, _p.KvHeads, _hd);

            Var Conv(Var input, string conv, IndexTensor taps, IndexTensor stage, Var dyn) =>
                Ops.DynamicConv(tape, input, Ops.Rows(tape, W(conv + ".base_kernel"), taps), Ops.GatherCols(tape, dyn, stage), a, block, 2, _groups);

            for (int l = 0; l < _layers; l++)
            {
                string p = $"layers.{l}.";
                // The context's keys and values for this layer (made once, on the context's tape).
                var kc = context.Keys[l];
                var vc = context.Values[l];

                // The attention, between the two halves of its convolution.
                var h1 = Rms(x, p + "input_layernorm.weight", _h);
                var dyn = Ops.Linear(tape, h1, W(p + "attention_conv.kernel_projection.weight"));
                var hc = Conv(h1, p + "attention_conv", _first2, _stage0, dyn);
                var qf = Ops.Linear(tape, hc, W(p + "self_attn.q_proj.weight"));
                var q = _p.OutputGate ? Ops.GatherCols(tape, qf, _qCols) : qf;
                q = Ops.Rope(tape, Rms(q, p + "self_attn.q_norm.weight", _hd), _rope, posB, _p.Heads);
                var kb = Kv(Ops.Rope(tape, Rms(Ops.Linear(tape, hc, W(p + "self_attn.k_proj.weight")), p + "self_attn.k_norm.weight", _hd), _rope, posB, _p.KvHeads));
                var vb = Kv(Ops.Linear(tape, hc, W(p + "self_attn.v_proj.weight")));
                Var ctx;
                if (FusedAttention)
                {
                    // Read in place from the context's rows and the blocks' (IBackend.BlockAttention.cs).
                    ctx = Ops.BlockAttention(tape, q, kc, vc, kb, vb, anchorIdx!,
                        new BlockAttentionShape(_p.Heads, _p.KvHeads, _hd, (float)(_p.ScoreScale ?? 1.0 / Math.Sqrt(_hd)), window, block));
                }
                else
                {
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
                    ctx = Ops.ScatterRows(tape, parts, rows, _qDim);
                }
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
                    agreed &= !MaskAfterMismatch || targets[r] == ex.Tokens[at];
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
                (loss, dy) = HeadLoss(y.Value, targets, weights, backward, scale, best, rowLoss);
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
            LastRowLosses = rowLoss;
            LastRowCounted = valid;
            if (_margins is { } margins)
            {
                var (_, top) = TopCandidates(y.Value);
                int k = _p.TopK;
                for (int r = 0; r < margins.Length; r++) margins[r] = top[r * k] - top[r * k + 1];
            }
            if (_p.Rank > 0 && (best is not null || SelectorWeight > 0))
            {
                // The drafts then follow the selector's path, as the engine walks it (amqe_candidate_walk).
                var (cand, unary) = TopCandidates(y.Value);
                if (best is not null && DraftWithSelector)
                {
                    WalkSelector(y.Value, cand, unary, ex, each, best);
                }
                if (SelectorWeight > 0)
                {
                    double selector = SelectorLoss(y.Value, cand, unary, ex, targets, valid, weights, each, backward, scale, dy);
                    LastSelectorLoss += selector;
                    loss += SelectorWeight * selector;
                }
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
            Project(hidden, r0, cn, logits);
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
                ProjectGradient(logits, dHidden!, r0, cn, _headMultiplier * scale);
            }
            capped?.Dispose();
        }
        return (total, dHidden);
    }

    /// <summary>Each row's top <see cref="BlockDraftPolicy.TopK"/> tokens by the drafter's logits (as the head gives
    /// them), best first, and their log-probabilities under those logits: [rows × k] each. Log-probabilities, not the
    /// logits: they differ by a constant a row, which neither the selector's softmax over a row's candidates, its walk
    /// nor a margin sees. The top-k runs on the backend; only the ids and values come back.</summary>
    private (int[] Ids, float[] Values) TopCandidates(Tensor hidden)
    {
        int n = hidden.Rows, k = _p.TopK;
        var ids = new int[n * k];
        var values = new float[n * k];
        int chunk = Math.Max(1, (int)Math.Min(n, (64L << 20) / _vocab));
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            var (logits, capped) = HeadLogits(hidden, r0, cn);
            try
            {
                if (!(_deviceTopK && DeviceTopCandidates(logits, k, ids, values, r0 * k)))
                {
                    HostTopCandidates(logits, k, ids, values, r0 * k);
                }
            }
            finally
            {
                logits.Dispose();
                capped?.Dispose();
            }
        }
        return (ids, values);
    }

    // Off once the native library is found without the top-k kernel (an older build): the host's top-k then.
    private bool _deviceTopK = true;

    /// <summary>Which top-k the selector uses, and why: tries the backend's kernel on a one-row block, so a caller can
    /// say it in a run's first lines (the host's fall-back downloads every row's logits). Null without a selector.</summary>
    public string? SelectorTopKPath()
    {
        if (_p.Rank <= 0)
        {
            return null;
        }
        int k = _p.TopK;
        using var logits = _b.Zeros(1, k + 1);
        var ids = new int[k];
        var values = new float[k];
        return _deviceTopK && DeviceTopCandidates(logits, k, ids, values, 0)
            ? $"the backend's ({_b.Kind}): only the top {k} ids and values come back"
            : $"the host's: the native library has no top-k kernel (amqt_loop_teachers, from ef93f9b8 on), so every row's {_vocab:N0} logits are downloaded";
    }

    /// <summary>Each row's top k by the backend's top-k (<see cref="IBackend.LoopTeachers"/>, ties to the lower index):
    /// only [rows, k] ids and log-probabilities come back, not the rows' logits. False when the native library has no
    /// such kernel.</summary>
    private bool DeviceTopCandidates(Tensor logits, int k, int[] ids, float[] values, int at)
    {
        int cn = logits.Rows;
        try
        {
            using var none = _b.Indices(Enumerable.Repeat(-1, cn).ToArray());
            using var topIds = _b.Alloc(cn, k);
            using var topLogp = _b.Alloc(cn, k);
            using var stop = _b.Alloc(cn, 1);
            using var nll = _b.Alloc(cn, 1);
            _b.LoopTeachers(logits, none, null, k, topIds, topLogp, stop, nll);
            var fi = topIds.ToArray();
            topLogp.ToArray().CopyTo(values, at);
            for (int j = 0; j < fi.Length; j++)
            {
                ids[at + j] = (int)fi[j];
            }
            return true;
        }
        catch (EntryPointNotFoundException)
        {
            _deviceTopK = false;
            return false;
        }
    }

    private static void HostTopCandidates(Tensor logits, int k, int[] ids, float[] values, int at)
    {
        int cn = logits.Rows, vocab = logits.Cols;
        var z = logits.ToArray();
        Parallel.For(0, cn, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, ComputeBudget.Cores) }, i =>
        {
            var topV = new float[k];
            var topI = new int[k];
            Array.Fill(topV, float.NegativeInfinity);
            Array.Fill(topI, -1);
            for (int v = 0; v < vocab; v++)
            {
                float x = z[(long)i * vocab + v];
                if (x <= topV[k - 1]) continue;
                int p = k - 1;
                while (p > 0 && x > topV[p - 1])
                {
                    topV[p] = topV[p - 1];
                    topI[p] = topI[p - 1];
                    p--;
                }
                topV[p] = x;
                topI[p] = v;
            }
            // As log-probabilities, so both paths give the same values (the selector and the walk read only
            // differences within a row).
            double max = topV[0], sum = 0;
            for (int v = 0; v < vocab; v++) sum += Math.Exp(z[(long)i * vocab + v] - max);
            double lse = max + Math.Log(sum);
            for (int c = 0; c < k; c++) values[at + i * k + c] = topI[c] < 0 ? float.NegativeInfinity : (float)(topV[c] - lse);
            Array.Copy(topI, 0, ids, at + i * k, k);
        });
    }

    /// <summary>⟨A(pred) ⊙ H(rows of hy), B(candidates)⟩ for each of <paramref name="pred"/>'s rows and its k candidates.</summary>
    private Var Transitions(Tape t, Var hy, int[] pred, int[] candidates, List<IDisposable> own)
    {
        int k = _p.TopK, m = pred.Length;
        IndexTensor Idx(int[] v)
        {
            var x = _b.Indices(v);
            own.Add(x);
            return x;
        }
        var rep = new int[m * k];
        for (int i = 0; i < m * k; i++) rep[i] = i / k;
        var ctx = Ops.Mul(t, Ops.Rows(t, W(SelectorPredecessors), Idx(pred)), hy);
        var ones = _b.Alloc(1, _p.Rank);
        _b.Fill(ones, 1f);
        return Ops.Linear(t, Ops.Mul(t, Ops.Rows(t, ctx, Idx(rep)), Ops.Rows(t, W(SelectorSuccessors), Idx(candidates))), t.Leaf(ones, false));
    }

    /// <summary>The selector's greedy walk over each block's candidates (the engine's): row j picks the candidate
    /// with the best S(a, b), a the token row j − 1 picked (the anchor's token for row 1).</summary>
    private void WalkSelector(Tensor y, int[] cand, float[] unary, BlockExample ex, int each, int[] best)
    {
        int k = _p.TopK, a = best.Length / each;
        var own = new List<IDisposable>();
        try
        {
            using var t = new Tape(_b) { Recording = false };
            var hy = Ops.Linear(t, t.Input(y, false), W(SelectorProjection));
            var prev = Enumerable.Range(0, a).Select(i => ex.Tokens[ex.Anchors[i]]).ToArray();
            for (int j = 0; j < each; j++)
            {
                var rows = Enumerable.Range(0, a).Select(i => i * each + j).ToArray();
                var candidates = rows.SelectMany(r => cand.AsSpan(r * k, k).ToArray()).ToArray();
                var rowIdx = _b.Indices(rows);
                own.Add(rowIdx);
                var trans = Transitions(t, Ops.Rows(t, hy, rowIdx), prev, candidates, own).Value.ToArray();
                for (int i = 0; i < a; i++)
                {
                    int r = rows[i], pick = 0;
                    double top = double.NegativeInfinity;
                    for (int c = 0; c < k; c++)
                    {
                        double score = unary[r * k + c] + trans[i * k + c];
                        if (cand[r * k + c] >= 0 && score > top) { top = score; pick = c; }
                    }
                    best[r] = cand[r * k + pick];
                    prev[i] = best[r];
                }
            }
        }
        finally
        {
            foreach (var d in own) d.Dispose();
        }
    }

    /// <summary>
    /// Σ weight × the selector's cross-entropy over each row's candidates (<see cref="SelectorWeight"/>), along the
    /// model's own path; with <paramref name="backward"/> its gradient, times <see cref="SelectorWeight"/> and
    /// <paramref name="scale"/>, into the selector's tensors and (unless <see cref="SelectorStopGradient"/>) into
    /// <paramref name="dy"/>, the gradient on the drafter's final rows.
    /// </summary>
    private double SelectorLoss(Tensor y, int[] cand, float[] unary, BlockExample ex, int[] targets, bool[] valid, float[] weights, int each,
        bool backward, float scale, Tensor? dy)
    {
        int k = _p.TopK;
        var use = new List<int>();
        var gold = new List<int>();
        for (int r = 0; r < targets.Length; r++)
        {
            int at = Array.IndexOf(cand, targets[r], r * k, k);
            if (valid[r] && weights[r] > 0)
            {
                SelectorRowsSeen++;
                SelectorRowsInTop += at >= 0 ? 1 : 0;
            }
            if (valid[r] && weights[r] > 0 && at >= 0)
            {
                use.Add(r);
                gold.Add(at - r * k);
            }
        }
        if (use.Count == 0)
        {
            return 0;
        }
        int m = use.Count;
        var pred = use.Select(r => r % each == 0 ? ex.Tokens[ex.Anchors[r / each]] : targets[r - 1]).ToArray();
        var candidates = use.SelectMany(r => cand.AsSpan(r * k, k).ToArray()).ToArray();
        var own = new List<IDisposable>();
        try
        {
            using var t = new Tape(_b) { Recording = backward };
            var yIn = t.Input(y, backward && !SelectorStopGradient);
            var rowIdx = _b.Indices(use.ToArray());
            own.Add(rowIdx);
            var hy = Ops.Linear(t, Ops.Rows(t, yIn, rowIdx), W(SelectorProjection));
            var trans = Transitions(t, hy, pred, candidates, own);
            var tv = trans.Value.ToArray();
            double loss = 0;
            var dS = new float[m * k];
            var scores = new double[k];
            for (int i = 0; i < m; i++)
            {
                int r = use[i];
                double max = double.NegativeInfinity;
                for (int c = 0; c < k; c++)
                {
                    scores[c] = unary[r * k + c] + tv[i * k + c];
                    max = Math.Max(max, scores[c]);
                }
                double z = 0;
                for (int c = 0; c < k; c++) z += Math.Exp(scores[c] - max);
                double lse = max + Math.Log(z);
                loss += weights[r] * (lse - scores[gold[i]]);
                for (int c = 0; c < k; c++)
                {
                    dS[i * k + c] = (float)(SelectorWeight * weights[r] * scale * (Math.Exp(scores[c] - lse) - (c == gold[i] ? 1 : 0)));
                }
            }
            if (backward)
            {
                using var dT = _b.Alloc(m * k, 1);
                _b.Upload(dT, dS);
                t.Backward(trans, rootGrad: dT);
                if (!SelectorStopGradient && dy is not null)
                {
                    if (yIn.Grad is { } dIn)
                    {
                        _b.Axpby(1f, dIn, 1f, dy);
                    }
                    // Through U = the head's logits: dS on each candidate's logit, back through the head.
                    LogitGradientInto(y, use, candidates, dS, dy);
                }
            }
            return loss;
        }
        finally
        {
            foreach (var d in own) d.Dispose();
        }
    }

    /// <summary>Adds to <paramref name="dy"/> the gradient on the rows of <paramref name="hidden"/> of a gradient on a
    /// few logits of some rows (row <paramref name="rows"/>[i] has <paramref name="grads"/>[i·k + c] on token
    /// <paramref name="ids"/>[i·k + c]), back through the head (its softcap and multiplier).</summary>
    private void LogitGradientInto(Tensor hidden, List<int> rows, int[] ids, float[] grads, Tensor dy)
    {
        int n = hidden.Rows, d = hidden.Cols, k = _p.TopK;
        int chunk = Math.Max(1, (int)Math.Min(n, (64L << 20) / _vocab));
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            var mine = Enumerable.Range(0, rows.Count).Where(i => rows[i] >= r0 && rows[i] < r0 + cn).ToList();
            if (mine.Count == 0)
            {
                continue;
            }
            // The few candidate gradients scattered into a zeroed device block (no dense host buffer, no upload of
            // it): the block seen as one column, each value added at its row's offset plus its token.
            if ((long)cn * _vocab > int.MaxValue)
            {
                throw new InvalidOperationException($"the selector's scatter indexes {cn} rows x {_vocab} tokens, past an int: a smaller chunk is needed");
            }
            using var gt = _b.Zeros(cn, _vocab);
            var at = new List<int>(mine.Count * k);
            var vals = new List<float>(mine.Count * k);
            foreach (int i in mine)
            {
                for (int c = 0; c < k; c++)
                {
                    if (ids[i * k + c] >= 0)
                    {
                        at.Add((rows[i] - r0) * _vocab + ids[i * k + c]);
                        vals.Add(grads[i * k + c]);
                    }
                }
            }
            if (at.Count > 0)
            {
                using var idx = _b.Indices(at.ToArray());
                using var vt = _b.Alloc(at.Count, 1);
                _b.Upload(vt, vals.ToArray());
                using var flat = gt.View(cn * _vocab, 1);
                _b.EmbeddingBackward(idx, vt, flat);
            }
            if (_softcap is { } cap)
            {
                var (logits, capped) = HeadLogits(hidden, r0, cn);
                using var dRaw = _b.Zeros(cn, _vocab);
                _b.SoftcapBackward(cap, capped!, gt, dRaw);
                _b.Copy(dRaw, gt);
                logits.Dispose();
                capped!.Dispose();
            }
            ProjectGradient(gt, dy, r0, cn, _headMultiplier);
        }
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
        Project(hidden, r0, cn, logits);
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
                    ProjectGradient(logits, dHidden!, r0, cn, _headMultiplier);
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
            Project(x, 0, cn, logits);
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

    /// <summary>The optimiser <see cref="Update"/> steps with: AdamW unless set. Set before the first update or
    /// <see cref="LoadState"/>; a run keeps the one it started with.</summary>
    public BlockOptimizer Optimizer { get; init; } = BlockOptimizer.AdamW;

    /// <summary>Rowan's per-row trust region τ (docs/rowan.md; 0 turns the cap off).</summary>
    public double RowanTrust { get; init; } = 0.01;

    private bool _optimizerReady;

    /// <summary>The block attention read in place from the context's and the blocks' rows (<see cref="Ops.BlockAttention"/>),
    /// keeping a log-sum-exp a row and head, in place of gathering each anchor's window and keeping its probabilities.
    /// The same values to float summation order. Off by default: the device kernel is not built yet, so it runs on the
    /// CPU backend and on a device library with amql_block_attention.cu. Read at each sequence, so it may change
    /// between them.</summary>
    public bool FusedAttention { get; set; }

    /// <summary>Tensors a Rowan run steps with AdamW although they are matrices: those with an all-zero row when the
    /// optimiser was prepared (or as the loaded state says). Empty under AdamW or before preparing.</summary>
    public IReadOnlyList<string> RowanExempt => _rowanExempt;

    /// <summary>Online policy. Treat vectors as single rows and use Rowan's RMS floor
    /// for zero rows, including the fresh selector. No AdamW fallback or host norm scan.</summary>
    public bool RowanAll { get; init; }

    private readonly List<string> _rowanExempt = [];

    /// <summary>Under Rowan, each matrix weight (two dimensions, each at least 2: <see cref="Rowan.IsMatrix"/>'s rule)
    /// trades its second moment for Rowan's two rows: the row second moment, zero, and the rows' sums of squares of
    /// the weights; every other tensor keeps AdamW's moments and is stepped by AdamW, as the full trainer splits them.
    /// A matrix with any all-zero row (a fresh selector's successor codebook) is stepped by AdamW too: Rowan's trust
    /// region would hold such a row to τω√n a step, a sixth of AdamW's at the recipe's settings, and it would take
    /// about 180 steps to catch up. Decided once, here, from the weights as they stand, and kept in the saved state
    /// (<see cref="LoadState"/> takes the state's choice); <see cref="RowanExempt"/> names the tensors it caught. Runs
    /// on its own before the first update; call it to log the choice first.</summary>
    public void PrepareOptimizer()
    {
        if (ForwardOnly)
        {
            throw new InvalidOperationException("a forward-only drafter has no optimiser: it scores, it does not step");
        }
        if (_optimizerReady)
        {
            return;
        }
        foreach (var p in _params.Where(p => p.IsMatrix || RowanAll))
        {
            if (Optimizer == BlockOptimizer.AdamW)
            {
                p.V ??= _b.Zeros(p.Var.Value.Rows, p.Var.Value.Cols);
                continue;
            }
            // Keep the norms used for the exemption check as the initial trust state.
            p.RowW ??= _b.Alloc(1, p.Var.Value.Rows);
            _b.RowSquares(p.Var.Value, p.RowW);
            UseRowan(p, RowanAll || p.RowW.ToArray().All(x => x > 0));
        }
        _optimizerReady = true;
    }

    /// <summary>Sets <paramref name="p"/> up for Rowan's step (its rows) or AdamW's (its second moment).</summary>
    private void UseRowan(BlockParameter p, bool rowan)
    {
        if (!rowan)
        {
            p.RowV?.Dispose();
            p.RowW?.Dispose();
            p.RowV = p.RowW = null;
            p.V ??= _b.Zeros(p.Var.Value.Rows, p.Var.Value.Cols);
            if (p.IsMatrix && !_rowanExempt.Contains(p.Name))
            {
                _rowanExempt.Add(p.Name);
            }
            return;
        }
        p.V?.Dispose();
        p.V = null;
        p.RowV ??= _b.Zeros(1, p.Var.Value.Rows);
        p.RowW ??= _b.Alloc(1, p.Var.Value.Rows);
        // PrepareOptimizer already computed RowW, or LoadState will read it from disk.
        _rowanExempt.Remove(p.Name);
    }

    /// <summary>One optimiser step (<see cref="Optimizer"/>) from the gradients collected, then the gradients
    /// cleared. A gradient whose norm is over <paramref name="clip"/> (when positive) is scaled down to it first. Under
    /// Rowan the matrix weights take one fused Rowan step each (the standard Nesterov bias correction, the trust
    /// region <see cref="RowanTrust"/>, the RMS floor <see cref="Rowan.RmsFloor"/>, decoupled decay) and the rest
    /// AdamW with the same moment decays.</summary>
    public void Update(float lr, float clip = 1f, float beta1 = 0.9f, float beta2 = 0.95f, float eps = 1e-8f, float weightDecay = 0f)
    {
        PrepareOptimizer();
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
        float decay = 1f - lr * weightDecay;
        foreach (var p in _params)
        {
            // A selector left out of the loss stays as it is (SpecForge's coefficient 0 freezes it).
            if (SelectorWeight > 0 || !p.Name.StartsWith("candidate_selector.", StringComparison.Ordinal))
            {
                if (p.RowV is { } rowV)
                {
                    _b.RowanStep(p.Var.Value, p.Var.Grad!, p.M!, rowV, p.RowW!, lr, beta1, beta2, bias1, bias2, eps,
                        (float)RowanTrust, Rowan.RmsFloor, decay);
                }
                else
                {
                    _b.AdamW(p.Var.Value, p.Var.Grad!, p.M!, p.V!, lr, beta1, beta2, eps, weightDecay, bias1, bias2);
                }
            }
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
    public int TopK => _p.TopK;

    /// <summary>Updates taken so far.</summary>
    public int Steps => _step;

    /// <summary>
    /// Writes every tensor's value and optimiser state and the step count to <paramref name="folder"/> (one file,
    /// replaced whole), so a run can resume at a step boundary (<see cref="LoadState"/>). AdamW's state is the value
    /// and both moments of each tensor (the format before Rowan, unchanged); Rowan's names itself and holds, a tensor
    /// at a time, the value, the moment, then either the second moment (AdamW-stepped) or Rowan's two rows.
    /// </summary>
    public void SaveState(string folder)
    {
        PrepareOptimizer();
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "drafter-state.bin");
        using (var w = new BinaryWriter(File.Create(path + ".new")))
        {
            w.Write(Optimizer == BlockOptimizer.Rowan ? RowanStateFormat : AdamWStateFormat);
            w.Write(_step);
            w.Write(_params.Count);
            var buffer = StateBuffer();
            foreach (var p in _params)
            {
                w.Write(p.Name);
                if (Optimizer == BlockOptimizer.Rowan)
                {
                    w.Write(p.RowV is not null);
                }
                foreach (var t in p.State)
                {
                    var values = buffer.AsSpan(0, checked((int)t.Length));
                    _b.Download(t, values);
                    w.Write(t.Length);
                    w.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values));
                }
            }
            // On the disk before the rename: a power cut must not leave a renamed state whose tail reads as zeros.
            w.Flush();
            ((FileStream)w.BaseStream).Flush(flushToDisk: true);
        }
        File.Move(path + ".new", path, overwrite: true);
    }

    // Every moment fits in its weight's footprint. Reuse one host buffer across the checkpoint.
    private float[] StateBuffer() => GC.AllocateUninitializedArray<float>(
        checked((int)_params.Max(p => p.Var.Value.Length)));

    private const string AdamWStateFormat = "amql-block-drafter-state-1";
    private const string RowanStateFormat = "amql-block-drafter-state-rowan-1";

    /// <summary>The optimiser a state in <paramref name="folder"/> was saved under (<see cref="SaveState"/>), or null
    /// when there is none: a resumed run keeps the optimiser it started with.</summary>
    public static BlockOptimizer? SavedOptimizer(string folder)
    {
        string path = Path.Combine(folder, "drafter-state.bin");
        if (!File.Exists(path))
        {
            return null;
        }
        using var r = new BinaryReader(File.OpenRead(path));
        return r.ReadString() switch
        {
            AdamWStateFormat => BlockOptimizer.AdamW,
            RowanStateFormat => BlockOptimizer.Rowan,
            _ => throw new InvalidDataException($"{path} is not a block drafter state"),
        };
    }

    /// <summary>Reads what <see cref="SaveState"/> wrote; the drafter's shape and the optimiser must be the same.</summary>
    public void LoadState(string folder)
    {
        using var r = new BinaryReader(File.OpenRead(Path.Combine(folder, "drafter-state.bin")));
        string format = r.ReadString();
        string want = Optimizer == BlockOptimizer.Rowan ? RowanStateFormat : AdamWStateFormat;
        if (format != want)
        {
            throw new InvalidDataException(format is AdamWStateFormat or RowanStateFormat
                ? $"the state was saved by a run under {(format == RowanStateFormat ? "Rowan" : "AdamW")}, this one is {Optimizer}: a run keeps the optimiser it started with"
                : "not a block drafter state");
        }
        int step = r.ReadInt32(), count = r.ReadInt32();
        if (count != _params.Count)
        {
            throw new InvalidDataException($"the state holds {count} tensors, the drafter {_params.Count}");
        }
        var buffer = StateBuffer();
        for (int i = 0; i < count; i++)
        {
            string name = r.ReadString();
            var p = _byName.TryGetValue(name, out var found) ? found : throw new InvalidDataException($"the drafter has no tensor '{name}'");
            if (Optimizer == BlockOptimizer.Rowan)
            {
                // The state's choice stands (made once, when that run prepared its optimiser).
                bool rowan = r.ReadBoolean();
                if (RowanAll && !rowan)
                {
                    throw new InvalidDataException($"'{name}' has AdamW state in a Rowan-only run");
                }
                if (rowan && !p.IsMatrix && !RowanAll)
                {
                    throw new InvalidDataException($"'{name}' is Rowan-stepped in the state but is not a matrix");
                }
                UseRowan(p, rowan);
            }
            else
            {
                p.V ??= _b.Alloc(p.Var.Value.Rows, p.Var.Value.Cols);
            }
            foreach (var t in p.State)
            {
                long n = r.ReadInt64();
                if (n != t.Length)
                {
                    throw new InvalidDataException($"'{name}' holds {n} values in the state, {t.Length} in the drafter");
                }
                var values = buffer.AsSpan(0, checked((int)n));
                r.BaseStream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values));
                _b.Upload(t, values);
            }
        }
        _step = step;
        _optimizerReady = true;
    }

    /// <summary>The weights alone from what <see cref="SaveState"/> wrote, under either optimiser: the moments and
    /// rows are read past, never held. The step count comes with them. For scoring a run's state.</summary>
    public void LoadWeights(string folder)
    {
        using var r = new BinaryReader(File.OpenRead(Path.Combine(folder, "drafter-state.bin")));
        bool rowanFormat = r.ReadString() switch
        {
            AdamWStateFormat => false,
            RowanStateFormat => true,
            _ => throw new InvalidDataException("not a block drafter state"),
        };
        int step = r.ReadInt32(), count = r.ReadInt32();
        if (count != _params.Count)
        {
            throw new InvalidDataException($"the state holds {count} tensors, the drafter {_params.Count}");
        }
        var buffer = StateBuffer();
        for (int i = 0; i < count; i++)
        {
            string name = r.ReadString();
            var p = _byName.TryGetValue(name, out var found) ? found : throw new InvalidDataException($"the drafter has no tensor '{name}'");
            // The value, then the moment and either Rowan's two rows or AdamW's second moment.
            int tensors = rowanFormat && r.ReadBoolean() ? 4 : 3;
            for (int t = 0; t < tensors; t++)
            {
                long n = r.ReadInt64();
                if (t > 0)
                {
                    r.BaseStream.Seek(4 * n, SeekOrigin.Current);
                    continue;
                }
                if (n != p.Var.Value.Length)
                {
                    throw new InvalidDataException($"'{name}' holds {n} values in the state, {p.Var.Value.Length} in the drafter");
                }
                var values = buffer.AsSpan(0, checked((int)n));
                r.BaseStream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values));
                _b.Upload(p.Var.Value, values);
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

/// <summary>One trained tensor of a block drafter, its gradient and its optimiser state: AdamW's two moments, or under
/// Rowan for a matrix weight the moment and Rowan's two rows (<see cref="RowV"/>, <see cref="RowW"/>) in place of the
/// second moment.</summary>
public sealed class BlockParameter : IDisposable
{
    public required string Name { get; init; }
    public required Var Var { get; init; }
    /// <summary>The first moment; none in a forward-only drafter.</summary>
    public Tensor? M { get; init; }
    public Tensor? V { get; set; }
    public Tensor? RowV { get; set; }
    public Tensor? RowW { get; set; }

    /// <summary>Whether Rowan steps it: two dimensions as stored, each at least 2.</summary>
    public bool IsMatrix => Var.Value.Rows >= 2 && Var.Value.Cols >= 2;

    /// <summary>The value and the optimiser state, in the order a saved state holds them.</summary>
    internal Tensor[] State => RowV is { } rowV ? [Var.Value, M!, rowV, RowW!] : [Var.Value, M!, V!];

    public void Dispose()
    {
        Var.Value.Dispose();
        Var.Grad?.Dispose();
        M?.Dispose();
        V?.Dispose();
        RowV?.Dispose();
        RowW?.Dispose();
    }
}

/// <summary>The optimiser a block drafter's run steps with.</summary>
public enum BlockOptimizer
{
    AdamW,

    /// <summary>Rowan (docs/rowan.md) on the matrix weights, AdamW on the rest.</summary>
    Rowan,
}
