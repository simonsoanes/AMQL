using Amql.Vindex3;

namespace Amql.Train.Block;

/// <summary>
/// What training a block drafter holds on the device (<see cref="BlockDrafterTrainer"/>): the part
/// that does not depend on the step (its parameters with their gradients and the optimiser's state, the
/// model's head, the rotary table, the head's loss buffers) and a step's activations with their
/// gradients, which grow with the anchors a step takes and the sequence they are in. Written from
/// the trainer's forward, operation by operation; <c>BlockDrafterMemoryTests</c> holds it against
/// the CUDA backend's measured peak.
/// </summary>
public sealed record BlockDrafterMemory(long FixedBytes, long PerAnchorBytes, long PerPositionBytes, long LogitRowBytes, int LogitRowsMax, int RowsPerAnchor)
{
    /// <summary>Bytes a step of <paramref name="anchors"/> anchors in a sequence of <paramref name="positions"/> holds at most, the fixed part included.</summary>
    public long StepBytes(int anchors, int positions) =>
        FixedBytes + PerAnchorBytes * anchors + PerPositionBytes * positions + LogitRowBytes * Math.Min((long)anchors * RowsPerAnchor, LogitRowsMax);

    /// <summary>The most anchors a step can take within <paramref name="budget"/> bytes in sequences of up to
    /// <paramref name="positions"/>; 0 when not even one fits.</summary>
    public int AnchorsWithin(long budget, int positions)
    {
        int lo = 0, hi = 1;
        while (hi < 1 << 20 && StepBytes(hi, positions) <= budget)
        {
            lo = hi;
            hi *= 2;
        }
        while (hi - lo > 1)
        {
            int mid = (lo + hi) / 2;
            (StepBytes(mid, positions) <= budget ? ref lo : ref hi) = mid;
        }
        return lo;
    }

    /// <remarks>With <paramref name="fusedAttention"/> (<see cref="BlockDrafterTrainer.FusedAttention"/>) the attention reads
    /// the context's and the blocks' keys and values in place: no table of them, no window gathered per anchor and no
    /// probabilities; a log-sum-exp a row and head is kept instead.</remarks>
    /// <param name="optimizer">The optimiser's state each parameter keeps beside its value and gradient: AdamW's two
    /// moments, or under Rowan a matrix's moment and two rows (the vectors, and <paramref name="rowanExempt"/>'s
    /// matrices, keep AdamW's).</param>
    /// <param name="forwardOnly">The values alone (<see cref="BlockDrafterTrainer.ForwardOnly"/>).</param>
    public static BlockDrafterMemory Of(BlockDraftPolicy p, int hidden, int tapLayers, int vocab, int layers, int positions, bool softcap = false, bool bf16Head = false,
        bool fusedAttention = false, BlockOptimizer optimizer = BlockOptimizer.AdamW, IReadOnlySet<string>? rowanExempt = null,
        bool forwardOnly = false, int? headTileRows = null, bool rowanAll = false)
    {
        long h = hidden, kv = p.KvHeads * p.HeadDim, qd = p.Heads * p.HeadDim, qp = p.OutputGate ? 2 * qd : qd, inter = p.Intermediate;
        long g = hidden / p.ConvGroup, taps = (long)tapLayers * hidden, block = p.Block;
        // Parameters (BlockDrafterTrainer.ParameterShapes): the value, and unless forward only its gradient and the
        // optimiser's state: AdamW's two moments, or a Rowan-stepped matrix's moment and two rows.
        long parameterFloats = 0;
        foreach (var (name, rows, cols) in BlockDrafterTrainer.ParameterShapes(p, hidden, tapLayers, vocab, layers))
        {
            long n = (long)rows * cols;
            bool rowan = optimizer == BlockOptimizer.Rowan && (rowanAll || rows >= 2 && cols >= 2 && rowanExempt?.Contains(name) != true);
            parameterFloats += forwardOnly ? n : rowan ? 3 * n + 2L * rows : 4 * n;
        }
        // The head (f32, or BF16 in half) and the rotary table (two values a position and column). The head's loss runs over
        // the drafted rows in chunks of up to 64 M logits (BlockDrafterTrainer.HeadLoss): the logits, and with
        // a softcap a capped copy and the gradient before it.
        long head = headTileRows is int tile ? Math.Min(tile, vocab) * h : (long)vocab * h / (bf16Head ? 2 : 1);
        long rope = 2L * positions * p.HeadDim;
        long fixedFloats = parameterFloats + head + rope;
        int logitRows = (int)Math.Max(1, (64L << 20) / vocab);

        // Each anchor: its block's rows through every layer. Per row of a layer, the values the tape keeps
        // (attention half: norm, conv taps, conv, q projection, q gathered/normed/turned, k and v of the block
        // as made, normed, turned and rounded, the scattered tables' block rows, the gathered rows, output,
        // gate, product, o projection, conv, sum; MLP half likewise), and the attention's keys and values
        // gathered per anchor (window + block rows of each) and its probabilities (block × (window + block) a head).
        long attentionRow = h + 4 * g + 2 * 2 * g + h + qp + 3 * qd + 6 * kv + (fusedAttention ? 0 : 2 * kv) + qd + qd + qd + 3 * qd + h + h + h
            + (fusedAttention ? p.Heads : 0);
        long mlpRow = h + 4 * g + 2 * 2 * g + h + 3 * inter + h + h + h;
        long span = Math.Min(p.Window, positions) + block;
        long gathered = fusedAttention ? 0 : 2 * span * kv + (long)p.Heads * block * span;
        long perAnchorFloats = layers * (block * (attentionRow + mlpRow) + gathered) + block * h + 2 * (block - 1) * h;

        // Each position of the sequence: its taps, through fc and the hidden norm, and each layer's keys and
        // values of it (made, normed, turned and rounded; made and rounded) and their rows of the tables.
        long perPositionFloats = taps + 2 * h + layers * (6 * kv + (fusedAttention ? 0 : 2 * kv));

        // Every kept value gets a gradient of its size in the backward, so a step's activations count twice.
        return new BlockDrafterMemory(4 * fixedFloats, 4 * 2 * perAnchorFloats, 4 * 2 * perPositionFloats,
            4L * vocab * (softcap ? 3 : 1), logitRows, p.Block - 1);
    }
}
