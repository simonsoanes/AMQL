namespace Amql.Train;

/// <summary>
/// The shape of a block drafter's attention over whole sequences (<see cref="IBackend.BlockAttentionForward"/>): each
/// anchor's <see cref="Block"/> query rows against the context's keys at the positions its window reaches, then its own
/// block's keys, causal. A query at position p (the anchor s plus its row j) sees the context positions
/// max(0, p − Window + 1) … s − 1 and its block's rows 0 … j: what <c>AttentionShape</c> with
/// <c>Queries = Block</c> gives over the last min(s, Window) context rows followed by the block (the trainer's batched
/// form), without gathering those rows for each anchor.
/// </summary>
public readonly record struct BlockAttentionShape(int QHeads, int KvHeads, int HeadDim, float Scale, int Window, int Block)
{
    public int QDim => QHeads * HeadDim;
    public int KvDim => KvHeads * HeadDim;
}

public partial interface IBackend
{
    /// <summary>
    /// The block attention's forward (<see cref="BlockAttentionShape"/>): <paramref name="q"/> [anchors·block, QDim]
    /// (anchor i's rows at i·block …), the context's keys and values <paramref name="kc"/>, <paramref name="vc"/>
    /// [n, KvDim] (row = position), the blocks' keys and values <paramref name="kb"/>, <paramref name="vb"/>
    /// [anchors·block, KvDim], the anchors' positions (each in 1 … n − 1); writes <paramref name="o"/>
    /// [anchors·block, QDim] and each row and head's log-sum-exp of its scores, <paramref name="lse"/>
    /// [anchors·block, QHeads], which the backward reads in place of the probabilities.
    /// </summary>
    void BlockAttentionForward(BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors,
        Tensor o, Tensor lse) =>
        throw new NotSupportedException($"{Describe()}: no block attention kernel");

    /// <summary>The block attention's backward: the gradients of q, the context's and the blocks' keys and values from
    /// <paramref name="dO"/>, the probabilities rebuilt from <paramref name="lse"/>; each ADDED to its target, as every
    /// backward kernel does (a context row read by several anchors collects them all). D = Σ p·(dO·v) is taken from the
    /// keys, not from the forward's output, so a row's score gradients sum to zero however the output was stored.</summary>
    void BlockAttentionBackward(BlockAttentionShape s, Tensor q, Tensor kc, Tensor vc, Tensor kb, Tensor vb, IndexTensor anchors,
        Tensor lse, Tensor dO, Tensor dq, Tensor dkc, Tensor dvc, Tensor dkb, Tensor dvb) =>
        throw new NotSupportedException($"{Describe()}: no block attention kernel");
}
