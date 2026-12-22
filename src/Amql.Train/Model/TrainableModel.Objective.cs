using Amql.Inference;

namespace Amql.Train;

/// <summary>
/// A loss over the log-probabilities of a micro-batch's target tokens, taken together: what a row weighs may depend on
/// every other row of the micro-batch (a preference pair's margin sums two sequences). Set as
/// <see cref="TokenBatch.Objective"/>; it carries its own normaliser, so the row weight given to
/// <see cref="TrainableModel.Step"/> is not applied to it.
/// </summary>
public interface IRowObjective
{
    /// <summary>
    /// The loss L of the micro-batch, and ∂L/∂nll of every row. <paramref name="nll"/>[i] = −log π_θ(target i), the
    /// target rows in the order of their positions in the batch. The gradient on the logits is then cross-entropy's at
    /// row weight <paramref name="weights"/>[i] (any sign), so no kernel of its own is needed.
    /// </summary>
    double Weigh(ReadOnlySpan<float> nll, Span<float> weights);
}

public sealed partial class TrainableModel
{
    /// <summary>−log π(target) of each row: the head once over all of them, a chunk of rows at a time, no gradient. The
    /// same products and kernel, chunk for chunk, as the pass that then takes the gradient.</summary>
    private float[] TargetNll(Tensor hidden, Var head, OutputOp o, int[] targets, int chunk)
    {
        int n = hidden.Rows, d = hidden.Cols, vocab = o.VocabSize;
        var nll = new float[n];
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int cn = Math.Min(chunk, n - r0);
            using var logits = _b.Alloc(cn, vocab);
            _b.Gemm(false, true, cn, vocab, d, (float)(o.Multiplier ?? 1.0), hidden, (long)r0 * d, d, head.Value, 0, d, 0f, logits, 0, vocab);
            if (o.LogitSoftcapping is { } cap)
            {
                using var capped = _b.Alloc(cn, vocab);
                _b.Softcap(cap, logits, capped);
                _b.Copy(capped, logits);
            }
            using var t = _b.Indices(targets.AsSpan(r0, cn));
            using var w = _b.Alloc(cn, 1);
            using var loss = _b.Alloc(cn, 1);
            _b.Fill(w, 1f);
            _b.CrossEntropy(logits, t, w, loss);
            loss.ToArray().CopyTo(nll, r0);
        }
        return nll;
    }

    /// <summary>log π(target) of each target token of <paramref name="batch"/>, in the order of their positions, by the
    /// training forward pass. No gradient.</summary>
    public float[] TargetLogprobs(TokenBatch batch)
    {
        var read = new ReadLogprobs();
        Step(new TokenBatch { Ids = batch.Ids, Targets = batch.Targets, Batch = batch.Batch, Seq = batch.Seq, Objective = read }, 1f, backward: false);
        return read.Logprobs;
    }

    private sealed class ReadLogprobs : IRowObjective
    {
        public float[] Logprobs { get; private set; } = [];

        public double Weigh(ReadOnlySpan<float> nll, Span<float> weights)
        {
            Logprobs = nll.ToArray();
            for (int i = 0; i < Logprobs.Length; i++)
            {
                Logprobs[i] = -Logprobs[i];
            }
            return 0;
        }
    }
}
