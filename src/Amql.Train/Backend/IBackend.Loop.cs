namespace Amql.Train;

/// <summary>
/// The kernels of loop adapter training (src/Amql.Train/Loop/): a row broadcast over a matrix and its column sums,
/// and the loss read off the head's logits a chunk of rows at a time, on the device (native/amql_cuda/amql_train.cu)
/// with the host code as the CPU twin (<see cref="LoopTeacherRow.From"/>, <see cref="LoopLoss.Row"/>).
/// </summary>
public partial interface IBackend
{
    /// <summary>y = x ⊙ row, the [1, cols] <paramref name="row"/> broadcast over every row of x (accumulate: y +=).</summary>
    void MulRowBroadcast(Tensor x, Tensor row, Tensor y, bool accumulate);

    /// <summary>out[c] = Σ_r dy[r, c]·x[r, c], summed in double (accumulate: out +=); out is [1, cols].</summary>
    void ColumnDot(Tensor dy, Tensor x, Tensor output, bool accumulate);

    /// <summary>
    /// The one-pass model's rows from its logits [rows, vocab]: each row's top <paramref name="k"/> tokens by value, ties
    /// to the lower index, in that order (<paramref name="topIds"/> [rows, k], the ids as floats), their
    /// log-probabilities [rows, k], the summed probability of <paramref name="stops"/> [rows, 1] and the loss on the
    /// target [rows, 1] (0 where the target is negative). k ≤ 1024; the vocabulary below 2^24.
    /// </summary>
    void LoopTeachers(Tensor logits, IndexTensor targets, IndexTensor? stops, int k, Tensor topIds, Tensor topLogp, Tensor stopProb,
        Tensor targetNll);

    /// <summary>
    /// The loop loss's parts at each row of <paramref name="logits"/> [rows, vocab] into <paramref name="parts"/> [rows, 3]
    /// (cross-entropy, KL, stop hazard), and with <paramref name="grad"/> the logits overwritten by each row's share of
    /// ∂L/∂logits. <paramref name="top"/> [rows·k] and <paramref name="topLogp"/> [rows, k] are the teacher rows,
    /// <paramref name="stopProb"/> [rows, 1] the teacher's stop chance, <paramref name="scales"/> [rows, 5] the CE, KL and
    /// hazard scales, whether the row has a teacher and whether the hazard applies (1 or 0); a negative target has no CE.
    /// </summary>
    void LoopLossRows(Tensor logits, IndexTensor targets, IndexTensor top, Tensor topLogp, Tensor stopProb, IndexTensor? stops,
        Tensor scales, Tensor parts, int k, bool grad);
}
