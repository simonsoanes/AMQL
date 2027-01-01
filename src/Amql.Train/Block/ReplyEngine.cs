using Amql.Inference;

namespace Amql.Train.Block;

/// <summary>
/// What <see cref="BlockReplies"/> asks of an engine: sequences, a prefill, a step for several at once, and, when it
/// drafts, a draft and a verify of rows and keeping the rows whose drafts held. A sequence is the engine's own
/// object, handed back to it as it came. <see cref="GpuReplyEngine"/> is the engine's; tests run the same loop on a
/// model on the CPU.
/// </summary>
public interface IReplyEngine
{
    object NewSequence();

    void Release(object seq);

    /// <summary>The prompt's rows; answers the logits after its last.</summary>
    float[] Prefill(object seq, int[] prompt);

    /// <summary>One token for each sequence in one pass; row i of <see cref="Logits"/> is sequence i's next.</summary>
    void Step(IReadOnlyList<object> seqs, int[] tokens);

    /// <summary>Rows one pass holds, for a step and a verify alike.</summary>
    int PassRows { get; }

    /// <summary>Whether it drafts: <see cref="Draft"/>, <see cref="Verify"/> and <see cref="Accept"/> are used only then.</summary>
    bool Drafts { get; }

    /// <summary>At most <paramref name="count"/> drafts to follow each sequence's <paramref name="tokens"/>[i] (none
    /// for one the drafter cannot draft for yet). The sequences are unchanged.</summary>
    int[][] Draft(IReadOnlyList<object> seqs, int[] tokens, int count);

    /// <summary>Each sequence's rows (its chosen token, then drafts) in one pass: the rows of all sequences one after
    /// another in <see cref="Logits"/>, row r of rows[i] being the next token's after rows[i][0..r].</summary>
    void Verify(IReadOnlyList<object> seqs, IReadOnlyList<int[]> rows);

    /// <summary>Row <paramref name="row"/> of the last step or verify, valid until the next.</summary>
    ReadOnlySpan<float> Logits(int row);

    /// <summary>Keeps the first <paramref name="rows"/> rows of the sequence's last verify.</summary>
    void Accept(object seq, int rows);
}

/// <summary>
/// <see cref="IReplyEngine"/> on a <see cref="GpuEngine"/>. It drafts when asked to and the engine has a block drafter
/// whose verify rows equal a step's (<see cref="GpuEngine.RowInvariant"/>); <see cref="Refusal"/> says why not when
/// drafting was asked for. One sequence drafts with <see cref="GpuEngine.Draft"/> and verifies alone; several draft
/// together (<see cref="GpuEngine.DraftMany"/>) and verify in one pass (<see cref="GpuEngine.VerifyMany"/>).
/// </summary>
public sealed class GpuReplyEngine : IReplyEngine
{
    private readonly GpuEngine _engine;

    public GpuReplyEngine(GpuEngine engine, bool draft)
    {
        _engine = engine;
        Refusal = !draft ? null
            : !engine.DraftsInBlocks ? "the engine has no block drafter"
            : !engine.RowInvariant ? "the engine's verify rows are not summed as a step's (row invariance is off), so drafted replies could differ from plain decode"
            : null;
        Drafts = draft && Refusal is null;
    }

    /// <summary>Why drafting was asked for and is off; null when it is on or was not asked for.</summary>
    public string? Refusal { get; }

    public bool Drafts { get; }

    public int PassRows => GpuEngine.MaxBatch;

    public object NewSequence() => _engine.NewSequence();

    public void Release(object seq) => _engine.Release((GpuSequence)seq);

    public float[] Prefill(object seq, int[] prompt) => _engine.Prefill((GpuSequence)seq, prompt);

    public void Step(IReadOnlyList<object> seqs, int[] tokens) => _engine.StepInPlace(seqs.Cast<GpuSequence>().ToList(), tokens);

    public int[][] Draft(IReadOnlyList<object> seqs, int[] tokens, int count) => seqs.Count == 1
        ? [_engine.Draft((GpuSequence)seqs[0], tokens[0], count)]
        : _engine.DraftMany(seqs.Cast<GpuSequence>().ToList(), tokens, count).Select(d => d.Drafts).ToArray();

    public void Verify(IReadOnlyList<object> seqs, IReadOnlyList<int[]> rows)
    {
        if (seqs.Count == 1)
        {
            _engine.Verify((GpuSequence)seqs[0], rows[0]);
        }
        else
        {
            _engine.VerifyMany(seqs.Cast<GpuSequence>().ToList(), rows);
            // Where a shared pass is not available it verifies one sequence after another, and only the last one's
            // rows would be left to read.
            if (_engine.LastRows != rows.Sum(r => r.Length))
            {
                throw new InvalidOperationException("the engine verified the sequences one after another, leaving only the last one's rows");
            }
        }
    }

    public ReadOnlySpan<float> Logits(int row) => _engine.HostLogits(row);

    public void Accept(object seq, int rows) => _engine.Accept((GpuSequence)seq, rows);
}
