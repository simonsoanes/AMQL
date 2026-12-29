namespace Amql.Train;

/// <summary>
/// What a loop adapter's run reads for every sequence and never changes (docs/loop-adapter-training.md, "What is
/// missing", 2): the anchor, the residual entering the looped range, exact in f32, kept in a file and read back each
/// time the sequence comes round; and the one-pass model's teacher rows (top tokens, stop chance, loss on the target),
/// kept in memory (about 1 KiB a row at the default top-k). Both are made once by a forward pass of the frozen model.
/// The exit of pass 0 is not kept: it is made again each step (the range once, untaped).
/// </summary>
public sealed class LoopBoundaryCache : IDisposable
{
    private readonly FileStream _file;
    private readonly long[] _offsets;
    private readonly LoopTeacherRow?[][] _teachers;
    private readonly int _width;

    private LoopBoundaryCache(FileStream file, long[] offsets, LoopTeacherRow?[][] teachers, TokenBatch[] batches, int width)
    {
        _file = file;
        _offsets = offsets;
        _teachers = teachers;
        Batches = batches;
        _width = width;
    }

    /// <summary>Each sequence as a batch of one.</summary>
    public IReadOnlyList<TokenBatch> Batches { get; }

    public int Count => Batches.Count;

    /// <summary>Learned tokens in all.</summary>
    public long Tokens => Batches.Sum(b => (long)b.Targets.Count(t => t >= 0));

    /// <summary>
    /// Runs the frozen model over every sequence once: the prelude to <see cref="LoopBridgeShape.Start"/> (the anchor,
    /// written to <paramref name="path"/>), then the range and the coda at one pass for the teacher rows of the learned
    /// positions. <paramref name="progress"/> is told how many are done. With <paramref name="anchorsWritten"/> the anchors
    /// are already in <paramref name="path"/> (<see cref="WriteAnchors"/>, from the inference engine) and the prelude is not
    /// run: the model then needs only the layers from <see cref="LoopBridgeShape.Start"/> up and the head.
    /// </summary>
    public static LoopBoundaryCache Build(TrainableModel model, LoopBridgeShape shape, IReadOnlyList<TrainSequence> sequences, int seqLen,
        LoopLossOptions loss, string path, Action<int>? progress = null, bool anchorsWritten = false)
    {
        var b = model.Backend;
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        var file = anchorsWritten
            ? new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20)
            : new FileStream(path, FileMode.Create, FileAccess.ReadWrite, FileShare.Read, 1 << 20);
        long expected = sequences.Select((_, i) => (long)Trainer.BatchOf(sequences, [i], seqLen).Ids.Length * shape.Width * 4).Sum();
        if (anchorsWritten && file.Length != expected)
        {
            file.Dispose();
            throw new InvalidDataException($"the anchors in {path} are {file.Length:N0} bytes, not the {expected:N0} of these sequences");
        }
        var offsets = new long[sequences.Count];
        var teachers = new LoopTeacherRow?[sequences.Count][];
        var batches = new TokenBatch[sequences.Count];
        try
        {
            for (int i = 0; i < sequences.Count; i++)
            {
                var batch = Trainer.BatchOf(sequences, [i], seqLen);
                batches[i] = batch;
                using var micro = model.LoopMicro();
                var (head, multiplier, softcap) = model.LoopHead();   // inside the scope: a streamed head is read there
                Tensor anchor;
                offsets[i] = i == 0 ? 0 : offsets[i - 1] + (long)batches[i - 1].Ids.Length * shape.Width * 4;
                if (anchorsWritten)
                {
                    var values = new float[(long)batch.Ids.Length * shape.Width];
                    file.Position = offsets[i];
                    file.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
                    anchor = b.Alloc(batch.Ids.Length, shape.Width);
                    b.Upload(anchor, values);
                }
                else
                {
                    using var tape = new Tape(b) { Recording = false };
                    var x = model.LoopPrelude(tape, batch, shape.Start);
                    anchor = b.Alloc(x.Rows, x.Cols);
                    b.Copy(x.Value, anchor);
                    var values = anchor.ToArray();
                    file.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
                }
                using (anchor)
                {
                    using var first = LoopForward.FirstPass(model, shape, anchor, batch);
                    using var tape = new Tape(b) { Recording = false };
                    var hidden = model.LoopCoda(tape, Var.Constant(first), shape.End, batch);
                    var rows = batch.Targets.Select((t, r) => (t, r)).Where(p => p.t >= 0).Select(p => p.r).ToArray();
                    var row = new LoopTeacherRow?[batch.Targets.Length];
                    if (rows.Length > 0)
                    {
                        using var pick = b.Indices(rows);
                        var selected = Ops.Rows(tape, hidden, pick);
                        var made = LoopLoss.Teachers(b, selected.Value, head, multiplier, softcap, rows.Select(r => batch.Targets[r]).ToArray(),
                            loss.TopK, loss.StopTokens, loss.ChunkRows);
                        for (int k = 0; k < rows.Length; k++)
                        {
                            row[rows[k]] = made[k];
                        }
                    }
                    teachers[i] = row;
                }
                progress?.Invoke(i + 1);
            }
            file.Flush();
        }
        catch
        {
            file.Dispose();
            throw;
        }
        return new LoopBoundaryCache(file, offsets, teachers, batches, shape.Width);
    }

    /// <summary>
    /// Writes each sequence's anchor (rows × <paramref name="width"/>, f32, in sequence order, as <see cref="Build"/>
    /// reads them with anchorsWritten) from <paramref name="anchorOf"/>: given the sequence's token ids (the batch of one
    /// <see cref="Build"/> makes), the residual entering the looped range. The inference engine is one such source
    /// (amql-cli train-loop on the GPU), so the trainer never loads the layers below the range.
    /// </summary>
    public static void WriteAnchors(string path, IReadOnlyList<TrainSequence> sequences, int seqLen, int width, Func<int[], float[]> anchorOf,
        Action<int>? progress = null)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var file = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        for (int i = 0; i < sequences.Count; i++)
        {
            var ids = Trainer.BatchOf(sequences, [i], seqLen).Ids;
            var values = anchorOf(ids);
            if (values.Length != (long)ids.Length * width)
            {
                throw new InvalidDataException($"an anchor of {values.Length:N0} values for {ids.Length} rows of {width}");
            }
            file.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
            progress?.Invoke(i + 1);
        }
    }

    /// <summary>Sequence <paramref name="i"/>'s anchor on the backend (the caller disposes it).</summary>
    public Tensor Anchor(IBackend b, int i)
    {
        int rows = Batches[i].Ids.Length;
        var values = new float[(long)rows * _width];
        lock (_file)
        {
            _file.Position = _offsets[i];
            _file.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
        }
        var t = b.Alloc(rows, _width);
        b.Upload(t, values);
        return t;
    }

    /// <summary>Sequence <paramref name="i"/>'s teacher rows, one a position (null where nothing is learned).</summary>
    public LoopTeacherRow?[] Teachers(int i) => _teachers[i];

    public void Dispose() => _file.Dispose();
}
