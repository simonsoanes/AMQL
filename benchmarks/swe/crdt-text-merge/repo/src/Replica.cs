namespace Crdt;

/// <summary>
/// One replica of the shared document. See docs/SPEC.md.
///
/// This implementation applies operations in the order it gets them. It is
/// right only when every replica receives every operation once, in the order
/// the operations were generated.
/// </summary>
public sealed class Replica
{
    private readonly Document _document = new();
    private readonly List<Op> _log = new();
    private int _counter;
    private OpId _last = OpId.None;

    public Replica(int id)
    {
        if (id < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(id));
        }
        Id = id;
    }

    public int Id { get; }

    public string Text => _document.Text();

    public int Length => _document.Length;

    public int AppliedCount => _log.Count;

    public int PendingCount => 0;

    public string Snapshot() => _document.Snapshot();

    public Op Insert(int index, char ch)
    {
        if (index < 0 || index > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        OpId origin = index == 0 ? OpId.None : _document.VisibleAt(index - 1);
        return Generate(Op.Insert(NextId(), _last, origin, ch));
    }

    public IReadOnlyList<Op> InsertText(int index, string text)
    {
        if (index < 0 || index > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        var ops = new List<Op>();
        for (int i = 0; i < text.Length; i++)
        {
            ops.Add(Insert(index + i, text[i]));
        }
        return ops;
    }

    public Op Delete(int index)
    {
        if (index < 0 || index >= Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        return Generate(Op.Delete(NextId(), _last, _document.VisibleAt(index)));
    }

    public Op Format(int start, int length, string name, bool on, bool expand)
    {
        if (start < 0 || start >= Length)
        {
            throw new ArgumentOutOfRangeException(nameof(start));
        }
        if (length < 1 || start + length > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(length));
        }
        if (name.Length == 0 || name.Any(c => c < 'a' || c > 'z'))
        {
            throw new ArgumentException("a mark name is one or more lower-case ASCII letters", nameof(name));
        }
        OpId first = _document.VisibleAt(start);
        OpId last = _document.VisibleAt(start + length - 1);
        Op op = expand
            ? Op.Mark(NextId(), _last, first, _document.Following(last), false, name, on)
            : Op.Mark(NextId(), _last, first, last, true, name, on);
        return Generate(op);
    }

    public Op? Undo() => throw new NotSupportedException("undo is not implemented");

    public Op? Redo() => throw new NotSupportedException("redo is not implemented");

    public void Receive(Op op)
    {
        _document.Apply(op);
        _log.Add(op);
    }

    public void Merge(Replica other)
    {
        foreach (Op op in other._log.ToList())
        {
            if (!_log.Any(known => known.Id == op.Id))
            {
                Receive(op);
            }
        }
    }

    private OpId NextId() => new(++_counter, Id);

    private Op Generate(Op op)
    {
        _document.Apply(op);
        _log.Add(op);
        _last = op.Id;
        return op;
    }
}
