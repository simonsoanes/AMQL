namespace Crdt;

/// <summary>One replica of the shared document. See docs/SPEC.md.</summary>
public sealed class Replica
{
    private readonly Document _document = new();

    /// <summary>Operations received whose dependencies have not all been applied.</summary>
    private readonly Dictionary<OpId, Op> _pending = new();

    /// <summary>Buffered operations, each filed under one dependency it is still waiting for.</summary>
    private readonly Dictionary<OpId, List<Op>> _waiting = new();

    private readonly List<OpId> _undo = new();
    private readonly List<OpId> _redo = new();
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

    public int AppliedCount => _document.Log.Count;

    public int PendingCount => _pending.Count;

    public string Snapshot() => _document.Snapshot();

    public Op Insert(int index, char ch)
    {
        if (index < 0 || index > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        OpId origin = index == 0 ? OpId.None : _document.VisibleAt(index - 1);
        return Edit(Op.Insert(NextId(), _last, origin, ch));
    }

    public IReadOnlyList<Op> InsertText(int index, string text)
    {
        if (index < 0 || index > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        var ops = new List<Op>(text.Length);
        // Each character goes after the one before it.
        OpId origin = index == 0 ? OpId.None : _document.VisibleAt(index - 1);
        foreach (char ch in text)
        {
            Op op = Edit(Op.Insert(NextId(), _last, origin, ch));
            ops.Add(op);
            origin = op.Id;
        }
        return ops;
    }

    public Op Delete(int index)
    {
        if (index < 0 || index >= Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        return Edit(Op.Delete(NextId(), _last, _document.VisibleAt(index)));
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
        OpId last = length == 1 ? first : _document.VisibleAt(start + length - 1);
        Op op = expand
            ? Op.Mark(NextId(), _last, first, _document.Following(last), false, name, on)
            : Op.Mark(NextId(), _last, first, last, true, name, on);
        return Edit(op);
    }

    public Op? Undo() => Reverse(_undo, _redo);

    public Op? Redo() => Reverse(_redo, _undo);

    public void Receive(Op op)
    {
        if (_document.Has(op.Id) || _pending.ContainsKey(op.Id))
        {
            return;
        }
        OpId missing = Missing(op);
        if (!missing.IsNone)
        {
            _pending.Add(op.Id, op);
            Wait(missing, op);
            return;
        }
        _document.Apply(op);
        if (_waiting.Count == 0)
        {
            return;
        }
        // Whatever was waiting for this operation may be applicable now, and so on.
        var applied = new Queue<OpId>();
        applied.Enqueue(op.Id);
        while (applied.Count > 0)
        {
            if (!_waiting.Remove(applied.Dequeue(), out List<Op>? waiters))
            {
                continue;
            }
            foreach (Op waiter in waiters)
            {
                missing = Missing(waiter);
                if (missing.IsNone)
                {
                    _pending.Remove(waiter.Id);
                    _document.Apply(waiter);
                    applied.Enqueue(waiter.Id);
                }
                else
                {
                    Wait(missing, waiter);
                }
            }
        }
    }

    public void Merge(Replica other)
    {
        if (ReferenceEquals(other, this))
        {
            return;
        }
        IReadOnlyList<Op> log = other._document.Log;
        for (int i = 0; i < log.Count; i++)
        {
            Receive(log[i]);
        }
        foreach (Op op in other._pending.Values)
        {
            Receive(op);
        }
    }

    /// <summary>A dependency of the operation that has not been applied, or None.</summary>
    private OpId Missing(Op op)
    {
        if (!op.Prev.IsNone && !_document.Has(op.Prev))
        {
            return op.Prev;
        }
        if (!op.Ref.IsNone && !_document.Has(op.Ref))
        {
            return op.Ref;
        }
        if (!op.End.IsNone && !_document.Has(op.End))
        {
            return op.End;
        }
        return OpId.None;
    }

    private void Wait(OpId dependency, Op op)
    {
        if (!_waiting.TryGetValue(dependency, out List<Op>? waiters))
        {
            _waiting[dependency] = waiters = new List<Op>(1);
        }
        waiters.Add(op);
    }

    private OpId NextId() => new(_document.MaxCounter + 1, Id);

    private Op Generate(Op op)
    {
        _document.Apply(op);
        _last = op.Id;
        return op;
    }

    /// <summary>A local edit: applied, and the next thing Undo takes back.</summary>
    private Op Edit(Op op)
    {
        Generate(op);
        _undo.Add(op.Id);
        _redo.Clear();
        return op;
    }

    private Op? Reverse(List<OpId> from, List<OpId> to)
    {
        if (from.Count == 0)
        {
            return null;
        }
        OpId target = from[^1];
        from.RemoveAt(from.Count - 1);
        Op op = Generate(Op.Undo(NextId(), _last, target));
        to.Add(op.Id);
        return op;
    }
}
