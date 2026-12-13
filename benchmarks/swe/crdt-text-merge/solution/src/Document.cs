using System.Text;

namespace Crdt;

/// <summary>
/// The state that follows from the set of applied operations (SPEC 3): the
/// elements in order, which operations are effective, and the marks.
/// </summary>
internal sealed class Document
{
    private sealed class Record
    {
        public Record(Op op)
        {
            Op = op;
        }

        public readonly Op Op;

        /// <summary>How many effective Undo operations point at this one. Effective iff zero.</summary>
        public int Undos;

        /// <summary>Insert: its element.</summary>
        public Element? Element;
    }

    private readonly Dictionary<OpId, Record> _applied = new();
    private readonly List<Op> _log = new();
    private readonly List<Record> _marks = new();
    private readonly Sequence _sequence = new();

    public int MaxCounter { get; private set; }

    public IReadOnlyList<Op> Log => _log;

    public int Length => _sequence.VisibleCount;

    public bool Has(OpId id) => _applied.ContainsKey(id);

    public OpId VisibleAt(int index) => _sequence.VisibleAt(index).Id;

    /// <summary>The id of the element after the given one, visible or not, or None.</summary>
    public OpId Following(OpId id)
    {
        Element? next = _sequence.Next(_applied[id].Element!);
        return next is null ? OpId.None : next.Id;
    }

    /// <summary>Applies an operation whose dependencies have all been applied.</summary>
    public void Apply(Op op)
    {
        var record = new Record(op);
        _applied.Add(op.Id, record);
        _log.Add(op);
        if (op.Id.Counter > MaxCounter)
        {
            MaxCounter = op.Id.Counter;
        }
        switch (op.Kind)
        {
            case OpKind.Insert:
                record.Element = _sequence.Add(op.Id, op.Ch, op.Ref.IsNone ? null : _applied[op.Ref].Element);
                break;
            case OpKind.Delete:
                Element target = _applied[op.Ref].Element!;
                target.Deletes++;
                _sequence.Refresh(target);
                break;
            case OpKind.Mark:
                _marks.Add(record);
                break;
            default:
                Count(_applied[op.Ref], 1);
                break;
        }
    }

    /// <summary>
    /// An Undo pointing at <paramref name="target"/> became effective (+1) or stopped being so (-1).
    /// When that flips the target, and the target is itself an Undo, the change carries on down the chain.
    /// </summary>
    private void Count(Record target, int delta)
    {
        while (true)
        {
            bool was = target.Undos == 0;
            target.Undos += delta;
            bool now = target.Undos == 0;
            if (was == now)
            {
                return;
            }
            switch (target.Op.Kind)
            {
                case OpKind.Insert:
                    target.Element!.InsertEffective = now;
                    _sequence.Refresh(target.Element);
                    return;
                case OpKind.Delete:
                    Element deleted = _applied[target.Op.Ref].Element!;
                    deleted.Deletes += now ? 1 : -1;
                    _sequence.Refresh(deleted);
                    return;
                case OpKind.Mark:
                    return;
                default:
                    delta = now ? 1 : -1;
                    target = _applied[target.Op.Ref];
                    break;
            }
        }
    }

    public string Text()
    {
        var text = new StringBuilder(_sequence.VisibleCount);
        foreach (Element e in _sequence.InOrder())
        {
            if (e.Visible)
            {
                text.Append(e.Ch);
            }
        }
        return text.ToString();
    }

    public string Snapshot()
    {
        // Where each effective mark starts and stops, as positions among all elements.
        var edges = new List<(int Position, bool Start, Record Mark)>();
        int count = _sequence.Count;
        foreach (Record mark in _marks)
        {
            if (mark.Undos != 0)
            {
                continue;
            }
            Op op = mark.Op;
            int from = _sequence.Position(_applied[op.Ref].Element!);
            int to = op.EndInclusive ? _sequence.Position(_applied[op.End].Element!) + 1
                : op.End.IsNone ? count
                : _sequence.Position(_applied[op.End].Element!);
            if (from < to)
            {
                edges.Add((from, true, mark));
                edges.Add((to, false, mark));
            }
        }
        edges.Sort((a, b) => a.Position.CompareTo(b.Position));

        var covering = new Dictionary<string, SortedSet<OpId>>(StringComparer.Ordinal);
        var on = new SortedSet<string>(StringComparer.Ordinal);
        string label = "";
        string open = "";
        var text = new StringBuilder(_sequence.VisibleCount + 16);
        int edge = 0;
        int position = 0;
        foreach (Element e in _sequence.InOrder())
        {
            if (edge < edges.Count && edges[edge].Position == position)
            {
                while (edge < edges.Count && edges[edge].Position == position)
                {
                    var (_, start, mark) = edges[edge++];
                    string name = mark.Op.Name;
                    if (!covering.TryGetValue(name, out var ids))
                    {
                        covering[name] = ids = new SortedSet<OpId>();
                    }
                    if (start)
                    {
                        ids.Add(mark.Op.Id);
                    }
                    else
                    {
                        ids.Remove(mark.Op.Id);
                    }
                    // Last writer wins: the covering mark with the greatest id decides.
                    if (ids.Count > 0 && _applied[ids.Max].Op.On)
                    {
                        on.Add(name);
                    }
                    else
                    {
                        on.Remove(name);
                    }
                }
                label = string.Join(",", on);
            }
            position++;
            if (!e.Visible)
            {
                continue;
            }
            if (label != open)
            {
                if (open.Length > 0)
                {
                    text.Append('}');
                }
                if (label.Length > 0)
                {
                    text.Append('{').Append(label).Append(':');
                }
                open = label;
            }
            if (e.Ch is '\\' or '{' or '}')
            {
                text.Append('\\');
            }
            text.Append(e.Ch);
        }
        if (open.Length > 0)
        {
            text.Append('}');
        }
        return text.ToString();
    }
}
