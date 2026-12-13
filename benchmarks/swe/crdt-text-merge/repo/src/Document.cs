using System.Text;

namespace Crdt;

/// <summary>The state of one replica's copy of the document: the elements in order, with their marks.</summary>
internal sealed class Document
{
    private sealed class Element
    {
        public OpId Id;
        public char Ch;
        public bool Deleted;
        public SortedSet<string> Marks = new(StringComparer.Ordinal);
    }

    private readonly List<Element> _elements = new();

    public int Length
    {
        get
        {
            int n = 0;
            foreach (var e in _elements)
            {
                if (!e.Deleted)
                {
                    n++;
                }
            }
            return n;
        }
    }

    /// <summary>The id of the visible element at an index.</summary>
    public OpId VisibleAt(int index)
    {
        int n = 0;
        foreach (var e in _elements)
        {
            if (!e.Deleted && n++ == index)
            {
                return e.Id;
            }
        }
        throw new ArgumentOutOfRangeException(nameof(index));
    }

    /// <summary>The id of the element after the given one, visible or not, or None.</summary>
    public OpId Following(OpId id)
    {
        int i = IndexOf(id);
        return i + 1 < _elements.Count ? _elements[i + 1].Id : OpId.None;
    }

    public void Apply(Op op)
    {
        switch (op.Kind)
        {
            case OpKind.Insert:
                int at = op.Ref.IsNone ? 0 : IndexOf(op.Ref) + 1;
                _elements.Insert(at, new Element { Id = op.Id, Ch = op.Ch });
                break;
            case OpKind.Delete:
                _elements[IndexOf(op.Ref)].Deleted = true;
                break;
            case OpKind.Mark:
                int from = IndexOf(op.Ref);
                int to = op.EndInclusive ? IndexOf(op.End) + 1 : op.End.IsNone ? _elements.Count : IndexOf(op.End);
                for (int i = from; i < to; i++)
                {
                    if (op.On)
                    {
                        _elements[i].Marks.Add(op.Name);
                    }
                    else
                    {
                        _elements[i].Marks.Remove(op.Name);
                    }
                }
                break;
            default:
                throw new NotSupportedException("undo is not implemented");
        }
    }

    public string Text()
    {
        var text = new StringBuilder();
        foreach (var e in _elements)
        {
            if (!e.Deleted)
            {
                text.Append(e.Ch);
            }
        }
        return text.ToString();
    }

    public string Snapshot()
    {
        var text = new StringBuilder();
        string open = "";
        foreach (var e in _elements)
        {
            if (e.Deleted)
            {
                continue;
            }
            string marks = string.Join(",", e.Marks);
            if (marks != open)
            {
                if (open.Length > 0)
                {
                    text.Append('}');
                }
                if (marks.Length > 0)
                {
                    text.Append('{').Append(marks).Append(':');
                }
                open = marks;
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

    private int IndexOf(OpId id)
    {
        for (int i = 0; i < _elements.Count; i++)
        {
            if (_elements[i].Id == id)
            {
                return i;
            }
        }
        throw new InvalidOperationException($"element {id} is not in the document");
    }
}
