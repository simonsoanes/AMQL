namespace Crdt;

/// <summary>
/// One element of the document: a node of the insertion tree (origin, depth,
/// children) and, at the same time, a node of the balanced tree that keeps
/// the elements in document order.
/// </summary>
internal sealed class Element
{
    public OpId Id;
    public char Ch;
    public int Depth;

    /// <summary>The elements inserted after this one, ascending by id.</summary>
    public List<Element>? Children;

    public bool InsertEffective = true;
    public int Deletes;
    public bool Visible = true;

    // The order tree (a treap keyed by position).
    public Element? Left;
    public Element? Right;
    public Element? Up;
    public uint Priority;
    public int Count = 1;
    public int VisibleCount = 1;
    public int MinDepth;
}

/// <summary>
/// The elements in document order (SPEC 3.2): the pre-order of the insertion
/// tree with children in descending id order. Every operation is logarithmic
/// in the number of elements: the order is held in a treap whose nodes know
/// how many elements and visible elements are below them and the smallest
/// insertion-tree depth below them, which is what finds the end of a subtree.
/// </summary>
internal sealed class Sequence
{
    private readonly List<Element> _top = new();
    private Element? _root;
    private uint _seed = 0x9E3779B9;

    public int Count => _root?.Count ?? 0;

    public int VisibleCount => _root?.VisibleCount ?? 0;

    public Element Add(OpId id, char ch, Element? origin)
    {
        var e = new Element { Id = id, Ch = ch, Depth = origin is null ? 1 : origin.Depth + 1 };
        e.MinDepth = e.Depth;
        unchecked
        {
            _seed = _seed * 1664525u + 1013904223u;
            e.Priority = _seed ^ (_seed >> 15);
        }
        List<Element> siblings = origin is null ? _top : origin.Children ??= new List<Element>(1);
        int n = siblings.Count;
        if (n == 0)
        {
            siblings.Add(e);
            if (origin is null)
            {
                InsertBefore(e, null);
            }
            else
            {
                InsertAfter(e, origin);
            }
            return e;
        }
        // How many siblings have a smaller id. The newest is nearly always the greatest.
        int smaller = n;
        if (siblings[n - 1].Id > id)
        {
            int low = 0, high = n - 1;
            while (low < high)
            {
                int middle = (low + high) >> 1;
                if (siblings[middle].Id < id)
                {
                    low = middle + 1;
                }
                else
                {
                    high = middle;
                }
            }
            smaller = low;
        }
        siblings.Insert(smaller, e);
        if (smaller > 0)
        {
            // Right before the next smaller sibling: after every greater sibling's subtree.
            InsertBefore(e, siblings[smaller - 1]);
        }
        else
        {
            // The smallest child: after the whole subtree of the origin.
            InsertBefore(e, origin is null ? null : AfterSubtree(origin));
        }
        return e;
    }

    /// <summary>Recomputes whether an element is visible and updates the counts above it.</summary>
    public void Refresh(Element e)
    {
        bool visible = e.InsertEffective && e.Deletes == 0;
        if (visible == e.Visible)
        {
            return;
        }
        e.Visible = visible;
        int delta = visible ? 1 : -1;
        for (Element? n = e; n is not null; n = n.Up)
        {
            n.VisibleCount += delta;
        }
    }

    public Element VisibleAt(int index)
    {
        Element? n = _root;
        while (n is not null)
        {
            int left = n.Left is null ? 0 : n.Left.VisibleCount;
            if (index < left)
            {
                n = n.Left;
                continue;
            }
            index -= left;
            if (n.Visible)
            {
                if (index == 0)
                {
                    return n;
                }
                index--;
            }
            n = n.Right;
        }
        throw new ArgumentOutOfRangeException(nameof(index));
    }

    /// <summary>The element that follows in document order, visible or not.</summary>
    public Element? Next(Element e)
    {
        if (e.Right is not null)
        {
            Element n = e.Right;
            while (n.Left is not null)
            {
                n = n.Left;
            }
            return n;
        }
        Element child = e;
        Element? parent = e.Up;
        while (parent is not null && parent.Right == child)
        {
            child = parent;
            parent = parent.Up;
        }
        return parent;
    }

    /// <summary>The zero-based position of an element among all elements.</summary>
    public int Position(Element e)
    {
        int position = e.Left is null ? 0 : e.Left.Count;
        Element n = e;
        while (n.Up is not null)
        {
            Element parent = n.Up;
            if (parent.Right == n)
            {
                position += (parent.Left is null ? 0 : parent.Left.Count) + 1;
            }
            n = parent;
        }
        return position;
    }

    /// <summary>Every element in document order.</summary>
    public List<Element> InOrder()
    {
        var all = new List<Element>(Count);
        var stack = new Stack<Element>();
        Element? n = _root;
        while (n is not null || stack.Count > 0)
        {
            if (n is not null)
            {
                stack.Push(n);
                n = n.Left;
            }
            else
            {
                n = stack.Pop();
                all.Add(n);
                n = n.Right;
            }
        }
        return all;
    }

    /// <summary>The first element after the subtree of <paramref name="e"/>: the next one that is not deeper than it.</summary>
    private static Element? AfterSubtree(Element e)
    {
        int depth = e.Depth;
        Element n = e;
        Element? below = e.Right;
        while (true)
        {
            if (below is not null && below.MinDepth <= depth)
            {
                // The leftmost element of this subtree that is shallow enough.
                Element at = below;
                while (true)
                {
                    if (at.Left is not null && at.Left.MinDepth <= depth)
                    {
                        at = at.Left;
                    }
                    else if (at.Depth <= depth)
                    {
                        return at;
                    }
                    else
                    {
                        at = at.Right!;
                    }
                }
            }
            Element? parent = n.Up;
            while (parent is not null && parent.Right == n)
            {
                n = parent;
                parent = n.Up;
            }
            if (parent is null)
            {
                return null;
            }
            if (parent.Depth <= depth)
            {
                return parent;
            }
            n = parent;
            below = parent.Right;
        }
    }

    private void InsertAfter(Element e, Element after)
    {
        if (after.Right is null)
        {
            after.Right = e;
            e.Up = after;
        }
        else
        {
            Element n = after.Right;
            while (n.Left is not null)
            {
                n = n.Left;
            }
            n.Left = e;
            e.Up = n;
        }
        Settle(e);
    }

    /// <summary>Puts a new element right before another, or at the end when there is none.</summary>
    private void InsertBefore(Element e, Element? before)
    {
        if (before is null)
        {
            if (_root is null)
            {
                _root = e;
                return;
            }
            Element n = _root;
            while (n.Right is not null)
            {
                n = n.Right;
            }
            n.Right = e;
            e.Up = n;
        }
        else if (before.Left is null)
        {
            before.Left = e;
            e.Up = before;
        }
        else
        {
            Element n = before.Left;
            while (n.Right is not null)
            {
                n = n.Right;
            }
            n.Right = e;
            e.Up = n;
        }
        Settle(e);
    }

    /// <summary>After a leaf was attached: fixes the counts above it and restores the heap order.</summary>
    private void Settle(Element e)
    {
        for (Element? n = e.Up; n is not null; n = n.Up)
        {
            n.Count++;
            n.VisibleCount++;
            if (e.Depth < n.MinDepth)
            {
                n.MinDepth = e.Depth;
            }
        }
        while (e.Up is not null && e.Priority > e.Up.Priority)
        {
            Rotate(e);
        }
    }

    /// <summary>Lifts a node above its parent.</summary>
    private void Rotate(Element x)
    {
        Element p = x.Up!;
        Element? g = p.Up;
        if (p.Left == x)
        {
            p.Left = x.Right;
            if (x.Right is not null)
            {
                x.Right.Up = p;
            }
            x.Right = p;
        }
        else
        {
            p.Right = x.Left;
            if (x.Left is not null)
            {
                x.Left.Up = p;
            }
            x.Left = p;
        }
        p.Up = x;
        x.Up = g;
        if (g is null)
        {
            _root = x;
        }
        else if (g.Left == p)
        {
            g.Left = x;
        }
        else
        {
            g.Right = x;
        }
        x.Count = p.Count;
        x.VisibleCount = p.VisibleCount;
        x.MinDepth = p.MinDepth;
        int count = 1, visible = p.Visible ? 1 : 0, depth = p.Depth;
        if (p.Left is not null)
        {
            count += p.Left.Count;
            visible += p.Left.VisibleCount;
            depth = Math.Min(depth, p.Left.MinDepth);
        }
        if (p.Right is not null)
        {
            count += p.Right.Count;
            visible += p.Right.VisibleCount;
            depth = Math.Min(depth, p.Right.MinDepth);
        }
        p.Count = count;
        p.VisibleCount = visible;
        p.MinDepth = depth;
    }
}
