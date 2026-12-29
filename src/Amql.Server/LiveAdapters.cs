using Amql.Entail;
using Amql.Inference;

namespace Amql.Server;

// ── Adapters added and removed while the model serves (docs/server.md, "Adapters at run time") ──────
//
// An Entail adapter's root holds its container and weights; each reply runs a sibling of it that reads
// through them. The scheduler keeps the current set; a reply takes a reference on each adapter of the set
// when it is admitted and lets it go when it ends, so a reply runs the set it began with to the end. A root
// taken out of the set is disposed once the last reply that holds it has ended.

/// <summary>One Entail adapter of a model's live set, counted by the replies that run it.</summary>
internal sealed class SharedAdapter
{
    private int _refs = 1;   // the live set's own

    public SharedAdapter(string name, string dir, IEntailAdapter root)
    {
        Name = name;
        Dir = dir;
        Root = root;
        Sha256 = AdapterFiles.Sha256Of(dir);
    }

    /// <summary>What it is called in the API: its directory's name, or the name it was added under.</summary>
    public string Name { get; }

    /// <summary>The directory it was read from.</summary>
    public string Dir { get; }

    /// <summary>The hash of the folder's files as loaded (<see cref="AdapterFiles"/>); null for a folder that is not there.</summary>
    public string? Sha256 { get; }

    public IEntailAdapter Root { get; }

    /// <summary>Taken while the set's lock is held, so a removal cannot free it meanwhile.</summary>
    public void Retain() => Interlocked.Increment(ref _refs);

    /// <summary>Another reference, unless the last one has gone (the root is freed then): for a holder that may race the
    /// last release.</summary>
    public bool TryRetain()
    {
        int refs = Volatile.Read(ref _refs);
        while (refs > 0)
        {
            int seen = Interlocked.CompareExchange(ref _refs, refs + 1, refs);
            if (seen == refs)
            {
                return true;
            }
            refs = seen;
        }
        return false;
    }

    /// <summary>Lets one reference go; the last frees the root.</summary>
    public void Release()
    {
        if (Interlocked.Decrement(ref _refs) == 0)
        {
            Root.Dispose();
        }
    }
}

/// <summary>A model's current Entail adapters: replaced whole, read by each reply as it is admitted.</summary>
internal sealed class LiveAdapters
{
    private readonly object _lock = new();
    private SharedAdapter[] _current;

    public LiveAdapters(IEnumerable<SharedAdapter> initial) => _current = initial.ToArray();

    /// <summary>The adapters now, in the order they rule.</summary>
    public IReadOnlyList<SharedAdapter> Current
    {
        get
        {
            lock (_lock)
            {
                return _current;
            }
        }
    }

    /// <summary>The current set, each one retained for a reply (give each back with <see cref="Release"/>).</summary>
    public SharedAdapter[] Take()
    {
        lock (_lock)
        {
            foreach (var a in _current)
            {
                a.Retain();
            }
            return _current;
        }
    }

    /// <summary>Another reference on each of <paramref name="held"/>, which the caller already holds.</summary>
    public static SharedAdapter[] Again(SharedAdapter[] held)
    {
        foreach (var a in held)
        {
            a.Retain();
        }
        return held;
    }

    public static void Release(SharedAdapter[] held)
    {
        foreach (var a in held)
        {
            a.Release();
        }
    }

    /// <summary>Puts <paramref name="added"/> in the set, in place of one of the same name (which is
    /// freed once no reply runs it); true when it replaced one.</summary>
    public bool Put(SharedAdapter added)
    {
        SharedAdapter? old;
        lock (_lock)
        {
            int at = Array.FindIndex(_current, a => a.Name == added.Name);
            old = at >= 0 ? _current[at] : null;
            var next = _current.ToArray();
            if (at >= 0)
            {
                next[at] = added;
            }
            else
            {
                next = [.. next, added];
            }
            _current = next;
        }
        old?.Release();
        return old is not null;
    }

    /// <summary>Takes the adapter called <paramref name="name"/> out of the set; false when there is none.</summary>
    public bool Remove(string name)
    {
        SharedAdapter? old;
        lock (_lock)
        {
            old = _current.FirstOrDefault(a => a.Name == name);
            if (old is null)
            {
                return false;
            }
            _current = _current.Where(a => a != old).ToArray();
        }
        old.Release();
        return true;
    }

    /// <summary>At the model's end: the set lets its references go (replies have ended by then).</summary>
    public void Clear()
    {
        SharedAdapter[] all;
        lock (_lock)
        {
            all = _current;
            _current = [];
        }
        Release(all);
    }
}
