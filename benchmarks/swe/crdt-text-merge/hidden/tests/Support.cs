using System.Text;

namespace Crdt.Acceptance;

/// <summary>A small deterministic generator, so that the random tests are the same everywhere.</summary>
internal sealed class Lcg
{
    private ulong _state;

    public Lcg(ulong seed)
    {
        _state = seed;
    }

    public int Next(int bound)
    {
        unchecked
        {
            _state = _state * 6364136223846793005UL + 1442695040888963407UL;
        }
        return (int)((_state >> 33) % (ulong)bound);
    }

    public List<T> Shuffle<T>(IReadOnlyList<T> items)
    {
        var copy = new List<T>(items);
        for (int i = copy.Count - 1; i > 0; i--)
        {
            int j = Next(i + 1);
            (copy[i], copy[j]) = (copy[j], copy[i]);
        }
        return copy;
    }
}

internal static class Net
{
    public static void Send(Replica to, IEnumerable<Op> ops)
    {
        foreach (Op op in ops)
        {
            to.Receive(op);
        }
    }

    public static void Send(Replica to, params Op[] ops) => Send(to, (IEnumerable<Op>)ops);

    public static uint Hash(string text)
    {
        uint h = 2166136261;
        foreach (char c in text)
        {
            unchecked
            {
                h = (h ^ c) * 16777619;
            }
        }
        return h;
    }
}
