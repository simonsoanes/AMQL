namespace Crdt;

/// <summary>
/// The identity of an operation: a Lamport counter and the id of the replica
/// that generated it. Ordered by counter, then by replica. <see cref="None"/>
/// (0@0) stands for "nothing": the start of the document, no previous
/// operation, or an open end.
///
/// This file is part of the wire format and is fixed: it is replaced by the
/// original when the work is graded. See docs/SPEC.md.
/// </summary>
public readonly struct OpId : IEquatable<OpId>, IComparable<OpId>
{
    public static readonly OpId None = default;

    public OpId(int counter, int replica)
    {
        Counter = counter;
        Replica = replica;
    }

    public int Counter { get; }

    public int Replica { get; }

    public bool IsNone => Counter == 0 && Replica == 0;

    public int CompareTo(OpId other) =>
        Counter != other.Counter ? Counter.CompareTo(other.Counter) : Replica.CompareTo(other.Replica);

    public bool Equals(OpId other) => Counter == other.Counter && Replica == other.Replica;

    public override bool Equals(object? obj) => obj is OpId other && Equals(other);

    public override int GetHashCode() => unchecked(Counter * 31 + Replica);

    public static bool operator ==(OpId a, OpId b) => a.Equals(b);

    public static bool operator !=(OpId a, OpId b) => !a.Equals(b);

    public static bool operator <(OpId a, OpId b) => a.CompareTo(b) < 0;

    public static bool operator >(OpId a, OpId b) => a.CompareTo(b) > 0;

    /// <summary>"counter@replica", for example "12@3".</summary>
    public override string ToString() => Counter + "@" + Replica;
}
