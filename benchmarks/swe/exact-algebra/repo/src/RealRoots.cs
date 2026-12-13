namespace ExactAlgebra;

/// <summary>
/// One real root: the point Lo = Hi when the root is rational, otherwise the open
/// interval (Lo, Hi) of docs/SPEC.md, section 6.
/// </summary>
public sealed record RootInterval(Rational Lo, Rational Hi, int Multiplicity);

/// <summary>Counting and isolating real roots exactly (docs/SPEC.md, section 6). Not implemented yet.</summary>
public static class RealRoots
{
    /// <summary>The number of distinct real roots.</summary>
    public static int Count(Polynomial p) => throw new NotImplementedException();

    /// <summary>The number of distinct real roots r with lo &lt;= r &lt;= hi.</summary>
    public static int Count(Polynomial p, Rational lo, Rational hi) => throw new NotImplementedException();

    /// <summary>Every distinct real root, in increasing order, in the canonical form of the specification.</summary>
    public static IReadOnlyList<RootInterval> Isolate(Polynomial p, Rational maxWidth) => throw new NotImplementedException();
}
