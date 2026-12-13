namespace ExactAlgebra;

/// <summary>
/// A real algebraic number: the one real root of a polynomial in a closed
/// rational interval (docs/SPEC.md, section 7). Not implemented yet.
/// </summary>
public sealed class AlgebraicNumber : IComparable<AlgebraicNumber>
{
    /// <summary>The real root of p in [lo, hi]; there must be exactly one.</summary>
    public AlgebraicNumber(Polynomial p, Rational lo, Rational hi) => throw new NotImplementedException();

    /// <summary>-1, 0 or 1 as this number is less than, equal to or greater than the other.</summary>
    public int CompareTo(AlgebraicNumber? other) => throw new NotImplementedException();

    /// <summary>-1, 0 or 1 as this number is less than, equal to or greater than the rational.</summary>
    public int CompareTo(Rational value) => throw new NotImplementedException();

    /// <summary>-1, 0 or 1: the sign of the number.</summary>
    public int Sign => throw new NotImplementedException();

    /// <summary>Whether the number is rational.</summary>
    public bool IsRational => throw new NotImplementedException();
}
