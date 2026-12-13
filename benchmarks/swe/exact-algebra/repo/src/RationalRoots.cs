namespace ExactAlgebra;

/// <summary>A rational root and how many times it is a root.</summary>
public sealed record RationalRoot(Rational Root, int Multiplicity);

/// <summary>p = Content * product of (Den*x - Num)^Multiplicity over Roots * Remainder (docs/SPEC.md, section 5).</summary>
public sealed record RationalSplit(Rational Content, IReadOnlyList<RationalRoot> Roots, Polynomial Remainder);

/// <summary>Rational roots and the linear factors they give (docs/SPEC.md, section 5). Not implemented yet.</summary>
public static class RationalRoots
{
    /// <summary>Every rational root with its multiplicity, in increasing order.</summary>
    public static IReadOnlyList<RationalRoot> Find(Polynomial p) => throw new NotImplementedException();

    /// <summary>The rational roots split off as linear factors, and what is left.</summary>
    public static RationalSplit Split(Polynomial p) => throw new NotImplementedException();
}
