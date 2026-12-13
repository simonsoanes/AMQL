namespace ExactAlgebra;

/// <summary>One factor of a square-free decomposition: the product of all the irreducible factors of one multiplicity.</summary>
public sealed record SquareFreeFactor(Polynomial Factor, int Multiplicity);

/// <summary>p = Content * product of Factor^Multiplicity (docs/SPEC.md, section 4).</summary>
public sealed record SquareFreeDecomposition(Rational Content, IReadOnlyList<SquareFreeFactor> Factors);

/// <summary>Square-free decomposition (docs/SPEC.md, section 4). Not implemented yet.</summary>
public static class SquareFree
{
    public static SquareFreeDecomposition Decompose(Polynomial p) => throw new NotImplementedException();

    /// <summary>The square-free part: the product of the factors of Decompose(p), each taken once.</summary>
    public static Polynomial Part(Polynomial p) => throw new NotImplementedException();
}
