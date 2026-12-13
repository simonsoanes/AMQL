namespace ExactAlgebra;

/// <summary>Resultant and discriminant (docs/SPEC.md, section 3). Not implemented yet.</summary>
public static class Resultant
{
    /// <summary>The resultant of a and b: the determinant of their Sylvester matrix.</summary>
    public static Rational Of(Polynomial a, Polynomial b) => throw new NotImplementedException();

    /// <summary>The discriminant of a polynomial of degree at least 1.</summary>
    public static Rational Discriminant(Polynomial p) => throw new NotImplementedException();
}
