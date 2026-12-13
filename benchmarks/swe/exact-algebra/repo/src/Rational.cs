using System.Numerics;

namespace ExactAlgebra;

/// <summary>
/// An exact rational number: a BigInteger numerator over a positive BigInteger
/// denominator, always in lowest terms. Zero is 0/1.
/// </summary>
public readonly struct Rational : IEquatable<Rational>, IComparable<Rational>
{
    private readonly BigInteger _num;
    private readonly BigInteger _den; // 0 only in default(Rational), which is zero

    public Rational(BigInteger numerator, BigInteger denominator)
    {
        if (denominator.IsZero)
        {
            throw new DivideByZeroException("A rational number cannot have a zero denominator.");
        }
        if (denominator.Sign < 0)
        {
            numerator = -numerator;
            denominator = -denominator;
        }
        if (!denominator.IsOne)
        {
            var g = BigInteger.GreatestCommonDivisor(numerator, denominator);
            if (!g.IsOne)
            {
                numerator /= g;
                denominator /= g;
            }
        }
        _num = numerator;
        _den = denominator;
    }

    public Rational(BigInteger value)
    {
        _num = value;
        _den = BigInteger.One;
    }

    public static readonly Rational Zero = new(BigInteger.Zero);
    public static readonly Rational One = new(BigInteger.One);

    public BigInteger Num => _num;
    public BigInteger Den => _den.IsZero ? BigInteger.One : _den;

    public bool IsZero => _num.IsZero;
    public bool IsInteger => Den.IsOne;

    /// <summary>-1, 0 or 1.</summary>
    public int Sign => _num.Sign;

    public static implicit operator Rational(int value) => new(new BigInteger(value));
    public static implicit operator Rational(long value) => new(new BigInteger(value));
    public static implicit operator Rational(BigInteger value) => new(value);

    public static Rational operator +(Rational a, Rational b) =>
        a.Den.IsOne && b.Den.IsOne ? new Rational(a._num + b._num) : new Rational(a._num * b.Den + b._num * a.Den, a.Den * b.Den);

    public static Rational operator -(Rational a, Rational b) =>
        a.Den.IsOne && b.Den.IsOne ? new Rational(a._num - b._num) : new Rational(a._num * b.Den - b._num * a.Den, a.Den * b.Den);

    public static Rational operator -(Rational a) => new(-a._num, a.Den);

    public static Rational operator *(Rational a, Rational b) =>
        a.Den.IsOne && b.Den.IsOne ? new Rational(a._num * b._num) : new Rational(a._num * b._num, a.Den * b.Den);

    public static Rational operator /(Rational a, Rational b)
    {
        if (b.IsZero)
        {
            throw new DivideByZeroException("Division of a rational number by zero.");
        }
        return new Rational(a._num * b.Den, a.Den * b._num);
    }

    public static bool operator ==(Rational a, Rational b) => a.Equals(b);
    public static bool operator !=(Rational a, Rational b) => !a.Equals(b);
    public static bool operator <(Rational a, Rational b) => a.CompareTo(b) < 0;
    public static bool operator >(Rational a, Rational b) => a.CompareTo(b) > 0;
    public static bool operator <=(Rational a, Rational b) => a.CompareTo(b) <= 0;
    public static bool operator >=(Rational a, Rational b) => a.CompareTo(b) >= 0;

    public Rational Abs() => new(BigInteger.Abs(_num), Den);

    /// <summary>The value raised to a non-negative integer power.</summary>
    public Rational Pow(int exponent)
    {
        if (exponent < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(exponent));
        }
        return new Rational(BigInteger.Pow(_num, exponent), BigInteger.Pow(Den, exponent));
    }

    /// <summary>The greatest integer not above the value.</summary>
    public BigInteger Floor()
    {
        var q = BigInteger.DivRem(_num, Den, out var r);
        return r.Sign < 0 ? q - 1 : q;
    }

    public int CompareTo(Rational other) => (_num * other.Den).CompareTo(other._num * Den);

    public bool Equals(Rational other) => _num == other._num && Den == other.Den;

    public override bool Equals(object? obj) => obj is Rational r && Equals(r);

    public override int GetHashCode() => HashCode.Combine(_num, Den);

    /// <summary>"7", "-3/4": the numerator, then "/" and the denominator unless it is 1.</summary>
    public override string ToString() => Den.IsOne ? _num.ToString() : _num + "/" + Den;

    /// <summary>Parses "7", "-3/4", "6/-8" (any integers; the result is normalised).</summary>
    public static Rational Parse(string text)
    {
        text = text.Trim();
        int slash = text.IndexOf('/');
        if (slash < 0)
        {
            return new Rational(BigInteger.Parse(text));
        }
        return new Rational(BigInteger.Parse(text[..slash].Trim()), BigInteger.Parse(text[(slash + 1)..].Trim()));
    }
}
