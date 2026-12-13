using System.Numerics;

namespace ExactAlgebra;

/// <summary>
/// An immutable polynomial in one variable x with rational coefficients.
/// Coefficients are stored lowest degree first with no trailing zero, so equal
/// polynomials are equal objects (Equals, ==). The zero polynomial has degree -1.
/// </summary>
public sealed class Polynomial : IEquatable<Polynomial>
{
    private readonly Rational[] _c;

    /// <summary>From coefficients, lowest degree first. Trailing zeros are dropped.</summary>
    public Polynomial(IEnumerable<Rational> ascending)
    {
        var c = ascending.ToArray();
        int n = c.Length;
        while (n > 0 && c[n - 1].IsZero)
        {
            n--;
        }
        if (n != c.Length)
        {
            Array.Resize(ref c, n);
        }
        _c = c;
    }

    public static readonly Polynomial Zero = new(Array.Empty<Rational>());
    public static readonly Polynomial One = new(new[] { Rational.One });
    public static readonly Polynomial X = new(new[] { Rational.Zero, Rational.One });

    public static Polynomial Constant(Rational value) => new(new[] { value });

    /// <summary>From integer coefficients, lowest degree first.</summary>
    public static Polynomial FromIntegers(IEnumerable<BigInteger> ascending) => new(ascending.Select(v => new Rational(v)));

    /// <summary>The monic polynomial with exactly these roots (with repetition).</summary>
    public static Polynomial FromRoots(IEnumerable<Rational> roots)
    {
        var p = One;
        foreach (var r in roots)
        {
            p *= new Polynomial(new[] { -r, Rational.One });
        }
        return p;
    }

    /// <summary>-1 for the zero polynomial.</summary>
    public int Degree => _c.Length - 1;

    public bool IsZero => _c.Length == 0;

    /// <summary>The coefficient of x^i (zero beyond the degree).</summary>
    public Rational this[int i] => i >= 0 && i < _c.Length ? _c[i] : Rational.Zero;

    /// <summary>Zero for the zero polynomial.</summary>
    public Rational LeadingCoefficient => _c.Length == 0 ? Rational.Zero : _c[^1];

    public IReadOnlyList<Rational> Coefficients => _c;

    public static Polynomial operator +(Polynomial a, Polynomial b)
    {
        var c = new Rational[Math.Max(a._c.Length, b._c.Length)];
        for (int i = 0; i < c.Length; i++)
        {
            c[i] = a[i] + b[i];
        }
        return new Polynomial(c);
    }

    public static Polynomial operator -(Polynomial a, Polynomial b)
    {
        var c = new Rational[Math.Max(a._c.Length, b._c.Length)];
        for (int i = 0; i < c.Length; i++)
        {
            c[i] = a[i] - b[i];
        }
        return new Polynomial(c);
    }

    public static Polynomial operator -(Polynomial a) => a.Scale(-1);

    public static Polynomial operator *(Polynomial a, Polynomial b)
    {
        if (a.IsZero || b.IsZero)
        {
            return Zero;
        }
        var c = new Rational[a._c.Length + b._c.Length - 1];
        for (int i = 0; i < a._c.Length; i++)
        {
            if (a._c[i].IsZero)
            {
                continue;
            }
            for (int j = 0; j < b._c.Length; j++)
            {
                c[i + j] += a._c[i] * b._c[j];
            }
        }
        return new Polynomial(c);
    }

    public Polynomial Scale(Rational factor) => new(_c.Select(v => v * factor));

    /// <summary>This polynomial raised to a non-negative integer power.</summary>
    public Polynomial Pow(int exponent)
    {
        if (exponent < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(exponent));
        }
        var result = One;
        for (int i = 0; i < exponent; i++)
        {
            result *= this;
        }
        return result;
    }

    /// <summary>The exact value at x (Horner's rule).</summary>
    public Rational Evaluate(Rational x)
    {
        var acc = Rational.Zero;
        for (int i = _c.Length - 1; i >= 0; i--)
        {
            acc = acc * x + _c[i];
        }
        return acc;
    }

    public Polynomial Derivative()
    {
        if (_c.Length <= 1)
        {
            return Zero;
        }
        var c = new Rational[_c.Length - 1];
        for (int i = 1; i < _c.Length; i++)
        {
            c[i - 1] = _c[i] * i;
        }
        return new Polynomial(c);
    }

    /// <summary>
    /// Schoolbook division over the rationals: a = Quotient * b + Remainder with
    /// deg Remainder &lt; deg b.
    /// </summary>
    public static (Polynomial Quotient, Polynomial Remainder) DivRem(Polynomial a, Polynomial b)
    {
        if (b.IsZero)
        {
            throw new DivideByZeroException("Division by the zero polynomial.");
        }
        if (a.Degree < b.Degree)
        {
            return (Zero, a);
        }
        var r = a._c.ToArray();
        var q = new Rational[a.Degree - b.Degree + 1];
        var lead = b.LeadingCoefficient;
        for (int k = q.Length - 1; k >= 0; k--)
        {
            var f = r[k + b.Degree] / lead;
            q[k] = f;
            if (f.IsZero)
            {
                continue;
            }
            for (int j = 0; j <= b.Degree; j++)
            {
                r[k + j] -= f * b._c[j];
            }
        }
        return (new Polynomial(q), new Polynomial(r.Take(b.Degree)));
    }

    /// <summary>
    /// The primitive form (docs/SPEC.md, section 1): the positive rational multiple
    /// whose coefficients are integers with greatest common divisor 1 and whose
    /// leading coefficient is positive. The zero polynomial is its own primitive form.
    /// </summary>
    public Polynomial Primitive()
    {
        if (IsZero)
        {
            return this;
        }
        var den = BigInteger.One;
        foreach (var v in _c)
        {
            den = den / BigInteger.GreatestCommonDivisor(den, v.Den) * v.Den;
        }
        var ints = _c.Select(v => v.Num * (den / v.Den)).ToArray();
        var g = BigInteger.Zero;
        foreach (var v in ints)
        {
            g = BigInteger.GreatestCommonDivisor(g, v);
        }
        if (ints[^1].Sign < 0)
        {
            g = -g;
        }
        return FromIntegers(ints.Select(v => v / g));
    }

    public bool Equals(Polynomial? other) => other is not null && _c.AsSpan().SequenceEqual(other._c);

    public override bool Equals(object? obj) => Equals(obj as Polynomial);

    public override int GetHashCode()
    {
        var h = new HashCode();
        foreach (var v in _c)
        {
            h.Add(v);
        }
        return h.ToHashCode();
    }

    public static bool operator ==(Polynomial? a, Polynomial? b) => a is null ? b is null : a.Equals(b);
    public static bool operator !=(Polynomial? a, Polynomial? b) => !(a == b);

    /// <summary>
    /// Terms from the highest degree down: "2*x^3 - 1/2*x + 7", "-x^2 + x", "0".
    /// A coefficient of 1 or -1 is not written before x.
    /// </summary>
    public override string ToString()
    {
        if (IsZero)
        {
            return "0";
        }
        var b = new StringBuilder();
        for (int i = _c.Length - 1; i >= 0; i--)
        {
            var v = _c[i];
            if (v.IsZero)
            {
                continue;
            }
            if (b.Length == 0)
            {
                if (v.Sign < 0)
                {
                    b.Append('-');
                }
            }
            else
            {
                b.Append(v.Sign < 0 ? " - " : " + ");
            }
            var m = v.Abs();
            if (i == 0)
            {
                b.Append(m);
                continue;
            }
            if (m != Rational.One)
            {
                b.Append(m).Append('*');
            }
            b.Append('x');
            if (i > 1)
            {
                b.Append('^').Append(i);
            }
        }
        return b.ToString();
    }

    /// <summary>
    /// Parses what ToString writes, more loosely: terms joined by + and -, each
    /// "c", "x", "x^n", "c*x", "c*x^n" or "cx^n", with c an integer or a fraction
    /// "a/b". Spaces are ignored and terms of the same degree are added.
    /// </summary>
    public static Polynomial Parse(string text)
    {
        string s = text.Replace(" ", "");
        if (s.Length == 0)
        {
            throw new FormatException("An empty polynomial.");
        }
        var c = new List<Rational>();
        int pos = 0;
        while (pos < s.Length)
        {
            int sign = 1;
            if (s[pos] == '+' || s[pos] == '-')
            {
                sign = s[pos] == '-' ? -1 : 1;
                pos++;
            }
            else if (pos > 0)
            {
                throw new FormatException($"Expected + or - at {pos} in \"{text}\".");
            }
            int start = pos;
            while (pos < s.Length && (char.IsAsciiDigit(s[pos]) || s[pos] == '/'))
            {
                pos++;
            }
            Rational coefficient = pos > start ? Rational.Parse(s[start..pos]) : Rational.One;
            bool hadNumber = pos > start;
            int degree = 0;
            if (pos < s.Length && s[pos] == '*')
            {
                pos++;
                if (pos >= s.Length || s[pos] != 'x')
                {
                    throw new FormatException($"Expected x at {pos} in \"{text}\".");
                }
            }
            if (pos < s.Length && s[pos] == 'x')
            {
                pos++;
                degree = 1;
                if (pos < s.Length && s[pos] == '^')
                {
                    pos++;
                    int digits = pos;
                    while (pos < s.Length && char.IsAsciiDigit(s[pos]))
                    {
                        pos++;
                    }
                    if (pos == digits)
                    {
                        throw new FormatException($"Expected an exponent at {pos} in \"{text}\".");
                    }
                    degree = int.Parse(s[digits..pos]);
                }
            }
            else if (!hadNumber)
            {
                throw new FormatException($"Expected a term at {pos} in \"{text}\".");
            }
            while (c.Count <= degree)
            {
                c.Add(Rational.Zero);
            }
            c[degree] += coefficient * sign;
        }
        return new Polynomial(c);
    }
}
