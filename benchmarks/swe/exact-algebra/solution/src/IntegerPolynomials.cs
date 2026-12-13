using System.Numerics;

namespace ExactAlgebra;

/// <summary>
/// Integer-coefficient workhorses behind the public operations. A polynomial
/// here is a BigInteger[] of coefficients, lowest degree first, with a nonzero
/// last element.
/// </summary>
internal static class IntegerPolynomials
{
    public static BigInteger[] Primitive(Polynomial p)
    {
        var q = p.Primitive();
        var a = new BigInteger[q.Degree + 1];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = q[i].Num;
        }
        return a;
    }

    public static Polynomial ToPolynomial(BigInteger[] a) => Polynomial.FromIntegers(a);

    /// <summary>The sign of a(n/d), d positive.</summary>
    public static int SignAt(BigInteger[] a, BigInteger n, BigInteger d)
    {
        int deg = a.Length - 1;
        var acc = a[deg];
        if (d.IsOne)
        {
            for (int i = deg - 1; i >= 0; i--)
            {
                acc = acc * n + a[i];
            }
            return acc.Sign;
        }
        var power = BigInteger.One;
        for (int i = deg - 1; i >= 0; i--)
        {
            power *= d;
            acc = acc * n + a[i] * power;
        }
        return acc.Sign;
    }

    public static int SignAt(BigInteger[] a, Rational x) => SignAt(a, x.Num, x.Den);

    /// <summary>a / b when b divides a over the integers, else null.</summary>
    public static BigInteger[]? DivideExact(BigInteger[] a, BigInteger[] b)
    {
        int da = a.Length - 1, db = b.Length - 1;
        if (da < db)
        {
            return null;
        }
        var r = (BigInteger[])a.Clone();
        var q = new BigInteger[da - db + 1];
        for (int k = da - db; k >= 0; k--)
        {
            var f = BigInteger.DivRem(r[k + db], b[db], out var rest);
            if (!rest.IsZero)
            {
                return null;
            }
            q[k] = f;
            if (f.IsZero)
            {
                continue;
            }
            for (int j = 0; j <= db; j++)
            {
                r[k + j] -= f * b[j];
            }
        }
        for (int i = 0; i < db; i++)
        {
            if (!r[i].IsZero)
            {
                return null;
            }
        }
        return q;
    }

    /// <summary>lc(b)^(deg a - deg b + 1) * a mod b; empty when zero. Needs deg a >= deg b.</summary>
    public static BigInteger[] PseudoRemainder(BigInteger[] a, BigInteger[] b)
    {
        int da = a.Length - 1, db = b.Length - 1;
        var r = (BigInteger[])a.Clone();
        var lead = b[db];
        for (int k = da - db; k >= 0; k--)
        {
            var top = r[k + db];
            for (int i = 0; i < k + db; i++)
            {
                r[i] *= lead;
            }
            if (!top.IsZero)
            {
                for (int j = 0; j < db; j++)
                {
                    r[k + j] -= top * b[j];
                }
            }
            r[k + db] = BigInteger.Zero;
        }
        int n = db;
        while (n > 0 && r[n - 1].IsZero)
        {
            n--;
        }
        return r[..n];
    }

    // ---- greatest common divisor, modular ----

    private static long Mod(BigInteger v, long p)
    {
        long r = (long)(v % p);
        return r < 0 ? r + p : r;
    }

    private static long PowMod(long b, long e, long p)
    {
        long result = 1;
        b %= p;
        while (e > 0)
        {
            if ((e & 1) != 0)
            {
                result = result * b % p;
            }
            b = b * b % p;
            e >>= 1;
        }
        return result;
    }

    private static bool IsPrime(long n)
    {
        // Miller-Rabin; bases 2, 3, 5, 7 decide every n below 3,215,031,751.
        if (n < 2)
        {
            return false;
        }
        foreach (long q in new long[] { 2, 3, 5, 7 })
        {
            if (n % q == 0)
            {
                return n == q;
            }
        }
        long d = n - 1;
        int s = 0;
        while ((d & 1) == 0)
        {
            d >>= 1;
            s++;
        }
        foreach (long a in new long[] { 2, 3, 5, 7 })
        {
            long x = PowMod(a, d, n);
            if (x == 1 || x == n - 1)
            {
                continue;
            }
            bool composite = true;
            for (int i = 1; i < s && composite; i++)
            {
                x = x * x % n;
                composite = x != n - 1;
            }
            if (composite)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>The monic gcd of a and b modulo p (leading coefficients nonzero mod p).</summary>
    private static long[] GcdMod(long[] a, long[] b, long p)
    {
        int da = a.Length - 1, db = b.Length - 1;
        while (db >= 0)
        {
            if (da < db)
            {
                (a, b) = (b, a);
                (da, db) = (db, da);
            }
            long inv = PowMod(b[db], p - 2, p);
            while (da >= db)
            {
                long f = a[da] * inv % p;
                if (f != 0)
                {
                    int shift = da - db;
                    for (int j = 0; j < db; j++)
                    {
                        a[shift + j] = (a[shift + j] + (p - f) * b[j]) % p;
                    }
                }
                da--;
                while (da >= 0 && a[da] == 0)
                {
                    da--;
                }
            }
            (a, b) = (b, a);
            (da, db) = (db, da);
        }
        long scale = PowMod(a[da], p - 2, p);
        var g = new long[da + 1];
        for (int i = 0; i <= da; i++)
        {
            g[i] = a[i] * scale % p;
        }
        return g;
    }

    private static readonly BigInteger[] One = { BigInteger.One };

    /// <summary>
    /// The primitive gcd, positive leading coefficient, of two primitive
    /// polynomials: images modulo word-sized primes joined by the Chinese
    /// remainder theorem, and confirmed by exact division. Coefficients never grow
    /// past those of the answer.
    /// </summary>
    public static BigInteger[] Gcd(BigInteger[] a, BigInteger[] b)
    {
        if (a.Length == 1 || b.Length == 1)
        {
            return One;
        }
        var g = BigInteger.GreatestCommonDivisor(a[^1], b[^1]);
        long p = 1L << 31;
        var modulus = BigInteger.One;
        BigInteger[] acc = One;
        int degree = int.MaxValue;
        while (true)
        {
            do
            {
                p--;
            }
            while (!IsPrime(p));
            if (Mod(a[^1], p) == 0 || Mod(b[^1], p) == 0)
            {
                continue;
            }
            var ra = new long[a.Length];
            for (int i = 0; i < a.Length; i++)
            {
                ra[i] = Mod(a[i], p);
            }
            var rb = new long[b.Length];
            for (int i = 0; i < b.Length; i++)
            {
                rb[i] = Mod(b[i], p);
            }
            var h = GcdMod(ra, rb, p);
            int d = h.Length - 1;
            if (d == 0)
            {
                return One;
            }
            if (d > degree)
            {
                continue; // an unlucky prime
            }
            long gm = Mod(g, p);
            for (int i = 0; i <= d; i++)
            {
                h[i] = h[i] * gm % p;
            }
            bool changed = false;
            if (d < degree)
            {
                degree = d;
                modulus = p;
                acc = new BigInteger[d + 1];
                for (int i = 0; i <= d; i++)
                {
                    acc[i] = h[i] > p / 2 ? h[i] - p : h[i];
                }
                changed = true;
            }
            else
            {
                long inv = PowMod(Mod(modulus, p), p - 2, p);
                for (int i = 0; i <= d; i++)
                {
                    long diff = (h[i] - Mod(acc[i], p) + p) % p * inv % p;
                    if (diff > p / 2)
                    {
                        diff -= p;
                    }
                    if (diff != 0)
                    {
                        acc[i] += modulus * diff;
                        changed = true;
                    }
                }
                modulus *= p;
            }
            if (changed)
            {
                continue;
            }
            var content = BigInteger.Zero;
            foreach (var v in acc)
            {
                content = BigInteger.GreatestCommonDivisor(content, v);
            }
            if (acc[^1].Sign < 0)
            {
                content = -content;
            }
            var candidate = new BigInteger[acc.Length];
            for (int i = 0; i < acc.Length; i++)
            {
                candidate[i] = acc[i] / content;
            }
            if (DivideExact(a, candidate) is not null && DivideExact(b, candidate) is not null)
            {
                return candidate;
            }
        }
    }

    // ---- resultant, subresultant remainder sequence ----

    /// <summary>The resultant of two nonzero integer polynomials.</summary>
    public static BigInteger Resultant(BigInteger[] a, BigInteger[] b)
    {
        int sign = 1;
        if (a.Length < b.Length)
        {
            if ((a.Length - 1) % 2 == 1 && (b.Length - 1) % 2 == 1)
            {
                sign = -1;
            }
            (a, b) = (b, a);
        }
        BigInteger g = BigInteger.One, h = BigInteger.One;
        while (b.Length > 1)
        {
            int da = a.Length - 1, db = b.Length - 1, delta = da - db;
            if (da % 2 == 1 && db % 2 == 1)
            {
                sign = -sign;
            }
            var r = PseudoRemainder(a, b);
            if (r.Length == 0)
            {
                return BigInteger.Zero;
            }
            var divisor = g * BigInteger.Pow(h, delta);
            for (int i = 0; i < r.Length; i++)
            {
                r[i] /= divisor;
            }
            a = b;
            b = r;
            g = a[^1];
            if (delta > 0)
            {
                h = BigInteger.Pow(g, delta) / BigInteger.Pow(h, delta - 1);
            }
        }
        int n = a.Length - 1;
        var result = n == 0 ? BigInteger.One : BigInteger.Pow(b[0], n) / BigInteger.Pow(h, n - 1);
        return sign < 0 ? -result : result;
    }

    // ---- Sturm chains ----

    public static BigInteger[] Derivative(BigInteger[] a)
    {
        var d = new BigInteger[a.Length - 1];
        for (int i = 1; i < a.Length; i++)
        {
            d[i - 1] = a[i] * i;
        }
        return d;
    }

    private static void RemovePositiveContent(BigInteger[] a)
    {
        var content = BigInteger.Zero;
        foreach (var v in a)
        {
            content = BigInteger.GreatestCommonDivisor(content, v);
        }
        if (!content.IsOne)
        {
            for (int i = 0; i < a.Length; i++)
            {
                a[i] /= content;
            }
        }
    }

    /// <summary>
    /// The Sturm chain of a square-free polynomial of degree at least 1, each
    /// member scaled by a positive number to keep it small.
    /// </summary>
    public static List<BigInteger[]> SturmChain(BigInteger[] f)
    {
        var first = Derivative(f);
        RemovePositiveContent(first);
        var chain = new List<BigInteger[]> { f, first };
        while (chain[^1].Length > 1)
        {
            var a = chain[^2];
            var b = chain[^1];
            var r = PseudoRemainder(a, b);
            if (r.Length == 0)
            {
                break;
            }
            // The pseudo-remainder is lc(b)^(delta+1) times the remainder: undo that sign, then negate.
            bool flipped = b[^1].Sign < 0 && (a.Length - b.Length + 1) % 2 == 1;
            if (!flipped)
            {
                for (int i = 0; i < r.Length; i++)
                {
                    r[i] = -r[i];
                }
            }
            RemovePositiveContent(r);
            chain.Add(r);
        }
        return chain;
    }

    public static int Variations(List<BigInteger[]> chain, Rational x)
    {
        int count = 0, last = 0;
        foreach (var member in chain)
        {
            int s = SignAt(member, x.Num, x.Den);
            if (s != 0)
            {
                if (last != 0 && s != last)
                {
                    count++;
                }
                last = s;
            }
        }
        return count;
    }

    /// <summary>Sign variations at minus infinity (direction -1) or plus infinity (+1).</summary>
    public static int VariationsAtInfinity(List<BigInteger[]> chain, int direction)
    {
        int count = 0, last = 0;
        foreach (var member in chain)
        {
            int s = member[^1].Sign;
            if (direction < 0 && (member.Length - 1) % 2 == 1)
            {
                s = -s;
            }
            if (last != 0 && s != last)
            {
                count++;
            }
            last = s;
        }
        return count;
    }
}
