using System.Numerics;

namespace ExactAlgebra.Tests;

/// <summary>A fixed pseudo-random source, so large test inputs are the same on every run.</summary>
internal sealed class SpecRandom
{
    private ulong _state;

    public SpecRandom(ulong seed)
    {
        _state = seed;
    }

    /// <summary>31 bits.</summary>
    public uint Next()
    {
        _state = unchecked(_state * 6364136223846793005UL + 1442695040888963407UL);
        return (uint)(_state >> 33);
    }

    /// <summary>An integer of exactly this many bits, either sign.</summary>
    public BigInteger Bits(int bits)
    {
        BigInteger v = BigInteger.One;
        int got = 1;
        while (got < bits)
        {
            int take = Math.Min(31, bits - got);
            v = (v << take) | (Next() >> (31 - take));
            got += take;
        }
        return (Next() & 1) == 0 ? v : -v;
    }

    /// <summary>A polynomial of this degree whose coefficients all have this many bits.</summary>
    public Polynomial Poly(int degree, int bits)
    {
        var c = new BigInteger[degree + 1];
        for (int i = 0; i <= degree; i++)
        {
            c[i] = Bits(bits);
        }
        return Polynomial.FromIntegers(c);
    }
}
