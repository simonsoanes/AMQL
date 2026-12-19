using System.Numerics;
using System.Runtime.CompilerServices;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The fixed-point macros of the SILK reference (SigProc_FIX.h, macros.h, Inlines.h), with the
/// 32-bit wrap, truncation and saturation the C code has. Everything here is unchecked arithmetic;
/// casts to <see cref="short"/> mirror the C <c>(opus_int16)</c> casts inside the macros.
/// </summary>
internal static class SilkMath
{
    /// <summary>SILK_FIX_CONST: <c>(opus_int32)(c * (1 &lt;&lt; q) + 0.5)</c> in double.</summary>
    public static int FixConst(double c, int q) => (int)(c * (1L << q) + 0.5);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMULWB(int a32, int b32) => ((a32 >> 16) * (short)b32) + (((a32 & 0x0000FFFF) * (short)b32) >> 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMLAWB(int a32, int b32, int c32) => a32 + ((b32 >> 16) * (short)c32) + (((b32 & 0x0000FFFF) * (short)c32) >> 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMULWT(int a32, int b32) => (a32 >> 16) * (b32 >> 16) + (((a32 & 0x0000FFFF) * (b32 >> 16)) >> 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMULBB(int a32, int b32) => (short)a32 * (short)b32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMLABB(int a32, int b32, int c32) => a32 + (short)b32 * (short)c32;

    /// <summary>silk_SMLABB_ovflw: the same as SMLABB, the addition allowed to wrap.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMLABB_ovflw(int a32, int b32, int c32) => (int)((uint)a32 + (uint)((short)b32 * (short)c32));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMULWW(int a32, int b32) => SMULWB(a32, b32) + a32 * RSHIFT_ROUND(b32, 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMLAWW(int a32, int b32, int c32) => SMLAWB(a32, b32, c32) + b32 * RSHIFT_ROUND(c32, 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long SMULL(int a32, int b32) => (long)a32 * b32;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SMMUL(int a32, int b32) => (int)(((long)a32 * b32) >> 32);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ADD32_ovflw(int a, int b) => (int)((uint)a + (uint)b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SUB32_ovflw(int a, int b) => (int)((uint)a - (uint)b);

    /// <summary>silk_RAND: a linear congruential step, wrapping.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int RAND(int seed) => (int)(907633515u + (uint)seed * 196314165u);

    /// <summary>silk_RSHIFT_ROUND; requires shift &gt; 0.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int RSHIFT_ROUND(int a, int shift) => shift == 1 ? (a >> 1) + (a & 1) : ((a >> (shift - 1)) + 1) >> 1;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long RSHIFT_ROUND64(long a, int shift) => shift == 1 ? (a >> 1) + (a & 1) : ((a >> (shift - 1)) + 1) >> 1;

    /// <summary>silk_LSHIFT32: a left shift through unsigned, so it wraps.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int LSHIFT(int a, int shift) => (int)((uint)a << shift);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ADD_LSHIFT32(int a, int b, int shift) => a + (int)((uint)b << shift);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SAT16(int a) => a > short.MaxValue ? short.MaxValue : a < short.MinValue ? short.MinValue : a;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static short ADD_SAT16(int a, int b) => (short)SAT16(a + b);

    public static int ADD_SAT32(int a, int b)
    {
        long s = (long)a + b;
        return s > int.MaxValue ? int.MaxValue : s < int.MinValue ? int.MinValue : (int)s;
    }

    public static int SUB_SAT32(int a, int b)
    {
        long s = (long)a - b;
        return s > int.MaxValue ? int.MaxValue : s < int.MinValue ? int.MinValue : (int)s;
    }

    /// <summary>silk_LIMIT: clamps between two limits given in either order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int LIMIT(int a, int limit1, int limit2) =>
        limit1 > limit2
            ? (a > limit1 ? limit1 : (a < limit2 ? limit2 : a))
            : (a > limit2 ? limit2 : (a < limit1 ? limit1 : a));

    /// <summary>silk_LSHIFT_SAT32: saturates before shifting.</summary>
    public static int LSHIFT_SAT32(int a, int shift) => LSHIFT(LIMIT(a, int.MinValue >> shift, int.MaxValue >> shift), shift);

    /// <summary>silk_abs: wrong (wraps) for int.MinValue, as in C.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Abs(int a) => a > 0 ? a : -a;

    /// <summary>silk_CLZ32: leading zeros, 32 for zero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int CLZ32(int a) => BitOperations.LeadingZeroCount((uint)a);

    public static int ROR32(int a32, int rot)
    {
        uint x = (uint)a32;
        uint r = (uint)rot;
        uint m = (uint)-rot;
        if (rot == 0)
        {
            return a32;
        }
        if (rot < 0)
        {
            return (int)((x << (int)m) | (x >> (int)(32 - m)));
        }
        return (int)((x << (int)(32 - r)) | (x >> (int)r));
    }

    public static void CLZ_FRAC(int input, out int lz, out int fracQ7)
    {
        int lzeros = CLZ32(input);
        lz = lzeros;
        fracQ7 = ROR32(input, 24 - lzeros) & 0x7f;
    }

    /// <summary>silk_SQRT_APPROX.</summary>
    public static int SQRT_APPROX(int x)
    {
        if (x <= 0)
        {
            return 0;
        }
        CLZ_FRAC(x, out int lz, out int fracQ7);
        int y = (lz & 1) != 0 ? 32768 : 46214;
        y >>= lz >> 1;
        y = SMLAWB(y, y, SMULBB(213, fracQ7));
        return y;
    }

    /// <summary>silk_DIV32_varQ: approximately (a32 &lt;&lt; Qres) / b32.</summary>
    public static int DIV32_varQ(int a32, int b32, int qres)
    {
        int aHeadrm = CLZ32(Abs(a32)) - 1;
        int a32Nrm = LSHIFT(a32, aHeadrm);
        int bHeadrm = CLZ32(Abs(b32)) - 1;
        int b32Nrm = LSHIFT(b32, bHeadrm);
        int b32Inv = (int.MaxValue >> 2) / (b32Nrm >> 16);
        int result = SMULWB(a32Nrm, b32Inv);
        a32Nrm = SUB32_ovflw(a32Nrm, LSHIFT(SMMUL(b32Nrm, result), 3));
        result = SMLAWB(result, a32Nrm, b32Inv);
        int lshift = 29 + aHeadrm - bHeadrm - qres;
        if (lshift < 0)
        {
            return LSHIFT_SAT32(result, -lshift);
        }
        return lshift < 32 ? result >> lshift : 0;
    }

    /// <summary>silk_INVERSE32_varQ: approximately (1 &lt;&lt; Qres) / b32.</summary>
    public static int INVERSE32_varQ(int b32, int qres)
    {
        int bHeadrm = CLZ32(Abs(b32)) - 1;
        int b32Nrm = LSHIFT(b32, bHeadrm);
        int b32Inv = (int.MaxValue >> 2) / (b32Nrm >> 16);
        int result = LSHIFT(b32Inv, 16);
        int errQ32 = LSHIFT((1 << 29) - SMULWB(b32Nrm, b32Inv), 3);
        result = SMLAWW(result, errQ32, b32Inv);
        int lshift = 61 - bHeadrm - qres;
        if (lshift <= 0)
        {
            return LSHIFT_SAT32(result, -lshift);
        }
        return lshift < 32 ? result >> lshift : 0;
    }

    /// <summary>silk_lin2log: about 128 * log2(x).</summary>
    public static int Lin2Log(int inLin)
    {
        CLZ_FRAC(inLin, out int lz, out int fracQ7);
        return LSHIFT(31 - lz, 7) + SMLAWB(fracQ7, fracQ7 * (128 - fracQ7), 179);
    }

    /// <summary>silk_log2lin: about 2^(x/128).</summary>
    public static int Log2Lin(int inLogQ7)
    {
        if (inLogQ7 < 0)
        {
            return 0;
        }
        int output = LSHIFT(1, inLogQ7 >> 7);
        int fracQ7 = inLogQ7 & 0x7F;
        if (inLogQ7 < 2048)
        {
            output = output + ((output * SMLAWB(fracQ7, SMULBB(fracQ7, 128 - fracQ7), -174)) >> 7);
        }
        else
        {
            output = output + (output >> 7) * SMLAWB(fracQ7, SMULBB(fracQ7, 128 - fracQ7), -174);
        }
        return output;
    }
}
