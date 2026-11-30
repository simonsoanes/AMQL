using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Amql.Inference.Memory;

/// <summary>
/// Squared L2 distance between two int8 keys, exact in integers. A key's width is a multiple of
/// 16. With AVX2 each 16 dimensions are sign-extended to int16, subtracted, and squared and summed
/// in pairs by one multiply-add (a difference is at most 254, a pair of squares at most 129,032,
/// so the int32 lanes do not overflow below 16,000 dimensions); elsewhere Vector128 does the same
/// with widening (NEON on arm64), and a scalar loop is the reference.
/// </summary>
public static class MemoryDistance
{
    public static int SquaredL2(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException("keys of different widths");
        }
        if (a.Length % 16 == 0)
        {
            if (Avx2.IsSupported)
            {
                return Avx2Distance(a, b);
            }
            if (Vector128.IsHardwareAccelerated)
            {
                return Vector128Distance(a, b);
            }
        }
        return Scalar(a, b);
    }

    public static int Scalar(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> b)
    {
        int sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            int d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Avx2Distance(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> b)
    {
        ref sbyte pa = ref MemoryMarshal.GetReference(a);
        ref sbyte pb = ref MemoryMarshal.GetReference(b);
        var acc = Vector256<int>.Zero;
        for (int i = 0; i < a.Length; i += 16)
        {
            var va = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref pa, (nuint)i));
            var vb = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref pb, (nuint)i));
            var d = Avx2.Subtract(va, vb);
            acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(d, d));
        }
        return Vector256.Sum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Vector128Distance(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> b)
    {
        ref sbyte pa = ref MemoryMarshal.GetReference(a);
        ref sbyte pb = ref MemoryMarshal.GetReference(b);
        var acc = Vector128<int>.Zero;
        for (int i = 0; i < a.Length; i += 16)
        {
            var va = Vector128.LoadUnsafe(ref pa, (nuint)i);
            var vb = Vector128.LoadUnsafe(ref pb, (nuint)i);
            var dl = Vector128.WidenLower(va) - Vector128.WidenLower(vb);
            var du = Vector128.WidenUpper(va) - Vector128.WidenUpper(vb);
            var (l0, l1) = Vector128.Widen(dl);
            var (u0, u1) = Vector128.Widen(du);
            acc += l0 * l0 + l1 * l1 + u0 * u0 + u1 * u1;
        }
        return Vector128.Sum(acc);
    }
}
