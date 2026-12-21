using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>What the rounding leaves behind of an update, kept for the next step (native NVFP4 training's error
/// feedback): nothing, one E4M3 byte an element, or one BF16 an element. Held in units of the element's block step
/// (scale × global), so its range does not depend on the weight's size.</summary>
public enum Nvfp4Residual
{
    None = 0,
    E4M3 = 1,
    Bf16 = 2,
}

/// <summary>How native NVFP4 training puts an updated value back on its block's FP4 grid: to a neighbouring code
/// with probability proportional to its distance (unbiased), or to the nearest code (ties to the smaller magnitude).</summary>
public enum Nvfp4Rounding
{
    Stochastic = 0,
    Nearest = 1,
}

/// <summary>How the optimiser's moments are held: f32 (the default), BF16, or 8 bits blockwise with dynamic
/// quantisation (Dettmers et al. 2022).</summary>
public enum StateFormat
{
    F32 = 0,
    Bf16 = 1,
    Blockwise8 = 2,
}

/// <summary>
/// The arithmetic of native NVFP4 training, on the host: the reference the CPU backend runs and the CUDA kernels
/// (amql_train.cu, "Native NVFP4 training") compute bit for bit. Every float operation here is a single IEEE
/// operation rounded to nearest (no fused multiply-add), as the device kernels write them with <c>__fmul_rn</c> and
/// friends.
///
/// <para><b>Codes.</b> An element is a 4-bit E2M1 code (two to a byte, the even element in the low nibble), its block
/// of 16 a byte of E4M3 scale, and the tensor (or, for a stack of experts, each expert) a f32 global. It decodes as
/// <c>(grid[code] × scale) × global</c>, the runtime's order (ScaledMatrix.DequantRowOf).</para>
///
/// <para><b>Stochastic rounding.</b> A value x lies between two neighbouring decoded codes lo ≤ |x| &lt; hi of its
/// block; it takes hi with probability (|x| − lo)/(hi − lo), so its expectation is |x| (up to the rounding of that
/// fraction). The uniform draw is a counter-based hash of (seed, step, weight, element): <see cref="Key"/> once a
/// weight and step, <see cref="Uniform"/> an element. So a run is reproducible, a resume draws what an unbroken run
/// draws, and the CPU and the device draw the same numbers. A value at or past the largest code takes it
/// (saturates); a value exactly on a code keeps it. A code of magnitude 0 keeps the sign bit it had, so a value that
/// stays at zero does not flip between +0 and −0.</para>
///
/// <para><b>Residual.</b> With error feedback, r = x − decoded(new code) is kept in units of the block's step (BF16, or
/// E4M3 of 128·r so its subnormals reach 1.5e-5 of a step), and added back when the weight is next decoded for the
/// optimiser. A saturated element keeps no residual (it would only grow). The forward pass never reads it: the model
/// that trains is the model of the codes.</para>
/// </summary>
public static class Nvfp4Codec
{
    public const int Block = 16;

    /// <summary>The E4M3 residual holds 128 × r (r in steps): |r| is at most the widest gap of the grid (2 steps).</summary>
    public const float ResidualE4M3Scale = 128f;

    private static readonly float[] Grid = { 0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f };

    /// <summary>E4M3 (bias 7, no infinities, NaN at 0x7F/0xFF) built from its bits; equal to
    /// <c>BitPattern.DecodeF8E4M3</c> for every byte.</summary>
    public static float DecodeE4M3(byte b)
    {
        int e = (b >> 3) & 0xF, m = b & 7;
        float v;
        if (e == 0)
        {
            v = m * (1f / 512f);
        }
        else if (e == 0xF && m == 7)
        {
            v = float.NaN;
        }
        else
        {
            v = BitConverter.Int32BitsToSingle(((e - 7 + 127) << 23) | (m << 20));
        }
        return (b & 0x80) != 0 ? -v : v;
    }

    /// <summary>f32 to E4M3, round to nearest even, saturating at ±448 (the residual's codec; NaN becomes 0).</summary>
    public static byte EncodeE4M3(float x)
    {
        uint bits = (uint)BitConverter.SingleToInt32Bits(x);
        byte sign = (byte)((bits >> 24) & 0x80);
        float a = MathF.Abs(x);
        if (!(a > 0f))
        {
            return float.IsNaN(x) ? (byte)0 : sign;
        }
        if (a >= 448f)
        {
            return (byte)(sign | 0x7E);
        }
        if (a < 1f / 64f)
        {
            // Subnormal: m × 2⁻⁹, m in 0..7 (8 rounds up into the smallest normal, whose bits are 0x08).
            float q = a * 512f;            // exact (a power of two)
            int m = (int)q;
            float frac = q - m;           // exact
            if (frac > 0.5f || (frac == 0.5f && (m & 1) == 1))
            {
                m++;
            }
            return (byte)(sign | m);
        }
        uint ab = (uint)BitConverter.SingleToInt32Bits(a);
        int exp = (int)(ab >> 23) - 127;            // -6 .. 8
        uint mant = ab & 0x7FFFFF;
        uint keep = mant >> 20, rest = mant & 0xFFFFF;
        if (rest > 0x80000 || (rest == 0x80000 && (keep & 1) == 1))
        {
            keep++;
        }
        int field = exp + 7;
        if (keep == 8)
        {
            keep = 0;
            field++;
        }
        if (field > 15 || (field == 15 && keep == 7))
        {
            return (byte)(sign | 0x7E);
        }
        return (byte)(sign | (field << 3) | (int)keep);
    }

    public static float DecodeBf16(ushort h) => BitConverter.Int32BitsToSingle(h << 16);

    /// <summary>Round to nearest even; NaN stays NaN.</summary>
    public static ushort EncodeBf16(float x)
    {
        uint bits = (uint)BitConverter.SingleToInt32Bits(x);
        if (float.IsNaN(x))
        {
            return (ushort)((bits >> 16) | 0x40);
        }
        return (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }

    // ── the counter-based draw ──

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ulong Mix(ulong z)
    {
        z ^= z >> 30;
        z *= 0xBF58476D1CE4E5B9UL;
        z ^= z >> 27;
        z *= 0x94D049BB133111EBUL;
        z ^= z >> 31;
        return z;
    }

    /// <summary>The key of one weight's rounding at one step.</summary>
    public static ulong Key(int seed, int step, ulong weight) =>
        Mix(Mix(Mix((ulong)(uint)seed ^ 0x6A09E667F3BCC909UL) ^ (ulong)(uint)step) ^ weight);

    /// <summary>A uniform draw in [0, 1) for element <paramref name="element"/> of the weight: 24 bits, exact in f32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Uniform(ulong key, long element) =>
        (Mix(key + (ulong)(element + 1) * 0x9E3779B97F4A7C15UL) >> 40) * (1f / 16777216f);

    /// <summary>A stable 64-bit id of a weight's key (FNV-1a), so a resumed run draws the same numbers.</summary>
    public static ulong WeightId(string key)
    {
        ulong h = 0xCBF29CE484222325UL;
        foreach (char c in key)
        {
            h ^= c;
            h *= 0x100000001B3UL;
        }
        return h;
    }

    // ── one element ──

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Nibble(ReadOnlySpan<byte> codes, long j) =>
        (j & 1) == 0 ? codes[(int)(j >> 1)] & 0xF : codes[(int)(j >> 1)] >> 4;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DecodeCode(int code, float scale, float global)
    {
        float v = Grid[code & 7] * scale * global;   // two rounded products, the runtime's order
        return (code & 8) != 0 ? -v : v;
    }

    /// <summary>The residual of element j decoded to steps.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ResidualUnits(ReadOnlySpan<byte> residual, Nvfp4Residual kind, long j) => kind switch
    {
        Nvfp4Residual.E4M3 => DecodeE4M3(residual[(int)j]) * (1f / ResidualE4M3Scale),
        Nvfp4Residual.Bf16 => DecodeBf16((ushort)(residual[(int)(2 * j)] | (residual[(int)(2 * j + 1)] << 8))),
        _ => 0f,
    };

    /// <summary>Element j decoded, plus its residual (steps × step) when there is one.</summary>
    public static float Decode(ReadOnlySpan<byte> codes, ReadOnlySpan<byte> scales, float global, ReadOnlySpan<byte> residual,
        Nvfp4Residual kind, long j)
    {
        float scale = DecodeE4M3(scales[(int)(j / Block)]);
        float v = DecodeCode(Nibble(codes, j), scale, global);
        if (kind != Nvfp4Residual.None)
        {
            float step = scale * global;
            v += ResidualUnits(residual, kind, j) * step;
        }
        return v;
    }

    /// <summary>
    /// Element j's new code for the value <paramref name="x"/> under its block's scale, and the residual (in steps) it
    /// leaves. <paramref name="saturated"/>: |x| was past the largest code.
    /// </summary>
    public static int EncodeElement(float x, int old, float scale, float global, Nvfp4Rounding rounding, float u, out float residualSteps,
        out bool saturated)
    {
        saturated = false;
        float step = scale * global;
        if (!(step > 0f))
        {
            // A block whose scale is zero decodes to zero whatever its codes: it stays as it is.
            residualSteps = 0f;
            return old;
        }
        float a = MathF.Abs(x);
        bool negative = BitConverter.SingleToInt32Bits(x) < 0;
        int k;
        float top = Grid[7] * scale * global;
        if (!(a < top))
        {
            k = 7;
            saturated = a > top;
        }
        else
        {
            k = 0;
            while (k < 6 && Grid[k + 1] * scale * global <= a)
            {
                k++;
            }
            float lo = Grid[k] * scale * global, hi = Grid[k + 1] * scale * global;
            bool up = rounding == Nvfp4Rounding.Nearest ? a - lo > hi - a : u < (a - lo) / (hi - lo);
            if (up)
            {
                k++;
            }
        }
        int code = k == 0 ? old & 8 : k | (negative ? 8 : 0);
        if (saturated || float.IsNaN(x))
        {
            residualSteps = 0f;
        }
        else
        {
            float q = DecodeCode(code, scale, global);
            residualSteps = (x - q) / step;
        }
        return code;
    }

    // ── the dynamic 8-bit map (Dettmers et al. 2022) ──

    /// <summary>
    /// The dynamic (tree) quantisation map of Dettmers, Lewis, Shleifer and Zettlemoyer, "8-bit Optimizers via
    /// Block-wise Quantization" (ICLR 2022, arXiv:2110.02861), as bitsandbytes' <c>create_dynamic_map</c> builds it
    /// with seven exponent bits: for each decade 10^(i−6), i = 0..6, the midpoints of an even split of [0.1, 1] into
    /// 2^i (signed) or 2^(i+1) (unsigned) parts, scaled by the decade; with 0 and 1, sorted. 256 values in [−1, 1]
    /// (signed, for the first moment) or [0, 1] (unsigned, the second).
    /// </summary>
    public static float[] DynamicMap(bool signed)
    {
        var data = new List<double>();
        for (int i = 0; i < 7; i++)
        {
            int items = signed ? (1 << i) + 1 : (1 << (i + 1)) + 1;
            double decade = Math.Pow(10, -(7 - 1) + i);
            for (int j = 0; j + 1 < items; j++)
            {
                // torch.linspace(0.1, 1, items) in f32, then the midpoints.
                float b0 = (float)(0.1 + (1 - 0.1) * j / (items - 1));
                float b1 = (float)(0.1 + (1 - 0.1) * (j + 1) / (items - 1));
                double mean = ((double)b0 + b1) / 2.0;
                data.Add(decade * mean);
                if (signed)
                {
                    data.Add(-decade * mean);
                }
            }
        }
        data.Add(0);
        data.Add(1.0);
        while (data.Count < 256)
        {
            data.Add(0);
        }
        return data.Select(d => (float)d).OrderBy(f => f).ToArray();
    }

    /// <summary>
    /// Both maps, signed then unsigned: the table the state kernels read. The unsigned map (the second moment) has no
    /// 0: its first entry is its smallest positive one, so a v far below its block's largest reads back as that floor
    /// (3.25e-7 of the block's largest) rather than 0. Otherwise an element whose m survives quantisation while its v
    /// does not (a small gradient beside a large one, or none at all, as in an embedding row of a token not in the
    /// batch) would step by m̂/ε. A block whose largest is 0 still reads 0. The floor only ever enlarges v: those
    /// elements step less than f32 moments would make them.
    /// </summary>
    public static float[] Maps()
    {
        var unsigned = DynamicMap(false);
        unsigned[0] = unsigned[1];
        return [.. DynamicMap(true), .. unsigned];
    }

    /// <summary>The index of the map entry nearest <paramref name="x"/> (ties to the lower index): a binary search
    /// for the first entry ≥ x, then the nearer of it and the one before.</summary>
    public static int Nearest(ReadOnlySpan<float> map, float x)
    {
        int lo = 0, hi = 255;
        if (!(x > map[0]))
        {
            return 0;
        }
        if (x >= map[255])
        {
            return 255;
        }
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (map[mid] < x)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        // map[lo] ≥ x > map[lo − 1]
        return x - map[lo - 1] <= map[lo] - x ? lo - 1 : lo;
    }

    /// <summary>The 8-bit blockwise state's quantisation block (bitsandbytes' blockwise default).</summary>
    public const int StateBlock = 256;

    /// <summary>Floats a packed state of <paramref name="n"/> elements occupies: BF16 two to a float; 8-bit the codes
    /// four to a float, then one f32 absmax a block of <see cref="StateBlock"/>.</summary>
    public static long PackedFloats(StateFormat format, long n) => format switch
    {
        StateFormat.Bf16 => (n + 1) / 2,
        StateFormat.Blockwise8 => (n + 3) / 4 + (n + StateBlock - 1) / StateBlock,
        _ => n,
    };

    /// <summary>Where the absmaxes of an 8-bit state begin, in floats.</summary>
    public static long AbsmaxOffset(long n) => (n + 3) / 4;

    /// <summary>Bytes of a float tensor (packed storage).</summary>
    public static Span<byte> Bytes(float[] host) => MemoryMarshal.AsBytes(host.AsSpan());
}
