using Amql.Safetensors;

namespace Amql.Gguf;

/// <summary>
/// Dequantization routines for GGUF block-quantised types, producing
/// float arrays from the packed byte representations. Each mirrors the
/// corresponding quantize_row_*_ref in ggml-quants.c.
/// </summary>
public static class GgmlDequant
{
    private const int BlockElements = 32;

    /// <summary>Dequantize MXFP4 (ggml type 39): 17 bytes per 32 elements —
    /// one E8M0 scale followed by 16 nibble pairs, low nibble first. The grid
    /// is stored doubled, so the scale is the halved 2^(e−128) rather than
    /// the plain E8M0 value; pairing the plain E2M1 grid with the halved
    /// scale decodes every weight at half size.</summary>
    public static float[] DequantMxfp4(byte[] packed, int elements)
    {
        int blocks = elements / BlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 17;
            float scale = MathF.ScaleB(1f, packed[o] - 128);
            for (int j = 0; j < 16; j++)
            {
                byte pair = packed[o + 1 + j];
                result[b * 32 + j] = Fp4KValues[pair & 0xF] * scale;
                result[b * 32 + 16 + j] = Fp4KValues[pair >> 4] * scale;
            }
        }
        return result;
    }

    /// <summary>Dequantize Q4_0 (ggml type 2): 18 bytes per 32 elements —
    /// two-byte FP16 scale followed by 16 nibble bytes (low nibble first,
    /// then high nibble). Each nibble encodes (value * 16 + 8) so the
    /// decoded range is [-8, 7] in steps of 1.</summary>
    public static float[] DequantQ4_0(byte[] packed, int elements)
    {
        int blocks = elements / BlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 18;
            float d = (float)BitConverter.Int16BitsToHalf(BitConverter.ToInt16(packed, o));
            for (int j = 0; j < 16; j++)
            {
                byte pair = packed[o + 2 + j];
                result[b * 32 + j] = ((pair & 0xF) - 8) * d;
                result[b * 32 + 16 + j] = ((pair >> 4) - 8) * d;
            }
        }
        return result;
    }

    /// <summary>Dequantize Q8_0 (ggml type 8): 34 bytes per 32 elements —
    /// two-byte FP16 scale followed by 32 signed bytes.</summary>
    public static float[] DequantQ8_0(byte[] packed, int elements)
    {
        int blocks = elements / BlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 34;
            float d = (float)BitConverter.Int16BitsToHalf(BitConverter.ToInt16(packed, o));
            for (int i = 0; i < 32; i++)
            {
                result[b * 32 + i] = (sbyte)packed[o + 2 + i] * d;
            }
        }
        return result;
    }

    private const int SuperBlockElements = 256;

    private static float Fp16At(byte[] packed, int offset) =>
        (float)BitConverter.Int16BitsToHalf(BitConverter.ToInt16(packed, offset));

    /// <summary>The 6-bit (scale, min) pair of sub-block <paramref name="j"/>
    /// from the 12 packed scale bytes at <paramref name="s"/> shared by Q4_K
    /// and Q5_K (<c>get_scale_min_k4</c>): the first four pairs sit in the low
    /// 6 bits of bytes 0-7, the last four split their high 2 bits into the
    /// top bits of those same bytes.</summary>
    private static (int Scale, int Min) ScaleMinK4(byte[] packed, int s, int j) => j < 4
        ? (packed[s + j] & 63, packed[s + j + 4] & 63)
        : ((packed[s + j + 4] & 0xF) | ((packed[s + j - 4] >> 6) << 4),
           (packed[s + j + 4] >> 4) | ((packed[s + j] >> 6) << 4));

    /// <summary>Dequantize Q4_K (ggml type 12): 144 bytes per 256 elements —
    /// FP16 scale and min multipliers, 12 bytes of 6-bit sub-block scales and
    /// mins, then 8 sub-blocks of 32 unsigned nibbles (64 elements share 32
    /// bytes: low nibbles first, then high). value = d·sc·q − dmin·m.</summary>
    public static float[] DequantQ4_K(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 144;
            float d = Fp16At(packed, o), dmin = Fp16At(packed, o + 2);
            int y = b * SuperBlockElements;
            for (int pair = 0; pair < 4; pair++)
            {
                var (sc1, mn1) = ScaleMinK4(packed, o + 4, pair * 2);
                var (sc2, mn2) = ScaleMinK4(packed, o + 4, pair * 2 + 1);
                float d1 = d * sc1, m1 = dmin * mn1, d2 = d * sc2, m2 = dmin * mn2;
                int q = o + 16 + pair * 32;
                for (int l = 0; l < 32; l++)
                {
                    result[y + l] = d1 * (packed[q + l] & 0xF) - m1;
                    result[y + 32 + l] = d2 * (packed[q + l] >> 4) - m2;
                }
                y += 64;
            }
        }
        return result;
    }

    /// <summary>Dequantize Q5_K (ggml type 13): 176 bytes per 256 elements —
    /// the Q4_K layout with 32 bytes of fifth bits between the scales and the
    /// nibbles; bit 2k of qh[l] belongs to element l of sub-block 2k, bit
    /// 2k+1 to sub-block 2k+1.</summary>
    public static float[] DequantQ5_K(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 176;
            float d = Fp16At(packed, o), dmin = Fp16At(packed, o + 2);
            int qh = o + 16;
            int y = b * SuperBlockElements;
            for (int pair = 0; pair < 4; pair++)
            {
                var (sc1, mn1) = ScaleMinK4(packed, o + 4, pair * 2);
                var (sc2, mn2) = ScaleMinK4(packed, o + 4, pair * 2 + 1);
                float d1 = d * sc1, m1 = dmin * mn1, d2 = d * sc2, m2 = dmin * mn2;
                int ql = o + 48 + pair * 32;
                for (int l = 0; l < 32; l++)
                {
                    int high = packed[qh + l] >> (pair * 2);
                    result[y + l] = d1 * ((packed[ql + l] & 0xF) | ((high & 1) << 4)) - m1;
                    result[y + 32 + l] = d2 * ((packed[ql + l] >> 4) | ((high & 2) << 3)) - m2;
                }
                y += 64;
            }
        }
        return result;
    }

    /// <summary>Dequantize Q6_K (ggml type 14): 210 bytes per 256 elements —
    /// 128 bytes of low nibbles, 64 bytes of high 2-bit pairs, 16 signed
    /// sub-block scales (one per 16 elements), then an FP16 scale. Each half
    /// of 128 elements interleaves four runs of 32: run r takes its low
    /// nibble from ql[l + 32·(r&amp;1)] (low nibble for r &lt; 2, high after)
    /// and its top bits from bits 2r of qh[l]. value = d·sc·(q − 32).</summary>
    public static float[] DequantQ6_K(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 210;
            float d = Fp16At(packed, o + 208);
            for (int half = 0; half < 2; half++)
            {
                int ql = o + half * 64, qh = o + 128 + half * 32, sc = o + 192 + half * 8;
                int y = b * SuperBlockElements + half * 128;
                for (int l = 0; l < 32; l++)
                {
                    int s = l / 16;
                    int h = packed[qh + l];
                    int q1 = ((packed[ql + l] & 0xF) | ((h & 3) << 4)) - 32;
                    int q2 = ((packed[ql + l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
                    int q3 = ((packed[ql + l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
                    int q4 = ((packed[ql + l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
                    result[y + l] = d * (sbyte)packed[sc + s] * q1;
                    result[y + l + 32] = d * (sbyte)packed[sc + s + 2] * q2;
                    result[y + l + 64] = d * (sbyte)packed[sc + s + 4] * q3;
                    result[y + l + 96] = d * (sbyte)packed[sc + s + 6] * q4;
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize Q4_1 (ggml type 3): 20 bytes per 32 elements —
    /// FP16 scale, FP16 minimum, 16 nibble bytes. value = q·d + m.</summary>
    public static float[] DequantQ4_1(byte[] packed, int elements)
    {
        int blocks = elements / BlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 20;
            float d = Fp16At(packed, o), m = Fp16At(packed, o + 2);
            for (int j = 0; j < 16; j++)
            {
                byte pair = packed[o + 4 + j];
                result[b * 32 + j] = (pair & 0xF) * d + m;
                result[b * 32 + 16 + j] = (pair >> 4) * d + m;
            }
        }
        return result;
    }

    /// <summary>Dequantize Q5_0 (ggml type 6) and Q5_1 (type 7): 22 or 24
    /// bytes per 32 elements — FP16 scale, (Q5_1 only) FP16 minimum, 32
    /// fifth bits as one little-endian word (bit i for element i), then 16
    /// nibble bytes. Q5_0 is signed: value = (q − 16)·d; Q5_1 is offset:
    /// value = q·d + m.</summary>
    public static float[] DequantQ5(byte[] packed, int elements, bool withMin)
    {
        int blocks = elements / BlockElements;
        int blockBytes = withMin ? 24 : 22;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * blockBytes;
            float d = Fp16At(packed, o);
            float m = withMin ? Fp16At(packed, o + 2) : 0f;
            int q = o + (withMin ? 4 : 2);
            uint qh = BitConverter.ToUInt32(packed, q);
            for (int j = 0; j < 16; j++)
            {
                byte pair = packed[q + 4 + j];
                int x0 = (pair & 0xF) | (int)((qh >> j) & 1) << 4;
                int x1 = (pair >> 4) | (int)((qh >> (j + 16)) & 1) << 4;
                if (withMin)
                {
                    result[b * 32 + j] = x0 * d + m;
                    result[b * 32 + 16 + j] = x1 * d + m;
                }
                else
                {
                    result[b * 32 + j] = (x0 - 16) * d;
                    result[b * 32 + 16 + j] = (x1 - 16) * d;
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize Q2_K (ggml type 10): 84 bytes per 256 elements —
    /// 16 bytes each holding a 4-bit scale (low) and 4-bit min (high) for one
    /// run of 16 elements, 64 bytes of 2-bit codes, then FP16 scale and min
    /// multipliers. Each half of 128 reads its 32 code bytes four times, two
    /// bits further up each pass. value = d·sc·q − dmin·m.</summary>
    public static float[] DequantQ2_K(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 84;
            float d = Fp16At(packed, o + 80), dmin = Fp16At(packed, o + 82);
            int y = b * SuperBlockElements;
            for (int run = 0; run < 16; run++)
            {
                byte sc = packed[o + run];
                float dl = d * (sc & 0xF), ml = dmin * (sc >> 4);
                int q = o + 16 + (run / 8) * 32 + (run & 1) * 16;
                int shift = (run % 8 / 2) * 2;
                for (int l = 0; l < 16; l++)
                {
                    result[y++] = dl * ((packed[q + l] >> shift) & 3) - ml;
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize Q3_K (ggml type 11): 110 bytes per 256 elements —
    /// 32 bytes of high bits, 64 bytes of 2-bit low codes, 12 bytes packing
    /// sixteen 6-bit scales, then an FP16 scale. The code bytes are read as in
    /// Q2_K; the high-bit bytes are NOT advanced between the halves — run r
    /// takes bit r/2 of byte l (+16 for odd runs). A clear high bit means the
    /// code is offset by −4. value = d·(sc − 32)·q.</summary>
    public static float[] DequantQ3_K(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 110;
            int s = o + 96;
            float d = Fp16At(packed, o + 108);
            int y = b * SuperBlockElements;
            for (int run = 0; run < 16; run++)
            {
                // Scale `run`: low nibble from bytes 0-7 (low halves) then the
                // same bytes' high halves; top two bits from bytes 8-11.
                int low = run < 8 ? packed[s + run] & 0xF : packed[s + run - 8] >> 4;
                int high = (packed[s + 8 + run % 4] >> (2 * (run / 4))) & 3;
                float dl = d * ((low | (high << 4)) - 32);
                int odd = (run & 1) * 16;
                int q = o + 32 + (run / 8) * 32 + odd;
                int shift = (run % 8 / 2) * 2;
                int maskBit = 1 << (run / 2);
                for (int l = 0; l < 16; l++)
                {
                    int code = ((packed[q + l] >> shift) & 3) - ((packed[o + odd + l] & maskBit) != 0 ? 0 : 4);
                    result[y++] = dl * code;
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize TQ1_0 (ggml type 34): 54 bytes per 256 elements —
    /// 48 bytes of 5 trits each, 4 bytes of 4 trits each, then an FP16 scale.
    /// A byte stores its trits as a base-3 fraction scaled to 256, so trit n
    /// is the top digit of <c>(byte · 3ⁿ) mod 256</c>. The elements are
    /// stored trit-plane by trit-plane: trit 0 of 32 bytes, then trit 1 of
    /// the same 32, and so on; then the next 16 bytes; then the 4-trit tail.
    /// value = (trit − 1)·d.</summary>
    public static float[] DequantTq1_0(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 54;
            float d = Fp16At(packed, o + 52);
            int y = b * SuperBlockElements;
            y = Tq1Group(packed, o, 32, 5, d, result, y);
            y = Tq1Group(packed, o + 32, 16, 5, d, result, y);
            Tq1Group(packed, o + 48, 4, 4, d, result, y);
        }
        return result;
    }

    private static readonly byte[] Pow3 = { 1, 3, 9, 27, 81, 243 };

    private static int Tq1Group(byte[] packed, int offset, int bytes, int trits, float d, float[] result, int y)
    {
        for (int n = 0; n < trits; n++)
        {
            for (int m = 0; m < bytes; m++)
            {
                byte q = (byte)(packed[offset + m] * Pow3[n]);
                result[y++] = ((q * 3 >> 8) - 1) * d;
            }
        }
        return y;
    }

    /// <summary>Dequantize TQ2_0 (ggml type 35): 66 bytes per 256 elements —
    /// 64 bytes of four 2-bit codes, then an FP16 scale. Stored plane by
    /// plane within each 32 bytes, as in TQ1_0. value = (q − 1)·d.</summary>
    public static float[] DequantTq2_0(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 66;
            float d = Fp16At(packed, o + 64);
            int y = b * SuperBlockElements;
            for (int j = 0; j < 64; j += 32)
            {
                for (int l = 0; l < 4; l++)
                {
                    for (int m = 0; m < 32; m++)
                    {
                        result[y++] = (((packed[o + j + m] >> (l * 2)) & 3) - 1) * d;
                    }
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize Q1_0 (ggml type 41): 18 bytes per 128 elements —
    /// FP16 scale then one sign bit per element, low bit first. A set bit is
    /// +d, a clear bit −d.</summary>
    public static float[] DequantQ1_0(byte[] packed, int elements)
    {
        int blocks = elements / 128;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 18;
            float d = Fp16At(packed, o);
            for (int j = 0; j < 128; j++)
            {
                result[b * 128 + j] = ((packed[o + 2 + j / 8] >> (j % 8)) & 1) != 0 ? d : -d;
            }
        }
        return result;
    }

    /// <summary>Dequantize Q2_0 (ggml type 42): 18 bytes per 64 elements —
    /// FP16 scale then 2 bits per element, low bits first. value = (q − 1)·d,
    /// so the codes span −1 to +2.</summary>
    public static float[] DequantQ2_0(byte[] packed, int elements)
    {
        int blocks = elements / 64;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 18;
            float d = Fp16At(packed, o);
            for (int j = 0; j < 64; j++)
            {
                result[b * 64 + j] = (((packed[o + 2 + j / 4] >> (j % 4 * 2)) & 3) - 1) * d;
            }
        }
        return result;
    }

    /// <summary>ggml's <c>kvalues_fp4</c>: the E2M1 grid doubled, so it pairs
    /// with a halved scale.</summary>
    private static readonly sbyte[] Fp4KValues = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

    /// <summary>ggml's <c>ggml_ue4m3_to_fp32</c>: an unsigned E4M3 scale,
    /// halved to pair with <see cref="Fp4KValues"/>. 0 and 0x7F decode as 0.</summary>
    private static float Ue4m3Half(byte x)
    {
        if (x == 0 || x == 0x7F)
        {
            return 0f;
        }
        int exp = (x >> 3) & 0xF, man = x & 7;
        float raw = exp == 0 ? MathF.ScaleB(man, -9) : MathF.ScaleB(1f + man / 8f, exp - 7);
        return raw * 0.5f;
    }

    /// <summary>Dequantize NVFP4 (ggml type 40): 36 bytes per 64 elements —
    /// four UE4M3 scales, one per 16 elements, then 32 nibble bytes; within a
    /// group of 16, element j is the low nibble of byte j and element j+8 the
    /// high nibble.</summary>
    public static float[] DequantNvfp4(byte[] packed, int elements)
    {
        int blocks = elements / 64;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 36;
            for (int s = 0; s < 4; s++)
            {
                float d = Ue4m3Half(packed[o + s]);
                int y = b * 64 + s * 16;
                for (int j = 0; j < 8; j++)
                {
                    byte pair = packed[o + 4 + s * 8 + j];
                    result[y + j] = Fp4KValues[pair & 0xF] * d;
                    result[y + 8 + j] = Fp4KValues[pair >> 4] * d;
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize F8_E4M3 (ggml type 43): one OCP FP8 byte per
    /// element — sign, 4 exponent bits (bias 7), 3 mantissa bits; 0x7F and
    /// 0xFF are NaN.</summary>
    public static float[] DequantF8E4M3(byte[] packed, int elements)
    {
        var result = new float[elements];
        for (int i = 0; i < elements; i++)
        {
            byte x = packed[i];
            int ax = x & 0x7F;
            if (ax == 0x7F)
            {
                result[i] = float.NaN;
                continue;
            }
            int exp = ax >> 3, man = ax & 7;
            float value = exp == 0 ? MathF.ScaleB(man, -9) : MathF.ScaleB(1f + man / 8f, exp - 7);
            result[i] = (x & 0x80) != 0 ? -value : value;
        }
        return result;
    }

    // ── IQ codebook types ──────────────────────────────────────────────
    //
    // A weight is a codebook magnitude times a sign times a scale. Signs for
    // 8 weights are either stored as a plain byte or as 7 bits whose eighth
    // sign makes the number of negatives even (ksigns_iq2xs).

    /// <summary>ggml's <c>ksigns_iq2xs</c>: the 7 stored sign bits with the
    /// implied eighth — set when the seven hold an odd number of ones.</summary>
    private static readonly byte[] KSigns = BuildKSigns();

    private static byte[] BuildKSigns()
    {
        var table = new byte[128];
        for (int i = 0; i < 128; i++)
        {
            table[i] = (byte)(i | ((System.Numerics.BitOperations.PopCount((uint)i) & 1) << 7));
        }
        return table;
    }

    /// <summary>ggml's <c>kvalues_iq4nl</c>: the non-linear 4-bit grid.</summary>
    private static readonly sbyte[] Iq4NlValues =
        { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

    /// <summary>Writes the 8 weights of one IQ2 codebook entry.</summary>
    private static void PutGrid8(float[] result, int y, ulong grid, int signs, float scale)
    {
        for (int j = 0; j < 8; j++)
        {
            result[y + j] = scale * (byte)(grid >> (8 * j)) * ((signs & (1 << j)) != 0 ? -1f : 1f);
        }
    }

    /// <summary>Writes the 4 weights of one IQ3 codebook entry, with signs
    /// taken from bit <paramref name="signShift"/> upward.</summary>
    private static void PutGrid4(float[] result, int y, uint grid, int signs, int signShift, float scale)
    {
        for (int j = 0; j < 4; j++)
        {
            result[y + j] = scale * (byte)(grid >> (8 * j)) * ((signs & (1 << (j + signShift))) != 0 ? -1f : 1f);
        }
    }

    /// <summary>Dequantize IQ2_XXS (ggml type 16): 66 bytes per 256 elements
    /// — FP16 scale, then per 32 elements two 32-bit words: four 8-bit
    /// codebook indices, and four 7-bit sign fields under a 4-bit scale.</summary>
    public static float[] DequantIq2Xxs(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 66;
            float d = Fp16At(packed, o);
            for (int ib = 0; ib < 8; ib++)
            {
                int q = o + 2 + ib * 8;
                uint aux = BitConverter.ToUInt32(packed, q + 4);
                float db = d * (0.5f + (aux >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++)
                {
                    PutGrid8(result, b * 256 + ib * 32 + l * 8, GgmlIqTables.Iq2Xxs[packed[q + l]],
                        KSigns[(aux >> (7 * l)) & 127], db);
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize IQ2_XS (ggml type 17): 74 bytes per 256 elements —
    /// FP16 scale, 32 words of 9-bit codebook index under 7 sign bits, then 8
    /// bytes each holding two 4-bit scales for 16 elements apiece.</summary>
    public static float[] DequantIq2Xs(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 74;
            float d = Fp16At(packed, o);
            for (int ib = 0; ib < 8; ib++)
            {
                byte sc = packed[o + 66 + ib];
                float db0 = d * (0.5f + (sc & 0xF)) * 0.25f, db1 = d * (0.5f + (sc >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++)
                {
                    ushort q = BitConverter.ToUInt16(packed, o + 2 + (ib * 4 + l) * 2);
                    PutGrid8(result, b * 256 + ib * 32 + l * 8, GgmlIqTables.Iq2Xs[q & 511],
                        KSigns[q >> 9], l < 2 ? db0 : db1);
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize IQ2_S (ggml type 22): 82 bytes per 256 elements —
    /// FP16 scale, 32 low index bytes, 32 plain sign bytes, 8 bytes each
    /// holding the top two index bits of four groups, then 8 scale bytes as
    /// in IQ2_XS.</summary>
    public static float[] DequantIq2S(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 82;
            float d = Fp16At(packed, o);
            for (int ib = 0; ib < 8; ib++)
            {
                byte sc = packed[o + 74 + ib];
                float db0 = d * (0.5f + (sc & 0xF)) * 0.25f, db1 = d * (0.5f + (sc >> 4)) * 0.25f;
                int qh = packed[o + 66 + ib];
                for (int l = 0; l < 4; l++)
                {
                    int g = ib * 4 + l;
                    int index = packed[o + 2 + g] | ((qh << (8 - 2 * l)) & 0x300);
                    PutGrid8(result, b * 256 + g * 8, GgmlIqTables.Iq2S[index], packed[o + 34 + g], l < 2 ? db0 : db1);
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize IQ3_XXS (ggml type 18): 98 bytes per 256 elements
    /// — FP16 scale, 64 codebook index bytes (4 weights each), then per 32
    /// elements one word of four 7-bit sign fields under a 4-bit scale.</summary>
    public static float[] DequantIq3Xxs(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 98;
            float d = Fp16At(packed, o);
            for (int ib = 0; ib < 8; ib++)
            {
                uint aux = BitConverter.ToUInt32(packed, o + 66 + ib * 4);
                float db = d * (0.5f + (aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++)
                {
                    int signs = KSigns[(aux >> (7 * l)) & 127];
                    int q = o + 2 + ib * 8 + l * 2;
                    int y = b * 256 + ib * 32 + l * 8;
                    PutGrid4(result, y, GgmlIqTables.Iq3Xxs[packed[q]], signs, 0, db);
                    PutGrid4(result, y + 4, GgmlIqTables.Iq3Xxs[packed[q + 1]], signs, 4, db);
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize IQ3_S (ggml type 21): 110 bytes per 256 elements —
    /// FP16 scale, 64 low index bytes, 8 bytes of ninth index bits (one bit
    /// per group of 4, low bit first), 32 plain sign bytes, then 4 bytes each
    /// holding two 4-bit scales for 32 elements apiece. value uses the odd
    /// scale 2·s + 1.</summary>
    public static float[] DequantIq3S(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 110;
            float d = Fp16At(packed, o);
            for (int ib = 0; ib < 8; ib++)
            {
                int sc = (packed[o + 106 + ib / 2] >> (4 * (ib & 1))) & 0xF;
                float db = d * (1 + 2 * sc);
                int qh = packed[o + 66 + ib];
                for (int l = 0; l < 4; l++)
                {
                    int signs = packed[o + 74 + ib * 4 + l];
                    int q = o + 2 + ib * 8 + l * 2;
                    int y = b * 256 + ib * 32 + l * 8;
                    PutGrid4(result, y, GgmlIqTables.Iq3S[packed[q] | ((qh << (8 - 2 * l)) & 256)], signs, 0, db);
                    PutGrid4(result, y + 4, GgmlIqTables.Iq3S[packed[q + 1] | ((qh << (7 - 2 * l)) & 256)], signs, 4, db);
                }
            }
        }
        return result;
    }

    private const float Iq1Delta = 0.125f;

    /// <summary>Writes the 8 weights of one IQ1 codebook entry: signed grid
    /// values shifted by ±1/8.</summary>
    private static void PutGrid1(float[] result, int y, ulong grid, float delta, float scale)
    {
        for (int j = 0; j < 8; j++)
        {
            result[y + j] = scale * ((sbyte)(grid >> (8 * j)) + delta);
        }
    }

    /// <summary>Dequantize IQ1_S (ggml type 19): 50 bytes per 256 elements —
    /// FP16 scale, 32 low index bytes, then per 32 elements one 16-bit word:
    /// four 3-bit index tops, a 3-bit scale and the shift's sign.</summary>
    public static float[] DequantIq1S(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 50;
            float d = Fp16At(packed, o);
            for (int ib = 0; ib < 8; ib++)
            {
                int qh = BitConverter.ToUInt16(packed, o + 34 + ib * 2);
                float dl = d * (2 * ((qh >> 12) & 7) + 1);
                float delta = (qh & 0x8000) != 0 ? -Iq1Delta : Iq1Delta;
                for (int l = 0; l < 4; l++)
                {
                    int index = packed[o + 2 + ib * 4 + l] | (((qh >> (3 * l)) & 7) << 8);
                    PutGrid1(result, b * 256 + ib * 32 + l * 8, GgmlIqTables.Iq1S[index], delta, dl);
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize IQ1_M (ggml type 29): 56 bytes per 256 elements —
    /// 32 low index bytes, 16 bytes each holding two (3-bit index top, shift
    /// sign) nibbles, then four 16-bit words whose low 12 bits are four 3-bit
    /// scales (one per 16 elements) and whose top nibbles together spell the
    /// block's FP16 scale.</summary>
    public static float[] DequantIq1M(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        var sc = new int[4];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 56;
            for (int i = 0; i < 4; i++)
            {
                sc[i] = BitConverter.ToUInt16(packed, o + 48 + i * 2);
            }
            int bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            float d = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
            for (int ib = 0; ib < 8; ib++)
            {
                float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1);
                float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
                for (int l = 0; l < 4; l++)
                {
                    int nibble = (packed[o + 32 + ib * 2 + l / 2] >> (4 * (l & 1))) & 0xF;
                    int index = packed[o + ib * 4 + l] | ((nibble & 7) << 8);
                    float delta = (nibble & 8) != 0 ? -Iq1Delta : Iq1Delta;
                    PutGrid1(result, b * 256 + ib * 32 + l * 8, GgmlIqTables.Iq1S[index], delta, l < 2 ? dl1 : dl2);
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize IQ4_NL (ggml type 20): 18 bytes per 32 elements —
    /// the Q4_0 layout with the nibbles indexing a non-linear grid.</summary>
    public static float[] DequantIq4Nl(byte[] packed, int elements)
    {
        int blocks = elements / BlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 18;
            float d = Fp16At(packed, o);
            for (int j = 0; j < 16; j++)
            {
                byte pair = packed[o + 2 + j];
                result[b * 32 + j] = d * Iq4NlValues[pair & 0xF];
                result[b * 32 + 16 + j] = d * Iq4NlValues[pair >> 4];
            }
        }
        return result;
    }

    /// <summary>Dequantize IQ4_XS (ggml type 23): 136 bytes per 256 elements
    /// — FP16 scale, a 16-bit word of eight 2-bit scale tops, 4 bytes of
    /// eight 4-bit scale bottoms, then 128 nibble bytes on the IQ4_NL grid.
    /// value = d·(scale − 32)·grid.</summary>
    public static float[] DequantIq4Xs(byte[] packed, int elements)
    {
        int blocks = elements / SuperBlockElements;
        var result = new float[elements];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 136;
            float d = Fp16At(packed, o);
            int high = BitConverter.ToUInt16(packed, o + 2);
            for (int ib = 0; ib < 8; ib++)
            {
                int ls = ((packed[o + 4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((high >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                int y = b * 256 + ib * 32;
                for (int j = 0; j < 16; j++)
                {
                    byte pair = packed[o + 8 + ib * 16 + j];
                    result[y + j] = dl * Iq4NlValues[pair & 0xF];
                    result[y + 16 + j] = dl * Iq4NlValues[pair >> 4];
                }
            }
        }
        return result;
    }

    /// <summary>Dequantize the Bonsai fork's ternary blocks (types 142/143):
    /// per 128 elements an FP16 scale then the packed trits — the inverse of
    /// <see cref="GgmlQuant.QuantizeTernaryGguf"/>, including its row-wise
    /// rotation, which is why the row width is needed.</summary>
    public static float[] DequantTernaryGguf(byte[] packed, int elements, int cols, bool ptq1)
    {
        if (cols <= 0 || elements % cols != 0)
        {
            throw new GgufException(
                $"ternary decode needs a row width that divides {elements} values, got {cols}");
        }
        int packedPerBlock = ptq1 ? Ternary.Ptq1BytesPerBlock : Ternary.Pq2BytesPerBlock;
        int blockBytes = 2 + packedPerBlock;
        int blocks = Ternary.BlockScaleCount(elements);
        var scales = new byte[blocks * 2];
        var trits = new byte[blocks * packedPerBlock];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * blockBytes;
            scales[b * 2] = packed[o];
            scales[b * 2 + 1] = packed[o + 1];
            Array.Copy(packed, o + 2, trits, b * packedPerBlock, packedPerBlock);
        }
        int rows = elements / cols;
        return ptq1
            ? Ternary.DecodePtq1(trits, scales, elements, rows, cols)
            : Ternary.DecodePq2(trits, scales, elements, rows, cols);
    }

    /// <summary>Dequantize a tensor from its GGUF packed bytes to float32.
    /// <paramref name="cols"/> is the row width of the logical matrix (the
    /// first GGUF dimension); only the Bonsai ternary types need it.</summary>
    public static float[] Dequant(GgufType type, byte[] packed, int elements, int cols = 0)
    {
        if (GgufTypeSizing.IsBlockQuantized(type))
        {
            // ggml stores whole blocks only; a short buffer or a ragged count
            // would otherwise read past the end or silently drop the tail.
            int per = GgufTypeSizing.BlockElements(type);
            if (elements % per != 0)
            {
                throw new GgufException($"{type} packs {per} values per block, but the tensor has {elements}");
            }
            long need = GgufTypeSizing.DataBytes(type, (long)elements);
            if (packed.Length < need)
            {
                throw new GgufException($"{type} tensor of {elements} values needs {need} bytes, got {packed.Length}");
            }
        }
        return type switch
        {
            GgufType.F32 => FloatFromBytes(packed, elements, 4, BitConverter.ToSingle),
            GgufType.F16 => HalfToFloat(packed, elements),
            GgufType.BF16 => Bf16ToFloat(packed, elements),
            GgufType.F64 => FloatFromBytes(packed, elements, 8, (p, i) => (float)BitConverter.ToDouble(p, i)),
            GgufType.I8 => FloatFromBytes(packed, elements, 1, (p, i) => (sbyte)p[i]),
            GgufType.I16 => FloatFromBytes(packed, elements, 2, (p, i) => BitConverter.ToInt16(p, i)),
            GgufType.I32 => FloatFromBytes(packed, elements, 4, (p, i) => BitConverter.ToInt32(p, i)),
            GgufType.I64 => FloatFromBytes(packed, elements, 8, (p, i) => BitConverter.ToInt64(p, i)),
            GgufType.F8_E4M3 => DequantF8E4M3(packed, elements),
            GgufType.Q8_0 => DequantQ8_0(packed, elements),
            GgufType.Q4_0 => DequantQ4_0(packed, elements),
            GgufType.Q4_1 => DequantQ4_1(packed, elements),
            GgufType.Q5_0 => DequantQ5(packed, elements, withMin: false),
            GgufType.Q5_1 => DequantQ5(packed, elements, withMin: true),
            GgufType.Mxfp4 => DequantMxfp4(packed, elements),
            GgufType.Nvfp4 => DequantNvfp4(packed, elements),
            GgufType.Q2_K => DequantQ2_K(packed, elements),
            GgufType.Q3_K => DequantQ3_K(packed, elements),
            GgufType.Q4_K => DequantQ4_K(packed, elements),
            GgufType.Q5_K => DequantQ5_K(packed, elements),
            GgufType.Q6_K => DequantQ6_K(packed, elements),
            GgufType.TQ1_0 => DequantTq1_0(packed, elements),
            GgufType.TQ2_0 => DequantTq2_0(packed, elements),
            GgufType.Q1_0 => DequantQ1_0(packed, elements),
            GgufType.Q2_0 => DequantQ2_0(packed, elements),
            GgufType.IQ1_S => DequantIq1S(packed, elements),
            GgufType.IQ1_M => DequantIq1M(packed, elements),
            GgufType.IQ2_XXS => DequantIq2Xxs(packed, elements),
            GgufType.IQ2_XS => DequantIq2Xs(packed, elements),
            GgufType.IQ2_S => DequantIq2S(packed, elements),
            GgufType.IQ3_XXS => DequantIq3Xxs(packed, elements),
            GgufType.IQ3_S => DequantIq3S(packed, elements),
            GgufType.IQ4_NL => DequantIq4Nl(packed, elements),
            GgufType.IQ4_XS => DequantIq4Xs(packed, elements),
            GgufType.Ptq1_0 => DequantTernaryGguf(packed, elements, cols, ptq1: true),
            GgufType.Pq2_0 => DequantTernaryGguf(packed, elements, cols, ptq1: false),
            _ => throw new GgufException($"dequantization of {type} is not implemented in this build"),
        };
    }

    private static float[] FloatFromBytes(byte[] packed, int elements, int stride, Func<byte[], int, float> convert)
    {
        var result = new float[elements];
        for (int i = 0; i < elements; i++)
            result[i] = convert(packed, i * stride);
        return result;
    }

    private static float[] HalfToFloat(byte[] packed, int elements)
    {
        var result = new float[elements];
        for (int i = 0; i < elements; i++)
            result[i] = (float)BitConverter.Int16BitsToHalf(BitConverter.ToInt16(packed, i * 2));
        return result;
    }

    private static float[] Bf16ToFloat(byte[] packed, int elements)
    {
        var result = new float[elements];
        for (int i = 0; i < elements; i++)
        {
            int bits = packed[i * 2] | (packed[i * 2 + 1] << 8);
            result[i] = BitConverter.Int32BitsToSingle(bits << 16);
        }
        return result;
    }
}