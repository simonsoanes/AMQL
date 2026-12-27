using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// Rounds rows in place to a block-scaled grid (<see cref="BlockQuantSpec"/>):
/// each block of consecutive elements takes one scale from its largest
/// magnitude, and every element becomes the nearest value the element type
/// holds at that scale. The rows stay f32. Stateless; the device twin is
/// <c>amqe_round_blocks</c> (native/amql_cuda/amql_window_memory.cu).
/// Elements round to nearest, ties to even, as the hardware conversions do.
/// (The repository's own E2M1 encoder, <see cref="BitPattern.EncodeFp4"/>,
/// takes ties to the smaller magnitude: weights are packed with it, activations
/// are not rounded with it.)
/// </summary>
public static class ActivationQuant
{
    /// <summary>The device kernel's code for a grid: 0 E4M3 elements with a
    /// power-of-two scale, 1 E2M1 with a power-of-two scale, 2 E2M1 with an
    /// E4M3 scale.</summary>
    public static int Kind(BlockQuantSpec spec) => (spec.Element, spec.Scale) switch
    {
        ("e4m3", "pow2") => 0,
        ("e2m1", "pow2") => 1,
        ("e2m1", "e4m3") => 2,
        _ => throw new UnsupportedOperatorException(
            $"block quantisation '{spec.Element}' elements with a '{spec.Scale}' scale has no implementation"),
    };

    /// <summary>The E4M3 value nearest to x (at most 448 in magnitude), a tie to the even code. (Not
    /// <see cref="BitPattern.EncodeF8E4M3"/>, which gives the largest subnormal for what rounds up to the smallest normal.)</summary>
    public static float E4M3(float x)
    {
        int exponent = Math.Max(((BitConverter.SingleToInt32Bits(x) >> 23) & 0xFF) - 127, -6);
        return MathF.CopySign(MathF.ScaleB(MathF.Round(MathF.ScaleB(MathF.Abs(x), 3 - exponent), MidpointRounding.ToEven), exponent - 3), x);
    }

    /// <summary>2^ceil(log2 v) for a positive f32, from its bits.</summary>
    public static float Pow2Ceil(float v)
    {
        int bits = BitConverter.SingleToInt32Bits(v);
        int exponent = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
        return MathF.ScaleB(1f, exponent);
    }

    /// <summary>Rounds <paramref name="data"/>, rows of <paramref name="width"/>
    /// (a multiple of the block), in place.</summary>
    public static void Round(Span<float> data, int width, BlockQuantSpec spec)
    {
        int kind = Kind(spec);
        int block = spec.Block;
        if (block <= 0 || width % block != 0 || data.Length % width != 0)
        {
            throw new ArgumentException($"rows of {width} do not split into blocks of {block}");
        }
        for (int start = 0; start < data.Length; start += block)
        {
            RoundBlock(data.Slice(start, block), kind);
        }
    }

    /// <summary>The nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6, a tie to the value with an even code.</summary>
    public static float E2M1(float x)
    {
        float a = MathF.Abs(x);
        float v = a <= 0.25f ? 0f : a < 0.75f ? 0.5f : a <= 1.25f ? 1f : a < 1.75f ? 1.5f
            : a <= 2.5f ? 2f : a < 3.5f ? 3f : a <= 5f ? 4f : 6f;
        return MathF.CopySign(v, x);
    }

    private static void RoundBlock(Span<float> x, int kind)
    {
        float amax = 0f;
        for (int i = 0; i < x.Length; i++)
        {
            amax = MathF.Max(amax, MathF.Abs(x[i]));
        }
        if (kind == 0)
        {
            float scale = Pow2Ceil(MathF.Max(amax, 1e-4f) * (1f / 448f));
            for (int i = 0; i < x.Length; i++)
            {
                x[i] = E4M3(Math.Clamp(x[i] / scale, -448f, 448f)) * scale;
            }
            return;
        }
        float s = kind == 1
            ? Pow2Ceil(MathF.Max(amax, 6f * MathF.ScaleB(1f, -126)) * (1f / 6f))
            : E4M3(MathF.Min(MathF.Max(amax, 6f * MathF.ScaleB(1f, -9)) / 6f, 448f));
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = E2M1(Math.Clamp(x[i] / s, -6f, 6f)) * s;
        }
    }
}
