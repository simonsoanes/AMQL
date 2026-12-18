using Amql.Safetensors;

namespace Amql.Train;

/// <summary>The form an inference engine stores attention keys and values in: training rounds
/// them the same way, so a model trained here reads the cache it will be served from.</summary>
public enum KvRounding
{
    /// <summary>As computed (f32 caches): no rounding.</summary>
    F32,

    /// <summary>FP16, rounded to nearest even.</summary>
    Fp16,

    /// <summary>NVFP4 rows as the GPU engine writes them (amql_engine.cu kv4_write_head): per
    /// head an f32 scale, its |max| / (448·6); per 16 values an E4M3 scale, their |max| / 6 /
    /// the head scale, rounded to nearest even and saturated; each value the E2M1 code nearest
    /// to it over the two scales' product (e2m1_code's thresholds), decoded as code × that product.
    /// A block whose product is not positive is zeros; the engine reads a head holding an infinity
    /// as NaN (its zero codes times 0·∞), which training does not copy.</summary>
    Nvfp4,
}

/// <summary>The managed rounding of <see cref="KvRounding"/>, one head of one row at a time.</summary>
public static class KvRound
{
    /// <summary>The rounding for an engine's KV format name (<c>f32</c>, <c>fp16</c> or <c>nvfp4</c>).</summary>
    public static KvRounding Parse(string format) => format.Trim().ToLowerInvariant() switch
    {
        "f32" or "none" => KvRounding.F32,
        "fp16" or "f16" => KvRounding.Fp16,
        "nvfp4" => KvRounding.Nvfp4,
        var other => throw new ArgumentException($"unknown KV format '{other}': f32, fp16 or nvfp4"),
    };

    /// <summary>Rounds <paramref name="x"/> (one head's <c>d</c> values; d a multiple of 16 for NVFP4) into <paramref name="y"/>.</summary>
    public static void Head(KvRounding format, ReadOnlySpan<float> x, Span<float> y)
    {
        int d = x.Length;
        switch (format)
        {
            case KvRounding.F32:
                x.CopyTo(y);
                return;
            case KvRounding.Fp16:
                for (int c = 0; c < d; c++)
                {
                    y[c] = (float)(Half)x[c];
                }
                return;
        }
        if (d % 16 != 0)
        {
            throw new ArgumentException($"NVFP4 KV rows need heads a multiple of 16 wide, not {d}");
        }
        float ha = 0f;
        for (int c = 0; c < d; c++)
        {
            ha = FMax(ha, MathF.Abs(x[c]));
        }
        float s0 = ha / (448f * 6f);
        for (int b = 0; b < d; b += 16)
        {
            float am = 0f;
            for (int j = 0; j < 16; j++)
            {
                am = FMax(am, MathF.Abs(x[b + j]));
            }
            byte sb = s0 > 0f ? E4m3(am / 6f / s0) : (byte)0;
            float s = BitPattern.DecodeF8E4M3(sb) * s0;
            float inv = s > 0f ? 1f / s : 0f;
            for (int j = 0; j < 16; j++)
            {
                y[b + j] = s > 0f ? E2m1(x[b + j] * inv) * s : 0f;
            }
        }
    }

    /// <summary>The device's <c>fmaxf</c>: a NaN loses to the other value (MathF.Max keeps it).</summary>
    private static float FMax(float a, float b) => float.IsNaN(a) ? b : float.IsNaN(b) ? a : MathF.Max(a, b);

    /// <summary>E4M3 of a value ≥ 0, rounded to nearest (ties to the even code) and saturated at
    /// 448: as the device's <c>__nv_cvt_float_to_fp8(…, __NV_SATFINITE, __NV_E4M3)</c>, NaN to 0x7F.</summary>
    public static byte E4m3(float value)
    {
        if (float.IsNaN(value))
        {
            return 0x7F;
        }
        if (!(value > 0f))
        {
            return 0;
        }
        if (value >= 448f)
        {
            return 0x7E;
        }
        // The grid is exact in double: the nearest of the two codes around value, ties to the even one.
        int lo = 0;
        for (int code = 1; code <= 0x7E; code++)
        {
            if (BitPattern.DecodeF8E4M3((byte)code) <= value)
            {
                lo = code;
            }
        }
        if (lo == 0x7E)
        {
            return 0x7E;
        }
        double below = BitPattern.DecodeF8E4M3((byte)lo), above = BitPattern.DecodeF8E4M3((byte)(lo + 1));
        double toBelow = value - below, toAbove = above - value;
        return toBelow < toAbove ? (byte)lo : toAbove < toBelow ? (byte)(lo + 1) : (byte)((lo & 1) == 0 ? lo : lo + 1);
    }

    /// <summary>The E2M1 value nearest to x by the engine's thresholds (e2m1_code), signed.</summary>
    public static float E2m1(float x)
    {
        float a = MathF.Abs(x);
        float m = a <= 0.25f ? 0f : a < 0.75f ? 0.5f : a <= 1.25f ? 1f : a < 1.75f ? 1.5f
                : a <= 2.5f ? 2f : a < 3.5f ? 3f : a <= 5f ? 4f : 6f;
        return x < 0f ? -m : m;
    }
}
