namespace Amql.Train;

/// <summary>
/// The kernels of native NVFP4 training (docs/training.md, "Native NVFP4 training"; the arithmetic is
/// <see cref="Nvfp4Codec"/>'s). Packed storage (FP4 codes, E4M3 scales, residuals, compact moments) is held as bytes
/// in an f32 tensor: <see cref="PackedBytes"/> makes one and moves bytes in and out.
/// </summary>
public partial interface IBackend
{
    /// <summary>
    /// y[i] = element <paramref name="first"/> + i of an NVFP4 weight, decoded as the runtime decodes it, plus its
    /// residual (steps × step) when <paramref name="kind"/> is not None; for every i below y's length. Codes and
    /// residual are indexed by element, the scales by block of 16.
    /// </summary>
    void Nvfp4Decode(Tensor codes, Tensor scales, float global, long first, Tensor? residual, Nvfp4Residual kind, Tensor y);

    /// <summary>
    /// Element <paramref name="first"/> + i takes the code of w[i] under its block's scale (<see cref="Nvfp4Codec.EncodeElement"/>)
    /// with the draw <see cref="Nvfp4Codec.Uniform"/>(key, elementBase + i), and its residual when there is one.
    /// <paramref name="stats"/> (four floats: two unsigned 64-bit counts) gains the codes changed and the elements
    /// saturated.
    /// </summary>
    void Nvfp4Encode(Tensor w, Tensor codes, Tensor scales, float global, long first, Tensor? residual, Nvfp4Residual kind,
        Nvfp4Rounding rounding, ulong key, long elementBase, Tensor stats);

    /// <summary>One AdamW step on p from g, as <see cref="AdamW"/> computes it (with no fused multiply-adds), its two
    /// moments held packed in <paramref name="format"/> (BF16, or 8-bit blockwise under <paramref name="maps"/>,
    /// <see cref="Nvfp4Codec.Maps"/>: the first moment on the signed map, the second on the unsigned).</summary>
    void AdamWCompact(Tensor p, Tensor g, Tensor m, Tensor v, StateFormat format, Tensor maps, float lr, float beta1, float beta2,
        float eps, float weightDecay, float bias1, float bias2);

    /// <summary>Packs x into <paramref name="packed"/> (signed map or unsigned for 8 bits).</summary>
    void StateEncode(Tensor x, StateFormat format, Tensor maps, bool signed, Tensor packed);

    /// <summary>Unpacks <paramref name="packed"/> into y.</summary>
    void StateDecode(Tensor packed, StateFormat format, Tensor maps, bool signed, Tensor y);
}

/// <summary>Bytes held in an f32 tensor (four to a float), for the packed forms of native NVFP4 training.</summary>
public static class PackedBytes
{
    public static Tensor Alloc(IBackend b, long bytes) => b.Alloc(1, checked((int)Math.Max(1, (bytes + 3) / 4)));

    public static Tensor Zeros(IBackend b, long bytes) => b.Zeros(1, checked((int)Math.Max(1, (bytes + 3) / 4)));

    public static Tensor Upload(IBackend b, ReadOnlySpan<byte> bytes)
    {
        var t = Alloc(b, bytes.Length);
        var floats = new float[t.Length];
        bytes.CopyTo(Nvfp4Codec.Bytes(floats));
        b.Upload(t, floats);
        return t;
    }

    public static void Upload(Tensor t, ReadOnlySpan<byte> bytes)
    {
        var floats = new float[t.Length];
        if (bytes.Length > floats.Length * 4L)
        {
            throw new ArgumentException($"{bytes.Length} bytes into a tensor of {floats.Length * 4L}");
        }
        bytes.CopyTo(Nvfp4Codec.Bytes(floats));
        t.Backend.Upload(t, floats);
    }

    public static byte[] Download(Tensor t, long bytes)
    {
        var floats = t.ToArray();
        return Nvfp4Codec.Bytes(floats)[..checked((int)bytes)].ToArray();
    }

    /// <summary>The two counts of an encode's stats tensor (changed codes, saturated elements).</summary>
    public static (ulong Changed, ulong Saturated) Counts(Tensor stats)
    {
        var f = stats.ToArray();
        var bytes = Nvfp4Codec.Bytes(f);
        return (BitConverter.ToUInt64(bytes[..8]), BitConverter.ToUInt64(bytes[8..16]));
    }
}
