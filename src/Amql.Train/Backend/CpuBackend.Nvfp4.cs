using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>The native NVFP4 kernels on the host: <see cref="Nvfp4Codec"/> element by element.</summary>
public sealed partial class CpuBackend
{
    private static Span<byte> B(Tensor t) => MemoryMarshal.AsBytes(H(t).AsSpan());

    public void Nvfp4Decode(Tensor codes, Tensor scales, float global, long first, Tensor? residual, Nvfp4Residual kind, Tensor y)
    {
        var ys = H(y);
        var cs = H(codes);
        var ss = H(scales);
        var rs = residual is null ? null : H(residual);
        Ranges(y.Length, (s, e) =>
        {
            ReadOnlySpan<byte> c = MemoryMarshal.AsBytes(cs.AsSpan()), sc = MemoryMarshal.AsBytes(ss.AsSpan());
            ReadOnlySpan<byte> r = rs is null ? default : MemoryMarshal.AsBytes(rs.AsSpan());
            for (long i = s; i < e; i++)
            {
                ys[i] = Nvfp4Codec.Decode(c, sc, global, r, rs is null ? Nvfp4Residual.None : kind, first + i);
            }
        });
    }

    public void Nvfp4Encode(Tensor w, Tensor codes, Tensor scales, float global, long first, Tensor? residual, Nvfp4Residual kind,
        Nvfp4Rounding rounding, ulong key, long elementBase, Tensor stats)
    {
        if ((first & 1) != 0 || (w.Length & 1) != 0)
        {
            throw new ArgumentException($"NVFP4 encode: elements [{first}, {first + w.Length}) split a byte of codes");
        }
        var ws = H(w);
        var cs = H(codes);
        var ss = H(scales);
        var rs = residual is null ? null : H(residual);
        long changed = 0, saturated = 0;
        // By pairs of elements, so no two ranges write the same byte of codes.
        Ranges(w.Length / 2, (s, e) =>
        {
            Span<byte> c = MemoryMarshal.AsBytes(cs.AsSpan()), r = rs is null ? default : MemoryMarshal.AsBytes(rs.AsSpan());
            ReadOnlySpan<byte> sc = MemoryMarshal.AsBytes(ss.AsSpan());
            long ch = 0, sat = 0;
            for (long pair = s; pair < e; pair++)
            {
                for (long i = 2 * pair; i < 2 * pair + 2; i++)
                {
                    long j = first + i;
                    float scale = Nvfp4Codec.DecodeE4M3(sc[(int)(j / Nvfp4Codec.Block)]);
                    int old = Nvfp4Codec.Nibble(c, j);
                    float u = rounding == Nvfp4Rounding.Stochastic ? Nvfp4Codec.Uniform(key, elementBase + i) : 0f;
                    int code = Nvfp4Codec.EncodeElement(ws[i], old, scale, global, rounding, u, out float res, out bool sa);
                    ref byte b = ref c[(int)(j >> 1)];
                    b = (j & 1) == 0 ? (byte)((b & 0xF0) | code) : (byte)((b & 0x0F) | (code << 4));
                    ch += code != old ? 1 : 0;
                    sat += sa ? 1 : 0;
                    if (rs is not null)
                    {
                        if (kind == Nvfp4Residual.E4M3)
                        {
                            r[(int)j] = Nvfp4Codec.EncodeE4M3(res * Nvfp4Codec.ResidualE4M3Scale);
                        }
                        else if (kind == Nvfp4Residual.Bf16)
                        {
                            ushort h = Nvfp4Codec.EncodeBf16(res);
                            r[(int)(2 * j)] = (byte)h;
                            r[(int)(2 * j + 1)] = (byte)(h >> 8);
                        }
                    }
                }
            }
            Interlocked.Add(ref changed, ch);
            Interlocked.Add(ref saturated, sat);
        });
        var st = MemoryMarshal.Cast<float, ulong>(H(stats).AsSpan());
        st[0] += (ulong)changed;
        st[1] += (ulong)saturated;
    }

    public void AdamWCompact(Tensor p, Tensor g, Tensor m, Tensor v, StateFormat format, Tensor maps, float lr, float beta1, float beta2,
        float eps, float weightDecay, float bias1, float bias2)
    {
        var ps = H(p);
        var gs = H(g);
        var ms = H(m);
        var vs = H(v);
        var map = H(maps);
        long n = p.Length;
        if (format == StateFormat.Bf16)
        {
            Ranges((n + 1) / 2, (s, e) =>
            {
                var mb = MemoryMarshal.Cast<float, ushort>(ms.AsSpan());
                var vb = MemoryMarshal.Cast<float, ushort>(vs.AsSpan());
                for (long i = 2 * s; i < Math.Min(n, 2 * e); i++)
                {
                    float mi = Nvfp4Codec.DecodeBf16(mb[(int)i]), vi = Nvfp4Codec.DecodeBf16(vb[(int)i]);
                    Step(ref ps[i], gs[i], ref mi, ref vi, lr, beta1, beta2, eps, weightDecay, bias1, bias2);
                    mb[(int)i] = Nvfp4Codec.EncodeBf16(mi);
                    vb[(int)i] = Nvfp4Codec.EncodeBf16(vi);
                }
            });
            return;
        }
        if (format != StateFormat.Blockwise8)
        {
            throw new ArgumentException($"compact AdamW of {format}");
        }
        const int block = Nvfp4Codec.StateBlock;
        long blocks = (n + block - 1) / block, at = Nvfp4Codec.AbsmaxOffset(n);
        For(checked((int)blocks), blk =>
        {
            var mq = MemoryMarshal.AsBytes(ms.AsSpan());
            var vq = MemoryMarshal.AsBytes(vs.AsSpan());
            ReadOnlySpan<float> signedMap = map.AsSpan(0, 256), unsignedMap = map.AsSpan(256, 256);
            long start = (long)blk * block, end = Math.Min(n, start + block);
            float absM = ms[at + blk], absV = vs[at + blk];
            Span<float> nm = stackalloc float[block], nv = stackalloc float[block];
            float peakM = 0f, peakV = 0f;
            for (long i = start; i < end; i++)
            {
                float mi = signedMap[mq[(int)i]] * absM, vi = unsignedMap[vq[(int)i]] * absV;
                Step(ref ps[i], gs[i], ref mi, ref vi, lr, beta1, beta2, eps, weightDecay, bias1, bias2);
                nm[(int)(i - start)] = mi;
                nv[(int)(i - start)] = vi;
                peakM = MathF.Max(peakM, MathF.Abs(mi));
                peakV = MathF.Max(peakV, MathF.Abs(vi));
            }
            ms[at + blk] = peakM;
            vs[at + blk] = peakV;
            for (long i = start; i < end; i++)
            {
                mq[(int)i] = (byte)Nvfp4Codec.Nearest(signedMap, peakM > 0f ? nm[(int)(i - start)] / peakM : 0f);
                vq[(int)i] = (byte)Nvfp4Codec.Nearest(unsignedMap, peakV > 0f ? nv[(int)(i - start)] / peakV : 0f);
            }
        });
    }

    /// <summary>AdamW's arithmetic on one element, in <see cref="AdamW"/>'s order.</summary>
    private static void Step(ref float p, float g, ref float m, ref float v, float lr, float beta1, float beta2, float eps, float wd,
        float bias1, float bias2)
    {
        m = beta1 * m + (1 - beta1) * g;
        v = beta2 * v + (1 - beta2) * g * g;
        float mh = m / bias1;
        float vh = v / bias2;
        p -= lr * (mh / (MathF.Sqrt(vh) + eps) + wd * p);
    }

    public void StateEncode(Tensor x, StateFormat format, Tensor maps, bool signed, Tensor packed)
    {
        var xs = H(x);
        var ps = H(packed);
        long n = x.Length;
        if (format == StateFormat.Bf16)
        {
            var hb = MemoryMarshal.Cast<float, ushort>(ps.AsSpan());
            for (long i = 0; i < n; i++)
            {
                hb[(int)i] = Nvfp4Codec.EncodeBf16(xs[i]);
            }
            return;
        }
        ReadOnlySpan<float> map = H(maps).AsSpan(signed ? 0 : 256, 256);
        var q = MemoryMarshal.AsBytes(ps.AsSpan());
        long at = Nvfp4Codec.AbsmaxOffset(n);
        for (long blk = 0; blk * Nvfp4Codec.StateBlock < n; blk++)
        {
            long start = blk * Nvfp4Codec.StateBlock, end = Math.Min(n, start + Nvfp4Codec.StateBlock);
            float peak = 0f;
            for (long i = start; i < end; i++)
            {
                peak = MathF.Max(peak, MathF.Abs(xs[i]));
            }
            ps[at + blk] = peak;
            for (long i = start; i < end; i++)
            {
                q[(int)i] = (byte)Nvfp4Codec.Nearest(map, peak > 0f ? xs[i] / peak : 0f);
            }
        }
    }

    public void StateDecode(Tensor packed, StateFormat format, Tensor maps, bool signed, Tensor y)
    {
        var ys = H(y);
        var ps = H(packed);
        long n = y.Length;
        if (format == StateFormat.Bf16)
        {
            var hb = MemoryMarshal.Cast<float, ushort>(ps.AsSpan());
            for (long i = 0; i < n; i++)
            {
                ys[i] = Nvfp4Codec.DecodeBf16(hb[(int)i]);
            }
            return;
        }
        ReadOnlySpan<float> map = H(maps).AsSpan(signed ? 0 : 256, 256);
        var q = MemoryMarshal.AsBytes(ps.AsSpan());
        long at = Nvfp4Codec.AbsmaxOffset(n);
        for (long i = 0; i < n; i++)
        {
            ys[i] = map[q[(int)i]] * ps[at + i / Nvfp4Codec.StateBlock];
        }
    }
}
