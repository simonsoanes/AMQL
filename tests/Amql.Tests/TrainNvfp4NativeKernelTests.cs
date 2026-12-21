using Amql.Safetensors;
using Amql.Train;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The kernels of native NVFP4 training (IBackend.Nvfp4.cs, Nvfp4Codec): the decode is the runtime's, stochastic
/// rounding is unbiased and deterministic, the device computes what the host computes bit for bit, residuals carry
/// what the rounding dropped, and the compact optimiser states round-trip within their stated bounds.
/// </summary>
public sealed class TrainNvfp4NativeKernelTests
{
    private static readonly float[] Grid = { 0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f };

    /// <summary>A random NVFP4 tensor: codes, E4M3 scales (some zero), a global.</summary>
    private static (byte[] Codes, byte[] Scales, float Global) Random4(int n, int seed)
    {
        var rng = new Random(seed);
        var codes = new byte[n / 2];
        rng.NextBytes(codes);
        var scales = Enumerable.Range(0, n / 16).Select(i => i % 23 == 5 ? (byte)0 : (byte)rng.Next(0x08, 0x7E)).ToArray();
        return (codes, scales, 2.7e-4f);
    }

    [Fact]
    public void The_E4M3_And_Bf16_Codecs_Are_The_Containers()
    {
        for (int b = 0; b < 256; b++)
        {
            float mine = Nvfp4Codec.DecodeE4M3((byte)b), theirs = BitPattern.DecodeF8E4M3((byte)b);
            Assert.True(float.IsNaN(theirs) ? float.IsNaN(mine) : BitConverter.SingleToInt32Bits(mine) == BitConverter.SingleToInt32Bits(theirs), $"byte {b:X2}");
            if (!float.IsNaN(theirs) && (b & 0x7F) != 0x7F)
            {
                // Encoding a decoded value gives the byte back (but −0 → 0x80 and +0 → 0 both kept).
                Assert.Equal((byte)b, Nvfp4Codec.EncodeE4M3(mine));
            }
        }
        var rng = new Random(4);
        for (int i = 0; i < 20000; i++)
        {
            float x = (float)((rng.NextDouble() * 2 - 1) * Math.Pow(2, rng.Next(-14, 10)));
            // BitPattern clamps a subnormal that rounds up to 8 (|x| in (7.5, 8) × 2⁻⁹) to 7; this codec takes the
            // smallest normal, the nearest value.
            if (MathF.Abs(x) * 512f is > 7.5f and < 8f)
            {
                Assert.Equal((byte)(x < 0 ? 0x88 : 0x08), Nvfp4Codec.EncodeE4M3(x));
                continue;
            }
            Assert.Equal(BitPattern.EncodeF8E4M3(x), Nvfp4Codec.EncodeE4M3(x));
            Assert.Equal(BitPattern.EncodeBf16(x), Nvfp4Codec.EncodeBf16(x));
        }
    }

    [Fact]
    public void Decode_Is_The_Runtimes()
    {
        const int rows = 8, cols = 64;
        var (codes, scales, global) = Random4(rows * cols, 1);
        var expected = new ScaledMatrix(Dtype.FP4, codes, rows, cols, scales.Select(BitPattern.DecodeF8E4M3).ToArray(), rows, cols / 16, global).Dequant();
        var cpu = new CpuBackend(2);
        using var c = PackedBytes.Upload(cpu, codes);
        using var s = PackedBytes.Upload(cpu, scales);
        using var y = cpu.Alloc(rows, cols);
        cpu.Nvfp4Decode(c, s, global, 0, null, Nvfp4Residual.None, y);
        Assert.Equal(expected, y.ToArray());
        // A row range: the same values.
        using var part = cpu.Alloc(3, cols);
        cpu.Nvfp4Decode(c, s, global, 2 * cols, null, Nvfp4Residual.None, part);
        Assert.Equal(expected.AsSpan(2 * cols, 3 * cols).ToArray(), part.ToArray());
    }

    /// <summary>Encodes w over a copy of the codes; returns the new codes, residual bytes and counts.</summary>
    private static (byte[] Codes, byte[] Residual, ulong Changed, ulong Saturated) Encode(IBackend b, float[] w, byte[] codes, byte[] scales,
        float global, Nvfp4Residual kind, Nvfp4Rounding rounding, ulong key, byte[]? residual = null)
    {
        using var c = PackedBytes.Upload(b, codes);
        using var s = PackedBytes.Upload(b, scales);
        long resBytes = kind == Nvfp4Residual.Bf16 ? 2L * w.Length : w.Length;
        using var r = kind == Nvfp4Residual.None ? null : PackedBytes.Upload(b, residual ?? new byte[resBytes]);
        using var x = b.Alloc(1, w.Length);
        b.Upload(x, w);
        using var stats = b.Zeros(1, 4);
        b.Nvfp4Encode(x, c, s, global, 0, r, kind, rounding, key, 0, stats);
        var (changed, saturated) = PackedBytes.Counts(stats);
        return (PackedBytes.Download(c, codes.Length), r is null ? [] : PackedBytes.Download(r, resBytes), changed, saturated);
    }

    /// <summary>
    /// One block of 16, under its E4M3 block scale and a tensor scale: values between every pair of neighbouring codes,
    /// both signs, each rounded with 40,000 different keys; the mean of what decodes is the value within 4.5 standard
    /// errors of a two-point draw ((hi − lo)·√(p(1−p)/N)), and both neighbours (only they) appear. Scales: 1 (the
    /// grid itself), a normal E4M3 scale, a subnormal one, and either with a tensor scale that is not 1.
    /// </summary>
    [Theory]
    [InlineData((byte)0x38, 1f)]         // 1.0
    [InlineData((byte)0x4B, 1f)]         // 5.5
    [InlineData((byte)0x03, 1f)]         // subnormal: 3/512
    [InlineData((byte)0x2D, 0.37f)]      // 0.40625, global 0.37
    [InlineData((byte)0x05, 2.5e-3f)]    // subnormal 5/512, a small global
    public void Stochastic_Rounding_Is_Unbiased(byte scaleByte, float global)
    {
        var cpu = new CpuBackend(4);
        var scales = new[] { scaleByte };
        float step = Nvfp4Codec.DecodeE4M3(scaleByte) * global;
        Assert.True(step > 0f);
        var units = new[] { 0.1f, 0.3f, 0.6f, 0.9f, 1.2f, 1.7f, 2.4f, 2.9f, 3.3f, 3.9f, 4.4f, 5.5f, -0.2f, -1.1f, -3.5f, -5.9f };
        var w = units.Select(x => x * step).ToArray();
        const int draws = 40000;
        var sums = new double[16];
        var seen = new HashSet<float>[16];
        for (int i = 0; i < 16; i++) seen[i] = new HashSet<float>();
        for (int d = 0; d < draws; d++)
        {
            var (codes, _, _, _) = Encode(cpu, w, new byte[8], scales, global, Nvfp4Residual.None, Nvfp4Rounding.Stochastic,
                Nvfp4Codec.Key(7, d, 99));
            for (int i = 0; i < 16; i++)
            {
                float v = Nvfp4Codec.DecodeCode(Nvfp4Codec.Nibble(codes, i), Nvfp4Codec.DecodeE4M3(scaleByte), global);
                sums[i] += v;
                seen[i].Add(v);
            }
        }
        for (int i = 0; i < 16; i++)
        {
            float a = MathF.Abs(units[i]);
            int k = Array.FindLastIndex(Grid, g => g <= a);
            float lo = Grid[k], hi = Grid[k + 1];
            double p = (a - lo) / (hi - lo);
            double se = (hi - lo) * step * Math.Sqrt(p * (1 - p) / draws);
            double mean = sums[i] / draws;
            // The value itself is w[i] = units[i]·step in f32, so allow its rounding too.
            Assert.True(Math.Abs(mean - w[i]) <= 4.5 * se + 1e-6 * Math.Abs(w[i]), $"{w[i]}: mean {mean}, 4.5 SE {4.5 * se}");
            var want = new[] { lo, hi }.Select(x => Nvfp4Codec.DecodeCode(Array.IndexOf(Grid, x) | (units[i] < 0 ? 8 : 0),
                Nvfp4Codec.DecodeE4M3(scaleByte), global));
            Assert.Equal(want.OrderBy(x => x), seen[i].OrderBy(x => x));
        }
    }

    [Fact]
    public void Values_On_A_Code_Keep_It_And_Saturation_Is_Counted()
    {
        var cpu = new CpuBackend(2);
        const int n = 256;
        var (codes, scales, global) = Random4(n, 3);
        using var c = PackedBytes.Upload(cpu, codes);
        using var s = PackedBytes.Upload(cpu, scales);
        using var y = cpu.Alloc(1, n);
        cpu.Nvfp4Decode(c, s, global, 0, null, Nvfp4Residual.None, y);
        var decoded = y.ToArray();
        // Re-encoding the decoded values changes nothing, under either rounding.
        foreach (var rounding in new[] { Nvfp4Rounding.Stochastic, Nvfp4Rounding.Nearest })
        {
            var (again, _, changed, saturated) = Encode(cpu, decoded, codes, scales, global, Nvfp4Residual.None, rounding, 12345);
            Assert.Equal(0ul, saturated);
            // A code of magnitude 0 may differ only in its sign bit's source, which is kept: no change at all.
            Assert.Equal(0ul, changed);
            Assert.Equal(codes, again);
        }
        // Past the largest code: saturates to ±6 steps and is counted; a zero-scale block keeps its codes.
        var big = decoded.Select((v, i) => i % 16 == 3 ? 1e6f * (i % 32 == 3 ? -1 : 1) : v).ToArray();
        var (sat, _, _, count) = Encode(cpu, big, codes, scales, global, Nvfp4Residual.None, Nvfp4Rounding.Stochastic, 1);
        int expected = 0;
        for (int i = 3; i < n; i += 16)
        {
            float scale = Nvfp4Codec.DecodeE4M3(scales[i / 16]);
            if (scale == 0f)
            {
                Assert.Equal(Nvfp4Codec.Nibble(codes, i), Nvfp4Codec.Nibble(sat, i));
                continue;
            }
            expected++;
            Assert.Equal(7, Nvfp4Codec.Nibble(sat, i) & 7);
        }
        Assert.Equal((ulong)expected, count);
    }

    [Fact]
    public void The_Residual_Carries_What_Rounding_Dropped()
    {
        // With nearest rounding and error feedback, many small updates add up: after K steps of δ each, the decoded
        // weight plus its residual is the start plus K·δ (within the residual's precision), and the codes moved.
        var cpu = new CpuBackend(2);
        const int n = 64;
        var (codes, scales, global) = Random4(n, 5);
        scales = scales.Select(_ => (byte)0x38).ToArray();
        global = 1f;
        // E4M3 keeps 3 bits of 128·r: an update below about |r|/16 a step is lost to it, so it is tried with larger ones.
        foreach (var (kind, delta, steps) in new[] { (Nvfp4Residual.Bf16, 0.013f, 200), (Nvfp4Residual.E4M3, 0.07f, 40) })
        {
            long resBytes = kind == Nvfp4Residual.Bf16 ? 2 * n : n;
            using var c = PackedBytes.Upload(cpu, codes);
            using var s = PackedBytes.Upload(cpu, scales);
            using var r = PackedBytes.Zeros(cpu, resBytes);
            using var w = cpu.Alloc(1, n);
            using var stats = cpu.Zeros(1, 4);
            cpu.Nvfp4Decode(c, s, global, 0, r, kind, w);
            var start = w.ToArray();
            for (int k = 0; k < steps; k++)
            {
                cpu.Nvfp4Decode(c, s, global, 0, r, kind, w);
                var v = w.ToArray().Select(x => x + delta).ToArray();
                cpu.Upload(w, v);
                cpu.Nvfp4Encode(w, c, s, global, 0, r, kind, Nvfp4Rounding.Nearest, 0, 0, stats);
            }
            cpu.Nvfp4Decode(c, s, global, 0, r, kind, w);
            var end = w.ToArray();
            for (int i = 0; i < n; i++)
            {
                if (MathF.Abs(start[i] + steps * delta) >= 6f)
                {
                    continue;     // saturated on the way: no residual kept
                }
                // Each step's stored residual (|r| ≤ 1 step under nearest rounding) is off by at most half a unit of
                // its last place: 2⁻⁹ for BF16, 4/128 for E4M3 of 128·r. Without a residual the weight would not move
                // at all (below).
                double tolerance = steps * (kind == Nvfp4Residual.Bf16 ? 1.0 / 512 : 1.0 / 32);
                Assert.True(Math.Abs(end[i] - (start[i] + steps * delta)) <= tolerance, $"{kind}[{i}]: {start[i]} + {steps * delta} gave {end[i]}");
            }
            Assert.True(PackedBytes.Counts(stats).Changed > 0);
        }
        // Without it, nearest rounding loses every delta smaller than half a step.
        using (var c = PackedBytes.Upload(cpu, codes))
        using (var s = PackedBytes.Upload(cpu, scales.Select(_ => (byte)0x38).ToArray()))
        using (var w = cpu.Alloc(1, n))
        using (var stats = cpu.Zeros(1, 4))
        {
            for (int k = 0; k < 50; k++)
            {
                cpu.Nvfp4Decode(c, s, 1f, 0, null, Nvfp4Residual.None, w);
                cpu.Upload(w, w.ToArray().Select(x => x + 0.013f).ToArray());
                cpu.Nvfp4Encode(w, c, s, 1f, 0, null, Nvfp4Residual.None, Nvfp4Rounding.Nearest, 0, 0, stats);
            }
            Assert.Equal(0ul, PackedBytes.Counts(stats).Changed);
        }
    }

    [Fact]
    public void A_Run_Draws_The_Same_Numbers_Whatever_The_Ranges()
    {
        // The draw depends on (seed, step, weight, element) only: encoding a tensor whole or in two halves (as a
        // resumed run or a stack of experts would) gives the same codes.
        var cpu = new CpuBackend(3);
        const int n = 512;
        var (codes, scales, global) = Random4(n, 8);
        var rng = new Random(2);
        var w = Enumerable.Range(0, n).Select(i => (float)((rng.NextDouble() * 2 - 1) * 7 * Nvfp4Codec.DecodeE4M3(scales[i / 16]) * global)).ToArray();
        ulong key = Nvfp4Codec.Key(1234, 17, Nvfp4Codec.WeightId("a/b"));
        var (whole, _, _, _) = Encode(cpu, w, codes, scales, global, Nvfp4Residual.None, Nvfp4Rounding.Stochastic, key);
        using var c = PackedBytes.Upload(cpu, codes);
        using var s = PackedBytes.Upload(cpu, scales);
        using var stats = cpu.Zeros(1, 4);
        foreach (var (first, count) in new[] { (0, 192), (192, n - 192) })
        {
            using var x = cpu.Alloc(1, count);
            cpu.Upload(x, w.AsSpan(first, count));
            cpu.Nvfp4Encode(x, c, s, global, first, null, Nvfp4Residual.None, Nvfp4Rounding.Stochastic, key, first, stats);
        }
        Assert.Equal(whole, PackedBytes.Download(c, codes.Length));
        // Another step's key draws differently.
        var (other, _, _, _) = Encode(cpu, w, codes, scales, global, Nvfp4Residual.None, Nvfp4Rounding.Stochastic,
            Nvfp4Codec.Key(1234, 18, Nvfp4Codec.WeightId("a/b")));
        Assert.NotEqual(whole, other);
    }

    [Fact]
    public void The_Dynamic_Map_Is_Dettmers()
    {
        var signed = Nvfp4Codec.DynamicMap(true);
        var unsigned = Nvfp4Codec.DynamicMap(false);
        Assert.Equal(256, signed.Length);
        Assert.Equal(256, unsigned.Length);
        // Symmetric but for the extra 1 (and a second 0): the most negative is the largest positive below 1.
        Assert.Equal(-signed.Where(x => x < 1f).Max(), signed[0]);
        Assert.Equal(1f, signed[255]);
        Assert.Equal(1f, unsigned[255]);
        Assert.Equal(0f, unsigned[0]);
        Assert.True(signed.Zip(signed.Skip(1)).All(p => p.First <= p.Second));
        Assert.True(unsigned.Zip(unsigned.Skip(1)).All(p => p.First <= p.Second));
        Assert.Contains(0f, signed);
        // The smallest non-zero magnitude: 1e-6 × the midpoint of [0.1, 1] = 5.5e-7.
        Assert.Equal(5.5e-7f, signed.Where(x => x > 0).Min(), 8);
    }

    [Fact]
    public void Compact_States_Round_Trip_Within_Their_Bounds()
    {
        // BF16: relative error at most 2⁻⁸ (half a unit of an 8-bit significand, relative to the value). 8-bit blockwise: each value is
        // within half the gap of the map around |x|/absmax, times the block's absmax; a block's largest exact when it is positive.
        var cpu = new CpuBackend(2);
        using var maps = cpu.Alloc(1, 512);
        cpu.Upload(maps, Nvfp4Codec.Maps());
        var rng = new Random(11);
        const int n = 1000;      // not a multiple of the block: the last block is partial
        foreach (bool signed in new[] { true, false })
        {
            var x = Enumerable.Range(0, n).Select(i => (float)((signed ? rng.NextDouble() * 2 - 1 : rng.NextDouble()) * Math.Pow(10, -rng.Next(0, 6)))).ToArray();
            using var t = cpu.Alloc(1, n);
            cpu.Upload(t, x);
            using var y = cpu.Alloc(1, n);
            foreach (var format in new[] { StateFormat.Bf16, StateFormat.Blockwise8 })
            {
                using var packed = cpu.Zeros(1, (int)Nvfp4Codec.PackedFloats(format, n));
                cpu.StateEncode(t, format, maps, signed, packed);
                cpu.StateDecode(packed, format, maps, signed, y);
                var back = y.ToArray();
                var map = Nvfp4Codec.DynamicMap(signed);
                for (int i = 0; i < n; i++)
                {
                    if (format == StateFormat.Bf16)
                    {
                        Assert.True(Math.Abs(back[i] - x[i]) <= Math.Abs(x[i]) / 256.0, $"bf16 {x[i]} → {back[i]}");
                        continue;
                    }
                    int start = i / 256 * 256;
                    float absmax = x.Skip(start).Take(Math.Min(256, n - start)).Max(MathF.Abs);
                    float r = x[i] / absmax;
                    int k = Nvfp4Codec.Nearest(map, r);
                    float gap = Math.Max(k > 0 ? map[k] - map[k - 1] : 0, k < 255 ? map[k + 1] - map[k] : 0);
                    Assert.True(Math.Abs(back[i] - x[i]) <= (gap / 2 + 1e-7) * absmax * 1.0001, $"8-bit {x[i]} → {back[i]} (absmax {absmax})");
                    if (x[i] == absmax)     // +1 is on the map; −1 is not (the signed map's extreme is −0.993)
                    {
                        Assert.Equal(x[i], back[i]);
                    }
                }
            }
        }
    }

    /// <summary>
    /// A block of wide dynamic range: one element's gradient 1, the rest 1e-4, then a step with no gradient for the small
    /// ones (an embedding row of a token not in the batch). Their v is far below the block's largest and the 8-bit map's
    /// smallest step; it must not read back as 0 while m survives, or the update is m̂/ε. No update may exceed twice
    /// f32 AdamW's; all are finite.
    /// </summary>
    [Fact]
    public void Eight_Bit_Moments_Do_Not_Divide_By_Epsilon_Where_V_Underflows()
    {
        var cpu = new CpuBackend(1);
        using var maps = cpu.Alloc(1, 512);
        cpu.Upload(maps, Nvfp4Codec.Maps());
        const int n = 256;
        var steps = new[]
        {
            Enumerable.Range(0, n).Select(i => i == 0 ? 1f : 1e-4f).ToArray(),
            Enumerable.Range(0, n).Select(i => i == 0 ? 1f : 1e-4f).ToArray(),
            Enumerable.Range(0, n).Select(i => i == 0 ? 1f : 0f).ToArray(),
        };
        var deltas = new Dictionary<StateFormat, List<float[]>>();
        foreach (var format in new[] { StateFormat.F32, StateFormat.Blockwise8 })
        {
            using var p = cpu.Zeros(1, n);
            using var g = cpu.Alloc(1, n);
            using var m = cpu.Zeros(1, (int)Nvfp4Codec.PackedFloats(format, n));
            using var v = cpu.Zeros(1, (int)Nvfp4Codec.PackedFloats(format, n));
            var list = deltas[format] = new List<float[]>();
            for (int step = 1; step <= steps.Length; step++)
            {
                var before = p.ToArray();
                cpu.Upload(g, steps[step - 1]);
                float b1 = (float)(1 - Math.Pow(0.9, step)), b2 = (float)(1 - Math.Pow(0.999, step));
                if (format == StateFormat.F32)
                {
                    cpu.AdamW(p, g, m, v, 1e-3f, 0.9f, 0.999f, 1e-8f, 0f, b1, b2);
                }
                else
                {
                    cpu.AdamWCompact(p, g, m, v, format, maps, 1e-3f, 0.9f, 0.999f, 1e-8f, 0f, b1, b2);
                }
                list.Add(p.ToArray().Zip(before, (a, b) => a - b).ToArray());
            }
        }
        for (int step = 0; step < steps.Length; step++)
        {
            for (int i = 0; i < n; i++)
            {
                float want = deltas[StateFormat.F32][step][i], got = deltas[StateFormat.Blockwise8][step][i];
                Assert.True(float.IsFinite(got) && Math.Abs(got) <= 2 * Math.Abs(want) + 1e-9,
                    $"step {step + 1} [{i}]: 8-bit moved {got}, f32 {want}");
            }
        }
    }

    /// <summary>
    /// BF16 second moments under no gradient: at β2 0.95 (the default) v decays as f32's does, within BF16's precision;
    /// at β2 0.999 v·β2 rounds back to v (1 − β2 is below half a unit in BF16's last place) and v never decays, which
    /// is why a run refuses BF16 state below 1 − β2 = <see cref="Trainer.Bf16StateMinimumDecay"/>.
    /// </summary>
    [Theory]
    [InlineData(0.95, true)]
    [InlineData(0.999, false)]
    public void Bf16_Second_Moments_Decay_Only_Where_Bf16_Can_Hold_It(double beta2, bool decays)
    {
        var cpu = new CpuBackend(1);
        using var maps = cpu.Alloc(1, 512);
        cpu.Upload(maps, Nvfp4Codec.Maps());
        const int n = 64;
        using var p = cpu.Zeros(1, n);
        using var g = cpu.Alloc(1, n);
        using var m = cpu.Zeros(1, (int)Nvfp4Codec.PackedFloats(StateFormat.Bf16, n));
        using var v = cpu.Zeros(1, (int)Nvfp4Codec.PackedFloats(StateFormat.Bf16, n));
        using var y = cpu.Alloc(1, n);
        float[] after1 = [];
        for (int step = 1; step <= 101; step++)
        {
            cpu.Upload(g, Enumerable.Range(0, n).Select(i => step == 1 ? 0.5f + i / 64f : 0f).ToArray());
            float b1 = (float)(1 - Math.Pow(0.9, step)), b2 = (float)(1 - Math.Pow(beta2, step));
            cpu.AdamWCompact(p, g, m, v, StateFormat.Bf16, maps, 1e-3f, 0.9f, (float)beta2, 1e-8f, 0f, b1, b2);
            if (step == 1)
            {
                cpu.StateDecode(v, StateFormat.Bf16, maps, false, y);
                after1 = y.ToArray();
            }
        }
        cpu.StateDecode(v, StateFormat.Bf16, maps, false, y);
        var after101 = y.ToArray();
        double f32Decay = Math.Pow(beta2, 100);     // what f32 moments do over the 100 steps without a gradient
        for (int i = 0; i < n; i++)
        {
            if (decays)
            {
                // Within 100 roundings of 2⁻⁹ relative each of f32's decay.
                Assert.True(Math.Abs(after101[i] - after1[i] * f32Decay) <= after1[i] * f32Decay * 100 / 512.0,
                    $"β2 {beta2} [{i}]: {after1[i]} decayed to {after101[i]}, f32 to {after1[i] * f32Decay}");
            }
            else
            {
                Assert.Equal(after1[i], after101[i]);     // frozen: f32's would be {f32Decay:P0} of it
            }
        }
    }

    [Fact]
    public void Compact_AdamW_Tracks_F32_AdamW()
    {
        // 300 steps on a fixed quadratic per element (g = p − target, with noise): the compact states end near where
        // f32 moments do. The bound: BF16 within 2% of the distance travelled, 8-bit within 10% (8-bit moments are
        // coarse for elements far below their block's largest; the paper's point is that training still converges).
        var cpu = new CpuBackend(2);
        using var maps = cpu.Alloc(1, 512);
        cpu.Upload(maps, Nvfp4Codec.Maps());
        const int n = 4096;
        var rng = new Random(3);
        var target = Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var finals = new Dictionary<StateFormat, float[]>();
        foreach (var format in new[] { StateFormat.F32, StateFormat.Bf16, StateFormat.Blockwise8 })
        {
            var noise = new Random(5);
            using var p = cpu.Zeros(1, n);
            using var g = cpu.Alloc(1, n);
            using var m = cpu.Zeros(1, (int)Nvfp4Codec.PackedFloats(format, n));
            using var v = cpu.Zeros(1, (int)Nvfp4Codec.PackedFloats(format, n));
            for (int step = 1; step <= 300; step++)
            {
                var pv = p.ToArray();
                cpu.Upload(g, pv.Select((x, i) => x - target[i] + (float)(noise.NextDouble() - 0.5) * 0.1f).ToArray());
                float b1 = (float)(1 - Math.Pow(0.9, step)), b2 = (float)(1 - Math.Pow(0.95, step));
                if (format == StateFormat.F32)
                {
                    cpu.AdamW(p, g, m, v, 0.01f, 0.9f, 0.95f, 1e-8f, 0f, b1, b2);
                }
                else
                {
                    cpu.AdamWCompact(p, g, m, v, format, maps, 0.01f, 0.9f, 0.95f, 1e-8f, 0f, b1, b2);
                }
            }
            finals[format] = p.ToArray();
        }
        double travelled = Math.Sqrt(finals[StateFormat.F32].Sum(x => (double)x * x));
        foreach (var (format, bound) in new[] { (StateFormat.Bf16, 0.02), (StateFormat.Blockwise8, 0.10) })
        {
            double diff = Math.Sqrt(finals[format].Zip(finals[StateFormat.F32]).Sum(t => (double)(t.First - t.Second) * (t.First - t.Second)));
            Assert.True(diff <= bound * travelled, $"{format}: {diff / travelled:P2} of the distance travelled");
        }
    }

    [Fact]
    public void Cuda_Is_The_Hosts_Bit_For_Bit()
    {
        var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        using (gpu)
        {
            var cpu = new CpuBackend(4);
            const int n = 64 * 1024 + 32;
            var (codes, scales, global) = Random4(n, 21);
            var rng = new Random(6);
            var w = Enumerable.Range(0, n).Select(i => (float)((rng.NextDouble() * 2 - 1) * 7.5 * Nvfp4Codec.DecodeE4M3(scales[i / 16]) * global)).ToArray();
            // Some exactly on codes, and some exact midpoints.
            for (int i = 0; i < n; i += 37)
            {
                float scale = Nvfp4Codec.DecodeE4M3(scales[i / 16]);
                w[i] = Nvfp4Codec.DecodeCode(i % 16, scale, global);
                if (i % 74 == 0) w[i] = 2.5f * scale * global;
            }
            var residualIn = new byte[2 * n];
            rng.NextBytes(residualIn);
            for (int i = 0; i < n; i++)
            {
                // Finite, small BF16 residuals.
                ushort h = Nvfp4Codec.EncodeBf16((float)(rng.NextDouble() - 0.5));
                residualIn[2 * i] = (byte)h;
                residualIn[2 * i + 1] = (byte)(h >> 8);
            }
            foreach (var kind in new[] { Nvfp4Residual.None, Nvfp4Residual.E4M3, Nvfp4Residual.Bf16 })
            {
                foreach (var rounding in new[] { Nvfp4Rounding.Stochastic, Nvfp4Rounding.Nearest })
                {
                    byte[] res = kind == Nvfp4Residual.E4M3 ? residualIn[..n].Select(b => (byte)(b & 0x77)).ToArray() : residualIn;
                    var a = Encode(cpu, w, codes, scales, global, kind, rounding, 0xABCDEF, res);
                    var b = Encode(gpu, w, codes, scales, global, kind, rounding, 0xABCDEF, res);
                    Assert.Equal(a.Codes, b.Codes);
                    Assert.Equal(a.Residual, b.Residual);
                    Assert.Equal(a.Changed, b.Changed);
                    Assert.Equal(a.Saturated, b.Saturated);
                    // Decoding with the residual: the same floats.
                    float[] Dec(IBackend be)
                    {
                        using var c = PackedBytes.Upload(be, a.Codes);
                        using var s = PackedBytes.Upload(be, scales);
                        using var r = kind == Nvfp4Residual.None ? null : PackedBytes.Upload(be, a.Residual);
                        using var y = be.Alloc(1, n - 48);
                        be.Nvfp4Decode(c, s, global, 48, r, kind, y);
                        return y.ToArray();
                    }
                    Assert.Equal(Dec(cpu), Dec(gpu));
                }
            }

            // Compact AdamW and the state codecs.
            using var mapsC = cpu.Alloc(1, 512);
            using var mapsG = gpu.Alloc(1, 512);
            cpu.Upload(mapsC, Nvfp4Codec.Maps());
            gpu.Upload(mapsG, Nvfp4Codec.Maps());
            const int k = 10000;
            var p0 = Enumerable.Range(0, k).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray();
            var grads = Enumerable.Range(0, 3).Select(_ => Enumerable.Range(0, k).Select(_ => (float)((rng.NextDouble() - 0.5) * Math.Pow(10, -rng.Next(0, 4)))).ToArray()).ToList();
            foreach (var format in new[] { StateFormat.Bf16, StateFormat.Blockwise8 })
            {
                float[][] Run(IBackend be, Tensor maps)
                {
                    using var p = be.Alloc(1, k);
                    be.Upload(p, p0);
                    using var g = be.Alloc(1, k);
                    using var m = be.Zeros(1, (int)Nvfp4Codec.PackedFloats(format, k));
                    using var v = be.Zeros(1, (int)Nvfp4Codec.PackedFloats(format, k));
                    for (int s = 0; s < grads.Count; s++)
                    {
                        be.Upload(g, grads[s]);
                        be.AdamWCompact(p, g, m, v, format, maps, 1e-3f, 0.9f, 0.95f, 1e-8f, 0.01f, 0.1f * (s + 1), 0.05f * (s + 1));
                    }
                    using var y = be.Alloc(1, k);
                    be.StateDecode(m, format, maps, true, y);
                    var md = y.ToArray();
                    be.StateEncode(p, format, maps, true, m);
                    be.StateDecode(m, format, maps, true, y);
                    return [p.ToArray(), m.ToArray(), v.ToArray(), md, y.ToArray()];
                }
                var host = Run(cpu, mapsC);
                var device = Run(gpu, mapsG);
                for (int i = 0; i < host.Length; i++)
                {
                    Assert.True(host[i].Select(BitConverter.SingleToInt32Bits).SequenceEqual(device[i].Select(BitConverter.SingleToInt32Bits)),
                        $"{format}: output {i} differs");
                }
            }
        }
    }
}
