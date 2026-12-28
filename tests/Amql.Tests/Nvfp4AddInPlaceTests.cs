using Amql.Safetensors;
using Xunit;

namespace Amql.Tests;

/// <summary>Nvfp4.AddInPlace, the in-place bake of a delta into a stored NVFP4
/// matrix, checked against a brute-force reference: every touched element lands on
/// the nearest code of its block's (possibly raised) scale, untouched elements keep
/// their codes, and the layout and tensor scale never change.</summary>
public sealed class Nvfp4AddInPlaceTests
{
    private const int Rows = 8, Cols = 64;

    private static (byte[] Elements, byte[] Scales, float Global, float[] Values) Matrix(int seed)
    {
        var rng = new Random(seed);
        // Rows of different sizes, so block scales spread below E4M3's top.
        var values = Enumerable.Range(0, Rows * Cols).Select(i => (float)(rng.NextDouble() * 2 - 1) * 0.05f / (1 << (i / Cols % 4))).ToArray();
        var q = Nvfp4.Quantize(values, Rows, Cols);
        return (q.Elements, q.Nvfp4ScaleBytes(), q.Global, values);
    }

    private static float[] Decode(byte[] elements, byte[] scales, float global) =>
        new ScaledMatrix(Dtype.FP4, elements, Rows, Cols, scales.Select(BitPattern.DecodeF8E4M3).ToArray(), Rows, Cols / 16, global).Dequant();

    private static int Code(byte[] elements, int i) => (i & 1) == 0 ? elements[i / 2] & 0x0F : elements[i / 2] >> 4;

    [Fact]
    public void A_Zero_Delta_Changes_No_Byte()
    {
        var (e, s, g, _) = Matrix(1);
        var (e0, s0) = ((byte[])e.Clone(), (byte[])s.Clone());
        var r = Nvfp4.AddInPlace(e, s, g, Rows, Cols, new float[Rows * Cols]);
        Assert.Equal(e0, e);
        Assert.Equal(s0, s);
        Assert.Equal(0, r.Changed);
        Assert.Equal(0, r.Wanted);
    }

    [Fact]
    public void Touched_Elements_Take_The_Nearest_Code_And_The_Rest_Keep_Theirs()
    {
        var (e, s, g, _) = Matrix(2);
        var before = Decode(e, s, g);
        var (e0, s0) = ((byte[])e.Clone(), (byte[])s.Clone());
        var rng = new Random(3);
        var delta = new float[Rows * Cols];
        for (int i = 0; i < delta.Length; i += 7)
        {
            delta[i] = -before[i] * (float)rng.NextDouble() * 0.6f; // toward zero: never outgrows its block
        }
        var r = Nvfp4.AddInPlace(e, s, g, Rows, Cols, delta);
        var after = Decode(e, s, g);
        Assert.Equal(s0, s); // nothing outgrew its block
        Assert.Equal(0, r.Rescaled);
        for (int i = 0; i < delta.Length; i++)
        {
            if (delta[i] == 0)
            {
                Assert.Equal(Code(e0, i), Code(e, i));
                continue;
            }
            // Brute force: the stored value is the nearest of the block's 15 values to the sum.
            float step = BitPattern.DecodeF8E4M3(s[i / 16]) * g;
            float sum = before[i] + delta[i];
            float best = Enumerable.Range(0, 16).Select(c => BitPattern.DecodeFp4((byte)c) * step).Min(v => MathF.Abs(v - sum));
            Assert.True(MathF.Abs(after[i] - sum) <= best + 1e-7f, $"element {i}: {after[i]} for {sum}, nearest is {best} away");
        }
        double missed = 0, wanted = 0;
        for (int i = 0; i < delta.Length; i++)
        {
            missed += Math.Pow(after[i] - before[i] - delta[i], 2);
            wanted += (double)delta[i] * delta[i];
        }
        Assert.Equal(wanted, r.Wanted, 1e-9);
        Assert.Equal(missed, r.Missed, 1e-9);
    }

    [Fact]
    public void A_Delta_On_The_Grid_Is_Kept_Exactly()
    {
        var (e, s, g, _) = Matrix(4);
        var before = Decode(e, s, g);
        var delta = new float[Rows * Cols];
        // Move an element one code up its block's grid (from the magnitude it holds to the next).
        int i0 = Enumerable.Range(0, Rows * Cols).First(i => (Code(e, i) & 7) is > 0 and < 6);
        int code = Code(e, i0);
        float step = BitPattern.DecodeF8E4M3(s[i0 / 16]) * g;
        float next = BitPattern.DecodeFp4((byte)(code + 1)) * step;
        delta[i0] = next - before[i0];
        var r = Nvfp4.AddInPlace(e, s, g, Rows, Cols, delta);
        Assert.Equal(code + 1, Code(e, i0));
        Assert.Equal(1, r.Changed);
        Assert.True(r.Missed < 1e-12 * Math.Max(r.Wanted, 1e-30) + 1e-20);
    }

    [Fact]
    public void A_Delta_That_Outgrows_Its_Block_Raises_That_Blocks_Scale_Only()
    {
        var (e, s, g, _) = Matrix(5);
        var before = Decode(e, s, g);
        var s0 = (byte[])s.Clone();
        var delta = new float[Rows * Cols];
        int block = Array.FindIndex(s, b => BitPattern.DecodeF8E4M3(b) < 200), first = block * 16; // room to double
        float peak = Enumerable.Range(first, 16).Max(i => MathF.Abs(before[i]));
        for (int i = first; i < first + 16; i++)
        {
            delta[i] = before[i]; // double the whole block: every value needs twice the range
        }
        var r = Nvfp4.AddInPlace(e, s, g, Rows, Cols, delta);
        Assert.Equal(1, r.Rescaled);
        Assert.Equal(0, r.Clamped);
        for (int b = 0; b < s.Length; b++)
        {
            if (b == block)
            {
                Assert.True(BitPattern.DecodeF8E4M3(s[b]) > BitPattern.DecodeF8E4M3(s0[b]));
                Assert.True(BitPattern.DecodeF8E4M3(s[b]) * g * 6 >= 2 * peak);
            }
            else
            {
                Assert.Equal(s0[b], s[b]);
            }
        }
        var after = Decode(e, s, g);
        for (int i = first; i < first + 16; i++)
        {
            float step = BitPattern.DecodeF8E4M3(s[block]) * g;
            float best = Enumerable.Range(0, 16).Select(c => BitPattern.DecodeFp4((byte)c) * step).Min(v => MathF.Abs(v - 2 * before[i]));
            Assert.True(MathF.Abs(after[i] - 2 * before[i]) <= best + 1e-7f);
        }
    }

    [Fact]
    public void A_Block_At_The_Top_Scale_Clamps_Instead_Of_Overflowing()
    {
        var (e, s, g, _) = Matrix(6);
        // The tensor scale puts the largest block scale at E4M3's top, 448.
        int block = Array.FindIndex(s, b => b == 0x7E);
        Assert.True(block >= 0);
        var before = Decode(e, s, g);
        var delta = new float[Rows * Cols];
        int top = Enumerable.Range(block * 16, 16).MaxBy(i => MathF.Abs(before[i]));
        delta[top] = before[top]; // twice the largest value the tensor can hold
        var r = Nvfp4.AddInPlace(e, s, g, Rows, Cols, delta);
        Assert.Equal(0x7E, s[block]);
        Assert.Equal(1, r.Clamped);
        var after = Decode(e, s, g);
        Assert.Equal(before[top], after[top]); // already at the top: stays there
    }

    [Fact]
    public void The_Wrong_Sizes_Are_Refused()
    {
        var (e, s, g, _) = Matrix(7);
        Assert.Throws<SafetensorsException>(() => Nvfp4.AddInPlace(e, s, g, Rows, Cols, new float[Rows * Cols - 1]));
        Assert.Throws<SafetensorsException>(() => Nvfp4.AddInPlace(e, s.AsSpan(1).ToArray(), g, Rows, Cols, new float[Rows * Cols]));
        Assert.Throws<SafetensorsException>(() => Nvfp4.AddInPlace(e, s, 0f, Rows, Cols, new float[Rows * Cols]));
    }

    [Theory]
    [InlineData(1, 16)]
    [InlineData(64, 48)]
    [InlineData(65, 32)]
    [InlineData(1000, 256)]
    public void Several_Threads_Quantise_To_The_Same_Bits(int rows, int cols)
    {
        var random = new Random(rows);
        var values = Enumerable.Range(0, rows * cols).Select(i => (float)(random.NextDouble() - 0.5) * (i % 7 == 0 ? 0.01f : 1f)).ToArray();
        values[^1] = -0.9f;   // the peak, in the last part
        var one = Nvfp4.Quantize(values, rows, cols);
        var many = Nvfp4.QuantizeParallel(values, rows, cols, new ParallelOptions { MaxDegreeOfParallelism = 4 });
        Assert.Equal((one.Global, one.ScaleCols), (many.Global, many.ScaleCols));
        Assert.Equal(one.Scales, many.Scales);
        Assert.Equal(one.Elements, many.Elements);
    }
}
