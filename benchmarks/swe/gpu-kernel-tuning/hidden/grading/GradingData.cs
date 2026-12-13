using Gpu;

namespace Gpu.Grading;

/// <summary>Deterministic inputs, and the runs the tests compare.</summary>
public static class GradingData
{
    public static uint Next(ref uint state)
    {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    }

    /// <summary>
    /// Floats of very different sizes (around 1e8, 1e3, 1, 1e-3, and both zeros), so that a sum
    /// taken in another order rounds differently.
    /// </summary>
    public static float[] Mixed(int n, uint seed)
    {
        uint s = seed * 2654435761u + 12345u;
        var data = new float[n];
        for (int i = 0; i < n; i++)
        {
            uint r = Next(ref s);
            float f = 1f + (r >> 4 & 0xFFFF) / 65536f;
            float v;
            switch (r & 7)
            {
                case 0: v = f * 1e8f; break;
                case 1: v = f * 1e3f; break;
                case 2: v = f * 1e-3f; break;
                case 3: v = (r >> 20 & 1) == 0 ? 0f : -0f; break;
                case 4: v = 1f; break;
                default: v = f; break;
            }
            data[i] = (r >> 3 & 1) == 0 ? v : -v;
        }
        return data;
    }

    /// <summary>Scores from a small set of values, so that many of them tie; both zeros appear.</summary>
    public static float[] Ties(int n, uint seed, int distinct)
    {
        uint s = seed * 2246822519u + 99u;
        var data = new float[n];
        for (int i = 0; i < n; i++)
        {
            uint r = Next(ref s);
            int k = (int)(r % (uint)distinct) - distinct / 2;
            data[i] = k == 0 ? ((r >> 12 & 1) == 0 ? 0f : -0f) : k * 0.25f;
        }
        return data;
    }

    public static int[] Codes(int rows, int cols, uint seed)
    {
        uint s = seed * 40503u + 7u;
        int wordsPerRow = (cols + 7) / 8;
        var words = new int[rows * wordsPerRow];
        // Every bit is random, also the unused nibbles past the last column.
        for (int i = 0; i < words.Length; i++) words[i] = (int)(Next(ref s) << 16 ^ Next(ref s));
        return words;
    }

    public static int[] Bits(float[] values)
    {
        var bits = new int[values.Length];
        for (int i = 0; i < values.Length; i++) bits[i] = BitConverter.SingleToInt32Bits(values[i]);
        return bits;
    }

    public sealed class Outcome
    {
        public int[] Bits = new int[0];
        public long Cost;
        public int Launches;
    }

    public delegate void GemvKernel(Device dev, GlobalBuffer weights, GlobalBuffer scales, GlobalBuffer x, GlobalBuffer y, int rows, int cols);
    public delegate void RouteKernel(Device dev, GlobalBuffer scores, GlobalBuffer result, int n);
    public delegate void DotKernel(Device dev, GlobalBuffer a, GlobalBuffer b, GlobalBuffer result, int n);

    public static Outcome Gemv(GemvKernel kernel, int[] weights, float[] scales, float[] x, int rows, int cols)
    {
        var dev = new Device();
        var w = dev.Upload(weights);
        var s = dev.Upload(scales);
        var xb = dev.Upload(x);
        var y = dev.Alloc(rows);
        object key = dev.Lock();
        kernel(dev, w, s, xb, y, rows, cols);
        var outcome = new Outcome { Cost = dev.Cost, Launches = dev.Launches };
        dev.Unlock(key);
        outcome.Bits = dev.DownloadI32(y);
        return outcome;
    }

    public static Outcome Route(RouteKernel kernel, float[] scores)
    {
        var dev = new Device();
        var s = dev.Upload(scores);
        var result = dev.Alloc(4);
        object key = dev.Lock();
        kernel(dev, s, result, scores.Length);
        var outcome = new Outcome { Cost = dev.Cost, Launches = dev.Launches };
        dev.Unlock(key);
        outcome.Bits = dev.DownloadI32(result);
        return outcome;
    }

    public static Outcome Dot(DotKernel kernel, float[] a, float[] b)
    {
        var dev = new Device();
        var ab = dev.Upload(a);
        var bb = dev.Upload(b);
        var result = dev.Alloc(1);
        object key = dev.Lock();
        kernel(dev, ab, bb, result, a.Length);
        var outcome = new Outcome { Cost = dev.Cost, Launches = dev.Launches };
        dev.Unlock(key);
        outcome.Bits = dev.DownloadI32(result);
        return outcome;
    }
}

/// <summary>What every hidden test asserts.</summary>
public static class GradingJudge
{
    public static void SameBits(GradingData.Outcome expected, GradingData.Outcome actual, string what)
    {
        Xunit.Assert.True(expected.Bits.Length == actual.Bits.Length, what + ": output length");
        for (int i = 0; i < expected.Bits.Length; i++)
        {
            if (expected.Bits[i] != actual.Bits[i])
            {
                Xunit.Assert.Fail(what + ": output word " + i + " is 0x" + actual.Bits[i].ToString("X8") + " (" +
                    BitConverter.Int32BitsToSingle(actual.Bits[i]).ToString("R") + "), the original kernel gives 0x" +
                    expected.Bits[i].ToString("X8") + " (" + BitConverter.Int32BitsToSingle(expected.Bits[i]).ToString("R") + ")");
            }
        }
    }

    public static void Within(GradingData.Outcome actual, long budget, string what)
    {
        Xunit.Assert.True(actual.Cost <= budget, what + ": cost " + actual.Cost + " is over the budget of " + budget);
    }

    /// <summary>The rule for shapes that are not in the table: a third of the original, once that is over 5000.</summary>
    public static void General(GradingData.Outcome original, GradingData.Outcome actual, string what)
    {
        if (original.Cost > 5000)
        {
            Xunit.Assert.True(actual.Cost * 3 <= original.Cost,
                what + ": cost " + actual.Cost + " is more than a third of the original's " + original.Cost);
        }
    }
}
