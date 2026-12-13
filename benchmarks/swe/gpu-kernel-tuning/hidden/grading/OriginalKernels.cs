using static Gpu.Device;

namespace Gpu.Grading;

// The kernels as they were before the rewrite: the reference every output is compared with, bit for bit.

/// <summary>
/// y = scale * (W x) for a matrix of 4-bit weights.
///
/// weights: rows * WordsPerRow(cols) words. Column c of row r is the 4-bit code in bits
///          4*(c%8) .. 4*(c%8)+3 of word r*WordsPerRow(cols) + c/8; its weight is code - 8.
/// scales:  rows floats. x: cols floats. y: rows floats (written).
///
/// y[r] = scales[r] * sum, where sum starts at 0f and adds (float)(code - 8) * x[c]
/// for c = 0, 1, ... cols-1 in that order, in 32-bit float arithmetic.
/// </summary>
public static class OriginalPackedGemv
{
    public static int WordsPerRow(int cols) => (cols + 7) / 8;

    public static void Run(Device dev, GlobalBuffer weights, GlobalBuffer scales, GlobalBuffer x, GlobalBuffer y, int rows, int cols)
    {
        int wordsPerRow = WordsPerRow(cols);
        int blocks = (rows + WarpSize - 1) / WarpSize;
        dev.Launch(blocks, WarpSize, 0, 1, t =>
        {
            int row = t.Block * WarpSize + t.Index;
            if (row >= rows) return;
            F32 acc = 0f;
            for (int c = 0; c < cols; c++)
            {
                I32 word = I32.Load(t, weights, row * wordsPerRow + c / 8);
                I32 code = (word >> (4 * (c % 8))) & 15;
                F32 weight = (code - 8).ToF32();
                F32 xv = F32.Load(t, x, c);
                acc = acc + weight * xv;
            }
            F32 scale = F32.Load(t, scales, row);
            F32.Store(t, y, row, scale * acc);
        });
    }
}

/// <summary>
/// The router: the two best of n scores.
///
/// scores: n floats (finite). result: 4 floats (written):
///   result[0] the best score, result[1] its index, result[2] the second best score, result[3] its index.
/// "Better" means a greater score; of two scores that compare equal (==, so +0 and -0 are equal)
/// the one with the lower index is better. The scores are stored as they were read, bit for bit.
/// Indices are stored as floats. With n == 1 the second best is (-infinity, -1).
/// </summary>
public static class OriginalRouteTop2
{
    /// <summary>How many scores one thread of the first launch scans.</summary>
    public const int Span = 64;

    public static void Run(Device dev, GlobalBuffer scores, GlobalBuffer result, int n)
    {
        int parts = (n + Span - 1) / Span;
        GlobalBuffer scratch = dev.Alloc(parts * 4);

        // Each thread finds the two best of its own span.
        dev.Launch((parts + WarpSize - 1) / WarpSize, WarpSize, 0, 1, t =>
        {
            int part = t.Block * WarpSize + t.Index;
            if (part >= parts) return;
            F32 best = float.NegativeInfinity, second = float.NegativeInfinity;
            I32 bestIndex = -1, secondIndex = -1;
            int end = Math.Min(n, (part + 1) * Span);
            for (int j = part * Span; j < end; j++)
            {
                F32 v = F32.Load(t, scores, j);
                if (Mask.Branch(t, v > best))
                {
                    second = best;
                    secondIndex = bestIndex;
                    best = v;
                    bestIndex = j;
                }
                else if (Mask.Branch(t, v > second))
                {
                    second = v;
                    secondIndex = j;
                }
            }
            F32.Store(t, scratch, part * 4, best);
            F32.Store(t, scratch, part * 4 + 1, bestIndex.ToF32());
            F32.Store(t, scratch, part * 4 + 2, second);
            F32.Store(t, scratch, part * 4 + 3, secondIndex.ToF32());
        });

        // One thread merges the spans in order.
        dev.Launch(1, 1, 0, 1, t =>
        {
            F32 best = float.NegativeInfinity, second = float.NegativeInfinity;
            F32 bestIndex = -1f, secondIndex = -1f;
            for (int k = 0; k < parts * 2; k++)
            {
                F32 v = F32.Load(t, scratch, k * 2);
                F32 index = F32.Load(t, scratch, k * 2 + 1);
                if (Mask.Branch(t, v > best))
                {
                    second = best;
                    secondIndex = bestIndex;
                    best = v;
                    bestIndex = index;
                }
                else if (Mask.Branch(t, v > second))
                {
                    second = v;
                    secondIndex = index;
                }
            }
            F32.Store(t, result, 0, best);
            F32.Store(t, result, 1, bestIndex);
            F32.Store(t, result, 2, second);
            F32.Store(t, result, 3, secondIndex);
        });
    }
}

/// <summary>
/// A dot product summed in chunks.
///
/// a, b: n floats. result: 1 float (written).
/// The elements are cut into chunks of <see cref="Chunk"/> (the last one may be shorter).
/// A chunk's partial sum starts at 0f and adds a[i] * b[i] for its i in ascending order.
/// result[0] starts at 0f and adds the partial sums in chunk order. All in 32-bit float arithmetic.
/// </summary>
public static class OriginalChunkedDot
{
    public const int Chunk = 48;

    public static void Run(Device dev, GlobalBuffer a, GlobalBuffer b, GlobalBuffer result, int n)
    {
        int chunks = (n + Chunk - 1) / Chunk;
        GlobalBuffer partials = dev.Alloc(chunks);

        // One thread per chunk.
        dev.Launch((chunks + WarpSize - 1) / WarpSize, WarpSize, 0, 1, t =>
        {
            int chunk = t.Block * WarpSize + t.Index;
            if (chunk >= chunks) return;
            F32 acc = 0f;
            int end = Math.Min(n, (chunk + 1) * Chunk);
            for (int i = chunk * Chunk; i < end; i++)
            {
                F32 av = F32.Load(t, a, i);
                F32 bv = F32.Load(t, b, i);
                acc = acc + av * bv;
            }
            F32.Store(t, partials, chunk, acc);
        });

        // One thread adds the partial sums in order.
        dev.Launch(1, 1, 0, 1, t =>
        {
            F32 total = 0f;
            for (int chunk = 0; chunk < chunks; chunk++)
            {
                total = total + F32.Load(t, partials, chunk);
            }
            F32.Store(t, result, 0, total);
        });
    }
}
