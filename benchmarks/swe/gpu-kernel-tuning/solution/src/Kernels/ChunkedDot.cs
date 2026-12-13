using static Gpu.Device;

namespace Gpu.Kernels;

/// <summary>
/// A dot product summed in chunks.
///
/// a, b: n floats. result: 1 float (written).
/// The elements are cut into chunks of <see cref="Chunk"/> (the last one may be shorter).
/// A chunk's partial sum starts at 0f and adds a[i] * b[i] for its i in ascending order.
/// result[0] starts at 0f and adds the partial sums in chunk order. All in 32-bit float arithmetic.
/// </summary>
public static class ChunkedDot
{
    public const int Chunk = 48;

    // A tile is 32 chunks: one chunk for each lane. It is 48 whole segments of a and b.
    private const int TileElements = WarpSize * Chunk;
    private const int TileSteps = TileElements / SegmentWords;
    private const int Stride = Chunk + 1;                       // odd: chunk g, element k at g*49 + k
    private const int TileWords = WarpSize * Stride;
    // The last launch folds this many partial sums a round; one more word carries the sum.
    private const int FoldWords = MaxSharedWords - SegmentWords;

    public static void Run(Device dev, GlobalBuffer a, GlobalBuffer b, GlobalBuffer result, int n)
    {
        int chunks = (n + Chunk - 1) / Chunk;
        int tiles = (n + TileElements - 1) / TileElements;

        if (tiles == 1)
        {
            // Small: one launch. Stage, sum the chunks, then lane 0 folds the partial sums.
            dev.Launch(1, WarpSize, TileWords + WarpSize, 3, t =>
            {
                if (t.Phase == 0) Stage(t, a, b, 0, n);
                else if (t.Phase == 1)
                {
                    if (t.Index < chunks) F32.StoreShared(t, TileWords + t.Index, SumChunk(t, 0, n));
                }
                else if (t.Index == 0)
                {
                    F32 total = 0f;
                    for (int g = 0; g < chunks; g++) total = total + F32.LoadShared(t, TileWords + g);
                    F32.Store(t, result, 0, total);
                }
            });
            return;
        }

        GlobalBuffer partials = dev.Alloc(chunks);
        int blocks = Math.Min(Processors, tiles);
        int mostTiles = (tiles + blocks - 1) / blocks;
        dev.Launch(blocks, WarpSize, TileWords, 2 * mostTiles, t =>
        {
            int tile = (int)((long)tiles * t.Block / blocks) + t.Phase / 2;
            if (tile >= (int)((long)tiles * (t.Block + 1) / blocks)) return;
            if (t.Phase % 2 == 0)
            {
                Stage(t, a, b, tile, n);
            }
            else if (tile * WarpSize + t.Index < chunks)
            {
                F32.Store(t, partials, tile * WarpSize + t.Index, SumChunk(t, tile, n));
            }
        });

        int rounds = (chunks + FoldWords - 1) / FoldWords;
        dev.Launch(1, WarpSize, MaxSharedWords, 2 * rounds, t =>
        {
            int first = t.Phase / 2 * FoldWords;
            int count = Math.Min(FoldWords, chunks - first);
            if (t.Phase % 2 == 0)
            {
                for (int j = t.Index; j < count; j += WarpSize)
                {
                    F32.StoreShared(t, j, F32.Load(t, partials, first + j));
                }
                return;
            }
            if (t.Index != 0) return;
            F32 total = first == 0 ? 0f : F32.LoadShared(t, FoldWords);
            for (int j = 0; j < count; j++) total = total + F32.LoadShared(t, j);
            if (first + count == chunks) F32.Store(t, result, 0, total);
            else F32.StoreShared(t, FoldWords, total);
        });
    }

    /// <summary>The products of one tile, read a segment a step, laid out a chunk to a padded row.</summary>
    private static void Stage(ThreadCtx t, GlobalBuffer a, GlobalBuffer b, int tile, int n)
    {
        for (int s = 0; s < TileSteps; s++)
        {
            int local = s * SegmentWords + t.Index;
            int i = tile * TileElements + local;
            if (i >= n) return;
            F32 product = F32.Load(t, a, i) * F32.Load(t, b, i);
            F32.StoreShared(t, local / Chunk * Stride + local % Chunk, product);
        }
    }

    /// <summary>One lane's chunk, summed in order. The lanes stay in step for what follows.</summary>
    private static F32 SumChunk(ThreadCtx t, int tile, int n)
    {
        int chunk = tile * WarpSize + t.Index;
        F32 acc = 0f;
        int length = Math.Min(Chunk, n - chunk * Chunk);
        for (int k = 0; k < length; k++) acc = acc + F32.LoadShared(t, t.Index * Stride + k);
        for (int k = length; k < Chunk; k++) t.Idle();
        return acc;
    }
}
