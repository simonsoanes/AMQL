using static Gpu.Device;

namespace Gpu.Kernels;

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
public static class PackedGemv
{
    // The widest column tile, in packed words: 8 words of x per packed word, 32 padded rows
    // and 32 carried sums must fit in the block's shared memory (8*49 + 32*49 + 32 = 1992).
    private const int MaxTileWords = 49;

    public static int WordsPerRow(int cols) => (cols + 7) / 8;

    public static void Run(Device dev, GlobalBuffer weights, GlobalBuffer scales, GlobalBuffer x, GlobalBuffer y, int rows, int cols)
    {
        int wordsPerRow = WordsPerRow(cols);
        int colTiles = (wordsPerRow + MaxTileWords - 1) / MaxTileWords;
        int tileWords = (wordsPerRow + colTiles - 1) / colTiles;
        int stride = tileWords | 1;                 // odd: 32 rows side by side fall in 32 banks
        int xBase = 0;
        int wBase = tileWords * 8;
        int accBase = wBase + WarpSize * stride;
        int sharedWords = accBase + (colTiles > 1 ? WarpSize : 0);

        int blocks = Math.Min(Processors, rows);
        int mostRows = (rows + blocks - 1) / blocks;
        int phases = 2 * ((mostRows + WarpSize - 1) / WarpSize) * colTiles;

        dev.Launch(blocks, WarpSize, sharedWords, phases, t =>
        {
            int lane = t.Index;
            int blockFirst = (int)((long)rows * t.Block / blocks);
            int blockEnd = (int)((long)rows * (t.Block + 1) / blocks);
            int round = t.Phase / 2;
            int rowTile = round / colTiles, colTile = round % colTiles;
            int r0 = blockFirst + rowTile * WarpSize;
            if (r0 >= blockEnd) return;
            int r1 = Math.Min(blockEnd, r0 + WarpSize);
            int j0 = colTile * tileWords;
            int j1 = Math.Min(wordsPerRow, j0 + tileWords);
            int c0 = j0 * 8;
            int c1 = Math.Min(cols, j1 * 8);

            if (t.Phase % 2 == 0)
            {
                // Stage this tile of x, one segment a step.
                if (colTiles > 1 || rowTile == 0)
                {
                    for (int seg = c0 / SegmentWords; seg <= (c1 - 1) / SegmentWords; seg++)
                    {
                        int c = seg * SegmentWords + lane;
                        if (c >= c0 && c < c1)
                        {
                            F32.StoreShared(t, xBase + c - c0, F32.Load(t, x, c));
                        }
                        else
                        {
                            t.Idle();
                            t.Idle();
                        }
                    }
                }
                // Stage the packed words of the tile, each segment of global memory once.
                int lastSeg = -1;
                for (int r = r0; r < r1; r++)
                {
                    int lo = r * wordsPerRow + j0, hi = r * wordsPerRow + j1;
                    for (int seg = Math.Max(lo / SegmentWords, lastSeg + 1); seg <= (hi - 1) / SegmentWords; seg++)
                    {
                        lastSeg = seg;
                        int address = seg * SegmentWords + lane;
                        int row = address / wordsPerRow, j = address % wordsPerRow;
                        if (row >= r0 && row < r1 && j >= j0 && j < j1)
                        {
                            I32.StoreShared(t, wBase + (row - r0) * stride + (j - j0), I32.Load(t, weights, address));
                        }
                        else
                        {
                            t.Idle();
                            t.Idle();
                        }
                    }
                }
            }
            else
            {
                int row = r0 + lane;
                if (row >= r1) return;
                F32 acc = colTile == 0 ? 0f : F32.LoadShared(t, accBase + lane);
                for (int j = j0; j < j1; j++)
                {
                    I32 word = I32.LoadShared(t, wBase + lane * stride + (j - j0));
                    for (int k = 0; k < 8; k++)
                    {
                        int c = j * 8 + k;
                        if (c >= cols) break;
                        F32 weight = (((word >> (4 * k)) & 15) - 8).ToF32();
                        acc = acc + weight * F32.LoadShared(t, xBase + c - c0);
                    }
                }
                if (colTile == colTiles - 1)
                {
                    F32.Store(t, y, row, F32.Load(t, scales, row) * acc);
                }
                else
                {
                    F32.StoreShared(t, accBase + lane, acc);
                }
            }
        });
    }
}
