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
