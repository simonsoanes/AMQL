using System.Buffers;

namespace Amql.Merge;

/// <summary>What steps a LoRA's factors.</summary>
public enum LoraOptimizer
{
    /// <summary>Adam: a first and a second moment per element.</summary>
    Adam,

    /// <summary>Rowan (docs/rowan.md): a first moment per element, a second per row, and a Nesterov look-ahead.</summary>
    Rowan,
}

public static partial class LoraTrainer
{
    /// <summary>The row-norm floor of Rowan's trust cap, as the full trainer's.</summary>
    internal const double RowanFloor = 0.01;

    /// <summary>
    /// Rowan's step (docs/rowan.md, "The algorithm") on a factor of <paramref name="rows"/> rows held on the host: the
    /// full trainer's kernel (Amql.Train's CpuBackend.RowanStep, which a test holds it to) over arrays, with the
    /// gradient scaled by <paramref name="clip"/>. <paramref name="rowV"/> is the rows' second moment and
    /// <paramref name="rowW2"/> their sums of squares a step behind (<see cref="RowSquares"/> before the first).
    /// </summary>
    internal static void RowanStep(float[] p, float[] g, float[] m, float[] rowV, float[] rowW2, int rows, double lr, double clip,
        double beta1, double beta2, double bias1, double bias2, double eps, double trust, double weightDecay)
    {
        int cols = p.Length / rows;
        float b1 = (float)beta1, bc1 = (float)bias1, decay = (float)(1 - lr * weightDecay);
        double width = Math.Sqrt(cols);
        var u = ArrayPool<float>.Shared.Rent(cols);
        for (int j = 0; j < rows; j++)
        {
            int start = j * cols;
            double g2 = 0, u2 = 0;
            for (int c = 0; c < cols; c++)
            {
                float gi = (float)(g[start + c] * clip);
                float mi = b1 * m[start + c] + (1 - b1) * gi;
                float ui = (b1 * mi + (1 - b1) * gi) / bc1;
                m[start + c] = mi;
                u[c] = ui;
                g2 += (double)gi * gi;
                u2 += (double)ui * ui;
            }
            rowV[j] = (float)(beta2 * rowV[j] + (1 - beta2) * g2 / cols);
            double denom = Math.Sqrt(rowV[j] / bias2) + eps;
            double norm = Math.Sqrt(u2);
            double lambda = trust > 0 && norm > 0 ? Math.Min(1, trust * (Math.Sqrt(rowW2[j]) + RowanFloor * width) / (lr * norm / denom)) : 1;
            float s = denom > 0 ? (float)(lr * lambda / denom) : 0f;
            double squares = 0;
            for (int c = 0; c < cols; c++)
            {
                float old = p[start + c];
                squares += (double)old * old;
                p[start + c] = decay * old - s * u[c];
            }
            rowW2[j] = (float)squares;
        }
        ArrayPool<float>.Shared.Return(u);
    }

    internal static float[] RowSquares(float[] x, int rows)
    {
        int cols = x.Length / rows;
        return Enumerable.Range(0, rows).Select(j => (float)SumSq(x.AsSpan(j * cols, cols).ToArray())).ToArray();
    }
}
