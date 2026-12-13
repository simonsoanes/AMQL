using static Gpu.Device;

namespace Gpu.Kernels;

/// <summary>
/// The router: the two best of n scores.
///
/// scores: n floats (finite). result: 4 floats (written):
///   result[0] the best score, result[1] its index, result[2] the second best score, result[3] its index.
/// "Better" means a greater score; of two scores that compare equal (==, so +0 and -0 are equal)
/// the one with the lower index is better. The scores are stored as they were read, bit for bit.
/// Indices are stored as floats. With n == 1 the second best is (-infinity, -1).
/// </summary>
public static class RouteTop2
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
