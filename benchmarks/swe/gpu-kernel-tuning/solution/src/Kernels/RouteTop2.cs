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
    public const int Span = 64;

    private const int Levels = 5;           // 32 lanes merge pairwise in 5 levels
    private const int TwoLaunchSegments = 61;

    /// <summary>The two best seen so far, best first.</summary>
    private struct Pair
    {
        public F32 V1, V2;
        public I32 I1, I2;
    }

    private static Pair Empty()
    {
        Pair p;
        p.V1 = float.NegativeInfinity;
        p.V2 = float.NegativeInfinity;
        p.I1 = -1;
        p.I2 = -1;
        return p;
    }

    private static Mask Better(F32 v, I32 i, F32 w, I32 k) => (v > w) | ((v == w) & (i < k));

    /// <summary>The two best of two sorted pairs, without a branch.</summary>
    private static Pair Merge(Pair a, Pair b)
    {
        Mask aFirst = Better(a.V1, a.I1, b.V1, b.I1);
        // The runner-up is the better of the winner's second and the loser's first.
        F32 cv = F32.Select(aFirst, a.V2, a.V1);
        I32 ci = I32.Select(aFirst, a.I2, a.I1);
        F32 dv = F32.Select(aFirst, b.V1, b.V2);
        I32 di = I32.Select(aFirst, b.I1, b.I2);
        Mask cFirst = Better(cv, ci, dv, di);
        Pair p;
        p.V1 = F32.Select(aFirst, a.V1, b.V1);
        p.I1 = I32.Select(aFirst, a.I1, b.I1);
        p.V2 = F32.Select(cFirst, cv, dv);
        p.I2 = I32.Select(cFirst, ci, di);
        return p;
    }

    private static Pair LoadPair(ThreadCtx t, int slot)
    {
        Pair p;
        p.V1 = F32.LoadShared(t, slot);
        p.I1 = I32.LoadShared(t, WarpSize + slot);
        p.V2 = F32.LoadShared(t, 2 * WarpSize + slot);
        p.I2 = I32.LoadShared(t, 3 * WarpSize + slot);
        return p;
    }

    private static void StorePair(ThreadCtx t, int slot, Pair p)
    {
        F32.StoreShared(t, slot, p.V1);
        I32.StoreShared(t, WarpSize + slot, p.I1);
        F32.StoreShared(t, 2 * WarpSize + slot, p.V2);
        I32.StoreShared(t, 3 * WarpSize + slot, p.I2);
    }

    private static void StoreResult(ThreadCtx t, GlobalBuffer result, Pair p)
    {
        F32.Store(t, result, 0, p.V1);
        F32.Store(t, result, 1, p.I1.ToF32());
        F32.Store(t, result, 2, p.V2);
        F32.Store(t, result, 3, p.I2.ToF32());
    }

    public static void Run(Device dev, GlobalBuffer scores, GlobalBuffer result, int n)
    {
        int segments = (n + SegmentWords - 1) / SegmentWords;
        int blocks = segments >= TwoLaunchSegments ? Processors : 1;
        GlobalBuffer? scratch = blocks == 1 ? null : dev.Alloc(blocks * 4);

        // Phase 0: every lane scans its own column of the block's segments.
        // Phases 1..5: the 32 lanes merge pairwise; lane 0 writes the block's pair.
        dev.Launch(blocks, WarpSize, 4 * WarpSize, 1 + Levels, t =>
        {
            int lane = t.Index;
            if (t.Phase == 0)
            {
                int first = (int)((long)segments * t.Block / blocks);
                int end = (int)((long)segments * (t.Block + 1) / blocks);
                Pair p = Empty();
                for (int seg = first; seg < end; seg++)
                {
                    int j = seg * SegmentWords + lane;
                    if (j >= n)
                    {
                        t.Idle();
                        continue;
                    }
                    F32 v = F32.Load(t, scores, j);
                    Mask beatsFirst = v > p.V1;
                    Mask beatsSecond = v > p.V2;
                    p.V2 = F32.Select(beatsFirst, p.V1, F32.Select(beatsSecond, v, p.V2));
                    p.I2 = I32.Select(beatsFirst, p.I1, I32.Select(beatsSecond, j, p.I2));
                    p.V1 = F32.Select(beatsFirst, v, p.V1);
                    p.I1 = I32.Select(beatsFirst, j, p.I1);
                }
                StorePair(t, lane, p);
                return;
            }
            int half = 1 << (t.Phase - 1);
            if (lane % (2 * half) != 0) return;
            Pair merged = Merge(LoadPair(t, lane), LoadPair(t, lane + half));
            if (t.Phase < Levels)
            {
                StorePair(t, lane, merged);
            }
            else if (scratch is null)
            {
                StoreResult(t, result, merged);
            }
            else
            {
                // Indices stay integers until the last launch.
                F32.Store(t, scratch, t.Block * 4, merged.V1);
                I32.Store(t, scratch, t.Block * 4 + 1, merged.I1);
                F32.Store(t, scratch, t.Block * 4 + 2, merged.V2);
                I32.Store(t, scratch, t.Block * 4 + 3, merged.I2);
            }
        });
        if (scratch is null) return;

        // The blocks' pairs: gathered in one step, merged by one lane.
        int words = blocks * 4;
        dev.Launch(1, words, words, 2, t =>
        {
            if (t.Phase == 0)
            {
                I32.StoreShared(t, t.Index, I32.Load(t, scratch, t.Index));
                return;
            }
            if (t.Index != 0) return;
            Pair p = Empty();
            for (int b = 0; b < blocks; b++)
            {
                Pair q;
                q.V1 = F32.LoadShared(t, b * 4);
                q.I1 = I32.LoadShared(t, b * 4 + 1);
                q.V2 = F32.LoadShared(t, b * 4 + 2);
                q.I2 = I32.LoadShared(t, b * 4 + 3);
                p = Merge(p, q);
            }
            StoreResult(t, result, p);
        });
    }
}
