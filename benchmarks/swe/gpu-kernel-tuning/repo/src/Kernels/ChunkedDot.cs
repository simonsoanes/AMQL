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
