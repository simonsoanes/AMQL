namespace Amql.MicroModel.Runtimes;

/// <summary>
/// SplitMix64: a small, portable, seedable generator. Used instead of <see cref="Random"/> so a
/// micromodel's initial weights and replay sampling are the same on every runtime version and on
/// the GPU (whose kernels compute <see cref="ReplayIndex"/> with the same 64-bit arithmetic).
/// </summary>
public struct DeterministicRandom
{
    private ulong _state;

    public DeterministicRandom(ulong seed) => _state = seed;

    public ulong NextUInt64()
    {
        _state += 0x9E3779B97F4A7C15UL;
        return Mix(_state);
    }

    /// <summary>A double in [0, 1).</summary>
    public double NextDouble() => (NextUInt64() >> 11) * (1.0 / (1UL << 53));

    /// <summary>The SplitMix64 finaliser.</summary>
    public static ulong Mix(ulong z)
    {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }

    /// <summary>
    /// Which replay slot row <paramref name="row"/> of training step <paramref name="step"/> samples,
    /// counter-based so the CPU and the GPU draw the same minibatch: amql_micro.cu's <c>mm_replay_index</c>
    /// is the same function.
    /// </summary>
    public static int ReplayIndex(ulong seed, long step, int row, int count)
    {
        ulong h = Mix(seed ^ Mix(((ulong)step << 20) + (ulong)row + 0x9E3779B97F4A7C15UL));
        return (int)(h % (ulong)count);
    }
}
