namespace Amql.Train.Block;

/// <summary>
/// Where a block drafter's producer stands in its data, so a resumed run carries on the walk instead of starting it
/// over: <see cref="Records"/> counts every record taken from the data (made into a sequence or left out), and each
/// sequence carries the index of the record it came from (<see cref="BlockSequence.Record"/>). A run's save keeps the
/// index of the oldest record whose sequence the stream still held (those are made again), and a resume passes over
/// that many records (<see cref="Skip"/>) before making anything. Each record's randomness (its anchors, a sampled
/// reply) comes from <see cref="RecordRandom"/>, seeded by the record's index, so a record made again makes the same
/// sequence.
/// </summary>
public sealed class BlockProducerCursor
{
    /// <summary>Records taken from the data so far, made into sequences or left out.</summary>
    public long Records { get; set; }

    /// <summary>Records to pass over before making anything: a resumed run's place in the data.</summary>
    public long Skip { get; set; }

    /// <summary>The random source for the record at <paramref name="record"/>, from the producer's seed alone
    /// (SplitMix64, so it is the same in every process).</summary>
    public static Random RecordRandom(int seed, long record)
    {
        ulong z = unchecked((ulong)(uint)seed * 0x9E3779B97F4A7C15UL + (ulong)record + 0x632BE59BD9B4E019UL);
        z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL);
        z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL);
        z ^= z >> 31;
        return new Random(unchecked((int)z ^ (int)(z >> 32)));
    }
}
