using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>
/// The requests a data-parallel head sends a replica (docs/training.md, "Data-parallel"), each answered by exactly one
/// <see cref="Ok"/> or <see cref="Error"/> over the same channel tensor-parallel training uses (TpTrainChannel). Weights,
/// gradients and deltas travel as ranges of the <em>flat</em> vector of the trained weights: every trained weight's
/// values, one weight after another, in the model's order of trained weights (<see cref="FlatView"/>), so a message
/// carries pieces of several small weights or one piece of a large one.
/// </summary>
internal enum ReplicaOp : byte
{
    /// <summary>The replica's trained weights, in order (<see cref="ReplicaParam"/>[] back).</summary>
    Params = 1,

    /// <summary>A range of the flat masters in (<see cref="RangeHeader"/>, f32): the replica's weights, and under local SGD
    /// also its copy of the base.</summary>
    SetWeights = 2,

    /// <summary>One step's share of sequences in (<see cref="ReplicaSequences"/>): queued for the next Compute or Round.</summary>
    Queue = 3,

    /// <summary>With its own data: the next steps' shares taken from it and queued (<see cref="PrepareHeader"/> in,
    /// <see cref="PrepareReply"/> back).</summary>
    Prepare = 4,

    /// <summary>The queued share's gradients at a weight a target (<see cref="ComputeHeader"/> in, <see cref="ComputeReply"/> back).</summary>
    Compute = 5,

    /// <summary>A range of the flat gradients out (<see cref="RangeHeader"/>; f32 or bf16).</summary>
    GetGrads = 6,

    /// <summary>Local SGD: the queued steps taken, each a whole optimiser step (<see cref="RoundHeader"/> in, <see cref="RoundReply"/> back).</summary>
    Round = 7,

    /// <summary>Local SGD: a range of the flat delta (replica − base) out (<see cref="RangeHeader"/>; f32 or bf16).</summary>
    GetDelta = 8,

    /// <summary>Local SGD: a range of the replica's optimizer state as a file's bytes out (<see cref="StateHeader"/>).</summary>
    GetState = 9,

    /// <summary>Local SGD: a range of an optimizer state file's bytes in (<see cref="StateHeader"/>); the last one restores it.</summary>
    SetState = 10,

    /// <summary>With its own data: where to continue in it (<see cref="DataParallelCursor"/>).</summary>
    SetCursor = 11,

    Release = 12,

    /// <summary>A range of the flat values the forward pass reads out (<see cref="RangeHeader"/>, f32): the rounded
    /// codes of an NVFP4-aware weight. For checks.</summary>
    GetValues = 13,

    /// <summary>A range of one native NVFP4 unit's gradient out (<see cref="UnitHeader"/>; f32 or bf16): a unit the
    /// replica's share reached (<see cref="ComputeReply.Reached"/>).</summary>
    GetUnitGrads = 14,

    /// <summary>A range of one native NVFP4 unit's codes in (<see cref="UnitHeader"/>, bytes in float slots): the unit
    /// as the head's step left it; the last range uploads it.</summary>
    SetCodes = 15,

    /// <summary>A range of one native NVFP4 unit's codes out (<see cref="UnitHeader"/>). For checks.</summary>
    GetCodes = 16,

    /// <summary>Streamed replica: a range of a trained weight's gradient (<see cref="ParamHeader"/>; f32 or bf16).</summary>
    GetParamGrads = 17,

    /// <summary>Streamed replica: a range of a trained weight's new weight part, f32 exact (<see cref="ParamHeader"/>);
    /// kept until the weight is whole, then the replica's stream takes it.</summary>
    SetWeightPart = 18,

    Ok = 100,
    Error = 101,
}

/// <summary>A trained weight of a replica: its key, its elements, whether it trains against NVFP4 codes, and whether it
/// is held natively as codes (<c>--nvfp4 native</c>) with its units' first rows.</summary>
internal sealed class ReplicaParam
{
    public string Key { get; set; } = "";
    public long Elements { get; set; }
    public bool Nvfp4 { get; set; }
    public bool Native { get; set; }
    public int[]? Units { get; set; }

    public static ReplicaParam Of(Parameter p) => new()
    {
        Key = p.Key, Elements = p.Elements, Nvfp4 = p.Master is not null, Native = p.Native is not null,
        Units = p.Native?.Units.Select(u => u.FirstRow).ToArray(),
    };

    public string Describe() => $"{Key} {Elements}{(Nvfp4 ? " nvfp4" : "")}{(Native ? $" native [{string.Join(",", Units ?? [])}]" : "")}";
}

/// <summary>A range of one native NVFP4 unit (<see cref="ReplicaOp.GetUnitGrads"/>: elements of its gradient;
/// <see cref="ReplicaOp.SetCodes"/>, <see cref="ReplicaOp.GetCodes"/>: bytes of its codes).</summary>
internal sealed class UnitHeader
{
    /// <summary>The weight's index among the trained weights, and the unit's among its units.</summary>
    public int Index { get; set; }
    public int Unit { get; set; }
    public long Offset { get; set; }
    public int Count { get; set; }
    public bool Bf16 { get; set; }
}

internal sealed class RangeHeader
{
    public long Offset { get; set; }
    public int Count { get; set; }

    /// <summary>The payload is bf16, two to a float's slot (gradients and deltas only).</summary>
    public bool Bf16 { get; set; }
}

internal sealed class ReplicaSequences
{
    public int Step { get; set; }
    public int Count { get; set; }

    /// <summary>Where this message's values start in the share's encoding, and its whole length (a share larger than
    /// a message goes in several, in order).</summary>
    public int Offset { get; set; }
    public int Total { get; set; }
}

internal sealed class PrepareHeader
{
    public int FirstStep { get; set; }

    /// <summary>Sequences to take for each step, in order.</summary>
    public int[] Counts { get; set; } = [];
}

internal sealed class PrepareReply
{
    /// <summary>The learned targets of each prepared step's share.</summary>
    public int[] Targets { get; set; } = [];
    public int Epoch { get; set; }
    public int Cursor { get; set; }
}

internal sealed class ComputeHeader
{
    public int Step { get; set; }

    /// <summary>The weight of a target (1 / the whole step's targets), as float bits.</summary>
    public int Weight { get; set; }
}

internal sealed class ComputeReply
{
    /// <summary>Σ weight·loss over the share's targets, as double bits.</summary>
    public long Loss { get; set; }
    public int Targets { get; set; }
    public int Sequences { get; set; }
    public double Seconds { get; set; }

    /// <summary>Native NVFP4: the units the share's backward reached, as (trained weight's index, unit) pairs one after
    /// another, in order; null when the replica holds none.</summary>
    public int[]? Reached { get; set; }

    /// <summary>A streamed replica: the trained weights (by index) its share's backward reached.</summary>
    public int[]? Touched { get; set; }

    /// <summary>A streamed replica: bytes its stream read from and wrote to its disk tier since its last reply.</summary>
    public long DiskRead { get; set; }
    public long DiskWrite { get; set; }
}

/// <summary>A range of one trained weight (streamed replicas): its index, the range, the wire form.</summary>
internal sealed class ParamHeader
{
    public int Index { get; set; }
    public long Offset { get; set; }
    public int Count { get; set; }
    public bool Bf16 { get; set; }
}

internal sealed class RoundHeader
{
    public int FirstStep { get; set; }
    public int Steps { get; set; }
}

internal sealed class RoundReply
{
    /// <summary>Per step: the replica's mean loss over its own targets (double bits), its targets, the norm, the rate
    /// (double bits) and why it was skipped (null: applied).</summary>
    public long[] Losses { get; set; } = [];
    public int[] Targets { get; set; } = [];
    public int[] Sequences { get; set; } = [];
    public long[] Norms { get; set; } = [];
    public long[] Rates { get; set; } = [];
    public string?[] Skips { get; set; } = [];
    public double Seconds { get; set; }
}

internal sealed class StateHeader
{
    public long Offset { get; set; }
    public int Count { get; set; }

    /// <summary>The whole file's bytes (GetState's answer; SetState's request).</summary>
    public long Total { get; set; }

    /// <summary>SOAP-Muon's update count t of the replica (TrainState.SoapSteps), carried with its state.</summary>
    public int SoapSteps { get; set; }
}

/// <summary>
/// The flat vector of a model's trained weights (see <see cref="ReplicaOp"/>): where each weight starts, and the pieces
/// of a range. Both ends build it from their own models, and the head checks the replicas list the same weights.
/// </summary>
internal sealed class FlatView
{
    private readonly long[] _starts;

    /// <summary>The flat vector of <paramref name="trained"/>: a weight held natively as NVFP4 codes has no f32 values
    /// and takes no room in it (its units travel by <see cref="ReplicaOp.GetUnitGrads"/> and <see cref="ReplicaOp.SetCodes"/>).</summary>
    public static FlatView Of(IEnumerable<Parameter> trained) => new(trained.Select(p => p.Native is null ? p.Value.Length : 0L).ToList());

    public FlatView(IReadOnlyList<long> lengths)
    {
        _starts = new long[lengths.Count + 1];
        for (int i = 0; i < lengths.Count; i++)
        {
            _starts[i + 1] = _starts[i] + lengths[i];
        }
    }

    public long Total => _starts[^1];
    public int Count => _starts.Length - 1;
    public long Start(int index) => _starts[index];
    public long Length(int index) => _starts[index + 1] - _starts[index];

    /// <summary>
    /// The units of the wire: each trained weight whole, or in ranges of at most <paramref name="chunk"/> values when it is
    /// larger, never two weights in one range; so a receiver can finish a weight (sum it, step it, upload it) as soon as
    /// every replica has sent it. Weight index, flat start of the range, its length.
    /// </summary>
    public IEnumerable<(int Index, long At, int Count)> Units(int chunk)
    {
        for (int i = 0; i < Count; i++)
        {
            for (long at = _starts[i]; at < _starts[i + 1]; at += chunk)
            {
                yield return (i, at, (int)Math.Min(chunk, _starts[i + 1] - at));
            }
        }
    }

    /// <summary>The pieces of <c>[at, at + count)</c>: the weight, the offset in it, where the piece starts in the range,
    /// and its length, in order.</summary>
    public IEnumerable<(int Index, long Offset, int At, int Count)> Pieces(long at, int count)
    {
        if (at < 0 || count < 0 || at + count > Total)
        {
            throw new InvalidDataException($"a range [{at}, {at + count}) of a flat vector of {Total}");
        }
        int i = Array.BinarySearch(_starts, at);
        i = i >= 0 ? i : ~i - 1;
        long end = at + count;
        long position = at;
        while (position < end)
        {
            while (_starts[i + 1] <= position)
            {
                i++;   // an empty weight, or the end of the last one
            }
            long take = Math.Min(end, _starts[i + 1]) - position;
            yield return (i, position - _starts[i], (int)(position - at), (int)take);
            position += take;
        }
    }
}

/// <summary>The payload encodings of the data-parallel wire.</summary>
internal static class ReplicaCodec
{
    /// <summary>f32 to bf16, round to nearest even (a NaN stays a NaN).</summary>
    public static ushort ToBf16(float x)
    {
        uint bits = BitConverter.SingleToUInt32Bits(x);
        if (float.IsNaN(x))
        {
            return (ushort)((bits >> 16) | 0x40);
        }
        bits += 0x7FFF + ((bits >> 16) & 1);
        return (ushort)(bits >> 16);
    }

    public static float FromBf16(ushort h) => BitConverter.UInt32BitsToSingle((uint)h << 16);

    /// <summary>Values as the wire carries them: themselves, or bf16 two to a slot (an odd count padded with zero).</summary>
    public static float[] Encode(ReadOnlySpan<float> values, bool bf16)
    {
        if (!bf16)
        {
            return values.ToArray();
        }
        var halves = new ushort[(values.Length + 1) & ~1];
        for (int i = 0; i < values.Length; i++)
        {
            halves[i] = ToBf16(values[i]);
        }
        return MemoryMarshal.Cast<ushort, float>(halves).ToArray();
    }

    /// <summary>The <paramref name="count"/> values of a payload <see cref="Encode"/> made.</summary>
    public static float[] Decode(float[] payload, int count, bool bf16)
    {
        if (!bf16)
        {
            if (payload.Length != count)
            {
                throw new InvalidDataException($"{payload.Length} values where {count} were due");
            }
            return payload;
        }
        if (payload.Length != (count + 1) / 2)
        {
            throw new InvalidDataException($"{payload.Length} bf16 slots for {count} values");
        }
        var halves = MemoryMarshal.Cast<float, ushort>(payload.AsSpan());
        var result = new float[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = FromBf16(halves[i]);
        }
        return result;
    }

    /// <summary>Floats a payload of <paramref name="count"/> values takes.</summary>
    public static long Slots(long count, bool bf16) => bf16 ? (count + 1) / 2 : count;

    /// <summary>Sequences as int32 bit patterns in floats: per sequence its length, its tokens, then 0/1 per token learned.</summary>
    public static float[] EncodeSequences(IReadOnlyList<TrainSequence> sequences)
    {
        var ints = new List<int>();
        foreach (var s in sequences)
        {
            ints.Add(s.Tokens.Length);
            ints.AddRange(s.Tokens);
            ints.AddRange(s.Learn.Select(l => l ? 1 : 0));
        }
        return MemoryMarshal.Cast<int, float>(CollectionsMarshal.AsSpan(ints)).ToArray();
    }

    public static List<TrainSequence> DecodeSequences(float[] payload, int count)
    {
        var ints = MemoryMarshal.Cast<float, int>(payload.AsSpan());
        var result = new List<TrainSequence>(count);
        int at = 0;
        for (int s = 0; s < count; s++)
        {
            int length = at < ints.Length ? ints[at++] : -1;
            if (length < 0 || at + 2L * length > ints.Length)
            {
                throw new InvalidDataException($"sequence {s} of {count} runs past its payload of {ints.Length} values");
            }
            var tokens = ints.Slice(at, length).ToArray();
            at += length;
            var learn = new bool[length];
            for (int t = 0; t < length; t++)
            {
                learn[t] = ints[at + t] != 0;
            }
            at += length;
            result.Add(new TrainSequence(tokens, learn));
        }
        if (at != ints.Length)
        {
            throw new InvalidDataException($"{ints.Length - at} values left after {count} sequences");
        }
        return result;
    }

    /// <summary>Bytes in float slots (padded to a multiple of 4).</summary>
    public static float[] EncodeBytes(ReadOnlySpan<byte> bytes)
    {
        var padded = new byte[(bytes.Length + 3) & ~3];
        bytes.CopyTo(padded);
        return MemoryMarshal.Cast<byte, float>(padded).ToArray();
    }

    public static byte[] DecodeBytes(float[] payload, int count)
    {
        var bytes = MemoryMarshal.AsBytes(payload.AsSpan());
        if (count < 0 || count > bytes.Length || bytes.Length - count >= 4)
        {
            throw new InvalidDataException($"{bytes.Length} payload bytes for {count}");
        }
        return bytes[..count].ToArray();
    }
}

/// <summary>The data-parallel split of a step (docs/training.md, "Data-parallel").</summary>
public static class DataParallelAllocation
{
    /// <summary>
    /// <paramref name="sequences"/> shared among replicas in proportion to <paramref name="weights"/> (the head first) by
    /// the largest remainder: each gets the floor of its quota, and the sequences left go one each to the largest
    /// fractions, ties to the lower node. A function of the numbers alone, so the same seed gives the same assignment.
    /// </summary>
    public static int[] Split(int sequences, IReadOnlyList<double> weights)
    {
        if (weights.Count == 0 || weights.Any(w => !(w >= 0) || !double.IsFinite(w)) || !(weights.Sum() > 0))
        {
            throw new ArgumentException($"capacities {string.Join(", ", weights)}: each 0 or more, not all 0");
        }
        double total = weights.Sum();
        var counts = new int[weights.Count];
        var fractions = new double[weights.Count];
        int given = 0;
        for (int r = 0; r < weights.Count; r++)
        {
            double quota = sequences * weights[r] / total;
            counts[r] = (int)Math.Floor(quota);
            fractions[r] = quota - counts[r];
            given += counts[r];
        }
        foreach (int r in Enumerable.Range(0, weights.Count).OrderByDescending(r => fractions[r]).ThenBy(r => r).Take(sequences - given))
        {
            counts[r]++;
        }
        return counts;
    }

    /// <summary>The targets a sequence gives when trained at <paramref name="seqLen"/> (as <see cref="Trainer.BatchOf"/>
    /// cuts it: the positions before min(seqLen, length − 1) whose next token is learned), whatever batch it is in.</summary>
    public static int TargetsOf(TrainSequence s, int seqLen)
    {
        int n = Math.Min(seqLen, s.Tokens.Length - 1);
        int count = 0;
        for (int t = 0; t < n; t++)
        {
            if (s.Learn[t + 1])
            {
                count++;
            }
        }
        return count;
    }

    /// <summary>A share of sequences as micro-batches of at most <paramref name="batch"/>, in order.</summary>
    public static List<TokenBatch> Batches(IReadOnlyList<TrainSequence> share, int batch, int seqLen)
    {
        var result = new List<TokenBatch>();
        for (int i = 0; i < share.Count; i += batch)
        {
            result.Add(Trainer.BatchOf(share, Enumerable.Range(i, Math.Min(batch, share.Count - i)), seqLen));
        }
        return result;
    }
}
