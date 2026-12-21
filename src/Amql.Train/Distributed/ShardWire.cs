using System.Text.Json;
using Amql.Inference.Distributed;

namespace Amql.Train;

/// <summary>
/// The requests a training coordinator sends a worker, each answered by exactly one
/// <see cref="Ok"/> or <see cref="Error"/> (docs/tensor-parallel-training-review.md, "The wire").
/// </summary>
internal enum ShardOp : byte
{
    /// <summary>An operator's input rows in; the worker's partial out (<see cref="ForwardHeader"/>).</summary>
    Forward = 1,

    /// <summary>The partial's gradient in; the gradient on the input out (<see cref="OperatorHeader"/>).</summary>
    Backward = 2,

    /// <summary>A forward pass starts: rewind the replayed choices.</summary>
    BeginPass = 3,

    /// <summary>A forward pass has ended: drop every recorded operator not back-propagated.</summary>
    EndPass = 4,

    /// <summary>Record, replay or stop recording the discrete choices (experts) (<see cref="ChoicesHeader"/>).</summary>
    Choices = 5,

    ZeroGrads = 6,

    /// <summary>Σ g² over the node's trained weights (<see cref="SumHeader"/> back).</summary>
    SumSquares = 7,

    /// <summary>Clip (when asked) and one AdamW step on every trained weight (<see cref="ApplyHeader"/>).</summary>
    Apply = 8,

    /// <summary>The node's weights (<see cref="ShardParam"/>[] back).</summary>
    Params = 9,

    /// <summary>A range of one weight's values, gradient or moments out (<see cref="TensorHeader"/>).</summary>
    Get = 10,

    /// <summary>A range of one weight's values, gradient or moments in (<see cref="TensorHeader"/>).</summary>
    Set = 11,

    Release = 12,

    Ok = 100,
    Error = 101,
}

internal sealed class ForwardHeader
{
    public int Layer { get; set; }
    public bool Ffn { get; set; }
    public int Batch { get; set; }
    public int Seq { get; set; }
    public int Rows { get; set; }
    public int Cols { get; set; }

    /// <summary>The coordinator's tape records: keep this operator's tape for its backward.</summary>
    public bool Record { get; set; }

    /// <summary>Per input: whether the coordinator wants its gradient.</summary>
    public bool[] Wants { get; set; } = [];
}

internal sealed class OperatorHeader
{
    public int Layer { get; set; }
    public bool Ffn { get; set; }
}

/// <summary>A forward's answer: whether the worker kept a tape (its output wants a gradient).</summary>
internal sealed class ForwardReply
{
    public bool Needs { get; set; }
}

internal sealed class ChoicesHeader
{
    /// <summary><c>off</c>, <c>record</c> or <c>replay</c>.</summary>
    public string Mode { get; set; } = "off";
}

internal sealed class SumHeader
{
    /// <summary>The double's bits, so it crosses exactly.</summary>
    public long Bits { get; set; }
}

/// <summary>One optimiser step's numbers as the coordinator computed them, as float bits.</summary>
internal sealed class ApplyHeader
{
    public bool Clip { get; set; }
    public int Scale { get; set; }
    public int Lr { get; set; }
    public int Beta1 { get; set; }
    public int Beta2 { get; set; }
    public int Eps { get; set; }
    public int WeightDecay { get; set; }
    public int Bias1 { get; set; }
    public int Bias2 { get; set; }

    /// <summary>The run's seed and the step: native NVFP4 rounding draws from them.</summary>
    public int Seed { get; set; }
    public int Step { get; set; }

    public static int Of(float f) => BitConverter.SingleToInt32Bits(f);
    public static float At(int bits) => BitConverter.Int32BitsToSingle(bits);
}

/// <summary>A weight a node holds: its key, the shape it holds, and the slice of the stored tensor.</summary>
public sealed class ShardParam
{
    public string Key { get; set; } = "";
    public int Rows { get; set; }
    public int Cols { get; set; }
    public bool Trainable { get; set; }
    public long[] StoredShape { get; set; } = [];

    /// <summary>Null when the node holds the whole tensor.</summary>
    public bool? Columns { get; set; }
    public int Start { get; set; }
    public int Count { get; set; }

    /// <summary>Trained against its NVFP4 codes: <c>master</c> is the f32 weight the optimiser updates,
    /// <c>value</c> that rounded.</summary>
    public bool Nvfp4 { get; set; }

    /// <summary>Held as its NVFP4 codes (native): <c>master</c> and <c>value</c> are the weight decoded, and its
    /// moments and residual are packed bytes carried as floats (<see cref="NativeWire"/>).</summary>
    public bool Native { get; set; }

    /// <summary>Keeps f32 moments under a compact state format (<see cref="Parameter.FullMoments"/>).</summary>
    public bool FullMoments { get; set; }

    /// <summary>How many floats the node holds of <paramref name="what"/> under the run's moments and residual: the
    /// moments packed when compact (a weight below <see cref="ParameterSet.CompactMinimum"/> elements keeps f32 unless
    /// native), a native weight's residual its packed bytes (one unit: a native weight across nodes is never a stack).</summary>
    public long LengthOf(string what, StateFormat format, Nvfp4Residual residual)
    {
        long n = (long)Rows * Cols;
        return what switch
        {
            "m" or "v" when format != StateFormat.F32 && (Native || (n >= ParameterSet.CompactMinimum && !FullMoments)) => Nvfp4Codec.PackedFloats(format, n),
            "residual" => Native && Trainable ? (Nvfp4Unit.ResidualBytes(residual, n) + 3) / 4 : 0,
            _ => n,
        };
    }

    public TensorSlice? Slice => Columns is { } c ? new TensorSlice(c, Start, Count) : null;
}

internal sealed class TensorHeader
{
    public string Key { get; set; } = "";

    /// <summary><c>value</c>, <c>master</c> (what the optimiser updates: the value unless the weight trains
    /// against its NVFP4 codes; setting it rounds the value again), <c>grad</c>, <c>m</c> or <c>v</c>.</summary>
    public string What { get; set; } = "value";
    public long Offset { get; set; }
    public int Count { get; set; }
}

internal sealed class ErrorHeader
{
    public string Message { get; set; } = "";
}

internal static class ShardJson
{
    public static byte[] Encode<T>(T value) => JsonSerializer.SerializeToUtf8Bytes(value);

    public static T Decode<T>(byte[] bytes) =>
        JsonSerializer.Deserialize<T>(bytes) ?? throw new InvalidDataException($"an empty {typeof(T).Name}");
}
