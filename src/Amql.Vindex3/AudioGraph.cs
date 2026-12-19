using System.Text.Json;
using System.Text.Json.Serialization;

namespace Amql.Vindex3;

/// <summary>
/// How a model turns audio into log-mel features, as properties: what is read from the
/// checkpoint's preprocessor config and what its conventions add. Nothing here names a model.
/// </summary>
public sealed class LogMelSpec
{
    /// <summary>The rate the model hears at; audio at any other rate is resampled to it.</summary>
    public required int SampleRate { get; init; }

    public required int FftSize { get; init; }

    /// <summary>The window's length, centred in the FFT (equal to <see cref="FftSize"/> today).</summary>
    public required int WindowLength { get; init; }

    /// <summary><c>hann_periodic</c> (torch's default) or <c>hann_symmetric</c>.</summary>
    public string Window { get; init; } = "hann_periodic";

    public required int Hop { get; init; }
    public required int MelBins { get; init; }

    /// <summary><c>slaney</c> or <c>htk</c>.</summary>
    public string MelScale { get; init; } = "slaney";

    /// <summary><c>slaney</c> (each filter scaled to unit area) or <c>none</c>.</summary>
    public string MelNorm { get; init; } = "slaney";

    public double FMin { get; init; }
    public required double FMax { get; init; }

    /// <summary>The spectrum's exponent: 2 for power, 1 for magnitude.</summary>
    public double Power { get; init; } = 2;

    /// <summary>Frames are centred on multiples of the hop, the signal reflected at its ends.</summary>
    public bool Center { get; init; } = true;

    /// <summary>The last frame of the transform is dropped.</summary>
    public bool DropLastFrame { get; init; }

    /// <summary><c>log10</c> or <c>ln</c>.</summary>
    public string Log { get; init; } = "log10";

    /// <summary>The smallest mel value taken before the log.</summary>
    public double Floor { get; init; } = 1e-10;

    /// <summary>When above zero, values are raised to the clip's largest minus this.</summary>
    public double DynamicRange { get; init; }

    /// <summary>Then (value + offset) / divisor.</summary>
    public double Offset { get; init; }
    public double Divisor { get; init; } = 1;

    /// <summary>A clip shorter than this many samples is padded with silence, which counts as heard.</summary>
    public int MinSamples { get; init; }

    /// <summary>The signal is padded with silence to this many samples before the transform (0: not padded).
    /// Frames past the transform's end are zero.</summary>
    public int PadToSamples { get; init; }

    /// <summary>Frames are returned up to a multiple of this (0: up to the last heard frame).</summary>
    public int FrameMultiple { get; init; }

    public static LogMelSpec FromJson(JsonElement e) =>
        e.Deserialize<LogMelSpec>(ViJson.Options) ?? throw new ContainerException("the audio front end's facts are empty");

    public JsonElement ToJson() => JsonSerializer.SerializeToElement(this, ViJson.Options);

    public void Check()
    {
        if (SampleRate <= 0 || FftSize <= 0 || Hop <= 0 || MelBins <= 0 || FMax <= FMin)
        {
            throw new ContainerException("the audio front end's sizes are not valid");
        }
        if (WindowLength != FftSize)
        {
            throw new ContainerException($"a window of {WindowLength} in an FFT of {FftSize} is not run");
        }
        if (!Center)
        {
            throw new ContainerException("an audio front end without centred frames is not run");
        }
        if (Window is not ("hann_periodic" or "hann_symmetric") || MelScale is not ("slaney" or "htk") ||
            MelNorm is not ("slaney" or "none") || Log is not ("log10" or "ln") || Power is not (1 or 2))
        {
            throw new ContainerException($"the audio front end ({Window}, {MelScale} {MelNorm} mel, {Log}, power {Power}) is not run");
        }
    }
}

/// <summary>
/// One step of a perception tower's program. The program is written by import from what the
/// checkpoint's tensors and config show, and the CPU and CUDA executors run it as it stands: the
/// tower's structure is in the container, not in code. A step works on the current tensor; a
/// parameterised step names a tensor stem in the tower's segment and reads <c>stem.weight</c>
/// and, where it is stored, <c>stem.bias</c>. Inside <see cref="Ops.Repeat"/>, <c>{i}</c> in a
/// stem is the repetition's index.
/// </summary>
public sealed class TowerStep
{
    public required string Op { get; init; }

    /// <summary>Tensor stem of a <see cref="Ops.Conv2d"/>, <see cref="Ops.Linear"/> or <see cref="Ops.LayerNorm"/>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Tensor { get; init; }

    /// <summary><see cref="Ops.ChunkFrames"/>: frames to a chunk.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Size { get; init; }

    /// <summary><see cref="Ops.Conv2d"/>: stride and zero padding, the same on both axes.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Stride { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Padding { get; init; }

    /// <summary>Applied after the step: <c>gelu_erf</c>, <c>gelu_tanh</c>, <c>silu</c> or <c>relu</c>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Activation { get; init; }

    /// <summary><see cref="Ops.Positions"/>: <c>sinusoidal</c>, counted from each chunk's first row.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Kind { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public double MaxTimescale { get; init; }

    /// <summary><see cref="Ops.LayerNorm"/>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public double Eps { get; init; }

    /// <summary><see cref="Ops.Attention"/>: the four projections' stems, the heads, and the rows a window
    /// holds (each row sees the rows of its own window, both ways; 0 for the whole clip).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Q { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? K { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? V { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? O { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Heads { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Window { get; init; }

    /// <summary><see cref="Ops.Save"/> and <see cref="Ops.Add"/>: the register.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Name { get; init; }

    /// <summary><see cref="Ops.Repeat"/>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Count { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<TowerStep>? Steps { get; init; }

    public static class Ops
    {
        /// <summary>[bins × frames] features → [chunks, 1, bins, size], the last chunk padded with zeros.
        /// Each chunk's heard frames are tracked through the steps that follow.</summary>
        public const string ChunkFrames = "chunk_frames";

        /// <summary>[n, c, h, w] → [n, c', h', w'] with the stem's [c', c, kh, kw] weight.</summary>
        public const string Conv2d = "conv2d";

        /// <summary>[n, c, h, w] → rows [n·w, c·h], row (n, t) holding column c·h + y.</summary>
        public const string FlattenChunks = "flatten_chunks";

        public const string Linear = "linear";
        public const string Positions = "positions";

        /// <summary>Drops the rows of each chunk past its heard length.</summary>
        public const string KeepHeard = "keep_heard";

        public const string LayerNorm = "layer_norm";
        public const string Attention = "attention";
        public const string Save = "save";
        public const string Add = "add";
        public const string Repeat = "repeat";

        public static readonly string[] Known =
            [ChunkFrames, Conv2d, FlattenChunks, Linear, Positions, KeepHeard, LayerNorm, Attention, Save, Add, Repeat];
    }

    public TowerStep At(int i)
    {
        string? S(string? s) => s?.Replace("{i}", i.ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
        return new TowerStep
        {
            Op = Op, Tensor = S(Tensor), Size = Size, Stride = Stride, Padding = Padding, Activation = Activation, Kind = Kind,
            MaxTimescale = MaxTimescale, Eps = Eps, Q = S(Q), K = S(K), V = S(V), O = S(O), Heads = Heads, Window = Window,
            Name = Name, Count = Count, Steps = Steps,
        };
    }
}

/// <summary>A tower's program and the object its tensors are in.</summary>
public sealed class TowerProgram
{
    public required List<TowerStep> Steps { get; init; }

    /// <summary>The width of what the program puts out: the text model's hidden size.</summary>
    public required int OutWidth { get; init; }

    /// <summary>The steps with every repetition written out, as the executors run them.</summary>
    public IEnumerable<TowerStep> Flat() => Expand(Steps);

    private static IEnumerable<TowerStep> Expand(IEnumerable<TowerStep> steps)
    {
        foreach (var step in steps)
        {
            if (step.Op != TowerStep.Ops.Repeat)
            {
                yield return step;
                continue;
            }
            for (int i = 0; i < step.Count; i++)
            {
                foreach (var inner in Expand((step.Steps ?? []).Select(s => s.At(i))))
                {
                    yield return inner;
                }
            }
        }
    }

    public static TowerProgram FromJson(JsonElement e) =>
        e.Deserialize<TowerProgram>(ViJson.Options) ?? throw new ContainerException("the tower's program is empty");

    public JsonElement ToJson() => JsonSerializer.SerializeToElement(this, ViJson.Options);

    /// <summary>Refuses, naming it, a step this build does not run.</summary>
    public void Check()
    {
        foreach (var step in Flat())
        {
            if (!TowerStep.Ops.Known.Contains(step.Op))
            {
                throw new ContainerException($"the tower's program has a step '{step.Op}' this build does not run");
            }
            if (step.Activation is not (null or "gelu_erf" or "gelu_tanh" or "silu" or "relu"))
            {
                throw new ContainerException($"the tower's program has an activation '{step.Activation}' this build does not run");
            }
            if (step.Op == TowerStep.Ops.Positions && step.Kind != "sinusoidal")
            {
                throw new ContainerException($"the tower's program has positions '{step.Kind}' this build does not run");
            }
        }
    }

    /// <summary>The sinusoid added to row t of a chunk: sines of the first half of the channels, cosines of the second.</summary>
    public static void Sinusoid(int t, int channels, double maxTimescale, Span<float> into)
    {
        int half = channels / 2;
        double step = Math.Log(maxTimescale) / (half - 1);
        for (int i = 0; i < half; i++)
        {
            float inv = (float)Math.Exp(-step * i);
            float a = t * inv;
            into[i] = MathF.Sin(a);
            into[half + i] = MathF.Cos(a);
        }
    }

    /// <summary>A length along a convolved axis: zero stays zero.</summary>
    public static int Convolved(int length, int kernel, int stride, int padding) =>
        length <= 0 ? 0 : (length + 2 * padding - kernel) / stride + 1;

    /// <summary>The windows of rows that attend to each other: from the first row, <paramref name="window"/> at a time.</summary>
    public static IEnumerable<(int Start, int Rows)> Windows(int rows, int window)
    {
        if (window <= 0)
        {
            yield return (0, rows);
            yield break;
        }
        for (int s = 0; s < rows; s += window)
        {
            yield return (s, Math.Min(window, rows - s));
        }
    }
}
