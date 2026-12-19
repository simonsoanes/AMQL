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

    /// <summary>Without centred frames: samples reflected onto each end of the signal before framing
    /// (frame f starts at sample f·hop − this). Zero when frames are centred.</summary>
    public int ReflectPad { get; init; }

    /// <summary>Added to re² + im² before the exponent is taken (a magnitude's guard against sqrt(0)).</summary>
    public double SpectrumEps { get; init; }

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
        if (ReflectPad < 0 || (Center && ReflectPad != 0) || SpectrumEps < 0)
        {
            throw new ContainerException("the audio front end's padding is not valid: a reflected pad is for uncentred frames only");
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

    /// <summary><see cref="Ops.Repeat"/>: repetitions; <see cref="Ops.CodebookSum"/>: codebooks summed.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Count { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<TowerStep>? Steps { get; init; }

    /// <summary><see cref="Ops.Conv1d"/> and <see cref="Ops.ChainedSplitConv1d"/>: the spacing of the kernel's taps (0 or 1: adjacent).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Dilation { get; init; }

    /// <summary><see cref="Ops.Conv1d"/>: channel groups (0 or 1: one; the channel count: depthwise).</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Groups { get; init; }

    /// <summary><see cref="Ops.Conv1d"/> and <see cref="Ops.ChainedSplitConv1d"/>: how time is padded.
    /// <c>causal</c>: zeros on the left, (k−1)·d + 1 − stride of them, and on the right as many as make the
    /// last stride whole; <c>reflect_same</c>: d·(k−1) rows reflected, half (rounded down) on the left,
    /// stride 1; <c>none</c>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? PadMode { get; init; }

    /// <summary><see cref="Ops.ConvTranspose1d"/>: rows dropped from the end of the full output.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Trim { get; init; }

    /// <summary><see cref="Ops.ConvTranspose1d"/>: rows dropped from the start of the full output.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int TrimStart { get; init; }

    /// <summary><see cref="Ops.CodeEmbedding"/>: the rows of each codebook's codes are averaged, not summed.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool Mean { get; init; }

    /// <summary><see cref="Ops.Scale"/>: the full name of the per-channel vector.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Param { get; init; }

    /// <summary><see cref="Ops.ConcatColumns"/>: the registers, in order.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? Names { get; init; }

    /// <summary><see cref="Ops.SliceColumns"/>: the first column and how many.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Start { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Width { get; init; }

    /// <summary><see cref="Ops.CodebookSum"/>: the column of the codes holding the first codebook's.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int First { get; init; }

    /// <summary><see cref="Ops.ChainedSplitConv1d"/>: the equal parts the channels are split into.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Parts { get; init; }

    /// <summary><see cref="Ops.Attention"/>: each row sees itself and the rows before it only; with a
    /// <see cref="Window"/>, the last <c>window</c> rows up to itself.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool Causal { get; init; }

    /// <summary><see cref="Ops.Attention"/>: rotary positions on q and k (pairs i, i + d/2, the row's index
    /// as position), with this base; 0 for none.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public double RopeTheta { get; init; }

    /// <summary><see cref="Ops.Clamp"/>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public double Min { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public double Max { get; init; }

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

        // ── ops on rows [time × channels], for convolutional signal stacks ──

        /// <summary>[t, c] → [t', c'] with the stem's [c', c / groups, k] weight, bias if stored, then the
        /// activation. Runs as im2col (rows × k·c/groups) and a linear; depthwise as a k-tap kernel.</summary>
        public const string Conv1d = "conv1d";

        /// <summary>[t, c] → [(t − 1)·stride + k − trim, c'] with the stem's [c, c', k] weight (one group): each
        /// input row adds its k·c' products at rows t·stride … t·stride + k − 1. Runs as a linear to k·c'
        /// columns, then an overlap-add.</summary>
        public const string ConvTranspose1d = "conv_transpose1d";

        /// <summary>The step's <see cref="Activation"/> on every value.</summary>
        public const string Activate = "activate";

        /// <summary>Per channel: y = x + sin²(x·e^α) / (e^β + eps), with α and β the stem's <c>alpha</c> and
        /// <c>beta</c> vectors (stored as logs).</summary>
        public const string SnakeBeta = "snake_beta";

        /// <summary>Each row times the <see cref="Param"/> vector, channel by channel.</summary>
        public const string Scale = "scale";

        /// <summary>x / sqrt(mean(x²) + eps) · weight, row by row.</summary>
        public const string RmsNorm = "rms_norm";

        /// <summary>The register <see cref="Name"/> becomes the current tensor.</summary>
        public const string Load = "load";

        /// <summary>Elementwise product with the register <see cref="Name"/>; a one-row operand is broadcast over rows.</summary>
        public const string Mul = "mul";

        /// <summary>Columns <see cref="Start"/> … Start + Width − 1.</summary>
        public const string SliceColumns = "slice_columns";

        /// <summary>The registers <see cref="Names"/> side by side; a one-row register is repeated to the others' rows.</summary>
        public const string ConcatColumns = "concat_columns";

        /// <summary>[t, c] → [1, c]: the mean over rows.</summary>
        public const string MeanRows = "mean_rows";

        /// <summary>A softmax over rows, column by column.</summary>
        public const string SoftmaxRows = "softmax_rows";

        /// <summary>[t, c] → [1, 2c]: weighted mean μ = Σ w·x and deviation sqrt(max(Σ w·(x − μ)², eps)) per
        /// column, the weights being the register <see cref="Name"/> ([t, c]) or, without one, 1/t.</summary>
        public const string PoolStats = "pool_stats";

        /// <summary>Codes [t, q] (integers held as floats) → [t, d]: for j &lt; <see cref="Count"/>, row
        /// code[t, First + j] of table j summed, where table j is the stem's <c>embedding_sum</c> [n, d] divided
        /// row by row by max(<c>cluster_usage</c> [n], eps); <c>{j}</c> in the stem is the codebook's index.</summary>
        public const string CodebookSum = "codebook_sum";

        /// <summary>Codes [t, q] → [t, d]: for j &lt; <see cref="Count"/>, row code[t, First + j] + j·<see cref="Stride"/>
        /// of the stem's one table [n, d], summed (or averaged, with <see cref="Mean"/>).</summary>
        public const string CodeEmbedding = "code_embedding";

        /// <summary>Channels split into <see cref="Parts"/> equal parts x₀ … xₙ: y₀ = x₀, y₁ = f₀(x₁),
        /// yᵢ = fᵢ₋₁(xᵢ + yᵢ₋₁), joined again; fₖ is a <see cref="Conv1d"/> of the stem with <c>{k}</c> = k
        /// (same dilation, padding and activation for each).</summary>
        public const string ChainedSplitConv1d = "chained_split_conv1d";

        /// <summary>Every value limited to [<see cref="Min"/>, <see cref="Max"/>].</summary>
        public const string Clamp = "clamp";

        public static readonly string[] Known =
            [ChunkFrames, Conv2d, FlattenChunks, Linear, Positions, KeepHeard, LayerNorm, Attention, Save, Add, Repeat,
             Conv1d, ConvTranspose1d, Activate, SnakeBeta, Scale, RmsNorm, Load, Mul, SliceColumns, ConcatColumns,
             MeanRows, SoftmaxRows, PoolStats, CodebookSum, CodeEmbedding, ChainedSplitConv1d, Clamp];

        /// <summary>The activations a step may name.</summary>
        public static readonly string[] Activations = ["gelu_erf", "gelu_tanh", "silu", "relu", "tanh", "sigmoid", "elu"];

        /// <summary>The ways a <see cref="Conv1d"/> pads time.</summary>
        public static readonly string[] PadModes = ["causal", "reflect_same", "none"];
    }

    public TowerStep At(int i)
    {
        string? S(string? s) => s?.Replace("{i}", i.ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
        return new TowerStep
        {
            Op = Op, Tensor = S(Tensor), Size = Size, Stride = Stride, Padding = Padding, Activation = Activation, Kind = Kind,
            MaxTimescale = MaxTimescale, Eps = Eps, Q = S(Q), K = S(K), V = S(V), O = S(O), Heads = Heads, Window = Window,
            Name = Name, Count = Count, Steps = Steps, Dilation = Dilation, Groups = Groups, PadMode = PadMode, Trim = Trim, TrimStart = TrimStart, Mean = Mean,
            Param = S(Param), Names = Names?.Select(n => S(n)!).ToList(), Start = Start, Width = Width, First = First, Parts = Parts,
            Causal = Causal, RopeTheta = RopeTheta, Min = Min, Max = Max,
        };
    }
}

/// <summary>A tower's program and the object its tensors are in.</summary>
public sealed class TowerProgram
{
    public required List<TowerStep> Steps { get; init; }

    /// <summary>The width of what the program puts out: the text model's hidden size.</summary>
    public required int OutWidth { get; init; }

    /// <summary>For a program over rows: the columns of what it takes (mel bins, codebooks); 0 for one
    /// that starts from features with <see cref="TowerStep.Ops.ChunkFrames"/>.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int InWidth { get; init; }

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
            if (step.Activation is not null && !TowerStep.Ops.Activations.Contains(step.Activation))
            {
                throw new ContainerException($"the tower's program has an activation '{step.Activation}' this build does not run");
            }
            if (step.Op == TowerStep.Ops.Positions && step.Kind != "sinusoidal")
            {
                throw new ContainerException($"the tower's program has positions '{step.Kind}' this build does not run");
            }
            CheckFields(step);
        }
    }

    private static void CheckFields(TowerStep s)
    {
        void Need(bool ok, string what)
        {
            if (!ok)
            {
                throw new ContainerException($"the tower's program has a '{s.Op}' step {what}");
            }
        }
        switch (s.Op)
        {
            case TowerStep.Ops.Conv1d:
            case TowerStep.Ops.ChainedSplitConv1d:
                Need(s.Tensor is not null, "with no tensor");
                Need(s.PadMode is not null && TowerStep.Ops.PadModes.Contains(s.PadMode), $"with padding '{s.PadMode}' this build does not run");
                Need(s.Stride >= 0 && s.Dilation >= 0 && s.Groups >= 0, "with a negative stride, dilation or group count");
                Need(s.PadMode != "reflect_same" || s.Stride <= 1, "with reflected 'same' padding and a stride");
                if (s.Op == TowerStep.Ops.ChainedSplitConv1d)
                {
                    Need(s.Tensor!.Contains("{k}", StringComparison.Ordinal), "whose stem has no {k}");
                    Need(s.Parts >= 2 && s.Stride <= 1 && s.Groups <= 1, "with fewer than two parts, a stride or groups");
                }
                break;
            case TowerStep.Ops.ConvTranspose1d:
                Need(s.Tensor is not null, "with no tensor");
                Need(s.Stride >= 1 && s.Trim >= 0 && s.TrimStart >= 0 && s.Groups <= 1, "without a stride, with a negative trim, or with groups");
                break;
            case TowerStep.Ops.Activate:
                Need(s.Activation is not null, "with no activation");
                break;
            case TowerStep.Ops.SnakeBeta:
            case TowerStep.Ops.Linear:
            case TowerStep.Ops.LayerNorm:
            case TowerStep.Ops.Conv2d:
                Need(s.Tensor is not null, "with no tensor");
                break;
            case TowerStep.Ops.RmsNorm:
                Need(s.Tensor is not null && s.Eps > 0, "with no tensor or no epsilon");
                break;
            case TowerStep.Ops.Scale:
                Need(s.Param is not null, "with no vector");
                break;
            case TowerStep.Ops.Save:
            case TowerStep.Ops.Add:
            case TowerStep.Ops.Load:
            case TowerStep.Ops.Mul:
                Need(s.Name is not null, "with no register");
                break;
            case TowerStep.Ops.SliceColumns:
                Need(s.Start >= 0 && s.Width > 0, "with no columns");
                break;
            case TowerStep.Ops.ConcatColumns:
                Need(s.Names is { Count: > 0 }, "with no registers");
                break;
            case TowerStep.Ops.PoolStats:
                Need(s.Eps > 0, "with no epsilon");
                break;
            case TowerStep.Ops.CodebookSum:
                Need(s.Tensor is not null && s.Tensor.Contains("{j}", StringComparison.Ordinal), "whose stem has no {j}");
                Need(s.Count >= 1 && s.First >= 0 && s.Eps > 0, "with no codebooks or no epsilon");
                break;
            case TowerStep.Ops.CodeEmbedding:
                Need(s.Tensor is not null && s.Count >= 1 && s.First >= 0 && s.Stride >= 1, "with no table, no codebooks or no offset");
                break;
            case TowerStep.Ops.Clamp:
                Need(s.Min < s.Max, "whose range is empty");
                break;
            case TowerStep.Ops.Attention:
                Need(s.Q is not null && s.K is not null && s.V is not null && s.O is not null && s.Heads > 0, "without its projections or heads");
                Need(s.RopeTheta >= 0 && s.Window >= 0, "with a negative window or rotary base");
                break;
        }
    }

    /// <summary>A causal conv1d's padding: zeros on the left, and on the right as many as make the last
    /// stride whole (0 at stride 1).</summary>
    public static (int Left, int Right) CausalPad(int length, int kernel, int stride, int dilation)
    {
        int effective = (kernel - 1) * dilation + 1;
        int left = effective - stride;
        double frames = (length - effective + left) / (double)stride + 1;
        int ideal = ((int)Math.Ceiling(frames) - 1) * stride + (effective - left);
        return (left, Math.Max(0, ideal - length));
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
