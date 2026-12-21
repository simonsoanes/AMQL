using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>
/// The training budget of attention-to-recurrent conversion (suite key <c>convert</c>, <c>amql-cli convert-mixer</c>):
/// calibration text, attention-transfer steps per layer, calibration tokens and window length, optional end-to-end
/// on-policy distillation steps from the original model, which layers stay attention, the context length KV savings
/// are stated at, and the training device. <see cref="AllowManagedOnly"/> converts into a layout the GPU engine cannot
/// run (the model then runs only on the managed CPU runtime); <see cref="Scratch"/> is where converted containers are
/// written while searching (the system temp directory by default).
/// </summary>
public sealed record ConvertSettings(string? Calibration = null, int StepsPerLayer = 200, int Tokens = 8192, int SeqLen = 128,
    int Batch = 4, double LearningRate = 1e-3, int DistillSteps = 0, double DistillLearningRate = 1e-4, int DistillSamples = 2,
    int DistillNewTokens = 32, int ProtectFirst = 1, int ProtectLast = 1, long Context = 32768, string Device = "cpu", int Seed = 1234,
    bool AllowManagedOnly = false, string? Scratch = null)
{
    public string? Refusal()
    {
        if (string.IsNullOrWhiteSpace(Calibration)) return "conversion needs calibration text (convert.calibration or --convert <file>)";
        if (!File.Exists(Calibration)) return $"calibration file '{Calibration}' does not exist";
        if (Scratch is not null && !Directory.Exists(Scratch)) return $"convert scratch directory '{Scratch}' does not exist";
        if (StepsPerLayer < 0 || Tokens < 1 || SeqLen < 2 || Batch < 1 || DistillSteps < 0 || DistillSamples < 1 ||
            DistillNewTokens < 1 || ProtectFirst < 0 || ProtectLast < 0 || Context < 1 ||
            !(LearningRate > 0) || !(DistillLearningRate > 0) || Device is not ("cpu" or "cuda"))
            return "invalid convert budget";
        return null;
    }
}

/// <summary>One converted layer in a report: its attention-transfer losses (relative: the fraction of the attention
/// output's mean square left unexplained) and the KV bytes it frees at the stated context.</summary>
public sealed record ConvertedLayerReport(int Layer, double InitialRelative, double FinalRelative, double InitialLoss, double FinalLoss,
    long KvBytesSaved, double Seconds);

/// <summary>What a conversion search did and how to rebuild it: the layers converted in the selected plan, each
/// trained layer's transfer losses, the memory arithmetic, the training cost, and the file of trained mixer weights
/// (beside the report, checked by its SHA-256 on replay).</summary>
public sealed record ConversionReport(int[] Selected, int[] Ranking, List<ConvertedLayerReport> Layers, long Context,
    long KvBytesPerSequenceBefore, long KvBytesPerSequenceAfter, long StateBytesPerSequence, long CalibrationTokens,
    long TrainedTokens, double TrainingSeconds, int DistillSteps, double? DistillSeconds, string? Weights, string? WeightsSha256,
    [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    double[]? DistillReverseKl = null);

internal static partial class Program
{
    /// <summary>
    /// <c>amql-cli convert-mixer &lt;container&gt; --layers 1,2 --calibration text.txt --out &lt;dir&gt;</c>
    /// [<c>--steps N</c>] [<c>--tokens N</c>] [<c>--seq-len N</c>] [<c>--distill N</c>] [<c>--distill-lr X</c>] [<c>--lr X</c>]
    /// [<c>--device cpu|cuda</c>] [<c>--weights mixers.safetensors</c> [<c>--force</c>]] [<c>--scratch dir</c>]
    /// [<c>--allow-cpu-only</c>]: softmax layers into trained gated-delta layers.
    /// </summary>
    internal static int ConvertMixerCommand(string[] args)
    {
        string source = Path.GetFullPath(Arg(args, 0) ?? throw new CliException("convert-mixer requires a container"));
        string output = Path.GetFullPath(OptionValue(args, "--out") ?? throw new CliException("convert-mixer requires --out <new directory>"));
        string layersText = OptionValue(args, "--layers") ?? throw new CliException("convert-mixer requires --layers 1,2,…");
        int Int(string flag, int fallback) => OptionValue(args, flag) is { } v ? int.Parse(v, System.Globalization.CultureInfo.InvariantCulture) : fallback;
        var settings = new ConvertSettings(
            Calibration: OptionValue(args, "--calibration") is { } c ? Path.GetFullPath(c) : null,
            StepsPerLayer: Int("--steps", 200), Tokens: Int("--tokens", 8192), SeqLen: Int("--seq-len", 128),
            LearningRate: OptionValue(args, "--lr") is { } lr ? double.Parse(lr, System.Globalization.CultureInfo.InvariantCulture) : 1e-3,
            DistillSteps: Int("--distill", 0),
            DistillLearningRate: OptionValue(args, "--distill-lr") is { } dlr ? double.Parse(dlr, System.Globalization.CultureInfo.InvariantCulture) : 1e-4,
            Device: OptionValue(args, "--device") ?? "cpu", ProtectFirst: 0, ProtectLast: 0,
            AllowManagedOnly: HasOption(args, "--allow-cpu-only"),
            Scratch: OptionValue(args, "--scratch") is { } scratch ? Path.GetFullPath(scratch) : null);
        if (Path.Exists(output)) throw new CliException("Use a new --out directory");
        if (Inside(output, source) || Inside(source, output)) throw new CliException("--out must lie outside the source container");
        string? weights = OptionValue(args, "--weights") is { } w ? Path.GetFullPath(w) : null;
        if (weights is not null && Inside(weights, source)) throw new CliException("--weights must lie outside the source container");
        if (weights is not null && File.Exists(weights) && !HasOption(args, "--force"))
            throw new CliException($"{weights} already exists (--force replaces it)");
        var layers = layersText.Split(',').Select(s => int.Parse(s.Trim(), System.Globalization.CultureInfo.InvariantCulture)).Distinct().Order().ToArray();
        using var converter = new MixerConverter(source, settings, Console.WriteLine) { CaptureLayers = layers };
        var refused = layers.Select(l => converter.Refusal(l)).OfType<string>().FirstOrDefault();
        if (refused is not null) throw new CliException(refused);
        string path = converter.SourceFor(layers);
        // Staged beside the destination and moved into place: a failed copy leaves no half-written --out.
        string stage = output + ".partial-" + Guid.NewGuid().ToString("N");
        try
        {
            CopyDirectory(path, stage);
            if (weights is not null)
            {
                string staged = weights + ".partial-" + Guid.NewGuid().ToString("N");
                try
                {
                    converter.SaveWeights(layers, staged);
                    File.Move(staged, weights, overwrite: true);
                }
                finally
                {
                    if (File.Exists(staged)) File.Delete(staged);
                }
            }
            Directory.Move(stage, output);
        }
        finally
        {
            if (Directory.Exists(stage)) Directory.Delete(stage, true);
        }
        var report = converter.Report(Optimiser.Empty with { Convert = layers }, layers, null, null);
        foreach (var l in report.Layers)
            Console.WriteLine($"layer {l.Layer}: transfer residual {l.InitialRelative:P1} → {l.FinalRelative:P1} of the attention output, " +
                              $"{l.KvBytesSaved:N0} KV bytes freed at {report.Context:N0} tokens");
        Console.WriteLine($"Converted {layers.Length} layers into {output}; KV cache {report.KvBytesPerSequenceBefore:N0} → " +
                          $"{report.KvBytesPerSequenceAfter:N0} bytes per sequence at {report.Context:N0} tokens " +
                          $"(+{report.StateBytesPerSequence:N0} bytes of fixed recurrent state); trained on {report.TrainedTokens:N0} tokens in {report.TrainingSeconds:F1} s");
        return 0;
    }

    /// <summary>Whether <paramref name="path"/> is <paramref name="directory"/> or lies under it.</summary>
    private static bool Inside(string path, string directory)
    {
        string p = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        string d = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        return p.Equals(d, StringComparison.OrdinalIgnoreCase) ||
               p.StartsWith(d + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
    }

    private static void CopyDirectory(string from, string to)
    {
        Directory.CreateDirectory(to);
        foreach (var file in Directory.EnumerateFiles(from, "*", SearchOption.AllDirectories))
        {
            string dest = Path.Combine(to, Path.GetRelativePath(from, file));
            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            File.Copy(file, dest);
        }
    }

    /// <summary>
    /// Converts layers of one source and keeps what it trained: each layer's attention-transfer weights (trained once,
    /// on activations of the original model, so they do not depend on which other layers convert) and, with
    /// end-to-end distillation, each converted set's distilled weights; every converted container it writes is kept in a
    /// scratch directory for the life of the converter, keyed by its set of layers.
    /// </summary>
    internal sealed class MixerConverter : IDisposable
    {
        private readonly string _source;
        private readonly ConvertSettings _settings;
        private readonly Action<string> _log;
        private readonly DirectoryInfo? _scratch;
        private readonly Vindex3Container? _container;
        private readonly OperandStore? _store;
        private readonly ComponentOpPlan _plan = null!;
        private readonly List<AttentionLayerPolicy> _rows = null!;
        private readonly Dictionary<int, (ConvertedMixer Mixer, TransferResult Result)> _trained = new();
        private readonly Dictionary<string, List<ConvertedMixer>> _distilled = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _containers = new(StringComparer.Ordinal);
        private readonly Dictionary<string, double> _distillSeconds = new(StringComparer.Ordinal);
        private readonly Dictionary<string, (double First, double Last)> _distillKl = new(StringComparer.Ordinal);

        /// <summary>The layers whose activations are captured (each one's forward pass is shared): set by convert-mixer
        /// to the layers it converts, and by the first <see cref="Rank"/> to the candidates it ranks.</summary>
        public int[]? CaptureLayers { get; set; }
        private Dictionary<int, MixerActivations>? _activations;
        private List<int[]>? _windows;
        private string? _initial;
        private readonly IReadOnlyList<ConvertedMixer>? _fixed;
        private IBackend? _backend;
        private int _written;

        public GdnGeometry Geometry { get; } = null!;

        /// <summary>Layers that may convert, in stack order: softmax layers outside the protected first and last
        /// layers that fit the gated-delta layout.</summary>
        public int[] Eligible { get; } = [];

        /// <summary>A converter that trains (<paramref name="settings"/> with calibration text).</summary>
        public MixerConverter(string source, ConvertSettings settings, Action<string> log)
            : this(source, settings.Refusal() is { } why ? throw new CliException(why) : settings, log, null, null)
        {
        }

        /// <summary>A converter that only rebuilds containers from trained weights (report replay): nothing is trained.</summary>
        public MixerConverter(string source, IReadOnlyList<ConvertedMixer> trained, GdnGeometry geometry)
            : this(source, new ConvertSettings(), _ => { }, trained, geometry)
        {
        }

        private MixerConverter(string source, ConvertSettings settings, Action<string> log, IReadOnlyList<ConvertedMixer>? trained,
            GdnGeometry? expected)
        {
            _source = source;
            _settings = settings;
            _log = log;
            _fixed = trained;
            // Anything refused below releases what was opened: no handle or scratch directory outlives the throw.
            try
            {
                _container = Vindex3Container.Open(source);
                _store = _container.CreateOperandStore();
                var component = Primary(_container);
                var surface = component.Execution ?? throw new CliException("the text component has no execution surface");
                _rows = component.Attention?.ToList() ?? throw new CliException("the text component has no attention table");
                var stack = _container.Graph!.Objects.FirstOrDefault(o => o.Component == component.Id && o.Kind == ObjectKind.DecoderStack)
                    ?? throw new CliException("the text component owns no decoder stack");
                if (MixerConversion.PrecisionRefusal(_store, stack.Id) is { } precision) throw new CliException(precision);
                _plan = Planner.Plan(_container, component.Id, _store);
                if (MixerConversion.StackRefusal(_plan) is { } why) throw new CliException(why);
                var softmax = Enumerable.Range(0, _plan.Layers.Count).Where(l => MixerConversion.LayerRefusal(_plan, l) is null).ToArray();
                if (softmax.Length == 0) throw new CliException("no softmax attention layer to convert");
                Geometry = MixerConversion.GeometryFor(surface, _plan.Layers[softmax[0]].Attention!);
                if (expected is not null && expected != Geometry)
                    throw new CliException("the saved mixers' layout does not match this container's");
                // A replay rebuilds what its search accepted; a new conversion is held to what the GPU engine runs.
                if (trained is null && !settings.AllowManagedOnly && Geometry.EngineRefusal() is { } engine)
                    throw new CliException($"these layers convert into a gated-delta layout with {engine}, which the GPU engine cannot run: " +
                        "the converted model would run only on the managed CPU runtime. Set convert.allowManagedOnly " +
                        "(convert-mixer --allow-cpu-only) to convert anyway");
                int count = _plan.Layers.Count;
                Eligible = softmax.Where(l => l >= settings.ProtectFirst && l < count - settings.ProtectLast &&
                    MixerConversion.GeometryRefusal(Geometry, _plan.Layers[l].Attention!, l) is null).ToArray();
                if (trained is null && settings.DistillSteps > 0 && settings.Device == "cuda" && DistillGpuRefusal() is { } gpu)
                    throw new CliException(gpu);
                _scratch = settings.Scratch is { } root
                    ? Directory.CreateDirectory(Path.Combine(root, "amql-convert-" + Guid.NewGuid().ToString("N")))
                    : Directory.CreateTempSubdirectory("amql-convert-");
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private OperandStore Store => _store!;

        /// <summary>
        /// Distillation on the GPU holds two models at once: the original as the teacher on the GPU engine (about its
        /// stored bytes) and the converted student in the trainer (f32 weights, and gradients and AdamW moments for
        /// the converted mixers). Refused when that estimate exceeds the <c>--gpu-memory</c> cap.
        /// </summary>
        private string? DistillGpuRefusal()
        {
            if (ComputeBudget.GpuMemoryBytes is not (> 0 and var cap)) return null;
            long stored = _container!.Index.Representations.Values.Sum(r => r.PayloadBytes);
            long elements = 0;
            foreach (var o in _container.Graph!.Objects.Where(o => o.Representations.Count > 0))
                foreach (var name in Store.TensorNames(o.Id))
                    elements += Store.ShapeOf(o.Id, name).Aggregate(1L, (a, b) => a * b);
            long mixer = Geometry.ConvDim * (long)_plan.HiddenSize + 2L * Geometry.ValueDim * _plan.HiddenSize;
            long need = stored + 4 * elements + 12 * mixer * Eligible.Length;
            return need <= cap ? null
                : $"distillation on cuda holds the original on the GPU engine and the converted model in the trainer, about " +
                  $"{need / (double)(1L << 20):N1} MiB, over the --gpu-memory cap of {cap / (double)(1L << 20):N1} MiB: distil on cpu or raise the cap";
        }

        public string? Refusal(int layer)
        {
            if (MixerConversion.LayerRefusal(_plan, layer) is { } why) return why;
            if (MixerConversion.GeometryRefusal(Geometry, _plan.Layers[layer].Attention!, layer) is { } shape) return shape;
            if (!Eligible.Contains(layer)) return $"layer {layer} is protected";
            return null;
        }

        private IBackend Backend => _backend ??= _settings.Device == "cuda"
            ? CudaBackend.TryCreate(out var why) is { } gpu
                ? WithCap(gpu)
                : throw new CliException($"convert device cuda: {why}")
            : new CpuBackend();

        private static CudaBackend WithCap(CudaBackend gpu)
        {
            gpu.CapBytes = ComputeBudget.GpuMemoryBytes is > 0 and var cap ? cap : null;
            return gpu;
        }

        private static string Key(IEnumerable<int> layers) => string.Join(",", layers.Order());

        private string Scratch(string name) => Path.Combine(_scratch!.FullName, $"{name}-{_written++}");

        /// <summary>The calibration text as equal windows of <see cref="ConvertSettings.SeqLen"/> tokens, at most
        /// <see cref="ConvertSettings.Tokens"/> in all: a .jsonl file's "text" (or prompt and completion) fields, one
        /// after another, or a plain-text file. At least two: one is held out to score each layer.</summary>
        private List<int[]> Windows()
        {
            if (_windows is not null) return _windows;
            string path = _settings.Calibration!;
            string text;
            if (path.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase))
            {
                var parts = new List<string>();
                foreach (var line in File.ReadLines(path).Where(l => l.Trim().Length > 0))
                {
                    var o = JsonNode.Parse(line) as JsonObject ?? throw new CliException($"{path}: each line must be a JSON object");
                    parts.Add(o["text"]?.GetValue<string>() ?? (o["prompt"]?.GetValue<string>() + o["completion"]?.GetValue<string>()));
                }
                text = string.Join("\n\n", parts);
            }
            else
            {
                text = File.ReadAllText(path);
            }
            var ids = Tokenizer(ResolveTokenizerDir(_source, [])).EncodeToIds(text).ToArray();
            int seq = _settings.SeqLen;
            int count = Math.Min(ids.Length / seq, Math.Max(2, _settings.Tokens / seq));
            if (count < 2)
                throw new CliException($"the calibration text holds {ids.Length} tokens, fewer than two {seq}-token windows (one is held out)");
            _windows = Enumerable.Range(0, count).Select(i => ids[(i * seq)..((i + 1) * seq)]).ToList();
            return _windows;
        }

        /// <summary>The source with every eligible layer converted and initialised from its attention (what transfer
        /// training starts from), written once.</summary>
        private string Initial()
        {
            if (_initial is not null) return _initial;
            var mixers = Eligible.Select(l => MixerConversion.Initialise(Store, _plan.Layers[l].Attention!, Geometry, l, _plan.HiddenSize)).ToList();
            string path = Scratch("initial");
            MixerConversion.Write(_source, path, mixers, Geometry);
            return _initial = path;
        }

        /// <summary>Layer <paramref name="layer"/>'s attention-transfer weights, trained on first use.</summary>
        public (ConvertedMixer Mixer, TransferResult Result) Trained(int layer)
        {
            if (_trained.TryGetValue(layer, out var done)) return done;
            if (_fixed is not null) throw new InvalidOperationException("a replay converter trains nothing");
            if (Refusal(layer) is { } why) throw new CliException(why);
            _activations ??= Capture();
            if (!_activations.ContainsKey(layer)) throw new CliException($"layer {layer} was not captured");
            using var container = Vindex3Container.Open(Initial());
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, Primary(container).Id, store);
            var options = new TransferOptions(_settings.StepsPerLayer, _settings.Batch, _settings.LearningRate,
                _settings.LearningRate / 10, Math.Min(10, Math.Max(0, _settings.StepsPerLayer / 10)), 1.0, _settings.Seed);
            var (weights, result) = AttentionTransfer.Train(plan, store, Backend, layer, _activations[layer], options);
            var init = MixerConversion.Initialise(Store, _plan.Layers[layer].Attention!, Geometry, layer, _plan.HiddenSize);
            var mixer = new ConvertedMixer(layer, init.Tensors.ToDictionary(t => t.Key, t => (t.Value.Shape, weights[t.Key]), StringComparer.Ordinal));
            _log($"convert: layer {layer} transfer residual {result.InitialRelative:P1} → {result.FinalRelative:P1} " +
                 $"({result.Steps} steps, {result.Tokens:N0} tokens, {result.Seconds:F1} s)");
            return _trained[layer] = (mixer, result);
        }

        private Dictionary<int, MixerActivations> Capture()
        {
            var windows = Windows();
            var layers = CaptureLayers ?? Eligible;
            _log($"convert: capturing {layers.Length} attention layers on {windows.Count} windows of {_settings.SeqLen} tokens");
            return AttentionTransfer.Capture(_plan, Store, Backend, windows, layers, _settings.Batch);
        }

        /// <summary>The candidates that may convert, easiest first: by attention-transfer residual on held-out windows
        /// (training each once), ties by position. Only the candidates are captured.</summary>
        public int[] Rank(IReadOnlyCollection<int> candidates)
        {
            var eligible = candidates.Where(Eligible.Contains).Order().ToArray();
            if (eligible.Length == 0) return [];
            CaptureLayers ??= eligible;
            return eligible.OrderBy(l => Trained(l).Result.FinalRelative).ThenBy(l => l).ToArray();
        }

        /// <summary>The mixers of a converted set: transfer weights, then distilled end to end when asked.</summary>
        public List<ConvertedMixer> MixersFor(IReadOnlyCollection<int> layers)
        {
            if (_fixed is not null)
            {
                var chosen = _fixed.Where(m => layers.Contains(m.Layer)).ToList();
                if (chosen.Count != layers.Count) throw new CliException("the saved mixers do not cover the converted layers");
                return chosen;
            }
            var transfer = layers.Order().Select(l => Trained(l).Mixer).ToList();
            if (_settings.DistillSteps == 0) return transfer;
            string key = Key(layers);
            if (!_distilled.TryGetValue(key, out var distilled))
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                distilled = _distilled[key] = Distil(transfer);
                _distillSeconds[key] = clock.Elapsed.TotalSeconds;
            }
            return distilled;
        }

        /// <summary>The source with <paramref name="layers"/> converted (no layers: the source itself).</summary>
        public string SourceFor(IReadOnlyCollection<int> layers)
        {
            if (layers.Count == 0) return _source;
            string key = Key(layers);
            if (_containers.TryGetValue(key, out var path)) return path;
            path = Scratch("set");
            MixerConversion.Write(_source, path, MixersFor(layers), Geometry);
            return _containers[key] = path;
        }

        /// <summary>Deletes the container written for <paramref name="layers"/> (a set whose trial lost); it is written
        /// again if asked for later.</summary>
        public void Release(IReadOnlyCollection<int> layers)
        {
            if (layers.Count == 0 || !_containers.Remove(Key(layers), out var path)) return;
            TryDelete(path);
        }

        private static void TryDelete(string path)
        {
            try
            {
                if (Directory.Exists(path)) Directory.Delete(path, true);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        public string SaveWeights(IReadOnlyCollection<int> layers, string path) => MixerConversion.Save(path, MixersFor(layers), Geometry);

        /// <summary>
        /// End-to-end distillation of a converted set (the second stage of LoLCATs and of "The Mamba in the Llama"):
        /// on-policy distillation from the original model (<c>train --teacher</c>'s distiller and trainer), training
        /// only the converted layers' mixers, on prompts cut from the calibration windows. Its working container and
        /// run directory are deleted when it ends.
        /// </summary>
        private List<ConvertedMixer> Distil(List<ConvertedMixer> start)
        {
            string set = Scratch("distil");
            string run = set + "-run";
            try
            {
                MixerConversion.Write(_source, set, start, Geometry);
                return DistilIn(set, run, start);
            }
            finally
            {
                TryDelete(set);
                TryDelete(run);
            }
        }

        private List<ConvertedMixer> DistilIn(string set, string run, List<ConvertedMixer> start)
        {
            int promptLength = Math.Max(1, Math.Min(_settings.SeqLen / 2, 32));
            var prompts = Windows().Select(w => new TrainSequence(w[..promptLength], new bool[promptLength])).ToList();
            var o = new TrainOptions
            {
                Steps = _settings.DistillSteps,
                LearningRate = _settings.DistillLearningRate,
                MinLearningRate = _settings.DistillLearningRate / 10,
                WarmupSteps = Math.Min(10, _settings.DistillSteps / 10),
                Batch = Math.Min(_settings.Batch, prompts.Count),
                SeqLen = promptLength + _settings.DistillNewTokens,
                Seed = _settings.Seed,
                SaveEvery = 0,
                SaveMinutes = 0,
                EvalEvery = 0,
                Keep = 0,
                Teacher = _source,
                OnPolicy = new OnPolicyOptions { Samples = _settings.DistillSamples, MaxNewTokens = _settings.DistillNewTokens },
                TrainPatterns = start.Select(m => $"/{m.Layer}\\.linear_attn\\.").ToList(),
            };
            using var container = Vindex3Container.Open(set);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, Primary(container).Id, store);
            var backend = Backend;
            bool gpu = backend is CudaBackend;
            using var teacher = TokenPolicy.Open(_plan, Store, null, gpu);
            using var model = new TrainableModel(plan, store, backend, TrainSelection.From(o.TrainPatterns, []), o.SeqLen);
            var tokenizerDir = ResolveTokenizerDir(_source, []);
            var stop = ResolveStopTokens(tokenizerDir, Tokenizer(tokenizerDir));
            double firstKl = double.NaN, lastKl = double.NaN;
            void Log(string kind, object payload)
            {
                if (payload is RolloutRecord r && double.IsFinite(r.ReverseKl))
                {
                    if (double.IsNaN(firstKl)) firstKl = r.ReverseKl;
                    lastKl = r.ReverseKl;
                }
            }
            using var distil = new OnPolicyDistiller(model, plan, store, null, teacher, prompts, stop, o.SeqLen, o.Seed, gpu, o.OnPolicy, Log);
            var trainer = new Trainer(model, new TrainState { Options = o }, prompts, [], run, Log)
            {
                Batches = distil.Rollout,
            };
            trainer.Run(new PauseControl());
            _log($"convert: distilled layers {Key(start.Select(m => m.Layer))} for {o.Steps} steps, reverse KL to the original " +
                 $"{firstKl:G4} → {lastKl:G4} on its own samples");
            _distillKl[Key(start.Select(m => m.Layer))] = (firstKl, lastKl);
            string prefixOf(int layer) => $"{layer}.linear_attn.";
            return start.Select(m => new ConvertedMixer(m.Layer, m.Tensors.ToDictionary(t => t.Key, t =>
            {
                var p = model.Parameters.Find($"{plan.Layers[m.Layer].LinearAttention!.InProjQkv.ObjectId}/{prefixOf(m.Layer)}{t.Key}")
                    ?? throw new InvalidOperationException($"layer {m.Layer}: {t.Key} was not trained");
                return (t.Value.Shape, p.Value.ToArray());
            }, StringComparer.Ordinal))).ToList();
        }

        /// <summary>
        /// KV bytes one sequence holds at the stated context (BF16 keys and values) in the stack <paramref name="plan"/>
        /// describes, and the recurrent state of the layers it converts: dropped layers hold nothing, a layer given
        /// another's mixer holds what that mixer holds, a window caps a layer's positions, and converted layers hold
        /// their fixed state instead. Indices are the source's.
        /// </summary>
        public (long Kv, long State) Memory(StackReduction plan)
        {
            var rows = _rows.ToList();
            plan.Apply(rows);
            var converted = plan.Convert ?? [];
            long kv = 0, state = 0;
            for (int l = 0; l < _plan.Layers.Count; l++)
            {
                if (plan.Drop.Contains(l)) continue;
                if (converted.Contains(l))
                {
                    state += Geometry.StateBytes;
                    continue;
                }
                var mixer = _plan.Layers[plan.Mixers.TryGetValue(l, out int donor) ? donor : l];
                if (mixer.Attention is { } a)
                    kv += MixerConversion.KvCacheBytes(a, _settings.Context, rows[l].Window);
            }
            return (kv, state);
        }

        /// <summary>The report of <paramref name="final"/>: the layers it converts, every trained layer's transfer
        /// losses, and the memory arithmetic of the source against the final plan.</summary>
        public ConversionReport Report(StackReduction final, int[] ranking, string? weights, string? sha256)
        {
            int[] selected = final.Convert ?? [];
            var layers = _trained.Values.OrderBy(t => t.Mixer.Layer).Select(t => new ConvertedLayerReport(t.Mixer.Layer,
                t.Result.InitialRelative, t.Result.FinalRelative, t.Result.InitialLoss, t.Result.FinalLoss,
                MixerConversion.KvCacheBytes(_plan.Layers[t.Mixer.Layer].Attention!, _settings.Context, _rows[t.Mixer.Layer].Window),
                t.Result.Seconds)).ToList();
            string key = Key(selected);
            var before = Memory(Optimiser.Empty);
            var after = Memory(final);
            return new ConversionReport(selected, ranking, layers, _settings.Context, before.Kv, after.Kv, after.State,
                (long)(_windows?.Count ?? 0) * _settings.SeqLen,
                _trained.Values.Sum(t => t.Result.Tokens), _trained.Values.Sum(t => t.Result.Seconds),
                _settings.DistillSteps, _distillSeconds.TryGetValue(key, out var s) ? s : null, weights, sha256,
                _distillKl.TryGetValue(key, out var kl) ? [kl.First, kl.Last] : null);
        }

        public void Dispose()
        {
            _store?.Dispose();
            _container?.Dispose();
            (_backend as IDisposable)?.Dispose();
            if (_scratch?.Exists == true) TryDelete(_scratch.FullName);
        }
    }
}
