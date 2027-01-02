using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Amql.Gui.Training;

// What a training run is to AMQL Studio, without any UI and without anything
// else from the app: the settings a run is started with and the amql-cli
// arguments they become, the lines of <run>/train.log.jsonl, the numbers a run
// shows while it goes, and what a run folder on disk says about its state.
// Both front ends use it through TrainingSession; the tests compile this file
// on its own.

/// <summary>How long a run is: passes over the data, or optimiser steps.</summary>
public enum TrainingLength
{
    Epochs,
    Steps,
}

/// <summary>Which weights a run changes.</summary>
public enum TrainingScope
{
    /// <summary>Every weight (the CLI's default).</summary>
    Everything,

    /// <summary>Every weight but the token embedding (<c>--freeze embedding</c>).</summary>
    AllButEmbedding,

    /// <summary>The weights the two patterns choose.</summary>
    Custom,

    /// <summary>Chosen routed experts alone (<c>--train-experts</c>, docs/expert-training.md): layer:expert or a concept
    /// of the expert map; the router and every other weight stay fixed.</summary>
    Experts,
}

/// <summary>The kind of fine-tuning (<c>--tune</c>): the weights, or virtual tokens with the model frozen
/// (docs/prompt-prefix-tuning.md), which end with an adapter instead of a weight patch.</summary>
public enum TrainingTune
{
    /// <summary>The weights, as <see cref="TrainingScope"/> chooses them (the CLI's default).</summary>
    Full,

    /// <summary>Prompt tuning: learned rows the first layer reads before every prompt (amql-prompt-v1).</summary>
    Prompt,

    /// <summary>Prefix tuning: learned key/value rows in every softmax-attention layer's cache (amql-prefix-v1).</summary>
    Prefix,
}

/// <summary>What becomes of a run's weights when it finishes.</summary>
public enum TrainingResult
{
    /// <summary>Baked into the model that was trained, which is the trained model from then on (the CLI's default;
    /// on a server, an update of its store's container, committed as any update is).</summary>
    UpdateModel,

    /// <summary>A copy of the model with them baked in (<c>--bake &lt;folder&gt;</c>; on a server, a new container
    /// in its store), the model trained unchanged.</summary>
    NewModel,

    /// <summary>Only the weight patch, in the run folder (<c>--patch-only</c>).</summary>
    PatchOnly,
}

/// <summary>
/// The choices a run is started with. Every default is amql-cli's own, so a
/// setting left alone adds nothing to the command line; the two exceptions are
/// the length (the CLI has no default: it asks for --steps or --epochs) and the
/// run folder.
/// </summary>
public sealed class TrainingSettings
{
    public const double DefaultLearningRate = 1e-5;
    public const double DefaultMinLearningRate = 1e-6;
    public const int DefaultSeqLen = 512;
    public const int DefaultWarmup = 10;
    public const int DefaultEvalEvery = 50;
    public const int DefaultSaveEvery = 100;
    public const double DefaultSaveMinutes = 30;
    public const int DefaultKeep = 2;
    public const int DefaultSeed = 1234;
    public const double DefaultClip = 1;
    public const int DefaultSamples = 4;
    public const int DefaultMaxNew = 256;
    public const int DefaultSyncEvery = 1;

    /// <summary>The container to train.</summary>
    public string Container { get; set; } = string.Empty;

    /// <summary>
    /// The first training data file; setting it makes it the only one. Kept so settings saved before the list
    /// existed load (it is written before <see cref="DataFiles"/>, which then replaces it).
    /// </summary>
    public string DataFile
    {
        get => DataFiles.FirstOrDefault() ?? string.Empty;
        set => DataFiles = value.Trim().Length == 0 ? new List<string>() : new List<string> { value };
    }

    /// <summary>--data, once per file, in order: JSONL of prompt and completion, JSONL of text, or plain text. Each
    /// epoch trains them in this order, each shuffled within itself, unless <see cref="MixData"/>.</summary>
    public List<string> DataFiles { get; set; } = new();

    /// <summary>--data-mix: shuffle the examples of all the files together instead of taking the files in order.</summary>
    public bool MixData { get; set; }

    /// <summary>The data files named, trimmed, empty entries left out.</summary>
    public List<string> DataList => DataFiles.Select(d => d.Trim()).Where(d => d.Length > 0).ToList();

    /// <summary>--eval: held-out examples of the same kind; empty for none.</summary>
    public string EvalFile { get; set; } = string.Empty;

    /// <summary>--out: the run's folder (checkpoints, the log, the patch).</summary>
    public string RunDirectory { get; set; } = string.Empty;

    public TrainingLength Length { get; set; } = TrainingLength.Epochs;

    /// <summary>--epochs. Three passes is a usual first fine-tune; the CLI has no default of its own.</summary>
    public double Epochs { get; set; } = 3;

    /// <summary>--steps, when <see cref="Length"/> is Steps.</summary>
    public int Steps { get; set; } = 200;

    public double LearningRate { get; set; } = DefaultLearningRate;
    public int SeqLen { get; set; } = DefaultSeqLen;
    public int Batch { get; set; } = 1;
    public int Accumulate { get; set; } = 1;

    /// <summary>--eos: end each example with the end-of-sequence token, so the model learns to stop. It has no
    /// meaning with a <see cref="Teacher"/> (the model writes its own endings), and is left out then.</summary>
    public bool Eos { get; set; }

    // ── on-policy distillation ──────────────────────────────────────────────

    /// <summary>--teacher: the container whose answers the model learns, by on-policy distillation (the model writes
    /// continuations of each prompt, the teacher grades every token, and the model learns from the per-token reverse
    /// KL). The data and held-out files are then prompts alone. Empty for ordinary training.</summary>
    public string Teacher { get; set; } = string.Empty;

    /// <summary>--samples: continuations the model writes for each prompt; the batch then counts prompts.</summary>
    public int Samples { get; set; } = DefaultSamples;

    /// <summary>--max-new: the most new tokens in a continuation; less than the sequence length.</summary>
    public int MaxNew { get; set; } = DefaultMaxNew;

    /// <summary>--sync-every: steps between putting the trained weights into the model that writes the continuations.</summary>
    public int SyncEvery { get; set; } = DefaultSyncEvery;

    /// <summary>True when the run learns from a teacher.</summary>
    public bool OnPolicy => Teacher.Trim().Length > 0;

    public TrainingScope Scope { get; set; } = TrainingScope.Everything;

    /// <summary>--tune: the weights (the default), or prompt or prefix tuning, which train only virtual tokens and
    /// leave <see cref="Scope"/>, <see cref="TrainRows"/> and <see cref="Result"/> out.</summary>
    public TrainingTune Tune { get; set; } = TrainingTune.Full;

    /// <summary>True for prompt or prefix tuning.</summary>
    public bool Virtual => Tune != TrainingTune.Full;

    /// <summary>--virtual-tokens: how many learned rows (the CLI's default is 20).</summary>
    public int VirtualTokens { get; set; } = DefaultVirtualTokens;

    public const int DefaultVirtualTokens = 20;

    /// <summary>--virtual-init: a text whose tokens' rows the virtual tokens start as; empty: tokens drawn from the data.</summary>
    public string VirtualInit { get; set; } = string.Empty;

    /// <summary>--train-only, for a custom scope: patterns over weight keys, comma-separated.</summary>
    public string TrainOnly { get; set; } = string.Empty;

    /// <summary>--freeze, for a custom scope: patterns over weight keys, comma-separated.</summary>
    public string Freeze { get; set; } = string.Empty;

    /// <summary>--train-rows: train only these rows of the embedding (and untied head), every other weight fixed.
    /// "new" reads the new tokens' ids from the container's tokenizer-change.json (after a tokenizer change); a file
    /// path takes any list of ids. Empty for every row, as without it.</summary>
    public string TrainRows { get; set; } = string.Empty;

    /// <summary>--train-experts, for the experts scope: layer:expert, or a concept of the container's expert map (its
    /// strongest expert) or concept:N (its N strongest), comma-separated.</summary>
    public string TrainExperts { get; set; } = string.Empty;

    /// <summary>--train-expert-routes, for the experts scope: each chosen expert's router row learns too.</summary>
    public bool TrainExpertRoutes { get; set; }

    // ── advanced ────────────────────────────────────────────────────────────

    /// <summary>--device: "auto" (the GPU when there is one), "cuda" or "cpu".</summary>
    public string Device { get; set; } = "auto";

    public int Warmup { get; set; } = DefaultWarmup;

    /// <summary>--schedule: "cosine", "linear" or "constant".</summary>
    public string Schedule { get; set; } = "cosine";

    public double MinLearningRate { get; set; } = DefaultMinLearningRate;
    public double WeightDecay { get; set; }
    public double Clip { get; set; } = DefaultClip;
    public int EvalEvery { get; set; } = DefaultEvalEvery;
    public int SaveEvery { get; set; } = DefaultSaveEvery;
    public double SaveMinutes { get; set; } = DefaultSaveMinutes;
    public int Keep { get; set; } = DefaultKeep;
    public int Seed { get; set; } = DefaultSeed;

    /// <summary>--tf32: tensor cores for the products; faster, less exact.</summary>
    public bool Tf32 { get; set; }

    /// <summary>--no-recompute: keep every layer's activations; faster when memory allows.</summary>
    public bool NoRecompute { get; set; }

    /// <summary>--threads for the CPU backend; null leaves the CLI's half of the cores.</summary>
    public int? Threads { get; set; }

    /// <summary>--max-minutes: pause and save after this long; null for no limit.</summary>
    public double? MaxMinutes { get; set; }

    /// <summary>What becomes of the weights when the run finishes; by default they go into the model trained.</summary>
    public TrainingResult Result { get; set; } = TrainingResult.UpdateModel;

    /// <summary>For <see cref="TrainingResult.NewModel"/>: the new model's folder (a run on this computer) or its name
    /// in the server's model store (a run on a server).</summary>
    public string NewModel { get; set; } = string.Empty;

    /// <summary>--patch: a weight patch to start from; empty for the container's own weights.</summary>
    public string StartPatch { get; set; } = string.Empty;

    /// <summary>Anything else, as typed (split on spaces, quotes respected), after everything else.</summary>
    public string ExtraArguments { get; set; } = string.Empty;

    // ── where it trains ─────────────────────────────────────────────────────

    /// <summary>Where the run trains: empty for this computer (the default, the same command line as always), else the
    /// id of a remote server (<c>RemoteServerSettings.Id</c>) that runs <c>amql-cli train</c> itself (docs/remote-training.md).</summary>
    public string Target { get; set; } = string.Empty;

    /// <summary>A run on a server trains the model it has loaded from the container, in the server and from the weights
    /// it serves (<c>"over"</c>, docs/remote-training.md, "Training the loaded model"), not a copy read from its store.
    /// The result goes into the loaded model when the run finishes (<see cref="TrainingResult.UpdateModel"/>).</summary>
    public bool TrainLoaded { get; set; }

    /// <summary>For <see cref="TrainLoaded"/>: the loaded model's id on the server; empty for the one it serves from
    /// the container.</summary>
    public string LoadedModel { get; set; } = string.Empty;

    /// <summary>For <see cref="TrainLoaded"/> with <see cref="TrainingResult.UpdateModel"/>: the weights the loaded
    /// model is given are saved into its container too (a fold of them, committed); off keeps them in its memory alone.</summary>
    public bool SaveLoaded { get; set; } = true;

    /// <summary>--tp-local: the training machine's devices to spread the model over, comma-separated ("0,1" or "0,cpu");
    /// empty for one device, as without it.</summary>
    public string TpLocal { get; set; } = string.Empty;

    /// <summary>A remote run's cluster partners (--tp): host:port of each, comma-separated; empty for none.</summary>
    public string TpNodes { get; set; } = string.Empty;

    /// <summary>--tp-capacity: GB for each node, comma-separated, the coordinator's first; empty to let them say.</summary>
    public string TpCapacities { get; set; } = string.Empty;

    /// <summary>What the devices and partners under Nodes are for. False (the default): one model is spread across them
    /// (tensor-parallel, --tp-local/--tp). True: each holds a whole copy of the model beside the trainer's own and takes
    /// a share of every step's sequences (data-parallel, --dp-local/--dp); <see cref="TpLocal"/>, <see cref="TpNodes"/>
    /// and <see cref="TpCapacities"/> then name the copies and their shares (--dp-capacity: relative weights, not GB).</summary>
    public bool DataParallel { get; set; }

    /// <summary>--dp-sync: 0 sums the copies' gradients every step (step); K above 0 lets each copy take K steps of its
    /// own before they are averaged (every:K, local SGD).</summary>
    public int DpLocalSteps { get; set; }

    /// <summary>--dp-outer, for local SGD: avg (the mean of the copies' changes) or nesterov.</summary>
    public string DpOuter { get; set; } = "avg";

    /// <summary>--dp-outer-lr; null for amql-cli's default (1 for avg, 0.7 for nesterov).</summary>
    public double? DpOuterLearningRate { get; set; }

    /// <summary>--dp-outer-momentum, for nesterov; null for amql-cli's default (0.9).</summary>
    public double? DpOuterMomentum { get; set; }

    /// <summary>--dp-wire: what the copies send the trainer, f32 or bf16 (half the bytes).</summary>
    public string DpWire { get; set; } = "f32";

    /// <summary>True when the run trains on this computer.</summary>
    public bool IsLocal => Target.Trim().Length == 0;

    // ── classifying plain data during the run ───────────────────────────────

    /// <summary>--classify and its options: the data files are plain data, sorted by a classifier as the run goes.
    /// Settings saved before it existed load with it off.</summary>
    public ClassifyTrainingSettings Classify
    {
        get => _classify;
        set => _classify = value ?? new ClassifyTrainingSettings();
    }

    private ClassifyTrainingSettings _classify = new();

    /// <summary>True when the run classifies its data with another model.</summary>
    public bool Classifying => Classify.Enabled;

    // ── a persona the run creates and holds ─────────────────────────────────

    /// <summary>--persona and its options (TrainingPersona.cs, the one binding to them). Settings saved before it
    /// existed load with it off.</summary>
    public PersonaTrainingSettings Persona
    {
        get => _persona;
        set => _persona = value ?? new PersonaTrainingSettings();
    }

    private PersonaTrainingSettings _persona = new();

    // ── validating a corpus as the run goes ─────────────────────────────────

    /// <summary>--validate and its options (ValidationModel.cs): files scored by class and by file every so many steps.
    /// Settings saved before it existed load with no files.</summary>
    public ValidationTrainingSettings Validation
    {
        get => _validation;
        set => _validation = value ?? new ValidationTrainingSettings();
    }

    private ValidationTrainingSettings _validation = new();

    public TrainingSettings Clone()
    {
        var copy = (TrainingSettings)MemberwiseClone();
        copy.DataFiles = new List<string>(DataFiles);
        copy._classify = _classify.Clone();
        copy._persona = _persona.Clone();
        copy._validation = _validation.Clone();
        return copy;
    }
}

/// <summary>
/// "Classify plain data during training with another model": a server's classifier or decision model sorts the rows of
/// the data files by a rules file (docs/classify.md), and the run learns from the rows the rules mark for training.
/// Every setting left at its default adds nothing to the command line.
/// </summary>
public sealed class ClassifyTrainingSettings
{
    /// <summary>amql-cli's own --classify-ahead.</summary>
    public const int DefaultReadAhead = 4096;

    public bool Enabled { get; set; }

    /// <summary>The classifier's server: the id of one Studio knows (ClassifierServers), or an http(s) address.</summary>
    public string Server { get; set; } = string.Empty;

    /// <summary>--classify-model: the model on that server that classifies or decides.</summary>
    public string Model { get; set; } = string.Empty;

    /// <summary>--classify: the rules file (<c>*.classify.json</c>).</summary>
    public string RulesFile { get; set; } = string.Empty;

    /// <summary>--classify-ahead: the most rows classification may run ahead of training.</summary>
    public int ReadAhead { get; set; } = DefaultReadAhead;

    /// <summary>Rows a request, in place of the rules file's own; null keeps the rules file's.</summary>
    public int? Batch { get; set; }

    /// <summary>Requests in flight, in place of the rules file's own; null keeps the rules file's.</summary>
    public int? Concurrency { get; set; }

    /// <summary>
    /// The address <see cref="Server"/> stands for, filled in by the session layer when Server is the id of a server
    /// Studio knows (it is never saved). Null: Server is used when it is itself an address.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public string? ServerUrl { get; set; }

    /// <summary>The address --classify-server is given: <see cref="ServerUrl"/>, else <see cref="Server"/> when it is an
    /// address; null when neither is.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public string? ResolvedServer =>
        ServerUrl is { Length: > 0 } url ? url.Trim()
        : IsAddress(Server) ? Server.Trim()
        : null;

    /// <summary>True for an absolute http or https address.</summary>
    public static bool IsAddress(string? text) =>
        Uri.TryCreate((text ?? "").Trim(), UriKind.Absolute, out var uri) && uri.Scheme is "http" or "https";

    public ClassifyTrainingSettings Clone() => (ClassifyTrainingSettings)MemberwiseClone();
}

/// <summary>The amql-cli arguments of each thing the Train page does (after the command name <c>train</c>).</summary>
public static class TrainingArguments
{
    public const string Command = "train";

    /// <summary>The <c>train</c> options that override the rules file's rows a request and requests in flight
    /// (<c>train</c>'s own <c>--batch</c> is the training batch).</summary>
    public static readonly string? ClassifyBatchOption = "--classify-batch";

    /// <inheritdoc cref="ClassifyBatchOption"/>
    public static readonly string? ClassifyConcurrencyOption = "--classify-concurrency";

    /// <summary>True when the batch and concurrency overrides reach the command line.</summary>
    public static bool ClassifyOverridesPassed => ClassifyBatchOption is not null && ClassifyConcurrencyOption is not null;

    private static string Num(double v) => v != 0 && Math.Abs(v) < 1e-4
        ? v.ToString("0.###############e-0", CultureInfo.InvariantCulture)
        : v.ToString("0.############", CultureInfo.InvariantCulture);

    /// <summary>A number as the CLI reads it and a person would type it: 0.5, 200, 1e-5; never with a comma.</summary>
    public static string Number(double v) => Num(v);

    /// <summary>The weight patterns in a "train only" or "keep fixed" box: separated by commas or new lines, each its own option.</summary>
    public static List<string> Patterns(string text) =>
        text.Split(new[] { ',', '\n', '\r' }, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();

    /// <summary>
    /// <c>train &lt;container&gt; --data … --out …</c> for a new run. A setting that
    /// still has the CLI's default is left out, so the command line says what was chosen.
    /// </summary>
    public static List<string> Start(TrainingSettings s)
    {
        var a = new List<string> { s.Container.Trim() };
        var data = s.DataList;
        foreach (var file in data.Count == 0 ? new List<string> { "" } : data)
        {
            a.Add("--data");
            a.Add(file);
        }
        a.Add("--out");
        a.Add(s.RunDirectory.Trim());
        void Add(string flag, string value)
        {
            a.Add(flag);
            a.Add(value);
        }
        // A classified run reads its files as one stream in the order given: --data-mix does not apply (the CLI refuses it).
        if (s.MixData && data.Count > 1 && !s.Classifying) a.Add("--data-mix");
        if (s.EvalFile.Trim().Length > 0) Add("--eval", s.EvalFile.Trim());
        if (s.Length == TrainingLength.Epochs) Add("--epochs", Num(s.Epochs));
        else Add("--steps", s.Steps.ToString(CultureInfo.InvariantCulture));
        if (s.LearningRate != TrainingSettings.DefaultLearningRate) Add("--lr", Num(s.LearningRate));
        if (s.SeqLen != TrainingSettings.DefaultSeqLen) Add("--seq-len", s.SeqLen.ToString(CultureInfo.InvariantCulture));
        if (s.Batch != 1) Add("--batch", s.Batch.ToString(CultureInfo.InvariantCulture));
        if (s.Accumulate != 1) Add("--accumulate", s.Accumulate.ToString(CultureInfo.InvariantCulture));
        if (s.Eos && !s.OnPolicy) a.Add("--eos");
        if (s.OnPolicy)
        {
            Add("--teacher", s.Teacher.Trim());
            if (s.Samples != TrainingSettings.DefaultSamples) Add("--samples", s.Samples.ToString(CultureInfo.InvariantCulture));
            if (s.MaxNew != TrainingSettings.DefaultMaxNew) Add("--max-new", s.MaxNew.ToString(CultureInfo.InvariantCulture));
            if (s.SyncEvery != TrainingSettings.DefaultSyncEvery) Add("--sync-every", s.SyncEvery.ToString(CultureInfo.InvariantCulture));
        }
        if (s.Classifying)
        {
            var c = s.Classify;
            Add("--classify", c.RulesFile.Trim());
            if (c.ResolvedServer is { } server) Add("--classify-server", server);
            if (c.Model.Trim().Length > 0) Add("--classify-model", c.Model.Trim());
            if (c.ReadAhead != ClassifyTrainingSettings.DefaultReadAhead) Add("--classify-ahead", c.ReadAhead.ToString(CultureInfo.InvariantCulture));
            if (c.Batch is { } batch && ClassifyBatchOption is { } batchOption) Add(batchOption, batch.ToString(CultureInfo.InvariantCulture));
            if (c.Concurrency is { } concurrency && ClassifyConcurrencyOption is { } concurrencyOption)
                Add(concurrencyOption, concurrency.ToString(CultureInfo.InvariantCulture));
        }
        // Corpus validation: nothing without files. A remote run's arguments drop its files, rules and classifier server.
        a.AddRange(ValidationArguments.Train(s));
        if (s.Virtual)
        {
            Add("--tune", s.Tune == TrainingTune.Prompt ? "prompt" : "prefix");
            if (s.VirtualTokens != TrainingSettings.DefaultVirtualTokens) Add("--virtual-tokens", s.VirtualTokens.ToString(CultureInfo.InvariantCulture));
            if (s.VirtualInit.Trim().Length > 0) Add("--virtual-init", s.VirtualInit.Trim());
        }
        // A prompt or prefix run trains no weight: the scope adds nothing.
        if (!s.Virtual) switch (s.Scope)
        {
            case TrainingScope.AllButEmbedding:
                Add("--freeze", "embedding");
                break;
            case TrainingScope.Custom:
                // One option per pattern: amql-cli takes --train-only and --freeze repeated.
                foreach (var pattern in Patterns(s.TrainOnly)) Add("--train-only", pattern);
                foreach (var pattern in Patterns(s.Freeze)) Add("--freeze", pattern);
                break;
            case TrainingScope.Experts:
                Add("--train-experts", string.Join(',', Patterns(s.TrainExperts)));
                if (s.TrainExpertRoutes) a.Add("--train-expert-routes");
                break;
        }
        if (s.TrainRows.Trim().Length > 0 && !s.Virtual) Add("--train-rows", s.TrainRows.Trim());
        if (s.Device is "cuda" or "cpu") Add("--device", s.Device);
        if (s.Warmup != TrainingSettings.DefaultWarmup) Add("--warmup", s.Warmup.ToString(CultureInfo.InvariantCulture));
        if (s.Schedule is "linear" or "constant") Add("--schedule", s.Schedule);
        if (s.MinLearningRate != TrainingSettings.DefaultMinLearningRate) Add("--min-lr", Num(s.MinLearningRate));
        if (s.WeightDecay != 0) Add("--weight-decay", Num(s.WeightDecay));
        if (s.Clip != TrainingSettings.DefaultClip) Add("--clip", Num(s.Clip));
        if (s.EvalEvery != TrainingSettings.DefaultEvalEvery) Add("--eval-every", s.EvalEvery.ToString(CultureInfo.InvariantCulture));
        if (s.SaveEvery != TrainingSettings.DefaultSaveEvery) Add("--save-every", s.SaveEvery.ToString(CultureInfo.InvariantCulture));
        if (s.SaveMinutes != TrainingSettings.DefaultSaveMinutes) Add("--save-minutes", Num(s.SaveMinutes));
        if (s.Keep != TrainingSettings.DefaultKeep) Add("--keep", s.Keep.ToString(CultureInfo.InvariantCulture));
        if (s.Seed != TrainingSettings.DefaultSeed) Add("--seed", s.Seed.ToString(CultureInfo.InvariantCulture));
        if (s.Tf32) a.Add("--tf32");
        if (s.NoRecompute) a.Add("--no-recompute");
        if (s.Threads is { } threads) Add("--threads", threads.ToString(CultureInfo.InvariantCulture));
        if (s.MaxMinutes is > 0) Add("--max-minutes", Num(s.MaxMinutes.Value));
        if (s.StartPatch.Trim().Length > 0) Add("--patch", s.StartPatch.Trim());
        // Into the model trained is the CLI's default, so it adds nothing.
        // A prompt or prefix run ends with its adapter in <run>/adapter, whatever the result says.
        if (s.Virtual) { }
        else if (s.Result == TrainingResult.NewModel) Add("--bake", s.NewModel.Trim());
        else if (s.Result == TrainingResult.PatchOnly) a.Add("--patch-only");
        if (List(s.TpLocal) is { Count: > 0 } devices)
        {
            if (s.DataParallel)
            {
                Add("--dp-local", string.Join(',', devices));
                if (List(s.TpCapacities) is { Count: > 0 } shares) Add("--dp-capacity", string.Join(',', shares));
                a.AddRange(DataParallelOptions(s));
            }
            else
            {
                Add("--tp-local", string.Join(',', devices));
                if (List(s.TpCapacities) is { Count: > 0 } capacities) Add("--tp-capacity", string.Join(',', capacities));
            }
        }
        a.AddRange(TrainingPersona.Arguments(s.Persona));
        a.AddRange(SplitArguments(s.ExtraArguments));
        return a;
    }

    /// <summary>How a data-parallel run's copies are brought together: <c>--dp-sync</c>, the outer optimiser of local
    /// SGD and <c>--dp-wire</c>; nothing for amql-cli's defaults (every step, f32).</summary>
    public static List<string> DataParallelOptions(TrainingSettings s)
    {
        var a = new List<string>();
        if (s.DpLocalSteps > 0)
        {
            a.AddRange(["--dp-sync", "every:" + s.DpLocalSteps.ToString(CultureInfo.InvariantCulture)]);
            bool nesterov = s.DpOuter == "nesterov";
            if (nesterov) a.AddRange(["--dp-outer", "nesterov"]);
            if (s.DpOuterLearningRate is { } rate) a.AddRange(["--dp-outer-lr", Num(rate)]);
            // amql-cli takes a momentum for nesterov alone.
            if (nesterov && s.DpOuterMomentum is { } momentum) a.AddRange(["--dp-outer-momentum", Num(momentum)]);
        }
        if (s.DpWire == "bf16") a.AddRange(["--dp-wire", "bf16"]);
        return a;
    }

    /// <summary>
    /// The settings a <c>train</c> command line (after <c>train</c>) stands for: the inverse of <see cref="Start"/>, so
    /// a command amql-cli wrote (a tokenizer change's recommended re-training) can be put on the Train page and run as
    /// it is. Options the page has no setting for are kept, in order, in <see cref="TrainingSettings.ExtraArguments"/>.
    /// </summary>
    public static TrainingSettings Parse(IReadOnlyList<string> args)
    {
        var s = new TrainingSettings { DataFiles = new List<string>() };
        var extra = new List<string>();
        var trainOnly = new List<string>();
        var trainExperts = new List<string>();
        var freeze = new List<string>();
        static double D(string v) => double.Parse(v, NumberStyles.Float, CultureInfo.InvariantCulture);
        static int I(string v) => int.Parse(v, NumberStyles.Integer, CultureInfo.InvariantCulture);
        bool containerSeen = false;
        for (int i = 0; i < args.Count; i++)
        {
            string a = args[i];
            string Next() => i + 1 < args.Count ? args[++i] : throw new FormatException($"{a} needs a value");
            switch (a)
            {
                case "--data": s.DataFiles.Add(Next()); break;
                case "--data-mix": s.MixData = true; break;
                case "--eval": s.EvalFile = Next(); break;
                case "--out": s.RunDirectory = Next(); break;
                case "--epochs": s.Length = TrainingLength.Epochs; s.Epochs = D(Next()); break;
                case "--steps": s.Length = TrainingLength.Steps; s.Steps = I(Next()); break;
                case "--lr": s.LearningRate = D(Next()); break;
                case "--seq-len": s.SeqLen = I(Next()); break;
                case "--batch": s.Batch = I(Next()); break;
                case "--accumulate": s.Accumulate = I(Next()); break;
                case "--eos": s.Eos = true; break;
                case "--teacher": s.Teacher = Next(); break;
                case "--samples": s.Samples = I(Next()); break;
                case "--max-new": s.MaxNew = I(Next()); break;
                case "--sync-every": s.SyncEvery = I(Next()); break;
                case "--train-only": trainOnly.Add(Next()); break;
                case "--freeze": freeze.Add(Next()); break;
                case "--train-rows": s.TrainRows = Next(); break;
                case "--train-experts": trainExperts.AddRange(Patterns(Next())); break;
                case "--train-expert-routes": s.TrainExpertRoutes = true; break;
                case "--tune":
                    string tune = Next();
                    s.Tune = tune switch { "prompt" => TrainingTune.Prompt, "prefix" => TrainingTune.Prefix, "full" => TrainingTune.Full, _ => throw new FormatException($"--tune {tune}: full, prompt or prefix") };
                    break;
                case "--virtual-tokens": s.VirtualTokens = I(Next()); break;
                case "--virtual-init": s.VirtualInit = Next(); break;
                case "--device": s.Device = Next(); break;
                case "--warmup": s.Warmup = I(Next()); break;
                case "--schedule": s.Schedule = Next(); break;
                case "--min-lr": s.MinLearningRate = D(Next()); break;
                case "--weight-decay": s.WeightDecay = D(Next()); break;
                case "--clip": s.Clip = D(Next()); break;
                case "--eval-every": s.EvalEvery = I(Next()); break;
                case "--save-every": s.SaveEvery = I(Next()); break;
                case "--save-minutes": s.SaveMinutes = D(Next()); break;
                case "--keep": s.Keep = I(Next()); break;
                case "--seed": s.Seed = I(Next()); break;
                case "--tf32": s.Tf32 = true; break;
                case "--no-recompute": s.NoRecompute = true; break;
                case "--threads": s.Threads = I(Next()); break;
                case "--max-minutes": s.MaxMinutes = D(Next()); break;
                case "--patch": s.StartPatch = Next(); break;
                case "--bake": s.Result = TrainingResult.NewModel; s.NewModel = Next(); break;
                case "--patch-only": s.Result = TrainingResult.PatchOnly; break;
                case "--tp-local": s.TpLocal = Next(); break;
                case "--tp-capacity": s.TpCapacities = Next(); break;
                case "--dp-local": s.DataParallel = true; s.TpLocal = Next(); break;
                case "--dp-capacity": s.DataParallel = true; s.TpCapacities = Next(); break;
                case "--dp-sync":
                {
                    string sync = Next();
                    if (sync == "step")
                    {
                        s.DpLocalSteps = 0;
                    }
                    else if (sync.StartsWith("every:", StringComparison.Ordinal) &&
                             int.TryParse(sync[6..], NumberStyles.Integer, CultureInfo.InvariantCulture, out int every) && every >= 1)
                    {
                        s.DpLocalSteps = every;
                    }
                    else
                    {
                        extra.AddRange(["--dp-sync", sync]);     // amql-cli says what is wrong with it
                    }
                    break;
                }
                case "--dp-outer": s.DpOuter = Next(); break;
                case "--dp-outer-lr": s.DpOuterLearningRate = D(Next()); break;
                case "--dp-outer-momentum": s.DpOuterMomentum = D(Next()); break;
                case "--dp-wire": s.DpWire = Next(); break;
                default:
                    if (TrainingPersona.TryParse(s.Persona, a, Next) || ValidationArguments.TryParseTrain(s.Validation, a, Next))
                    {
                        break;
                    }
                    if (!containerSeen && !a.StartsWith("--", StringComparison.Ordinal))
                    {
                        s.Container = a;
                        containerSeen = true;
                    }
                    else
                    {
                        extra.Add(a);
                    }
                    break;
            }
        }
        if (trainExperts.Count > 0)
        {
            s.Scope = TrainingScope.Experts;
            s.TrainExperts = string.Join(", ", trainExperts);
        }
        else if (trainOnly.Count > 0 || freeze.Count > 0)
        {
            // "--freeze embedding" alone is the page's own "all but the embedding".
            if (trainOnly.Count == 0 && freeze is ["embedding"])
            {
                s.Scope = TrainingScope.AllButEmbedding;
            }
            else
            {
                s.Scope = TrainingScope.Custom;
                // One box each, ", " between the patterns (a pattern cannot hold a comma: amql-cli splits on them too).
                s.TrainOnly = string.Join(", ", trainOnly);
                s.Freeze = string.Join(", ", freeze);
            }
        }
        s.ExtraArguments = string.Join(' ', extra.Select(x => x.Length == 0 || x.Any(char.IsWhiteSpace) || x.Contains('"') ? "\"" + x.Replace("\"", "\\\"") + "\"" : x));
        return s;
    }

    /// <summary>A comma-separated setting as its items, trimmed, empty ones left out.</summary>
    public static List<string> List(string? text) =>
        (text ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();

    /// <summary>The options a remote server accepts in a run's <c>arguments</c> (docs/remote-training.md); it builds the
    /// container, data, eval and output paths itself.</summary>
    public static readonly IReadOnlySet<string> RemoteOptions = new HashSet<string>(StringComparer.Ordinal)
    {
        "--epochs", "--steps", "--lr", "--seq-len", "--batch", "--accumulate", "--eos", "--freeze", "--train-only", "--train-experts", "--train-expert-routes", "--device", "--warmup",
        "--schedule", "--min-lr", "--weight-decay", "--clip", "--eval-every", "--save-every", "--save-minutes", "--keep", "--seed",
        "--tf32", "--no-recompute", "--threads", "--max-minutes", "--component", "--data-mix",
        "--optimizer", "--sven-rank", "--sven-rtol", "--sven-kappa",
        "--soap-frequency", "--soap-ns-steps", "--soap-no-sqrt", "--soap-max-dim",
        "--rowan-trust", "--rowan-unit-gain", "--rowan-diag", "--rowan-diag-every", // gradient-concentration diagnostic (docs/rowan.md)
        "--tune", "--virtual-tokens", "--virtual-init", // prompt and prefix tuning (docs/prompt-prefix-tuning.md)
        PersonaTrainOptions.Mode, PersonaTrainOptions.Share, PersonaTrainOptions.Gate, PersonaTrainOptions.Lambda, PersonaTrainOptions.Mu,
        PersonaTrainOptions.Taps, PersonaTrainOptions.Hold, PersonaTrainOptions.HoldGain, PersonaTrainOptions.HoldMax,
        PersonaTrainOptions.MeasureEvery, PersonaTrainOptions.MaxTokens,
    };

    private static readonly HashSet<string> PathOptions = new(StringComparer.Ordinal)
    {
        "--data", "--eval", "--out", "--patch", "--bake", PersonaTrainOptions.Spec, PersonaTrainOptions.Data,
        "--validate", "--validate-classify", "--validate-classify-server",
    };

    /// <summary>The result options: a server's run keeps its patch alone, and the client asks for the rest when it ends
    /// (<c>POST …/bake</c>, then a commit).</summary>
    private static readonly HashSet<string> ResultFlags = new(StringComparer.Ordinal) { "--patch-only", "--in-place" };

    /// <summary>
    /// The <c>arguments</c> of a remote run: what <see cref="Start"/> writes after the container, without the paths
    /// (<c>--data --eval --out --patch</c>) and the nodes (the <c>tp</c> block, <see cref="RemoteTp"/>, or the <c>dp</c>
    /// block, <see cref="RemoteDp"/>), which the server fills in.
    /// </summary>
    public static List<string> RemoteArguments(TrainingSettings s)
    {
        var local = s.Clone();
        local.TpLocal = local.TpCapacities = "";
        local.DataParallel = false;
        var all = Start(local);
        var a = new List<string>();
        for (int i = 1; i < all.Count; i++)
        {
            if (PathOptions.Contains(all[i]))
            {
                i++;        // and its value
                continue;
            }
            if (ResultFlags.Contains(all[i]))
            {
                continue;
            }
            a.Add(all[i]);
        }
        return a;
    }

    /// <summary>A remote run's <c>tp</c> block, or null when it trains on the server's own device alone.</summary>
    public static System.Text.Json.Nodes.JsonObject? RemoteTp(TrainingSettings s)
    {
        var local = List(s.TpLocal);
        var nodes = List(s.TpNodes);
        if (s.DataParallel || (local.Count == 0 && nodes.Count == 0))
        {
            return null;
        }
        var tp = new System.Text.Json.Nodes.JsonObject
        {
            ["local"] = new System.Text.Json.Nodes.JsonArray(local.Select(d => (System.Text.Json.Nodes.JsonNode?)d).ToArray()),
            ["nodes"] = new System.Text.Json.Nodes.JsonArray(nodes.Select(n => (System.Text.Json.Nodes.JsonNode?)n).ToArray()),
        };
        var capacities = List(s.TpCapacities);
        if (capacities.Count > 0)
        {
            tp["capacities"] = new System.Text.Json.Nodes.JsonArray(capacities
                .Select(c => (System.Text.Json.Nodes.JsonNode?)double.Parse(c, NumberStyles.Float, CultureInfo.InvariantCulture)).ToArray());
        }
        return tp;
    }

    /// <summary>A remote run's <c>dp</c> block (docs/remote-training.md): the copies of the model beside the server's
    /// own and how they are brought together; null when the run is not data-parallel.</summary>
    public static System.Text.Json.Nodes.JsonObject? RemoteDp(TrainingSettings s)
    {
        var local = List(s.TpLocal);
        var nodes = List(s.TpNodes);
        if (!s.DataParallel || (local.Count == 0 && nodes.Count == 0))
        {
            return null;
        }
        var dp = new System.Text.Json.Nodes.JsonObject
        {
            ["local"] = new System.Text.Json.Nodes.JsonArray(local.Select(d => (System.Text.Json.Nodes.JsonNode?)d).ToArray()),
            ["nodes"] = new System.Text.Json.Nodes.JsonArray(nodes.Select(n => (System.Text.Json.Nodes.JsonNode?)n).ToArray()),
        };
        var capacities = List(s.TpCapacities);
        if (capacities.Count > 0)
        {
            dp["capacities"] = new System.Text.Json.Nodes.JsonArray(capacities
                .Select(c => (System.Text.Json.Nodes.JsonNode?)double.Parse(c, NumberStyles.Float, CultureInfo.InvariantCulture)).ToArray());
        }
        if (s.DpLocalSteps > 0)
        {
            dp["sync"] = "every:" + s.DpLocalSteps.ToString(CultureInfo.InvariantCulture);
            bool nesterov = s.DpOuter == "nesterov";
            if (nesterov) dp["outer"] = "nesterov";
            if (s.DpOuterLearningRate is { } rate) dp["outerLr"] = rate;
            if (nesterov && s.DpOuterMomentum is { } momentum) dp["outerMomentum"] = momentum;
        }
        if (s.DpWire == "bf16") dp["wire"] = "bf16";
        return dp;
    }

    /// <summary>A name a remote server takes for a run: [A-Za-z0-9._-]{1,64}, not "..".</summary>
    public static bool IsRemoteRunName(string name) =>
        Regex.IsMatch(name, "^[A-Za-z0-9._-]{1,64}$") && !name.Contains("..", StringComparison.Ordinal);

    /// <summary>
    /// What stops a run from starting on a remote server, beyond <see cref="Problems"/> (empty when it can start).
    /// Whether the model is in the server's store is asked of the server.
    /// </summary>
    public static List<string> RemoteProblems(TrainingSettings s)
    {
        var problems = new List<string>();
        string name = Path.GetFileName(s.RunDirectory.Trim().TrimEnd('/', '\\'));
        if (name.Length > 0 && !IsRemoteRunName(name))
        {
            problems.Add($"A run on a server is named with letters, digits, '.', '_' and '-' only (64 at most): '{name}' is not.");
        }
        if (s.StartPatch.Trim().Length > 0)
        {
            problems.Add("Starting from a patch is for runs on this computer: a server does not take a patch file.");
        }
        if (s.TrainRows.Trim().Length > 0)
        {
            problems.Add("Training only some rows (--train-rows) is for runs on this computer for now.");
        }
        foreach (var option in SplitArguments(s.ExtraArguments).Where(a => a.StartsWith("--", StringComparison.Ordinal)))
        {
            if (!RemoteOptions.Contains(option))
            {
                problems.Add($"Extra arguments: a server does not take {option} (it takes {string.Join(" ", RemoteOptions)}).");
            }
        }
        problems.AddRange(TrainingPersona.RemoteProblems(s));
        if (s.TrainLoaded)
        {
            // Trained in the server over the model it serves: one device there, its own loss.
            if (List(s.TpLocal).Count > 0 || List(s.TpNodes).Count > 0)
            {
                problems.Add("Training the loaded model trains it on the server alone: leave Devices and Cluster partners empty, or train its container instead.");
            }
            if (s.Persona.Enabled)
            {
                problems.Add("A persona run trains in a process of its own on the server: switch off Train the loaded model for it.");
            }
        }
        foreach (var node in List(s.TpNodes))
        {
            int colon = node.LastIndexOf(':');
            if (colon <= 0 || !int.TryParse(node[(colon + 1)..], NumberStyles.Integer, CultureInfo.InvariantCulture, out int port) || port is < 1 or > 65535)
            {
                problems.Add($"Cluster partners are written host:port: '{node}' is not.");
            }
        }
        return problems;
    }

    /// <summary>What is wrong with the Nodes settings, for a run here or on a server.</summary>
    public static List<string> NodeProblems(TrainingSettings s)
    {
        var problems = new List<string>();
        foreach (var device in List(s.TpLocal))
        {
            if (device != "cpu" && !(int.TryParse(device, NumberStyles.Integer, CultureInfo.InvariantCulture, out int d) && d >= 0))
            {
                problems.Add($"Devices are GPU numbers or cpu, separated by commas: '{device}' is neither.");
            }
        }
        if (s.DataParallel)
        {
            problems.AddRange(DataParallelProblems(s));
            return problems;
        }
        foreach (var capacity in List(s.TpCapacities))
        {
            if (!(double.TryParse(capacity, NumberStyles.Float, CultureInfo.InvariantCulture, out double gb) && gb > 0))
            {
                problems.Add($"Capacities are GB, more than 0: '{capacity}' is not.");
            }
        }
        return problems;
    }

    /// <summary>What is wrong with the settings of a run that trains copies of the model (data-parallel).</summary>
    private static List<string> DataParallelProblems(TrainingSettings s)
    {
        var problems = new List<string>();
        int copies = List(s.TpLocal).Count + (s.IsLocal ? 0 : List(s.TpNodes).Count);
        if (copies == 0)
        {
            problems.Add(s.IsLocal
                ? "Training copies of the model needs a device for each copy beside this one: name them under Devices (1, or 0,1), or choose to spread one model instead."
                : "Training copies of the model needs a device or a cluster partner for each copy beside the server's own: name them under Devices or Cluster partners, or choose to spread one model instead.");
        }
        var shares = new List<double>();
        foreach (var share in List(s.TpCapacities))
        {
            if (double.TryParse(share, NumberStyles.Float, CultureInfo.InvariantCulture, out double w) && w >= 0 && double.IsFinite(w))
            {
                shares.Add(w);
            }
            else
            {
                problems.Add($"Shares are numbers, 0 or more: '{share}' is not.");
            }
        }
        if (shares.Count > 0 && shares.Sum() <= 0)
        {
            problems.Add("Shares: some copy must train (they cannot all be 0).");
        }
        if (shares.Count > 0 && copies > 0 && shares.Count != copies + 1)
        {
            problems.Add($"Shares: one for each copy, the training machine's own first ({copies + 1} here), or none for equal shares.");
        }
        if (s.DpLocalSteps < 0)
        {
            problems.Add("Steps between averaging must be 1 or more (or every step).");
        }
        if (s.DpOuter is not ("avg" or "nesterov"))
        {
            problems.Add("The copies are averaged plainly (avg) or with Nesterov momentum (nesterov).");
        }
        if (s.DpOuterLearningRate is { } rate && !(rate > 0 && double.IsFinite(rate)))
        {
            problems.Add("The averaging rate must be more than 0.");
        }
        if (s.DpOuterMomentum is { } momentum && !(momentum >= 0 && momentum < 1))
        {
            problems.Add("The averaging momentum is from 0 up to, not including, 1.");
        }
        if (s.DpWire is not ("f32" or "bf16"))
        {
            problems.Add("The copies send f32 or bf16.");
        }
        if (s.StartPatch.Trim().Length > 0)
        {
            problems.Add("Starting from a patch cannot be combined with training copies: every copy would need the patch file. Make a model from the patch first.");
        }
        return problems;
    }

    /// <summary><c>train &lt;container&gt; --out &lt;run&gt; --resume</c>: the run's own saved options continue.
    /// <paramref name="nodes"/> names a data-parallel run's copies again (<see cref="TrainingRuns.ReadNodes"/>): amql-cli
    /// saves how they are averaged, not which devices they were.</summary>
    public static List<string> Resume(string container, string runDirectory, IEnumerable<string>? nodes = null) =>
        [container, "--out", runDirectory, "--resume", .. nodes ?? []];

    /// <summary>What a data-parallel run on this computer is given again when it resumes: its devices, their shares and
    /// the wire format. Empty for any other run.</summary>
    public static List<string> ResumeNodes(TrainingSettings s)
    {
        var a = new List<string>();
        if (!s.DataParallel || !s.IsLocal || List(s.TpLocal) is not { Count: > 0 } devices)
        {
            return a;
        }
        a.AddRange(["--dp-local", string.Join(',', devices)]);
        if (List(s.TpCapacities) is { Count: > 0 } shares) a.AddRange(["--dp-capacity", string.Join(',', shares)]);
        if (s.DpWire == "bf16") a.AddRange(["--dp-wire", "bf16"]);
        return a;
    }

    /// <summary><c>train check &lt;container&gt;</c>: is every operator of the model trainable, and do its gradients agree.</summary>
    public static List<string> Check(string container, string device = "auto")
    {
        var a = new List<string> { "check", container };
        if (device is "cuda" or "cpu")
        {
            a.Add("--device");
            a.Add(device);
        }
        return a;
    }

    /// <summary><c>train export &lt;run&gt; [--best] --bake &lt;dir&gt;</c>: a new container with the training in its weights.</summary>
    /// <summary><c>train export &lt;run&gt; [--best] --in-place</c>: the run's weights baked into the model it trained.</summary>
    public static List<string> ExportInPlace(string runDirectory, bool best)
    {
        var a = new List<string> { "export", runDirectory };
        if (best) a.Add("--best");
        a.Add("--in-place");
        return a;
    }

    public static List<string> Export(string runDirectory, bool best, string? bakeDirectory)
    {
        var a = new List<string> { "export", runDirectory };
        if (best) a.Add("--best");
        if (!string.IsNullOrWhiteSpace(bakeDirectory))
        {
            a.Add("--bake");
            a.Add(bakeDirectory.Trim());
        }
        return a;
    }

    /// <summary>The whole command line as text, for showing and copying.</summary>
    public static string CommandLine(IEnumerable<string> arguments) =>
        "amql-cli " + Command + " " + string.Join(' ', arguments.Select(a =>
            a.Length == 0 || a.Any(char.IsWhiteSpace) || a.Contains('"') ? "\"" + a.Replace("\"", "\\\"") + "\"" : a));

    /// <summary>
    /// What stops a run from starting, in words for the person filling the form in
    /// (empty when it can start). The CLI checks again; this only saves a model load
    /// before the first complaint.
    /// </summary>
    /// <param name="containerOnServer">The container is made on the run's server before it starts (by an earlier stage of a
    /// pipeline handed to a server): it is not looked for here.</param>
    public static List<string> Problems(TrainingSettings s, bool containerOnServer = false)
    {
        var problems = new List<string>();
        if (s.Container.Trim().Length == 0)
        {
            problems.Add("Choose the model to train.");
        }
        else if (!containerOnServer && !File.Exists(Path.Combine(s.Container.Trim(), "index.json")))
        {
            problems.Add($"{s.Container.Trim()} is not a container (it has no index.json).");
        }
        if (s.DataList.Count == 0)
        {
            problems.Add("Choose the training data file.");
        }
        foreach (var file in s.DataList.Where(f => !Amql.Hf.Datasets.DataFiles.Exists(f)))
        {
            problems.Add($"The training data file does not exist: {file}");
        }
        if (s.EvalFile.Trim().Length > 0 && !Amql.Hf.Datasets.DataFiles.Exists(s.EvalFile.Trim()))
        {
            problems.Add($"The held-out file does not exist: {s.EvalFile.Trim()}");
        }
        problems.AddRange(ValidationArguments.TrainProblems(s));
        if (s.RunDirectory.Trim().Length == 0)
        {
            problems.Add("Give the run a folder.");
        }
        else if (File.Exists(Path.Combine(s.RunDirectory.Trim(), TrainingRuns.LatestFile)))
        {
            problems.Add($"{s.RunDirectory.Trim()} already holds a run. Resume it from the list of runs, or give this one another name.");
        }
        if (s.Result == TrainingResult.NewModel && !s.Virtual)
        {
            string target = s.NewModel.Trim();
            if (target.Length == 0)
            {
                problems.Add(s.IsLocal ? "Give the new model a folder." : "Give the new model a name for the server's model store.");
            }
            else if (!s.IsLocal && !IsRemoteRunName(target))
            {
                problems.Add($"A model in a server's store is named with letters, digits, '.', '_' and '-' only: '{target}' is not.");
            }
            else if (s.IsLocal && s.Container.Trim().Length > 0 &&
                     string.Equals(Path.GetFullPath(target), Path.GetFullPath(s.Container.Trim()), StringComparison.OrdinalIgnoreCase))
            {
                problems.Add("The new model's folder is the model being trained: choose \"Update this model\" for that.");
            }
            else if (s.IsLocal && Directory.Exists(target) && Directory.EnumerateFileSystemEntries(target).Any())
            {
                problems.Add($"The new model's folder is not empty: {target}");
            }
        }
        if (s.Length == TrainingLength.Epochs && !(s.Epochs > 0))
        {
            problems.Add("Epochs must be more than 0.");
        }
        if (s.Length == TrainingLength.Steps && s.Steps < 1)
        {
            problems.Add("Steps must be at least 1.");
        }
        if (!(s.LearningRate > 0))
        {
            problems.Add("The learning rate must be more than 0.");
        }
        if (s.SeqLen < 2)
        {
            problems.Add("The sequence length must be at least 2 tokens.");
        }
        if (s.Batch < 1 || s.Accumulate < 1)
        {
            problems.Add("Batch and accumulation must be at least 1.");
        }
        if (s.Scope == TrainingScope.Custom)
        {
            if (s.TrainOnly.Trim().Length == 0 && s.Freeze.Trim().Length == 0)
            {
                problems.Add("A custom choice of weights needs a pattern to train or a pattern to keep fixed.");
            }
            foreach (var (label, text) in new[] { ("train only", s.TrainOnly), ("keep fixed", s.Freeze) })
            {
                foreach (var pattern in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    try
                    {
                        _ = new Regex(pattern);
                    }
                    catch (ArgumentException e)
                    {
                        problems.Add($"The '{label}' pattern {pattern} is not a regular expression: {e.Message}");
                    }
                }
            }
        }
        if (s.Scope == TrainingScope.Experts)
        {
            if (Patterns(s.TrainExperts).Count == 0)
            {
                problems.Add("Training chosen experts needs at least one: layer:expert, or a concept of the expert map (name or name:N).");
            }
            if (s.TrainRows.Trim().Length > 0)
            {
                problems.Add("Chosen experts are the run's whole choice of weights: they do not combine with training only some rows.");
            }
        }
        if (s.Virtual)
        {
            if (s.VirtualTokens is < 1 or > 4096)
            {
                problems.Add("Virtual tokens are 1 to 4096.");
            }
            if (s.OnPolicy || s.Classifying)
            {
                problems.Add("Prompt and prefix tuning train from data files: not with a teacher or a classifier.");
            }
            if (!s.IsLocal && s.TrainLoaded)
            {
                problems.Add("Prompt and prefix tuning train an adapter beside the model: choose the model from the store, not the loaded one.");
            }
            if (s.Scope != TrainingScope.Everything || s.TrainRows.Trim().Length > 0 || s.StartPatch.Trim().Length > 0)
            {
                problems.Add("Prompt and prefix tuning keep every weight fixed: leave the choice of weights at everything, with no rows and no starting patch.");
            }
        }
        if (s.Schedule is not ("cosine" or "linear" or "constant"))
        {
            problems.Add("The schedule is cosine, linear or constant.");
        }
        if (s.OnPolicy)
        {
            problems.AddRange(TeacherProblems(s));
        }
        if (s.TrainRows.Trim().Length > 0 && List(s.TpLocal).Count > 0)
        {
            // amql-cli trains some rows across copies that sum their gradients every step, and nowhere else.
            if (!s.DataParallel)
            {
                problems.Add("Training only some rows (--train-rows) runs on one device: leave Devices empty.");
            }
            else if (s.DpLocalSteps > 0)
            {
                problems.Add("Training only some rows (--train-rows) across copies needs them brought together every step: set Bring together to every step.");
            }
        }
        if (s.Classifying)
        {
            problems.AddRange(ClassifyProblems(s));
        }
        problems.AddRange(TrainingPersona.Problems(s));
        problems.AddRange(NodeProblems(s));
        return problems;
    }

    /// <summary>
    /// What is wrong with the settings of a run that classifies its data: the rules file (it loads, it fits each data
    /// file's columns, an output trains), the server and model, and what it cannot be combined with. The server
    /// and model chosen here and the overrides are put into the rules before they are checked, as the run would.
    /// </summary>
    public static List<string> ClassifyProblems(TrainingSettings s)
    {
        var problems = new List<string>();
        var c = s.Classify;
        string rulesFile = c.RulesFile.Trim();
        Amql.Classify.ClassifyRules? rules = null;
        if (rulesFile.Length == 0)
        {
            problems.Add("Choose the rules file that says how the classifier's decisions sort the data (New makes one).");
        }
        else if (!File.Exists(rulesFile))
        {
            problems.Add($"The rules file does not exist: {rulesFile}");
        }
        else
        {
            try
            {
                rules = Amql.Classify.ClassifyRules.Load(rulesFile);
            }
            catch (Exception e) when (e is Amql.Classify.ClassifyRulesException or IOException or UnauthorizedAccessException or
                                           InvalidOperationException or FormatException or JsonException)
            {
                problems.Add($"The rules file {rulesFile} does not load: {e.Message}");
            }
        }
        bool none = rules?.Classifier.IsNone == true;   // rules that ask no classifier need no server or model
        if (!none && c.Server.Trim().Length == 0)
        {
            problems.Add("Choose the server whose model classifies the data.");
        }
        else if (!none && c.ResolvedServer is null)
        {
            problems.Add($"The classifier's server '{c.Server.Trim()}' is not one Studio knows any more, nor an http:// or https:// address: choose it again.");
        }
        if (!none && c.Model.Trim().Length == 0)
        {
            problems.Add("Choose the model that classifies the data.");
        }
        if (rules is not null)
        {
            // The run puts what was chosen here over the file's own: check what it will run.
            var run = rules.Clone();
            if (c.ResolvedServer is { } server) run.Classifier.Server = server;
            if (c.Model.Trim().Length > 0) run.Classifier.Model = c.Model.Trim();
            if (c.Batch is { } b && ClassifyBatchOption is not null) run.Classifier.Batch = b;
            if (c.Concurrency is { } n && ClassifyConcurrencyOption is not null) run.Classifier.Concurrency = n;
            // Local files only: a dataset is checked when the run starts, not on the Hub at every keystroke.
            var files = s.DataList.Where(f => !Amql.Hf.Datasets.DataFiles.IsRemote(f) && File.Exists(f)).ToList();
            problems.AddRange(files.Count > 0 ? Amql.Classify.ClassifyPipeline.Problems(run, files) : run.Validate());
            if (!run.Outputs.Values.Any(o => o.Train))
            {
                problems.Add("The rules mark no output for training, so the run would have nothing to learn from: mark one output \"train\" in the rules (Edit…).");
            }
        }
        if (c.ReadAhead < 1)
        {
            problems.Add("Read-ahead must be at least 1 row.");
        }
        if (c.Batch is { } batch && batch is < 1 or > 1024)
        {
            problems.Add("Rows a request is 1 to 1024 (empty keeps the rules file's own).");
        }
        if (c.Concurrency is { } concurrency && concurrency is < 1 or > 64)
        {
            problems.Add("Requests at once is 1 to 64 (empty keeps the rules file's own).");
        }
        if (s.Length == TrainingLength.Epochs)
        {
            problems.Add("A run that classifies its data is as long as a number of steps, not epochs: how many rows the rules keep is not known " +
                         "until the classifier has seen them all, so a number of passes cannot be turned into steps. Choose Steps.");
        }
        if (s.OnPolicy)
        {
            problems.Add("Classifying the data and learning from a teacher cannot be combined: clear the teacher, or switch classification off.");
        }
        if (!s.IsLocal)
        {
            problems.Add("Classifying the data during training is for runs on this computer for now: a server does not take a rules file.");
        }
        if (List(s.TpLocal).Count > 0)
        {
            if (!s.DataParallel)
            {
                problems.Add("A run that classifies its data trains on one device: leave Devices empty.");
            }
            else if (s.DpLocalSteps > 0)
            {
                problems.Add("A run that classifies its data trains copies only when they are brought together every step: set Bring together to every step.");
            }
        }
        return problems;
    }

    /// <summary>What is wrong with the on-policy distillation settings of a run with a teacher.</summary>
    private static List<string> TeacherProblems(TrainingSettings s)
    {
        var problems = new List<string>();
        string teacher = s.Teacher.Trim();
        if (!s.IsLocal)
        {
            problems.Add("Learning from a teacher is for runs on this computer for now: a server does not take a teacher.");
        }
        else if (!File.Exists(Path.Combine(teacher, "index.json")))
        {
            problems.Add($"The teacher {teacher} is not a container (it has no index.json).");
        }
        if (s.Samples < 1)
        {
            problems.Add("Continuations per prompt must be at least 1.");
        }
        if (s.MaxNew < 1)
        {
            problems.Add("New tokens per continuation must be at least 1.");
        }
        else if (s.MaxNew >= s.SeqLen)
        {
            problems.Add($"New tokens per continuation ({s.MaxNew}) must be fewer than the sequence length ({s.SeqLen}), to leave room for the prompt.");
        }
        if (s.SyncEvery < 1)
        {
            problems.Add("Sync every must be at least 1 step.");
        }
        if (List(s.TpLocal).Count > 0)
        {
            problems.Add("Learning from a teacher trains on one device: leave Devices empty.");
        }
        return problems;
    }

    /// <summary>Splits typed arguments on spaces, keeping a quoted stretch whole.</summary>
    public static List<string> SplitArguments(string text)
    {
        var result = new List<string>();
        var current = new StringBuilder();
        bool quoted = false, any = false;
        foreach (char c in text)
        {
            if (c == '"')
            {
                quoted = !quoted;
                any = true;
            }
            else if (char.IsWhiteSpace(c) && !quoted)
            {
                if (any)
                {
                    result.Add(current.ToString());
                    current.Clear();
                    any = false;
                }
            }
            else
            {
                current.Append(c);
                any = true;
            }
        }
        if (any)
        {
            result.Add(current.ToString());
        }
        return result;
    }
}

/// <summary>One line of <c>train.log.jsonl</c>. Fields a kind does not carry are null.</summary>
public sealed record TrainLogEvent(string Kind, int Step)
{
    public double? Loss { get; init; }
    public double? Lr { get; init; }
    public double? GradNorm { get; init; }
    public double? Seconds { get; init; }
    public int? Tokens { get; init; }

    /// <summary>The held-out loss scored at this step, on a <c>step</c> line.</summary>
    public double? Eval { get; init; }

    public int? Steps { get; init; }
    public long? Parameters { get; init; }
    public long? Trained { get; init; }
    public int? Sequences { get; init; }
    public int? EvalSequences { get; init; }
    public string? Device { get; init; }
    public string? Path { get; init; }
    public string? Reason { get; init; }
    public string? Note { get; init; }
    public string? Checkpoint { get; init; }
    public DateTime? Time { get; init; }

    /// <summary>On a <c>rollout</c> line (on-policy distillation): the mean per-token reverse KL to the teacher of the
    /// continuations written, their mean length in tokens, and the share of them that ended on their own.</summary>
    public double? ReverseKl { get; init; }

    public double? MeanLength { get; init; }
    public double? Stopped { get; init; }

    /// <summary>On a <c>classify</c> line (a run that classifies its data): rows read from the data files, kept for
    /// training, dropped by the rules and failed, so far; rows classified a second; the seconds the trainer has waited
    /// for classified data; and whether every row has been classified.</summary>
    public long? RowsRead { get; init; }

    public long? Kept { get; init; }
    public long? Dropped { get; init; }
    public long? Failed { get; init; }
    public double? RowsPerSecond { get; init; }
    public double? WaitedSeconds { get; init; }
    public bool? Finished { get; init; }

    /// <summary>On a <c>classify</c> line: rows kept for training that gave no usable sequence.</summary>
    public long? Unusable { get; init; }

    /// <summary>On a <c>classify</c> line whose rules look for duplicates: rows that repeated an earlier row exactly,
    /// and nearly (no request was made for either). Null when the rules do not look for them.</summary>
    public long? ExactDuplicates { get; init; }

    public long? FuzzyDuplicates { get; init; }

    /// <summary>What a <c>classify-note</c> line says.</summary>
    public string? Message { get; init; }

    /// <summary>On a <c>validate</c> line (a run with --validate): the report of the validation at this step.</summary>
    public ValidationReportView? Validation { get; init; }
}

/// <summary>Reads the trainer's log lines.</summary>
public static class TrainLog
{
    public const string FileName = "train.log.jsonl";

    /// <summary>A line as an event, or null when it is empty, cut short or not a log line.</summary>
    public static TrainLogEvent? Parse(string line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }
        try
        {
            using var doc = JsonDocument.Parse(line);
            var o = doc.RootElement;
            if (o.ValueKind != JsonValueKind.Object || !o.TryGetProperty("kind", out var kind) || kind.ValueKind != JsonValueKind.String)
            {
                return null;
            }
            return new TrainLogEvent(kind.GetString()!, (int)(Long(o, "step") ?? 0))
            {
                Loss = Number(o, "loss"),
                Lr = Number(o, "lr"),
                GradNorm = Number(o, "gradNorm"),
                Seconds = Number(o, "seconds"),
                Tokens = (int?)Long(o, "tokens"),
                Eval = Number(o, "eval"),
                Steps = (int?)Long(o, "steps"),
                Parameters = Long(o, "parameters"),
                Trained = Long(o, "trained"),
                Sequences = (int?)Long(o, "sequences"),
                EvalSequences = (int?)Long(o, "evalSequences"),
                Device = Text(o, "device"),
                Path = Text(o, "path"),
                Reason = Text(o, "reason"),
                Note = Text(o, "note"),
                Checkpoint = Text(o, "checkpoint"),
                ReverseKl = Number(o, "reverseKl"),
                MeanLength = Number(o, "meanLength"),
                Stopped = Number(o, "stopped"),
                RowsRead = Long(o, "rowsRead"),
                Kept = Long(o, "kept"),
                Dropped = Long(o, "dropped"),
                Failed = Long(o, "failed"),
                RowsPerSecond = Number(o, "rowsPerSecond"),
                WaitedSeconds = Number(o, "waitedSeconds"),
                Unusable = Long(o, "unusable"),
                ExactDuplicates = Long(o, "exactDuplicates"),
                FuzzyDuplicates = Long(o, "fuzzyDuplicates"),
                Message = Text(o, "message"),
                Validation = kind.GetString() == "validate" ? ValidationReportView.Parse(o) : null,
                Finished = o.TryGetProperty("finished", out var fin) && fin.ValueKind is JsonValueKind.True or JsonValueKind.False ? fin.GetBoolean() : null,
                Time = Text(o, "time") is { } t && DateTime.TryParse(t, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at) ? at : null,
            };
        }
        catch (JsonException)
        {
            return null;
        }
    }

    // A loss that is not finite is written as the string "NaN" or "Infinity".
    private static double? Number(JsonElement o, string name) =>
        !o.TryGetProperty(name, out var v) ? null
        : v.ValueKind == JsonValueKind.Number ? v.GetDouble()
        : v.ValueKind == JsonValueKind.String && double.TryParse(v.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var d) ? d
        : null;

    private static long? Long(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out var d) ? (long)d : null;

    private static string? Text(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}

/// <summary>
/// Follows a log file the CLI is appending to: each call returns the complete
/// lines added since the last one. The file is opened for the read and closed
/// again, so it never stands in the writer's way, and a line still being
/// written is left for the next call.
/// </summary>
public sealed class TrainLogReader
{
    private readonly string _path;
    private long _offset;

    public TrainLogReader(string path) => _path = path;

    public string Path => _path;

    public List<TrainLogEvent> ReadNew()
    {
        var events = new List<TrainLogEvent>();
        foreach (var line in ReadNewLines())
        {
            if (TrainLog.Parse(line) is { } e)
            {
                events.Add(e);
            }
        }
        return events;
    }

    /// <summary>The complete lines added since the last read, as text (for a log of another kind: validate.log.jsonl).</summary>
    public List<string> ReadNewLines()
    {
        var lines = new List<string>();
        byte[] bytes;
        try
        {
            using var file = new FileStream(_path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (file.Length < _offset)
            {
                _offset = 0;        // the log was replaced by a shorter one
            }
            if (file.Length == _offset)
            {
                return lines;
            }
            file.Seek(_offset, SeekOrigin.Begin);
            bytes = new byte[file.Length - _offset];
            int read = 0;
            while (read < bytes.Length)
            {
                int n = file.Read(bytes, read, bytes.Length - read);
                if (n <= 0)
                {
                    break;
                }
                read += n;
            }
            if (read < bytes.Length)
            {
                Array.Resize(ref bytes, read);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return lines;       // not there yet, or busy for a moment
        }
        int end = Array.LastIndexOf(bytes, (byte)'\n');
        if (end < 0)
        {
            return lines;
        }
        _offset += end + 1;
        lines.AddRange(Encoding.UTF8.GetString(bytes, 0, end).Split('\n'));
        return lines;
    }
}

/// <summary>How a run's log says it ended.</summary>
public enum TrainingEnd
{
    /// <summary>The log does not end with an ending: the run is going, or was cut off.</summary>
    None,
    Paused,
    Finished,
}

public sealed record TrainingCheckpoint(int Step, string Path, double Seconds);

/// <summary>
/// The numbers a run shows, built up from its log events in order. A resumed
/// run's log carries on in the same file, so replaying the file from the start
/// gives the whole history; steps logged after the checkpoint a resume starts
/// from are dropped when the resume begins, because they are run again.
/// </summary>
public sealed class TrainingProgress
{
    private readonly Queue<(double Seconds, int Tokens)> _recent = new();

    public string? Device { get; private set; }
    public long Parameters { get; private set; }
    public long Trained { get; private set; }
    public int Sequences { get; private set; }
    public int EvalSequences { get; private set; }

    /// <summary>The last step done.</summary>
    public int Step { get; private set; }

    public int TotalSteps { get; private set; }
    public double? Loss { get; private set; }
    public double? EvalLoss { get; private set; }
    public double? BestEvalLoss { get; private set; }
    public int? BestEvalStep { get; private set; }
    public double? LearningRate { get; private set; }
    public double? GradNorm { get; private set; }

    /// <summary>On-policy distillation: the latest rollout's mean per-token reverse KL to the teacher, the mean
    /// length of its continuations and the share that ended on their own; null before a rollout.</summary>
    public double? ReverseKl { get; private set; }

    public double? RolloutMeanLength { get; private set; }
    public double? RolloutStopped { get; private set; }

    /// <summary>A run that classifies its data: true once a <c>classify</c> line has been read; then the totals it gave
    /// last (rows read, kept for training, dropped, failed), rows classified a second, the seconds the trainer has
    /// waited for classified data, and whether every row has been classified.</summary>
    public bool Classifying { get; private set; }

    public long ClassifyRowsRead { get; private set; }
    public long ClassifyKept { get; private set; }
    public long ClassifyDropped { get; private set; }
    public long ClassifyFailed { get; private set; }
    public double? ClassifyRowsPerSecond { get; private set; }
    public double? ClassifyWaitedSeconds { get; private set; }
    public bool ClassifyFinished { get; private set; }

    /// <summary>Rows kept for training that gave no usable sequence (the trainer's <c>unusable</c>).</summary>
    public long ClassifyUnusable { get; private set; }

    /// <summary>Rows the rules found to repeat an earlier row exactly, and nearly; null while no classify line has
    /// carried them (the rules do not look for duplicates). They are among the rows dropped.</summary>
    public long? ClassifyExactDuplicates { get; private set; }

    public long? ClassifyFuzzyDuplicates { get; private set; }

    /// <summary>"120 exact and 34 fuzzy duplicates", or empty when the rules do not look for them.</summary>
    public string ClassifyDuplicates => ClassifyExactDuplicates is null && ClassifyFuzzyDuplicates is null ? ""
        : $"{ClassifyExactDuplicates ?? 0:N0} exact and {ClassifyFuzzyDuplicates ?? 0:N0} fuzzy duplicates";

    /// <summary>"12,000 rows read · 9,100 kept for training · 2,800 dropped · 100 failed · 410 rows a second · the trainer
    /// waited 12 s for data"; empty before a classify line.</summary>
    public string ClassifySummary
    {
        get
        {
            if (!Classifying)
            {
                return "";
            }
            var parts = new List<string>
            {
                $"{ClassifyRowsRead:N0} rows read" + (ClassifyFinished ? " (all of them)" : ""),
                $"{ClassifyKept:N0} kept for training",
                $"{ClassifyDropped:N0} dropped" + (ClassifyDuplicates.Length > 0 ? $" ({ClassifyDuplicates})" : ""),
                $"{ClassifyFailed:N0} failed",
            };
            if (ClassifyUnusable > 0) parts.Add($"{ClassifyUnusable:N0} kept but unusable");
            if (ClassifyRowsPerSecond is { } rate && !ClassifyFinished) parts.Add($"{rate:N0} rows a second");
            if (ClassifyWaitedSeconds is { } waited) parts.Add($"the trainer waited {TrainingRuns.Duration(TimeSpan.FromSeconds(waited))} for data");
            return string.Join(" · ", parts);
        }
    }

    /// <summary>Learned tokens a second over the last few steps.</summary>
    public double? TokensPerSecond { get; private set; }

    /// <summary>Seconds a step, over the last few steps.</summary>
    public double? SecondsPerStep { get; private set; }

    public bool Started { get; private set; }
    public TrainingEnd End { get; private set; }
    public string? EndReason { get; private set; }
    public DateTime? LastEventTime { get; private set; }

    /// <summary>Training loss by step.</summary>
    public List<(int Step, double Loss)> LossPoints { get; } = new();

    /// <summary>Held-out loss by step (step 0 is the model before any training).</summary>
    public List<(int Step, double Loss)> EvalPoints { get; } = new();

    public List<TrainingCheckpoint> Checkpoints { get; } = new();

    /// <summary>The run's corpus validations (<c>validate</c> lines), oldest first: step 0, then every so many steps.</summary>
    public List<ValidationReportView> Validations { get; } = new();

    /// <summary>What the trainer said besides numbers: steps it skipped, a partial step dropped at a pause.</summary>
    public List<string> Notes { get; } = new();

    public double Fraction => TotalSteps <= 0 ? 0 : Math.Clamp(Step / (double)TotalSteps, 0, 1);

    /// <summary>The time left at the recent pace, or null before a step has been timed (or after the end).</summary>
    public TimeSpan? Remaining =>
        End == TrainingEnd.None && SecondsPerStep is { } s && TotalSteps > Step ? TimeSpan.FromSeconds(s * (TotalSteps - Step)) : null;

    public void Apply(TrainLogEvent e)
    {
        LastEventTime = e.Time ?? LastEventTime;
        switch (e.Kind)
        {
            case "start":
                Started = true;
                End = TrainingEnd.None;
                EndReason = null;
                Device = e.Device ?? Device;
                Parameters = e.Parameters ?? Parameters;
                Trained = e.Trained ?? Trained;
                Sequences = e.Sequences ?? Sequences;
                EvalSequences = e.EvalSequences ?? EvalSequences;
                TotalSteps = e.Steps ?? TotalSteps;
                Step = e.Step;
                LossPoints.RemoveAll(p => p.Step > e.Step);
                EvalPoints.RemoveAll(p => p.Step > e.Step);
                Checkpoints.RemoveAll(c => c.Step > e.Step);
                Validations.RemoveAll(v => (v.Step ?? 0) > e.Step);
                _gated.RemoveWhere(s => s > e.Step);
                Loss = LossPoints.Count > 0 ? LossPoints[^1].Loss : null;
                EvalLoss = EvalPoints.Count > 0 ? EvalPoints[^1].Loss : null;
                RecomputeBest();
                _recent.Clear();
                TokensPerSecond = null;
                SecondsPerStep = null;
                break;
            case "step":
                Step = e.Step;
                LearningRate = e.Lr;
                GradNorm = e.GradNorm;
                if (e.Loss is { } loss)
                {
                    Loss = loss;
                    Add(LossPoints, e.Step, loss);
                }
                if (e.Eval is { } eval)
                {
                    AddEval(e.Step, eval);
                }
                if (e.Seconds is > 0 and var seconds)
                {
                    _recent.Enqueue((seconds, e.Tokens ?? 0));
                    while (_recent.Count > 10)
                    {
                        _recent.Dequeue();
                    }
                    double total = _recent.Sum(r => r.Seconds);
                    SecondsPerStep = total / _recent.Count;
                    TokensPerSecond = _recent.Sum(r => (double)r.Tokens) / total;
                }
                break;
            case "eval":
                if (e.Loss is { } scored)
                {
                    AddEval(e.Step, scored);
                }
                break;
            case "validate":
                if (e.Validation is { } report)
                {
                    int at = report.Step ?? e.Step;
                    Validations.RemoveAll(v => (v.Step ?? 0) == at);
                    Validations.Add(report.Step is null ? new ValidationReportView
                    {
                        Step = at, Seconds = report.Seconds, Rows = report.Rows, Unusable = report.Unusable, Unclassified = report.Unclassified,
                        All = report.All, Classes = report.Classes, Files = report.Files, FailAbove = report.FailAbove, Baseline = report.Baseline,
                    } : report);
                    Validations.Sort((x, y) => (x.Step ?? 0).CompareTo(y.Step ?? 0));
                }
                break;
            case "rollout":
                ReverseKl = e.ReverseKl ?? ReverseKl;
                RolloutMeanLength = e.MeanLength ?? RolloutMeanLength;
                RolloutStopped = e.Stopped ?? RolloutStopped;
                break;
            case "classify":
                Classifying = true;
                ClassifyRowsRead = e.RowsRead ?? ClassifyRowsRead;
                ClassifyKept = e.Kept ?? ClassifyKept;
                ClassifyDropped = e.Dropped ?? ClassifyDropped;
                ClassifyFailed = e.Failed ?? ClassifyFailed;
                ClassifyRowsPerSecond = e.RowsPerSecond ?? ClassifyRowsPerSecond;
                ClassifyWaitedSeconds = e.WaitedSeconds ?? ClassifyWaitedSeconds;
                ClassifyFinished = e.Finished ?? ClassifyFinished;
                ClassifyUnusable = e.Unusable ?? ClassifyUnusable;
                ClassifyExactDuplicates = e.ExactDuplicates ?? ClassifyExactDuplicates;
                ClassifyFuzzyDuplicates = e.FuzzyDuplicates ?? ClassifyFuzzyDuplicates;
                break;
            case "classify-note":
                if (e.Message is { Length: > 0 } message)
                {
                    Notes.Add("Classifier: " + message);
                }
                break;
            case "checkpoint":
                Checkpoints.Add(new TrainingCheckpoint(e.Step, e.Path ?? "", e.Seconds ?? 0));
                break;
            case "persona-gate":
                // --persona-gate: this step's evaluation is not eligible for best/ (a trait outside its band). The line
                // comes before the evaluation it gates.
                _gated.Add(e.Step);
                RecomputeBest();
                break;
            case "skip":
                Step = e.Step;
                Notes.Add($"Step {e.Step} was skipped: {e.Reason}");
                break;
            case "pause":
                Notes.Add($"Pausing at step {e.Step}: {e.Note}");
                break;
            case "paused":
                Step = e.Step;
                End = TrainingEnd.Paused;
                EndReason = e.Reason;
                break;
            case "finished":
                Step = e.Step;
                End = TrainingEnd.Finished;
                EndReason = e.Reason;
                break;
        }
    }

    public void Apply(IEnumerable<TrainLogEvent> events)
    {
        foreach (var e in events)
        {
            Apply(e);
        }
    }

    /// <summary>The progress a log file holds so far (empty when there is no file).</summary>
    public static TrainingProgress FromLog(string path)
    {
        var progress = new TrainingProgress();
        progress.Apply(new TrainLogReader(path).ReadNew());
        return progress;
    }

    private void AddEval(int step, double loss)
    {
        EvalLoss = loss;
        Add(EvalPoints, step, loss);
        RecomputeBest();
    }

    /// <summary>The steps whose evaluation the persona gate ruled out of best/.</summary>
    private readonly HashSet<int> _gated = new();

    private void RecomputeBest()
    {
        BestEvalLoss = null;
        BestEvalStep = null;
        foreach (var (step, loss) in EvalPoints)
        {
            if (double.IsFinite(loss) && !_gated.Contains(step) && (BestEvalLoss is null || loss < BestEvalLoss))
            {
                BestEvalLoss = loss;
                BestEvalStep = step;
            }
        }
    }

    private static void Add(List<(int Step, double Loss)> points, int step, double loss)
    {
        if (points.Count > 0 && points[^1].Step == step)
        {
            points[^1] = (step, loss);
        }
        else
        {
            points.Add((step, loss));
        }
    }
}

/// <summary>What a run folder is, as far as its files say.</summary>
public enum TrainingRunState
{
    /// <summary>The folder was set up but no step was logged.</summary>
    NotStarted,

    /// <summary>Something is writing the log now.</summary>
    Running,
    Paused,
    Finished,

    /// <summary>The log stops without an ending and nothing is writing it: the process was stopped or died.</summary>
    Interrupted,
}

/// <summary>A run folder read from disk.</summary>
public sealed class TrainingRunInfo
{
    public required string Directory { get; init; }
    public string Name => Path.GetFileName(Directory.TrimEnd('/', '\\'));
    public TrainingRunState State { get; init; }

    /// <summary>The last step the log shows.</summary>
    public int Step { get; init; }

    public int TotalSteps { get; init; }

    /// <summary>The step of the latest complete checkpoint: where a resume starts. Null when there is none.</summary>
    public int? CheckpointStep { get; init; }

    public string? Container { get; init; }
    public string? Model { get; init; }
    public string? DataFile { get; init; }

    /// <summary>Every training data file run.json names, in order (one for a run from before lists of files).</summary>
    public IReadOnlyList<string> DataFiles { get; init; } = [];
    public string? EvalFile { get; init; }
    public DateTime? Started { get; init; }
    public double? Loss { get; init; }
    public double? BestEvalLoss { get; init; }
    public int? BestEvalStep { get; init; }

    /// <summary>The run kept its best held-out weights (<c>best/</c>), so an export can use them.</summary>
    public bool HasBest { get; init; }

    /// <summary>The run trains on a remote server and this folder mirrors it (<c>remote.json</c>); null for a run here.</summary>
    public RemoteRunLink? Remote { get; init; }

    public bool CanResume => CheckpointStep is not null && State is TrainingRunState.Paused or TrainingRunState.Interrupted;

    /// <summary>There are saved weights to make a model from, and nothing is training into them.</summary>
    public bool CanExport => CheckpointStep is not null && State != TrainingRunState.Running;

    /// <summary>One line for a list: "Paused at step 27 of 60 · loss 2.713".</summary>
    public string Summary
    {
        get
        {
            string of = TotalSteps > 0 ? $" of {TotalSteps}" : "";
            string head = State switch
            {
                TrainingRunState.Running => $"Running · step {Step}{of}",
                TrainingRunState.Finished => $"Finished · {Step} steps",
                TrainingRunState.Paused => $"Paused at step {Step}{of}",
                TrainingRunState.Interrupted when CheckpointStep is null => $"Interrupted at step {Step}{of}, before the first checkpoint: nothing to resume",
                TrainingRunState.Interrupted when CheckpointStep == Step => $"Interrupted at step {Step}{of}",
                TrainingRunState.Interrupted => $"Interrupted at step {Step}{of} · last saved at step {CheckpointStep}",
                _ => "Did not start",
            };
            if (Remote is not null && State is TrainingRunState.Interrupted or TrainingRunState.NotStarted)
            {
                // The mirror cannot tell a run still going on its server from one that stopped: the server can.
                head = Step > 0 ? $"Step {Step}{of} when last followed" : "Not followed yet";
            }
            return head +
                   (Remote is { } remote ? $" · on {remote.ServerName ?? remote.Server}" : "") +
                   (Loss is { } loss ? $" · loss {TrainingRuns.Loss(loss)}" : "") +
                   (BestEvalLoss is { } best ? $" · best held-out {TrainingRuns.Loss(best)} at step {BestEvalStep}" : "");
        }
    }
}

/// <summary>Run folders on disk: listing them, reading their state, naming new ones.</summary>
public static class TrainingRuns
{
    public const string RunFile = "run.json";
    public const string LatestFile = "latest.json";
    public const string PauseFile = "PAUSE";
    public const string BestFolder = "best";
    private const string StateFile = "state.json";

    public static string Loss(double loss) => double.IsFinite(loss) ? loss.ToString("0.000", CultureInfo.InvariantCulture) : "not finite";

    /// <summary>A duration for "time remaining": "45 s", "12 min", "3 h 05 min".</summary>
    public static string Duration(TimeSpan t) => t.TotalSeconds switch
    {
        < 90 => $"{Math.Max(0, t.TotalSeconds):0} s",
        < 5400 => $"{t.TotalMinutes:0} min",
        _ => $"{(int)t.TotalHours} h {t.Minutes:00} min",
    };

    /// <summary>
    /// True while a process has the file open for writing (the CLI keeps the log
    /// open for the whole run): then the file cannot be opened without sharing.
    /// </summary>
    public static bool IsBeingWritten(string path)
    {
        try
        {
            using var probe = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None);
            return false;
        }
        catch (FileNotFoundException)
        {
            return false;
        }
        catch (DirectoryNotFoundException)
        {
            return false;
        }
        catch (IOException)
        {
            return true;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>True when the folder is a run's (it has run.json or a log).</summary>
    public static bool IsRun(string directory) =>
        File.Exists(Path.Combine(directory, RunFile)) || File.Exists(Path.Combine(directory, TrainLog.FileName)) ||
        File.Exists(Path.Combine(directory, RemoteFile));

    /// <summary>The runs directly inside <paramref name="folder"/>, newest first.</summary>
    public static List<TrainingRunInfo> List(string folder, Func<string, bool>? isBeingWritten = null)
    {
        var runs = new List<TrainingRunInfo>();
        try
        {
            if (!Directory.Exists(folder))
            {
                return runs;
            }
            foreach (var dir in Directory.EnumerateDirectories(folder))
            {
                if (IsRun(dir))
                {
                    runs.Add(Describe(dir, isBeingWritten));
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // an unreadable folder lists what was read before it
        }
        return runs.OrderByDescending(r => r.Started ?? DateTime.MinValue).ThenBy(r => r.Name, StringComparer.OrdinalIgnoreCase).ToList();
    }

    /// <summary>
    /// Reads one run folder. Never throws: a file that is missing or damaged
    /// leaves its facts out. <paramref name="isBeingWritten"/> says whether a
    /// process is writing the log (the default asks the file system).
    /// </summary>
    public static TrainingRunInfo Describe(string directory, Func<string, bool>? isBeingWritten = null)
    {
        string? container = null, model = null, data = null, eval = null;
        List<string> dataFiles = [];
        DateTime? started = null;
        if (ReadJson(Path.Combine(directory, RunFile)) is { } run)
        {
            using (run)
            {
                var o = run.RootElement;
                container = Text(o, "container");
                model = Text(o, "model");
                data = Text(o, "data");
                if (o.TryGetProperty("data", out var list) && list.ValueKind == JsonValueKind.Array)
                {
                    dataFiles = list.EnumerateArray().Where(d => d.ValueKind == JsonValueKind.String).Select(d => d.GetString()!).ToList();
                    data = dataFiles.FirstOrDefault();
                }
                else if (data is not null)
                {
                    dataFiles = [data];
                }
                eval = Text(o, "eval");
                if (o.TryGetProperty("eval", out var evals) && evals.ValueKind == JsonValueKind.Array)
                {
                    // A held-out dataset of several files: the first stands for it.
                    eval = evals.EnumerateArray().Where(d => d.ValueKind == JsonValueKind.String).Select(d => d.GetString()!).FirstOrDefault();
                }
                if (Text(o, "started") is { } s && DateTime.TryParse(s, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at))
                {
                    started = at;
                }
            }
        }

        // The latest complete checkpoint, as the CLI finds it: latest.json names a folder that must exist.
        int? checkpointStep = null;
        string? checkpointDir = null;
        if (ReadJson(Path.Combine(directory, LatestFile)) is { } latest)
        {
            using (latest)
            {
                var o = latest.RootElement;
                if (Text(o, "checkpoint") is { } relative && Directory.Exists(Path.Combine(directory, relative)))
                {
                    checkpointDir = Path.Combine(directory, relative);
                    checkpointStep = o.TryGetProperty("step", out var st) && st.TryGetInt32(out int n) ? n : null;
                }
            }
        }

        string logPath = Path.Combine(directory, TrainLog.FileName);
        var progress = TrainingProgress.FromLog(logPath);
        bool writing = (isBeingWritten ?? IsBeingWritten)(logPath);
        int step = progress.Step, total = progress.TotalSteps;
        double? loss = progress.Loss;
        var end = progress.End;

        // Without a log (it was deleted, say) the checkpoint's own state still tells how the run stands.
        if (!progress.Started && checkpointDir is not null && ReadJson(Path.Combine(checkpointDir, StateFile)) is { } state)
        {
            using (state)
            {
                var o = state.RootElement;
                step = o.TryGetProperty("step", out var st) && st.TryGetInt32(out int n) ? n : checkpointStep ?? 0;
                if (o.TryGetProperty("options", out var options) && options.ValueKind == JsonValueKind.Object &&
                    options.TryGetProperty("steps", out var steps) && steps.TryGetInt32(out int t))
                {
                    total = t;
                }
                loss = o.TryGetProperty("lastLoss", out var last) && last.ValueKind == JsonValueKind.Number ? last.GetDouble() : null;
                bool finished = o.TryGetProperty("finished", out var f) && f.ValueKind == JsonValueKind.True;
                end = finished ? TrainingEnd.Finished : Text(o, "stoppedBecause") is not null ? TrainingEnd.Paused : TrainingEnd.None;
            }
        }
        checkpointStep ??= checkpointDir is not null ? step : null;

        var runState = writing ? TrainingRunState.Running
            : end == TrainingEnd.Finished ? TrainingRunState.Finished
            : end == TrainingEnd.Paused ? TrainingRunState.Paused
            : progress.Started || checkpointDir is not null ? TrainingRunState.Interrupted
            : TrainingRunState.NotStarted;

        return new TrainingRunInfo
        {
            Directory = directory,
            State = runState,
            Step = step,
            TotalSteps = total,
            CheckpointStep = checkpointStep,
            Container = container,
            Model = model,
            DataFile = data,
            DataFiles = dataFiles,
            EvalFile = eval,
            Started = started,
            Loss = loss,
            BestEvalLoss = progress.BestEvalLoss,
            BestEvalStep = progress.BestEvalStep,
            HasBest = Directory.Exists(Path.Combine(directory, BestFolder)),
            Remote = ReadRemote(directory),
        };
    }

    /// <summary>
    /// A name for a new run of <paramref name="container"/> on <paramref name="dataFile"/>
    /// that no folder in <paramref name="runsFolder"/> has yet: "model-data", then "model-data-2".
    /// </summary>
    public static string SuggestName(string runsFolder, string container, string dataFile)
    {
        string model = Path.GetFileName(container.TrimEnd('/', '\\'));
        string data = Amql.Hf.Datasets.DataFiles.Stem(dataFile);
        string stem = Clean(model.Length > 0 && data.Length > 0 ? model + "-" + data : model + data);
        if (stem.Length == 0)
        {
            stem = "run";
        }
        return Free(runsFolder, stem);
    }

    /// <summary><paramref name="stem"/>, or the first of stem-2, stem-3… that is not a folder (or file) in <paramref name="folder"/>.</summary>
    public static string Free(string folder, string stem)
    {
        string name = stem;
        for (int n = 2; Directory.Exists(Path.Combine(folder, name)) || File.Exists(Path.Combine(folder, name)); n++)
        {
            name = $"{stem}-{n}";
        }
        return name;
    }

    private static string Clean(string name)
    {
        var invalid = Path.GetInvalidFileNameChars();
        return new string(name.Select(c => invalid.Contains(c) || char.IsWhiteSpace(c) ? '_' : c).ToArray()).Trim('.', '_');
    }

    /// <summary>The file that marks a run folder as the mirror of a run on a remote server.</summary>
    public const string RemoteFile = "remote.json";

    /// <summary>The remote run a folder mirrors, or null for a run trained here (or a damaged file).</summary>
    public static RemoteRunLink? ReadRemote(string directory)
    {
        if (ReadJson(Path.Combine(directory, RemoteFile)) is not { } doc)
        {
            return null;
        }
        using (doc)
        {
            var o = doc.RootElement;
            if (Text(o, "server") is not { Length: > 0 } server || Text(o, "run") is not { Length: > 0 } run)
            {
                return null;
            }
            System.Text.Json.Nodes.JsonObject? tp = null;
            if (o.TryGetProperty("tp", out var t) && t.ValueKind == JsonValueKind.Object)
            {
                tp = System.Text.Json.Nodes.JsonNode.Parse(t.GetRawText()) as System.Text.Json.Nodes.JsonObject;
            }
            System.Text.Json.Nodes.JsonObject? dp = null;
            if (o.TryGetProperty("dp", out var d) && d.ValueKind == JsonValueKind.Object)
            {
                dp = System.Text.Json.Nodes.JsonNode.Parse(d.GetRawText()) as System.Text.Json.Nodes.JsonObject;
            }
            var result = Text(o, "result") switch
            {
                "new" => TrainingResult.NewModel,
                "patch" => TrainingResult.PatchOnly,
                _ => TrainingResult.UpdateModel,
            };
            return new RemoteRunLink(server, run)
            {
                ServerName = Text(o, "serverName"), Container = Text(o, "container"), Tp = tp, Dp = dp, Result = result, NewModel = Text(o, "newModel"),
                Datasets = o.TryGetProperty("datasets", out var ds) && ds.ValueKind == JsonValueKind.True,
                Over = Text(o, "over"),
                SaveTrained = o.TryGetProperty("saveTrained", out var st) && st.ValueKind == JsonValueKind.True,
                Orchestrated = Text(o, "orchestrated"),
            };
        }
    }

    /// <summary>Writes <c>remote.json</c>: <c>{ server, run }</c>, with the server's name, the container and the nodes beside.</summary>
    public static void WriteRemote(string directory, RemoteRunLink link)
    {
        Directory.CreateDirectory(directory);
        var o = new System.Text.Json.Nodes.JsonObject { ["server"] = link.Server, ["run"] = link.Run };
        if (link.ServerName is { } name) o["serverName"] = name;
        if (link.Container is { } container) o["container"] = container;
        if (link.Tp is { } tp) o["tp"] = tp.DeepClone();
        if (link.Dp is { } dp) o["dp"] = dp.DeepClone();
        o["result"] = link.Result switch { TrainingResult.NewModel => "new", TrainingResult.PatchOnly => "patch", _ => "update" };
        if (link.NewModel is { } newModel) o["newModel"] = newModel;
        if (link.Datasets) o["datasets"] = true;
        if (link.Over is { } over) o["over"] = over;
        if (link.SaveTrained) o["saveTrained"] = true;
        if (link.Orchestrated is { } orchestrated) o["orchestrated"] = orchestrated;
        File.WriteAllText(Path.Combine(directory, RemoteFile), o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>Studio's note of a local data-parallel run's copies, in the run folder: amql-cli is given them again on a resume.</summary>
    public const string NodesFile = "studio-nodes.json";

    /// <summary>Writes <see cref="NodesFile"/>: <c>{ "resume": ["--dp-local", "1", …] }</c>. Nothing for an empty list.</summary>
    public static void WriteNodes(string directory, IReadOnlyList<string> arguments)
    {
        if (arguments.Count == 0)
        {
            return;
        }
        Directory.CreateDirectory(directory);
        var o = new System.Text.Json.Nodes.JsonObject
        {
            ["resume"] = new System.Text.Json.Nodes.JsonArray(arguments.Select(a => (System.Text.Json.Nodes.JsonNode?)a).ToArray()),
        };
        File.WriteAllText(Path.Combine(directory, NodesFile), o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>The arguments <see cref="WriteNodes"/> kept, or none. Only <c>--dp-…</c> options and their values are
    /// taken: the file sits in a folder anything may write to.</summary>
    public static List<string> ReadNodes(string directory)
    {
        var a = new List<string>();
        if (ReadJson(Path.Combine(directory, NodesFile)) is not { } doc)
        {
            return a;
        }
        using (doc)
        {
            if (doc.RootElement.ValueKind != JsonValueKind.Object || !doc.RootElement.TryGetProperty("resume", out var list) ||
                list.ValueKind != JsonValueKind.Array)
            {
                return a;
            }
            var items = list.EnumerateArray().Select(x => x.ValueKind == JsonValueKind.String ? x.GetString()! : "").ToList();
            for (int i = 0; i + 1 < items.Count; i += 2)
            {
                if (items[i] is not ("--dp-local" or "--dp-capacity" or "--dp-wire") || items[i + 1].Length == 0 ||
                    items[i + 1].StartsWith('-') || !items[i + 1].All(c => char.IsAsciiLetterOrDigit(c) || c is ',' or '.'))
                {
                    return [];
                }
                a.AddRange([items[i], items[i + 1]]);
            }
        }
        return a;
    }

    /// <summary>Asks a running trainer to stop at the end of its step and save: an empty file named PAUSE in the run folder.</summary>
    public static void RequestPause(string runDirectory) =>
        File.WriteAllBytes(Path.Combine(runDirectory, PauseFile), Array.Empty<byte>());

    private static JsonDocument? ReadJson(string path)
    {
        try
        {
            return File.Exists(path) ? JsonDocument.Parse(File.ReadAllText(path)) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    private static string? Text(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}

/// <summary>A run on a remote server that a local run folder mirrors (<c>remote.json</c>).</summary>
/// <param name="Server">The remote server's id in Studio's settings.</param>
/// <param name="Run">The run's name on that server.</param>
public sealed record RemoteRunLink(string Server, string Run)
{
    /// <summary>The server's name when the run started, for the runs list when the server is no longer known.</summary>
    public string? ServerName { get; init; }

    /// <summary>The container's name in the server's model store.</summary>
    public string? Container { get; init; }

    /// <summary>The run's <c>tp</c> block, sent again on a resume; null for one device.</summary>
    public System.Text.Json.Nodes.JsonObject? Tp { get; init; }

    /// <summary>The run's <c>dp</c> block (copies of the model), sent again on a resume; null when it has none.</summary>
    public System.Text.Json.Nodes.JsonObject? Dp { get; init; }

    /// <summary>What Studio asks the server for when the run finishes: the trained container updated (the default,
    /// also for links written before there was a choice), a new container named <see cref="NewModel"/>, or nothing.</summary>
    public TrainingResult Result { get; init; } = TrainingResult.UpdateModel;

    /// <summary>The new container's name in the server's store, for <see cref="TrainingResult.NewModel"/>.</summary>
    public string? NewModel { get; init; }

    /// <summary>The run streams a Hugging Face dataset on the server: a resume sends the Hugging Face token again when
    /// the server is set to receive it (the server keeps none).</summary>
    public bool Datasets { get; init; }

    /// <summary>The loaded model the run trains in the server (<c>"over"</c>); null for a run over the store's container.</summary>
    public string? Over { get; init; }

    /// <summary>For a run over a loaded model updating it: the weights it is given are saved into its container too.</summary>
    public bool SaveTrained { get; init; }

    /// <summary>The run was handed to a server's pipeline, named here: that server starts it and puts its result into
    /// the store, so Studio following it only shows it (it bakes nothing).</summary>
    public string? Orchestrated { get; init; }
}

/// <summary>A quick look at a training data file: its kind and how many examples it holds.</summary>
public static class TrainingData
{
    public const string FormatHelp =
        "One file: JSONL of {\"prompt\", \"completion\"} (only the completion is learned; render the prompt with the model's chat template first), " +
        "JSONL of {\"text\"} (every token is learned), Parquet with those columns, or anything else as plain text. " +
        "Dataset… adds a Hugging Face dataset, streamed from the Hub as the run reads it.";

    /// <summary>The data help for a run with a teacher, whose data files are prompts alone.</summary>
    public const string PromptsHelp =
        "With a teacher, each file is JSONL of {\"prompt\"} (render it with the model's chat template first): the model writes its own " +
        "continuations and the teacher grades every token. A \"completion\" is ignored.";

    private const long CountLimitBytes = 256L << 20;

    /// <summary>
    /// "128 examples of prompt and completion", "40 lines of text", "plain text, 1.2 MB" —
    /// or what is wrong with the file, as the CLI would find on its first line. Reads the
    /// file once; one larger than 256 MB is described by its size alone. With <paramref name="prompts"/> (a run with a
    /// teacher) the file is read as prompts alone.
    /// </summary>
    public static string Describe(string path, bool prompts = false)
    {
        try
        {
            if (Amql.Hf.Datasets.DataFiles.IsRemote(path) || Amql.Hf.Datasets.DataFiles.IsParquet(path))
            {
                return DescribeRecords(path, prompts);
            }
            var info = new FileInfo(path);
            if (!info.Exists)
            {
                return "The file does not exist.";
            }
            string size = Size(info.Length);
            bool jsonl = path.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".json", StringComparison.OrdinalIgnoreCase);
            if (!jsonl && prompts)
            {
                return "A run with a teacher takes JSONL of {\"prompt\"}: this is not a .jsonl file.";
            }
            if (!jsonl)
            {
                return $"Plain text, {size}: cut into windows of the sequence length, every token learned.";
            }
            if (info.Length > CountLimitBytes)
            {
                return $"JSONL, {size} (too large to count here).";
            }
            int examples = 0;
            string? kind = null;
            foreach (var line in File.ReadLines(path))
            {
                if (line.Trim().Length == 0)
                {
                    continue;
                }
                examples++;
                if (kind is not null)
                {
                    continue;
                }
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var o = doc.RootElement;
                    kind = o.ValueKind != JsonValueKind.Object ? "?"
                        : prompts ? (o.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String ? "prompts" : "?")
                        : o.TryGetProperty("text", out _) ? "text"
                        : o.TryGetProperty("prompt", out _) && o.TryGetProperty("completion", out _) ? "pairs"
                        : "?";
                }
                catch (JsonException)
                {
                    return "The first line is not JSON. A .jsonl file holds one JSON object a line; name the file .txt to train on it as plain text.";
                }
            }
            string count = examples == 1 ? "1 example" : $"{examples:N0} examples";
            return kind switch
            {
                null => "The file is empty.",
                "prompts" => $"{(examples == 1 ? "1 prompt" : $"{examples:N0} prompts")} ({size}): the model writes the continuations and the teacher grades them.",
                _ when prompts => "The first line has no \"prompt\": a run with a teacher needs one on each line.",
                "text" => $"{count} of text ({size}): every token is learned.",
                "pairs" => $"{count} of prompt and completion ({size}): only the completions are learned.",
                _ => "The first line has neither \"text\" nor \"prompt\" and \"completion\".",
            };
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or HttpRequestException or NotSupportedException or InvalidDataException)
        {
            return $"Could not read the file: {e.Message}";
        }
    }

    /// <summary>
    /// A Hugging Face dataset or a Parquet file in words: how many files and bytes, and what its first file holds, read
    /// from Parquet's footer (its columns and rows) or a JSONL file's first line. Nothing is downloaded but those.
    /// </summary>
    private static string DescribeRecords(string path, bool prompts)
    {
        string first = path, where = "";
        if (Amql.Hf.Datasets.DataFiles.IsRemote(path))
        {
            var r = Amql.Hf.Datasets.HfDatasets.Resolve(path);
            if (r.Files.Count == 0)
            {
                return "The dataset has no data files for this choice.";
            }
            first = r.Files[0].Id;
            where = $"{(r.Files.Count == 1 ? "1 file" : $"{r.Files.Count:N0} files")} of {r.Ref.Repo}, {Size(r.Files.Sum(f => f.Size))}, " +
                    "streamed from the Hub (nothing saved): ";
        }
        string? kind;
        string count;
        if (Amql.Hf.Datasets.DataFiles.IsParquet(first))
        {
            using var stream = Amql.Hf.Datasets.DataFiles.OpenRead(first, 1 << 16, FileOptions.RandomAccess);
            using var reader = Amql.Hf.Parquet.ParquetReader.Open(stream, Amql.Hf.Datasets.DataFiles.Name(first));
            var columns = reader.Columns.Select(c => c.Split('.')[0]).ToHashSet(StringComparer.Ordinal);
            kind = prompts ? (columns.Contains("prompt") ? "prompts" : "?")
                : columns.Contains("text") ? "text"
                : columns.Contains("prompt") && columns.Contains("completion") ? "pairs" : "?";
            count = $"{reader.RowCount:N0} rows{(where.Length > 0 ? " in the first file" : "")}";
            if (kind == "?")
            {
                return where + $"Parquet with the columns {string.Join(", ", columns.Take(12))}: " +
                       (prompts ? "a run with a teacher needs a \"prompt\" column." : "training needs \"text\", or \"prompt\" and \"completion\".");
            }
        }
        else if (Amql.Hf.Datasets.DataFiles.IsRecords(first))
        {
            string? line = Amql.Hf.Datasets.DataFiles.ReadLines(first).FirstOrDefault(l => l.Trim().Length > 0);
            if (line is null)
            {
                return where + "The first file is empty.";
            }
            try
            {
                using var doc = JsonDocument.Parse(line);
                var o = doc.RootElement;
                kind = o.ValueKind != JsonValueKind.Object ? "?"
                    : prompts ? (o.TryGetProperty("prompt", out _) ? "prompts" : "?")
                    : o.TryGetProperty("text", out _) ? "text"
                    : o.TryGetProperty("prompt", out _) && o.TryGetProperty("completion", out _) ? "pairs" : "?";
            }
            catch (JsonException)
            {
                return where + "The first line is not JSON.";
            }
            count = "JSON lines";
            if (kind == "?")
            {
                return where + (prompts ? "The first line has no \"prompt\"." : "The first line has neither \"text\" nor \"prompt\" and \"completion\".");
            }
        }
        else
        {
            return prompts ? where + "A run with a teacher takes JSONL or Parquet of {\"prompt\"}."
                : where + "plain text: cut into windows of the sequence length, every token learned.";
        }
        return where + kind switch
        {
            "prompts" => $"prompts ({count}): the model writes the continuations and the teacher grades them.",
            "text" => $"text ({count}): every token is learned.",
            _ => $"prompt and completion ({count}): only the completions are learned.",
        };
    }

    /// <summary>The data help for a run that classifies its data, whose data files are plain data.</summary>
    public const string PlainHelp =
        "With classification on, each file is plain data: CSV, TSV, JSON lines or a JSON document, of any size and with any columns " +
        "(.gz too). The format and columns are detected; the rules file says what the classifier is shown and which rows are trained on.";

    /// <summary>
    /// "CSV, comma between fields, with a header: 3 columns (question, answer, id), 50 rows sampled, 1.2 MB" — how
    /// <see cref="Amql.Classify.DataFormat.Detect"/> reads the start of the file — or what is wrong with it.
    /// </summary>
    public static string DescribePlain(string path)
    {
        try
        {
            if (!Amql.Hf.Datasets.DataFiles.Exists(path))
            {
                return "The file does not exist.";
            }
            var d = Amql.Classify.DataFormat.Detect(path);
            return DescribePlain(d);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException or InvalidDataException or JsonException
                                      or HttpRequestException or NotSupportedException)
        {
            return $"Could not read the file: {e.Message}";
        }
    }

    /// <summary>A detection in words (see <see cref="DescribePlain(string)"/>).</summary>
    public static string DescribePlain(Amql.Classify.DetectedData d)
    {
        string format = d.Format switch
        {
            "csv" => "CSV",
            "tsv" => "TSV",
            "jsonl" => "JSON lines",
            "json" => d.RecordPath is { Length: > 0 } recordPath ? $"a JSON document (records in {recordPath})" : "a JSON document",
            "parquet" => "Parquet",
            _ => d.Format,
        };
        var head = new StringBuilder(format);
        if (d.Compressed)
        {
            head.Append(", gzip-compressed");
        }
        if (d.Format is "csv" or "tsv")
        {
            if (d.Delimiter is { } delimiter && !(d.Format == "tsv" && delimiter == '\t'))
            {
                string name = delimiter switch { ',' => "comma", ';' => "semicolon", '|' => "pipe", '\t' => "tab", _ => $"'{delimiter}'" };
                head.Append($", {name} between fields");
            }
            head.Append(d.Header ? ", with a header" : ", no header row (columns named column1, column2…)");
        }
        int shown = Math.Min(d.Columns.Count, 12);
        string columns = d.Columns.Count == 0 ? "no columns found"
            : $"{d.Columns.Count} column{(d.Columns.Count == 1 ? "" : "s")} ({string.Join(", ", d.Columns.Take(shown).Select(c => c.Name))}" +
              (d.Columns.Count > shown ? $" and {d.Columns.Count - shown} more" : "") + ")";
        string rows = d.Sample.Count == 1 ? "1 row sampled" : $"{d.Sample.Count:N0} rows sampled";
        return $"{head}: {columns}, {rows}, {Size(d.FileBytes)}" + (d.Sample.Count == 0 ? ". The file holds no rows." : ".");
    }

    /// <summary>The columns detection finds in the files, in order of first appearance, each once; files that cannot be
    /// read add none.</summary>
    public static List<string> PlainColumns(IEnumerable<string> files)
    {
        var columns = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var file in files)
        {
            try
            {
                if (!File.Exists(file))
                {
                    continue;
                }
                foreach (var column in Amql.Classify.DataFormat.Detect(file).Columns)
                {
                    if (seen.Add(column.Name))
                    {
                        columns.Add(column.Name);
                    }
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException or InvalidDataException or JsonException)
            {
                // a file that cannot be read offers no columns
            }
        }
        return columns;
    }

    /// <summary>
    /// What a rules file does, in a few lines: the classifier and what it is shown, each output with its row format and
    /// whether it trains, and how many rules there are.
    /// </summary>
    public static string DescribeRules(Amql.Classify.ClassifyRules rules)
    {
        var lines = new List<string>();
        var c = rules.Classifier;
        string shownTo;
        if (c.IsNone)
        {
            shownTo = "No classifier (kind none): no server or model is used; the rules sort the rows on their columns alone.";
        }
        else if (c.IsDecisions)
        {
            int questions = c.Questions?.Count ?? 0;
            string state = c.StateColumns is { Count: > 0 } stateColumns ? "the columns " + string.Join(", ", stateColumns)
                : c.State is { Length: > 0 } template ? Quote(template)
                : "(no state)";
            shownTo = $"Decisions: each row's state is {state}; {questions} question{(questions == 1 ? "" : "s")}" +
                      (c.AnswerQuestion is { Length: > 0 } answer ? $", the label is the answer to {answer}" : "") + ".";
        }
        else if (c.Premise is { Length: > 0 } || c.Hypothesis is { Length: > 0 })
        {
            shownTo = $"Classify pairs: premise {Quote(c.Premise ?? "")}, hypothesis {Quote(c.Hypothesis ?? "")}.";
        }
        else
        {
            shownTo = $"Classify: each row is shown as {Quote(c.Text ?? "")}.";
        }
        lines.Add(shownTo);
        foreach (var (name, output) in rules.Outputs)
        {
            string record = output.Record is { Count: > 0 } r ? "fields " + string.Join(", ", r.Keys) : "every column, then label and confidence";
            lines.Add($"Output {name}: {output.Format}, {record}" + (output.Train ? ", trained on." : ", kept, not trained on.") +
                      (output.HeldOut is { } held ? $" A share of {held.Share.ToString("0.####", CultureInfo.InvariantCulture)} is held out into {Amql.Classify.OutputSpec.HeldOutName(name)}, never trained on." : ""));
        }
        if (rules.Outputs.Count == 0)
        {
            lines.Add("No outputs.");
        }
        string otherwise = rules.Otherwise.Output is { } rest ? $"the rest go to {rest}" : "the rest are dropped";
        lines.Add($"{Count(rules.Before.Count, "rule")} before the classifier, {Count(rules.Rules.Count, "rule")} on its decision; {otherwise}.");
        return string.Join(Environment.NewLine, lines);
    }

    private static string Count(int n, string what) => n == 1 ? $"1 {what}" : $"{n} {what}s";

    private static string Quote(string template)
    {
        string flat = template.Replace("\r", "").Replace("\n", "\\n");
        return "\"" + (flat.Length > 80 ? flat[..77] + "…" : flat) + "\"";
    }

    private static string Size(long bytes) => bytes switch
    {
        >= 1L << 30 => $"{bytes / (double)(1L << 30):0.0} GB",
        >= 1L << 20 => $"{bytes / (double)(1L << 20):0.0} MB",
        >= 1L << 10 => $"{bytes / 1024.0:0} KB",
        _ => $"{bytes} B",
    };
}

/// <summary>What the Train page remembers between sessions (in settings.json).</summary>
public sealed class TrainingPageSettings
{
    /// <summary>The form as it was last left.</summary>
    public TrainingSettings Form { get; set; } = new();

    /// <summary>The folder runs are listed from and new runs go into; empty for the default.</summary>
    public string RunsFolder { get; set; } = string.Empty;

    /// <summary>False once the run name has been typed by hand, so choosing a model or file no longer renames it.</summary>
    public bool AutoName { get; set; } = true;
}
