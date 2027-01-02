using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Amql.Cli;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Scheduling;
using Amql.Vindex3;

namespace Amql.Server;

/// <summary>What a loaded container can answer. Decided once, from the
/// container's recorded facts — an endpoint is only offered for a container
/// that can actually serve it.</summary>
[Flags]
public enum Capability
{
    None = 0,
    Decisions = 1,
    Chat = 2,
    Embeddings = 4,
    Classification = 8,
    Transcription = 16,
    Speech = 32,

    /// <summary>Chat replies said in the model's own voice (a speech generator beside it).</summary>
    SpokenReplies = 64,

    /// <summary>Audio in chat: the model hears clips itself (an audio encoder on its chat path).</summary>
    Hearing = 128,
    ImageGeneration = 256,

    /// <summary>A micromodel (docs/micromodels.md): a small network that learns in real time, served at
    /// <c>/amql/micromodels/{id}</c> rather than by the inference endpoints.</summary>
    Micromodel = 512,
}

/// <summary>
/// One container held open by the server, with the engines its capabilities
/// need. The runtimes keep per-sequence state (KV cache, recurrent state), so
/// every request takes <see cref="Gate"/> — one request per model at a time.
/// </summary>
public sealed partial class ModelHost : IDisposable
{
    private readonly Vindex3Container _container;
    private readonly OperandStore? _store;

    public string Id { get; }
    public string Path { get; }

    /// <summary>The container its settings name, whose folder keeps its adapters (<see cref="ModelAdapters"/>):
    /// <see cref="Path"/>, or the original of the 4-bit copy that is served.</summary>
    internal string ContainerFolder
    {
        get => _containerFolder ?? Path;
        set => _containerFolder = value;
    }

    private string? _containerFolder;
    public Capability Capabilities { get; private set; }
    public long Created { get; }
    private readonly SemaphoreSlim _gate;
    // Prepare resolves the engine once, before the first turn (also with --no-warm).
    public SemaphoreSlim Gate => Decisions is ISharedDecisionEngine { Independent: true }
        ? DecisionQueue.Gate : _gate;

    /// <summary>Requests a batching model accepts at once: a batch running and
    /// the rest waiting their turn inside the scheduler.</summary>
    public const int BatchQueue = 64;

    /// <summary>One request at a time across models using the shared CUDA context: the
    /// native kernels stage through process-wide device buffers, so two
    /// sessions on the GPU at once would overwrite each other's activations.
    /// On the CPU each model has its own gate and different models run in parallel.</summary>
    public static SemaphoreSlim DeviceGate { get; } = new(1, 1);

    // One queue per independent execution path. The gate protects its deadline.
    // Isolated requests go immediately. Under sustained traffic leave time
    // for decode, checking frequently so the delay ends when replies stop.
    private sealed class BackgroundQueue(int rest, int capMs)
    {
        public SemaphoreSlim Gate { get; } = new(1, 1);
        private long _next;

        public async Task Pace(CancellationToken cancel)
        {
            while (GpuGovernor.Shared.HasForegroundWork || DeviceTurns.ScheduledWithin(StepGapSeconds))
            {
                double ms = (_next - System.Diagnostics.Stopwatch.GetTimestamp())
                    * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                if (ms < 1) break;
                await Task.Delay((int)Math.Min(ms, 10), cancel);
            }
        }

        public void Note(long started)
        {
            long end = System.Diagnostics.Stopwatch.GetTimestamp();
            _next = end + Math.Min((end - started) * rest, System.Diagnostics.Stopwatch.Frequency * capMs / 1000);
        }
    }

    private static readonly BackgroundQueue EmbeddingQueue = new(24, 100);
    private static readonly BackgroundQueue DecisionQueue = new(24, 1000);
    internal bool IndependentEmbedding => ReferenceEquals(Gate, EmbeddingQueue.Gate);
    internal static Task PaceEmbedding(CancellationToken cancel) => EmbeddingQueue.Pace(cancel);
    internal static void NoteEmbedding(long started) => EmbeddingQueue.Note(started);

    /// <summary><see cref="DeviceGate"/> as the batch scheduler and a cluster's engines take it: it
    /// knows which thread holds it, so a distributed engine lets it go while it waits on a link
    /// (docs/server.md, "The device gate").</summary>
    public static Amql.Inference.Distributed.TpDeviceGate DeviceTurns { get; } = new(DeviceGate);

    /// <summary>What a model served across a cluster does not do that a local one does.</summary>
    public static readonly IReadOnlyList<string> DistributedLimits =
    [
        "images: the vision tower does not run across nodes",
        "one request at a time (--no-batch, the dense adapter form): a distributed model is served by the batch scheduler only",
    ];

    /// <summary>Whether its generator runs on a cluster's engine.</summary>
    public bool Distributed { get; private init; }

    /// <summary>Whether this model waits behind the others (see <see cref="DeviceGate"/>).</summary>
    public bool SharesDevice => ReferenceEquals(Gate, DeviceGate);

    /// <summary>Takes <see cref="Gate"/> for one request. A speech or transcription model on the shared device
    /// goes ahead of models waiting their turn (<see cref="Amql.Inference.Distributed.TpDeviceGate.EnterUrgentAsync"/>):
    /// someone is listening for it, while a chat model's reply only pauses between its steps or prompt slices.</summary>
    public async Task EnterAsync(CancellationToken cancel)
    {
        if (ReferenceEquals(Gate, DecisionQueue.Gate))
        {
            await DecisionQueue.Gate.WaitAsync(cancel);
            try
            {
                await DecisionQueue.Pace(cancel);
                _turnStarted = System.Diagnostics.Stopwatch.GetTimestamp();
            }
            catch
            {
                DecisionQueue.Gate.Release();
                throw;
            }
            return;
        }
        if (Rest() is var rest && rest > TimeSpan.Zero)
        {
            await Task.Delay(rest, cancel);
        }
        // A batching model's scheduler tells the governor of each reply itself.
        var demand = !SharesDevice ? null : GpuGovernor.Shared.Open(
            Speaks ? GpuWork.Speech : GpuWork.Interactive);
        bool urgent = Urgent;
        try
        {
            await (urgent ? DeviceTurns.EnterUrgentAsync(cancel) : Gate.WaitAsync(cancel));
        }
        catch
        {
            demand?.Dispose();
            throw;
        }
        if (demand is not null)
        {
            // One holder at a time: the device gate is held from here to Exit.
            _demand = demand;
            _urgentTurn = urgent;
            _turnStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        }
    }

    private bool _urgentTurn;
    private long _turnStarted, _turnEnded, _turnTicks;

    private GpuDemand? _demand;

    /// <summary>Gives back what <see cref="EnterAsync"/> took.</summary>
    public void Exit()
    {
        if (ReferenceEquals(Gate, DecisionQueue.Gate))
            DecisionQueue.Note(_turnStarted);
        if (SharesDevice)
        {
            Interlocked.Exchange(ref _demand, null)?.Dispose();
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            Volatile.Write(ref _turnTicks, now - _turnStarted);
            Volatile.Write(ref _turnEnded, now);
        }
        if (SharesDevice && _urgentTurn)
        {
            DeviceTurns.ExitUrgent();
        }
        else
        {
            Gate.Release();
        }
    }

    private bool Speaks => Recognizer is not null || Synthesizer is not null;

    /// <summary>Whether its turns go ahead of the models waiting for theirs: someone listens for speech, and an
    /// agent waits for a decision before it goes on.</summary>
    private bool Urgent => SharesDevice && (Speaks || Decisions is not null);

    /// <summary>The part of a decision turn's time that replies being written get before the next one. Decisions can
    /// come without end (a table being sorted), and each would otherwise leave a reply one step.</summary>
    private const double DecisionRest = 0.25;

    /// <summary>How long after a scheduler's last step its replies are taken to be still going.</summary>
    private const double StepGapSeconds = 0.02;

    /// <summary>What is left of the rest a decision model owes the replies beside it; zero when there are none.</summary>
    private TimeSpan Rest()
    {
        if (Speaks || Decisions is null || !SharesDevice || !DeviceTurns.ScheduledWithin(StepGapSeconds))
        {
            return TimeSpan.Zero;
        }
        double owed = Volatile.Read(ref _turnTicks) * DecisionRest - (System.Diagnostics.Stopwatch.GetTimestamp() - Volatile.Read(ref _turnEnded));
        return owed > 0 ? TimeSpan.FromSeconds(owed / System.Diagnostics.Stopwatch.Frequency) : TimeSpan.Zero;
    }

    /// <summary>The decision requests waiting for this model, read together; null where its engine takes one at a time.</summary>
    internal SharedTurns<PreparedDecision>? DecisionTurns { get; private init; }

    /// <summary>This model's own defaults for requests that leave a setting
    /// out; what it leaves unset falls back to the server's.</summary>
    public ModelDefaults Defaults { get; private set; } = new();

    /// <summary>The defaults this server was told for the model, without what the container adds (<see cref="Settings"/>,
    /// then its makers' <c>generation_config.json</c>).</summary>
    internal ModelDefaults OwnDefaults { get; private init; } = new();

    /// <summary>The settings the model carries (<see cref="ModelSettings"/>), as they apply now. Those read at load keep
    /// their old effect until the model loads again (<see cref="LoadedSettings"/>).</summary>
    public ModelSettings Settings { get; private set; } = ModelSettings.Empty;

    /// <summary>The settings as they were when the model loaded.</summary>
    internal ModelSettings LoadedSettings { get; private init; } = ModelSettings.Empty;

    /// <summary>Applies changed settings to the running model, from its next step on.</summary>
    internal void Apply(ModelSettings settings)
    {
        Settings = settings;
        Defaults = GenerationDefaults.Fill(GenerationDefaults.Fill(OwnDefaults, settings), Path);
        if (Generator is { } g)
        {
            g.Settings = settings;
        }
    }

    /// <summary>The names of the Entail adapters running beside the model (for a batching model, the live set).</summary>
    public IReadOnlyList<string> AdapterNames => Generator?.Live is { } live ? live.Current.Select(a => a.Name).ToArray() : _loadedAdapterNames;

    private IReadOnlyList<string> _loadedAdapterNames = Array.Empty<string>();

    /// <summary>The n-gram packs in the container's <c>ngram/</c> folder, kept current while the
    /// server runs (null for a model that does not generate).</summary>
    public NGramLibrary? NGram { get; private init; }

    /// <summary>A tokenizer's fingerprint as n-gram packs record it (as <c>amql-cli ngram build</c> computes it).</summary>
    public static string TokenizerFingerprint(HfTokenizer tokenizer) =>
        Amql.Inference.NGram.NGramPack.Fingerprint(tokenizer.VocabSize, id =>
        {
            try
            {
                return tokenizer.DecodeText(new[] { id }, skipSpecialTokens: false);
            }
            catch (TokenizerException)
            {
                return "";
            }
        });

    public IDecisionEngine? Decisions { get; }
    public TextGenerator? Generator { get; }
    public Embedder? Embedder { get; }
    public ClassificationService? Classifier { get; }

    /// <summary>Why a capability a container looked like it might have was
    /// not offered — reported at startup instead of failing a request later.</summary>
    public IReadOnlyList<string> Notes { get; }

    private ModelHost(string id, string path, Vindex3Container container, OperandStore? store, IDecisionEngine? decisions,
        TextGenerator? generator, Embedder? embedder, ClassificationService? classifier, List<string> notes)
    {
        Id = id;
        Path = path;
        _weightPath = path;
        _container = container;
        _store = store;
        Decisions = decisions;
        Generator = generator;
        if (generator is not null)
        {
            generator.VirtualTokensDefault = () => VirtualTokensDefault is { } d && VirtualTokensRefusalFor(d.Tuning) is null ? d : null;   // ModelHost.VirtualTokens.cs
        }
        Embedder = embedder;
        Classifier = classifier;
        Notes = notes;
        Capabilities = (decisions is null ? Capability.None : Capability.Decisions) |
                       (generator is null ? Capability.None : Capability.Chat) |
                       (embedder is null ? Capability.None : Capability.Embeddings) |
                       (classifier is null ? Capability.None : Capability.Classification);
        Created = new DateTimeOffset(Directory.GetCreationTimeUtc(path)).ToUnixTimeSeconds();
        _gate = generator?.Concurrency > 1 ? new SemaphoreSlim(BatchQueue, BatchQueue)
            : embedder?.Independent == true ? EmbeddingQueue.Gate
            : CudaShim.Enabled ? DeviceGate : new SemaphoreSlim(1, 1);
        DecisionTurns = decisions is ISharedDecisionEngine shared
            ? new SharedTurns<PreparedDecision>(EnterAsync, Exit, shared.Read, d => d.Prompts.Count, GpuEngine.MaxBatch)
            : null;
    }

    /// <param name="adapters">Entail adapter directories to run beside a
    /// generative model; each must have been built for this model's tokenizer.</param>
    /// <param name="kvDir">This model's own folder for paged-out prompt state
    /// (its <c>kv_dir</c> in <c>--config</c>); see <see cref="KvPaging.For"/>.</param>
    /// <param name="context">A context length other than the model's own; null is
    /// <see cref="ContextExtension.Requested"/> (<c>--max-context</c>), or none.</param>
    /// <param name="sessions">Opens the session a planned component runs on; null opens the local one
    /// (<c>new DecodeSession(plan, store)</c>). A distributed model passes its cluster's
    /// (<see cref="IDistributedModel.CreateSession"/>).</param>
    /// <param name="loras">LoRA adapters added to the weights as they are built (<see cref="LoraAdapter"/>). A distributed
    /// model's cluster was formed with them already (<see cref="DistributedLoraPatch"/>): every node's shard is built
    /// under their patch; here they are read again for the model's list and its fingerprint.</param>
    public static ModelHost Load(string id, string path, IReadOnlyList<string>? adapters = null, ModelDefaults? defaults = null, string? kvDir = null,
        ContextExtension? context = null, Func<ComponentOpPlan, OperandStore, DecodeSession>? sessions = null,
        IReadOnlyList<LoraSpec>? loras = null, TrainedWeights? trained = null) =>
        LoadGeneration(id, path, adapters, defaults, kvDir, context, sessions, loras, trained, null);

    private static ModelHost LoadGeneration(string id, string path, IReadOnlyList<string>? adapters, ModelDefaults? defaults,
        string? kvDir, ContextExtension? context, Func<ComponentOpPlan, OperandStore, DecodeSession>? sessions,
        IReadOnlyList<LoraSpec>? loras, TrainedWeights? trained, GpuEngine? previousEngine)
    {
        bool distributed = sessions is not null;
        var host = LoadEngines(id, path, adapters, context, sessions, loras, distributed ? null : trained, previousEngine);
        try
        {
            return ConfigureHost(host, id, path, adapters, defaults, kvDir, context, distributed, loras);
        }
        catch
        {
            host.Dispose();
            throw;
        }
    }

    private static ModelHost ConfigureHost(ModelHost host, string id, string path, IReadOnlyList<string>? adapters,
        ModelDefaults? defaults, string? kvDir, ContextExtension? context, bool distributed, IReadOnlyList<LoraSpec>? loras)
    {
        void Log(string line) => Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {id}: {line}");
        var library = host.Generator is { } g
            ? new NGramLibrary(path, TokenizerFingerprint(g.Tokenizer), Log)
            : null;
        var loaded = new ModelHost(host, defaults ?? new ModelDefaults(), ModelSettings.Load(path),
            (adapters ?? Array.Empty<string>()).Select(d => System.IO.Path.GetFileName(System.IO.Path.GetFullPath(d).TrimEnd('/', '\\'))).ToList())
        {
            NGram = library,
            _adapterDirs = adapters?.ToList() ?? new List<string>(),
            KvDir = kvDir,
            Context = context,
            Distributed = distributed,
        };
        loaded.Refingerprint();
        if (loaded.Generator?.Batch is { } batch)
        {
            var paging = KvPaging.For(id, path, kvDir);
            string? generation = loaded.CacheNamespace;
            // A distributed engine's saved state is a record here and each node's part on that node's
            // own disk (docs/tensor-parallel.md, "KV paging across nodes"); its geometry names the
            // cluster's formation, so records of an earlier formation are deleted as stale at load.
            var store = OpenGenerationPages(path, batch, paging, LoraKey(loras), generation, Log);
            batch.Configure(paging, store, Log);
            if (loaded.Notes is List<string> kvNotes && (batch.KvFormat.Format != "f32" || batch.KvFormat.Refusal is not null))
            {
                kvNotes.Add(batch.KvFormat.Refusal is { } why ? $"KV cache stays f32: {why}"
                    : $"KV cache stored as {batch.KvFormat.Format}" + (batch.KvFormat.Format != "nvfp4" ? "" : paging.ExactPrefix switch
                    {
                        < 0 => $", each conversation's system prompt and first user message at {(paging.ExactF16 ? "FP16" : "f32")}",
                        0 => "",
                        var n => $", each conversation's first {n} tokens at {(paging.ExactF16 ? "FP16" : "f32")}",
                    }));
            }
            if (store is not null && loaded.Notes is List<string> notes)
            {
                notes.Add((paging.RestartOnly ? $"kept prompt state goes to {store.Folder} when the model closes, for after a restart "
                               : $"prompt state pages out to {store.Folder} after {paging.IdleFor(disk: true):F0} s idle ") +
                               $"(up to {paging.DiskBudget / (1024.0 * 1024 * 1024):F1} GiB, deleted after {paging.ExpireSeconds:F0} s)");
            }
            if (loaded.LoadLoop(batch.Engine) is { } loopNote && loaded.Notes is List<string> loopNotes)
            {
                loopNotes.Add(loopNote);   // ModelHost.LoopAdapter.cs
            }
            if (loaded.LoadExpertMap(batch.Engine) is { } expertNote && loaded.Notes is List<string> expertNotes)
            {
                expertNotes.Add(expertNote);   // ExpertHintRequest.cs
            }
            if (OpenPrefixStore(id, path, batch, adapters, paging, LoraKey(loras), distributed, Log, generation) is { } prefixNote && loaded.Notes is List<string> prefixNotes)
            {
                prefixNotes.Add(prefixNote);
            }
        }
        return loaded;
    }

    /// <summary>What a saved state depends on from the LoRAs added to the weights at load ("" without any, so states
    /// saved before this was recorded still restore): each one's files and weight, in order.</summary>
    internal static string LoraKey(IReadOnlyList<LoraSpec>? loras) => loras is not { Count: > 0 } ? "" : ";lora-" + string.Join("+", loras.Select(l =>
    {
        string full = System.IO.Path.GetFullPath(l.Path);
        string folder = Directory.Exists(full) ? full : System.IO.Path.GetDirectoryName(full)!;
        return KvPageStore.Fingerprint(folder, System.IO.Path.GetFileName(full)) + "x" + l.Weight.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
    }));

    /// <summary>Writes the conversations kept in GPU memory to disk for the process that takes over, when the model keeps
    /// them (<c>--kv-restart</c> or the disk tier). They leave GPU memory; a prompt that comes back here meanwhile
    /// loads them as one after the restart does. Returns how many were written.</summary>
    public int SaveKept() => Generator?.Batch?.SaveKept() ?? 0;

    /// <summary>Leaves the conversations kept in GPU memory with the server's peers (<see cref="KvPeers"/>), for as long as
    /// <paramref name="within"/> allows. Returns how many a peer keeps now; those leave this server's memory.</summary>
    internal Task<int> HandOverAsync(TimeSpan within) => Generator?.Batch?.HandOverAsync(within) ?? Task.FromResult(0);

    /// <summary>Lets the model's conversations go to and come from the server's peers.</summary>
    internal void UsePeers(KvPeers peers) => Generator?.Batch?.UsePeers(peers, () => Fingerprint);

    /// <summary>
    /// The patch a model spread across nodes is formed under for its LoRA adapters (null for none): each read, checked
    /// against the container (its targets at their shapes) and composed as a local model's are. Decided on the
    /// coordinator before the cluster forms, so a LoRA that cannot go in is refused before any node loads a shard: a
    /// target held quantised (<see cref="WeightLoader.CanMergeLive"/>) is refused here as it is for a LoRA added while a
    /// model serves (<see cref="LoraMergeException"/>), since a distributed model's later changes go in the same way.
    /// </summary>
    public static WeightPatch? DistributedLoraPatch(string path, ContextExtension? context, IReadOnlyList<LoraSpec>? loraSpecs)
    {
        if (loraSpecs is not { Count: > 0 })
        {
            return null;
        }
        var loras = loraSpecs.Select(l => (LoraAdapter.Load(l.Path, TextGenerator.LiveAdapterName(l.Path)), l.Weight)).ToList();
        using var container = Vindex3Container.Open(path, context);
        using var store = container.CreateOperandStore();
        foreach (var (lora, _) in loras)
        {
            lora.ValidateAgainst(store);
            lora.ValidateLiveMerge(store);
        }
        return LoraAdapter.Compose(loras);
    }

    /// <summary>The adapter directories it was loaded with, the kv folder and the context it was given:
    /// what loading it again needs.</summary>
    public IReadOnlyList<string> AdapterDirs => Generator?.Live is { } live ? live.Current.Select(a => a.Dir).ToArray() : _adapterDirs;

    private IReadOnlyList<string> _adapterDirs = Array.Empty<string>();

    public string? KvDir { get; private init; }

    /// <summary>The model name the container records (what a LoRA trained on it records as its base).</summary>
    internal string ContainerModel => _container.Index.Model;

    public ContextExtension? Context { get; private init; }

    private ModelHost(ModelHost loaded, ModelDefaults defaults, ModelSettings settings, IReadOnlyList<string> adapterNames)
        : this(loaded.Id, loaded.Path, loaded._container, loaded._store, loaded.Decisions, loaded.Generator, loaded.Embedder,
            loaded.Classifier, loaded.Notes.Concat(settings.Problems).ToList())
    {
        OwnDefaults = defaults;
        LoadedSettings = settings;
        Apply(settings);
        _loadedAdapterNames = loaded.Generator is null ? Array.Empty<string>() : adapterNames;
        _loras = loaded._loras;
        _trained = loaded._trained;
        _trainedRun = loaded._trainedRun;
        Recognizer = loaded.Recognizer;
        Synthesizer = loaded.Synthesizer;
    }

    private static ModelHost LoadEngines(string id, string path, IReadOnlyList<string>? adapters, ContextExtension? context,
        Func<ComponentOpPlan, OperandStore, DecodeSession>? sessions, IReadOnlyList<LoraSpec>? loraSpecs, TrainedWeights? trained, GpuEngine? previousEngine)
    {
        var loras = (loraSpecs ?? []).Select(l => (LoraAdapter.Load(l.Path, TextGenerator.LiveAdapterName(l.Path)), l.Weight)).ToList();
        WeightPatch? patch = null;
        // Trained here over this very container (its identity unchanged): built in with the LoRAs.
        string? trainedNote = null;
        if (trained is not null && IdentityOf(path) != trained.Identity)
        {
            trainedNote = $"the weights run '{trained.Run}' trained were over other files than these: not applied (they were not saved)";
            trained = null;
        }
        DecodeSession Session(ComponentOpPlan plan, OperandStore store) => sessions?.Invoke(plan, store) ?? new DecodeSession(plan, store, patch);
        var container = Vindex3Container.Open(path, context);
        OperandStore? openingStore = null;
        DecodeSession? openingSession = null;
        TextGenerator? openingGenerator = null;
        var notes = new List<string>(container.ContextNotes);
        try
        {
            if (loras.Count > 0)
            {
                using (var check = container.CreateOperandStore())
                {
                    foreach (var (lora, _) in loras)
                    {
                        lora.ValidateAgainst(check);
                        if (sessions is not null)
                        {
                            lora.ValidateLiveMerge(check);   // as DistributedLoraPatch decided before the cluster formed
                        }
                    }
                }
                patch = LoraAdapter.Compose(loras);
                notes.AddRange(loras.Select(l => $"LoRA {l.Item1.Name} added to the weights" + (l.Weight == 1 ? "" : $" at {l.Weight:0.###}")));
            }
            if (trained is not null)
            {
                patch = WeightPatch.Sum(trained.Patch, patch);
                notes.Add($"the weights run '{trained.Run}' trained added (not saved in the container)");
            }
            if (trainedNote is not null)
            {
                notes.Add(trainedNote);
            }
            var component = container.Graph?.Components.FirstOrDefault(c => c.Role == ComponentRole.PrimaryText)
                ?? throw new ContainerException("container records no primary text component");
            var surface = component.Execution;

            // Von: a ModernBERT encoder with an option-marker head.
            if (ModernBertEncoder.Serves(container))
            {
                if (surface?.OptionMarker is null)
                {
                    notes.Add("ModernBERT encoder without an option-marker head: no endpoint serves a bare encoder");
                    return new ModelHost(id, path, container, null, null, null, null, null, notes);
                }
                return new ModelHost(id, path, container, null, VonDecisionEngine.Load(container), null, null, null, notes);
            }

            // nomic-bert: a bidirectional encoder with its own kernels, served
            // as embeddings by the recorded pooling rule.
            if (NomicBertEncoder.Serves(container))
            {
                if (surface?.Embedding is null)
                {
                    notes.Add("nomic-bert encoder without an embedding surface: run 'amql-cli convert-to-embedding' on it");
                    return new ModelHost(id, path, container, null, null, null, null, null, notes);
                }
                string tokenizerPathNomic = System.IO.Path.Combine(path, "tokenizer.json");
                if (!File.Exists(tokenizerPathNomic))
                {
                    notes.Add("no tokenizer.json: the embedding endpoint needs the container's own tokenizer");
                    return new ModelHost(id, path, container, null, null, null, null, null, notes);
                }
                var storeNomic = container.CreateOperandStore();
                try
                {
                    var encoder = NomicBertEncoder.Load(container, storeNomic);
                    var embedder = new Embedder(encoder, HfTokenizer.FromTokenizerFile(tokenizerPathNomic),
                        EmbeddingPooling.From(surface.Embedding.Value), (int)(surface.ContextLength ?? int.MaxValue));
                    return new ModelHost(id, path, container, storeNomic, null, null, embedder, null, notes);
                }
                catch (Exception e)
                {
                    storeNomic.Dispose();
                    notes.Add($"nomic-bert encoder could not be loaded: {e.Message}");
                    return new ModelHost(id, path, container, null, null, null, null, null, notes);
                }
            }

            if (surface?.Classifier is not null)
            {
                string tokenizerPathCls = System.IO.Path.Combine(path, "tokenizer.json");
                if (!File.Exists(tokenizerPathCls))
                {
                    notes.Add("no tokenizer.json: classification endpoint needs the container's own tokenizer");
                    return new ModelHost(id, path, container, null, null, null, null, null, notes);
                }
                var storeCls = container.CreateOperandStore();
                try
                {
                    var classifier = ClassificationService.Load(container, storeCls);
                    return new ModelHost(id, path, container, storeCls, null, null, null, classifier, notes);
                }
                catch (Exception e)
                {
                    storeCls.Dispose();
                    notes.Add($"classifier could not be loaded: {e.Message}");
                    return new ModelHost(id, path, container, null, null, null, null, null, notes);
                }
            }

            string tokenizerPath = System.IO.Path.Combine(path, "tokenizer.json");
            if (!File.Exists(tokenizerPath))
            {
                notes.Add("no tokenizer.json: text endpoints need the container's own tokenizer");
                return new ModelHost(id, path, container, null, null, null, null, null, notes);
            }
            var tokenizer = HfTokenizer.FromTokenizerFile(tokenizerPath);
            var store = openingStore = container.CreateOperandStore();
            ComponentOpPlan plan;
            try
            {
                plan = Planner.Plan(container, component.Id, store);
            }
            catch (UnsupportedOperatorException e)
            {
                store.Dispose();
                notes.Add($"the runtime does not serve this stack: {e.Message}");
                return new ModelHost(id, path, container, null, null, null, null, null, notes);
            }

            if (surface?.Embedding is { } embedding)
            {
                var embedder = new Embedder(Session(plan, store), tokenizer, EmbeddingPooling.From(embedding),
                    (int)(surface.ContextLength ?? int.MaxValue));
                return new ModelHost(id, path, container, store, null, null, embedder, null, notes);
            }

            if (plan.Output is null)
            {
                notes.Add("the plan has no output head, so it cannot generate");
                return new ModelHost(id, path, container, store, null, null, null, null, notes);
            }
            if (LoadSynthesizer(id, path, container, store, plan, tokenizer, Session, sessions is not null, notes) is { } synthesizer)
            {
                return synthesizer;
            }
            ChatTemplate? template;
            try
            {
                template = ChatTemplate.Load(path);
            }
            catch (ChatTemplateException e)
            {
                notes.Add(e.Message);
                return new ModelHost(id, path, container, store, null, null, null, null, notes);
            }
            if (template is null)
            {
                notes.Add("no chat template (chat_template.jinja / tokenizer_config.json): chat endpoints need one");
                return new ModelHost(id, path, container, store, null, null, null, null, notes);
            }
            try
            {
                template.Apply("probe");
            }
            catch (ChatTemplateException e)
            {
                notes.Add($"chat template not rendered by this build: {e.Message}");
                return new ModelHost(id, path, container, store, null, null, null, null, notes);
            }
            if (LoadRecognizer(id, path, container, store, plan, tokenizer, template, Session, sessions is not null, notes) is { } recognizer)
            {
                return recognizer;
            }
            // A decision model that reads its answer off a head: the same engine a
            // chat model runs on, but only the decisions endpoint serves it — each
            // question is one read of its prompt, scored over the option labels.
            if (Tev1DecisionEngine.Serves(path))
            {
                var decisionSession = openingSession = Session(plan.ForReading(), store);
                var decisions = new Tev1DecisionEngine(decisionSession, tokenizer, template,
                    (int)(surface?.ContextLength ?? int.MaxValue), container.Index.Model, DecisionLayout.Load(path));
                notes.Add("decision model: /v1/decisions and /v1/systemone answer typed questions; no chat surface");
                return new ModelHost(id, path, container, store, decisions, null, null, null, notes);
            }
            if (plan.Output is { Readout: true })
            {
                notes.Add("a decision readout with no decision.json to say how its questions are written: nothing serves it");
                return new ModelHost(id, path, container, store, null, null, null, null, notes);
            }
            var loaded = new List<IEntailAdapter>();
            var loadedDirs = new List<string>();
            foreach (string named in adapters ?? Array.Empty<string>())
            {
                string dir = Amql.Entail.ShippedAdapters.Resolve(named, path);
                loaded.Add(EntailAdapterRunner.Load(dir, path));
                loadedDirs.Add(dir);
                notes.Add($"entail adapter {System.IO.Path.GetFileName(System.IO.Path.GetFullPath(dir).TrimEnd('/', '\\'))} runs beside the model");
            }
            var prior = tokenizer.AddedTokenId("<|im_start|>") is { } start && tokenizer.AddedTokenId("<|im_end|>") is { } end
                ? ChatPrior.ForChatMl(t => tokenizer.EncodeToIds(t), ids => tokenizer.DecodeText(ids, skipSpecialTokens: false), start, end)
                : null;
            var session = openingSession = Session(plan, store);
            ApplyCap(session, plan, sessions is not null, notes);   // --cap: before the generator opens the device engine
            if (previousEngine is not null) session.OpenGeneration(previousEngine);
            var generator = openingGenerator = new TextGenerator(session, loaded, prior, tokenizer, template,
                StopTokens.Resolve(path, tokenizer, template), (int)(surface?.ContextLength ?? int.MaxValue), loadedDirs);
            if (sessions is not null)
            {
                if (container.Graph?.Components.Any(c => c.Role == ComponentRole.Perception) == true)
                {
                    notes.Add("images are not read: the vision tower does not run across a cluster's nodes");
                }
                notes.Add(generator.Batch?.Speculates == true
                    ? "distributed: speculative decoding with the drafter on the coordinator"
                    : "distributed: no speculative decoding (the model has no drafter, or drafting is off)");
            }
            else if (VisionPlan.Build(container, store, out string? noVision) is { } vision)
            {
                notes.Add(generator.UseVision(vision, store)
                    ? $"images: up to {vision.SoftTokens} tokens each"
                    : "images are not read: the vision tower runs on the GPU engine's batches");
            }
            else if (container.Graph?.Components.Any(c => c.Role == ComponentRole.Perception) == true)
            {
                notes.Add($"images are not read: {noVision}");
            }
            if (sessions is null && Amql.Inference.Audio.AudioPlan.Build(container, out _) is { Transcription: null } hearing)
            {
                notes.Add(generator.UseAudio(hearing, store)
                    ? $"audio: clips in chat ({hearing.FrontEnd.SampleRate} Hz)"
                    : "audio is not heard: the audio encoder runs on the GPU engine's batches");
            }
            var voice = LoadVoice(container, store, Session, sessions is not null, notes);
            notes.Add(generator.RendersTools ? "tools: calls are read as the chat template writes them"
                : $"no tools: {template.Dialect.CallsRefusal ?? "the chat template does not render tools or their results"}");
            notes.Add(generator.BatchRefusal is null
                ? $"continuous batching: up to {generator.Concurrency} requests generate together on the GPU"
                : $"one request at a time: {generator.BatchRefusal}");
            return new ModelHost(id, path, container, store, null, generator, null, null, notes) { _loras = loras, _trained = trained?.Patch, _trainedRun = trained?.Run, Voice = voice, Hears = generator.Hearing is not null };
        }
        catch
        {
            if (openingGenerator is not null) openingGenerator.Dispose();
            else openingSession?.Dispose();
            openingStore?.Dispose();
            container.Dispose();
            throw;
        }
    }

    /// <summary>The server's <c>--cap</c> file: clamps on the residual (docs/persona-vectors.md, the assistant-axis cap)
    /// applied to every generative model it fits; null, the default, applies none.</summary>
    public static string? CapFile { get; set; }

    /// <summary>Puts <see cref="CapFile"/>'s clamps on a generative model's session, or says in its notes why not.</summary>
    private static void ApplyCap(DecodeSession session, ComponentOpPlan plan, bool distributed, List<string> notes)
    {
        if (CapFile is not { } file)
        {
            return;
        }
        if (distributed)
        {
            notes.Add("cap not applied: a model spread over nodes is not steered");
            return;
        }
        ResidualSteering cap;
        try
        {
            cap = ResidualSteeringFile.Load(file);
        }
        catch (Exception e) when (e is ArgumentException or FormatException or NotSupportedException or IOException)
        {
            notes.Add($"cap not applied: {e.Message}");
            return;
        }
        if (cap.Addends.Any())
        {
            notes.Add($"cap not applied: {file} adds to the residual, and a cap only clamps it");
            return;
        }
        if (cap.Refusal(plan) is { } why)
        {
            notes.Add($"cap not applied: {why}");
            return;
        }
        session.Steering = cap;
        notes.Add($"cap: {cap.Ops.Count} clamp{(cap.Ops.Count == 1 ? "" : "s")} on the residual at tap " +
                  $"{string.Join(",", cap.Ops.Select(o => o.Tap).Distinct().Order())} ({System.IO.Path.GetFileName(file)})");
    }

    /// <summary>Runs one short forward pass so weights are resident before
    /// the first request, instead of widening a gigabyte inside it.</summary>
    public void Warm()
    {
        Generator?.Warm();
        if (Decisions is ISharedDecisionEngine shared) shared.Warm();
        if (IndependentEmbedding)
        {
            EmbeddingQueue.Gate.Wait();
            try { Embedder!.Warm(); }
            finally { EmbeddingQueue.Gate.Release(); }
        }
        else Embedder?.Warm();
        Recognizer?.Warm();
        Synthesizer?.Warm();
    }

    /// <summary>Whether <see cref="Dispose"/> has run: the engines are gone.</summary>
    public bool Disposed { get; private set; }

    // Containers whose weights replaced the loaded ones in place: held open while the model serves.
    private readonly List<(Vindex3Container Container, OperandStore Store)> _swapped = new();

    /// <summary>Why this model's weights cannot be replaced while it serves, or null when they can.</summary>
    public string? WeightSwapRefusal =>
        Distributed ? "it runs across nodes (a container update is not sent to its nodes; a LoRA change is)"
        : Generator?.Batch is not { } batch ? "only a model served by the batch scheduler swaps its weights in place"
        : batch.WeightSwapRefusal;

    /// <summary>
    /// Puts the weights of the container at <paramref name="path"/> (this model's container with new weights and
    /// nothing else changed) in place of the loaded ones while the model serves (docs/server.md, "Updating a
    /// container in place"). The new weights are built on the device beside the old ones when it has room, and
    /// copied over between two steps; else built over the old ones, holding the device meanwhile. Requests in
    /// flight go on, from their next token with the new weights; kept prompt states are dropped. Throws when the
    /// weights could not be put in place; after <see cref="WeightLayoutException"/> or a failure staging them the
    /// old weights still serve, after any other the model must be loaded again. The LoRAs named in
    /// <paramref name="dropLoras"/> leave the model with the swap: the new weights are built without them, and the
    /// list loses them only when those weights are in place.
    /// </summary>
    public WeightSwap SwapWeights(string path, IReadOnlyCollection<string>? dropLoras = null)
    {
        if (WeightSwapRefusal is { } refusal)
        {
            throw new InvalidOperationException(refusal);
        }
        var container = Vindex3Container.Open(path, Context);
        OperandStore? store = null;
        try
        {
            store = container.CreateOperandStore();
            WeightSwap swap;
            lock (_loraLock)
            {
                // The LoRAs kept go on over the new weights (the same model, so the same shapes); those named in
                // dropLoras leave with the swap. The new container's identity and the LoRAs dropped change the
                // fingerprint: it is published inside the swap's device turn, at the instant the weights apply,
                // so the first token computed with them carries the new value (computed ahead, so the turn does
                // no hashing or file reads).
                var next = dropLoras is { Count: > 0 } ? _loras.Where(l => !dropLoras.Contains(l.Adapter.Name)).ToList() : _loras;
                // The new files may store a kept LoRA's target in another form; refuse before building if the live
                // merge cannot take it (the old weights go on serving).
                foreach (var (lora, _) in next)
                {
                    lora.ValidateLiveMerge(store);
                }
                string identity = IdentityOf(path);
                string fingerprint = StateFingerprint.Of(identity, Entails.Select(a => (a.Name, a.Sha256)),
                    next.Select(l => (l.Adapter.Name, l.Adapter.Sha256, l.Weight)));
                swap = Generator!.Batch!.SwapWeights(Generator.Weights.Over(store, LoraAdapter.Compose(next)), store,
                    () => { _weightPath = path; _containerIdentity = identity; _fingerprint = fingerprint; Interlocked.Increment(ref _weightsVersion); });
                _weightStore = store;
                _loras = next;
                // New weights from the container: trained weights not saved (a patch over the old ones) end here.
                if (_trainedRun is { } dropped)
                {
                    ServerApp.Log($"{Id}: the weights trained by run '{dropped}' and not saved leave it with the container update");
                }
                _trained = null;
                _trainedRun = null;
            }
            _dynamic?.WeightsChanged();
            lock (_swapped)
            {
                _swapped.Add((container, store));
            }
            return swap;
        }
        catch
        {
            store?.Dispose();
            container.Dispose();
            throw;
        }
    }

    /// <summary>Frees everything the model holds: its batch thread is stopped first, then its sessions
    /// (and their device engines), its adapters, its operand store and its container. Safe to call twice.</summary>
    public void Dispose()
    {
        if (Disposed)
        {
            return;
        }
        Disposed = true;
        // Each part goes even when one before it fails (a cluster that has ended fails its engine's
        // calls): the first failure is thrown after, so a container is never left open by an engine.
        var failures = new List<Exception>();
        void Free(Action free)
        {
            try
            {
                free();
            }
            catch (Exception e)
            {
                failures.Add(e);
            }
        }
        Free(() => NGram?.Dispose());
        Free(() => _dynamic?.Dispose());
        Free(() => _requestAdapters?.Clear());
        InSituTraining? stillTraining = null;
        Free(() => stillTraining = StopInSitu());
        Free(StopHotTraining);
        if (stillTraining is { } run)
        {
            // The run reads this model's weights still: its files, and on a GPU the engine's own buffers. Freeing
            // them under it would fail the run at best, and at worst leave kernels of its reading freed device
            // memory, which ends the CUDA context for every model in the process. So the model is unloaded as far
            // as the server goes (it takes no requests), and what it holds is freed when the run lets go of it.
            ServerApp.Log($"{Id}: the training on it ('{run.Run}') did not pause within {InSituPatience.TotalSeconds:0} s of being asked: " +
                          "its engines, weights and files stay until the run ends, and are freed then");
            run.AfterEnd(() =>
            {
                var late = new List<Exception>();
                FreeRest(late);
                ServerApp.Log(late.Count == 0
                    ? $"{Id}: run '{run.Run}' has ended: what the unloaded model held is freed"
                    : $"{Id}: run '{run.Run}' has ended: freeing what the unloaded model held failed: {late[0].Message}");
            });
        }
        else
        {
            FreeRest(failures);
        }
        if (failures.Count > 0)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(failures[0]);
        }
    }

    // The engines, adapters, stores and containers: only once no run trains over them (Dispose).
    private void FreeRest(List<Exception> failures)
    {
        void Free(Action free)
        {
            try
            {
                free();
            }
            catch (Exception e)
            {
                failures.Add(e);
            }
        }
        Free(() => Generator?.Dispose());
        Free(() => Embedder?.Dispose());
        Free(() => Recognizer?.Dispose());
        Free(() => Synthesizer?.Dispose());
        Free(() => Voice?.Dispose());
        Free(() => (Decisions as IDisposable)?.Dispose());
        if (Generator?.Live is { } live)
        {
            // Replies have ended with the batch thread: the set's references are the last.
            Free(live.Clear);
        }
        else
        {
            foreach (var adapter in Generator?.Adapters ?? Array.Empty<IEntailAdapter>())
            {
                Free(adapter.Dispose);
            }
        }
        Free(() => _store?.Dispose());
        Free(_container.Dispose);
        foreach (var (container, store) in _swapped)
        {
            Free(store.Dispose);
            Free(container.Dispose);
        }
        if (!ReferenceEquals(_gate, DeviceGate) && !ReferenceEquals(_gate, EmbeddingQueue.Gate))
        {
            Free(_gate.Dispose);
        }
    }
}

/// <summary>The stop tokens a generation ends on: <c>generation_config.json</c>'s
/// <c>eos_token_id</c>, the tokenizer config's <c>eos_token</c>, and the
/// template's end-of-turn marker.</summary>
public static class StopTokens
{
    public static IReadOnlySet<int> Resolve(string dir, HfTokenizer tokenizer, ChatTemplate template)
    {
        var ids = new HashSet<int>();
        void AddContent(string? content)
        {
            if (content is not null && tokenizer.AddedTokenId(content) is { } id)
            {
                ids.Add(id);
            }
        }

        string generation = System.IO.Path.Combine(dir, "generation_config.json");
        if (File.Exists(generation))
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(generation));
            if (doc.RootElement.TryGetProperty("eos_token_id", out var eos))
            {
                if (eos.ValueKind == JsonValueKind.Number)
                {
                    ids.Add(eos.GetInt32());
                }
                else if (eos.ValueKind == JsonValueKind.Array)
                {
                    foreach (var e in eos.EnumerateArray())
                    {
                        ids.Add(e.GetInt32());
                    }
                }
            }
        }
        string tokenizerConfig = System.IO.Path.Combine(dir, "tokenizer_config.json");
        if (File.Exists(tokenizerConfig))
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(tokenizerConfig));
            if (doc.RootElement.TryGetProperty("eos_token", out var eos))
            {
                AddContent(eos.ValueKind == JsonValueKind.String ? eos.GetString()
                    : eos.ValueKind == JsonValueKind.Object && eos.TryGetProperty("content", out var c) ? c.GetString() : null);
            }
        }
        // What the template ends a turn with, after words and after calls.
        var dialect = template.Dialect;
        if (TurnMarks.ReplyEnd(tokenizer, dialect) is { } replyEnd)
        {
            ids.Add(replyEnd);
        }
        if (TurnMarks.AfterCall(tokenizer, dialect) is { } afterCall)
        {
            ids.Add(afterCall);
        }
        return ids;
    }
}

/// <summary>The sampling a model's makers ship in <c>generation_config.json</c>
/// (<c>temperature</c>, <c>top_p</c>, <c>top_k</c>), used where the model's own settings leave
/// one out, so a request that names none samples the way the model was tuned and evaluated.</summary>
public static class GenerationDefaults
{
    /// <summary>What <paramref name="defaults"/> leave out, from the settings the container carries.</summary>
    public static ModelDefaults Fill(ModelDefaults defaults, ModelSettings settings) => defaults with
    {
        Think = defaults.Think ?? settings.Flag("think"),
        ThinkingBudget = defaults.ThinkingBudget ?? settings.Whole("thinking_budget"),
        MaxTokens = defaults.MaxTokens ?? settings.Whole("max_tokens"),
        Temperature = defaults.Temperature ?? (float?)settings.Number("temperature"),
        TopP = defaults.TopP ?? (float?)settings.Number("top_p"),
        TopK = defaults.TopK ?? settings.Whole("top_k"),
    };

    public static ModelDefaults Fill(ModelDefaults defaults, string dir)
    {
        string file = System.IO.Path.Combine(dir, "generation_config.json");
        if (!File.Exists(file))
        {
            return defaults;
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes(file));
        var root = doc.RootElement;
        if (root.TryGetProperty("do_sample", out var sample) && sample.ValueKind == JsonValueKind.False)
        {
            return defaults;   // a greedy model: its sampling fields are not meant for use
        }
        float? Float(string name) => root.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : null;
        int? Int(string name) => root.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int i) ? i : null;
        return defaults with
        {
            Temperature = defaults.Temperature ?? Float("temperature"),
            TopP = defaults.TopP ?? Float("top_p"),
            TopK = defaults.TopK ?? Int("top_k"),
        };
    }
}

/// <summary>Defaults one model applies to requests that leave them out
/// (null: the server's default).</summary>
public sealed record ModelDefaults(bool? Think = null, int? MaxTokens = null, float? Temperature = null, float? TopP = null, int? TopK = null)
{
    /// <summary>The n-gram packs this model blends by default (names of loaded packs).</summary>
    public IReadOnlyList<string>? NGramPacks { get; init; }

    /// <summary>Thinking tokens after which the block is closed (null: the server's, 0: never).</summary>
    public int? ThinkingBudget { get; init; }

    /// <summary>Dynamic adapters for this model: <c>off</c>, <c>record</c> or <c>on</c> (null: the server's
    /// <c>--dynamic-adapters</c>). See <see cref="DynamicAdapterHost"/>.</summary>
    public string? DynamicAdapters { get; init; }

    /// <summary>Where this model's dynamic adapter candidates are kept: <c>memory</c> or <c>disk</c> (null: the server's
    /// <c>--dynamic-candidates</c>).</summary>
    public string? DynamicCandidates { get; init; }

    /// <summary>The requests a prefix is seen in before its candidates are collected (null: the server's
    /// <c>--dynamic-collect-after</c>).</summary>
    public int? DynamicCollectAfter { get; init; }

    /// <summary>Where this model's bakes from samples draw their opening user turns: a Hugging Face dataset or a local file
    /// or folder, or <c>none</c> (null: the server's <c>--dynamic-examples</c>).</summary>
    public string? DynamicExamples { get; init; }
}

/// <summary>Where a reply with a thinking budget closes its block.</summary>
public static class ThinkingLimit
{
    /// <summary>How long past its budget thinking may run to reach the end of a line.</summary>
    public const int LineWait = 64;

    /// <summary>The thinking token at which a reply of at most
    /// <paramref name="maxTokens"/> closes its block: the budget, or sooner when
    /// the reply's own limit would leave no room for an answer (a quarter of it,
    /// at most 512 tokens, is kept).</summary>
    public static int For(int budget, int maxTokens) =>
        Math.Max(1, Math.Min(budget, maxTokens - Math.Min(maxTokens / 4, 512) - LineWait));
}

public sealed record GenerationParams(
    int MaxTokens,
    float Temperature,
    float TopP,
    int Seed,
    IReadOnlyList<string> Stop)
{
    /// <summary>Which conversation the request belongs to, when it says (<see cref="KvSession"/>): what is kept for it
    /// is dropped once the conversation has gone on without it.</summary>
    public string? Session { get; init; }

    /// <summary>Keep only the k most probable tokens before sampling (0: all).</summary>
    public int TopK { get; init; }

    /// <summary>Text written for the model at the start of its answer — after
    /// its thinking block when it thinks — and continued from there: how
    /// <c>tool_choice</c> required or a named function is enforced.</summary>
    public string? Forced { get; init; }

    /// <summary>The reply thinks first: the prompt ended inside an open think block, or the
    /// model opens one itself.</summary>
    public bool Thinking { get; init; }

    /// <summary>The prompt ended inside an open think block.</summary>
    public bool ThinkOpened { get; init; }

    /// <summary>Thinking tokens after which the block is closed and the reply
    /// goes on to its answer (0: never). See <see cref="ThinkingLimit"/>.</summary>
    public int ThinkingBudget { get; init; }

    /// <summary>Structured output: the reply must be a JSON value this schema allows.</summary>
    public JsonSchemaNode? Json { get; init; }

    /// <summary>The request's tools (chat form): a call the reply opens is held to them.</summary>
    public IReadOnlyList<System.Text.Json.JsonElement>? Tools { get; init; }

    /// <summary>The reply may not open a call (it must answer in words from what it has).</summary>
    public bool NoCalls { get; init; }

    /// <summary>The user's latest message, for the mentioned-parameter rule.</summary>
    public string? Recent { get; init; }

    /// <summary>The tool results since the user's latest message, for the mentioned-parameter rule,
    /// where only a suggestion counts ("Pass overwrite: true"), not a field or a warning.</summary>
    public string? RecentResults { get; init; }

    /// <summary>The user's own message that began the turn (not the notes after it), for the mentioned-tool rule.</summary>
    public string? Task { get; init; }

    /// <summary>The tools called since the user's latest message, for the mentioned-tool rule.</summary>
    public IReadOnlySet<string>? CalledSince { get; init; }

    /// <summary>The reply's start the client wrote (<c>continue_final_message</c>): part of the
    /// reply for the rules that read it, though not repeated in the output.</summary>
    public string? Prefill { get; init; }

    /// <summary>The prompt's images, where they stand in it.</summary>
    public IReadOnlyList<PromptImage>? Images { get; init; }

    /// <summary>The prompt's audio clips, where they stand in it.</summary>
    public IReadOnlyList<PromptAudio>? Audio { get; init; }

    /// <summary>The residual entering one layer at some of the prompt's positions, kept as the prompt is read
    /// (for a speech generator that reads the model's state part way up). The prompt is read whole for it.</summary>
    public ResidualCapture? Residual { get; init; }

    /// <summary>N-gram packs blended into the logits outside thinking (null: none).</summary>
    public Amql.Inference.NGram.NGramPrior? NGram { get; init; }

    /// <summary>The request's own text as a pack, blended into a tool call's value while it is one
    /// unbroken word (a path, an anchor, an id, a name): see <see cref="ServerApp.CopyPrior"/>.</summary>
    public Amql.Inference.NGram.NGramPrior? Copy { get; init; }

    /// <summary>Memory packs mixed in by the model's own hidden state (null: none). See <see cref="GenerationRun.MemoryStep"/>.</summary>
    public Amql.Inference.Memory.MemoryPrior? Memory { get; init; }

    /// <summary>Contrastive context decoding: a second sequence runs the prompt without its context,
    /// and the reply follows what the context adds (null: off). See <see cref="ContrastPrompt"/>.</summary>
    public ContrastPlan? Contrast { get; init; }

    /// <summary>Fork and vote at the reasoning's close (null: one answer). See <see cref="AnswerVote"/>.</summary>
    public VoteSettings? Vote { get; init; }

    /// <summary>The tool arguments held to values seen in the conversation, and those values
    /// (<see cref="ToolGrammar.WithSeen"/>); null: none.</summary>
    public SeenArguments? Seen { get; init; }

    /// <summary>The tools one of <see cref="Tools"/> reaches by name, for the grammar of its calls alone
    /// (<see cref="WrappedTools"/>); null: none.</summary>
    public WrapperGrammar? Wrapped { get; init; }

    /// <summary>A LoRA held on the device beside the weights that this reply's sequence runs (null: the weights
    /// alone). Only the batch scheduler runs one; its state is never shared with a sequence that runs another.</summary>
    public DeviceLora? Lora { get; init; }

    /// <summary>A prompt- or prefix-tuning adapter put before this reply's prompt (ModelHost.VirtualTokens.cs); null:
    /// the model's default, if it has one, unless <see cref="NoVirtualTokens"/>. Only a model served one request at a
    /// time runs one.</summary>
    public VirtualTokenAdapter? VirtualTokens { get; init; }

    /// <summary>The request asked for no virtual tokens: not even the container's default.</summary>
    public bool NoVirtualTokens { get; init; }

    /// <summary>How many times this reply's rows go through the looped layers of the model's loop adapter
    /// (docs/loop-adapters.md); 1 is the model alone. Only the batch scheduler runs more, and a state kept from a
    /// reply is only reused by one of the same count.</summary>
    public int Passes { get; init; } = 1;

    /// <summary>What the request says its reply will need, for the router of a model with an expert map (docs/expert-hints.md); null:
    /// the router alone. The newest message and the reply's first tokens feel it, and only the batch scheduler runs one.</summary>
    public ExpertHint? ExpertHint { get; init; }

    /// <summary>How many experts this reply's tokens run (docs/expert-limits.md); null: the model's own count. The prompt is read
    /// with it too, so a state kept from a reply is only reused by one of the same limit. Only the batch scheduler runs one.</summary>
    public ExpertLimit? ExpertLimit { get; init; }

    /// <summary>The Entail adapters, by name, this reply runs (null: every one in the live set). The routing step
    /// (<see cref="EntailRouter"/>) sets it to the one program a request needs, or to none.</summary>
    public IReadOnlySet<string>? EntailOnly { get; init; }

    /// <summary>Entail adapters outside the live set that this reply runs after those of the set: the ones a request
    /// named (<see cref="RequestAdapters"/>), whose references the request holds until it ends.</summary>
    internal SharedAdapter[]? EntailExtra { get; init; }
}

/// <summary>An image made ready, and what the tower made of it once it has been read.</summary>
public sealed class ServedImage(PreparedImage image)
{
    public PreparedImage Image { get; } = image;

    /// <summary>Its tokens, once a request has needed them (written by the batch's thread alone).</summary>
    public float[]? Features { get; set; }
}

/// <summary>An image's place in a prompt.</summary>
public sealed record PromptImage(int Start, ServedImage Image);

/// <summary>An audio clip as the tower heard it: its rows, which take the place of its placeholder's.</summary>
public sealed class ServedAudio(float[] features, int rows)
{
    public float[] Features { get; } = features;
    public int Rows { get; } = rows;
}

/// <summary>An audio clip's place in a prompt.</summary>
public sealed record PromptAudio(int Start, ServedAudio Clip);

/// <summary>The residual entering layer <see cref="Layer"/> at the prompt positions <paramref name="wanted"/>
/// picks, filled in as the prompt is read (<see cref="GenerationParams.Residual"/>).</summary>
public sealed class ResidualCapture(int layer, Func<int, bool> wanted)
{
    public int Layer => layer;

    /// <summary>The rows kept, by prompt position.</summary>
    public Dictionary<int, float[]> Rows { get; } = new();

    /// <summary>Positions read before the prompt's own (a virtual-token adapter's, GenerationRun.Virtual.cs): the
    /// rows are counted from the prompt's first token, and those before it are not kept.</summary>
    internal int Skip { get; set; }

    internal void Take(int start, float[] rows, int width)
    {
        for (int r = 0; r < rows.Length / width; r++)
        {
            int at = start + r - Skip;
            if (at >= 0 && wanted(at))
            {
                Rows[at] = rows.AsSpan(r * width, width).ToArray();
            }
        }
    }
}

/// <summary>The audio clips lately sent, by file, so that a conversation about a clip hears it once.</summary>
public sealed class AudioCache
{
    private const int Most = 16;

    private readonly Dictionary<string, (ServedAudio Clip, long Used)> _clips = new(StringComparer.Ordinal);
    private long _clock;

    public ServedAudio Get(byte[] file, Func<byte[], ServedAudio> hear)
    {
        string key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(file));
        lock (_clips)
        {
            if (_clips.TryGetValue(key, out var known))
            {
                _clips[key] = (known.Clip, ++_clock);
                return known.Clip;
            }
        }
        var clip = hear(file);
        lock (_clips)
        {
            if (_clips.Count >= Most)
            {
                _clips.Remove(_clips.MinBy(p => p.Value.Used).Key);
            }
            _clips[key] = (clip, ++_clock);
        }
        return clip;
    }
}

/// <summary>The images lately sent, by file and token limit, so that a conversation about a picture reads it once.</summary>
public sealed class ImageCache
{
    private const int Most = 32;

    private readonly Dictionary<string, (ServedImage Image, long Used)> _images = new(StringComparer.Ordinal);
    private long _clock;

    public ServedImage Get(VisionPlan vision, byte[] file, int? tokens)
    {
        string key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(file)) + ":" + tokens;
        lock (_images)
        {
            if (_images.TryGetValue(key, out var known))
            {
                _images[key] = (known.Image, ++_clock);
                return known.Image;
            }
        }
        var image = new ServedImage(vision.Prepare(file, tokens));
        lock (_images)
        {
            if (_images.Count >= Most)
            {
                _images.Remove(_images.MinBy(p => p.Value.Used).Key);
            }
            _images[key] = (image, ++_clock);
        }
        return image;
    }
}

public sealed record GenerationResult(string Text, string FinishReason, int PromptTokens, int CompletionTokens)
{
    /// <summary>When the loop guard stopped the reply: its text with the repeats after the first
    /// round removed (what the reply had to say, once).</summary>
    public string? Looped { get; init; }

    /// <summary>Prompt tokens whose state was reused from an earlier request rather than prefilled.</summary>
    public int CachedTokens { get; init; }

    /// <summary>The generated token ids (stop token excluded).</summary>
    public IReadOnlyList<int> Tokens { get; init; } = Array.Empty<int>();

    /// <summary>The stop token the reply ended on, which <see cref="Tokens"/> leaves out; null when it ended
    /// otherwise (a stop string, the limit, a closed call).</summary>
    public int? StopToken { get; init; }

    /// <summary>Per-token logprobs for the completion, when requested.</summary>
    public IReadOnlyList<LogprobsResult>? Logprobs { get; init; }

    /// <summary>Perplexity over the completion tokens (exp of mean NLL).</summary>
    public float? Perplexity { get; init; }

    /// <summary>Mean Shannon entropy (nats) over the completion tokens.</summary>
    public float? MeanEntropy { get; init; }

    /// <summary>How a requested vote went, or why it did not run (null: none was asked for).</summary>
    public VoteReport? Vote { get; init; }
}

/// <summary>
/// Autoregressive generation over a decoder container: prefill the rendered
/// prompt, then sample until a stop token, a stop string, the token budget or
/// the context runs out. Text is decoded from the accumulated bytes each step,
/// so a character split across tokens is emitted once, whole. Entail adapters,
/// when the server was given any, run beside the model and rule on each next
/// token; with none, every token is the model's own draw.
/// <para>
/// On the GPU engine, requests are batched continuously (<see cref="BatchScheduler"/>):
/// each joins the running batch when it arrives, leaves it when it finishes, and
/// every step advances up to <see cref="GpuEngine.MaxBatch"/> of them in one
/// pass over the weights. Elsewhere one request runs at a time.
/// </para>
/// </summary>
public sealed partial class TextGenerator : IDisposable
{
    private readonly SideBySideSession _session;
    private readonly DecodeSession _partner;
    private readonly IReadOnlySet<int> _stopTokens;
    private readonly BatchScheduler? _batch;

    /// <summary>The share of the model's probability the way to a call must have for the
    /// announced-call rule to open it (default 1e-4, as for mentioned parameters).</summary>
    public static double AnnounceFloor { get; set; } = 1e-4;

    private static readonly Regex Intent = new(
        @"\b(let me|let's|i'll|i will|i'm going to|i am going to|i need to|now i|next i|i'm now|i shall)\b",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.Compiled);

    /// <summary>Whether a tool result tells the next call to pass a parameter: "Pass overwrite:
    /// true", "set 'force' to true", "use background=true"; not a field of the result
    /// (<c>"handle": "bg-95c9"</c>) nor a warning ("'handle' means poll or stop").</summary>
    public static bool SuggestsParameter(string results, string name) => Regex.IsMatch(results,
        $@"\b(?:pass|set|use|add|include|specify|with)\s+(?:the\s+)?[`'""]?{Regex.Escape(name)}[`'""]?\s*(?::|=|to\b)",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private static readonly Regex Negation = new(
        @"\b(?:not|don't|do not|never|no need|no|without|avoid|instead of|rather than|stop)\b",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.Compiled);

    /// <summary>Whether a message names a tool to use: the name as a whole word ("write it with
    /// create_file"), outside a clause that says not to ("no need to read_file it", "don't use
    /// edit_file").</summary>
    public static bool NamesTool(string text, string name) => ToolMention(text, name) >= 0;

    /// <summary>Where a message first names a tool to use (see <see cref="NamesTool"/>), or -1.</summary>
    public static int ToolMention(string text, string name)
    {
        foreach (Match m in Regex.Matches(text, $@"(?<![\w-]){Regex.Escape(name)}(?![\w-])"))
        {
            int start = text.LastIndexOfAny(['.', '!', '?', '\n', ';', ',', '('], Math.Max(m.Index - 1, 0)) + 1;
            if (!Negation.IsMatch(text[start..m.Index].Replace('’', '\'')))
            {
                return m.Index;
            }
        }
        return -1;
    }

    /// <summary>
    /// The tools a message names that a call may name now: those called already since it (a step
    /// may be done again, a file written again after a failed build), and the first one not called
    /// yet, since instructions name their tools in the order they are to be used.
    /// </summary>
    public static IReadOnlyList<string> ToolsDue(string text, IEnumerable<string> tools, IReadOnlySet<string>? called)
    {
        var named = tools.Select(t => (Tool: t, At: ToolMention(text, t))).Where(x => x.At >= 0).OrderBy(x => x.At).ToList();
        var due = named.Where(x => called?.Contains(x.Tool) == true).Select(x => x.Tool).ToList();
        if (named.FirstOrDefault(x => called?.Contains(x.Tool) != true) is { Tool: { } next })
        {
            due.Add(next);
        }
        return due;
    }

    /// <summary>Whether the sentence that ends at a colon says the reply is about to act
    /// ("Now let me build it", not "Here's what was done").</summary>
    public static bool AnnouncesAction(string beforeColon)
    {
        int start = beforeColon.LastIndexOfAny(['.', '!', '?', '\n']) + 1;
        return Intent.IsMatch(beforeColon[start..].Replace('’', '\''));
    }

    /// <summary>The settings the model carries, which come before the rules' own switches below.</summary>
    internal volatile ModelSettings Settings = ModelSettings.Empty;

    /// <summary>Set (<c>--mention-rule</c>) to steer calls to the tools and optional parameters the reply or the
    /// newest messages name. For a very small model; off by default, since it acts on the word alone: "find where the
    /// timeout is set" makes a larger model pass a timeout, and "edit_file was refused" makes it edit.</summary>
    public static bool MentionRuleEnabled { get; set; }

    /// <summary>Set false (<c>--free-tool-calls</c>) to let a reply write calls the tools do not declare.</summary>
    public static bool ToolGrammarEnabled { get; set; } = true;

    /// <summary>Set false (<c>--no-loop-guard</c>) to let a reply repeat itself until its token limit.</summary>
    public static bool LoopGuardEnabled { get; set; } = true;

    /// <summary>Set false (<c>--no-batch</c>) to run one request at a time even on the GPU engine.</summary>
    public static bool BatchingEnabled { get; set; } =
        Environment.GetEnvironmentVariable("AMQL_SERVER_BATCH")?.Trim() is not ("0" or "off" or "false");

    public HfTokenizer Tokenizer { get; }
    public ChatTemplate Template { get; }

    /// <summary>What the template does.</summary>
    internal ChatDialect Dialect => Template.Dialect;

    public int ContextLength { get; }

    /// <summary>The tokens that close and open a thinking block (the first of each mark), where they
    /// are tokens of their own.</summary>
    internal int? ThinkClose { get; }

    internal int? ThinkOpen { get; }

    /// <summary>What opens a thinking block that is written for the model.</summary>
    internal string OpenThinking => Dialect.ThinkOpen ?? "";

    /// <summary>What closes a thinking block from outside, after a line's end or within one.</summary>
    internal string CloseThinking(bool lineEnded) => Dialect.ThinkClose is not { } close ? ""
        : lineEnded ? close.TrimStart('\n') : close;

    /// <summary>Between a closed thinking block and a call that is written for the model.</summary>
    internal string AfterThinking => Dialect.ThinkClose is { } close ? close[close.TrimEnd().Length..] : "";

    /// <summary>A reply's text as a prompt would carry it: what <see cref="DecodeReply"/> undoes.</summary>
    internal string AsWritten(string reply) => _thinkMarks.Count == 0 ? reply
        : reply.Replace("<think>\n", OpenThinking).Replace("<think>", OpenThinking).Replace("</think>", Dialect.ThinkCloseMark);

    /// <summary>How the model writes its calls; null when the template's calls cannot be read.</summary>
    internal CallSyntax? Calls { get; }

    /// <summary>The model's marks around thinking, as tokens, and the marks every reply is read by;
    /// empty when the model writes those itself.</summary>
    private readonly List<(int[] Ids, string Text)> _thinkMarks = new();

    /// <summary>The special tokens that are part of a call's text.</summary>
    private readonly Dictionary<int, string> _callMarks = new();

    /// <summary>Where a call's name comes before its opener (<see cref="CallShape.NameFirst"/>): the token
    /// every message starts with, the opener, and the token that ends a message (null: not so).</summary>
    private readonly int? _nameHead, _nameOpener, _closeBeforeCall;

    /// <summary>Where a call's name comes first and a message ends before it, the token that ends the
    /// message: the first token of a call, though its text is empty (null: not so).</summary>
    internal int? CloseBeforeCall => _closeBeforeCall;

    /// <summary>A token's text as it stands in a reply: <see cref="TokenText"/>, and a call's marks.</summary>
    internal string ReplyPiece(int id, int vocab) => _callMarks.TryGetValue(id, out var mark) ? mark : TokenText(id, vocab);

    /// <summary>A reply's tokens as text: special tokens dropped, but for a model that
    /// marks its thinking or its calls with special tokens, those as the marks every reply
    /// is read by.</summary>
    internal string DecodeReply(IReadOnlyList<int> ids) => DecodeReply(ids, false, out _);

    /// <summary><see cref="DecodeReply(IReadOnlyList{int})"/> from inside a thinking block or not
    /// (<paramref name="thinking"/>), and whether it ends in one. Where a call's name comes before its opener,
    /// the name is no text of the reply (the call says it again), and is held back until the opener
    /// or another mark tells; a message that ends the thinking and starts a call closes it.</summary>
    internal string DecodeReply(IReadOnlyList<int> ids, bool thinking, out bool stillThinking)
    {
        stillThinking = thinking;
        if (_thinkMarks.Count == 0 && _callMarks.Count == 0)
        {
            return Tokenizer.DecodeText(ids);
        }
        var sb = new StringBuilder();
        int from = 0;
        void Plain(int to)
        {
            if (to > from)
            {
                sb.Append(Tokenizer.DecodeText(ids.Skip(from).Take(to - from).ToList()));
            }
        }
        for (int i = 0; i < ids.Count; i++)
        {
            var think = _thinkMarks.FirstOrDefault(m => Holds(ids, i, m.Ids));
            if (think.Text is not null)
            {
                thinking = think.Text == "<think>";
            }
            else if (thinking && ids[i] == _closeBeforeCall && i + 1 < ids.Count && ids[i + 1] == _nameHead)
            {
                Plain(i);
                sb.Append("</think>");
                thinking = false;
                from = i + 1;
                continue;
            }
            else if (ids[i] == _nameHead)
            {
                int next = i + 1;
                while (next < ids.Count && !Tokenizer.IsSpecial(ids[next]))
                {
                    next++;
                }
                if (next == ids.Count || ids[next] == _nameOpener)
                {
                    Plain(i);
                    from = next;
                    i = next - 1;
                    continue;
                }
            }
            string? mark = think.Text ?? _callMarks.GetValueOrDefault(ids[i]);
            if (mark is not null)
            {
                Plain(i);
                sb.Append(mark);
                i += (think.Ids?.Length ?? 1) - 1;
                from = i + 1;
            }
        }
        Plain(ids.Count);
        stillThinking = thinking;
        return sb.ToString();

        static bool Holds(IReadOnlyList<int> ids, int at, int[] mark)
        {
            for (int k = 0; k < mark.Length; k++)
            {
                if (at + k >= ids.Count || ids[at + k] != mark[k])
                {
                    return false;
                }
            }
            return true;
        }
    }

    /// <summary>The tokens end inside a thinking mark of several, so what they say is not settled yet.</summary>
    internal bool EndsInsideMark(IReadOnlyList<int> ids)
    {
        // A name after the head whose opener has not come yet.
        for (int i = ids.Count - 1; _nameHead is not null && i >= 0; i--)
        {
            if (ids[i] == _nameHead)
            {
                return true;
            }
            if (Tokenizer.IsSpecial(ids[i]))
            {
                break;
            }
        }
        foreach (var (mark, _) in _thinkMarks)
        {
            for (int n = Math.Min(mark.Length - 1, ids.Count); n > 0; n--)
            {
                bool same = true;
                for (int k = 0; k < n && same; k++)
                {
                    same = ids[ids.Count - n + k] == mark[k];
                }
                if (same)
                {
                    return true;
                }
            }
        }
        return false;
    }

    internal IReadOnlySet<int> StopTokenIds => _stopTokens;

    private string?[]? _tokenTexts;

    /// <summary>A token's own text, for structured output to check; empty for a special token
    /// (it would vanish from the decoded reply, so it is never allowed there) or a padding row.</summary>
    /// <summary>A token's text, from the cache <see cref="TokenText"/> fills when it is there.</summary>
    internal string TokenPiece(int id)
    {
        var texts = _tokenTexts;
        if (texts is not null && (uint)id < (uint)texts.Length)
        {
            return TokenText(id, texts.Length);
        }
        try
        {
            return Tokenizer.IsSpecial(id) ? "" : Tokenizer.DecodeText(new[] { id });
        }
        catch (TokenizerException)
        {
            return "";
        }
    }

    internal string TokenText(int id, int vocab)
    {
        var texts = _tokenTexts;
        if (texts is null || texts.Length < vocab)
        {
            texts = _tokenTexts = new string?[vocab];
        }
        if ((uint)id >= (uint)texts.Length)
        {
            return "";
        }
        if (texts[id] is { } known)
        {
            return known;
        }
        string text;
        try
        {
            text = Tokenizer.IsSpecial(id) ? "" : Tokenizer.DecodeText(new[] { id });
        }
        catch (TokenizerException)
        {
            text = "";   // a padding row of the head, no token at all
        }
        return texts[id] = text;
    }

    /// <summary>The adapters running beside the model: for a batching model, the live set new replies take.</summary>
    public IReadOnlyList<IEntailAdapter> Adapters => Live is { } live ? live.Current.Select(a => a.Root).ToArray() : _fixedAdapters;

    private readonly IReadOnlyList<IEntailAdapter> _fixedAdapters;

    /// <summary>The adapters a batching model runs, which can be changed while it serves; null when requests
    /// run one at a time, whose adapters are fixed at load.</summary>
    internal LiveAdapters? Live { get; }

    /// <summary>Whether the template renders tools, calls and tool results.</summary>
    public bool RendersTools => Dialect is { WritesTools: true, WritesCalls: true, WritesResults: true } && Calls is not null;

    /// <summary>Whether the template has a thinking switch.</summary>
    public bool Thinks => Dialect.ThinkSwitch && Dialect.ThinkOpen is not null;

    /// <summary>Requests that can generate at once: the batch size on the GPU engine, else 1.</summary>
    public int Concurrency => _batch is null ? 1 : GpuEngine.MaxBatch;

    /// <summary>The batch scheduler, when requests are batched on the GPU engine.</summary>
    internal BatchScheduler? Batch => _batch;

    /// <summary>The weights the device engine was built from.</summary>
    internal WeightLoader Weights => _partner.Weights;

    /// <summary>The plan the model runs (its device engine was built from it).</summary>
    internal ComponentOpPlan Plan => _partner.Runtime.Plan;

    /// <summary>Whether a reply running alone speculates (a drafter, drafting on; batched replies step).</summary>
    public bool Speculates => _batch?.Speculates == true;

    /// <summary>Speculative steps run and the drafts they made and kept, since the model loaded.</summary>
    public (long Steps, long Drafted, long Kept) SpeculationCounts => _batch?.SpeculationCounts ?? default;

    /// <summary>The model's identity for memory packs (null: it has none, e.g. no final norm).</summary>
    public string? MemoryKey { get; }

    /// <summary>How the model reads images, when it does.</summary>
    public VisionPlan? Vision { get; private set; }

    internal ImageCache Images { get; } = new();

    /// <summary>How the model hears audio in a chat, when it does.</summary>
    public Amql.Inference.Audio.AudioPlan? Hearing { get; private set; }

    internal AudioCache Clips { get; } = new();

    /// <summary>Lets requests carry audio clips: the container's audio encoder runs on the GPU engine.</summary>
    internal bool UseAudio(Amql.Inference.Audio.AudioPlan plan, OperandStore store)
    {
        if (_batch is null)
        {
            return false;
        }
        _batch.UseAudio(plan, store);
        Hearing = plan;
        return true;
    }

    /// <summary>Lets requests carry images: the container's tower runs on the GPU engine.</summary>
    internal bool UseVision(VisionPlan plan, OperandStore store)
    {
        // Adapters read an image's tokens as tokens they do not know, as they read any other.
        if (_batch is null)
        {
            return false;
        }
        _batch.UseVision(plan, store);
        Vision = plan;
        return true;
    }

    /// <summary>A rendered prompt as tokens, each image's mark replaced by the tokens it takes.</summary>
    internal (int[] Prompt, IReadOnlyList<PromptImage>? Images) EncodeWithImages(string rendered, IReadOnlyList<ChatPart> images)
    {
        var (prompt, placed, _) = EncodeWithMedia(rendered, images);
        return (prompt, placed);
    }

    /// <summary>A rendered prompt as tokens, each image's and each audio clip's mark replaced by the rows it takes.</summary>
    internal (int[] Prompt, IReadOnlyList<PromptImage>? Images, IReadOnlyList<PromptAudio>? Audio) EncodeWithMedia(string rendered, IReadOnlyList<ChatPart> media)
    {
        var ids = Tokenizer.EncodeToIds(rendered);
        if (media.Count == 0)
        {
            return (ids.ToArray(), null, null);
        }
        var images = media.Where(m => m.Audio is null).ToList();
        var clips = media.Where(m => m.Audio is not null).ToList();
        var vision = Vision;
        var hearing = Hearing;
        if (images.Count > 0 && (vision is null || ids.Count(i => i == vision.ImageToken) != images.Count))
        {
            throw new ArgumentException("the text of a message holds the mark that stands for an image");
        }
        if (clips.Count > 0 && (hearing is null || ids.Count(i => i == hearing.Token) != clips.Count))
        {
            throw new ArgumentException("the text of a message holds the mark that stands for audio");
        }
        var prompt = new List<int>(ids.Count + images.Count * (vision?.SoftTokens ?? 0));
        var placed = new List<PromptImage>();
        var heard = new List<PromptAudio>();
        foreach (int id in ids)
        {
            if (hearing is not null && clips.Count > 0 && id == hearing.Token)
            {
                var clip = Clips.Get(clips[heard.Count].Audio!, file => _batch!.Hear(hearing, Amql.Inference.Audio.AudioFile.Read(file)));
                heard.Add(new PromptAudio(prompt.Count, clip));
                prompt.AddRange(Amql.Inference.Audio.AudioPlan.Ids(clip.Features, clip.Rows));
                continue;
            }
            if (vision is null || images.Count == 0 || id != vision.ImageToken)
            {
                prompt.Add(id);
                continue;
            }
            var part = images[placed.Count];
            var image = Images.Get(vision, part.Image!, part.ImageDetail switch
            {
                "low" => vision.Limits[0],
                "high" => vision.Limits[^1],
                _ => null,
            });
            placed.Add(new PromptImage(prompt.Count + (vision.BeginToken >= 0 ? 1 : 0), image));
            vision.Expand(prompt, image.Image);
        }
        return (prompt.ToArray(), placed.Count > 0 ? placed : null, heard.Count > 0 ? heard : null);
    }

    /// <summary>Why requests are not batched, when they are not.</summary>
    public string? BatchRefusal { get; }

    public TextGenerator(DecodeSession session, HfTokenizer tokenizer, ChatTemplate template, IReadOnlySet<int> stopTokens, int contextLength)
        : this(session, Array.Empty<IEntailAdapter>(), null, tokenizer, template, stopTokens, contextLength)
    {
    }

    /// <param name="adapterDirs">The directory each of <paramref name="adapters"/> was read from, in order
    /// (named by them in the API); null names them by position.</param>
    public TextGenerator(DecodeSession partner, IReadOnlyList<IEntailAdapter> adapters, Func<int[], int[]?>? priorPrompt,
        HfTokenizer tokenizer, ChatTemplate template, IReadOnlySet<int> stopTokens, int contextLength,
        IReadOnlyList<string>? adapterDirs = null)
    {
        _session = new SideBySideSession(partner, adapters) { PriorPrompt = priorPrompt };
        _partner = partner;
        MemoryKey = ServerMemory.KeyOf(partner);
        _fixedAdapters = adapters;
        Tokenizer = tokenizer;
        Template = template;
        _stopTokens = stopTokens;
        ContextLength = contextLength;
        var dialect = template.Dialect;
        if (dialect.ThinkOpenMark.Length > 0)
        {
            foreach (var (mark, text) in new[] { (dialect.ThinkOpenMark, "<think>"), (dialect.ThinkCloseMark, "</think>") })
            {
                var ids = tokenizer.EncodeToIds(mark).ToArray();
                int? token = ids.Length > 0 && TurnMarks.First(tokenizer, mark) == ids[0] ? ids[0] : null;
                if (text == "<think>")
                {
                    ThinkOpen = token;
                }
                else
                {
                    ThinkClose = token;
                }
                if (token is not null && (mark != text || ids.Any(tokenizer.IsSpecial)))
                {
                    _thinkMarks.Add((ids, text));
                }
            }
        }
        Calls = dialect.Calls is { } shape ? new CallSyntax(shape) : null;
        foreach (int id in (Calls?.Pieces ?? []).SelectMany(piece => TurnMarks.All(tokenizer, piece)).Where(tokenizer.IsSpecial))
        {
            _callMarks[id] = tokenizer.DecodeText(new[] { id }, skipSpecialTokens: false);
        }
        if (dialect.Calls is { NameFirst: true } named && tokenizer.EncodeToIds(named.Head).ToArray() is [int head] && tokenizer.IsSpecial(head) &&
            tokenizer.EncodeToIds(named.Opener).ToArray() is [int opener] && tokenizer.IsSpecial(opener))
        {
            (_nameHead, _nameOpener) = (head, opener);
            // A thinking close that is how a message ends, the head and then the words' own mark: before a
            // call, its first token and the head close the thinking.
            if (tokenizer.EncodeToIds(dialect.ThinkCloseMark).ToArray() is [int ends, int then, _, ..] && then == head)
            {
                _closeBeforeCall = ends;
            }
        }

        if (!BatchingEnabled)
        {
            BatchRefusal = "batching is off (--no-batch)";
        }
        else if (!CudaShim.Enabled)
        {
            BatchRefusal = "no CUDA device";
        }
        else if (partner.DeviceEngine() is not { } engine)
        {
            BatchRefusal = $"the GPU engine does not run this model ({partner.GpuRefusal})";
        }
        else if (engine.BatchRefusal is { } alone)
        {
            BatchRefusal = alone;
        }
        else
        {
            try
            {
                foreach (var adapter in adapters)
                {
                    adapter.Sibling().Dispose();
                }
                var live = new LiveAdapters(adapters.Select((a, i) =>
                {
                    string dir = adapterDirs is { } dirs && i < dirs.Count ? dirs[i] : $"adapter-{i}";
                    return new SharedAdapter(LiveAdapterName(dir), dir, a);
                }));
                _batch = new BatchScheduler(engine, this, live, priorPrompt);
                Live = live;
            }
            catch (InvalidOperationException e)
            {
                BatchRefusal = $"an adapter cannot run once per request: {e.Message}";
            }
        }
    }

    /// <summary>An adapter's name in the API: its directory's own name, without the <c>@version</c> an upload's folder has.</summary>
    internal static string LiveAdapterName(string dir) => System.IO.Path.GetFileName(System.IO.Path.GetFullPath(dir).TrimEnd('/', '\\')) is var n &&
        n.IndexOf('@') is > 0 and var at ? n[..at] : n;

    /// <summary>The prompt as token ids. The rendered template already carries
    /// every special token it needs, so no post-processor template is added —
    /// HF tokenises chat prompts with <c>add_special_tokens=False</c>.</summary>
    public int[] EncodePrompt(IReadOnlyList<ChatMessage> messages, bool enableThinking, IReadOnlyList<System.Text.Json.JsonElement>? tools = null) =>
        Tokenizer.EncodeToIds(Template.Apply(messages, enableThinking, tools)).ToArray();

    public void Warm()
    {
        _session.Reset();
        _session.Prefill(new[] { 0 });
        _session.Reset();
    }

    /// <summary>Generates a reply. Safe to call from several threads at once
    /// when requests are batched; otherwise the caller runs one at a time.</summary>
    public GenerationResult Generate(int[] prompt, GenerationParams p, Action<string>? onDelta,
        CancellationToken cancel, int? logprobsTopK = null)
    {
        // ModelHost.VirtualTokens.cs: the request's prompt- or prefix-tuning adapter, or the container's default.
        var virtualTokens = VirtualTokensFor(p);
        if (_batch is not null)
        {
            if (virtualTokens is not null)
            {
                // Its ids before the prompt (GenerationRun.Virtual.cs): the batch reads its rows there.
                (prompt, p) = WithVirtualTokens(prompt, p, virtualTokens);
            }
            p = ContrastFor(prompt, p);
            return _batch.Run(new GenerationRun(this, prompt, p, onDelta, cancel, logprobsTopK) { Virtual = virtualTokens });
        }
        p = ContrastFor(prompt, p);
        var run = new GenerationRun(this, prompt, p, onDelta, cancel, logprobsTopK);
        if (p.Lora is not null)
        {
            throw new InvalidOperationException("a LoRA beside the weights runs only on the batch scheduler");
        }
        if (p.Passes > 1)
        {
            throw new InvalidOperationException("a loop adapter runs only on the batch scheduler");
        }
        if (p.ExpertLimit is not null)
        {
            throw new InvalidOperationException("an expert limit runs only on the batch scheduler");
        }
        run.DeclineVote($"the model is not served in batches ({BatchRefusal})");
        if (cancel.IsCancellationRequested)
        {
            // The client went while the request waited its turn: its prompt is not read. (Once begun, a
            // prefill here runs whole; the steps after it see the cancellation at the next token.)
            run.Abort("cancelled");
            return run.Result!;
        }
        _session.Reset();
        _partner.VirtualTokens = virtualTokens;
        try
        {
            _session.Prefill(prompt);
            LogitsRow logits = () => _session.Logits.Row(0);
            run.Begin(logits, _session.Verdict, _session.Prior);
            while (run.Next() is { } token)
            {
                _session.Step(token);
                run.Fed(logits, _session.Verdict);
            }
        }
        finally
        {
            if (virtualTokens is not null)
            {
                // Nothing else that reads through this session (a warm-up, the router) gets them.
                _session.Reset();
                _partner.VirtualTokens = null;
            }
        }
        return run.Result!;
    }

    /// <summary>The container's default virtual-token adapter, read when a reply asks (the host sets it); null: none.</summary>
    internal Func<VirtualTokenAdapter?>? VirtualTokensDefault { get; set; }

    /// <summary>Reads a prompt and keeps its state for the request that follows, saying nothing
    /// (BatchScheduler.Prepared.cs); null where the model is not served in batches, since only the batch keeps prompts.</summary>
    public PreparedPrompt? ReadAhead(int[] prompt, GenerationParams p, bool open, CancellationToken cancel) =>
        _batch?.ReadAhead(this, prompt, p, open, cancel);

    /// <summary>The contrast as this prompt runs it, or none (and why, in the log): it needs the
    /// batch, where the second sequence steps beside the reply's.</summary>
    private GenerationParams ContrastFor(int[] prompt, GenerationParams p)
    {
        if (p.Contrast is not { } plan)
        {
            return p;
        }
        if (_batch is null)
        {
            ContrastPrompt.Log($"runs plain: requests are not batched ({BatchRefusal})");
            return p with { Contrast = null };
        }
        if (plan.For(prompt) is not { } fitted)
        {
            ContrastPrompt.Log("runs plain: the prompt is not the one the contrast was made for");
            return p with { Contrast = null };
        }
        return p with { Contrast = fitted };
    }

    /// <summary>Stops the batch thread, then frees the model's session and with it its device engine
    /// (weights, KV cache, graphs), so an unloaded model gives its device memory back. A batch thread
    /// that does not stop in time keeps the engine: freeing it under a running step would crash.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _batch?.Dispose();
        if (_batch is { Stopped: false })
        {
            Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} the batch thread did not stop: its engine is left allocated");
            return;
        }
        _partner.Dispose();
    }

    private bool _disposed;
}

/// <summary>
/// One reply being generated, step by step: given the next-token logits (and
/// what the adapters require), it picks the next token, decodes and emits the
/// text, and says when the reply is over — a stop token, a stop string, the
/// token budget or cancellation. Who runs the model (one session, or a batch of
/// sequences) is not its concern.
/// </summary>
/// <summary>
/// Whether a reply's own tail is one stretch said again and again, back to back: at least
/// <see cref="Repeats"/> times and <see cref="Tokens"/> tokens in all, for a stretch of up to
/// <see cref="LongestPeriod"/> tokens. Only the reply is read, never the prompt, so copying a
/// path or a command from the conversation is never mistaken for a loop; and code that merely
/// resembles itself line to line does not repeat token for token for that long.
/// </summary>
public static class LoopGuard
{
    public const int Repeats = 4, Tokens = 192, LongestPeriod = 256;

    /// <summary>A counting loop (lines that differ only in a number or hash) must be held much
    /// longer before it counts: a numbered list is fine, the same line numbered 2,000 times is not.</summary>
    public const int CountingRepeats = 16, CountingTokens = 512;

    /// <summary>The key a number or hash token has in a loose sequence.</summary>
    public const int Counter = -1;

    /// <summary>Whether a token's text is a number or a piece of a hash (hex with a digit).</summary>
    public static bool IsCounter(string piece)
    {
        string t = piece.Trim();
        return t.Length > 0 && t.Any(char.IsDigit) && t.All(Uri.IsHexDigit);
    }

    /// <summary>The loop a loose sequence (number and hash tokens keyed <see cref="Counter"/>)
    /// is in: "L2196:c74105│ //", "L2197:…" over and over. Needs <see cref="CountingRepeats"/>
    /// rounds and <see cref="CountingTokens"/> tokens.</summary>
    public static (int Period, int Repeats)? FindCounting(IReadOnlyList<int> loose, int from = 0) =>
        Find(loose, from, CountingRepeats, CountingTokens);

    /// <summary>The loop the tail of <paramref name="reply"/> is in, looking no further back
    /// than <paramref name="from"/>; null when it is in none.</summary>
    public static (int Period, int Repeats)? Find(IReadOnlyList<int> reply, int from = 0) =>
        Find(reply, from, Repeats, Tokens);

    private static (int Period, int Repeats)? Find(IReadOnlyList<int> reply, int from, int Repeats, int Tokens)
    {
        int n = reply.Count;
        if (n - from < Tokens)
        {
            return null;
        }
        for (int period = 1; period <= LongestPeriod && period * Repeats <= n - from; period++)
        {
            // How far back the tail keeps its period.
            int k = 0;
            while (n - 1 - k - period >= from && reply[n - 1 - k] == reply[n - 1 - k - period])
            {
                k++;
            }
            int span = k + period;
            if (span >= Tokens && span / period >= Repeats)
            {
                return (period, span / period);
            }
        }
        return null;
    }
}

/// <summary>The current next-token logits of one reply, wherever they are.</summary>
internal delegate ReadOnlySpan<float> LogitsRow();

internal sealed partial class GenerationRun
{
    /// <summary>Steps at which the copy prior moved a call's value (all replies; for the log).</summary>
    internal static int CopyNudges;

    /// <summary>Times a call begun inside the reasoning closed the reasoning instead.</summary>
    internal static int CallsKeptOutOfReasoning;

    private readonly TextGenerator _g;
    private readonly GenerationParams _p;
    private readonly Action<string>? _onDelta;
    private readonly CancellationToken _cancel;

    /// <summary>Whether the request was given up.</summary>
    public bool Cancelled => _cancel.IsCancellationRequested || Volatile.Read(ref _gaveWay) != 0;

    /// <summary>Set when it is.</summary>
    public CancellationToken Cancel => _cancel;

    /// <summary>The most tokens the reply may take.</summary>
    public int Budget => _budget;
    private readonly int? _logprobsTopK;
    private readonly SamplingConfig _config;
    private readonly Random _rng;
    private readonly int _budget;
    private readonly int _holdBack;
    private readonly Queue<int> _forced = new();
    private readonly List<int> _generated = new();
    private readonly List<int> _loose = new();   // _generated with number and hash tokens as one
    private readonly List<LogprobsResult>? _logprobs;
    private bool _forcePending;
    private string _emitted = string.Empty;
    private readonly JsonConstraint? _json;
    private readonly ToolGrammar? _toolGrammar;
    private ICallConstraint? _call;
    private bool _said;   // something but blank space, thinking aside
    private int _openMatch;   // how much of a call's opening the reply's text ends with
    private bool _thinkClosed;
    private int _loopFrom;   // the loop guard looks only at tokens from here on
    private float[]? _masked;
    private LogitsRow _logits = null!;
    private float[]? _blended;      // this step's logits with the n-gram packs blended in
    private float[]? _copyIn;       // the logits the copy prior reads
    private CallValueScanner? _scan; // where the call being written stands, for the copy prior
    private bool _blendedNow;
    private EntailVerdict _verdict = EntailVerdict.Silence;
    private IReadOnlyList<double>? _prior;
    private int? _stopToken;

    public int[] Prompt { get; }

    /// <summary>The LoRA beside the weights this reply runs, or null (see <see cref="GenerationParams.Lora"/>).</summary>
    public DeviceLora? Lora => _p.Lora;

    /// <summary>The passes it makes of a loop adapter's layers (see <see cref="GenerationParams.Passes"/>).</summary>
    public int Passes => _p.Passes;

    /// <summary>The hint its rows route with (see <see cref="GenerationParams.ExpertHint"/>), or null.</summary>
    public ExpertHint? ExpertHint => _p.ExpertHint;

    /// <summary>The experts its tokens run (see <see cref="GenerationParams.ExpertLimit"/>), or null for the model's own count.</summary>
    public ExpertLimit? ExpertLimit => _p.ExpertLimit;

    /// <summary>Whether its sequence's state is the weights' alone, as those stored on disk, held for a system block or
    /// taken from a peer are.</summary>
    public bool PlainState => Lora is null && Passes == 1 && ExpertLimit is null;

    /// <summary>The Entail adapters this reply runs, by name (null: all; see <see cref="GenerationParams.EntailOnly"/>).</summary>
    public IReadOnlySet<string>? EntailOnly => _p.EntailOnly;

    /// <summary>The Entail adapters outside the live set it runs (see <see cref="GenerationParams.EntailExtra"/>).</summary>
    internal SharedAdapter[]? EntailExtra => _p.EntailExtra;

    /// <summary>The conversation the request says it belongs to (hashed), if it does.</summary>
    public string? Session => _p.Session;

    /// <summary>How many of <see cref="Prompt"/>'s tokens were reused rather than prefilled.</summary>
    public int CachedTokens { get; set; }

    /// <summary>The prompt's images.</summary>
    public IReadOnlyList<PromptImage> Images => _p.Images ?? [];

    /// <summary>The prompt's audio clips.</summary>
    public IReadOnlyList<PromptAudio> Audio => _p.Audio ?? [];

    /// <summary>What of the model's state the prompt's read keeps (null: nothing).</summary>
    public ResidualCapture? Residual => _p.Residual;

    /// <summary>The finished reply, once <see cref="Next"/> has returned null.</summary>
    public GenerationResult? Result { get; private set; }

    /// <summary>The request this reply serves, for the monitor (taken on the request's own flow).</summary>
    public RequestTrace? Trace { get; } = ServerStats.Current;

    public GenerationRun(TextGenerator g, int[] prompt, GenerationParams p, Action<string>? onDelta,
        CancellationToken cancel, int? logprobsTopK)
    {
        if (prompt.Length == 0)
        {
            throw new ArgumentException("the prompt renders to no tokens");
        }
        _budget = Math.Min(p.MaxTokens, g.ContextLength - prompt.Length);
        if (_budget <= 0)
        {
            throw new ArgumentException($"the prompt is {prompt.Length} tokens, which fills the {g.ContextLength}-token context");
        }
        _g = g;
        Prompt = prompt;
        _p = p;
        _onDelta = onDelta;
        _cancel = cancel;
        _logprobsTopK = logprobsTopK;
        _config = new SamplingConfig(p.Seed, p.Temperature, TopK: p.TopK, TopP: p.TopP >= 1f ? 0f : p.TopP);
        _rng = new Random(p.Seed);
        _logprobs = logprobsTopK is > 0 ? new List<LogprobsResult>() : null;
        _holdBack = p.Stop.Count == 0 ? 0 : p.Stop.Max(s => s.Length) - 1;
        _json = p.Json is null ? null : new JsonConstraint(p.Json);
        if (p.Tools is { Count: > 0 } tools && (g.Settings.Flag("tool_grammar") ?? TextGenerator.ToolGrammarEnabled) && g.Calls is not null)
        {
            _toolGrammar = ToolGrammar.Compile(tools).WithWrapped(p.Wrapped, p.Seen).WithSeen(p.Seen);
            if (p.Prefill is { Length: > 0 } started && !p.Thinking)
            {
                WatchForCall(started);   // a started reply may already have opened a call
            }
        }
        // Forced text goes in after the thinking block, or at once without one.
        _forcePending = p.Forced is not null;
        if (_forcePending && !p.Thinking)
        {
            Enqueue(p.Forced!);
        }
        else if (_forcePending && !p.ThinkOpened)
        {
            // The call follows the block, so there must be one.
            foreach (int id in g.Tokenizer.EncodeToIds(g.OpenThinking))
            {
                _forced.Enqueue(id);
            }
        }
    }

    /// <summary>The logits after the prompt, and what the adapters require of the first token.</summary>
    public void Begin(LogitsRow logits, EntailVerdict verdict, IReadOnlyList<double>? prior)
    {
        _logits = logits;
        _verdict = verdict;
        _prior = prior;
        _without = null;
        _detached = false;
    }

    /// <summary>The logits after the token <see cref="Next"/> returned.</summary>
    public void Fed(LogitsRow logits, EntailVerdict verdict)
    {
        _logits = logits;
        _verdict = verdict;
        _without = null;   // the contrast's row comes after, when its sequence stepped too
        _firstHidden = null;   // the step's own row from now on
        _detached = false;
    }

    /// <summary>The next token to run the model on, or null when the reply is over.</summary>
    public int? Next()
    {
        if (Result is not null)
        {
            return null;
        }
        if (_generated.Count >= _budget || _cancel.IsCancellationRequested)
        {
            return Finish("length");
        }
        if (PauseForVote())
        {
            return null;   // the reasoning has closed: the scheduler forks the answers here
        }
        _blendedNow = false;
        ContrastStep();
        if (_p.NGram is { } prior && _forced.Count == 0 && (!_p.Thinking || _thinkClosed) &&
            (prior.Scope == "all" || _call is not null || Amql.Inference.NGram.NGramPrior.InFencedCode((_p.Prefill ?? "") + _stableText)))
        {
            var raw = Base();
            _blended ??= new float[raw.Length];
            _blendedNow = prior.Apply(raw, Context(prior), _blended);
        }
        // Inside a call's value that is one unbroken word so far, the request's own text may say how
        // it goes on: a small model garbles a path or an anchor it has in view.
        if (_p.Copy is { } copy && _call is not null && _forced.Count == 0 && _scan is { InValue: true } scan &&
            scan.Value.Length > 0 && !scan.Value.Any(char.IsWhiteSpace))
        {
            var row = Row();
            _copyIn ??= new float[row.Length];
            row.CopyTo(_copyIn);
            _blended ??= new float[row.Length];
            if (copy.Apply(_copyIn, Context(copy), _blended))
            {
                _blendedNow = true;
                CopyNudges++;
            }
        }
        MemoryStep();

        int token;
        bool wasForced = _forced.Count > 0;
        if (wasForced)
        {
            token = _forced.Dequeue();
        }
        else if (_json is not null)
        {
            token = Constrained(_json);
        }
        else if (_call is not null)
        {
            token = Constrained(_call);
        }
        else if (AnnouncedCall() is { } announced)
        {
            token = Constrained(announced);
        }
        else if (_p.NoCalls && _g.Calls is { } calls && (!_p.Thinking || _thinkClosed))
        {
            token = Constrained(NoCallOpen.After(calls, (_p.Prefill ?? "") + _stableText));
        }
        else if (_verdict.Silent)
        {
            LogprobsResult? lp;
            (token, lp) = Sampler.SampleWithLogprobs(Row(), _config, _rng, _logprobsTopK);
            if (lp is not null)
            {
                _logprobs!.Add(lp);
            }
        }
        else
        {
            // An adapter rules on this token; logprobs still describe the model's own distribution.
            (token, _) = _verdict.Choose(Row(), _prior, r => Sampler.Sample(r, _config, _rng));
            if (_logprobs is not null && Sampler.SampleWithLogprobs(Row(), _config, new Random(0), _logprobsTopK).Logprobs is { } lp)
            {
                _logprobs.Add(lp);
            }
        }
        // A call written inside the reasoning is lost: it is not a call there, and the reply ends with
        // nothing said. The token that would complete a call's markup closes the reasoning instead, and
        // the model writes its call where it counts.
        if (!wasForced && _toolGrammar is not null && _p.Thinking && !_thinkClosed && _g.ThinkClose is not null &&
            _json is null && _call is null && _g.Calls is { } inReasoning &&
            !NoCallOpen.After(inReasoning, (_p.Prefill ?? "") + _stableText).Accepts(_g.TokenPiece(token)))
        {
            foreach (int id in _g.Tokenizer.EncodeToIds(_g.CloseThinking(lineEnded: false)))
            {
                _forced.Enqueue(id);
            }
            if (_forced.Count > 0)
            {
                token = _forced.Dequeue();
                CallsKeptOutOfReasoning++;
            }
        }
        if (_g.StopTokenIds.Contains(token))
        {
            _stopToken = token;
            return Finish("stop");
        }
        if (_generated.Count == 0 && _p.Thinking && !_p.ThinkOpened && _forced.Count == 0 &&
            (_g.ThinkOpen is { } opens ? token != opens : !_g.Dialect.ThinkOpenMark.StartsWith(_g.TokenPiece(token).Trim(), StringComparison.Ordinal)))
        {
            _thinkClosed = true;   // it chose not to think
        }
        string piece = _g.ReplyPiece(token, _logits().Length);
        _json?.Advance(piece);
        if (_call is not null)
        {
            _call.Advance(piece);
            _scan?.Feed(piece);
            if (_call.Done)
            {
                _call = null;
                _scan = null;
            }
        }
        else if (_toolGrammar is not null && (!_p.Thinking || _thinkClosed))
        {
            WatchForCall(piece);
        }
        CountContrast();
        _generated.Add(token);
        _loose.Add(LoopGuard.IsCounter(piece) ? LoopGuard.Counter : token);
        if (token == _g.ThinkClose)
        {
            _thinkClosed = true;
        }
        if (_forcePending && _p.Thinking && token == _g.ThinkClose)
        {
            Enqueue(_g.AfterThinking + _p.Forced);
        }

        if (_p.ThinkingBudget > 0 && _p.Thinking && !_thinkClosed && _g.ThinkClose is not null && _json is null && _call is null && _forced.Count == 0
            && ThinkingLimit.For(_p.ThinkingBudget, _budget) is var limit && _generated.Count >= limit
            && (piece.EndsWith('\n') || _generated.Count >= limit + ThinkingLimit.LineWait))
        {
            // Out of thinking budget: close the block, at the end of a line when one comes soon.
            foreach (int id in _g.Tokenizer.EncodeToIds(_g.CloseThinking(piece.EndsWith('\n'))))
            {
                _forced.Enqueue(id);
            }
            _loopFrom = _generated.Count;
        }

        string text = Text();
        int stopAt = FirstStop(text, _p.Stop);
        if (stopAt >= 0)
        {
            Emit(text[..stopAt]);
            _emitted = text[..stopAt];
            Result = Build(_emitted, "stop");
            return null;
        }
        // Hold back a trailing partial character, and enough text that a
        // stop string straddling the next token is never half-sent.
        int safe = text.Length;
        while (safe > 0 && text[safe - 1] == '�')
        {
            safe--;
        }
        safe = Math.Max(_emitted.Length, safe - _holdBack);
        Emit(text[..safe]);
        if (_json is null && _generated.Count % 8 == 0 && (_g.Settings.Flag("loop_guard") ?? TextGenerator.LoopGuardEnabled) &&
            (LoopGuard.Find(_generated, _loopFrom) ?? LoopGuard.FindCounting(_loose, _loopFrom)) is { } loop)
        {
            if (_p.Thinking && !_thinkClosed && _g.ThinkClose is not null && _forced.Count == 0)
            {
                // Thinking that circles is closed, and the answer goes on from there.
                Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} loop guard: thinking repeats a {loop.Period}-token stretch {loop.Repeats} times; closing it");
                foreach (int id in _g.Tokenizer.EncodeToIds(_g.CloseThinking(lineEnded: false)))
                {
                    _forced.Enqueue(id);
                }
                _loopFrom = _generated.Count;
            }
            else
            {
                Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} loop guard: the reply repeats a {loop.Period}-token stretch {loop.Repeats} times; " +
                                        $"stopped at {_generated.Count} tokens");
                int keep = _generated.Count - loop.Period * (loop.Repeats - 1);
                string once = _g.DecodeReply(_generated.GetRange(0, keep)).TrimEnd('�');
                Finish("length");
                Result = Result! with { Looped = once };
                return null;
            }
        }
        return _generated.Count >= _budget ? Finish("length") : token;
    }

    // The reply's text so far, decoded incrementally: the text of the first
    // _stableTokens tokens (which end on a whole character) is kept, and only
    // the tokens after it are decoded each step. UTF-8 cut at a character
    // boundary decodes the same in pieces as whole, so this is the full decode.
    private string _stableText = string.Empty;
    private int _stableTokens;
    private bool _stableThinking;

    private string Text()
    {
        var tail = _generated.GetRange(_stableTokens, _generated.Count - _stableTokens);
        string text = _stableText + _g.DecodeReply(tail, _stableThinking, out bool thinking);
        // A tail ending mid-character waits for its next token; one that never
        // completes (invalid bytes) is kept as decoded after 64 tokens.
        if (tail.Count > 0 && !_g.EndsInsideMark(tail) && (text.Length == 0 || text[^1] != '�' || tail.Count > 64))
        {
            _stableText = text;
            _stableTokens = _generated.Count;
            _stableThinking = thinking;
        }
        return text;
    }

    private string CallOpen => _g.Calls!.Open;

    /// <summary>Set (<c>--announce-rule</c>) to open a call where a reply ends on "…let me build it:". For a very small
    /// model; off by default.</summary>
    internal static bool AnnounceRuleEnabled;

    // The rules that choose for the model say so, once a reply for each thing they chose.
    private HashSet<string>? _steered;

    private void Steered(string what)
    {
        if ((_steered ??= new HashSet<string>(StringComparer.Ordinal)).Add(what))
        {
            Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {what}");
        }
    }

    /// <summary>
    /// The announced-call rule. A reply with tools on offer whose text, outside thinking, ends with
    /// a colon ("Now let me build the project:") has said that something follows; ending the turn
    /// there leaves the harness a promise and no call, and a small model then goes on to claim the
    /// build succeeded. So there, when the model gives opening a call at least
    /// <see cref="MentionFloor"/>, the call opens (whitespace may come first); when it does not,
    /// nothing is forced. Returns the grammar for this step, or null when the rule does not act.
    /// </summary>
    private ITokenConstraint? AnnouncedCall()
    {
        if (!(_g.Settings.Flag("announce_rule") ?? AnnounceRuleEnabled) || _toolGrammar is null || _g.Calls!.AtStartOnly || _json is not null || (_p.Thinking && !_thinkClosed))
        {
            return null;
        }
        string text = (_p.Prefill ?? "") + _stableText;
        int close = text.LastIndexOf("</think>", StringComparison.Ordinal);
        string visible = (close >= 0 ? text[(close + "</think>".Length)..] : text).TrimEnd();
        // A colon in prose announces; in a code block it is code ("def f():", "case 1:"). After the
        // colon: whitespace, then perhaps the call's opening already begun (a tokenizer without a
        // "<tool_call>" token writes it a piece at a time), which the rule sees through to the end.
        if (Amql.Inference.NGram.NGramPrior.InFencedCode(visible))
        {
            return null;
        }
        int colon = visible.LastIndexOf(':');
        if (colon < 0)
        {
            return null;
        }
        string after = visible[(colon + 1)..];
        string begun = after.TrimStart(' ', '\n', '\r', '\t');
        if (begun.Length >= CallOpen.Length || !CallOpen.StartsWith(begun, StringComparison.Ordinal))
        {
            return null;
        }
        var way = new OpensCall(CallOpen[begun.Length..], begun.Length == 0);
        if (begun.Length > 0)
        {
            return way;   // the opening is under way: finish it
        }
        // Only an announced action of the reply's own ("let me build it:", "I'll run the tests:")
        // promises a call. "Here's what was done:" promises the list that follows, and forcing a
        // call there sends the agent round again; the reply may only not end on it.
        if (!TextGenerator.AnnouncesAction(visible[..colon]))
        {
            return NotTheEnd.Instance;
        }
        var row = Row();
        float max = float.NegativeInfinity;
        foreach (float v in row)
        {
            max = Math.Max(max, v);
        }
        double sum = 0, on = 0;
        for (int id = 0; id < row.Length; id++)
        {
            double e = Math.Exp(row[id] - max);
            sum += e;
            if (e > 1e-12 && !_g.StopTokenIds.Contains(id) && _g.ReplyPiece(id, row.Length) is { Length: > 0 } t && way.Accepts(t) && t.Trim().Length > 0)
            {
                on += e;
            }
        }
        if (Environment.GetEnvironmentVariable("AMQL_DEBUG_RULES") is "1")
        {
            Console.Error.WriteLine($"announce rule: '{visible[^Math.Min(30, visible.Length)..]}' p(call) = {on / sum:G3}");
        }
        if (on / sum < TextGenerator.AnnounceFloor)
        {
            return null;
        }
        Steered("announce rule: the reply said it would act; opening a call");
        return way;
    }

    /// <summary>Anything but a call's markup, whole or written a piece at a time (a reply that must
    /// answer from what it has would otherwise write the call out as text).</summary>
    private sealed class NoCallOpen(CallSyntax calls, string tail) : ITokenConstraint
    {
        public static NoCallOpen After(CallSyntax calls, string text) => new(calls, text.Length > Longest ? text[^Longest..] : text);

        private const int Longest = 40;   // longer than any markup

        public bool Accepts(string t)
        {
            string s = tail + t;
            return !calls.Markup.Any(m => s.IndexOf(m, StringComparison.Ordinal) is var i && i >= 0 && i + m.Length > tail.Length);
        }

        public void Advance(string text)
        {
        }

        public bool CanEnd => true;
    }

    /// <summary>Anything but the end of the reply.</summary>
    private sealed class NotTheEnd : ITokenConstraint
    {
        public static readonly NotTheEnd Instance = new();

        public bool Accepts(string t) => true;

        public void Advance(string text)
        {
        }

        public bool CanEnd => false;
    }

    /// <summary>The rest of the way to a call's opening (whitespace first, if the opening has not
    /// begun); never the end of the reply.</summary>
    private sealed class OpensCall(string remaining, bool spaceFirst) : ITokenConstraint
    {
        public bool Accepts(string t)
        {
            string rest = spaceFirst ? t.TrimStart(' ', '\n', '\r', '\t') : t;
            return rest.Length == 0 ? spaceFirst
                : remaining.StartsWith(rest, StringComparison.Ordinal) || rest.StartsWith(remaining, StringComparison.Ordinal);
        }

        public void Advance(string text)
        {
        }

        public bool CanEnd => false;
    }

    /// <summary>The reply opens a call when its text, outside thinking, reaches a call's opening:
    /// from there to its close it is held to the tools. What the same token says after
    /// the opening goes to the call; if that already breaks it, the call is left unheld.</summary>
    private void WatchForCall(string piece)
    {
        if (_g.Calls!.AtStartOnly && _openMatch == 0 && _said)
        {
            return;
        }
        for (int i = 0; i < piece.Length; i++)
        {
            char c = piece[i];
            _said |= !char.IsWhiteSpace(c);
            _openMatch = c == CallOpen[_openMatch] ? _openMatch + 1 : c == CallOpen[0] ? 1 : 0;
            if (_openMatch < CallOpen.Length)
            {
                continue;
            }
            _openMatch = 0;
            var call = _g.Calls!.Constraint(_toolGrammar!);
            string rest = piece[(i + 1)..];
            if (rest.Length == 0 || call.Accepts(rest))
            {
                if (rest.Length > 0)
                {
                    call.Advance(rest);
                }
                _call = call.Done ? null : call;
                if (_call is not null && _p.Copy is not null)
                {
                    _scan = new CallValueScanner();
                    _scan.Feed(rest);
                }
            }
            return;
        }
    }

    /// <summary>
    /// The next token under a grammar (structured output, or a tool call): the request's
    /// own sampling over just the tokens the grammar allows. The 256 likeliest tokens are
    /// checked first, the whole vocabulary only when none of them fits; a stop token is
    /// valid where the grammar may end.
    /// </summary>
    private int Constrained(ITokenConstraint grammar)
    {
        var row = Row();
        int n = row.Length;
        _masked ??= new float[n];
        Array.Fill(_masked, float.NegativeInfinity);
        Func<string, bool>? onPath = grammar is ICallConstraint call ? MentionedPath(call) : null;
        // A call's marks are its text; in JSON they would be no one's.
        // A reply that may not end yet may still end its message to open a call, where the name comes
        // first: that token's text is empty, and without this Kaja-Ink wrote "OK" in its place and the
        // call never came.
        bool Valid(int id) => id == _g.CloseBeforeCall && grammar is NotTheEnd ||
            (_g.StopTokenIds.Contains(id)
                ? grammar.CanEnd && onPath is null
                : (grammar is JsonConstraint ? _g.TokenText(id, n) : _g.ReplyPiece(id, n)) is { Length: > 0 } t && grammar.Accepts(t) && (onPath is null || onPath(t)));

        bool any = false;
        foreach (int id in TopIndices(row, 256))
        {
            if (Valid(id))
            {
                _masked[id] = row[id];
                any = true;
            }
        }
        if (!any)
        {
            for (int id = 0; id < n; id++)
            {
                if (!float.IsNegativeInfinity(row[id]) && Valid(id))
                {
                    _masked[id] = row[id];
                    any = true;
                }
            }
        }
        if (!any && _contrastNow)
        {
            // The contrast left no token the grammar allows plausible: this one is the model's own.
            _contrastNow = _blendedNow = false;
            ContrastFallbacks++;
            return Constrained(grammar);
        }
        if (!any)
        {
            throw new InvalidOperationException("no token continues what the grammar allows");
        }
        return Sampler.Sample(_masked, _config, _rng);
    }

    /// <summary>The smallest share of the model's probability that the tokens towards a mentioned
    /// parameter must have for the rule to act: it follows the model, never overrides it outright.</summary>
    private const double MentionFloor = 1e-4;

    /// <summary>
    /// The mentioned-parameter rule. A small model plans in words ("I'll set overwrite to true")
    /// and then writes the call by habit: the required parameters in schema order, then
    /// &lt;/function&gt;, at 0.99+ even when the tool's last error said "Pass overwrite: true".
    /// So where the call can open a parameter, an optional parameter not given yet whose name
    /// the reply's own thinking or the newest user or tool message mentions (as a whole word) is
    /// opened next, provided the model gives the way there at least <see cref="MentionFloor"/>.
    /// Its value is the model's own, under the grammar. Returns a filter for the tokens on that
    /// way, or null when the rule does not act here.
    /// </summary>
    private Func<string, bool>? MentionedPath(ICallConstraint call)
    {
        if (!(_g.Settings.Flag("mention_rule") ?? TextGenerator.MentionRuleEnabled))
        {
            return null;
        }
        if (MentionedToolPath(call) is { } toTool)
        {
            return toTool;
        }
        string context = (_p.Recent ?? "") + "\n" + Reasoning();
        foreach (string name in call.OptionalLeft())
        {
            string word = Regex.Escape(name);
            // A tool result names many fields ("handle": "bg-95c9") and warns about some ("'handle'
            // means poll or stop"); only one that tells the call what to pass counts.
            bool mentioned = Regex.IsMatch(context, $@"(?<![\w-]){word}(?![\w-])") ||
                (_p.RecentResults is { } results && TextGenerator.SuggestsParameter(results, name));
            if (call.PathTo(name) is not { } path || !mentioned)
            {
                continue;
            }
            // Whitespace may come first; then the text must stay on the way to "<parameter=NAME>".
            bool OnPath(string t)
            {
                string rest = t.TrimStart(' ', '\n', '\r', '\t');
                return rest.Length == 0 || path.StartsWith(rest, StringComparison.Ordinal) || rest.StartsWith(path, StringComparison.Ordinal);
            }
            var row = Row();
            float max = float.NegativeInfinity;
            foreach (float v in row)
            {
                max = Math.Max(max, v);
            }
            double sum = 0, on = 0;
            for (int id = 0; id < row.Length; id++)
            {
                double e = Math.Exp(row[id] - max);
                sum += e;
                if (e > 1e-12 && !_g.StopTokenIds.Contains(id) && _g.ReplyPiece(id, row.Length) is { Length: > 0 } t && OnPath(t) && t.Trim().Length > 0)
                {
                    on += e;
                }
            }
            if (on / sum >= MentionFloor)
            {
                Steered($"mention rule: opening the parameter '{name}', which the conversation names");
                return OnPath;
            }
        }
        return null;
    }

    /// <summary>
    /// The mentioned-tool rule, the same idea for the tool a call names. Told "write a new version
    /// with create_file, no need to read the old one", Qwen 3.5 0.8B read the file and patched it with
    /// edit_file, whose anchors it cannot write. So where the first call after the user's newest
    /// message names its tool and the message names some of the tools (not in a clause saying not
    /// to), the call names the first of them, provided the model gives it at least
    /// <see cref="MentionFloor"/>. A request whose message names no tool is untouched.
    /// </summary>
    private Func<string, bool>? MentionedToolPath(ICallConstraint call)
    {
        // Only the first call after the message: later, the model is working from results, and a
        // redirect there turned a reply that meant to read the file it had to fix into a third build.
        if (_p.Task is not { Length: > 0 } recent || _p.CalledSince is { Count: > 0 })
        {
            return null;
        }
        var paths = TextGenerator.ToolsDue(recent, call.ToolNames, _p.CalledSince)
            .Select(call.PathToTool).OfType<string>().ToList();
        if (paths.Count == 0)
        {
            return null;
        }
        bool OnPath(string t)
        {
            string rest = t.TrimStart(' ', '\n', '\r', '\t');
            return rest.Length == 0 || paths.Any(p => p.StartsWith(rest, StringComparison.Ordinal) || rest.StartsWith(p, StringComparison.Ordinal));
        }
        if (Share(OnPath) < MentionFloor)
        {
            return null;
        }
        Steered("mention rule: calling a tool the message names");
        return OnPath;
    }

    /// <summary>The share of the model's probability on the tokens (other than stops and
    /// whitespace) whose text passes <paramref name="on"/>.</summary>
    private double Share(Func<string, bool> on)
    {
        var row = Row();
        float max = float.NegativeInfinity;
        foreach (float v in row)
        {
            max = Math.Max(max, v);
        }
        double sum = 0, share = 0;
        for (int id = 0; id < row.Length; id++)
        {
            double e = Math.Exp(row[id] - max);
            sum += e;
            if (e > 1e-12 && !_g.StopTokenIds.Contains(id) && _g.ReplyPiece(id, row.Length) is { Length: > 0 } t && t.Trim().Length > 0 && on(t))
            {
                share += e;
            }
        }
        return share / sum;
    }

    /// <summary>The logits this step chooses from: the model's, or with the packs blended in.</summary>
    private ReadOnlySpan<float> Row() => _blendedNow ? _blended : Base();

    private readonly List<int> _context = new();

    /// <summary>The last tokens of prompt and reply together, as the n-gram packs read them.</summary>
    private IReadOnlyList<int> Context(Amql.Inference.NGram.NGramPrior prior)
    {
        int need = prior.Packs.Max(p => p.Order) - 1;
        _context.Clear();
        int fromPrompt = Math.Max(0, need - _generated.Count);
        for (int i = Math.Max(0, Prompt.Length - fromPrompt); i < Prompt.Length; i++)
        {
            _context.Add(Prompt[i]);
        }
        for (int i = Math.Max(0, _generated.Count - need); i < _generated.Count; i++)
        {
            _context.Add(_generated[i]);
        }
        return _context;
    }

    /// <summary>The reply's thinking so far (all of it, when the prompt opened a think block).</summary>
    private string Reasoning()
    {
        if (!_p.Thinking)
        {
            return "";
        }
        string text = _stableText;
        int close = text.IndexOf("</think>", StringComparison.Ordinal);
        return close >= 0 ? text[..close] : text;
    }

    private static int[] TopIndices(ReadOnlySpan<float> row, int k)
    {
        var heap = new PriorityQueue<int, float>(k + 1);
        for (int i = 0; i < row.Length; i++)
        {
            if (heap.Count < k)
            {
                heap.Enqueue(i, row[i]);
            }
            else if (row[i] > row[heap.Peek()])
            {
                heap.EnqueueDequeue(i, row[i]);
            }
        }
        var top = new int[heap.Count];
        for (int i = top.Length - 1; i >= 0; i--)
        {
            top[i] = heap.Dequeue();
        }
        return top;
    }

    /// <summary>Ends the reply now, for a failure in the model under it.</summary>
    public void Abort(string reason) => Result ??= Build(Text(), reason);

    // AMQL_SERVER_RAW=1: every reply's tokens as the model wrote them, special tokens included, on stderr.
    private static readonly bool Raw = Environment.GetEnvironmentVariable("AMQL_SERVER_RAW") is "1";

    private int? Finish(string finish)
    {
        if (Raw)
        {
            Console.Error.WriteLine($"raw reply ({finish}): {_g.Tokenizer.DecodeText(_generated, skipSpecialTokens: false)}");
        }
        MemoryFinished();
        string final = Text();
        Emit(final);
        Result = Build(final, _cancel.IsCancellationRequested && finish != "stop" ? "cancelled" : finish);
        return null;
    }

    private void Emit(string upTo)
    {
        if (_muted)
        {
            return;   // an answer that waits for the vote
        }
        if (upTo.Length > _emitted.Length && upTo.StartsWith(_emitted, StringComparison.Ordinal))
        {
            _onDelta?.Invoke(upTo[_emitted.Length..]);
            _emitted = upTo;
        }
    }

    private void Enqueue(string text)
    {
        _forcePending = false;
        foreach (int id in _g.Tokenizer.EncodeToIds(text))
        {
            _forced.Enqueue(id);
        }
    }

    private static int FirstStop(string text, IReadOnlyList<string> stops)
    {
        int best = -1;
        foreach (var s in stops)
        {
            int at = text.IndexOf(s, StringComparison.Ordinal);
            if (at >= 0 && (best < 0 || at < best))
            {
                best = at;
            }
        }
        return best;
    }

    private GenerationResult Build(string text, string finish)
    {
        float? perplexity = null;
        float? meanEntropy = null;
        if (_logprobs is { Count: > 0 })
        {
            double nllSum = _logprobs.Sum(lp => -(double)lp.TokenLogprob);
            perplexity = (float)Math.Exp(nllSum / _logprobs.Count);
            meanEntropy = _logprobs.Average(lp => lp.Entropy);
        }
        // A virtual-token adapter's positions are not the client's prompt (GenerationRun.Virtual.cs).
        return new GenerationResult(text, finish, Prompt.Length - VirtualCount, _generated.Count)
        {
            CachedTokens = Math.Max(0, CachedTokens - VirtualCount),
            Tokens = _generated.ToList(),
            StopToken = _stopToken,
            Logprobs = _logprobs,
            Perplexity = perplexity,
            MeanEntropy = meanEntropy,
            Vote = VoteNotRun(),
        };
    }
}

/// <summary>Where the batch scheduler saves a prompt's state for the next request.</summary>
public static class PromptMark
{
    /// <summary>Where a prompt's state is saved: at its second-last turn marker.
    /// The last opens the reply's own turn, and the message before it is the
    /// newest, which an agent may not keep in the next call's history (Hydra
    /// sends its notes as a user message after the newest one, and moves it on
    /// every call). Everything before stays the same from one call to the next. Where a call's
    /// results stay in the reply's own turn (<paramref name="resultStart"/>), a prompt
    /// that ends on one is saved before it. <paramref name="replyStart"/> opens the reply's turn where
    /// that is another token.</summary>
    public static int At(int[] prompt, int? turnStart, int? resultStart = null, int? replyStart = null)
    {
        if (resultStart is { } result && Array.LastIndexOf(prompt, result) is var at and > 0 &&
            (turnStart is not { } t || at > Array.LastIndexOf(prompt, t)))
        {
            return at;
        }
        if (turnStart is { } start)
        {
            int last = Math.Max(Array.LastIndexOf(prompt, start), replyStart is { } reply ? Array.LastIndexOf(prompt, reply) : -1);
            int before = last > 0 ? Array.LastIndexOf(prompt, start, last - 1) : -1;
            if (before > 0)
            {
                return before;
            }
            if (last > 0)
            {
                return last;
            }
        }
        return prompt.Length - 1;
    }

    /// <summary>Where the state after the newest message is saved too: before the reply's own turn, or before the
    /// last token of a prompt that ends in a call's result there. The next call of a conversation that keeps its
    /// newest message reads on from here, where <see cref="At"/> would have it read that message again; one that
    /// moves it goes back to <see cref="At"/>. 0 when there is no such place past <see cref="At"/>.</summary>
    public static int Late(int[] prompt, int? turnStart, int? resultStart = null, int? replyStart = null)
    {
        int at = At(prompt, turnStart, resultStart, replyStart);
        if (turnStart is not { } start)
        {
            return 0;
        }
        int last = Math.Max(Array.LastIndexOf(prompt, start), replyStart is { } reply ? Array.LastIndexOf(prompt, reply) : -1);
        int late = at > last ? prompt.Length - 1 : last;
        return late > at ? late : 0;
    }

    /// <summary>Tokens left off the end of a message that is still being written: its last word may be read as other tokens
    /// once more of it is there.</summary>
    private const int Unsettled = 4;

    /// <summary>For a prompt read ahead: where its newest messages begin (after the last finished reply, or the system block
    /// of a new conversation; 0: not known), and how much of it to read. That is up to the reply's own turn, or with
    /// <paramref name="open"/> to a little before the end of the newest message, which is still being written.</summary>
    public static (int Boundary, int End) Ahead(int[] prompt, int? turnStart, int? userRole, int? replyStart, bool open)
    {
        if (turnStart is not { } start)
        {
            return (0, open ? 0 : prompt.Length - 1);
        }
        int last = Math.Max(Array.LastIndexOf(prompt, start), replyStart is { } reply ? Array.LastIndexOf(prompt, reply) : -1);
        if (last <= 0)
        {
            return (0, open ? 0 : prompt.Length - 1);
        }
        int boundary = 0;
        if (last + 1 < prompt.Length)
        {
            int role = prompt[last + 1], next = last;
            for (int i = last - 1; i > 0; i--)
            {
                if (prompt[i] != start && prompt[i] != prompt[last])
                {
                    continue;
                }
                if (prompt[i] == prompt[last] && prompt[i + 1] == role)
                {
                    boundary = next < last ? next : 0;
                    break;
                }
                next = i;
            }
        }
        if (boundary == 0)
        {
            boundary = PrefixBoundary.At(prompt, turnStart, userRole);
        }
        // The message's closing tokens and the line after them come off too.
        int end = open ? Math.Max(boundary, last - 2 - Unsettled) : last;
        return (boundary < end ? boundary : 0, end);
    }

    /// <summary>The most first positions auto keeps exact.</summary>
    public const int AutoExactMost = 16384;

    /// <summary>How many first positions to keep exact: <paramref name="mode"/>
    /// tokens when positive, none at 0, and at -1 (auto) everything through the
    /// first user message, up to the turn after it: the system prompt, the tools
    /// and the first instruction, up to <see cref="AutoExactMost"/> tokens (a first
    /// message that is a whole document is not all instruction, and at FP16 a
    /// million tokens of it would not fit a GPU). None when the prompt has no
    /// user turn.</summary>
    public static int Exact(int[] prompt, int mode, int? turnStart, int? userRole)
    {
        if (mode >= 0)
        {
            return Math.Min(mode, prompt.Length);
        }
        if (turnStart is not { } start || userRole is not { } user)
        {
            return 0;
        }
        for (int i = 0; i + 1 < prompt.Length; i++)
        {
            if (prompt[i] == start && prompt[i + 1] == user)
            {
                int next = Array.IndexOf(prompt, start, i + 2);
                return Math.Min(next < 0 ? prompt.Length : next, AutoExactMost);
            }
        }
        return 0;
    }
}

/// <summary>
/// Continuous batching on the GPU engine. One thread owns the engine: it admits
/// waiting requests (each gets a sequence of its own and is prefilled), then
/// steps every running request together, one token each, and repeats; a request
/// leaves the batch the moment it finishes, and the next waiting one takes its
/// place. Each request has its own copy of the adapters. Every call into the
/// device holds <see cref="ModelHost.DeviceGate"/>, so other models on the GPU
/// interleave with this one a step at a time.
/// </summary>
internal sealed partial class BatchScheduler : IDisposable
{
    private sealed partial class Job(GenerationRun run)
    {
        public VoteGroup? Group;   // the vote it is an answer of (see BatchScheduler.Vote.cs)
        public double[]? Prior;    // the blank prompt's distribution, for adapters that need it
        public readonly GenerationRun Run = run;
        public readonly TaskCompletionSource<GenerationResult> Done = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public GpuSequence? Seq;
        public IEntailAdapter[] Adapters = Array.Empty<IEntailAdapter>();
        /// <summary>The adapters' readers as they were at the mark of the kept sequence this reply took, if it took one.</summary>
        public KeptReaders[]? Readers;
        public SharedAdapter[] Held = Array.Empty<SharedAdapter>();   // the live adapters its own copies read through
        public int Token;
        public int Row;     // its row in the last step
        public DraftPace? Pace;   // how many drafts its next step asks for
        public int? Pending;   // a token already chosen (a verify's first miss), run next
        public CopyDraftIndex? Context;   // the prompt and every token run since, for copy drafts
        public (int Mark, ChunkedBuffer State)? Paged;   // a state taken from disk for its prompt
    }

    private readonly GpuEngine _engine;
    private readonly TextGenerator _g;
    private readonly LiveAdapters _adapters;
    private readonly Func<int[], int[]?>? _priorPrompt;
    private readonly System.Collections.Concurrent.BlockingCollection<Job> _waiting = new();
    // Finished sequences kept for the next requests, least recently used first,
    // each with the prompt it last ran and when: one whose prompt the next
    // shares up to its mark is rewound there rather than prefilled again (an
    // agent's calls share all but their last few hundred tokens). They leave
    // GPU memory when unused for the idle time or past the GPU budget, oldest
    // first, paged to disk when the model has a disk tier. Only the batch
    // thread touches these (and Dispose, once it has stopped).
    private readonly List<GpuSequence> _free = new();
    private readonly Dictionary<GpuSequence, int[]> _held = new();
    private readonly Dictionary<GpuSequence, DateTime> _usedAt = new();

    /// <summary>Each adapter's reader as it was after the first <paramref name="At"/> tokens of
    /// <paramref name="Prompt"/>: where the sequence's own state is saved. An adapter reads every token of a
    /// conversation, on the processor, while the running replies wait; with its reader kept beside the
    /// sequence, a turn that finds the sequence reads only what is new, as the model does. A reader is null for
    /// an adapter that cannot be copied or that reads only as far back as its reach.</summary>
    private sealed record KeptReaders(int At, int[] Prompt, IEntailAdapter[] Roots, IEntailAdapter?[] States);

    // Beside the sequence for as long as the sequence lives, wherever it is released.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<GpuSequence, KeptReaders[]> _readers = new();   // one for each mark
    private readonly int? _turnStart, _userRole, _resultStart, _replyStart;
    private GpuSequence? _priorSeq;
    private KvPaging _paging = KvPaging.Defaults;
    private readonly long _freeAfterLoad;   // device memory free once the model was on it (auto reserve)
    private readonly long _memoryTotal;
    private readonly bool _unifiedMemory;
    // Replies holding a sequence, over every model of the process: the active work the reserve is kept for.
    private static int s_working;
    private KvPageStore? _store;
    private Action<string>? _log;
    private long _lastHousekeep;

    /// <summary>Set false (<c>--no-prefix-reuse</c>) to prefill every prompt whole.</summary>
    internal static bool PrefixReuse = true;

    public long ReusedTokens, PrefilledTokens, RestoredTokens, Released;

    /// <summary>The disk tier, when the model has one.</summary>
    public KvPageStore? Store => _store;

    /// <summary>The engine's geometry for a saved state (see <see cref="GpuEngine.MarkGeometry"/>).</summary>
    public string MarkGeometry => _engine.MarkGeometry;

    /// <summary>The KV cache's format, and why NVFP4 was refused when asked for.</summary>
    public (string Format, string? Refusal) KvFormat => (_engine.KvFormat, _engine.KvFormatRefusal);

    /// <summary>How long kept state stays, how much GPU memory it may hold,
    /// and the disk tier. Set before the first request.</summary>
    public void Configure(KvPaging paging, KvPageStore? store, Action<string>? log)
    {
        _paging = paging;
        _store = store = _engine.SavesMarks ? store : null;   // a plan run by visits keeps its marks on the device
        _log = log;
        if (store is not null && _engine.IsDistributed)
        {
            // A record the store lets go of names pages on the nodes: dropped there by the batch thread.
            store.Dropped = record =>
            {
                var copy = new ChunkedBuffer();
                record.CopyTo(copy);
                copy.Position = 0;
                _dropped.Enqueue(copy);
            };
        }
    }

    // Records of a distributed model's saved marks the store let go of, whose pages the batch thread drops.
    private readonly System.Collections.Concurrent.ConcurrentQueue<ChunkedBuffer> _dropped = new();

    /// <summary>Drops the pages of a saved mark that is no longer kept (nothing on a single engine).</summary>
    private void DropPages(ChunkedBuffer record)
    {
        try
        {
            Device(() =>
            {
                _engine.DropSavedMark(record.View());
                return 0;
            });
        }
        catch (Exception e)
        {
            _log?.Invoke($"kv: a saved state's pages could not be dropped on the nodes: {e.Message}");
        }
    }
    private readonly Thread _thread;

    // AMQL_SERVER_TIMING=1: where a batch step's time goes, printed every 500 steps.
    private static readonly bool Timing = Environment.GetEnvironmentVariable("AMQL_SERVER_TIMING") is "1";
    private long _tChoose, _tDevice, _tFeed, _steps, _rows;

    /// <summary>Drafts per step when one reply runs alone on a model with an
    /// MTP drafter (<c>AMQL_MTP_DRAFTS</c>, default 3; 0 turns speculation off).</summary>
    internal static int? DraftsSet =
        int.TryParse(Environment.GetEnvironmentVariable("AMQL_MTP_DRAFTS"), out int d) ? Math.Clamp(d, 0, GpuEngine.MaxDrafts) : null;

    /// <summary>Whether replies running together speculate as one batched verify
    /// (<c>AMQL_BATCH_SPEC=0</c> turns it off, leaving plain batched steps).</summary>
    internal static bool BatchSpeculation = Environment.GetEnvironmentVariable("AMQL_BATCH_SPEC") != "0";

    private int Drafts => _g.Settings.Whole("max_drafts") ?? DraftsSet ?? _engine.DraftsThatPay;

    /// <summary>What may draft for a reply running alone, or for replies running together, as the model's settings say
    /// (<c>draft_alone</c>, <c>draft_together</c>): the engine's drafter, and copies from the conversation.
    /// BatchPace decides which concurrent replies are worth block drafting.</summary>
    private (bool Drafter, bool Copies) MayDraft(bool together)
    {
        string mode = _g.Settings.Choice(together ? "draft_together" : "draft_alone") ?? "auto";
        if (together && !BatchSpeculation && mode == "auto")
        {
            return (false, false);
        }
        bool drafter = mode is "all" or "drafter" or "auto";
        return (drafter && Drafts > 0 && _engine.HasDrafter, mode is not ("drafter" or "off") && CopyKey > 0 && _engine.CanVerify && !_engine.IsDistributed);
    }

    /// <summary>Tokens that must match before the text after them is copied.</summary>
    private int CopyKey => _g.Settings.Whole("copy_match") ?? CopyDraftKey;

    /// <summary>Whether a reply running alone speculates: the engine has a drafter (on a distributed
    /// model, run by its coordinator) and drafting is not turned off.</summary>
    internal bool Speculates => MayDraft(together: false).Drafter;

    /// <summary>Speculative steps run and the drafts they kept, since the start (for tests and status).</summary>
    internal (long Steps, long Drafted, long Kept) SpeculationCounts => (Interlocked.Read(ref _specStepsTotal), Interlocked.Read(ref _specDraftedTotal), Interlocked.Read(ref _specKeptTotal));

    private long _specStepsTotal, _specDraftedTotal, _specKeptTotal;
    // Copy drafts (CopyDraftKey) and draft branches: BatchScheduler.Drafts.cs.
    private long _specCycles, _specDrafted, _specKept, _specTokens, _suffixCycles, _suffixDrafted, _suffixKept;
    private long _tDraft, _tVerify, _tSpecFeed;

    public BatchScheduler(GpuEngine engine, TextGenerator g, LiveAdapters adapters, Func<int[], int[]?>? priorPrompt)
    {
        _engine = engine;
        _freeAfterLoad = CudaShim.Enabled ? GpuEngine.DeviceMemoryAvailable() : long.MaxValue;
        _memoryTotal = CudaShim.Enabled ? GpuEngine.DeviceMemoryTotal() : 0;
        _unifiedMemory = CudaShim.Enabled && GpuEngine.DeviceMemoryIsHost;
        _g = g;
        _adapters = adapters;
        _priorPrompt = priorPrompt;
        // The tokens turns open with, as the template writes them.
        (_turnStart, _userRole, _replyStart, _resultStart) = TurnMarks.Openers(g.Tokenizer, g.Dialect);
        s_live[this] = 0;
        _thread = new Thread(Loop) { IsBackground = true, Name = "amql batch" };
        _thread.Start();
    }

    private VisionPlan? _visionPlan;

    // Set (in the device turn) when the weights were replaced: the batch thread then drops what it kept.
    private volatile bool _weightsChanged;
    private long _notKeptAfterSwap;

    /// <summary>Replies that were under way at a weight swap, whose sequences were therefore not kept (for tests and status).</summary>
    internal long NotKeptAfterSwap => Interlocked.Read(ref _notKeptAfterSwap);
    private readonly List<IDisposable> _retired = new();

    /// <summary>Why the engine's weights cannot be swapped in place, or null.</summary>
    public string? WeightSwapRefusal => _engine.WeightRefreshRefusal;

    /// <summary>The device engine the scheduler runs (for LoRAs loaded beside its weights, in a device turn).</summary>
    internal GpuEngine Engine => _engine;
    internal volatile bool FrozenBorrowed;

    /// <summary>Why a LoRA cannot be put into or taken out of the weights in place, or null: a local engine's as
    /// <see cref="WeightSwapRefusal"/>; a distributed one's patch changes on every node (GpuEngine.ShardPatch.cs).</summary>
    public string? LoraSwapRefusal => _engine.IsDistributed ? _engine.ClusterPatchRefusal : _engine.WeightRefreshRefusal;

    /// <summary>Puts <paramref name="weights"/> in place of the engine's (see <see cref="ModelHost.SwapWeights"/>).
    /// <paramref name="applied"/> runs inside the device turn at the instant the weights apply (the batch thread
    /// cannot step during it), so a caller can publish the new state fingerprint atomically with the weights.</summary>
    /// <para>With <paramref name="overwrite"/> false the weights are never built over the old ones: where they cannot
    /// be built beside them first (no room), <see cref="WeightLayoutException"/> says so and the old weights serve
    /// on. For weights that may not fit the engine's buffers: building over the old ones finds that out part-way
    /// (<see cref="WeightsMixedException"/>).</para>
    public WeightSwap SwapWeights(WeightLoader weights, OperandStore store, Action? applied = null, bool overwrite = true)
    {
        if (_engine.SharesLiveWeights)
            throw new ApiException(409, "The previous generation still has readers.", code: "generation_busy");
        if (FrozenBorrowed)
            throw new ApiException(409, "Training is using frozen weights. Retry after the run pauses or finishes.", code: "training_busy");
        using var publishing = Governor.Hold(GpuHold.Publication, 0);   // batch work waits until the weights are in place
        if (_engine.IsDistributed)
        {
            return SwapAcrossNodes(weights, applied);
        }
        // Over the same store (a LoRA change): only the buffers holding a tensor whose patch changes, rebuilt beside the
        // serving weights and copied over in one short device turn (GpuEngine.Patch.cs). Anything it cannot place with
        // certainty, and every container update, takes the full path below.
        GpuEngine.PreparedPatch? prepared = null;
        string? notPatched;
        try
        {
            prepared = _engine.PreparePatch(weights, out notPatched);
        }
        catch (Exception e) when (e is CudaException or GpuMemoryCapException)
        {
            // No room for the changed buffers beside the old ones: on the device, or under --gpu-memory.
            notPatched = $"rebuilding the changed buffers beside the old weights failed ({e.Message})";
        }
        if (prepared is not null)
        {
            using (prepared)
            {
                var held = WeightTurn(() =>
                {
                    var took = _engine.ApplyPatch(prepared);
                    _engine.RefreshVision(store);
                    _weightsChanged = true;
                    applied?.Invoke();   // as below: the fingerprint changes with the weights
                    return took;
                });
                return new WeightSwap("patched", prepared.Built, held, null, prepared.Buffers, prepared.Bytes, prepared.Tensors);
            }
        }
        GpuEngine.StagedWeights? staged = null;
        string? why = null;
        long need = _engine.WeightBytes;
        using var aside = SetAside(need);
        long free = GpuEngine.DeviceMemory().Free;
        // Room for a second copy beside what active work needs: built beside, put in place in one short turn.
        if (!StageBeside)
        {
            why = "staging beside the old weights is off";
        }
        else if (free - need > Math.Max(512L << 20, OwnBounds.Floor))
        {
            try
            {
                staged = _engine.StageWeights(weights);
            }
            catch (WeightLayoutException)
            {
                throw;
            }
            catch (Exception e) when (e is CudaException or GpuMemoryCapException)
            {
                // The device could not hold a second copy (no room, or not under the server's --gpu-memory limit, which
                // counts the second copy as weights): fall back to building in place. Only a device
                // failure falls back — a failure to BUILD the new weights (a ContainerException from the expert
                // stack, etc.) propagates below, leaving the old weights serving, never starting an overwrite that
                // would throw part-way through and leave the engine mixed.
                why = $"staging beside the old weights failed ({e.Message})";
            }
        }
        else
        {
            why = $"the device has {free >> 20} MiB free and a second copy needs {need >> 20} MiB";
        }
        if (staged is null && !overwrite)
        {
            throw new WeightLayoutException($"whether they fit the engine's buffers can only be told by building them beside the old weights, and {why}");
        }
        try
        {
            var held = WeightTurn(() =>
            {
                var took = staged is not null ? _engine.ApplyWeights(staged) : Overwrite(weights);
                _engine.RefreshVision(store);
                _weightsChanged = true;
                applied?.Invoke();   // the new fingerprint, published before the batch thread can step with the new weights
                return took;
            });
            return new WeightSwap(staged is not null ? "staged" : "overwritten", staged?.Built ?? held, held, why, NotPatched: notPatched);
        }
        finally
        {
            staged?.Dispose();
        }
    }

    // Built over the old weights: a buffer of another size is found only when the build reaches it, with those before
    // it already written, so that failure is not WeightLayoutException's "the old weights still serve".
    private TimeSpan Overwrite(WeightLoader weights)
    {
        try
        {
            return _engine.OverwriteWeights(weights);
        }
        catch (WeightLayoutException e)
        {
            throw new WeightsMixedException($"the new weights did not fit the engine's buffers and were being built over the old ones ({e.Message}): " +
                                            "the engine holds a mix of both until the model is loaded again", e);
        }
    }

    /// <summary>False: weights are never staged beside the old ones, as on a device with no room for a second copy
    /// (for tests of that path).</summary>
    internal bool StageBeside { get; set; } = true;

    /// <summary>Why the device has no room for <paramref name="extra"/> more bytes of this model's weights, or null
    /// when it has: free memory less the reserve active work keeps, and the server's limit on device memory.</summary>
    internal string? NoRoomFor(long extra)
    {
        if (extra <= 0)
        {
            return null;
        }
        // The limit first: under --gpu-memory the free memory below is what the limit leaves (DeviceBudget.cs), so
        // when the weights alone pass the limit, the limit is the reason to name.
        if (ComputeBudget.GpuMemoryBytes is { } cap && _engine.WeightBytes + extra > cap)
        {
            return $"they need about {extra >> 20} MiB more device memory than it holds now ({_engine.WeightBytes >> 20} MiB), past the server's limit of {cap >> 20} MiB";
        }
        long free = GpuEngine.DeviceMemoryAvailable(), reserve = Math.Max(512L << 20, OwnBounds.Floor);
        if (extra > free - reserve)
        {
            return $"they need about {extra >> 20} MiB more device memory than it holds now, and {Math.Max(0, free - reserve) >> 20} MiB is free beside the {reserve >> 20} MiB kept for requests";
        }
        return null;
    }

    // A distributed model's LoRA change (only its patch changes; a container update is refused before here): every node
    // builds its changed buffers beside its serving weights, then in one device turn, between passes, every node puts
    // them in place before the next pass (GpuEngine.ShardPatch.cs). A node that cannot take it leaves every node's
    // weights as they were.
    private WeightSwap SwapAcrossNodes(WeightLoader weights, Action? applied)
    {
        using var prepared = _engine.PrepareClusterPatch(weights);
        var held = WeightTurn(() =>
        {
            var took = _engine.ApplyClusterPatch(prepared);
            _weightsChanged = true;
            applied?.Invoke();   // the fingerprint changes with the weights, before the batch thread steps on them
            return took;
        });
        return new WeightSwap(prepared.Mode, prepared.Built, held, null, prepared.Buffers, prepared.Bytes, prepared.Tensors, prepared.NotPatched);
    }

    // On the batch thread: kept states were computed with the old weights.
    // Called under the registry's idle hold. Finish any deferred disk writes
    // before a rollback can reopen the same namespace.
    internal bool HasRetiredStores => _retired.Count != 0;
    internal void SwitchPromptStores(Action open) => Guest(() =>
    {
        Device(() => { DropAfterWeightSwap(); return 0; });
        foreach (var old in _retired)
        {
            try { old.Dispose(); }
            catch (Exception e) { _log?.Invoke($"retired prompt store: {e.Message}"); }
        }
        _retired.Clear();
        open();
    }, 1.0);

    private void DropAfterWeightSwap()
    {
        if (!_weightsChanged)
        {
            return;
        }
        _weightsChanged = false;
        _cacheGeneration = Guid.NewGuid().ToString("N");
        foreach (var seq in _free.ToList())
        {
            Evict(seq, "the weights changed", page: false);
        }
        // What is left are the sequences of replies under way: they go on, from their next token with the new weights,
        // over rows the old weights computed. Such a sequence is not kept when its reply ends (Return keeps only
        // what is in this table), or a later request for the same conversation would go on from those rows.
        if (_held.Count > 0)
        {
            _log?.Invoke($"weights replaced in place: {_held.Count} repl{(_held.Count == 1 ? "y" : "ies")} under way will not be kept for reuse");
            Interlocked.Add(ref _notKeptAfterSwap, _held.Count);
            _held.Clear();
        }
        // The disk tiers hold states of the old weights under the old container's key: off until the model is loaded again.
        if (_store is { } pages)
        {
            _store = null;
            _retired.Add(pages);
        }
        if (_prefixes is { } prefixes)
        {
            _prefixes = null;
            _retired.Add(prefixes);
        }
        _log?.Invoke("weights replaced in place: kept prompt states dropped");
    }

    /// <summary>Gives the engine the container's audio encoder.</summary>
    public void UseAudio(Amql.Inference.Audio.AudioPlan plan, OperandStore store) => Device(() =>
    {
        _engine.UseAudio(plan, store);
        return 0;
    });

    /// <summary>A clip through the audio encoder, on the device's thread between steps.</summary>
    public ServedAudio Hear(Amql.Inference.Audio.AudioPlan plan, Amql.Inference.Audio.AudioClip clip)
    {
        var samples = plan.Hear(clip);
        var features = Device(() => _engine.EncodeAudio(samples, out int rows) is var f ? (f, rows) : default);
        return new ServedAudio(features.f, features.rows);
    }

    /// <summary>Gives the engine the container's vision tower.</summary>
    public void UseVision(VisionPlan plan, OperandStore store) => Device(() =>
    {
        _visionPlan = plan;
        _engine.UseVision(plan, store);
        return 0;
    });

    /// <summary>What the tower made of the images that are still to be read, from <paramref name="reused"/> on.</summary>
    private IReadOnlyList<ImageSpan>? Spans(GenerationRun run, int reused)
    {
        List<ImageSpan>? spans = null;
        foreach (var image in run.Images)
        {
            // Every image, for the positions of what follows it; the tower runs only on those still to be read.
            var features = image.Start + image.Image.Image.Tokens > reused
                ? image.Image.Features ??= Device(() => _engine.EncodeImage(image.Image.Image))
                : [];
            (spans ??= new()).Add(_visionPlan!.Span(image.Start, image.Image.Image, features));
        }
        if (run.Virtual is { Tuning: VirtualTuning.Prompt } rows)
        {
            // A prompt adapter's rows before the prompt (BatchScheduler.Virtual.cs), placed while any are still to be read.
            (spans ??= new()).Add(GpuEngine.VirtualPromptSpan(rows, 0, read: rows.Tokens > reused));
        }
        foreach (var clip in run.Audio)
        {
            // Audio rows take ordinary positions; the rows already read are not placed again.
            (spans ??= new()).Add(new ImageSpan(clip.Start, clip.Clip.Rows, clip.Start + clip.Clip.Rows > reused ? clip.Clip.Features : []));
        }
        spans?.Sort((a, b) => a.Start.CompareTo(b.Start));
        return spans;
    }

    private string _cacheGeneration = Guid.NewGuid().ToString("N");

    /// <summary>Queues a reply and waits for it.</summary>
    public GenerationResult Run(GenerationRun run)
    {
        var job = new Job(run);
        // Read from disk here, on the request's thread, so the batch keeps stepping meanwhile.
        // A stored state is the weights' alone: a reply that runs a LoRA beside them never takes one.
        if (PrefixReuse && _store is { } store && run.PlainState)
        {
            job.Paged = store.Take(run.Prompt);
        }
        PrefixArrived(job);   // BatchScheduler.Prefixes.cs
        PeerArrived(job);     // BatchScheduler.Peers.cs
        run.Trace?.Queued();
        using var demand = job.Demand = Opened(run);
        job.Queued = System.Diagnostics.Stopwatch.GetTimestamp();
        if (run.ReadsAhead)
        {
            _readAhead[job] = 0;
        }
        _waiting.Add(job);
        MakeWay(job);   // BatchScheduler.Prepared.cs
        using (run.Cancel.Register(() => ClientGone(job)))   // BatchScheduler.Waiting.cs
        {
            try
            {
                return job.Done.Task.GetAwaiter().GetResult();
            }
            finally
            {
                _readAhead.TryRemove(job, out _);
                LogRequest(job);
            }
        }
    }

    // Through DeviceTurns, which knows this thread holds the lock: a distributed engine lets it
    // go while it waits on a link and takes it back after (docs/server.md, "The device gate").
    // Work inside a turn that needs one too (caches brought back, room made for them) runs in the turn it is in: the
    // lock is not taken twice.
    private static T Device<T>(Func<T> work) => ModelHost.DeviceTurns.HeldHere ? work() : ModelHost.DeviceTurns.Run(work);

    private void Loop()
    {
        var active = new List<Job>();
        _running = active;
        while (!_waiting.IsCompleted)
        {
            // Each iteration holds the iteration lock, so a guest's device work (BatchScheduler.Guest.cs) runs
            // only between two of them.
            EnterIteration();
            try
            {
                DropAfterWeightSwap();
                Housekeep();
                ServeKeptWork();
                ForkWaiting(active);
                // Idle with state kept: wake now and then to release what has sat too long.
                if (active.Count == 0 && _deferred is { } deferred)
                {
                    _deferred = null;
                    if (deferred.Claim())
                    {
                        AdmitTogether([deferred], active);
                    }
                }
                else if (active.Count == 0 && TakeIdle(out var first, _free.Count > 0 || !_dropped.IsEmpty ? 1000 : _peers is null ? Timeout.Infinite : 10_000))   // a peer may leave one here meanwhile
                {
                    // The weights may have been replaced while this thread waited (the wait holds no lock): what was
                    // kept goes before the request is admitted, or it would go on from a state of the old weights.
                    DropAfterWeightSwap();
                    // Whatever else is already waiting comes in with it, read in shared passes.
                    var together = new List<Job> { first };
                    while (_awaitingRoom.Count == 0 && together.Sum(RowsFor) < GpuEngine.MaxBatch && TakeWaiting(together, out var also))
                    {
                        together.Add(also);
                    }
                    AdmitTogether(together, active);
                }
                if (active.Count == 0)
                {
                    continue;
                }
                if (_pacedFrom == 0)
                {
                    PaceFromHere();
                }
                EndCancelled(active);   // before the next requests: one of them may go on from what it held
                if (active.Count == 0)
                {
                    continue;
                }
                // A reply waiting for rows to fork its answers into goes before new requests.
                var joining = new List<Job>();
                while (_awaitingRoom.Count == 0 && TakeWaiting(active.Concat(joining).ToList(), out var waiting))
                {
                    joining.Add(waiting);
                }
                if (joining.Count > 0)
                {
                    AdmitTogether(joining, active);
                    PaceFromHere();
                }

                EndExpertHints(active);   // ExpertHintRequest.cs
                if (active.Count == 1 && !active[0].Run.WantsContrast && MayDraft(together: false) != (false, false) && !Waiting)
                {
                    if (!Speculate(active[0]))
                    {
                        var done = active[0];
                        active.Clear();
                        Finished(done, active, 0);
                    }
                    continue;
                }
                // Replies running together speculate as one batched verify (AMQL_BATCH_SPEC=0 off).
                if (active.Count > 1 && MayDraft(together: true) != (false, false) && SpeculateAll(active))
                {
                    continue;
                }

                StepAllPaced(active);
            }
            catch (InvalidOperationException) when (_waiting.IsAddingCompleted)
            {
                break;
            }
            catch (Exception e)
            {
                FailAll(active, e);
            }
            finally
            {
                Paced(active);
                ExitIteration(active.Count > 0 || _awaitingRoom.Count > 0 || _deferred is not null);
            }
        }
        foreach (var job in active.Concat(_awaitingRoom).ToList())
        {
            job.Run.Abort("cancelled");
            Finished(job, active, 0);
        }
        if (_deferred is { } left)
        {
            _deferred = null;
            if (left.Claim())
            {
                left.Run.Abort("cancelled");
                Complete(left);
            }
        }
    }

    /// <summary>The device failed under the batch: every running reply ends with the error.</summary>
    private void FailAll(List<Job> active, Exception e)
    {
        active.AddRange(_awaitingRoom);
        _awaitingRoom.Clear();
        foreach (var job in active)
        {
            job.Run.Abort("error");
            if (job.Seq is { } failed)
            {
                _held.Remove(failed);   // its state is not to be trusted
            }
            if (job.Without is { } without)
            {
                _held.Remove(without);
            }
            Release(job);
            (job.Group?.Parent ?? job).Done.TrySetException(e);   // an answer's failure is its reply's
        }
        active.Clear();
    }

    /// <summary>One token for every running reply; those that end leave the list.</summary>
    private void StepAll(List<Job> active)
    {
        EndExpertHints(active);   // ExpertHintRequest.cs
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        // Each reply picks its next token on its own core: sampling reads the
        // whole vocabulary, and the replies share nothing but the device.
        var next = new int?[active.Count];
        int? NextOf(Job job)
        {
            var pending = job.Pending;
            job.Pending = null;
            return pending ?? job.Run.Next();
        }
        if (active.Count > 1)
        {
            Parallel.For(0, active.Count, i => next[i] = NextOf(active[i]));
        }
        else
        {
            next[0] = NextOf(active[0]);
        }
        // A reply whose reasoning has just closed, and the answers forked from it, join from the next step.
        var joining = new List<Job>();
        for (int i = active.Count - 1; i >= 0; i--)
        {
            var job = active[i];
            if (next[i] is { } token)
            {
                job.Token = token;
            }
            else
            {
                active.RemoveAt(i);
                Finished(job, joining, active.Count);
            }
        }
        try
        {
            StepRunning(active, t0);
        }
        finally
        {
            active.AddRange(joining);
        }
    }

    private void StepRunning(List<Job> active, long t0)
    {
        if (active.Count == 0)
        {
            return;
        }

        var seqs = active.Select(j => j.Seq!).ToList();
        var rowTokens = active.Select(j => j.Token).ToList();
        AddWithout(active, seqs, rowTokens);   // contrasted replies' second sequences, after every reply's own row
        var tokens = rowTokens.ToArray();
        // The adapters read the token the device is about to run, and need nothing of its
        // logits: their verdicts on it are worked out while it runs.
        bool adapted = active.Any(j => j.Adapters.Length > 0);
        var ruling = !adapted ? null : active.Select(j =>
        {
            int token = j.Token;
            var adapters = j.Adapters;
            return Task.Run(() => SideBySideSession.Rule(adapters, a => a.Step(token)));
        }).ToArray();
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        Device(() =>
        {
            _engine.StepInPlace(seqs, tokens);
            return 0;
        });
        long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
        void Feed(int i)
        {
            var job = active[i];
            job.Row = i;
            job.Context?.Add(job.Token);
            var verdict = ruling?[i].GetAwaiter().GetResult() ?? EntailVerdict.Merge([]);
            // Read in place, before the next step overwrites it: no copy of the vocabulary per row.
            job.Run.Fed(() => _engine.HostLogits(job.Row), verdict);
            FeedWithout(job);
        }
        if (active.Count > 1 && adapted)
        {
            Parallel.For(0, active.Count, Feed);
        }
        else
        {
            for (int i = 0; i < active.Count; i++)
            {
                Feed(i);
            }
        }
        if (Timing)
        {
            _tChoose += t1 - t0;
            _tDevice += t2 - t1;
            _tFeed += System.Diagnostics.Stopwatch.GetTimestamp() - t2;
            _rows += active.Count;
            if (++_steps % 500 == 0)
            {
                double us(long t) => t * 1e6 / System.Diagnostics.Stopwatch.Frequency / _steps;
                Console.Error.WriteLine($"batch: {_steps} steps, {(double)_rows / _steps:F1} rows/step; per step choose {us(_tChoose):F0} us, " +
                    $"device {us(_tDevice):F0} us, feed {us(_tFeed):F0} us");
                _tChoose = _tDevice = _tFeed = _steps = _rows = 0;
            }
        }
    }

    /// <summary>
    /// One speculative step for a reply running alone: the drafter proposes
    /// tokens to follow the one chosen, the model runs them all as rows of one
    /// pass, and the reply takes each row as a plain step would (adapters, the
    /// sampler and every constraint, in order) for as long as what it chooses
    /// is the next draft. Its first other choice is the next step's token. The
    /// reply is exactly what plain steps give, sampled or greedy: a draft only
    /// saves a pass when the reply would have chosen it anyway. False when the
    /// reply is over.
    /// </summary>
    private bool Speculate(Job job)
    {
        var pending = job.Pending;
        job.Pending = null;
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        if ((pending ?? job.Run.Next()) is not { } token)
        {
            return false;
        }
        var seq = job.Seq!;
        job.Pace ??= _engine.NewPace(Drafts);
        job.Context ??= NewContext(job);
        job.Context?.Add(token);
        var may = MayDraft(together: false);
        var copies = may.Copies ? CopyDrafts(job, GpuEngine.MaxDrafts, MayBranch(job) ? DraftBranchCount : 1) : [];
        if (SpeculateBranched(job, token, copies, t0) is { } branched)
        {
            return branched;
        }
        bool fromCopy = copies.Count > 0;
        var suffix = (fromCopy ? copies[0] : null) ?? job.Run.MemoryDraft(token, GpuEngine.MaxDrafts);
        if (suffix is null && !may.Drafter)
        {
            // Nothing to verify and no drafter to ask: a plain step.
            job.Context?.Truncate(job.Context.Count - 1);   // the step adds it
            job.Token = token;
            StepRunning(new List<Job> { job }, t0);
            return true;
        }
        int[] rows = Device(() =>
        {
            var drafts = suffix ?? _engine.Draft(seq, token, DraftsSet ?? job.Pace!.Next);
            if (suffix is null && DraftsSet is null && drafts.Length > 0)
            {
                drafts = drafts[..Math.Min(drafts.Length, job.Pace!.Worth(_engine.LastDraftShares))];
            }
            var all = new int[drafts.Length + 1];
            all[0] = token;
            drafts.CopyTo(all, 1);
            return all;
        });
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        _tDraft += t1 - t0;

        // The adapters read the token and every draft while the device
        // verifies them: a row's verdict depends only on the rows before it.
        // Those past the last kept row are taken back afterwards. An adapter
        // that cannot rewind that far is stepped row by row after the verify.
        IReadOnlyList<IEntailAdapter> adapters = job.Adapters;
        var ruling = RuleAhead(adapters, rows);
        long verifyTicks = Device(() =>
        {
            long verifyStart = System.Diagnostics.Stopwatch.GetTimestamp();
            _engine.Verify(seq, rows);
            return System.Diagnostics.Stopwatch.GetTimestamp() - verifyStart;
        });
        _tVerify += System.Diagnostics.Stopwatch.GetTimestamp() - t1;
        var ruled = ruling?.GetAwaiter().GetResult();

        long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
        int kept = 0;
        bool going = true;
        while (true)
        {
            int row = kept;
            job.Row = row;
            var verdict = ruled is not null
                ? ruled[row]
                : EntailVerdict.Merge(adapters.Select(a => a.Step(rows[row])).ToList());
            job.Run.Fed(() => _engine.HostLogits(job.Row), verdict);
            kept++;
            // A contrasted reply's answer begins here: its second sequence reads what it skipped, and
            // the reply steps on as two rows of the batch.
            bool contrasted = ContrastBegins(job);
            if (job.Run.Next() is not { } choice)
            {
                going = false;
                break;
            }
            if (contrasted || kept == rows.Length || choice != rows[kept])
            {
                job.Pending = choice;
                break;
            }
            job.Context?.Add(choice);
        }
        if (ruled is not null && kept < rows.Length)
        {
            foreach (var adapter in adapters)
            {
                adapter.Rewind(rows.Length - kept);
            }
        }
        Device(() =>
        {
            _engine.Accept(seq, kept);
            return 0;
        });
        _tSpecFeed += System.Diagnostics.Stopwatch.GetTimestamp() - t2;
        _specCycles++;
        job.Run.Trace?.Verified(rows.Length - 1, kept - 1, verifyTicks);
        _specDrafted += rows.Length - 1;
        _specKept += kept - 1;
        Interlocked.Increment(ref _specStepsTotal);
        Interlocked.Add(ref _specDraftedTotal, rows.Length - 1);
        Interlocked.Add(ref _specKeptTotal, kept - 1);
        _specTokens += kept;
        if (suffix is null)
        {
            job.Pace.Saw(rows.Length - 1, kept - 1);
        }
        else
        {
            _suffixCycles++;
            _suffixDrafted += rows.Length - 1;
            _suffixKept += kept - 1;
            if (fromCopy)
            {
                job.CopyPace!.Saw(rows.Length - 1, kept - 1);
                CountCopy(rows.Length - 1, kept - 1);
            }
        }
        if (Timing && _specCycles % 200 == 0)
        {
            double ms(long t) => t * 1e3 / System.Diagnostics.Stopwatch.Frequency / _specCycles;
            Console.Error.WriteLine($"speculative: {_specCycles} steps, {(double)_specTokens / _specCycles:F2} tokens/step, " +
                $"{100.0 * _specKept / Math.Max(1, _specDrafted):F0}% of drafts kept; per step draft {ms(_tDraft):F2} ms, " +
                $"verify {ms(_tVerify):F2} ms, choose {ms(_tSpecFeed):F2} ms; {_suffixCycles} from the context, " +
                $"{100.0 * _suffixKept / Math.Max(1, _suffixDrafted):F0}% of theirs kept");
            _specCycles = _specDrafted = _specKept = _specTokens = _suffixCycles = _suffixDrafted = _suffixKept = 0;
            _tDraft = _tVerify = _tSpecFeed = 0;
        }
        return going;
    }

    /// <summary>A reply on its way in: its sequence is ready and its cache reserved, its prompt not yet read.</summary>
    private sealed class Admission(Job job, int[] prompt, int mark, int late, int reused, bool fromDisk, long planned, double[]? prior, long started)
    {
        public readonly Job Job = job;
        public readonly int[] Prompt = prompt;
        public readonly int Mark = mark, Late = late, Reused = reused;   // where its state is saved (0: not there)
        public readonly bool FromDisk = fromDisk;
        public readonly long Planned = planned, Started = started;
        public readonly double[]? Prior = prior;
    }

    /// <summary>Gives a waiting reply a sequence and prefills its prompt (and,
    /// for an adapter that weighs tokens against the prior, the blank prompt first).</summary>
    private void Admit(Job job, List<Job> active)
    {
        if (Prepare(job) is not { } a)
        {
            return;
        }
        ReadAndBegin(a, active);
    }

    /// <summary>Reads what is left of an admitted reply's prompt, with its marks on the way, and has it join the batch.</summary>
    private void ReadAndBegin(Admission a, List<Job> active)
    {
        var job = a.Job;
        try
        {
            var seqNow = job.Seq!;
            CaptureBefore(a, active);   // a frequent system block's state, wanted on disk
            float[] logits;
            KeepResidual(job.Run.Residual);
            try
            {
                // Up to each mark, save the state there, then the rest of the prompt.
                if (PrefixReuse && a.Mark > a.Reused && a.Mark > seqNow.Position)
                {
                    Read(job, seqNow, a.Prompt, a.Mark, active);
                    Device(() =>
                    {
                        _engine.Mark(seqNow);
                        return 0;
                    });
                }
                CaptureAt(a);
                HintExperts(a, active);   // ExpertHintRequest.cs
                if (PrefixReuse && a.Late > a.Reused && a.Late > seqNow.Position)
                {
                    Read(job, seqNow, a.Prompt, a.Late, active);
                    Device(() =>
                    {
                        _engine.Mark(seqNow, keepEarlier: true);
                        return 0;
                    });
                }
                logits = Read(job, seqNow, a.Prompt, a.Prompt.Length, active);
            }
            finally
            {
                KeepResidual(null);
            }
            Begin(a, logits, active);
        }
        catch (OperationCanceledException) when (job.Run.Cancelled && job.Seq is not null)
        {
            GiveUp(job, a.Prompt);   // BatchScheduler.Waiting.cs
        }
        catch (Exception e)
        {
            Fail(job, e);
        }
    }

    /// <summary>While a prompt is read, hands the engine's residual at the capture's layer to it (null: stops).</summary>
    private void KeepResidual(ResidualCapture? capture) => Device(() =>
    {
        int width = _engine.HiddenWidth;
        _engine.PrefillResidualLayer = capture?.Layer ?? 0;
        _engine.PrefillResidualSink = capture is null ? null : (start, rows) => capture.Take(start, rows, width);
        return 0;
    });

    /// <summary>Several replies that came together: their prompts are read in shared passes
    /// (GpuEngine.PrefillMany), so the experts of a routed model see every prompt's rows at once.
    /// A reply with images or one that reads hidden states is read on its own.</summary>
    private void AdmitTogether(List<Job> jobs, List<Job> active)
    {
        _entering.AddRange(jobs);
        try
        {
            TakeRows(active);
            AdmitAll(jobs, active);
        }
        finally
        {
            _entering.RemoveAll(jobs.Contains);
        }
    }

    private void AdmitAll(List<Job> jobs, List<Job> active)
    {
        if (jobs.Count == 1)
        {
            Admit(jobs[0], active);
            return;
        }
        var shared = new List<Admission>();
        var alone = new List<Job>();
        foreach (var job in jobs)
        {
            if (job.Run.Images.Count > 0 || job.Run.Audio.Count > 0 || job.Run.Virtual is { Tuning: VirtualTuning.Prompt } || job.Run.WantsHidden ||
                job.Run.Residual is not null || job.Run.ExpertHint is not null || job.Prefix is { Capture: true })
            {
                alone.Add(job);
            }
            else if (Prepare(job) is { } a)
            {
                shared.Add(a);
            }
        }
        if (shared.Count > 0)
        {
            ReadTogether(shared, active);
        }
        foreach (var job in alone)
        {
            Admit(job, active);
        }
    }

    /// <summary>Reads the admitted replies' prompts in shared passes, with the running replies' turns between slices as
    /// <see cref="Read"/> gives them. Each stops at its own marks (saved there) and joins the batch when its own prompt is
    /// read, so a short one does not wait for a long one's end; the last one left is read on alone. One that is cancelled
    /// meanwhile ends alone.</summary>
    private void ReadTogether(List<Admission> group, List<Job> active)
    {
        foreach (var a in group)
        {
            a.Job.Run.Trace?.ReadStarted(a.Prompt.Length);
            ReadingFrom(a.Job);
        }
        int Stop(Admission a) => new[] { a.Mark, a.Late }.Where(m => PrefixReuse && m > a.Reused && m > a.Job.Seq!.Position).Append(a.Prompt.Length).Min();
        var left = group.ToList();
        try
        {
            while (left.Count > 1)
            {
                var members = left.ToList();
                int slice = SliceBeside(active), beside = active.Count;
                var seqs = members.Select(a => a.Job.Seq!).ToList();
                var prompts = members.Select(a => a.Prompt[a.Job.Seq!.Position..Math.Min(Stop(a), a.Job.Seq!.Position + slice)]).ToList();
                long began = 0;
                var logits = Device(() =>
                {
                    began = System.Diagnostics.Stopwatch.GetTimestamp();
                    return _engine.PrefillMany(seqs, prompts, (j, n) => members[j].Job.Run.Trace?.Read(n));
                });
                _replyShare.Read(System.Diagnostics.Stopwatch.GetElapsedTime(began), beside);
                for (int j = 0; j < members.Count; j++)
                {
                    var a = members[j];
                    var seq = seqs[j];
                    a.Job.Read += prompts[j].Length;
                    a.Job.Demand?.Reading(a.Prompt.Length - seq.Position);
                    KeepRestart(seq, seq.Position - prompts[j].Length, a.Prompt.Length);
                    if (seq.Position == a.Prompt.Length)
                    {
                        left.Remove(a);
                        try
                        {
                            if (a.Job.Run.Cancelled)
                            {
                                GiveUp(a.Job, a.Prompt);
                                continue;
                            }
                            Begin(a, logits[j], active);
                        }
                        catch (Exception e)
                        {
                            Fail(a.Job, e);
                        }
                        continue;
                    }
                    if (PrefixReuse && seq.Position > a.Reused && (seq.Position == a.Mark || seq.Position == a.Late))
                    {
                        Device(() =>
                        {
                            _engine.Mark(seq, keepEarlier: seq.Position == a.Late);
                            return 0;
                        });
                    }
                }
                GiveUpCancelled(left);
                if (left.Count > 0)
                {
                    var longest = left.MaxBy(a => a.Prompt.Length - a.Job.Seq!.Position)!;
                    BetweenSlices(longest.Job, longest.Prompt.Length - longest.Job.Seq!.Position, active, left);
                    GiveUpCancelled(left);
                }
            }
        }
        catch (Exception e)
        {
            foreach (var a in left)
            {
                Fail(a.Job, e);
            }
            return;
        }
        if (left.Count == 1)
        {
            ReadAndBegin(left[0], active);
        }
    }

    /// <summary>A reply that could not be admitted: its sequence's state is let go and it ends with the error.</summary>
    private void Fail(Job job, Exception e)
    {
        if (job.Seq is { } failed)
        {
            _held.Remove(failed);
        }
        Release(job);
        job.Done.TrySetException(e);
    }

    /// <summary>A reply's sequence (a kept one rewound, one from disk, or a new one), its prior
    /// and its reserved cache; null when it was cancelled or failed (and is finished).</summary>
    private Admission? Prepare(Job job)
    {
        job.Run.Trace?.Admitted(_cacheGeneration);
        job.AdmittedAt = System.Diagnostics.Stopwatch.GetTimestamp();
        job.TrainingAtAdmission = _trainingTicks;
        _engine.PromptFourBit = FourBitOf(_g.Settings);
        bool noRoom = job.Run.ReadsAhead && !job.Run.Cancelled && !RoomToReadAhead(job);
        if (noRoom)
        {
            PreparedNoRoom++;
        }
        if (job.Run.Cancelled || noRoom)
        {
            // The client went while the request waited to be admitted: its prompt is not read.
            GiveBackPaged(job);   // BatchScheduler.Prepared.cs
            if (job.Paged is { } taken && _engine.IsDistributed)
            {
                // A state it took from disk is gone with it (as on one engine), and so are its pages on the nodes.
                DropPages(taken.State);
                job.Paged = null;
            }
            job.Run.Abort("cancelled");
            Complete(job);
            return null;
        }
        try
        {
            int[] prompt = job.Run.Prompt;
            // How far the conversation may get this turn: a model with a context extension
            // keeps its trained frequencies for one that stays inside its trained length.
            long plannedLength = (long)prompt.Length + Math.Min(job.Run.Budget, 16384);
            int reused = 0;
            bool fromDisk = false, fromPeer = false;
            var paged = job.Paged;
            job.Paged = null;
            // For the log, when most of a long prompt has to be read: how far the closest kept sequence agreed.
            int keptCount = _free.Count, closest = -1, closestMark = 0;
            job.Readers = null;
            job.Seq = Device(() =>
            {
                foreach (var kept in _free)
                {
                    if (_held.TryGetValue(kept, out var was) && was.AsSpan().CommonPrefixLength(prompt) is var agrees &&
                        (agrees > closest || (agrees == closest && kept.MarkedAt > closestMark)))
                    {
                        (closest, closestMark) = (agrees, kept.MarkedAt);
                    }
                }
                if (Timing)
                {
                    foreach (var kept in _free)
                    {
                        int common = _held.TryGetValue(kept, out var h) ? h.AsSpan().CommonPrefixLength(prompt) : -1;
                        Console.Error.WriteLine($"reuse: kept sequence marked at {kept.EarlierMarkedAt} and {kept.MarkedAt}, agrees for {common} tokens");
                    }
                }
                var lora = job.Run.Lora;
                // A prompt whose state is kept part way up is read whole: a reused prefix would have none.
                bool whole = job.Run.Residual is not null;
                var (seq, seqAt) = PrefixReuse && !whole ? Reusable(prompt, _engine.Extends(plannedLength), lora, job.Run.Passes, job.Run.ExpertLimit) : (null, 0);
                bool plain = job.Run.PlainState;
                if (plain && !whole && RestoreFetched(job, prompt, plannedLength, Math.Max(seqAt, paged?.Mark ?? 0)) is { } sent)
                {
                    seq = sent;   // a state read from disk goes back to it below
                    reused = seq.Position;
                    fromDisk = fromPeer = true;
                }
                if (!fromPeer && paged is { } p && plain && !whole && (seq is null || p.Mark > seqAt))
                {
                    try
                    {
                        var restored = _engine.RestoreMark(p.State);
                        if (restored.MarkedAt != p.Mark)
                        {
                            _engine.Release(restored);
                            throw new InvalidDataException($"the state was saved at {restored.MarkedAt}, not {p.Mark}");
                        }
                        if (restored.Extended != _engine.Extends(plannedLength))
                        {
                            _engine.Release(restored);
                            throw new InvalidDataException("the conversation has passed the model's trained length since it was saved");
                        }
                        seq = restored;
                        reused = seq.Position;
                        fromDisk = true;
                        paged = null;
                    }
                    catch (Exception e) when (e is InvalidDataException or EndOfStreamException or InvalidOperationException)
                    {
                        _log?.Invoke($"kv: could not restore a paged-out state ({e.Message}); prefilling");
                        paged = null;
                    }
                    finally
                    {
                        if (paged is null && _engine.IsDistributed)
                        {
                            // Taken from the store: its pages on the nodes are not needed again.
                            try
                            {
                                _engine.DropSavedMark(p.State.View());
                            }
                            catch (Exception e)
                            {
                                _log?.Invoke($"kv: a restored state's pages could not be dropped on the nodes: {e.Message}");
                            }
                        }
                    }
                }
                if (!fromDisk && plain && !whole && RestorePrefix(job, prompt, plannedLength, seqAt) is { } stored)
                {
                    seq = stored;   // a stored system block that goes further than any kept sequence
                    reused = seq.Position;
                    fromDisk = true;
                }
                if (!fromDisk && !whole && RestartFor(prompt, seqAt, _engine.Extends(plannedLength), lora, job.Run.Passes, job.Run.ExpertLimit) is { } part)
                {
                    seq = part;   // BatchScheduler.Restarts.cs: a copy from part way up a kept conversation
                    reused = seq.Position;
                }
                else if (!fromDisk && seq is not null)
                {
                    // Its adapters' readers, those kept at its marks of the prompt it still holds.
                    job.Readers = _readers.TryGetValue(seq, out var readers) && _held.TryGetValue(seq, out var holds)
                        ? readers.Where(r => ReferenceEquals(holds, r.Prompt) && r.At <= seqAt).ToArray() : null;
                    if (seqAt == seq.MarkedAt)
                    {
                        Wake(seq, prompt.Length + 1);
                    }   // BatchScheduler.Blocks.cs
                    if (Beside(seq, seqAt, prompt) is { } own)
                    {
                        seq = own;   // the kept one stays for its own conversation
                    }
                    else
                    {
                        TakeKept(seq, seqAt, out job.PreviousContext);
                    }
                    reused = seq.Position;
                }
                else if (!fromDisk)
                {
                    seq = NewSequence(job.Run.Passes);
                    _engine.SetExactRows(seq, ExactFor(prompt), _paging.ExactF16);
                }
                if (PartPrefix(job, seq!))   // BatchScheduler.Virtual.cs
                {
                    reused = 0;
                }
                _engine.SetLora(seq!, lora);   // a reused sequence already runs it; a new or restored one runs it from here
                _engine.SetExpertLimit(seq!, job.Run.ExpertLimit);   // likewise
                _held.Remove(seq!);
                return seq!;
            });
            Interlocked.Increment(ref s_working);
            if (paged is { } unused && _store is { } store)
            {
                // A kept sequence went further: the state read from disk goes back.
                if (!store.Put(prompt[..unused.Mark], unused.State.View(), DateTime.UtcNow, _engine.PagedBytes(unused.State.View())))
                {
                    DropPages(unused.State);
                }
            }
            job.Held = _adapters.Take();
            if (job.Run.EntailOnly is { } only)
            {
                // Routed: only the programs chosen for this request run; the others are given back at once.
                var keep = job.Held.Where(a => only.Contains(a.Name)).ToArray();
                LiveAdapters.Release(job.Held.Where(a => !only.Contains(a.Name)).ToArray());
                job.Held = keep;
            }
            if (job.Run.EntailExtra is { Length: > 0 } extra)
            {
                // Named by the request (RequestAdapters.cs): the reply holds them as it holds the set's, to its end. The
                // request's own reference may have gone with a client that left, and the pool's with it: refused then.
                var taken = new List<SharedAdapter>(extra.Length);
                foreach (var a in extra)
                {
                    if (!a.TryRetain())
                    {
                        LiveAdapters.Release([.. taken]);
                        throw new InvalidOperationException($"the Entail adapter '{a.Name}' the request named was unloaded before it ran");
                    }
                    taken.Add(a);
                }
                job.Held = [.. job.Held, .. taken];
            }
            job.Adapters = job.Held.Select(a => a.Root.Sibling()).ToArray();
            double[]? prior = null;
            // The client's own prompt, without a virtual-token adapter's ids: the prior is the model's alone.
            if (!job.Run.ReadsAhead && job.Adapters.Any(a => a.Manifest.NeedsPrior) && _priorPrompt?.Invoke(prompt[job.Run.VirtualCount..]) is { } blank)
            {
                // On a sequence of its own, so the reply's sequence keeps what it reused.
                prior = Softmax(Device(() =>
                {
                    if (_priorSeq is { } other && other.Passes != job.Run.Passes)
                    {
                        _priorSeq = null;
                        _engine.Release(other);
                    }
                    _priorSeq ??= _engine.NewSequence(job.Run.Passes);
                    _engine.Reset(_priorSeq);
                    _engine.SetExpertLimit(_priorSeq, job.Run.ExpertLimit);
                    return _engine.Prefill(_priorSeq, blank);
                }));
            }
            long a0 = System.Diagnostics.Stopwatch.GetTimestamp();
            var seqNow = job.Seq;
            KeepHiddenFor(job);
            // This reply is active work now: what is kept beside it gives the reserve back before its prompt is read.
            TrimToBudget();
            Reserve(seqNow, prompt.Length + 1, plannedLength);
            reused = PrimeVirtual(job, seqNow, reused, plannedLength);   // BatchScheduler.Virtual.cs
            job.Reused = reused;
            job.Demand?.Reading(prompt.Length - reused);
            job.Demand?.Needs(_engine.GrowthBytes(seqNow, (int)Math.Min(plannedLength + 1, int.MaxValue)));
            if (prompt.Length - reused >= ReuseMissWorthLogging)
            {
                _log?.Invoke($"kv: reused {reused} of {prompt.Length} prompt tokens; " + (keptCount == 0 ? "nothing was kept"
                    : closest < 0 ? $"{keptCount} kept, none with its prompt held"
                    : $"{keptCount} kept, the closest agrees for {closest} tokens and is marked at {closestMark}"));
            }
            seqNow.Images = Spans(job.Run, reused);
            var (mark, late) = job.Run.ReadsAhead ? (MarkAhead(job.Run, reused), 0)
                : job.Run.ExpertHint is not null ? (MarkFor(prompt), 0)   // no state is kept of what the hint was in: ExpertHintRequest.cs
                : MarksFor(prompt, reused, wanted: job.Prefix is { Capture: true } capture ? capture.Boundary : 0);
            return new Admission(job, prompt, mark, late, reused, fromDisk && !fromPeer, plannedLength, prior, a0);
        }
        catch (Exception e)
        {
            Fail(job, e);
            return null;
        }
    }

    /// <summary>After its prompt is read: the reply's first logits, its adapters and its contrast, and it joins the batch.</summary>
    private void Begin(Admission a, float[] logits, List<Job> active)
    {
        var job = a.Job;
        var seqNow = job.Seq!;
        int[] prompt = a.Prompt;
        int reused = a.Reused;
        bool fromDisk = a.FromDisk;
        long plannedLength = a.Planned, a0 = a.Started;
        double[]? prior = a.Prior;
        if (job.Run.ReadsAhead)
        {
            EndAhead(job, prompt, reused);   // BatchScheduler.Prepared.cs
            return;
        }
        var firstHidden = FirstHidden(job);   // before anything else runs on the device
        seqNow.Images = null;
        _held[seqNow] = prompt;
        ReusedTokens += reused;
        PrefilledTokens += prompt.Length - reused;
        job.Run.Trace?.Cached(reused);
        job.Run.CachedTokens = reused;
        if (fromDisk)
        {
            RestoredTokens += reused;
            _log?.Invoke($"kv: restored {reused} tokens from disk, prefilled {prompt.Length - reused}");
        }
        long a1 = System.Diagnostics.Stopwatch.GetTimestamp();
        // Each reads the whole prompt, on the processor, while every running reply waits: side by side (each
        // is this reply's own reader, and the verdicts merge in the adapters' order whichever finishes first).
        var verdicts = new EntailVerdict[job.Adapters.Length];
        // The adapters attached now must be those read then.
        var before = (job.Readers ?? []).Where(r => r.Roots.Length == verdicts.Length &&
            r.Roots.Zip(job.Held).All(p => ReferenceEquals(p.First, p.Second.Root))).ToArray();
        job.Readers = null;
        var kept = before.FirstOrDefault(r => r.At == reused);
        bool resume = kept is not null;
        // Where the sequence's state is saved: at its marks, this prompt's or those of the sequence it took.
        int[] marks = PrefixReuse ? new[] { seqNow.EarlierMarkedAt, seqNow.MarkedAt }.Where(m => m > 0 && m < prompt.Length).ToArray() : [];
        var states = marks.Select(_ => new IEntailAdapter?[verdicts.Length]).ToArray();
        // A virtual-token adapter's ids stand for no token: the readers read the client's prompt, from after them, while
        // their places (marks, where a kept reader stopped) stay counted in the reply's prompt (GenerationRun.Virtual.cs).
        int own = job.Run.VirtualCount;
        int[] Part(int from, int to) => own == 0 && from == 0 && to == prompt.Length ? prompt : prompt[Math.Max(from, own)..Math.Max(to, own)];
        Parallel.For(0, verdicts.Length, i =>
        {
            var adapter = job.Adapters[i];
            int from = 0;
            bool resumed = false;
            if (resume && kept!.States[i]?.Copy() is { } reader)
            {
                adapter.Dispose();
                job.Adapters[i] = adapter = reader;
                from = kept.At;
                resumed = true;
            }
            else
            {
                adapter.Reset();
            }
            for (int m = 0; m < marks.Length && adapter.Reach is null; m++)
            {
                if (resumed && marks[m] <= kept!.At)
                {
                    states[m][i] = before.FirstOrDefault(r => r.At == marks[m])?.States[i];
                    continue;
                }
                if (marks[m] > from)
                {
                    adapter.Prefill(Part(from, marks[m]));
                    from = marks[m];
                }
                states[m][i] = adapter.Copy();
            }
            verdicts[i] = adapter.Prefill(Part(from, prompt.Length));
        });
        if (states.Any(s => s.Any(r => r is not null)))
        {
            var roots = job.Held.Select(h => h.Root).ToArray();
            _readers.AddOrUpdate(seqNow, marks.Select((m, k) => new KeptReaders(m, prompt, roots, states[k])).ToArray());
        }
        else
        {
            _readers.Remove(seqNow);
        }
        var verdict = EntailVerdict.Merge(verdicts);
        if (Timing)
        {
            double ms(long t) => t * 1e3 / System.Diagnostics.Stopwatch.Frequency;
            Console.Error.WriteLine($"admit: {prompt.Length} prompt tokens, {reused} reused, prefill {ms(a1 - a0):F0} ms, adapters {ms(System.Diagnostics.Stopwatch.GetTimestamp() - a1):F0} ms");
        }
        if (Timing && resume)
        {
            // The check on reading on from kept readers: fresh readers given the whole prompt must rule alike.
            static string Rules(EntailVerdict v) =>
                $"{v.Say}|{string.Join(',', (v.Allowed ?? new HashSet<int>()).Order())}|{string.Join(',', v.Banned.Order())}";
            int differ = 0;
            for (int i = 0; i < verdicts.Length; i++)
            {
                using var fresh = job.Held[i].Root.Sibling();
                differ += Rules(fresh.Prefill(Part(0, prompt.Length))) == Rules(verdicts[i]) ? 0 : 1;
            }
            Console.Error.WriteLine($"readers: read on from {kept!.At} of {prompt.Length} tokens; {differ} of {verdicts.Length} adapters rule otherwise than on reading it all");
        }
        AdmitWithout(job, active, plannedLength);
        job.Prior = prior;
        job.Run.Begin(() => logits, verdict, prior);
        job.Demand?.Answers();
        HiddenFor(job, firstHidden);
        BeginWithout(job);
        job.FirstAt = System.Diagnostics.Stopwatch.GetTimestamp();
        active.Add(job);
        OnBegun?.Invoke();
    }

    internal static int SliceRows = 4096;   // settable for tests

    /// <summary>Tokens of a long prompt read before the running replies get a
    /// turn (whole prompt chunks, so reading in slices changes nothing).</summary>
    private int ReadSlice => (SliceRows + _engine.PromptChunkRows - 1) / _engine.PromptChunkRows * _engine.PromptChunkRows;

    /// <summary>How long after speech or a transcript last gave the device back a long prompt is still read in short
    /// turns: the gap before the next piece of a reply said or heard in pieces.</summary>
    private const double UrgentQuietSeconds = 0.3;

    /// <summary>How long one turn of a long prompt lasts while speech or a transcript waits for the device, which goes
    /// first: the rows of the turn are those the last slice read in that time, at least 256 (or a chunk, if shorter) and
    /// at most a whole slice. Rows alone would not do: a 4096-row chunk takes about 2 s at long context on a GB10 and a
    /// tenth of that on a 5090. The prompt reads more slowly while speech is being made.</summary>
    private const double UrgentTurnSeconds = 0.15;

    private double _readRowsPerSecond;   // the last prompt slice's rate

    /// <summary>The share of the time the running replies keep while a long prompt is read, when the model's
    /// <c>reply_share</c> setting does not say (settable for tests; 0: turns of 250 ms after whole slices).</summary>
    internal static double ReplyShareUsual = ReplyShare.Usual;

    // What the running replies are owed for the slices read beside them (ReplyShare.cs).
    private readonly ReplyShare _replyShare = new();

    /// <summary>For tests: the time prompts were read beside running replies, and the time of those replies' turns.</summary>
    internal (TimeSpan Read, TimeSpan Turns) BesideReplies => (_replyShare.ReadBeside, _replyShare.Turns);

    /// <summary>The rows of the next slice of a long prompt: a whole one, or with replies running about half a second's
    /// (<see cref="ReplyShare.Slice"/>), so that they go on often.</summary>
    private int SliceBeside(List<Job> active, bool ahead = false)
    {
        _replyShare.Share = _g.Settings.Whole("reply_share") is { } percent ? percent / 100.0 : ReplyShareUsual;
        return _replyShare.Slice(ReadSlice, _engine.PromptChunkRows, _readRowsPerSecond, ahead ? Math.Max(1, active.Count) : active.Count);   // one read ahead stops soon for a reply
    }

    /// <summary>Reads the prompt up to <paramref name="to"/>, in slices while
    /// other replies are running so that they go on between them, and gives up
    /// if the request is cancelled.</summary>
    private float[] Read(Job job, GpuSequence seq, int[] prompt, int to, List<Job> active)
    {
        job.Run.Trace?.ReadStarted(prompt.Length);
        ReadingFrom(job);
        while (true)
        {
            StopIfCancelled(job);
            int at = seq.Position;
            // Slices end where the chunks of one read of the whole would, and cut no image.
            // While speech or a transcript is being made on the device, in short turns (UrgentSlice): each turn is
            // as long as that work may wait for the device.
            int slice = ModelHost.DeviceTurns.UrgentWithin(UrgentQuietSeconds) ? UrgentSlice() : SliceBeside(active, job.Run.ReadsAhead);
            if (ReadSplit(job, seq, prompt, to, active))   // BatchScheduler.Split.cs
            {
                continue;
            }
            int n = to - at <= slice ? to - at : slice;
            if (seq.Images?.FirstOrDefault(i => i.Start > at && i.Start < at + n && i.Start + i.Tokens > at + n) is { } cut)
            {
                n = cut.Start - at;
            }
            n = ToRestart(seq, at, n, prompt.Length);   // BatchScheduler.Restarts.cs
            long began = 0;
            int beside = active.Count;
            var logits = Device(() =>
            {
                began = System.Diagnostics.Stopwatch.GetTimestamp();
                return _engine.PrefillSlice(seq, prompt.AsSpan(at, n), produceLogits: at + n == prompt.Length);
            });
            var took = System.Diagnostics.Stopwatch.GetElapsedTime(began);
            _replyShare.Read(took, beside);
            if (n >= 256)
            {
                _readRowsPerSecond = n / Math.Max(1e-3, took.TotalSeconds);
            }
            job.Run.Trace?.Read(seq.Position - at);
            job.Read += seq.Position - at;
            job.Demand?.Reading(prompt.Length - seq.Position);
            KeepRestart(seq, at, prompt.Length);
            OnRead?.Invoke(seq.Position);
            if (seq.Position >= to)
            {
                if (to == prompt.Length)
                {
                    StopIfCancelled(job);   // no reply is begun for a client that left during the last slice
                }
                return logits;
            }
            StopIfCancelled(job);
            BetweenSlices(job, prompt.Length - seq.Position, active);
        }
    }

    private static void StopIfCancelled(Job job)
    {
        if (job.Run.Cancelled)
        {
            throw new OperationCanceledException("the request was cancelled while its prompt was read");
        }
    }

    private static void ReadingFrom(Job job) =>
        job.ReadingSince = job.ReadingSince != 0 ? job.ReadingSince : System.Diagnostics.Stopwatch.GetTimestamp();

    /// <summary>Between two slices of a long prompt: work on what is kept, requests with far less to read, and a turn of
    /// the running replies.</summary>
    private void BetweenSlices(Job job, int left, List<Job> active, List<Admission>? together = null)
    {
        if (ReadDelay > TimeSpan.Zero)
        {
            Reading = true;
            Thread.Sleep(ReadDelay);
            Reading = false;
            _replyShare.Read(ReadDelay, active.Count);   // it stands for a slow slice
        }
        ServeKeptWork();   // a peer waiting for a kept state does not wait for the whole prompt
        LetOthersIn(job, left, active);   // BatchScheduler.Waiting.cs
        if (active.Count == 0)
        {
            _replyShare.Read(TimeSpan.Zero, 0);   // nobody is owed anything
        }
        // The running replies' turn: at least 250 ms, and as long as the slices read beside them have earned them. A
        // request that came in above and now replies shares it. The client of a prompt being read leaving ends it: the
        // caller gives that prompt up at once.
        bool Gone() => job.Run.Cancelled || together?.Exists(a => a.Job.Run.Cancelled) == true;
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        var turn = _replyShare.Turn;
        PaceFromHere();
        while (active.Count > 0 && System.Diagnostics.Stopwatch.GetElapsedTime(start) < turn && !Gone())
        {
            try
            {
                StepAll(active);
                Paced(active);
            }
            catch (Exception e)
            {
                FailAll(active, e);
            }
        }
        _replyShare.Replied(System.Diagnostics.Stopwatch.GetElapsedTime(start));
        TakeRows(active);   // BatchScheduler.Guest.cs
    }

    /// <summary>The rows of one turn of a long prompt while urgent work waits (<see cref="UrgentTurnSeconds"/>).</summary>
    private int UrgentSlice()
    {
        int least = Math.Min(_engine.PromptChunkRows, 256);
        if (_readRowsPerSecond <= 0)
        {
            return least;
        }
        int rows = (int)Math.Min(ReadSlice, _readRowsPerSecond * UrgentTurnSeconds) / 256 * 256;
        return Math.Clamp(rows, least, ReadSlice);
    }

    /// <summary>Makes the sequence's cache long enough for the whole prompt at
    /// once. Without the memory for it, kept sequences leave the device, least
    /// recently used first, before the request fails.</summary>
    private void Reserve(GpuSequence seq, int positions, long planned)
    {
        if (Bounds is { Limited: true } bounds && _free.Count > 0 && !_engine.IsDistributed)
        {
            // Room under the limit is made before the memory is taken, not after.
            long free = GpuEngine.DeviceMemoryAvailable() - _engine.GrowthBytes(seq, positions), kept = _free.Sum(_engine.DeviceBytes);
            while (_free.Count > 0 && bounds.Leaves(free, kept, working: 1))
            {
                var next = NextOut();
                long bytes = _engine.DeviceBytes(next);
                (free, kept) = (free + bytes, kept - bytes);
                Evict(next, "making room under the memory limit");
            }
        }
        while (true)
        {
            try
            {
                Device(() =>
                {
                    _engine.Plan(seq, planned);
                    _engine.Reserve(seq, positions);
                    return 0;
                });
                return;
            }
            catch (InvalidOperationException) when (_free.Count > 0)
            {
                if (ShedRestarts() > 0)
                {
                    continue;
                }
                Evict(NextOut(), "making room for a longer prompt");
            }
        }
    }

    /// <summary>A sequence for a new conversation. Without the memory for it, kept sequences leave the
    /// device, least recently used first, before the request fails.</summary>
    private GpuSequence NewSequence(int passes)
    {
        while (true)
        {
            try
            {
                return Device(() => _engine.NewSequence(passes));
            }
            catch (InvalidOperationException) when (_free.Count > 0)
            {
                if (ShedRestarts() > 0)
                {
                    continue;
                }
                Evict(NextOut(), "making room for a new conversation");
            }
        }
    }

    private int MarkFor(int[] prompt) => PromptMark.At(prompt, _turnStart, _resultStart, _replyStart);

    /// <summary>A mark splits the read of a prompt in two, and the short piece costs a pass of its own: a mark
    /// that would save the next call fewer tokens than this is not made.</summary>
    internal static int MarkSpan = 256;

    /// <summary>Where a prompt's state is saved, given how much of it is not read (0: not there): before its
    /// newest message, which an agent may move, and after it. The mark before is left out when it
    /// is close past <paramref name="reused"/> and the one after is made: the state the prompt was read on from, if
    /// any, stands in for it. Never when it is <paramref name="wanted"/>, the end of a system block to be stored.</summary>
    private (int Mark, int Late) MarksFor(int[] prompt, int reused, int wanted)
    {
        int mark = MarkFor(prompt);
        int late = PromptMark.Late(prompt, _turnStart, _resultStart, _replyStart);
        if (late - Math.Max(mark, reused) < MarkSpan)
        {
            late = 0;
        }
        if (late > 0 && mark - reused < MarkSpan && mark != wanted)
        {
            mark = 0;
        }
        return (mark, late);
    }

    /// <summary>A sequence of the prompt's own when it would rewind a kept one no further than the system block and
    /// that one holds more: another conversation's, which shares the block alone and goes on from its later mark. A
    /// short block is read again; a longer one is copied on the device. Null: the kept sequence is to be taken
    /// (it is this conversation's, there is no memory for a copy, or the engine is distributed).</summary>
    private GpuSequence? Beside(GpuSequence kept, int at, int[] prompt)
    {
        if (at == kept.MarkedAt || _engine.IsDistributed || at > PrefixBoundary.At(prompt, _turnStart, _userRole))
        {
            return null;
        }
        GpuSequence? own = null;
        try
        {
            if (at < MarkSpan)
            {
                own = _engine.NewSequence(kept.Passes);
                _engine.SetExactRows(own, ExactFor(prompt), _paging.ExactF16);
                return own;
            }
            Wake(kept, 0);
            _engine.Rewind(kept, earlier: true, keepLater: true);
            own = _engine.Fork(kept, ExactFor(prompt));
            _engine.Mark(own);
            return own;
        }
        catch (Exception e) when (e is InvalidOperationException or InvalidDataException)
        {
            if (own is not null)
            {
                _engine.Release(own);
            }
            return null;
        }
    }

    /// <summary>How many of a new conversation's first positions stay f32 in an NVFP4 cache.</summary>
    private int ExactFor(int[] prompt) => PromptMark.Exact(prompt, _paging.ExactPrefix, _turnStart, _userRole);

    /// <summary>The kept sequence that the prompt can rewind into: it runs the same LoRA beside the weights (or
    /// none, as the reply does), as many passes of a loop and as many experts, one of its marks is short of the prompt's end and the prompt agrees with what it
    /// held up to there. The latest mark wins; of two at one place, the one that is its sequence's last.</summary>
    private (GpuSequence? Seq, int At) Reusable(int[] prompt, bool extended, DeviceLora? lora, int passes, ExpertLimit? limit)
    {
        (GpuSequence? Seq, int At) best = (null, 0);
        foreach (var seq in _free)
        {
            if (seq.Extended != extended || seq.Passes != passes || !ReferenceEquals(GpuEngine.LoraOf(seq), lora) || GpuEngine.ExpertLimitOf(seq) != limit || !_held.TryGetValue(seq, out var held))
            {
                continue;
            }
            foreach (int at in new[] { seq.MarkedAt, seq.EarlierMarkedAt })
            {
                if (at > 0 && at < prompt.Length && held.Length >= at &&
                    (at > best.At || (at == best.At && at == seq.MarkedAt && best.Seq!.MarkedAt != at)) &&
                    held.AsSpan(0, at).SequenceEqual(prompt.AsSpan(0, at)))
                {
                    best = (seq, at);
                }
            }
        }
        return best;
    }

    private void Complete(Job job)
    {
        var kept = job.Seq;
        Release(job);
        if (kept is not null && !job.Partial)
        {
            TellPeers(kept, job.Run.Session);
        }
        job.Done.TrySetResult(job.Run.Result!);
    }

    private void Release(Job job)
    {
        foreach (var a in job.Adapters)
        {
            a.Dispose();
        }
        job.Adapters = Array.Empty<IEntailAdapter>();
        LiveAdapters.Release(job.Held);
        job.Held = Array.Empty<SharedAdapter>();
        if (job.Branches is { Count: > 0 } branches)
        {
            Device(() =>
            {
                branches.Release(_engine);
                return 0;
            });
        }
        if (job.Seq is { } seq)
        {
            job.Seq = null;
            DropExpertHint(seq);
            Interlocked.Decrement(ref s_working);
            if (job.TrainingAtAdmission is { } trainingStart)
            {
                job.Run.Trace?.Training(_trainingTicks - trainingStart);
            }
            Return(seq, job.Context, job.Run.Session, job.Partial);
        }
        ReturnWithout(job);
    }

    /// <summary>A prompt with this many tokens left to read after reuse says so in the log, with how far the
    /// closest kept sequence agreed: a sequence is reused only when the prompt agrees up to its mark, so a client
    /// that rewrites an earlier message, or a kept sequence that has gone, shows here.</summary>
    private const int ReuseMissWorthLogging = 2048;

    /// <summary>A finished reply's sequence: kept for the next requests, or released.</summary>
    private void Return(GpuSequence seq, CopyDraftIndex? context = null, string? session = null, bool partial = false)
    {
        if (PrefixReuse && _held.ContainsKey(seq) && seq.MarkedAt > 0)
        {
            // Kept for the next requests while it fits the GPU budget, without what only
            // generating needs (the verify snapshots: most of a hybrid model's sequence).
            Device(() =>
            {
                _engine.Slim(seq);
                return 0;
            });
            if (context is not null && seq.MarkedAt <= context.Count)
            {
                _copyIndexes[seq] = context;
            }
            _free.Add(seq);
            _usedAt[seq] = DateTime.UtcNow;
            Tag(seq, session, partial);
            TrimToBudget();
            PublishKept();
        }
        else
        {
            _held.Remove(seq);
            Device(() =>
            {
                _engine.Release(seq);
                return 0;
            });
        }
    }

    /// <summary>Releases kept sequences unused for the idle time. At most once a second.</summary>
    private void Housekeep()
    {
        while (_dropped.TryDequeue(out var record))
        {
            DropPages(record);
        }
        long now = Environment.TickCount64;
        if (now - _lastHousekeep < 1000)
        {
            return;
        }
        _lastHousekeep = now;
        TrimToBudget();   // give cached prefixes back as active work takes the device memory
        DropPassed();
        ShareRows();   // BatchScheduler.Blocks.cs
        bool disk = _store is not null && _paging.Pages(closing: false);
        double idle = _paging.IdleFor(disk);
        if (idle <= 0)
        {
            return;
        }
        var cutoff = DateTime.UtcNow - TimeSpan.FromSeconds(idle);
        var bounds = Bounds;
        bool whenShort = _paging.IdleOnlyWhenShort(disk, bounds.Limited);
        foreach (var seq in _free.Where(s => _usedAt[s] < cutoff).ToList())
        {
            if (whenShort && !bounds.Short(GpuEngine.DeviceMemoryAvailable()))
            {
                break;   // nothing else needs the memory: it stays for its next turn
            }
            Evict(seq, whenShort ? "idle, and memory is short" : "idle");
        }
    }

    /// <summary>Releases the least recently used kept sequences until the rest fit the budget:
    /// a hard cap when one is set, and — dynamically — while the device's free memory is below
    /// the reserve active work needs, or the machine's use is over its limit (<see cref="KvBounds"/>). With no hard cap the cache grows into free memory (a
    /// server with room keeps more prompts warm) and gives it back as active work takes it.
    /// The reserve is for active work, so without a limit and with no reply running on any model nothing leaves for
    /// it: a long conversation that fills the device stays for its next turn, which takes the
    /// same memory whether it finds the sequence or reads the conversation again.</summary>
    private void TrimToBudget()
    {
        if (_free.Count == 0)
        {
            return;
        }
        long cap = _paging.GpuBudgetBytes;
        long total = _free.Sum(_engine.DeviceBytes);
        // The dynamic free-memory check is a GPU one; a CPU server keeps to the hard cap and idle.
        bool gpu = CudaShim.Enabled;
        long free = gpu ? GpuEngine.DeviceMemoryAvailable() : long.MaxValue;
        var bounds = Bounds;
        int working = Volatile.Read(ref s_working);
        while (_free.Count > 0 && ((cap > 0 && total > cap) || (gpu && bounds.Leaves(free, total, working))))
        {
            if (ShedRestarts() is var shed and > 0)   // BatchScheduler.Restarts.cs: these before any conversation
            {
                total -= shed;
                free += shed;
                continue;
            }
            var oldest = NextOut();
            long bytes = _engine.DeviceBytes(oldest);
            bool overCap = cap > 0 && total > cap;
            total -= bytes;
            free += bytes;   // released back to the device
            Evict(oldest, overCap ? "over the GPU budget" : bounds.Limited ? "over the memory limit" : "device memory needed for active work");
        }
    }

    /// <summary>Takes a kept sequence out of GPU memory: to disk first when
    /// the model has a disk tier (or keeps its state across restarts and is
    /// <paramref name="closing"/>) and the state is worth loading back.</summary>
    private void Evict(GpuSequence seq, string why, bool page = true, bool closing = false)
    {
        _free.Remove(seq);
        var usedAt = _usedAt.Remove(seq, out var t) ? t : DateTime.UtcNow;
        _held.Remove(seq, out var held);
        _copyIndexes.Remove(seq);
        PublishKept();
        long bytes = _engine.DeviceBytes(seq);
        string where = "released";
        try
        {
            // A sequence that ran a LoRA beside the weights is released, never paged: stored states are the weights' alone.
            if (page && _paging.Pages(closing) && _store is { } store && held is not null && PlainState(seq) &&
                seq.MarkedAt >= _paging.MinPageTokens && held.Length >= seq.MarkedAt)
            {
                var state = new ChunkedBuffer();
                Device(() =>
                {
                    if (seq.EarlierMarkedAt >= _paging.MinPageTokens)
                    {
                        _engine.Rewind(seq, earlier: true);   // one mark is stored: the one a moved message does not spoil
                    }
                    _engine.SaveMark(seq, state);
                    return 0;
                });
                if (store.Put(held[..seq.MarkedAt], state, usedAt, _engine.PagedBytes(state.View())))
                {
                    where = "paged out";
                }
                else
                {
                    DropPages(state);   // a distributed model's pages, not kept
                }
            }
        }
        catch (Exception e)
        {
            _log?.Invoke($"kv: could not page out a sequence: {e.Message}");
        }
        finally
        {
            Device(() =>
            {
                _engine.Release(seq);
                return 0;
            });
            Released++;
        }
        _log?.Invoke($"kv: {where} a sequence ({why}; {seq.MarkedAt} tokens, {bytes / (1024.0 * 1024):F0} MiB of GPU memory); {_free.Count} kept");
    }

    private static double[] Softmax(float[] logits)
    {
        float max = logits.Max();
        var p = new double[logits.Length];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            sum += p[i] = Math.Exp(logits[i] - max);
        }
        for (int i = 0; i < p.Length; i++)
        {
            p[i] /= sum;
        }
        return p;
    }

    /// <summary>Whether the batch thread has stopped (after <see cref="Dispose"/>): only then may the engine be freed.</summary>
    public bool Stopped => !_thread.IsAlive;

    /// <summary>Every kept conversation to disk now, between two of the batch's iterations, each on the disk before the
    /// next is read from the device (so they are never all in host memory). Returns how many the store holds of them.
    /// None for a distributed model: its pages go with the cluster's memberships.</summary>
    internal int SaveKept()
    {
        if (_store is not { } store || _engine.IsDistributed)
        {
            return 0;
        }
        int saved = 0;
        Guest(() => saved = SaveKeptNow(store, "handed to the successor"), share: 1.0);
        return saved;
    }

    private int SaveKeptNow(KvPageStore store, string why)
    {
        long before = store.PagedOut;
        // Oldest first: past the disk budget it is the newest that stay.
        foreach (var seq in _free.OrderBy(s => _usedAt[s]).ToList())
        {
            Evict(seq, why, closing: true);
            store.Flush();
        }
        return (int)(store.PagedOut - before);
    }

    public void Dispose()
    {
        s_live.TryRemove(this, out _);
        _waiting.CompleteAdding();
        if (_thread.Join(TimeSpan.FromSeconds(10)))
        {
            // The batch thread has stopped: what is kept goes to disk, for after a restart. Not a
            // distributed model's: its pages go with the cluster's memberships when it is released.
            // Under the iteration lock: a peer's request may be copying a kept state (it is refused from here on).
            bool alone = _iteration.Wait(TimeSpan.FromSeconds(10));
            try
            {
                if (_store is { } store && !_engine.IsDistributed)
                {
                    SaveKeptNow(store, "shutting down");
                }
                foreach (var seq in _free.ToList())
                {
                    Evict(seq, "shutting down", page: false);
                }
            }
            finally
            {
                if (alone)
                {
                    _iteration.Release();
                }
            }
        }
        _store?.Dispose();
        _prefixes?.Dispose();
        foreach (var r in _retired)
        {
            r.Dispose();
        }
    }
}

/// <summary>New weights were being built over the serving ones when one did not fit its buffer: the engine holds a
/// mix of old and new weights and must be loaded again before it serves. An <see cref="InvalidOperationException"/>,
/// so callers that load the model again after a failed swap do so for this.</summary>
public sealed class WeightsMixedException(string message, Exception inner) : InvalidOperationException(message, inner);

/// <summary>How new weights were put in place: <c>patched</c> (a LoRA change: only <paramref name="Buffers"/> device
/// buffers, <paramref name="Bytes"/> bytes, holding its <paramref name="Tensors"/> changed tensors, rebuilt and copied
/// over), <c>staged</c> (every buffer built beside the old and copied over) or <c>overwritten</c> (every buffer built
/// in place, holding the device for the build). <paramref name="Held"/> is how long the device was held;
/// <paramref name="NotPatched"/> says why a full path ran.</summary>
public sealed record WeightSwap(string Mode, TimeSpan Built, TimeSpan Held, string? NotStaged,
    int Buffers = 0, long Bytes = 0, int Tensors = 0, string? NotPatched = null);

/// <summary>How an embedding container turns hidden states into one vector,
/// from its recorded <c>embedding.pooling</c> facts.</summary>
public sealed record EmbeddingPooling(string Kind, bool L2Normalise)
{
    public static EmbeddingPooling From(JsonElement embedding)
    {
        if (!embedding.TryGetProperty("pooling", out var pooling) || pooling.ValueKind != JsonValueKind.Object)
        {
            throw new ContainerException("the embedding surface records no pooling rule");
        }
        string kind = pooling.TryGetProperty("kind", out var k) ? k.GetString() ?? "" : "";
        if (kind is not ("mean" or "last" or "cls"))
        {
            throw new UnsupportedOperatorException($"embedding pooling '{kind}' is not served (mean, last, cls)");
        }
        bool l2 = pooling.TryGetProperty("l2_normalise", out var n) && n.ValueKind == JsonValueKind.True;
        return new EmbeddingPooling(kind, l2);
    }
}

/// <summary>Embeds text with an embedding container: forward, take every
/// position's post-final-norm hidden state, pool by the recorded rule,
/// optionally L2-normalise. Runs on a decode session (a causal stack) or a
/// bidirectional encoder (nomic-bert).</summary>
public sealed class Embedder : IDisposable
{
    private readonly DecodeSession? _session;
    private readonly NomicBertEncoder? _encoder;
    internal bool Independent => _encoder?.Independent == true;

    /// <summary>Frees the session's device engine.</summary>
    public void Dispose() => _session?.Dispose();

    public HfTokenizer Tokenizer { get; }
    public EmbeddingPooling Pooling { get; }
    public int ContextLength { get; }
    public int Dimensions => _session?.Runtime.Plan.HiddenSize ?? _encoder!.HiddenSize;

    public Embedder(DecodeSession session, HfTokenizer tokenizer, EmbeddingPooling pooling, int contextLength)
    {
        _session = session;
        Tokenizer = tokenizer;
        Pooling = pooling;
        ContextLength = contextLength;
    }

    public Embedder(NomicBertEncoder encoder, HfTokenizer tokenizer, EmbeddingPooling pooling, int contextLength)
    {
        _encoder = encoder;
        Tokenizer = tokenizer;
        Pooling = pooling;
        ContextLength = contextLength;
    }

    /// <summary>Text as HF's <c>tokenizer(text)</c> encodes it (post-processor
    /// template included), truncated to the context.</summary>
    public int[] Encode(string text) => Tokenizer.EncodeForModel(text, ContextLength, out _);

    public void Warm() => Embed(new[] { 0 });

    public float[] Embed(int[] ids)
    {
        if (ids.Length == 0)
        {
            throw new ArgumentException("cannot embed an empty input");
        }
        Tensor2D hidden;
        if (_encoder is not null)
        {
            hidden = _encoder.Forward(ids);
        }
        else
        {
            _session!.Reset();
            hidden = _session.PrefillHiddenStates(ids);
        }
        int h = hidden.Cols;
        var v = new float[h];
        switch (Pooling.Kind)
        {
            case "mean":
                for (int r = 0; r < hidden.Rows; r++)
                {
                    var row = hidden.Row(r);
                    for (int i = 0; i < h; i++)
                    {
                        v[i] += row[i];
                    }
                }
                for (int i = 0; i < h; i++)
                {
                    v[i] /= hidden.Rows;
                }
                break;
            case "last":
                hidden.Row(hidden.Rows - 1).CopyTo(v);
                break;
            case "cls":
                hidden.Row(0).CopyTo(v);
                break;
        }
        if (Pooling.L2Normalise)
        {
            double norm = Math.Sqrt(v.Sum(x => (double)x * x));
            if (norm > 0)
            {
                for (int i = 0; i < h; i++)
                {
                    v[i] = (float)(v[i] / norm);
                }
            }
        }
        return v;
    }
}
