using System.Collections.Concurrent;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;
using Amql.Inference.DynamicAdapters;

namespace Amql.Server;

// ── Dynamic adapters (docs/server.md, "Dynamic adapters"; docs/dynamic-prefix-learning-adapters.md) ──────────
//
// A deployment sends the same system prompt and tools with every request. With dynamic adapters recording, each
// request counts a sighting of its prefix (system prompt and tools, by hash). Once a prefix has been seen
// --dynamic-collect-after times it is collecting: each tool request whose reply ends of its own accord with calls
// its tools' schemas allow is kept as a candidate, under the hash of its prefix and of its scenario (the calls it
// made, by tool and argument shape). By default (--dynamic-candidates memory) the prefix's text and the candidates
// are held in memory only, for limited times, and the disk holds hashes, counts and adapter weights; with disk,
// they are written beside the adapters. An offline bake (amql-cli dynamic-adapters bake) trains a LoRA from them and makes it
// the prefix's active version. Serving, a request on that prefix runs the LoRA beside the weights on its own
// sequence (GpuEngine.LoadLora / SetLora), and its prompt is rendered with the baked tools' schemas left out
// (PrefixShrink); the decode-time tool grammar and the reply's reading still hold calls to the full schemas. A
// small fraction of such requests (the control fraction) is served as before, for fresh candidates of the model
// alone and a comparison. Manually maintained adapters are untouched by any of this.

/// <summary>What the server does with dynamic adapters: nothing, record candidates, record and serve, or record, serve
/// and bake by itself when a prefix's traffic promotes tools its active version does not bake.</summary>
public enum DynamicAdapterMode
{
    Off,
    Record,
    On,
    Auto,
}

/// <summary>The server's dynamic adapter settings (<c>--dynamic-adapters</c> and its companions).</summary>
public sealed record DynamicAdapterSettings
{
    /// <summary>The mode for models that do not set their own (<c>"dynamic_adapters"</c>).</summary>
    public DynamicAdapterMode Mode { get; init; } = DynamicAdapterMode.Off;

    /// <summary>The root over every model's store (<c>--dynamic-adapters-dir</c>): a model's is
    /// <c>&lt;Dir&gt;/&lt;model id&gt;</c>. Null: in the model's container
    /// (<see cref="ModelAdapters"/>).</summary>
    public string? Dir { get; init; }

    /// <summary>Where servers with no model store kept them before they went in the containers: a store there is
    /// copied into the container the first time. Null: not looked for.</summary>
    public string? FormerRoot { get; init; }

    /// <summary>The most bytes of candidates kept per model (<c>--dynamic-candidates-mb</c>).</summary>
    public long CandidateBytes { get; init; } = 256L << 20;

    /// <summary>Where candidates and the prefixes' text are kept (<c>--dynamic-candidates</c>, <c>"dynamic_candidates"</c>
    /// per model): in memory only by default, so nothing a client sent or the model replied is written to disk.</summary>
    public DynamicCandidateStorage Candidates { get; init; } = DynamicCandidateStorage.Memory;

    /// <summary>The requests a prefix is seen in before anything of it is kept beyond its hash and count
    /// (<c>--dynamic-collect-after</c>, <c>"dynamic_collect_after"</c> per model).</summary>
    public int CollectAfter { get; init; } = 20;

    /// <summary>In memory, the minutes a candidate is kept after it was recorded (<c>--dynamic-candidate-minutes</c>).</summary>
    public double CandidateMinutes { get; init; } = 30;

    /// <summary>In memory, the minutes a prefix's text and candidates are kept after its last request
    /// (<c>--dynamic-prefix-minutes</c>).</summary>
    public double PrefixMinutes { get; init; } = 10;

    /// <summary>The fraction of requests that could be adapted that are served as before (<c>--dynamic-control</c>).</summary>
    public double Control { get; init; } = 0.05;

    /// <summary>In auto mode, the candidates a prefix must record since its last bake attempt before the server bakes
    /// it again (<c>--dynamic-bake-after</c>); in memory, as many must be held too.</summary>
    public int BakeAfter { get; init; } = 200;

    /// <summary>The most of the device's time a bake takes while requests are running or waiting
    /// (<c>--dynamic-bake-share</c>, above 0 and at most 1; 1 alternates a training piece with each batch
    /// iteration). Idle, a bake runs back to back.</summary>
    public double BakeShare { get; init; } = 0.2;

    /// <summary>The options of a bake the server starts by itself in auto mode.</summary>
    public DynamicBakeOptions AutoBake { get; init; } = new();

    /// <summary>Where a bake from samples draws its opening user turns (<c>--dynamic-examples</c>, <c>"dynamic_examples"</c>
    /// per model): a Hugging Face dataset (<c>hf://datasets/owner/name</c>) or a local file or folder, streamed; <c>none</c>
    /// uses none. Default Tulu 3's SFT mixture.</summary>
    public string Examples { get; init; } = Amql.Cli.DynamicExampleTurns.DefaultSource;

    /// <summary>DEVELOPMENT ONLY (<c>--dynamic-keep-samples</c>): a folder each bake from samples saves its samples to,
    /// and the only folder a bake may replay a saved set from (<c>"samples_file"</c>). Null, the default, keeps samples in
    /// memory only and replays nothing. Never set on the inference cluster: the samples hold the model's replies.</summary>
    public string? KeepSamples { get; init; }

    /// <summary>The time the in-memory limits go by (UTC); null: the system's. Tests set their own.</summary>
    public Func<DateTime>? Clock { get; init; }
}

/// <summary>
/// One model's dynamic adapters: the store of candidates and versions (<see cref="DynamicAdapterStore"/>), the
/// active versions loaded on the device beside the weights, the plan for each request, and the counts.
/// </summary>
public sealed partial class DynamicAdapterHost : IDisposable
{
    /// <summary>The most LoRAs on the device beside one model's weights at once: the active versions, and those no
    /// longer served that a reply in flight still runs (each is freed once the last such reply has ended).</summary>
    public const int MaxLoaded = 64;

    /// <summary>How often request planning looks for a changed registry.</summary>
    public static readonly TimeSpan RefreshEvery = TimeSpan.FromSeconds(30);

    private readonly ModelHost _model;
    private readonly object _refreshLock = new();
    private volatile Dictionary<string, Loaded> _active = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (string Version, string Error)> _failed = new(StringComparer.Ordinal);
    private readonly List<Loaded> _retiring = [];   // no longer served, on the device until no reply runs them
    private int _loadedEver;
    private bool _capLogged;
    private volatile bool _paused;
    private long _lastRefresh;

    private long _recorded, _adapted, _controls, _saved, _wholeHistory;
    private readonly ConcurrentDictionary<string, long> _skipped = new(StringComparer.Ordinal);

    // The bake running or last run, and in auto mode the candidates each prefix recorded since its last attempt.
    private readonly object _bakeLock = new();
    private DynamicBakeJob? _bake;
    private int _bakes;
    private readonly Dictionary<string, long> _sinceAttempt = new(StringComparer.Ordinal);
    private bool _disposed;
    private readonly ServerSettings? _server;   // for the peers a finished version is sent to

    internal DynamicAdapterHost(ModelHost model, DynamicAdapterMode mode, DynamicAdapterSettings settings, string root, ServerSettings? server = null)
    {
        _model = model;
        _server = server;
        Mode = mode;
        Control = Math.Clamp(settings.Control, 0, 1);
        BakeAfter = Math.Max(1, settings.BakeAfter);
        BakeShare = Math.Clamp(settings.BakeShare, 0.01, 1.0);
        AutoBake = settings.AutoBake;
        ExamplesSource = settings.Examples;
        KeepSamplesDir = settings.KeepSamples;
        Store = new DynamicAdapterStore(root, new DynamicAdapterLimits
        {
            MaxCandidateBytes = Math.Max(1, settings.CandidateBytes),
            Storage = settings.Candidates,
            CollectAfter = Math.Max(1, settings.CollectAfter),
            CandidateLifetime = TimeSpan.FromMinutes(Math.Max(0, settings.CandidateMinutes)),
            PrefixIdle = TimeSpan.FromMinutes(Math.Max(0, settings.PrefixMinutes)),
        }, settings.Clock);
        Log($"dynamic adapters {ModeName(mode)} in {Store.Root}: candidates {CandidatesName(settings.Candidates)}" +
            (Store.InMemory ? $" ({settings.CandidateMinutes:0.#} min each, a prefix's {settings.PrefixMinutes:0.#} min after its last request)" : " (request and reply text on disk)") +
            $", collected from a prefix's request {Store.Limits.CollectAfter}");
        try
        {
            Refresh(asked: true);
        }
        catch (Exception e)
        {
            Log($"dynamic adapters: the registry could not be read ({e.Message}); recording only until a refresh");
        }
    }

    /// <summary>Record only, record and serve, or record, serve and bake by itself.</summary>
    public DynamicAdapterMode Mode { get; }

    /// <summary>Whether the mode serves active versions (on or auto).</summary>
    public bool Serves => Mode is DynamicAdapterMode.On or DynamicAdapterMode.Auto;

    /// <summary>In auto mode, the candidates a prefix records between two bake attempts.</summary>
    public int BakeAfter { get; }

    /// <summary>The most of the device's time a bake takes while requests are running or waiting.</summary>
    public double BakeShare { get; }

    /// <summary>The options of a bake started in auto mode.</summary>
    public DynamicBakeOptions AutoBake { get; }

    /// <summary>The fraction of requests that could be adapted served as before.</summary>
    public double Control { get; }

    /// <summary>The model's store of candidates and adapter versions.</summary>
    public DynamicAdapterStore Store { get; }

    /// <summary>A mode from its name (<c>off</c>, <c>record</c>, <c>on</c>, <c>auto</c>, any case), or null for another.</summary>
    public static DynamicAdapterMode? ModeOf(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        "off" => DynamicAdapterMode.Off,
        "record" => DynamicAdapterMode.Record,
        "on" => DynamicAdapterMode.On,
        "auto" => DynamicAdapterMode.Auto,
        _ => null,
    };

    /// <summary>A candidate storage from its name (<c>memory</c>, <c>disk</c>, any case), or null for another.</summary>
    public static DynamicCandidateStorage? CandidatesOf(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        "memory" => DynamicCandidateStorage.Memory,
        "disk" => DynamicCandidateStorage.Disk,
        _ => null,
    };

    /// <summary>A candidate storage's name.</summary>
    public static string CandidatesName(DynamicCandidateStorage storage) => storage == DynamicCandidateStorage.Disk ? "disk" : "memory";

    /// <summary>A mode's name.</summary>
    public static string ModeName(DynamicAdapterMode mode) => mode switch
    {
        DynamicAdapterMode.Record => "record",
        DynamicAdapterMode.On => "on",
        DynamicAdapterMode.Auto => "auto",
        _ => "off",
    };

    /// <summary>
    /// A model's store root: <c>&lt;--dynamic-adapters-dir&gt;/&lt;id&gt;</c>, else
    /// <c>&lt;container&gt;/adapters/models/&lt;id&gt;/dynamic-adapters</c>, beside the adapters it was given
    /// (the model id made safe as a folder name in each).
    /// </summary>
    public static string RootFor(ServerSettings settings, string id, string container) =>
        settings.DynamicAdapters.Dir is { } dir
            ? Path.Combine(Path.GetFullPath(dir), AdapterRoutes.Safe(id))
            : Path.Combine(ModelAdapters.Root(container, id), DynamicAdapterStore.Folder);

    /// <summary>
    /// <see cref="RootFor"/>, after a store an earlier version kept elsewhere (<c>&lt;model store&gt;/.adapters/&lt;id&gt;</c>,
    /// or <see cref="DynamicAdapterSettings.FormerRoot"/>) is copied there, when there is none yet. Copied, not moved:
    /// going back to that version finds its own. One that cannot be copied is used where it is.
    /// </summary>
    internal static string OpenRoot(ServerSettings settings, string id, string container)
    {
        string root = RootFor(settings, id, container);
        if (settings.DynamicAdapters.Dir is not null || Directory.Exists(root))
        {
            return root;
        }
        string safe = AdapterRoutes.Safe(id);
        string? former = new[]
        {
            settings.ModelStore is { } store ? Path.Combine(store, AdapterRoutes.FormerFolder, safe, DynamicAdapterStore.Folder) : null,
            settings.DynamicAdapters.FormerRoot is { } f ? Path.Combine(f, safe) : null,
        }.FirstOrDefault(d => d is not null && File.Exists(Path.Combine(d, DynamicAdapterStore.RegistryFile)));
        if (former is null)
        {
            return root;
        }
        string partial = root + ".partial";
        try
        {
            if (Directory.Exists(partial))
            {
                Directory.Delete(partial, recursive: true);
            }
            foreach (string file in Directory.EnumerateFiles(former, "*", SearchOption.AllDirectories))
            {
                string to = Path.Combine(partial, Path.GetRelativePath(former, file));
                Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                File.Copy(file, to);
            }
            Directory.Move(partial, root);
            ServerApp.Log($"{id}: dynamic adapters copied from {former} into the container ({root}); the old folder is no longer used and can be deleted");
            return root;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            ServerApp.Log($"{id}: dynamic adapters stay in {former}: they could not be copied into the container ({e.Message})");
            return former;
        }
    }

    /// <summary>Why the model serves no dynamic adapter now (it records only), or null when it serves them.</summary>
    public string? ServingRefusal =>
        !Serves ? "the mode is record: candidates are recorded and nothing is served"
        : LoadRefusal is { } why ? why
        : _paused ? "paused: the weights changed since the adapters were baked (a refresh serves them again)"
        : null;

    // Why no LoRA can be loaded beside this model's weights, or null.
    private string? LoadRefusal =>
        _model.Generator?.Batch is not { } batch
            ? $"requests run one at a time ({_model.Generator?.BatchRefusal ?? "no chat model"}): a LoRA beside the weights runs on the batch scheduler"
            : batch.Engine.RowLoraRefusal;

    /// <summary>
    /// Re-reads the registry and reconciles the device with it: each prefix's active version not loaded yet is
    /// read, checked against the model's weights and loaded beside them in a device turn; a prefix with no active
    /// version is no longer served. A version that fails to load is logged and its prefix served unadapted (it is
    /// not tried again until its version changes). <paramref name="asked"/> (the refresh route, or creation) also
    /// ends a pause after a weight change, as a changed registry does.
    /// </summary>
    public void Refresh(bool asked)
    {
        lock (_refreshLock)
        {
            bool changed = Store.Refresh();
            Interlocked.Exchange(ref _lastRefresh, Environment.TickCount64);
            if (asked || changed)
            {
                if (_paused)
                {
                    Log("dynamic adapters: serving again after the weights changed");
                }
                _paused = false;
            }
            if (!Serves || LoadRefusal is not null)
            {
                return;
            }
            var current = _active;
            var next = new Dictionary<string, Loaded>(StringComparer.Ordinal);
            int retiring;
            lock (_retiring)
            {
                retiring = _retiring.Count;
            }
            foreach (var entry in Store.ActiveAdapters())
            {
                if (current.TryGetValue(entry.PrefixHash, out var have) && have.Entry.Version == entry.Version && have.Entry.Dir == entry.Dir)
                {
                    next[entry.PrefixHash] = have;
                    continue;
                }
                if (_failed.TryGetValue(entry.PrefixHash, out var failed) && failed.Version == entry.Version)
                {
                    continue;
                }
                if (next.Count + retiring >= MaxLoaded)
                {
                    if (!_capLogged)
                    {
                        _capLogged = true;
                        Log($"dynamic adapters: {MaxLoaded} LoRAs are on the device beside the weights; no more are loaded until some are freed");
                    }
                    continue;
                }
                try
                {
                    next[entry.PrefixHash] = Load(entry);
                    _failed.Remove(entry.PrefixHash);
                    Log($"dynamic adapters: prefix {entry.PrefixHash} serves {entry.Version} (baked: {string.Join(", ", Store.InMemory ? BakedTools.Tokens(entry.PrefixHash, entry.BakedTools) : entry.BakedTools)})");
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    _failed[entry.PrefixHash] = (entry.Version, e.Message);
                    Log($"dynamic adapters: prefix {entry.PrefixHash} {entry.Version} was not loaded, served without it: {e.Message}");
                }
            }
            foreach (var gone in current.Keys.Where(k => !next.ContainsKey(k)))
            {
                Log($"dynamic adapters: prefix {gone} is no longer adapted");
            }
            _active = next;
            // A version no longer served (deactivated, rolled back, replaced, purged) leaves the device once no reply
            // runs it: a request planned from here on does not take it.
            foreach (var old in current.Values.Where(l => !next.Values.Contains(l)))
            {
                old.Retire();
                lock (_retiring)
                {
                    _retiring.Add(old);
                }
            }
            if (next.Count + retiring < MaxLoaded)
            {
                _capLogged = false;
            }
        }
        if (asked)
        {
            FreeUnused();
        }
        else
        {
            FreeUnusedLater();
        }
    }

    /// <summary>
    /// Frees from the device each LoRA no longer served that no reply runs now, between two of the batch's
    /// iterations (the kept sequences that ran it are released with it). One a reply still runs is freed when that
    /// reply ends. Returns how many were freed.
    /// </summary>
    internal int FreeUnused()
    {
        List<Loaded> due;
        lock (_retiring)
        {
            due = _retiring.Where(l => l.Unused).ToList();
        }
        if (due.Count == 0)
        {
            return 0;
        }
        var batch = _model.Generator?.Batch;
        int freed = 0;
        foreach (var l in due)
        {
            bool done;
            try
            {
                done = batch is null || batch.UnloadLora(l.Lora);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                Log($"dynamic adapters: {l.Lora.Name} could not be freed yet: {e.Message}");
                continue;
            }
            if (done)
            {
                bool removed;
                lock (_retiring)
                {
                    removed = _retiring.Remove(l);
                }
                if (removed)
                {
                    freed++;
                    Log($"dynamic adapters: {l.Lora.Name} freed from the device");
                }
            }
        }
        return freed;
    }

    // On a thread of its own, one at a time. A LoRA that a reply which has not given its sequence back yet still runs
    // (its request went before the reply ended) is asked again each second, for as long as FreeRetries allows.
    private void FreeUnusedLater()
    {
        if (!AnyUnused() || Interlocked.CompareExchange(ref _freeing, 1, 0) != 0)
        {
            return;
        }
        _ = Task.Run(async () =>
        {
            bool exhausted = false;
            for (int attempt = 0; ; attempt++)
            {
                if (attempt > 0)
                {
                    await Task.Delay(TimeSpan.FromSeconds(1));
                }
                try
                {
                    FreeUnused();
                }
                catch (Exception e)
                {
                    Log($"dynamic adapters: freeing unused LoRAs failed: {e.Message}");
                }
                if (!AnyUnused())
                {
                    break;
                }
                if (attempt >= FreeRetries)
                {
                    exhausted = true;
                    break;
                }
            }
            Volatile.Write(ref _freeing, 0);
            if (!exhausted)
            {
                FreeUnusedLater();   // one retired while this one was ending
            }
        });
    }

    private bool AnyUnused()
    {
        lock (_retiring)
        {
            return _retiring.Any(l => l.Unused);
        }
    }

    // The seconds a LoRA no longer served that no request runs may wait for a reply's sequence before it is left
    // for the next request or refresh to free.
    private const int FreeRetries = 600;
    private int _freeing;

    // A request that ran a version has ended: a version no longer served is freed once its last such request has.
    internal void Released(Loaded loaded)
    {
        if (loaded.Release())
        {
            FreeUnusedLater();
        }
    }

    /// <summary>The longest a purge waits for a bake of its prefix to stop once cancelled.</summary>
    public static readonly TimeSpan PurgeBakeWait = TimeSpan.FromSeconds(60);

    /// <summary>
    /// Removes everything of a prefix (<c>DELETE …/dynamic-adapters/{prefix}?purge=true</c>): a bake that trains it is
    /// cancelled and waited for first (it reads the candidates and would register a version after the purge; a 409
    /// <see cref="ApiException"/> when it has not stopped within <see cref="PurgeBakeWait"/>); then the store forgets
    /// every version, its folders, the candidates, text and counts (<see cref="DynamicAdapterStore.Purge"/>); the
    /// prefix is no longer served, and its LoRAs leave the device at once, or for one a request in flight runs,
    /// when the last such request ends. Returns the answer's <c>changed</c> object; <c>existed</c> is false when
    /// nothing of the prefix was held.
    /// </summary>
    internal async Task<JsonObject> PurgeAsync(string prefixHash)
    {
        DynamicBakeJob? bake;
        lock (_bakeLock)
        {
            bake = _bake is { Running: true } b && b.Prefixes.Contains(prefixHash, StringComparer.Ordinal) ? b : null;
        }
        string? cancelled = null;
        if (bake is not null)
        {
            bake.Cancel($"prefix {prefixHash} is being purged");
            Log($"dynamic bake {bake.Id} cancelled: prefix {prefixHash} is being purged");
            try
            {
                await bake.Done.WaitAsync(PurgeBakeWait);
            }
            catch (TimeoutException)
            {
                throw new ApiException(409, $"bake {bake.Id} of prefix {prefixHash} was cancelled but has not stopped yet; purge again once it has",
                    code: "dynamic_bake_stopping", param: "prefix");
            }
            cancelled = bake.Id;
        }
        var report = await Task.Run(() => Store.Purge(prefixHash));
        lock (_bakeLock)
        {
            _sinceAttempt.Remove(prefixHash);
        }
        lock (_refreshLock)
        {
            _failed.Remove(prefixHash);
        }
        bool wasLoaded = _active.ContainsKey(prefixHash);
        await Task.Run(() => Refresh(asked: true));
        int waiting;
        lock (_retiring)
        {
            waiting = _retiring.Where(l => l.Entry.PrefixHash == prefixHash).Sum(l => l.Running);
        }
        bool existed = report.Existed || wasLoaded || cancelled is not null;
        Log($"dynamic adapters: prefix {prefixHash} purged: " + (existed
            ? $"{report.Versions} version(s){(report.WasActive ? ", the active one included" : "")}, " +
              (report.Candidates ? "its candidates and counts, " : "") + (cancelled is null ? "" : $"bake {cancelled} cancelled, ") +
              (waiting > 0 ? $"its LoRA freed once {waiting} request(s) in flight end" : "nothing of it left on the device")
            : "nothing of it was held"));
        return new JsonObject
        {
            ["prefix"] = prefixHash,
            ["purged"] = true,
            ["existed"] = existed,
            ["versions_removed"] = report.Versions,
            ["was_active"] = report.WasActive,
            ["candidates_deleted"] = report.Candidates,
            ["bake_cancelled"] = cancelled,
            ["unloading"] = waiting,
            ["purged_at"] = Store.PurgedAt(prefixHash)?.ToString("o", CultureInfo.InvariantCulture),
        };
    }

    /// <summary>The dynamic LoRAs on the device now: the active versions loaded, and of them and beside them, those no
    /// longer served that a reply in flight still runs.</summary>
    public (int Loaded, int Unloading) OnDevice
    {
        get
        {
            lock (_retiring)
            {
                return (_active.Count + _retiring.Count, _retiring.Count);
            }
        }
    }

    private Loaded Load(DynamicAdapterEntry entry)
    {
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        var lora = LoraAdapter.Load(entry.Dir, $"dynamic-{entry.PrefixHash}-{entry.Version}");
        var store = _model.WeightStore ?? throw new InvalidOperationException("the model has no stored weights to check the LoRA against");
        lora.ValidateAgainst(store);
        var engine = _model.Generator!.Batch!.Engine;
        // In a device turn: the batch thread steps only between turns, so it never sees the list half changed.
        var device = ModelHost.DeviceTurns.Run(() => engine.LoadLora(lora.Name, lora.Targets, 1.0));
        ServerStats.Current?.AdapterLoaded(System.Diagnostics.Stopwatch.GetTimestamp() - started);
        _loadedEver++;
        return new Loaded(entry, device);
    }

    /// <summary>The weights were replaced (a container update or a LoRA merged in): the baked adapters were trained
    /// over the old ones, so none is served until a refresh or a changed registry. Nothing is unloaded.</summary>
    public void WeightsChanged()
    {
        if (Serves && !_paused)
        {
            _paused = true;
            Log("dynamic adapters paused: the weights changed");
        }
        // A bake trains over the weights it was lent: the new ones are not those.
        CancelBake("the weights changed");
    }

    /// <summary>
    /// The plan for a tool request (the caller has checked it is one a dynamic adapter may serve: tools, no forced
    /// call, no output format, no prefill, contrast, vote or image): its prefix, counted as a sighting (and whether
    /// it is collected), and the active version it runs unless it was drawn as a control, with the tools its prompt
    /// renders (the baked ones, resolved by hash against the request's own, shrunk). <paramref name="messages"/> are
    /// as the template renders them. <paramref name="self"/> is where this server answers its own requests (a bake from
    /// samples sends them there); <paramref name="sample"/> is a request's <see cref="SampleField"/>, which marks one of
    /// those: it is not counted, never adapted, and its reply goes to its bake, not the store.
    /// </summary>
    internal DynamicTurn Plan(IReadOnlyList<ChatMessage> messages, IReadOnlyList<JsonElement> tools, bool thinking,
        IReadOnlyDictionary<string, JsonElement> variables, int stopStrings, string? affinity = null, string? self = null, string? sample = null)
    {
        if (Environment.TickCount64 - Interlocked.Read(ref _lastRefresh) > RefreshEvery.TotalMilliseconds)
        {
            try
            {
                Refresh(asked: false);
            }
            catch (Exception e)
            {
                Interlocked.Exchange(ref _lastRefresh, Environment.TickCount64);
                Log($"dynamic adapters: the registry could not be read ({e.Message})");
            }
        }
        string system = messages.Count > 0 && messages[0].Role == "system" ? messages[0].Content : "";
        var toolArray = new JsonArray(tools.Select(t => JsonNode.Parse(t.GetRawText())).ToArray());
        var prefix = ScenarioHash.Prefix(system, toolArray);
        if (sample is not null && OwnSample(sample, prefix.Hash, out var sink))
        {
            // One of this server's own sample requests: never counted or adapted; with no running bake to take its
            // reply (it ended, or the prefix differs), not collected either.
            return new DynamicTurn(this, prefix, toolArray, messages.ToList(), thinking, variables, null, null, false, stopStrings, sink is not null)
            {
                Sink = sink, Sampling = true,
            };
        }
        if (self is not null)
        {
            _self = self;
        }
        bool collect = Store.Sighted(prefix);
        if (collect)
        {
            MaybeSample(prefix, thinking, variables);
        }
        Loaded? adapter = null;
        IReadOnlyList<JsonElement>? renderTools = null;
        bool control = false;
        if (ServingRefusal is null && _active.TryGetValue(prefix.Hash, out var loaded))
        {
            if (IsControl(Control, prefix.Hash, affinity))
            {
                control = true;
                Interlocked.Increment(ref _controls);
            }
            // A version of the whole prompt was trained on conversations up to a depth: a request deeper than that is
            // served in full, as before.
            else if (loaded.Whole && !WholeShape(messages, loaded.MaxTurns))
            {
                Interlocked.Increment(ref _wholeHistory);
            }
            // A version being taken off the device as this request was planned: the request is served without it.
            else if (loaded.TryAcquire())
            {
                adapter = loaded;
                renderTools = loaded.Whole ? [] : Loaded.Shrink(prefix, loaded.Entry);
                Interlocked.Increment(ref _adapted);
            }
        }
        return new DynamicTurn(this, prefix, toolArray, messages.ToList(), thinking, variables, adapter, renderTools, control, stopStrings, collect);
    }

    /// <summary>The assistant turns a request holds: 0 for a first turn.</summary>
    internal static int Turns(IReadOnlyList<ChatMessage> messages) => messages.Count(m => m.Role == "assistant");

    /// <summary>Whether a request has the shape a whole version was trained on: after its leading system message, a
    /// user message first, no other system message, user and assistant turns that alternate (tool results after an
    /// assistant turn), ending in a user message or tool results, at most <paramref name="maxTurns"/> assistant turns.</summary>
    internal static bool WholeShape(IReadOnlyList<ChatMessage> messages, int maxTurns)
    {
        int start = messages.Count > 0 && messages[0].Role == "system" ? 1 : 0;
        if (messages.Count <= start || messages[start].Role != "user" || Turns(messages) > maxTurns)
        {
            return false;
        }
        for (int i = start + 1; i < messages.Count; i++)
        {
            string prev = messages[i - 1].Role, role = messages[i].Role;
            bool ok = role switch
            {
                "assistant" => prev is "user" or "tool",
                "user" => prev == "assistant",
                "tool" => prev is "assistant" or "tool",
                _ => false,
            };
            if (!ok)
            {
                return false;
            }
        }
        return messages[^1].Role is "user" or "tool";
    }

    // Stable across replicas, restarts and promotions of the same prefix. No session identifier is retained.
    internal static bool IsControl(double fraction, string prefix, string? affinity)
    {
        if (fraction <= 0) return false;
        if (fraction >= 1) return true;
        if (string.IsNullOrWhiteSpace(affinity)) return Random.Shared.NextDouble() < fraction;
        byte[] digest = System.Security.Cryptography.SHA256.HashData(
            System.Text.Encoding.UTF8.GetBytes($"amql-control-v1\n{prefix}\n{affinity.Trim()}"));
        ulong bucket = System.Buffers.Binary.BinaryPrimitives.ReadUInt64BigEndian(digest) >> 11;
        return bucket < fraction * (1UL << 53);
    }

    internal void Recorded(DynamicPrefix prefix, DynamicCandidate candidate)
    {
        if (!Store.Record(prefix, candidate))
        {
            Skipped("not_collecting");
            return;
        }
        Interlocked.Increment(ref _recorded);
        // Auto mode bakes from samples of the prompt, never from clients' turns; the bake from held candidates is
        // the old trigger, kept for tests and for a server told to (SampleBakes off).
        if (Mode == DynamicAdapterMode.Auto && !SampleBakes)
        {
            AutoBakeIfDue(prefix.Hash);
        }
    }

    internal void Skipped(string reason) => _skipped.AddOrUpdate(reason, 1, (_, n) => n + 1);

    internal void Saved(int tokens) => Interlocked.Add(ref _saved, tokens);

    /// <summary>The state for <c>GET /v1/models/{id}/dynamic-adapters</c>.</summary>
    public JsonObject Status()
    {
        var limits = Store.Limits;
        var active = _active;
        var onDevice = OnDevice;
        var registry = Store.ActiveAdapters().ToDictionary(e => e.PrefixHash, StringComparer.Ordinal);
        bool redact = Store.InMemory;
        var hashes = Store.Prefixes().Concat(Store.CountedPrefixes()).Concat(registry.Keys).Distinct().Order(StringComparer.Ordinal).ToList();
        var prefixes = new JsonArray();
        foreach (string hash in hashes)
        {
            var known = redact ? null : Store.ReadPrefix(hash);
            var counts = Store.Counts(hash);
            JsonObject? activeJson = null;
            if (registry.TryGetValue(hash, out var entry))
            {
                var (bakedNames, bakedHashes) = BakedTools.ToJson(hash, entry.BakedTools);
                activeJson = new JsonObject
                {
                    ["version"] = entry.Version,
                    ["baked_tools"] = bakedNames,
                    ["baked_tool_hashes"] = bakedHashes,
                    ["loaded"] = active.TryGetValue(hash, out var l) && l.Entry.Version == entry.Version,
                    ["saved_tokens"] = active.TryGetValue(hash, out var s) && s.SavedTokens >= 0 ? s.SavedTokens : null,
                    ["error"] = _failed.TryGetValue(hash, out var f) && f.Version == entry.Version ? f.Error : null,
                    ["info"] = entry.Info?.DeepClone(),
                };
            }
            prefixes.Add(new JsonObject
            {
                ["hash"] = hash,
                ["seen"] = counts?.Seen,
                ["last_seen"] = counts is null || counts.LastSeen == DateTime.MinValue ? null : counts.LastSeen.ToString("o", CultureInfo.InvariantCulture),
                ["collecting"] = counts?.Collecting ?? false,
                ["text_held"] = redact ? counts?.TextHeld ?? false : known is not null,
                ["candidates_held"] = redact ? counts?.Held ?? 0 : null,
                ["system_chars"] = known?.System.Length,
                ["tools"] = known is null ? null : new JsonArray(known.ToolNames.Select(n => (JsonNode?)n).ToArray()),
                ["active"] = activeJson,
                ["since_bake_attempt"] = SinceAttempt(hash),
                ["versions"] = new JsonArray(Store.Versions(hash).Select(v => (JsonNode?)new JsonObject
                {
                    ["version"] = v.Version,
                    ["state"] = v.State,
                    ["tools"] = BakedTools.ToJson(hash, v.Tools).Names,
                    ["tool_hashes"] = BakedTools.ToJson(hash, v.Tools).Hashes,
                    ["at"] = v.At.ToString("o", CultureInfo.InvariantCulture),
                    ["reason"] = v.Reason,
                    ["sha256"] = DynamicAdapterPeers.Sha256(v.Dir),
                    ["gate"] = v.Info?["gate"]?.DeepClone(),
                    ["forced"] = v.Info?["forced"]?.DeepClone(),
                }).ToArray()),
                ["scenarios"] = new JsonArray(Store.Scenarios(hash).Select(sc => (JsonNode?)new JsonObject
                {
                    ["hash"] = sc.Hash,
                    ["label"] = redact ? null : sc.Label,
                    ["seen"] = sc.Seen,
                    ["stored"] = sc.Stored,
                    ["last_seen"] = sc.LastSeen == DateTime.MinValue ? null : sc.LastSeen.ToString("o", CultureInfo.InvariantCulture),
                }).ToArray()),
            });
        }
        return new JsonObject
        {
            ["model"] = _model.Id,
            ["mode"] = ModeName(Mode),
            ["serving"] = ServingRefusal is null,
            ["serving_refusal"] = ServingRefusal,
            ["root"] = Store.Root,
            ["candidates"] = CandidatesName(Store.Storage),
            ["candidate_bytes"] = Store.CandidateBytes,
            ["control"] = Control,
            ["limits"] = new JsonObject
            {
                ["max_candidate_bytes"] = limits.MaxCandidateBytes,
                ["max_per_scenario"] = limits.MaxPerScenario,
                ["max_scenarios_per_prefix"] = limits.MaxScenariosPerPrefix,
                ["max_prefixes"] = limits.MaxPrefixes,
                ["keep_versions"] = limits.KeepVersions,
                ["collect_after"] = limits.CollectAfter,
                ["candidate_minutes"] = redact ? limits.CandidateLifetime.TotalMinutes : null,
                ["prefix_minutes"] = redact ? limits.PrefixIdle.TotalMinutes : null,
                ["max_loaded"] = MaxLoaded,
            },
            ["stats"] = new JsonObject
            {
                ["recorded"] = Interlocked.Read(ref _recorded),
                ["skipped"] = new JsonObject(_skipped.OrderBy(k => k.Key, StringComparer.Ordinal)
                    .Select(k => KeyValuePair.Create(k.Key, (JsonNode?)k.Value))),
                ["adapted"] = Interlocked.Read(ref _adapted),
                ["control"] = Interlocked.Read(ref _controls),
                ["whole_too_deep"] = Interlocked.Read(ref _wholeHistory),
                ["saved_tokens"] = Interlocked.Read(ref _saved),
                ["loaded_loras"] = onDevice.Loaded,
                ["unloading_loras"] = onDevice.Unloading,
                ["loaded_since_load"] = _loadedEver,
            },
            ["prefixes"] = prefixes,
            // Purged prefixes with no version since (a peer's version made before the purge is refused: DynamicAdapterPeers).
            ["purged"] = new JsonArray(Store.Purged().Select(x => (JsonNode?)new JsonObject
            {
                ["hash"] = x.Prefix,
                ["at"] = x.At.ToString("o", CultureInfo.InvariantCulture),
            }).ToArray()),
            ["bake"] = BakeSummary(),
        };
    }

    private void Log(string line) => ServerApp.Log($"{_model.Id}: {line}");

    /// <summary>Cancels a running bake and waits for it to give its engine back (its LoRA and sequence freed), then
    /// closes the store's open candidate files. The LoRAs on the device go with the engine.</summary>
    public void Dispose()
    {
        DynamicBakeJob? running;
        lock (_bakeLock)
        {
            _disposed = true;
            running = _bake is { Running: true } b ? b : null;
        }
        if (running is not null)
        {
            running.Cancel("the model is being unloaded");
            if (!running.Done.Wait(TimeSpan.FromMinutes(2)))
            {
                Log($"dynamic bake {running.Id} did not stop within two minutes of being cancelled; unloading anyway");
            }
        }
        Store.Dispose();
    }

    /// <summary>An active version loaded beside the weights: its entry, its LoRA on the device, and the prompt tokens
    /// its shrunk tools save (-1 until a request has measured it). It keeps none of its prefix's text. It counts the
    /// requests that run it, from their plan to their end; once it is no longer served (retired) and none does, its
    /// LoRA may be freed.</summary>
    internal sealed class Loaded(DynamicAdapterEntry entry, DeviceLora lora)
    {
        private int _saved = -1;
        private readonly object _users = new();
        private int _running;
        private bool _retired;

        /// <summary>Counts a request that runs it; false when it is no longer served.</summary>
        public bool TryAcquire()
        {
            lock (_users)
            {
                if (_retired)
                {
                    return false;
                }
                _running++;
                return true;
            }
        }

        /// <summary>A request that ran it has ended; true when it is no longer served and none runs it now.</summary>
        public bool Release()
        {
            lock (_users)
            {
                _running = Math.Max(0, _running - 1);
                return _retired && _running == 0;
            }
        }

        /// <summary>No request planned from now on takes it.</summary>
        public void Retire()
        {
            lock (_users)
            {
                _retired = true;
            }
        }

        /// <summary>Whether it is no longer served and no request runs it.</summary>
        public bool Unused
        {
            get
            {
                lock (_users)
                {
                    return _retired && _running == 0;
                }
            }
        }

        /// <summary>The requests running it now.</summary>
        public int Running
        {
            get
            {
                lock (_users)
                {
                    return _running;
                }
            }
        }

        public DynamicAdapterEntry Entry { get; } = entry;

        public DeviceLora Lora { get; } = lora;

        public int SavedTokens => Volatile.Read(ref _saved);

        /// <summary>The tools a request on the version's prefix renders with: its own, the baked ones (named, or matched by
        /// the hash of their names) shrunk.</summary>
        public static IReadOnlyList<JsonElement> Shrink(DynamicPrefix prefix, DynamicAdapterEntry entry) =>
            PrefixShrink.Tools(prefix.Tools, BakedTools.Names(prefix, entry.BakedTools)).Select(t => JsonSerializer.SerializeToElement(t)).ToList();

        /// <summary>Whether the version carries its whole prefix (<see cref="BakedTools.WholePrefix"/>): a request on it is
        /// rendered with neither the system prompt nor any tool.</summary>
        public bool Whole => BakedTools.IsWhole(Entry.PrefixHash, Entry.BakedTools);

        /// <summary>For a version of the whole prompt: the most assistant turns a request may hold to be served by it, the
        /// deepest it was trained on (<c>info.max_turns</c>; 0, first turns only, when it does not say).</summary>
        public int MaxTurns => Entry.Info?["max_turns"] is JsonValue v && v.TryGetValue(out int n) ? Math.Max(0, n) : 0;

        public void Measured(int saved) => Interlocked.CompareExchange(ref _saved, saved, -1);
    }
}

/// <summary>
/// One request's part in the dynamic adapters: its prefix, the version it runs (null: none) or whether it was a
/// control, and, once its reply has ended, the candidate it records.
/// </summary>
public sealed class DynamicTurn : IDisposable
{
    private readonly DynamicAdapterHost _host;
    private readonly JsonArray _tools;
    private readonly List<ChatMessage> _messages;
    private readonly bool _thinking;
    private readonly IReadOnlyDictionary<string, JsonElement> _variables;
    private readonly DynamicAdapterHost.Loaded? _adapter;
    private readonly int _stopStrings;
    private int _disposed;

    internal DynamicTurn(DynamicAdapterHost host, DynamicPrefix prefix, JsonArray tools, List<ChatMessage> messages, bool thinking,
        IReadOnlyDictionary<string, JsonElement> variables, DynamicAdapterHost.Loaded? adapter, IReadOnlyList<JsonElement>? renderTools,
        bool control, int stopStrings, bool collect)
    {
        RenderTools = renderTools;
        Collect = collect;
        _host = host;
        Prefix = prefix;
        _tools = tools;
        _messages = messages;
        _thinking = thinking;
        _variables = variables;
        _adapter = adapter;
        Control = control;
        _stopStrings = stopStrings;
    }

    /// <summary>The request's canonical prefix.</summary>
    public DynamicPrefix Prefix { get; }

    /// <summary>The bake from samples this request was sent by, which takes its reply; null for a client's request.</summary>
    internal DynamicSampleSink? Sink { get; init; }

    /// <summary>Whether it is one of this server's own sample requests (its bake may have ended): it stays here.</summary>
    internal bool Sampling { get; init; }

    /// <summary>Whether it was drawn to be served as before though an adapter was active for its prefix.</summary>
    public bool Control { get; }

    /// <summary>Whether it runs a dynamic adapter.</summary>
    public bool Adapted => _adapter is not null;

    /// <summary>The version it runs, or null.</summary>
    public string? Version => _adapter?.Entry.Version;

    /// <summary>The LoRA it runs beside the weights, or null.</summary>
    public DeviceLora? Lora => _adapter?.Lora;

    /// <summary>The tools its prompt is rendered with when adapted (the baked ones shrunk, in canonical order; none when the
    /// version carries the whole prefix), else null.</summary>
    public IReadOnlyList<JsonElement>? RenderTools { get; }

    /// <summary>Whether it runs a version that carries the whole prefix: its prompt is rendered without the system prompt
    /// and without tools (<see cref="Render"/>); the call grammar and the reply's reading still use the full tools.</summary>
    public bool Whole => _adapter?.Whole == true;

    /// <summary>
    /// The messages and tools its prompt is rendered with: as they came when not adapted; with the baked tools shrunk
    /// when adapted; with the leading system message left out and no tools when the version carries the whole prefix
    /// (the same render the bake trained it on: <c>DynamicPrompts.Render</c>).
    /// </summary>
    public (IReadOnlyList<ChatMessage> Messages, IReadOnlyList<JsonElement>? Tools) Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<JsonElement>? tools) =>
        Whole ? (messages.Count > 0 && messages[0].Role == "system" ? messages.Skip(1).ToList() : messages, null)
            : (messages, RenderTools ?? tools);

    /// <summary>Whether its prefix is collecting, so its reply may be recorded as a candidate.</summary>
    public bool Collect { get; }

    /// <summary>The tokens the full prompt would have had (the prompt's own when not adapted), once known.</summary>
    public int? FullPromptTokens { get; private set; }

    /// <summary>The prompt tokens the shrunk tools saved this request (0 when not adapted).</summary>
    public int SavedTokens { get; private set; }

    /// <summary>The request has ended (answered, failed or cancelled): the version it ran may be freed once no other
    /// request runs it. Once only; the reply's sequence has been given back before.</summary>
    public void Dispose()
    {
        if (_adapter is { } a && Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _host.Released(a);
        }
    }

    /// <summary>
    /// The prompt's length as rendered. An adapted request's saving is measured on the first request of its
    /// version, from <paramref name="fullTokens"/> (the same request rendered with every schema), and is the same
    /// for every request of its prefix after.
    /// </summary>
    internal void Measured(int promptTokens, Func<int> fullTokens)
    {
        if (_adapter is { } a)
        {
            if (a.SavedTokens < 0)
            {
                a.Measured(fullTokens() - promptTokens);
            }
            SavedTokens = Math.Max(0, a.SavedTokens);
            _host.Saved(SavedTokens);
        }
        FullPromptTokens = promptTokens + SavedTokens;
    }

    /// <summary>The <c>dynamic_adapter</c> object of a response, when adapted.</summary>
    public JsonObject? ResponseNote() => _adapter is { } a
        ? new JsonObject { ["prefix"] = Prefix.Hash, ["version"] = a.Entry.Version }
        : null;

    /// <summary>
    /// After the reply: records it as a candidate when it ended of its own accord (a stop token or its calls),
    /// was not generated again by an agent rule, cancelled or stopped by the loop guard or a stop string, and
    /// every call it made is one its tool's schema allows (<see cref="ToolCallCheck"/>); else counts why not.
    /// Never throws.
    /// </summary>
    internal void Finished(GenerationResult result, ReplyParser reply, bool redone, bool cancelled)
    {
        try
        {
            if (!Collect)
            {
                _host.Skipped("not_collecting");
                return;
            }
            if (Sink is not null)
            {
                Sink.Answer();
            }
            string finish = reply.ToolCalls.Count > 0 ? "tool_calls" : result.FinishReason;
            string? skip = redone ? "redone"
                : cancelled || finish == "cancelled" ? "cancelled"
                : result.Looped is not null ? "looped"
                : finish is not ("stop" or "tool_calls") ? finish
                : finish == "stop" && result.StopToken is null && _stopStrings > 0 ? "stop_string"
                : null;
            if (skip is null)
            {
                foreach (var call in reply.ToolCalls)
                {
                    if (ToolCallCheck.Problem(_tools, call.Name, call.Arguments) is { } problem)
                    {
                        skip = "invalid_call";
                        ServerApp.Log(_host.Store.InMemory
                            ? "dynamic adapters: a call is not recorded: its arguments do not fit its tool's schema"
                            : $"dynamic adapters: a {call.Name} call is not recorded: {problem}");
                        break;
                    }
                }
            }
            if (skip is not null)
            {
                if (Sink is { } sink)
                {
                    sink.Skipped(skip);
                    return;
                }
                _host.Skipped(skip);
                return;
            }
            var calls = reply.ToolCalls.Select(c => (c.Name, Arguments: ParseArguments(c.Arguments))).ToList();
            var (scenario, label) = ScenarioHash.Scenario(Prefix.Hash, calls.Select(c => (c.Name, (JsonNode?)c.Arguments)).ToList());
            var extra = new JsonObject
            {
                ["thinking"] = _thinking,
                ["variables"] = new JsonObject(_variables.OrderBy(v => v.Key, StringComparer.Ordinal)
                    .Select(v => KeyValuePair.Create(v.Key, JsonNode.Parse(v.Value.GetRawText())))),
                ["adapted"] = Adapted,
            };
            if (_adapter is { } a)
            {
                extra["version"] = a.Entry.Version;
            }
            extra["control"] = Control;
            if (Sink is not null)
            {
                extra["sampled"] = true;
            }
            if (FullPromptTokens is { } full)
            {
                extra["full_prompt_tokens"] = full;
            }
            if (result.StopToken is { } stop)
            {
                extra["stop_token"] = stop;
            }
            var candidate = new DynamicCandidate(
                DateTime.UtcNow,
                scenario,
                label,
                MessagesJson(_messages.Count > 0 && _messages[0].Role == "system" ? _messages.Skip(1) : _messages),
                result.Text,
                result.Tokens.ToArray(),
                new JsonArray(calls.Select(c => (JsonNode?)new JsonObject { ["name"] = c.Name, ["arguments"] = c.Arguments }).ToArray()),
                result.PromptTokens,
                result.CompletionTokens,
                extra);
            if (Sink is { } into)
            {
                into.Add(candidate);
                return;
            }
            _host.Recorded(Prefix, candidate);
        }
        catch (Exception e)
        {
            ServerApp.Log($"dynamic adapters: a candidate was not recorded: {e.Message}");
        }
    }

    private static JsonNode? ParseArguments(string arguments) =>
        string.IsNullOrWhiteSpace(arguments) ? new JsonObject() : JsonNode.Parse(arguments);

    /// <summary>
    /// Messages as an OpenAI chat request writes them, so reading them back (<c>ChatMessageFrom</c>) gives the
    /// same messages: <c>role</c>, <c>content</c>, an assistant's <c>reasoning_content</c> and <c>tool_calls</c>
    /// (<c>{"id"?, "type":"function", "function":{"name", "arguments"}}</c>, the arguments a JSON object), a tool
    /// result's <c>tool_call_id</c> and <c>name</c>.
    /// </summary>
    public static JsonArray MessagesJson(IEnumerable<ChatMessage> messages)
    {
        var array = new JsonArray();
        foreach (var m in messages)
        {
            var o = new JsonObject { ["role"] = m.Role, ["content"] = m.Content };
            if (m.Reasoning is { } reasoning)
            {
                o["reasoning_content"] = reasoning;
            }
            if (m.ToolCalls is { Count: > 0 } calls)
            {
                o["tool_calls"] = new JsonArray(calls.Select(c =>
                {
                    var call = new JsonObject();
                    if (c.Id is { } id)
                    {
                        call["id"] = id;
                    }
                    call["type"] = "function";
                    call["function"] = new JsonObject
                    {
                        ["name"] = c.Name,
                        ["arguments"] = c.Arguments.ValueKind == JsonValueKind.Undefined ? new JsonObject() : JsonNode.Parse(c.Arguments.GetRawText()),
                    };
                    return (JsonNode?)call;
                }).ToArray());
            }
            if (m.CallId is { } callId)
            {
                o["tool_call_id"] = callId;
            }
            if (m.Name is { } name)
            {
                o["name"] = name;
            }
            array.Add(o);
        }
        return array;
    }
}
