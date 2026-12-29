using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;
using Amql.Inference.DynamicAdapters;
using Amql.Merge;

namespace Amql.Server;

// ── Baking on the server (docs/server.md, "Dynamic adapters", "Baking on the server") ──────────────────────
//
// One bake at a time per model, on the engine and weights the model serves from (DynamicBakeJob). It starts when a
// caller asks (POST …/dynamic-adapters/bake), or in auto mode when a prefix's traffic promotes tools its active
// version does not bake and enough candidates have come in since its last attempt, and in memory are held
// (AutoBakeIfDue: the one trigger, and the hook a feedback loop will call).

public sealed partial class DynamicAdapterHost
{
    /// <summary>Why no bake can run on the server now (the model is going, or no LoRA can run beside its weights), or null.</summary>
    public string? BakeRefusal
    {
        get
        {
            lock (_bakeLock)
            {
                return _disposed || _model.Disposed ? "the model is being unloaded" : _model.HotTrains ? "a LoRA is being trained on it" : LoadRefusal;
            }
        }
    }

    /// <summary>The bake running, else the last one run since the model was loaded, else null.</summary>
    public DynamicBakeJob? Bake
    {
        get
        {
            lock (_bakeLock)
            {
                return _bake;
            }
        }
    }

    /// <summary>
    /// Starts a bake of <paramref name="prefixes"/> on a thread of its own, at below-normal priority, its device work
    /// in guest turns of the batch scheduler. Throws a 409 <see cref="ApiException"/> when one is running or none can
    /// run. Each prefix's count of candidates since its last attempt starts again from nothing. With
    /// <paramref name="sample"/> (one prefix), the job first generates its examples from the prefix
    /// (<see cref="Sample"/>) and bakes those, not what the store holds.
    /// </summary>
    internal DynamicBakeJob StartBake(DynamicBakeOptions options, IReadOnlyList<string> prefixes, string trigger, bool peers = true,
        DynamicSamplePlan? sample = null, DynamicSampled? replay = null)
    {
        lock (_bakeLock)
        {
            if (BakeRefusal is { } why)
            {
                throw new ApiException(409, $"{_model.Id} cannot bake on the server: {why}", code: "dynamic_bake_refused");
            }
            if (_bake is { Running: true } running)
            {
                throw new ApiException(409, $"{_model.Id} is baking already ({running.Id}): one bake at a time; DELETE /v1/models/{_model.Id}/dynamic-adapters/bake cancels it",
                    code: "dynamic_bake_running");
            }
            var generator = _model.Generator!;
            var batch = generator.Batch!;
            var job = new DynamicBakeJob($"bake-{++_bakes:D4}", _model.Id, trigger, options, prefixes);
            // A replay of saved samples (development) leaves the prefix's own schedule alone.
            foreach (string p in replay is null ? prefixes : [])
            {
                _sinceAttempt[p] = 0;
            }
            var lease = new LoraEngineLease(batch.Engine, generator.Plan, work => job.Turn(w => batch.GuestTurn(w, BakeShare), work));
            var model = new DynamicBakeModel(generator.Template, generator.Tokenizer, generator.StopTokenIds, new LeaseBakeTrainer(lease, _model.ContainerModel));
            var settings = options.Settings(_model.Path, Store.Root) with { LowerCacheDeviceBytes = LowerCacheBudget() };
            var thread = new Thread(() =>
            {
                job.Run((hash, o, progress, cancel) => DynamicBake.BakePrefix(settings, Store, hash, model, o, progress, cancel,
                        replay ?? (sample is null ? null : Kept(Sample(sample, o, progress, cancel), job.Id, o))),
                    Activated, Store.Root, _model.Path, peers ? Replicate : null);
                Log($"dynamic bake {job.Id} ended: {job.State}");
                if (sample is not null)
                {
                    SampleEnded(sample.Prefix.Hash, job.State);
                }
            })
            {
                IsBackground = true,
                Priority = ThreadPriority.BelowNormal,
                Name = $"amql dynamic bake {_model.Id}",
            };
            _bake = job;
            Log($"dynamic bake {job.Id} started ({trigger}) for prefix{(prefixes.Count == 1 ? "" : "es")} {string.Join(", ", prefixes)}");
            thread.Start();
            return job;
        }
    }

    /// <summary>The device memory the device's spare room should keep free of a bake's cache of lower-layer rows.</summary>
    public const long DeviceReserve = 1L << 30;

    // The trainer's lower-layer cache on the device: its default, but no more than the device has free at the bake's
    // start less a reserve for the requests served meanwhile (past it, the rows are kept in host memory).
    internal static long LowerCacheBudget()
    {
        long most = new LoraTrainOptions().LowerCacheDeviceBytes;
        try
        {
            var (free, _) = GpuEngine.DeviceMemory();
            return Math.Clamp(free - DeviceReserve, 0, most);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or CudaException)
        {
            return most;
        }
    }

    /// <summary>Whether the server has peers to send finished versions to.</summary>
    internal bool HasPeers => _server is { Peers.Count: > 0 };

    // A finished version (ready, or activated) sent to every peer model of the same container, in the state it has here.
    private JsonArray? Replicate(DynamicBakeOutcome outcome) =>
        HasPeers && outcome.Version is { } version
            ? DynamicAdapterPeers.PushAsync(_server!, _model, this, outcome.Prefix, version, outcome.Kind == "activated" ? "active" : "ready").GetAwaiter().GetResult()
            : null;

    /// <summary>Whether <paramref name="version"/> of the prefix is loaded and served now.</summary>
    internal bool ServesVersion(string prefixHash, string version) =>
        ServingRefusal is null && _active.TryGetValue(prefixHash, out var loaded) && loaded.Entry.Version == version;

    // After a version is activated: the host reads the registry and loads it, so the prefix's next request runs it.
    private string Activated(DynamicBakeOutcome outcome)
    {
        Refresh(asked: true);
        if (!Serves)
        {
            return $"  activated {outcome.Version}; the mode is {ModeName(Mode)}, so it is not served";
        }
        if (_active.TryGetValue(outcome.Prefix, out var loaded) && loaded.Entry.Version == outcome.Version)
        {
            return $"  serving {outcome.Version} for prefix {outcome.Prefix} from the next request";
        }
        string? failed;
        lock (_refreshLock)
        {
            failed = _failed.TryGetValue(outcome.Prefix, out var f) && f.Version == outcome.Version ? f.Error : null;
        }
        string why = failed ?? ServingRefusal ?? "not loaded";
        return $"  activated {outcome.Version}, but it is not served: {why}";
    }

    /// <summary>
    /// Makes a ready version (or a previous one) of <paramref name="prefixHash"/> its active one and loads it, so the
    /// prefix's next request runs it: <paramref name="version"/>, else the newest ready one. Throws a 404
    /// <see cref="ApiException"/> when there is no such version, a 409 when it was rejected. Returns the version.
    /// </summary>
    internal string ActivateVersion(string prefixHash, string? version)
    {
        Store.Refresh();
        var chosen = Store.Servable(prefixHash, version);
        if (chosen is null)
        {
            var named = version is null ? null : Store.Versions(prefixHash).FirstOrDefault(v => v.Version == version);
            throw named is { State: "rejected" }
                ? new ApiException(409, $"{version} of prefix {prefixHash} was rejected ({named.Reason}): it is not served", code: "dynamic_version_rejected", param: "version")
                : new ApiException(404, version is null ? $"prefix {prefixHash} has no ready version" : $"prefix {prefixHash} has no version {version} to serve",
                    code: "dynamic_version_not_found", param: "version");
        }
        // Only a version whose gate passed, or that was baked with force, is ever kept as ready or active.
        Store.Activate(prefixHash, chosen.Version, chosen.Tools, chosen.Info);
        Refresh(asked: true);
        Log($"dynamic adapters: prefix {prefixHash} {chosen.Version} activated by a caller");
        return chosen.Version;
    }

    /// <summary>Asks the running bake, if any, to stop. The version it was training is rejected; the active one stays.</summary>
    internal bool CancelBake(string why)
    {
        DynamicBakeJob? running;
        lock (_bakeLock)
        {
            running = _bake;
        }
        bool cancelled = running?.Cancel(why) == true;
        if (cancelled)
        {
            Log($"dynamic bake {running!.Id} cancelled: {why}");
        }
        return cancelled;
    }

    /// <summary>
    /// Auto mode's trigger, called for each candidate recorded under <paramref name="prefixHash"/>: counts it, and
    /// starts a bake of that prefix (with <see cref="AutoBake"/>'s options) when <see cref="AutoBakeDue"/> says so.
    /// Returns the bake it started, else null. Never throws.
    /// </summary>
    internal DynamicBakeJob? AutoBakeIfDue(string prefixHash)
    {
        try
        {
            lock (_bakeLock)
            {
                long since = _sinceAttempt[prefixHash] = _sinceAttempt.GetValueOrDefault(prefixHash) + 1;
                bool running = _bake is { Running: true };
                if (Mode != DynamicAdapterMode.Auto || _disposed || running || since < BakeAfter || BakeRefusal is not null)
                {
                    return null;
                }
                if (Store.ReadPrefix(prefixHash) is not { } prefix)
                {
                    return null;
                }
                // In memory the bake trains on what is held: as many must be held as came in.
                if (Store.InMemory && (Store.Counts(prefixHash)?.Held ?? 0) < BakeAfter)
                {
                    return null;
                }
                var head = DynamicBake.Promote(prefix, Store.Scenarios(prefixHash), null, AutoBake.MinSeen).Baked;
                if (!AutoBakeDue(since, BakeAfter, head, Store.Active(prefixHash), running))
                {
                    return null;
                }
                Log($"dynamic adapters: prefix {prefixHash} promotes {string.Join(", ", Store.InMemory ? BakedTools.Tokens(prefixHash, head) : head)} after {since} candidates: baking it");
                // Auto mode serves what passes its gate at once: the version is the prefix's, nobody else's.
                return StartBake(AutoBake with { Force = false, DryRun = false, Activate = true }, [prefixHash], "auto");
            }
        }
        catch (Exception e)
        {
            Log($"dynamic adapters: an automatic bake of prefix {prefixHash} was not started: {e.Message}");
            return null;
        }
    }

    /// <summary>
    /// Whether auto mode bakes a prefix now: no bake is running, at least <paramref name="after"/> candidates came in
    /// since its last attempt (so a rejected bake is tried again only after as many more), and its traffic promotes
    /// tools (<paramref name="head"/>) other than those its active version bakes.
    /// </summary>
    public static bool AutoBakeDue(long sinceAttempt, int after, IReadOnlyList<string> head, DynamicAdapterEntry? active, bool running) =>
        !running && sinceAttempt >= after && head.Count > 0 && !DynamicBake.UpToDate(active, head);

    private long? SinceAttempt(string prefixHash)
    {
        lock (_bakeLock)
        {
            return _sinceAttempt.TryGetValue(prefixHash, out long n) ? n : null;
        }
    }

    // The bake part of the status: the current or last job, briefly, and in auto mode its threshold.
    private JsonObject BakeSummary()
    {
        var job = Bake;
        var o = new JsonObject
        {
            ["refusal"] = BakeRefusal,
            ["share"] = BakeShare,
            ["auto"] = Mode == DynamicAdapterMode.Auto ? new JsonObject
            {
                ["bake_after"] = BakeAfter,
                ["options"] = AutoBake.ToJson(),
                ["sample"] = new JsonObject
                {
                    ["examples"] = ExamplesSource, ["general"] = SampleGeneral, ["per_tool"] = SamplePerTool, ["max_tools"] = SampleMaxTools,
                    ["others"] = SampleOthers, ["max_tokens"] = SampleMaxTokens,
                    ["parallel"] = SampleParallel, ["retry_hours"] = SampleRetry.TotalHours,
                },
            } : null,
        };
        if (job is not null)
        {
            var full = job.ToJson(int.MaxValue);
            o["job"] = new JsonObject
            {
                ["id"] = job.Id,
                ["trigger"] = job.Trigger,
                ["state"] = full["state"]?.DeepClone(),
                ["phase"] = full["phase"]?.DeepClone(),
                ["prefix"] = full["prefix"]?.DeepClone(),
                ["step"] = full["step"]?.DeepClone(),
                ["steps"] = full["steps"]?.DeepClone(),
                ["version"] = full["version"]?.DeepClone(),
            };
        }
        return o;
    }
}
