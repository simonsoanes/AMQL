using System.Collections.Concurrent;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;
using Amql.Train.Block;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// Drafter runs (docs/block-drafter-generation.md section 7): a block drafter for a served model, trained in this
/// process from sequences the model makes on the engine it serves from, as a guest between its requests (training's
/// turns: it waits while requests run), in <c>&lt;--train-runs&gt;/.drafter-runs/&lt;name&gt;/</c>. The run reads the
/// served model and writes only to its folder: its own linked copy of the served container (<see cref="LinkedCopy"/>),
/// where the drafter it starts from is made and its trained weights go, the trainer's state, the held-out curve and
/// the gate's figures. Nothing the model serves changes until a promotion, which is asked for, refused unless the
/// last measure passed, and makes a new version of the container through the store (the version before kept, for
/// <c>rollback</c>). It shares the training runs' supervisor: one run of any kind at a time.
/// </summary>
internal static class DrafterRunRoutes
{
    public const string Folder = ".drafter-runs";
    internal const string ContainerFolder = "container", StateFolder = "state", RequestFile = "request.json", RunFile = "run.json",
        EndFile = "end.json", MeasureFile = "measure.json", PromotionFile = "promotion.json", HeldOutFile = "held-out.txt", StatusFile = "status.json";

    /// <summary>The promotions made on this store (beside <c>.retained.json</c>): what rollback goes back to.</summary>
    internal const string PromotionsFile = ".drafter-promotions.json";

    /// <summary>How long the version a promotion replaced is kept.</summary>
    internal static readonly TimeSpan KeepPrevious = TimeSpan.FromDays(30);

    /// <summary>The note every status and measure carries until the cause is found (docs/block-drafter-generation.md).</summary>
    internal const string AgreementNote = "Since 2026-12-29 the engine and the trainer are compared from the same taps, the engine's own at each anchor: " +
        "run r1 agreed on 97.6% that way, just over the gate's 97% (87.6% from training's taps, read from a differently chunked prompt pass). " +
        "How far a whole-sequence prompt pass's taps (training's default) are from the engine's is shown beside it (taps apart), and is not gated.";

    private static readonly JsonSerializerOptions Json = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private static readonly JsonSerializerOptions Indented = new(Json) { WriteIndented = true };

    internal static string Key(string name) => "drafter-run:" + name;
    internal static string MeasureKey(string name) => "drafter-measure:" + name;

    /// <summary>What runs a drafter run's device side: the served engine (<see cref="ServedDrafterDevice"/>); tests put
    /// in one that trains on the CPU from made-up sequences.</summary>
    internal static Func<DrafterRunContext, BlockRunEnd> Device = ServedDrafterDevice.Run;

    /// <summary>What a measure launches: a child <c>amql-cli</c>; tests put in one that writes a measure.</summary>
    internal static Action<TrainingRoutes.RunSupervisor, string, DrafterRunContext>? MeasureLauncher;

    /// <summary>The runs going in this process, by name: what their status reads while they go.</summary>
    internal static readonly ConcurrentDictionary<string, DrafterRunLive> Live = new(StringComparer.OrdinalIgnoreCase);

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings, TrainingRoutes.RunSupervisor runs)
    {
        string Root(HttpContext ctx)
        {
            string root = Path.Combine(TrainingRoutes.RunsRoot(ctx, settings), Folder);
            Directory.CreateDirectory(root);
            return root;
        }

        if (settings.TrainRuns is { } trainRoot)
        {
            var stopping = app.Lifetime.ApplicationStopping;
            _ = Task.Run(() => ResumeAfterRestart(registry, settings, runs, Path.Combine(trainRoot, Folder), stopping));
        }

        app.MapGet("/amql/drafter-runs", (Delegate)((HttpContext ctx) =>
        {
            string root = Root(ctx);
            var list = new JsonArray();
            foreach (var dir in Directory.EnumerateDirectories(root).OrderBy(d => d, StringComparer.OrdinalIgnoreCase))
            {
                if (TrainingRoutes.ValidName(Path.GetFileName(dir)) && File.Exists(Path.Combine(dir, RequestFile)))
                {
                    list.Add(Info(runs, Path.GetFileName(dir), dir, brief: true));
                }
            }
            return Results.Json(new JsonObject { ["object"] = "list", ["data"] = list }, Json);
        }));

        app.MapPost("/amql/drafter-runs/{name}", async (HttpContext ctx, string name) =>
        {
            string root = Root(ctx);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var request = DrafterRequest.Parse(doc!.RootElement, settings.TrainRuns!);
            string dir = RunDir(root, name, mustExist: false);
            if (File.Exists(Path.Combine(dir, RequestFile)))
            {
                throw new ApiException(409, $"drafter run '{name}' exists already: resume it, or delete it first", code: "run_exists", param: "name");
            }
            var host = LoadedHost(registry, request.Model);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, RequestFile), request.ToJson().ToJsonString(Indented));
            File.WriteAllText(Path.Combine(dir, RunFile), new JsonObject
            {
                ["model"] = request.Model,
                ["served_path"] = host.Path,
                ["served_index_sha256"] = IndexHash(host.Path),
                ["created"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            }.ToJsonString(Indented));
            try
            {
                Start(registry, settings, runs, name, dir, request, TrainingRoutes.HubToken(doc.RootElement));
            }
            catch
            {
                Directory.Delete(dir, recursive: true);
                throw;
            }
            return Results.Json(Info(runs, name, dir), Json, statusCode: 201);
        });

        app.MapGet("/amql/drafter-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapGet("/amql/drafter-runs/{name}/log", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            await TrainingRoutes.ServeLog(ctx, Path.Combine(dir, "log.txt"));
        });

        app.MapGet("/amql/drafter-runs/{name}/output", (Delegate)((HttpContext ctx, string name) =>
        {
            RunDir(Root(ctx), name, mustExist: true);
            string key = runs.Find(MeasureKey(name)) is { } m && (runs.Find(Key(name)) is not { } r || m.Started > r.Started) ? MeasureKey(name) : Key(name);
            return Results.Json(TrainingRoutes.OutputJson(runs, key, TrainingRoutes.Offset(ctx, "from")), Json);
        }));

        app.MapPost("/amql/drafter-runs/{name}/pause", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (!runs.IsGoing(Key(name)) || !Live.TryGetValue(name, out var live))
            {
                throw new ApiException(409, $"drafter run '{name}' is not going", code: "not_running");
            }
            live.Pause.Cancel();   // at its next step's end: the state written, then it ends
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapPost("/amql/drafter-runs/{name}/stop", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (runs.IsGoing(MeasureKey(name)))
            {
                runs.Stop(MeasureKey(name));
                return Results.Json(Info(runs, name, dir), Json);
            }
            if (!runs.IsGoing(Key(name)) || !Live.TryGetValue(name, out var live))
            {
                throw new ApiException(409, $"drafter run '{name}' is not going", code: "not_running");
            }
            live.Stop.Cancel();
            runs.Stop(Key(name));
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapPost("/amql/drafter-runs/{name}/resume", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            using var doc = await ManagementRoutes.Body(ctx, required: false);
            Resume(registry, settings, runs, name, dir, doc is null ? null : TrainingRoutes.HubToken(doc.RootElement));
            return Results.Json(Info(runs, name, dir), Json);
        });

        app.MapPost("/amql/drafter-runs/{name}/measure", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            StartMeasure(registry, settings, runs, name, dir);
            return Results.Json(Info(runs, name, dir), Json, statusCode: 202);
        }));

        app.MapPost("/amql/drafter-runs/{name}/promote", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            var result = await Promote(ctx, registry, settings, runs, name, dir);
            return Results.Json(result, Json);
        });

        app.MapDelete("/amql/drafter-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (runs.IsGoing(Key(name)) || runs.IsGoing(MeasureKey(name)))
            {
                throw new ApiException(409, $"drafter run '{name}' is going: stop it first", code: "training_busy");
            }
            runs.Forget(Key(name));
            runs.Forget(MeasureKey(name));
            // Its container is links to the served files and copies of the small ones: deleting it removes the links only.
            Directory.Delete(dir, recursive: true);
            return Results.Json(new JsonObject { ["name"] = name, ["deleted"] = true }, Json);
        }));

        app.MapPost("/amql/models/{id}/drafter/rollback", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return await Rollback(ctx, registry, settings, id);
        });
    }

    // ── starting and resuming ──

    private static ModelHost LoadedHost(ModelRegistry registry, string id)
    {
        var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
        lock (model.Sync)
        {
            return model.State == ModelState.Loaded && model.Host is { } h ? h
                : throw new ApiException(409, $"{id} is not loaded: a drafter run reads the model it serves", code: "model_not_loaded", param: "model");
        }
    }

    private static string IndexHash(string container) =>
        Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(Path.Combine(container, "index.json"))));

    internal static void Start(ModelRegistry registry, ServerSettings settings, TrainingRoutes.RunSupervisor runs, string name, string dir,
        DrafterRequest request, string? hubToken)
    {
        File.Delete(Path.Combine(dir, EndFile));
        var live = new DrafterRunLive(name);
        var cancel = live.Pause;
        runs.StartHere(Key(name), request.Model, cancel, () =>
        {
            if (!Live.TryAdd(name, live))
            {
                throw new ApiException(409, $"drafter run '{name}' is going", code: "training_busy");
            }
            return output =>
            {
                var end = BlockRunEnd.Stopped;
                string? error = null;
                try
                {
                    using var _ = Amql.Hf.Datasets.HfDatasets.UseToken(hubToken);   // held for the run, in memory only
                    void Log(string line)
                    {
                        output.WriteLine(line);
                        File.AppendAllText(Path.Combine(dir, "log.txt"), $"{DateTime.UtcNow:yyyy-MM-ddTHH:mm:ssZ} {line}\n");
                    }
                    var context = new DrafterRunContext(registry, settings, name, dir, request, live, Log);
                    end = Device(context);
                    Log($"ended: {end.ToString().ToLowerInvariant()}");
                    return 0;
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    error = e.Message;
                    throw;
                }
                finally
                {
                    Live.TryRemove(name, out _);
                    string state = error is not null ? "failed" : live.Stop.IsCancellationRequested ? "stopped" : end.ToString().ToLowerInvariant();
                    File.WriteAllText(Path.Combine(dir, EndFile), new JsonObject
                    {
                        ["state"] = state, ["message"] = error, ["at"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
                    }.ToJsonString(Indented));
                }
            };
        });
        ServerApp.Log($"drafter-runs: '{name}' started over {request.Model} (start {request.Start}, {request.Options.Tokens:N0} tokens)");
    }

    internal static void Resume(ModelRegistry registry, ServerSettings settings, TrainingRoutes.RunSupervisor runs, string name, string dir, string? hubToken)
    {
        if (runs.IsGoing(Key(name)) || runs.IsGoing(MeasureKey(name)))
        {
            throw new ApiException(409, $"drafter run '{name}' is going", code: "training_busy");
        }
        var request = DrafterRequest.Read(dir);
        if (Progress(dir) is { Finished: true })
        {
            throw new ApiException(409, $"drafter run '{name}' has finished: there is nothing to resume", code: "run_finished");
        }
        LoadedHost(registry, request.Model);
        Start(registry, settings, runs, name, dir, request, hubToken);
    }

    /// <summary>A run going when the server stopped, whose request asked for it (<c>resume_after_restart</c>), carries
    /// on once its model is loaded and nothing else trains. Off by default: a restart leaves runs interrupted.</summary>
    private static async Task ResumeAfterRestart(ModelRegistry registry, ServerSettings settings, TrainingRoutes.RunSupervisor runs, string root,
        CancellationToken stopping)
    {
        var tried = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        while (!stopping.IsCancellationRequested)
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(30), stopping);
            }
            catch (OperationCanceledException)
            {
                return;
            }
            if (!Directory.Exists(root))
            {
                continue;
            }
            foreach (var dir in Directory.EnumerateDirectories(root))
            {
                string name = Path.GetFileName(dir);
                if (tried.Contains(name) || !TrainingRoutes.ValidName(name) || !File.Exists(Path.Combine(dir, RequestFile)))
                {
                    continue;
                }
                try
                {
                    var request = DrafterRequest.Read(dir);
                    if (!request.ResumeAfterRestart || State(runs, name, dir) != "interrupted")
                    {
                        continue;
                    }
                    var model = registry.Find(request.Model);
                    if (model is null || model.State != ModelState.Loaded)
                    {
                        continue;
                    }
                    tried.Add(name);
                    Resume(registry, settings, runs, name, dir, null);
                    ServerApp.Log($"drafter-runs: '{name}' resumed after the restart");
                }
                catch (Exception e)
                {
                    tried.Add(name);
                    ServerApp.Log($"drafter-runs: '{name}' was not resumed after the restart: {e.Message}");
                }
            }
        }
    }

    // ── measure and promote ──

    internal static void StartMeasure(ModelRegistry registry, ServerSettings settings, TrainingRoutes.RunSupervisor runs, string name, string dir)
    {
        if (runs.IsGoing(Key(name)) || runs.IsGoing(MeasureKey(name)))
        {
            throw new ApiException(409, $"drafter run '{name}' is going: a measure reads its saved state", code: "training_busy");
        }
        if (Progress(dir) is null)
        {
            throw new ApiException(409, $"drafter run '{name}' has saved no state yet", code: "no_state");
        }
        var request = DrafterRequest.Read(dir);
        LoadedHost(registry, request.Model);
        File.Delete(Path.Combine(dir, MeasureFile));
        var context = new DrafterRunContext(registry, settings, name, dir, request, new DrafterRunLive(name), _ => { });
        (MeasureLauncher ?? ServedDrafterDevice.LaunchMeasure)(runs, MeasureKey(name), context);
    }

    /// <summary>The last measure passed, and was made after the state it measured was last written.</summary>
    internal static string? PromotionRefusal(string dir)
    {
        if (ReadObject(Path.Combine(dir, MeasureFile)) is not { } m)
        {
            return "it has not been measured: POST …/measure first";
        }
        if ((bool?)m["passed"] != true)
        {
            var failed = (m["figures"] as JsonArray)?.OfType<JsonObject>().Where(f => (bool?)f["pass"] == false).Select(f => $"{f["name"]} ({f["detail"]})");
            return $"its last measure failed the gate: {string.Join("; ", failed ?? [])}";
        }
        string progress = Path.Combine(dir, StateFolder, BlockRunProgress.File);
        if (File.Exists(progress) && DateTime.TryParse((string?)m["measured"], CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at) &&
            File.GetLastWriteTimeUtc(progress) > at.ToUniversalTime())
        {
            return "it has trained since it was measured: measure it again";
        }
        return null;
    }

    private static async Task<JsonObject> Promote(HttpContext ctx, ModelRegistry registry, ServerSettings settings, TrainingRoutes.RunSupervisor runs,
        string name, string dir)
    {
        if (runs.IsGoing(Key(name)) || runs.IsGoing(MeasureKey(name)))
        {
            throw new ApiException(409, $"drafter run '{name}' is going", code: "training_busy");
        }
        if (PromotionRefusal(dir) is { } refusal)
        {
            throw new ApiException(409, $"drafter run '{name}' is not promoted: {refusal}", code: "gate_not_passed");
        }
        var request = DrafterRequest.Read(dir);
        var run = ReadObject(Path.Combine(dir, RunFile))!;
        string served = (string)run["served_path"]!;
        var host = LoadedHost(registry, request.Model);
        if (!string.Equals(Path.GetFullPath(host.Path), Path.GetFullPath(served), StringComparison.OrdinalIgnoreCase) || IndexHash(served) != (string?)run["served_index_sha256"])
        {
            throw new ApiException(409, $"{request.Model} is served from other files than the run trained against ({host.Path}): start a new run",
                code: "container_changed");
        }
        if (!string.Equals(Path.GetFullPath(host.ContainerFolder), Path.GetFullPath(host.Path), StringComparison.OrdinalIgnoreCase))
        {
            throw new ApiException(409, $"{request.Model} is served from a copy made at load ({host.Path}): a promotion writes a store version, which a copy does not follow",
                code: "promotion_refused");
        }
        var version = ModelStoreRoutes.StoreVersionOf(settings, host.Path)
            ?? throw new ApiException(409, $"{request.Model} is not served from the model store: a promotion makes a new version of a store container",
                code: "promotion_refused");
        string candidate = Path.Combine(dir, ContainerFolder);
        var changed = new[] { "index.json", "system_graph.json", $"segments/{BlockDrafterPlan.Stack}.bin" };
        JsonObject result;
        try
        {
            result = await ModelStoreRoutes.AddVersionAsync(ctx, registry, settings, version.Name, version.Dir,
                final => LinkedCopy.Copy(candidate, final), changed, KeepPrevious);
        }
        catch (ApiException e) when (e.Code == "update_failed")
        {
            // The reload of the new version failed: the store put the version before back and reloaded the model
            // from it (the message says whether that reload worked). Recorded, and refused.
            File.WriteAllText(Path.Combine(dir, PromotionFile), new JsonObject
            {
                ["promoted"] = false, ["rolled_back"] = true, ["run"] = name, ["model"] = request.Model, ["container"] = version.Name,
                ["serving_version"] = version.Version, ["error"] = e.Message, ["at"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            }.ToJsonString(Indented));
            ServerApp.Log($"drafter-runs: '{name}' not promoted: {e.Message}");
            throw new ApiException(422, $"drafter run '{name}' was not promoted: {e.Message}", code: "promotion_rolled_back");
        }
        var record = new JsonObject
        {
            ["promoted"] = true,
            ["run"] = name,
            ["model"] = request.Model,
            ["container"] = version.Name,
            ["from_version"] = version.Version,
            ["to_version"] = result["version"]?.DeepClone(),
            ["at"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["update"] = result,
            ["peers"] = "not offered: this changes this node only (peers are not built for drafters)",
            ["reload"] = $"{request.Model} was reloaded from version {result["version"]}: requests waited for it for {result["outage_ms"]} ms. " +
                         "Its kept conversations were not carried over (a saved state is tied to the container's files): each one's next turn reads its prompt again.",
        };
        File.WriteAllText(Path.Combine(dir, PromotionFile), record.ToJsonString(Indented));
        lock (PromotionsLock)
        {
            string file = Path.Combine(settings.ModelStore!, PromotionsFile);
            var all = ReadObject(file) ?? new JsonObject();
            var list = all[version.Name] as JsonArray ?? new JsonArray();
            list.Add(new JsonObject
            {
                ["run"] = name, ["from_version"] = version.Version, ["to_version"] = result["version"]?.DeepClone(), ["at"] = record["at"]!.DeepClone(),
            });
            all[version.Name] = list;
            File.WriteAllText(file + ".tmp", all.ToJsonString(Indented));
            File.Move(file + ".tmp", file, overwrite: true);
        }
        ServerApp.Log($"drafter-runs: '{name}' promoted: {version.Name} version {result["version"]} (from {version.Version}), this node only");
        return record;
    }

    private static readonly object PromotionsLock = new();

    private static async Task<IResult> Rollback(HttpContext ctx, ModelRegistry registry, ServerSettings settings, string id)
    {
        var host = LoadedHost(registry, id);
        var version = ModelStoreRoutes.StoreVersionOf(settings, host.Path)
            ?? throw new ApiException(409, $"{id} is not served from the model store", code: "rollback_refused");
        JsonObject? last;
        lock (PromotionsLock)
        {
            var all = ReadObject(Path.Combine(settings.ModelStore!, PromotionsFile));
            last = (all?[version.Name] as JsonArray)?.OfType<JsonObject>().LastOrDefault(p => (int?)p["to_version"] == version.Version);
        }
        if (last is null)
        {
            throw new ApiException(409, $"{id} is served from version {version.Version} of '{version.Name}', which no drafter promotion made: there is nothing to roll back",
                code: "nothing_to_roll_back");
        }
        int back = (int)last["from_version"]!;
        var reverted = await ModelStoreRoutes.RevertToAsync(ctx, registry, settings, version.Name, back);
        ServerApp.Log($"drafter-runs: {id} rolled back to version {back} of '{version.Name}' (promoted by '{last["run"]}')");
        return reverted;
    }

    // ── status ──

    /// <summary>
    /// A run file's text, read so that the run can still replace it by a rename while it is open (on Windows a plain
    /// read blocks the rename, and the run's save would fail); null when it is not there or is being replaced.
    /// </summary>
    internal static string? SharedText(string path)
    {
        try
        {
            using var s = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var r = new StreamReader(s);
            return r.ReadToEnd();
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>A run's saved progress, read as <see cref="SharedText"/> reads (null while it is being replaced).</summary>
    internal static BlockRunProgress? Progress(string dir)
    {
        try
        {
            return SharedText(Path.Combine(dir, StateFolder, BlockRunProgress.File)) is { } text ? JsonSerializer.Deserialize<BlockRunProgress>(text) : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    internal static JsonObject? ReadObject(string path)
    {
        try
        {
            return SharedText(path) is { } text ? JsonNode.Parse(text) as JsonObject : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    internal static string State(TrainingRoutes.RunSupervisor runs, string name, string dir)
    {
        if (runs.IsGoing(MeasureKey(name)))
        {
            return "measuring";
        }
        if (runs.IsGoing(Key(name)))
        {
            return Live.TryGetValue(name, out var live) && live.Pause.IsCancellationRequested ? "pausing"
                : Live.TryGetValue(name, out live) ? live.Phase : "starting";
        }
        if (ReadObject(Path.Combine(dir, PromotionFile)) is { } p && (bool?)p["promoted"] == true)
        {
            return "promoted";
        }
        if (ReadObject(Path.Combine(dir, MeasureFile)) is { } m)
        {
            return (bool?)m["passed"] == true ? "measured" : "rejected";
        }
        if (ReadObject(Path.Combine(dir, EndFile)) is { } end && (string?)end["state"] is { } s)
        {
            return s;
        }
        // Going when the server stopped, or a measure that ended with no figures.
        return Progress(dir) is not null || File.Exists(Path.Combine(dir, "log.txt")) ? "interrupted" : "new";
    }

    internal static JsonObject Info(TrainingRoutes.RunSupervisor runs, string name, string dir, bool brief = false)
    {
        var request = DrafterRequest.Read(dir);
        var progress = Progress(dir);
        Live.TryGetValue(name, out var live);
        var evals = ReadEvals(dir);
        var last = evals.LastOrDefault();
        var online = live?.Online;
        long tokens = online?.Tokens ?? live?.Stream?.Tokens ?? progress?.Tokens ?? 0;
        var o = new JsonObject
        {
            ["name"] = name,
            ["state"] = State(runs, name, dir),
            ["model"] = request.Model,
            ["folder"] = dir,
            ["start"] = request.Start,
            ["tokens_budget"] = request.Options.Tokens,
            ["tokens_seen"] = tokens,
            ["anchors_trained"] = online?.Anchors ?? live?.Stream?.Drawn ?? progress?.Anchors ?? 0,
            ["step"] = online?.Step ?? live?.Run?.Step ?? progress?.Step ?? 0,
            ["progress"] = request.Options.Tokens > 0 ? Math.Min(1.0, (double)tokens / request.Options.Tokens) : 0,
            ["held_out"] = last is null ? null : EvalJson(last),
            ["message"] = (string?)ReadObject(Path.Combine(dir, EndFile))?["message"] ?? (runs.Find(MeasureKey(name)) is { Exited: true, ExitCode: not (0 or 3) } f ? f.LastLine : null),
            ["note"] = AgreementNote,
        };
        if (brief)
        {
            return o;
        }
        o["request"] = request.ToJson();
        o["evals"] = new JsonArray(evals.Select(e => (JsonNode)EvalJson(e)).ToArray());
        if (request.Online)
        {
            o["memory"] = live?.Memory?.DeepClone() ?? ReadObject(Path.Combine(dir, StatusFile))?["memory"]?.DeepClone();
        }
        else if (live is not null)
        {
            var (made, makingSeconds) = live.Run?.Making ?? (0, 0);
            var (trained, trainingSeconds) = live.Run?.Training ?? (0, 0);
            o["speed"] = new JsonObject
            {
                ["trainer_anchors_per_second"] = trainingSeconds > 0 ? Math.Round(trained / trainingSeconds, 1) : null,
                ["making_tokens_per_second"] = makingSeconds > 0 ? Math.Round(made / makingSeconds, 1) : null,
                ["note"] = "each over the time spent on that side alone in this sitting",
            };
            o["memory"] = live.Memory?.DeepClone();
        }
        else if (last is not null)
        {
            o["speed"] = new JsonObject
            {
                ["trainer_anchors_per_second"] = Math.Round(last.TrainerAnchorsPerSecond, 1),
                ["making_tokens_per_second"] = Math.Round(last.MakingTokensPerSecond, 1),
                ["note"] = "at the last held-out score, each over the time spent on that side alone",
            };
            o["memory"] = ReadObject(Path.Combine(dir, StatusFile))?["memory"]?.DeepClone();
        }
        o["measure"] = ReadObject(Path.Combine(dir, MeasureFile));
        o["promotion"] = ReadObject(Path.Combine(dir, PromotionFile));
        return o;
    }

    private static List<BlockEval> ReadEvals(string dir)
    {
        string path = Path.Combine(dir, "evals.jsonl");
        if (!File.Exists(path))
        {
            return [];
        }
        using var s = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var r = new StreamReader(s);
        var list = new List<BlockEval>();
        while (r.ReadLine() is { } line)
        {
            if (line.Length > 0)
            {
                try
                {
                    list.Add(JsonSerializer.Deserialize<BlockEval>(line)!);
                }
                catch (JsonException)
                {
                    // a line being written
                }
            }
        }
        return list;
    }

    private static JsonObject EvalJson(BlockEval e) => new()
    {
        ["tokens"] = e.Tokens,
        ["anchors"] = e.Anchors,
        ["step"] = e.Step,
        ["loss"] = Math.Round(e.Loss, 4),
        ["selector_loss"] = Math.Round(e.SelectorLoss, 4),
        ["kept_a_block"] = Math.Round(e.KeptABlock, 3),
        ["rows_kept"] = new JsonArray(e.RowHeld.Select(x => (JsonNode)Math.Round(x, 4)).ToArray()),
        ["rows_given_previous"] = new JsonArray(e.RowConditional.Select(x => (JsonNode)Math.Round(x, 4)).ToArray()),
        ["seconds"] = Math.Round(e.Seconds, 1),
        ["tokens_by_source"] = new JsonObject(e.TokensBySource.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)kv.Value))),
    };

    private static string RunDir(string root, string name, bool mustExist)
    {
        if (!TrainingRoutes.ValidName(name))
        {
            throw new ApiException(400, "a run's name is 1 to 64 of letters, digits, '.', '_' and '-', without '..'", code: "invalid_run_name", param: "name");
        }
        string dir = Path.Combine(root, name);
        if (mustExist && !File.Exists(Path.Combine(dir, RequestFile)))
        {
            throw new ApiException(404, $"there is no drafter run '{name}'", code: "run_not_found", param: "name");
        }
        return dir;
    }
}

/// <summary>A drafter run going in this process: its signals, and what its status reads.</summary>
internal sealed class DrafterRunLive(string name)
{
    public string Name { get; } = name;

    /// <summary>Pause: the state written at the next step's end. Also the supervisor's cancel (a server stopping pauses).</summary>
    public CancellationTokenSource Pause { get; } = new();

    /// <summary>Stop: nothing more written.</summary>
    public CancellationTokenSource Stop { get; } = new();

    public volatile string Phase = "starting";
    public sealed record OnlineProgress(int Step, long Tokens, long Anchors);
    public volatile OnlineProgress? Online;
    public BlockStream? Stream;
    public BlockDrafterRun? Run;
    public JsonObject? Memory;
}

/// <summary>What the device side of a run is given.</summary>
internal sealed record DrafterRunContext(ModelRegistry Registry, ServerSettings Settings, string Name, string Dir, DrafterRequest Request,
    DrafterRunLive Live, Action<string> Log)
{
    public string Container => Path.Combine(Dir, DrafterRunRoutes.ContainerFolder);
    public string State => Path.Combine(Dir, DrafterRunRoutes.StateFolder);
}
