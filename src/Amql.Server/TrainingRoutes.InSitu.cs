using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Hf.Datasets;

namespace Amql.Server;

// ── Training a loaded model in the server's process (docs/remote-training.md, "Training the loaded model") ──
//
// POST /amql/training/runs/{name} with "over": "<model id>" in place of "container": the run trains in this process,
// from the weights the model serves (its open container and store, and the patch it serves over them), while the
// model goes on serving. When it finishes, its result is put in place of the served weights ("apply": "memory", the
// default) the way a LoRA change is, between two steps of the batch, so requests keep going; "apply": "none" keeps it
// in the run alone. The trained weights are then served without being in the container: POST
// /amql/containers/{name}/fold with "trained": true writes them into a staged update of it, and the commit puts that
// in place (the model then serves them from its files).

internal static partial class TrainingRoutes
{
    /// <summary>The file in a run's folder that marks it as trained over a loaded model, and how.</summary>
    internal const string InSituFile = "insitu.json";

    /// <summary>The file a run over a loaded model writes when its result was put in place, or refused.</summary>
    internal const string AppliedFile = "applied.json";

    private static readonly string[] ApplyModes = ["memory", "none"];

    /// <summary><c>--training-ungoverned</c>: runs over a loaded model take the GPU as a command-line run does, not as
    /// the governor allows (docs/gpu-governor.md); for comparing the two.</summary>
    internal static bool Ungoverned { get; set; }

    /// <summary>The run's data and eval files as <c>--data</c>/<c>--eval</c> arguments (datasets expanded to their
    /// files), and how many <c>--data</c> there are.</summary>
    private static (List<string> Args, int DataArgs) InputArguments(string name, string input)
    {
        var data = DataFiles(input);
        if (data.Count == 0)
        {
            throw new ApiException(400, $"run '{name}' has no data: PUT it to /amql/training/runs/{name}/data/data first", code: "no_data");
        }
        var args = new List<string>();
        int dataArgs = 0;
        foreach (string file in data)
        {
            // A dataset stands for its files, streamed from the Hub, each its own --data in order.
            foreach (string one in DataArguments(file))
            {
                args.AddRange(["--data", one]);
                dataArgs++;
            }
        }
        if (InputFile(input, "eval") is { } eval)
        {
            foreach (string one in DataArguments(eval))
            {
                args.AddRange(["--eval", one]);
            }
        }
        // Corpus validation's files (docs/corpus-validation.md), a dataset as its pinned files.
        foreach (string file in ValidationRunRoutes.InputFiles(input, "validate"))
        {
            foreach (string one in DataArguments(file))
            {
                args.AddRange(["--validate", one]);
            }
        }
        return (args, dataArgs);
    }

    /// <summary>The most a run over a loaded model may raise the loss of any group of its validation corpus, in nats
    /// a token, when the request gives a corpus and no limit of its own (docs/remote-training.md, "Retention check").
    /// A run that fits its data gently stays well under it; one that has plainly cost the model what the corpus
    /// holds is not put in place.</summary>
    internal const double DefaultMaxValidationLossIncrease = 0.5;

    /// <param name="LimitGiven">The request named the limit itself, a number or null (no check).</param>
    private sealed record PromotionPolicy(string Mode, double MinimumGain, double? MaxLossIncrease, bool LimitGiven = false);

    private static PromotionPolicy Promotion(JsonElement body, JsonObject? record = null)
    {
        string mode = record?["promotion"]?.GetValue<string>() ?? "latest";
        double minimum = record?["min_eval_gain"]?.GetValue<double>() ?? 0;
        if (body.ValueKind == JsonValueKind.Object)
        {
            if (body.TryGetProperty("promotion", out var asked))
                mode = asked.ValueKind == JsonValueKind.String ? asked.GetString()! : "";
            if (body.TryGetProperty("min_eval_gain", out var gain) &&
                (gain.ValueKind != JsonValueKind.Number || !gain.TryGetDouble(out minimum)))
                minimum = -1;
        }
        if (mode is not ("latest" or "best" or "validated"))
            throw new ApiException(400, "promotion must be latest, best or validated", code: "invalid_argument", param: "promotion");
        if (!double.IsFinite(minimum) || minimum < 0 || (minimum > 0 && mode != "validated"))
            throw new ApiException(400, "min_eval_gain requires validated promotion and a finite nonnegative number",
                code: "invalid_argument", param: "min_eval_gain");
        const string field = "max_validation_loss_increase";
        double? limit = record?[field]?.GetValue<double>();
        bool given = false;
        if (body.ValueKind == JsonValueKind.Object && body.TryGetProperty(field, out var cap))
        {
            given = true;
            if (cap.ValueKind == JsonValueKind.Null)
            {
                limit = null;   // no check, with a corpus too
            }
            else
            {
                if (cap.ValueKind != JsonValueKind.Number || !cap.TryGetDouble(out var value) || !double.IsFinite(value) || value < 0)
                    throw new ApiException(400, $"{field} must be a finite nonnegative number, or null for no check", code: "invalid_argument", param: field);
                if (record is not null && limit is null)
                    throw new ApiException(400, "Retention checks require a baseline from the start of the run", code: "invalid_argument", param: field);
                limit = value;
            }
        }
        return new(mode, minimum, limit, given);
    }

    private static string ApplyMode(JsonElement body, string? recorded = null)
    {
        string apply = body.ValueKind == JsonValueKind.Object && Text(body, "apply") is { } a ? a : recorded ?? "memory";
        return ApplyModes.Contains(apply)
            ? apply
            : throw new ApiException(400, "'apply' is \"memory\" (the result goes into the served weights when the run finishes) or \"none\"",
                code: "invalid_argument", param: "apply");
    }

    /// <summary><c>"reload": true</c>: the model may be loaded again to take the run's result when it cannot be swapped
    /// in while it serves (an outage, and on a GPU often more memory). Off unless asked for.</summary>
    private static bool AllowReload(JsonElement body, bool recorded = false)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("reload", out var reload) || reload.ValueKind == JsonValueKind.Null)
        {
            return recorded;
        }
        return reload.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? reload.GetBoolean()
            : throw new ApiException(400, "'reload' is true (the model may be loaded again to take the result) or false", code: "invalid_argument", param: "reload");
    }

    // Before a run starts: a result that could only go in by a reload nobody asked for is refused now, not when the
    // run has finished. Only what is known already: a model on a GPU whose weights cannot be swapped at all. Whether
    // the matrices a run trains change form on the device depends on what it trains, and is found when it finishes.
    private static void CheckReload(ModelHost host, string over, string apply, bool reload)
    {
        if (apply == "memory" && !reload && host.AlwaysReloads is { } why)
        {
            throw new ApiException(409, $"'{over}' cannot take a run's result while it serves ({why}): it would have to be loaded again, which was not asked for. " +
                "Give \"reload\": true to allow that (requests wait meanwhile), or \"apply\": \"none\" to keep the result in the run", code: "reload_needed", param: "reload");
        }
    }

    /// <summary>The model a run trains over, loaded and able to be trained here.</summary>
    private static ModelHost LoadedHost(ModelRegistry registry, string over)
    {
        var model = registry.Find(over) ?? throw ModelRegistry.NotFound(over);
        ModelHost? host;
        lock (model.Sync)
        {
            host = model.State == ModelState.Loaded ? model.Host : null;
        }
        if (host is null)
        {
            throw new ApiException(409, $"'{over}' is not loaded: training over a model trains the weights it serves, so load it first (or give 'container')",
                code: "model_not_loaded", param: "over");
        }
        if (host.InSituRefusal is { } refusal)
        {
            throw new ApiException(409, $"'{over}' cannot be trained in the server: {refusal}", code: "in_situ_refused", param: "over");
        }
        return host;
    }

    /// <summary>Starts a run over a loaded model (<c>"over"</c>), in this process.</summary>
    private static void StartInSitu(ModelRegistry registry, RunSupervisor trainer, string name, string dir, JsonElement body, string over)
    {
        if (Text(body, "container") is not null)
        {
            throw new ApiException(400, "a run trains a loaded model ('over') or a container ('container'), not both", code: "invalid_argument", param: "container");
        }
        if (body.TryGetProperty("tp", out var tp) && tp.ValueKind != JsonValueKind.Null || body.TryGetProperty("dp", out var dp) && dp.ValueKind != JsonValueKind.Null)
        {
            throw new ApiException(400, "a run over a loaded model trains on this server alone: no 'tp' or 'dp' (train its container across nodes instead)",
                code: "invalid_argument", param: body.TryGetProperty("tp", out _) ? "tp" : "dp");
        }
        var extra = CheckArguments(body);
        string apply = ApplyMode(body);
        bool reload = AllowReload(body);
        var promotion = Promotion(body);
        string? token = HubToken(body);
        if (File.Exists(Path.Combine(dir, LogFile)) || File.Exists(Path.Combine(dir, LatestFile)))
        {
            throw new ApiException(409, $"run '{name}' has already trained: resume it, or delete it first", code: "run_exists");
        }
        string input = Path.Combine(dir, InputFolder);
        var (data, _) = InputArguments(name, input);
        if (promotion.MaxLossIncrease.HasValue && !data.Contains("--validate"))
            throw new ApiException(400, "Upload a validation corpus for the retention check", code: "invalid_argument", param: "max_validation_loss_increase");
        if (!promotion.LimitGiven && apply == "memory" && data.Contains("--validate"))
        {
            // A corpus and no word on the limit, for a result that goes into the served weights: the check is on,
            // at the default.
            promotion = promotion with { MaxLossIncrease = DefaultMaxValidationLossIncrease };
        }
        if (promotion.Mode != "latest" && !data.Contains("--eval"))
            throw new ApiException(400, "Upload held-out eval data before requesting best or validated promotion",
                code: "invalid_argument", param: "promotion");
        var host = LoadedHost(registry, over);
        CheckReload(host, over, apply, reload);
        RunGates.Start(GateKey(name), name, () =>
        {
            // The persona loss reads its spec's files under a confinement of the whole process: it trains in a process of
            // its own, over the container.
            if (PersonaArguments(input, extra, body).Count > 0)
            {
                throw new ApiException(400, "a persona run trains in a process of its own: give 'container' for it, not 'over'", code: "invalid_argument", param: "over");
            }
            Launch(registry, trainer, name, dir, host, over, apply, reload, promotion, token, resume: false, start =>
            {
                var args = new List<string> { start.Path };
                args.AddRange(data);
                args.AddRange(["--out", dir, "--patch-only"]);
                args.AddRange(extra);
                return args;
            });
            return true;
        });
    }

    /// <summary>Resumes a run over a loaded model from its checkpoint, in this process; its result is applied only
    /// when the model serves what it served when the run started.</summary>
    private static void ResumeInSitu(ModelRegistry registry, RunSupervisor trainer, string name, string dir, JsonElement body, JsonObject record)
    {
        string over = record["over"]?.GetValue<string>() ?? throw new ApiException(409, $"run '{name}' does not name the model it trained", code: "invalid_run");
        if (body.ValueKind == JsonValueKind.Object && Text(body, "over") is { } asked && !string.Equals(asked, over, StringComparison.OrdinalIgnoreCase))
        {
            throw new ApiException(400, $"run '{name}' trains '{over}': it resumes over that model", code: "invalid_argument", param: "over");
        }
        List<string> extra = body.ValueKind == JsonValueKind.Object ? CheckArguments(body) : new();
        if (extra.Any(x => x.StartsWith("--persona", StringComparison.Ordinal)))
        {
            throw new ApiException(400, "a persona run trains in a process of its own: give 'container' for it", code: "invalid_argument", param: "persona");
        }
        string apply = ApplyMode(body, record["apply"]?.GetValue<string>());
        bool reload = AllowReload(body, record["reload"]?.GetValue<bool>() ?? false);
        string? token = body.ValueKind == JsonValueKind.Object ? HubToken(body) : null;
        if (!File.Exists(Path.Combine(dir, LatestFile)))
        {
            throw new ApiException(409, $"run '{name}' has no checkpoint to resume from", code: "no_checkpoint");
        }
        var host = LoadedHost(registry, over);
        CheckReload(host, over, apply, reload);
        string? fingerprint = record["fingerprint"]?.GetValue<string>();
        var promotion = Promotion(body, record);
        Launch(registry, trainer, name, dir, host, over, apply, reload, promotion, token, resume: true, start =>
        {
            var args = new List<string> { start.Path, "--out", dir, "--resume", "--patch-only" };
            args.AddRange(extra);
            return args;
        }, fingerprint, record);
    }

    // Takes the model, records the run, and trains it on a thread of its own; the result goes into the served weights
    // when the run finishes and "apply" is "memory".
    private static void Launch(ModelRegistry registry, RunSupervisor trainer, string name, string dir, ModelHost host, string over, string apply,
        bool reload, PromotionPolicy promotion, string? token, bool resume,
        Func<InSituStart, List<string>> arguments, string? startedOn = null, JsonObject? previous = null)
    {
        var cancel = new CancellationTokenSource();
        trainer.StartHere(name, over, cancel, () =>
        {
            var claim = host.BeginInSitu(name, cancel);
            try
            {
                var start = host.InSituSource();
                // A resumed run was trained from what the model served then: applied only over the same weights.
                if (resume && !string.Equals(startedOn, start.Fingerprint, StringComparison.Ordinal))
                {
                    start = start with { Version = -1, Borrow = null };
                }
                var args = arguments(start);
                File.Delete(Path.Combine(dir, "patch.safetensors"));
                File.Delete(Path.Combine(dir, AppliedFile));
                File.Delete(Path.Combine(dir, PauseFile));
                // Persist overrides across a second pause without changing the
                // fingerprint or start time of the original training run.
                var metadata = previous ?? new JsonObject
                {
                    ["over"] = over, ["container"] = start.Path,
                    ["fingerprint"] = start.Fingerprint, ["started"] = DateTime.UtcNow.ToString("O"),
                    ["previous_run"] = start.PreviousRun,
                    ["adapters"] = JsonSerializer.SerializeToNode(start.Adapters.Select(a =>
                        new { name = a.Name, sha256 = a.Hash, weight = a.Weight })),
                };
                metadata["apply"] = apply;
                metadata["reload"] = reload;
                metadata["promotion"] = promotion.Mode;
                metadata["min_eval_gain"] = promotion.MinimumGain;
                metadata["max_validation_loss_increase"] = promotion.MaxLossIncrease;
                string path = Path.Combine(dir, InSituFile);
                File.WriteAllText(path + ".tmp", metadata.ToJsonString(Json));
                File.Move(path + ".tmp", path, overwrite: true);
                ServerApp.Log($"training: '{name}' {(resume ? "resumed" : "started")} over the loaded model '{over}', in this process");
                return output =>
                {
                    int code;
                    Amql.Inference.WeightPatch? trained = null;
                    var source = start.Source(cancel.Token, promotion.Mode, promotion.MinimumGain,
                        Ungoverned ? null : Amql.Inference.Scheduling.GpuGovernor.Shared, promotion.MaxLossIncrease);
                    using (HfDatasets.UseToken(token))
                    {
                        try
                        {
                            code = ServedTraining.Run(args.ToArray(), source, output);
                            if (code == 0 && apply == "memory" && source.Refusal is null && source.ExportedTensors.HasValue)
                                trained = ServedTraining.FinishedPatch(dir, source);
                        }
                        finally
                        {
                            // The run no longer reads the model's weights: let go of it before they change (a model
                            // loaded again for them would wait on its run first).
                            claim.Dispose();
                        }
                    }
                    if (code == 0 && source.ExportedTensors.HasValue)
                    {
                        Applied(registry, name, dir, host, over, apply, reload, trained, start, source, output);
                    }
                    ServerApp.Log($"training: '{name}' over '{over}' {(code == 0 ? "ended" : "failed")}");
                    return code;
                };
            }
            catch
            {
                claim.Dispose();
                throw;
            }
        });
    }

    // A finished run's patch, put in place of the served weights (or not), as applied.json records.
    private static void Applied(ModelRegistry registry, string name, string dir, ModelHost host, string over, string apply, bool reload,
        Amql.Inference.WeightPatch? trained, InSituStart start, ServedTrainSource source, TextWriter output)
    {
        var record = new JsonObject
        {
            ["model"] = over, ["tensors"] = source.ExportedTensors, ["at"] = DateTime.UtcNow.ToString("O"),
            ["promotion"] = source.Promotion, ["selected_step"] = source.SelectedStep,
            ["baseline"] = source.Baseline, ["best_eval"] = source.BestScore, ["eval_gain"] = source.Gain,
            ["min_eval_gain"] = source.MinimumGain,
            ["max_validation_loss_increase"] = source.MaxValidationLossIncrease,
            ["worst_validation_loss_increase"] = source.WorstLossIncrease,
            ["worst_validation_group"] = source.WorstGroup,
        };
        if (source.Refusal is not null || (apply == "memory" && trained is null))
        {
            record["applied"] = false;
            record["code"] = "promotion_refused";
            record["reason"] = source.Refusal ?? "No training patch was available.";
            output.WriteLine($"applied:  no ({record["reason"]})");
        }
        else if (apply != "memory")
        {
            record["applied"] = false;
            record["reason"] = "apply: none";
            output.WriteLine($"applied:  no (apply: none); the patch is in the run: bake it, or train with apply \"memory\"");
        }
        else
        {
            try
            {
                // On the run's own thread: waiting here holds nothing but the run's end.
                var (change, how) = PublishAsync(registry, host, reload, start, name, trained).GetAwaiter().GetResult();
                record["applied"] = !change.Restored;
                foreach (var (key, value) in how)
                {
                    record[key] = value?.DeepClone();
                }
                if (change.Restored)
                {
                    record["code"] = "swap_failed";
                    record["reason"] = $"the swap failed part-way and {over} was loaded again with the weights it had: {change.NotSwapped}";
                    output.WriteLine($"applied:  no: {record["reason"]}");
                }
                else
                {
                    output.WriteLine($"applied:  {over} serves the trained weights ({how["mode"]}, requests held {how["held_ms"]} ms); " +
                                     "they are not in its container until saved: POST /amql/containers/<name>/fold with \"trained\": true, then commit");
                }
            }
            catch (ApiException e)
            {
                record["applied"] = false;
                record["reason"] = e.Message;
                record["code"] = e.Code;
                output.WriteLine($"applied:  no: {e.Message}");
            }
            catch (Exception e) when (e is InvalidOperationException or InvalidDataException or IOException)
            {
                record["applied"] = false;
                record["reason"] = e.Message;
                output.WriteLine($"applied:  no: {e.Message}");
                ServerApp.Log($"training: '{name}' could not be applied to '{over}': {e}");
            }
        }
        File.WriteAllText(Path.Combine(dir, AppliedFile), record.ToJsonString(Json));
    }

    /// <summary>
    /// <c>GET /amql/models/{id}/trained</c>: the weights a model was trained to here and serves without having saved
    /// them (the run, the tensors), or <c>"trained": null</c>. <c>DELETE</c> takes them out of the served weights, back
    /// to its container's (with its LoRAs), by the same swap.
    /// </summary>
    private static void MapTrained(Microsoft.AspNetCore.Builder.WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/amql/models/{id}/trained", (Delegate)((Microsoft.AspNetCore.Http.HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var host = LoadedHost(registry, id);
            return Microsoft.AspNetCore.Http.Results.Json(TrainedJson(id, host), Json);
        }));
        app.MapPost("/amql/models/{id}/trained/rollback", async (Microsoft.AspNetCore.Http.HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string? asked = ctx.Request.Query["reload"];
            if (asked is not (null or "" or "true" or "false"))
                throw new ApiException(400, "'reload' is true or false", code: "invalid_argument", param: "reload");
            var (change, how) = await PublishAsync(registry, LoadedHost(registry, id), asked == "true", rollback: true);
            if (change.Restored) throw new ApiException(500, "Rollback failed. Original weights restored.", code: "swap_failed");
            var result = TrainedJson(id, LoadedHost(registry, id));
            result["mode"] = how["mode"]?.DeepClone();
            return Microsoft.AspNetCore.Http.Results.Json(result, Json);
        });
        app.MapDelete("/amql/models/{id}/trained", async (Microsoft.AspNetCore.Http.HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var host = LoadedHost(registry, id);
            string? run = host.TrainedRun;
            // ?reload=true: the model may be loaded again where they cannot be swapped out while it serves.
            string? asked = ctx.Request.Query["reload"];
            if (asked is not (null or "" or "true" or "false"))
            {
                throw new ApiException(400, "'reload' is true or false", code: "invalid_argument", param: "reload");
            }
            var (change, how) = await PublishAsync(registry, host, asked == "true");
            if (change is { Restored: true })
            {
                throw new ApiException(500, $"{id}: taking its trained weights out failed part-way and it was loaded again with them: {change.NotSwapped}", code: "swap_failed");
            }
            if (how.Count != 0)
            {
                ServerApp.Log($"training: {id} no longer serves the weights run '{run}' trained");
            }
            var o = TrainedJson(id, LoadedHost(registry, id));
            o["discarded"] = run;
            o["mode"] = how?["mode"]?.DeepClone();
            o["held_ms"] = how?["held_ms"]?.DeepClone();
            return Microsoft.AspNetCore.Http.Results.Json(o, Json);
        });
    }

    private static async Task<(TrainedChange Change, JsonObject How)> PublishAsync(ModelRegistry registry,
        ModelHost host, bool reload, InSituStart? start = null, string? run = null,
        Amql.Inference.WeightPatch? patch = null, bool rollback = false)
    {
        var id = host.Id;
        var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
        var gate = AdapterRoutes.ChangesFor(id);
        await gate.WaitAsync();
        bool acquired = false, retired = false;
        try
        {
            host.Publishing(true);
            acquired = true;
            var plan = host.PreparePublication(start, run, patch, rollback);
            if (plan is null) return (new TrainedChange(null, false, null), new JsonObject());
            var change = registry.TryPublish(model, host, plan);
            retired = change is not null;
            change ??= await registry.ChangeWhenIdleAsync(model, TimeSpan.FromMinutes(5), current =>
            {
                lock (model.Sync)
                {
                    if (current != host || model.Host != host || model.State != ModelState.Loaded || model.Removed)
                        throw host.Changed();
                    model.InFlight++;
                }
                using var pin = new ModelLease(registry, model, current);
                return Task.FromResult(host.Exclusive(plan, reload));
            }, CancellationToken.None);
            var how = await PutInPlace(registry, id, change);
            var published = LoadedHost(registry, id);
            if (change.Reload && !change.Restored) published.Remember(plan.Before);
            how["generation"] = published.Fingerprint;
            if (change.Swap is { Mode: "generation" } swap) how["shared_weight_bytes"] = swap.Bytes;
            return (change, how);
        }
        finally
        {
            if (acquired && !retired) host.Publishing(false);
            gate.Release();
        }
    }

    /// <summary>Finishes a change of trained weights: a swap made already, or a model loaded again with them (an outage:
    /// requests wait, as for a container update). Answers how: the mode and how long requests or the device were held.</summary>
    private static async Task<JsonObject> PutInPlace(ModelRegistry registry, string id, TrainedChange change)
    {
        if (change.Swap is { } swap)
        {
            return new JsonObject
            {
                ["mode"] = swap.Mode,
                ["held_ms"] = Math.Round(swap.Held.TotalMilliseconds, 1),
                ["not_staged"] = swap.NotStaged,
            };
        }
        var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
        var held = await registry.ReloadTrainedAsync(model, change.Next, CancellationToken.None);
        return new JsonObject
        {
            ["mode"] = "reloaded",
            ["held_ms"] = Math.Round(held.TotalMilliseconds, 1),
            ["not_swapped"] = change.NotSwapped ?? model.Host?.WeightSwapRefusal,
        };
    }

    private static JsonObject TrainedJson(string id, ModelHost host)
    {
        var state = host.GenerationStatus();
        var patch = state.Patch;
        return new JsonObject
        {
            ["object"] = "model.trained",
            ["generation"] = state.Current,
            ["previous_generation"] = state.Previous,
            ["model"] = id,
            ["trained"] = patch is null ? null : new JsonObject
            {
                ["run"] = state.Run,
                ["tensors"] = new JsonArray(patch.Entries.Select(e => (JsonNode?)e.Key).OrderBy(k => (string)k!, StringComparer.Ordinal).ToArray()),
            },
            ["training"] = host.TrainsInSitu,
        };
    }

    /// <summary>A run's <see cref="InSituFile"/>, or null for a run over a container.</summary>
    internal static JsonObject? ReadInSitu(string dir)
    {
        try
        {
            return File.Exists(Path.Combine(dir, InSituFile)) ? JsonNode.Parse(File.ReadAllText(Path.Combine(dir, InSituFile))) as JsonObject : null;
        }
        catch (Exception e) when (e is IOException or JsonException)
        {
            return null;
        }
    }
}
