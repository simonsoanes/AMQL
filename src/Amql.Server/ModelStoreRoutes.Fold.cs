using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Merge;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

// ── folding a model's adapters into its container (docs/server.md, "Folding adapters into the container") ──

internal static partial class ModelStoreRoutes
{
    /// <summary>
    /// <c>POST /amql/containers/{name}/fold {"model", "adapters": [names], "as"?}</c>: writes the container the model is
    /// served from with the named adapters of those it runs now made part of it (<see cref="ContainerFold"/>: LoRAs at
    /// the weight they are served at, Entail adapters in the order named). With <c>as</c> another name, the result is a
    /// new container in the store under it; left out (or <c>name</c> itself), it is staged as an update of
    /// <c>name</c>, an upload ready to commit (<c>POST …/commit</c> with <c>"update": true</c>, the files' hashes this
    /// answers, and <c>"drop_adapters"</c>), so the model's weights are swapped and the adapters leave it in one step.
    /// The fold runs off the request thread; the answer comes when it is written.
    /// <c>"trained": true</c> folds the weights the model was trained to in the server and serves without having saved
    /// them (docs/remote-training.md, "Training the loaded model"), with the adapters named or alone; the commit's swap
    /// then serves them from the container.
    /// </summary>
    private static void MapFold(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapPost("/amql/containers/{name}/fold", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            CheckName(name);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            string id = body.TryGetProperty("model", out var m) && m.ValueKind == JsonValueKind.String ? m.GetString()!
                : throw new ApiException(400, "'model' names the served model whose adapters are folded", param: "model");
            bool withTrained = ManagementRoutes.Flag(body, "trained");
            bool hasList = body.TryGetProperty("adapters", out var list) && list.ValueKind != JsonValueKind.Null;
            if ((hasList && (list.ValueKind != JsonValueKind.Array || list.EnumerateArray().Any(a => a.ValueKind != JsonValueKind.String))) ||
                (!withTrained && (!hasList || list.GetArrayLength() == 0)))
            {
                throw new ApiException(400, "'adapters' lists the names of the model's adapters to fold: [\"r-…\", …] (or give \"trained\": true for its trained weights)",
                    param: "adapters");
            }
            var names = hasList ? list.EnumerateArray().Select(a => a.GetString()!).ToList() : new List<string>();
            string? @as = body.TryGetProperty("as", out var a) ? a.ValueKind == JsonValueKind.String ? a.GetString()
                : throw new ApiException(400, "'as' is a container name", param: "as") : null;
            bool staged = @as is null || string.Equals(@as, name, StringComparison.OrdinalIgnoreCase);
            if (!staged)
            {
                CheckName(@as!);
            }

            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            model.Spec.Path.NotMicromodel(id);
            ModelHost? host;
            string served;
            lock (model.Sync)
            {
                host = model.State == ModelState.Loaded ? model.Host : null;
                served = model.Spec.Path;
            }
            if (!Versions(store, name).Any(v => ModelsUsing(registry, v.Dir).Contains(id)))
            {
                throw new ApiException(409, $"'{id}' is not served from the store's container '{name}'", code: "model_not_from_container", param: "model");
            }
            if (host is null)
            {
                throw new ApiException(409, $"'{id}' is not loaded: the adapters folded are the ones it runs, so load it first", code: "model_not_loaded", param: "model");
            }
            // The adapters as the model runs them now: LoRAs at their weights, Entail adapters in the order named.
            var entailRun = host.AdapterNames.Zip(host.AdapterDirs).ToList();
            var lorasRun = host.Loras;
            var loras = new List<FoldLora>();
            var entail = new List<FoldEntail>();
            foreach (var n in names)
            {
                if (lorasRun.FirstOrDefault(l => l.Name == n) is { Name: not null } l)
                {
                    loras.Add(new FoldLora(n, l.Dir, l.Weight));
                }
                else if (entailRun.FirstOrDefault(e => e.First == n) is { First: not null } e)
                {
                    entail.Add(new FoldEntail(n, e.Second));
                }
                else
                {
                    throw new ApiException(400, $"'{id}' runs no adapter named '{n}'", code: "adapter_not_found", param: "adapters");
                }
            }

            // The trained weights as the model serves them now: a patch over this container.
            var trained = withTrained ? host.TrainedPatch : null;
            string? trainedRun = withTrained ? host.TrainedRun : null;
            if (withTrained && trained is null)
            {
                throw new ApiException(409, $"'{id}' serves no trained weights to save (they are applied when a run over it finishes)", code: "no_trained", param: "trained");
            }

            FoldReport report = null!;
            var written = await WriteStagedAsync(store, name, @as, async (target, cancel) =>
            {
                try
                {
                    report = await Task.Run(() => ContainerFold.Fold(served, loras, entail, target, cancel, trained, trainedRun), cancel);
                }
                catch (MergeException e)
                {
                    throw new ApiException(400, e.Message, code: "fold_refused", param: "adapters");
                }
            }, ctx.RequestAborted);
            ServerApp.Log($"store: folded {string.Join(", ", trainedRun is null ? names : names.Prepend($"the weights trained by '{trainedRun}'"))} of {id} into {(written.Staged ? $"an update of '{name}', staged" : $"'{@as}'")} " +
                          $"({report.Tensors.Count} tensors, {report.Segments.Count} segments rewritten)");
            var answer = new JsonObject
            {
                ["object"] = "container.fold",
                ["name"] = written.Name,
                ["model"] = id,
                ["from"] = served,
                ["staged"] = written.Staged,
                ["path"] = written.Staged ? null : written.Path,
                ["loras"] = new JsonArray(loras.Select(l => (JsonNode?)new JsonObject { ["name"] = l.Name, ["weight"] = l.Weight }).ToArray()),
                ["entail"] = new JsonArray(entail.Select(e => (JsonNode?)e.Name).ToArray()),
                ["trained"] = trainedRun,
                ["tensors"] = new JsonObject(report.Tensors.Select(t => KeyValuePair.Create(t.Key, (JsonNode?)t.Stored))),
                ["adapters_carried"] = new JsonArray(report.Adapters.Select(x => (JsonNode?)x).ToArray()),
                ["notes"] = new JsonArray(report.Notes.Select(x => (JsonNode?)x).ToArray()),
                ["files"] = written.Files,
            };
            return Results.Json(answer, Json, statusCode: 201);
        });
    }

    /// <summary>What <see cref="WriteStagedAsync"/> wrote: the container's name, whether it is a staged update of it
    /// (else a new container in the store), where, and its files with their sizes and SHA-256 for the commit.</summary>
    internal sealed record StagedWrite(string Name, bool Staged, string Path, JsonArray Files);

    /// <summary>
    /// Writes a container made from the store's <paramref name="name"/> with <paramref name="write"/>, which is given an
    /// empty folder: with <paramref name="as"/> another name, a new container in the store under it; left out (or
    /// <paramref name="name"/> itself), an update of <paramref name="name"/> staged as an upload every byte of which has
    /// arrived, committed (<c>POST …/commit</c> with <c>"update": true</c> and the files answered) as any update is, so
    /// models served from it get the new weights. Holds the source's lock and the target's while it writes: a commit
    /// on the source could sweep the very version being read. Used by fold and by a training run's bake.
    /// </summary>
    internal static async Task<StagedWrite> WriteStagedAsync(string store, string name, string? @as,
        Func<string, CancellationToken, Task> write, CancellationToken cancel)
    {
        bool staged = @as is null || string.Equals(@as, name, StringComparison.OrdinalIgnoreCase);
        if (!staged)
        {
            CheckName(@as!);
        }
        string target = staged ? IncomingDir(store, name) : Path.Combine(store, @as!);
        // Locks in a fixed ordinal order, so two writers (or a writer and a commit) cannot deadlock. Staged, the target
        // is the source's upload, so one lock suffices.
        var lockNames = (staged ? new[] { name } : new[] { name, @as! })
            .Distinct(StringComparer.OrdinalIgnoreCase).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        var gates = lockNames.Select(n => Locks.GetOrAdd(n, _ => new SemaphoreSlim(1, 1))).ToArray();
        int held = 0;
        try
        {
            foreach (var g in gates)
            {
                await g.WaitAsync(cancel);
                held++;
            }
            if (staged && Directory.Exists(target))
            {
                throw new ApiException(409, $"an upload of '{name}' is in progress; commit or delete it (DELETE /amql/containers/{name}/upload) first",
                    code: "upload_exists", param: "name");
            }
            if (!staged && Versions(store, @as!).Count > 0)
            {
                throw new ApiException(409, $"the store already holds a container named '{@as}'", code: "container_exists", param: "as");
            }
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            try
            {
                await write(target, cancel);
            }
            catch
            {
                // Nothing half-written is left to be committed or listed.
                try
                {
                    if (Directory.Exists(target)) Directory.Delete(target, recursive: true);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                }
                throw;
            }
            var files = new JsonArray();
            var manifest = new List<ManifestEntry>();
            // A file copied unchanged from a version of the container has the size and modified time that version's record
            // gives it, and so its hashes; only what was written is read back.
            var sources = Versions(store, name).Select(v => Amql.Vindex3.ContainerHashes.Load(Amql.Vindex3.ContainerHashes.PathIn(v.Dir))).ToList();
            string record = staged ? Path.Combine(target, IncomingHashes) : Amql.Vindex3.ContainerHashes.PathIn(target);
            var hashes = Amql.Vindex3.ContainerHashes.Load(record);
            foreach (var (relative, path) in ContainerFiles(target).OrderBy(f => f.Key, StringComparer.Ordinal))
            {
                long bytes = new FileInfo(path).Length;
                manifest.Add(new ManifestEntry(relative, bytes));
                var h = sources.Select(s => s.Of(relative, path)).FirstOrDefault(x => x is not null)
                        ?? await Amql.Vindex3.ContainerHashes.TakeAsync(path, cancel);
                hashes.Set(relative, h);
                files.Add(new JsonObject { ["path"] = relative, ["bytes"] = bytes, ["sha256"] = h.Sha256 });
            }
            hashes.Save(record);
            if (staged)
            {
                WriteManifest(target, manifest);
            }
            return new StagedWrite(staged ? name : @as!, staged, target, files);
        }
        finally
        {
            for (int i = held - 1; i >= 0; i--)
            {
                gates[i].Release();
            }
        }
    }

    // ── an update's commit that drops adapters (docs/server.md, "Updating a container in place") ──

    /// <summary>The commit's <c>"drop_adapters"</c>: adapter names, none when left out.</summary>
    private static List<string> DropList(JsonElement body)
    {
        if (!body.TryGetProperty("drop_adapters", out var list) || list.ValueKind == JsonValueKind.Null)
        {
            return [];
        }
        if (list.ValueKind != JsonValueKind.Array || list.EnumerateArray().Any(a => a.ValueKind != JsonValueKind.String))
        {
            throw new ApiException(400, "'drop_adapters' lists adapter names: [\"r-…\", …]", param: "drop_adapters");
        }
        return list.EnumerateArray().Select(a => a.GetString()!).Distinct(StringComparer.Ordinal).ToList();
    }

    /// <summary>The adapter names a model runs: as loaded, or as its settings will load them.</summary>
    private static HashSet<string> Running(ServedModel model)
    {
        ModelHost? host;
        ConfiguredModel spec;
        lock (model.Sync)
        {
            host = model.State == ModelState.Loaded ? model.Host : null;
            spec = model.Spec;
        }
        return host is not null
            ? host.AdapterNames.Concat(host.Loras.Select(l => l.Name)).ToHashSet(StringComparer.Ordinal)
            : (spec.Adapters ?? Amql.Entail.ShippedAdapters.List(spec.Path)).Concat((spec.Loras ?? []).Select(l => l.Path))
                .Select(TextGenerator.LiveAdapterName).ToHashSet(StringComparer.Ordinal);
    }

    /// <summary>Why <paramref name="drop"/> cannot be applied, or null: it needs an update of a container that models
    /// are served from, and each name must be an adapter one of them runs.</summary>
    private static string? CheckDrop(ModelRegistry registry, List<ServedModel> users, List<string> drop)
    {
        if (users.Count == 0)
        {
            return "'drop_adapters' takes adapters away from the models served from the container: it needs \"update\": true and a container that is served";
        }
        var running = users.SelectMany(Running).ToHashSet(StringComparer.Ordinal);
        return drop.FirstOrDefault(d => !running.Contains(d)) is { } unknown
            ? $"no model served from the container runs an adapter named '{unknown}' ({string.Join(", ", users.Select(u => u.Id))})"
            : null;
    }

    /// <summary>A model's settings on the new files without the dropped adapters. A dropped LoRA leaves its list. A
    /// dropped Entail adapter in a list of its own is replaced in its place by the new container's adapter of that name
    /// when it carries one (it was folded in), and leaves otherwise; with no list of its own the model runs the
    /// container's adapters, which now include those folded in.</summary>
    private static ConfiguredModel Dropped(ConfiguredModel spec, List<string> drop, string final)
    {
        if (drop.Count == 0)
        {
            return spec with { Path = final };
        }
        var carried = Amql.Entail.ShippedAdapters.List(final).ToDictionary(d => Path.GetFileName(d), StringComparer.Ordinal);
        var adapters = spec.Adapters?.Select(d => drop.Contains(TextGenerator.LiveAdapterName(d))
                ? carried.TryGetValue(TextGenerator.LiveAdapterName(d), out var own) ? own : null
                : d).OfType<string>().ToList();
        var loras = spec.Loras?.Where(l => !drop.Contains(TextGenerator.LiveAdapterName(l.Path))).ToList();
        return spec with { Path = final, Adapters = adapters, Loras = loras };
    }

    /// <summary>Whether a model's effective weights are the same on the new files with the LoRAs its new settings
    /// <paramref name="target"/> name (<see cref="EffectiveWeights"/>), compared before anything is swapped; null
    /// fields when it could not be told.</summary>
    private static JsonObject Effective(ModelRegistry registry, ServedModel model, string final, ConfiguredModel target)
    {
        ModelHost? host;
        ConfiguredModel spec;
        lock (model.Sync)
        {
            host = model.State == ModelState.Loaded ? model.Host : null;
            spec = model.Spec;
        }
        var o = new JsonObject { ["model"] = model.Id, ["unchanged"] = null, ["device"] = null, ["managed"] = null };
        var before = host is not null
            ? host.Loras.Select(l => (l.Name, l.Dir, l.Weight)).ToList()
            : (spec.Loras ?? []).Select(l => (Name: TextGenerator.LiveAdapterName(l.Path), Dir: l.Path, l.Weight)).ToList();
        var after = (target.Loras ?? []).Select(l => (Dir: l.Path, l.Weight)).ToList();
        try
        {
            if (!string.Equals(Path.GetFullPath(registry.ResolvePath(spec)), Path.GetFullPath(spec.Path), StringComparison.OrdinalIgnoreCase))
            {
                o["not_compared"] = "the model is served from a copy converted at load, not the stored weights";
                return o;
            }
            var c = EffectiveWeights.Compare(spec.Path, before.Select(l => (l.Dir, l.Weight)).ToList(), final, after);
            o["unchanged"] = c.Unchanged;
            o["device"] = c.Device;
            o["managed"] = c.Managed;
            o["first_difference"] = c.FirstDifference;
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            o["not_compared"] = e.Message;
        }
        return o;
    }

    /// <summary>True only when every model served from the container was compared and its effective weights are the
    /// same bit for bit on both paths; false when any differ; null when none was compared or one could not be.</summary>
    private static bool? EffectiveUnchanged(JsonArray effective)
    {
        var values = effective.Select(e => e?["unchanged"]?.GetValue<bool>()).ToList();
        return values.Count == 0 ? null : values.Any(v => v == false) ? false : values.All(v => v == true) ? true : null;
    }

    /// <summary>The index without its fold record: a fold that changed only weights is still a weights-only update.</summary>
    private static JsonNode? WithoutFoldRecord(JsonNode? index)
    {
        (index as JsonObject)?.Remove(ContainerFold.RecordKey);
        return index;
    }
}
