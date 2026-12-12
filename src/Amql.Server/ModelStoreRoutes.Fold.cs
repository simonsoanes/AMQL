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
            if (!body.TryGetProperty("adapters", out var list) || list.ValueKind != JsonValueKind.Array || list.GetArrayLength() == 0 ||
                list.EnumerateArray().Any(a => a.ValueKind != JsonValueKind.String))
            {
                throw new ApiException(400, "'adapters' lists the names of the model's adapters to fold: [\"r-…\", …]", param: "adapters");
            }
            var names = list.EnumerateArray().Select(a => a.GetString()!).ToList();
            string? @as = body.TryGetProperty("as", out var a) ? a.ValueKind == JsonValueKind.String ? a.GetString()
                : throw new ApiException(400, "'as' is a container name", param: "as") : null;
            bool staged = @as is null || string.Equals(@as, name, StringComparison.OrdinalIgnoreCase);
            if (!staged)
            {
                CheckName(@as!);
            }

            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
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

            string target = staged ? IncomingDir(store, name) : Path.Combine(store, @as!);
            var gate = Locks.GetOrAdd(staged ? name : @as!, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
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
                FoldReport report;
                try
                {
                    report = await Task.Run(() => ContainerFold.Fold(served, loras, entail, target, ctx.RequestAborted), ctx.RequestAborted);
                }
                catch (MergeException e)
                {
                    throw new ApiException(400, e.Message, code: "fold_refused", param: "adapters");
                }
                var files = new JsonArray();
                var manifest = new List<ManifestEntry>();
                foreach (var (relative, path) in ContainerFiles(target).OrderBy(f => f.Key, StringComparer.Ordinal))
                {
                    long bytes = new FileInfo(path).Length;
                    manifest.Add(new ManifestEntry(relative, bytes));
                    files.Add(new JsonObject { ["path"] = relative, ["bytes"] = bytes, ["sha256"] = await HashAsync(path, ctx.RequestAborted) });
                }
                if (staged)
                {
                    // An upload every byte of which has arrived: committed as any update is.
                    WriteManifest(target, manifest);
                }
                ServerApp.Log($"store: folded {string.Join(", ", names)} of {id} into {(staged ? $"an update of '{name}', staged" : $"'{@as}'")} " +
                              $"({report.Tensors.Count} tensors, {report.Segments.Count} segments rewritten)");
                var answer = new JsonObject
                {
                    ["object"] = "container.fold",
                    ["name"] = staged ? name : @as,
                    ["model"] = id,
                    ["from"] = served,
                    ["staged"] = staged,
                    ["path"] = staged ? null : target,
                    ["loras"] = new JsonArray(loras.Select(l => (JsonNode?)new JsonObject { ["name"] = l.Name, ["weight"] = l.Weight }).ToArray()),
                    ["entail"] = new JsonArray(entail.Select(e => (JsonNode?)e.Name).ToArray()),
                    ["tensors"] = new JsonObject(report.Tensors.Select(t => KeyValuePair.Create(t.Key, (JsonNode?)t.Stored))),
                    ["adapters_carried"] = new JsonArray(report.Adapters.Select(x => (JsonNode?)x).ToArray()),
                    ["notes"] = new JsonArray(report.Notes.Select(x => (JsonNode?)x).ToArray()),
                    ["files"] = files,
                };
                return Results.Json(answer, Json, statusCode: 201);
            }
            finally
            {
                gate.Release();
            }
        });
    }
}
