using System.IO.Compression;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Merge;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;

namespace Amql.Server;

// ── a new named expert in every routed layer of a store container (docs/expert-training.md, "Adding an expert") ──

internal static partial class ModelStoreRoutes
{
    /// <summary>
    /// <c>POST /amql/containers/{name}/experts</c>: writes the store's container <c>name</c> with a new expert in every routed
    /// layer (<see cref="NewExpert"/>), made here from <c>{"name", "from": concept}</c> and/or <c>"from_experts": ["layer:expert", …]</c>,
    /// or an <c>amql-expert-v1</c> adapter sent as a zip (<c>Content-Type: application/zip</c>, <c>?as=</c> optional). With
    /// <c>as</c> another name the result is a new container under it; left out, it is staged as an update of <c>name</c>, committed
    /// (<c>POST …/commit</c> with <c>"update": true</c>) as a fold is, which loads the models served from it again: a new expert
    /// changes the model's shapes, so it never goes in beside a served model.
    /// <c>GET /amql/containers/{name}/experts</c> lists the experts added to the newest version.
    /// </summary>
    private static void MapExperts(WebApplication app, ServerSettings settings)
    {
        app.MapGet("/amql/containers/{name}/experts", (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            CheckName(name);
            string dir = CurrentDir(Store(settings), name);
            if (!File.Exists(Path.Combine(dir, "index.json")))
            {
                throw new ApiException(404, $"the store has no container '{name}'", code: "container_not_found", param: "name");
            }
            var index = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "index.json")))!.AsObject();
            return Results.Json(new JsonObject
            {
                ["object"] = "container.experts",
                ["name"] = name,
                ["added"] = index[NewExpert.RecordKey]?.DeepClone() ?? new JsonArray(),
            }, Json);
        });

        app.MapPost("/amql/containers/{name}/experts", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            CheckName(name);
            string source = CurrentDir(store, name);
            if (!File.Exists(Path.Combine(source, "index.json")))
            {
                throw new ApiException(404, $"the store has no container '{name}'", code: "container_not_found", param: "name");
            }
            string? @as;
            Func<ExpertAdapter> make;
            string? unpacked = null;
            try
            {
                if (ctx.Request.ContentType?.StartsWith("application/zip", StringComparison.OrdinalIgnoreCase) == true)
                {
                    if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
                    {
                        limit.MaxRequestBodySize = null;
                    }
                    @as = ctx.Request.Query["as"].FirstOrDefault() is { Length: > 0 } q ? q : null;
                    unpacked = Path.Combine(Path.GetTempPath(), "amql-expert-" + Guid.NewGuid().ToString("n"));
                    string zip = unpacked + ".zip";
                    try
                    {
                        await using (var file = File.Create(zip))
                        {
                            await ctx.Request.Body.CopyToAsync(file, ctx.RequestAborted);
                        }
                        ZipFile.ExtractToDirectory(zip, unpacked);
                    }
                    catch (InvalidDataException e)
                    {
                        throw new ApiException(400, $"the body is not a zip archive: {e.Message}", code: "invalid_adapter");
                    }
                    finally
                    {
                        File.Delete(zip);
                    }
                    string dir = Directory.GetFiles(unpacked).Length == 0 && Directory.GetDirectories(unpacked) is [var only] ? only : unpacked;
                    if (!ExpertAdapter.IsOne(dir))
                    {
                        throw new ApiException(400, $"the zip holds no {ExpertAdapter.Format} adapter ({ExpertAdapter.ConfigFile} naming that format)", code: "invalid_adapter");
                    }
                    make = () => ExpertAdapter.Load(dir);
                }
                else
                {
                    using var doc = await ManagementRoutes.Body(ctx, required: true);
                    var body = doc!.RootElement;
                    string? Text(string key) => body.TryGetProperty(key, out var v) && v.ValueKind != JsonValueKind.Null
                        ? v.ValueKind == JsonValueKind.String ? v.GetString() : throw new ApiException(400, $"'{key}' is a string", param: key) : null;
                    string expert = Text("name") ?? throw new ApiException(400, "'name' names the new expert", param: "name");
                    string? concept = Text("from");
                    var from = body.TryGetProperty("from_experts", out var fe) && fe.ValueKind != JsonValueKind.Null
                        ? fe.ValueKind == JsonValueKind.Array && fe.EnumerateArray().All(x => x.ValueKind == JsonValueKind.String)
                            ? fe.EnumerateArray().Select(x => x.GetString()!).ToList()
                            : throw new ApiException(400, "'from_experts' lists source experts as \"layer:expert\"", param: "from_experts")
                        : new List<string>();
                    if (concept is null && from.Count == 0)
                    {
                        throw new ApiException(400, "'from' names a concept of the expert map (its strongest expert in each layer is copied), or 'from_experts' lists a source for every routed layer", param: "from");
                    }
                    @as = Text("as");
                    make = () => NewExpert.Make(source, expert, concept, from);
                }

                NewExpertReport report = null!;
                ExpertAdapter made = null!;
                var written = await WriteStagedAsync(store, name, @as, async (target, cancel) =>
                {
                    try
                    {
                        report = await Task.Run(() => NewExpert.Merge(source, [made = make()], target, cancel: cancel), cancel);
                    }
                    catch (MergeException e)
                    {
                        throw new ApiException(400, e.Message, code: "expert_refused");
                    }
                }, ctx.RequestAborted);
                var (added, index) = report.Experts[0];
                ServerApp.Log($"store: expert '{added}' added as expert {index} of every routed layer of {(written.Staged ? $"an update of '{name}', staged" : $"'{@as}'")}");
                return Results.Json(new JsonObject
                {
                    ["object"] = "container.expert",
                    ["name"] = written.Name,
                    ["expert"] = added,
                    ["index"] = index,
                    ["experts"] = report.ExpertsNow,
                    ["routed_layers"] = made.Layers.Count,
                    ["map_updated"] = report.MapUpdated,
                    ["staged"] = written.Staged,
                    ["path"] = written.Staged ? null : written.Path,
                    ["notes"] = new JsonArray(report.Notes.Select(x => (JsonNode?)x).ToArray()),
                    ["files"] = written.Files,
                }, Json, statusCode: 201);
            }
            finally
            {
                if (unpacked is not null && Directory.Exists(unpacked))
                {
                    try
                    {
                        Directory.Delete(unpacked, recursive: true);
                    }
                    catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                    {
                    }
                }
            }
        });
    }
}
