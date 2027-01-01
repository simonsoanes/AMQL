using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// What is inside a model's container, read here and answered as JSON, so a client on another machine can look
/// into a model without its files (docs/server.md, "Exploring a model"):
/// <list type="bullet">
/// <item><c>GET /amql/models/{id}/explore</c>: the container's index, components and layers, objects, edges and the
/// adapters it carries (<see cref="ContainerDescription.Describe"/>), with the model's state, the adapters it runs
/// now and those it has and does not (<c>running.inactive</c>), each described from its folder, and its dynamic adapters.</item>
/// <item><c>GET /amql/models/{id}/explore/tensors?object=</c>: an object's tensors (name, dtype, shape, bytes).</item>
/// <item><c>GET /amql/models/{id}/explore/tensor?object=&amp;name=&amp;rows=&amp;cols=</c>: a window of a tensor's values with
/// statistics over all of it.</item>
/// <item><c>GET /amql/models/{id}/explore/experts?concept=</c> (or <c>?layer=&amp;expert=</c>, or neither): the values of its
/// expert map (<see cref="ExpertMapDescription"/>), for a concept, for one expert, or what each expert is most for.</item>
/// <item>The same four under <c>/amql/containers/{name}/explore</c> for a container of the model store.</item>
/// </list>
/// <para>These read weights and name paths on this host, so they are managed as the model routes are: the API key when
/// one is set, else callers on this machine only. Adapters are changed with the adapter routes (<see cref="AdapterRoutes"/>).</para>
/// </summary>
internal static class ExploreRoutes
{
    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/amql/models/{id}/explore", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var model = registry.Find(id) ?? throw ModelRegistry.NotFound(id);
            ModelHost? host;
            string state;
            lock (model.Sync)
            {
                host = model.State == ModelState.Loaded ? model.Host : null;
                state = model.State.ToString().ToLowerInvariant();
            }
            string dir = model.Spec.Path.NotMicromodel(id);
            var answer = await Task.Run(() => Describe(dir));
            answer["model"] = model.Id;
            answer["state"] = state;
            answer["running"] = Running(AdapterRoutes.Listed(model, host), dir);
            answer["running"]!["router"] = host?.Router?.Dir;
            answer["dynamic"] = await Task.Run(() => DynamicAdapterRoutes.Described(registry, settings, id));
            answer.Remove("given");   // the same adapters, as they are now
            return Results.Json(answer, Json);
        });
        app.MapGet("/amql/models/{id}/explore/tensors", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string dir = (registry.Find(id) ?? throw ModelRegistry.NotFound(id)).Spec.Path.NotMicromodel(id);
            return Results.Json(await Tensors(ctx, dir), Json);
        });
        app.MapGet("/amql/models/{id}/explore/tensor", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string dir = (registry.Find(id) ?? throw ModelRegistry.NotFound(id)).Spec.Path.NotMicromodel(id);
            return Results.Json(await Tensor(ctx, dir), Json);
        });
        app.MapGet("/amql/models/{id}/explore/experts", async (HttpContext ctx, string id) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string dir = (registry.Find(id) ?? throw ModelRegistry.NotFound(id)).Spec.Path.NotMicromodel(id);
            return Results.Json(await Experts(ctx, dir), Json);
        });

        app.MapGet("/amql/containers/{name}/explore", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string dir = StoreDir(settings, name);
            var answer = await Task.Run(() => Describe(dir));
            answer["container"] = name;
            return Results.Json(answer, Json);
        });
        app.MapGet("/amql/containers/{name}/explore/tensors", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return Results.Json(await Tensors(ctx, StoreDir(settings, name)), Json);
        });
        app.MapGet("/amql/containers/{name}/explore/tensor", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return Results.Json(await Tensor(ctx, StoreDir(settings, name)), Json);
        });
        app.MapGet("/amql/containers/{name}/explore/experts", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            return Results.Json(await Experts(ctx, StoreDir(settings, name)), Json);
        });
    }

    internal static string StoreDir(ServerSettings settings, string name)
    {
        ModelStoreRoutes.CheckName(name);
        string store = settings.ModelStore ?? throw new ApiException(501, "this server has no model store: start it with --model-store <folder>",
            "not_implemented", "no_model_store");
        string dir = ModelStoreRoutes.CurrentDir(store, name);
        return File.Exists(Path.Combine(dir, "index.json")) ? dir.NotMicromodel(name)
            : throw new ApiException(404, $"the model store holds no container '{name}'", code: "container_not_found", param: "name");
    }

    private static JsonObject Describe(string dir)
    {
        try
        {
            return ContainerDescription.Describe(dir);
        }
        catch (Exception e) when (e is Amql.Vindex3.ContainerException or IOException or JsonException)
        {
            throw new ApiException(422, $"{dir} could not be read as a container: {e.Message}", code: "container_unreadable");
        }
    }

    // The adapters the model runs (or will run when loaded), each with what its folder holds.
    private static JsonObject Running(JsonObject listed, string containerDir)
    {
        foreach (string kind in new[] { "entail", "lora", "inactive" })
        {
            if (listed[kind] is not JsonArray list)
            {
                continue;
            }
            foreach (var item in list.OfType<JsonObject>())
            {
                if (item["path"]?.GetValue<string>() is { } path && item["name"]?.GetValue<string>() is { } name)
                {
                    var described = ContainerDescription.Adapter(path, name, kind == "entail" || (string?)item["kind"] == "entail" ? containerDir : null);
                    foreach (var (key, value) in described.ToList())
                    {
                        if (!item.ContainsKey(key))
                        {
                            described.Remove(key);
                            item[key] = value;
                        }
                    }
                }
            }
        }
        return listed;
    }

    private static async Task<JsonObject> Tensors(HttpContext ctx, string dir)
    {
        string obj = ctx.Request.Query["object"].FirstOrDefault()
            ?? throw new ApiException(400, "name the object: ?object=", param: "object");
        try
        {
            var tensors = await Task.Run(() => ContainerDescription.Tensors(dir, obj));
            return new JsonObject { ["object"] = obj, ["tensors"] = tensors };
        }
        catch (Exception e) when (e is Amql.Vindex3.ContainerException or KeyNotFoundException or InvalidOperationException or IOException)
        {
            throw new ApiException(404, $"no tensors for object '{obj}': {e.Message}", code: "object_not_found", param: "object");
        }
    }

    private static async Task<JsonObject> Experts(HttpContext ctx, string dir)
    {
        int? Number(string key) => ctx.Request.Query[key].FirstOrDefault() is not { Length: > 0 } text ? null
            : int.TryParse(text, out int n) ? n : throw new ApiException(400, $"{key} is a number", param: key);
        string? concept = ctx.Request.Query["concept"].FirstOrDefault() is { Length: > 0 } c ? c : null;
        int? layer = Number("layer"), expert = Number("expert");
        try
        {
            return await Task.Run(() => ExpertMapDescription.Values(dir, concept, layer, expert));
        }
        catch (KeyNotFoundException e)
        {
            throw new ApiException(404, e.Message, code: "expert_not_found");
        }
        catch (InvalidDataException e)
        {
            throw new ApiException(422, e.Message, code: "expert_map_unreadable");
        }
    }

    private static async Task<JsonObject> Tensor(HttpContext ctx, string dir)
    {
        var q = ctx.Request.Query;
        string obj = q["object"].FirstOrDefault() ?? throw new ApiException(400, "name the object: ?object=", param: "object");
        string name = q["name"].FirstOrDefault() ?? throw new ApiException(400, "name the tensor: ?name=", param: "name");
        int rows = int.TryParse(q["rows"].FirstOrDefault(), out int r) ? r : ContainerDescription.DefaultRows;
        int cols = int.TryParse(q["cols"].FirstOrDefault(), out int c) ? c : ContainerDescription.DefaultCols;
        try
        {
            return await Task.Run(() => ContainerDescription.Tensor(dir, obj, name, rows, cols));
        }
        catch (Exception e) when (e is Amql.Vindex3.ContainerException or KeyNotFoundException or InvalidOperationException or IOException)
        {
            throw new ApiException(404, $"tensor '{name}' of '{obj}' could not be read: {e.Message}", code: "tensor_not_found", param: "name");
        }
    }
}
