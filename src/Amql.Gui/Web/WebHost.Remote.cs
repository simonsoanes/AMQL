using System.Collections.Concurrent;
using System.IO;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;

namespace Amql.Gui.Web;

/// <summary>
/// The web UI's remote servers and clusters: the same <see cref="RemoteServers"/>, <see cref="RemoteServer"/> and
/// <see cref="ClusterModel"/> the window's Remote server pages and Clusters card use. A cluster is addressed by its
/// server: <c>local</c> for this machine's (<see cref="Clusters.Current"/>), or a remote server's id.
/// </summary>
public static partial class WebHost
{
    private static readonly ConcurrentDictionary<string, WebTransfer> Transfers = new();

    private static void MapRemote(WebApplication app)
    {
        app.MapGet("/api/remotes", () => Results.Json(RemoteServers.All.Select(r => new
        {
            id = r.Settings.Id, name = r.Settings.Name, url = r.Settings.Url, label = r.Label, hasKey = r.Settings.ProtectedKey is not null, sendHfToken = r.Settings.SendHfToken,
        }), Json));

        // Checks an address and key without saving anything (the connect dialog's Test).
        app.MapPost("/api/remotes/check", async (HttpRequest req, CancellationToken cancel) =>
        {
            var b = await Body(req);
            string? url = RemoteServer.NormalizeUrl(Str(b, "url"), out var problem);
            if (url is null) return Results.BadRequest(new { error = problem });
            string key = Str(b, "key");
            if (key.Length == 0 && Str(b, "id") is { Length: > 0 } id && RemoteServers.Find(id) is { } known) key = known.Key ?? "";
            return Results.Json(await RemoteServer.CheckAsync(new ServerClient(url, key), cancel), Json);
        });

        // Adds a server, or with an id changes one. An empty key keeps the saved one unless clearKey is set.
        app.MapPost("/api/remotes/save", async (HttpRequest req) =>
        {
            var b = await Body(req);
            string? url = RemoteServer.NormalizeUrl(Str(b, "url"), out var problem);
            if (url is null) return Results.BadRequest(new { error = problem });
            string name = Str(b, "name"), key = Str(b, "key");
            bool clearKey = b?["clearKey"]?.GetValue<bool>() == true;
            bool sendHfToken = b?["sendHfToken"]?.GetValue<bool>() == true;
            RemoteServer server;
            if (Str(b, "id") is { Length: > 0 } id)
            {
                server = RemoteServers.Find(id) ?? throw new BadHttpRequestException("no such server", 404);
                if (key.Length == 0 && !clearKey) key = server.Key ?? "";
                OnUi(() => RemoteServers.Update(server, name, url, key, sendHfToken));
            }
            else
            {
                server = null!;
                OnUi(() => server = RemoteServers.Add(name, url, key, sendHfToken));
            }
            return Results.Json(new { id = server.Settings.Id }, Json);
        });
        app.MapPost("/api/remotes/{id}/remove", (string id) =>
        {
            if (RemoteServers.Find(id) is not { } r) return Results.NotFound();
            OnUi(() => RemoteServers.Remove(r));
            return Results.Ok();
        });

        // What the Remote server page shows: its machine, models and model store.
        app.MapGet("/api/remotes/{id}/overview", async (string id, CancellationToken cancel) =>
        {
            if (RemoteServers.Find(id) is not { } r) return Results.NotFound();
            var client = r.Client;
            var models = client.GetRemoteModelsAsync(cancel);
            var system = client.GetSystemAsync(cancel);
            var store = client.GetStoreAsync(cancel);
            await Task.WhenAll(models, system, store);
            return Results.Json(new
            {
                id, label = r.Label, url = r.Settings.Url,
                models = Result(models.Result, list => list.Select(m => new
                {
                    m.Id, m.Info.State, m.Info.Error, m.Info.InFlight, m.Capabilities,
                    cluster = m.Info.Cluster is null ? null : ClusterModel.StateText(m.Info, DateTimeOffset.Now),
                })),
                system = Result(system.Result, s => s),
                store = Result(store.Result, s => s),
            }, Json);
        });
        app.MapPost("/api/remotes/{id}/models/{model}/{action}", async (string id, string model, string action, CancellationToken cancel) =>
        {
            if (RemoteServers.Find(id) is not { } r) return Results.NotFound();
            var c = r.Client;
            string? error = action switch
            {
                "load" => (await c.LoadModelAsync(model, cancel)).Error,
                "unload" => (await c.UnloadModelAsync(model, cancel)).Error,
                "remove" => (await c.RemoveModelAsync(model, cancel)).Error,
                _ => "unknown action",
            };
            return error is null ? Results.Ok() : Results.BadRequest(new { error });
        });
        app.MapPost("/api/remotes/{id}/store/delete", async (string id, HttpRequest req, CancellationToken cancel) =>
        {
            if (RemoteServers.Find(id) is not { } r) return Results.NotFound();
            var res = await r.Client.DeleteContainerAsync(Str(await Body(req), "name"), cancel);
            return res.Ok ? Results.Ok() : Results.BadRequest(new { error = res.Error });
        });

        // Sends a local container to the server's store, then (optionally) adds it as a model there and loads it.
        app.MapPost("/api/remotes/{id}/send", async (string id, HttpRequest req) =>
        {
            if (RemoteServers.Find(id) is not { } r) return Results.NotFound();
            var b = await Body(req);
            string path = Str(b, "path");
            if (!File.Exists(Path.Combine(path, "index.json"))) return Results.BadRequest(new { error = "that folder is not a container" });
            string name = Str(b, "name") is { Length: > 0 } n ? n : ContainerTransfer.StoreName(path);
            if (ContainerTransfer.ValidateName(name) is { } bad) return Results.BadRequest(new { error = bad });
            bool update = b?["update"]?.GetValue<bool>() == true;
            bool replace = update || b?["replace"]?.GetValue<bool>() == true;
            string? modelId = Str(b, "modelId") is { Length: > 0 } m ? m : null;
            bool load = b?["load"]?.GetValue<bool>() == true;

            var t = new WebTransfer(Guid.NewGuid().ToString("N")[..10], r.Label, name);
            Transfers[t.Id] = t;
            _ = Task.Run(async () =>
            {
                try
                {
                    var files = ContainerTransfer.Files(path);
                    var progress = new Progress<TransferProgress>(p => { t.Phase = p.Phase; t.Done = p.Done; t.Total = p.Total; t.File = p.File; });
                    var outcome = await ContainerTransfer.SendAsync(files, new TransferHashes(), name, new TransferTarget(r.Label, r.Client), replace, progress, t.Cancel.Token, update);
                    t.Message = outcome.Message;
                    t.Ok = outcome.Ok;
                    if (outcome is { Ok: true, Stored: { } stored } && modelId is not null && !update)
                    {
                        var local = Clusters.NewRun(ModelLibrary.Describe(path)).Entry;
                        var put = await r.Client.PutModelAsync(modelId, ContainerTransfer.RemoteEntry(local, stored.Path, load), t.Cancel.Token);
                        t.Message = put.Ok ? $"Sent; {modelId} is on {r.Label} ({put.Value!.State})." : $"Sent, but adding {modelId} failed: {put.Error}";
                        t.Ok = put.Ok;
                    }
                }
                catch (OperationCanceledException)
                {
                    t.Message = "Cancelled: what arrived is kept, and a later send resumes it.";
                    t.Ok = false;
                }
                catch (Exception e)
                {
                    t.Message = e.Message;
                    t.Ok = false;
                }
                t.Finished = true;
            });
            return Results.Json(new { id = t.Id }, Json);
        });
        app.MapGet("/api/transfers", () => Results.Json(Transfers.Values.OrderByDescending(t => t.Started), Json));
        app.MapPost("/api/transfers/{id}/cancel", (string id) =>
        {
            if (!Transfers.TryGetValue(id, out var t)) return Results.NotFound();
            t.Cancel.Cancel();
            return Results.Ok();
        });
    }

    private static void MapClusters(WebApplication app)
    {
        app.MapGet("/api/clusters/{target}", async (string target, bool? probe, CancellationToken cancel) =>
        {
            if (ClusterOf(target) is not { } c) return Results.NotFound();
            await OnUiAsync(async () => { await c.RefreshAsync(cancel); if (probe == true) await c.ProbeAsync(cancel: cancel); return 0; });
            var s = c.Settings;
            return Results.Json(new
            {
                local = target == "local",
                c.Unavailable, c.RefreshError, c.ProbeError, c.ProbeUnsupported, c.PlanUnsupported, c.Probing, c.Build,
                settings = new { s.AcceptJoins, s.ListenAddress, s.ListenPort, s.CapacityGb, s.HasKey },
                info = c.Info,
                servers = s.Servers.Select((x, i) => new { index = i, x.Name, x.Address, x.Label, x.HasOwnKey, probe = c.Summarize(x.Address) }),
                models = c.Models.Select(m => new
                {
                    m.Id, m.State, m.Error, m.InFlight,
                    distributed = m.Cluster is not null,
                    stateText = m.Cluster is null ? null : ClusterModel.StateText(m, DateTimeOffset.Now),
                    nodes = m.Cluster?.Nodes.Select(c.NodeText),
                }),
            }, Json);
        });
        app.MapPost("/api/clusters/{target}/servers", async (string target, HttpRequest req) =>
        {
            if (ClusterOf(target) is not { } c) return Results.NotFound();
            var b = await Body(req);
            int? index = b?["index"]?.GetValue<int?>();
            string? error = null;
            OnUi(() => error = c.SaveServer(index, Str(b, "name"), Str(b, "address"), Str(b, "key"), b?["useThisServersKey"]?.GetValue<bool>() == true));
            return error is null ? Results.Ok() : Results.BadRequest(new { error });
        });
        app.MapPost("/api/clusters/{target}/servers/{index:int}/remove", (string target, int index) =>
        {
            if (ClusterOf(target) is not { } c) return Results.NotFound();
            OnUi(() => c.RemoveServer(index));
            return Results.Ok();
        });
        // This machine's own part: accept joins, where, what it gives (used at the next server start).
        app.MapPost("/api/clusters/local/settings", async (HttpRequest req) =>
        {
            var b = await Body(req);
            var s = Clusters.Current.Settings;
            string address = Str(b, "listenAddress") is { Length: > 0 } a ? a : s.ListenAddress;
            int port = b?["listenPort"]?.GetValue<int?>() ?? s.ListenPort;
            if (ClusterModel.ValidateListen(address, port) is { } bad) return Results.BadRequest(new { error = bad });
            OnUi(() =>
            {
                if (b?["acceptJoins"]?.GetValue<bool>() is { } on) s.AcceptJoins = on;
                s.ListenAddress = address.Trim();
                s.ListenPort = port;
                if (b is JsonObject o && o.ContainsKey("capacityGb")) s.CapacityGb = o["capacityGb"]?.GetValue<double?>();
                AppSettings.Current.Save();
            });
            return Results.Ok(new { message = "Saved: used when the server next starts." });
        });
        app.MapPost("/api/clusters/{target}/key", async (string target, HttpRequest req, CancellationToken cancel) =>
        {
            if (ClusterOf(target) is not { } c) return Results.NotFound();
            var b = await Body(req);
            var outcome = b?["clear"]?.GetValue<bool>() == true ? await OnUiAsync(() => c.ClearKeyAsync(cancel)) : await OnUiAsync(() => c.SetKeyAsync(Str(b, "key"), cancel));
            return Results.Json(outcome, Json);
        });
        app.MapPost("/api/clusters/{target}/preview", async (string target, HttpRequest req, CancellationToken cancel) =>
        {
            if (ClusterOf(target) is not { } c) return Results.NotFound();
            var run = ReadRun(target, await Body(req));
            if (c.Validate(run) is { } bad) return Results.Json(RunPreview.Failed(bad), Json);
            return Results.Json(await OnUiAsync(() => c.PreviewAsync(run, cancel)), Json);
        });
        app.MapPost("/api/clusters/{target}/apply", async (string target, HttpRequest req, CancellationToken cancel) =>
        {
            if (ClusterOf(target) is not { } c) return Results.NotFound();
            var run = ReadRun(target, await Body(req));
            if (c.Validate(run) is { } bad) return Results.Json(new ActionOutcome(false, bad), Json);
            return Results.Json(await OnUiAsync(() => c.ApplyAsync(run, cancel)), Json);
        });
        app.MapPost("/api/clusters/{target}/models/{model}/{action}", async (string target, string model, string action, CancellationToken cancel) =>
        {
            if (ClusterOf(target) is not { } c) return Results.NotFound();
            var outcome = action switch
            {
                "retry" => await OnUiAsync(() => c.RetryAsync(model, cancel)),
                "local" => await OnUiAsync(() => c.RunLocallyAsync(model, cancel)),
                "unload" => await OnUiAsync(() => c.UnloadAsync(model, cancel)),
                _ => new ActionOutcome(false, "unknown action"),
            };
            return Results.Json(outcome, Json);
        });
    }

    /// <summary>The run a form asks for. On this machine a model may be any container found here (its --config entry
    /// lets the server list it); on a remote server, only one that server lists already.</summary>
    private static ClusterRun ReadRun(string target, JsonNode? b)
    {
        string model = Str(b, "model");
        ClusterRun run;
        if (target == "local" && Str(b, "path") is { Length: > 0 } path)
        {
            run = Clusters.NewRun(ModelLibrary.Describe(path));
        }
        else
        {
            run = new ClusterRun(model, null);
        }
        foreach (var n in b?["nodes"] as JsonArray ?? [])
        {
            if (n?.GetValue<string>() is { } a) run.Tick(a, true);
        }
        if (b?["capacities"] is JsonObject caps)
        {
            foreach (var (a, v) in caps)
            {
                if (v?.ToString() is { Length: > 0 } s) run.Capacities[a] = s;
            }
        }
        run.CoordinatorCapacity = Str(b, "coordinatorCapacity");
        run.ThisServer = b?["thisServer"]?.GetValue<bool>() ?? true;
        run.Context = Str(b, "context");
        return run;
    }

    private static ClusterModel? ClusterOf(string target) =>
        target == "local" ? Clusters.Current : RemoteServers.Find(target)?.Cluster;

    private static object Result<T, TOut>(ApiResult<T> r, Func<T, TOut> map) =>
        r.Ok ? new { ok = true, value = (object?)map(r.Value!), error = (string?)null, r.Code }
             : new { ok = false, value = (object?)null, r.Error, r.Code };

    private static async Task<JsonNode?> Body(HttpRequest req)
    {
        try { return await JsonNode.ParseAsync(req.Body); }
        catch (System.Text.Json.JsonException) { return null; }
    }

    private static string Str(JsonNode? b, string name) => b?[name]?.GetValue<string>()?.Trim() ?? "";

    /// <summary>Runs a change to shared settings where the front ends expect it (their UI thread), and waits.</summary>
    private static void OnUi(Action action)
    {
        var done = new ManualResetEventSlim();
        Exception? error = null;
        UiThread.Run(() =>
        {
            try { action(); } catch (Exception e) { error = e; } finally { done.Set(); }
        });
        done.Wait();
        if (error is not null) throw error;
    }

    /// <summary>Starts a cluster call on the front end's thread: the window's and the text UI's cluster views redraw
    /// from <see cref="ClusterModel.Changed"/> as it fires, and their dispatcher brings the rest of the call back there.</summary>
    private static Task<T> OnUiAsync<T>(Func<Task<T>> call)
    {
        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        UiThread.Run(async () =>
        {
            try { tcs.SetResult(await call()); } catch (Exception e) { tcs.SetException(e); }
        });
        return tcs.Task;
    }

    private sealed class WebTransfer(string id, string target, string container)
    {
        public string Id { get; } = id;
        public string Target { get; } = target;
        public string Container { get; } = container;
        public DateTime Started { get; } = DateTime.UtcNow;
        public string Phase { get; set; } = "starting";
        public long Done { get; set; }
        public long Total { get; set; }
        public string? File { get; set; }
        public string? Message { get; set; }
        public bool? Ok { get; set; }
        public bool Finished { get; set; }
        [System.Text.Json.Serialization.JsonIgnore]
        public CancellationTokenSource Cancel { get; } = new();
    }
}
