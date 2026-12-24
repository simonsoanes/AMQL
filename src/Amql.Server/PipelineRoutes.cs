using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

// ── a training pipeline orchestrated from this server (docs/amql-studio.md, "Pipeline") ──
//
// Studio hands a series of training stages over: each step names the server it trains on (this one or another), the
// run there (its data already sent by Studio), the body that starts it and what is made of its result. This server
// starts each step in turn, follows it until it ends, bakes and commits its result, then starts the next one, so the
// series goes on with Studio closed. Keys are held in memory only: what is saved under <train-runs>/.pipelines is
// the steps' states, never a key, a token or a start body. After a restart a pipeline reads as interrupted, and
// Studio hands what is left over again.

/// <summary>One stage of a handed-over pipeline: where it trains, the run, how it starts and what its result makes.</summary>
public sealed record PipelineStep
{
    public required string Id { get; init; }
    public string? Title { get; init; }

    /// <summary>The server the run trains on (<c>http(s)://host:port</c>).</summary>
    public required string Url { get; init; }

    /// <summary>That server's key; memory only.</summary>
    public string? Key { get; init; }

    /// <summary>The run's name there; its data is already there.</summary>
    public required string Run { get; init; }

    /// <summary>The body of <c>POST /amql/training/runs/{run}</c>; memory only (it can hold a token or a key).</summary>
    public required JsonObject Start { get; init; }

    /// <summary><c>update</c> (the container trained gets the weights), <c>new</c> (a new container named
    /// <see cref="As"/>) or <c>none</c> (nothing is baked).</summary>
    public string Result { get; init; } = "update";

    public string? Container { get; init; }
    public string? As { get; init; }
    public bool Best { get; init; }
}

/// <summary>Where one step of a pipeline stands.</summary>
public sealed class PipelineStepState
{
    public string Id { get; set; } = "";
    public string? Title { get; set; }
    public string Run { get; set; } = "";
    public string Url { get; set; } = "";

    /// <summary>waiting, starting, running, baking, done, paused, failed, stopped or interrupted.</summary>
    public string State { get; set; } = "waiting";

    public string? Message { get; set; }
    public DateTimeOffset? Started { get; set; }
    public DateTimeOffset? Ended { get; set; }

    /// <summary>The container the result went into, once baked.</summary>
    public string? Model { get; set; }

    public int Step { get; set; }
    public int TotalSteps { get; set; }
}

/// <summary>What a step's server is asked; HTTP in the server, a fake in the tests.</summary>
public interface IPipelineTarget
{
    /// <summary>Starts the run; throws <see cref="PipelineTargetException"/> when it is refused.</summary>
    Task StartAsync(PipelineStep step, CancellationToken cancel);

    /// <summary>The run's <c>GET /amql/training/runs/{run}</c>; null when the server does not answer.</summary>
    Task<JsonObject?> InfoAsync(PipelineStep step, CancellationToken cancel);

    /// <summary><c>POST …/bake</c>: its answer (<c>name</c>, <c>staged</c>, <c>files</c>).</summary>
    Task<JsonObject> BakeAsync(PipelineStep step, CancellationToken cancel);

    /// <summary><c>POST /amql/containers/{name}/commit</c> of a staged update.</summary>
    Task CommitAsync(PipelineStep step, string name, JsonArray files, CancellationToken cancel);

    Task StopAsync(PipelineStep step, CancellationToken cancel);
}

public sealed class PipelineTargetException(string message, int status = 0) : Exception(message)
{
    public int Status { get; } = status;
}

/// <summary>A pipeline's steps run one after another: started, followed, baked and committed.</summary>
public sealed class PipelineSequence
{
    private readonly object _gate = new();
    private readonly List<PipelineStep> _steps;
    private CancellationTokenSource? _kill;
    private bool _pauseAsked;
    private bool _stopAsked;

    public PipelineSequence(string name, IReadOnlyList<PipelineStep> steps)
    {
        Name = name;
        _steps = [.. steps];
        States = steps.Select(s => new PipelineStepState { Id = s.Id, Title = s.Title, Run = s.Run, Url = s.Url }).ToList();
    }

    /// <summary>For a pipeline read back from its file: its states alone, nothing to run.</summary>
    private PipelineSequence(string name, List<PipelineStepState> states)
    {
        Name = name;
        _steps = [];
        States = states;
    }

    public string Name { get; }
    public List<PipelineStepState> States { get; }

    /// <summary>running, pausing, paused, finished, failed, stopped or interrupted.</summary>
    public string State { get; private set; } = "running";

    public string? Message { get; private set; }
    public DateTimeOffset Created { get; private init; } = DateTimeOffset.UtcNow;
    public DateTimeOffset Updated { get; private set; } = DateTimeOffset.UtcNow;
    public bool Going => State is "running" or "pausing";

    /// <summary>Raised after every change of a state (from the sequence's own task).</summary>
    public event Action<PipelineSequence>? Changed;

    /// <summary>Ends the series after the step that is going: it is followed to its end and baked; the next is not started.</summary>
    public void Pause()
    {
        lock (_gate)
        {
            if (Going)
            {
                _pauseAsked = true;
                State = "pausing";
            }
        }
        Raise();
    }

    /// <summary>Stops the step that is going (its run on its server too) and ends the series.</summary>
    public void Stop()
    {
        lock (_gate)
        {
            _stopAsked = true;      // asked before the series has begun, it stops before the first step
            _kill?.Cancel();
        }
    }

    public async Task RunAsync(Func<PipelineStep, IPipelineTarget> targets, TimeSpan poll, CancellationToken outer = default)
    {
        var kill = CancellationTokenSource.CreateLinkedTokenSource(outer);
        lock (_gate)
        {
            _kill = kill;
            if (_stopAsked)
            {
                kill.Cancel();
            }
        }
        PipelineStepState? current = null;
        PipelineStep? step = null;
        try
        {
            for (int i = 0; i < _steps.Count; i++)
            {
                step = _steps[i];
                current = States[i];
                if (current.State == "done")
                {
                    continue;
                }
                if (_pauseAsked)
                {
                    End("paused", $"Paused before {Label(current)}: hand the rest over again to go on.");
                    return;
                }
                kill.Token.ThrowIfCancellationRequested();     // a stop asked before this step starts it not
                var target = targets(step);
                Set(current, "starting", null);
                current.Started = DateTimeOffset.UtcNow;
                try
                {
                    await target.StartAsync(step, kill.Token);
                }
                catch (PipelineTargetException e)
                {
                    Fail(current, $"{Host(step)} did not start {step.Run}: {e.Message}");
                    return;
                }
                string? end = await FollowAsync(target, step, current, poll, kill.Token);
                if (end != "finished")
                {
                    current.Ended = DateTimeOffset.UtcNow;
                    switch (end)
                    {
                        case "paused":
                            Set(current, "paused", $"{step.Run} paused on {Host(step)}: resume it from its stage.");
                            End("paused", $"{Label(current)} paused: the pipeline waits for it.");
                            break;
                        case "stopped":
                            Set(current, "stopped", $"{step.Run} was stopped on {Host(step)}.");
                            End("stopped", $"{Label(current)} was stopped.");
                            break;
                        default:
                            Fail(current, current.Message ?? $"{step.Run} ended {end ?? "without finishing"} on {Host(step)}.");
                            break;
                    }
                    return;
                }
                if (step.Result != "none")
                {
                    Set(current, "baking", step.Result == "new"
                        ? $"Writing {step.As} into {Host(step)}'s store…"
                        : $"Putting the trained weights into {step.Container} on {Host(step)}…");
                    try
                    {
                        var baked = await target.BakeAsync(step, kill.Token);
                        string name = baked["name"]?.GetValue<string>() ?? step.As ?? step.Container ?? "";
                        if (baked["staged"]?.GetValue<bool>() == true)
                        {
                            await target.CommitAsync(step, name, baked["files"] as JsonArray ?? [], kill.Token);
                        }
                        current.Model = name;
                    }
                    catch (PipelineTargetException e)
                    {
                        Fail(current, $"{step.Run} finished on {Host(step)}, but its result did not go into the store: {e.Message}");
                        return;
                    }
                }
                current.Ended = DateTimeOffset.UtcNow;
                Set(current, "done", current.Model is { Length: > 0 } m ? $"{m} on {Host(step)} holds the result." : null);
            }
            End("finished", null);
        }
        catch (OperationCanceledException) when (kill.IsCancellationRequested && outer.IsCancellationRequested && !_stopAsked)
        {
            // This server is stopping: the run goes on at its own server (hours of training are not thrown away for a
            // restart here); the pipeline reads as interrupted, and Studio hands what is left over again.
            if (current is not null && current.State is "starting" or "running" or "baking")
            {
                Set(current, "interrupted", $"This server stopped while {current.Run} ran; it goes on at its own server.");
            }
            End("interrupted", "The server stopped while the pipeline ran: hand the rest over again from Studio.");
        }
        catch (OperationCanceledException) when (kill.IsCancellationRequested)
        {
            if (current is not null && step is not null && current.State is "starting" or "running" or "baking")
            {
                try
                {
                    using var shortly = new CancellationTokenSource(TimeSpan.FromSeconds(15));
                    await targets(step).StopAsync(step, shortly.Token);
                }
                catch (Exception e) when (e is PipelineTargetException or OperationCanceledException or HttpRequestException)
                {
                    // The run is asked once; what it does is seen on its server.
                }
                current.Ended = DateTimeOffset.UtcNow;
                Set(current, "stopped", $"Stopped from the pipeline on {Host(step)}.");
            }
            End("stopped", "Stopped.");
        }
        catch (Exception e)
        {
            if (current is not null)
            {
                Fail(current, e.Message);
            }
            else
            {
                End("failed", e.Message);
            }
        }
        finally
        {
            lock (_gate)
            {
                _kill = null;
                _steps.Clear();     // the keys and start bodies are not kept past the pipeline's end
            }
            kill.Dispose();
        }
    }

    /// <summary>Follows a started run until it is no longer going: answers its last state.</summary>
    private async Task<string?> FollowAsync(IPipelineTarget target, PipelineStep step, PipelineStepState current, TimeSpan poll, CancellationToken cancel)
    {
        bool lost = false;
        bool seen = false;
        while (true)
        {
            JsonObject? info;
            try
            {
                info = await target.InfoAsync(step, cancel);
            }
            catch (PipelineTargetException e) when (e.Status == 404)
            {
                Set(current, "failed", $"{Host(step)} has no run named {step.Run}.");
                return "failed";
            }
            if (info is null)
            {
                if (!lost)
                {
                    lost = true;
                    Set(current, current.State, $"{Host(step)} does not answer; the run goes on there, and this keeps asking.");
                }
            }
            else
            {
                lost = false;
                string state = info["state"]?.GetValue<string>() ?? "";
                current.Step = Int(info["step"]) ?? current.Step;
                current.TotalSteps = Int(info["totalSteps"]) ?? current.TotalSteps;
                switch (state)
                {
                    case "starting" or "running" or "pausing":
                        seen = true;
                        Set(current, "running", null);
                        break;
                    case "new" when !seen:
                        // Started, not yet seen going.
                        break;
                    case "failed":
                        Set(current, "failed", info["message"]?.GetValue<string>() is { Length: > 0 } said
                            ? $"{step.Run} failed on {Host(step)}: {said}" : $"{step.Run} failed on {Host(step)}.");
                        return state;
                    default:
                        return state;
                }
            }
            await Task.Delay(poll, cancel);
        }
    }

    private static int? Int(JsonNode? n) =>
        n is JsonValue v ? v.TryGetValue<int>(out var i) ? i : v.TryGetValue<long>(out var l) ? (int)l : v.TryGetValue<double>(out var d) ? (int)d : null : null;

    private static string Host(PipelineStep step) => Uri.TryCreate(step.Url, UriKind.Absolute, out var u) ? u.Authority : step.Url;
    private static string Label(PipelineStepState s) => s.Title is { Length: > 0 } t ? t : s.Id;

    private void Set(PipelineStepState s, string state, string? message)
    {
        lock (_gate)
        {
            s.State = state;
            s.Message = message;
            Updated = DateTimeOffset.UtcNow;
        }
        Raise();
    }

    private void Fail(PipelineStepState s, string message)
    {
        s.Ended ??= DateTimeOffset.UtcNow;
        Set(s, "failed", message);
        End("failed", $"{Label(s)}: {message}");
    }

    private void End(string state, string? message)
    {
        lock (_gate)
        {
            State = state;
            Message = message;
            Updated = DateTimeOffset.UtcNow;
        }
        Raise();
    }

    private void Raise() => Changed?.Invoke(this);

    // ── saved and read back: states only ───────────────────────────────

    private static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web) { WriteIndented = true };

    public JsonObject ToJson()
    {
        lock (_gate)
        {
            return new JsonObject
            {
                ["name"] = Name,
                ["state"] = State,
                ["message"] = Message,
                ["created"] = Created,
                ["updated"] = Updated,
                ["steps"] = JsonSerializer.SerializeToNode(States, Options),
            };
        }
    }

    /// <summary>A saved pipeline; one that was going when it was saved reads as interrupted.</summary>
    public static PipelineSequence FromJson(JsonObject o)
    {
        var states = o["steps"]?.Deserialize<List<PipelineStepState>>(Options) ?? [];
        string state = o["state"]?.GetValue<string>() ?? "interrupted";
        var p = new PipelineSequence(o["name"]?.GetValue<string>() ?? "", states)
        {
            Created = o["created"]?.GetValue<DateTimeOffset>() ?? DateTimeOffset.UtcNow,
        };
        p.State = state is "running" or "pausing" ? "interrupted" : state;
        p.Message = state is "running" or "pausing"
            ? "The server restarted while the pipeline ran: hand the rest over again from Studio."
            : o["message"]?.GetValue<string>();
        p.Updated = o["updated"]?.GetValue<DateTimeOffset>() ?? p.Created;
        foreach (var s in states.Where(s => s.State is "starting" or "running" or "baking"))
        {
            s.State = "interrupted";
        }
        return p;
    }

    /// <summary>The steps of a <c>PUT /amql/pipelines/{name}</c> body; throws <see cref="ApiException"/> for a bad one.</summary>
    public static List<PipelineStep> ParseSteps(JsonElement body)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("steps", out var steps) || steps.ValueKind != JsonValueKind.Array)
        {
            throw new ApiException(400, "'steps' is a list of the stages to run", code: "invalid_argument", param: "steps");
        }
        var list = new List<PipelineStep>();
        foreach (var s in steps.EnumerateArray())
        {
            if (s.ValueKind != JsonValueKind.Object)
            {
                throw new ApiException(400, $"step {list.Count + 1} is not an object", code: "invalid_argument", param: "steps");
            }
            string Need(string name) => Str(s, name) is { Length: > 0 } v ? v
                : throw new ApiException(400, $"step {list.Count + 1} has no '{name}'", code: "invalid_argument", param: name);
            string url = Need("url");
            if (!Uri.TryCreate(url, UriKind.Absolute, out var u) || u.Scheme is not ("http" or "https"))
            {
                throw new ApiException(400, $"step {list.Count + 1}: '{url}' is not an http(s) address", code: "invalid_argument", param: "url");
            }
            string run = Need("run");
            if (!TrainingRoutes.ValidName(run))
            {
                throw new ApiException(400, $"step {list.Count + 1}: '{run}' is not a run name", code: "invalid_argument", param: "run");
            }
            if (!s.TryGetProperty("start", out var start) || start.ValueKind != JsonValueKind.Object)
            {
                throw new ApiException(400, $"step {list.Count + 1} has no 'start' body", code: "invalid_argument", param: "start");
            }
            string result = Str(s, "result") ?? "update";
            if (result is not ("update" or "new" or "none"))
            {
                throw new ApiException(400, $"step {list.Count + 1}: 'result' is update, new or none", code: "invalid_argument", param: "result");
            }
            string? @as = Str(s, "as");
            if (result == "new" && @as is not { Length: > 0 })
            {
                throw new ApiException(400, $"step {list.Count + 1} makes a new model but names none in 'as'", code: "invalid_argument", param: "as");
            }
            list.Add(new PipelineStep
            {
                Id = Need("id"), Title = Str(s, "title"), Url = url.TrimEnd('/'), Key = Str(s, "key"), Run = run,
                Start = (JsonObject)JsonNode.Parse(start.GetRawText())!, Result = result,
                Container = Str(s, "container"), As = @as, Best = s.TryGetProperty("best", out var b) && b.ValueKind == JsonValueKind.True,
            });
        }
        if (list.Count == 0)
        {
            throw new ApiException(400, "'steps' is empty", code: "invalid_argument", param: "steps");
        }
        if (list.Select(s => s.Id).Distinct(StringComparer.Ordinal).Count() != list.Count)
        {
            throw new ApiException(400, "two steps have the same id", code: "invalid_argument", param: "steps");
        }
        return list;
    }

    private static string? Str(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}

/// <summary>A step's server over HTTP, with its key.</summary>
internal sealed class HttpPipelineTarget(HttpClient http) : IPipelineTarget
{
    private static string Run(PipelineStep s) => "/amql/training/runs/" + Uri.EscapeDataString(s.Run);

    public async Task StartAsync(PipelineStep step, CancellationToken cancel) =>
        await SendAsync(step, HttpMethod.Post, Run(step), step.Start, cancel);

    public async Task<JsonObject?> InfoAsync(PipelineStep step, CancellationToken cancel)
    {
        try
        {
            return await SendAsync(step, HttpMethod.Get, Run(step), null, cancel);
        }
        catch (PipelineTargetException e) when (e.Status is 0 or >= 500)
        {
            return null;
        }
        catch (HttpRequestException)
        {
            return null;
        }
        catch (TaskCanceledException) when (!cancel.IsCancellationRequested)
        {
            return null;     // timed out
        }
    }

    public async Task<JsonObject> BakeAsync(PipelineStep step, CancellationToken cancel)
    {
        var body = new JsonObject { ["best"] = step.Best };
        if (step.Container is { Length: > 0 } c) body["container"] = c;
        if (step.Result == "new") body["as"] = step.As;
        return await SendAsync(step, HttpMethod.Post, Run(step) + "/bake", body, cancel, long_: true);
    }

    public async Task CommitAsync(PipelineStep step, string name, JsonArray files, CancellationToken cancel)
    {
        var body = new JsonObject { ["files"] = files.DeepClone(), ["replace"] = true, ["update"] = true };
        await SendAsync(step, HttpMethod.Post, "/amql/containers/" + Uri.EscapeDataString(name) + "/commit", body, cancel, long_: true);
    }

    public async Task StopAsync(PipelineStep step, CancellationToken cancel) =>
        await SendAsync(step, HttpMethod.Post, Run(step) + "/stop", new JsonObject(), cancel);

    private async Task<JsonObject> SendAsync(PipelineStep step, HttpMethod method, string path, JsonObject? body, CancellationToken cancel,
        bool long_ = false)
    {
        using var request = new HttpRequestMessage(method, step.Url + path);
        if (step.Key is { Length: > 0 } key)
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }
        if (body is not null)
        {
            request.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        }
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        if (!long_)
        {
            limit.CancelAfter(TimeSpan.FromSeconds(30));
        }
        HttpResponseMessage response;
        try
        {
            response = await http.SendAsync(request, limit.Token);
        }
        catch (HttpRequestException e)
        {
            throw new PipelineTargetException(e.Message);
        }
        using (response)
        {
            string text = await response.Content.ReadAsStringAsync(cancel);
            JsonNode? node = null;
            try
            {
                node = text.Length > 0 ? JsonNode.Parse(text) : null;
            }
            catch (JsonException)
            {
            }
            if (!response.IsSuccessStatusCode)
            {
                string said = node?["error"]?["message"]?.GetValue<string>() ?? $"HTTP {(int)response.StatusCode}";
                throw new PipelineTargetException(said, (int)response.StatusCode);
            }
            return node as JsonObject ?? new JsonObject();
        }
    }
}

internal static class PipelineRoutes
{
    /// <summary>Under the training runs folder: the pipelines' saved states (never a key).</summary>
    public const string Folder = ".pipelines";

    private static readonly TimeSpan Poll = TimeSpan.FromSeconds(3);

    public static void Map(WebApplication app, ServerSettings settings)
    {
        var running = new Dictionary<string, PipelineSequence>(StringComparer.OrdinalIgnoreCase);
        var gate = new object();
        var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        var stopping = app.Lifetime.ApplicationStopping;

        string Root(HttpContext ctx) => Directory.CreateDirectory(Path.Combine(TrainingRoutes.RunsRoot(ctx, settings), Folder)).FullName;

        string FileOf(string root, string name)
        {
            if (!TrainingRoutes.ValidName(name))
            {
                throw new ApiException(400, $"'{name}' is not a pipeline name (letters, digits, '.', '_', '-')", code: "invalid_argument", param: "name");
            }
            return Path.Combine(root, name + ".json");
        }

        var saving = new object();
        void Save(string file, PipelineSequence p)
        {
            // One writer at a time (the request and the sequence's task both save); a failure is never thrown into
            // either: the next change saves it again.
            lock (saving)
            {
                try
                {
                    string tmp = file + ".tmp";
                    File.WriteAllText(tmp, p.ToJson().ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                    File.Move(tmp, file, overwrite: true);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                }
            }
        }

        PipelineSequence? Find(string root, string name)
        {
            lock (gate)
            {
                if (running.TryGetValue(name, out var p))
                {
                    return p;
                }
            }
            string file = FileOf(root, name);
            if (!File.Exists(file))
            {
                return null;
            }
            try
            {
                return JsonNode.Parse(File.ReadAllText(file)) is JsonObject o ? PipelineSequence.FromJson(o) : null;
            }
            catch (Exception e) when (e is IOException or JsonException)
            {
                return null;
            }
        }

        PipelineSequence Need(HttpContext ctx, string name) =>
            Find(Root(ctx), name) ?? throw new ApiException(404, $"no pipeline named '{name}'", code: "pipeline_not_found");

        app.MapGet("/amql/pipelines", (Delegate)((HttpContext ctx) =>
        {
            string root = Root(ctx);
            var list = new JsonArray();
            foreach (var file in Directory.EnumerateFiles(root, "*.json").Order(StringComparer.OrdinalIgnoreCase))
            {
                if (TrainingRoutes.ValidName(Path.GetFileNameWithoutExtension(file)) && Find(root, Path.GetFileNameWithoutExtension(file)) is { } p)
                {
                    list.Add(p.ToJson());
                }
            }
            return Results.Json(new JsonObject { ["pipelines"] = list });
        }));

        app.MapGet("/amql/pipelines/{name}", (Delegate)((HttpContext ctx, string name) => Results.Json(Need(ctx, name).ToJson())));

        app.MapPut("/amql/pipelines/{name}", async (HttpContext ctx, string name) =>
        {
            string root = Root(ctx);
            string file = FileOf(root, name);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var steps = PipelineSequence.ParseSteps(doc!.RootElement);
            var p = new PipelineSequence(name, steps);
            lock (gate)
            {
                if (running.TryGetValue(name, out var old) && old.Going)
                {
                    throw new ApiException(409, $"pipeline '{name}' is going: stop it first", code: "pipeline_busy");
                }
                running[name] = p;
            }
            p.Changed += s => Save(file, s);
            Save(file, p);
            _ = Task.Run(() => p.RunAsync(_ => new HttpPipelineTarget(http), Poll, stopping));
            return Results.Json(p.ToJson(), statusCode: 201);
        });

        app.MapPost("/amql/pipelines/{name}/pause", (Delegate)((HttpContext ctx, string name) =>
        {
            var p = Need(ctx, name);
            if (!p.Going)
            {
                throw new ApiException(409, $"pipeline '{name}' is not going", code: "not_running");
            }
            p.Pause();
            return Results.Json(p.ToJson());
        }));

        app.MapPost("/amql/pipelines/{name}/stop", (Delegate)((HttpContext ctx, string name) =>
        {
            var p = Need(ctx, name);
            if (!p.Going)
            {
                throw new ApiException(409, $"pipeline '{name}' is not going", code: "not_running");
            }
            p.Stop();
            return Results.Json(p.ToJson());
        }));

        app.MapDelete("/amql/pipelines/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string root = Root(ctx);
            var p = Need(ctx, name);
            if (p.Going)
            {
                throw new ApiException(409, $"pipeline '{name}' is going: stop it first", code: "pipeline_busy");
            }
            lock (gate)
            {
                running.Remove(name);
            }
            File.Delete(FileOf(root, name));
            return Results.NoContent();
        }));
    }
}
