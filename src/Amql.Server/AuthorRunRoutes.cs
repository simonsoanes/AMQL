using System.Collections.Concurrent;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail.Authoring;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// Authoring runs (docs/entail-authoring.md, "On a server"): a contract becomes a qualified Entail program, asked of a
/// model this server serves (through its own chat route) or of recorded replies, checked by the server, in
/// <c>&lt;--train-runs&gt;/.author-runs/&lt;name&gt;/</c>. CPU only and in this process: the model is asked one short
/// question at a time like any client, so serving goes on. Several runs may go at once; each has its own stop.
/// Export writes a new folder of the run's and loads or registers nothing.
/// </summary>
internal static class AuthorRunRoutes
{
    public const string Folder = ".author-runs";
    private const string ContractInput = "contract.input.json";
    private const string ExportFolder = "export";

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private sealed class Going(CancellationTokenSource stop, Task task)
    {
        public CancellationTokenSource Stop { get; } = stop;
        public Task Task { get; } = task;
        public ConcurrentQueue<string> Lines { get; } = new();
    }

    private static readonly ConcurrentDictionary<string, Going> Runs = new(StringComparer.Ordinal);

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        string Root(HttpContext ctx)
        {
            string root = Path.Combine(TrainingRoutes.RunsRoot(ctx, settings), Folder);
            Directory.CreateDirectory(root);
            return root;
        }

        app.MapGet("/amql/author-runs", (Delegate)((HttpContext ctx) =>
        {
            var list = new JsonArray();
            foreach (var dir in Directory.EnumerateDirectories(Root(ctx)).OrderBy(d => d, StringComparer.OrdinalIgnoreCase))
                if (TrainingRoutes.ValidName(Path.GetFileName(dir)))
                    list.Add(Info(Path.GetFileName(dir), dir, brief: true));
            return Results.Json(new JsonObject { ["object"] = "list", ["data"] = list }, Json);
        }));

        app.MapPost("/amql/author-runs/{name}", async (HttpContext ctx, string name) =>
        {
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            string dir = RunDir(Root(ctx), name, mustExist: false);
            if (Runs.TryGetValue(name, out var going) && !going.Task.IsCompleted)
                throw new ApiException(409, $"run '{name}' is going", code: "training_busy");
            bool resume = File.Exists(Path.Combine(dir, AuthorRunner.ManifestFile));
            foreach (var p in body.EnumerateObject())
                if (p.Name is not ("contract" or "over" or "responses" or "search" or "catalogue" or "seed" or "qualify_adapter" or "max_tokens" or "keep_text"))
                    throw new ApiException(400, $"unknown field '{p.Name}'", code: "invalid_argument", param: p.Name);

            // The contract: in the body when the run is new; a resumed run reads its own.
            string contractText;
            if (body.TryGetProperty("contract", out var c))
            {
                if (resume)
                    throw new ApiException(409, $"run '{name}' exists: resume it without a contract, or delete it first", code: "run_exists", param: "contract");
                contractText = c.GetRawText();
            }
            else if (resume)
                contractText = File.ReadAllText(Path.Combine(dir, AuthorRunner.ContractFile));
            else
                throw new ApiException(400, "a new run needs its contract", code: "invalid_argument", param: "contract");
            var problems = new List<string>();
            var contract = AuthorContract.TryParse(contractText, problems)
                ?? throw new ApiException(400, "the contract is not valid: " + string.Join("; ", problems.Take(10)), code: "invalid_contract", param: "contract");

            string search = Str(body, "search") ?? "on-failure";
            if (search is not ("off" or "on-failure" or "only"))
                throw new ApiException(400, "search is off, on-failure or only", code: "invalid_argument", param: "search");
            string catalogue = Str(body, "catalogue") ?? "all";
            if (catalogue is not ("all" or "typed"))
                throw new ApiException(400, "catalogue is all or typed", code: "invalid_argument", param: "catalogue");

            // The proposer: recorded replies, or a model this server serves, asked through this server's own chat route.
            IAuthorProposer proposer;
            string? tokenizer = null;
            if (body.TryGetProperty("responses", out var r))
            {
                string text = r.ValueKind == JsonValueKind.String ? r.GetString()! : string.Join("\n", r.EnumerateArray().Select(x => x.GetRawText()));
                try
                {
                    proposer = AuthorReplayProposer.FromJsonl(text);
                }
                catch (AuthorException e)
                {
                    throw new ApiException(400, e.Message, code: "invalid_argument", param: "responses");
                }
            }
            else if (Str(body, "over") is { } over)
            {
                var model = registry.Find(over) ?? throw new ApiException(404, $"no model '{over}'", code: "model_not_found", param: "over");
                string self = $"{ctx.Request.Scheme}://127.0.0.1:{ctx.Connection.LocalPort}";
                proposer = new AuthorChatProposer(self, model.Id, settings.ApiKey, Int(body, "max_tokens") ?? 512, Int(body, "seed") ?? 1234);
                if (File.Exists(Path.Combine(model.Spec.Path, "tokenizer.json")))
                    tokenizer = model.Spec.Path;
            }
            else if (search == "only")
                proposer = new AuthorReplayProposer([]);
            else
                throw new ApiException(400, "give 'over' (a served model to ask) or 'responses' (recorded replies)", code: "invalid_argument", param: "over");
            if (body.TryGetProperty("qualify_adapter", out var qa) && qa.ValueKind == JsonValueKind.False)
                tokenizer = null;

            Directory.CreateDirectory(dir);
            if (!resume)
                File.WriteAllText(Path.Combine(dir, ContractInput), contractText);
            var options = new AuthorRunOptions
            {
                Search = search, Catalogue = catalogue, Tokenizer = tokenizer, Seed = Int(body, "seed") ?? 1234,
                KeepText = !(body.TryGetProperty("keep_text", out var kt) && kt.ValueKind == JsonValueKind.False),
                Build = typeof(AuthorRunRoutes).Assembly.GetName().Version?.ToString() ?? "",
            };
            var stop = CancellationTokenSource.CreateLinkedTokenSource(app.Lifetime.ApplicationStopping);
            Going? entry = null;
            var task = Task.Run(async () =>
            {
                try
                {
                    var outcome = await AuthorRunner.RunAsync(contract, proposer, options, dir, line =>
                    {
                        entry?.Lines.Enqueue(line);
                        ServerApp.Log($"author: {name}: {line}");
                    }, stop.Token);
                    ServerApp.Log($"author: {name}: {outcome.Status}: {outcome.Message}");
                }
                catch (Exception e)
                {
                    ServerApp.Log($"author: {name}: failed: {e.Message}");
                    File.WriteAllText(Path.Combine(dir, "error.txt"), e.ToString());
                }
                finally
                {
                    (proposer as IDisposable)?.Dispose();
                }
            });
            entry = new Going(stop, task);
            Runs[name] = entry;
            ServerApp.Log($"author: {name}: {(resume ? "resumed" : "started")} for '{contract.Id}' ({proposer.Identity}, search {search})");
            return Results.Json(Info(name, dir, brief: false), Json, statusCode: resume ? 200 : 201);
        });

        app.MapGet("/amql/author-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
            Results.Json(Info(name, RunDir(Root(ctx), name, mustExist: true), brief: false), Json)));

        app.MapGet("/amql/author-runs/{name}/attempts", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            int from = (int)Math.Max(0, TrainingRoutes.Offset(ctx, "from"));
            var all = AuthorRunner.ReadAttempts(dir);
            return Results.Json(new JsonObject
            {
                ["object"] = "list", ["from"] = from, ["total"] = all.Count,
                ["data"] = new JsonArray(all.Skip(from).Take(200).Select(a => (JsonNode)a).ToArray()),
            }, Json);
        }));

        app.MapGet("/amql/author-runs/{name}/program", (Delegate)((HttpContext ctx, string name) =>
        {
            string path = Path.Combine(RunDir(Root(ctx), name, mustExist: true), AuthorRunner.CandidateDir, "program.entail.txt");
            if (!File.Exists(path))
                throw new ApiException(404, $"run '{name}' has no qualified program", code: "not_found");
            return Results.Text(AuthorRunner.ReadShared(path), "text/plain");
        }));

        app.MapPost("/amql/author-runs/{name}/stop", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (!Runs.TryGetValue(name, out var going) || going.Task.IsCompleted)
                throw new ApiException(409, $"run '{name}' is not going", code: "not_running");
            going.Stop.Cancel();
            going.Task.Wait(TimeSpan.FromSeconds(10));
            return Results.Json(Info(name, dir, brief: false), Json);
        }));

        app.MapPost("/amql/author-runs/{name}/export", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (Runs.TryGetValue(name, out var going) && !going.Task.IsCompleted)
                throw new ApiException(409, $"run '{name}' is going", code: "training_busy");
            string? tokenizer = null;
            string manifestPath = Path.Combine(dir, AuthorRunner.ManifestFile);
            if (File.Exists(manifestPath) && (string?)JsonNode.Parse(File.ReadAllText(manifestPath))?["tokenizer"] is { } recorded)
                tokenizer = registry.Models.Select(m => m.Spec.Path).FirstOrDefault(p =>
                    File.Exists(Path.Combine(p, "tokenizer.json")) && AuthorRunner.TokenizerIdentity(p) == recorded);
            try
            {
                var export = AuthorRunner.Export(dir, Path.Combine(dir, ExportFolder), tokenizer);
                ServerApp.Log($"author: {name}: exported {(string?)export["program"]} (not loaded)");
                return Results.Json(export, Json);
            }
            catch (AuthorException e)
            {
                throw new ApiException(e.Fault == AuthorFault.InvalidContract ? 409 : 422, e.Message, code: e.Fault.ToString());
            }
        }));

        app.MapDelete("/amql/author-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (Runs.TryGetValue(name, out var going) && !going.Task.IsCompleted)
                throw new ApiException(409, $"run '{name}' is going: stop it first", code: "training_busy");
            Runs.TryRemove(name, out _);
            Directory.Delete(dir, recursive: true);
            return Results.Json(new JsonObject { ["name"] = name, ["deleted"] = true }, Json);
        }));
    }

    private static string RunDir(string root, string name, bool mustExist)
    {
        if (!TrainingRoutes.ValidName(name))
            throw new ApiException(400, "a run's name is 1 to 64 of letters, digits, '.', '_' and '-'", code: "invalid_argument", param: "name");
        string dir = Path.Combine(root, name);
        if (mustExist && !Directory.Exists(dir))
            throw new ApiException(404, $"no authoring run '{name}'", code: "not_found");
        return dir;
    }

    private static JsonObject Info(string name, string dir, bool brief)
    {
        JsonObject? Read(string file) => File.Exists(Path.Combine(dir, file)) ? JsonNode.Parse(AuthorRunner.ReadShared(Path.Combine(dir, file))) as JsonObject : null;
        // Before the state is read: a run that ends in between has then written it, and does not read as cut off.
        bool going = Runs.TryGetValue(name, out var g) && !g.Task.IsCompleted;
        var state = Read(AuthorRunner.StateFile);
        string status = going ? "running" : (string?)state?["status"] ?? (File.Exists(Path.Combine(dir, "error.txt")) ? "failed" : "new");
        // A run that says running with nothing going was cut off (a restart): it resumes from its record on the next POST.
        if (!going && status == "running")
            status = "interrupted";
        var info = new JsonObject
        {
            ["object"] = "author_run", ["name"] = name, ["status"] = status, ["going"] = going,
            ["contract"] = (string?)state?["contract"], ["plan"] = (string?)state?["plan"], ["plan_source"] = (string?)state?["plan_source"],
            ["message"] = (string?)state?["message"], ["fault"] = (string?)state?["fault"],
            ["exported"] = Directory.Exists(Path.Combine(dir, ExportFolder)),
        };
        if (!brief)
        {
            info["state"] = state?.DeepClone();
            info["manifest"] = Read(AuthorRunner.ManifestFile)?.DeepClone();
            if (g is not null)
                info["lines"] = new JsonArray(g.Lines.TakeLast(50).Select(l => (JsonNode)l).ToArray());
        }
        return info;
    }

    private static string? Str(JsonElement e, string name) => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int? Int(JsonElement e, string name) => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;
}
