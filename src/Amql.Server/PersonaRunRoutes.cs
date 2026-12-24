using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// Persona actions for a client's Persona page (docs/persona-vectors.md, section 5; docs/remote-training.md): one of
/// <c>amql-cli persona profile | measure | bake | flag</c> on a container of the model store, in a child process, in
/// <c>&lt;--train-runs&gt;/.persona-runs/&lt;name&gt;/</c>. They share the training runs' folder, auth, output paging and
/// supervisor (one run of any kind at a time). The client uploads the spec's folder (and flag's data file) to
/// <c>input/</c>; every path on the command line is the server's: the container, the uploaded files and the output in
/// <c>result/</c>. Options come from an allow-list per action. The judge is a <c>&lt;server&gt;[:model]</c> in the body
/// (the largest model that server lists when none is named), its key in the body too, which reaches the child in
/// <c>AMQL_JUDGE_API_KEY</c> only: never its command line, never a file, never an answer.
/// </summary>
internal static class PersonaRunRoutes
{
    /// <summary>The folder under <c>--train-runs</c> that holds persona runs (not a training run's name).</summary>
    public const string Folder = ".persona-runs";

    private const string InputFolder = "input";
    private const string ResultFolder = "result";
    private const string RequestFile = "request.json";

    /// <summary>The options a client may pass to each action. Kept equal to Studio's PersonaCommands.RemoteOptions (a
    /// test holds them together).</summary>
    internal static readonly IReadOnlyDictionary<string, HashSet<string>> AllowedOptions = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal)
    {
        ["profile"] = new(StringComparer.Ordinal)
        {
            "--quick", "--traits", "--rollouts", "--rollouts-extract", "--questions", "--axis-questions", "--axis-roles", "--seed",
            "--bootstrap", "--stage", "--max-tokens", "--think", "--judge-max-tokens",
        },
        ["measure"] = new(StringComparer.Ordinal)
        {
            "--steered", "--steer-scale", "--system", "--ablate", "--reextract", "--rollouts", "--tolerance", "--evals", "--no-guard",
            "--max-tokens", "--think", "--force", "--judge-max-tokens",
        },
        ["bake"] = new(StringComparer.Ordinal)
        {
            "--tap", "--layers", "--max-layers", "--rounds", "--strength", "--keep-weight", "--ridge", "--tolerance", "--max-tokens",
            "--force", "--think", "--effort",
        },
        ["flag"] = new(StringComparer.Ordinal)
        {
            "--trait", "--tap", "--proxy", "--prompt", "--reply", "--system", "--max-tokens", "--force", "--think", "--effort",
        },
    };

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = true,
    };

    private static string Key(string name) => "persona-run:" + name;

    /// <summary>
    /// Refuses an uploaded spec that reaches outside the run's input (docs/persona-vectors.md, section 3's paths): every
    /// path it names, and every file its guard suite names, is relative, without "..", and under <c>input/</c>; its name
    /// and its traits' are plain names; <c>train</c> holds only known keys; it names no judge server (the request
    /// chooses the judge, and the run reaches only the server's judge hosts: <see cref="CheckJudgeHost"/> here, and the
    /// CLI's own check on every connection).
    /// </summary>
    internal static void CheckSpec(string specPath, string input)
    {
        Amql.Persona.PersonaSpec spec;
        try
        {
            spec = Amql.Persona.PersonaSpec.Load(specPath);
        }
        catch (Amql.Persona.PersonaSpecException e)
        {
            throw new ApiException(400, "the spec does not read: " + e.Message, code: "invalid_spec", param: "spec");
        }
        if (Amql.Persona.PersonaPaths.ConfinementProblems(spec, specPath, input) is { Count: > 0 } problems)
        {
            throw new ApiException(400, "the spec reaches outside what was sent with it: " + string.Join("; ", problems), code: "invalid_spec", param: "spec");
        }
    }

    public static void Map(WebApplication app, ServerSettings settings, TrainingRoutes.RunSupervisor runs)
    {
        var judgeHosts = Amql.Persona.JudgeHosts.Parse(settings.JudgeHosts);
        string Root(HttpContext ctx)
        {
            string root = Path.Combine(TrainingRoutes.RunsRoot(ctx, settings), Folder);
            Directory.CreateDirectory(root);
            return root;
        }

        app.MapGet("/amql/persona-runs", (Delegate)((HttpContext ctx) =>
        {
            string root = Root(ctx);
            var list = new JsonArray();
            foreach (var dir in Directory.EnumerateDirectories(root).OrderBy(d => d, StringComparer.OrdinalIgnoreCase))
            {
                if (TrainingRoutes.ValidName(Path.GetFileName(dir)))
                {
                    list.Add(Info(runs, Path.GetFileName(dir), dir));
                }
            }
            return Results.Json(new JsonObject { ["object"] = "list", ["data"] = list }, Json);
        }));

        app.MapPut("/amql/persona-runs/{name}/input/{**path}", async (HttpContext ctx, string name, string path) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            string final = TrainingRoutes.InputPath(Path.Combine(dir, InputFolder), path);
            if (File.Exists(Path.Combine(dir, RequestFile)))
            {
                throw new ApiException(409, $"run '{name}' has run: its files are what it ran with (delete it to start again)", code: "run_exists");
            }
            using var upload = RunGates.Upload(Key(name), () => runs.IsGoing(Key(name)), name);
            Directory.CreateDirectory(dir);
            return Results.Json(await TrainingRoutes.ReceiveInto(ctx, final), Json);
        });

        // flag's data as a Hugging Face dataset: looked up now (with the client's token when it sends one), its files
        // pinned to the commit found kept in input/data.hf, and streamed by the run from the Hub; nothing is uploaded or stored.
        app.MapPut("/amql/persona-runs/{name}/dataset", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            if (File.Exists(Path.Combine(dir, RequestFile)))
            {
                throw new ApiException(409, $"run '{name}' has run: its files are what it ran with (delete it to start again)", code: "run_exists");
            }
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            string text = Text(doc!.RootElement, "dataset") ?? throw new ApiException(400,
                "'dataset' names a Hugging Face dataset: hf://datasets/owner/name[@rev][/files][?config=…&split=…]", code: "invalid_argument", param: "dataset");
            var resolved = await TrainingRoutes.ResolveDataset(doc.RootElement, text, ctx.RequestAborted);
            using var upload = RunGates.Upload(Key(name), () => runs.IsGoing(Key(name)), name);
            string input = Path.Combine(dir, InputFolder);
            Directory.CreateDirectory(input);
            foreach (string f in DataNames.Select(f => Path.Combine(input, f)).Where(File.Exists))
            {
                File.Delete(f);
            }
            File.WriteAllLines(Path.Combine(input, "data" + TrainingRoutes.DatasetExtension), resolved.Files.Select(f => f.Id));
            return Results.Json(TrainingRoutes.DatasetAnswer(resolved), Json);
        });

        app.MapPost("/amql/persona-runs/{name}", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            string command = Text(body, "command") is { } c && AllowedOptions.ContainsKey(c) ? c
                : throw new ApiException(400, $"'command' is one of {string.Join(", ", AllowedOptions.Keys)}", code: "invalid_argument", param: "command");
            string containerName = Text(body, "container") ?? throw new ApiException(400, "'container' names a container in the model store",
                code: "invalid_argument", param: "container");
            string container = Path.GetFullPath(TrainingRoutes.ContainerPath(settings, containerName));
            var extra = CheckArguments(body, AllowedOptions[command]);
            string? judge = Judge(body);
            string? judgeKey = Text(body, "judgeKey");
            string? hubToken = TrainingRoutes.HubToken(body);
            if (judgeKey is not null && (judgeKey.Length > 4096 || judgeKey.IndexOfAny(['\0', '\r', '\n']) >= 0))
            {
                throw new ApiException(400, "'judgeKey' is one line of text", code: "invalid_argument", param: "judgeKey");
            }
            string input = Path.Combine(dir, InputFolder);
            string result = Path.Combine(dir, ResultFolder);
            string? spec = command == "profile" ? null : Spec(input);
            var args = new List<string> { "persona", command };
            switch (command)
            {
                case "profile":
                    args.AddRange([container, "--out", Path.Combine(result, Path.GetFileName(container.TrimEnd('/', '\\')) + ".persona-profile.json")]);
                    break;
                case "measure":
                    args.AddRange([container, "--spec", spec!, "--save", Path.Combine(result, "measure.json")]);
                    break;
                case "bake":
                    args.AddRange([container, "--spec", spec!, "--out", Path.Combine(result, "persona.safetensors")]);
                    break;
                case "flag":
                    // A dataset is its pinned files, streamed: the first in the data's place, the rest each a --data.
                    var data = TrainingRoutes.DataArguments(Data(input));
                    args.AddRange([data[0], "--spec", spec!, "--container", container, "--out", Path.Combine(result, "flagged.jsonl")]);
                    foreach (string more in data.Skip(1))
                    {
                        args.AddRange(["--data", more]);
                    }
                    break;
            }
            if (judge is not null)
            {
                await CheckJudgeHost(judge, judgeHosts, ctx.RequestAborted);
                args.AddRange(["--judge", judge]);
            }
            args.AddRange(extra);
            // The CLI keeps every file the spec names inside the run folder itself too, repeats no server's error body,
            // and connects only to the judge hosts (checked again on every connection, on the address it connects to).
            args.AddRange(["--confine", dir, "--judge-hosts", judgeHosts.Text]);
            // What was asked, for the run's info: never the key.
            var request = new JsonObject
            {
                ["command"] = command,
                ["container"] = containerName,
                ["judge"] = judge,
                ["arguments"] = new JsonArray(extra.Select(a => (JsonNode?)a).ToArray()),
                ["started"] = DateTime.UtcNow.ToString("o"),
            };
            // One start a name: under the run's gate (no upload in flight, none can begin) the spec is checked as it
            // will be read, and the request file is created only if absent, so two requests racing cannot both start it.
            RunGates.Start(Key(name), name, () =>
            {
                if (spec is not null)
                {
                    CheckSpec(spec, input);
                }
                if (runs.IsGoing(Key(name)))
                {
                    throw new ApiException(409, $"run '{name}' is going", code: "training_busy");
                }
                try
                {
                    using var file = new FileStream(Path.Combine(dir, RequestFile), FileMode.CreateNew, FileAccess.Write);
                    file.Write(System.Text.Encoding.UTF8.GetBytes(request.ToJsonString(Json)));
                }
                catch (IOException) when (File.Exists(Path.Combine(dir, RequestFile)))
                {
                    throw new ApiException(409, $"run '{name}' has already run: delete it first", code: "run_exists");
                }
                Directory.CreateDirectory(result);
                try
                {
                    var env = judgeKey is { Length: > 0 } ? new Dictionary<string, string> { ["AMQL_JUDGE_API_KEY"] = judgeKey } : null;
                    if (hubToken is not null)
                    {
                        env ??= new Dictionary<string, string>();
                        env["HF_TOKEN"] = env["HUGGING_FACE_HUB_TOKEN"] = hubToken;
                    }
                    runs.Start(Key(name), dir, containerName, args, null, null, env);
                }
                catch
                {
                    File.Delete(Path.Combine(dir, RequestFile));
                    throw;
                }
                return true;
            });
            ServerApp.Log($"persona-runs: '{name}' (persona {command}) started on {containerName}");
            return Results.Json(Info(runs, name, dir), Json, statusCode: 201);
        });

        app.MapGet("/amql/persona-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapGet("/amql/persona-runs/{name}/output", (Delegate)((HttpContext ctx, string name) =>
        {
            RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(TrainingRoutes.OutputJson(runs, Key(name), TrainingRoutes.Offset(ctx, "from")), Json);
        }));

        app.MapPost("/amql/persona-runs/{name}/stop", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (!runs.Stop(Key(name)))
            {
                throw new ApiException(409, $"run '{name}' is not going", code: "not_running");
            }
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapGet("/amql/persona-runs/{name}/files", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(TrainingRoutes.FilesJson(ResultFiles(dir)), Json);
        }));

        app.MapGet("/amql/persona-runs/{name}/files/{**path}", (Delegate)((HttpContext ctx, string name, string path) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return TrainingRoutes.ServeResult(dir, ResultFiles(dir), name, path);
        }));

        app.MapDelete("/amql/persona-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (runs.IsGoing(Key(name)))
            {
                throw new ApiException(409, $"run '{name}' is going: stop it first", code: "training_busy");
            }
            runs.Forget(Key(name));
            Directory.Delete(dir, recursive: true);
            return Results.Json(new JsonObject { ["name"] = name, ["deleted"] = true }, Json);
        }));
    }

    private static string RunDir(string root, string name, bool mustExist)
    {
        if (!TrainingRoutes.ValidName(name))
        {
            throw new ApiException(400, "a run's name is 1 to 64 of letters, digits, '.', '_' and '-', without '..'", code: "invalid_run_name", param: "name");
        }
        string dir = Path.Combine(root, name);
        if (mustExist && !Directory.Exists(dir))
        {
            throw new ApiException(404, $"there is no persona run '{name}' (PUT its input files first)", code: "run_not_found", param: "name");
        }
        return dir;
    }

    private static string? Text(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    /// <summary>The <c>judge</c>: an http(s) address with an optional <c>:model</c>, one line, no spaces.</summary>
    /// <summary>Refuses (400 <c>judge_not_allowed</c>) a judge whose host is not one of <paramref name="hosts"/> or
    /// resolves to an address they do not allow. An early answer only: the run's CLI checks each connection.</summary>
    private static async Task CheckJudgeHost(string judge, Amql.Persona.JudgeHosts hosts, CancellationToken cancel)
    {
        string host;
        try
        {
            host = new Uri(Amql.Cli.ServerChoice.Parse(judge).Server).Host;
        }
        catch (Exception e) when (e is FormatException or UriFormatException)
        {
            throw new ApiException(400, "'judge' is <server>[:model]: " + e.Message, code: "invalid_argument", param: "judge");
        }
        if (await hosts.CheckAsync(host, cancel) is { } why)
        {
            throw new ApiException(400, $"'judge': {why} (this server's --judge-hosts: {hosts.Text})", code: "judge_not_allowed", param: "judge");
        }
    }

    private static string? Judge(JsonElement body)
    {
        if (Text(body, "judge") is not { } judge)
        {
            return null;
        }
        judge = judge.Trim();
        if (judge.Length is 0 or > 512 || judge.Any(c => char.IsWhiteSpace(c) || char.IsControl(c)) ||
            !(judge.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || judge.StartsWith("https://", StringComparison.OrdinalIgnoreCase)))
        {
            throw new ApiException(400, "'judge' is <server>[:model]: an http:// or https:// address, and optionally ':' and a model", code: "invalid_argument", param: "judge");
        }
        // No user:password@ in the address: a key goes in judgeKey, never in a URL the run's files and logs keep.
        string afterScheme = judge[(judge.IndexOf("://", StringComparison.Ordinal) + 3)..];
        string authority = afterScheme.Split('/')[0];
        if (authority.Contains('@') || authority.Contains('%'))
        {
            throw new ApiException(400, "'judge' takes no user name or password in its address: send the key as judgeKey", code: "invalid_argument", param: "judge");
        }
        return judge;
    }

    /// <summary>The client's <c>arguments</c>, every option on the action's allow-list (as the training runs' check does).</summary>
    private static List<string> CheckArguments(JsonElement body, HashSet<string> allowed)
    {
        var list = new List<string>();
        if (!body.TryGetProperty("arguments", out var args) || args.ValueKind == JsonValueKind.Null)
        {
            return list;
        }
        if (args.ValueKind != JsonValueKind.Array)
        {
            throw new ApiException(400, "'arguments' is a list of strings", code: "invalid_argument", param: "arguments");
        }
        bool afterOption = false;
        foreach (var a in args.EnumerateArray())
        {
            string token = a.ValueKind == JsonValueKind.String ? a.GetString()! : a.ValueKind == JsonValueKind.Number ? a.GetRawText()
                : throw new ApiException(400, "'arguments' is a list of strings", code: "invalid_argument", param: "arguments");
            if (token.StartsWith("--", StringComparison.Ordinal))
            {
                string option = token.Split('=', 2)[0];
                if (!allowed.Contains(option))
                {
                    throw new ApiException(400, $"'{option}' is not an option a client may pass", code: "invalid_argument", param: option);
                }
                afterOption = true;
            }
            else if (!afterOption)
            {
                throw new ApiException(400, $"'{token}' is not after an option", code: "invalid_argument", param: token);
            }
            if (token.IndexOfAny(['\0', '\r', '\n']) >= 0)
            {
                throw new ApiException(400, "an argument holds a control character", code: "invalid_argument", param: "arguments");
            }
            list.Add(token);
        }
        return list;
    }

    /// <summary>The spec the client sent: the one <c>*.persona.json</c> at the top of <c>input/</c>.</summary>
    private static string Spec(string input)
    {
        var specs = Directory.Exists(input) ? Directory.EnumerateFiles(input, "*.persona.json").Order(StringComparer.Ordinal).ToList() : new List<string>();
        return specs.Count switch
        {
            1 => specs[0],
            0 => throw new ApiException(400, "this action needs the spec: PUT it (and its folder) to …/input/<name>.persona.json first", code: "no_spec", param: "spec"),
            _ => throw new ApiException(400, "the run was sent more than one spec (*.persona.json at the top of its input)", code: "invalid_argument", param: "spec"),
        };
    }

    /// <summary>flag's data as the run holds it: an uploaded file, or a dataset's pinned files (<c>data.hf</c>).</summary>
    private static readonly string[] DataNames = ["data.jsonl", "data.jsonl.gz", "data" + TrainingRoutes.DatasetExtension];

    private static string Data(string input)
    {
        foreach (string f in DataNames)
        {
            if (File.Exists(Path.Combine(input, f)))
            {
                return Path.Combine(input, f);
            }
        }
        throw new ApiException(400, "flag needs its data: PUT it to …/input/data.jsonl, or name a dataset with PUT …/dataset, first", code: "no_data", param: "data");
    }

    /// <summary>What a client fetches: the files under <c>result/</c>.</summary>
    private static List<TrainingRoutes.ResultFile> ResultFiles(string dir)
    {
        var list = new List<TrainingRoutes.ResultFile>();
        string result = Path.Combine(dir, ResultFolder);
        if (!Directory.Exists(result))
        {
            return list;
        }
        foreach (string file in Directory.EnumerateFiles(result, "*", new EnumerationOptions { RecurseSubdirectories = true, AttributesToSkip = FileAttributes.ReparsePoint }))
        {
            if (file.EndsWith(".partial", StringComparison.Ordinal) || file.EndsWith(".tmp", StringComparison.Ordinal))
            {
                continue;
            }
            list.Add(new TrainingRoutes.ResultFile(Path.GetRelativePath(dir, file).Replace('\\', '/'), new FileInfo(file).Length));
        }
        return list;
    }

    /// <summary>Why it failed: the CLI's last <c>error:</c> line (its usage hint follows it), else its last line.</summary>
    internal static string? ErrorLine(TrainingRoutes.Launched launched) =>
        launched.Lines(0).Lines.LastOrDefault(l => l.StartsWith("error:", StringComparison.Ordinal)) ?? launched.LastLine;

    private static JsonObject Info(TrainingRoutes.RunSupervisor runs, string name, string dir)
    {
        JsonObject? request = null;
        try
        {
            request = File.Exists(Path.Combine(dir, RequestFile)) ? JsonNode.Parse(File.ReadAllText(Path.Combine(dir, RequestFile))) as JsonObject : null;
        }
        catch (Exception e) when (e is IOException or JsonException)
        {
        }
        var launched = runs.Find(Key(name));
        string state;
        string? message = null;
        if (launched is { Exited: false })
        {
            state = "running";
        }
        else if (launched is { StopRequested: true })
        {
            state = "stopped";
        }
        else if (launched is not null)
        {
            // persona measure exits 1 on a failing table: an answer, not a fault (the CLI's documented codes).
            bool answered = launched.ExitCode == 0 || (launched.ExitCode == 1 && (string?)request?["command"] == "measure");
            state = answered ? "finished" : "failed";
            message = answered ? null : ErrorLine(launched) ?? $"amql-cli exited with code {launched.ExitCode}";
        }
        else
        {
            state = request is null ? "new" : "interrupted";
        }
        return new JsonObject
        {
            ["name"] = name,
            ["command"] = (string?)request?["command"],
            ["container"] = (string?)request?["container"],
            ["judge"] = (string?)request?["judge"],
            ["state"] = state,
            ["exitCode"] = launched is { Exited: true } ? launched.ExitCode : null,
            ["message"] = message,
            ["started"] = (string?)request?["started"],
        };
    }
}
