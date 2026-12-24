using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>
/// Corpus validations for a client's Validate page (docs/corpus-validation.md, "On a remote server"):
/// <c>amql-cli validate</c> in a child process on a container of the model store, or on one of this server's training
/// runs, in <c>&lt;--train-runs&gt;/.validation-runs/&lt;name&gt;/</c>. They share the training runs' folder, auth, output
/// paging and supervisor (one run of any kind at a time). The client sends the files to <c>input/</c> (or names
/// datasets, streamed by the run from the Hub) and options from an allow-list; every path on the command line is the
/// server's. A classifier is reached only at the server's <c>--judge-hosts</c>, its key in the child's environment only.
/// </summary>
internal static class ValidationRunRoutes
{
    /// <summary>The folder under <c>--train-runs</c> that holds validation runs (not a training run's name).</summary>
    public const string Folder = ".validation-runs";

    private const string InputFolder = "input";
    private const string ResultFolder = "result";
    private const string RequestFile = "request.json";
    private const string RulesFile = "rules.json";
    private const string LogFile = "validate.log.jsonl";
    private const string StoppedFile = "stopped";

    /// <summary>The options a client may pass to <c>validate</c>; nothing that names a path.</summary>
    internal static readonly HashSet<string> AllowedOptions = new(StringComparer.Ordinal)
    {
        "--text-field", "--class-field", "--class-by", "--classify-model", "--fail-above", "--seq-len", "--batch", "--eos", "--device",
        "--gpu-memory", "--limit", "--threads",
    };

    /// <summary>What an uploaded validation file may be (its extension decides how it is read).</summary>
    internal static readonly HashSet<string> Extensions = new(StringComparer.Ordinal)
    {
        "jsonl", "jsonl.gz", "json", "ndjson", "parquet", "csv", "csv.gz", "tsv", "tsv.gz", "txt",
    };

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = true,
    };

    private static string Key(string name) => "validation-run:" + name;

    public static void Map(WebApplication app, ServerSettings settings, TrainingRoutes.RunSupervisor runs)
    {
        var judgeHosts = Amql.Persona.JudgeHosts.Parse(settings.JudgeHosts);
        string Root(HttpContext ctx)
        {
            string root = Path.Combine(TrainingRoutes.RunsRoot(ctx, settings), Folder);
            Directory.CreateDirectory(root);
            return root;
        }

        app.MapGet("/amql/validation-runs", (Delegate)((HttpContext ctx) =>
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

        app.MapPut("/amql/validation-runs/{name}/data", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            string ext = ctx.Request.Query["ext"].ToString() is { Length: > 0 } e ? e : "jsonl";
            if (!Extensions.Contains(ext))
            {
                throw new ApiException(400, "'ext' is one of " + string.Join(", ", Extensions), code: "invalid_argument", param: "ext");
            }
            string stem = Stem(ctx);
            NotStarted(dir, name);
            using var upload = RunGates.Upload(Key(name), () => runs.IsGoing(Key(name)), name);
            NotStarted(dir, name);
            string input = Path.Combine(dir, InputFolder);
            Directory.CreateDirectory(input);
            string received = Path.Combine(input, $"{stem}.{Guid.NewGuid():N}.upload");
            var answer = await TrainingRoutes.ReceiveInto(ctx, received);
            // One input at each place: a .csv replacing a .jsonl (or a dataset) leaves no stale one.
            RemoveInputsAt(input, stem);
            File.Move(received, Path.Combine(input, $"{stem}.{ext}"), overwrite: true);
            return Results.Json(answer, Json);
        });

        app.MapPut("/amql/validation-runs/{name}/dataset", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            string stem = Stem(ctx);
            NotStarted(dir, name);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            string text = Text(doc!.RootElement, "dataset") ?? throw new ApiException(400,
                "'dataset' names a Hugging Face dataset: hf://datasets/owner/name[@rev][/files][?config=…&split=…]", code: "invalid_argument", param: "dataset");
            var resolved = await TrainingRoutes.ResolveDataset(doc.RootElement, text, ctx.RequestAborted);
            using var upload = RunGates.Upload(Key(name), () => runs.IsGoing(Key(name)), name);
            NotStarted(dir, name);
            string input = Path.Combine(dir, InputFolder);
            Directory.CreateDirectory(input);
            RemoveInputsAt(input, stem);
            File.WriteAllLines(Path.Combine(input, stem + TrainingRoutes.DatasetExtension), resolved.Files.Select(f => f.Id));
            return Results.Json(TrainingRoutes.DatasetAnswer(resolved), Json);
        });

        app.MapPut("/amql/validation-runs/{name}/rules", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            NotStarted(dir, name);
            using var upload = RunGates.Upload(Key(name), () => runs.IsGoing(Key(name)), name);
            NotStarted(dir, name);
            return Results.Json(await ReceiveRules(ctx, Path.Combine(dir, InputFolder, RulesFile)), Json);
        });

        // Takes back what was sent at a place (?index=N), or the rules: before the run starts.
        app.MapDelete("/amql/validation-runs/{name}/data", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            string stem = Stem(ctx);
            using var upload = RunGates.Upload(Key(name), () => runs.IsGoing(Key(name)), name);
            NotStarted(dir, name);
            RemoveInputsAt(Path.Combine(dir, InputFolder), stem);
            return Results.Json(new JsonObject { ["name"] = name, ["removed"] = stem }, Json);
        }));

        app.MapDelete("/amql/validation-runs/{name}/rules", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            using var upload = RunGates.Upload(Key(name), () => runs.IsGoing(Key(name)), name);
            NotStarted(dir, name);
            File.Delete(Path.Combine(dir, InputFolder, RulesFile));
            return Results.Json(new JsonObject { ["name"] = name, ["removed"] = "rules" }, Json);
        }));

        app.MapPost("/amql/validation-runs/{name}", async (HttpContext ctx, string name) =>
        {
            string root = Root(ctx);
            string dir = RunDir(root, name, mustExist: true);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            string runsRoot = Path.GetDirectoryName(root)!;
            string input = Path.Combine(dir, InputFolder);
            string result = Path.Combine(dir, ResultFolder);

            // The weights: a training run of this server (its latest, best or a named checkpoint), else the container's.
            string? trainingRun = Text(body, "run");
            string? weights = Text(body, "weights");
            string? trainingDir = null;
            if (trainingRun is not null)
            {
                trainingDir = TrainingRunDir(runsRoot, trainingRun);
                if (weights is not (null or "latest" or "best") && !CheckpointName(weights))
                {
                    throw new ApiException(400, "'weights' is latest, best or a checkpoint's name (step-0000200)", code: "invalid_argument", param: "weights");
                }
            }
            else if (weights is not null)
            {
                throw new ApiException(400, "'weights' chooses among a training run's weights: give 'run' too", code: "invalid_argument", param: "weights");
            }
            // A training run's weights are scored over the container folder it trained on (a version of it, maybe:
            // the newest version could be another base); a container named with it must be that one.
            string? asked = Text(body, "container");
            string containerName;
            string container;
            if (trainingDir is not null && TrainingRoutes.StoreContainerOf(settings, trainingDir) is { } trainedOn)
            {
                string folder = Path.GetFileName(trainedOn);
                if (asked is not null && !string.Equals(asked, folder, StringComparison.OrdinalIgnoreCase) &&
                    !string.Equals(asked, ModelStoreRoutes.VersionOf(folder).Name, StringComparison.OrdinalIgnoreCase))
                {
                    throw new ApiException(400, $"training run '{trainingRun}' trained on '{folder}', not '{asked}': leave 'container' out", code: "invalid_argument", param: "container");
                }
                if (!File.Exists(Path.Combine(trainedOn, "index.json")))
                {
                    throw new ApiException(404, $"the container training run '{trainingRun}' trained on ('{folder}') is no longer in the store", code: "container_not_found", param: "container");
                }
                containerName = folder;
                container = trainedOn;
            }
            else
            {
                containerName = asked ?? throw new ApiException(400, trainingDir is null ? "'container' names a container in the model store"
                    : "the training run does not name a container of this store: give 'container'", code: "invalid_argument", param: "container");
                container = Path.GetFullPath(TrainingRoutes.ContainerPath(settings, containerName));
            }

            string? baselineName = Text(body, "baseline");
            string? baseline = null;
            if (baselineName is not null)
            {
                string other = RunDir(root, baselineName, mustExist: false);
                if (!Directory.Exists(other))
                {
                    throw new ApiException(404, $"there is no validation run '{baselineName}'", code: "run_not_found", param: "baseline");
                }
                baseline = Path.Combine(other, ResultFolder, "report.json");
                if (!File.Exists(baseline))
                {
                    throw new ApiException(400, $"validation run '{baselineName}' has no report to compare with", code: "invalid_argument", param: "baseline");
                }
            }

            var extra = CheckArguments(body, AllowedOptions);
            var files = InputFiles(input);
            if (files.Count == 0)
            {
                throw new ApiException(400, $"run '{name}' has no files: PUT them to /amql/validation-runs/{name}/data (or …/dataset) first", code: "no_data", param: "data");
            }
            var args = new List<string> { "validate", container };
            foreach (string file in files)
            {
                foreach (string one in TrainingRoutes.DataArguments(file))
                {
                    args.AddRange(["--data", one]);
                }
            }
            args.AddRange(["--out", result]);
            if (trainingDir is not null)
            {
                args.AddRange(["--run", trainingDir]);
                if (weights == "best") args.Add("--best");
                else if (weights is not (null or "latest")) args.AddRange(["--checkpoint", weights]);
            }
            if (baseline is not null)
            {
                args.AddRange(["--baseline", baseline]);
            }
            var env = new Dictionary<string, string>();
            string rules = Path.Combine(input, RulesFile);
            var (classify, checkedServer) = await ClassifyArguments(body, File.Exists(rules) ? rules : null, "", judgeHosts, env, ctx.RequestAborted);
            args.AddRange(classify);
            if (classify.Count == 0 && extra.Any(a => a is "--class-by" or "--classify-model"))
            {
                throw new ApiException(400, "--class-by and --classify-model need rules: PUT them to …/rules first", code: "invalid_argument", param: "rules");
            }
            args.AddRange(extra);
            if (TrainingRoutes.HubToken(body) is { } hub)
            {
                env["HF_TOKEN"] = env["HUGGING_FACE_HUB_TOKEN"] = hub;
            }
            // What was asked, for the run's info: never a key.
            var request = new JsonObject
            {
                ["container"] = containerName,
                ["run"] = trainingRun,
                ["weights"] = trainingRun is null ? null : weights ?? "latest",
                ["baseline"] = baselineName,
                ["arguments"] = new JsonArray(extra.Select(a => (JsonNode?)a).ToArray()),
                ["started"] = DateTime.UtcNow.ToString("o"),
            };
            RunGates.Start(Key(name), name, () =>
            {
                // Under the gate no upload can begin: the rules (and so the classifier) are those checked.
                RulesUnchanged(rules, body, checkedServer, name);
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
                    runs.Start(Key(name), dir, containerName, args, null, null, env.Count > 0 ? env : null);
                }
                catch
                {
                    File.Delete(Path.Combine(dir, RequestFile));
                    throw;
                }
                return true;
            });
            ServerApp.Log($"validation-runs: '{name}' started on {containerName}" + (trainingRun is null ? "" : $" (training run {trainingRun}, {weights ?? "latest"})"));
            return Results.Json(Info(runs, name, dir), Json, statusCode: 201);
        });

        app.MapGet("/amql/validation-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapGet("/amql/validation-runs/{name}/log", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            await TrainingRoutes.ServeLog(ctx, Path.Combine(dir, ResultFolder, LogFile));
        });

        app.MapGet("/amql/validation-runs/{name}/output", (Delegate)((HttpContext ctx, string name) =>
        {
            RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(TrainingRoutes.OutputJson(runs, Key(name), TrainingRoutes.Offset(ctx, "from")), Json);
        }));

        // A STOP file: the run stops after the batch in hand and reports the rows it scored. ?force=true ends the process
        // instead (no report), for a run still building its set (classifying, say), which reads no STOP file.
        app.MapPost("/amql/validation-runs/{name}/stop", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (!runs.IsGoing(Key(name)))
            {
                throw new ApiException(409, $"run '{name}' is not going", code: "not_running");
            }
            // Before scoring starts (the set is built: rows read, classified, the model loaded) no STOP file is read and
            // there is nothing to report, so the process is ended.
            bool scoring = ReadLog(Path.Combine(dir, ResultFolder, LogFile)).Of is not null;
            if (!scoring || string.Equals(ctx.Request.Query["force"].ToString(), "true", StringComparison.OrdinalIgnoreCase))
            {
                File.WriteAllText(Path.Combine(dir, StoppedFile), DateTime.UtcNow.ToString("o"));
                runs.Stop(Key(name));
            }
            else
            {
                File.WriteAllText(Path.Combine(dir, ResultFolder, "STOP"), "");
            }
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapGet("/amql/validation-runs/{name}/files", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(TrainingRoutes.FilesJson(ResultFiles(dir)), Json);
        }));

        app.MapGet("/amql/validation-runs/{name}/files/{**path}", (Delegate)((HttpContext ctx, string name, string path) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return TrainingRoutes.ServeResult(dir, ResultFiles(dir), name, path);
        }));

        app.MapDelete("/amql/validation-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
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

    // ── shared with training runs' validation ────────────────────────────────

    /// <summary>
    /// The classify options for rules at <paramref name="rules"/> (null: none sent), with <paramref name="prefix"/> ""
    /// for <c>validate</c> or "validate-" for <c>train</c>: the rules, the classifier the body names
    /// (<c>classifyServer</c>, else the rules' own) checked against <paramref name="hosts"/>, and <c>--classify-hosts</c>
    /// so the run checks each connection again. <c>classifyKey</c> goes into <paramref name="env"/> only. Empty without
    /// rules; a classifier or key without rules is refused.
    /// </summary>
    internal static async Task<(List<string> Args, string? Checked)> ClassifyArguments(JsonElement body, string? rules, string prefix, Amql.Persona.JudgeHosts hosts,
        Dictionary<string, string> env, CancellationToken cancel)
    {
        string? server = Text(body, "classifyServer");
        string? key = Text(body, "classifyKey");
        if (rules is null)
        {
            if (server is not null || key is not null)
            {
                throw new ApiException(400, "a classifier needs rules: PUT them first", code: "invalid_argument", param: "classifyServer");
            }
            return ([], null);
        }
        if (key is not null && (key.Length > 4096 || key.IndexOfAny(['\0', '\r', '\n']) >= 0))
        {
            throw new ApiException(400, "'classifyKey' is one line of text", code: "invalid_argument", param: "classifyKey");
        }
        var args = new List<string> { $"--{prefix}classify", rules };
        if (server is not null)
        {
            server = CheckServerText(server);
            args.AddRange([$"--{prefix}classify-server", server]);
        }
        string? effective = server ?? RulesServer(rules);
        if (effective is { Length: > 0 })
        {
            string host = new Uri(CheckServerText(effective)).Host;
            if (await hosts.CheckAsync(host, cancel) is { } why)
            {
                throw new ApiException(400, $"the classifier: {why} (this server's --judge-hosts: {hosts.Text})", code: "judge_not_allowed", param: "classifyServer");
            }
        }
        args.AddRange(["--classify-hosts", hosts.Text]);
        if (key is { Length: > 0 })
        {
            env["AMQL_CLASSIFY_API_KEY"] = key;
        }
        return (args, effective ?? "");
    }

    /// <summary>Under the run's start gate (no upload can begin), refuses (409) a start whose rules changed since
    /// <see cref="ClassifyArguments"/> checked them: a different classifier, or rules added or taken away.</summary>
    internal static void RulesUnchanged(string rules, JsonElement body, string? checkedServer, string name)
    {
        string? now = File.Exists(rules) ? (Text(body, "classifyServer") is { } s ? CheckServerText(s) : RulesServer(rules)) ?? "" : null;
        if (now != checkedServer)
        {
            throw new ApiException(409, $"run '{name}''s rules changed as it started: start it again", code: "upload_in_progress", param: "rules");
        }
    }

    /// <summary>Why a rules file does not load, or null when it does.</summary>
    internal static string? RulesProblem(string path)
    {
        try
        {
            Amql.Classify.ClassifyRules.Load(path);
            return null;
        }
        catch (Exception e) when (e is Amql.Classify.ClassifyRulesException or IOException or JsonException)
        {
            return e.Message;
        }
    }

    private static string? RulesServer(string path)
    {
        try
        {
            return Amql.Classify.ClassifyRules.Load(path).Classifier.Server is { Length: > 0 } s ? s.Trim() : null;
        }
        catch (Exception e) when (e is Amql.Classify.ClassifyRulesException or IOException or JsonException)
        {
            throw new ApiException(400, "the rules do not load: " + e.Message, code: "invalid_rules", param: "rules");
        }
    }

    /// <summary>A classifier's address: http(s), one line, no spaces, no <c>user:password@</c> (the key goes in classifyKey).</summary>
    private static string CheckServerText(string server)
    {
        server = server.Trim();
        bool web = server.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || server.StartsWith("https://", StringComparison.OrdinalIgnoreCase);
        if (server.Length is 0 or > 512 || !web || server.Any(c => char.IsWhiteSpace(c) || char.IsControl(c)) ||
            !Uri.TryCreate(server, UriKind.Absolute, out var uri) || uri.UserInfo.Length > 0 || uri.Authority.Contains('%'))
        {
            throw new ApiException(400, "the classifier is an http:// or https:// address, with no user name or password in it", code: "invalid_argument",
                param: "classifyServer");
        }
        return server;
    }

    /// <summary>The client's <c>arguments</c>, every option on <paramref name="allowed"/>, every other token a value after one.</summary>
    internal static List<string> CheckArguments(JsonElement body, HashSet<string> allowed)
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

    /// <summary>The stored name at <c>?index=N</c>: <c>data</c> for 0, <c>data-N</c> after.</summary>
    private static string Stem(HttpContext ctx)
    {
        string text = ctx.Request.Query["index"].ToString();
        int index = text.Length == 0 ? 0
            : int.TryParse(text, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int i) && i < 1000 ? i
            : throw new ApiException(400, "'index' is a whole number below 1000", code: "invalid_argument", param: "index");
        return TrainingRoutes.DataStem("data", index);
    }

    /// <summary>Removes what is stored at a place (<c>data-N.*</c>): an uploaded file of any kind, or a dataset.</summary>
    internal static void RemoveInputsAt(string input, string stem)
    {
        if (!Directory.Exists(input))
        {
            return;
        }
        foreach (string other in Directory.EnumerateFiles(input, stem + ".*").Where(f => !f.EndsWith(".upload", StringComparison.Ordinal) &&
                     !f.EndsWith(".partial", StringComparison.Ordinal)))
        {
            File.Delete(other);
        }
    }

    /// <summary>The files at <c>stem</c>, <c>stem-1</c>, … in order, up to the first place with none.</summary>
    internal static List<string> InputFiles(string input, string stem = "data")
    {
        // Every place sent: stem.E is 0, stem-N.E is N. A gap is refused rather than reading up to it.
        var places = new SortedDictionary<int, string>();
        if (Directory.Exists(input))
        {
            foreach (string file in Directory.EnumerateFiles(input, stem + "*").Order(StringComparer.Ordinal))
            {
                string n = Path.GetFileName(file);
                int dot = n.IndexOf('.', stem.Length);
                if (dot < 0)
                {
                    continue;
                }
                string place = n[stem.Length..dot], rest = n[(dot + 1)..];
                if (!(Extensions.Contains(rest) || rest == TrainingRoutes.DatasetExtension[1..]))
                {
                    continue;
                }
                int index = place.Length == 0 ? 0
                    : place[0] == '-' && place.Length > 1 && place[1..].All(char.IsAsciiDigit) && place[1] != '0' && place.Length <= 4 ? int.Parse(place[1..], System.Globalization.CultureInfo.InvariantCulture)
                    : -1;
                if (index >= 0)
                {
                    places.TryAdd(index, file);
                }
            }
        }
        if (places.Count > 0 && places.Keys.Last() != places.Count - 1)
        {
            var missing = Enumerable.Range(0, places.Keys.Last() + 1).Where(i => !places.ContainsKey(i));
            throw new ApiException(400, $"the {stem} files have a gap: nothing at index {string.Join(", ", missing)} (send it, or DELETE the later ones)",
                code: "invalid_argument", param: "index");
        }
        return places.Values.ToList();
    }

    /// <summary>Receives classify rules into <paramref name="final"/>, refusing (400 <c>invalid_rules</c>) rules that do not load.</summary>
    internal static async Task<JsonObject> ReceiveRules(HttpContext ctx, string final)
    {
        string received = final + "." + Guid.NewGuid().ToString("N") + ".upload";
        var answer = await TrainingRoutes.ReceiveInto(ctx, received);
        if (RulesProblem(received) is { } why)
        {
            File.Delete(received);
            throw new ApiException(400, "the rules do not load: " + why, code: "invalid_rules", param: "rules");
        }
        File.Move(received, final, overwrite: true);
        return answer;
    }

    private static void NotStarted(string dir, string name)
    {
        if (File.Exists(Path.Combine(dir, RequestFile)))
        {
            throw new ApiException(409, $"run '{name}' has run: its files are what it ran with (delete it to start again)", code: "run_exists");
        }
    }

    private static bool CheckpointName(string? name) =>
        name is { Length: > 5 and <= 32 } && name.StartsWith("step-", StringComparison.Ordinal) && name[5..].All(char.IsAsciiDigit);

    /// <summary>A training run of this server, by name (not one of the other kinds' folders).</summary>
    private static string TrainingRunDir(string runsRoot, string name)
    {
        if (!TrainingRoutes.ValidName(name) || name.StartsWith('.'))
        {
            throw new ApiException(400, "'run' is a training run's name", code: "invalid_argument", param: "run");
        }
        string dir = Path.Combine(runsRoot, name);
        return Directory.Exists(dir) ? Path.GetFullPath(dir)
            : throw new ApiException(404, $"there is no training run '{name}'", code: "run_not_found", param: "run");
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
            throw new ApiException(404, $"there is no validation run '{name}' (PUT its files first)", code: "run_not_found", param: "name");
        }
        return dir;
    }

    private static string? Text(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static readonly string[] ResultNames = ["report.json", "rows.jsonl", LogFile, "set.json"];

    private static List<TrainingRoutes.ResultFile> ResultFiles(string dir)
    {
        var list = new List<TrainingRoutes.ResultFile>();
        foreach (string name in ResultNames)
        {
            var info = new FileInfo(Path.Combine(dir, ResultFolder, name));
            if (info.Exists)
            {
                list.Add(new TrainingRoutes.ResultFile(ResultFolder + "/" + name, info.Length));
            }
        }
        return list;
    }

    /// <summary>The log's last progress line and how it ended (<c>finished</c>, <c>stopped</c> by a STOP file, or
    /// <c>stopped</c> with an error's reason).</summary>
    private static (long? Done, long? Of, string? End, string? Reason) ReadLog(string path)
    {
        long? done = null, of = null;
        string? end = null, reason = null;
        if (!File.Exists(path))
        {
            return (null, null, null, null);
        }
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(stream);
            while (reader.ReadLine() is { } line)
            {
                JsonObject? o;
                try
                {
                    o = JsonNode.Parse(line) as JsonObject;
                }
                catch (JsonException)
                {
                    continue;
                }
                switch ((string?)o?["kind"])
                {
                    case "start":
                        of = (long?)o!["rows"];
                        done = 0;
                        end = reason = null;
                        break;
                    case "progress":
                        done = (long?)o!["rows"];
                        of = (long?)o["of"] ?? of;
                        break;
                    case "finished":
                        end = "finished";
                        break;
                    case "stopped":
                        end = "stopped";
                        reason = (string?)o!["reason"];
                        break;
                }
            }
        }
        catch (IOException)
        {
        }
        return (done, of, end, reason);
    }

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
        var (done, of, end, reason) = ReadLog(Path.Combine(dir, ResultFolder, LogFile));
        var launched = runs.Find(Key(name));
        string state;
        string? message = null;
        if (launched is { Exited: false })
        {
            state = File.Exists(Path.Combine(dir, ResultFolder, "STOP")) ? "stopping" : "running";
        }
        else if (launched is { StopRequested: true })
        {
            state = "stopped";
        }
        else if (launched is not null)
        {
            bool byStop = end == "stopped" && reason == "STOP file";
            state = byStop ? "stopped" : launched.ExitCode == 0 ? "finished" : "failed";
            message = state == "failed" ? PersonaRunRoutes.ErrorLine(launched) ?? $"amql-cli exited with code {launched.ExitCode}" : null;
        }
        else if (request is null)
        {
            state = "new";
        }
        else
        {
            // Not launched by this server process: what the run folder says.
            state = end == "finished" ? "finished" : end == "stopped" && reason == "STOP file" ? "stopped" : end == "stopped" ? "failed"
                : File.Exists(Path.Combine(dir, StoppedFile)) ? "stopped" : "interrupted";
            message = state == "failed" ? reason : null;
        }
        return new JsonObject
        {
            ["name"] = name,
            ["container"] = (string?)request?["container"],
            ["run"] = (string?)request?["run"],
            ["weights"] = (string?)request?["weights"],
            ["baseline"] = (string?)request?["baseline"],
            ["state"] = state,
            ["exitCode"] = launched is { Exited: true } ? launched.ExitCode : null,
            ["message"] = message,
            ["started"] = (string?)request?["started"],
            ["rowsDone"] = done,
            ["rowsOf"] = of,
        };
    }
}
