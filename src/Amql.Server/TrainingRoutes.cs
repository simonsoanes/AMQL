using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

namespace Amql.Server;

/// <summary>
/// Training runs for a remote client (<c>--train-runs DIR</c>; docs/remote-training.md, docs/server.md "Training runs"):
/// the server launches and supervises <c>amql-cli train</c> on a container of its model store, one run at a time, in
/// <c>DIR/&lt;name&gt;/</c>, and serves the run's log, output and result files. No training happens in this process.
/// <para>The child runs at below-normal priority and is killed with the server (a job object on Windows, and the
/// host's stopping event everywhere); the run then reads as <c>interrupted</c> and resumes from its checkpoint.</para>
/// </summary>
internal static partial class TrainingRoutes
{
    /// <summary>The most calibration text an optimise request may carry (a conversion reads at most its token budget).</summary>
    internal const int MaxCalibrationChars = 16 << 20;

    /// <summary>The options a client may pass through; everything naming a path is the server's to choose.</summary>
    internal static readonly HashSet<string> AllowedOptions = new(StringComparer.Ordinal)
    {
        "--epochs", "--steps", "--lr", "--seq-len", "--batch", "--accumulate", "--eos", "--freeze", "--train-only", "--train-experts", "--train-expert-routes", "--device",
        "--warmup", "--schedule", "--min-lr", "--weight-decay", "--clip", "--eval-every", "--save-every", "--save-minutes", "--keep",
        "--seed", "--tf32", "--no-recompute", "--threads", "--max-minutes", "--component", "--data-mix",
        "--optimizer", "--sven-rank", "--sven-rtol", "--sven-kappa",
        "--soap-frequency", "--soap-ns-steps", "--soap-no-sqrt", "--soap-max-dim",
        // The gradient-concentration diagnostic: no saved state, but it changes what a run logs, so the CLI fixes it.
        "--rowan-trust", "--rowan-unit-gain", "--rowan-diag", "--rowan-diag-every",
        // A persona the run creates and holds (docs/persona-vectors.md, section 5): every option but the two paths and
        // mode teacher's two. The spec goes up with the data (PUT …/persona/{path}) and the server passes --persona and
        // --confine itself; --persona-data names a file and is not taken; mode teacher stays local, as --teacher does.
        "--persona-mode", "--persona-share", "--persona-gate", "--persona-lambda", "--persona-mu", "--persona-taps", "--persona-hold",
        "--persona-hold-gain", "--persona-hold-max", "--persona-measure-every", "--persona-max-tokens",
        // Corpus validation as the run trains (docs/corpus-validation.md): the files and rules go up with the data
        // (…/data/validate, …/dataset/validate, …/validate-rules) and the server passes --validate and
        // --validate-classify itself; the classifier's server and key come in the start's 'validate' block.
        "--validate-every", "--validate-fail-above", "--validate-limit", "--validate-class-field", "--validate-text-field",
        "--validate-class-by", "--validate-classify-model",
        // Prompt and prefix tuning (docs/prompt-prefix-tuning.md): the run ends with an adapter in <run>/adapter, not a
        // patch; --virtual-from names a folder and is not taken.
        "--tune", "--virtual-tokens", "--virtual-init",
    };

    /// <summary>"prompt" or "prefix" when the run in <paramref name="dir"/> trains virtual tokens (its run.json says so); null otherwise.</summary>
    internal static string? VirtualRun(string dir)
    {
        try
        {
            string file = Path.Combine(dir, RunFile);
            string? tune = File.Exists(file) ? JsonNode.Parse(File.ReadAllText(file))?["tune"]?.GetValue<string>() : null;
            return tune is "prompt" or "prefix" ? tune : null;
        }
        catch (Exception e) when (e is JsonException or IOException or InvalidOperationException or FormatException)
        {
            return null;
        }
    }

    /// <summary>The rules for classifying a run's validation rows, in its input.</summary>
    private const string ValidateRulesFile = "validate-rules.json";

    /// <summary>The folder of a run's input that holds the persona spec and its files.</summary>
    private const string PersonaFolder = "persona";

    private const string LogFile = "train.log.jsonl";
    private const string RunFile = "run.json";
    private const string LatestFile = "latest.json";
    private const string PauseFile = "PAUSE";
    private const string InputFolder = "input";
    private const int OutputLines = 2000;

    /// <summary>Of a checkpoint (and of best/): the files a client fetches. Never the optimizer's moments.</summary>
    private static readonly string[] CheckpointFiles = ["state.json", "shard-plan.json", "weights.safetensors"];

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        var trainer = new RunSupervisor();
        app.Lifetime.ApplicationStopping.Register(trainer.KillAll);

        string Root(HttpContext ctx) => RunsRoot(ctx, settings);
        MapTrained(app, registry, settings);

        app.MapPost("/amql/optimise", async (HttpContext ctx) =>
        {
            string root = Root(ctx);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            if (body.ValueKind != JsonValueKind.Object || Text(body, "container") is not string container)
                throw new ApiException(400, "container is required", code: "invalid_argument");
            string? previous = Text(body, "fromRun");
            bool hasSuite = body.TryGetProperty("suite", out var suite) && suite.ValueKind == JsonValueKind.Object;
            if (hasSuite == (previous != null) || (Text(body, "judge") != null && Text(body, "decision") != null))
                throw new ApiException(400, "Choose suite or fromRun and at most one judge", code: "invalid_argument");
            string name = "optimise-" + Guid.NewGuid().ToString("N");
            string dir = Path.GetFullPath(RunDir(root, name, mustExist: false));
            string cases = Path.Combine(dir, "suite.json");
            var args = new List<string> { "optimise", Path.GetFullPath(ContainerPath(settings, container)),
                "--report", Path.Combine(dir, "report.json") };
            if (previous != null)
            {
                string file = Path.GetFullPath(Path.Combine(RunDir(root, previous, true), "report.json"));
                if (!File.Exists(file) || trainer.Find(previous) is { Exited: false })
                    throw new ApiException(409, "No finished report", code: "no_report");
                args.AddRange(["--from-report", file]);
            }
            else args.AddRange(["--suite", cases]);
            if (Text(body, "judge") is string judge)
                args.AddRange(["--judge", judge == "self" ? judge : Path.GetFullPath(ContainerPath(settings, judge))]);
            if (Text(body, "decision") is string decision)
                args.AddRange(["--decision", Path.GetFullPath(ContainerPath(settings, decision))]);
            if (previous != null || body.TryGetProperty("export", out var export) && export.ValueKind == JsonValueKind.True)
                args.AddRange(["--out", Path.Combine(dir, "export")]);
            // Conversion (suite key convert) trains on calibration text the request carries; the suite may not name a
            // server path for it.
            var suiteText = hasSuite ? suite.GetRawText() : null;
            string? calibration = Text(body, "calibration");
            if (hasSuite && suite.TryGetProperty("convert", out var convert) && convert.ValueKind != JsonValueKind.Null)
            {
                // Paths on the server are never taken from the request, in any spelling the CLI's reader accepts.
                if (convert.ValueKind != JsonValueKind.Object || convert.EnumerateObject().Any(p =>
                        p.Name.Equals("calibration", StringComparison.OrdinalIgnoreCase) || p.Name.Equals("scratch", StringComparison.OrdinalIgnoreCase)))
                    throw new ApiException(400, "convert is an object without calibration or scratch paths; send the text as calibration", code: "invalid_argument");
                if (string.IsNullOrWhiteSpace(calibration))
                    throw new ApiException(400, "convert needs calibration text", code: "invalid_argument");
                if (calibration.Length > MaxCalibrationChars)
                    throw new ApiException(400, $"calibration text is limited to {MaxCalibrationChars:N0} characters", code: "invalid_argument");
                var node = JsonNode.Parse(suiteText!)!.AsObject();
                node["convert"]!["calibration"] = Path.Combine(dir, "calibration.txt");
                suiteText = node.ToJsonString();
            }
            else if (calibration != null)
                throw new ApiException(400, "calibration is only read with a convert suite", code: "invalid_argument");
            Directory.CreateDirectory(dir);
            if (calibration != null && suiteText != null)
                await File.WriteAllTextAsync(Path.Combine(dir, "calibration.txt"), calibration, ctx.RequestAborted);
            if (hasSuite) await File.WriteAllTextAsync(cases, suiteText, ctx.RequestAborted);
            trainer.Start(name, dir, container, args, null, null);
            return Results.Accepted($"/amql/training/runs/{name}", new { name });
        });

        app.MapGet("/amql/optimise/{name}/report", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            string file = Path.GetFullPath(Path.Combine(dir, "report.json"));
            return File.Exists(file) && trainer.Find(name) is not { Exited: false }
                ? Results.File(file, "application/json") : Results.NotFound();
        }));

        app.MapGet("/amql/training", (Delegate)((HttpContext ctx) =>
        {
            if (settings.TrainRuns is null)
            {
                ManagementRoutes.Manager(ctx, settings);
                return Results.Json(new JsonObject { ["enabled"] = false, ["cli"] = null, ["runs"] = new JsonArray() }, Json);
            }
            string root = Root(ctx);
            var runs = new JsonArray();
            foreach (var dir in Directory.EnumerateDirectories(root).OrderBy(d => d, StringComparer.OrdinalIgnoreCase))
            {
                string name = Path.GetFileName(dir);
                if (ValidName(name) && name != AdapterRunRoutes.Folder && name != PersonaRunRoutes.Folder && name != ValidationRunRoutes.Folder && name != PipelineRoutes.Folder)
                {
                    runs.Add(trainer.Info(name, dir));
                }
            }
            return Results.Json(new JsonObject { ["enabled"] = true, ["cli"] = FindCli(), ["runs"] = runs }, Json);
        }));

        app.MapGet("/amql/training/runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(trainer.Info(name, dir), Json);
        }));

        app.MapPut("/amql/training/runs/{name}/data/{which}", async (HttpContext ctx, string name, string which) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            if (which is not ("data" or "eval" or "validate"))
            {
                throw new ApiException(400, "the file is 'data', 'eval' or 'validate'", code: "invalid_argument", param: "which");
            }
            string ext = ctx.Request.Query["ext"].ToString() is { Length: > 0 } e ? e : "jsonl";
            if (which == "validate" ? !ValidationRunRoutes.Extensions.Contains(ext) : ext is not ("jsonl" or "txt" or "parquet"))
            {
                throw new ApiException(400, which == "validate" ? "'ext' is one of " + string.Join(", ", ValidationRunRoutes.Extensions)
                    : "'ext' is jsonl, txt or parquet", code: "invalid_argument", param: "ext");
            }
            int index = DataIndex(ctx, which);
            string stem = DataStem(which, index);
            if (trainer.IsGoing(name))
            {
                throw new ApiException(409, $"run '{name}' is going; its files cannot change", code: "training_busy");
            }
            if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
            {
                limit.MaxRequestBodySize = null;
            }
            string input = Path.Combine(dir, InputFolder);
            Directory.CreateDirectory(input);
            string final = Path.Combine(input, $"{stem}.{ext}");
            string partial = final + ".partial";
            var (bytes, sha) = await ReceiveFile(ctx, partial);
            // One file of each kind: a .txt replacing a .jsonl leaves no stale one for --data to pick.
            foreach (var other in Directory.EnumerateFiles(input, stem + ".*").Where(f => !f.EndsWith(".partial", StringComparison.Ordinal)))
            {
                File.Delete(other);
            }
            File.Move(partial, final, overwrite: true);
            return Results.Json(new JsonObject { ["bytes"] = bytes, ["sha256"] = sha }, Json);
        });

        // A Hugging Face dataset in place of a data file: the server keeps its name alone and the trainer streams its files
        // from the Hub as it reads them, so nothing is uploaded and nothing of the data is written here
        // (docs/hf-datasets.md). The dataset is looked up now, with the server's own token, so a name that cannot be read
        // is refused before the run starts.
        app.MapPut("/amql/training/runs/{name}/dataset/{which}", async (HttpContext ctx, string name, string which) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            if (which is not ("data" or "eval" or "validate"))
            {
                throw new ApiException(400, "the dataset is 'data', 'eval' or 'validate'", code: "invalid_argument", param: "which");
            }
            int index = DataIndex(ctx, which);
            if (trainer.IsGoing(name))
            {
                throw new ApiException(409, $"run '{name}' is going; its data cannot change", code: "training_busy");
            }
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            string text = Text(doc!.RootElement, "dataset") ?? throw new ApiException(400,
                "'dataset' names a Hugging Face dataset: hf://datasets/owner/name[@rev][/files][?config=…&split=…]", code: "invalid_argument", param: "dataset");
            var resolved = await ResolveDataset(doc.RootElement, text, ctx.RequestAborted);
            string input = Path.Combine(dir, InputFolder);
            Directory.CreateDirectory(input);
            string stem = DataStem(which, index);
            foreach (var other in Directory.EnumerateFiles(input, stem + ".*"))
            {
                File.Delete(other);
            }
            // The files pinned to the commit looked up: the run reads exactly what was answered here.
            File.WriteAllLines(Path.Combine(input, stem + DatasetExtension), resolved.Files.Select(f => f.Id));
            return Results.Json(DatasetAnswer(resolved), Json);
        });

        // Classify rules for the run's validation rows (docs/corpus-validation.md): checked as they arrive.
        app.MapPut("/amql/training/runs/{name}/validate-rules", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            // Under the run's gate, which its start takes too: the rules checked at the start are the ones it reads.
            using var upload = RunGates.Upload(GateKey(name), () => trainer.IsGoing(name), name);
            return Results.Json(await ValidationRunRoutes.ReceiveRules(ctx, Path.Combine(dir, InputFolder, ValidateRulesFile)), Json);
        });

        // Takes back a validation file (?index=N) or the rules, so a place can be cleared before a start.
        app.MapDelete("/amql/training/runs/{name}/data/validate", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            int index = DataIndex(ctx, "validate");
            using var upload = RunGates.Upload(GateKey(name), () => trainer.IsGoing(name), name);
            ValidationRunRoutes.RemoveInputsAt(Path.Combine(dir, InputFolder), DataStem("validate", index));
            return Results.Json(new JsonObject { ["name"] = name, ["removed"] = DataStem("validate", index) }, Json);
        }));

        app.MapDelete("/amql/training/runs/{name}/validate-rules", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            using var upload = RunGates.Upload(GateKey(name), () => trainer.IsGoing(name), name);
            File.Delete(Path.Combine(dir, InputFolder, ValidateRulesFile));
            return Results.Json(new JsonObject { ["name"] = name, ["removed"] = "validate-rules" }, Json);
        }));

        app.MapPut("/amql/training/runs/{name}/persona/{**path}", async (HttpContext ctx, string name, string path) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            string final = InputPath(Path.Combine(dir, InputFolder, PersonaFolder), path);
            // Under the run's gate, which its start takes too: no spec changes between the start's check and the run.
            using var upload = RunGates.Upload(GateKey(name), () => trainer.IsGoing(name), name);
            return Results.Json(await ReceiveInto(ctx, final), Json);
        });

        app.MapPost("/amql/training/runs/{name}", async (HttpContext ctx, string name) =>
        {
            string root = Root(ctx);
            string dir = RunDir(root, name, mustExist: true);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            if (Text(body, "over") is { } over)
            {
                if (File.Exists(Path.Combine(dir, InputFolder, ValidateRulesFile)) || body.TryGetProperty("validate", out _))
                {
                    throw new ApiException(400, "a run over a loaded model validates with classes from a field only: it runs in this server's process, " +
                        "where no classifier key can be kept to it (remove the rules)", code: "invalid_argument", param: "validate");
                }
                // A loaded model, trained in this process from the weights it serves (TrainingRoutes.InSitu.cs).
                StartInSitu(registry, trainer, name, dir, body, over);
                return Results.Json(trainer.Info(name, dir), Json);
            }
            string containerName = Text(body, "container") ?? throw new ApiException(400, "'container' names a container in the model store, or 'over' a loaded model",
                code: "invalid_argument", param: "container");
            string container = ContainerPath(settings, containerName);
            var extra = CheckArguments(body);
            var (tp, key, nodes) = NodeArguments(body, registry);
            var hub = HubEnvironment(body);
            if (File.Exists(Path.Combine(dir, LogFile)) || File.Exists(Path.Combine(dir, LatestFile)))
            {
                throw new ApiException(409, $"run '{name}' has already trained: resume it, or delete it first", code: "run_exists");
            }
            string input = Path.Combine(dir, InputFolder);
            var (inputs, dataArgs) = InputArguments(name, input);
            var args = new List<string> { "train", container };
            args.AddRange(inputs);
            string rules = Path.Combine(input, ValidateRulesFile);
            if (File.Exists(rules) && !inputs.Contains("--validate"))
            {
                throw new ApiException(400, "the run has validation rules but no validation files: PUT them to …/data/validate first", code: "invalid_argument", param: "validate");
            }
            if (!File.Exists(rules) && extra.Any(a => a is "--validate-class-by" or "--validate-classify-model"))
            {
                throw new ApiException(400, "--validate-class-by and --validate-classify-model need rules: PUT them to …/validate-rules first",
                    code: "invalid_argument", param: "rules");
            }
            var classifyEnv = new Dictionary<string, string>();
            var validateBlock = body.TryGetProperty("validate", out var validate) ? validate : default;
            var (classifyArgs, checkedServer) = await ValidationRunRoutes.ClassifyArguments(validateBlock,
                File.Exists(rules) ? rules : null, "validate-", JudgeHosts(settings), classifyEnv, ctx.RequestAborted);
            args.AddRange(classifyArgs);
            if (classifyEnv.Count > 0)
            {
                hub = hub is null ? classifyEnv : new Dictionary<string, string>(hub.Concat(classifyEnv));
            }
            // The run ends with its patch alone: the store's containers change only by a commit (…/bake, then commit).
            args.AddRange(["--out", dir, "--patch-only"]);
            args.AddRange(extra);
            args.AddRange(tp);
            // The persona spec is checked and the run started under the gate its uploads take: what was checked is
            // what the trainer reads.
            RunGates.Start(GateKey(name), name, () =>
            {
                ValidationRunRoutes.RulesUnchanged(rules, validateBlock, checkedServer, name);
                var persona = PersonaArguments(input, extra, body);
                if (persona.Count > 0)
                {
                    // The trainer reads the spec's files: held inside the run, as persona runs are.
                    args.InsertRange(2 + 2 * dataArgs, [.. persona, "--confine", dir]);
                }
                trainer.Start(name, dir, containerName, args, key, nodes, hub);
                return true;
            });
            return Results.Json(trainer.Info(name, dir), Json);
        });

        app.MapPost("/amql/training/runs/{name}/resume", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            using var doc = await ManagementRoutes.Body(ctx, required: false);
            JsonElement body = doc?.RootElement ?? default;
            string? containerName = doc is null ? null : Text(body, "container");
            if (containerName is null && ReadInSitu(dir) is { } inSitu)
            {
                // Started over a loaded model: resumed over it, in this process.
                ResumeInSitu(registry, trainer, name, dir, body, inSitu);
                return Results.Json(trainer.Info(name, dir), Json);
            }
            string container;
            if (containerName is not null)
            {
                container = ContainerPath(settings, containerName);
            }
            else
            {
                // The container the run was started on, as long as it is still one of the store's.
                string? recorded = ReadRun(dir)?.Container;
                string store = settings.ModelStore ?? throw new ApiException(501, "this server has no model store: start it with --model-store <folder>",
                    "not_implemented", "no_model_store");
                if (recorded is null || !Path.GetFullPath(recorded).StartsWith(Path.GetFullPath(store).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar,
                        StringComparison.OrdinalIgnoreCase))
                {
                    throw new ApiException(400, "the run does not name a container of this store: give 'container'", code: "invalid_argument", param: "container");
                }
                container = recorded;
                containerName = Path.GetFileName(recorded.TrimEnd('/', '\\'));
            }
            List<string> extra = doc is null ? new() : CheckArguments(body);
            if (!TrainerTakesPersona && extra.Any(x => x.StartsWith("--persona", StringComparison.Ordinal)))
            {
                throw new ApiException(400, "this server's amql-cli train does not take --persona yet (the persona training loss is not built)",
                    code: "persona_not_supported", param: "persona");
            }
            TeacherRefusal(extra);
            (List<string> tp, string? key, List<string>? nodes) = doc is null ? (new List<string>(), null, null) : NodeArguments(body, registry);
            if (!File.Exists(Path.Combine(dir, LatestFile)))
            {
                throw new ApiException(409, $"run '{name}' has no checkpoint to resume from", code: "no_checkpoint");
            }
            var args = new List<string> { "train", container, "--out", dir, "--resume", "--patch-only" };
            args.AddRange(extra);
            args.AddRange(tp);
            trainer.Start(name, dir, containerName, args, key, nodes, doc is null ? null : HubEnvironment(body));
            return Results.Json(trainer.Info(name, dir), Json);
        });

        app.MapPost("/amql/training/runs/{name}/bake", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (VirtualRun(dir) is { } tune)
            {
                throw new ApiException(409, $"run '{name}' is {tune} tuning: it ends with an adapter in adapter/, not a patch. Give it to a model with " +
                    "PUT /v1/models/{id}/virtual-tokens/{name} {\"path\": \"<run>/adapter\"}, or bake it with amql-cli virtual-tokens bake",
                    code: "not_a_patch");
            }
            using var doc = await ManagementRoutes.Body(ctx, required: false);
            JsonElement body = doc?.RootElement ?? default;
            return Results.Json(await BakeAsync(settings, trainer, name, dir, body, ctx.RequestAborted), Json, statusCode: 201);
        });

        app.MapPost("/amql/training/runs/{name}/pause", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (!trainer.IsGoing(name))
            {
                throw new ApiException(409, $"run '{name}' is not going", code: "not_running");
            }
            File.WriteAllText(Path.Combine(dir, PauseFile), "");
            return Results.Json(trainer.Info(name, dir), Json);
        }));

        app.MapPost("/amql/training/runs/{name}/stop", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (!trainer.Stop(name))
            {
                throw new ApiException(409, $"run '{name}' is not going", code: "not_running");
            }
            return Results.Json(trainer.Info(name, dir), Json);
        }));

        app.MapGet("/amql/training/runs/{name}/log", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            await ServeLog(ctx, Path.Combine(dir, LogFile));
        });

        app.MapGet("/amql/training/runs/{name}/output", (Delegate)((HttpContext ctx, string name) =>
        {
            RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(OutputJson(trainer, name, Offset(ctx, "from")), Json);
        }));

        app.MapGet("/amql/training/runs/{name}/files", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(FilesJson(ResultFiles(dir)), Json);
        }));

        app.MapGet("/amql/training/runs/{name}/files/{**path}", (Delegate)((HttpContext ctx, string name, string path) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return ServeResult(dir, ResultFiles(dir), name, path);
        }));

        app.MapDelete("/amql/training/runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (trainer.IsGoing(name))
            {
                throw new ApiException(409, $"run '{name}' is going: stop it first", code: "training_busy");
            }
            trainer.Forget(name);
            Directory.Delete(dir, recursive: true);
            return Results.Json(new JsonObject { ["name"] = name, ["deleted"] = true }, Json);
        }));

        // Adapter build runs share the run folder, the auth and the one-run-at-a-time supervisor (docs/server.md).
        AdapterRunRoutes.Map(app, registry, settings, trainer);
        DrafterRunRoutes.Map(app, registry, settings, trainer);
        AuthorRunRoutes.Map(app, registry, settings);
        // Persona actions (profile, measure, bake, flag) for a client's Persona page, likewise.
        PersonaRunRoutes.Map(app, settings, trainer);
        // Corpus validations for a client's Validate page, likewise (docs/corpus-validation.md).
        ValidationRunRoutes.Map(app, settings, trainer);
    }

    private static Amql.Persona.JudgeHosts? _judgeHosts;
    private static string? _judgeHostsText;

    /// <summary>The server's <c>--judge-hosts</c>, parsed once.</summary>
    private static Amql.Persona.JudgeHosts JudgeHosts(ServerSettings settings)
    {
        if (_judgeHosts is null || _judgeHostsText != settings.JudgeHosts)
        {
            _judgeHosts = Amql.Persona.JudgeHosts.Parse(settings.JudgeHosts);
            _judgeHostsText = settings.JudgeHosts;
        }
        return _judgeHosts;
    }

    /// <summary>The store folder a training run was started on (<c>store/name</c> or a version, <c>store/name@N</c>); null
    /// when the run records none, or one outside this server's store.</summary>
    internal static string? StoreContainerOf(ServerSettings settings, string runDir)
    {
        if (ReadRun(runDir)?.Container is not { } recorded || settings.ModelStore is not { } store)
        {
            return null;
        }
        // The store's folder the recorded path lies in (a container may be served from a version inside it).
        string root = Path.GetFullPath(store).TrimEnd(Path.DirectorySeparatorChar);
        for (string? at = Path.GetFullPath(recorded).TrimEnd(Path.DirectorySeparatorChar); at is not null; at = Path.GetDirectoryName(at))
        {
            if (Path.GetDirectoryName(at) is { } parent && string.Equals(parent.TrimEnd(Path.DirectorySeparatorChar), root, StringComparison.OrdinalIgnoreCase))
            {
                return at;
            }
        }
        return null;
    }

    // ── shared with adapter runs ────────────────────────────────────────────

    /// <summary>The run folder root (<c>--train-runs</c>), behind the management auth; 501 without one.</summary>
    internal static string RunsRoot(HttpContext ctx, ServerSettings settings)
    {
        ManagementRoutes.Manager(ctx, settings);
        string root = settings.TrainRuns ?? throw new ApiException(501,
            "this server does not run training: it was started with --no-train", "not_implemented", "no_training");
        Directory.CreateDirectory(root);
        return root;
    }

    /// <summary>Streams the request body to <paramref name="partial"/>, hashing it: its length and SHA-256.</summary>
    internal static async Task<(long Bytes, string Sha256)> ReceiveFile(HttpContext ctx, string partial)
    {
        long bytes = 0;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        await using (var file = new FileStream(partial, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20, useAsync: true))
        {
            var buffer = new byte[1 << 20];
            int n;
            while ((n = await ctx.Request.Body.ReadAsync(buffer, ctx.RequestAborted)) > 0)
            {
                hash.AppendData(buffer, 0, n);
                await file.WriteAsync(buffer.AsMemory(0, n), ctx.RequestAborted);
                bytes += n;
            }
        }
        return (bytes, Convert.ToHexStringLower(hash.GetHashAndReset()));
    }

    internal static JsonObject OutputJson(RunSupervisor trainer, string key, long from)
    {
        var (next, lines) = trainer.Output(key, from);
        return new JsonObject
        {
            ["next"] = next,
            ["lines"] = new JsonArray(lines.Select(l => (JsonNode?)l).ToArray()),
        };
    }

    internal static JsonArray FilesJson(IEnumerable<ResultFile> files) =>
        new(files.Select(f => (JsonNode?)new JsonObject { ["path"] = f.Path, ["bytes"] = f.Bytes }).ToArray());

    /// <summary>One of the listed result files, ranges allowed: nothing else of the run and nothing outside it.</summary>
    internal static IResult ServeResult(string dir, IEnumerable<ResultFile> listed, string name, string path)
    {
        var match = listed.FirstOrDefault(f => string.Equals(f.Path, path, StringComparison.Ordinal))
            ?? throw new ApiException(404, $"run '{name}' has no result file '{path}'", code: "file_not_found", param: "path");
        string full = Path.Combine(dir, match.Path.Replace('/', Path.DirectorySeparatorChar));
        var stream = new FileStream(full, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 16, useAsync: true);
        return Results.File(stream, "application/octet-stream", enableRangeProcessing: true);
    }

    /// <summary>A log file from byte <c>from</c>, its length in <c>X-Log-Length</c>.</summary>
    internal static async Task ServeLog(HttpContext ctx, string path)
    {
        long from = Offset(ctx, "from");
        ctx.Response.ContentType = "text/plain; charset=utf-8";
        if (!File.Exists(path))
        {
            ctx.Response.Headers["X-Log-Length"] = "0";
            return;
        }
        await using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        long length = file.Length;
        ctx.Response.Headers["X-Log-Length"] = length.ToString(CultureInfo.InvariantCulture);
        if (from >= length)
        {
            return;
        }
        file.Position = from;
        ctx.Response.ContentLength = length - from;
        var buffer = new byte[81920];
        long left = length - from;
        while (left > 0)
        {
            int n = await file.ReadAsync(buffer.AsMemory(0, (int)Math.Min(buffer.Length, left)), ctx.RequestAborted);
            if (n == 0)
            {
                break;
            }
            await ctx.Response.Body.WriteAsync(buffer.AsMemory(0, n), ctx.RequestAborted);
            left -= n;
        }
    }

    // ── a persona's spec ────────────────────────────────────────────────────

    /// <summary>True: <c>amql-cli train</c> takes <c>--persona</c>. Kept as a switch, since an older CLI ignores options
    /// it does not know (a run would train without a persona and say nothing): while false they are refused.</summary>
    internal static bool TrainerTakesPersona { get; set; } = true;

    /// <summary>The gate a training run's persona uploads and its start share (<see cref="RunGates"/>).</summary>
    private static string GateKey(string name) => "training:" + name;

    /// <summary>
    /// <c>--persona &lt;spec&gt;</c> when the request asks for one (<c>"persona": true</c>) and sent the spec (the one
    /// <c>*.persona.json</c> at the top of the run's <c>input/persona/</c>); nothing otherwise, whatever an earlier attempt
    /// under the same name left there. Persona options without a spec, more than one spec, and mode teacher are refused,
    /// and everything persona is refused while the trainer does not take it (<see cref="TrainerTakesPersona"/>).
    /// </summary>
    private static List<string> PersonaArguments(string input, List<string> extra, JsonElement body)
    {
        bool asked = body.ValueKind == JsonValueKind.Object && body.TryGetProperty("persona", out var p) && p.ValueKind == JsonValueKind.True;
        bool options = extra.Any(a => a.StartsWith("--persona", StringComparison.Ordinal));
        if (!asked && !options)
        {
            return new List<string>();
        }
        if (!TrainerTakesPersona)
        {
            throw new ApiException(400, "this server's amql-cli train does not take --persona yet (the persona training loss is not built): " +
                "start the run without the Persona group", code: "persona_not_supported", param: "persona");
        }
        TeacherRefusal(extra);
        string folder = Path.Combine(input, PersonaFolder);
        var specs = asked && Directory.Exists(folder)
            ? Directory.EnumerateFiles(folder, "*.persona.json").Order(StringComparer.Ordinal).ToList()
            : new List<string>();
        if (specs.Count > 1)
        {
            throw new ApiException(400, "the run was sent more than one persona spec (*.persona.json at the top of its persona files)", code: "invalid_argument", param: "persona");
        }
        if (specs.Count == 0)
        {
            throw new ApiException(400, "persona options need the spec: PUT it to /amql/training/runs/{name}/persona/<name>.persona.json and start with \"persona\": true",
                code: "invalid_argument", param: "persona");
        }
        PersonaRunRoutes.CheckSpec(specs[0], folder);
        return ["--persona", specs[0]];
    }

    /// <summary>Persona mode <c>teacher</c> needs a second model in the engine and stays local, as <c>--teacher</c> does.</summary>
    private static void TeacherRefusal(List<string> extra)
    {
        for (int i = 0; i < extra.Count; i++)
        {
            string a = extra[i];
            string? mode = a == "--persona-mode" && i + 1 < extra.Count ? extra[i + 1]
                : a.StartsWith("--persona-mode=", StringComparison.Ordinal) ? a["--persona-mode=".Length..] : null;
            if (mode == "teacher")
            {
                throw new ApiException(400, "'--persona-mode teacher' is for runs on the client's own computer, as --teacher is",
                    code: "invalid_argument", param: "--persona-mode");
            }
        }
    }

    /// <summary>
    /// The full path of an uploaded file at <paramref name="relative"/> under <paramref name="root"/>: segments of
    /// letters, digits, '.', '_' and '-' (no "..", none empty), at most six deep, and inside the root.
    /// </summary>
    internal static string InputPath(string root, string relative)
    {
        var parts = relative.Split('/');
        if (parts.Length is 0 or > 6 || parts.Any(p => p.Length is 0 or > 128 || p == "." || p.Contains("..", StringComparison.Ordinal) ||
                !p.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-') || Amql.Persona.PersonaPaths.IsReservedName(p)))
        {
            throw new ApiException(400, "a file's path is up to six '/'-separated names of letters, digits, '.', '_' and '-', without '..', " +
                "a trailing '.' or a Windows device name",
                code: "invalid_argument", param: "path");
        }
        string full = Path.GetFullPath(Path.Combine(root, Path.Combine(parts)));
        if (!full.StartsWith(Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
        {
            throw new ApiException(400, "a file's path stays inside its folder", code: "invalid_argument", param: "path");
        }
        return full;
    }

    /// <summary>Receives the request body into <paramref name="final"/> (through a partial file) and answers its length and hash.</summary>
    internal static async Task<JsonObject> ReceiveInto(HttpContext ctx, string final)
    {
        if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = null;
        }
        Directory.CreateDirectory(Path.GetDirectoryName(final)!);
        string partial = final + ".partial";
        var (bytes, sha) = await ReceiveFile(ctx, partial);
        File.Move(partial, final, overwrite: true);
        return new JsonObject { ["bytes"] = bytes, ["sha256"] = sha };
    }

    // ── names, paths and arguments ──────────────────────────────────────────

    internal static bool ValidName(string name) =>
        name.Length is > 0 and <= 64 && !name.Contains("..") && name is not "." &&
        name.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-') && !Amql.Persona.PersonaPaths.IsReservedName(name);

    private static string RunDir(string root, string name, bool mustExist)
    {
        if (!ValidName(name) || name == AdapterRunRoutes.Folder || name == PersonaRunRoutes.Folder || name == ValidationRunRoutes.Folder || name == PipelineRoutes.Folder)
        {
            throw new ApiException(400, "a run's name is 1 to 64 of letters, digits, '.', '_' and '-', without '..'", code: "invalid_run_name", param: "name");
        }
        string dir = Path.Combine(root, name);
        if (mustExist && !Directory.Exists(dir))
        {
            throw new ApiException(404, $"there is no run '{name}'", code: "run_not_found", param: "name");
        }
        return dir;
    }

    internal static string ContainerPath(ServerSettings settings, string name)
    {
        string store = settings.ModelStore ?? throw new ApiException(501, "this server has no model store: start it with --model-store <folder>",
            "not_implemented", "no_model_store");
        ModelStoreRoutes.CheckName(name);
        string dir = ModelStoreRoutes.CurrentDir(store, name);
        return File.Exists(Path.Combine(dir, "index.json")) ? dir.NotMicromodel(name)
            : throw new ApiException(404, $"the model store has no container '{name}'", code: "container_not_found", param: "container");
    }

    /// <summary>The stored name of a training file: <c>data</c> for the first (and for eval), <c>data-N</c> after.</summary>
    internal static string DataStem(string which, int index) => index == 0 ? which : $"{which}-{index}";

    /// <summary>The run's training files in order: data, data-1, data-2, … up to the first missing one.</summary>
    private static List<string> DataFiles(string input)
    {
        var files = new List<string>();
        for (int i = 0; InputFile(input, DataStem("data", i)) is { } file; i++)
        {
            files.Add(file);
        }
        return files;
    }

    private static string? InputFile(string input, string which) =>
        Directory.Exists(input) ? Directory.EnumerateFiles(input, which + ".*").FirstOrDefault(f =>
            f.EndsWith(".jsonl", StringComparison.Ordinal) || f.EndsWith(".txt", StringComparison.Ordinal) ||
            f.EndsWith(".parquet", StringComparison.Ordinal) || f.EndsWith(DatasetExtension, StringComparison.Ordinal)) : null;

    /// <summary>A run's reference to a Hugging Face dataset, in place of its data: the dataset's files pinned to a commit,
    /// one a line.</summary>
    internal const string DatasetExtension = ".hf";

    /// <summary>What a stored input passes to the trainer: an uploaded file's path, or a dataset's pinned files, each a
    /// Hugging Face dataset file (any other line is refused, so the reference cannot name a path on this server).</summary>
    internal static List<string> DataArguments(string file)
    {
        if (!file.EndsWith(DatasetExtension, StringComparison.Ordinal))
        {
            return [file];
        }
        var lines = File.ReadAllLines(file).Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
        if (lines.Count == 0 || lines.Any(l => Amql.Hf.Datasets.DataFiles.PinnedFile(l) is null))
        {
            throw new ApiException(400, $"{Path.GetFileName(file)} does not name a dataset's files: PUT the dataset again", code: "invalid_argument", param: "dataset");
        }
        return lines;
    }

    /// <summary>
    /// The client's Hugging Face token (<c>hfToken</c> in the body), for the datasets a run streams: null when none was
    /// sent (the server's own then reads, if it has one). Like the judge's key it is held in memory only: it reaches the
    /// run's child in <c>HF_TOKEN</c>, never its command line, a file of the run or an answer.
    /// </summary>
    internal static string? HubToken(JsonElement body)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("hfToken", out var v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        string? token = v.ValueKind == JsonValueKind.String ? v.GetString()?.Trim() : null;
        if (token is null || token.Length > 4096 || token.Any(c => char.IsControl(c) || char.IsWhiteSpace(c)))
        {
            throw new ApiException(400, "'hfToken' is a Hugging Face token: one word of text", code: "invalid_argument", param: "hfToken");
        }
        return token.Length == 0 ? null : token;
    }

    /// <summary>The child's environment for the client's token (<see cref="HubToken"/>): HF_TOKEN in place of the
    /// server's own, and HUGGING_FACE_HUB_TOKEN with it, so neither of the server's is read in its place.</summary>
    internal static Dictionary<string, string>? HubEnvironment(JsonElement body, Dictionary<string, string>? more = null)
    {
        if (HubToken(body) is not { } token)
        {
            return more;
        }
        var env = more ?? new Dictionary<string, string>();
        env["HF_TOKEN"] = token;
        env["HUGGING_FACE_HUB_TOKEN"] = token;
        return env;
    }

    /// <summary>
    /// Looks up a dataset a client named, with the client's token (<see cref="HubToken"/>) or else the server's: its
    /// files pinned to the commit found. 400 <c>invalid_argument</c> for what is not a dataset, <c>dataset_unreadable</c>
    /// for one the Hub does not let this server read.
    /// </summary>
    internal static async Task<Amql.Hf.Datasets.HfResolution> ResolveDataset(JsonElement body, string text, CancellationToken cancel, string param = "dataset")
    {
        var dataset = Amql.Hf.Datasets.HfDatasetRef.TryParse(text) ?? throw new ApiException(400,
            $"'{text}' is not a Hugging Face dataset: hf://datasets/owner/name… or its huggingface.co address", code: "invalid_argument", param: param);
        Amql.Hf.Datasets.HfResolution resolved;
        try
        {
            using (Amql.Hf.Datasets.HfDatasets.UseToken(HubToken(body)))
            {
                resolved = await Task.Run(() => Amql.Hf.Datasets.HfDatasets.Resolve(dataset.Spec, cancel), cancel);
            }
        }
        catch (Amql.Hf.Datasets.HfDatasetException e)
        {
            string whose = HubToken(body) is null ? "this server" : "the token sent";
            throw new ApiException(400, $"{whose} cannot read the dataset: {e.Message}", code: "dataset_unreadable", param: param);
        }
        if (resolved.Files.Count == 0)
        {
            throw new ApiException(400, $"{dataset.Spec} has no data files for this choice", code: "dataset_unreadable", param: param);
        }
        return resolved;
    }

    /// <summary>What a dataset route answers: the dataset, the commit its files are pinned to, how many and how large.</summary>
    internal static JsonObject DatasetAnswer(Amql.Hf.Datasets.HfResolution resolved) => new()
    {
        ["dataset"] = resolved.Ref.Spec,
        ["commit"] = resolved.Files[0].Commit,
        ["files"] = resolved.Files.Count,
        ["bytes"] = resolved.Files.Sum(f => Math.Max(0, f.Size)),
        ["config"] = resolved.Config,
        ["splits"] = new JsonArray(resolved.Splits.Select(x => (JsonNode)x).ToArray()),
    };

    /// <summary>A data file's place: <c>?index=N</c> (0-based, in training order); the held-out data is one.</summary>
    private static int DataIndex(HttpContext ctx, string which)
    {
        string indexText = ctx.Request.Query["index"].ToString();
        int index = indexText.Length == 0 ? 0
            : int.TryParse(indexText, NumberStyles.None, CultureInfo.InvariantCulture, out int i) && i < 1000 ? i
            : throw new ApiException(400, "'index' is a whole number below 1000", code: "invalid_argument", param: "index");
        if (which == "eval" && index != 0)
        {
            throw new ApiException(400, "there is one held-out file: 'index' is 0 for eval", code: "invalid_argument", param: "index");
        }
        return index;
    }

    /// <summary>The client's <c>arguments</c>: every option on the allow-list, every other token a value after one.</summary>
    internal static List<string> CheckArguments(JsonElement body)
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
                if (!AllowedOptions.Contains(option))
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

    /// <summary>The run's nodes: a <c>tp</c> block (one model spread across them) or a <c>dp</c> block (a copy of the
    /// model on each), never both, as amql-cli's options with the cluster key remote nodes need.</summary>
    private static (List<string> Args, string? Key, List<string>? Nodes) NodeArguments(JsonElement body, ModelRegistry registry)
    {
        bool Has(string name) => body.TryGetProperty(name, out var block) && block.ValueKind != JsonValueKind.Null;
        if (Has("tp") && Has("dp"))
        {
            throw new ApiException(400, "a run is tensor-parallel ('tp') or data-parallel ('dp'), not both", code: "invalid_argument", param: "dp");
        }
        return Has("dp") ? DpArguments(body, registry) : TpArguments(body, registry);
    }

    /// <summary>
    /// The <c>dp</c> block as <c>--dp-local</c>, <c>--dp</c>, <c>--dp-capacity</c>, <c>--dp-sync</c>, <c>--dp-outer</c>,
    /// <c>--dp-outer-lr</c>, <c>--dp-outer-momentum</c> and <c>--dp-wire</c>, with the cluster key remote nodes need.
    /// Every worker reads its sequences from the head (<c>--dp-data head</c>): a shard is a path, and a client names none.
    /// </summary>
    private static (List<string> Args, string? Key, List<string>? Nodes) DpArguments(JsonElement body, ModelRegistry registry)
    {
        var args = new List<string>();
        var dp = body.GetProperty("dp");
        if (dp.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "'dp' is an object", code: "invalid_argument", param: "dp");
        }
        var local = Strings(dp, "local");
        var nodes = Strings(dp, "nodes");
        if (local.Any(d => d.Length is 0 or > 16 || !d.All(char.IsAsciiLetterOrDigit)))
        {
            throw new ApiException(400, "'dp.local' lists device ordinals or 'cpu'", code: "invalid_argument", param: "dp.local");
        }
        if (nodes.Any(n => n.Length is 0 or > 255 || n.LastIndexOf(':') <= 0 ||
                           !n.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '-' or ':' or '[' or ']' or '_')))
        {
            throw new ApiException(400, "'dp.nodes' lists host:port addresses", code: "invalid_argument", param: "dp.nodes");
        }
        if (local.Count + nodes.Count == 0)
        {
            throw new ApiException(400, "'dp' names a worker for each copy beside the server's own: 'dp.local' devices or 'dp.nodes' addresses",
                code: "invalid_argument", param: "dp");
        }
        var capacities = new List<string>();
        if (dp.TryGetProperty("capacities", out var caps) && caps.ValueKind != JsonValueKind.Null)
        {
            if (caps.ValueKind != JsonValueKind.Array)
            {
                throw new ApiException(400, "'dp.capacities' is a list of weights, the server's own first", code: "invalid_argument", param: "dp.capacities");
            }
            foreach (var c in caps.EnumerateArray())
            {
                if (c.ValueKind != JsonValueKind.Number || !c.TryGetDouble(out double w) || !(w >= 0) || !double.IsFinite(w))
                {
                    throw new ApiException(400, "'dp.capacities' is a list of weights, 0 or more", code: "invalid_argument", param: "dp.capacities");
                }
                capacities.Add(w.ToString(CultureInfo.InvariantCulture));
            }
        }
        double? Number(string name, Func<double, bool> ok, string what)
        {
            if (!dp.TryGetProperty(name, out var v) || v.ValueKind == JsonValueKind.Null)
            {
                return null;
            }
            return v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out double d) && double.IsFinite(d) && ok(d) ? d
                : throw new ApiException(400, $"'dp.{name}' is {what}", code: "invalid_argument", param: "dp." + name);
        }
        string? Choice(string name, params string[] allowed)
        {
            if (!dp.TryGetProperty(name, out var v) || v.ValueKind == JsonValueKind.Null)
            {
                return null;
            }
            return v.ValueKind == JsonValueKind.String && allowed.Contains(v.GetString()) ? v.GetString()
                : throw new ApiException(400, $"'dp.{name}' is {string.Join(" or ", allowed)}", code: "invalid_argument", param: "dp." + name);
        }
        string? sync = null;
        if (dp.TryGetProperty("sync", out var s) && s.ValueKind != JsonValueKind.Null)
        {
            sync = s.ValueKind == JsonValueKind.String ? s.GetString() : null;
            bool every = sync is not null && sync.StartsWith("every:", StringComparison.Ordinal) && sync.Length <= 16 &&
                         int.TryParse(sync[6..], NumberStyles.None, CultureInfo.InvariantCulture, out int k) && k >= 1;
            if (sync != "step" && !every)
            {
                throw new ApiException(400, "'dp.sync' is \"step\" or \"every:K\" (K at least 1)", code: "invalid_argument", param: "dp.sync");
            }
        }
        string? outer = Choice("outer", "avg", "nesterov");
        double? outerLr = Number("outerLr", d => d > 0, "a number above 0");
        double? outerMomentum = Number("outerMomentum", d => d is >= 0 and < 1, "a number from 0 up to, not including, 1");
        string? wire = Choice("wire", "f32", "bf16");
        if (local.Count > 0)
        {
            args.AddRange(["--dp-local", string.Join(',', local)]);
        }
        string? key = null;
        if (nodes.Count > 0)
        {
            var ring = registry.Keys;
            var found = ring.Get(ClusterKeyRing.DefaultName) ?? ring.Keys.FirstOrDefault()
                ?? throw new ApiException(409, "this server has no cluster key to join other nodes with: PUT /v1/cluster/key first", code: "no_cluster_key");
            key = Encoding.UTF8.GetString(found.Secret);
            args.AddRange(["--dp", string.Join(',', nodes)]);
        }
        if (capacities.Count > 0)
        {
            args.AddRange(["--dp-capacity", string.Join(',', capacities)]);
        }
        if (sync is not null) args.AddRange(["--dp-sync", sync]);
        if (outer is not null) args.AddRange(["--dp-outer", outer]);
        if (outerLr is { } lr) args.AddRange(["--dp-outer-lr", lr.ToString(CultureInfo.InvariantCulture)]);
        if (outerMomentum is { } momentum) args.AddRange(["--dp-outer-momentum", momentum.ToString(CultureInfo.InvariantCulture)]);
        if (wire is not null) args.AddRange(["--dp-wire", wire]);
        var all = local.Select(d => "local:" + d).Concat(nodes).ToList();
        return (args, key, all);
    }

    /// <summary>The <c>tp</c> block as <c>--tp-local</c>, <c>--tp</c> and <c>--tp-capacity</c>, with the cluster key it needs.</summary>
    private static (List<string> Args, string? Key, List<string>? Nodes) TpArguments(JsonElement body, ModelRegistry registry)
    {
        var args = new List<string>();
        if (!body.TryGetProperty("tp", out var tp) || tp.ValueKind == JsonValueKind.Null)
        {
            return (args, null, null);
        }
        if (tp.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "'tp' is an object", code: "invalid_argument", param: "tp");
        }
        var local = Strings(tp, "local");
        var nodes = Strings(tp, "nodes");
        if (local.Any(d => d.Length is 0 or > 16 || !d.All(char.IsAsciiLetterOrDigit)))
        {
            throw new ApiException(400, "'tp.local' lists device ordinals or 'cpu'", code: "invalid_argument", param: "tp.local");
        }
        if (nodes.Any(n => n.Length is 0 or > 255 || n.LastIndexOf(':') <= 0 ||
                           !n.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '-' or ':' or '[' or ']' or '_')))
        {
            throw new ApiException(400, "'tp.nodes' lists host:port addresses", code: "invalid_argument", param: "tp.nodes");
        }
        var capacities = new List<string>();
        if (tp.TryGetProperty("capacities", out var caps) && caps.ValueKind != JsonValueKind.Null)
        {
            if (caps.ValueKind != JsonValueKind.Array)
            {
                throw new ApiException(400, "'tp.capacities' is a list of GB", code: "invalid_argument", param: "tp.capacities");
            }
            foreach (var c in caps.EnumerateArray())
            {
                if (c.ValueKind != JsonValueKind.Number || !c.TryGetDouble(out double gb) || gb <= 0)
                {
                    throw new ApiException(400, "'tp.capacities' is a list of positive GB", code: "invalid_argument", param: "tp.capacities");
                }
                capacities.Add(gb.ToString(CultureInfo.InvariantCulture));
            }
        }
        if (local.Count > 0)
        {
            args.AddRange(["--tp-local", string.Join(',', local)]);
        }
        string? key = null;
        if (nodes.Count > 0)
        {
            var ring = registry.Keys;
            var found = ring.Get(ClusterKeyRing.DefaultName) ?? ring.Keys.FirstOrDefault()
                ?? throw new ApiException(409, "this server has no cluster key to join other nodes with: PUT /v1/cluster/key first", code: "no_cluster_key");
            key = Encoding.UTF8.GetString(found.Secret);
            args.AddRange(["--tp", string.Join(',', nodes)]);
        }
        if (capacities.Count > 0)
        {
            args.AddRange(["--tp-capacity", string.Join(',', capacities)]);
        }
        if (Text(tp, "component") is { } component)
        {
            if (component.Length is 0 or > 64 || !component.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-'))
            {
                throw new ApiException(400, "'tp.component' is a component's name", code: "invalid_argument", param: "tp.component");
            }
            args.AddRange(["--component", component]);
        }
        var all = local.Select(d => "local:" + d).Concat(nodes).ToList();
        return (args, key, all.Count > 0 ? all : null);
    }

    private static List<string> Strings(JsonElement o, string name)
    {
        if (!o.TryGetProperty(name, out var v) || v.ValueKind == JsonValueKind.Null)
        {
            return [];
        }
        if (v.ValueKind != JsonValueKind.Array || v.EnumerateArray().Any(x => x.ValueKind != JsonValueKind.String))
        {
            throw new ApiException(400, $"'tp.{name}' is a list of strings", code: "invalid_argument", param: "tp." + name);
        }
        return v.EnumerateArray().Select(x => x.GetString()!.Trim()).ToList();
    }

    private static string? Text(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    internal static long Offset(HttpContext ctx, string name)
    {
        string s = ctx.Request.Query[name].ToString();
        if (s.Length == 0)
        {
            return 0;
        }
        return long.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out long v) ? v
            : throw new ApiException(400, $"'{name}' is a whole number", code: "invalid_argument", param: name);
    }

    /// <summary>amql-cli: <c>AMQL_CLI</c>, else beside this server, else on PATH; null when none is found.</summary>
    internal static string? FindCli()
    {
        if (Environment.GetEnvironmentVariable("AMQL_CLI") is { Length: > 0 } set)
        {
            return File.Exists(set) ? Path.GetFullPath(set) : null;
        }
        string exe = OperatingSystem.IsWindows() ? "amql-cli.exe" : "amql-cli";
        string beside = Path.Combine(AppContext.BaseDirectory, exe);
        if (File.Exists(beside))
        {
            return beside;
        }
        foreach (var dir in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            try
            {
                string candidate = Path.Combine(dir.Trim('"'), exe);
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }
            catch (ArgumentException)
            {
                // a malformed PATH entry
            }
        }
        return null;
    }

    // ── run folder ──────────────────────────────────────────────────────────

    internal sealed record ResultFile(string Path, long Bytes);

    /// <summary>The files a client fetches (docs/remote-training.md, "Results"): never <c>optimizer.safetensors</c>.</summary>
    internal static List<ResultFile> ResultFiles(string dir)
    {
        var list = new List<ResultFile>();
        void Add(string relative)
        {
            var info = new FileInfo(Path.Combine(dir, relative.Replace('/', Path.DirectorySeparatorChar)));
            if (info.Exists)
            {
                list.Add(new ResultFile(relative, info.Length));
            }
        }
        if (File.Exists(Path.Combine(dir, "report.json")))
        {
            Add("report.json");
            string export = Path.Combine(dir, "export");
            if (Directory.Exists(export))
                foreach (string file in Directory.EnumerateFiles(export, "*", new EnumerationOptions
                    { RecurseSubdirectories = true, AttributesToSkip = FileAttributes.ReparsePoint }))
                    Add(Path.GetRelativePath(dir, file).Replace('\\', '/'));
        }
        foreach (var f in new[] { RunFile, LogFile, LatestFile, "patch.safetensors", "adapter/adapter_config.json", "adapter/virtual_tokens.safetensors" })
        {
            Add(f);
        }
        if (LatestCheckpoint(dir) is { } checkpoint)
        {
            foreach (var f in CheckpointFiles)
            {
                Add(checkpoint + "/" + f);
            }
        }
        foreach (var f in CheckpointFiles)
        {
            Add("best/" + f);
        }
        // Corpus validation's reports (docs/corpus-validation.md): one per validated step, with its rows.
        string validation = Path.Combine(dir, "validation");
        if (Directory.Exists(validation))
        {
            foreach (string file in Directory.EnumerateFiles(validation, "step-*").Order(StringComparer.Ordinal))
            {
                string n = Path.GetFileName(file);
                if (n.EndsWith(".json", StringComparison.Ordinal) || n.EndsWith(".rows.jsonl", StringComparison.Ordinal))
                {
                    Add("validation/" + n);
                }
            }
        }
        return list;
    }

    /// <summary>The latest complete checkpoint, as latest.json names it (relative, '/'-separated), and its step.</summary>
    private static string? LatestCheckpoint(string dir) => ReadLatest(dir).Path;

    private static (string? Path, int? Step) ReadLatest(string dir)
    {
        using var doc = ReadJson(Path.Combine(dir, LatestFile));
        if (doc is null || Text(doc.RootElement, "checkpoint") is not { } relative)
        {
            return (null, null);
        }
        string normal = relative.Replace('\\', '/').Trim('/');
        if (normal.Split('/').Any(p => p is "" or "." or "..") || normal.Contains(':') || !Directory.Exists(Path.Combine(dir, normal)))
        {
            return (null, null);
        }
        int? step = doc.RootElement.TryGetProperty("step", out var s) && s.TryGetInt32(out int n) ? n : null;
        return (normal, step);
    }

    private sealed record RunRecord(string? Container, DateTime? Started);

    private static RunRecord? ReadRun(string dir)
    {
        using var doc = ReadJson(Path.Combine(dir, RunFile));
        if (doc is null)
        {
            return null;
        }
        DateTime? started = Text(doc.RootElement, "started") is { } s &&
                            DateTime.TryParse(s, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at) ? at : null;
        return new RunRecord(Text(doc.RootElement, "container"), started);
    }

    private static JsonDocument? ReadJson(string path)
    {
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            return JsonDocument.Parse(stream);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    /// <summary>What a run folder says (as Studio's TrainingRuns.Describe reads it): the log's progress and end,
    /// else the latest checkpoint's state.</summary>
    internal sealed record FolderState(bool Started, string? End, int Step, int TotalSteps, int? CheckpointStep, string? Message);

    internal static FolderState ReadFolder(string dir)
    {
        bool started = false;
        string? end = null, message = null;
        int step = 0, total = 0;
        string log = Path.Combine(dir, LogFile);
        if (File.Exists(log))
        {
            try
            {
                using var stream = new FileStream(log, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var reader = new StreamReader(stream);
                while (reader.ReadLine() is { } line)
                {
                    if (string.IsNullOrWhiteSpace(line))
                    {
                        continue;
                    }
                    try
                    {
                        using var doc = JsonDocument.Parse(line);
                        var o = doc.RootElement;
                        string? kind = Text(o, "kind");
                        int s = o.ValueKind == JsonValueKind.Object && o.TryGetProperty("step", out var st) && st.TryGetInt32(out int n) ? n : step;
                        switch (kind)
                        {
                            case "start":
                                started = true;
                                end = null;
                                message = null;
                                step = s;
                                if (o.TryGetProperty("steps", out var t) && t.TryGetInt32(out int tt))
                                {
                                    total = tt;
                                }
                                break;
                            case "step" or "skip":
                                step = s;
                                break;
                            case "paused" or "finished":
                                step = s;
                                end = kind;
                                message = Text(o, "reason");
                                break;
                        }
                    }
                    catch (JsonException)
                    {
                        // a line cut short by a write in progress
                    }
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }

        var (checkpoint, checkpointStep) = ReadLatest(dir);
        if (!started && checkpoint is not null)
        {
            using var state = ReadJson(Path.Combine(dir, checkpoint, "state.json"));
            if (state is not null && state.RootElement.ValueKind == JsonValueKind.Object)
            {
                var o = state.RootElement;
                step = o.TryGetProperty("step", out var st) && st.TryGetInt32(out int n) ? n : checkpointStep ?? 0;
                if (o.TryGetProperty("options", out var options) && options.ValueKind == JsonValueKind.Object &&
                    options.TryGetProperty("steps", out var steps) && steps.TryGetInt32(out int t))
                {
                    total = t;
                }
                bool finished = o.TryGetProperty("finished", out var f) && f.ValueKind == JsonValueKind.True;
                end = finished ? "finished" : Text(o, "stoppedBecause") is not null ? "paused" : null;
            }
        }
        if (checkpoint is not null)
        {
            checkpointStep ??= step;
        }
        return new FolderState(started || checkpoint is not null, end, step, total, checkpointStep, message);
    }

    private static bool IsBeingWritten(string path)
    {
        try
        {
            using var probe = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None);
            return false;
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException)
        {
            return false;
        }
        catch (IOException)
        {
            return true;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    // ── the child process ───────────────────────────────────────────────────

    /// <summary>The run this server launched (one at a time) and what earlier launches ended as.</summary>
    internal sealed class RunSupervisor
    {
        private readonly object _gate = new();
        private readonly Dictionary<string, Launched> _launched = new(StringComparer.OrdinalIgnoreCase);
        private Launched? _current;

        public bool IsGoing(string name)
        {
            lock (_gate)
            {
                return _current is { Exited: false } c && string.Equals(c.Name, name, StringComparison.OrdinalIgnoreCase);
            }
        }

        public void Start(string name, string dir, string container, List<string> args, string? clusterKey, List<string>? nodes,
            IReadOnlyDictionary<string, string>? environment = null)
        {
            string cli = FindCli() ?? throw new ApiException(501, "amql-cli was not found beside the server, in AMQL_CLI or on PATH",
                "not_implemented", "no_cli");
            lock (_gate)
            {
                if (_current is { Exited: false } busy)
                {
                    throw new ApiException(409, $"run '{busy.Name}' is going; this server trains one run at a time", code: "training_busy");
                }
                var info = new ProcessStartInfo
                {
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    RedirectStandardInput = false,
                    CreateNoWindow = true,
                    WorkingDirectory = dir,
                };
                if (cli.EndsWith(".dll", StringComparison.OrdinalIgnoreCase))
                {
                    info.FileName = "dotnet";
                    info.ArgumentList.Add(cli);
                }
                else
                {
                    info.FileName = cli;
                }
                foreach (var a in args)
                {
                    info.ArgumentList.Add(a);
                }
                // The key reaches the child by its environment only, never its command line; and no other key leaks in.
                info.Environment.Remove("AMQL_CLUSTER_KEY");
                info.Environment.Remove("AMQL_JUDGE_API_KEY");
                info.Environment.Remove("AMQL_GENERATOR_API_KEY");
                info.Environment.Remove("AMQL_CLASSIFY_API_KEY");
                if (clusterKey is not null)
                {
                    info.Environment["AMQL_CLUSTER_KEY"] = clusterKey;
                }
                foreach (var (variable, value) in environment ?? new Dictionary<string, string>())
                {
                    info.Environment[variable] = value;
                }
                File.Delete(Path.Combine(dir, PauseFile));
                var run = new Launched(name, container, nodes);
                var process = new Process { StartInfo = info, EnableRaisingEvents = true };
                process.OutputDataReceived += (_, e) => run.AddLine(e.Data);
                process.ErrorDataReceived += (_, e) => run.AddLine(e.Data);
                process.Exited += (_, _) => run.MarkExited(process);
                if (!process.Start())
                {
                    throw new ApiException(500, "amql-cli did not start", "server_error");
                }
                run.Process = process;
                ChildJob.Add(process);
                try
                {
                    process.PriorityClass = ProcessPriorityClass.BelowNormal;
                }
                catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception or PlatformNotSupportedException)
                {
                    // exited already, or a platform that refuses: it still runs
                }
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                if (process.HasExited)
                {
                    run.MarkExited(process);
                }
                _launched[name] = run;
                _current = run;
            }
        }

        /// <summary>
        /// Starts a run in this process, on a thread of its own at below-normal priority, under the same rule of one run
        /// at a time. <paramref name="begin"/> is called once the run may start and may refuse it by throwing; what it
        /// returns is the run, given where its console lines go, and answers its exit code.
        /// </summary>
        public void StartHere(string name, string container, CancellationTokenSource cancel, Func<Func<TextWriter, int>> begin)
        {
            lock (_gate)
            {
                if (_current is { Exited: false } busy)
                {
                    throw new ApiException(409, $"run '{busy.Name}' is going; this server trains one run at a time", code: "training_busy");
                }
                var work = begin();
                var run = new Launched(name, container, null) { Cancel = cancel };
                var thread = new Thread(() =>
                {
                    int code = -1;
                    try
                    {
                        using var output = new LineWriter(run.AddLine);
                        code = work(output);
                    }
                    catch (OperationCanceledException)
                    {
                        run.AddLine("cancelled");
                    }
                    catch (Exception e)
                    {
                        run.AddLine($"error: {e.Message}");
                        ServerApp.Log($"run '{name}' failed: {e}");
                    }
                    finally
                    {
                        run.MarkEnded(code);
                    }
                })
                {
                    IsBackground = true,
                    Priority = ThreadPriority.BelowNormal,
                    Name = $"amql {name}",
                };
                _launched[name] = run;
                _current = run;
                thread.Start();
            }
        }

        public bool Stop(string name)
        {
            Launched? run;
            lock (_gate)
            {
                run = _current is { Exited: false } c && string.Equals(c.Name, name, StringComparison.OrdinalIgnoreCase) ? c : null;
            }
            if (run?.Cancel is { } cancel)
            {
                // It stops at its next device turn.
                run.StopRequested = true;
                cancel.Cancel();
                run.Ended.Wait(TimeSpan.FromSeconds(60));
                return true;
            }
            if (run?.Process is not { } p)
            {
                return false;
            }
            run.StopRequested = true;
            try
            {
                p.Kill(entireProcessTree: true);
                p.WaitForExit(10_000);
            }
            catch (InvalidOperationException)
            {
                // exited on its own meanwhile
            }
            run.MarkExited(p);
            return true;
        }

        public void KillAll()
        {
            Launched? run;
            lock (_gate)
            {
                run = _current;
            }
            if (run is { Exited: false, Cancel: { } cancel })
            {
                cancel.Cancel();
                run.Ended.Wait(TimeSpan.FromSeconds(5));
                return;
            }
            if (run is { Exited: false, Process: { } p })
            {
                try
                {
                    p.Kill(entireProcessTree: true);
                    p.WaitForExit(5_000);
                }
                catch (InvalidOperationException)
                {
                }
            }
        }

        /// <summary>The launch of a run by this server, or null.</summary>
        public Launched? Find(string name)
        {
            lock (_gate)
            {
                return _launched.GetValueOrDefault(name);
            }
        }

        public void Forget(string name)
        {
            lock (_gate)
            {
                _launched.Remove(name);
            }
        }

        public (long Next, List<string> Lines) Output(string name, long from)
        {
            Launched? run;
            lock (_gate)
            {
                run = _launched.GetValueOrDefault(name);
            }
            return run is null ? (0, []) : run.Lines(from);
        }

        public JsonObject Info(string name, string dir)
        {
            Launched? run;
            lock (_gate)
            {
                run = _launched.GetValueOrDefault(name);
            }
            var folder = ReadFolder(dir);
            var record = ReadRun(dir);
            string state;
            string? message = folder.Message;
            int? exitCode = null;
            if (run is not null && !run.Exited)
            {
                state = File.Exists(Path.Combine(dir, PauseFile)) ? "pausing" : folder.Started ? "running" : "starting";
            }
            else if (run is not null)
            {
                exitCode = run.ExitCode;
                if (run.StopRequested)
                {
                    state = "stopped";
                }
                else if (run.ExitCode != 0)
                {
                    state = "failed";
                    message = run.LastLine ?? $"amql-cli exited with code {run.ExitCode}";
                }
                else
                {
                    state = File.Exists(Path.Combine(dir, "report.json")) ? "finished" :
                        folder.End ?? (folder.Started ? "interrupted" : "failed");
                }
            }
            else
            {
                state = File.Exists(Path.Combine(dir, "report.json")) ? "finished"
                    : IsBeingWritten(Path.Combine(dir, LogFile)) ? "running"
                    : folder.End ?? (folder.Started ? "interrupted" : "new");
            }
            var o = new JsonObject
            {
                ["name"] = name,
                ["state"] = state,
                ["container"] = run?.Container ?? (record?.Container is { } c ? Path.GetFileName(c.TrimEnd('/', '\\')) : null),
                ["step"] = folder.Step,
                ["totalSteps"] = folder.TotalSteps,
                ["checkpointStep"] = folder.CheckpointStep,
                ["started"] = (record?.Started ?? run?.Started)?.ToUniversalTime().ToString("o", CultureInfo.InvariantCulture),
            };
            if (exitCode is not null)
            {
                o["exitCode"] = exitCode;
            }
            if (message is not null)
            {
                o["message"] = message;
            }
            if (run?.Nodes is { } nodes)
            {
                o["nodes"] = new JsonArray(nodes.Select(n => (JsonNode?)n).ToArray());
            }
            if (ReadInSitu(dir) is { } inSitu)
            {
                // Trained over a loaded model in this process: the model, its container, and whether the result went in.
                o["over"] = inSitu["over"]?.DeepClone();
                o["apply"] = inSitu["apply"]?.DeepClone();
                o["promotion"] = inSitu["promotion"]?.DeepClone() ?? JsonValue.Create("latest");
                o["min_eval_gain"] = inSitu["min_eval_gain"]?.DeepClone() ?? JsonValue.Create(0);
                if (inSitu["container"]?.GetValue<string>() is { } served)
                {
                    o["container"] = Path.GetFileName(served.TrimEnd('/', '\\'));
                }
                if (ReadJson(Path.Combine(dir, AppliedFile)) is { } applied)
                {
                    using (applied)
                    {
                        o["applied"] = JsonNode.Parse(applied.RootElement.GetRawText());
                    }
                }
            }
            return o;
        }
    }

    internal sealed class Launched(string name, string container, List<string>? nodes)
    {
        private readonly object _gate = new();
        private readonly Queue<string> _lines = new();
        private long _count;
        private volatile bool _exited;

        public string Name { get; } = name;
        public string Container { get; } = container;
        public List<string>? Nodes { get; } = nodes;
        public DateTime Started { get; } = DateTime.UtcNow;
        public Process? Process { get; set; }

        /// <summary>Stops a run in this process (<see cref="RunSupervisor.StartHere"/>); null for a child's.</summary>
        public CancellationTokenSource? Cancel { get; init; }

        /// <summary>Set when a run in this process has ended.</summary>
        public ManualResetEventSlim Ended { get; } = new(false);
        public volatile bool StopRequested;
        public bool Exited => _exited;
        public int? ExitCode { get; private set; }
        public string? LastLine { get; private set; }

        public void AddLine(string? line)
        {
            if (line is null)
            {
                return;
            }
            lock (_gate)
            {
                _lines.Enqueue(line);
                _count++;
                if (line.Trim().Length > 0)
                {
                    LastLine = line;
                }
                while (_lines.Count > OutputLines)
                {
                    _lines.Dequeue();
                }
            }
        }

        public (long Next, List<string> Lines) Lines(long from)
        {
            lock (_gate)
            {
                long first = _count - _lines.Count;
                return (_count, _lines.Skip((int)Math.Max(0, from - first)).ToList());
            }
        }

        public void MarkEnded(int code)
        {
            ExitCode = code;
            _exited = true;
            Ended.Set();
        }

        public void MarkExited(Process p)
        {
            if (_exited)
            {
                return;
            }
            try
            {
                if (!p.HasExited)
                {
                    return;
                }
                // Drains the redirected output before the exit is seen, so the last line is in.
                p.WaitForExit();
                ExitCode = p.ExitCode;
            }
            catch (InvalidOperationException)
            {
                ExitCode ??= -1;
            }
            _exited = true;
        }
    }

    /// <summary>A run's console lines, handed over a line at a time.</summary>
    private sealed class LineWriter(Action<string?> line) : StringWriter(CultureInfo.InvariantCulture)
    {
        public override void Write(char value)
        {
            if (value != '\n')
            {
                base.Write(value);
                return;
            }
            line(ToString().TrimEnd('\r'));
            GetStringBuilder().Clear();
        }

        public override void Write(char[] buffer, int index, int count)
        {
            foreach (char c in buffer.AsSpan(index, count))
            {
                Write(c);
            }
        }

        public override void Write(string? value)
        {
            foreach (char c in value ?? "")
            {
                Write(c);
            }
        }

        public override void WriteLine(string? value)
        {
            Write(value);
            Write('\n');
        }

        public override void WriteLine() => Write('\n');
    }

    /// <summary>On Windows, a job object that kills every child when this process goes, however it goes.</summary>
    private static class ChildJob
    {
        private static readonly Lazy<IntPtr> Job = new(Create);

        public static void Add(Process p)
        {
            if (!OperatingSystem.IsWindows() || Job.Value == IntPtr.Zero)
            {
                return;
            }
            try
            {
                AssignProcessToJobObject(Job.Value, p.Handle);
            }
            catch (InvalidOperationException)
            {
            }
        }

        private static IntPtr Create()
        {
            if (!OperatingSystem.IsWindows())
            {
                return IntPtr.Zero;
            }
            IntPtr job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero)
            {
                return IntPtr.Zero;
            }
            var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            {
                BasicLimitInformation = new JOBOBJECT_BASIC_LIMIT_INFORMATION { LimitFlags = 0x2000 },   // KILL_ON_JOB_CLOSE
            };
            int size = Marshal.SizeOf<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>();
            IntPtr ptr = Marshal.AllocHGlobal(size);
            try
            {
                Marshal.StructureToPtr(info, ptr, false);
                if (!SetInformationJobObject(job, 9, ptr, (uint)size))   // JobObjectExtendedLimitInformation
                {
                    return IntPtr.Zero;
                }
            }
            finally
            {
                Marshal.FreeHGlobal(ptr);
            }
            return job;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct IO_COUNTERS
        {
            public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount, ReadTransferCount, WriteTransferCount, OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateJobObject(IntPtr attributes, string? name);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetInformationJobObject(IntPtr job, int infoClass, IntPtr info, uint length);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    }
}
