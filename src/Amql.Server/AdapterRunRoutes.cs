using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Entail;
using Amql.Inference;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;

namespace Amql.Server;

/// <summary>
/// Adapter build runs (docs/server.md, "Adapter build runs"): an Entail program compiled and tried, or a LoRA trained,
/// over what a served model runs now, in a child <c>amql-cli adapter-run</c> on the CPU, or (a LoRA, <c>"hot": true</c>)
/// in this process on the engine the model serves from, between its requests; in
/// <c>&lt;--train-runs&gt;/.adapter-runs/&lt;name&gt;/</c>. They share the training runs' folder, auth, log and output
/// paging and supervisor, so one run of either kind goes at a time.
/// </summary>
internal static class AdapterRunRoutes
{
    /// <summary>The folder under <c>--train-runs</c> that holds adapter runs (not a training run's name).</summary>
    public const string Folder = ".adapter-runs";

    private const string InputFolder = "input";
    private const string RenderedFolder = "rendered";
    private const string LoraLog = "trained/train.log.jsonl";

    /// <summary>The <c>lora-train</c> options a client may pass (docs/ariadne-self-improvement.md, S4).</summary>
    internal static readonly HashSet<string> LoraOptions = new(StringComparer.Ordinal)
    {
        "--layers", "--rank", "--alpha", "--lr", "--steps", "--eval-every", "--clip", "--weight-decay", "--target-loss", "--seed",
        "--anchor-tokens", "--anchor-weight", "--batch", "--keep-best", "--no-decode", "--optimizer", "--rowan-trust",
    };

    // Options that take no value.
    private static readonly HashSet<string> Flags = new(StringComparer.Ordinal) { "--keep-best", "--no-decode" };

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private static string Key(string name) => "adapter-run:" + name;

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings, TrainingRoutes.RunSupervisor runs)
    {
        string Root(HttpContext ctx)
        {
            string root = Path.Combine(TrainingRoutes.RunsRoot(ctx, settings), Folder);
            Directory.CreateDirectory(root);
            return root;
        }

        app.MapGet("/amql/adapter-runs", (Delegate)((HttpContext ctx) =>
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

        app.MapPut("/amql/adapter-runs/{name}/input/{file}", async (HttpContext ctx, string name, string file) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: false);
            if (!TrainingRoutes.ValidName(file))
            {
                throw new ApiException(400, "an input file's name is 1 to 64 of letters, digits, '.', '_' and '-'", code: "invalid_argument", param: "file");
            }
            if (runs.IsGoing(Key(name)))
            {
                throw new ApiException(409, $"run '{name}' is going; its files cannot change", code: "training_busy");
            }
            if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
            {
                limit.MaxRequestBodySize = null;
            }
            string input = Path.Combine(dir, InputFolder);
            Directory.CreateDirectory(input);
            string final = Path.Combine(input, file);
            var (bytes, sha) = await TrainingRoutes.ReceiveFile(ctx, final + ".partial");
            File.Move(final + ".partial", final, overwrite: true);
            return Results.Json(new JsonObject { ["bytes"] = bytes, ["sha256"] = sha }, Json);
        });

        app.MapPost("/amql/adapter-runs/{name}", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            string kind = Text(body, "kind") is "entail" or "lora" or "self-train" ? Text(body, "kind")!
                : throw new ApiException(400, "'kind' is \"entail\", \"lora\" or \"self-train\"", code: "invalid_argument", param: "kind");
            // Self-train always trains on the engine the model serves from: nothing is loaded a second time.
            if (kind == "self-train" && Bool(body, "hot") == false)
            {
                throw new ApiException(400, "a self-train run trains on the served engine only (\"hot\" cannot be false)", code: "invalid_argument", param: "hot");
            }
            bool hot = kind == "self-train" || (Bool(body, "hot") ?? false);
            if (hot && kind == "entail")
            {
                throw new ApiException(400, "only a LoRA is trained hot (an Entail adapter is compiled, not trained)", code: "invalid_argument", param: "hot");
            }
            if (runs.IsGoing(Key(name)))
            {
                throw new ApiException(409, $"run '{name}' is going", code: "training_busy");
            }
            if (File.Exists(Path.Combine(dir, AdapterRun.SpecFile)))
            {
                throw new ApiException(409, $"run '{name}' has already run: delete it first", code: "run_exists");
            }
            JsonObject spec;
            ModelHost host;
            int weights;
            // A dataset the body names is read from the Hub here, with the client's token when it sends one (held for
            // this request only), as the inputs are rendered; the run's child reads the rendered files alone.
            using (Amql.Hf.Datasets.HfDatasets.UseToken(TrainingRoutes.HubToken(body)))
            {
                try
                {
                    spec = StartSpec(registry, body, kind, hot, dir, out host, out weights);
                }
                catch (Amql.Hf.Datasets.HfDatasetException e)
                {
                    throw new ApiException(400, $"{(TrainingRoutes.HubToken(body) is null ? "this server" : "the token sent")} cannot read the dataset: {e.Message}",
                        code: "dataset_unreadable", param: "dataset");
                }
            }
            File.WriteAllText(Path.Combine(dir, AdapterRun.SpecFile), spec.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            try
            {
                if (hot)
                {
                    StartHot(runs, name, dir, (string)spec["over"]!, host, weights, settings);
                }
                else
                {
                    runs.Start(Key(name), dir, (string)spec["over"]!, ["--cpu", "adapter-run", dir], null, null);
                }
            }
            catch
            {
                File.Delete(Path.Combine(dir, AdapterRun.SpecFile));
                throw;
            }
            ServerApp.Log($"adapter-runs: '{name}' ({kind}{(hot ? ", on the served engine" : "")}) started over {spec["over"]} ({spec["over_fingerprint"]})");
            return Results.Json(Info(runs, name, dir), Json, statusCode: 201);
        });

        app.MapGet("/amql/adapter-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapGet("/amql/adapter-runs/{name}/log", async (HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            await TrainingRoutes.ServeLog(ctx, LogPath(dir));
        });

        app.MapGet("/amql/adapter-runs/{name}/output", (Delegate)((HttpContext ctx, string name) =>
        {
            RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(TrainingRoutes.OutputJson(runs, Key(name), TrainingRoutes.Offset(ctx, "from")), Json);
        }));

        app.MapPost("/amql/adapter-runs/{name}/stop", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            if (!runs.Stop(Key(name)))
            {
                throw new ApiException(409, $"run '{name}' is not going", code: "not_running");
            }
            return Results.Json(Info(runs, name, dir), Json);
        }));

        app.MapGet("/amql/adapter-runs/{name}/files", (Delegate)((HttpContext ctx, string name) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return Results.Json(TrainingRoutes.FilesJson(ResultFiles(dir)), Json);
        }));

        app.MapGet("/amql/adapter-runs/{name}/files/{**path}", (Delegate)((HttpContext ctx, string name, string path) =>
        {
            string dir = RunDir(Root(ctx), name, mustExist: true);
            return TrainingRoutes.ServeResult(dir, ResultFiles(dir), name, path);
        }));

        app.MapDelete("/amql/adapter-runs/{name}", (Delegate)((HttpContext ctx, string name) =>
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

    // A LoRA run in this process on the engine the model serves from. One bake or run trains on it at a time.
    private static void StartHot(TrainingRoutes.RunSupervisor runs, string name, string dir, string over, ModelHost host, int weights, ServerSettings settings)
    {
        var cancel = new CancellationTokenSource();
        runs.StartHere(Key(name), over, cancel, () =>
        {
            if (host.DynamicAdapters(settings)?.Bake is { Running: true } bake)
            {
                throw new ApiException(409, $"'{over}' is baking a dynamic adapter ({bake.Id}): one training at a time runs on the served engine", code: "training_busy");
            }
            var training = host.BeginHotTraining(Math.Clamp(settings.DynamicAdapters.BakeShare, 0.01, 1.0), weights, cancel);
            var generator = host.Generator!;
            return output =>
            {
                using (training)
                {
                    int code = AdapterRun.ExecuteHot(dir, new HotLoraHost(training.Lease, generator.Tokenizer, generator.StopTokenIds,
                        DynamicAdapterHost.LowerCacheBudget(), output, cancel.Token));
                    ServerApp.Log($"adapter-runs: '{name}' {(code == 0 ? "finished" : "failed")}");
                    return code;
                }
            };
        });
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
            throw new ApiException(404, $"there is no adapter run '{name}' (PUT its input files first)", code: "run_not_found", param: "name");
        }
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static string? Text(JsonElement o, string name) =>
        o.ValueKind == JsonValueKind.Object && o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static bool? Bool(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) ? v.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            JsonValueKind.Null => null,
            _ => throw new ApiException(400, $"'{name}' is true or false", code: "invalid_argument", param: name),
        } : null;

    /// <summary>An input file the client sent, by the name the body gives, or a Hugging Face dataset the body names
    /// (<c>hf://datasets/…</c>), read from the Hub as the run's inputs are rendered (null when the body names none).</summary>
    /// <summary>A list of the run's input files (plain names, PUT first).</summary>
    private static List<string> Inputs(string dir, JsonElement body, string field, bool required)
    {
        if (!body.TryGetProperty(field, out var list) || list.ValueKind == JsonValueKind.Null)
        {
            return required ? throw new ApiException(400, $"'{field}' lists input files of the run", code: "invalid_argument", param: field) : new List<string>();
        }
        if (list.ValueKind != JsonValueKind.Array || list.GetArrayLength() == 0 && required)
        {
            throw new ApiException(400, $"'{field}' lists input files of the run", code: "invalid_argument", param: field);
        }
        return list.EnumerateArray().Select(e =>
        {
            string file = e.ValueKind == JsonValueKind.String ? e.GetString()! : throw new ApiException(400, $"'{field}' lists file names", code: "invalid_argument", param: field);
            string path = Path.Combine(dir, InputFolder, file);
            return TrainingRoutes.ValidName(file) && File.Exists(path) ? path
                : throw new ApiException(400, $"the run has no input file '{file}' (PUT …/input/{file} first)", code: "invalid_argument", param: field);
        }).ToList();
    }

    private static string? Input(string dir, JsonElement body, string field, bool required)
    {
        if (Text(body, field) is not { } file)
        {
            return required ? throw new ApiException(400, $"'{field}' names an input file of the run or a Hugging Face dataset", code: "invalid_argument", param: field) : null;
        }
        if (Amql.Hf.Datasets.DataFiles.IsRemote(file))
        {
            return file;
        }
        string path = Path.Combine(dir, InputFolder, file);
        return TrainingRoutes.ValidName(file) && File.Exists(path) ? path
            : throw new ApiException(400, $"the run has no input file '{file}' (PUT …/input/{file} first)", code: "invalid_argument", param: field);
    }

    /// <summary>An input's lines: an uploaded file's, or a dataset's rows as JSON objects, streamed from the Hub file by
    /// file (JSONL lines, Parquet rows), nothing of it written but what is rendered from it.</summary>
    internal static IEnumerable<string> Lines(string input)
    {
        if (!Amql.Hf.Datasets.DataFiles.IsRemote(input))
        {
            return File.ReadLines(input);
        }
        var files = Amql.Hf.Datasets.DataFiles.Expand([input]);
        if (files.FirstOrDefault(f => !Amql.Hf.Datasets.DataFiles.IsRecords(f)) is { } other)
        {
            throw new ApiException(400, $"{Amql.Hf.Datasets.DataFiles.Display(other)} is not JSON lines or Parquet: an adapter run reads rows of objects",
                code: "invalid_argument", param: "dataset");
        }
        return files.SelectMany(Amql.Hf.Datasets.DataFiles.Records);
    }

    // ── the start: the served model's state, its template's rendering, the child's spec ──

    private static JsonObject StartSpec(ModelRegistry registry, JsonElement body, string kind, bool hot, string dir, out ModelHost trained, out int weights)
    {
        string over = Text(body, "over") ?? throw new ApiException(400, "'over' names the served model the adapter is built over", code: "invalid_argument", param: "over");
        var model = registry.Find(over) ?? throw ModelRegistry.NotFound(over);
        ModelHost? host;
        ConfiguredModel served;
        lock (model.Sync)
        {
            host = model.State == ModelState.Loaded ? model.Host : null;
            served = model.Spec;
        }
        if (host?.Generator is not { } generator)
        {
            throw new ApiException(409, $"'{over}' is not loaded (or does not generate text): a run is built over what it runs now", code: "model_not_loaded", param: "over");
        }
        trained = host;
        weights = host.WeightsVersion;   // read before the LoRAs: a change after it ends a hot run
        if (hot && host.HotTrainingRefusal is { } cold)
        {
            throw new ApiException(409, $"'{over}' cannot be trained while it serves: {cold}", code: "hot_training_refused", param: "hot");
        }
        string container = served.Path;
        bool chat = Bool(body, "chat") ?? true;
        bool think = Bool(body, "think") ?? host.Defaults.Think ?? false;
        var loras = host.Loras;
        if (kind != "entail" && loras.FirstOrDefault(l => l.Weight != 1.0) is { Name: not null } weighted)
        {
            throw new ApiException(409, $"'{over}' runs the LoRA '{weighted.Name}' at weight {weighted.Weight}: a LoRA is trained over others at weight 1 " +
                "only (lora-train --over), so this run would not train over what it serves", code: "over_unsupported", param: "over");
        }
        // An Entail run reads the model's weights only to run cases: compiling, and reading the silence texts, need its tokenizer alone.
        // On the served engine nothing is loaded.
        if (!hot && ReadsWeights(kind, Input(dir, body, "cases", required: false) is not null))
        {
            CheckMemory(container, kind, ComputeBudget.MemoryBudgetBytes);
        }

        string rendered = Path.Combine(dir, RenderedFolder);
        Directory.CreateDirectory(rendered);
        string Render(string? input, string to, Func<JsonObject, JsonObject> line)
        {
            string path = Path.Combine(rendered, to);
            File.WriteAllLines(path, Lines(input!).Where(l => l.Trim().Length > 0).Select((l, i) =>
            {
                JsonObject o;
                try
                {
                    o = JsonNode.Parse(l) as JsonObject ?? throw new JsonException("not an object");
                }
                catch (JsonException e)
                {
                    throw new ApiException(400, $"{Path.GetFileName(input)} line {i + 1}: {e.Message}", code: "invalid_argument");
                }
                return line(o).ToJsonString();
            }));
            return path;
        }
        // A line's prompt: its "messages" rendered with the model's own template, or its "prompt" (as a user turn when
        // the run is a chat), as a request to the server would render it.
        string Prompt(JsonObject o, bool asChat)
        {
            if (o["messages"] is JsonArray messages)
            {
                using var doc = JsonDocument.Parse(messages.ToJsonString());
                var list = doc.RootElement.EnumerateArray().Select((m, i) => ServerApp.ChatMessageFrom(m, $"messages[{i}]")).ToList();
                return generator.Template.Apply(list, think);
            }
            string prompt = (string?)o["prompt"] ?? throw new ApiException(400, "a line gives \"prompt\" or \"messages\"", code: "invalid_argument");
            return asChat ? generator.Template.Apply([new ChatMessage("user", prompt)], think) : prompt;
        }

        var spec = new JsonObject
        {
            ["kind"] = kind,
            ["hot"] = hot,
            ["over"] = over,
            ["over_fingerprint"] = host.Fingerprint,
            ["started"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["container"] = container,
            ["tokenizer"] = container,
            ["entail"] = new JsonArray(host.AdapterDirs.Select(d => (JsonNode?)d).ToArray()),
            ["loras"] = new JsonArray(loras.Select(l => (JsonNode?)new JsonObject { ["name"] = l.Name, ["path"] = l.Dir, ["weight"] = l.Weight }).ToArray()),
            ["chat"] = chat,
            ["think"] = think,
        };
        if (kind == "entail")
        {
            spec["program"] = Input(dir, body, "program", required: true);
            if (body.TryGetProperty("constants", out var constants) && constants.ValueKind != JsonValueKind.Null)
            {
                if (constants.ValueKind != JsonValueKind.Object)
                {
                    throw new ApiException(400, "'constants' is an object of NAME: value", code: "invalid_argument", param: "constants");
                }
                spec["constants"] = new JsonObject(constants.EnumerateObject().Select(p => KeyValuePair.Create(p.Name, (JsonNode?)(p.Value.ValueKind switch
                {
                    JsonValueKind.String => p.Value.GetString(),
                    JsonValueKind.Number => p.Value.GetRawText(),
                    _ => throw new ApiException(400, $"constant '{p.Name}' is a string or a number", code: "invalid_argument", param: "constants"),
                }))));
            }
            if (body.TryGetProperty("max_tokens", out var mt))
            {
                spec["max_tokens"] = mt.TryGetInt32(out int m) && m is > 0 and <= 4096 ? m
                    : throw new ApiException(400, "'max_tokens' is 1 to 4096", code: "invalid_argument", param: "max_tokens");
            }
            if (Input(dir, body, "cases", required: false) is { } cases)
            {
                spec["cases"] = Render(cases, "cases.jsonl", o =>
                {
                    var c = new JsonObject { ["id"] = o["id"]?.DeepClone(), ["prompt"] = Prompt(o, chat), ["expect"] = o["expect"]?.DeepClone(), ["must_fire"] = o["must_fire"]?.DeepClone() };
                    if (o["max_tokens"] is { } m)
                    {
                        c["max_tokens"] = m.DeepClone();
                    }
                    return c;
                });
            }
            if (Input(dir, body, "silence", required: false) is { } silence)
            {
                // Prose: the whole file, read as it is. A .jsonl file: one text a line, {"text"} as it is, or
                // {"prompt"|"messages"} a chat prompt rendered with the model's template.
                string path = Path.Combine(rendered, "silence.jsonl");
                if (silence.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase) || Amql.Hf.Datasets.DataFiles.IsRemote(silence))
                {
                    spec["silence"] = Render(silence, "silence.jsonl", o => new JsonObject { ["text"] = (string?)o["text"] ?? Prompt(o, true) });
                }
                else
                {
                    File.WriteAllText(path, new JsonObject { ["text"] = File.ReadAllText(silence) }.ToJsonString() + "\n");
                    spec["silence"] = path;
                }
            }
        }
        else if (kind == "self-train")
        {
            // The data come from the programs alone (functional, no model): generated, executed, checked and rendered with
            // this model's tokenizer and template; then the run is a LoRA run on train, scored on dev and test at the
            // first and last step only (docs/entail-self-train.md).
            var programs = Inputs(dir, body, "programs", required: true);
            var interfaces = Inputs(dir, body, "interfaces", required: false);
            int Count(string field, int fallback) => body.TryGetProperty(field, out var v) && v.TryGetInt32(out int n) && n is >= 0 and <= 100_000 ? n
                : body.TryGetProperty(field, out _) ? throw new ApiException(400, $"'{field}' is 0 to 100000", code: "invalid_argument", param: field) : fallback;
            var settings = new SelfTrainSettings
            {
                Seed = Count("seed", 1234), TrainCount = Count("train_count", 300), DevCount = Count("dev_count", 12), TestCount = Count("test_count", 36),
            };
            string selfTrain = Path.Combine(dir, SelfTrainRun.Folder);
            var output = new StringWriter();
            (string Train, string Eval) data;
            try
            {
                data = SelfTrainRun.Prepare(container, programs, interfaces, selfTrain, settings, output);
            }
            catch (Exception e) when (e is InvalidDataException or EntailException or IOException)
            {
                File.WriteAllText(Path.Combine(dir, "self-train.log"), output.ToString());
                throw new ApiException(400, $"self-train cannot start: {e.Message}\n{output}", code: "invalid_argument", param: "programs");
            }
            File.WriteAllText(Path.Combine(dir, "self-train.log"), output.ToString());
            spec["kind"] = "lora";
            spec["self_train"] = selfTrain;
            spec["data"] = data.Train;
            spec["eval"] = data.Eval;
            // The pilot's settings unless the client passes its own; the test is scored only at the first and last step.
            var given = LoraArguments(body);
            var arguments = new JsonArray();
            var named = given.Select(a => (string?)a).ToHashSet();
            string steps = "360";
            for (int i = 0; i < given.Count; i++)
                if ((string?)given[i] == "--steps" && i + 1 < given.Count)
                    steps = (string)given[i + 1]!;
            foreach (var (option, value) in new[] { ("--steps", "360"), ("--rank", "8"), ("--alpha", "16"), ("--lr", "0.001"), ("--batch", "4"),
                         ("--target-loss", "0"), ("--optimizer", "adam"), ("--seed", settings.Seed.ToString()) })
                if (!named.Contains(option))
                {
                    arguments.Add(option);
                    arguments.Add(value);
                }
            foreach (var a in given)
                if ((string?)a != "--eval-every")
                    arguments.Add(a!.DeepClone());
            for (int i = arguments.Count - 1; i >= 0; i--)
                if (i > 0 && (string?)arguments[i - 1] == "--eval-every")
                {
                    arguments.RemoveAt(i);
                    arguments.RemoveAt(i - 1);
                }
            arguments.Add("--eval-every");
            arguments.Add(steps);
            spec["arguments"] = arguments;
        }
        else
        {
            spec["arguments"] = LoraArguments(body);
            JsonObject Example(JsonObject o)
            {
                if (o["completion"] is null && o["messages"] is JsonArray { Count: > 1 } turns &&
                    (string?)turns[^1]?["role"] == "assistant")
                {
                    return Reply(o, turns);
                }
                var e = new JsonObject { ["id"] = o["id"]?.DeepClone(), ["prompt"] = Prompt(o, false) };
                if (o["completion"] is { } completion)
                {
                    e["completion"] = completion.DeepClone();
                }
                return e;
            }
            // A conversation that ends with the assistant's reply (its tool calls too), with the "tools" it was offered:
            // the prompt is everything before the reply, rendered as a request would be, and the completion is the
            // reply as the model's own template writes it, so a call is trained in the model's own call syntax.
            JsonObject Reply(JsonObject o, JsonArray turns)
            {
                using var doc = JsonDocument.Parse(turns.ToJsonString());
                var list = doc.RootElement.EnumerateArray().Select((m, i) => ServerApp.ChatMessageFrom(m, $"messages[{i}]")).ToList();
                List<JsonElement>? tools = null;
                JsonDocument? toolDoc = null;
                if (o["tools"] is JsonArray { Count: > 0 } offered)
                {
                    toolDoc = JsonDocument.Parse(offered.ToJsonString());
                    tools = toolDoc.RootElement.EnumerateArray().ToList();
                }
                try
                {
                    string prompt = generator.Template.Apply(list[..^1], think, tools);
                    string whole = generator.Template.Render(list, think, tools, generation: false);
                    if (!whole.StartsWith(prompt, StringComparison.Ordinal))
                    {
                        throw new ApiException(400, $"line {(string?)o["id"] ?? "?"}: the model's template does not write the conversation as its prompt " +
                            "followed by the reply, so the reply cannot be cut out as a completion; give \"completion\" instead",
                            code: "invalid_argument");
                    }
                    return new JsonObject { ["id"] = o["id"]?.DeepClone(), ["prompt"] = prompt, ["completion"] = whole[prompt.Length..] };
                }
                catch (ChatTemplateException e)
                {
                    throw new ApiException(400, $"line {(string?)o["id"] ?? "?"}: {e.Message}", code: "invalid_argument");
                }
                finally
                {
                    toolDoc?.Dispose();
                }
            }
            spec["data"] = Render(Input(dir, body, "data", required: true), "data.jsonl", Example);
            if (Input(dir, body, "eval", required: false) is { } eval)
            {
                spec["eval"] = Render(eval, "eval.jsonl", Example);
            }
            if (Input(dir, body, "anchors", required: false) is { } anchors)
            {
                spec["anchors"] = Render(anchors, "anchors.jsonl", Example);
            }
        }
        return spec;
    }

    /// <summary>What the run's child holds in host memory on the CPU (it runs with <c>--cpu</c>), refused up front when
    /// it would not fit <paramref name="budget"/>. An Entail run widens the model's weights to f32, whatever the
    /// container (even a quantised one, which <c>entail</c> reads "as stored" only through the device engine). A LoRA
    /// run holds them in f32 when that fits and otherwise as stored (lora-train's lean working set,
    /// <see cref="Amql.Merge.LoraTrainer.ChooseWorkingSet"/>); the child itself refuses, before reading a weight, when
    /// its examples' cached prefixes would not fit beside them.</summary>
    /// <summary>Whether a run's child reads the model's weights: a LoRA run always, an Entail run only to run cases.</summary>
    internal static bool ReadsWeights(string kind, bool cases) => kind == "lora" || cases;

    internal static void CheckMemory(string container, string kind, long budget)
    {
        try
        {
            using var c = Amql.Vindex3.Vindex3Container.Open(container);
            if (kind == "lora")
            {
                if (Amql.Merge.LoraTrainer.WeightsRefusal(c, budget) is { } refusal)
                {
                    throw new ApiException(507, refusal, "insufficient_storage", "insufficient_memory");
                }
                return;
            }
            long need = c.WidenedF32Bytes();
            if (need > budget)
            {
                throw new ApiException(507, $"the run would hold the model's weights in f32 on the CPU: {need / (double)(1L << 30):0.0} GiB, over this " +
                    $"host's {budget / (double)(1L << 30):0.0} GiB budget", "insufficient_storage", "insufficient_memory");
            }
        }
        catch (Exception e) when (e is IOException or Amql.Vindex3.ContainerException or JsonException)
        {
            throw new ApiException(409, $"the model's container cannot be read: {e.Message}", code: "container_unreadable", param: "over");
        }
    }

    /// <summary>The client's <c>arguments</c>: only <see cref="LoraOptions"/>, each value after its option.</summary>
    internal static JsonArray LoraArguments(JsonElement body)
    {
        var list = new JsonArray();
        if (!body.TryGetProperty("arguments", out var args) || args.ValueKind == JsonValueKind.Null)
        {
            return list;
        }
        if (args.ValueKind != JsonValueKind.Array)
        {
            throw new ApiException(400, "'arguments' is a list of strings", code: "invalid_argument", param: "arguments");
        }
        bool needValue = false;
        foreach (var a in args.EnumerateArray())
        {
            string token = a.ValueKind == JsonValueKind.String ? a.GetString()! : a.ValueKind == JsonValueKind.Number ? a.GetRawText()
                : throw new ApiException(400, "'arguments' is a list of strings", code: "invalid_argument", param: "arguments");
            if (token.IndexOfAny(['\0', '\r', '\n']) >= 0)
            {
                throw new ApiException(400, "an argument holds a control character", code: "invalid_argument", param: "arguments");
            }
            if (!needValue)
            {
                if (!LoraOptions.Contains(token))
                {
                    throw new ApiException(400, $"'{token}' is not an option a client may pass to lora-train", code: "invalid_argument", param: token);
                }
                needValue = !Flags.Contains(token);
            }
            else
            {
                needValue = false;
                if ((string?)list[^1] == "--optimizer")
                {
                    try
                    {
                        TrainedLora.OptimizerOf(token);
                    }
                    catch (Exception e)
                    {
                        throw new ApiException(400, e.Message, code: "invalid_argument", param: "--optimizer");
                    }
                }
            }
            list.Add(token);
        }
        if (needValue)
        {
            throw new ApiException(400, "the last option has no value", code: "invalid_argument", param: "arguments");
        }
        return list;
    }

    // ── what a run folder says ──

    private static string LogPath(string dir) =>
        Kind(dir) == "lora" ? Path.Combine(dir, LoraLog.Replace('/', Path.DirectorySeparatorChar)) : Path.Combine(dir, AdapterRun.LogFile);

    private static JsonObject? ReadObject(string path)
    {
        try
        {
            return File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) as JsonObject : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    private static string? Kind(string dir) => (string?)ReadObject(Path.Combine(dir, AdapterRun.SpecFile))?["kind"];

    private static List<TrainingRoutes.ResultFile> ResultFiles(string dir)
    {
        var list = new List<TrainingRoutes.ResultFile>();
        foreach (var relative in new[] { AdapterRun.ZipFile, AdapterRun.ReportFile, AdapterRun.LogFile, LoraLog,
                     // A self-train run's report and the data it generated (no source or interface: those are the client's own inputs).
                     "report.md", "self-train.log", "self-train/records.jsonl", "self-train/rejected.jsonl", "self-train/contracts.json",
                     "self-train/labels.json", "self-train/manifest.json", "self-train/train.jsonl", "self-train/dev.jsonl", "self-train/test.jsonl" })
        {
            var info = new FileInfo(Path.Combine(dir, relative.Replace('/', Path.DirectorySeparatorChar)));
            if (info.Exists)
            {
                list.Add(new TrainingRoutes.ResultFile(relative, info.Length));
            }
        }
        return list;
    }

    /// <summary>The run's progress from its log: cases done of all (Entail), or the training step (LoRA).</summary>
    private static (int? Step, int? Total) Progress(string dir, JsonObject? spec)
    {
        int? step = null, total = null;
        if ((string?)spec?["kind"] == "lora")
        {
            var args = (spec!["arguments"] as JsonArray)?.Select(a => (string?)a).ToList() ?? [];
            int at = args.IndexOf("--steps");
            total = at >= 0 && at + 1 < args.Count && int.TryParse(args[at + 1], out int t) ? t : 60;
        }
        string log = LogPath(dir);
        if (!File.Exists(log))
        {
            return (step, total);
        }
        try
        {
            using var stream = new FileStream(log, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(stream);
            while (reader.ReadLine() is { } line)
            {
                try
                {
                    if (JsonNode.Parse(line) is not JsonObject o)
                    {
                        continue;
                    }
                    if ((string?)o["kind"] is "case" or "step" && o["step"] is { } s)
                    {
                        step = (int)s;
                        total = (int?)o["of"] ?? total;
                    }
                }
                catch (JsonException)
                {
                    // a line being written
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        return (step, total);
    }

    private static JsonObject Info(TrainingRoutes.RunSupervisor runs, string name, string dir)
    {
        var spec = ReadObject(Path.Combine(dir, AdapterRun.SpecFile));
        var result = ReadObject(Path.Combine(dir, AdapterRun.ResultFile));
        var launched = runs.Find(Key(name));
        string state;
        string? message = (string?)result?["message"];
        if (launched is { Exited: false })
        {
            state = "running";
        }
        else if (launched is { StopRequested: true })
        {
            state = "stopped";
        }
        else if (result is not null)
        {
            state = (string?)result["state"] ?? "failed";
        }
        else if (launched is not null)
        {
            state = "failed";
            message ??= launched.LastLine ?? $"amql-cli exited with code {launched.ExitCode}";
        }
        else
        {
            state = spec is null ? "new" : "interrupted";
        }
        var (step, total) = Progress(dir, spec);
        var o = new JsonObject
        {
            ["name"] = name,
            ["kind"] = (string?)spec?["kind"],
            ["hot"] = (bool?)spec?["hot"] ?? false,
            ["state"] = state,
            ["step"] = step,
            ["total_steps"] = total,
            ["message"] = message,
            ["started"] = (string?)spec?["started"],
            ["finished"] = (string?)result?["finished"],
            ["over"] = (string?)spec?["over"],
            ["over_fingerprint"] = (string?)spec?["over_fingerprint"],
        };
        return o;
    }
}
