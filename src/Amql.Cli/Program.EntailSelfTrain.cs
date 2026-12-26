using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;

namespace Amql.Cli;

// ── entail self-train: teach a model which of its Entail programs a request needs ──
//
// Stages, each resumable from its files in --out:
//   1. inspect   compile each program with the target's tokenizer, classify it, explore it with the
//                interpreter, and check its interface file against it (contracts.json)
//   2. generate  executed, verified examples from the interfaces; labels and prompts in the target's
//                own chat template; train/dev/test split by held-out family (records, *.jsonl)
//   3. train     lora-train on train.jsonl, monitored on dev.jsonl (candidate/)
//   4. test      the sealed test set, scored once on the unchanged model and once with the candidate
//                (test-base/, test-candidate/, report.md)
// No model writes or judges data: everything before training is functional.

internal static partial class Program
{
    private static readonly JsonSerializerOptions SelfTrainJson = new() { WriteIndented = true };

    private static int EntailSelfTrainCommand(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException(
            "entail self-train requires a container directory: entail self-train <container> --program <a.entail.txt> [--program …] --out <dir>");
        var programPaths = OptionValues(args, "--program");
        var problems = new List<string>();
        if (programPaths.Count == 0)
            problems.Add("missing '--program <file.entail.txt>' (repeat or comma-separate for several)");
        string? outDir = OptionValue(args, "--out");
        if (outDir is null)
            problems.Add("missing '--out <run-dir>'");
        string profile = OptionValue(args, "--profile") ?? "association";
        if (profile != "association")
            problems.Add($"--profile '{profile}' is not available yet: only 'association' (which program, clarify, or normal handling) is built");
        foreach (var path in programPaths.Where(p => !File.Exists(p)))
            problems.Add($"no program file at {path}");
        if (problems.Count > 0)
            throw new CliException("entail self-train:\n" + string.Join("\n", problems.Select(p => "  - " + p)));

        var settings = new SelfTrainSettings
        {
            Seed = IntOption(args, "--seed", 1234),
            TrainCount = IntOption(args, "--train-count", 300),
            DevCount = IntOption(args, "--dev-count", 12),
            TestCount = IntOption(args, "--test-count", 36),
            AttemptsPerRecord = IntOption(args, "--max-attempts", 200),
            ClassWeightClarify = DoubleOption(args, "--clarify-weight", 1.5),
            ClassWeightNormal = DoubleOption(args, "--normal-weight", 2.5),
            Twins = !HasOption(args, "--no-twins"),
            Needs = !HasOption(args, "--no-needs"),
            NoiseRate = DoubleOption(args, "--noise", 0.2),
            FixedOrder = !HasOption(args, "--shuffle-order"),
            QuotedShare = DoubleOption(args, "--quoted-share", 0.65),
            EvalRecords = OptionValue(args, "--eval-records") is { } evalRecords ? Path.GetFullPath(evalRecords) : null,
            ExploreDepth = IntOption(args, "--explore-depth", 14),
            ExploreStates = IntOption(args, "--explore-states", 4000),
        };
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        bool charSplit = OptionValue(args, "--split") switch
        {
            null or "tokenizer" => false,
            "chars" => true,
            var other => throw new CliException($"unknown --split '{other}': tokenizer (as the adapter reads, default) or chars"),
        };

        Directory.CreateDirectory(outDir!);
        var watch = Stopwatch.StartNew();
        using var cancel = new CancellationTokenSource();
        ConsoleCancelEventHandler onCancel = (_, e) => { e.Cancel = true; cancel.Cancel(); };
        Console.CancelKeyPress += onCancel;
        try
        {
            var labels = SelfTrainPrepare(containerDir, tokenizerDir, programPaths, OptionValues(args, "--interface"), outDir!, settings, charSplit, profile,
                Console.Out, cancel.Token);
            string trainPath = Path.Combine(outDir!, "train.jsonl"), devPath = Path.Combine(outDir!, "dev.jsonl"), testPath = Path.Combine(outDir!, "test.jsonl");
            if (HasOption(args, "--data-only"))
            {
                Console.WriteLine($"data only: stopped after generation ({watch.Elapsed.TotalSeconds:F1}s). Run again without --data-only to train.");
                return 0;
            }

            // ── 3. train, and 4. the sealed test ──
            string candidate = Path.Combine(outDir!, "candidate");
            List<(string Id, string Expected, string Predicted)> baseCases, trainedCases;
            if (FindServingCopy(containerDir, args) is { } served)
            {
                var (server, model) = served;
                // On the served engine: one hot adapter run trains on train.jsonl and scores dev and test at step 0
                // (the unchanged model) and at the last step (the candidate), never between, so the test chooses nothing.
                if (!File.Exists(Path.Combine(candidate, "report.json")))
                    SelfTrainOnServer(server, model, args, outDir!, trainPath, devPath, testPath, candidate, cancel.Token);
                else
                    Console.WriteLine("candidate: kept from the earlier run");
                (baseCases, trainedCases) = HotTestCases(Path.Combine(candidate, "report.json"));
            }
            else
            {
                if (!File.Exists(Path.Combine(candidate, "report.json")))
                {
                    var train = TrainArgs(containerDir, args, trainPath, devPath, candidate, steps: IntOption(args, "--steps", 360), extra: null);
                    Console.WriteLine($"train:     lora-train {string.Join(' ', train.Skip(1))}");
                    File.WriteAllText(Path.Combine(outDir!, "train-command.txt"), "amql-cli lora-train " + string.Join(' ', train));
                    LoraTrain(train.ToArray());
                }
                else
                {
                    Console.WriteLine("candidate: kept from the earlier run");
                }
                if (HasOption(args, "--no-test"))
                    return 0;

                // Zero steps, so each run only scores.
                string testBase = Path.Combine(outDir!, "test-base"), testCandidate = Path.Combine(outDir!, "test-candidate");
                if (!File.Exists(Path.Combine(testBase, "report.json")))
                    LoraTrain(TrainArgs(containerDir, args, testPath, testPath, testBase, steps: 0, extra: null).ToArray());
                if (!File.Exists(Path.Combine(testCandidate, "report.json")))
                    LoraTrain(TrainArgs(containerDir, args, testPath, testPath, testCandidate, steps: 0, extra: new[] { "--over", candidate }).ToArray());
                baseCases = ReportCases(testBase);
                trainedCases = ReportCases(testCandidate);
            }

            string report = SelfTrainReportText(outDir!, labels, baseCases, trainedCases, watch.Elapsed);
            File.WriteAllText(Path.Combine(outDir!, "report.md"), report);
            Console.WriteLine();
            Console.WriteLine(report);
            Console.WriteLine($"run:       {outDir} (experimental candidate in candidate/: not installed, baked or registered anywhere)");
            return 0;
        }
        catch (OperationCanceledException)
        {
            Console.WriteLine($"cancelled: finished stages are kept in {outDir}; run the same command to resume");
            return 130;
        }
        finally
        {
            Console.CancelKeyPress -= onCancel;
        }
    }


    /// <summary>
    /// Stages 1 and 2 of self-train: inspect the programs, then generate, check, render and split the data into
    /// <paramref name="outDir"/> (train/dev/test.jsonl, labels.json, records, contracts, manifest). Functional, no model;
    /// kept files of a compatible earlier run are reused. The server calls this too (a "self-train" adapter run).
    /// </summary>
    internal static SelfTrainLabels SelfTrainPrepare(string containerDir, string tokenizerDir, IReadOnlyList<string> programPaths,
        IReadOnlyList<string> interfaces, string outDir, SelfTrainSettings settings, bool charSplit, string profile, TextWriter o, CancellationToken cancel)
    {
        var tokenizer = Tokenizer(tokenizerDir);
        var template = ChatTemplate.Load(containerDir) ?? (tokenizerDir != containerDir ? ChatTemplate.Load(tokenizerDir) : null)
            ?? throw new CliException($"{containerDir} has no chat template: self-train renders the student's prompts as the model is served");
        Func<string, IReadOnlyList<string>> split = charSplit
            ? text => text.Select(c => c.ToString()).ToList()
            : text => tokenizer.EncodeToIds(text).Select(id => tokenizer.DecodeText(new List<int> { id }, skipSpecialTokens: false)).ToList();
        Directory.CreateDirectory(outDir);
        // ── 1. inspect ──
        var compiled = new List<(string Path, string Source, EntailProgram Program, SelfTrainInterface? Face, SelfTrainContract Contract)>();
        var vocabulary = EntailVocabulary.FromTokenizer(tokenizerDir);
        foreach (var path in programPaths)
        {
            string source = File.ReadAllText(path);
            EntailProgram program;
            try
            {
                program = EntailCompiler.Compile(EntailMarks.Fill(source, tokenizerDir), 3584, EntailProgram.HeadsPerLayer, vocabulary);
            }
            catch (EntailException e)
            {
                throw new CliException($"{path}: {e.Message}");
            }
            var face = FindInterface(path, program.Name, interfaces);
            var contract = EntailSelfTrain.Contract(program, face, settings, split);
            compiled.Add((path, source, program, face, contract));
            o.WriteLine($"{program.Name,-16} {contract.Kind.ToString().ToLowerInvariant(),-10} " +
                              $"{(face is null ? "no interface" : "interface " + face.SourcePath)}; explored {contract.StatesSeen} states, {contract.Probes.Count} answering probes");
            if (contract.Unsupported is not null)
                o.WriteLine($"  unsupported: {contract.Unsupported}");
            foreach (var p in contract.Problems)
                o.WriteLine($"  problem: {p}");
            if (face is null && contract.Kind == EntailCallKind.Callable)
            {
                string skeleton = Path.Combine(outDir, "interfaces", program.Name + ".interface.json");
                Directory.CreateDirectory(Path.GetDirectoryName(skeleton)!);
                File.WriteAllText(skeleton, EntailSelfTrain.Skeleton(program, contract).ToJsonString(SelfTrainJson));
                o.WriteLine($"  skeleton:    {skeleton}");
            }
        }
        File.WriteAllText(Path.Combine(outDir, "contracts.json"),
            new JsonArray(compiled.Select(c => (JsonNode)c.Contract.ToJson()).ToArray()).ToJsonString(SelfTrainJson));
        var usable = compiled.Where(c => c.Contract.Kind == EntailCallKind.Callable && c.Face is not null && c.Contract.Problems.Count == 0).ToList();
        if (usable.Count != compiled.Count)
            throw new CliException($"{compiled.Count - usable.Count} of {compiled.Count} program(s) cannot be taught as they stand (see above; contracts.json has the details). " +
                                   "Nothing was generated or trained.");
        if (usable.Select(u => u.Face!.Label).Distinct().Count() != usable.Count)
            throw new CliException("two interfaces have the same label: each program needs its own");

        // ── the run's identity: same programs, interfaces, tokenizer, template and settings, or a fresh --out ──
        var faces = usable.Select(u => u.Face!).ToList();
        var manifest = new JsonObject
        {
            ["feature"] = "entail self-train",
            ["profile"] = profile,
            ["container"] = Path.GetFullPath(containerDir),
            ["tokenizer"] = Path.GetFullPath(tokenizerDir),
            ["tokenizerHash"] = EntailSelfTrain.Hash(File.ReadAllText(Path.Combine(tokenizerDir, "tokenizer.json"))),
            ["templateHash"] = EntailSelfTrain.Hash(template.Apply("x")),
            ["split"] = charSplit ? "chars" : "tokenizer",
            ["settings"] = JsonSerializer.SerializeToNode(settings),
            ["programs"] = new JsonArray(usable.Select(u => (JsonNode)new JsonObject
            {
                ["name"] = u.Program.Name,
                ["path"] = Path.GetFullPath(u.Path),
                ["sourceHash"] = EntailSelfTrain.Hash(u.Source),
                ["interface"] = Path.GetFullPath(u.Face!.SourcePath),
                ["interfaceHash"] = EntailSelfTrain.Hash(File.ReadAllText(u.Face.SourcePath)),
            }).ToArray()),
        };
        string identity = EntailSelfTrain.Hash(manifest.ToJsonString());
        manifest["identity"] = identity;
        string manifestPath = Path.Combine(outDir, "manifest.json");
        if (File.Exists(manifestPath))
        {
            var old = JsonNode.Parse(File.ReadAllText(manifestPath))!;
            if ((string?)old["identity"] != identity)
                throw new CliException($"{outDir} holds a different run (programs, interfaces, tokenizer, template or settings changed): " +
                                       "use a fresh --out, or the same inputs to resume");
            o.WriteLine($"resuming {outDir} (identity {identity})");
        }
        else
        {
            File.WriteAllText(manifestPath, manifest.ToJsonString(SelfTrainJson));
        }

        // ── 2. generate ──
        string trainPath = Path.Combine(outDir, "train.jsonl"), devPath = Path.Combine(outDir, "dev.jsonl"), testPath = Path.Combine(outDir, "test.jsonl");
        string labelsPath = Path.Combine(outDir, "labels.json");
        SelfTrainLabels labels;
        if (File.Exists(trainPath) && File.Exists(devPath) && File.Exists(testPath) && File.Exists(labelsPath))
        {
            labels = new SelfTrainLabels(JsonSerializer.Deserialize<Dictionary<string, string>>(
                JsonNode.Parse(File.ReadAllText(labelsPath))!["labels"]!.ToJsonString())!);
            o.WriteLine("data:      kept from the earlier run");
        }
        else
        {
            // Labels are checked in a real rendered prompt, before any data depends on them.
            var probeLabels = new SelfTrainLabels(faces.Select(f => f.Label).Append(SelfTrainLabels.Clarify).Append(SelfTrainLabels.Normal)
                .ToDictionary(n => n, _ => "?", StringComparer.Ordinal));
            string sample = template.Apply(EntailSelfTrain.StudentPrompt(faces, probeLabels, "How many are left?"));
            try
            {
                labels = EntailSelfTrain.ChooseLabels(faces.Select(f => f.Label).ToList(), t => tokenizer.EncodeToIds(t).ToArray(), sample);
            }
            catch (InvalidOperationException e)
            {
                throw new CliException(e.Message);
            }

            var (accepted, rejected, shortages) = EntailSelfTrain.Generate(usable.Select(u => (u.Program, u.Face!)).ToList(), settings, split, cancel);
            if (settings.EvalRecords is { } reference)
            {
                // A fixed yardstick: another run's dev and test requests, rendered in this run's prompt, in place of this run's own
                // (their families are held out of training by the same interfaces, so none of them can be trained on).
                var fixedEval = File.ReadAllLines(reference).Where(l => l.Trim().Length > 0).Select(l => JsonNode.Parse(l)!)
                    .Where(r => (string?)r["split"] is "dev" or "test")
                    .Select(r => new SelfTrainRecord((string)r["id"]!, (string)r["split"]!, (string)r["group"]!, (string)r["family"]!, (string)r["class"]!,
                        (string?)r["candidate"], (string)r["request"]!, Array.Empty<SelfTrainFact>(), (string?)r["encoded"], (string?)r["observed"],
                        r["missing"]!.AsArray().Select(m => (string)m!).ToList(), (string)r["kind"]!)).ToList();
                var known = faces.Select(f => f.Label).Append(SelfTrainLabels.Clarify).Append(SelfTrainLabels.Normal).ToHashSet();
                if (fixedEval.Any(r => !known.Contains(r.Class)))
                    throw new CliException($"{reference} has classes this run does not: it must come from a run over the same programs");
                var trainTexts = accepted.Where(r => r.Split == "train").Select(r => EntailSelfTrain.Normalize(r.Request)).ToHashSet();
                accepted = accepted.Where(r => r.Split == "train").Concat(fixedEval.Where(r => !trainTexts.Contains(EntailSelfTrain.Normalize(r.Request)))).ToList();
                o.WriteLine($"eval:      fixed, {fixedEval.Count(r => r.Split == "dev")} dev and {fixedEval.Count(r => r.Split == "test")} test requests from {reference}");
            }
            var order = settings.FixedOrder ? null : new Random(settings.Seed ^ 0x5eed);
            var rendered = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var r in accepted)
                rendered[r.Id] = template.Apply(EntailSelfTrain.StudentPrompt(faces, labels, r.Request, order, settings.Needs));
            int widest = rendered.Values.Max(p => tokenizer.EncodeToIds(p).Count);

            File.WriteAllLines(Path.Combine(outDir, "records.jsonl"), accepted.Select(r => r.ToJson().ToJsonString()));
            File.WriteAllLines(Path.Combine(outDir, "rejected.jsonl"), rejected.Select(r =>
                new JsonObject { ["program"] = r.Program, ["reason"] = r.Reason, ["detail"] = r.Detail }.ToJsonString()));
            foreach (var (name, path) in new[] { ("train", trainPath), ("dev", devPath), ("test", testPath) })
                File.WriteAllLines(path, accepted.Where(r => r.Split == name)
                    .Select(r => EntailSelfTrain.TrainingLine(r, rendered[r.Id], labels).ToJsonString()));
            File.WriteAllText(labelsPath, new JsonObject
            {
                ["labels"] = JsonSerializer.SerializeToNode(labels.ByClass),
                ["descriptions"] = new JsonObject(faces.Select(f => KeyValuePair.Create(f.Label, (JsonNode?)f.Description))),
                ["instruction"] = EntailSelfTrain.StudentPrompt(faces, labels, "{request}", null, settings.Needs),
                ["maxTokens"] = 1,
                ["widestPromptTokens"] = widest,
            }.ToJsonString(SelfTrainJson));

            o.WriteLine($"labels:    {string.Join(", ", labels.ByClass.Select(kv => $"{kv.Value}={kv.Key}"))}");
            o.WriteLine($"accepted:  {accepted.Count} unique requests ({string.Join(", ", accepted.GroupBy(r => r.Split).Select(g => $"{g.Key} {g.Count()}"))}); widest prompt {widest} tokens");
            o.WriteLine($"rejected:  {rejected.Count} ({string.Join(", ", rejected.GroupBy(r => r.Reason).Select(g => $"{g.Key} {g.Count()}"))})");
            foreach (var s in shortages)
                o.WriteLine($"shortage:  {s}");
            if (shortages.Count > 0)
                File.WriteAllLines(Path.Combine(outDir, "shortages.txt"), shortages);
            if (accepted.All(r => r.Split != "train") || accepted.All(r => r.Split != "test"))
                throw new CliException("the train or test split came out empty (see shortages): add domain families to the interfaces or raise --max-attempts");
        }
        return labels;
    }

    /// <summary>
    /// A running amql-server already serving this container, so training reuses its engine instead of loading the
    /// model again: --server (or AMQL_SERVER, else the local default) is asked for its models, and the one whose
    /// container identity is this container's is used (--model picks among several). --local always loads here.
    /// </summary>
    private static (string Server, string Model)? FindServingCopy(string containerDir, string[] args)
    {
        if (HasOption(args, "--local"))
            return null;
        string? named = OptionValue(args, "--server");
        string server = (named ?? Environment.GetEnvironmentVariable("AMQL_SERVER") ?? "http://127.0.0.1:8000").TrimEnd('/');
        if (server.EndsWith("/v1", StringComparison.Ordinal))
            server = server[..^3];
        string identity = Amql.Inference.Distributed.TpIdentity.Of(containerDir);
        JsonArray models;
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            if ((OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY")) is { Length: > 0 } key)
                http.DefaultRequestHeaders.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", key);
            using var response = http.GetAsync(server + "/v1/models").GetAwaiter().GetResult();
            if (!response.IsSuccessStatusCode)
            {
                if (named is not null)
                    throw new CliException($"{server}/v1/models answered HTTP {(int)response.StatusCode} (pass --api-key, or AMQL_API_KEY)");
                Console.WriteLine($"server:    {server} answered HTTP {(int)response.StatusCode}; loading the model here (--api-key to use it)");
                return null;
            }
            models = JsonNode.Parse(response.Content.ReadAsStringAsync().GetAwaiter().GetResult())!["data"]!.AsArray();
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException && named is null)
        {
            return null;   // no server running here: load the model
        }
        var matches = models.Where(m => (string?)m!["container"] == identity && (string?)m["state"] == "loaded")
            .Select(m => (string)m!["id"]!).ToList();
        if (OptionValue(args, "--model") is { } wanted)
            matches = matches.Where(m => m == wanted).ToList();
        if (matches.Count == 0)
        {
            if (named is not null)
                throw new CliException($"{server} serves no loaded model from {containerDir} (identity {identity}): load it there, or drop --server to load it here");
            Console.WriteLine($"server:    {server} serves {string.Join(", ", models.Select(m => (string?)m!["id"]))}, not {containerDir}: loading the model here");
            return null;
        }
        if (matches.Count > 1)
            throw new CliException($"{server} serves {containerDir} as {string.Join(", ", matches)}: pick one with --model");
        return (server, matches[0]);
    }

    /// <summary>
    /// Trains the candidate on a running amql-server, on the engine it serves the model from (a hot adapter run,
    /// docs/server.md "Adapter build runs"): nothing is loaded a second time. The prompts were rendered here with the
    /// local container's tokenizer and template, which must be the served model's.
    /// </summary>
    private static void SelfTrainOnServer(string server, string model, string[] args, string outDir, string trainPath, string devPath, string testPath,
        string candidate, CancellationToken cancel)
    {
        string root = server.TrimEnd('/');
        if (root.EndsWith("/v1", StringComparison.Ordinal))
            root = root[..^3];
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
        if ((OptionValue(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY")) is { Length: > 0 } key)
            http.DefaultRequestHeaders.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", key);
        string Send(HttpMethod method, string path, HttpContent? content)
        {
            using var request = new HttpRequestMessage(method, root + path) { Content = content };
            using var response = http.Send(request, cancel);
            string text = response.Content.ReadAsStringAsync(cancel).GetAwaiter().GetResult();
            if (!response.IsSuccessStatusCode)
            {
                string message = text;
                try { message = (string?)JsonNode.Parse(text)?["error"]?["message"] ?? text; } catch (JsonException) { }
                throw new CliException($"{method} {path}: HTTP {(int)response.StatusCode}: {message}");
            }
            return text;
        }

        // Dev and test both go in as eval: ids keep them apart, and they are scored only at the first and last step.
        int steps = IntOption(args, "--steps", 360);
        string name = $"self-train-{DateTime.UtcNow:yyyyMMdd-HHmmss}";
        string run = "/amql/adapter-runs/" + name;
        Send(HttpMethod.Put, run + "/input/train.jsonl", new StringContent(File.ReadAllText(trainPath)));
        Send(HttpMethod.Put, run + "/input/eval.jsonl", new StringContent(File.ReadAllText(devPath) + File.ReadAllText(testPath)));
        var arguments = new List<string>
        {
            "--steps", steps.ToString(), "--eval-every", Math.Max(steps, 1).ToString(),
            "--rank", OptionValue(args, "--rank") ?? "8", "--alpha", OptionValue(args, "--alpha") ?? "16",
            "--lr", OptionValue(args, "--lr") ?? "0.001", "--batch", OptionValue(args, "--batch") ?? "4",
            "--target-loss", "0", "--seed", OptionValue(args, "--seed") ?? "1234",
            "--optimizer", OptionValue(args, "--optimizer") ?? "adam",
        };
        if (OptionValue(args, "--layers") is { } layers)
            arguments.AddRange(new[] { "--layers", layers });
        var body = new JsonObject
        {
            ["kind"] = "lora", ["over"] = model, ["hot"] = true, ["data"] = "train.jsonl", ["eval"] = "eval.jsonl",
            ["arguments"] = new JsonArray(arguments.Select(a => (JsonNode?)a).ToArray()),
        };
        Console.WriteLine($"server:    {root} training over '{model}' on its own engine (run {name}): {string.Join(' ', arguments)}");
        Send(HttpMethod.Post, run, new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"));
        File.WriteAllText(Path.Combine(outDir, "train-command.txt"), $"POST {root}{run} {body.ToJsonString()}");

        JsonNode? state = null;
        long logFrom = 0;
        try
        {
            while (true)
            {
                cancel.WaitHandle.WaitOne(TimeSpan.FromSeconds(3));
                cancel.ThrowIfCancellationRequested();
                state = JsonNode.Parse(Send(HttpMethod.Get, run, null));
                var output = JsonNode.Parse(Send(HttpMethod.Get, $"{run}/output?from={logFrom}", null))!;
                foreach (var line in output["lines"]!.AsArray())
                    Console.WriteLine("  " + (string?)line);
                logFrom = (long)output["next"]!;
                if ((string?)state?["state"] is not ("running" or "new"))
                    break;
            }
        }
        catch (OperationCanceledException)
        {
            try { Send(HttpMethod.Post, run + "/stop", null); } catch (CliException) { }
            throw;
        }
        if ((string?)state?["state"] != "finished")
            throw new CliException($"the server's run {name} ended {(string?)state?["state"]}: {(string?)state?["message"]}");

        Directory.CreateDirectory(candidate);
        File.WriteAllText(Path.Combine(candidate, "report.json"), Send(HttpMethod.Get, run + "/files/report.json", null));
        using (var zip = http.GetAsync(root + run + "/files/adapter.zip", cancel).GetAwaiter().GetResult())
        {
            zip.EnsureSuccessStatusCode();
            using var stream = zip.Content.ReadAsStream(cancel);
            System.IO.Compression.ZipFile.ExtractToDirectory(stream, candidate, overwriteFiles: true);
        }
        File.WriteAllText(Path.Combine(candidate, "server.json"), new JsonObject
        {
            ["server"] = root, ["model"] = model, ["run"] = name, ["overFingerprint"] = state?["over_fingerprint"]?.DeepClone(),
        }.ToJsonString(SelfTrainJson));
        Console.WriteLine($"candidate: {candidate} (from the server's run {name}; not loaded on the server)");
    }

    /// <summary>The interface named with --interface for this program, else <c>name.interface.json</c> beside its file.</summary>
    private static SelfTrainInterface? FindInterface(string programPath, string programName, IReadOnlyList<string> interfaces)
    {
        var candidates = interfaces.ToList();
        string beside = programPath.EndsWith(".entail.txt", StringComparison.OrdinalIgnoreCase)
            ? programPath[..^".entail.txt".Length] + ".interface.json" : Path.ChangeExtension(programPath, ".interface.json");
        candidates.Add(beside);
        foreach (var path in candidates.Where(File.Exists))
        {
            SelfTrainInterface face;
            try
            {
                face = SelfTrainInterface.Parse(File.ReadAllText(path), path);
            }
            catch (InvalidDataException e)
            {
                throw new CliException(e.Message);
            }
            if (face.Program == programName)
                return face;
        }
        return null;
    }

    private static List<string> TrainArgs(string containerDir, string[] args, string data, string eval, string outDir, int steps, string[]? extra)
    {
        var list = new List<string>
        {
            containerDir, "--data", data, "--eval", eval, "--out", outDir,
            "--steps", steps.ToString(),
            "--rank", OptionValue(args, "--rank") ?? "8",
            "--alpha", OptionValue(args, "--alpha") ?? "16",
            "--lr", OptionValue(args, "--lr") ?? "0.001",
            "--batch", OptionValue(args, "--batch") ?? "4",
            "--eval-every", OptionValue(args, "--eval-every") ?? "40",
            "--grad-checks", "0",
            "--target-loss", "0",
            "--seed", OptionValue(args, "--seed") ?? "1234",
        };
        foreach (var name in new[] { "--layers", "--weights", "--optimizer", "--component", "--tokenizer" })
            if (OptionValue(args, name) is { } value)
                list.AddRange(new[] { name, value });
        if (HasOption(args, "--device"))
            list.Add("--device");
        if (extra is not null)
            list.AddRange(extra);
        return list;
    }

    private static string FirstWord(string reply)
    {
        var text = reply.Trim();
        int end = 0;
        while (end < text.Length && !char.IsWhiteSpace(text[end]))
            end++;
        return text[..end].Replace("|", "\\|");
    }

    /// <summary>The sealed test's cases from one run that scored dev and test as eval: "before" is the unchanged model, "after" the candidate.</summary>
    internal static (List<(string Id, string Expected, string Predicted)> Base, List<(string Id, string Expected, string Predicted)> Trained) HotTestCases(string reportPath)
    {
        var cases = JsonNode.Parse(File.ReadAllText(reportPath))!["eval"]!.AsArray()
            .Where(c => ((string)c!["id"]!).StartsWith("test-", StringComparison.Ordinal)).ToList();
        return (cases.Select(c => ((string)c!["id"]!, (string)c["expected"]!, (string)c["before"]!)).ToList(),
                cases.Select(c => ((string)c!["id"]!, (string)c["expected"]!, (string)c["after"]!)).ToList());
    }

    internal static SelfTrainLabels ReadSelfTrainLabels(string outDir) =>
        new(JsonSerializer.Deserialize<Dictionary<string, string>>(JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "labels.json")))!["labels"]!.ToJsonString())!);

    // With zero steps a run's "before" is the model it scored: unchanged, or with the candidate over it.
    private static List<(string Id, string Expected, string Predicted)> ReportCases(string dir) =>
        JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "report.json")))!["eval"]!.AsArray()
            .Select(c => ((string)c!["id"]!, (string)c["expected"]!, (string)c["before"]!)).ToList();

    internal static string SelfTrainReportText(string outDir, SelfTrainLabels labels, List<(string Id, string Expected, string Predicted)> base_,
        List<(string Id, string Expected, string Predicted)> trained, TimeSpan elapsed)
    {
        var records = File.ReadAllLines(Path.Combine(outDir, "records.jsonl")).Select(l => JsonNode.Parse(l)!)
            .ToDictionary(r => (string)r["id"]!, r => r);

        var sb = new StringBuilder("# Entail self-train report\n\n");
        sb.Append("Experimental. The data were generated and checked with the Entail interpreter from the interface files; no model wrote or judged them. ");
        sb.Append("The test set below was not seen in training or selection, and its families were held out of generation for train and dev.\n\n");
        sb.Append(EntailSelfTrain.Confusion(base_.Select(c => (c.Expected, c.Predicted)).ToList(), labels, $"Unchanged model, same prompt ({base_.Count} sealed requests)"));
        sb.Append('\n');
        sb.Append(EntailSelfTrain.Confusion(trained.Select(c => (c.Expected, c.Predicted)).ToList(), labels, $"With the candidate ({trained.Count} sealed requests)"));
        int fixedCount = 0, broken = 0;
        var changes = new StringBuilder("\n### Changed answers\n\n| id | kind | expected | before | after | request |\n|---|---|---|---|---|---|\n");
        for (int i = 0; i < base_.Count && i < trained.Count; i++)
        {
            string beforeLabel = FirstWord(base_[i].Predicted), afterLabel = FirstWord(trained[i].Predicted), expected = base_[i].Expected.Trim();
            bool before = beforeLabel == expected, after = afterLabel == expected;
            if (beforeLabel == afterLabel)
                continue;
            fixedCount += !before && after ? 1 : 0;
            broken += before && !after ? 1 : 0;
            var r = records.GetValueOrDefault(base_[i].Id);
            changes.Append($"| {base_[i].Id} | {r?["kind"]} | {expected} | {beforeLabel} | {afterLabel} | " +
                           $"{((string?)r?["request"] ?? "").Replace("|", "\\|")} |\n");
        }
        sb.Append($"\nFixed {fixedCount}, broken {broken}.\n").Append(changes);
        sb.Append("\nA reply counts as a label only when its first word is the label alone (\"**G**\" is not G), as in the trainer's exact check.\n");
        sb.Append($"\nElapsed {elapsed.TotalMinutes:F1} min for this invocation, including model loads.\n");
        return sb.ToString();
    }
}

/// <summary>
/// Self-train as the server runs it (a "self-train" adapter run, docs/server.md): the data are prepared here, in the
/// serving process (functional, seconds), then trained as a hot LoRA run on the engine the model serves from, which
/// scores dev and test at the first and last step only. <see cref="WriteReport"/> runs when that training finishes.
/// </summary>
public static class SelfTrainRun
{
    public const string Folder = "self-train";

    /// <summary>Generates the data into <paramref name="outDir"/> (InvalidDataException when it cannot: programs not teachable, labels, splits); returns the training file and the eval file (dev then test).</summary>
    public static (string Train, string Eval) Prepare(string container, IReadOnlyList<string> programs, IReadOnlyList<string> interfaces,
        string outDir, SelfTrainSettings settings, TextWriter output, CancellationToken cancel = default)
    {
        try
        {
            Program.SelfTrainPrepare(container, container, programs, interfaces, outDir, settings, charSplit: false, "association", output, cancel);
        }
        catch (CliException e)
        {
            throw new InvalidDataException(e.Message, e);
        }
        string eval = Path.Combine(outDir, "eval.jsonl");
        File.WriteAllText(eval, File.ReadAllText(Path.Combine(outDir, "dev.jsonl")) + File.ReadAllText(Path.Combine(outDir, "test.jsonl")));
        return (Path.Combine(outDir, "train.jsonl"), eval);
    }

    /// <summary>report.md from the finished training run's report.json; returns its path.</summary>
    public static string WriteReport(string outDir, string trainingReport, TimeSpan elapsed)
    {
        var (before, after) = Program.HotTestCases(trainingReport);
        string path = Path.Combine(outDir, "report.md");
        File.WriteAllText(path, Program.SelfTrainReportText(outDir, Program.ReadSelfTrainLabels(outDir), before, after, elapsed));
        return path;
    }
}
