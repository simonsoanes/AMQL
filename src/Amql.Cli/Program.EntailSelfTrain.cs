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
            TrainCount = IntOption(args, "--train-count", 44),
            DevCount = IntOption(args, "--dev-count", 12),
            TestCount = IntOption(args, "--test-count", 36),
            AttemptsPerRecord = IntOption(args, "--max-attempts", 200),
            ExploreDepth = IntOption(args, "--explore-depth", 14),
            ExploreStates = IntOption(args, "--explore-states", 4000),
        };
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        var template = ChatTemplate.Load(containerDir) ?? (tokenizerDir != containerDir ? ChatTemplate.Load(tokenizerDir) : null)
            ?? throw new CliException($"{containerDir} has no chat template: self-train renders the student's prompts as the model is served");
        bool charSplit = OptionValue(args, "--split") switch
        {
            null or "tokenizer" => false,
            "chars" => true,
            var other => throw new CliException($"unknown --split '{other}': tokenizer (as the adapter reads, default) or chars"),
        };
        Func<string, IReadOnlyList<string>> split = charSplit
            ? text => text.Select(c => c.ToString()).ToList()
            : text => tokenizer.EncodeToIds(text).Select(id => tokenizer.DecodeText(new List<int> { id }, skipSpecialTokens: false)).ToList();

        Directory.CreateDirectory(outDir!);
        var watch = Stopwatch.StartNew();
        using var cancel = new CancellationTokenSource();
        ConsoleCancelEventHandler onCancel = (_, e) => { e.Cancel = true; cancel.Cancel(); };
        Console.CancelKeyPress += onCancel;
        try
        {
            // ── 1. inspect ──
            var interfaces = OptionValues(args, "--interface");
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
                Console.WriteLine($"{program.Name,-16} {contract.Kind.ToString().ToLowerInvariant(),-10} " +
                                  $"{(face is null ? "no interface" : "interface " + face.SourcePath)}; explored {contract.StatesSeen} states, {contract.Probes.Count} answering probes");
                if (contract.Unsupported is not null)
                    Console.WriteLine($"  unsupported: {contract.Unsupported}");
                foreach (var p in contract.Problems)
                    Console.WriteLine($"  problem: {p}");
                if (face is null && contract.Kind == EntailCallKind.Callable)
                {
                    string skeleton = Path.Combine(outDir!, "interfaces", program.Name + ".interface.json");
                    Directory.CreateDirectory(Path.GetDirectoryName(skeleton)!);
                    File.WriteAllText(skeleton, EntailSelfTrain.Skeleton(program, contract).ToJsonString(SelfTrainJson));
                    Console.WriteLine($"  skeleton:    {skeleton}");
                }
            }
            File.WriteAllText(Path.Combine(outDir!, "contracts.json"),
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
            string manifestPath = Path.Combine(outDir!, "manifest.json");
            if (File.Exists(manifestPath))
            {
                var old = JsonNode.Parse(File.ReadAllText(manifestPath))!;
                if ((string?)old["identity"] != identity)
                    throw new CliException($"{outDir} holds a different run (programs, interfaces, tokenizer, template or settings changed): " +
                                           "use a fresh --out, or the same inputs to resume");
                Console.WriteLine($"resuming {outDir} (identity {identity})");
            }
            else
            {
                File.WriteAllText(manifestPath, manifest.ToJsonString(SelfTrainJson));
            }

            // ── 2. generate ──
            string trainPath = Path.Combine(outDir!, "train.jsonl"), devPath = Path.Combine(outDir!, "dev.jsonl"), testPath = Path.Combine(outDir!, "test.jsonl");
            string labelsPath = Path.Combine(outDir!, "labels.json");
            SelfTrainLabels labels;
            if (File.Exists(trainPath) && File.Exists(devPath) && File.Exists(testPath) && File.Exists(labelsPath))
            {
                labels = new SelfTrainLabels(JsonSerializer.Deserialize<Dictionary<string, string>>(
                    JsonNode.Parse(File.ReadAllText(labelsPath))!["labels"]!.ToJsonString())!);
                Console.WriteLine("data:      kept from the earlier run");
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

                var (accepted, rejected, shortages) = EntailSelfTrain.Generate(usable.Select(u => (u.Program, u.Face!)).ToList(), settings, split, cancel.Token);
                var order = new Random(settings.Seed ^ 0x5eed);
                var rendered = new Dictionary<string, string>(StringComparer.Ordinal);
                foreach (var r in accepted)
                    rendered[r.Id] = template.Apply(EntailSelfTrain.StudentPrompt(faces, labels, r.Request, order));
                int widest = rendered.Values.Max(p => tokenizer.EncodeToIds(p).Count);

                File.WriteAllLines(Path.Combine(outDir!, "records.jsonl"), accepted.Select(r => r.ToJson().ToJsonString()));
                File.WriteAllLines(Path.Combine(outDir!, "rejected.jsonl"), rejected.Select(r =>
                    new JsonObject { ["program"] = r.Program, ["reason"] = r.Reason, ["detail"] = r.Detail }.ToJsonString()));
                foreach (var (name, path) in new[] { ("train", trainPath), ("dev", devPath), ("test", testPath) })
                    File.WriteAllLines(path, accepted.Where(r => r.Split == name)
                        .Select(r => EntailSelfTrain.TrainingLine(r, rendered[r.Id], labels).ToJsonString()));
                File.WriteAllText(labelsPath, new JsonObject
                {
                    ["labels"] = JsonSerializer.SerializeToNode(labels.ByClass),
                    ["descriptions"] = new JsonObject(faces.Select(f => KeyValuePair.Create(f.Label, (JsonNode?)f.Description))),
                    ["instruction"] = EntailSelfTrain.StudentPrompt(faces, labels, "{request}"),
                    ["maxTokens"] = 1,
                    ["widestPromptTokens"] = widest,
                }.ToJsonString(SelfTrainJson));

                Console.WriteLine($"labels:    {string.Join(", ", labels.ByClass.Select(kv => $"{kv.Value}={kv.Key}"))}");
                Console.WriteLine($"accepted:  {accepted.Count} unique requests ({string.Join(", ", accepted.GroupBy(r => r.Split).Select(g => $"{g.Key} {g.Count()}"))}); widest prompt {widest} tokens");
                Console.WriteLine($"rejected:  {rejected.Count} ({string.Join(", ", rejected.GroupBy(r => r.Reason).Select(g => $"{g.Key} {g.Count()}"))})");
                foreach (var s in shortages)
                    Console.WriteLine($"shortage:  {s}");
                if (shortages.Count > 0)
                    File.WriteAllLines(Path.Combine(outDir!, "shortages.txt"), shortages);
                if (accepted.All(r => r.Split != "train") || accepted.All(r => r.Split != "test"))
                    throw new CliException("the train or test split came out empty (see shortages): add domain families to the interfaces or raise --max-attempts");
            }
            if (HasOption(args, "--data-only"))
            {
                Console.WriteLine($"data only: stopped after generation ({watch.Elapsed.TotalSeconds:F1}s). Run again without --data-only to train.");
                return 0;
            }

            // ── 3. train ──
            string candidate = Path.Combine(outDir!, "candidate");
            if (!File.Exists(Path.Combine(candidate, "report.json")))
            {
                var train = TrainArgs(containerDir, args, trainPath, devPath, candidate, steps: IntOption(args, "--steps", 80), extra: null);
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

            // ── 4. sealed test: zero steps, so each run only scores ──
            string testBase = Path.Combine(outDir!, "test-base"), testCandidate = Path.Combine(outDir!, "test-candidate");
            if (!File.Exists(Path.Combine(testBase, "report.json")))
                LoraTrain(TrainArgs(containerDir, args, testPath, testPath, testBase, steps: 0, extra: null).ToArray());
            if (!File.Exists(Path.Combine(testCandidate, "report.json")))
                LoraTrain(TrainArgs(containerDir, args, testPath, testPath, testCandidate, steps: 0, extra: new[] { "--over", candidate }).ToArray());

            string report = SelfTrainReport(outDir!, labels, testBase, testCandidate, watch.Elapsed);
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

    private static string SelfTrainReport(string outDir, SelfTrainLabels labels, string testBase, string testCandidate, TimeSpan elapsed)
    {
        // With zero steps a run's "before" is the model it scored: unchanged, or with the candidate over it.
        static List<(string Id, string Expected, string Predicted)> Cases(string dir) =>
            JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "report.json")))!["eval"]!.AsArray()
                .Select(c => ((string)c!["id"]!, (string)c["expected"]!, (string)c["before"]!)).ToList();
        var base_ = Cases(testBase);
        var trained = Cases(testCandidate);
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
