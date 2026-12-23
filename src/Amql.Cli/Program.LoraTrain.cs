using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Cli;

// ── lora-train: supervised LoRA on FFN down-projections, monitored ─────────

internal static partial class Program
{
    /// <summary><c>lora-train</c>; with <paramref name="hot"/>, the same run on an engine a server lends while it serves:
    /// nothing is loaded, and the tokenizer, stop tokens and default layers are the served model's.</summary>
    private static int LoraTrain(string[] args, HotLoraHost? hot = null)
    {
        var o = hot?.Output ?? Console.Out;
        var containerDir = Arg(args, 0) ?? throw new CliException("lora-train requires a container directory");
        var problems = new List<string>();
        string? dataPath = OptionValue(args, "--data");
        if (dataPath is null)
            problems.Add("missing '--data <train.jsonl>' — one {\"id\",\"prompt\",\"completion\"} object per line, prompt already rendered");
        string? outDir = OptionValue(args, "--out");
        if (outDir is null)
            problems.Add("missing '--out <lora-dir>'");
        if (problems.Count > 0)
            throw new CliException("lora-train:\n" + string.Join("\n", problems.Select(p => "  - " + p)));

        string component = OptionValue(args, "--component") ?? "target";
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = hot?.Tokenizer ?? Tokenizer(tokenizerDir);
        var train = ReadLoraExamples(dataPath!, tokenizer);
        var eval = OptionValue(args, "--eval") is { } evalPath ? ReadLoraExamples(evalPath, tokenizer) : new List<LoraExample>();
        // Frozen LoRAs under the one trained; hashed now, as training reads them.
        var over = OptionValue(args, "--over") is { } overList ? TrainedLora.ReadOver(overList, outDir!) : null;
        var trainedOver = over is null ? null : TrainedLora.OverJson(over);
        Directory.CreateDirectory(outDir!);

        var options = new LoraTrainOptions
        {
            Layers = OptionValue(args, "--layers") is { } layers ? ParseIntList(layers, Array.Empty<int>()) : hot is null ? null : DynamicBake.DefaultLayers(hot.Lease.Plan),
            Rank = IntOption(args, "--rank", 8),
            Alpha = DoubleOption(args, "--alpha", 16),
            LearningRate = DoubleOption(args, "--lr", 2e-3),
            Steps = IntOption(args, "--steps", 60),
            EvalEvery = IntOption(args, "--eval-every", 10),
            ClipNorm = DoubleOption(args, "--clip", 1.0),
            WeightDecay = DoubleOption(args, "--weight-decay", 0),
            // lora-train keeps Adam; a run on a served engine takes Rowan unless it is told.
            Optimizer = TrainedLora.OptimizerOf(OptionValue(args, "--optimizer")) ?? (hot is null ? LoraOptimizer.Adam : LoraOptimizer.Rowan),
            RowanTrust = DoubleOption(args, "--rowan-trust", 0),
            TargetLoss = DoubleOption(args, "--target-loss", 0.02),
            GradChecks = IntOption(args, "--grad-checks", hot is null ? 2 : 0),
            Seed = IntOption(args, "--seed", 1234),
            AnchorTokens = IntOption(args, "--anchor-tokens", 40),
            AnchorWeight = DoubleOption(args, "--anchor-weight", 1.0),
            Decode = !HasOption(args, "--no-decode"),
            BatchSize = IntOption(args, "--batch", 0),
            KeepBest = HasOption(args, "--keep-best"),
            DeviceForward = HasOption(args, "--device"),
            WorkingSet = OptionValue(args, "--weights") switch
            {
                null => null,
                "f32" or "fp32" => WeightWorkingSet.ResidentF32,
                "stored" or "lean" => WeightWorkingSet.Lean,
                var other => throw new CliException($"unknown --weights '{other}' for lora-train: f32 (resident, exact) or stored (lean, as stored)"),
            },
            StopTokens = hot is null ? ResolveStopTokens(tokenizerDir, tokenizer) : hot.StopTokens,
            LowerCacheDeviceBytes = hot?.LowerCacheDeviceBytes ?? new LoraTrainOptions().LowerCacheDeviceBytes,
        };

        o.WriteLine($"container: {containerDir}   tokenizer: {tokenizerDir}");
        o.WriteLine($"train:     {train.Count} examples, {train.Sum(e => e.Completion.Length)} supervised tokens");
        o.WriteLine($"eval:      {eval.Count} examples");
        o.WriteLine($"lora:      rank {options.Rank}, alpha {options.Alpha}, lr {options.LearningRate}, {options.Optimizer.ToString().ToLowerInvariant()}, up to {options.Steps} steps");
        if (over is not null)
            o.WriteLine($"over:      {string.Join(", ", over.Select(l => l.Name))} (frozen, weight 1)");

        string logPath = Path.Combine(outDir!, "train.log.jsonl");
        using var logWriter = new StreamWriter(logPath) { AutoFlush = true };
        var jsonOptions = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase, NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals };
        void Log(object entry)
        {
            string line = JsonSerializer.Serialize(entry, jsonOptions);
            logWriter.WriteLine(line);
            var node = JsonNode.Parse(line)!.AsObject();
            switch ((string?)node["kind"])
            {
                case "step":
                    o.WriteLine($"step {node["step"],4}  loss {(double)node["loss"]!,9:F5}  lr {(double)node["lr"]!:0.####e+0}  " +
                                      $"|g| {(double)node["gradNorm"]!:F4}  {(double)node["seconds"]!:F2}s");
                    break;
                case "eval":
                    o.WriteLine($"  eval @{node["step"]} {node["set"],-5}: {node["exact"]}/{node["of"]} exact, loss {(double)node["loss"]!:F4}  " +
                                      string.Join(" ", node["cases"]!.AsArray().Select(c =>
                                          $"{c!["id"]}:{((bool)c["exact"]! ? "ok" : "@" + c["firstWrong"])}")));
                    break;
                default:
                    o.WriteLine($"  {line}");
                    break;
            }
        }

        using var container = Vindex3Container.Open(containerDir);
        var anchors = OptionValue(args, "--anchors") is { } anchorPath
            ? File.ReadAllLines(anchorPath).Where(l => l.Trim().Length > 0).Select((l, i) =>
            {
                var a = JsonNode.Parse(l)!.AsObject();
                return new LoraExample((string?)a["id"] ?? $"a{i}", tokenizer.EncodeToIds((string)a["prompt"]!).ToArray(), Array.Empty<int>());
            }).ToList()
            : null;
        // On a lent engine the LoRAs trained over are already in its weights.
        var report = hot is null ? LoraTrainer.Train(container, component, train, eval, options, Log, anchors, over)
            : LoraTrainer.Train(hot.Lease, train, eval, options, Log, hot.Cancel, anchors);

        TrainedLora.Save(outDir!, report.Layers, container.Index.Model, trainedOver);
        var patchEntries = report.Layers.Select(l => new WeightPatchEntry(l.Down.ObjectId, l.Down.TensorName,
            new long[] { l.Hidden, l.Inter }, l.Delta())).ToList();
        if (report.StepsRun > 0)
            WeightPatch.Save(Path.Combine(outDir!, "patch.safetensors"), patchEntries, container.Index.Model);

        var summary = new JsonObject
        {
            ["layers"] = new JsonArray(report.Layers.Select(l => (JsonNode)l.Layer).ToArray()),
            ["rank"] = options.Rank,
            ["optimizer"] = options.Optimizer.ToString().ToLowerInvariant(),
            ["steps"] = report.StepsRun,
            ["initialLoss"] = double.IsFinite(report.InitialLoss) ? report.InitialLoss : null,
            ["finalLoss"] = report.FinalLoss,
        };
        if (trainedOver is not null)
            summary["over"] = trainedOver.DeepClone();
        void Cases(string name, IReadOnlyList<LoraEvalCase> before, IReadOnlyList<LoraEvalCase> after, List<LoraExample> examples)
        {
            var array = new JsonArray();
            for (int i = 0; i < before.Count && i < examples.Count; i++)
            {
                array.Add(new JsonObject
                {
                    ["id"] = before[i].Id,
                    ["lossBefore"] = before[i].Loss,
                    ["lossAfter"] = after[i].Loss,
                    ["exactBefore"] = before[i].Exact,
                    ["exactAfter"] = after[i].Exact,
                    ["expected"] = tokenizer.DecodeText(examples[i].Completion),
                    ["before"] = tokenizer.DecodeText(before[i].Output),
                    ["after"] = tokenizer.DecodeText(after[i].Output),
                });
            }
            summary[name] = array;
        }
        Cases("train", report.TrainBefore, report.TrainAfter, train);
        Cases("eval", report.EvalBefore, report.EvalAfter, eval);
        if (anchors is { Count: > 0 })
        {
            // The anchors' drift: does the model still write its own reply to each, after training? (The train-side
            // view holds the first 64 examples when minibatching, so an anchor past it is not measured.)
            var drift = new JsonArray();
            int drifted = 0;
            for (int i = 0; i < report.TrainBefore.Count && i < report.TrainAfter.Count; i++)
            {
                if (!report.TrainBefore[i].Id.StartsWith("anchor:", StringComparison.Ordinal))
                    continue;
                drifted += report.TrainAfter[i].Exact ? 0 : 1;
                drift.Add(new JsonObject
                {
                    ["id"] = report.TrainBefore[i].Id["anchor:".Length..],
                    ["lossBefore"] = report.TrainBefore[i].Loss,
                    ["lossAfter"] = report.TrainAfter[i].Loss,
                    ["kept"] = report.TrainAfter[i].Exact,
                    ["after"] = tokenizer.DecodeText(report.TrainAfter[i].Output),
                });
            }
            summary["anchors"] = new JsonObject { ["of"] = anchors.Count, ["measured"] = drift.Count, ["drifted"] = drifted, ["cases"] = drift };
        }
        File.WriteAllText(Path.Combine(outDir!, "report.json"), summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

        o.WriteLine();
        o.WriteLine($"loss {report.InitialLoss:F4} → {report.FinalLoss:F4} in {report.StepsRun} steps");
        for (int i = 0; i < eval.Count; i++)
        {
            o.WriteLine($"{eval[i].Id,-12} {(report.EvalBefore[i].Exact ? "ok " : "-- ")}→ {(report.EvalAfter[i].Exact ? "ok " : "-- ")} " +
                              OneLine(tokenizer.DecodeText(report.EvalAfter[i].Output)));
        }
        o.WriteLine($"adapter:   {outDir}  (adapter_model.safetensors, adapter_config.json, patch.safetensors, train.log.jsonl, report.json)");
        if (over is not null)
            o.WriteLine($"           a further delta: serve it beside {string.Join(", ", over.Select(l => l.Name))} (patch.safetensors holds its update alone)");
        return 0;
    }

    private static List<LoraExample> ReadLoraExamples(string path, HfTokenizer tokenizer) =>
        File.ReadAllLines(path)
            .Where(l => l.Trim().Length > 0)
            .Select((l, i) =>
            {
                var o = JsonNode.Parse(l)!.AsObject();
                string id = (string?)o["id"] ?? $"case{i}";
                var prompt = tokenizer.EncodeToIds((string)o["prompt"]!).ToArray();
                var completion = tokenizer.EncodeToIds((string)o["completion"]!).ToArray();
                if (prompt.Length == 0 || completion.Length == 0)
                    throw new CliException($"{path}: '{id}' has an empty prompt or completion");
                return new LoraExample(id, prompt, completion);
            })
            .ToList();
}

/// <summary>An engine a server lends a LoRA run while it serves, with the served model's tokenizer and stop tokens,
/// how much device memory the run may keep rows in, where its console lines go and what stops it.</summary>
public sealed record HotLoraHost(LoraEngineLease Lease, HfTokenizer Tokenizer, IReadOnlySet<int>? StopTokens, long LowerCacheDeviceBytes,
    TextWriter Output, CancellationToken Cancel);

/// <summary>What <c>lora-train</c> reads and writes beside the trainer: the LoRAs it trains over
/// (<c>--over</c>) and the trained adapter's folder.</summary>
public static class TrainedLora
{
    /// <summary><c>--optimizer</c>'s value (<c>adam</c> or <c>rowan</c>), or null when it was not given.</summary>
    public static LoraOptimizer? OptimizerOf(string? name) => name?.ToLowerInvariant() switch
    {
        null => null,
        "adam" => LoraOptimizer.Adam,
        "rowan" => LoraOptimizer.Rowan,
        _ => throw new CliException($"--optimizer {name}: a LoRA is trained with rowan or adam"),
    };

    /// <summary>The LoRAs named by <c>--over &lt;dir&gt;[,&lt;dir&gt;…]</c>, refused unless they can all be served
    /// beside each other and beside the one written to <paramref name="outDir"/>.</summary>
    public static List<LoraAdapter> ReadOver(string list, string outDir)
    {
        var dirs = list.Split(',', StringSplitOptions.TrimEntries);
        if (dirs.Any(d => d.Length == 0))
            throw new CliException($"--over '{list}' has an empty entry");
        string outFull = FullDir(outDir), outName = Path.GetFileName(outFull);
        var over = new List<LoraAdapter>();
        foreach (var dir in dirs)
        {
            LoraAdapter lora;
            try
            {
                lora = LoraAdapter.Load(dir);
            }
            catch (Exception e) when (e is InvalidDataException or IOException or System.Text.Json.JsonException or SafetensorsException)
            {
                throw new CliException($"--over {dir}: {e.Message}");
            }
            string full = FullDir(dir);
            if (string.Equals(full, outFull, StringComparison.OrdinalIgnoreCase))
                throw new CliException($"--over {dir} is also --out: training would overwrite a LoRA it trains over");
            // The server keys a model's LoRAs by folder name, so two of one name cannot be served side by side.
            if (over.FirstOrDefault(o => string.Equals(o.Name, lora.Name, StringComparison.OrdinalIgnoreCase)) is { } same)
                throw new CliException($"--over lists '{lora.Name}' twice ({same.Dir} and {dir}): a model serves one LoRA of a name");
            if (string.Equals(lora.Name, outName, StringComparison.OrdinalIgnoreCase))
                throw new CliException($"--out's folder name '{outName}' is also --over {dir}'s: served side by side, one would replace the other");
            over.Add(lora);
        }
        return over;
    }

    /// <summary>Writes the trained factors in the amql-lora-v1 layout that <c>save-lora</c> also writes, with
    /// each target's layer recorded, and the LoRAs it was trained over (<see cref="OverJson"/>) when there were any.</summary>
    public static void Save(string outDir, IReadOnlyList<LoraLayer> layers, string? model, JsonArray? trainedOver = null)
    {
        var tensors = new List<TensorPayload>();
        var targets = new JsonArray();
        for (int i = 0; i < layers.Count; i++)
        {
            var l = layers[i];
            tensors.Add(new TensorPayload { Name = $"lora_A.{i}", Dtype = Dtype.F32, Shape = new long[] { l.Rank, l.Inter }, Data = Bytes(l.A) });
            tensors.Add(new TensorPayload { Name = $"lora_B.{i}", Dtype = Dtype.F32, Shape = new long[] { l.Hidden, l.Rank }, Data = Bytes(l.B) });
            targets.Add(new JsonObject
            {
                ["object_id"] = l.Down.ObjectId,
                ["tensor_name"] = l.Down.TensorName,
                ["layer"] = l.Layer,
                ["shape"] = new JsonArray(l.Hidden, l.Inter),
                ["rank"] = l.Rank,
                ["scale"] = l.Scale,
                ["lora_a"] = $"lora_A.{i}",
                ["lora_b"] = $"lora_B.{i}",
            });
        }
        SafetensorsWriter.Write(Path.Combine(outDir, "adapter_model.safetensors"), tensors,
            new Dictionary<string, string> { ["format"] = LoraWriter.LoraFormat, ["model"] = model ?? string.Empty });
        var config = new JsonObject
        {
            ["format"] = LoraWriter.LoraFormat,
            ["model"] = model,
            ["rank"] = layers.Count == 0 ? 0 : layers[0].Rank,
            ["scale"] = layers.Count == 0 ? 0 : layers[0].Scale,
            ["trained_by"] = "amql-cli lora-train",
            ["targets"] = targets,
        };
        if (trainedOver is { Count: > 0 })
            config["trained_over"] = trainedOver.DeepClone();
        File.WriteAllText(Path.Combine(outDir, "adapter_config.json"),
            config.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

        static byte[] Bytes(float[] values)
        {
            var bytes = new byte[values.Length * 4];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            return bytes;
        }
    }

    /// <summary>The LoRAs a run trained over, in order, each at weight 1: its name (folder), full path, and the
    /// SHA-256 of the two files the server reads it from. Taken when the LoRAs are read, before training.</summary>
    public static JsonArray OverJson(IReadOnlyList<LoraAdapter> over) =>
        new(over.Select(o => (JsonNode)new JsonObject
        {
            ["name"] = o.Name,
            ["path"] = FullDir(o.Dir),
            ["weight"] = 1.0,
            ["adapter_sha256"] = Amql.Inference.AdapterFiles.Sha256Of(o.Dir),
            ["sha256"] = LoraFiles.Sha256(o.Dir),
        }).ToArray());

    private static string FullDir(string dir) => Path.GetFullPath(dir).TrimEnd('/', '\\');
}
