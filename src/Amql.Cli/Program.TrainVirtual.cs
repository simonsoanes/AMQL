using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// train --tune prompt|prefix: prompt tuning and prefix tuning (docs/prompt-prefix-tuning.md). The model is frozen; the
// run trains virtual tokens and ends with an amql-prompt-v1 or amql-prefix-v1 adapter, never a patch. TrainRun calls
// TrainVirtual when --tune names one of them.

internal static partial class Program
{
    /// <summary>The kinds of fine-tuning <c>--tune</c> names: <c>full</c> (the default: the weights, as train always
    /// trained them), <c>prompt</c> and <c>prefix</c>.</summary>
    internal static readonly string[] TuneKinds = ["full", "prompt", "prefix"];

    /// <summary>The virtual-token kind <c>--tune</c> names; null for <c>full</c> or none.</summary>
    private static VirtualTuning? TuneOf(string[] args) => OptionValue(args, "--tune")?.ToLowerInvariant() switch
    {
        null or "full" => null,
        "prompt" => VirtualTuning.Prompt,
        "prefix" => VirtualTuning.Prefix,
        var other => throw new CliException($"--tune {other}: full, prompt or prefix"),
    };

    /// <summary>With --resume and no --tune: the kind the run in <paramref name="outDir"/> trains, when it trains virtual
    /// tokens (a server resumes a run with its first options left out).</summary>
    private static VirtualTuning? ResumedTune(string[] args, string outDir)
    {
        string file = Path.Combine(outDir, "run.json");
        if (!HasOption(args, "--resume") || OptionValue(args, "--tune") is not null || !File.Exists(file))
        {
            return null;
        }
        try
        {
            return (string?)JsonNode.Parse(File.ReadAllText(file))?["tune"] switch
            {
                "prompt" => VirtualTuning.Prompt,
                "prefix" => VirtualTuning.Prefix,
                _ => null,
            };
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>Options of train that a virtual-token run does not take: each changes the weights or how they are held.</summary>
    private static readonly string[] NotWithVirtual =
    [
        "--new", "--in-place", "--bake", "--lora-out", "--lora-rank", "--lora-alpha", "--train-only", "--freeze", "--train-rows",
        "--train-experts", "--train-expert-routes", "--teacher", "--persona", "--classify", "--dpo", "--reward", "--stream",
        "--tp", "--tp-local", "--dp", "--dp-local", "--nvfp4", "--nvfp4-native", "--optimizer-state", "--patch", "--data-mix",
        "--validate", "--precision",
    ];

    private static readonly JsonSerializerOptions s_virtualJson = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new System.Text.Json.Serialization.JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    private static int TrainVirtual(string[] args, VirtualTuning tuning, string outDir)
    {
        string name = tuning == VirtualTuning.Prompt ? "prompt" : "prefix";
        if (NotWithVirtual.FirstOrDefault(o => HasOption(args, o)) is { } refused)
        {
            throw new CliException($"--tune {name} trains virtual tokens with the model frozen: it does not take {refused}");
        }
        string containerDir = Arg(args, 0) is { } first && !first.StartsWith("--", StringComparison.Ordinal) ? first
            : throw new CliException($"train --tune {name} needs the container: train <container> --tune {name} ...");
        bool resume = HasOption(args, "--resume");
        Directory.CreateDirectory(outDir);
        string runFile = Path.Combine(outDir, "run.json");
        string? latest = Trainer.LatestCheckpoint(outDir);
        if (latest is not null && !resume)
        {
            throw new CliException($"{outDir} already holds a run (at {Path.GetFileName(latest)}): add --resume to continue it, or choose another --out");
        }
        if (resume && (latest is null || !VirtualTokenTrainer.IsCheckpoint(latest)))
        {
            throw new CliException($"--resume: {outDir} has no checkpoint of a virtual-token run");
        }
        JsonObject? saved = resume ? JsonNode.Parse(File.ReadAllText(runFile))!.AsObject() : null;
        if (saved is not null && (string?)saved["tune"] != name)
        {
            throw new CliException($"--resume: this run trains --tune {(string?)saved["tune"]}, not {name}");
        }

        // Options: train's own parser (so each name means what it means there), then this kind's defaults where the
        // command line gave nothing. A resume reads back the options it started with; what is given again overrides.
        TrainOptions o;
        if (saved?["options"] is JsonObject savedOptions)
        {
            o = TrainOptionsFrom(args, savedOptions.Deserialize<TrainOptions>(s_virtualJson)!);
        }
        else
        {
            o = TrainOptionsFrom(args, null);
            if (OptionValue(args, "--lr") is null) o.LearningRate = 1e-2;
            if (OptionValue(args, "--min-lr") is null) o.MinLearningRate = o.LearningRate / 10;
            if (OptionValue(args, "--weight-decay") is null) o.WeightDecay = 0;
            if (OptionValue(args, "--seq-len") is not null) o.SeqLen = IntOption(args, "--seq-len", o.SeqLen);
            if (OptionValue(args, "--batch") is not null) o.Batch = IntOption(args, "--batch", o.Batch);
            if (OptionValue(args, "--accumulate") is not null) o.Accumulate = IntOption(args, "--accumulate", o.Accumulate);
            if (OptionValue(args, "--seed") is not null) o.Seed = IntOption(args, "--seed", o.Seed);
        }
        if (o.Optimizer is not (Optimizer.Rowan or Optimizer.AdamW))
        {
            throw new CliException($"--tune {name} trains with rowan (the default) or adamw, not {o.Optimizer.ToString().ToLowerInvariant()}");
        }
        if (o.Steps <= 0 && OptionValue(args, "--epochs") is null)
        {
            throw new CliException($"train --tune {name} requires --steps <n> or --epochs <n>");
        }

        // Data, as train reads it.
        var dataPaths = ExpandData(args.SkipLast(1).Select((a, i) => (a, i)).Where(p => p.a == "--data").Select(p => args[p.i + 1]));
        if (dataPaths.Count == 0 && saved?["data"] is JsonArray savedData)
        {
            dataPaths = ExpandData(savedData.Select(n => (string)n!).ToList());
        }
        if (dataPaths.Count == 0)
        {
            throw new CliException($"train --tune {name} requires '--data <file>': JSONL or Parquet of {{\"prompt\",\"completion\"}} or {{\"text\"}}, or a .txt file");
        }
        var evalGiven = RepeatedValues(args, "--eval");
        if (evalGiven.Count == 0 && saved?["eval"] is JsonArray savedEval)
        {
            evalGiven = savedEval.Select(n => (string)n!).ToList();
        }
        var evalPaths = ExpandData(evalGiven);
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        bool eosWanted = HasOption(args, "--eos") || saved?["eos"]?.GetValue<bool>() == true;
        int? eos = eosWanted ? EosToken(tokenizerDir) ?? throw new CliException("--eos: generation_config.json names no eos_token_id") : null;
        var train = new List<TrainSequence>();
        foreach (string path in dataPaths)
        {
            train.AddRange(ReadTrainSequences(path, tokenizer, o.SeqLen, eos, out string summary));
            Console.WriteLine($"data:      {DataFiles.Name(path)}: {summary}");
        }
        var eval = new List<TrainSequence>();
        foreach (string path in evalPaths)
        {
            eval.AddRange(ReadTrainSequences(path, tokenizer, o.SeqLen, eos, out _));
        }
        if (train.Count == 0)
        {
            throw new CliException("the training data gave no sequence");
        }
        if (!resume && OptionValue(args, "--epochs") is { } epochs)
        {
            double e = double.Parse(epochs, System.Globalization.CultureInfo.InvariantCulture);
            o.Steps = Math.Max(1, (int)Math.Ceiling(e * train.Count / (o.Batch * (double)o.Accumulate)));
        }

        // The model, frozen, on the device train would use.
        var served = s_served.Value;
        using var ownContainer = served is null ? Vindex3Container.Open(containerDir) : null;
        var container = served?.Container ?? ownContainer!;
        using var ownStore = served is null ? container.CreateOperandStore() : null;
        var store = served?.Store ?? ownStore!;
        string component = OptionValue(args, "--component") ?? (string?)saved?["component"] ?? "target";
        var plan = Planner.Plan(container, component, store);
        if (VirtualTokenAdapter.PlanRefusal(plan, tuning) is { } why)
        {
            throw new CliException($"--tune {name}: {why}");
        }
        if (saved is not null && (string?)saved["model"] != container.Index.Model)
        {
            throw new CliException($"this run trains over '{(string?)saved["model"]}', but {containerDir} holds '{container.Index.Model}'");
        }
        VirtualTokenAdapter? from = null;
        if (!resume && OptionValue(args, "--virtual-from") is { } fromDir)
        {
            try
            {
                from = VirtualTokenAdapter.Load(fromDir);
            }
            catch (InvalidDataException e)
            {
                throw new CliException($"--virtual-from: {e.Message}");
            }
            if (from.Tuning != tuning)
            {
                throw new CliException($"--virtual-from {fromDir} holds {from.Tuning.ToString().ToLowerInvariant()} tuning, not {name}");
            }
            if (from.Refusal(plan, container.Index.Model) is { } fromWhy)
            {
                throw new CliException($"--virtual-from {fromDir}: {fromWhy}");
            }
        }
        var checkpointAdapter = resume ? VirtualTokenTrainer.SavedAdapter(latest!) : null;
        int tokens = checkpointAdapter?.Tokens ?? from?.Tokens ?? IntOption(args, "--virtual-tokens", 20);
        if (!resume && from is not null && OptionValue(args, "--virtual-tokens") is not null && IntOption(args, "--virtual-tokens", tokens) != tokens)
        {
            throw new CliException($"--virtual-from holds {from.Tokens} virtual tokens; --virtual-tokens cannot change that");
        }
        if (tokens is < 1 or > 4096)
        {
            throw new CliException("--virtual-tokens takes 1 to 4096");
        }
        var backend = TrainDevice(args);
        int maxSeq = o.SeqLen + tokens + 1;
        var sw = Stopwatch.StartNew();
        using var model = new TrainableModel(plan, store, backend, VirtualTokens.Frozen, maxSeq) { RecomputeLayers = o.Recompute };

        VirtualTokens vectors;
        string init;
        if (checkpointAdapter is not null)
        {
            vectors = VirtualTokens.From(backend, checkpointAdapter);
            init = "the checkpoint";
        }
        else if (from is not null)
        {
            vectors = VirtualTokens.From(backend, from);
            init = $"the adapter in {from.Dir}";
        }
        else
        {
            // Real tokens' rows to start from: the tokens of --virtual-init's text, repeated to fill, or tokens drawn
            // at random (by the seed) from the training data itself.
            int[] ids;
            if (OptionValue(args, "--virtual-init") is { } text)
            {
                var encoded = tokenizer.EncodeToIds(text).ToArray();
                if (encoded.Length == 0)
                {
                    throw new CliException("--virtual-init: the text has no tokens");
                }
                ids = Enumerable.Range(0, tokens).Select(i => encoded[i % encoded.Length]).ToArray();
                init = $"the rows of \"{text}\"";
            }
            else
            {
                var pool = train.SelectMany(s => s.Tokens).ToArray();
                var rng = new Random(o.Seed);
                ids = Enumerable.Range(0, tokens).Select(_ => pool[rng.Next(pool.Length)]).ToArray();
                init = "the rows of tokens drawn from the training data";
            }
            vectors = tuning == VirtualTuning.Prompt
                ? VirtualTokens.ForPrompt(backend, tokens, plan.HiddenSize, model.EmbeddedRows(ids))
                : VirtualTokens.ForPrefix(backend, tokens, plan.HiddenSize, model.CachedRows(ids));
        }
        using var ownedVectors = vectors;
        Console.WriteLine($"tune:      {name} tuning, {tokens} virtual tokens, {vectors.Elements:N0} values trained " +
                          $"({vectors.Parameters.Count} tensor{(vectors.Parameters.Count == 1 ? "" : "s")}); the model's " +
                          $"{model.Parameters.TotalElements:N0} are frozen; loaded in {sw.Elapsed.TotalSeconds:F1} s");
        Console.WriteLine($"start:     from {init}");
        Console.WriteLine($"optimiser: {o.Optimizer.ToString().ToLowerInvariant()}, lr {o.LearningRate:G3} → {o.MinLearningRate:G3} ({o.Schedule.ToString().ToLowerInvariant()}), " +
                          $"warm-up {o.WarmupSteps}, {o.Steps} steps of {o.Batch}×{o.Accumulate} sequences of up to {o.SeqLen} tokens");

        if (!resume)
        {
            var record = new JsonObject
            {
                ["container"] = Path.GetFullPath(containerDir),
                ["model"] = container.Index.Model,
                ["component"] = component,
                ["tune"] = name,
                ["virtual_tokens"] = tokens,
                ["data"] = new JsonArray(dataPaths.Select(p => (JsonNode?)p).ToArray()),
                ["eval"] = new JsonArray(evalPaths.Select(p => (JsonNode?)p).ToArray()),
                ["eos"] = eos is not null,
                ["init"] = init,
                ["options"] = JsonSerializer.SerializeToNode(o, s_virtualJson),
                ["started"] = DateTime.UtcNow.ToString("o"),
            };
            File.WriteAllText(runFile, record.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        File.Delete(Path.Combine(outDir, "PAUSE"));

        string adapterName = OptionValue(args, "--adapter-out") is { } outAdapter
            ? Path.GetFileName(Path.GetFullPath(outAdapter).TrimEnd('/', '\\'))
            : $"{name}-{Path.GetFileName(Path.GetFullPath(outDir).TrimEnd('/', '\\'))}";
        string logPath = Path.Combine(outDir, "train.log.jsonl");
        using var logWriter = new StreamWriter(logPath, append: true) { AutoFlush = true };
        void Log(string kind, JsonObject payload)
        {
            var line = (JsonObject)payload.DeepClone();
            line["kind"] = kind;
            line["time"] = DateTime.UtcNow.ToString("o");
            logWriter.WriteLine(line.ToJsonString());
            switch (kind)
            {
                case "step":
                    Console.WriteLine($"step {(int)payload["step"]!,6}/{o.Steps}  loss {(double)payload["loss"]!:F4}  lr {(double)payload["lr"]!:G3}  |g| {(double)payload["gradNorm"]!:G3}");
                    break;
                case "eval":
                    Console.WriteLine($"eval at step {(int)payload["step"]!}: loss {(double?)payload["loss"]:F4}");
                    break;
                case "skip" or "paused":
                    Console.WriteLine($"{kind} at step {(int)payload["step"]!}: {(string?)payload["reason"]}");
                    break;
            }
        }
        var trainer = new VirtualTokenTrainer(model, vectors, o, train, eval, outDir,
            trained =>
            {
                trained!["run"] = Path.GetFileName(Path.GetFullPath(outDir).TrimEnd('/', '\\'));
                trained["init"] = init;
                return vectors.ToAdapter(adapterName, plan, container.Index.Model, trained);
            }, Log);
        if (resume)
        {
            trainer.Restore(latest!);
            Console.WriteLine($"resumed:   step {trainer.Step} of {o.Steps} from {latest}");
        }
        var pause = new PauseControl();
        ConsoleCancelEventHandler onCancel = (_, e) =>
        {
            e.Cancel = true;
            pause.Request("Ctrl+C");
            Console.WriteLine("\npausing at the end of this step and saving a checkpoint");
        };
        if (served is null)
        {
            Console.CancelKeyPress += onCancel;
        }
        using var servedStop = served?.Stop.Register(() => pause.Request("stopped by the server"));
        string end;
        try
        {
            end = trainer.Run(pause, s_maxMinutes is > 0 and var minutes ? DateTime.UtcNow.AddMinutes(minutes) : null);
        }
        finally
        {
            if (served is null)
            {
                Console.CancelKeyPress -= onCancel;
            }
        }
        if (end != "finished")
        {
            Console.WriteLine($"paused at step {trainer.Step}: continue with --resume");
            return 0;
        }
        string adapterDir = OptionValue(args, "--adapter-out") ?? Path.Combine(outDir, "adapter");
        var adapter = trainer.Adapter();
        adapter.Save(adapterDir);
        Console.WriteLine($"adapter:   {adapter.Format} '{adapter.Name}' written to {adapterDir} " +
                          $"(loss {trainer.LastLoss:F4}{(trainer.LastEval is { } ev ? $", eval {ev:F4}" : "")}); " +
                          "the container is unchanged: serve it beside the model, or 'amql-cli virtual-tokens bake' it in");
        return 0;
    }
}
