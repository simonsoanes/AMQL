using System.Text.Json;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;

namespace Amql.Cli;

// ── drafter: generate a block drafter for a container (docs/block-drafter-generation.md) ──
//
// drafter train: the container's block drafter (attach --block-from-mtp makes a start) trained from
// sequences made as it goes on the model's own engine, in the same process: the model's greedy replies
// to prompts and conversations' replies through the chat template (rows weighed by whether the model
// agrees with the text). Taps stay in memory; only the drafter's state is written, to --out. The
// held-out set is greedy replies to prompts that never enter the stream.

internal static partial class Program
{
    private static int Drafter(string[] args)
    {
        string verb = Arg(args, 0) ?? throw new CliException("drafter requires a verb: train");
        return verb switch
        {
            "train" => DrafterTrain(args[1..]),
            _ => throw new CliException($"unknown drafter verb '{verb}': train"),
        };
    }

    /// <summary>The conversations drafter train reads when given no --data: a public instruction set of chat,
    /// code and maths replies (ODC-BY), streamed from the Hub, with its refusal and multilingual parts left out.</summary>
    internal const string DefaultDrafterData = "hf://datasets/allenai/tulu-3-sft-mixture";
    internal static readonly string[] DefaultDrafterSkips = ["wildjailbreak", "wildguard", "coconot", "aya"];

    // drafter train <container> --held-out <prompts.txt> --out <dir> [--data <file|hf://datasets/owner/name>]... [--skip-source <text>]...
    //   [--tokens 5000000] [--greedy-share 0.25] [--max-tokens 768] [--max-positions 4096] [--held 32]
    //   [--anchors N] [--anchor-share 0.25] [--per-sequence 32] [--lr 3e-4] [--warmup 200] [--eval-every 250000] [--save-every 1000]
    //   [--buffer-gb 4] [--train-memory-gb 8] [--headroom-gb 1.5] [--seed 1] [--resume] [--write]
    //   (the global --gpu-memory caps the process: the model, the trainer and the steps together)
    private static int DrafterTrain(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("drafter train requires a container directory");
        var dataInputs = RepeatedValues(args, "--data");
        var skips = RepeatedValues(args, "--skip-source");
        if (dataInputs.Count == 0)
        {
            dataInputs = [DefaultDrafterData];
            if (skips.Count == 0)
            {
                skips = [.. DefaultDrafterSkips];
            }
        }
        string heldPath = OptionValue(args, "--held-out") ?? throw new CliException("drafter train requires --held-out <prompts.txt>");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("drafter train requires --out <dir>");
        long tokens = (long)DoubleOption(args, "--tokens", 5e6);
        double greedyShare = DoubleOption(args, "--greedy-share", 0.25);
        int maxTokens = IntOption(args, "--max-tokens", 768), maxPositions = IntOption(args, "--max-positions", 4096), heldCount = IntOption(args, "--held", 32);
        double trainGb = DoubleOption(args, "--train-memory-gb", 8), headroomGb = DoubleOption(args, "--headroom-gb", 1.5);
        var rng = new Random(IntOption(args, "--seed", 1));
        Directory.CreateDirectory(outDir);
        void Log(string line)
        {
            Console.WriteLine(line);
            File.AppendAllText(Path.Combine(outDir, "log.txt"), $"{DateTime.Now:HH:mm:ss} {line}\n");
        }

        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        int endOfTurn = stop.Count > 0 ? stop.Min() : -1;
        int[] Prompt(string user) => PromptIds(template, tokenizer, [], user, false, null);

        // The trainer first, so the engine is sized to what the cap leaves beside it.
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var drafter = BlockDrafterPlan.Build(container.Graph ?? throw new CliException("the container has no graph"), store, plan)
            ?? throw new CliException("the container has no block drafter to train (amql-cli attach --block-from-mtp)");
        var policy = drafter.Policy;
        int hidden = plan.HiddenSize, layers = drafter.Layers.Count;
        var output = plan.Output ?? throw new CliException("the model has no output head");
        var embedding = plan.Embedding ?? throw new CliException("the model has no embedding");
        if (embedding.Norm is not null)
        {
            throw new CliException("the model norms its embedding, which a block draft does not");
        }
        int vocab = output.VocabSize;
        var embedTable = store.ResolveWidened(embedding.Table).Values;
        float scaleE = (float)(embedding.Scale ?? 1.0);
        float[] EmbedRows(int[] ids)
        {
            var rows = new float[(long)ids.Length * hidden];
            for (int i = 0; i < ids.Length; i++)
            {
                for (int c = 0; c < hidden; c++)
                {
                    rows[(long)i * hidden + c] = embedTable[(long)ids[i] * hidden + c] * scaleE;
                }
            }
            return rows;
        }
        var weights = store.TensorNames(BlockDrafterPlan.Stack)
            .Where(n => !n.EndsWith("_scale", StringComparison.Ordinal) && !n.EndsWith("_scale_2", StringComparison.Ordinal))
            .ToDictionary(n => n, n => store.ResolveWidened(BlockDrafterPlan.Stack, n).Values, StringComparer.Ordinal);
        var kvFormat = KvRound.Parse(GpuEngine.BlockKvFormatFor(plan, policy.HeadDim));
        var gpu = CudaBackend.TryCreate(out string? why) ?? throw new CliException($"drafter train runs on the GPU ({why})");
        using var _g = gpu;
        gpu.CapBytes = ComputeBudget.GpuMemoryBytes is > 0 and var cap ? cap : null;
        BlockDrafterTrainer trainer;
        {
            var head = store.ResolveWidened(output.Projection).Values.AsSpan(0, checked(vocab * hidden)).ToArray();
            trainer = new BlockDrafterTrainer(gpu, policy, hidden, policy.TapLayers.Count, weights, head, vocab, output.Multiplier,
                output.LogitSoftcapping, EmbedRows, layers, maxPositions + policy.Block, bf16Head: true) { KvFormat = kvFormat };
        }
        using var _t = trainer;
        weights.Clear();
        if (HasOption(args, "--resume") && File.Exists(Path.Combine(outDir, "state", "drafter-state.bin")))
        {
            trainer.LoadState(Path.Combine(outDir, "state"));
            Log($"resumed:    step {trainer.Steps}");
        }
        long trainerBytes = gpu.AllocatedBytes;

        // The engine, keeping room for the steps beside it: the reserve it is told of keeps expert stacks and the dense
        // BF16 cache from filling what the cap leaves, and its own working reserve (long prefills' scratch) is kept
        // apart from what the steps may use.
        long reserve = DeviceBudget.Cap is { } capNow ? DeviceBudget.WorkingReserve(capNow) : 2L << 30;
        Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", ((reserve + trainGb * (1L << 30)) / (double)(1L << 30)).ToString(System.Globalization.CultureInfo.InvariantCulture));
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        var memory = BlockDrafterMemory.Of(policy, hidden, policy.TapLayers.Count, vocab, layers, maxPositions + policy.Block,
            output.LogitSoftcapping is not null, bf16Head: true);
        long free = GpuEngine.DeviceMemory().Free - reserve - (long)(headroomGb * (1L << 30));
        // The plan's fixed part is held already (the trainer); what is free pays for the step.
        long stepBudget = free + memory.FixedBytes;
        int fit = memory.AnchorsWithin(stepBudget, maxPositions);
        int anchors = OptionValue(args, "--anchors") is not null ? Math.Min(IntOption(args, "--anchors", 128), fit) : Math.Min(fit, 512);
        Log($"memory:     trainer holds {trainerBytes / 1e9:F2} GB (plan {memory.FixedBytes / 1e9:F2}), engine loaded; {free / 1e9:F2} GB free past its {reserve / 1e9:F2} GB working reserve and {headroomGb} GB headroom: " +
            $"{fit} anchors a step fit in sequences of {maxPositions}, {anchors} taken ({memory.PerAnchorBytes / 1e6:F0} MB an anchor)");
        // The trainer's backend keeps freed blocks cached and knows nothing of the engine beside it: its share is what
        // it holds and the steps' budget, and it hands its cache back before the engine makes a sequence.
        gpu.CapBytes = gpu.AllocatedBytes + Math.Max(0, free);
        if (anchors < 8)
        {
            throw new CliException($"only {fit} anchors a step fit beside the model; free device memory, lower --max-positions or raise --gpu-memory");
        }

        var source = new BlockTapSource(engine, policy.Block, (h, rows) => trainer.Predict(h, rows));
        Log($"drafter:    {layers} layers, window {policy.Window}, block {policy.Block}, taps {string.Join(", ", policy.TapLayers)}, KV {kvFormat}, " +
            $"{trainer.Parameters.Sum(p => p.Var.Value.Length):N0} weights");

        // The held-out set: greedy replies to prompts that never enter the stream.
        var heldPrompts = Lines(heldPath).Select(l => l.Replace("\\n", "\n")).Take(heldCount).ToList();
        var heldOut = new List<BlockExample>();
        var heldRng = new Random(12345);
        foreach (var p in heldPrompts)
        {
            if (source.Greedy(Prompt(p), stop, maxTokens, heldRng) is { } s)
            {
                // Up to 48 anchors a reply, the same every time.
                var anchorsHeld = s.Take(48, source.TapWidth).Anchors;
                heldOut.Add(s.With(anchorsHeld));
            }
        }
        source.AnchorShare = DoubleOption(args, "--anchor-share", 0.25);
        Log($"held out:   {heldOut.Count} greedy replies, {heldOut.Sum(e => e.Anchors.Length)} anchors, {heldOut.Sum(e => e.Tokens.Length):N0} tokens");

        // The stream: conversations from the data (local files or a Hub dataset, read a row group at a time, in a
        // random order); a share of them answered by the model.
        List<string> files;
        try
        {
            files = DataFiles.Expand(dataInputs, n => Log($"dataset:    {n}"));
        }
        catch (HfDatasetException e)
        {
            throw new CliException(e.Message);
        }
        if (files.FirstOrDefault(f => !DataFiles.Exists(f)) is { } missing)
        {
            throw new CliException($"no data file at {missing}");
        }
        var sampler = new RecordSampler(files, new Random(rng.Next()));
        var held = new HashSet<string>(heldPrompts, StringComparer.Ordinal);
        long greedyTokens = 0, textTokens = 0, skipped = 0;
        BlockSequence? Produce(Random r)
        {
            gpu.Trim();
            while (sampler.Next() is { } record)
            {
                var messages = Conversation(record, skips);
                int u = messages?.FindIndex(m => m.Role == "user") ?? -1;
                if (messages is null || u < 0 || held.Contains(messages[u].Content))
                {
                    skipped++;
                    continue;
                }
                var prompt = Prompt(messages[u].Content);
                if (prompt.Length + policy.Block * 2 > maxPositions)
                {
                    continue;
                }
                bool greedy = greedyTokens < greedyShare * Math.Max(1, greedyTokens + textTokens) || u + 1 >= messages.Count || messages[u + 1].Role != "assistant";
                if (greedy)
                {
                    var s = source.Greedy(prompt, stop, Math.Min(maxTokens, maxPositions - prompt.Length), r);
                    if (s is not null)
                    {
                        greedyTokens += s.Tokens.Length;
                        return s;
                    }
                    continue;
                }
                var reply = tokenizer.EncodeToIds(messages[u + 1].Content).ToArray();
                int[] all = [.. prompt, .. reply];
                if (endOfTurn >= 0)
                {
                    all = [.. all, endOfTurn];
                }
                if (all.Length > maxPositions)
                {
                    all = all[..maxPositions];
                }
                if (source.Text(all, prompt.Length, r) is { } t)
                {
                    textTokens += t.Tokens.Length;
                    return t;
                }
            }
            return null;
        }

        var stream = new BlockStream((long)(DoubleOption(args, "--buffer-gb", 4) * (1L << 30)), source.TapWidth);
        var options = new BlockRunOptions
        {
            Tokens = tokens, Anchors = anchors, PerSequence = IntOption(args, "--per-sequence", 32),
            LearningRate = DoubleOption(args, "--lr", 3e-4), Warmup = IntOption(args, "--warmup", 200),
            EvalEvery = (long)DoubleOption(args, "--eval-every", 250_000), SaveEvery = IntOption(args, "--save-every", 1000),
        };
        Log($"training:   {tokens:N0} tokens, {100 * greedyShare:F0}% greedy replies, the rest the data's replies; {files.Count} files, " +
            $"{sampler.RowsKnown:N0} rows{(skips.Count > 0 ? $", sources holding {string.Join(", ", skips)} left out" : "")}");
        var run = new BlockDrafterRun(trainer, stream, Produce, heldOut, options, outDir, Log);
        run.Run(rng);
        Log($"data:       {sampler.GroupsRead} row groups read, {skipped:N0} records left out");
        Log($"done:       {stream.Tokens:N0} tokens made, {stream.Drawn:N0} anchors trained in {run.Step} steps, {stream.Dropped:N0} anchors dropped undrawn");
        if (HasOption(args, "--write"))
        {
            var report = Attach.BlockDrafterWeights(dir, trainer.Weights(), null);
            Log($"written:    {string.Join("; ", report.Notes)}");
        }
        return 0;
    }

    /// <summary>A record's turns: <c>messages</c> of role and content, or <c>conversations</c> of from and value
    /// (human, gpt). Null when it has neither, or its <c>source</c> holds one of <paramref name="skips"/>.</summary>
    private static List<(string Role, string Content)>? Conversation(string record, IReadOnlyList<string> skips)
    {
        using var doc = JsonDocument.Parse(record);
        var root = doc.RootElement;
        if (skips.Count > 0 && root.TryGetProperty("source", out var src) && src.ValueKind == JsonValueKind.String
            && skips.Any(k => src.GetString()!.Contains(k, StringComparison.OrdinalIgnoreCase)))
        {
            return null;
        }
        static string Text(JsonElement e, string name) => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
        if (root.TryGetProperty("messages", out var m) && m.ValueKind == JsonValueKind.Array)
        {
            return m.EnumerateArray().Select(x => (Text(x, "role"), Text(x, "content"))).ToList();
        }
        if (root.TryGetProperty("conversations", out var c) && c.ValueKind == JsonValueKind.Array)
        {
            return c.EnumerateArray().Select(x => Text(x, "from") switch
            {
                "human" or "user" => ("user", Text(x, "value")),
                "gpt" or "assistant" => ("assistant", Text(x, "value")),
                var other => (other, Text(x, "value")),
            }).ToList();
        }
        return null;
    }
}
