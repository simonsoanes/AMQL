using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// train-loop: a loop adapter trained over a frozen model (docs/loop-adapter-training.md). The command line is the
// contract that document writes ("The command line (contract for phase B)"); Studio's "Train loop adapter" stage builds
// it (src/Amql.Gui/Training/LoopAdapterModel.cs). The result is an adapter folder the inference side reads
// (Amql.Inference.LoopAdapter), so `generate --loop N`, `loop-check` and the server use it as they use an imported one.
internal static partial class Program
{
    private const int ExitLoopAborted = 3, ExitLoopPaused = 4;

    private static int TrainLoop(string[] args)
    {
        string container = Arg(args, 0) ?? throw new CliException("train-loop requires a container directory");
        string name = OptionValue(args, "--name") ?? throw new CliException("train-loop requires --name <name>");
        if (name.Length == 0 || name is "." or ".." || !name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.'))
        {
            throw new CliException($"--name {name}: letters, digits, '-', '_' and '.' only");
        }
        var dataGiven = RepeatedValues(args, "--data");
        if (dataGiven.Count == 0)
        {
            throw new CliException("train-loop requires --data <path> (repeatable)");
        }
        string run = OptionValue(args, "--run") ?? Path.Combine(container, "training", "loops", name);
        string output = OptionValue(args, "--out") ?? Path.Combine(LoopAdapter.FolderOf(container), name);
        bool resume = HasOption(args, "--resume");
        if (resume && !LoopCheckpoint.Exists(run))
        {
            throw new CliException($"--resume: {run} holds no checkpoint");
        }
        if (!resume && LoopCheckpoint.Exists(run))
        {
            throw new CliException($"{run} already holds a run: --resume continues it, or give another --run");
        }

        using var vindex = Vindex3Container.Open(container);
        using var store = vindex.CreateOperandStore();
        var plan = Planner.Plan(vindex, "target", store);
        int layers = plan.Layers.Count;

        // The bridge's shape: the range from 30% to 70% of the depth, a mixer before the last layer of each quarter of it.
        int start = IntOption(args, "--loop-start", (int)Math.Round(0.3 * layers, MidpointRounding.AwayFromZero));
        int end = IntOption(args, "--loop-end", (int)Math.Round(0.7 * layers, MidpointRounding.AwayFromZero));
        if (start < 0 || end <= start || end > layers)
        {
            throw new CliException($"a loop over layers {start} to {end - 1} of a model with {layers}");
        }
        string mixersText = OptionValue(args, "--mixers") ?? "";
        int[] mixers = mixersText.Equals("none", StringComparison.OrdinalIgnoreCase) ? []
            : mixersText.Length > 0 ? IntList(mixersText, "--mixers")
            : DefaultMixers(start, end);
        int slots = IntOption(args, "--slots", 7);
        var passes = IntList(OptionValue(args, "--passes") ?? "2,3", "--passes");
        if (passes.Length == 0 || passes.Any(p => p < 2 || p > slots + 1))
        {
            throw new CliException($"--passes {string.Join(",", passes)}: each 2 to {slots + 1} (the slots + 1)");
        }
        var shape = new LoopBridgeShape(start, end, plan.ResidualStreams, plan.HiddenSize, IntOption(args, "--entry-rank", 128),
            IntOption(args, "--mixer-rank", 128), mixers, slots, NormEps(plan));
        if (shape.Refusal() is { } refused)
        {
            throw new CliException($"train-loop: {refused}");
        }

        int seqLen = IntOption(args, "--seq", 2048);
        string tokenizerDir = ResolveTokenizerDir(container, args);
        var tokenizer = Tokenizer(tokenizerDir);
        var stopTokens = OptionValue(args, "--stop-tokens") is { } st
            ? st.Equals("none", StringComparison.OrdinalIgnoreCase) ? [] : IntList(st, "--stop-tokens")
            : EndTokens(tokenizerDir, tokenizer);
        var loss = new LoopLossOptions
        {
            KlWeight = DoubleOption(args, "--kl", 0.2), StopWeight = DoubleOption(args, "--stop", 0.15), TopK = IntOption(args, "--top-k", 128),
            FocalGamma = DoubleOption(args, "--focal", 0), StopTokens = stopTokens,
        };
        var options = new LoopTrainOptions
        {
            Passes = passes, Steps = IntOption(args, "--steps", 1000), Accumulate = IntOption(args, "--accumulate", 1),
            EvalEvery = IntOption(args, "--eval-every", 25), AbortStep = IntOption(args, "--abort-step", 75),
            AbortGain = DoubleOption(args, "--abort-gain", 0.01), Seed = IntOption(args, "--seed", 1), Loss = loss,
        };
        var rates = new LoopOptimizerOptions
        {
            LearningRate = DoubleOption(args, "--lr", 1e-4), WarmupSteps = IntOption(args, "--warmup", 15), MinRatio = DoubleOption(args, "--min-lr", 0.1),
        };
        if (options.Steps < 1 || options.Accumulate < 1 || options.EvalEvery < 1 || seqLen < 1 || loss.TopK < 1 || options.AbortStep < 0)
        {
            throw new CliException("--steps, --accumulate, --eval-every, --seq and --top-k are at least 1; --abort-step at least 0");
        }

        // The settings a resume must match (everything but the step count and where the adapter goes).
        var settings = new JsonObject
        {
            ["container"] = Path.GetFullPath(container), ["name"] = name, ["data"] = new JsonArray(dataGiven.Select(d => (JsonNode)d).ToArray()),
            ["holdout"] = OptionValue(args, "--holdout"), ["holdout_rows"] = IntOption(args, "--holdout-rows", 64),
            ["start"] = start, ["end"] = end, ["entry_rank"] = shape.EntryRank, ["mixer_rank"] = shape.MixerRank,
            ["mixers"] = new JsonArray(mixers.Select(m => (JsonNode)m).ToArray()), ["slots"] = slots,
            ["passes"] = new JsonArray(passes.Select(p => (JsonNode)p).ToArray()), ["seq"] = seqLen, ["accumulate"] = options.Accumulate,
            ["lr"] = rates.LearningRate, ["warmup"] = rates.WarmupSteps, ["min_lr"] = rates.MinRatio, ["kl"] = loss.KlWeight,
            ["stop"] = loss.StopWeight, ["top_k"] = loss.TopK, ["focal"] = loss.FocalGamma,
            ["stop_tokens"] = new JsonArray(stopTokens.Select(t => (JsonNode)t).ToArray()), ["seed"] = options.Seed,
        };
        if (resume)
        {
            var saved = LoopCheckpoint.Settings(run);
            var differ = settings.Where(kv => !JsonNode.DeepEquals(kv.Value, saved[kv.Key])).Select(kv => kv.Key).ToList();
            if (differ.Count > 0)
            {
                throw new CliException($"--resume: the run was started with other {string.Join(", ", differ)}");
            }
        }

        // The data, as `train` reads it; the held-out rows from --holdout, else the last of the data.
        var sequences = new List<TrainSequence>();
        foreach (string path in ExpandData(dataGiven))
        {
            sequences.AddRange(ReadTrainSequences(path, tokenizer, seqLen, null, out string summary));
            Console.WriteLine($"data:      {DataFiles.Name(path)}: {summary}");
        }
        List<TrainSequence> train, held;
        if (OptionValue(args, "--holdout") is { } holdoutPath)
        {
            train = sequences;
            held = ExpandData([holdoutPath]).SelectMany(p => ReadTrainSequences(p, tokenizer, seqLen, null, out _)).ToList();
        }
        else
        {
            int h = Math.Min(IntOption(args, "--holdout-rows", 64), Math.Max(0, sequences.Count - 1));
            train = sequences.Take(sequences.Count - h).ToList();
            held = sequences.Skip(sequences.Count - h).ToList();
        }
        train = train.Where(s => s.TargetCount > 0).ToList();
        held = held.Where(s => s.TargetCount > 0).ToList();
        if (train.Count == 0)
        {
            throw new CliException("train-loop: no training sequence has a token to learn");
        }

        IBackend backend = s_forcedCpu
            ? new CpuBackend(Math.Max(1, ComputeBudget.Cores / 2))
            : CudaBackend.TryCreate(out string? why) ?? throw new CliException($"train-loop runs on the GPU ({why}); --cpu runs it on the CPU");
        using var _backend = backend;
        int maxSeq = Math.Min(seqLen, train.Concat(held).Max(s => s.Tokens.Length));
        Directory.CreateDirectory(run);
        // On the GPU the anchors come from the inference engine, which then goes: the trainer loads only the layers from
        // the range's start up and the head (TrainableModel's loadFrom), so the layers below never take training memory.
        bool engineAnchors = backend is CudaBackend && !HasOption(args, "--trainer-anchors");
        string trainAnchors = Path.Combine(run, "cache", "train.f32"), heldAnchors = Path.Combine(run, "cache", "held.f32");
        if (engineAnchors)
        {
            var clock = Stopwatch.StartNew();
            using (var session = new DecodeSession(plan, store))
            {
                var engine = session.DeviceEngine() ?? throw new CliException($"train-loop: the anchors need the GPU engine ({session.GpuRefusal}); " +
                    "--trainer-anchors makes them with the trainer instead");
                LoopEngine.WriteAnchors(engine, shape, seqLen, (train, trainAnchors), (held, heldAnchors));
            }
            Console.WriteLine($"anchors:   {train.Count + held.Count} sequences read by the inference engine to layer {start}, {clock.Elapsed.TotalSeconds:F1} s");
        }
        // --stream: the frozen layers in the trainer's tiered store (device, host RAM, the run's disk store), each made
        // resident for its forward and its recomputed backward (ParameterStream); otherwise all resident.
        bool streamed = StreamRequested(["train-loop", .. args]);
        TrainableModel model;
        try
        {
            model = new TrainableModel(plan, store, backend, TrainSelection.From(["^$"], []), maxSeq, null, false, Nvfp4NativeSettings.Default,
                streamed: streamed, loadFrom: engineAnchors ? start : 0);
        }
        catch (OutOfMemoryException e) when (backend is CudaBackend)
        {
            throw new CliException($"train-loop: the frozen weights of layers {(engineAnchors ? start : 0)} to {layers - 1} and the head do not fit " +
                $"on the GPU: {e.Message}. --stream keeps them in host memory and on disk, a layer at a time on the device");
        }
        using var _model = model;
        using var stream = streamed ? new ParameterStream(model, StreamOptionsFrom(["train-loop", .. args], run, backend), new TrainOptions()) : null;
        if (backend is CudaBackend residentGpu)
        {
            Console.WriteLine($"memory:    frozen weights {(stream is null ? residentGpu.AllocatedBytes : stream.DeviceBytes) / 1e9:F2} GB on the device" +
                (stream is null ? "" : $" ({stream.HostBytes / 1e9:F2} GB in host memory, {stream.DiskBytes / 1e9:F2} GB on disk, streamed)"));
        }
        if (LoopForward.Refusal(model, shape) is { } cannot)
        {
            throw new CliException($"train-loop: {cannot}");
        }

        var status = new LoopStatus(Path.Combine(run, "loop_training.json"), options.Steps);
        var log = Path.Combine(run, "loop_training.log");
        void Say(string line)
        {
            Console.WriteLine(line);
            File.AppendAllText(log, line + Environment.NewLine);
        }
        try
        {
            Say($"train-loop: layers {start} to {end - 1} of {layers}, mixers before {(mixers.Length == 0 ? "none" : string.Join(", ", mixers))}, " +
                $"ranks {shape.EntryRank}/{shape.MixerRank}, {slots} slots, passes {string.Join(",", passes)}, {options.Steps} steps on {backend.Describe()}, " +
                $"stop tokens {(stopTokens.Length == 0 ? "none (no stop hazard: --stop-tokens names them)" : string.Join(",", stopTokens))}");
            var sw = Stopwatch.StartNew();
            using var trainCache = LoopBoundaryCache.Build(model, shape, train, seqLen, loss, trainAnchors, anchorsWritten: engineAnchors);
            using var heldCache = held.Count > 0 ? LoopBoundaryCache.Build(model, shape, held, seqLen, loss, heldAnchors, anchorsWritten: engineAnchors) : null;
            Say($"cache:     {trainCache.Count} sequences ({trainCache.Tokens:N0} learned tokens), {heldCache?.Count ?? 0} held out " +
                $"({heldCache?.Tokens ?? 0:N0}), {sw.Elapsed.TotalSeconds:F1} s");

            using var bridge = LoopBridge.Create(backend, shape, options.Seed);
            using var optimizer = new LoopOptimizer(bridge, rates);
            if (resume)
            {
                status.Load();
                Say($"resume:    from step {LoopCheckpoint.Restore(run, bridge, optimizer)}");
            }
            var trainer = new LoopTrainer(model, bridge, optimizer, trainCache, heldCache, options);
            if (backend is CudaBackend probeGpu)
            {
                // The heaviest step first: a run that cannot take it stops here, with the sizes, before any hour is spent.
                probeGpu.ResetPeak();
                try
                {
                    trainer.Probe();
                }
                catch (OutOfMemoryException e)
                {
                    throw new CliException($"train-loop: a step of {trainCache.Batches.Max(b => b.Ids.Length)} tokens at {passes.Max()} passes does not fit " +
                        $"beside the frozen weights: {e.Message}. A shorter --seq, fewer --passes" + (stream is null ? " or --stream" : " or a smaller --stream-vram") + " needs less");
                }
                Say($"memory:    the heaviest step ({trainCache.Batches.Max(b => b.Ids.Length)} tokens at {passes.Max()} passes) peaked at " +
                    $"{probeGpu.PeakBytes / 1e9:F2} GB held by training; {probeGpu.DeviceMemory().DeviceUsed / 1e9:F2} GB of the card in use by all");
            }
            if (!resume)
            {
                Report(trainer, status, Say);       // step 0: every pass count is the model
            }
            var clock = Stopwatch.StartNew();
            int firstStep = trainer.Step;
            while (trainer.Step < options.Steps)
            {
                var r = trainer.TrainStep();
                Say($"step {r.Step}/{options.Steps}: loss {r.Loss:F4} (ce {r.Ce:F4}, kl {r.Kl:F4}, stop {r.Stop:F4}) at {r.Passes} passes, " +
                    $"norms {string.Join(" ", r.Norms.OrderBy(kv => kv.Key).Select(kv => $"{kv.Key.ToString().ToLowerInvariant()} {kv.Value:G3}"))}, " +
                    $"{clock.Elapsed.TotalSeconds / Math.Max(1, r.Step - firstStep):F2} s a step");
                status.Step = r.Step;
                bool report = r.Step % options.EvalEvery == 0 || r.Step == options.AbortStep || r.Step == options.Steps;
                if (report && Report(trainer, status, Say) is { } h && trainer.Aborts(h))
                {
                    LoopCheckpoint.Save(run, bridge, optimizer, settings);
                    status.Write("aborted", $"the gain at 2 passes was {h.Gain2:F4} nats a token at step {h.Step}, under --abort-gain " +
                        $"{options.AbortGain.ToString(CultureInfo.InvariantCulture)}: nothing written to {output}; the bridge stays in {run}");
                    Say($"aborted:   {status.Message}");
                    return ExitLoopAborted;
                }
                if (report)
                {
                    LoopCheckpoint.Save(run, bridge, optimizer, settings);
                }
                if (s_maxMinutes is double limit && limit > 0 && sw.Elapsed.TotalMinutes >= limit && trainer.Step < options.Steps)
                {
                    LoopCheckpoint.Save(run, bridge, optimizer, settings);
                    status.Write("paused", $"paused at step {trainer.Step} at the time limit; --resume continues it");
                    Say($"paused:    {status.Message}");
                    return ExitLoopPaused;
                }
            }
            LoopCheckpoint.Save(run, bridge, optimizer, settings);
            LoopAdapterFile.Adapter(bridge, name, "amql-cli train-loop", options.TrainedPasses, options.TrainedPasses).Save(output);
            status.Adapter = Path.GetFullPath(output);
            status.Write("finished", null);
            Say($"adapter:   {output} ({bridge.Count:N0} values, {bridge.Parameters.Count} tensors); `generate --loop {options.TrainedPasses}` or " +
                $"`loop-check {container} --passes 1,2,3 --rows <rows.jsonl>` uses it");
            if (HasOption(args, "--check") && held.Count > 0)
            {
                var last = trainer.HeldOut()!;
                string where = "inference runtime";
                double[] served;
                if (backend is CudaBackend gpu)
                {
                    // The frozen weights leave the card first (the bridge and caches are small): the engine loads its own.
                    stream?.Dispose();
                    model.Dispose();
                    gpu.Trim();
                    using var session = new DecodeSession(plan, store);
                    var engine = session.DeviceEngine() ?? throw new CliException($"train-loop --check: no GPU engine ({session.GpuRefusal})");
                    served = LoopEngine.Losses(engine, LoopAdapter.Load(output), held, seqLen);
                    where = "GPU inference engine";
                }
                else
                {
                    served = ServedLosses(plan, store, LoopAdapter.Load(output), held, seqLen);
                }
                Say($"check:     the written adapter through the {where} on the held-out rows: 1 pass {served[0]:F4} " +
                    $"(trained {last.Nll1:F4}), 2 passes {served[1]:F4} ({last.Nll2:F4}), 3 passes {served[2]:F4} ({last.Nll3:F4})");
            }
            return ExitOk;
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            status.Write("failed", e.Message);
            throw;
        }
    }

    /// <summary>Held-out losses into the status file and the log; null without held-out rows.</summary>
    private static LoopHeldOut? Report(LoopTrainer trainer, LoopStatus status, Action<string> say)
    {
        if (trainer.HeldOut() is not { } h)
        {
            status.Write("running", null);
            return null;
        }
        status.Add(h);
        status.Write("running", null);
        say($"held-out:  step {h.Step}: 1 pass {h.Nll1:F4}, 2 passes {h.Nll2:F4} ({-h.Gain2:+0.0000;-0.0000}), " +
            $"3 passes {h.Nll3:F4} ({-h.Gain3:+0.0000;-0.0000}) nats a token over {h.Tokens:N0} tokens");
        return h;
    }

    /// <summary>
    /// The held-out rows' mean cross-entropy at 1, 2 and 3 passes as the inference side computes it: the adapter as read
    /// from its folder, unrolled into the plan (<see cref="LoopAdapter.Unroll"/>) and run by <see cref="GenericRuntime"/>
    /// on the host, scored on the tokens the trainer scores (<see cref="Trainer.BatchOf"/>). Slow on a large model.
    /// </summary>
    private static double[] ServedLosses(ComponentOpPlan plan, OperandStore store, LoopAdapter adapter, List<TrainSequence> held, int seqLen)
    {
        var losses = new double[3];
        for (int p = 1; p <= 3; p++)
        {
            var unrolled = p == 1 ? plan : adapter.Unroll(plan, p);
            double sum = 0;
            long count = 0;
            foreach (var s in held)
            {
                int n = Math.Min(seqLen, s.Tokens.Length - 1);
                var runtime = new GenericRuntime(unrolled, store);
                var positions = Enumerable.Range(0, n).ToArray();
                var hidden = runtime.Embed(s.Tokens.AsSpan(0, n));
                for (int l = 0; l < unrolled.Layers.Count; l++)
                {
                    hidden = runtime.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
                }
                var logits = runtime.FinalNormAndHead(hidden);
                for (int t = 0; t < n; t++)
                {
                    if (!s.Learn[t + 1])
                    {
                        continue;
                    }
                    var row = logits.Row(t);
                    double max = double.NegativeInfinity, z = 0;
                    foreach (float v in row)
                    {
                        max = Math.Max(max, v);
                    }
                    foreach (float v in row)
                    {
                        z += Math.Exp(v - max);
                    }
                    sum += Math.Log(z) + max - row[s.Tokens[t + 1]];
                    count++;
                }
            }
            losses[p - 1] = sum / Math.Max(1, count);
        }
        return losses;
    }

    /// <summary>A mixer before the last layer of each quarter of [start, end), without repeats.</summary>
    internal static int[] DefaultMixers(int start, int end)
    {
        int n = end - start;
        return Enumerable.Range(1, 4).Select(k => start + Math.Max(1, (int)Math.Ceiling(n * k / 4.0)) - 1).Distinct().ToArray();
    }

    private static int[] IntList(string text, string option)
    {
        try
        {
            return text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(t => int.Parse(t, NumberStyles.Integer, CultureInfo.InvariantCulture)).ToArray();
        }
        catch (FormatException)
        {
            throw new CliException($"{option} {text}: whole numbers separated by commas");
        }
    }

    /// <summary>The stop hazard's tokens by default: every end token generation_config.json names, else the model's config
    /// (top level or its text part), with tokenizer_config.json's end token (a chat turn's end) added.</summary>
    private static int[] EndTokens(string tokenizerDir, HfTokenizer tokenizer)
    {
        var found = new List<int>();
        string tokenizerConfig = Path.Combine(tokenizerDir, "tokenizer_config.json");
        if (File.Exists(tokenizerConfig) && JsonNode.Parse(File.ReadAllText(tokenizerConfig))?["eos_token"] is JsonValue eos
            && eos.TryGetValue(out string? text) && tokenizer.AddedTokenId(text) is { } id)
        {
            found.Add(id);
        }
        return ConfigEndTokens(tokenizerDir).Concat(found).Distinct().ToArray();
    }

    private static int[] ConfigEndTokens(string tokenizerDir)
    {
        static int[] Read(JsonNode? node) => node switch
        {
            JsonArray a => a.Select(n => (int)n!).Distinct().ToArray(),
            JsonValue v => [(int)v],
            _ => [],
        };
        foreach (string file in new[] { "generation_config.json", "config.json", "source_config.json" })
        {
            string path = Path.Combine(tokenizerDir, file);
            if (!File.Exists(path))
            {
                continue;
            }
            var root = JsonNode.Parse(File.ReadAllText(path));
            if (Read(root?["eos_token_id"]) is { Length: > 0 } ids)
            {
                return ids;
            }
            if (Read(root?["text_config"]?["eos_token_id"]) is { Length: > 0 } text)
            {
                return text;
            }
        }
        return [];
    }

    /// <summary>The epsilon of the model's own per-stream norms, which the bridge's match (the served adapter uses the
    /// epsilon it is written with).</summary>
    private static double NormEps(ComponentOpPlan plan) =>
        plan.FinalMixer?.Eps ?? plan.FinalNorm?.Eps ?? 1e-6;

    /// <summary>The run's <c>loop_training.json</c> (the contract's form), rewritten at every report and at the end.</summary>
    private sealed class LoopStatus(string path, int steps)
    {
        private readonly List<LoopHeldOut> _held = new();

        public int Step { get; set; }
        public string? Message { get; private set; }
        public string? Adapter { get; set; }

        public void Add(LoopHeldOut h)
        {
            _held.RemoveAll(x => x.Step == h.Step);
            _held.Add(h);
        }

        /// <summary>The reports a run before a resume wrote.</summary>
        public void Load()
        {
            if (!File.Exists(path))
            {
                return;
            }
            var o = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
            foreach (var r in o["heldOut"]?.AsArray().OfType<JsonObject>() ?? [])
            {
                _held.Add(new LoopHeldOut(r["step"]!.GetValue<int>(), r["nll1"]!.GetValue<double>(), r["nll2"]!.GetValue<double>(),
                    r["nll3"]!.GetValue<double>(), r["tokens"]?.GetValue<long>() ?? 0));
            }
            Step = o["step"]?.GetValue<int>() ?? 0;
        }

        public void Write(string state, string? message)
        {
            Message = message;
            var o = new JsonObject
            {
                ["state"] = state, ["step"] = Step, ["steps"] = steps, ["message"] = message,
                ["heldOut"] = new JsonArray(_held.Select(h => (JsonNode)new JsonObject
                {
                    ["step"] = h.Step, ["nll1"] = h.Nll1, ["nll2"] = h.Nll2, ["nll3"] = h.Nll3, ["tokens"] = h.Tokens,
                }).ToArray()),
                ["adapter"] = Adapter,
            };
            string fresh = path + ".new";
            File.WriteAllText(fresh, o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            File.Move(fresh, path, overwrite: true);
        }
    }
}
