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
        string verb = Arg(args, 0) ?? throw new CliException("drafter requires a verb: train, score, measure, replies");
        return verb switch
        {
            "train" => DrafterTrain(args[1..]),
            "score" => DrafterScore(args[1..]),
            "measure" => DrafterMeasure(args[1..]),
            "replies" => DrafterReplies(args[1..]),
            _ => throw new CliException($"unknown drafter verb '{verb}': train, score, measure, replies"),
        };
    }

    /// <summary>The conversations drafter train reads when given no --data (<see cref="DrafterJob.DefaultData"/>).</summary>
    internal const string DefaultDrafterData = DrafterJob.DefaultData;
    internal static readonly string[] DefaultDrafterSkips = DrafterJob.DefaultSkips;

    /// <summary>A container's chat prompt for a first user turn, its stop tokens, tokenizer and end-of-turn token.</summary>
    internal static (Func<string, int[]> Prompt, IReadOnlySet<int> Stop, Amql.Hf.HfTokenizer Tokenizer, int EndOfTurn) DrafterPrompter(string dir, bool thinking = false)
    {
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        return (user => PromptIds(template, tokenizer, [], user, thinking, null), stop, tokenizer, stop.Count > 0 ? stop.Min() : -1);
    }

    /// <summary>drafter train's options from its command line.</summary>
    private static DrafterJobOptions DrafterOptions(string[] args)
    {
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
        return new DrafterJobOptions
        {
            Data = dataInputs, Skips = skips,
            Tokens = (long)DoubleOption(args, "--tokens", 5e6), GreedyShare = DoubleOption(args, "--greedy-share", 0.25),
            MaxTokens = IntOption(args, "--max-tokens", 768), MaxPositions = IntOption(args, "--max-positions", 4096), Held = IntOption(args, "--held", 32),
            Weighting = DrafterWeighting(OptionValue(args, "--weighting") ?? "decay"), DpaceAlpha = DoubleOption(args, "--dpace-alpha", 0.5),
            TokenLoss = DrafterTokenLoss(OptionValue(args, "--token-loss") ?? "ce"), LkEta = DoubleOption(args, "--lk-eta", 3.0),
            SelectorStopGradient = HasOption(args, "--selector-stop-gradient"),
            Taps = (OptionValue(args, "--taps") ?? "whole").ToLowerInvariant() switch
            {
                "whole" => BlockTapMode.Whole,
                "exact" => BlockTapMode.Exact,
                "serving" => BlockTapMode.Serving,
                var other => throw new CliException($"unknown taps '{other}': whole, exact or serving"),
            },
            Anchors = OptionValue(args, "--anchors") is not null ? IntOption(args, "--anchors", 128) : null,
            AnchorShare = DoubleOption(args, "--anchor-share", 0.25), PerSequence = IntOption(args, "--per-sequence", 32),
            LearningRate = DoubleOption(args, "--lr", 3e-4), Warmup = IntOption(args, "--warmup", 200),
            ScheduleTokens = (long)DoubleOption(args, "--schedule-tokens", 0), ConstantRate = HasOption(args, "--constant-lr"),
            SelectorWeight = DoubleOption(args, "--selector-weight", 1.0), SelectorWarmup = DoubleOption(args, "--selector-warmup", 0.0005),
            SelectorRamp = DoubleOption(args, "--selector-ramp", 0.0005),
            EvalEvery = (long)DoubleOption(args, "--eval-every", 250_000), SaveEvery = IntOption(args, "--save-every", 1000),
            BufferGb = DoubleOption(args, "--buffer-gb", 4), TrainMemoryGb = DoubleOption(args, "--train-memory-gb", 8),
            HeadroomGb = DoubleOption(args, "--headroom-gb", 1.5), Seed = IntOption(args, "--seed", 1),
            Temperature = DoubleOption(args, "--temperature", 0) is var t and >= 0 and <= 10 ? t : throw new CliException("--temperature is from 0 to 10"),
            AllRows = HasOption(args, "--all-rows"), OwnTargets = HasOption(args, "--own-targets"), FusedAttention = HasOption(args, "--fused-attention"),
            HeadInt8Rows = (OptionValue(args, "--head") ?? "stored").ToLowerInvariant() switch
            {
                "stored" => false,
                "int8" => true,
                var h => throw new CliException($"--head {h}: stored or int8"),
            },
            KeepAtAnchors = (OptionValue(args, "--keep-at-anchors") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(v => long.TryParse(v.Replace("_", ""), out long a) && a > 0 ? a : throw new CliException($"--keep-at-anchors: {v} is not a positive count"))
                .ToList(),
            Accumulate = IntOption(args, "--accumulate", 1) is var k and >= 1 and <= 4096 ? k : throw new CliException("--accumulate is from 1 to 4096"),
            SequencesAStep = IntOption(args, "--sequences-a-step", 0) is var sq and >= 0 and <= 4096 ? sq : throw new CliException("--sequences-a-step is from 0 to 4096"),
            ContextOnce = HasOption(args, "--context-once") && IntOption(args, "--sequences-a-step", 0) > 0
                ? throw new CliException("--context-once draws across sequences; --sequences-a-step takes whole ones: not both")
                : HasOption(args, "--context-once"),
            Optimizer = DrafterJob.OptimizerFor(OptionValue(args, "--optimizer"),
                    HasOption(args, "--resume") && OptionValue(args, "--out") is { } resumeDir ? Path.Combine(resumeDir, "state") : null)
                ?? throw new CliException($"--optimizer {OptionValue(args, "--optimizer")}: rowan or adamw"),
            RowanTrust = DoubleOption(args, "--rowan-trust", 0.01) is var tr and >= 0 && double.IsFinite(tr) ? tr : throw new CliException("--rowan-trust is 0 (no cap) or more"),
            Beta1 = DoubleOption(args, "--beta1", 0.9) is var b1 and >= 0 and < 1 ? b1 : throw new CliException("--beta1 is from 0 to below 1"),
            Beta2 = DoubleOption(args, "--beta2", 0.95) is var b2 and >= 0 and < 1 ? b2 : throw new CliException("--beta2 is from 0 to below 1"),
            Decay = DoubleOption(args, "--decay", 7.0) is var dc and > 0 and <= 1000 ? dc : throw new CliException("--decay is above 0"),
        };
    }

    internal static BlockWeighting DrafterWeighting(string name) => name.ToLowerInvariant() switch
    {
        "decay" => BlockWeighting.Decay,
        "dpace" => BlockWeighting.Dpace,
        "dpace-cumulative" => BlockWeighting.DpaceCumulative,
        "dpace-continuation" => BlockWeighting.DpaceContinuation,
        var other => throw new CliException($"unknown weighting '{other}': decay, dpace, dpace-cumulative or dpace-continuation"),
    };

    internal static BlockTokenLoss DrafterTokenLoss(string name) => name.ToLowerInvariant() switch
    {
        "ce" => BlockTokenLoss.CrossEntropy,
        "kl" => BlockTokenLoss.Kl,
        "tv" => BlockTokenLoss.Tv,
        "lk" => BlockTokenLoss.Lk,
        "lk-alpha" => BlockTokenLoss.LkAlpha,
        "renyi" => BlockTokenLoss.Renyi,
        var other => throw new CliException($"unknown token loss '{other}': ce, kl, tv, lk, lk-alpha or renyi"),
    };

    // drafter train <container> --held-out <prompts.txt> --out <dir> [--data <file|hf://datasets/owner/name>]... [--skip-source <text>]...
    //   [--held-out-replies <replies.jsonl>] (the held-out prompts' greedy replies from amql-server drafter-replies --held-out-only, tapped in place of decoding them)
    //   [--tokens 5000000] [--greedy-share 0.25] [--max-tokens 768] [--max-positions 4096] [--held 32]
    //   [--anchors N] [--anchor-share 0.25] [--per-sequence 32] [--sequences-a-step 0 (whole sequences a step, every anchor --anchor-share kept, --anchors at a time; trains poorly: too few sequences a step)] [--context-once (the default draw across sequences, each drawn sequence's context made once)] [--optimizer rowan|adamw (Rowan by default; --resume keeps the state's)] [--rowan-trust 0.01] [--precision f32|bf16] [--tf32] [--fused-attention] [--head stored|int8 (a diagnostic: the trainer's head rounded to int8 rows, as the engine holds it)] [--keep-at-anchors N,N,...] [--card-limit-gb 27 [--min-host-gb 24] (refuse to start beside another AMQL process or past the limit; pause past it or under 8 GiB free on the host)] [--extend (with --resume: a finished run carries on its counts and place in the data to a larger --tokens)] [--compare-bf16 N [--compare-steps 60] [--compare-mode bf16|fused]] (BF16, or the fused block attention, against the f32 gathered form on N sequences made once) [--lr 3e-4] [--warmup 200] [--schedule-tokens N] [--constant-lr]
    //   [--accumulate 1] (pieces of --anchors a step: one optimiser step over them all) [--beta1 0.9] [--beta2 0.95]
    //   [--temperature 0] (the model's replies in the stream sampled at it; the held-out set stays greedy)
    //   [--all-rows] (train every row of a text's anchor, not only those up to the model's first disagreement)
    //   [--own-targets] (a text's targets its own tokens, not the model's top token after each prefix)
    //   [--decay 7] (row j weighed exp(-(j-1)/decay)) [--until HH:mm] [--stop-file <path>] (pause there at a step boundary)
    //   [--weighting decay|dpace|dpace-cumulative|dpace-continuation] [--dpace-alpha 0.5] [--token-loss ce|kl|tv|lk|lk-alpha|renyi] [--lk-eta 3]
    //   [--selector-weight 1] [--selector-warmup 0.0005] [--selector-ramp 0.0005] [--selector-stop-gradient] (a drafter with a path selector)
    //   [--taps whole|exact|serving] (training's taps: one prompt pass of the whole sequence; the same with f32 products; or as serving makes them)
    //   [--eval-every 250000] [--save-every 1000] [--buffer-gb 4] [--train-memory-gb 8] [--headroom-gb 1.5] [--seed 1] [--resume] [--write]
    //   [--write-only] (with --resume: the state's weights into the container, nothing else)
    //   [--score [--score-long 3000,7000] [--score-taps [--score-exact]]] (the held-out set through the engine and the trainer, compared: the container must hold the trainer's weights)
    //   (the global --gpu-memory caps the process: the model, the trainer and the steps together)
    private static int DrafterTrain(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("drafter train requires a container directory");
        var o = DrafterOptions(args);
        string heldPath = OptionValue(args, "--held-out") ?? throw new CliException("drafter train requires --held-out <prompts.txt>");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("drafter train requires --out <dir>");
        var rng = new Random(o.Seed);
        Directory.CreateDirectory(outDir);
        void Log(string line)
        {
            Console.WriteLine(line);
            File.AppendAllText(Path.Combine(outDir, "log.txt"), $"{DateTime.Now:HH:mm:ss} {line}\n");
        }
        var (prompt, stop, _, _) = DrafterPrompter(dir);

        // The trainer first, so the engine is sized to what the cap leaves beside it.
        // --card-limit-gb: refuse a run that would not fit beside what the card and the host hold already, then watch
        // both for the run's life (DrafterMemoryGuard). Off unless given.
        DrafterMemoryGuard? guard = null;
        if (OptionValue(args, "--card-limit-gb") is not null)
        {
            double limit = DoubleOption(args, "--card-limit-gb", 27), minHost = DoubleOption(args, "--min-host-gb", 24);
            DrafterMemoryGuard.CheckBeforeLoad(limit, minHost, Log);
            guard = new DrafterMemoryGuard(limit, hostFloorGb: 8, Log);   // nothing may page: stop well before the host runs out
        }
        using var _guard = guard;
        var gpu = CudaBackend.TryCreate(out string? why) ?? throw new CliException($"drafter train runs on the GPU ({why})");
        using var _g = gpu;
        gpu.CapBytes = ComputeBudget.GpuMemoryBytes is > 0 and var cap ? cap : null;
        // --precision bf16: the trainer's products on the tensor cores in BF16 with f32 accumulation, its tape's
        // activations held as BF16 (the full trainer's switch); the weights, gradients and optimiser stay f32.
        // --tf32: the f32 products on the tensor cores as TF32.
        gpu.Bf16 = (OptionValue(args, "--precision") ?? "f32") switch
        {
            "f32" => false,
            "bf16" => true,
            var other => throw new CliException($"--precision {other}: f32 or bf16"),
        };
        gpu.Tf32 = HasOption(args, "--tf32");
        using var parts = DrafterJob.OpenTrainer(dir, gpu, o);
        var trainer = parts.Trainer;
        var policy = parts.Policy;
        if (HasOption(args, "--resume") && File.Exists(Path.Combine(outDir, "state", "drafter-state.bin")))
        {
            trainer.LoadState(Path.Combine(outDir, "state"));
            Log($"resumed:    step {trainer.Steps}");
        }
        trainer.PrepareOptimizer();
        if (o.HeadInt8Rows)
        {
            Log("head:       rounded to int8 rows with a scale a row, as the engine holds it (--head int8: a diagnostic)");
        }
        if (trainer.FusedAttention)
        {
            Log("attention:  fused block attention (read in place, a log-sum-exp a row and head; the memory plan sized for it)");
        }
        if (o.SelectorWeight > 0 && trainer.SelectorTopKPath() is { } topK)
        {
            Log($"selector:   top-k on {topK}");
        }
        if (trainer.RowanExempt.Count > 0)
        {
            Log($"optimiser:  Rowan, with AdamW for {string.Join(", ", trainer.RowanExempt)} (an all-zero row when the optimiser was prepared)");
        }
        if (HasOption(args, "--write-only"))
        {
            // The trainer's weights (from --resume) into the container, and nothing else: for scoring them on the engine.
            var written = Attach.BlockDrafterWeights(dir, trainer.Weights(), null);
            Log($"written:    step {trainer.Steps}: {string.Join("; ", written.Notes)}");
            return 0;
        }
        long trainerBytes = gpu.AllocatedBytes;

        // The engine, keeping room for the steps beside it: the reserve it is told of keeps expert stacks and the dense
        // BF16 cache from filling what the cap leaves, and its own working reserve (long prefills' scratch) is kept
        // apart from what the steps may use.
        long reserve = DeviceBudget.Cap is { } capNow ? DeviceBudget.WorkingReserve(capNow) : 2L << 30;
        Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", ((reserve + o.TrainMemoryGb * (1L << 30)) / (double)(1L << 30)).ToString(System.Globalization.CultureInfo.InvariantCulture));
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        long free = GpuEngine.DeviceMemory().Free - reserve - (long)(o.HeadroomGb * (1L << 30));
        // The plan's fixed part is held already (the trainer); what is free pays for the step.
        var (fit, anchors) = DrafterJob.Anchors(parts, free + parts.Memory.FixedBytes, o);
        Log($"memory:     trainer holds {trainerBytes / 1e9:F2} GB (plan {parts.Memory.FixedBytes / 1e9:F2}), engine loaded; {free / 1e9:F2} GB free past its {reserve / 1e9:F2} GB working reserve and {o.HeadroomGb} GB headroom: " +
            $"{fit} anchors a step fit in sequences of {o.MaxPositions}, {anchors} taken ({parts.Memory.PerAnchorBytes / 1e6:F0} MB an anchor)");
        // The trainer's backend keeps freed blocks cached and knows nothing of the engine beside it: its share is what
        // it holds and the steps' budget, and it hands its cache back before the engine makes a sequence.
        gpu.CapBytes = gpu.AllocatedBytes + Math.Max(0, free);
        if (anchors < 8)
        {
            throw new CliException($"only {fit} anchors a step fit beside the model; free device memory, lower --max-positions or raise --gpu-memory");
        }

        var source = new BlockTapSource(engine, policy.Block, (h, rows) => trainer.Predict(h, rows))
        {
            // The distributional losses score rows against the model's distribution: every sequence keeps its hidden rows.
            KeepHidden = o.TokenLoss != BlockTokenLoss.CrossEntropy,
            Mode = o.Taps,
        };
        Log($"drafter:    {parts.Describe()}; taps from {o.Taps.ToString().ToLowerInvariant()}");

        // The held-out set: greedy replies to prompts that never enter the stream.
        var heldPrompts = Lines(heldPath).Select(l => l.Replace("\\n", "\n")).Take(o.Held).ToList();
        // Kept by the run's folder, so a resume taps the same replies again in place of decoding them.
        // --held-out-replies: greedy replies the inference pipeline made (amql-server drafter-replies --held-out-only).
        var heldOut = OptionValue(args, "--held-out-replies") is { } madeHeld
            ? DrafterJob.HeldOutFromReplies(source, madeHeld, heldPrompts, prompt, o.MaxTokens, log: Log)
            : DrafterJob.HeldOut(source, heldPrompts, prompt, stop, o.MaxTokens, cache: Path.Combine(outDir, "held-out-replies.json"),
                modelKey: DrafterJob.ModelKey(dir), log: Log);
        source.AnchorShare = o.AnchorShare;
        Log($"held out:   {heldOut.Count} greedy replies, {heldOut.Sum(e => e.Anchors.Length)} anchors, {heldOut.Sum(e => e.Tokens.Length):N0} tokens");
        if (HasOption(args, "--score"))
        {
            gpu.Trim();
            if (HasOption(args, "--study") && HasOption(args, "--study-ridge"))
            {
                return DrafterRidge(args, gpu, parts, o, source, heldOut, heldPrompts, dir, outDir, Log);
            }
            if (HasOption(args, "--study"))
            {
                return DrafterStudy(dir, args, engine, parts, o, source, heldOut, heldPrompts, anchors, outDir, Log);
            }
            // Anchors far into a sequence (the held-out replies are short): greedy replies to the held-out
            // conversations run together, cut to lengths past the window and past the ring's first move.
            if (OptionValue(args, "--score-long") is { } longs)
            {
                var joined = heldOut.SelectMany(e => e.Tokens).ToArray();
                var longRng = new Random(54321);
                foreach (int length in longs.Split(',').Select(int.Parse))
                {
                    if (joined.Length < length)
                    {
                        throw new CliException($"the held-out conversations run to {joined.Length} tokens, not {length}");
                    }
                    if (source.Greedy(joined[..length], stop, Math.Min(o.MaxTokens, 256), longRng) is { } s)
                    {
                        heldOut.Add(s.With(s.Take(48, source.TapWidth).Anchors));
                    }
                }
                Log($"long:       {heldOut.Count} examples with the long ones, {heldOut.Sum(e => e.Anchors.Length)} anchors");
            }
            if (HasOption(args, "--score-taps"))
            {
                // --score-exact: the engine's prompt passes in f32 (as its decode steps are) for the taps compared here.
                engine.ExactPrefill = HasOption(args, "--score-exact");
                var t = DrafterJob.TapAgreement(engine, trainer, policy, heldOut, Log);
                Log($"taps apart: stored BF16 against the whole prefill's f32 {t.StoredVsWhole:E2}; the prefill to each anchor against " +
                    $"the whole prefill {t.AnchorVsWhole:E2} (relative RMS), largest {t.AnchorVsWholeMax:G4}");
                foreach (var (name, a) in new[] { ("stored taps (whole prefill, BF16)", t.Stored), ("whole prefill, f32", t.WholeF32),
                             ("prefill to each anchor, f32", t.AnchorF32), ("prefill to each anchor, BF16", t.AnchorBf16) })
                {
                    Log($"--- trainer from {name}");
                    foreach (var line in AgreementLines(a, policy))
                    {
                        Log(line);
                    }
                }
                return 0;
            }
            foreach (var line in AgreementLines(DrafterJob.Agreement(engine, trainer, policy, heldOut), policy))
            {
                Log(line);
            }
            return 0;
        }

        // The stream: conversations from the data (local files or a Hub dataset, read a row group at a time, in a
        // random order); a share of them answered by the model.
        var files = DrafterJob.Files(o.Data, Log);
        var counts = new DrafterDataCounts();
        var cursor = new BlockProducerCursor();
        BlockRunProgress? resumeFrom;
        try
        {
            resumeFrom = DrafterJob.ResumeFrom(HasOption(args, "--resume") ? BlockRunProgress.Read(Path.Combine(outDir, "state")) : null,
                HasOption(args, "--extend"), o.Tokens, Log);
        }
        catch (ArgumentException e)
        {
            throw new CliException(e.Message);
        }
        DrafterJob.CountsFrom(counts, resumeFrom);
        var produce = DrafterJob.Producer(dir, source, files, o, new HashSet<string>(heldPrompts, StringComparer.Ordinal), rng, counts, gpu.Trim, cursor: cursor);
        if (OptionValue(args, "--compare-bf16") is not null)
        {
            return DrafterCompareBf16(args, gpu, parts, produce, source.TapWidth, anchors, o, rng, outDir, Log);
        }
        var stream = new BlockStream((long)(o.BufferGb * (1L << 30)), source.TapWidth);
        Log($"training:   {o.Tokens:N0} tokens, {100 * o.GreedyShare:F0}% greedy replies, the rest the data's replies; {files.Count} files, " +
            $"{counts.Rows:N0} rows{(o.Skips.Count > 0 ? $", sources holding {string.Join(", ", o.Skips)} left out" : "")}");
        var run = new BlockDrafterRun(trainer, stream, produce, heldOut, DrafterJob.RunOptions(o, anchors), outDir, Log) { Cursor = cursor };
        if (resumeFrom is { } progress)
        {
            run.Restore(progress);
            Log($"resumed:    {progress.Tokens:N0} tokens made and {progress.Anchors:N0} anchors trained before");
        }
        using var stopping = DrafterStopSignal(args);
        if (guard is not null)
        {
            // From here a breach pauses the run: the state is written at the next step boundary and --resume carries on.
            guard.Breach = () =>
            {
                Log("guard:      pausing the run at the next step boundary");
                try { stopping.Cancel(); } catch (ObjectDisposedException) { }
            };
        }
        var end = run.Run(rng, stopping.Token);
        if (end == BlockRunEnd.Paused)
        {
            // --until or --stop-file: the state and progress written at a step boundary; --resume carries on.
            Log($"paused:     at step {run.Step}, state written; --resume carries on");
            return 0;
        }
        Log($"data:       {counts.GroupsRead()} row groups read, {counts.Skipped:N0} records left out");
        Log($"done:       {stream.Tokens:N0} tokens made, {stream.Drawn:N0} anchors trained in {run.Step} steps, {stream.Dropped:N0} anchors dropped undrawn");
        if (HasOption(args, "--write"))
        {
            store.Dispose();
            container.Dispose();
            var report = Attach.BlockDrafterWeights(dir, trainer.Weights(), null);
            Log($"written:    {string.Join("; ", report.Notes)}");
        }
        return 0;
    }

    /// <summary>The agreement check as the log shows it.</summary>
    internal static IEnumerable<string> AgreementLines(DrafterAgreement a, BlockDraftPolicy policy)
    {
        yield return $"engine:     {a.Blocks} anchors, {a.EngineKept:F2} drafts kept a block";
        yield return $"trainer:    {a.Blocks} anchors, {a.TrainerKept:F2} drafts kept a block";
        yield return $"check:      {a.Same} of {a.All} drafts the same ({100.0 * a.Same / Math.Max(1, a.All):F1}%), {a.WholeBlocks} of {a.Blocks} blocks whole";
        if (a.TapsApart is { } apart)
        {
            yield return $"taps:       both from the engine's taps at each anchor; a whole-sequence prompt pass's (--taps whole) are {100 * apart:F1}% apart from them (relative RMS)";
        }
        yield return $"by place:   window {policy.Window}, ring {GpuEngine.BlockRingCapacity(policy) - policy.Block}: " +
            string.Join("; ", a.ByPlace.Select(kv => $"{kv.Key} {kv.Value.Same}/{kv.Value.All} ({100.0 * kv.Value.Same / Math.Max(1, kv.Value.All):F1}%)"));
        yield return $"by row:     {string.Join(" ", a.ByRow.Select(r => $"{100.0 * r.Same / Math.Max(1, r.All):F1}"))} % the same";
        yield return "row 1 by trainer margin: " + string.Join("; ", a.RowOneByMargin.Select(b => $"[{b.From:G3}, {b.To:G3}) {b.Same}/{b.All}"));
        if (a.Differences > 0)
        {
            yield return $"row 1 differences: {a.Differences}, trainer margin median {a.MarginMedian:F3}, max {a.MarginMax:F3}";
        }
    }

    /// <summary>The engine's own drafts at each held-out anchor, as a verify would meet them: the sequence prefilled to
    /// the anchor, then <see cref="GpuEngine.Draft"/> with the anchor's token (a drafter's selector included). The replies
    /// are greedy, so their tokens are the model's choices; a draft is kept while it and all before it match them.</summary>
    private static (List<int[]> Drafts, string Summary) EngineHeldOut(GpuEngine engine, List<BlockExample> heldOut, int drafts)
    {
        var all = new List<int[]>();
        var kept = new List<int>();
        foreach (var ex in heldOut)
        {
            foreach (int s in ex.Anchors)
            {
                var seq = engine.NewSequence();
                try
                {
                    engine.Prefill(seq, ex.Tokens[..s]);
                    var d = engine.Draft(seq, ex.Tokens[s], drafts);
                    all.Add(d);
                    int k = 0;
                    while (k < d.Length && k < drafts && s + 1 + k < ex.Tokens.Length && d[k] == ex.Tokens[s + 1 + k]) k++;
                    kept.Add(k);
                }
                finally
                {
                    engine.Release(seq);
                }
            }
        }
        return (all, KeptSummary(kept, drafts));
    }

    private static string KeptSummary(IReadOnlyList<int> kept, int drafts) =>
        $"{kept.Count} anchors, {kept.Average():F2} drafts kept a block, rows 1-{drafts} kept " +
        $"[{string.Join(" ", Enumerable.Range(0, drafts).Select(j => $"{100.0 * kept.Count(k => k > j) / kept.Count:F1}"))}] %";

    // drafter score <container> --held-out <prompts.txt> [--held-out-replies <replies.jsonl>] [--held 32] [--max-tokens 768] [--block 8] [--save-held <file>] [--held-tokens <file>]
    //   The container's drafter, whatever its kind, on the held-out set drafter train scores: the same prompts give the
    //   same greedy replies and anchors, scored through the engine's own drafts.
    //   drafter score <container> --state <folder> --held-out <prompts.txt> [--held-cache <held-out-replies.json> | --held-out-replies <replies.jsonl>]
    //     [--head stored|int8] [training's drafter options: --taps, --max-positions, --selector-weight, --all-rows, --fused-attention ...]
    //     (a run's saved state scored by the trainer's forward, as a run's eval: its weights and the head alone on the device,
    //     no gradients, no optimiser state)
    private static int DrafterScore(string[] args)
    {
        if (OptionValue(args, "--state") is not null)
        {
            return DrafterScoreState(args);
        }
        string dir = Arg(args, 0) ?? throw new CliException("drafter score requires a container directory");
        string? heldPath = OptionValue(args, "--held-out");
        if (heldPath is null && OptionValue(args, "--held-tokens") is null)
        {
            throw new CliException("drafter score requires --held-out <prompts.txt> (or --held-tokens <file>)");
        }
        int maxTokens = IntOption(args, "--max-tokens", 768), heldCount = IntOption(args, "--held", 32), block = IntOption(args, "--block", 8);
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        int[] Prompt(string user) => PromptIds(template, tokenizer, [], user, false, null);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        List<BlockExample> heldOut;
        if (OptionValue(args, "--held-tokens") is { } saved)
        {
            // A held-out set saved by an earlier --save-held: the same anchors for any drafter (an MTP layer too).
            heldOut = JsonSerializer.Deserialize<List<HeldTokens>>(File.ReadAllText(saved))!
                .Select(e => new BlockExample { Tokens = e.Tokens, Taps = [], Anchors = e.Anchors }).ToList();
        }
        else
        {
            if (!engine.DraftsInBlocks)
            {
                throw new CliException("the container has no block drafter (--held-tokens scores another drafter on a saved held-out set)");
            }
            var source = new BlockTapSource(engine, block, (_, _) => throw new InvalidOperationException("greedy replies need no model choices"));
            var scored = Lines(heldPath ?? throw new CliException("drafter score requires --held-out <prompts.txt>")).Select(l => l.Replace("\\n", "\n")).Take(heldCount).ToList();
            heldOut = OptionValue(args, "--held-out-replies") is { } madeHeld
                ? DrafterJob.HeldOutFromReplies(source, madeHeld, scored, Prompt, maxTokens, log: Console.WriteLine)
                : DrafterJob.HeldOut(source, scored, Prompt, stop, maxTokens);
            if (OptionValue(args, "--save-held") is { } save)
            {
                File.WriteAllText(save, JsonSerializer.Serialize(heldOut.Select(e => new HeldTokens(e.Tokens, e.Anchors)).ToList()));
            }
        }
        Console.WriteLine($"held out:   {heldOut.Count} greedy replies, {heldOut.Sum(e => e.Anchors.Length)} anchors, {heldOut.Sum(e => e.Tokens.Length):N0} tokens");
        var score = EngineHeldOut(engine, heldOut, block - 1);
        Console.WriteLine($"engine:     {score.Summary}");
        return 0;
    }

    /// <summary>drafter score --state: a run's saved weights (either optimiser's state file) scored on the held-out set
    /// by the trainer's forward, as the run's eval scores them, with a forward-only trainer: the drafter's weights
    /// and the head, nothing a step needs.</summary>
    private static int DrafterScoreState(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("drafter score requires a container directory");
        string state = OptionValue(args, "--state")!;
        string heldPath = OptionValue(args, "--held-out") ?? throw new CliException("drafter score --state requires --held-out <prompts.txt>");
        var o = DrafterOptions(args);
        var (prompt, stop, _, _) = DrafterPrompter(dir);
        var gpu = CudaBackend.TryCreate(out string? why) ?? throw new CliException($"drafter score --state runs on the GPU ({why})");
        using var _g = gpu;
        gpu.CapBytes = ComputeBudget.GpuMemoryBytes is > 0 and var cap ? cap : null;
        using var parts = DrafterJob.OpenTrainer(dir, gpu, o, forwardOnly: true);
        var trainer = parts.Trainer;
        trainer.LoadWeights(state);
        if (o.HeadInt8Rows)
        {
            Console.WriteLine("head:       rounded to int8 rows with a scale a row, as the engine holds it (--head int8: a diagnostic)");
        }
        long trainerBytes = gpu.AllocatedBytes;
        Console.WriteLine($"trainer:    forward only, step {trainer.Steps}: holds {trainerBytes / 1e9:F2} GB (weights {trainer.Parameters.Sum(p => 4L * p.Var.Value.Length) / 1e9:F2}, " +
                          $"the rest the head and rotary table; plan {parts.Memory.FixedBytes / 1e9:F2})");

        // The engine beside it, as a run places it (Program.Drafter's train): the working reserve and the step budget kept free.
        long reserve = DeviceBudget.Cap is { } capNow ? DeviceBudget.WorkingReserve(capNow) : 2L << 30;
        Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", ((reserve + o.TrainMemoryGb * (1L << 30)) / (double)(1L << 30)).ToString(System.Globalization.CultureInfo.InvariantCulture));
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        var source = new BlockTapSource(engine, parts.Policy.Block, (h, rows) => trainer.Predict(h, rows))
        {
            KeepHidden = o.TokenLoss != BlockTokenLoss.CrossEntropy,
            Mode = o.Taps,
        };
        var heldPrompts = Lines(heldPath).Select(l => l.Replace("\\n", "\n")).Take(o.Held).ToList();
        var heldOut = OptionValue(args, "--held-out-replies") is { } madeHeld
            ? DrafterJob.HeldOutFromReplies(source, madeHeld, heldPrompts, prompt, o.MaxTokens, log: Console.WriteLine)
            : DrafterJob.HeldOut(source, heldPrompts, prompt, stop, o.MaxTokens, cache: OptionValue(args, "--held-cache"),
                modelKey: DrafterJob.ModelKey(dir), log: Console.WriteLine);
        Console.WriteLine($"held out:   {heldOut.Count} greedy replies, {heldOut.Sum(e => e.Anchors.Length)} anchors, {heldOut.Sum(e => e.Tokens.Length):N0} tokens");
        gpu.Trim();
        trainer.SelectorWeight = o.SelectorWeight;
        var score = BlockDrafterRun.Score(trainer, heldOut);
        Console.WriteLine($"eval:       step {trainer.Steps}: loss {score.Loss:F3}{(score.SelectorLoss > 0 ? $" (selector {score.SelectorLoss:F3} apart)" : "")}, " +
                          $"{score.KeptABlock:F2} drafts kept a block [{string.Join(" ", score.Rows.Select(r => $"{100 * r:F0}"))}], " +
                          $"given the row before [{string.Join(" ", score.Conditional.Select(r => $"{100 * r:F0}"))}]" +
                          (score.SelectorRowsSeen > 0 ? $"; target in the head's top {trainer.TopK} in {score.SelectorInTop:P1} of rows" : ""));
        Console.WriteLine($"memory:     the trainer's device memory at its peak {gpu.PeakBytes / 1e9:F2} GB");
        return 0;
    }

    /// <summary>A held-out sequence's tokens and anchors, as --save-held writes them.</summary>
    private sealed record HeldTokens(int[] Tokens, int[] Anchors);

    /// <summary>A record's turns: <c>messages</c> of role and content, or <c>conversations</c> of from and value
    /// (human, gpt). Null when it has neither, or its <c>source</c> holds one of <paramref name="skips"/>.</summary>
    internal static List<(string Role, string Content)>? DrafterConversation(string record, IReadOnlyList<string> skips)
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
