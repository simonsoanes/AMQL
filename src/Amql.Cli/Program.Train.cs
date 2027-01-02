using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.Datasets;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// ── train: full-parameter training with autograd, CPU or CUDA ─────────────

internal static partial class Program
{
    private static bool s_forcedCpu;
    private static bool s_forcedGpu;
    private static double? s_maxMinutes;

    private static int Train(string[] args)
    {
        string? sub = Arg(args, 0);
        return sub switch
        {
            "export" => TrainExport(args[1..]),
            "status" => TrainStatus(args[1..]),
            "check" => TrainCheck(args[1..]),
            "voice" => TrainVoice(args[1..]),
            "serve-stream" => TrainServeStream(args[1..]),   // Program.TrainStream.cs
            _ => TrainRun(args),
        };
    }

    // ── device ───────────────────────────────────────────────────────────

    private static IBackend TrainDevice(string[] args)
    {
        string device = OptionValue(args, "--device") ?? (s_forcedCpu ? "cpu" : s_forcedGpu ? "cuda" : "auto");
        int? threads = IntOptionOrNull(args, "--threads");
        if (device == "cpu")
        {
            return new CpuBackend(threads);
        }
        var gpu = CudaBackend.TryCreate(out string? why);
        if (gpu is not null)
        {
            gpu.Tf32 = HasOption(args, "--tf32");
            // --gpu-memory (read for every command in Main): GiB of device memory training may hold, tensors and the
            // blocks kept for reuse.
            gpu.CapBytes = Amql.Inference.ComputeBudget.GpuMemoryBytes is > 0 and var cap ? cap : null;
            return gpu;
        }
        if (device is "cuda" or "gpu")
        {
            throw new CliException($"--device {device}: {why}");
        }
        Console.WriteLine($"device:    GPU unavailable ({why}); training on the CPU");
        return new CpuBackend(threads);
    }

    // ── data ─────────────────────────────────────────────────────────────

    /// <summary>
    /// Training text as sequences: JSONL or Parquet of <c>{"prompt", "completion"}</c> (only the
    /// completion is learned) or <c>{"text"}</c> (all of it), or a plain-text file. A Hugging Face
    /// dataset's file is streamed, never saved. Text
    /// longer than a sequence is cut into windows that share one token, so every token
    /// is predicted once; a prompt that does not fit loses its start, never the completion.
    /// </summary>
    private static List<TrainSequence> ReadTrainSequences(string path, HfTokenizer tokenizer, int seqLen, int? eos, out string summary)
    {
        var result = new List<TrainSequence>();
        int cut = 0, examples = 0;
        if (!DataFiles.IsRecords(path))
        {
            var tokens = tokenizer.EncodeToIds(DataFiles.ReadAllText(path)).ToArray();
            TrainWindows(result, tokens, Enumerable.Repeat(true, tokens.Length).ToArray(), seqLen);
            summary = $"{tokens.Length:N0} tokens of text in {result.Count} windows";
            return result;
        }
        int line = 0;
        foreach (var raw in DataFiles.Records(path))
        {
            line++;
            if (raw.Trim().Length == 0)
            {
                continue;
            }
            JsonObject o;
            try
            {
                o = JsonNode.Parse(raw)!.AsObject();
            }
            catch (JsonException e)
            {
                throw new CliException($"{path}:{line}: not JSON ({e.Message})");
            }
            examples++;
            switch (TrainExample(o, tokenizer.EncodeToIds, seqLen, eos, result, ref cut, out int completionTokens))
            {
                case TrainExampleProblem.NoFields:
                    throw new CliException($"{path}:{line}: each line needs \"text\", or \"prompt\" and \"completion\" (a prompt already rendered with its chat template)");
                case TrainExampleProblem.EmptyCompletion:
                    throw new CliException($"{path}:{line}: empty completion");
                case TrainExampleProblem.LongCompletion:
                    throw new CliException($"{path}:{line}: the completion alone is {completionTokens} tokens, longer than --seq-len {seqLen}");
            }
        }
        summary = $"{examples} examples, {result.Count} sequences, {result.Sum(s => s.TargetCount):N0} learned tokens" +
                  (cut > 0 ? $" ({cut} prompts cut at the start to fit)" : "");
        return result;
    }

    /// <summary>Why an example gave no sequence (<see cref="TrainExample"/>).</summary>
    private enum TrainExampleProblem { None, NoFields, EmptyCompletion, LongCompletion }

    /// <summary>
    /// One training example (a JSONL line's object) as sequences, added to <paramref name="into"/>: <c>{"text"}</c>
    /// learned whole and cut into windows (<see cref="TrainWindows"/>), or <c>{"prompt", "completion"}</c> with only
    /// the completion learned and a prompt that does not fit cut at its start (counted in <paramref name="cut"/>).
    /// <paramref name="eos"/> ends the text or the completion. Adds nothing and says why when the example has neither
    /// form, its completion is empty, or the completion alone is longer than a sequence (its length in
    /// <paramref name="completionTokens"/>). <c>--data</c> files and <c>--classify</c> rows both go through here.
    /// </summary>
    private static TrainExampleProblem TrainExample(JsonObject o, Func<string, IReadOnlyList<int>> encode, int seqLen, int? eos,
        List<TrainSequence> into, ref int cut, out int completionTokens)
    {
        completionTokens = 0;
        if (o["text"] is { } text)
        {
            var tokens = encode((string)text!).ToList();
            if (eos is { } e) tokens.Add(e);
            TrainWindows(into, tokens.ToArray(), Enumerable.Repeat(true, tokens.Count).ToArray(), seqLen);
            return TrainExampleProblem.None;
        }
        if (o["prompt"] is null || o["completion"] is null)
        {
            return TrainExampleProblem.NoFields;
        }
        var prompt = encode((string)o["prompt"]!).ToArray();
        var completion = encode((string)o["completion"]!).ToList();
        if (eos is { } stop) completion.Add(stop);
        completionTokens = completion.Count;
        if (completion.Count == 0)
        {
            return TrainExampleProblem.EmptyCompletion;
        }
        if (completion.Count > seqLen)
        {
            return TrainExampleProblem.LongCompletion;
        }
        int keep = Math.Min(prompt.Length, seqLen + 1 - completion.Count);
        if (keep < prompt.Length) cut++;
        var all = prompt[(prompt.Length - keep)..].Concat(completion).ToArray();
        var learn = all.Select((_, i) => i >= keep).ToArray();
        // A chat exchange: a persona's hold offset acts on these (never on plain text).
        into.Add(new TrainSequence(all, learn) { Chat = true });
        return TrainExampleProblem.None;
    }

    /// <summary>Text longer than a sequence as windows that share one token, so every token is predicted once.</summary>
    private static void TrainWindows(List<TrainSequence> into, int[] tokens, bool[] learn, int seqLen)
    {
        if (tokens.Length <= seqLen + 1)
        {
            into.Add(new TrainSequence(tokens, learn));
            return;
        }
        for (int start = 0; start < tokens.Length - 1; start += seqLen)
        {
            int end = Math.Min(tokens.Length, start + seqLen + 1);
            into.Add(new TrainSequence(tokens[start..end], learn[start..end]));
        }
    }

    private static int? EosToken(string tokenizerDir)
    {
        string generation = Path.Combine(tokenizerDir, "generation_config.json");
        if (!File.Exists(generation))
        {
            return null;
        }
        var root = JsonNode.Parse(File.ReadAllText(generation))!.AsObject();
        return root["eos_token_id"] switch
        {
            JsonArray a when a.Count > 0 => (int)a[0]!,
            JsonValue v => (int)v,
            _ => null,
        };
    }

    /// <summary>
    /// <c>--data</c> and <c>--eval</c> inputs as files: local paths as given, and each Hugging Face dataset as the files
    /// it holds, pinned to the commit read (a note on the console says how many and how large).
    /// </summary>
    private static List<string> ExpandData(IEnumerable<string> inputs)
    {
        try
        {
            return DataFiles.Expand(inputs, note: n => Console.Error.WriteLine(n));
        }
        catch (HfDatasetException e)
        {
            throw new CliException(e.Message);
        }
    }

    private static string HashOf(params string?[] files)
    {
        using var sha = SHA256.Create();
        foreach (var f in files.Where(f => f is not null))
        {
            var bytes = File.ReadAllBytes(f!);
            sha.TransformBlock(bytes, 0, bytes.Length, null, 0);
        }
        sha.TransformFinalBlock(Array.Empty<byte>(), 0, 0);
        return Convert.ToHexString(sha.Hash!)[..16].ToLowerInvariant();
    }

    // ── train ────────────────────────────────────────────────────────────

    private static TrainOptions TrainOptionsFrom(string[] args, TrainOptions? saved)
    {
        var o = saved ?? new TrainOptions();
        double D(string name, double v) => OptionValue(args, name) is { } s ? double.Parse(s, System.Globalization.CultureInfo.InvariantCulture) : v;
        int I(string name, int v) => IntOptionOrNull(args, name) ?? v;
        o.Steps = I("--steps", o.Steps);
        o.LearningRate = D("--lr", o.LearningRate);
        o.MinLearningRate = D("--min-lr", o.MinLearningRate);
        o.WarmupSteps = I("--warmup", o.WarmupSteps);
        if (OptionValue(args, "--schedule") is { } sched)
        {
            o.Schedule = Enum.TryParse<LrSchedule>(sched, ignoreCase: true, out var s) ? s
                : throw new CliException($"--schedule {sched}: cosine, linear or constant");
        }
        o.WeightDecay = D("--weight-decay", o.WeightDecay);
        o.Beta1 = D("--beta1", o.Beta1);
        o.Beta2 = D("--beta2", o.Beta2);
        o.ClipNorm = D("--clip", o.ClipNorm);
        o.SaveEvery = I("--save-every", o.SaveEvery);
        o.SaveMinutes = D("--save-minutes", o.SaveMinutes);
        o.Keep = I("--keep", o.Keep);
        o.EvalEvery = I("--eval-every", o.EvalEvery);
        o.PauseGraceSeconds = D("--pause-grace", o.PauseGraceSeconds);
        o.MaxMinutes = s_maxMinutes ?? 0;
        if (HasOption(args, "--tf32")) o.Tf32 = true;
        if (args.Count(a => a == "--precision") > 1)
            throw new CliException("give --precision only once");
        var precision = HasOption(args, "--precision") ? OptionValue(args, "--precision")?.ToLowerInvariant() : o.Precision;
        if (precision is not ("f32" or "bf16"))
            throw new CliException("--precision must be f32 or bf16");
        if (saved is not null && saved.Precision != precision)
            throw new CliException($"--precision cannot change on resume (started with {saved.Precision})");
        o.Precision = precision;
        if (HasOption(args, "--no-recompute")) o.Recompute = false;
        // --new (docs/training.md, "From scratch"): a model starting from random weights needs pretraining
        // defaults, not fine-tuning's; each applies only when the command line gave nothing (and an optimiser
        // with its own rate, Sven, still overrides the learning rate below). The betas are already the
        // pretraining practice (0.9/0.95), and the warm-up is set once the steps are known (TrainCore).
        if (saved is null && HasOption(args, "--new"))
        {
            if (OptionValue(args, "--lr") is null) o.LearningRate = 1e-3;
            if (OptionValue(args, "--min-lr") is null) o.MinLearningRate = o.LearningRate / 10;
            if (OptionValue(args, "--weight-decay") is null) o.WeightDecay = 0.1;
        }
        if (saved is null && OptionValue(args, "--optimizer") is null)
        {
            // Rowan is the default (Simon, 2027-01-01), except where it is not built: there AdamW stays. A resumed run
            // keeps the optimiser its checkpoint names; TrainOptions' own default stays AdamW, which is what a checkpoint
            // saved before the field existed reads back as.
            string? notBuilt = RowanNotBuiltFor(args, precision);
            o.Optimizer = notBuilt is null ? Optimizer.Rowan : Optimizer.AdamW;
            if (notBuilt is not null)
            {
                Console.WriteLine($"optimiser: adamw, the default with {notBuilt} (rowan, the default elsewhere, is not built for it)");
            }
        }
        else if (saved is null && OptionValue(args, "--optimizer") is { } optimizer)
        {
            o.Optimizer = optimizer.ToLowerInvariant() switch
            {
                "adamw" => Optimizer.AdamW,
                "sven" => Optimizer.Sven,
                "soap-muon" => Optimizer.SoapMuon,
                "rowan" => Optimizer.Rowan,
                // Plain SGD: the reference for local SGD's every:1 check (docs/training.md, "Data-parallel").
                "sgd" => Optimizer.Sgd,
                _ => throw new CliException($"--optimizer {optimizer}: adamw or sven or soap-muon or rowan or sgd"),
            };
            if (o.Optimizer == Optimizer.SoapMuon)
            {
                // The published SOAP-Muon betas (nanogpt_optimizer.py). The learning rate stays the trainer's.
                if (OptionValue(args, "--beta1") is null) o.Beta1 = 0.95;
                if (OptionValue(args, "--beta2") is null) o.Beta2 = 0.98;
            }
            if (o.Optimizer == Optimizer.Sven)
            {
                // AdamW's 1e-5 would barely move a Sven step, whose size is set by the residual: the paper's η for
                // language models is 0.1.
                if (OptionValue(args, "--lr") is null) o.LearningRate = 0.1;
                // A tenth of the rate, so a given --lr below 0.01 still decays downwards.
                if (OptionValue(args, "--min-lr") is null) o.MinLearningRate = o.LearningRate / 10;
            }
        }
        else if (saved is not null && OptionValue(args, "--optimizer") is { } changed &&
                 !string.Equals(changed.Replace("-", ""), saved.Optimizer.ToString(), StringComparison.OrdinalIgnoreCase))
        {
            throw new CliException($"--optimizer cannot change on a resumed run (it was started with {(saved.Optimizer == Optimizer.SoapMuon ? "soap-muon" : saved.Optimizer.ToString().ToLowerInvariant())}). Start a new run instead.");
        }
        o.SvenRank = I("--sven-rank", o.SvenRank);
        o.SvenRtol = D("--sven-rtol", o.SvenRtol);
        o.SvenKappa = D("--sven-kappa", o.SvenKappa);
        if (o.Optimizer != Optimizer.Sven && (HasOption(args, "--sven-rank") || HasOption(args, "--sven-rtol") || HasOption(args, "--sven-kappa")))
        {
            throw new CliException("--sven-rank, --sven-rtol and --sven-kappa are for --optimizer sven");
        }
        o.SoapFrequency = I("--soap-frequency", o.SoapFrequency);
        o.SoapNewtonSchulzSteps = I("--soap-ns-steps", o.SoapNewtonSchulzSteps);
        // Fixed when a run starts: which weights SOAP-Muon steps, and what its update is.
        bool noSqrt = HasOption(args, "--soap-no-sqrt");
        int? maxDim = IntOptionOrNull(args, "--soap-max-dim");
        if (saved is not null && ((noSqrt && saved.SoapSqrt) || (maxDim is { } d && d != saved.SoapMaxDim)))
        {
            throw new CliException($"{(noSqrt && saved.SoapSqrt ? "--soap-no-sqrt" : "--soap-max-dim")} cannot change on a resumed run: " +
                                   "it would change what the saved optimiser state means. Start a new run instead.");
        }
        if (saved is null)
        {
            o.SoapSqrt = !noSqrt;
            o.SoapMaxDim = maxDim ?? o.SoapMaxDim;
        }
        if (o.Optimizer != Optimizer.SoapMuon && (HasOption(args, "--soap-frequency") || HasOption(args, "--soap-ns-steps") || noSqrt || maxDim is not null))
        {
            throw new CliException("--soap-frequency, --soap-ns-steps, --soap-no-sqrt and --soap-max-dim are for --optimizer soap-muon");
        }
        // Rowan's trust cap changes no saved state's meaning, so it may change on resume (as --clip may).
        o.RowanTrust = D("--rowan-trust", o.RowanTrust);
        // The look-ahead's bias correction is fixed when a run starts (it changes what an update is).
        bool unitGain = HasOption(args, "--rowan-unit-gain");
        if (saved is not null && unitGain && !saved.RowanUnitGain)
        {
            throw new CliException("--rowan-unit-gain cannot change on a resumed run: it would change what the saved optimiser state means. Start a new run instead.");
        }
        if (saved is null)
        {
            o.RowanUnitGain = unitGain;
        }
        // The gradient-concentration diagnostic changes no saved state, but it changes what a run logs, so it is
        // fixed when a run starts too (docs/rowan.md, "Trainer integration").
        bool diag = HasOption(args, "--rowan-diag");
        int diagEvery = I("--rowan-diag-every", o.RowanDiagEvery);
        if (saved is not null && (diag || HasOption(args, "--rowan-diag-every")) && (!saved.RowanDiag || diagEvery != saved.RowanDiagEvery))
        {
            throw new CliException("--rowan-diag and --rowan-diag-every cannot change on a resumed run: they change what the run logs. Start a new run instead.");
        }
        if (saved is null)
        {
            o.RowanDiag = diag || o.RowanDiag;
            o.RowanDiagEvery = diagEvery;
        }
        if (o.Optimizer != Optimizer.Rowan && (HasOption(args, "--rowan-trust") || unitGain || HasOption(args, "--rowan-diag") || HasOption(args, "--rowan-diag-every")))
        {
            throw new CliException("--rowan-trust, --rowan-unit-gain, --rowan-diag and --rowan-diag-every are for --optimizer rowan");
        }
        Nvfp4OptionsFrom(args, o, saved);
        if (saved is null)
        {
            o.Batch = I("--batch", o.Batch);
            o.Accumulate = I("--accumulate", o.Accumulate);
            o.SeqLen = I("--seq-len", o.SeqLen);
            o.Seed = I("--seed", o.Seed);
            o.TrainPatterns = OptionValues(args, "--train-only");
            o.FreezePatterns = OptionValues(args, "--freeze");
        }
        else
        {
            foreach (var fixedOption in new[] { "--batch", "--accumulate", "--seq-len", "--seed", "--train-only", "--freeze" })
            {
                if (HasOption(args, fixedOption))
                {
                    throw new CliException($"{fixedOption} cannot change on a resumed run: it would change which data each step sees. Start a new run instead.");
                }
            }
        }
        // After the sequence length, which bounds the new tokens.
        ObjectiveOptionsFrom(args, o, resumed: saved is not null);   // --dpo, --reward (Program.TrainObjective.cs)
        OnPolicyOptionsFrom(args, o, resumed: saved is not null);
        // --persona (Program.TrainPersona.cs).
        PersonaOptionsFrom(args, o, resumed: saved is not null);
        // Across replicas (--dp, --dp-local; Program.TrainDataParallel.cs).
        DataParallelOptionsFrom(args, o, saved);
        if (o.Precision == "bf16")
        {
            string? conflict = o.Tf32 ? "--tf32"
                : StreamRequested(args) ? "--stream"
                : TensorParallelRequested(args) ? "--tp/--tp-local"
                : o.DataParallel is not null ? "--dp/--dp-local"
                : o.Nvfp4Native ? "--nvfp4 native"
                : o.OptimizerState != StateFormat.F32 ? "--optimizer-state bf16/8bit"
                : o.Optimizer != Optimizer.AdamW ? "--optimizer (only adamw is supported)"
                : o.Teacher is not null ? "--teacher"
                : o.Dpo is not null ? "--dpo"
                : o.Grpo is not null ? "--reward"
                : o.Persona is not null ? "--persona"
                : HasOption(args, "--classify") ? "--classify"
                : HasOption(args, "--train-rows") || o.TrainRows is not null ? "--train-rows"
                : HasOption(args, "--train-expert-routes") || o.TrainExpertRoutes ? "--train-expert-routes"
                : OptionValue(args, "--device") == "cpu" ? "--device cpu"
                : null;
            if (conflict is not null) throw new CliException($"--precision bf16 is not supported with {conflict}");
        }
        if (o.DataParallel is { } dpo)
        {
            if (o.Teacher is not null)
            {
                throw new CliException("on-policy distillation (--teacher) is not data-parallel: sampling and grading, most of its step, run on the head");
            }
            if (o.Optimizer == Optimizer.Sven && dpo.LocalSteps == 0)
            {
                throw new CliException("--optimizer sven with --dp-sync step: Sven's conditions are its micro-batches, held whole on one node, " +
                                       "not a gradient summed across replicas; use --dp-sync every:K");
            }
            if ((o.RowMasked || HasOption(args, "--train-expert-routes")) && dpo.LocalSteps > 0)
            {
                throw new CliException("--train-rows or --train-expert-routes under local SGD (--dp-sync every:K) is not implemented: each replica would need the mask");
            }
        }
        if (o.Optimizer == Optimizer.Sven)
        {
            try
            {
                Trainer.CheckSven(o, TensorParallelRequested(args));
            }
            catch (Exception e) when (e is NotSupportedException or ArgumentException)
            {
                throw new CliException(e.Message);
            }
        }
        if (o.Optimizer == Optimizer.SoapMuon)
        {
            try
            {
                Trainer.CheckSoapMuon(o, TensorParallelRequested(args));
            }
            catch (Exception e) when (e is NotSupportedException or ArgumentException)
            {
                throw new CliException(e.Message);
            }
        }
        if (o.Optimizer == Optimizer.Rowan)
        {
            try
            {
                Trainer.CheckRowan(o, TensorParallelRequested(args));
            }
            catch (Exception e) when (e is NotSupportedException or ArgumentException)
            {
                throw new CliException(e.Message);
            }
        }
        return o;
    }

    /// <summary>What in a new run's options Rowan is not built for, so that the default stays AdamW there; null when
    /// nothing is.</summary>
    internal static string? RowanNotBuiltFor(string[] args, string precision) =>
        TensorParallelRequested(args) ? "--tp/--tp-local"
        : precision == "bf16" ? "--precision bf16"
        : OptionValue(args, "--optimizer-state")?.ToLowerInvariant() == "8bit" ? "--optimizer-state 8bit"
        : OptionValue(args, "--nvfp4")?.ToLowerInvariant() == "native" || HasOption(args, "--nvfp4-native") ? "--nvfp4 native"
        : null;

    /// <summary>The served model a run in another process trains over (<see cref="ServedTraining"/>); null for a run
    /// of amql-cli's own, which opens its container.</summary>
    private static readonly AsyncLocal<ServedTrainSource?> s_served = new();

    // Includes exceptional exits during construction. Drain readers before
    // the server releases the run's hold on the serving buffers.
    private sealed class FrozenReaders(CudaBackend gpu) : IDisposable
    {
        public void Dispose() => gpu.Synchronize();
    }

    /// <summary><c>train</c> over a served model's weights, in the caller's process: as the command line runs it, its
    /// errors answered as the exit code with their message, and nothing process-wide changed (no Ctrl+C handler, no
    /// time limit).</summary>
    internal static int TrainServed(string[] args, ServedTrainSource source)
    {
        s_served.Value = source;
        try
        {
            if (TuneOf(args) is not null || (OptionValue(args, "--out") is { } servedOut && ResumedTune(args, servedOut) is not null))
            {
                throw new CliException("--tune prompt|prefix trains an adapter beside the model, not its served weights: start it as a run over a container");
            }
            if (HasOption(args, "--new") || HasOption(args, "--in-place") || HasOption(args, "--bake") || TensorParallelRequested(args) ||
                OptionValue(args, "--dp") is not null || OptionValue(args, "--dp-local") is not null)
            {
                throw new CliException("training a served model trains its weights on this machine alone and ends with a patch: no --new, --in-place, --bake, --tp or --dp");
            }
            return TrainRun(args);
        }
        catch (CliException e)
        {
            Console.Error.WriteLine($"error: {e.Message}");
            return ExitUsage;
        }
        catch (Amql.Merge.MergeException e)
        {
            Console.Error.WriteLine($"error: {e.Message}");
            return ExitUsage;
        }
        finally
        {
            s_served.Value = null;
        }
    }

    private static int TrainRun(string[] args)
    {
        string outDir = OptionValue(args, "--out") ?? throw new CliException("train requires '--out <run-dir>' (checkpoints, logs and the exported patch go there)");
        // --tune prompt|prefix (Program.TrainVirtual.cs): virtual tokens with the model frozen, ending with an adapter.
        if ((TuneOf(args) ?? ResumedTune(args, outDir)) is { } tuning)
        {
            return TrainVirtual(args, tuning, outDir);
        }
        // --new <spec.json> (Program.TrainNew.cs): the model is created at <out>/model and trained from random
        // weights. A resume takes the container from run.json and never creates again.
        JsonObject? created = null;
        string containerDir;
        if (HasOption(args, "--new"))
        {
            string specPath = OptionValue(args, "--new")
                ?? throw new CliException("--new needs the architecture's spec file: --new <spec.json> (docs/training.md, \"From scratch\")");
            if (Arg(args, 0) is { } first && !first.StartsWith("--", StringComparison.Ordinal))
            {
                throw new CliException("--new creates the model: give a spec file, not a container directory");
            }
            string? latest = Trainer.LatestCheckpoint(outDir);
            if (latest is not null && !HasOption(args, "--resume"))
            {
                throw new CliException($"{outDir} already holds a run (at {Path.GetFileName(latest)}): add --resume to continue it, or choose another --out");
            }
            if (latest is not null)
            {
                var savedRun = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "run.json")))!;
                if (savedRun["created"] is not JsonObject)
                {
                    throw new CliException("--resume: this run started from an existing container, not --new; name the container instead");
                }
                containerDir = (string)savedRun["container"]!;
                Console.WriteLine($"created:  {containerDir}, when this run started (seed {(int)savedRun["created"]!["seed"]!}); not created again");
            }
            else if (HasOption(args, "--resume"))
            {
                throw new CliException($"--resume: {outDir} has no checkpoint");
            }
            else
            {
                (containerDir, created) = TrainNewModel(args, specPath, outDir);
            }
        }
        else
        {
            containerDir = Arg(args, 0) ?? throw new CliException("train requires a container directory, or --new <spec.json> (or: train export | status | check)");
        }
        // Where the finished weights go: into this container (the default), a new one (--bake), or only the patch.
        // Across machines (--tp) each node trains from its own copy, which an in-place bake here would leave behind:
        // there the default is the patch alone.
        bool remoteNodes = args.Skip(1).Contains("--tp");
        var (result, bakeDir) = TrainResultOf(args, defaultInPlace: !remoteNodes);
        // A resumed run ends as it was started to, unless this command says otherwise.
        string runFile = Path.Combine(outDir, "run.json");
        if (HasOption(args, "--resume") && !HasOption(args, "--in-place") && !HasOption(args, "--bake") && !HasOption(args, "--patch-only") &&
            File.Exists(runFile) && JsonNode.Parse(File.ReadAllText(runFile))?["result"] is JsonObject saved)
        {
            (result, bakeDir) = saved["kind"]?.GetValue<string>() switch
            {
                "in-place" => (TrainResult.InPlace, (string?)null),
                "bake" => (TrainResult.NewContainer, saved["bake"]?.GetValue<string>()),
                _ => (TrainResult.PatchOnly, null),
            };
        }
        if (result == TrainResult.InPlace)
        {
            CheckWritable(containerDir);
        }
        var record = new JsonObject
        {
            ["kind"] = result switch { TrainResult.InPlace => "in-place", TrainResult.NewContainer => "bake", _ => "patch-only" },
            ["bake"] = bakeDir is null ? null : Path.GetFullPath(bakeDir),
        };
        // The run holds the container open while it trains; its result is written once it has let go.
        int rc = TrainCore(args, containerDir, outDir, record, created, out string? patchPath);
        return rc != 0 || patchPath is null ? rc : FinishTrained(result, containerDir, patchPath, bakeDir, outDir);
    }

    private static int TrainCore(string[] args, string containerDir, string outDir, JsonObject resultRecord, JsonObject? createdRecord,
        out string? finishedPatch)
    {
        finishedPatch = null;
        if (OptionValue(args, "--lora-out") is not null && !HasOption(args, "--patch-only"))
        {
            throw new CliException("--lora-out writes an adapter for the unchanged model: add --patch-only (a container changed in place or baked would hold the change twice)");
        }
        if (OptionValue(args, "--lora-out") is null && (HasOption(args, "--lora-rank") || HasOption(args, "--lora-alpha")))
        {
            throw new CliException("--lora-rank and --lora-alpha are for --lora-out <dir>");
        }
        if (IntOption(args, "--lora-rank", 8) is < 1 or > 256)
        {
            throw new CliException("--lora-rank takes 1 to 256");
        }
        // Repeated, not comma-separated: a path may hold a comma.
        // A Hugging Face dataset (hf://datasets/...) stands for its files, each pinned to the commit read, so a resume
        // reads the same rows; they are streamed as they are read, never saved.
        var dataPaths = ExpandData(args.SkipLast(1).Select((a, i) => (a, i)).Where(p => p.a == "--data").Select(p => args[p.i + 1]));
        bool dataMix = HasOption(args, "--data-mix");
        bool resume = HasOption(args, "--resume");
        string? latest = Trainer.LatestCheckpoint(outDir);
        if (latest is not null && !resume)
        {
            throw new CliException($"{outDir} already holds a run (at {Path.GetFileName(latest)}): add --resume to continue it, or choose another --out");
        }
        if (resume && latest is null)
        {
            throw new CliException($"--resume: {outDir} has no checkpoint");
        }

        TrainState state;
        if (resume)
        {
            state = Trainer.ReadState(latest!);
            state.Options = TrainOptionsFrom(args, state.Options);
            state.StoppedBecause = null;
            state.Finished = false;
            var saved = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "run.json")))!;
            if ((saved["precision"]?.GetValue<string>() ?? "f32") != state.Options.Precision)
                throw new CliException("--precision differs between run.json and the checkpoint");
            if (dataPaths.Count == 0)
            {
                // "data" is one path (runs before several files) or the list of them, in order.
                dataPaths = ExpandData(saved["data"] switch
                {
                    JsonArray list => list.Select(n => n!.GetValue<string>()).ToList(),
                    JsonValue one => [one.GetValue<string>()],
                    _ => [],
                });
                dataMix = saved["dataMix"]?.GetValue<bool>() == true;
            }
        }
        else
        {
            state = new TrainState { Options = TrainOptionsFrom(args, null) };
            if (state.Options.Steps <= 0 && OptionValue(args, "--epochs") is null)
            {
                throw new CliException("train requires --steps <n> or --epochs <n>");
            }
        }
        if (dataPaths.Count == 0)
        {
            throw new CliException("train requires '--data <file>' (repeat it for several files, trained in that order): JSONL or Parquet of {\"prompt\",\"completion\"} or {\"text\"}, a .txt file, or a Hugging Face dataset (hf://datasets/owner/name)");
        }
        var o = state.Options;
        bool onPolicy = o.Teacher is not null;
        // --stream (Program.TrainStream.cs): weights, gradients and optimiser state in tiers, read in as the walk needs them.
        bool streamed = StreamRequested(args);
        var objectiveData = ObjectiveDataFor(args, o, streamed);   // --dpo, --reward (Program.TrainObjective.cs)
        if ((o.Nvfp4Native || o.OptimizerState != StateFormat.F32) && o.DataParallel is { LocalSteps: > 0 })
        {
            // docs/training.md, "What runs together": step mode only.
            throw new CliException($"{(o.Nvfp4Native ? "--nvfp4 native" : "--optimizer-state " + StateName(o.OptimizerState))} " +
                                   "is data-parallel in step mode only (--dp-sync step), not under local SGD (every:K)");
        }
        if (streamed)
        {
            StreamRefusals(args, o);
        }
        if (onPolicy && TensorParallelRequested(args))
        {
            throw new CliException("on-policy distillation (--teacher) trains on one node; --tp is not supported with it");
        }
        // --classify: the data files are plain data, classified into training sequences as the run goes (Program.TrainClassify.cs).
        var classify = ClassifyTrainingFrom(args, outDir, resume, dataPaths, o);
        PersonaRefusals(args, o, streamed, classify is not null);   // --persona (Program.TrainPersona.cs)
        // Replies written only to extract a trait (docs/persona-vectors.md, rule 6) are never training data.
        foreach (string path in dataPaths.Concat(RepeatedValues(args, "--eval")).Where(p => !DataFiles.IsRemote(p)))
        {
            try
            {
                Amql.Persona.ExtractionOnly.RefuseAsTrainingData(path);
            }
            catch (Amql.Persona.PersonaSpecException e)
            {
                throw new CliException(e.Message);
            }
        }
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        string? tokenizerHash = TrainTokenizerHash(tokenizerDir, outDir, resume);   // refused on a resume when it changed (Program.TrainTokenizerHash.cs)
        var tokenizer = Tokenizer(tokenizerDir);
        int? eos = HasOption(args, "--eos") || (resume && File.Exists(Path.Combine(outDir, "run.json")) &&
                   JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "run.json")))!["eos"]?.GetValue<bool>() == true)
            ? EosToken(tokenizerDir) ?? throw new CliException("--eos: generation_config.json names no eos_token_id")
            : null;
        var train = new List<TrainSequence>();
        var groups = new List<int>();
        var summaries = new List<string>();
        foreach (string path in classify is null ? dataPaths : [])
        {
            var part = objectiveData is not null ? ReadObjectiveData(path, objectiveData, eval: false, o, tokenizer, eos, out string partSummary)
                : onPolicy ? ReadPromptSequences(path, tokenizer, o.SeqLen, o.OnPolicy!.MaxNewTokens, out partSummary)
                : ReadTrainSequences(path, tokenizer, o.SeqLen, eos, out partSummary);
            train.AddRange(part);
            groups.Add(part.Count);
            summaries.Add(dataPaths.Count == 1 ? partSummary : $"{DataFiles.Name(path)}: {partSummary}");
        }
        string trainSummary = string.Join("; ", summaries) +
                              (dataPaths.Count > 1 ? dataMix ? " (all files shuffled together)" : " (files in this order, each shuffled within itself)" : "");
        if (classify is not null) trainSummary = classify.Summary;
        // --eval may be repeated, and may be a dataset: all its files are the evaluation set, recorded pinned.
        var evalGiven = RepeatedValues(args, "--eval");
        if (resume && evalGiven.Count == 0)
        {
            evalGiven = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "run.json")))!["eval"] switch
            {
                JsonArray list => list.Select(n => n!.GetValue<string>()).ToList(),
                JsonValue one => [one.GetValue<string>()],
                _ => [],
            };
        }
        var evalFiles = ExpandData(evalGiven);
        var eval = new List<TrainSequence>();
        foreach (string evalFile in evalFiles)
        {
            eval.AddRange(objectiveData is not null ? ReadObjectiveData(evalFile, objectiveData, eval: true, o, tokenizer, eos, out _)
                : onPolicy ? ReadPromptSequences(evalFile, tokenizer, o.SeqLen, o.OnPolicy!.MaxNewTokens, out _)
                : ReadTrainSequences(evalFile, tokenizer, o.SeqLen, eos, out _));
        }
        // One file hashes as it always did; several also record how they are ordered.
        string dataHash = DataFiles.Hash(dataPaths) + "-" + o.SeqLen + (dataPaths.Count > 1 && !dataMix ? "-seq" : "");
        if (classify is not null) dataHash = classify.DataHash(o.SeqLen);
        if (resume && state.DataHash != dataHash && !HasOption(args, "--force"))
        {
            throw new CliException($"the training data changed since the run started ({state.DataHash} → {dataHash}); --force continues anyway (the data order will differ)");
        }
        if (!resume && OptionValue(args, "--epochs") is { } epochs)
        {
            double e = double.Parse(epochs, System.Globalization.CultureInfo.InvariantCulture);
            o.Steps = Math.Max(1, (int)Math.Ceiling(e * train.Count / (o.Batch * (double)o.Accumulate)));
        }
        // --new without --warmup: 2% of the steps (the steps are final here, --epochs included), at least
        // 10 (the trainer's default), at most 500. Fine-tuning's 10 is short for a model starting at random.
        if (!resume && HasOption(args, "--new") && OptionValue(args, "--warmup") is null)
        {
            o.WarmupSteps = Math.Clamp(o.Steps / 50, 10, 500);
        }

        // Over a served model (ServedTraining), its open container and store: the weights it serves, read once.
        var served = s_served.Value;
        using var ownContainer = served is null ? Vindex3Container.Open(containerDir) : null;
        var container = served?.Container ?? ownContainer!;
        using var ownStore = served is null ? container.CreateOperandStore() : null;
        var store = served?.Store ?? ownStore!;
        string componentName = OptionValue(args, "--component") ?? state.Origin?.Component ?? "target";
        var plan = Planner.Plan(container, componentName, store);
        TrainRowsFrom(args, o, resume, containerDir, plan);   // --train-rows (Program.TrainRows.cs)
        TrainExpertsFrom(args, o, resume, containerDir, plan);   // --train-experts (Program.TrainExperts.cs)
        state.Model ??= container.Index.Model;
        state.Container ??= Path.GetFullPath(containerDir);
        state.DataHash = dataHash;
        if (state.Model != container.Index.Model)
        {
            throw new CliException($"this run trains '{state.Model}', but {containerDir} holds '{container.Index.Model}'");
        }
        var startPatch = OptionValue(args, "--patch") is { } pp ? WeightPatch.Load(pp) : null;
        if (resume && startPatch is not null)
        {
            throw new CliException("--patch applies at the start of a run only (the checkpoint already holds the weights)");
        }
        string BaseIdentity() => ContainerWeightsHash(container) + ":" + Amql.Inference.Distributed.TpIdentity.Of(containerDir);
        if (resume && state.Origin is { } origin)
        {
            // Rebuild the original inputs before Restore overwrites trainable
            // tensors and moments. Frozen tensors never appear in that loop.
            if (served is { OriginalGeneration: true } && origin.Fingerprint != served.Fingerprint)
                throw new CliException("The checkpoint and the server's training record describe different starting weights.");
            startPatch = Trainer.RestoreOrigin(outDir, latest!, origin, BaseIdentity(),
                componentName, store, o.Optimizer);
        }
        else if (served is not null)
        {
            if (startPatch is not null) throw new CliException("a served model starts from the weights it serves: no --patch");
            if (resume && !served.OriginalGeneration)
                throw new CliException("This older checkpoint has no starting overlay. Resume it on the original serving weights.");
            startPatch = served.Start;
            state.Origin = Trainer.SaveOrigin(outDir, BaseIdentity(), componentName, served.Fingerprint, startPatch);
        }

        if (HasOption(args, "--dp-plan"))
        {
            // The allocation only: the model is read here (for what moves over the wire), no worker is started, nothing written.
            using var probe = new TrainableModel(plan, store, new CpuBackend(), TrainSelection.From(o.TrainPatterns, o.FreezePatterns), 1, null, o.Nvfp4Aware);
            Console.Write(DataParallelRun.Plan(o, DataParallelNames(args), probe.Parameters.TrainableElements));
            return 0;
        }
        if (classify is not null && o.DataParallel is { } dpc && (dpc.LocalSteps > 0 || dpc.LocalData))
        {
            throw new CliException("--classify is data-parallel only in step mode with the head's data (--dp-sync step, --dp-data head)");
        }
        if (TensorParallelRequested(args) && HasOption(args, "--tp-plan"))
        {
            // The shard plan only: nothing is loaded or written.
            FormTrainNodes(args, containerDir, TrainDevice(args), TrainSelection.From(o.TrainPatterns, o.FreezePatterns), 1, 1, out _, resume ? latest : null);
            return 0;
        }
        Directory.CreateDirectory(outDir);
        if (!resume)
        {
            var runRecord = new JsonObject
            {
                ["container"] = Path.GetFullPath(containerDir),
                ["model"] = container.Index.Model,
                ["data"] = dataPaths.Count == 1 ? DataFiles.Full(dataPaths[0]) : new JsonArray(dataPaths.Select(d => (JsonNode)DataFiles.Full(d)).ToArray()),
                ["dataMix"] = dataPaths.Count > 1 ? dataMix : null,
                ["eval"] = evalFiles.Count switch
                {
                    0 => null,
                    1 => DataFiles.Full(evalFiles[0]),
                    _ => new JsonArray(evalFiles.Select(e => (JsonNode)DataFiles.Full(e)).ToArray()),
                },
                ["eos"] = eos is not null,
                ["tokenizerHash"] = tokenizerHash,
                ["startPatch"] = OptionValue(args, "--patch") is { } sp ? Path.GetFullPath(sp) : null,
                ["tensorParallel"] = TensorParallelRequested(args),
                ["precision"] = o.Precision,
                ["dataParallel"] = o.DataParallel is not null,
                // What becomes of the finished weights (in-place, bake, patch-only): a resume keeps it.
                ["result"] = resultRecord,
                // With --new: the model this run created — its spec and seed, so the initialisation is a
                // function of the seed recorded here and a resume never creates again.
                ["created"] = createdRecord?.DeepClone(),
                ["started"] = DateTime.UtcNow.ToString("o"),
            };
            if (o.Persona is { } po)
            {
                // Only with --persona, so a run without one records what it always did.
                runRecord["persona"] = new JsonObject { ["spec"] = po.Spec, ["mode"] = po.Mode.ToString().ToLowerInvariant() };
            }
            if (objectiveData is not null)
            {
                runRecord["objective"] = ObjectiveRunRecord(o, container);
            }
            File.WriteAllText(Path.Combine(outDir, "run.json"), runRecord.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        if (!resume && classify is not null) RecordClassifyRun(outDir, classify);
        File.Delete(Path.Combine(outDir, "PAUSE"));
        // --validate (Program.Validate.cs): the frozen corpus scored by class and file as the run goes. Read before the
        // model is built, which is sized for its sequences too.
        var validateNotes = new List<string>();
        var validation = ValidationForTraining(args, outDir, resume, o, tokenizer, eos, m => { Console.WriteLine("  validate note: " + m); validateNotes.Add(m); });
        if (served?.MaxValidationLossIncrease is not null && validation is not null) validation.GuardPromotion = true;

        var backend = TrainDevice(args);
        if (o.Precision == "bf16")
        {
            if (backend is not CudaBackend cuda || GpuRuntime.Selected is { Vendor: GpuVendor.Amd })
                throw new CliException("--precision bf16 requires NVIDIA CUDA (CPU and HIP are unsupported)");
            cuda.Bf16 = true;
            Console.WriteLine("precision: bf16 (f32 accumulation)");
        }
        // Over a served model, on its GPU: the run queues its work a unit at a time, as the server's governor allows
        // (docs/gpu-governor.md). Its stop ends a wait at once, so a pause is not held up behind the foreground.
        using var pacer = served?.Governor is { } governor && backend is CudaBackend
            ? new Amql.Inference.Scheduling.GpuPacer(governor, served.Stop) : null;
        if (pacer is not null)
        {
            var paced = (CudaBackend)backend;
            paced.Pacer = pacer;
            // Asked for memory: the blocks kept for reuse go back to the driver (safe there: the run is drained).
            pacer.ReleaseMemory = paced.Trim;
        }
        var selection = TrainSelection.From(o.TrainPatterns, o.FreezePatterns);
        Console.WriteLine($"container: {containerDir} ({container.Index.Model})");
        Console.WriteLine($"data:      {trainSummary}{(eval.Count > 0 ? $"; eval {eval.Count} {(objectiveData is not null ? ObjectiveNoun(o) : onPolicy ? "prompts" : "sequences")}" : "")}");
        Console.WriteLine($"device:    {backend.Describe()}");
        if (!resume && HasOption(args, "--new"))
        {
            Console.WriteLine($"scratch:   lr {o.LearningRate:G3} (min {o.MinLearningRate:G3}), warmup {o.WarmupSteps} of {o.Steps} steps, " +
                              $"weight decay {o.WeightDecay:G3}, betas {o.Beta1:G3}/{o.Beta2:G3} — from-scratch defaults (docs/training.md, \"From scratch\"); " +
                              "give --lr and the rest to override them");
            if (HasRoutedExperts(plan))
            {
                Console.WriteLine("note:      routed experts from scratch: the router's choice of experts is not differentiated and there is no " +
                                  "load-balancing loss, so the experts a token reaches are chosen by the router's random weights alone");
            }
        }
        if (o.Optimizer == Optimizer.Sven)
        {
            Console.WriteLine($"optimiser: sven, one condition a micro-batch ({o.Accumulate} a step), rank {(o.SvenRank == 0 ? "all" : o.SvenRank)}, " +
                              $"rtol {o.SvenRtol:G3}, kappa {o.SvenKappa:G3}, lr {o.LearningRate:G3}");
            if (o.Accumulate == 1)
            {
                Console.WriteLine("note:      with --accumulate 1 each step has one condition (a step of R·g/|g|²); Sven is meant for " +
                                  "several, as in --batch 1 --accumulate 8");
            }
        }
        var sw = Stopwatch.StartNew();
        // On-policy, a sequence is a prompt and the student's continuation, up to the whole sequence length.
        // With a persona, its anchors take up to a whole sequence too. Otherwise the longest row the run will see,
        // training or held out: an evaluation row may be longer than every training row.
        int maxSeq = onPolicy || objectiveData is not null || classify is not null || o.Persona is not null ? o.SeqLen
            : Math.Min(o.SeqLen, Math.Max(Math.Max(train.Max(s => s.Tokens.Length), eval.Count == 0 ? 0 : eval.Max(s => s.Tokens.Length)),
                validation?.Set.Rows.SelectMany(r => r.Sequences).Max(s => s.Tokens.Length) ?? 0));
        // Across nodes (--tp / --tp-local, Program.TrainParallel.cs): node 0's shard is the model.
        var nativeSettings = o.Nvfp4Native ? new Nvfp4NativeSettings(o.Nvfp4Residual, o.Nvfp4Rounding) : null;
        using var nodes = FormTrainNodes(args, containerDir, backend, selection, maxSeq, o.Batch * maxSeq, out _, resume ? latest : null, o.Nvfp4Aware,
            nativeSettings, o.OptimizerState);
        var borrow = !streamed && backend is CudaBackend && GpuRuntime.Selected is not { Vendor: GpuVendor.Amd }
            ? served?.Borrow : null;
        using var readers = borrow is null ? null : new FrozenReaders((CudaBackend)backend);
        using var localModel = nodes is not null ? null : new TrainableModel(plan, store, backend, selection, maxSeq, startPatch, o.Nvfp4Aware, nativeSettings,
            streamed, borrow, frozenCacheBytes: served is null ? 0 :
                (long)(int.TryParse(Environment.GetEnvironmentVariable("AMQL_FROZEN_CACHE_MB"), out int mb)
                    ? Math.Max(0, mb) : 256) << 20)
        {
            RecomputeLayers = o.Recompute,
        };
        if (localModel?.Parameters.SharedBytes is > 0)
            Console.WriteLine($"frozen:    {localModel.Parameters.SharedBytes:N0} bytes shared with inference");
        using var stream = streamed ? new ParameterStream(localModel!, StreamOptionsFrom(args, outDir, backend), o) : null;
        if (stream is not null)
        {
            PrintStreamPlan(stream, full: HasOption(args, "--stream-plan"));
            if (HasOption(args, "--stream-plan"))
            {
                return 0;
            }
        }
        if (localModel?.Parameters.Native.ToList() is { Count: > 0 } held)
        {
            var trainedHeld = held.Where(p => p.Trainable).ToList();
            Console.WriteLine($"nvfp4:     native: {held.Count} weights ({held.Sum(p => p.Native!.Elements):N0} values) held as their FP4 codes, " +
                              $"{trainedHeld.Count} trained ({trainedHeld.Sum(p => p.Native!.Units.Count)} units); rounding " +
                              $"{o.Nvfp4Rounding.ToString().ToLowerInvariant()}, residual {o.Nvfp4Residual.ToString().ToLowerInvariant()}, " +
                              $"moments {StateName(o.OptimizerState)}; {held.Sum(p => p.Native!.DeviceBytes) / 1e9:F2} GB on the device");
        }
        else if (localModel?.Parameters.Nvfp4.ToList() is { Count: > 0 } fp4)
        {
            Console.WriteLine($"nvfp4:     {fp4.Count} weights ({fp4.Sum(p => p.Elements):N0} values) trained against their FP4 codes; " +
                              "the weights written back are the codes trained");
        }
        else if (nodes?.Cluster.Nvfp4Counts() is { Weights: > 0 } across)
        {
            Console.WriteLine($"nvfp4:     {across.Weights} weights ({across.Elements:N0} values, across the nodes) trained against their FP4 codes; " +
                              "the weights written back are the codes trained");
        }
        var model = nodes?.Cluster.Model ?? localModel!;
        model.RecomputeLayers = o.Recompute;
        // Paced: the governor hears what the run holds, and may have its cached blocks and optimiser state back.
        using var governed = pacer is not null && served?.Governor is { } memoryGovernor && localModel is not null && stream is null
            ? new GovernedMemory((CudaBackend)backend, memoryGovernor, pacer, localModel.Parameters.OptimizerState, served.Stop) : null;
        var (trainedElements, totalElements, trainedTensors) = nodes?.Cluster.Counts()
            ?? (model.Parameters.TrainableElements, model.Parameters.TotalElements, model.Parameters.Trainable.Count());
        Console.WriteLine($"weights:   {trainedElements:N0} of {totalElements:N0} trained " +
                          $"({trainedTensors} tensors), loaded in {sw.Elapsed.TotalSeconds:F1} s");
        if (trainedElements == 0)
        {
            throw new CliException("no weight is selected for training (check --train-only / --freeze)");
        }
        if (resume)
        {
            Trainer.Restore(model, latest!, moments: true);
            Console.WriteLine($"resumed:   step {state.Step} of {o.Steps} from {latest}");
        }
        // Across replicas (Program.TrainDataParallel.cs): this node is the head; each worker holds a whole replica.
        // Streamed: every replica streams too, within budgets it sizes on its own machine unless --stream-vram /
        // --stream-ram were given (then those, on every replica); its spill in a directory of its own.
        using var replicas = FormDataParallel(args, containerDir, selection, maxSeq, o, eos is not null, resume ? latest : null,
            stream is null ? null : new StreamReplicaSettings
            {
                DeviceBytes = OptionValue(args, "--stream-vram") is not null ? stream.Options.DeviceBytes : 0,
                HostBytes = OptionValue(args, "--stream-ram") is not null ? stream.Options.HostBytes : 0,
            });

        var pause = new PauseControl();
        int presses = 0;
        ConsoleCancelEventHandler onCancel = (_, e) =>
        {
            if (Interlocked.Increment(ref presses) == 1)
            {
                e.Cancel = true;
                pause.Request("Ctrl+C");
                Console.WriteLine("\npausing at the next safe point (the end of this step) and saving a checkpoint; Ctrl+C again stops at once without saving");
            }
        };
        // In a server's process: its stop pauses the run, and Ctrl+C is the server's.
        if (served is null)
        {
            Console.CancelKeyPress += onCancel;
        }
        using var servedStop = served?.Stop.Register(() =>
        {
            pause.Request("stopped by the server");
            Console.WriteLine("pausing at the next safe point (the end of this step) and saving a checkpoint");
        });
        IDisposable? teacherOwned = null;

        string logPath = Path.Combine(outDir, "train.log.jsonl");
        using var logWriter = new StreamWriter(logPath, append: true) { AutoFlush = true };
        var jsonOptions = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase, NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals };
        bool ownLoss = onPolicy || objectiveData is not null;   // not a cross-entropy: no bits per byte
        double? trainBytes = ownLoss ? null : TrainBytesPerTarget(train, tokenizer), evalBytes = ownLoss ? null : TrainBytesPerTarget(eval, tokenizer);
        bool profileWarm = false;
        void Log(string kind, object payload)
        {
            var node = JsonSerializer.SerializeToNode(payload, jsonOptions)!.AsObject();
            node["kind"] = kind;
            node["time"] = DateTime.UtcNow.ToString("o");
            TrainBitsPerByte(kind, node, trainBytes, evalBytes);   // bits per byte (Program.TrainBitsPerByte.cs)
            logWriter.WriteLine(node.ToJsonString());
            switch (kind)
            {
                case "validate":
                    Console.WriteLine(ValidateLine(node));
                    break;
                case "step":
                {
                    var r = (StepRecord)payload;
                    if (CudaBackend.Profile && !profileWarm && r.Step < o.Steps)
                    {
                        // --profile leaves the first step out: its plans, first allocations and data are warm-up.
                        profileWarm = true;
                        CudaBackend.Profile = true;
                    }
                    double tokPerSec = r.Tokens / Math.Max(1e-9, r.Seconds);
                    Console.WriteLine($"step {r.Step,6}/{o.Steps}  loss {r.Loss,8:F4}  lr {r.Lr:0.00e+0}  |g| {r.GradNorm,7:F3}  " +
                                      $"{r.Seconds,6:F2} s  {tokPerSec,7:N0} tok/s" + (r.Eval is { } ev ? $"  eval {ev:F4}" : "") + TrainBitsPerByteText(node));
                    break;
                }
                case "stream":
                    Console.WriteLine($"  stream  in {(long)node["hostToDevice"]! / 1048576.0:F1} MiB, out {(long)node["deviceToHost"]! / 1048576.0:F1} MiB, " +
                                      $"disk read {(long)node["diskRead"]! / 1048576.0:F1} / write {(long)node["diskWrite"]! / 1048576.0:F1} MiB, " +
                                      $"container {(long)node["sourceRead"]! / 1048576.0:F1} MiB; peaks device {(long)node["devicePeak"]! / 1048576.0:F0} MiB, " +
                                      $"host {(long)node["hostPeak"]! / 1048576.0:F0} MiB, disk {(long)node["diskPeak"]! / 1048576.0:F0} MiB" +
                                      ((long)node["netReceived"]! + (long)node["netSent"]! > 0
                                          ? $"; head {(long)node["netReceived"]! / 1048576.0:F1} MiB in, {(long)node["netSent"]! / 1048576.0:F1} MiB out" : "") +
                                      ((int)node["lagging"]! > 0 ? $"; {node["lagging"]} units behind" : ""));
                    break;
                case "eval":
                    Console.WriteLine($"eval      {node["loss"]}  (step {node["step"]})" + (node["bits_per_byte"] is JsonValue evb ? $"  bpb {(double)evb:F3}" : ""));
                    break;
                case "checkpoint":
                    Console.WriteLine($"saved     {node["path"]}  ({(double)node["seconds"]!:F1} s)");
                    break;
                case "start":
                    break;
                case "sven":
                    Console.WriteLine($"  sven    {node["conditions"]} conditions, rank {node["rank"]}, sigma1 {(double)node["sigma1"]!:G3}, " +
                                      $"smallest kept {(double)node["sigmaMinKept"]!:G3}, update norm {(double)node["updateNorm"]!:G3}");
                    break;
                case "optimiser":
                    if (node["optimizer"]?.GetValue<string>() == "rowan")
                    {
                        Console.WriteLine($"optimiser: rowan on {node["matrices"]} matrix weights, AdamW on {node["adamw"]} others; " +
                                          $"trust {(double)node["trust"]!:G3}, look-ahead {(node["unitGain"]?.GetValue<bool>() == true ? "unit-gain" : "standard")}, " +
                                          $"moments {node["state"]?.GetValue<string>() ?? "f32"}, betas {o.Beta1:G3}/{o.Beta2:G3}, " +
                                          $"{(long)node["stateBytes"]! / (1024.0 * 1024):F1} MiB of optimiser state");
                    }
                    else if (node["optimizer"]?.GetValue<string>() == "adamw")
                    {
                        Console.WriteLine($"optimiser: adamw, moments {node["state"]}");
                    }
                    else
                    {
                        Console.WriteLine($"optimiser: soap-muon on {node["matrices"]} matrix weights (k {node["kMin"]}-{node["kMax"]}), AdamW on " +
                                          $"{node["adamw"]} others; refresh every {o.SoapFrequency}, {o.SoapNewtonSchulzSteps} Newton-Schulz steps, " +
                                          $"sqrt {(o.SoapSqrt ? "on" : "off")}, betas {o.Beta1:G3}/{o.Beta2:G3}, " +
                                          $"{(long)node["extraBytes"]! / (1024.0 * 1024):F1} MiB beside AdamW's moments");
                    }
                    break;
                case "soap":
                    Console.WriteLine($"  soap    bases refreshed: {node["matrices"]} matrix weights in {(double)node["seconds"]!:F2} s");
                    break;
                case "rollout" when payload is SampleRecord drawn:
                    PrintSamples(drawn);
                    break;
                case "rollout":
                    PrintRollout((RolloutRecord)payload);
                    break;
                case "dpo" or "dpo-eval" or "dpo-reference" or "grpo" or "grpo-eval":
                    PrintObjective(kind, node);
                    break;
                case "dp":
                    PrintDataParallel(node);
                    break;
                case "classify":
                    PrintClassify((ClassifyTrainRecord)payload);
                    break;
                case "classify-note":
                    Console.WriteLine($"classify  {node["message"]}");
                    break;
                case "ratios":
                    PrintRatios(node);
                    break;
                case "persona" or "persona-eval" or "persona-start" or "persona-drift" or "persona-bounds" or "persona-gate":
                    PrintPersona(kind, node);
                    break;
                default:
                    Console.WriteLine($"{kind,-9} {node.ToJsonString()}");
                    break;
            }
        }

        try
        {
            using var distil = onPolicy ? OpenDistiller(o, tokenizer, tokenizerDir, model, plan, store, startPatch, train, Log, out teacherOwned) : null;
            using var objective = objectiveData is null ? null
                : OpenObjective(o, objectiveData, state, outDir, resume, tokenizer, tokenizerDir, model, container, plan, store, startPatch, pause, Log);
            if (objectiveData is not null && objective is null)
            {
                Console.WriteLine($"stopped before the first step ({pause.Reason}): nothing was trained or saved; run the same command again");
                return 0;
            }
            if (classify is not null && o.RowMasked)
            {
                throw new CliException("--train-rows and --train-expert-routes are not built for --classify runs");
            }
            using var rowMask = TrainRowMask(o, model);   // --train-rows (Program.TrainRows.cs)
            // --persona: its anchors answered at the starting weights (or read back), before the first step.
            using var personaOwned = new DisposeAll();
            // The frozen base the anchors are answered by: the container's weights and the --patch over them.
            string? personaBase = state.Options.Persona is null ? null
                : ContainerWeightsHash(container) + (OptionValue(args, "--patch") is { } patchFile ? "|patch:" + Amql.Persona.PersonaVectors.FileHash(patchFile) : "");
            using var persona = OpenPersona(args, state, outDir, resume, model, tokenizer, tokenizerDir, plan, store, startPatch, personaOwned, Log, personaBase);
            // --classify: the classifier's threads log too.
            var classifyLog = classify is null ? Log : LockedLog(Log);
            using var classified = classify is null ? null
                : OpenClassified(classify, tokenizer.EncodeToIds, o.SeqLen, eos, classifyLog, pause, () => state.Step);
            foreach (string note in validateNotes) Log("validate-note", new { message = note });
            var trainer = classified is not null ? new Trainer(model, state, classified, eval, outDir, classifyLog) { DataParallel = replicas?.Run, Validation = validation }
                : new Trainer(model, state, train, eval, outDir, Log)
            {
                Validation = validation,
                DataParallel = replicas?.Run,
                RowMask = rowMask,
                DataGroups = dataMix ? null : groups,
                Batches = objective is not null ? objective.Batches : distil is null ? null : distil.Rollout,
                Evaluation = objective is not null ? objective.Evaluation : distil is null ? null : () => distil.Evaluate(eval),
                EvalHigherIsBetter = objective?.HigherIsBetter == true,
                StepDone = objective?.StepDone,
                Persona = persona,
            };
            CudaBackend.Profile = HasOption(args, "--profile") && model.Backend is CudaBackend;
            TrainState final;
            try
            {
                final = trainer.Run(pause);
                if (model.FrozenLayers > 0)
                    Console.WriteLine($"frozen:    {model.FrozenLayers} lower layers, {model.FrozenHits} example cache hits");
            }
            catch (Amql.Inference.Distributed.TpException e) when (nodes is not null || replicas is not null)
            {
                // A node lost mid-run: nothing of the unfinished step was applied or saved.
                Console.Error.WriteLine($"stopped:  a node failed at step {state.Step + 1}: {e.Message}");
                string where = replicas is null ? "on the same nodes"
                    : o.DataParallel!.LocalSteps > 0 ? "on the same number of workers"
                    : o.DataParallel.LocalData ? "on the same workers with their --dp-shard files, or on this node alone"
                    : "on any replicas, or on this node alone";
                Console.Error.WriteLine(Trainer.LatestCheckpoint(outDir) is { } last
                    ? $"          the last checkpoint is {last} (step {Trainer.ReadState(last).Step}); resume it {where} with --resume"
                    : "          no checkpoint was written yet");
                return 1;
            }
            if (classified is not null && ClassifyTrainEnd(classified, final, containerDir, outDir) is { } classifyExit)
            {
                return classifyExit;
            }
            if (objective is not null && ObjectiveEnd(objective, final, containerDir, outDir) is { } objectiveExit)
            {
                return objectiveExit;
            }
            if (HasOption(args, "--profile"))
            {
                Console.WriteLine();
                Console.WriteLine("kernel                     seconds   calls   share  longest ms");
                var rows = CudaBackend.ProfileReport();
                var longest = CudaBackend.ProfileLongest().ToDictionary(r => r.Kernel, r => r.Seconds);
                double total = rows.Sum(r => r.Seconds);
                foreach (var (kernel, seconds, calls) in rows.Take(24))
                {
                    Console.WriteLine($"{kernel,-24} {seconds,9:F2} {calls,7} {seconds / Math.Max(total, 1e-9),7:P1} {longest[kernel] * 1000,11:F2}");
                }
                // A kernel that has started runs to its end: the longest ones are part of how long a request can wait
                // behind training, whatever its pacing (docs/gpu-governor.md). Each is at most its call's time.
                Console.WriteLine("longest:  " + string.Join(", ", CudaBackend.ProfileLongest().Take(6).Select(r => $"{r.Kernel} {r.Seconds * 1000:F2} ms")));
            }
            if (!final.Finished)
            {
                Console.WriteLine();
                Console.WriteLine($"paused at step {final.Step} of {o.Steps} ({final.StoppedBecause}). To continue:");
                Console.WriteLine($"  amql-cli train {containerDir} --out {outDir} --resume");
                return 0;
            }
            string ckpt = Trainer.LatestCheckpoint(outDir)!;
            if (stream?.Options.Remote is not null)
            {
                // A worker of a head's store: the trained weights are on the head.
                Console.WriteLine();
                Console.WriteLine($"finished: {final.Step} steps, last loss {final.LastLoss:F4}; the weights are in the head's store " +
                                  $"(export there: amql-cli train export <head --out dir>)");
                return 0;
            }
            if (served is not null)
                ckpt = served.SelectCheckpoint(outDir, ckpt, final, trainer.EvalHigherIsBetter);
            string patchPath = Path.Combine(outDir, "patch.safetensors");
            int n = Trainer.ExportPatch(ckpt, store, patchPath, container.Index.Model);
            if (served is not null) served.ExportedTensors = n;
            if (served is not null && o.Nvfp4Native)
                served.NativeCheckpoint = ckpt;
            Console.WriteLine();
            Console.WriteLine($"finished: {final.Step} steps, last loss {final.LastLoss:F4}" +
                              (final.BestEval is { } best ? $", best eval {best:F4} at step {final.BestStep}" : ""));
            Console.WriteLine($"patch:    {patchPath} ({n} tensors)");
            finishedPatch = patchPath;
            // --lora-out (Program.TrainPersona.cs): the patch factored into an adapter for the unchanged model.
            TrainedAsLora(args, patchPath);
            return 0;
        }
        finally
        {
            Console.CancelKeyPress -= onCancel;
            teacherOwned?.Dispose();
        }
    }

    private enum TrainResult { InPlace, NewContainer, PatchOnly }

    /// <summary>What becomes of a finished run's weights: <c>--in-place</c> (into the container trained), <c>--bake
    /// &lt;new-container&gt;</c> (a copy with them baked in) or <c>--patch-only</c>; at most one of them.</summary>
    private static (TrainResult Result, string? BakeDir) TrainResultOf(string[] args, bool defaultInPlace)
    {
        string? bake = OptionValue(args, "--bake");
        bool inPlace = HasOption(args, "--in-place"), patchOnly = HasOption(args, "--patch-only");
        if ((bake is not null ? 1 : 0) + (inPlace ? 1 : 0) + (patchOnly ? 1 : 0) > 1)
        {
            throw new CliException("--in-place, --bake <new-container> and --patch-only are three different results: give one of them");
        }
        return bake is not null ? (TrainResult.NewContainer, bake)
            : inPlace ? (TrainResult.InPlace, null)
            : patchOnly ? (TrainResult.PatchOnly, null)
            : (defaultInPlace ? TrainResult.InPlace : TrainResult.PatchOnly, null);
    }

    private static int FinishTrained(TrainResult result, string containerDir, string patchPath, string? bakeDir, string outDir)
    {
        switch (result)
        {
            case TrainResult.NewContainer:
                BakeTrained(containerDir, patchPath, bakeDir!);
                return 0;
            case TrainResult.InPlace:
                return BakeInPlace(containerDir, patchPath, outDir);
            default:
                Console.WriteLine($"          use it with --patch, or bake it: amql-cli train export {outDir} --in-place | --bake <new-container>");
                return 0;
        }
    }

    /// <summary>Refuses an in-place result before any training when the container's weight files cannot be written
    /// (read-only, or open in a server that serves them): hours of training should not end there.</summary>
    private static void CheckWritable(string containerDir)
    {
        foreach (string segment in SegmentFiles(containerDir))
        {
            try
            {
                using var _ = new FileStream(segment, FileMode.Open, FileAccess.ReadWrite, FileShare.Read);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                throw new CliException($"the training cannot go into {containerDir}: {Path.GetFileName(segment)} cannot be written ({e.Message}). " +
                                       "Stop what has it open (a server serving it), or choose --bake <new-container> or --patch-only");
            }
        }
    }

    private static IEnumerable<string> SegmentFiles(string containerDir)
    {
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(containerDir, "index.json")))!;
        return index["representations"]!.AsObject().Select(r => Path.Combine(containerDir, r.Value!["segment"]!.GetValue<string>()))
            .Distinct(StringComparer.OrdinalIgnoreCase);
    }

    /// <summary>The patch baked into the container trained, so it is the trained model from now on. Checked whole
    /// first (a dry run), so a tensor it cannot write leaves every file as it was; the weights it replaces are kept in
    /// the run folder, and <c>bake-patch &lt;container&gt; --restore &lt;file&gt;</c> puts them back.</summary>
    private static int BakeInPlace(string containerDir, string patchPath, string outDir)
    {
        try
        {
            using var quiet = new StringWriter();
            var stdout = Console.Out;
            Console.SetOut(quiet);
            try
            {
                BakePatch(new[] { containerDir, patchPath, "--dry-run" });
            }
            finally
            {
                Console.SetOut(stdout);
            }
        }
        catch (CliException e)
        {
            Console.WriteLine($"in place: not done, {containerDir} is unchanged: {e.Message}");
            Console.WriteLine($"          the patch is kept; amql-cli train export {outDir} --bake <new-container> writes a copy, or use it with --patch");
            return ExitNegativeResult;
        }
        CheckWritable(containerDir);
        // A run resumed and finished again bakes again: the weights the first bake replaced are not overwritten.
        string originals = Path.ChangeExtension(patchPath, ".originals.bin");
        if (File.Exists(originals))
        {
            File.Move(originals, Path.ChangeExtension(patchPath, $".originals-{File.GetLastWriteTimeUtc(originals):yyyyMMdd-HHmmss}.bin"));
        }
        if (BakePatch(new[] { containerDir, patchPath }) != 0)
        {
            throw new CliException($"baking into {containerDir} failed");
        }
        Console.WriteLine($"in place: {containerDir} now holds the trained weights");
        return 0;
    }

    /// <summary>A copy of the container with the patch baked into its weights.</summary>
    private static void BakeTrained(string containerDir, string patchPath, string bakeDir)
    {
        if (Directory.Exists(bakeDir) && Directory.EnumerateFileSystemEntries(bakeDir).Any())
        {
            throw new CliException($"--bake {bakeDir}: the directory is not empty");
        }
        foreach (var file in Amql.Vindex3.ContainerState.ModelFiles(containerDir))
        {
            string target = Path.Combine(bakeDir, Path.GetRelativePath(containerDir, file));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(file, target);
        }
        int rc = BakePatch(new[] { bakeDir, patchPath });
        if (rc != 0)
        {
            throw new CliException($"baking into {bakeDir} failed");
        }
        Console.WriteLine($"baked:    {bakeDir}");
    }

    // ── export / status ──────────────────────────────────────────────────

    private static string CheckpointOf(string outDir, string[] args)
    {
        if (OptionValue(args, "--checkpoint") is { } named)
        {
            // A folder, or a checkpoint's name in the run (step-0000200).
            string inRun = Path.Combine(outDir, "checkpoints", named);
            return Directory.Exists(named) || !Directory.Exists(inRun) ? named : inRun;
        }
        if (HasOption(args, "--best"))
        {
            string best = Path.Combine(outDir, "best");
            return Directory.Exists(best) ? best : throw new CliException($"{outDir} has no best checkpoint (it is kept when --eval is given)");
        }
        return Trainer.LatestCheckpoint(outDir) ?? throw new CliException($"{outDir} has no checkpoint");
    }

    private static int TrainExport(string[] args)
    {
        string outDir = Arg(args, 0) ?? throw new CliException("train export requires the run directory");
        string ckpt = CheckpointOf(outDir, args);
        var run = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "run.json")))!;
        string containerDir = OptionValue(args, "--container") ?? run["container"]!.GetValue<string>();
        string patchPath = OptionValue(args, "--patch-out") ?? Path.Combine(outDir, $"patch-{Path.GetFileName(ckpt)}.safetensors");
        // An export keeps only the patch unless asked: --in-place or --bake <new-container>.
        var (result, bakeDir) = TrainResultOf(args, defaultInPlace: false);
        if (result == TrainResult.InPlace)
        {
            CheckWritable(containerDir);
        }
        using (var container = Vindex3Container.Open(containerDir))
        using (var store = container.CreateOperandStore())
        {
            int n = Trainer.ExportPatch(ckpt, store, patchPath, container.Index.Model);
            Console.WriteLine($"patch:    {patchPath} ({n} tensors, from {ckpt})");
        }
        return FinishTrained(result, containerDir, patchPath, bakeDir, outDir);
    }

    private static int TrainStatus(string[] args)
    {
        string outDir = Arg(args, 0) ?? throw new CliException("train status requires the run directory");
        string ckpt = Trainer.LatestCheckpoint(outDir) ?? throw new CliException($"{outDir} has no checkpoint yet");
        var s = Trainer.ReadState(ckpt);
        Console.WriteLine($"run:        {outDir} ({s.Model})");
        Console.WriteLine($"step:       {s.Step} of {s.Options.Steps}{(s.Finished ? " (finished)" : s.StoppedBecause is { } why ? $" (paused: {why})" : "")}");
        Console.WriteLine($"checkpoint: {ckpt}");
        Console.WriteLine($"data:       epoch {s.Epoch}, position {s.Cursor}; {s.TokensSeen:N0} tokens learned from");
        Console.WriteLine($"time:       {TimeSpan.FromSeconds(s.Seconds):hh\\:mm\\:ss} training");
        if (s.LastLoss is { } loss) Console.WriteLine($"last loss:  {loss:F4}");
        if (s.BestEval is { } best) Console.WriteLine($"best eval:  {best:F4} at step {s.BestStep}");
        var recent = s.History.TakeLast(5).ToList();
        foreach (var r in recent)
        {
            Console.WriteLine($"  step {r.Step,6}  loss {r.Loss:F4}  lr {r.Lr:0.00e+0}  |g| {r.GradNorm:F3}");
        }
        return 0;
    }

    // ── check: the training model against the runtime, and its gradients against differences ──

    private static int TrainCheck(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("train check requires a container directory");
        int tokens = IntOption(args, "--tokens", 24);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        foreach (var line in TrainShard.Coverage(plan, store))
        {
            Console.WriteLine($"across nodes: {line}");
        }
        var refusals = TrainableModel.Unsupported(plan);
        if (refusals.Count > 0)
        {
            Console.WriteLine("not trainable yet: " + string.Join("; ", refusals));
            return 1;
        }
        var rng = new Random(IntOption(args, "--seed", 1));
        int vocab = plan.Output!.VocabSize;
        var ids = Enumerable.Range(0, tokens).Select(_ => rng.Next(Math.Min(vocab, 50000))).ToArray();
        if (Arg(args, 1) is { } text && !text.StartsWith("--", StringComparison.Ordinal))
        {
            ids = Tokenizer(ResolveTokenizerDir(containerDir, args)).EncodeToIds(text).ToArray();
            tokens = ids.Length;
        }

        // The runtime's logits (a plan run by visit steps a token at a time through its schedule).
        float[] expected;
        if (plan.RunsByVisit)
        {
            using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var rows = new List<float>(session.Prefill([ids[0]]).FirstRow().ToArray());
            for (int t = 1; t < tokens; t++)
            {
                rows.AddRange(session.Step(ids[t]).FirstRow().ToArray());
            }
            expected = rows.ToArray();
        }
        else
        {
            var rt = new GenericRuntime(plan, store);
            var positions = Enumerable.Range(0, tokens).ToArray();
            var hidden = rt.Embed(ids);
            for (int l = 0; l < plan.Layers.Count; l++)
            {
                hidden = rt.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
            }
            expected = rt.FinalNormAndHead(hidden).Data;
        }

        var backend = TrainDevice(args);
        Console.WriteLine($"device:  {backend.Describe()}");
        using var model = new TrainableModel(plan, store, backend, new TrainSelection(), tokens);
        var got = model.Logits(new TokenBatch { Ids = ids, Targets = new int[tokens], Batch = 1, Seq = tokens });
        double maxDiff = 0, maxRef = 0;
        int agree = 0;
        for (int r = 0; r < tokens; r++)
        {
            int a = ArgMax(expected.AsSpan(r * vocab, vocab));
            int b = ArgMax(got.AsSpan(r * vocab, vocab));
            if (a == b) agree++;
        }
        for (int i = 0; i < got.Length; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(expected[i] - got[i]));
            maxRef = Math.Max(maxRef, Math.Abs(expected[i]));
        }
        Console.WriteLine($"forward: max |Δlogit| {maxDiff:G3} (logits up to {maxRef:F1}); top-1 agrees at {agree} of {tokens} positions");

        // Gradients: a few weights of each kind against central differences of the loss.
        var batch = new TokenBatch { Ids = ids[..^1], Targets = ids[1..], Batch = 1, Seq = tokens - 1 };
        float w = 1f / batch.TargetCount;
        model.Parameters.ZeroGrads();
        double loss = model.Step(batch, w, backward: true);
        Console.WriteLine($"loss:    {loss:F4}");
        int failed = 0, probes = 0;
        foreach (var p in model.Parameters.Trainable.Where((_, i) => i % Math.Max(1, model.Parameters.Trainable.Count() / 12) == 0).Take(14))
        {
            var values = p.Value.ToArray();
            var grad = p.Grad!.ToArray();
            int j = ArgMaxAbs(grad);
            float keep = values[j];
            double h = Math.Max(1e-3, Math.Abs(keep) * 1e-2);
            values[j] = (float)(keep + h);
            backend.Upload(p.Value, values);
            double up = model.Step(batch, w, false);
            values[j] = (float)(keep - h);
            backend.Upload(p.Value, values);
            double down = model.Step(batch, w, false);
            values[j] = keep;
            backend.Upload(p.Value, values);
            double numeric = (up - down) / (2 * h);
            bool ok = Math.Abs(numeric - grad[j]) <= 0.05 * Math.Max(Math.Abs(numeric), Math.Abs(grad[j])) + 1e-5;
            probes++;
            if (!ok) failed++;
            Console.WriteLine($"  {(ok ? "ok " : "BAD")} {p.Key}[{j}]  analytic {grad[j]:G4}  numeric {numeric:G4}");
        }
        Console.WriteLine($"gradient: {probes - failed} of {probes} probes agree within 5%");
        // --tp / --tp-local: the same batch across nodes against this one node (Program.TrainParallel.cs).
        using var nodes = FormTrainNodes(args, containerDir, backend, new TrainSelection(), tokens, tokens, out bool planOnly);
        if (planOnly)
        {
            return 0;
        }
        int across = nodes is null ? 0 : TrainCheckAcrossNodes(nodes, model, batch);
        return failed == 0 && across == 0 ? 0 : 1;
    }


    private static int ArgMaxAbs(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++) if (Math.Abs(v[i]) > Math.Abs(v[best])) best = i;
        return best;
    }

    private static string StateName(StateFormat f) => f switch
    {
        StateFormat.Bf16 => "bf16",
        StateFormat.Blockwise8 => "8bit",
        _ => "f32",
    };

    /// <summary>
    /// <c>--nvfp4 aware|native|off</c> (default aware; <c>--no-nvfp4-aware</c> is off, <c>--nvfp4-native</c> is native),
    /// <c>--nvfp4-residual none|e4m3|bf16</c>, <c>--nvfp4-round stochastic|nearest</c> and <c>--optimizer-state
    /// f32|bf16|8bit</c>: all fixed when a run starts (a resume keeps them and refuses another value).
    /// </summary>
    private static void Nvfp4OptionsFrom(string[] args, TrainOptions o, TrainOptions? saved)
    {
        string? mode = OptionValue(args, "--nvfp4");
        if (HasOption(args, "--nvfp4-native")) mode = mode is null or "native" ? "native" : throw new CliException("--nvfp4-native and --nvfp4 " + mode);
        if (HasOption(args, "--no-nvfp4-aware")) mode = mode is null or "off" ? "off" : throw new CliException("--no-nvfp4-aware and --nvfp4 " + mode);
        bool? native = mode?.ToLowerInvariant() switch
        {
            null => null,
            "native" => true,
            "aware" or "off" => false,
            _ => throw new CliException($"--nvfp4 {mode}: aware, native or off"),
        };
        var residual = OptionValue(args, "--nvfp4-residual")?.ToLowerInvariant() switch
        {
            null => (Nvfp4Residual?)null,
            "none" => Nvfp4Residual.None,
            "e4m3" => Nvfp4Residual.E4M3,
            "bf16" => Nvfp4Residual.Bf16,
            var r => throw new CliException($"--nvfp4-residual {r}: none, e4m3 or bf16"),
        };
        var rounding = OptionValue(args, "--nvfp4-round")?.ToLowerInvariant() switch
        {
            null => (Nvfp4Rounding?)null,
            "stochastic" => Nvfp4Rounding.Stochastic,
            "nearest" => Nvfp4Rounding.Nearest,
            var r => throw new CliException($"--nvfp4-round {r}: stochastic or nearest"),
        };
        var state = OptionValue(args, "--optimizer-state")?.ToLowerInvariant() switch
        {
            null => (StateFormat?)null,
            "f32" => StateFormat.F32,
            "bf16" => StateFormat.Bf16,
            "8bit" => StateFormat.Blockwise8,
            var r => throw new CliException($"--optimizer-state {r}: f32, bf16 or 8bit"),
        };
        if (saved is null)
        {
            o.Nvfp4Native = native == true;
            o.Nvfp4Aware = mode is null || mode == "aware";
            o.Nvfp4Residual = residual ?? Nvfp4Residual.None;
            o.Nvfp4Rounding = rounding ?? Nvfp4Rounding.Stochastic;
            o.OptimizerState = state ?? StateFormat.F32;
            if (!o.Nvfp4Native && (residual is not null || rounding is not null))
            {
                throw new CliException("--nvfp4-residual and --nvfp4-round are for --nvfp4 native");
            }
            return;
        }
        bool changed = (native is { } n && (n != saved.Nvfp4Native || (!n && (mode == "aware") != saved.Nvfp4Aware))) ||
                       (residual is { } r2 && r2 != saved.Nvfp4Residual) || (rounding is { } r3 && r3 != saved.Nvfp4Rounding) ||
                       (state is { } s2 && s2 != saved.OptimizerState);
        if (changed)
        {
            throw new CliException("--nvfp4, --nvfp4-residual, --nvfp4-round and --optimizer-state cannot change on a resumed run: they " +
                                   "change what the saved weights and optimiser state mean. Start a new run instead.");
        }
    }
}
