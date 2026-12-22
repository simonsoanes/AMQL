using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// ── train --reward: reward training by GRPO (docs/training.md, "Reward training (GRPO)") ──

internal static partial class Program
{
    private static readonly string[] GrpoFixedOptions = ["--reward-command", "--reward-length-penalty", "--grpo-clip", "--grpo-kl"];

    /// <summary><c>--reward expect|command</c> and its options. Fixed when a run starts, but for <c>--sync-every</c> and
    /// <c>--reward-timeout</c>. <c>--samples</c>, <c>--max-new</c> and <c>--sync-every</c> are shared with
    /// <c>--teacher</c>, which reads them itself.</summary>
    private static void GrpoOptionsFrom(string[] args, TrainOptions o, bool resumed)
    {
        if (resumed && o.Grpo is not null)
        {
            foreach (var name in GrpoFixedOptions.Append("--reward").Append("--samples").Append("--max-new").Where(n => HasOption(args, n)))
            {
                throw new CliException($"{name} cannot change on a resumed run: start a new run instead");
            }
        }
        else if (resumed || !HasOption(args, "--reward"))
        {
            foreach (var name in GrpoFixedOptions.Append("--reward-timeout").Append("--reward").Where(n => HasOption(args, n)))
            {
                throw new CliException(resumed ? $"{name}: this run was not started with --reward" : $"{name} is for reward training: add --reward expect|command");
            }
            return;
        }
        else
        {
            o.Grpo = new GrpoOptions
            {
                Source = OptionValue(args, "--reward")?.ToLowerInvariant() switch
                {
                    "expect" => RewardSourceKind.Expect,
                    "command" => RewardSourceKind.Command,
                    _ => throw new CliException("--reward expect (the data line's \"expect\" or \"expect_regex\") or --reward command (with --reward-command \"<command line>\")"),
                },
                Command = OptionValue(args, "--reward-command"),
                LengthPenalty = NumberOption(args, "--reward-length-penalty", 0),
                Clip = NumberOption(args, "--grpo-clip", 0.2),
                Kl = NumberOption(args, "--grpo-kl", 0),
                Sampling = new OnPolicyOptions
                {
                    Samples = IntOptionOrNull(args, "--samples") ?? 8,
                    MaxNewTokens = IntOptionOrNull(args, "--max-new") ?? 256,
                },
            };
        }
        var g = o.Grpo!;
        g.Sampling.SyncEvery = IntOptionOrNull(args, "--sync-every") ?? g.Sampling.SyncEvery;
        g.CommandTimeoutSeconds = NumberOption(args, "--reward-timeout", g.CommandTimeoutSeconds);
        if ((g.Source == RewardSourceKind.Command) != !string.IsNullOrWhiteSpace(g.Command))
        {
            throw new CliException(g.Source == RewardSourceKind.Command ? "--reward command needs --reward-command \"<command line>\"" : "--reward-command is for --reward command");
        }
        if (HasOption(args, "--reward-timeout") && g.Source != RewardSourceKind.Command)
        {
            throw new CliException("--reward-timeout is for --reward command");
        }
        if (g.LengthPenalty != 0 && g.Source != RewardSourceKind.Expect)
        {
            throw new CliException("--reward-length-penalty is for --reward expect: a scorer gives the whole reward itself");
        }
        if (g.Sampling.Samples < 2 || g.Sampling.MaxNewTokens < 1 || g.Sampling.SyncEvery < 1)
        {
            throw new CliException("--samples must be at least 2 (a group is compared with itself), --max-new and --sync-every at least 1");
        }
        if (g.Sampling.MaxNewTokens >= o.SeqLen)
        {
            throw new CliException($"--max-new {g.Sampling.MaxNewTokens} leaves no room for a prompt in --seq-len {o.SeqLen}");
        }
        if (!(g.Clip > 0) || !(g.Kl >= 0) || !(g.LengthPenalty >= 0) || !double.IsFinite(g.Clip + g.Kl + g.LengthPenalty))
        {
            throw new CliException("--grpo-clip must be above 0, --grpo-kl and --reward-length-penalty 0 or more");
        }
        if (!(g.CommandTimeoutSeconds > 0 && g.CommandTimeoutSeconds <= 86400))
        {
            throw new CliException("--reward-timeout takes seconds, above 0 and at most 86400");
        }
    }

    /// <summary>
    /// The prompts of reward training: JSONL with a <c>"prompt"</c> on each line, used as written, and with
    /// <c>--reward expect</c> one of <c>"expect"</c> and <c>"expect_regex"</c>. Any completion is ignored. A prompt too
    /// long to leave <c>--max-new</c> tokens in a sequence loses its start (a scorer is still given all of its text).
    /// </summary>
    private static List<RewardPrompt> ReadRewardPrompts(string path, Func<string, IReadOnlyList<int>> encode, int seqLen, GrpoOptions g, out string summary)
    {
        var result = new List<RewardPrompt>();
        int cut = 0, room = seqLen + 1 - g.Sampling.MaxNewTokens;
        foreach (var (line, o) in JsonLines(path))
        {
            string text = TextField(o, "prompt", path, line)
                ?? throw new CliException($"{path}:{line}: each line needs a \"prompt\" (already rendered with the chat template); the model writes the completions");
            string? expect = null, pattern = null;
            if (g.Source == RewardSourceKind.Expect)
            {
                expect = TextField(o, "expect", path, line);
                pattern = TextField(o, "expect_regex", path, line);
                if ((expect is null) == (pattern is null))
                {
                    throw new CliException($"{path}:{line}: --reward expect needs one of \"expect\" and \"expect_regex\" on each line");
                }
                if (pattern is not null)
                {
                    try
                    {
                        ExpectReward.Pattern(pattern);
                    }
                    catch (ArgumentException e)
                    {
                        throw new CliException($"{path}:{line}: \"expect_regex\" is not a regular expression ({e.Message})");
                    }
                }
            }
            var prompt = encode(text).ToArray();
            if (prompt.Length == 0)
            {
                throw new CliException($"{path}:{line}: empty prompt");
            }
            if (prompt.Length > room)
            {
                prompt = prompt[^room..];
                cut++;
            }
            result.Add(new RewardPrompt(prompt, text, expect, pattern));
        }
        if (result.Count == 0)
        {
            throw new CliException($"{path}: no prompts");
        }
        summary = $"{result.Count} prompts, {result.Sum(s => s.Tokens.Length):N0} prompt tokens" +
                  (cut > 0 ? $" ({cut} cut at the start to leave {g.Sampling.MaxNewTokens} new tokens)" : "");
        return result;
    }

    private static ObjectiveRun OpenGrpo(TrainOptions o, ObjectiveData data, TrainState state, string outDir, bool resume, HfTokenizer tokenizer,
        string tokenizerDir, TrainableModel model, Vindex3Container container, ComponentOpPlan plan, OperandStore store, WeightPatch? startPatch,
        PauseControl pause, Action<string, object> log)
    {
        var g = o.Grpo!;
        bool gpu = model.Backend is CudaBackend;
        TokenPolicy? reference = null;
        if (g.Kl > 0)
        {
            var referencePatch = startPatch;
            if (resume)
            {
                // The reference is the start of the run, not the checkpoint: the container as it was, and the run's --patch.
                var run = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "run.json")))!;
                if ((string?)run["objective"]?["referenceWeights"] != ContainerWeightsHash(container))
                {
                    throw new CliException("--grpo-kl penalises distance from the weights the run started from, and the container no longer holds them " +
                                           "(was a finished run baked into it?): start a new run instead");
                }
                referencePatch = (string?)run["startPatch"] is { } patch ? WeightPatch.Load(patch) : null;
            }
            reference = TokenPolicy.Open(plan, store, referencePatch, gpu);
        }
        GrpoTrainer? grpo = null;
        try
        {
            var stop = ResolveStopTokens(tokenizerDir, tokenizer);
            if (stop.Count == 0)
            {
                Console.WriteLine("stop:      the model's tokenizer names no end-of-sequence token: every continuation runs to --max-new");
            }
            IRewardSource reward = g.Source == RewardSourceKind.Command
                ? new CommandReward(g.Command!, TimeSpan.FromSeconds(g.CommandTimeoutSeconds))
                : new ExpectReward(g.LengthPenalty, g.Sampling.MaxNewTokens);
            grpo = new GrpoTrainer(model, plan, store, startPatch, reference, reward, tokens => tokenizer.DecodeText(tokens, skipSpecialTokens: false),
                data.Prompts, stop, o.SeqLen, o.Seed, gpu, g, pause, log);
            if (gpu && (grpo.SamplerDevice != "gpu" || reference is { Device: not "gpu" }))
            {
                throw new CliException($"the device engine cannot run this model's sampler ({grpo.SamplerRefusal ?? reference?.Refusal ?? "unknown"}); sampling on " +
                                       "the CPU beside CUDA training would be far slower than the training itself (train with --device cpu to accept that)");
            }
        }
        catch
        {
            grpo?.Dispose();
            reference?.Dispose();
            throw;
        }
        Console.WriteLine($"objective: GRPO, reward {(g.Source == RewardSourceKind.Command ? $"from: {g.Command}" : "from the data's expectations")}" +
                          (g.LengthPenalty > 0 ? $", length penalty {g.LengthPenalty.ToString("G3", CultureInfo.InvariantCulture)}" : "") +
                          $"; clip {g.Clip:G3}, KL {(g.Kl > 0 ? $"{g.Kl:G3} to the starting weights, held on the {reference!.Device}" : "off")}");
        Console.WriteLine($"samples:   groups of {g.Sampling.Samples} on the {grpo.SamplerDevice}, up to {g.Sampling.MaxNewTokens} new tokens, " +
                          $"weights put into the sampler every {g.Sampling.SyncEvery} step(s)");
        var opened = grpo;
        return new ObjectiveRun
        {
            Batches = opened.Rollout,
            Evaluation = () => opened.Evaluate(state.Step, data.EvalPrompts),
            StepDone = opened.StepDone,
            HigherIsBetter = true,
            Failure = () => opened.Failure,
            Owned = new Owned(reference is null ? [opened] : [opened, reference]),
        };
    }
}
