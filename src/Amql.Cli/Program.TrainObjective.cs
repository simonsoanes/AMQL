using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Datasets;
using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// train --dpo and train --reward: what the two share. Program.Train.cs calls these at marked places; the options, data
// and opening of each are in Program.TrainDpo.cs and Program.TrainReward.cs.

internal static partial class Program
{
    /// <summary>The data of a run with an objective of its own: preference pairs or prompts with what they expect. The
    /// trainer counts and orders them as sequences, one an item.</summary>
    private sealed class ObjectiveData
    {
        public List<PreferencePair> Pairs { get; } = new();
        public List<PreferencePair> EvalPairs { get; } = new();
        public List<RewardPrompt> Prompts { get; } = new();
        public List<RewardPrompt> EvalPrompts { get; } = new();
    }

    /// <summary>What the trainer is given in place of its own batches and evaluation.</summary>
    private sealed class ObjectiveRun : IDisposable
    {
        public required Func<int, IReadOnlyList<List<int>>, List<TokenBatch>?> Batches { get; init; }
        public required Func<double?> Evaluation { get; init; }
        public required Action<int> StepDone { get; init; }
        public bool HigherIsBetter { get; init; }
        public Func<string?> Failure { get; init; } = () => null;
        public IDisposable? Owned { get; init; }

        public void Dispose() => Owned?.Dispose();
    }

    private static void ObjectiveOptionsFrom(string[] args, TrainOptions o, bool resumed)
    {
        DpoOptionsFrom(args, o, resumed);
        GrpoOptionsFrom(args, o, resumed);
    }

    /// <summary>What <c>--dpo</c> and <c>--reward</c> do not run with, by name (<see cref="Trainer.ObjectiveRefusal"/>).</summary>
    private static ObjectiveData? ObjectiveDataFor(string[] args, TrainOptions o, bool streamed)
    {
        if (Trainer.ObjectiveRefusal(o, TensorParallelRequested(args), o.DataParallel is not null || DataParallelRequested(args), streamed,
                HasOption(args, "--classify"), o.Persona is not null, o.RowMasked || HasOption(args, "--train-rows") || HasOption(args, "--train-expert-routes")) is { } why)
        {
            throw new CliException(why);
        }
        return o.Dpo is null && o.Grpo is null ? null : new ObjectiveData();
    }

    /// <summary>A data file of the run's objective, added to <paramref name="data"/>, as the sequences the trainer counts.</summary>
    private static List<TrainSequence> ReadObjectiveData(string path, ObjectiveData data, bool eval, TrainOptions o, HfTokenizer tokenizer, int? eos, out string summary)
    {
        if (o.Dpo is not null)
        {
            var pairs = ReadPreferencePairs(path, tokenizer.EncodeToIds, o.SeqLen, eos, out summary);
            (eval ? data.EvalPairs : data.Pairs).AddRange(pairs);
            return pairs.Select(p => new TrainSequence(p.Prompt, new bool[p.Prompt.Length])).ToList();
        }
        var prompts = ReadRewardPrompts(path, tokenizer.EncodeToIds, o.SeqLen, o.Grpo!, out summary);
        (eval ? data.EvalPrompts : data.Prompts).AddRange(prompts);
        return prompts.Select(p => new TrainSequence(p.Tokens, new bool[p.Tokens.Length])).ToList();
    }

    /// <summary>A number option; refused when it is given and is not one (<see cref="DoubleOption"/> would take the default).</summary>
    private static double NumberOption(string[] args, string name, double fallback) =>
        !HasOption(args, name) ? fallback
            : double.TryParse(OptionValue(args, name), NumberStyles.Float, CultureInfo.InvariantCulture, out double value) ? value
            : throw new CliException($"{name} {OptionValue(args, name)}: not a number");

    private static string ObjectiveNoun(TrainOptions o) => o.Dpo is not null ? "pairs" : "prompts";

    /// <summary>What <c>run.json</c> records of the objective; the options themselves are in the run's state.</summary>
    private static JsonObject ObjectiveRunRecord(TrainOptions o, Vindex3Container container) => new()
    {
        ["kind"] = o.Dpo is not null ? "dpo" : "grpo",
        // The KL penalty's reference is the container (and --patch) as it is now; a resume checks that it still is.
        ["referenceWeights"] = o.Grpo is { Kl: > 0 } ? ContainerWeightsHash(container) : null,
    };

    /// <summary>The objective opened, before the first step: DPO's reference log-probabilities (null: a pause was asked for
    /// while they were computed), GRPO's sampler, reference and scorer.</summary>
    private static ObjectiveRun? OpenObjective(TrainOptions o, ObjectiveData data, TrainState state, string outDir, bool resume, HfTokenizer tokenizer,
        string tokenizerDir, TrainableModel model, Vindex3Container container, ComponentOpPlan plan, OperandStore store, WeightPatch? startPatch,
        PauseControl pause, Action<string, object> log) =>
        o.Dpo is not null ? OpenDpo(o, data, state, outDir, resume, model, pause, log)
            : OpenGrpo(o, data, state, outDir, resume, tokenizer, tokenizerDir, model, container, plan, store, startPatch, pause, log);

    /// <summary>After a session: a run whose scorer failed exits 1 with the reason and the resume command. Null: carry on
    /// as any run does.</summary>
    private static int? ObjectiveEnd(ObjectiveRun run, TrainState final, string containerDir, string outDir)
    {
        if (run.Failure() is not { } why)
        {
            return null;
        }
        if (final.Finished)
        {
            Console.Error.WriteLine($"note:      the last evaluation could not be scored: {why}");
            return null;
        }
        Console.WriteLine();
        Console.WriteLine($"paused at step {final.Step} of {final.Options.Steps}: {why}. Once the scorer works, continue with:");
        Console.WriteLine($"  amql-cli train {containerDir} --out {outDir} --resume");
        return ExitNegativeResult;
    }

    private static void PrintObjective(string kind, JsonObject node)
    {
        double D(string name) => node[name] is JsonValue v && v.TryGetValue(out double d) ? d : double.NaN;
        switch (kind)
        {
            case "dpo":
                Console.WriteLine($"  dpo     {node["pairs"]} pairs  margin {D("margin"),8:F4}  accuracy {D("accuracy"):P0}  " +
                                  $"log-prob against the start: chosen {D("chosenShift"):F3}, rejected {D("rejectedShift"):F3}");
                break;
            case "dpo-eval":
                Console.WriteLine($"dpo-eval  loss {D("loss"):F4}  margin {D("margin"):F4}  accuracy {D("accuracy"):P1} of {node["pairs"]} pairs  (step {node["step"]})");
                break;
            case "dpo-reference":
                Console.WriteLine($"reference: log-probabilities of {node["pairs"]} pairs and {node["evalPairs"]} evaluation pairs at the starting weights " +
                                  ((bool)node["computed"]! ? $"computed in {D("seconds"):F1} s" : "read from the run folder"));
                break;
            case "grpo":
                Console.WriteLine($"  grpo    reward {D("meanReward"):F4} ({D("minReward"):G3} to {D("maxReward"):G3})  {node["zeroGroups"]} of {node["groups"]} groups " +
                                  $"without a difference  clipped {D("clippedShare"):P1}" + (node["kl"] is JsonValue ? $"  KL {D("kl"):F5}" : ""));
                break;
            case "grpo-eval":
                Console.WriteLine($"grpo-eval reward {D("meanReward"):F4} over {node["sequences"]} continuations (mean {D("meanLength"):F0} tokens)  (step {node["step"]})");
                break;
        }
    }

    private static void PrintSamples(SampleRecord r) =>
        Console.WriteLine($"rollout {r.Step,5}  {r.Sequences} seqs  {r.Tokens:N0} tokens (mean {r.MeanLength:F0}, {r.Stopped:P0} stopped)  " +
                          $"sample {r.SampleSeconds:F1} s  score {r.ScoreSeconds:F1} s" + (r.SyncSeconds > 0 ? $"  sync {r.SyncSeconds:F1} s" : ""));

    /// <summary>The lines of a JSONL file (or the rows of a Parquet file, local or a dataset's) as objects, blank
    /// ones left out, with their line numbers.</summary>
    private static IEnumerable<(int Line, JsonObject Object)> JsonLines(string path)
    {
        int line = 0;
        foreach (var raw in DataFiles.Records(path))
        {
            line++;
            if (raw.Trim().Length == 0)
            {
                continue;
            }
            JsonObject? o;
            try
            {
                o = JsonNode.Parse(raw) as JsonObject;
            }
            catch (JsonException e)
            {
                throw new CliException($"{path}:{line}: not JSON ({e.Message})");
            }
            yield return (line, o ?? throw new CliException($"{path}:{line}: not a JSON object"));
        }
    }

    /// <summary>A string field of a data line; null when it is not there or null.</summary>
    private static string? TextField(JsonObject o, string name, string path, int line) => o[name] switch
    {
        null => null,
        JsonValue v when v.GetValueKind() == JsonValueKind.String => (string)v!,
        _ => throw new CliException($"{path}:{line}: \"{name}\" is not a string"),
    };
}
