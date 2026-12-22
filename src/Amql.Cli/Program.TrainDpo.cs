using System.Globalization;
using Amql.Train;

namespace Amql.Cli;

// ── train --dpo: preference training (docs/training.md, "Preference training (DPO)") ──

internal static partial class Program
{
    /// <summary><c>--dpo</c> and <c>--dpo-beta</c>: fixed when a run starts.</summary>
    private static void DpoOptionsFrom(string[] args, TrainOptions o, bool resumed)
    {
        bool asked = HasOption(args, "--dpo"), beta = HasOption(args, "--dpo-beta");
        if (resumed)
        {
            if (beta || (asked && o.Dpo is null))
            {
                throw new CliException($"{(beta ? "--dpo-beta" : "--dpo")} cannot change on a resumed run: start a new run instead");
            }
            return;
        }
        if (!asked)
        {
            if (beta)
            {
                throw new CliException("--dpo-beta is for preference training: add --dpo");
            }
            return;
        }
        o.Dpo = new DpoOptions { Beta = NumberOption(args, "--dpo-beta", 0.1) };
        if (!(o.Dpo.Beta > 0) || !double.IsFinite(o.Dpo.Beta))
        {
            throw new CliException($"--dpo-beta {o.Dpo.Beta.ToString(CultureInfo.InvariantCulture)}: above 0");
        }
    }

    /// <summary>
    /// Preference pairs: JSONL of <c>{"prompt", "chosen", "rejected"}</c>, the prompt used as written (render it with the
    /// chat template first). <paramref name="eos"/> ends both completions. A prompt that does not fit loses its start, the
    /// same tokens for both completions (room for the longer), so the two are still answers to one prompt. A pair whose
    /// completions are the same tokens teaches nothing (its two gradients cancel) and is left out and counted.
    /// </summary>
    private static List<PreferencePair> ReadPreferencePairs(string path, Func<string, IReadOnlyList<int>> encode, int seqLen, int? eos, out string summary)
    {
        var result = new List<PreferencePair>();
        int cut = 0, same = 0;
        foreach (var (line, o) in JsonLines(path))
        {
            if (TextField(o, "prompt", path, line) is not { } promptText || TextField(o, "chosen", path, line) is not { } chosenText ||
                TextField(o, "rejected", path, line) is not { } rejectedText)
            {
                throw new CliException($"{path}:{line}: --dpo needs \"prompt\" (already rendered with its chat template), \"chosen\" and \"rejected\" on each line");
            }
            var prompt = encode(promptText).ToArray();
            int[] Completion(string name, string text)
            {
                int[] tokens = [.. encode(text), .. eos is { } stop ? new[] { stop } : []];
                return tokens.Length == 0 ? throw new CliException($"{path}:{line}: empty \"{name}\"")
                    : tokens.Length > seqLen ? throw new CliException($"{path}:{line}: \"{name}\" alone is {tokens.Length} tokens, longer than --seq-len {seqLen}")
                    : tokens;
            }
            var chosen = Completion("chosen", chosenText);
            var rejected = Completion("rejected", rejectedText);
            if (prompt.Length == 0)
            {
                throw new CliException($"{path}:{line}: empty prompt");
            }
            if (chosen.AsSpan().SequenceEqual(rejected))
            {
                same++;
                continue;
            }
            int keep = Math.Min(prompt.Length, seqLen + 1 - Math.Max(chosen.Length, rejected.Length));
            cut += keep < prompt.Length ? 1 : 0;
            result.Add(new PreferencePair(prompt[^keep..], chosen, rejected));
        }
        if (result.Count == 0)
        {
            throw new CliException($"{path}: no pairs{(same > 0 ? $" ({same} with the same chosen and rejected completion)" : "")}");
        }
        summary = $"{result.Count} pairs, {result.Sum(p => (long)p.Chosen.Length + p.Rejected.Length):N0} completion tokens" +
                  (cut > 0 ? $" ({cut} prompts cut at the start to fit)" : "") +
                  (same > 0 ? $" ({same} pairs left out: chosen and rejected are the same)" : "");
        return result;
    }

    private static ObjectiveRun? OpenDpo(TrainOptions o, ObjectiveData data, TrainState state, string outDir, bool resume, TrainableModel model,
        PauseControl pause, Action<string, object> log)
    {
        Console.WriteLine($"objective: DPO, beta {o.Dpo!.Beta:G4}; {o.Batch} pairs ({2 * o.Batch} sequences) a forward pass");
        var dpo = new DpoTrainer(model, data.Pairs, data.EvalPairs, o.Dpo, o.Batch, log);
        try
        {
            if (!dpo.PrepareReference(outDir, resume, pause))
            {
                return null;
            }
        }
        catch (InvalidDataException e)
        {
            throw new CliException(e.Message);
        }
        return new ObjectiveRun { Batches = dpo.Batches, Evaluation = () => dpo.Evaluate(state.Step), StepDone = dpo.StepDone };
    }
}
