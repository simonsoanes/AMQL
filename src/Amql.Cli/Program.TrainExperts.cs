using Amql.Inference;
using Amql.Train;

namespace Amql.Cli;

// train --train-experts <layer:expert|concept[:N]>[,...]: only the chosen routed experts learn (docs/expert-training.md).
// Program.Train.cs calls this at a marked place.

internal static partial class Program
{
    /// <summary>
    /// <c>--train-experts</c> on a new run: the experts (<see cref="ExpertSelection"/>), each as <c>layer:expert</c> or a concept
    /// of the container's expert map, and the selection narrowed to their gate, up and down projections. Fixed for the run, so a
    /// resume takes them from the checkpoint.
    /// </summary>
    private static void TrainExpertsFrom(string[] args, TrainOptions o, bool resume, string containerDir, ComponentOpPlan plan)
    {
        var specs = OptionValues(args, "--train-experts");
        if (specs.Count == 0)
        {
            if (resume && o.TrainExperts is { Count: > 0 } kept)
            {
                Console.WriteLine($"experts:   {string.Join(", ", kept)} (kept from the run's start)");
            }
            return;
        }
        if (resume)
        {
            throw new CliException("--train-experts cannot change on a resumed run (the run keeps the experts it started with)");
        }
        if (HasOption(args, "--train-only") || HasOption(args, "--freeze") || HasOption(args, "--train-rows"))
        {
            throw new CliException("--train-experts is the run's whole selection; it does not combine with --train-only, --freeze or --train-rows");
        }
        IReadOnlyList<ExpertChoice> chosen;
        try
        {
            chosen = ExpertSelection.Resolve(specs, plan, ExpertMap.Of(containerDir), Console.WriteLine);
        }
        catch (ArgumentException e)
        {
            throw new CliException($"--train-experts: {e.Message}");
        }
        o.TrainExperts = chosen.Select(c => c.ToString()).ToList();
        o.TrainPatterns = ExpertSelection.Patterns(chosen, plan);
        Console.WriteLine($"experts:   training {chosen.Count} expert(s), {o.TrainPatterns.Count} weights: {string.Join(", ", o.TrainExperts)}; " +
                          "the router and every other weight stay as they are");
    }
}
