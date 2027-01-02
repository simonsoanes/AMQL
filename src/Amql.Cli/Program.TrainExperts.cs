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
        bool routes = HasOption(args, "--train-expert-routes");
        if (specs.Count == 0)
        {
            if (resume && o.TrainExperts is { Count: > 0 } kept)
            {
                Console.WriteLine($"experts:   {string.Join(", ", kept)}{(o.TrainExpertRoutes ? " and their router rows" : "")} (kept from the run's start)");
            }
            if (routes && !resume)
            {
                throw new CliException("--train-expert-routes trains the router rows of the experts --train-experts names: name them");
            }
            if (routes && resume && !o.TrainExpertRoutes)
            {
                throw new CliException("--train-expert-routes cannot be added on a resumed run (the run keeps the weights it started with)");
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
        if (routes && o.Optimizer is not (Optimizer.AdamW or Optimizer.Rowan))
        {
            throw new CliException($"--train-expert-routes is built for Rowan and AdamW, not --optimizer {o.Optimizer.ToString().ToLowerInvariant()}");
        }
        o.TrainExperts = chosen.Select(c => c.ToString()).ToList();
        o.TrainExpertRoutes = routes;
        o.TrainPatterns = ExpertSelection.Patterns(chosen, plan, routes);
        Console.WriteLine($"experts:   training {chosen.Count} expert(s): {string.Join(", ", o.TrainExperts)}; " + (routes
            ? $"with their rows of {ExpertSelection.RouteRows(chosen, plan).Count} router(s), every other row and weight as it is"
            : "the router and every other weight stay as they are"));
    }
}
