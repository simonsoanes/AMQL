using Amql.Merge;

namespace Amql.Cli;

// expert-add / expert-merge: a new named expert in every routed layer, as an amql-expert-v1 adapter or merged into a new
// version of the container (docs/expert-training.md, "Adding an expert").

internal static partial class Program
{
    /// <summary>
    /// <c>expert-add &lt;container&gt; --name N (--from &lt;concept&gt; | --from-experts L:E,…) (--adapter &lt;dir&gt; | --out &lt;container&gt;)</c>:
    /// each routed layer's new expert copied from the concept's strongest expert there (or the one named), with its router row.
    /// </summary>
    private static int AddExpert(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("expert-add requires a container directory");
        string name = OptionValue(args, "--name") ?? throw new CliException("expert-add requires --name <name>: the new expert's name, a concept of the expert map once merged");
        string? concept = OptionValue(args, "--from");
        var from = OptionValues(args, "--from-experts");
        if (concept is null && from.Count == 0)
            throw new CliException("expert-add requires --from <concept> (its strongest expert in each layer is copied) or --from-experts <layer:expert>,… for every routed layer");
        string? adapter = OptionValue(args, "--adapter"), outDir = OptionValue(args, "--out");
        if ((adapter is null) == (outDir is null))
            throw new CliException("expert-add writes either an adapter (--adapter <dir>) or a new container with the expert in it (--out <dir>): name one");
        var made = NewExpert.Make(containerDir, name, concept, from);
        Console.WriteLine($"expert:    '{name}' from {(concept is null ? "the experts named" : $"'{concept}'")}, a copy in each of {made.Layers.Count} routed layers " +
                          $"(sources {string.Join(", ", made.Layers.Select(l => $"{l.Index}:{l.Source}"))})");
        if (adapter is not null)
        {
            made.Save(adapter);
            Console.WriteLine($"adapter:   {adapter} ({made.Layers.Sum(l => l.Pieces.Sum(p => p.Bytes.LongLength)):N0} bytes); merge it with expert-merge, or give it to a server");
            return 0;
        }
        return Merged(NewExpert.Merge(containerDir, [made], outDir!));
    }

    /// <summary><c>expert-merge &lt;container&gt; --adapter &lt;dir&gt;… --out &lt;container&gt;</c>: expert adapters merged as new experts.</summary>
    private static int MergeExperts(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("expert-merge requires a container directory");
        var dirs = OptionValues(args, "--adapter");
        if (dirs.Count == 0)
            throw new CliException("expert-merge requires --adapter <dir> (an amql-expert-v1 adapter; repeat for more)");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("expert-merge requires --out <dir>: the new container");
        return Merged(NewExpert.Merge(containerDir, dirs.Select(ExpertAdapter.Load).ToList(), outDir));
    }

    private static int Merged(NewExpertReport report)
    {
        foreach (var (name, index) in report.Experts)
            Console.WriteLine($"merged:    '{name}' is expert {index} of every routed layer");
        Console.WriteLine($"container: {report.Container}: {report.ExpertsNow} experts a routed layer; {report.Segments.Count} segment(s) rewritten" +
                          (report.MapUpdated ? "; the expert map names the new expert(s)" : ""));
        foreach (var note in report.Notes)
            Console.WriteLine($"note:      {note}");
        var first = report.Experts[0];
        Console.WriteLine($"next:      train it with --train-experts {(report.MapUpdated ? $"{first.Name}:<routed layers>" : $"<layer>:{first.Index}")} --train-expert-routes");
        return 0;
    }
}
