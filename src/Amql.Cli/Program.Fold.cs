using Amql.Merge;

namespace Amql.Cli;

// ── fold: LoRAs added into the stored weights and Entail adapters attached, as a new container ──

internal static partial class Program
{
    /// <summary><c>fold &lt;container&gt; [--lora &lt;dir&gt;,…] [--adapter &lt;dir&gt;,…] --out &lt;dir&gt;</c>: writes a new
    /// container with the LoRAs (each at weight 1) added into its stored weights as the live merge holds them, and
    /// the Entail adapters attached after those it carries (<see cref="ContainerFold"/>). An adapter is named by its
    /// folder, without an upload's <c>@version</c>, as a server names it. The merge it reproduces is the default
    /// device one (weights held fp16/bf16): a model served from a <c>--gpu-format</c>-converted copy holds another
    /// form, so a fold is outside what that serving computes (docs/server.md, "Folding adapters into the container").</summary>
    private static int Fold(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("fold requires a container directory, e.g. 'amql-cli fold <container> --lora <dir> --out <dir>'");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("fold requires '--out <dir>' (a new folder)");
        var loras = Dirs(OptionValue(args, "--lora")).Select(d => new FoldLora(AdapterName(d), d)).ToList();
        var entail = Dirs(OptionValue(args, "--adapter")).Select(d => new FoldEntail(AdapterName(d), d)).ToList();
        if (loras.Count + entail.Count == 0)
            throw new CliException("fold requires '--lora <dir>,…' or '--adapter <dir>,…'");
        var report = ContainerFold.Fold(containerDir, loras, entail, outDir);
        foreach (var (key, stored) in report.Tensors)
            Console.WriteLine($"folded:     {key} ({stored})");
        foreach (var note in report.Notes)
            Console.WriteLine($"note:       {note}");
        if (entail.Count > 0)
            Console.WriteLine($"adapters:   {string.Join(", ", report.Adapters)} (run in that order beside the model)");
        Console.WriteLine($"wrote:      {report.Container} ({report.Segments.Count} segment(s) rewritten, {report.FilesCopied} file(s) copied unchanged)");
        if (report.Tensors.Count > 0)
            Console.WriteLine("note:       folded as the default device merge (fp16/bf16); a model served from a --gpu-format-converted copy holds another form");
        return 0;

        static List<string> Dirs(string? list) =>
            list is null ? [] : list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
    }

    /// <summary>An adapter's name as a server gives it: its folder's, without an upload's <c>@version</c>.</summary>
    private static string AdapterName(string dir) =>
        Path.GetFileName(Path.GetFullPath(dir).TrimEnd('/', '\\')) is var n && n.IndexOf('@') is > 0 and var at ? n[..at] : n;
}
