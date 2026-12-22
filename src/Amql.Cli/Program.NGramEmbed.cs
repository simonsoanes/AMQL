using Amql.Merge;
using Amql.Safetensors;

namespace Amql.Cli;

// ── ngram embed: a hashed n-gram embedding added to a model (docs/ngram-embedding.md) ──

internal static partial class Program
{
    private static int NGramEmbed(string[] args)
    {
        string sub = Arg(args, 0) ?? throw new CliException("ngram embed needs a subcommand: build or remove");
        return sub switch
        {
            "build" => NGramEmbedBuild(args[1..]),
            "remove" => NGramEmbedRemove(args[1..]),
            _ => throw new CliException($"unknown ngram embed subcommand '{sub}' (build, remove)"),
        };
    }

    /// <summary><c>ngram embed build &lt;container&gt; --data FILE|DIR … [--layer 1] [--n 3] [--heads-per-ngram 4]
    /// [--dim 512] [--kernel 4] [--rows-per-head N] [--max-rows-per-head 1M] [--eos TOKEN|ID] [--ext .cs,.txt,.md]
    /// [--sample-bytes N] [--seed 1234] [--dtype f32|bf16] [--replace]</c></summary>
    private static int NGramEmbedBuild(string[] args)
    {
        string container = Arg(args, 0) ?? throw new CliException("ngram embed build needs a container directory");
        var data = RepeatedValues(args, "--data");
        if (data.Count == 0)
        {
            throw new CliException("ngram embed build needs --data <file or folder> (repeatable): the text the table is sized and started from");
        }
        var files = CorpusFiles(data, Extensions(args).Concat([".jsonl", ".json"]).ToArray());
        var defaults = new NgramEmbedOptions { Data = [] };
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var report = NgramEmbed.Build(container, new NgramEmbedOptions
        {
            Data = files,
            Layer = IntOption(args, "--layer", defaults.Layer),
            NgramSize = IntOption(args, "--n", defaults.NgramSize),
            HeadsPerNgram = IntOption(args, "--heads-per-ngram", defaults.HeadsPerNgram),
            EmbedDim = IntOption(args, "--dim", defaults.EmbedDim),
            ConvKernel = IntOption(args, "--kernel", defaults.ConvKernel),
            RowsPerHead = LongOptionOrNull(args, "--rows-per-head"),
            MaxRowsPerHead = LongOptionOrNull(args, "--max-rows-per-head") ?? defaults.MaxRowsPerHead,
            Eos = OptionValue(args, "--eos"),
            SampleBytes = LongOptionOrNull(args, "--sample-bytes"),
            Seed = IntOption(args, "--seed", defaults.Seed),
            TableDtype = (OptionValue(args, "--dtype") ?? "f32").ToLowerInvariant() switch
            {
                "f32" => Dtype.F32,
                "bf16" => Dtype.BF16,
                var other => throw new CliException($"--dtype {other}: f32 or bf16"),
            },
            ValueInit = OptionValue(args, "--value-init") is { } vi ? float.Parse(vi, System.Globalization.CultureInfo.InvariantCulture) : 0f,
            Replace = HasOption(args, "--replace"),
            Progress = m => Console.Error.WriteLine($"  {m}"),
        });
        Console.WriteLine($"n-gram embedding added to {report.Container}");
        Console.WriteLine($"  layer {report.Layer}, 2..{report.NgramSize}-grams, {report.Heads} hash heads, {report.EmbedDim} wide");
        Console.WriteLine($"  {report.TableRows:N0} rows ({report.RowsPerHead:N0}+ per head), {report.TableBytes / 1048576.0:F1} MiB");
        Console.WriteLine($"  corpus: {report.Documents:N0} documents, {report.Tokens:N0} tokens; distinct " +
                          string.Join(", ", report.Distinct.Select((d, i) => $"{i + 2}-grams {d:N0}")));
        Console.WriteLine($"  rows holding an n-gram, by head: {string.Join(" ", report.RowsFilled.Select(f => $"{f:P0}"))}");
        Console.WriteLine($"  document separator {report.Eos}; tokenizer {report.TokenizerSha256[..12]}");
        Console.WriteLine($"  the value projection is zero: outputs are unchanged until it is trained " +
                          $"(amql-cli train {container} --train-only '\\.ple\\.' ...). {sw.Elapsed.TotalSeconds:F0} s");
        return 0;
    }

    /// <summary><c>tokenizer apply|generate --apply … --ngram-embed [--ngram-layer 1] [--ngram-n 3] [--ngram-dim 512]
    /// [--ngram-rows-per-head N]</c>: after the tokenizer is in, a hashed n-gram embedding over it, sized and started
    /// from the run's --data. A container that has one already had it re-hashed by the change: it is kept.</summary>
    private static string TokenizerNgramEmbed(string container, string[] args, bool json)
    {
        var data = RepeatedValues(args, "--data");
        if (data.Count == 0)
        {
            throw new CliException("--ngram-embed builds the table from --data <file>: give the text");
        }
        var graph = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(container, "system_graph.json")))!;
        if (graph["components"]!.AsArray().Any(c => c!["execution"]?["ngram_embedding"] is not null))
        {
            return "kept (re-hashed with the tokenizer)";
        }
        var defaults = new NgramEmbedOptions { Data = [] };
        var report = NgramEmbed.Build(container, new NgramEmbedOptions
        {
            Data = CorpusFiles(data, Extensions(args).Concat([".jsonl", ".json"]).ToArray()),
            Layer = IntOption(args, "--ngram-layer", defaults.Layer),
            NgramSize = IntOption(args, "--ngram-n", defaults.NgramSize),
            EmbedDim = IntOption(args, "--ngram-dim", defaults.EmbedDim),
            RowsPerHead = LongOptionOrNull(args, "--ngram-rows-per-head"),
            SampleBytes = LongOptionOrNull(args, "--sample-bytes"),
            Progress = json ? null : m => Console.WriteLine($"ngram:  {m}"),
        });
        string line = $"built on layer {report.Layer}: {report.Heads} heads, {report.TableRows} rows, {report.TableBytes / 1048576.0:F1} MiB; " +
                      "its value projection is zero until trained";
        if (!json)
        {
            Console.WriteLine($"n-gram embedding: {line}");
        }
        return line;
    }

    /// <summary><c>ngram embed remove &lt;container&gt;</c></summary>
    private static int NGramEmbedRemove(string[] args)
    {
        string container = Arg(args, 0) ?? throw new CliException("ngram embed remove needs a container directory");
        Console.WriteLine($"removed {NgramEmbed.Remove(container)} from {Path.GetFullPath(container)}");
        return 0;
    }
}
