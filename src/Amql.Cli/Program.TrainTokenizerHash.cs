using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;

namespace Amql.Cli;

// train: the tokenizer's hash in run.json; a resume after it changed is refused.
// Program.Train.cs calls these at marked places.

internal static partial class Program
{
    /// <summary>
    /// The hash of the tokenizer a run trains with (its tokenizer.json, first 16 hex digits of SHA-256). On a resume,
    /// refused when it differs from the one in run.json: the data would tokenize differently and the checkpoint's rows
    /// would not match the ids. A run from before the hash was recorded resumes unchecked.
    /// </summary>
    private static string? TrainTokenizerHash(string tokenizerDir, string outDir, bool resume)
    {
        string file = Path.Combine(tokenizerDir, "tokenizer.json");
        string? hash = File.Exists(file) ? HashOf(file) : null;
        string runFile = Path.Combine(outDir, "run.json");
        if (resume && hash is not null && File.Exists(runFile) &&
            JsonNode.Parse(File.ReadAllText(runFile))?["tokenizerHash"]?.GetValue<string>() is { } saved && saved != hash)
        {
            throw new CliException($"the tokenizer changed since the run started ({saved} -> {hash}): the data tokenizes differently and the " +
                                   "checkpoint's embedding rows are for the old ids. Start a new run on the container as it is now");
        }
        return hash;
    }
}
