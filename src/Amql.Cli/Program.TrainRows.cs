using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;

namespace Amql.Cli;

// train --train-rows new|<file>: the update limited to listed rows of the embedding and untied head (docs/tokenizer-generator.md, "Re-training what changed").
// Program.Train.cs calls these at marked places.

internal static partial class Program
{
    /// <summary>
    /// <c>--train-rows new|&lt;file&gt;</c> on a new run: the rows (from the container's <c>tokenizer-change.json</c>
    /// "new_ids", or a file of ids: a JSON array, or whitespace/comma separated), and the selection narrowed to the
    /// embedding and output projection. Fixed for the run, so a resume takes them from the checkpoint.
    /// </summary>
    private static void TrainRowsFrom(string[] args, TrainOptions o, bool resume, string containerDir, ComponentOpPlan plan)
    {
        string? rows = OptionValue(args, "--train-rows");
        if (rows is null)
        {
            return;
        }
        if (resume)
        {
            throw new CliException("--train-rows cannot change on a resumed run (the run keeps the rows it started with)");
        }
        if (TensorParallelRequested(args))
        {
            throw new CliException("--train-rows (an update limited to rows) is not built across nodes (--tp): train it on one node");
        }
        if (HasOption(args, "--train-only") || HasOption(args, "--freeze"))
        {
            throw new CliException("--train-rows trains the embedding and output head only; it does not combine with --train-only or --freeze");
        }
        if (o.Teacher is not null)
        {
            throw new CliException("--train-rows does not combine with --teacher");
        }
        List<int> ids;
        if (rows == "new")
        {
            string report = Path.Combine(containerDir, TokenizerRemap.ReportFile);
            if (!File.Exists(report))
            {
                throw new CliException($"--train-rows new: {containerDir} has no {TokenizerRemap.ReportFile} (it is written by tokenizer apply and adapt)");
            }
            ids = JsonNode.Parse(File.ReadAllText(report))!["new_ids"]!.AsArray().Select(n => (int)n!).ToList();
        }
        else
        {
            if (!File.Exists(rows))
            {
                throw new CliException($"--train-rows {rows}: give 'new' or a file of token ids");
            }
            string text = File.ReadAllText(rows).Trim();
            try
            {
                ids = text.StartsWith('[')
                    ? JsonNode.Parse(text)!.AsArray().Select(n => (int)n!).ToList()
                    : text.Split([' ', '\t', '\r', '\n', ','], StringSplitOptions.RemoveEmptyEntries).Select(s => int.Parse(s, System.Globalization.CultureInfo.InvariantCulture)).ToList();
            }
            catch (Exception e) when (e is FormatException or System.Text.Json.JsonException or InvalidOperationException)
            {
                throw new CliException($"--train-rows {rows}: not a list of token ids ({e.Message})");
            }
        }
        int vocab = plan.Embedding?.VocabSize ?? 0;
        if (ids.Count == 0)
        {
            throw new CliException("--train-rows: no rows are listed (no new token: nothing to train)");
        }
        if (ids.Any(i => i < 0 || i >= vocab))
        {
            throw new CliException($"--train-rows: ids outside the {vocab}-row embedding ({ids.First(i => i < 0 || i >= vocab)})");
        }
        o.TrainRows = ids.Distinct().Order().ToList();
        o.TrainPatterns = RowUpdateMask.TokenWeightKeys(plan).Select(k => "^" + System.Text.RegularExpressions.Regex.Escape(k) + "$").ToList();
        Console.WriteLine($"rows:      {o.TrainRows.Count:N0} of {vocab:N0} rows of {string.Join(" and ", RowUpdateMask.TokenWeightKeys(plan))} train; every other row and weight is fixed");
    }

    /// <summary>The mask for a run with <see cref="TrainOptions.TrainRows"/>; null without.</summary>
    private static RowUpdateMask? TrainRowMask(TrainOptions o, TrainableModel model) =>
        o.TrainRows is { } rows ? RowUpdateMask.For(model, rows)
        : o.TrainExpertRoutes && o.TrainExperts is { } experts ? RowUpdateMask.ForRows(model, ExpertSelection.RouteRows(ExpertSelection.Parse(experts), model.Plan))
        : null;
}
