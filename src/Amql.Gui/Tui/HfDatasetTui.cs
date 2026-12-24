using System.IO;
using System.Net.Http;
using Amql.Gui.Services;
using Amql.Hf;
using Amql.Hf.Datasets;

namespace Amql.Gui.Tui;

/// <summary>
/// "Add a Hugging Face dataset…" on the text UI's data lists: the dataset's name, then its config and split chosen from
/// what the Hub says it has, then what will be read, to confirm. The list keeps the <c>hf://datasets/…</c> spec; the
/// tools stream its files from the Hub as they read them, so nothing is saved on this computer.
/// </summary>
public static class HfDatasetTui
{
    /// <summary>The spec of the dataset chosen, or null when cancelled.</summary>
    /// <param name="purpose">What the data is for ("to classify", "to train on").</param>
    /// <param name="initial">An entry to change, or null.</param>
    public static string? Ask(string purpose, string? initial = null)
    {
        const string title = "Hugging Face dataset";
        string? text = TuiKit.Ask(title, $"Dataset {purpose}: owner/name, its huggingface.co address, or hf://datasets/owner/name[@rev][/files][?config=…&split=…]",
            initial ?? "", help: "Its files are streamed from the Hub as they are read, never saved here. A gated or private dataset needs HF_TOKEN or huggingface-cli login.");
        if (text is null)
        {
            return null;
        }
        var form = new HfDatasetForm { Dataset = text };
        if (form.Build(out var error) is not { } r)
        {
            TuiKit.Info(title, error ?? "Not a dataset.");
            return null;
        }
        try
        {
            if (r.Path is null)
            {
                var info = HfDatasets.Describe(r.Spec);
                var config = info.Configs.FirstOrDefault(c => c.Name == r.Config);
                if (config is null && info.Configs.Count > 1)
                {
                    int start = Math.Max(0, info.Configs.ToList().FindIndex(c => c.IsDefault));
                    var items = info.Configs.Select(c => $"{c.Name}{(c.IsDefault ? " (default)" : "")}: " +
                        string.Join(", ", c.Splits.Select(s => $"{s.Name} {HfDownloader.FormatBytes(s.Bytes)}"))).ToList();
                    if (TuiKit.Choose($"{r.Repo}: config", items, start, "The subset of the dataset to read.") is not { } ci)
                    {
                        return null;
                    }
                    config = info.Configs[ci];
                    r = r with { Config = config.Name };
                }
                config ??= info.Configs.FirstOrDefault();
                if (config is not null && r.Split is null && config.Splits.Count > 1)
                {
                    var items = config.Splits.Select(s => $"{s.Name}: {s.Files} file(s), {HfDownloader.FormatBytes(s.Bytes)}")
                        .Append("Every split").ToList();
                    int start = Math.Max(0, config.Splits.ToList().FindIndex(s => s.Name == "train"));
                    if (TuiKit.Choose($"{r.Repo}: split", items, start, "The split to read.") is not { } si)
                    {
                        return null;
                    }
                    // "Every split" names them all, in order (split=train,test,…).
                    r = r with { Split = si < config.Splits.Count ? config.Splits[si].Name : string.Join(",", config.Splits.Select(s => s.Name)) };
                }
            }
            string summary = HfDatasetForm.LookUp(r);
            return TuiKit.Confirm(title, summary, "_Add", "_Cancel") ? r.Spec : null;
        }
        catch (Exception e) when (e is IOException or HttpRequestException)
        {
            TuiKit.Error(title, e.Message);
            return null;
        }
    }
}
