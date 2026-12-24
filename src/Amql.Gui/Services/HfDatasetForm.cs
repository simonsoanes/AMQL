using System.Text;
using Amql.Hf;
using Amql.Hf.Datasets;

namespace Amql.Gui.Services;

/// <summary>
/// The fields of "Add a Hugging Face dataset…", shared by the desktop and text front ends: the dataset (owner/name,
/// an <c>hf://datasets/…</c> spec or a Hub address), and optionally a revision, config, split and file pattern. What
/// they make is the spec a data list keeps (<see cref="HfDatasetRef.Spec"/>); the tools stream its files from the Hub
/// as they read them, so nothing is downloaded first.
/// </summary>
public sealed class HfDatasetForm
{
    public string Dataset { get; set; } = "";
    public string Revision { get; set; } = "";
    public string Config { get; set; } = "";
    public string Split { get; set; } = "";

    /// <summary>A file or glob inside the repository (e.g. <c>data/*.parquet</c>); empty for the config and split's files.</summary>
    public string Files { get; set; } = "";

    /// <summary>The form filled from a spec already in a list (to change it).</summary>
    public static HfDatasetForm From(string spec)
    {
        var form = new HfDatasetForm();
        if (HfDatasetRef.TryParse(spec) is { } r)
        {
            form.Dataset = r.Repo;
            form.Revision = r.Revision == "main" ? "" : r.Revision;
            form.Config = r.Config ?? "";
            form.Split = r.Split ?? "";
            form.Files = r.Path ?? "";
        }
        return form;
    }

    /// <summary>The dataset the fields name, or null with what is wrong. A field left empty keeps what the dataset
    /// text says (a Hub address can carry a revision, config or split).</summary>
    public HfDatasetRef? Build(out string? error)
    {
        error = null;
        string text = Dataset.Trim();
        if (text.Length == 0)
        {
            error = "Name a dataset: owner/name, as on its Hugging Face page.";
            return null;
        }
        var r = HfDatasetRef.TryParse(text) ?? HfDatasetRef.TryParse(HfDatasetRef.Scheme + text.Trim('/'));
        if (r is null)
        {
            error = $"'{text}' is not a dataset's name: owner/name (e.g. stanfordnlp/imdb), or its huggingface.co address.";
            return null;
        }
        if (Revision.Trim() is { Length: > 0 } rev) r = r with { Revision = rev };
        if (Config.Trim() is { Length: > 0 } config) r = r with { Config = config };
        if (Split.Trim() is { Length: > 0 } split) r = r with { Split = split };
        if (Files.Trim().Trim('/') is { Length: > 0 } files) r = r with { Path = files };
        return r;
    }

    /// <summary>What the dataset offers and what these fields would read, for the dialog to show: its configs and
    /// splits with their files and sizes, then the files chosen. Blocks on the Hub (call it off the UI thread).</summary>
    public static string LookUp(HfDatasetRef r, CancellationToken cancel = default)
    {
        var text = new StringBuilder();
        var info = HfDatasets.Describe(r.Spec, cancel);
        text.Append($"{info.Repo} at {info.Commit[..Math.Min(12, info.Commit.Length)]}");
        text.Append(info.Source == "files" ? "" : $" (from the Hub's {info.Source})");
        if (info.Gated)
        {
            text.Append(" · gated: accept its terms on the Hub, and give a token (HF_TOKEN or huggingface-cli login)");
        }
        text.AppendLine();
        foreach (var config in info.Configs)
        {
            text.Append("  ").Append(config.Name).Append(config.IsDefault ? " (default)" : "").Append(": ");
            text.AppendLine(string.Join(", ", config.Splits.Select(s => $"{s.Name} {s.Files} file(s), {HfDownloader.FormatBytes(s.Bytes)}")));
        }
        foreach (var note in info.Notes)
        {
            text.AppendLine(note);
        }
        var chosen = HfDatasets.Resolve(r.Spec, cancel);
        text.Append($"Reads {chosen.Files.Count} file(s), {HfDownloader.FormatBytes(chosen.Files.Sum(f => f.Size))}");
        if (chosen.Config is not null)
        {
            text.Append($" (config {chosen.Config}, {string.Join(", ", chosen.Splits)})");
        }
        text.AppendLine(", streamed as they are used: nothing is saved on this computer.");
        foreach (var f in chosen.Files.Take(5))
        {
            text.AppendLine($"  {f.Path}  {HfDownloader.FormatBytes(f.Size)}");
        }
        if (chosen.Files.Count > 5)
        {
            text.AppendLine($"  … and {chosen.Files.Count - 5} more");
        }
        foreach (var note in chosen.Notes)
        {
            text.AppendLine(note);
        }
        return text.ToString().TrimEnd();
    }
}
