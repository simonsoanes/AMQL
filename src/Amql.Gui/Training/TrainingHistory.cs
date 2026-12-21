using System.IO;
using System.Text.Json;
using Amql.Gui.Services;

namespace Amql.Gui.Training;

// The Train page's history of configurations, without any UI; the tests compile this file on its own (with
// Services/SettingsHistory.cs and TrainingModel.cs).

/// <summary>One configuration of the Train page as it was: the settings, whether the run name follows the model and
/// data, and, with classification on, the text of the rules file then.</summary>
public sealed class TrainingSnapshot
{
    public TrainingSettings Settings { get; set; } = new();

    public bool AutoName { get; set; } = true;

    /// <summary>The rules file's content when the snapshot was taken (classification on and the file readable), so
    /// stepping back brings back the rules as they were, not only their path; null otherwise.</summary>
    public string? RulesText { get; set; }
}

/// <summary>
/// The configurations the Train page was started with or left at, newest last (<c>training-history.json</c> beside
/// Studio's settings file): an entry when a run starts ("started run x") and when the page is left, or the app closed,
/// with the form changed from the entry it shows ("edited"). Stepping back loads an entry; changing what it loaded and
/// leaving makes a new newest entry, never rewriting the old one.
/// </summary>
public sealed class TrainingHistory
{
    public const string FileName = "training-history.json";

    /// <summary>The largest rules file kept in a snapshot (rules files are a few kilobytes).</summary>
    public const int MaxRulesBytes = 4 << 20;

    public TrainingHistory(string path, int capacity = 200) => Entries = new SettingsHistory<TrainingSnapshot>(path, capacity);

    public SettingsHistory<TrainingSnapshot> Entries { get; }

    /// <summary>The form now, as a snapshot: a copy of the settings, and the rules file's text when classification is on.</summary>
    public static TrainingSnapshot Take(TrainingSettings settings, bool autoName)
    {
        var copy = settings.Clone();
        copy.Classify.ServerUrl = null;
        return new TrainingSnapshot { Settings = copy, AutoName = autoName, RulesText = settings.Classifying ? ReadRules(settings.Classify.RulesFile) : null };
    }

    /// <summary>The text of a rules file, or null when it is not there, too large or unreadable.</summary>
    public static string? ReadRules(string path)
    {
        try
        {
            path = path.Trim();
            if (path.Length == 0 || !File.Exists(path) || new FileInfo(path).Length > MaxRulesBytes)
            {
                return null;
            }
            return File.ReadAllText(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return null;
        }
    }

    /// <summary>A run started with these settings: kept as "started run &lt;name&gt;" (unless the newest entry is the same).</summary>
    public bool RecordStart(TrainingSettings settings, bool autoName)
    {
        string name = Path.GetFileName(settings.RunDirectory.Trim().TrimEnd('/', '\\'));
        return Entries.Record(Take(settings, autoName), name.Length > 0 ? $"started run {name}" : "started a run");
    }

    /// <summary>
    /// The page is being left: keeps the form as "edited" when it differs from the entry shown (or there is none). A
    /// run name that only follows the model and data is not a change on its own: it moves on whenever a run takes the
    /// folder. Returns whether an entry was made.
    /// </summary>
    public bool RecordEdited(TrainingSettings settings, bool autoName)
    {
        var now = Take(settings, autoName);
        if (Entries.Current is { } shown && Same(shown.Value, now))
        {
            return false;
        }
        return Entries.Record(now, "edited");
    }

    /// <summary>True when two snapshots are the same configuration (an automatic run name aside).</summary>
    public static bool Same(TrainingSnapshot a, TrainingSnapshot b) => Comparable(a) == Comparable(b);

    private static string Comparable(TrainingSnapshot s)
    {
        var copy = new TrainingSnapshot { Settings = s.Settings.Clone(), AutoName = s.AutoName, RulesText = s.RulesText };
        if (copy.AutoName)
        {
            copy.Settings.RunDirectory = "";
        }
        copy.Settings.Classify.ServerUrl = null;
        return JsonSerializer.Serialize(copy);
    }

    /// <summary>
    /// Steps back (<paramref name="later"/> false) or forward. A form edited since the entry it shows is first kept as a
    /// new newest entry, so the edit is not lost, and the step is taken from the entry it was edited from: Earlier then
    /// loads that entry itself (the configuration before the edit), Later the one after it. Returns the entry to load,
    /// or null (nothing moves) at the end of the history.
    /// </summary>
    public SettingsHistory<TrainingSnapshot>.Entry? Step(TrainingSettings settings, bool autoName, bool later)
    {
        int from = Entries.Index, count = Entries.Count;
        if (RecordEdited(settings, autoName) && from >= 0)
        {
            // Recording past the capacity drops the oldest entries: the one edited from moves down by as many (and
            // when it was dropped itself, the oldest kept stands in for it).
            from -= count + 1 - Entries.Count;
            Entries.MoveTo(Math.Max(from, 0));
            return later ? Entries.Later() : Entries.Current;
        }
        return later ? Entries.Later() : Entries.Earlier();
    }
}
