using System.IO;
using System.Net.Http;
using Amql.Classify;
using Amql.Gui.Model;
using Amql.Gui.Run;
using Amql.Gui.Services;
using Amql.Gui.Training;

namespace Amql.Gui.Classify;

// The app's side of the Classify page's model: amql-cli and the UI thread for the session, where runs and the
// history are kept, and the few things done in-process (detection, listing the server's models). Not compiled into
// the tests, which give the session a launcher of their own.

public sealed partial class ClassifySession
{
    /// <summary>The one run the app shows; a second cannot start while it is going.</summary>
    public static ClassifySession Instance { get; } = new();

    static partial void DefaultLauncher(ref ClassifyLauncher? launcher) =>
        launcher = (arguments, environment, onLine, cancel) =>
        {
            ToolLocator.Refresh();      // pick up a build made since the app started
            // The project's global settings are for inference commands and are not passed: the command line shown is the
            // whole of what runs. The key is in the environment only.
            return CliRunner.RunAsync(new CliSettings(), ClassifyArguments.Command, arguments, onLine, null, cancel,
                machineProgress: false, environment: environment);
        };

    static partial void DefaultPost(ref Action<Action>? post) => post = UiThread.Run;
}

/// <summary>The Classify page's folders, files and in-process helpers.</summary>
public static class ClassifyTools
{
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(15) };

    private static ClassifyPageSettings Saved => AppSettings.Current.Classify;

    /// <summary>Where runs go when the settings do not say: classify-runs beside the training runs' folder.</summary>
    public static string DefaultRunsFolder() =>
        ToolLocator.RepoRoot is { } repo ? Path.Combine(repo, "classify-runs") : Path.Combine(ToolLocator.Workspace, "classify-runs");

    public static string RunsFolder => RunsFolderOf(Saved);

    /// <summary>The runs folder of these settings (the Classify page's, or a pipeline stage's).</summary>
    public static string RunsFolderOf(ClassifyPageSettings s) => s.RunsFolder is { Length: > 0 } chosen ? chosen : DefaultRunsFolder();

    /// <summary>The new run's folder, or empty when it has no name.</summary>
    public static string RunDirectory => RunDirectoryOf(Saved);

    public static string RunDirectoryOf(ClassifyPageSettings s) => s.RunName.Trim().Length == 0 ? "" : Path.Combine(RunsFolderOf(s), s.RunName.Trim());

    /// <summary>Where the working copy of the rules is written for a run when it is not saved in a file of its own.</summary>
    public static string StagingRulesPath => Path.Combine(AppSettings.Folder, "classify", "working" + ClassifyRules.Extension);

    /// <summary>A name for a new run after the rules and the first data file that no folder in the runs folder has yet.</summary>
    public static string SuggestName(ClassifyRules? rules, string? firstData) => SuggestName(Saved, rules, firstData);

    public static string SuggestName(ClassifyPageSettings settings, ClassifyRules? rules, string? firstData)
    {
        string stem = string.Join("-", new[] { rules?.Name, firstData is { Length: > 0 } d ? Amql.Hf.Datasets.DataFiles.Stem(d) : null }
            .Where(s => !string.IsNullOrWhiteSpace(s)).Select(s => Clean(s!)));
        return TrainingRuns.Free(RunsFolderOf(settings), stem.Length == 0 ? "classify" : stem);
    }

    private static string Clean(string name)
    {
        var invalid = Path.GetInvalidFileNameChars();
        return new string(name.Select(c => invalid.Contains(c) || char.IsWhiteSpace(c) ? '-' : c).ToArray()).Trim('.', '-');
    }

    /// <summary>
    /// The rules file a run or a preview is given: the rules file when the working copy is saved there unchanged,
    /// else the working copy written to <see cref="StagingRulesPath"/>.
    /// </summary>
    public static string RulesFileFor(ClassifyRules working) => RulesFileFor(Saved, working, StagingRulesPath);

    /// <summary><see cref="RulesFileFor(ClassifyRules)"/> for these settings, the working copy written to <paramref name="staging"/>.</summary>
    public static string RulesFileFor(ClassifyPageSettings s, ClassifyRules working, string staging)
    {
        string file = s.RulesFile.Trim();
        if (file.Length > 0 && File.Exists(file) && !Differs(working, file))
        {
            return Path.GetFullPath(file);
        }
        Directory.CreateDirectory(Path.GetDirectoryName(staging)!);
        working.Save(staging);
        return staging;
    }

    /// <summary>True when <paramref name="working"/> is not what <paramref name="file"/> holds (or the file cannot be read).</summary>
    public static bool Differs(ClassifyRules working, string file)
    {
        try
        {
            return !File.Exists(file) || ClassifyRules.Load(file).ToJsonText() != working.ToJsonText();
        }
        catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException)
        {
            return true;
        }
    }

    /// <summary>The working copy of the rules: the one kept in the settings, else the rules file, else new rules.</summary>
    public static ClassifyRules LoadWorking() => LoadWorking(Saved);

    public static ClassifyRules LoadWorking(ClassifyPageSettings settings)
    {
        var Saved = settings;     // the settings read here, by the name the rest of the class reads them by
        if (Saved.RulesJson is { Length: > 0 } json)
        {
            try
            {
                return ClassifyRules.Parse(json);
            }
            catch (ClassifyRulesException)
            {
                // a damaged copy falls back to the file
            }
        }
        if (Saved.RulesFile is { Length: > 0 } file && File.Exists(file))
        {
            try
            {
                return ClassifyRules.Load(file);
            }
            catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException)
            {
            }
        }
        return new ClassifyRules();
    }

    /// <summary>Detects a file's layout off the UI thread, with the rules' input overrides; the error in words when it cannot.</summary>
    public static async Task<(DetectedData? Data, string? Error)> DetectAsync(string path, InputOptions? overrides)
    {
        try
        {
            var data = await Task.Run(() => DataFormat.Detect(path, ClassifyArguments.DefaultDetectRows, overrides));
            return (data, null);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException or System.Text.Json.JsonException
                                      or FormatException or InvalidOperationException or ArgumentException
                                      or HttpRequestException or NotSupportedException)
        {
            return (null, e.Message);
        }
    }

    /// <summary>The server a run in <paramref name="runDirectory"/> asks (from the rules it ran with) and the key Studio
    /// holds for it: what a resume is given.</summary>
    public static (string? Server, string? Key) ServerOfRun(string runDirectory)
    {
        try
        {
            string path = Path.Combine(runDirectory, ClassifyRuns.RulesFile);
            string? server = File.Exists(path) ? ClassifyRules.Load(path).Classifier.Server : null;
            return string.IsNullOrWhiteSpace(server) ? (null, null) : (server, ClassifierServers.KeyFor(server));
        }
        catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException)
        {
            return (null, null);
        }
    }

    /// <summary>Puts an output's blocks into the Train page's data files (replacing them), and its held-out block, when
    /// given, into the held-out file, and saves the settings. The Train page's classification during training is left
    /// as it was: the blocks are ordinary JSONL.</summary>
    public static void TrainOn(IReadOnlyList<string> files, string? heldOut = null)
    {
        ClassifyTrainOn.Into(AppSettings.Current.Training.Form, files, heldOut);
        AppSettings.Current.Save();
    }

    /// <summary>The overrides the rules' input section gives detection (null fields detect).</summary>
    public static InputOptions? Overrides(ClassifyRules rules)
    {
        var i = rules.Input;
        bool any = !string.Equals(i.Format, "auto", StringComparison.OrdinalIgnoreCase) || i.DelimiterChar is not null || i.Header is not null ||
                   !string.IsNullOrWhiteSpace(i.RecordPath);
        return any ? i.ToOptions() : null;
    }

    /// <summary>
    /// The models on a server that can classify (for <c>classify</c>) or decide (for <c>decisions</c>), or the reason
    /// they cannot be listed, in words. Called in-process: it only reads <c>/v1/models</c>.
    /// </summary>
    public static async Task<(List<ServerModel> Models, string? Problem)> ModelsAsync(string url, string? key, bool decisions, CancellationToken cancel = default)
    {
        try
        {
            var all = await ClassifierClient.ListModelsAsync(Http, url, key, cancel);
            var fit = all.Where(m => decisions ? m.CanDecide : m.CanClassify).ToList();
            string? problem = fit.Count > 0 ? null
                : all.Count == 0 ? $"{url} serves no models."
                : $"None of the {all.Count} model{(all.Count == 1 ? "" : "s")} on {url} can {(decisions ? "answer decisions" : "classify")}" +
                  $" ({string.Join(", ", all.Select(m => m.Id))}). Load a {(decisions ? "decision" : "classifier")} model there, or type its name.";
            return (fit, problem);
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return (new List<ServerModel>(), $"{url} did not answer in 15 seconds.");
        }
        catch (Exception e) when (e is HttpRequestException or IOException or InvalidOperationException or System.Text.Json.JsonException or UriFormatException)
        {
            return (new List<ServerModel>(), $"{url} cannot be reached: {e.Message}");
        }
    }
}

/// <summary>
/// The Classify page's history of configurations (<c>classify-history.json</c> beside the settings file): a snapshot
/// when a run starts and when the page is left changed. Stepping loads a snapshot without recording; changing a
/// loaded one and leaving the page (or starting a run) makes a new newest entry.
/// </summary>
public sealed class ClassifyHistory
{
    public static ClassifyHistory Instance { get; } = new(Path.Combine(AppSettings.Folder, "classify-history.json"));

    private readonly SettingsHistory<ClassifySnapshot> _store;

    public ClassifyHistory(string path) => _store = new SettingsHistory<ClassifySnapshot>(path);

    public bool CanEarlier => _store.CanEarlier;

    public bool CanLater => _store.CanLater;

    /// <summary>"3 of 12 · started run x · 2026-12-20 14:02", or "No history yet".</summary>
    public string Describe() => _store.Describe();

    /// <summary>Keeps the page's configuration as the newest entry; false when it equals the newest already.</summary>
    public bool Record(ClassifyPageSettings settings, string what) => _store.Record(ClassifySnapshot.From(settings), what);

    /// <summary>Records the configuration as "edited" when it is not the entry shown (so leaving a configuration that was
    /// only stepped to records nothing).</summary>
    public bool RecordIfChanged(ClassifyPageSettings settings)
    {
        var snapshot = ClassifySnapshot.From(settings);
        return !_store.IsCurrent(snapshot) && _store.Record(snapshot, "edited");
    }

    /// <summary>Moves one entry back and puts it into <paramref name="settings"/>; false at the oldest.</summary>
    public bool Earlier(ClassifyPageSettings settings) => Apply(_store.Earlier(), settings);

    /// <summary>Moves one entry forward and puts it into <paramref name="settings"/>; false at the newest.</summary>
    public bool Later(ClassifyPageSettings settings) => Apply(_store.Later(), settings);

    private static bool Apply(SettingsHistory<ClassifySnapshot>.Entry? entry, ClassifyPageSettings settings)
    {
        if (entry is null)
        {
            return false;
        }
        entry.Value.ApplyTo(settings);
        return true;
    }
}
