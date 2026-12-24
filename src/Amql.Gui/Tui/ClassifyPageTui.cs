// TextView is marked obsolete in favour of a separate editor package; it is still the text area Terminal.Gui ships.
#pragma warning disable CS0618
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Text;
using Amql.Classify;
using Amql.Gui.Classify;
using Amql.Gui.Services;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Amql.Gui.Tui;

/// <summary>
/// Bulk classification from the terminal: the data files with what detection found, the classifier's server and
/// model, the rules file by path with a summary of the rules and what is wrong with them, a preview as a table, and
/// a run with its progress, Pause, Resume and Stop, the earlier runs and the history of configurations. Rules are
/// edited in the desktop window's Classify page or by hand in their file; this page shows them and runs them. It is
/// the desktop page on the same <see cref="ClassifySession"/> and settings, so a run means the same thing in both.
/// </summary>
internal sealed class ClassifyPageTui : ITuiPage, IDisposable
{
    private readonly Shell _shell;
    private readonly View _root = new() { CanFocus = true };
    private readonly ColorLabel _dot = new(TuiKit.Idle) { Text = "●", X = 0, Y = 0, Width = 1 };
    private readonly Label _status = new() { X = 2, Y = 0, Width = Dim.Fill(48), Height = 1 };
    private readonly Label _folder = new() { X = 2, Y = 1, Width = Dim.Fill(), Height = 1 };
    private readonly Label _bar = new() { X = 2, Y = 2, Width = Dim.Fill(), Height = 1 };
    private readonly Label _numbers = new() { X = 2, Y = 3, Width = Dim.Fill(), Height = 1 };
    private readonly Label _outputsLine = new() { X = 2, Y = 4, Width = Dim.Fill(), Height = 1 };
    private readonly Label _labelsLine = new() { X = 2, Y = 5, Width = Dim.Fill(), Height = 1 };
    private readonly Label _message = new() { X = 2, Y = 6, Width = Dim.Fill(), Height = 2 };
    private readonly Button _start, _pause, _resume, _stop;
    private readonly Tabs _tabs;
    private readonly View _outputTab;
    private readonly FieldList _fields = new(3);
    private readonly TextView _rulesText = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(), ReadOnly = true, WordWrap = true };
    private readonly TextView _previewText = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(2), ReadOnly = true };
    private readonly ListView _runList = new() { X = 0, Y = 1, Width = Dim.Fill(), Height = Dim.Fill(2) };
    private readonly ObservableCollection<string> _runRows = new();
    private readonly Label _runsFolder = new() { X = 0, Y = 0, Width = Dim.Fill() };
    private readonly TextView _output = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(), ReadOnly = true };

    private readonly Dictionary<string, (DetectedData? Data, string? Error)> _detected = new(StringComparer.OrdinalIgnoreCase);
    private ClassifyRules _rules = new();
    private IReadOnlyList<string> _columns = [];
    private List<ClassifyRunInfo> _runs = new();
    private List<string> _models = new();
    private string _modelInfo = "";
    private bool _wasActive, _lookedForLiveRun;
    private ClassifyState _lastState;
    private int _detecting, _listing;

    private static ClassifySession Session => ClassifySession.Instance;
    private static ClassifyPageSettings Saved => AppSettings.Current.Classify;
    private static ClassifyHistory History => ClassifyHistory.Instance;

    public ClassifyPageTui(Shell shell)
    {
        _shell = shell;
        _root.Add(_dot, _status, _folder, _bar, _numbers, _outputsLine, _labelsLine, _message);
        _start = TuiKit.Button("Start", Start, Pos.AnchorEnd(46), 0);
        _pause = TuiKit.Button("Pause", () => TuiKit.Guard(Session.Pause), Pos.AnchorEnd(36), 0);
        _resume = TuiKit.Button("Resume", ResumeShown, Pos.AnchorEnd(23), 0);
        _stop = TuiKit.Button("Stop", Stop, Pos.AnchorEnd(11), 0);
        _root.Add(_start, _pause, _resume, _stop);

        _tabs = new Tabs { TabStop = TabBehavior.TabStop, X = 0, Y = 9, Width = Dim.Fill(), Height = Dim.Fill() };

        var settings = new View { Title = "_Settings", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _fields.LabelWidth = 28;
        settings.Add(_fields);
        _fields.Changed += _ => Changed();

        var rules = new View { Title = "R_ules", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        rules.Add(_rulesText);

        var preview = new View { Title = "_Preview", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        var previewButtons = new View { X = 0, Y = Pos.AnchorEnd(1), Width = Dim.Fill(), Height = 1 };
        previewButtons.Add(TuiKit.Button("Preview the first rows", () => TuiKit.GuardAsync(PreviewAsync), 0, 0));
        preview.Add(_previewText, previewButtons);
        _previewText.Text = "Preview classifies the first rows of the first data file and shows what the rules make of each. Nothing is written.";

        var runs = new View { Title = "_Runs", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _runList.SetSource(_runRows);
        _runList.Accepting += (_, e) =>
        {
            e.Handled = true;
            TuiKit.Guard(ShowSelected);
        };
        var buttons = new View { X = 0, Y = Pos.AnchorEnd(1), Width = Dim.Fill(), Height = 1 };
        var resume = TuiKit.Button("Resume", ResumeSelected, 0, 0);
        var show = TuiKit.Button("Show / follow", ShowSelected, Pos.Right(resume) + 1, 0);
        var trainOn = TuiKit.Button("Train on this", TrainOnSelected, Pos.Right(show) + 1, 0);
        var report = TuiKit.Button("Report", ReportSelected, Pos.Right(trainOn) + 1, 0);
        var folder = TuiKit.Button("Runs folder", ChangeRunsFolder, Pos.Right(report) + 1, 0);
        var refresh = TuiKit.Button("Refresh", () => TuiKit.GuardAsync(RefreshRunsAsync), Pos.Right(folder) + 1, 0);
        buttons.Add(resume, show, trainOn, report, folder, refresh);
        runs.Add(_runsFolder, _runList, buttons);

        _outputTab = new View { Title = "_Output", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _outputTab.Add(_output);

        _tabs.Add(settings, rules, preview, runs, _outputTab);
        _root.Add(_tabs);

        LoadRules();
        BuildFields();
        Session.Changed += OnSessionChanged;
        Session.OutputLine += OnOutputLine;
        _output.Text = string.Join("\n", Session.Output);
        _lastState = Session.State;
        _wasActive = Session.IsActive;
        RefreshRun();
        TuiKit.GuardAsync(DetectAllAsync);
        TuiKit.GuardAsync(RefreshModelsAsync);
    }

    public View View => _root;

    public void Shown() => TuiKit.GuardAsync(RefreshRunsAsync);

    public void Focus() => _fields.FocusList();

    /// <summary>Leaving the page keeps the configuration in the history when it changed.</summary>
    public void Hidden()
    {
        History.RecordIfChanged(Saved);
        AppSettings.Current.Save();
    }

    public void Dispose()
    {
        Session.Changed -= OnSessionChanged;
        Session.OutputLine -= OnOutputLine;
    }

    // ── the rules ───────────────────────────────────────────────────────────

    /// <summary>The working copy from the settings (or the rules file), with the chosen server and model in it.</summary>
    private void LoadRules()
    {
        _rules = ClassifyTools.LoadWorking();
        ApplyServer(save: false);
        if (Saved.AutoName && (Saved.DataList.Count > 0 || !string.IsNullOrWhiteSpace(_rules.Name)))
        {
            Saved.RunName = ClassifyTools.SuggestName(_rules, Saved.DataList.FirstOrDefault());
        }
        ShowRules();
    }

    private void SaveWorking()
    {
        Saved.RulesJson = _rules.ToJsonText();
        AppSettings.Current.Save();
        ShowRules();
    }

    private List<string> RuleProblems() => _rules.Validate(_columns.Count > 0 ? _columns.ToList() : null);

    private bool FileDiffers => Saved.RulesFile.Length == 0 || ClassifyTools.Differs(_rules, Saved.RulesFile);

    /// <summary>The Rules tab: where the rules are, what they say, and what is wrong with them.</summary>
    private void ShowRules()
    {
        var sb = new StringBuilder();
        sb.AppendLine("Rules are edited in the desktop window's Classify page, or by hand in their .classify.json file (Settings ▸ Reload from the file");
        sb.AppendLine("takes up a change made by hand). This page shows them, checks them against the data and runs them.");
        sb.AppendLine();
        sb.AppendLine(Saved.RulesFile.Length == 0 ? "Not saved in a file yet (Settings ▸ Save to a file)." : $"File: {Saved.RulesFile}" + (FileDiffers ? "  (changed here, not saved)" : ""));
        sb.AppendLine();
        foreach (var line in ClassifyText.Summary(_rules))
        {
            sb.AppendLine(line);
        }
        sb.AppendLine();
        var problems = RuleProblems();
        if (problems.Count == 0)
        {
            sb.AppendLine("These rules can run.");
        }
        else
        {
            sb.AppendLine("To fix before these rules can run:");
            foreach (var p in problems)
            {
                sb.AppendLine("• " + p);
            }
        }
        _rulesText.Text = sb.ToString();
    }

    private void OpenRulesFile(string path)
    {
        if (path.Length == 0)
        {
            return;
        }
        try
        {
            var rules = ClassifyRules.Load(path);
            History.RecordIfChanged(Saved);
            _rules = rules;
            Saved.RulesFile = Path.GetFullPath(path);
            Saved.AddRecent(path);
            if (rules.Classifier.Server is { Length: > 0 } url)
            {
                if (ClassifierServers.IdOf(url) is { } id)
                {
                    Saved.Server = id;
                }
                else
                {
                    Saved.Server = ClassifierServers.UrlId;
                    Saved.ServerUrl = url;
                }
            }
            if (rules.Classifier.Model is { Length: > 0 } model)
            {
                Saved.Model = model;
            }
            _detected.Clear();
            SaveWorking();
            TuiKit.GuardAsync(DetectAllAsync);
            TuiKit.GuardAsync(RefreshModelsAsync);
        }
        catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException)
        {
            TuiKit.Info("Rules", $"{path} cannot be read as classification rules: {e.Message}");
        }
    }

    private void SaveToFile()
    {
        string path = Saved.RulesFile;
        if (path.Length == 0)
        {
            if (TuiKit.PickSavePath("Save the rules as (a .classify.json file)", (string.IsNullOrWhiteSpace(_rules.Name) ? "rules" : _rules.Name) + ClassifyRules.Extension)
                is not { Length: > 0 } chosen)
            {
                return;
            }
            path = chosen.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? chosen : chosen + ClassifyRules.Extension;
        }
        try
        {
            _rules.Save(path);
            Saved.RulesFile = Path.GetFullPath(path);
            Saved.AddRecent(path);
            SaveWorking();
            TuiKit.Say($"Saved the rules to {path}");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            TuiKit.Info("Rules", $"The rules could not be saved to {path}: {e.Message}");
        }
    }

    private void NewRules()
    {
        if (TuiKit.Choose("New rules", new[]
            {
                "Sort by label: one output for each label you name, the rest into \"other\"",
                "Keep or drop: rows the classifier is sure enough of go to an output to train on",
                "Empty: the classifier's input only; add rules and outputs in the desktop window or the file",
            }, help: "The rules shown now stay in the history (Earlier).") is not { } choice)
        {
            return;
        }
        string server = Resolved()?.Url ?? "";
        ClassifyRules? made = null;
        switch (choice)
        {
            case 0:
                if (TuiKit.Ask("Sort by label", "Labels, separated by commas", "") is { } labels &&
                    labels.Split(',').Select(l => l.Trim()).Where(l => l.Length > 0).ToList() is { Count: > 0 } names)
                {
                    made = ClassifyStarters.SortByLabel(_columns, names, server, Saved.Model);
                }
                break;
            case 1:
                if (TuiKit.Ask("Keep or drop", "Keep at confidence (0 to 1)", "0.8") is { } text &&
                    double.TryParse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double t) && t is >= 0 and <= 1)
                {
                    string? label = TuiKit.Ask("Keep or drop", "Only with the label (optional)", "");
                    made = ClassifyStarters.KeepOrDrop(_columns, server, Saved.Model, t, label);
                }
                break;
            default:
                made = new ClassifyRules
                {
                    Input = new InputSpec { Columns = _columns.ToList() },
                    Classifier = new ClassifierSpec { Server = server, Model = Saved.Model.Length == 0 ? null : Saved.Model, Text = ClassifyStarters.TextTemplate(_columns) },
                };
                break;
        }
        if (made is null)
        {
            return;
        }
        History.RecordIfChanged(Saved);
        _rules = made;
        Saved.RulesFile = "";
        SaveWorking();
    }

    // ── settings ────────────────────────────────────────────────────────────

    private static bool Idle() => !Session.IsActive;

    private static Func<string, string?> OptionalWhole(long min) => s =>
        s.Trim().Length == 0 || long.TryParse(s.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long v) && v >= min
            ? null : $"Enter a whole number, {min} or more, or leave it empty.";

    private (string Url, string? ApiKey)? Resolved() => ClassifierServers.Resolve(Saved.Server, Saved.ServerUrl);

    private void BuildFields()
    {
        var s = Saved;
        var servers = ClassifierServers.Choices(s.Server).Select(c => (c.Label, c.Id)).ToArray();
        if (s.Server.Length == 0 || servers.All(c => c.Id != s.Server))
        {
            s.Server = servers[0].Id;
        }
        _fields.SetFields(new Field[]
        {
            new HeaderField("History", "Every run's configuration, and the page's whenever it is left changed."),
            new ActionField("Earlier configuration", () => Step(later: false),
                "Loads the configuration before the one shown: data, server, model, rules and run settings. The newer ones stay in the history.",
                () => History.Describe() + (History.CanEarlier ? "  ◂" : "")) { IsEnabled = Idle },
            new ActionField("Later configuration", () => Step(later: true), "Loads the configuration after the one shown.",
                () => History.CanLater ? "▸" : "(this is the newest)") { IsEnabled = Idle },

            new HeaderField("Data"),
            new ActionField("Data files", EditDataFiles,
                "CSV, TSV, JSON lines or a JSON document, plain or gzip, of any size: read as one stream, in order. Enter adds, removes or moves them.",
                () => s.DataList.Count switch
                {
                    0 => "(choose)  ▸",
                    1 => Amql.Hf.Datasets.DataFiles.Display(s.DataList[0]) + "  ▸",
                    int n => $"{Amql.Hf.Datasets.DataFiles.Display(s.DataList[0])} and {n - 1} more  ▸",
                }) { IsEnabled = Idle, HelpText = DetectionHelp },
            new ChoiceField<string>("Read as", new[] { ("Detect the format", "auto"), ("CSV", "csv"), ("TSV", "tsv"), ("JSON lines", "jsonl"), ("JSON document", "json"), ("Parquet", "parquet") },
                () => _rules.Input.Format.ToLowerInvariant(), v => { _rules.Input.Format = v; InputChanged(); },
                "Detected from each file's first megabyte unless chosen. Kept in the rules.") { IsEnabled = Idle },
            new TextValueField("Delimiter", () => _rules.Input.Delimiter ?? "", v => { _rules.Input.Delimiter = v.Length == 0 ? null : v; InputChanged(); },
                "One character, or \\t for a tab. Empty: detected.") { IsEnabled = Idle, Placeholder = "detected" },
            new ChoiceField<string>("Header", new[] { ("Detect", ""), ("First line is a header", "true"), ("No header", "false") },
                () => _rules.Input.Header is { } h ? (h ? "true" : "false") : "", v => { _rules.Input.Header = v.Length == 0 ? null : v == "true"; InputChanged(); },
                "Whether the first line of delimited text names the columns.") { IsEnabled = Idle },
            new TextValueField("Record path", () => _rules.Input.RecordPath ?? "", v => { _rules.Input.RecordPath = v.Trim().Length == 0 ? null : v.Trim(); InputChanged(); },
                "For a JSON document whose rows are not the top-level array: the array's path, such as data.items. Empty: found.") { IsEnabled = Idle, Placeholder = "found" },

            new HeaderField("Classifier"),
            new InfoField("Classifier", () => "none: no server, no model, no request",
                "The rules' kind is none: duplicates, the before-rules, the rules and otherwise sort the rows on their columns, and the outputs' shares, limits and held-out rows apply. " +
                "Choose a kind in the rules file (or the desktop window's rules editor) to use a model.") { IsVisible = () => _rules.Classifier.IsNone },
            new ChoiceField<string>("Server", servers, () => s.Server, v => { s.Server = v; ServerChanged(); },
                "This computer's server when it is running, a remote server added with Connect to remote server (in the desktop window), or any server by its address. " +
                "A key is given to amql-cli in the environment, never on the command line.") { IsEnabled = Idle, IsVisible = () => !_rules.Classifier.IsNone },
            new TextValueField("Address", () => s.ServerUrl, v => { s.ServerUrl = v.Trim(); ServerChanged(); },
                "The server's address, such as http://10.0.0.2:8000 (no API key: add a server that needs one with Connect to remote server).")
                { IsEnabled = Idle, IsVisible = () => !_rules.Classifier.IsNone && s.Server == ClassifierServers.UrlId, Placeholder = "http://host:port" },
            new ActionField("Model", ChooseModel, null, () => (s.Model.Length == 0 ? "(choose)" : s.Model) + "  ▸")
                { IsEnabled = Idle, HelpText = () => _modelInfo, IsVisible = () => !_rules.Classifier.IsNone },

            new HeaderField("Rules", "Edited in the desktop window or by hand; the Rules tab shows them."),
            new PathField("Rules file", directory: false, () => s.RulesFile, OpenRulesFile,
                "A .classify.json file. Choosing one loads it as the rules this page runs.") { MustExist = true, IsEnabled = Idle },
            new ActionField("Reload from the file", () => OpenRulesFile(s.RulesFile),
                "Reads the rules file again, for a change made by hand. What was shown stays in the history.") { IsEnabled = () => Idle() && s.RulesFile.Length > 0 },
            new ActionField("Save to a file", SaveToFile, "Writes the rules shown to the rules file (or asks for one).",
                () => FileDiffers ? "changed here, not saved  ▸" : "saved  ▸") { IsEnabled = Idle },
            new ActionField("New rules", NewRules, "Starts new rules: sort by label, keep or drop, or empty.") { IsEnabled = Idle },
            new ActionField("Recent rules files", ChooseRecent, null, () => s.RecentRules.Count == 0 ? "(none yet)" : $"{s.RecentRules.Count}  ▸") { IsEnabled = Idle },
            new InfoField("Problems", () => RuleProblems() is { Count: > 0 } p ? $"{p.Count}: {p[0]}" : "none: these rules can run",
                "The Rules tab lists every one."),

            new HeaderField("Output"),
            new TextValueField("Run name", () => s.RunName, v => { s.RunName = v.Trim(); s.AutoName = v.Trim().Length == 0; })
            {
                IsEnabled = Idle,
                HelpText = () => ClassifyTools.RunDirectory.Length == 0
                    ? "The run's folder holds a folder of blocks for each output, failed/, the log and the rules it ran with."
                    : ClassifyRuns.IsRun(ClassifyTools.RunDirectory) ? $"{ClassifyTools.RunDirectory} already holds a run: Runs ▸ Resume it, or give this one another name."
                    : "Blocks, failed/, the log and the rules go in " + ClassifyTools.RunDirectory,
                Validate = v => v.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ? "A run name is a folder name: it cannot hold \\ / : * ? \" < > |." : null,
            },
            new TextValueField("Rows a request", () => s.Batch?.ToString(CultureInfo.InvariantCulture) ?? "", v => s.Batch = v.Trim().Length == 0 ? null : int.Parse(v.Trim(), CultureInfo.InvariantCulture),
                "--batch for this run (classify only). Empty: the rules' own.") { IsEnabled = Idle, Placeholder = "the rules'", Validate = OptionalWhole(1) },
            new TextValueField("Requests at once", () => s.Concurrency?.ToString(CultureInfo.InvariantCulture) ?? "", v => s.Concurrency = v.Trim().Length == 0 ? null : int.Parse(v.Trim(), CultureInfo.InvariantCulture),
                "--concurrency for this run. Empty: the rules' own.") { IsEnabled = Idle, Placeholder = "the rules'", Validate = OptionalWhole(1) },
            new TextValueField("Block rows", () => s.BlockRows?.ToString(CultureInfo.InvariantCulture) ?? "", v => s.BlockRows = v.Trim().Length == 0 ? null : long.Parse(v.Trim(), CultureInfo.InvariantCulture),
                "--block-rows: a block is closed at this many rows. Empty: the rules' own.") { IsEnabled = Idle, Placeholder = "the rules'", Validate = OptionalWhole(1) },
            new TextValueField("Block megabytes", () => s.BlockMegabytes?.ToString("0.###", CultureInfo.InvariantCulture) ?? "",
                v => s.BlockMegabytes = v.Trim().Length == 0 ? null : double.Parse(v.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture),
                "--block-mb: or at this size. Empty: the rules' own.") { IsEnabled = Idle, Placeholder = "the rules'", Validate = TextValueField.OptionalNumber },
            new TextValueField("Pause after (rows)", () => s.Limit?.ToString(CultureInfo.InvariantCulture) ?? "", v => s.Limit = v.Trim().Length == 0 ? null : long.Parse(v.Trim(), CultureInfo.InvariantCulture),
                "--limit: pause after this many rows are read, to look at the outputs before going on.") { IsEnabled = Idle, Placeholder = "no limit", Validate = OptionalWhole(1) },
            new TextValueField("Preview rows", () => s.PreviewRows.ToString(CultureInfo.InvariantCulture), v => s.PreviewRows = int.Parse(v.Trim(), CultureInfo.InvariantCulture),
                "Rows the Preview tab classifies.") { Validate = OptionalWhole(1) },
            new ActionField("Command line", () => TuiKit.ShowText("Command line", CommandLine(), wrap: true),
                "What Start runs. The API key, if any, is in the environment variable AMQL_CLASSIFY_API_KEY, not on it.", () => TuiKit.Shorten(CommandLine(), 70)),
        });
    }

    private string DetectionHelp()
    {
        if (Saved.DataList.Count == 0)
        {
            return "Add the data to classify.";
        }
        var lines = Saved.DataList.Select(f => Amql.Hf.Datasets.DataFiles.Display(f) + ": " + (_detected.TryGetValue(f, out var d)
            ? d.Data is { } data ? ClassifyText.Detection(data) : "cannot be read: " + d.Error
            : "detecting…"));
        return string.Join("  |  ", lines);
    }

    private string CommandLine()
    {
        var r = Request("<rules file>");
        return ClassifyArguments.CommandLine(ClassifyArguments.Run(r with
        {
            Data = r.Data.Count == 0 ? new[] { "<data file>" } : r.Data,
            Out = r.Out.Length == 0 ? "<run folder>" : r.Out,
        }));
    }

    private static ClassifyRunRequest Request(string rules) => new()
    {
        Rules = rules,
        Data = Saved.DataList,
        Out = ClassifyTools.RunDirectory,
        Limit = Saved.Limit,
        Batch = Saved.Batch,
        Concurrency = Saved.Concurrency,
        BlockRows = Saved.BlockRows,
        BlockMegabytes = Saved.BlockMegabytes,
    };

    private void Changed()
    {
        AppSettings.Current.Save();
        _fields.Refresh();
    }

    private void Step(bool later)
    {
        History.RecordIfChanged(Saved);
        if (later ? History.Later(Saved) : History.Earlier(Saved))
        {
            AppSettings.Current.Save();
            _detected.Clear();
            LoadRules();
            BuildFields();
            TuiKit.GuardAsync(DetectAllAsync);
            TuiKit.GuardAsync(RefreshModelsAsync);
        }
        _fields.Refresh();
    }

    private void InputChanged()
    {
        _detected.Clear();
        SaveWorking();
        TuiKit.GuardAsync(DetectAllAsync);
    }

    private void ServerChanged()
    {
        ApplyServer(save: true);
        TuiKit.GuardAsync(RefreshModelsAsync);
    }

    /// <summary>The chosen server's address and the model go into the rules (the key never does).</summary>
    private void ApplyServer(bool save)
    {
        if (Resolved() is { } server)
        {
            _rules.Classifier.Server = server.Url;
        }
        if (Saved.Model.Trim().Length > 0)
        {
            _rules.Classifier.Model = Saved.Model.Trim();
        }
        if (save)
        {
            SaveWorking();
        }
    }

    private void ChooseRecent()
    {
        var recent = Saved.RecentRules;
        if (recent.Count == 0)
        {
            TuiKit.Info("Recent rules files", "No rules file has been opened or saved yet.");
            return;
        }
        if (TuiKit.Choose("Recent rules files", recent.Select(p => File.Exists(p) ? p : p + "  (gone)").ToList()) is { } i && File.Exists(recent[i]))
        {
            OpenRulesFile(recent[i]);
        }
    }

    private void ChooseModel()
    {
        var items = _models.Append("Type a model's name…").ToList();
        if (TuiKit.Choose("Model", items, Math.Max(0, _models.IndexOf(Saved.Model)), _modelInfo) is not { } index)
        {
            return;
        }
        string? model = index < _models.Count ? _models[index] : TuiKit.Ask("Model", "The model's name on the server", Saved.Model);
        if (model is { Length: > 0 })
        {
            Saved.Model = model.Trim();
            ApplyServer(save: true);
        }
    }

    private async Task RefreshModelsAsync()
    {
        int ticket = ++_listing;
        if (Resolved() is not { } server)
        {
            _models = new List<string>();
            _modelInfo = "Choose the server first; its models are listed here.";
            _fields.Refresh();
            return;
        }
        bool decisions = _rules.Classifier.IsDecisions;
        _modelInfo = $"Asking {server.Url} for its models…";
        _fields.Refresh();
        var (models, problem) = await ClassifyTools.ModelsAsync(server.Url, server.ApiKey, decisions);
        if (ticket != _listing)
        {
            return;
        }
        _models = models.Select(m => m.Id).ToList();
        _modelInfo = problem ?? $"{models.Count} model{(models.Count == 1 ? "" : "s")} on {server.Url} can {(decisions ? "answer decisions" : "classify")}; or type one.";
        if (Saved.Model.Length == 0 && _models.Count == 1)
        {
            Saved.Model = _models[0];
            ApplyServer(save: true);
        }
        _fields.Refresh();
    }

    /// <summary>The list of data files: add one, or choose one to move up or down or remove.</summary>
    private void EditDataFiles()
    {
        int selected = 0;
        while (true)
        {
            var files = Saved.DataList;
            var items = files.Select((d, i) => $"{i + 1}. {d}").Append("Add a file…").Append("Add a Hugging Face dataset…").ToList();
            if (TuiKit.Choose("Data files", items, Math.Min(selected, items.Count - 1), "Read in this order, as one stream. Choose a file to move or remove it.") is not { } index)
            {
                break;
            }
            if (index == files.Count)
            {
                if (TuiKit.PickPath("A data file", directory: false, files.LastOrDefault() ?? "") is { Length: > 0 } path)
                {
                    if (!File.Exists(path))
                    {
                        TuiKit.Info("Data files", $"The file does not exist: {path}");
                        continue;
                    }
                    files.Add(path);
                    selected = files.Count - 1;
                }
            }
            else if (index == files.Count + 1)
            {
                if (HfDatasetTui.Ask("to classify") is { } spec)
                {
                    files.Add(spec);
                    selected = files.Count - 1;
                }
            }
            else if (TuiKit.Choose(Amql.Hf.Datasets.DataFiles.Display(files[index]), new[] { "Move up", "Move down", "Remove" }) is { } action)
            {
                int j = action == 0 ? index - 1 : index + 1;
                if (action == 2)
                {
                    files.RemoveAt(index);
                    selected = index;
                }
                else if (j >= 0 && j < files.Count)
                {
                    (files[index], files[j]) = (files[j], files[index]);
                    selected = j;
                }
            }
            Saved.DataFiles = files;
        }
        if (Saved.AutoName && Saved.DataList.Count > 0)
        {
            Saved.RunName = ClassifyTools.SuggestName(_rules, Saved.DataList[0]);
        }
        Changed();
        TuiKit.GuardAsync(DetectAllAsync);
    }

    /// <summary>Detects each data file not detected yet; the columns they share are what the rules are checked against.</summary>
    private async Task DetectAllAsync()
    {
        int ticket = ++_detecting;
        var files = Saved.DataList;
        var overrides = ClassifyTools.Overrides(_rules);
        foreach (var file in files.Where(f => !_detected.ContainsKey(f)).ToList())
        {
            var result = Amql.Hf.Datasets.DataFiles.Exists(file) ? await ClassifyTools.DetectAsync(file, overrides) : (null, "the file does not exist");
            if (ticket != _detecting)
            {
                return;
            }
            _detected[file] = result;
        }
        var found = files.Select(f => _detected.TryGetValue(f, out var d) ? d.Data : null).OfType<DetectedData>().ToList();
        IReadOnlyList<string> columns = found.Count == 0 ? [] : found[0].Columns.Select(c => c.Name)
            .Where(name => found.All(d => d.Columns.Any(c => c.Name == name))).ToList();
        if (!columns.SequenceEqual(_columns))
        {
            _columns = columns;
            if (columns.Count > 0)
            {
                _rules.Input.Columns = columns.ToList();
                SaveWorking();
            }
        }
        ShowRules();
        _fields.Refresh();
    }

    // ── preview ─────────────────────────────────────────────────────────────

    private List<string> Problems(bool forPreview)
    {
        var problems = new List<string>();
        if (Saved.DataList.Count == 0)
        {
            problems.Add("Add a data file.");
        }
        foreach (var file in Saved.DataList)
        {
            if (!Amql.Hf.Datasets.DataFiles.Exists(file))
            {
                problems.Add($"{file} does not exist.");
            }
            else if (_detected.TryGetValue(file, out var d) && d.Error is { } error)
            {
                problems.Add($"{Amql.Hf.Datasets.DataFiles.Display(file)} cannot be read: {error}");
            }
        }
        bool none = _rules.Classifier.IsNone;
        if (!none && Resolved() is null)
        {
            problems.Add("Choose the classifier's server.");
        }
        if (!none && Saved.Model.Trim().Length == 0)
        {
            problems.Add("Choose the model that classifies.");
        }
        problems.AddRange(RuleProblems());
        if (!forPreview)
        {
            string name = Saved.RunName.Trim();
            if (name.Length == 0)
            {
                problems.Add("Give the run a name: its folder in the runs folder.");
            }
            else if (ClassifyRuns.IsRun(ClassifyTools.RunDirectory))
            {
                problems.Add($"{ClassifyTools.RunDirectory} already holds a run: Runs ▸ Resume it, or give this run another name.");
            }
        }
        return problems.Distinct().ToList();
    }

    private async Task PreviewAsync()
    {
        var problems = Problems(forPreview: true);
        if (problems.Count > 0)
        {
            TuiKit.Info("Preview", string.Join("\n", problems));
            return;
        }
        var server = Resolved()!.Value;
        string data = Saved.DataList[0];
        string rules = ClassifyTools.RulesFileFor(_rules);
        _previewText.Text = $"Classifying the first {Saved.PreviewRows} rows of {Amql.Hf.Datasets.DataFiles.Display(data)} with {Saved.Model} on {server.Url}…";
        var (list, result) = await Session.PreviewAsync(rules, data, Saved.PreviewRows, server.ApiKey);
        if (list is null)
        {
            _previewText.Text = (result.Ok ? "amql-cli classify preview finished, but what it printed is not a list of rows:"
                    : $"amql-cli classify preview ended with exit code {result.ExitCode?.ToString(CultureInfo.InvariantCulture) ?? "?"}:") +
                "\n" + (result.Text.Length > 0 ? result.Text : "(it printed nothing)");
            return;
        }
        _previewText.Text = PreviewTable(list, Saved.DataList[0]);
    }

    /// <summary>The preview as a table: row, label, confidence, rule, where it goes, the record.</summary>
    internal static string PreviewTable(IReadOnlyList<ClassifyPreviewRow> rows, string file)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"{rows.Count} row{(rows.Count == 1 ? "" : "s")} of {Amql.Hf.Datasets.DataFiles.Display(file)}. Nothing was written.");
        sb.AppendLine();
        int label = Math.Clamp(rows.Select(r => (r.Label ?? "").Length).DefaultIfEmpty(5).Max(), 5, 24);
        int rule = Math.Clamp(rows.Select(r => (r.Rule ?? "").Length).DefaultIfEmpty(4).Max(), 4, 24);
        int where = Math.Clamp(rows.Select(r => r.Where.Length).DefaultIfEmpty(7).Max(), 7, 30);
        sb.AppendLine($"{"Row",6}  {"Label".PadRight(label)}  {"Conf.",6}  {"Rule".PadRight(rule)}  {"Goes to".PadRight(where)}  Record");
        foreach (var r in rows)
        {
            sb.AppendLine($"{r.Row,6}  {TuiKit.Shorten(r.Label ?? "", label).PadRight(label)}  {(r.Confidence is { } c ? c.ToString("0.000", CultureInfo.InvariantCulture) : ""),6}  " +
                          $"{TuiKit.Shorten(r.Rule ?? "", rule).PadRight(rule)}  {TuiKit.Shorten(r.Where, where).PadRight(where)}  {TuiKit.Shorten(r.RecordText.Replace('\n', ' '), 120)}");
        }
        return sb.ToString();
    }

    // ── start, pause, resume, stop ──────────────────────────────────────────

    private void Start()
    {
        var problems = Problems(forPreview: false);
        if (problems.Count > 0)
        {
            TuiKit.Info("Classify", string.Join("\n", problems));
            return;
        }
        var server = Resolved()!.Value;
        TuiKit.Guard(() =>
        {
            var request = Request(ClassifyTools.RulesFileFor(_rules));
            History.Record(Saved, $"started run {Saved.RunName}");
            _output.Text = "";
            Session.Start(request, server.ApiKey);
            _fields.Refresh();
        });
    }

    private void ResumeShown()
    {
        if (Session.RunDirectory is { } dir)
        {
            Resume(dir);
        }
    }

    private void Resume(string dir)
    {
        var (_, key) = ClassifyTools.ServerOfRun(dir);
        _output.Text = "";
        TuiKit.Guard(() => Session.Resume(dir, key));
    }

    private void Stop()
    {
        if (Session.CanStop && TuiKit.Confirm("Stop the run", Session.StopQuestion(), "_Stop now", "_Keep going"))
        {
            Session.Stop();
        }
    }

    // ── the run on screen ───────────────────────────────────────────────────

    private void OnSessionChanged()
    {
        RefreshRun();
        bool active = Session.IsActive;
        if (_wasActive != active)
        {
            if (!active && Saved.AutoName)
            {
                Saved.RunName = ClassifyTools.SuggestName(_rules, Saved.DataList.FirstOrDefault());     // the run's folder is taken now
            }
            _fields.Refresh();
            TuiKit.GuardAsync(RefreshRunsAsync);
        }
        _wasActive = active;
        if (Session.State != _lastState)
        {
            var state = _lastState = Session.State;
            if (state == ClassifyState.Failed)
            {
                _tabs.Value = _outputTab;
                TuiKit.ShowText("Classification failed", Session.Message ?? "amql-cli classify run failed.", wrap: true);
            }
            else if (state == ClassifyState.Finished)
            {
                TuiKit.Say($"Classification finished: {Session.Progress.Read:N0} rows read. Runs ▸ Report shows what it produced; Train on this hands an output to the Train page.");
            }
        }
    }

    private void OnOutputLine(string line)
    {
        if (_output.Lines > 2000)
        {
            _output.Text = string.Join("\n", Session.Output);
        }
        else
        {
            _output.Text += (_output.Text.Length > 0 ? "\n" : "") + line;
        }
        _output.MoveEnd();
    }

    private void RefreshRun()
    {
        var s = Session;
        var p = s.Progress;
        _status.Text = s.Describe();
        _dot.Color = s.State switch
        {
            ClassifyState.Running or ClassifyState.Finished => TuiKit.Good,
            ClassifyState.Starting or ClassifyState.Pausing or ClassifyState.Paused or ClassifyState.Stopped => TuiKit.Warn,
            ClassifyState.Failed => TuiKit.Bad,
            _ => TuiKit.Idle,
        };
        _dot.SetNeedsDraw();
        _folder.Text = s.RunDirectory ?? "Add data, choose the server and model and the rules under Settings, try them under Preview, then Start. Earlier runs are under Runs.";
        _start.Enabled = !s.IsActive;
        _pause.Enabled = s.CanPause;
        _pause.Text = s.State == ClassifyState.Pausing ? "Pausing…" : "Pause";
        _resume.Enabled = s.CanResume;
        _stop.Enabled = s.CanStop;

        int width = Math.Max(10, _root.Viewport.Width - 44);
        if (!p.Started)
        {
            _bar.Text = _numbers.Text = _outputsLine.Text = _labelsLine.Text = "";
        }
        else
        {
            _bar.Text = TuiKit.Bar(p.Fraction, Math.Min(width, 60)) +
                        (p.BytesTotal > 0 ? $"  {p.Fraction * 100:0.#}% of {ClassifyText.Bytes(p.BytesTotal)}" : "");
            var parts = new List<string> { $"{p.Read:N0} read", $"{p.Decided:N0} decided", $"{p.Skipped:N0} by before-rules", $"{p.Dropped:N0} dropped", $"{p.Failed:N0} failed" };
            if (p.Dedupe) parts.Add($"{p.ExactDuplicates:N0} exact and {p.FuzzyDuplicates:N0} fuzzy duplicates");
            if (p.RowsPerSecond is { } speed) parts.Add($"{speed:N0} rows/s");
            if (s.IsActive && p.Remaining is { } left) parts.Add($"{ClassifyText.Duration(left)} left");
            if (p.Blocks.Count > 0) parts.Add($"{p.Blocks.Count:N0} blocks");
            _numbers.Text = string.Join(" · ", parts);
            _outputsLine.Text = p.Outputs.Count == 0 ? "" : "Outputs: " + string.Join(" · ", p.Outputs.Select(o => $"{o.Key} {o.Value:N0}"));
            _labelsLine.Text = p.Labels.Count == 0 ? "" : "Labels: " + string.Join(" · ", p.Labels.OrderByDescending(l => l.Value).Select(l => $"{l.Key} {l.Value:N0}"));
        }
        _message.Text = s.Message ?? (p.Errors.Count > 0 ? "Latest error: " + p.Errors[^1] : "");
    }

    // ── runs on disk ────────────────────────────────────────────────────────

    private async Task RefreshRunsAsync()
    {
        string folder = ClassifyTools.RunsFolder;
        _runs = await Task.Run(() => ClassifyRuns.List(folder));
        if (!_lookedForLiveRun)
        {
            // A run left going when the app last closed (or started in another terminal) is followed again.
            _lookedForLiveRun = true;
            if (Session.RunDirectory is null && _runs.FirstOrDefault(r => r.State == ClassifyRunState.Running) is { } live)
            {
                TuiKit.Guard(() => Session.Attach(live.Directory));
            }
        }
        int? keep = _runList.SelectedItem;
        _runRows.Clear();
        _runsFolder.Text = _runs.Count == 0 ? $"No runs yet in {folder}" : $"{_runs.Count} run{(_runs.Count == 1 ? "" : "s")} in {folder} · Enter shows one";
        int nameWidth = Math.Clamp(_runs.Select(r => r.Name.Length).DefaultIfEmpty(10).Max() + 2, 12, 40);
        foreach (var run in _runs)
        {
            _runRows.Add("  " + TuiKit.Shorten(run.Name, nameWidth - 1).PadRight(nameWidth) + ClassifyText.Run(run));
        }
        if (_runRows.Count > 0)
        {
            _runList.SelectedItem = Math.Clamp(keep ?? 0, 0, _runRows.Count - 1);
        }
    }

    private ClassifyRunInfo? SelectedRun => _runList.SelectedItem is { } i && i >= 0 && i < _runs.Count ? _runs[i] : null;

    private void ResumeSelected()
    {
        if (SelectedRun is not { } run)
        {
            return;
        }
        if (run.State is not (ClassifyRunState.Paused or ClassifyRunState.Stopped or ClassifyRunState.Interrupted))
        {
            TuiKit.Info("Resume", $"{run.Name}: {ClassifyText.Run(run)}. There is nothing to resume.");
            return;
        }
        Resume(run.Directory);
    }

    private void ShowSelected()
    {
        if (SelectedRun is { } run)
        {
            _output.Text = "";
            Session.Show(run.Directory);
            TuiKit.GuardAsync(RefreshRunsAsync);
        }
    }

    /// <summary>What the selected run produced (amql-cli classify report): per output and held-out twin, the labels,
    /// what was dropped and the lengths of each record field.</summary>
    private void ReportSelected()
    {
        if (SelectedRun is not { } run)
        {
            return;
        }
        if (ClassifyReport.Of(run.Directory) is not { } report)
        {
            TuiKit.Info("Report", $"{run.Name} has committed nothing yet.");
            return;
        }
        TuiKit.ShowText($"Report of {run.Name}", string.Join("\n", report.Describe()));
    }

    /// <summary>Puts the blocks of an output marked to train on into the Train page's data files and opens it.</summary>
    private void TrainOnSelected()
    {
        if (SelectedRun is not { } run)
        {
            return;
        }
        if (run.State is not (ClassifyRunState.Finished or ClassifyRunState.Paused))
        {
            TuiKit.Info("Train on this", $"{run.Name} is {ClassifyText.Run(run)}: train on a finished or paused run.");
            return;
        }
        var outputs = ClassifyTrainOn.TrainOutputs(run.Directory);
        if (outputs.Count == 0)
        {
            TuiKit.Info("Train on this", $"{run.Name}'s rules mark no output to train on (an output's \"train\").");
            return;
        }
        int index = 0;
        if (outputs.Count > 1)
        {
            if (TuiKit.Choose("Train on which output", outputs.Select(o => $"{o}  ({ClassifyTrainOn.Files(run, o).Count} blocks)").ToList()) is not { } chosen)
            {
                return;
            }
            index = chosen;
        }
        var files = ClassifyTrainOn.Files(run, outputs[index]);
        if (files.Count == 0)
        {
            TuiKit.Info("Train on this", $"No block of {outputs[index]} is closed yet.");
            return;
        }
        var (heldOut, note) = ClassifyTrainOn.HeldOut(run, outputs[index]);
        if (!TuiKit.Confirm("Train on this", $"The Train page's training data will be the {files.Count} block{(files.Count == 1 ? "" : "s")} of {outputs[index]}, " +
                                             "in place of what is there. The blocks are ordinary JSON lines the trainer reads." +
                                             (note is null ? "" : " " + note), "_Go on", "_Cancel"))
        {
            return;
        }
        ClassifyTools.TrainOn(files, heldOut);
        _shell.OpenFresh("train");
    }

    private void ChangeRunsFolder()
    {
        if (TuiKit.PickPath("The folder classification runs are kept in", directory: true, ClassifyTools.RunsFolder, mustExist: false) is not { Length: > 0 } folder)
        {
            return;
        }
        Saved.RunsFolder = folder;
        Changed();
        TuiKit.GuardAsync(RefreshRunsAsync);
    }
}
