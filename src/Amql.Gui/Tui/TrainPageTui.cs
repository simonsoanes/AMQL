// TextView is marked obsolete in favour of a separate editor package; it is still the text area Terminal.Gui ships.
#pragma warning disable CS0618
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using Amql.Gui.Classify;
using Amql.Gui.Services;
using Amql.Gui.Training;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Amql.Gui.Tui;

/// <summary>
/// Fine-tuning from the terminal: the settings as a list, Start / Pause /
/// Resume / Stop, and the run's numbers with the two losses as sparklines.
/// It is the desktop Train page on the same <see cref="TrainingSession"/>, so a
/// run means the same thing in both, and one started here can be followed there.
/// </summary>
internal sealed class TrainPageTui : ITuiPage, IDisposable
{
    private readonly View _root = new() { CanFocus = true };
    private readonly ColorLabel _dot = new(TuiKit.Idle) { Text = "●", X = 0, Y = 0, Width = 1 };
    private readonly Label _status = new() { X = 2, Y = 0, Width = Dim.Fill(48), Height = 1 };
    private readonly Label _folder = new() { X = 2, Y = 1, Width = Dim.Fill(), Height = 1 };
    private readonly Label _bar = new() { X = 2, Y = 2, Width = Dim.Fill(), Height = 1 };
    private readonly Label _numbers = new() { X = 2, Y = 3, Width = Dim.Fill(), Height = 1 };
    private readonly ColorLabel _lossChart = new(TuiKit.Accent) { X = 2, Y = 4, Width = Dim.Fill(), Height = 1 };
    private readonly ColorLabel _evalChart = new(TuiKit.Warn) { X = 2, Y = 5, Width = Dim.Fill(), Height = 1 };
    private readonly Label _message = new() { X = 2, Y = 6, Width = Dim.Fill(), Height = 2 };
    private readonly Button _start, _pause, _resume, _stop;
    private readonly Tabs _tabs;
    private readonly View _outputTab;
    private readonly View _settingsTab;
    private readonly FieldList _fields = new(3);
    private readonly ListView _runList = new() { X = 0, Y = 1, Width = Dim.Fill(), Height = Dim.Fill(2) };
    private readonly ObservableCollection<string> _runRows = new();
    private readonly Label _runsFolder = new() { X = 0, Y = 0, Width = Dim.Fill() };
    private readonly TextView _output = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(), ReadOnly = true };
    private readonly TextView _validation = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(1), ReadOnly = true };
    private bool _validationByFile;

    private List<ModelEntry> _models = new();
    private List<TrainingRunInfo> _runs = new();
    private string _dataInfo = "", _evalInfo = "", _rulesInfo = "", _modelsInfo = "";
    private bool _rulesAskNoModel;   // the rules file's classifier kind is none: no server or model is shown
    private List<Amql.Classify.ServerModel> _classifyModels = new();

    /// <summary>The classifier server chosen: a ClassifierServers id, or <c>url</c> with the address in the settings.</summary>
    private string _classifyChoice = "";

    /// <summary>The validation classifier's server chosen: "" for the rules file's own, a ClassifierServers id, or <c>url</c>.</summary>
    private string _validateClassifyChoice = "";
    private bool _scanned, _wasActive, _lookedForLiveRun;
    private TrainingState _lastState;

    private static TrainingSession Session => TrainingSession.Instance;
    private static TrainingPageSettings Saved => AppSettings.Current.Training;
    private static TrainingSettings Form => Saved.Form;

    public TrainPageTui(Shell shell)
    {
        _ = shell;
        _root.Add(_dot, _status, _folder, _bar, _numbers, _lossChart, _evalChart, _message);
        _start = TuiKit.Button("Start", Start, Pos.AnchorEnd(46), 0);
        _pause = TuiKit.Button("Pause", () => Session.Pause(), Pos.AnchorEnd(36), 0);
        _resume = TuiKit.Button("Resume", ResumeShown, Pos.AnchorEnd(23), 0);
        _stop = TuiKit.Button("Stop", Stop, Pos.AnchorEnd(11), 0);
        _root.Add(_start, _pause, _resume, _stop);

        _tabs = new Tabs { TabStop = TabBehavior.TabStop, X = 0, Y = 9, Width = Dim.Fill(), Height = Dim.Fill() };

        var settings = _settingsTab = new View { Title = "_Settings", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _fields.LabelWidth = 28;
        settings.Add(_fields);
        _fields.Changed += _ => Changed();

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
        var make = TuiKit.Button("Make a model", () => TuiKit.GuardAsync(MakeModelAsync), Pos.Right(show) + 1, 0);
        var fetch = TuiKit.Button("Fetch results", () => TuiKit.GuardAsync(FetchSelectedAsync), Pos.Right(make) + 1, 0);
        var folder = TuiKit.Button("Runs folder", ChangeRunsFolder, Pos.Right(fetch) + 1, 0);
        var refresh = TuiKit.Button("Refresh", () => TuiKit.GuardAsync(RefreshRunsAsync), Pos.Right(folder) + 1, 0);
        buttons.Add(resume, show, make, fetch, folder, refresh);
        runs.Add(_runsFolder, _runList, buttons);

        _outputTab = new View { Title = "_Output", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _outputTab.Add(_output);

        var validationTab = new View { Title = "_Validation", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        var byWhat = TuiKit.Button("Classes / files", () =>
        {
            _validationByFile = !_validationByFile;
            RefreshRun();
        }, 0, Pos.AnchorEnd(1));
        validationTab.Add(_validation, byWhat);

        _tabs.Add(settings, runs, validationTab, _outputTab);
        _root.Add(_tabs);

        if (Saved.AutoName && (Form.Container.Length > 0 || Form.DataFile.Length > 0))
        {
            Form.RunDirectory = Path.Combine(TrainingTools.RunsFolder, TrainingRuns.SuggestName(TrainingTools.RunsFolder, Form.Container, Form.DataFile));
        }
        BuildFields();
        Session.Changed += OnSessionChanged;
        Session.OutputLine += OnOutputLine;
        _output.Text = string.Join("\n", Session.Output);
        _lastState = Session.State;
        _wasActive = Session.IsActive;
        RefreshRun();
        DescribeData();
        DescribeRules();
    }

    public View View => _root;

    public void Shown()
    {
        if (!_scanned)
        {
            _scanned = true;
            TuiKit.GuardAsync(async () => _models = await ModelLibrary.ScanAsync(AppSettings.Current));
        }
        TuiKit.GuardAsync(RefreshRunsAsync);
    }

    public void Focus() => _fields.FocusList();

    public void Hidden() => RecordEdited();

    public void Dispose()
    {
        RecordEdited();
        Session.Changed -= OnSessionChanged;
        Session.OutputLine -= OnOutputLine;
    }

    // ── settings ────────────────────────────────────────────────────────────

    private static string Num(double v) => TrainingArguments.Number(v);

    private static string Num(int v) => v.ToString(CultureInfo.InvariantCulture);

    private static double D(string text) => double.Parse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture);

    private static int I(string text) => int.Parse(text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture);

    private static Func<string, string?> Whole(int min) => s =>
        int.TryParse(s.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= min ? null : $"Enter a whole number, {min} or more.";

    private static Func<string, string?> Number(bool positive) => s =>
        double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v) && (positive ? v > 0 : v >= 0)
            ? null
            : positive ? "Enter a number more than 0, like 0.5 or 1e-5." : "Enter a number, 0 or more.";

    private static string RunName => Form.RunDirectory.Length == 0 ? "" : Path.GetFileName(Form.RunDirectory.TrimEnd('/', '\\'));

    private static bool Idle() => !Session.IsActive;

    private void BuildFields()
    {
        var f = Form;
        var targets = new[] { ("This computer", "") }
            .Concat(RemoteServers.All.Select(r => ($"{r.Label}  ·  {r.Settings.Url}", r.Settings.Id))).ToArray();
        if (!targets.Any(t => t.Item2 == f.Target))
        {
            f.Target = "";      // a server removed since
        }
        var c = f.Classify;
        var servers = ClassifierServers.Choices(c.Server).Select(s => (s.Label, s.Id)).ToArray();
        _classifyChoice = servers.Any(s => s.Id == c.Server) ? c.Server
            : ClassifyTrainingSettings.IsAddress(c.Server) ? ClassifierServers.UrlId
            : _classifyChoice == ClassifierServers.UrlId ? ClassifierServers.UrlId
            : "";
        var v = f.Validation;
        var validateServers = new[] { ("The rules file's own", "") }.Concat(ClassifierServers.Choices(v.ClassifyServer).Select(s => (s.Label, s.Id))).ToArray();
        _validateClassifyChoice = v.ClassifyServer.Length == 0 ? ""
            : validateServers.Any(s => s.Item2 == v.ClassifyServer) ? v.ClassifyServer
            : ClassifyTrainingSettings.IsAddress(v.ClassifyServer) ? ClassifierServers.UrlId
            : "";
        bool passed = TrainingArguments.ClassifyOverridesPassed;
        _fields.SetFields(new Field[]
        {
            new HeaderField("History", "Each run's settings, and the form as it was left changed. Stepping loads one; a changed form is kept first, so nothing is lost."),
            new ActionField("Earlier configuration", () => StepHistory(later: false),
                "Load the configuration before this one.", () => History.Entries.Describe() + "  ◂") { IsEnabled = Idle },
            new ActionField("Later configuration", () => StepHistory(later: true),
                "Load the configuration after this one.", () => History.Entries.CanLater ? "▸" : "(this is the newest)") { IsEnabled = Idle },

            new HeaderField("Where it trains"),
            new ChoiceField<string>("Run on", targets, () => f.Target, v => f.Target = v,
                "This computer trains the run, as amql-cli train. For a larger run, choose a remote server (one added with Connect to remote server in the desktop window): " +
                "it trains there, across its GPUs and cluster partners if you choose, and the run is followed and its results fetched here. " +
                "The model must be in the server's model store (the desktop window's Send model… puts it there).") { IsEnabled = Idle },
            new BoolField("Train the loaded model", () => f.TrainLoaded, v => f.TrainLoaded = v,
                "On a server: train the model it has loaded from this model's container, inside the server and from the weights it serves (its LoRAs and " +
                "earlier training included), while it serves. No copy is read from its store; the server holds a training copy beside it on the GPU. " +
                "One device, no persona.") { IsEnabled = Idle, IsVisible = () => !f.IsLocal },
            new TextValueField("Loaded model", () => f.LoadedModel, v => f.LoadedModel = v.Trim(),
                "The model's id on the server. Empty: the one it has loaded from this model's container.")
                { IsEnabled = Idle, IsVisible = () => !f.IsLocal && f.TrainLoaded, Placeholder = "the one loaded from the container" },

            new HeaderField("Model and data"),
            new ActionField("Model", ChooseModel,
                "The model to train. Training does not change it: the result is a new model.",
                () => f.Container.Length == 0 ? "(choose)  ▸" : Path.GetFileName(f.Container.TrimEnd('/', '\\')) + "  ▸") { IsEnabled = Idle },
            new ActionField("Check model", () => TuiKit.GuardAsync(CheckModelAsync),
                "Runs 'amql-cli train check': says whether every part of this model can be trained, before a long run finds out. It loads the model, so give it a moment.")
                { IsEnabled = Idle },
            new ActionField("Training data", EditDataFiles,
                "The files to train on, in order: each epoch takes them in this order, each shuffled within itself. Enter adds, removes or moves them.",
                () => f.DataList.Count switch
                {
                    0 => "(choose)  ▸",
                    1 => Amql.Hf.Datasets.DataFiles.Display(f.DataList[0]) + "  ▸",
                    int n => $"{Amql.Hf.Datasets.DataFiles.Display(f.DataList[0])} and {n - 1} more  ▸",
                })
            {
                IsEnabled = Idle,
                HelpText = () => (_dataInfo.Length > 0 ? _dataInfo + " " : "") +
                                 (f.Classifying ? TrainingData.PlainHelp : f.OnPolicy ? TrainingData.PromptsHelp : TrainingData.FormatHelp),
            },
            new BoolField("Mix the files", () => f.MixData, v => f.MixData = v,
                "--data-mix: shuffle the examples of all the files together, instead of training the files in order each epoch.")
                { IsEnabled = Idle, IsVisible = () => f.DataList.Count > 1 && !f.Classifying },
            new PathField("Held-out data (optional)", directory: false, () => f.EvalFile, v => { f.EvalFile = v; DescribeData(); })
            {
                MustExist = true, IsEnabled = Idle, DatasetPurpose = "to hold out",
                HelpText = () => (_evalInfo.Length > 0 ? _evalInfo + " " : "") + (f.OnPolicy
                    ? "A second file of prompts that the model is not trained on. Its score is the mean reverse KL to the teacher of the model's own continuations; the weights that scored best are kept. Space clears it."
                    : "A second file of the same kind that the model is not trained on. Its loss shows when the model starts memorising; the weights that scored best are kept. Space clears it."),
            },
            new BoolField("End examples with EOS", () => f.Eos, v => f.Eos = v,
                "--eos: each example ends with the end-of-sequence token, so the model learns where to stop.") { IsEnabled = Idle, IsVisible = () => !f.OnPolicy },
            new TextValueField("Run name", () => RunName, v =>
            {
                Saved.AutoName = v.Trim().Length == 0;
                f.RunDirectory = v.Trim().Length == 0 ? "" : Path.Combine(TrainingTools.RunsFolder, v.Trim());
                Rename();
            })
            {
                IsEnabled = Idle,
                HelpText = () => f.RunDirectory.Length == 0
                    ? "The run's folder holds its checkpoints, its log and the finished weight patch."
                    : "Checkpoints, the log and the finished weight patch go in " + f.RunDirectory,
                Validate = s => s.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ? "A run name is a folder name: it cannot hold \\ / : * ? \" < > |." : null,
            },
            new ChoiceField<TrainingResult>("When it finishes", new[]
                {
                    ("Update this model with what it learned", TrainingResult.UpdateModel),
                    ("Make a new model, leaving this one as it is", TrainingResult.NewModel),
                    ("Keep only the weight patch", TrainingResult.PatchOnly),
                },
                () => f.Result, v => f.Result = v,
                "Update: the finished weights go into the model trained (on this computer it must not be open in a server, and the weights replaced are kept in the run's folder; " +
                "on a server, its store's copy is updated and the models it serves from it are given them). New model: a copy with them, the model trained unchanged. " +
                "Patch: the weights stay a patch in the run's folder, for Make a model later.")
                { IsEnabled = Idle },
            new TextValueField("New model", () => f.NewModel, v => f.NewModel = v.Trim(),
                "On this computer, an empty folder for the new model; on a server, its name in the server's model store.")
                { IsEnabled = Idle, IsVisible = () => f.Result == TrainingResult.NewModel, Placeholder = "a folder, or a store name for a server" },
            new BoolField("Save into its container", () => f.SaveLoaded, v => f.SaveLoaded = v,
                "Training the loaded model and updating it: the weights it is given are saved into its container as well (folded in and committed). " +
                "Off keeps them in its memory alone, until a container update or a restart of the server.")
                { IsEnabled = Idle, IsVisible = () => !f.IsLocal && f.TrainLoaded && f.Result == TrainingResult.UpdateModel },

            new HeaderField("Validation", "A corpus scored row by row, by class and by file, before the first step, every so many steps and at the end (train --validate). None: no validation."),
            new InfoField("On a server", () => "the files and rules are sent with the data; a dataset is named, never sent",
                "A remote run validates as one here: its files are sent beside its data (a Hugging Face dataset is streamed by the server), " +
                "its rules too, and the classifier's key goes in the start, never on a command line.") { IsVisible = () => !f.IsLocal },
            new ActionField("Files to validate", EditValidateFiles,
                "--validate: the files scored as the run goes. JSON lines, JSON and Parquet are read as training data is; CSV and TSV one row a line; anything else as one row. " +
                "It never picks the weights: the held-out file does that. Enter adds a file or a Hugging Face dataset, or removes one.",
                () => f.Validation.FileList.Count switch
                {
                    0 => "(none)  ▸",
                    1 => Amql.Hf.Datasets.DataFiles.Display(f.Validation.FileList[0]) + "  ▸",
                    int n => $"{Amql.Hf.Datasets.DataFiles.Display(f.Validation.FileList[0])} and {n - 1} more  ▸",
                })
                { IsEnabled = Idle },
            new TextValueField("Class field", () => f.Validation.ClassField, x => f.Validation.ClassField = x.Trim(),
                "--validate-class-field: the column or field that holds a row's class. Empty: class, then label.")
                { IsEnabled = Idle, IsVisible = () => f.Validation.Enabled, Placeholder = "class, then label" },
            new PathField("Rules to classify", directory: false, () => f.Validation.ClassifyRules, x => f.Validation.ClassifyRules = x,
                "--validate-classify: a rules file (*.classify.json) whose classifier sorts the rows into classes once, before they are scored. Space clears it.")
                { MustExist = true, IsEnabled = Idle, IsVisible = () => f.Validation.Enabled },
            new ChoiceField<string>("Classifier server", validateServers, () => _validateClassifyChoice, x =>
                {
                    _validateClassifyChoice = x;
                    f.Validation.ClassifyServer = x == ClassifierServers.UrlId ? (ClassifyTrainingSettings.IsAddress(f.Validation.ClassifyServer) ? f.Validation.ClassifyServer : "") : x;
                },
                "--validate-classify-server: the rules file's own, a server Studio knows (its key goes in an environment variable, or a remote run's start, never on a command line), or an address.")
                { IsEnabled = Idle, IsVisible = () => f.Validation.Enabled && f.Validation.Classifies },
            new TextValueField("Classifier address", () => ClassifyTrainingSettings.IsAddress(f.Validation.ClassifyServer) ? f.Validation.ClassifyServer : "", x => f.Validation.ClassifyServer = x.Trim(),
                "http://host:port of an AMQL server.")
            {
                IsEnabled = Idle, IsVisible = () => f.Validation.Enabled && f.Validation.Classifies && _validateClassifyChoice == ClassifierServers.UrlId, Placeholder = "http://host:port",
                Validate = x => x.Trim().Length == 0 || ClassifyTrainingSettings.IsAddress(x) ? null : "Write the address as http://host:port or https://host:port.",
            },
            new TextValueField("Classifier model", () => f.Validation.ClassifyModel, x => f.Validation.ClassifyModel = x.Trim(),
                "--validate-classify-model: the model on that server that classifies. Empty: the rules file's own.")
                { IsEnabled = Idle, IsVisible = () => f.Validation.Enabled && f.Validation.Classifies, Placeholder = "the rules file's own" },
            new TextValueField("Validate every (steps)", () => f.Validation.Every is { } e ? Num(e) : "", x => f.Validation.Every = x.Trim().Length == 0 ? null : I(x),
                "--validate-every: steps between validations. Empty: as often as the held-out loss.")
                { IsEnabled = Idle, IsVisible = () => f.Validation.Enabled, Placeholder = "as often as the held-out loss", Validate = TextValueField.OptionalInt },
            new TextValueField("Fail above (nats)", () => f.Validation.FailAbove is { } l ? Num(l) : "", x => f.Validation.FailAbove = x.Trim().Length == 0 ? null : D(x),
                "--validate-fail-above: rows whose mean loss per token is above this are counted as failing. Empty: no limit.")
                { IsEnabled = Idle, IsVisible = () => f.Validation.Enabled, Placeholder = "no limit", Validate = TextValueField.OptionalNumber },
            new TextValueField("Rows at most", () => f.Validation.Limit is { } r ? Num(r) : "", x => f.Validation.Limit = x.Trim().Length == 0 ? null : I(x),
                "--validate-limit: score only the first rows of the set, to keep each validation short. Empty: every row.")
                { IsEnabled = Idle, IsVisible = () => f.Validation.Enabled, Placeholder = "every row", Validate = TextValueField.OptionalInt },

            new HeaderField("On-policy distillation (teacher)", "Empty trains on your examples as usual."),
            new PathField("Teacher (optional)", directory: true, () => f.Teacher, v => { f.Teacher = v; DescribeData(); },
                "--teacher: the container whose answers the model learns. The model writes its own continuations of each prompt, the teacher grades every token, " +
                "and the model learns from the per-token reverse KL. The data files are then prompts alone; the teacher must use the same tokens. Space clears it.")
            {
                MustExist = true, IsEnabled = Idle,
                HelpText = () => (f.Classifying ? "Classification is on: a teacher and classification cannot be combined in one run. " : "") +
                                 "--teacher: the container whose answers the model learns. The model writes its own continuations of each prompt, the teacher grades every token, " +
                                 "and the model learns from the per-token reverse KL. The data files are then prompts alone; the teacher must use the same tokens. Space clears it.",
            },
            new TextValueField("Continuations per prompt", () => Num(f.Samples), v => f.Samples = I(v),
                "--samples: continuations the model writes for each prompt. The batch then counts prompts, each giving this many sequences.")
                { IsEnabled = Idle, IsVisible = () => f.OnPolicy, Validate = Whole(1) },
            new TextValueField("New tokens per continuation", () => Num(f.MaxNew), v => f.MaxNew = I(v),
                "--max-new: the most tokens a continuation may have; fewer than the sequence length, which also holds the prompt.")
                { IsEnabled = Idle, IsVisible = () => f.OnPolicy, Validate = Whole(1) },
            new TextValueField("Sync every (steps)", () => Num(f.SyncEvery), v => f.SyncEvery = I(v),
                "--sync-every: steps between putting the trained weights into the copy of the model that writes the continuations. 1 always writes with the latest weights; " +
                "more is faster, and the training corrects for the lag.")
                { IsEnabled = Idle, IsVisible = () => f.OnPolicy, Validate = Whole(1) },

            new HeaderField("Classify plain data during training with another model", "Off trains on your examples as usual."),
            new BoolField("Classify the data", () => c.Enabled, v =>
                {
                    c.Enabled = v;
                    if (v)
                    {
                        f.Length = TrainingLength.Steps;        // a classified run is as long as a number of steps
                        string first = servers.Select(s => s.Id).FirstOrDefault(id => id != ClassifierServers.UrlId) ?? "";
                        if (c.Server.Length == 0 && _classifyChoice.Length == 0 && first.Length > 0)
                        {
                            c.Server = _classifyChoice = first;
                        }
                        TuiKit.GuardAsync(ListClassifyModelsAsync);
                    }
                    DescribeData();
                    DescribeRules();
                },
                "--classify: the data files are plain data (CSV, TSV, JSON lines or JSON, of any size). A model a server already serves, a classifier or a decision model, " +
                "judges each row; a rules file turns its decision into where the row goes (refusal examples, good answers, nothing) and how it is written. The rows of " +
                "outputs marked to train are what the model learns from, as they arrive; every output is also written to the run's folder, so the sorted data is kept.")
                { IsEnabled = Idle },
            new ChoiceField<string>("Server", servers, () => _classifyChoice, v =>
                {
                    _classifyChoice = v;
                    c.Server = v == ClassifierServers.UrlId ? (ClassifyTrainingSettings.IsAddress(c.Server) ? c.Server : "") : v;
                    TuiKit.GuardAsync(ListClassifyModelsAsync);
                },
                "The server whose model classifies the rows: this computer's, a remote server Studio knows (its key goes with the run, never on the command line), or an address.")
                { IsEnabled = Idle, IsVisible = () => c.Enabled && !_rulesAskNoModel },
            new TextValueField("Server address", () => ClassifyTrainingSettings.IsAddress(c.Server) ? c.Server : "", v =>
                {
                    c.Server = v.Trim();
                    TuiKit.GuardAsync(ListClassifyModelsAsync);
                },
                "--classify-server: http://host:port of an AMQL server.")
            {
                IsEnabled = Idle, IsVisible = () => c.Enabled && !_rulesAskNoModel && _classifyChoice == ClassifierServers.UrlId, Placeholder = "http://host:port",
                Validate = v => v.Trim().Length == 0 || ClassifyTrainingSettings.IsAddress(v) ? null : "Write the address as http://host:port or https://host:port.",
            },
            new ActionField("Model", () => TuiKit.GuardAsync(ChooseClassifyModelAsync), null,
                () => (c.Model.Length == 0 ? "(choose)" : c.Model) + "  ▸")
            {
                IsEnabled = Idle, IsVisible = () => c.Enabled && !_rulesAskNoModel,
                HelpText = () => "--classify-model: a model on that server that classifies or decides. Enter lists them, or takes a name typed in. " + _modelsInfo,
            },
            new PathField("Rules file", directory: false, () => c.RulesFile, v => { c.RulesFile = v; DescribeRules(); })
            {
                MustExist = true, IsEnabled = Idle, IsVisible = () => c.Enabled,
                HelpText = () => "--classify: the rules file (*.classify.json, made on the Classify page) that says what the classifier is shown, where each row goes " +
                                 "and which outputs are trained on. " + _rulesInfo,
            },
            new TextValueField("Read ahead (rows)", () => Num(c.ReadAhead), v => c.ReadAhead = I(v),
                "--classify-ahead: how far classification may run ahead of the training. When it is that far ahead it waits; when the trainer is the faster, " +
                "it waits for rows, and the run shows how long.")
                { IsEnabled = Idle, IsVisible = () => c.Enabled, Validate = Whole(1) },
            new TextValueField("Rows a request", () => c.Batch is { } b ? Num(b) : "", v => c.Batch = v.Trim().Length == 0 ? null : I(v),
                passed ? "Rows sent to the classifier in one request (1 to 1024), in place of the rules file's own."
                       : "amql-cli train has no option yet for this: the rules file's own is used (change it in the rules).")
                { IsEnabled = () => Idle() && passed, IsVisible = () => c.Enabled, Placeholder = "the rules file's own", Validate = TextValueField.OptionalInt },
            new TextValueField("Requests at once", () => c.Concurrency is { } n ? Num(n) : "", v => c.Concurrency = v.Trim().Length == 0 ? null : I(v),
                passed ? "Requests in flight at once (1 to 64), in place of the rules file's own."
                       : "amql-cli train has no option yet for this: the rules file's own is used (change it in the rules).")
                { IsEnabled = () => Idle() && passed, IsVisible = () => c.Enabled, Placeholder = "the rules file's own", Validate = TextValueField.OptionalInt },

            new HeaderField("How to train"),
            new ChoiceField<TrainingLength>("How long", new[] { ("Passes over the data (epochs)", TrainingLength.Epochs), ("Steps", TrainingLength.Steps) },
                () => f.Length, v => f.Length = v,
                "An epoch shows the model every example once; a few are usual for a small file. A step is one update of the weights.")
            {
                IsEnabled = () => Idle() && !f.Classifying,
                HelpText = () => f.Classifying
                    ? "A run that classifies its data is as long as a number of steps: how many rows the rules keep is not known until the classifier has seen them all, so a number of passes cannot be turned into steps."
                    : "An epoch shows the model every example once; a few are usual for a small file. A step is one update of the weights.",
            },
            new TextValueField("Epochs", () => Num(f.Epochs), v => f.Epochs = D(v))
                { IsEnabled = Idle, IsVisible = () => f.Length == TrainingLength.Epochs, Validate = Number(positive: true) },
            new TextValueField("Steps", () => Num(f.Steps), v => f.Steps = I(v))
                { IsEnabled = Idle, IsVisible = () => f.Length == TrainingLength.Steps, Validate = Whole(1) },
            new TextValueField("Learning rate", () => Num(f.LearningRate), v => f.LearningRate = D(v),
                "How far each step moves the weights. 1e-5 is a careful value for training every weight: larger learns faster but forgets more of what the model knew.")
                { IsEnabled = Idle, Validate = Number(positive: true) },
            new TextValueField("Sequence length", () => Num(f.SeqLen), v => f.SeqLen = I(v),
                "The longest example, in tokens. Longer text is cut into windows; a prompt that does not fit loses its start, never its completion. Longer sequences need more memory.")
                { IsEnabled = Idle, Validate = Whole(2) },
            new ChoiceField<TrainingTune>("Kind of fine-tuning", new[]
                {
                    ("The weights (full fine-tuning)", TrainingTune.Full),
                    ("Prompt tuning: learned rows before the prompt", TrainingTune.Prompt),
                    ("Prefix tuning: learned keys and values in every attention layer", TrainingTune.Prefix),
                },
                () => f.Tune, v => f.Tune = v,
                "--tune: prompt and prefix tuning train only a few vectors with every weight fixed (Rowan by default; try a learning rate near 1e-2) " +
                "and end with an adapter in the run's adapter folder, served beside the model; nothing goes into the model unless you bake it.")
                { IsEnabled = Idle },
            new TextValueField("Virtual tokens", () => Num(f.VirtualTokens), v => f.VirtualTokens = I(v), "--virtual-tokens: how many learned rows.")
                { IsEnabled = Idle, IsVisible = () => f.Virtual, Validate = Whole(1) },
            new TextValueField("Start from text", () => f.VirtualInit, v => f.VirtualInit = v.Trim(),
                "--virtual-init: the virtual tokens start as the rows of this text's tokens. Empty: tokens drawn from the data.")
                { IsEnabled = Idle, IsVisible = () => f.Virtual, Placeholder = "tokens drawn from the data" },
            new ChoiceField<TrainingScope>("What to train", new[]
                {
                    ("Everything", TrainingScope.Everything),
                    ("Everything but the token embedding", TrainingScope.AllButEmbedding),
                    ("Custom: weights chosen by pattern", TrainingScope.Custom),
                    ("Chosen experts (a model with routed experts)", TrainingScope.Experts),
                },
                () => f.Scope, v => f.Scope = v,
                "Leaving the token embedding fixed saves its share of the optimiser's memory, which for a small model with a large vocabulary is most of it.")
                { IsEnabled = () => Idle() && !f.Virtual },
            new TextValueField("Train only", () => f.TrainOnly, v => f.TrainOnly = v.Trim(),
                "--train-only: regular expressions over weight names (objectId/tensorName), separated by commas.")
                { IsEnabled = Idle, IsVisible = () => f.Scope == TrainingScope.Custom, Placeholder = "every weight" },
            new TextValueField("Keep fixed", () => f.Freeze, v => f.Freeze = v.Trim(),
                "--freeze: regular expressions over weight names (objectId/tensorName), separated by commas.")
                { IsEnabled = Idle, IsVisible = () => f.Scope == TrainingScope.Custom, Placeholder = "none" },
            new TextValueField("Experts", () => f.TrainExperts, v => f.TrainExperts = v.Trim(),
                "--train-experts: layer:expert, or a concept of the expert map (its strongest expert) or name:N (its N strongest), separated by commas. " +
                "Only these learn; the router and every other weight stay as they are.")
                { IsEnabled = Idle, IsVisible = () => f.Scope == TrainingScope.Experts, Placeholder = "python:4, 12:3" },
            new BoolField("Their router rows too", () => f.TrainExpertRoutes, v => f.TrainExpertRoutes = v,
                "--train-expert-routes: each chosen expert's row of its layer's router learns as well, every other row fixed.")
                { IsEnabled = Idle, IsVisible = () => f.Scope == TrainingScope.Experts },
            new TextValueField("Rows to train", () => f.TrainRows, v => f.TrainRows = v.Trim(),
                "--train-rows: new trains only the embedding and head rows of the tokens a tokenizer change added (stage 1 of re-training after one, " +
                "set up from the Tokenizer page); or a file of token ids, one a line. Empty: every row.")
                { IsEnabled = Idle, Placeholder = "every row" },
            new TextValueField("Batch", () => Num(f.Batch), v => f.Batch = I(v),
                "Sequences in one forward pass. Each step learns from batch × accumulation sequences; how that is split changes only the memory used, not what is learned.")
                { IsEnabled = Idle, Validate = Whole(1) },
            new TextValueField("Accumulation", () => Num(f.Accumulate), v => f.Accumulate = I(v),
                "Forward passes that make one step. If the GPU runs out of memory, lower the batch and raise this by the same factor: the result is the same.")
                { IsEnabled = Idle, Validate = Whole(1) },

            new HeaderField("Nodes", "Empty trains on one device, as usual."),
            new ChoiceField<bool>("Use more devices to", new[] { ("Spread one model across them", false), ("Train a copy of the model on each", true) },
                () => f.DataParallel, v => f.DataParallel = v,
                "Spread one model (--tp-local): its layers are divided between the devices, for a model too large for one; a step is not faster. " +
                "A copy on each (--dp-local): every device holds the whole model beside the training machine's own and takes a share of each step's sequences, so a step takes less time.")
                { IsEnabled = Idle },
            new TextValueField("Devices", () => f.TpLocal, v => f.TpLocal = v.Trim(),
                "GPU numbers (and cpu) of the training machine, separated by commas (0,1, or 0,cpu). Spreading one model: the devices it is divided between (--tp-local). " +
                "Copies: one more copy on each, beside the training machine's own (--dp-local): 1 for a second GPU.")
                { IsEnabled = Idle, Placeholder = "one device", Validate = v => TrainingArguments.NodeProblems(new TrainingSettings { TpLocal = v }).FirstOrDefault() },
            new TextValueField("Cluster partners", () => f.TpNodes, v => f.TpNodes = v.Trim(),
                "--tp, or --dp for copies: other machines that train with the server, host:port of each (an amql-cli tp-worker, or another server's cluster endpoint), separated by commas. The server uses its own cluster key to reach them.")
                { IsEnabled = Idle, IsVisible = () => !f.IsLocal, Placeholder = "none" },
            new TextValueField("Capacities (GB)", () => f.TpCapacities, v => f.TpCapacities = v.Trim(),
                "--tp-capacity: how much memory each node may use, in GB, the training machine's own first, separated by commas. Empty lets each node say what it has.")
                { IsEnabled = Idle, IsVisible = () => !f.DataParallel, Placeholder = "as each node says",
                  Validate = v => TrainingArguments.NodeProblems(new TrainingSettings { TpCapacities = v }).FirstOrDefault() },
            new TextValueField("Shares", () => f.TpCapacities, v => f.TpCapacities = v.Trim(),
                "--dp-capacity: each copy's share of a step's sequences, the training machine's own first, separated by commas, such as 2,1,1. Empty gives every copy the same.")
                { IsEnabled = Idle, IsVisible = () => f.DataParallel, Placeholder = "equal",
                  Validate = v => TrainingArguments.List(v).All(x => double.TryParse(x, NumberStyles.Float, CultureInfo.InvariantCulture, out double w) && w >= 0 && double.IsFinite(w))
                      ? null : "Enter numbers, 0 or more, separated by commas." },
            new ChoiceField<bool>("Bring the copies together", new[] { ("Every step (what one device would learn)", false), ("After several steps each", true) },
                () => f.DpLocalSteps > 0, v => f.DpLocalSteps = v ? Math.Max(f.DpLocalSteps, 16) : 0,
                "--dp-sync. Every step: each copy works out its share and the training machine adds the results up, as one device would learn, sooner. " +
                "After several steps each: every copy trains on its own, then they are averaged; far less is sent between them, but the result is no longer one device's. " +
                "It cannot be changed once the run has started.")
                { IsEnabled = Idle, IsVisible = () => f.DataParallel },
            new TextValueField("Steps between averaging", () => Num(f.DpLocalSteps), v => f.DpLocalSteps = I(v),
                "--dp-sync every:K: the steps each copy takes on its own before they are averaged.")
                { IsEnabled = Idle, IsVisible = () => f.DataParallel && f.DpLocalSteps > 0, Validate = Whole(1) },
            new ChoiceField<string>("Averaging", new[] { ("The mean of the copies", "avg"), ("With Nesterov momentum", "nesterov") },
                () => f.DpOuter == "nesterov" ? "nesterov" : "avg", v => f.DpOuter = v, "--dp-outer: avg or nesterov.")
                { IsEnabled = Idle, IsVisible = () => f.DataParallel && f.DpLocalSteps > 0 },
            new TextValueField("Averaging rate", () => f.DpOuterLearningRate is { } r ? Num(r) : "", v => f.DpOuterLearningRate = v.Trim().Length == 0 ? null : D(v),
                "--dp-outer-lr: how far the model moves towards the copies' mean. Empty: 1 for the mean, 0.7 with Nesterov momentum.")
                { IsEnabled = Idle, IsVisible = () => f.DataParallel && f.DpLocalSteps > 0, Placeholder = "amql-cli's own",
                  Validate = v => v.Trim().Length == 0 ? null : Number(positive: true)(v) },
            new TextValueField("Averaging momentum", () => f.DpOuterMomentum is { } m ? Num(m) : "", v => f.DpOuterMomentum = v.Trim().Length == 0 ? null : D(v),
                "--dp-outer-momentum: from 0 up to, not including, 1. Empty: 0.9.")
                { IsEnabled = Idle, IsVisible = () => f.DataParallel && f.DpLocalSteps > 0 && f.DpOuter == "nesterov", Placeholder = "0.9",
                  Validate = v => v.Trim().Length == 0 || (double.TryParse(v.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double m) && m >= 0 && m < 1)
                      ? null : "Enter a number from 0 up to, not including, 1." },
            new ChoiceField<string>("Copies send", new[] { ("Full precision (f32)", "f32"), ("Half the bytes (bf16)", "bf16") },
                () => f.DpWire == "bf16" ? "bf16" : "f32", v => f.DpWire = v,
                "--dp-wire: what each copy sends the training machine. bf16 halves it and rounds what is sent; the weights sent back are always full precision.")
                { IsEnabled = Idle, IsVisible = () => f.DataParallel },

            new HeaderField("Advanced", "Everything here starts at amql-cli's own default; a setting left at its default adds nothing to the command line."),
            new ChoiceField<string>("Device", new[] { ("The GPU when there is one, else the CPU", "auto"), ("GPU only", "cuda"), ("CPU", "cpu") },
                () => f.Device, v => f.Device = v) { IsEnabled = Idle },
            new TextValueField("Warm-up steps", () => Num(f.Warmup), v => f.Warmup = I(v), "--warmup: the learning rate climbs to its value over this many steps.")
                { IsEnabled = Idle, Validate = Whole(0) },
            new ChoiceField<string>("Schedule", new[] { ("Cosine down to the lowest rate", "cosine"), ("Linear down to the lowest rate", "linear"), ("Constant", "constant") },
                () => f.Schedule, v => f.Schedule = v, "--schedule: how the learning rate falls after the warm-up.") { IsEnabled = Idle },
            new TextValueField("Lowest learning rate", () => Num(f.MinLearningRate), v => f.MinLearningRate = D(v), "--min-lr")
                { IsEnabled = Idle, Validate = Number(positive: false) },
            new TextValueField("Weight decay", () => Num(f.WeightDecay), v => f.WeightDecay = D(v), "--weight-decay (decoupled, AdamW)")
                { IsEnabled = Idle, Validate = Number(positive: false) },
            new TextValueField("Gradient clip", () => Num(f.Clip), v => f.Clip = D(v), "--clip: the largest gradient norm a step may use (0: no clipping).")
                { IsEnabled = Idle, Validate = Number(positive: false) },
            new TextValueField("Score held-out every", () => Num(f.EvalEvery), v => f.EvalEvery = I(v), "--eval-every: steps between held-out scores.")
                { IsEnabled = Idle, Validate = Whole(0) },
            new TextValueField("Checkpoint every (steps)", () => Num(f.SaveEvery), v => f.SaveEvery = I(v),
                "--save-every: steps between checkpoints (0: only at a pause and at the end).") { IsEnabled = Idle, Validate = Whole(0) },
            new TextValueField("…and at least every (min)", () => Num(f.SaveMinutes), v => f.SaveMinutes = D(v), "--save-minutes (0: no time trigger).")
                { IsEnabled = Idle, Validate = Number(positive: false) },
            new TextValueField("Checkpoints kept", () => Num(f.Keep), v => f.Keep = I(v),
                "--keep: older checkpoints are deleted (the best held-out weights are kept besides).") { IsEnabled = Idle, Validate = Whole(1) },
            new TextValueField("Seed", () => Num(f.Seed), v => f.Seed = I(v), "--seed: the order the data is shown in.") { IsEnabled = Idle, Validate = Whole(0) },
            new TextValueField("Pause after (minutes)", () => f.MaxMinutes is { } m ? Num(m) : "", v => f.MaxMinutes = v.Trim().Length == 0 ? null : D(v),
                "--max-minutes: the run pauses and saves after this long, to be resumed later.")
                { IsEnabled = Idle, Placeholder = "no limit", Validate = TextValueField.OptionalNumber },
            new TextValueField("CPU threads", () => f.Threads is { } t ? Num(t) : "", v => f.Threads = v.Trim().Length == 0 ? null : I(v),
                "--threads, when training on the CPU.") { IsEnabled = Idle, Placeholder = "half the cores", Validate = TextValueField.OptionalInt },
            new PathField("Start from a patch", directory: false, () => f.StartPatch, v => f.StartPatch = v,
                "--patch: a weight patch applied to the model before training starts. Space clears it.") { MustExist = true, IsEnabled = Idle },
            new BoolField("TF32 tensor cores", () => f.Tf32, v => f.Tf32 = v, "--tf32: faster matrix products, slightly less exact.") { IsEnabled = Idle },
            new BoolField("Keep every layer's activations", () => f.NoRecompute, v => f.NoRecompute = v,
                "--no-recompute: about a third faster; needs much more memory.") { IsEnabled = Idle },
            new TextValueField("Extra arguments", () => f.ExtraArguments, v => f.ExtraArguments = v.Trim(),
                "Passed to amql-cli train as typed, after everything else (e.g. --beta2 0.99 --pause-grace 60).") { IsEnabled = Idle, Placeholder = "none" },
            new ActionField("Command line", () => TuiKit.ShowText("Command line", CommandLine(f), wrap: true),
                "What Start runs. Enter shows it whole, to read or copy.", () => TuiKit.Shorten(CommandLine(f), 70)),
        });
    }

    /// <summary>
    /// Fills the settings from another page (the Tokenizer page's pre-training and
    /// re-training stages): model, data, run folder, length and what to train. Nothing starts.
    /// </summary>
    public void Prefill(TrainingSettings settings)
    {
        if (Session.IsActive)
        {
            TuiKit.ShowText("Train", "A training run is going, so the settings cannot be changed now. The run this was for:\n\n" +
                                     TrainingArguments.CommandLine(TrainingArguments.Start(settings)), wrap: true);
            return;
        }
        var f = Form;
        f.Target = "";
        f.Container = settings.Container;
        f.DataFiles = settings.DataList.ToList();
        f.RunDirectory = settings.RunDirectory;
        f.Length = settings.Length;
        f.Epochs = settings.Epochs;
        f.Steps = settings.Steps;
        f.Scope = settings.Scope;
        f.Tune = settings.Tune;
        f.VirtualTokens = settings.VirtualTokens;
        f.VirtualInit = settings.VirtualInit;
        f.TrainOnly = settings.TrainOnly;
        f.Freeze = settings.Freeze;
        f.TrainRows = settings.TrainRows;
        f.Result = settings.Result;
        f.NewModel = settings.NewModel;
        Saved.AutoName = settings.RunDirectory.Length == 0;
        Rename();
        DescribeData();
        Changed();
        _tabs.Value = _settingsTab;
    }

    /// <summary>What Start runs: amql-cli train here, or the same on the chosen server.</summary>
    private static string CommandLine(TrainingSettings f)
    {
        ValidationSession.ResolveTrainingClassifier(f.Validation);     // the validation classifier's address; its key is never shown
        return CommandLineOf(f);
    }

    private static string CommandLineOf(TrainingSettings f) =>
        !f.IsLocal && RemoteServers.Find(f.Target) is { } server
            ? TrainingSession.RemoteCommandLine(server.Label, Path.GetFileName(f.Container.TrimEnd('/', '\\')),
                TrainingArguments.RemoteArguments(f), TrainingArguments.RemoteTp(f), TrainingArguments.RemoteDp(f),
                f.TrainLoaded ? (f.LoadedModel.Length > 0 ? f.LoadedModel : "<the model loaded from it>") : null)
            : TrainingArguments.CommandLine(TrainingArguments.Start(f));

    private void Changed()
    {
        AppSettings.Current.Save();
        _fields.Refresh();
    }

    /// <summary>Names the run after the model and the data file, until the name has been typed by hand.</summary>
    private void Rename()
    {
        if (Saved.AutoName && (Form.Container.Length > 0 || Form.DataFile.Length > 0))
        {
            string runs = TrainingTools.RunsFolder;
            Form.RunDirectory = Path.Combine(runs, TrainingRuns.SuggestName(runs, Form.Container, Form.DataFile));
        }
    }

    private void ChooseModel()
    {
        var names = _models.Select(m => $"{m.Name}  ({m.Summary})").Append("Another folder…").ToList();
        int selected = Math.Max(0, _models.FindIndex(m => ServerOptions.SamePath(m.Path, Form.Container)));
        if (TuiKit.Choose("Model to train", names, selected, "The models AMQL Studio knows (the Server page sets where it looks).") is not { } index)
        {
            return;
        }
        if (index < _models.Count)
        {
            Form.Container = _models[index].Path;
        }
        else if (TuiKit.PickPath("A container folder (it holds index.json)", directory: true, Form.Container) is { } path)
        {
            if (!File.Exists(Path.Combine(path, "index.json")))
            {
                TuiKit.Info("Train", "That folder is not a container (it has no index.json). Make one with Tools ▸ encode or from-gguf.");
                return;
            }
            Form.Container = path;
        }
        Rename();
    }

    /// <summary>The files to validate: add one, or choose one to remove it.</summary>
    private void EditValidateFiles()
    {
        var v = Form.Validation;
        int selected = 0;
        while (true)
        {
            var files = v.FileList;
            var items = files.Select((d, i) => $"{i + 1}. {Amql.Hf.Datasets.DataFiles.Display(d)}").Append("Add a file…").Append("Add a Hugging Face dataset…").ToList();
            if (TuiKit.Choose("Files to validate", items, Math.Min(selected, items.Count - 1),
                    "Scored row by row as the run goes. Choose a file to remove it.") is not { } index)
            {
                break;
            }
            if (index == files.Count + 1)
            {
                if (HfDatasetTui.Ask("to validate on") is { } spec)
                {
                    files.Add(spec);
                    selected = files.Count - 1;
                }
            }
            else if (index == files.Count)
            {
                if (TuiKit.PickPath("A file to validate", directory: false, files.LastOrDefault() ?? "") is { Length: > 0 } path)
                {
                    if (!File.Exists(path))
                    {
                        TuiKit.Info("Validation", $"The file does not exist: {path}");
                        continue;
                    }
                    files.Add(path);
                    selected = files.Count - 1;
                }
            }
            else if (TuiKit.Confirm("Files to validate", $"Remove {files[index]}?", "_Remove", "_Keep"))
            {
                files.RemoveAt(index);
                selected = index;
            }
            v.Files = files;
        }
        Changed();
    }

    /// <summary>The list of data files: add one, or choose one to move up or down or remove.</summary>
    private void EditDataFiles()
    {
        var f = Form;
        int selected = 0;
        while (true)
        {
            var files = f.DataList;
            var items = files.Select((d, i) => $"{i + 1}. {d}").Append("Add a file…").Append("Add a Hugging Face dataset…").ToList();
            if (TuiKit.Choose("Training data", items, Math.Min(selected, items.Count - 1),
                    "Trained in this order each epoch. Choose a file to move or remove it.") is not { } index)
            {
                break;
            }
            if (index == files.Count)
            {
                if (TuiKit.PickPath("A training data file", directory: false, files.LastOrDefault() ?? "") is { Length: > 0 } path)
                {
                    if (!File.Exists(path))
                    {
                        TuiKit.Info("Training data", $"The file does not exist: {path}");
                        continue;
                    }
                    files.Add(path);
                    selected = files.Count - 1;
                }
            }
            else if (index == files.Count + 1)
            {
                if (HfDatasetTui.Ask(f.Classifying ? "to classify as the run trains" : "to train on") is { } spec)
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
            f.DataFiles = files;
        }
        Rename();
        DescribeData();
        Changed();
    }

    private async void DescribeData()
    {
        string data = Form.DataFile, eval = Form.EvalFile;
        bool prompts = Form.OnPolicy, plain = Form.Classifying;
        // Plain data is described as detection reads it (format, columns, rows sampled), each file in turn.
        var files = Form.DataList;
        string dataInfo = data.Length == 0 ? ""
            : plain ? await Task.Run(() => string.Join(" ", files.Select(d => (files.Count > 1 ? Amql.Hf.Datasets.DataFiles.Display(d) + ": " : "") + TrainingData.DescribePlain(d))))
            : await Task.Run(() => TrainingData.Describe(data, prompts));
        string evalInfo = eval.Length == 0 ? "" : await Task.Run(() => TrainingData.Describe(eval, prompts));
        if (data == Form.DataFile && eval == Form.EvalFile)
        {
            _dataInfo = dataInfo;
            _evalInfo = evalInfo;
            _fields.Refresh();
        }
    }

    private async Task CheckModelAsync()
    {
        if (Form.Container.Length == 0)
        {
            TuiKit.Info("Check model", "Choose the model to check.");
            return;
        }
        TuiKit.Say("Checking the model: loading it, comparing it with the inference runtime and testing its gradients…");
        var result = await TrainingTools.CheckAsync(Form.Container, Form.Device, null);
        string head = result.ExitCode switch
        {
            0 => "This model can be trained. What amql-cli train check found:",
            1 => "The check did not pass. What amql-cli train check said:",
            _ => $"The check could not run (exit code {result.ExitCode?.ToString(CultureInfo.InvariantCulture) ?? "none"}). What amql-cli said:",
        };
        TuiKit.ShowText("Check model", head + "\n\n" + (result.Text.Length > 0 ? result.Text : "(nothing)"), wrap: true);
    }

    // ── classifying plain data ──────────────────────────────────────────────

    /// <summary>What the rules file does, for the Rules file field's help.</summary>
    private void DescribeRules()
    {
        string path = Form.Classify.RulesFile.Trim();
        _rulesAskNoModel = false;
        if (path.Length == 0)
        {
            _rulesInfo = "No rules file yet: make one on the Classify page.";
        }
        else if (!File.Exists(path))
        {
            _rulesInfo = $"The rules file does not exist: {path}";
        }
        else
        {
            try
            {
                var rules = Amql.Classify.ClassifyRules.Load(path);
                _rulesAskNoModel = rules.Classifier.IsNone;
                _rulesInfo = TrainingData.DescribeRules(rules).Replace(Environment.NewLine, " ");
            }
            catch (Exception e) when (e is Amql.Classify.ClassifyRulesException or IOException or UnauthorizedAccessException or
                                           InvalidOperationException or FormatException or System.Text.Json.JsonException)
            {
                _rulesInfo = $"The rules file does not load: {e.Message}";
            }
        }
        _fields.Refresh();
    }

    private async Task ListClassifyModelsAsync()
    {
        string server = _classifyChoice, typed = Form.Classify.Server;
        _modelsInfo = "Asking the server for its models…";
        _fields.Refresh();
        var list = await TrainingClassify.ListModelsAsync(server, typed);
        if (server == _classifyChoice)
        {
            _classifyModels = list.Models.ToList();
            _modelsInfo = list.Info;
            if (Form.Classify.Model.Length == 0 && _classifyModels.Count == 1)
            {
                Form.Classify.Model = _classifyModels[0].Id;
                AppSettings.Current.Save();
            }
            _fields.Refresh();
        }
    }

    private async Task ChooseClassifyModelAsync()
    {
        await ListClassifyModelsAsync();
        var items = _classifyModels.Select(TrainingClassify.Describe).Append("Type a name…").ToList();
        int selected = Math.Max(0, _classifyModels.FindIndex(m => m.Id == Form.Classify.Model));
        if (TuiKit.Choose("Classifier model", items, selected, _modelsInfo) is not { } index)
        {
            return;
        }
        if (index < _classifyModels.Count)
        {
            Form.Classify.Model = _classifyModels[index].Id;
        }
        else if (TuiKit.Ask("Classifier model", "Model", Form.Classify.Model, help: "The model's name on the server, as /v1/models lists it.") is { } typed)
        {
            Form.Classify.Model = typed.Trim();
        }
        Changed();
    }

    // ── history of configurations ───────────────────────────────────────────

    private static TrainingHistory History => TrainingSession.History;

    /// <summary>The page is being left: the form is kept as a new newest entry when it was changed from the one it shows.</summary>
    private static void RecordEdited()
    {
        try
        {
            History.RecordEdited(Form, Saved.AutoName);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or NotSupportedException or System.Text.Json.JsonException)
        {
            // the history is a convenience
        }
    }

    /// <summary>Loads the configuration before or after the one shown; a changed form is kept first, so nothing is lost.</summary>
    private void StepHistory(bool later)
    {
        if (Session.IsActive)
        {
            return;
        }
        if (History.Step(Form, Saved.AutoName, later) is not { } entry)
        {
            TuiKit.Say(later ? "This is the newest configuration." : "This is the earliest configuration.");
            _fields.Refresh();
            return;
        }
        var snapshot = entry.Value;
        Saved.Form = snapshot.Settings;
        Saved.AutoName = snapshot.AutoName;
        Rename();
        RestoreRules(snapshot);
        AppSettings.Current.Save();
        BuildFields();      // the fields read the settings they were made with: make them again for the loaded ones
        DescribeData();
        DescribeRules();
        if (Form.Classifying)
        {
            TuiKit.GuardAsync(ListClassifyModelsAsync);
        }
        TuiKit.Say($"Loaded {History.Entries.Describe()}.");
    }

    /// <summary>A configuration kept with its rules: when the file now holds something else (or is gone), asks before
    /// writing them back, offering a new file instead.</summary>
    private static void RestoreRules(TrainingSnapshot snapshot)
    {
        string path = Form.Classify.RulesFile.Trim();
        if (snapshot.RulesText is not { } text || !Form.Classifying || path.Length == 0 || TrainingHistory.ReadRules(path) == text)
        {
            return;
        }
        string name = Path.GetFileName(path);
        string now = File.Exists(path) ? $"{path} holds other rules now." : $"{path} is no longer there.";
        var choice = TuiKit.Choose("Rules of this configuration",
            new[] { $"Write the rules as they were back to {name}", "Save them under a new name and use that file", $"Leave {name} as it is" }, 1,
            $"This configuration was kept with its rules, and {now} Leaving the file as it is means a run uses the rules it holds now.");
        string? target = choice switch
        {
            0 => path,
            1 => TuiKit.PickPath("Save the rules of this configuration as", directory: false,
                Path.Combine(Path.GetDirectoryName(path) ?? "", name.Replace(Amql.Classify.ClassifyRules.Extension, "", StringComparison.OrdinalIgnoreCase) +
                                                                 "-earlier" + Amql.Classify.ClassifyRules.Extension), mustExist: false),
            _ => null,
        };
        if (target is not { Length: > 0 })
        {
            return;
        }
        try
        {
            string? folder = Path.GetDirectoryName(Path.GetFullPath(target));
            if (!string.IsNullOrEmpty(folder))
            {
                Directory.CreateDirectory(folder);
            }
            File.WriteAllText(target + ".tmp", text);
            File.Move(target + ".tmp", target, overwrite: true);
            Form.Classify.RulesFile = target;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            TuiKit.Info("Rules", $"The rules could not be written to {target}: {e.Message}");
        }
    }

    // ── start, pause, resume, stop ──────────────────────────────────────────

    private void Start()
    {
        TrainingSession.ResolveClassifier(Form);       // a server Studio knows by its id, as its address
        ValidationSession.ResolveTrainingClassifier(Form.Validation);
        var problems = TrainingArguments.Problems(Form);
        if (problems.Count > 0)
        {
            TuiKit.Info("Train", string.Join("\n", problems));
            return;
        }
        if (!Form.IsLocal)
        {
            TuiKit.GuardAsync(StartRemoteAsync);
            return;
        }
        _output.Text = "";
        Session.Start(Form.Clone());
    }

    private async Task StartRemoteAsync()
    {
        var settings = Form.Clone();
        var problems = TrainingArguments.RemoteProblems(settings);
        if (problems.Count > 0)
        {
            TuiKit.Info("Train", string.Join("\n", problems.Distinct()));
            return;
        }
        if (RemoteServers.Find(settings.Target) is not { } server)
        {
            TuiKit.Info("Train", "The server chosen under Run on is no longer in the list of remote servers. Choose where to train again.");
            return;
        }
        string name = Path.GetFileName(settings.Container.TrimEnd('/', '\\'));
        var store = await server.Client.GetStoreAsync();
        if (!store.Ok)
        {
            TuiKit.Info("Train", $"{server.Label} did not list its model store: {store.Error}");
            return;
        }
        if (!store.Value!.Containers.Any(c => string.Equals(c.Name, name, StringComparison.Ordinal)))
        {
            TuiKit.Info("Train", $"{name} is not in {server.Label}'s model store, and the run trains from there. " +
                                 "Send it with Send model… in the desktop window (the remote server's page), then Start again.");
            return;
        }
        _output.Text = "";
        Session.StartRemote(settings);
    }

    private async Task FetchSelectedAsync()
    {
        if (SelectedRun is not { } run)
        {
            return;
        }
        if (run.Remote is not { } remote)
        {
            TuiKit.Info("Fetch results", $"{run.Name} trained on this computer: its results are here already.");
            return;
        }
        if (Session.Remote is not null && Session.RunDirectory is { } shown && ServerOptions.SamePath(shown, run.Directory))
        {
            await Session.FetchResultsAsync();
            TuiKit.Info("Fetch results", Session.FetchStatus ?? "");
        }
        else
        {
            TuiKit.Say($"Fetching {run.Name}'s results from {remote.ServerName ?? remote.Server}…");
            var (_, status) = await TrainingSession.FetchAsync(run.Directory, remote, line => TuiKit.Say(line));
            TuiKit.Info("Fetch results", status);
        }
        await RefreshRunsAsync();
    }

    private void ResumeShown()
    {
        if (Session.RunDirectory is { } dir)
        {
            _output.Text = "";
            Session.Resume(dir);
        }
    }

    private void Stop()
    {
        if (Session.CanStop && TuiKit.Confirm("Stop the run", Session.StopQuestion(), "_Stop without saving", "_Keep training"))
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
            if (!active)
            {
                Rename();       // the run's folder is taken now
            }
            _fields.Refresh();
            TuiKit.GuardAsync(RefreshRunsAsync);
        }
        _wasActive = active;
        if (Session.State != _lastState)
        {
            var state = _lastState = Session.State;
            if (state == TrainingState.Failed)
            {
                // What amql-cli said, in full, and its output behind it.
                _tabs.Value = _outputTab;
                TuiKit.ShowText("Training failed", Session.Message ?? "amql-cli train failed.", wrap: true);
            }
            else if (state == TrainingState.Finished)
            {
                TuiKit.Say($"Training finished after {Session.Progress.Step} steps. Runs ▸ Make a model turns it into a new model.");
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
            TrainingState.Running or TrainingState.Finished => TuiKit.Good,
            TrainingState.Starting or TrainingState.Pausing or TrainingState.Paused or TrainingState.Stopped => TuiKit.Warn,
            TrainingState.Failed => TuiKit.Bad,
            _ => TuiKit.Idle,
        };
        _dot.SetNeedsDraw();
        _folder.Text = (s.RunDirectory ?? "Choose a model and a data file under Settings, then Start. Earlier runs are under Runs.") +
                       (s.Remote is null ? "" : $"  (mirrors {s.Remote.Run} on {s.RemoteServerName}" + (s.FetchStatus is { } fetch ? $"; {fetch}" : "") + ")");
        _start.Enabled = !s.IsActive;
        _pause.Enabled = s.CanPause;
        _pause.Text = s.State == TrainingState.Pausing ? "Pausing…" : "Pause";
        _resume.Enabled = s.CanResume;
        _stop.Enabled = s.CanStop;

        int width = Math.Max(10, _root.Viewport.Width - 44);
        if (!p.Started)
        {
            _bar.Text = "";
            _numbers.Text = "";
            _lossChart.Text = "";
            _evalChart.Text = "";
        }
        else
        {
            _bar.Text = TuiKit.Bar(p.Fraction, Math.Min(width, 60)) + $"  step {p.Step:N0} of {p.TotalSteps:N0}";
            var parts = new List<string>();
            if (p.Loss is { } loss) parts.Add($"loss {TrainingRuns.Loss(loss)}");
            if (p.EvalLoss is { } eval)
            {
                parts.Add($"held-out {TrainingRuns.Loss(eval)}" + (p.BestEvalLoss is { } best ? $" (best {TrainingRuns.Loss(best)} at step {p.BestEvalStep})" : ""));
            }
            if (p.ReverseKl is { } kl) parts.Add($"reverse KL {TrainingRuns.Loss(kl)}");
            if (p.TokensPerSecond is { } speed) parts.Add($"{speed:N0} tok/s");
            if (s.IsActive && p.Remaining is { } left) parts.Add($"{TrainingRuns.Duration(left)} left");
            if (p.Checkpoints.Count > 0) parts.Add($"saved at step {p.Checkpoints[^1].Step}");
            _numbers.Text = string.Join(" · ", parts);
            _lossChart.Text = Curve("Training loss", p.LossPoints, width);
            _evalChart.Text = p.EvalPoints.Count > 0 ? Curve("Held-out loss", p.EvalPoints, width) : "";
        }
        _lossChart.SetNeedsDraw();
        _evalChart.SetNeedsDraw();
        // A run that classifies its data: how the classifier is getting on, above the trainer's latest note.
        string classify = p.Classifying ? "Classifier: " + p.ClassifySummary : "";
        _message.Text = s.Message ?? string.Join("\n", new[] { classify, p.Notes.Count > 0 ? p.Notes[^1] : "" }.Where(l => l.Length > 0));
        string table = ValidationText(p.Validations, _validationByFile, width + 30);
        if (_validation.Text != table)
        {
            _validation.Text = table;
        }
    }

    /// <summary>The Validation tab: one row per class (or file) and All, then each one's loss over the steps.</summary>
    internal static string ValidationText(IReadOnlyList<ValidationReportView> reports, bool files, int width)
    {
        if (reports.Count == 0)
        {
            return "No validation in this run. Add files to validate under Settings ▸ Validation; the table is read from the run's log, " +
                   "so a run started in a terminal with --validate shows here too.";
        }
        var latest = reports[^1];
        var rows = ValidationTable.Rows(reports, files);
        int name = Math.Clamp(rows.Max(r => r.Name.Length) + 2, 8, 32);
        string first = reports.Count > 1 ? $"Step {reports[0].Step ?? 0}" : "Step 0";
        var lines = new List<string>
        {
            $"At step {latest.Step ?? 0:N0}: {latest.Rows:N0} rows scored" + (latest.Unusable > 0 ? $", {latest.Unusable:N0} unusable" : "") +
            (latest.Unclassified > 0 ? $", {latest.Unclassified:N0} unclassified" : "") +
            (latest.FailAbove is { } limit ? $"; failing is above {TrainingArguments.Number(limit)} nats" : "") + $"   (showing {(files ? "files" : "classes")})",
            "",
            (files ? "File" : "Class").PadRight(name) + "Rows".PadLeft(9) + first.PadLeft(11) + "Latest".PadLeft(9) + "Change".PadLeft(9) + "Bits/B".PadLeft(8) + "Failing".PadLeft(9),
        };
        foreach (var r in rows)
        {
            lines.Add(TuiKit.Shorten(r.Name, name - 1).PadRight(name) + r.Rows.ToString("N0").PadLeft(9) + ValidationTableRow.Loss3(r.FirstLoss).PadLeft(11) +
                      ValidationTableRow.Loss3(r.Loss).PadLeft(9) + ValidationTableRow.Signed(r.Change).PadLeft(9) +
                      (r.BitsPerByte is { } b ? b.ToString("0.000", CultureInfo.InvariantCulture) : "–").PadLeft(8) +
                      (r.Failing is { } f ? f.ToString("N0") : "–").PadLeft(9));
        }
        if (reports.Count > 1)
        {
            lines.Add("");
            foreach (var (seriesName, points) in ValidationTable.Series(reports, files))
            {
                lines.Add(Curve(TuiKit.Shorten(seriesName, 14), points, Math.Max(10, width - 40)));
            }
        }
        return string.Join("\n", lines);
    }

    /// <summary>A loss series as a sparkline between its lowest and highest value, with where it started and where it is.</summary>
    internal static string Curve(string title, IReadOnlyList<(int Step, double Loss)> points, int width)
    {
        var values = points.Select(p => p.Loss).Where(double.IsFinite).ToList();
        if (values.Count == 0)
        {
            return "";
        }
        // More points than cells: every cell shows the mean of its share of the steps.
        if (values.Count > width)
        {
            var folded = new List<double>(width);
            for (int i = 0; i < width; i++)
            {
                int from = i * values.Count / width, to = Math.Max(from + 1, (i + 1) * values.Count / width);
                folded.Add(values.Skip(from).Take(to - from).Average());
            }
            values = folded;
        }
        double min = values.Min(), max = values.Max();
        // One eighth of the range under the lowest value, so the lowest is still a visible bar.
        double floor = max > min ? min - (max - min) / 7 : min - 1;
        string spark = TuiKit.Sparkline(values.Select(v => v - floor), values.Count, max - floor);
        double first = points.First(p => double.IsFinite(p.Loss)).Loss, last = points.Last(p => double.IsFinite(p.Loss)).Loss;
        return $"{title,-14} {spark}  {TrainingRuns.Loss(first)} → {TrainingRuns.Loss(last)}";
    }

    // ── runs on disk ────────────────────────────────────────────────────────

    private async Task RefreshRunsAsync()
    {
        string folder = TrainingTools.RunsFolder;
        _runs = await Task.Run(() => TrainingRuns.List(folder));
        if (!_lookedForLiveRun)
        {
            // A run left training when the app last closed (or started in another terminal) is followed again.
            _lookedForLiveRun = true;
            if (Session.RunDirectory is null && _runs.FirstOrDefault(r => r.State == TrainingRunState.Running) is { } live)
            {
                Session.Attach(live.Directory);
            }
        }
        int? keep = _runList.SelectedItem;
        _runRows.Clear();
        _runsFolder.Text = _runs.Count == 0 ? $"No runs yet in {folder}" : $"{_runs.Count} run{(_runs.Count == 1 ? "" : "s")} in {folder} · Enter shows one";
        int nameWidth = Math.Clamp(_runs.Select(r => r.Name.Length).DefaultIfEmpty(10).Max() + 2, 12, 40);
        foreach (var run in _runs)
        {
            _runRows.Add("  " + TuiKit.Shorten(run.Name, nameWidth - 1).PadRight(nameWidth) + run.Summary);
        }
        if (_runRows.Count > 0)
        {
            _runList.SelectedItem = Math.Clamp(keep ?? 0, 0, _runRows.Count - 1);
        }
    }

    private TrainingRunInfo? SelectedRun => _runList.SelectedItem is { } i && i >= 0 && i < _runs.Count ? _runs[i] : null;

    private void ResumeSelected()
    {
        if (SelectedRun is not { } run)
        {
            return;
        }
        if (!run.CanResume)
        {
            TuiKit.Info("Resume", $"{run.Name}: {run.Summary}. There is nothing to resume.");
            return;
        }
        _output.Text = "";
        Session.Resume(run.Directory);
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

    private async Task MakeModelAsync()
    {
        if (SelectedRun is not { } run)
        {
            return;
        }
        if (!run.CanExport)
        {
            TuiKit.Info("Make a model", $"{run.Name}: {run.Summary}. It has no saved weights to make a model from" +
                                        (run.State == TrainingRunState.Running ? " while it is training." : "."));
            return;
        }
        string from = run.HasBest ? "the weights that scored the best held-out loss" : $"the latest checkpoint (step {run.CheckpointStep})";
        string into = run.Remote is { } link ? $"{link.Container ?? "the model"} on {link.ServerName ?? "the server"}" : run.Container ?? "the model trained";
        if (TuiKit.Choose("Make a model", new[] { $"Update {into}", "Make a new model" }, help: $"From {from}.") is not { } choice)
        {
            return;
        }
        if (choice == 0)
        {
            TuiKit.Say("Writing the trained weights into the model…");
            var (_, updated) = await TrainingTools.UpdateModelAsync(run, OnOutputLine);
            TuiKit.ShowText("Make a model", updated, wrap: true);
            return;
        }
        if (TuiKit.PickPath($"A new, empty folder for the model made from {from}", directory: true,
                TrainingTools.SuggestModelFolder(run.Name), mustExist: false) is not { Length: > 0 } target)
        {
            return;
        }
        TuiKit.Say("Writing the new model: exporting the weights, copying the model and baking them in…");
        var (_, summary) = await TrainingTools.MakeModelAsync(run, target, OnOutputLine);
        TuiKit.ShowText("Make a model", summary, wrap: true);
        _models = await ModelLibrary.ScanAsync(AppSettings.Current);
    }

    private void ChangeRunsFolder()
    {
        if (TuiKit.PickPath("The folder training runs are kept in", directory: true, TrainingTools.RunsFolder, mustExist: false) is not { Length: > 0 } folder)
        {
            return;
        }
        Saved.RunsFolder = folder;
        Rename();
        Changed();
        TuiKit.GuardAsync(RefreshRunsAsync);
    }
}
