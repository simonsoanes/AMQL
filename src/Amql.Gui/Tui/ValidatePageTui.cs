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
/// Corpus validation from the terminal (<c>amql-cli validate</c>): the settings as a list, Validate / Stop, the
/// progress, the report by class and by file with the worst rows, and the earlier validations. It is the desktop
/// Validate page on the same <see cref="ValidationSession"/>.
/// </summary>
internal sealed class ValidatePageTui : ITuiPage, IDisposable
{
    private readonly View _root = new() { CanFocus = true };
    private readonly ColorLabel _dot = new(TuiKit.Idle) { Text = "●", X = 0, Y = 0, Width = 1 };
    private readonly Label _status = new() { X = 2, Y = 0, Width = Dim.Fill(30), Height = 1 };
    private readonly Label _folder = new() { X = 2, Y = 1, Width = Dim.Fill(), Height = 1 };
    private readonly Label _bar = new() { X = 2, Y = 2, Width = Dim.Fill(), Height = 1 };
    private readonly Label _numbers = new() { X = 2, Y = 3, Width = Dim.Fill(), Height = 1 };
    private readonly Label _message = new() { X = 2, Y = 4, Width = Dim.Fill(), Height = 2 };
    private readonly Button _start, _stop;
    private readonly Tabs _tabs;
    private readonly View _resultsTab, _outputTab;
    private readonly FieldList _fields = new(3);
    private readonly TextView _results = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(1), ReadOnly = true };
    private readonly ListView _list = new() { X = 0, Y = 1, Width = Dim.Fill(), Height = Dim.Fill(2) };
    private readonly ObservableCollection<string> _listRows = new();
    private readonly Label _listFolder = new() { X = 0, Y = 0, Width = Dim.Fill() };
    private readonly TextView _output = new() { X = 0, Y = 0, Width = Dim.Fill(), Height = Dim.Fill(), ReadOnly = true };

    private List<ModelEntry> _models = new();
    private List<ValidationInfo> _validations = new();
    private bool _byFile, _scanned, _wasActive;
    private string _shownKey = "";
    private string _worst = "";
    private ValidationSessionState _lastState;

    /// <summary>The classifier server chosen: "" for the rules file's own, a ClassifierServers id, or <c>url</c>.</summary>
    private string _classifyChoice = "";

    private static ValidationSession Session => ValidationSession.Instance;
    private static ValidatePageSettings Saved => AppSettings.Current.Validate;
    private static ValidateSettings Form => Saved.Form;

    public ValidatePageTui(Shell shell)
    {
        _ = shell;
        _root.Add(_dot, _status, _folder, _bar, _numbers, _message);
        _start = TuiKit.Button("Validate", Start, Pos.AnchorEnd(26), 0);
        _stop = TuiKit.Button("Stop", () => Session.Stop(), Pos.AnchorEnd(11), 0);
        _root.Add(_start, _stop);

        _tabs = new Tabs { TabStop = TabBehavior.TabStop, X = 0, Y = 7, Width = Dim.Fill(), Height = Dim.Fill() };
        var settings = new View { Title = "_Settings", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _fields.LabelWidth = 28;
        settings.Add(_fields);
        _fields.Changed += _ => Changed();

        _resultsTab = new View { Title = "_Results", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        var byWhat = TuiKit.Button("Classes / files", () =>
        {
            _byFile = !_byFile;
            _shownKey = "";
            RefreshResults();
        }, 0, Pos.AnchorEnd(1));
        _resultsTab.Add(_results, byWhat);

        var earlier = new View { Title = "_Earlier", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _list.SetSource(_listRows);
        _list.Accepting += (_, e) =>
        {
            e.Handled = true;
            TuiKit.Guard(OpenSelected);
        };
        var buttons = new View { X = 0, Y = Pos.AnchorEnd(1), Width = Dim.Fill(), Height = 1 };
        var open = TuiKit.Button("Open", OpenSelected, 0, 0);
        var baseline = TuiKit.Button("Use as baseline", UseSelectedAsBaseline, Pos.Right(open) + 1, 0);
        var folder = TuiKit.Button("Folder", ChangeFolder, Pos.Right(baseline) + 1, 0);
        var refresh = TuiKit.Button("Refresh", () => TuiKit.GuardAsync(RefreshListAsync), Pos.Right(folder) + 1, 0);
        buttons.Add(open, baseline, folder, refresh);
        earlier.Add(_listFolder, _list, buttons);

        _outputTab = new View { Title = "_Output", Width = Dim.Fill(), Height = Dim.Fill(), CanFocus = true };
        _outputTab.Add(_output);

        _tabs.Add(settings, _resultsTab, earlier, _outputTab);
        _root.Add(_tabs);

        SuggestOut();
        BuildFields();
        Session.Changed += OnSessionChanged;
        Session.OutputLine += OnOutputLine;
        _output.Text = string.Join("\n", Session.Output);
        _lastState = Session.State;
        _wasActive = Session.IsActive;
        Refresh();
    }

    public View View => _root;

    public void Shown()
    {
        if (!_scanned)
        {
            _scanned = true;
            TuiKit.GuardAsync(async () => _models = await ModelLibrary.ScanAsync(AppSettings.Current));
        }
        TuiKit.GuardAsync(RefreshListAsync);
    }

    public void Focus() => _fields.FocusList();

    public void Hidden()
    {
    }

    public void Dispose()
    {
        Session.Changed -= OnSessionChanged;
        Session.OutputLine -= OnOutputLine;
    }

    // ── settings ────────────────────────────────────────────────────────────

    private static string Num(double v) => TrainingArguments.Number(v);

    private static int I(string text) => int.Parse(text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture);

    private static double D(string text) => double.Parse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture);

    private static bool Idle() => !Session.IsActive;

    private static string Name(string path) => Path.GetFileName(path.TrimEnd('/', '\\'));

    private void BuildFields()
    {
        var f = Form;
        var c = f.Classify;
        var servers = new[] { ("The rules file's own", "") }.Concat(ClassifierServers.Choices(c.Server).Select(s => (s.Label, s.Id))).ToArray();
        _classifyChoice = c.Server.Length == 0 ? ""
            : servers.Any(s => s.Item2 == c.Server) ? c.Server
            : ClassifyTrainingSettings.IsAddress(c.Server) ? ClassifierServers.UrlId
            : "";
        var targets = new[] { ("This computer", "") }
            .Concat(RemoteServers.All.Select(r => ($"{r.Label}  ·  {r.Settings.Url}", r.Settings.Id))).ToArray();
        if (!targets.Any(t => t.Item2 == f.Target))
        {
            f.Target = "";      // a server removed since
        }
        _fields.SetFields(new Field[]
        {
            new HeaderField("Model and weights"),
            new ChoiceField<string>("Run on", targets, () => f.Target, v =>
                {
                    f.Target = v;
                    SuggestOut();
                },
                "This computer, or a remote server (Connect to remote server adds one). On a server it validates a model of its store or one of its training runs: " +
                "the files are sent (a dataset is named, never sent), its log is followed here, and its report and rows are fetched into the folder.")
                { IsEnabled = Idle },
            new ActionField("Model", ChooseModel, "The model to validate. Validation reads it and changes nothing.",
                () => f.Container.Length == 0 ? "(choose)  ▸" : Name(f.Container) + "  ▸") { IsEnabled = Idle, IsVisible = () => f.IsLocal },
            new ActionField("Model in its store", () => TuiKit.GuardAsync(ChooseRemoteModelAsync),
                "container: a container of the server's model store. For a training run's weights, empty uses the run's own container.",
                () => (f.RemoteContainer.Length == 0 ? f.FromRun ? "(the run's own)" : "(choose)" : f.RemoteContainer) + "  ▸")
                { IsEnabled = Idle, IsVisible = () => !f.IsLocal },
            new ChoiceField<ValidationWeights>("Weights", new[]
                {
                    ("The model's own", ValidationWeights.Model),
                    ("A training run's latest checkpoint", ValidationWeights.RunLatest),
                    ("A training run's best held-out weights", ValidationWeights.RunBest),
                    ("A checkpoint of a training run", ValidationWeights.RunCheckpoint),
                },
                () => f.Weights, v => f.Weights = v,
                "--run: score a training run's weights in place of the model's own: its latest checkpoint, its best held-out weights (--best) or a named checkpoint (--checkpoint).")
                { IsEnabled = Idle },
            new ActionField("Training run", ChooseRun, "--run: a run from the Train page's runs folder. Choosing one chooses its model too.",
                () => f.RunDirectory.Length == 0 ? "(choose)  ▸" : Name(f.RunDirectory) + "  ▸") { IsEnabled = Idle, IsVisible = () => f.FromRun && f.IsLocal },
            new ActionField("Its training run", () => TuiKit.GuardAsync(ChooseRemoteRunAsync), "run: one of the server's training runs, whose weights are scored.",
                () => f.RemoteRun.Length == 0 ? "(choose)  ▸" : f.RemoteRun + "  ▸") { IsEnabled = Idle, IsVisible = () => f.FromRun && !f.IsLocal },
            new ActionField("Checkpoint", () => TuiKit.GuardAsync(ChooseCheckpointAsync), "--checkpoint: one of the run's saved checkpoints.",
                () => f.Checkpoint.Length == 0 ? "(choose)  ▸" : f.Checkpoint + "  ▸")
                { IsEnabled = Idle, IsVisible = () => f.Weights == ValidationWeights.RunCheckpoint },
            new PathField("Weight patch (optional)", directory: false, () => f.Patch, v => f.Patch = v,
                "--patch: a weight patch to start from, as train --patch does. Space clears it.") { MustExist = true, IsEnabled = Idle, IsVisible = () => f.IsLocal },

            new HeaderField("Text to validate"),
            new ActionField("Files", EditDataFiles,
                "--data: JSON lines, JSON and Parquet are read as training data is (only a completion is scored); CSV and TSV one row a line; anything else one row.",
                () => f.DataList.Count switch
                {
                    0 => "(choose)  ▸",
                    1 => Amql.Hf.Datasets.DataFiles.Display(f.DataList[0]) + "  ▸",
                    int n => $"{Amql.Hf.Datasets.DataFiles.Display(f.DataList[0])} and {n - 1} more  ▸",
                }) { IsEnabled = Idle },
            new TextValueField("Text field", () => f.TextField, v => f.TextField = v.Trim(), "--text-field: the column or field that holds the text.")
                { IsEnabled = Idle, Placeholder = "text" },
            new TextValueField("Class field", () => f.ClassField, v => f.ClassField = v.Trim(), "--class-field: the column or field that holds a row's class.")
                { IsEnabled = Idle, Placeholder = "class, then label" },
            new BoolField("End rows with EOS", () => f.Eos, v => f.Eos = v, "--eos: each row ends with the end-of-sequence token, as a run trained with it learns.")
                { IsEnabled = Idle },

            new HeaderField("Classes from a classifier (optional)"),
            new BoolField("Classify the rows first", () => c.Enabled, v => c.Enabled = v,
                "--classify: a classifier or decision model sorts the rows once, by a rules file, before they are scored. A row's class is the output the rules send it to.")
                { IsEnabled = Idle },
            new PathField("Rules file", directory: false, () => c.RulesFile, v => c.RulesFile = v, "--classify: the rules file (*.classify.json, made on the Classify page).")
                { MustExist = true, IsEnabled = Idle, IsVisible = () => c.Enabled },
            new ChoiceField<string>("Server", servers, () => _classifyChoice, v =>
                {
                    _classifyChoice = v;
                    c.Server = v == ClassifierServers.UrlId ? (ClassifyTrainingSettings.IsAddress(c.Server) ? c.Server : "") : v;
                },
                "--classify-server: the rules file's own, a server Studio knows (its key goes in an environment variable, never on the command line), or an address.")
                { IsEnabled = Idle, IsVisible = () => c.Enabled },
            new TextValueField("Server address", () => ClassifyTrainingSettings.IsAddress(c.Server) ? c.Server : "", v => c.Server = v.Trim(), "http://host:port of an AMQL server.")
            {
                IsEnabled = Idle, IsVisible = () => c.Enabled && _classifyChoice == ClassifierServers.UrlId, Placeholder = "http://host:port",
                Validate = v => v.Trim().Length == 0 || ClassifyTrainingSettings.IsAddress(v) ? null : "Write the address as http://host:port or https://host:port.",
            },
            new TextValueField("Model", () => c.Model, v => c.Model = v.Trim(), "--classify-model: the model on that server that classifies or decides.")
                { IsEnabled = Idle, IsVisible = () => c.Enabled, Placeholder = "the rules file's own" },
            new BoolField("Class by label", () => f.ClassByLabel, v => f.ClassByLabel = v,
                "--class-by label: the classifier's label is the class, not the output the rules send the row to.") { IsEnabled = Idle, IsVisible = () => c.Enabled },

            new HeaderField("Scoring"),
            new PathField("Baseline (optional)", directory: false, () => f.Baseline, v => f.Baseline = v,
                "--baseline: an earlier validation's report.json; each class's change is measured from it. Earlier ▸ Use as baseline fills it in. Space clears it.")
                { MustExist = true, IsEnabled = Idle, IsVisible = () => f.IsLocal },
            new ActionField("Baseline (optional)", () => TuiKit.GuardAsync(ChooseRemoteBaselineAsync),
                "baseline: an earlier validation on the same server, whose report each class's change is measured from.",
                () => (f.RemoteBaseline.Length == 0 ? "(none)" : f.RemoteBaseline) + "  ▸") { IsEnabled = Idle, IsVisible = () => !f.IsLocal },
            new TextValueField("Fail above (nats)", () => f.FailAbove is { } l ? Num(l) : "", v => f.FailAbove = v.Trim().Length == 0 ? null : D(v),
                "--fail-above: rows whose mean loss per token is above this are counted as failing.")
                { IsEnabled = Idle, Placeholder = "no limit", Validate = TextValueField.OptionalNumber },
            new TextValueField("Sequence length", () => f.SeqLen?.ToString(CultureInfo.InvariantCulture) ?? "", v => f.SeqLen = v.Trim().Length == 0 ? null : I(v),
                "--seq-len: a longer text is cut into windows of this many tokens.") { IsEnabled = Idle, Placeholder = "amql-cli's own", Validate = TextValueField.OptionalInt },
            new TextValueField("Batch", () => f.Batch?.ToString(CultureInfo.InvariantCulture) ?? "", v => f.Batch = v.Trim().Length == 0 ? null : I(v),
                "--batch: sequences scored at once.") { IsEnabled = Idle, Placeholder = "amql-cli's own", Validate = TextValueField.OptionalInt },
            new TextValueField("Rows at most", () => f.Limit?.ToString(CultureInfo.InvariantCulture) ?? "", v => f.Limit = v.Trim().Length == 0 ? null : I(v),
                "--limit: score only the first rows of the set.") { IsEnabled = Idle, Placeholder = "every row", Validate = TextValueField.OptionalInt },
            new ChoiceField<string>("Device", new[] { ("Automatic", "auto"), ("GPU (cuda)", "cuda"), ("CPU", "cpu") }, () => f.Device, v => f.Device = v, "--device")
                { IsEnabled = Idle },
            new TextValueField("GPU memory (GB)", () => f.GpuMemory is { } gb ? Num(gb) : "", v => f.GpuMemory = v.Trim().Length == 0 ? null : D(v),
                "--gpu-memory: the most GB the model may use on the GPU.") { IsEnabled = Idle, Placeholder = "amql-cli's own", Validate = TextValueField.OptionalNumber },
            new TextValueField("Extra arguments", () => f.ExtraArguments, v => f.ExtraArguments = v.Trim(), "Anything else amql-cli validate takes, as you would type it.")
                { IsEnabled = Idle },
            new TextValueField("Folder", () => f.OutDirectory, v =>
                {
                    Saved.AutoName = v.Trim().Length == 0;
                    f.OutDirectory = v.Trim();
                    SuggestOut();
                },
                "--out: the validation's folder (the frozen set, the log, report.json and rows.jsonl). Empty: a new one named after the model and the time.")
                { IsEnabled = Idle },
            new ActionField("Command line", () => TuiKit.ShowText("Command line", CommandLine(), wrap: true),
                "What Validate runs. Enter shows it whole, to read or copy.", () => TuiKit.Shorten(CommandLine(), 70)),
        });
    }

    private static string CommandLine()
    {
        var shown = Form.Clone();
        ValidationSession.ResolveClassifier(shown);
        if (shown.Container.Length == 0) shown.Container = "<model>";
        if (shown.DataList.Count == 0) shown.DataFiles = ["<files>"];
        return !shown.IsLocal && RemoteServers.Find(shown.Target) is { } server
            ? RemoteValidation.CommandLine(server.Label, shown)
            : ValidationArguments.CommandLine(ValidationArguments.Start(shown));
    }

    /// <summary>The model the folder is named after: the container here, or the store's container or run on a server.</summary>
    private static string ModelForName =>
        Form.IsLocal ? Form.Container : Form.RemoteContainer.Length > 0 ? Form.RemoteContainer : Form.FromRun ? Form.RemoteRun : "";

    private void Changed()
    {
        AppSettings.Current.Save();
        _fields.Refresh();
    }

    private static void SuggestOut()
    {
        if (Saved.AutoName || Form.OutDirectory.Trim().Length == 0)
        {
            Form.OutDirectory = ValidationFolders.Suggest(ValidationSession.Folder, ModelForName, DateTime.Now);
        }
    }

    // ── on a server ─────────────────────────────────────────────────────────

    private static RemoteServer? Server => Form.IsLocal ? null : RemoteServers.Find(Form.Target);

    private async Task ChooseRemoteModelAsync()
    {
        if (Server is not { } server)
        {
            return;
        }
        var store = await server.Client.GetStoreAsync();
        if (!store.Ok)
        {
            TuiKit.Info("Validate", $"{server.Label} did not list its model store: {store.Error}");
            return;
        }
        var names = new List<string> { "" }.Concat(store.Value!.Containers.Select(c => c.Name)).ToList();
        var items = names.Select(n => n.Length == 0 ? "(the run's own, for a training run's weights)" : n).ToList();
        if (TuiKit.Choose($"A model of {server.Label}'s store", items, Math.Max(0, names.IndexOf(Form.RemoteContainer))) is { } index)
        {
            Form.RemoteContainer = names[index];
            SuggestOut();
            Changed();
        }
    }

    private async Task ChooseRemoteRunAsync()
    {
        if (Server is not { } server)
        {
            return;
        }
        var training = await server.Client.GetTrainingAsync();
        if (!training.Ok)
        {
            TuiKit.Info("Validate", $"{server.Label} did not list its training runs: {training.Error}");
            return;
        }
        var runs = training.Value!.Runs.ToList();
        if (runs.Count == 0)
        {
            TuiKit.Info("Validate", $"{server.Label} has no training runs.");
            return;
        }
        var items = runs.Select(r => $"{r.Name}  ·  {r.State}" + (r.CheckpointStep is { } step ? $" · checkpoint at step {step:N0}" : " · no checkpoint")).ToList();
        if (TuiKit.Choose($"A training run on {server.Label}", items, Math.Max(0, runs.FindIndex(r => r.Name == Form.RemoteRun))) is { } index)
        {
            Form.RemoteRun = runs[index].Name;
            SuggestOut();
            Changed();
        }
    }

    private async Task ChooseRemoteBaselineAsync()
    {
        if (Server is not { } server)
        {
            return;
        }
        var list = await server.Client.GetValidationRunsAsync();
        if (!list.Ok)
        {
            TuiKit.Info("Validate", $"{server.Label} did not list its validations: {list.Error}");
            return;
        }
        var names = new List<string> { "" }.Concat(list.Value!.Select(v => v.Name)).ToList();
        var items = new List<string> { "(none)" }.Concat(list.Value!.Select(v => $"{v.Name}  ·  {v.State}")).ToList();
        if (TuiKit.Choose($"A validation on {server.Label} to measure from", items, Math.Max(0, names.IndexOf(Form.RemoteBaseline))) is { } index)
        {
            Form.RemoteBaseline = names[index];
            Changed();
        }
    }

    private void ChooseModel()
    {
        var names = _models.Select(m => $"{m.Name}  ({m.Summary})").Append("Another folder…").ToList();
        int selected = Math.Max(0, _models.FindIndex(m => ServerOptions.SamePath(m.Path, Form.Container)));
        if (TuiKit.Choose("Model to validate", names, selected, "The models AMQL Studio knows (the Server page sets where it looks).") is not { } index)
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
                TuiKit.Info("Validate", "That folder is not a container (it has no index.json).");
                return;
            }
            Form.Container = path;
        }
        SuggestOut();
    }

    private void ChooseRun()
    {
        var runs = TrainingRuns.List(TrainingTools.RunsFolder, _ => false).Where(r => r.Remote is null && r.CheckpointStep is not null).ToList();
        var items = runs.Select(r => $"{r.Name}  ·  {r.Summary}").Append("Another folder…").ToList();
        int selected = Math.Max(0, runs.FindIndex(r => ServerOptions.SamePath(r.Directory, Form.RunDirectory)));
        if (TuiKit.Choose("Training run", items, selected, $"Runs with a checkpoint in {TrainingTools.RunsFolder}.") is not { } index)
        {
            return;
        }
        string? dir = index < runs.Count ? runs[index].Directory : TuiKit.PickPath("A training run's folder", directory: true, TrainingTools.RunsFolder);
        if (dir is null)
        {
            return;
        }
        if (!TrainingRuns.IsRun(dir))
        {
            TuiKit.Info("Validate", "That folder is not a training run's (it has no run.json or train.log.jsonl).");
            return;
        }
        Form.RunDirectory = dir;
        if (TrainingRuns.Describe(dir, _ => false) is { Container: { Length: > 0 } container })
        {
            Form.Container = container;     // the run's own model is the one its weights belong to
        }
        var checkpoints = ValidationFolders.Checkpoints(dir);
        if (!checkpoints.Contains(Form.Checkpoint))
        {
            Form.Checkpoint = checkpoints.LastOrDefault() ?? "";
        }
        SuggestOut();
    }

    private async Task ChooseCheckpointAsync()
    {
        List<string> names;
        if (Server is { } server)
        {
            var files = Form.RemoteRun.Length == 0 ? null : await server.Client.GetTrainingFilesAsync(Form.RemoteRun);
            names = files is { Ok: true } ? RemoteValidation.Checkpoints(files.Value!) : [];
        }
        else
        {
            names = ValidationFolders.Checkpoints(Form.RunDirectory);
        }
        if (names.Count == 0)
        {
            TuiKit.Info("Validate", "The run has no checkpoint (choose the run first).");
            return;
        }
        if (TuiKit.Choose("Checkpoint", names, Math.Max(0, names.IndexOf(Form.Checkpoint))) is { } index)
        {
            Form.Checkpoint = names[index];
            Changed();
        }
    }

    private void EditDataFiles()
    {
        var f = Form;
        int selected = 0;
        while (true)
        {
            var files = f.DataList;
            var items = files.Select((d, i) => $"{i + 1}. {Amql.Hf.Datasets.DataFiles.Display(d)}").Append("Add a file…").Append("Add a Hugging Face dataset…").ToList();
            if (TuiKit.Choose("Files to validate", items, Math.Min(selected, items.Count - 1), "Choose a file to remove it.") is not { } index)
            {
                break;
            }
            if (index == files.Count + 1)
            {
                if (HfDatasetTui.Ask("to validate") is { } spec)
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
                        TuiKit.Info("Validate", $"The file does not exist: {path}");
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
            f.DataFiles = files;
        }
        Changed();
    }

    // ── validate and stop ───────────────────────────────────────────────────

    private void Start()
    {
        if (Saved.AutoName)
        {
            Form.OutDirectory = ValidationFolders.Suggest(ValidationSession.Folder, ModelForName, DateTime.Now);
        }
        ValidationSession.ResolveClassifier(Form);
        var problems = ValidationArguments.Problems(Form);
        if (problems.Count > 0)
        {
            TuiKit.Info("Validate", string.Join("\n", problems));
            return;
        }
        _output.Text = "";
        TuiKit.Guard(() => Session.Start(Form.Clone()));
        AppSettings.Current.Save();
    }

    // ── the validation on screen ────────────────────────────────────────────

    private void OnSessionChanged()
    {
        Refresh();
        bool active = Session.IsActive;
        if (_wasActive != active)
        {
            if (!active)
            {
                SuggestOut();
                TuiKit.GuardAsync(RefreshListAsync);
            }
            _fields.Refresh();
        }
        _wasActive = active;
        if (Session.State != _lastState)
        {
            var state = _lastState = Session.State;
            if (state == ValidationSessionState.Failed && Session.OwnsProcess)
            {
                _tabs.Value = _outputTab;
                TuiKit.ShowText("Validation failed", Session.Message ?? "amql-cli validate failed.", wrap: true);
            }
            else if (state == ValidationSessionState.Finished)
            {
                _tabs.Value = _resultsTab;
                TuiKit.Say("Validation finished: Results shows each class and file.");
            }
        }
    }

    private void OnOutputLine(string line)
    {
        _output.Text += (_output.Text.Length > 0 ? "\n" : "") + line;
        _output.MoveEnd();
    }

    private void Refresh()
    {
        var s = Session;
        var p = s.Progress;
        _status.Text = s.Describe();
        _dot.Color = s.State switch
        {
            ValidationSessionState.Running or ValidationSessionState.Finished => TuiKit.Good,
            ValidationSessionState.Starting or ValidationSessionState.Stopping or ValidationSessionState.Stopped => TuiKit.Warn,
            ValidationSessionState.Failed => TuiKit.Bad,
            _ => TuiKit.Idle,
        };
        _dot.SetNeedsDraw();
        _folder.Text = s.Directory ?? "Choose a model and the files under Settings, then Validate. Earlier validations are under Earlier.";
        _start.Enabled = !s.IsActive;
        _stop.Enabled = s.IsActive && s.State != ValidationSessionState.Stopping;
        _bar.Text = s.IsActive && p.RowsOf > 0 ? TuiKit.Bar(p.Fraction, 50) + $"  {p.RowsDone:N0} of {p.RowsOf:N0} rows" : "";
        if (s.Report is { } r)
        {
            var all = r.All;
            _numbers.Text = string.Join(" · ", new[]
            {
                $"loss {TrainingRuns.Loss(all.Loss)}" + (all.Change is { } change ? $" ({ValidationTableRow.Signed(change)})" : ""),
                all.BitsPerByte is { } b ? $"{b.ToString("0.000", CultureInfo.InvariantCulture)} bits/byte" : "",
                all.Perplexity is { } ppl ? $"perplexity {ppl.ToString("0.00", CultureInfo.InvariantCulture)}" : "",
                all.Failing is { } failing ? $"{failing:N0} failing" : "",
                $"{r.Rows:N0} rows",
            }.Where(x => x.Length > 0));
        }
        else
        {
            _numbers.Text = p.Started && p.Remaining is { } left ? $"about {TrainingRuns.Duration(left)} left" : "";
        }
        _message.Text = s.Message ?? "";
        RefreshResults();
    }

    private void RefreshResults()
    {
        var s = Session;
        string key = s.Report is { } r ? $"{s.Directory}|{_byFile}|{r.Rows}|{r.Seconds}" : "";
        if (key == _shownKey)
        {
            return;
        }
        _shownKey = key;
        if (s.Report is null || s.Directory is null)
        {
            _results.Text = "The report appears here when a validation finishes (or is opened from Earlier).";
            return;
        }
        _worst = WorstText(ValidationRowView.Worst(Path.Combine(s.Directory, ValidationFolders.RowsFile), 50));
        _results.Text = ReportText(s.Report, _byFile) + "\n\n" + _worst;
    }

    /// <summary>The report as a table: one row per class (or file) and All.</summary>
    internal static string ReportText(ValidationReportView report, bool files)
    {
        var groups = report.Groups(files).ToList();
        int name = Math.Clamp(groups.Max(g => g.Name.Length) + 2, 8, 32);
        bool baseline = groups.Any(g => g.Change is not null);
        var lines = new List<string>
        {
            $"{report.Rows:N0} rows scored" + (report.Unusable > 0 ? $", {report.Unusable:N0} unusable" : "") +
            (report.Unclassified > 0 ? $", {report.Unclassified:N0} unclassified" : "") +
            (report.FailAbove is { } limit ? $"; failing is above {TrainingArguments.Number(limit)} nats" : "") +
            (baseline && report.Baseline is { Length: > 0 } b ? $"; change from {b}" : "") + $"   (showing {(files ? "files" : "classes")})",
            "",
            (files ? "File" : "Class").PadRight(name) + "Rows".PadLeft(9) + "Loss".PadLeft(9) + (baseline ? "Change".PadLeft(9) : "") +
            "Bits/B".PadLeft(8) + "Median".PadLeft(8) + "P90".PadLeft(8) + "Failing".PadLeft(9),
        };
        foreach (var g in groups)
        {
            lines.Add(TuiKit.Shorten(g.Name, name - 1).PadRight(name) + g.Rows.ToString("N0").PadLeft(9) + ValidationTableRow.Loss3(g.Loss).PadLeft(9) +
                      (baseline ? ValidationTableRow.Signed(g.Change).PadLeft(9) : "") +
                      (g.BitsPerByte is { } bpb ? bpb.ToString("0.000", CultureInfo.InvariantCulture) : "–").PadLeft(8) +
                      ValidationTableRow.Loss3(g.RowLossMedian).PadLeft(8) + ValidationTableRow.Loss3(g.RowLossP90).PadLeft(8) +
                      (g.Failing is { } f ? f.ToString("N0") : "–").PadLeft(9));
        }
        return string.Join("\n", lines);
    }

    private static string WorstText(List<ValidationRowView> rows)
    {
        if (rows.Count == 0)
        {
            return "";
        }
        var lines = new List<string> { $"The worst {rows.Count} rows (highest mean loss)", "" };
        lines.AddRange(rows.Select(r =>
            $"{ValidationTableRow.Loss3(r.Loss),8}  {TuiKit.Shorten(Path.GetFileName(r.File), 24),-24} row {r.Ordinal,-7} {TuiKit.Shorten(r.Class ?? "", 16),-16} {TuiKit.Shorten((r.Preview ?? "").ReplaceLineEndings(" "), 60)}"));
        return string.Join("\n", lines);
    }

    // ── earlier validations ─────────────────────────────────────────────────

    private async Task RefreshListAsync()
    {
        string folder = ValidationSession.Folder;
        _validations = await Task.Run(() => ValidationFolders.List(folder));
        int? keep = _list.SelectedItem;
        _listRows.Clear();
        _listFolder.Text = _validations.Count == 0 ? $"None yet in {folder}" : $"{_validations.Count} in {folder} · Enter opens one";
        int nameWidth = Math.Clamp(_validations.Select(v => v.Name.Length).DefaultIfEmpty(10).Max() + 2, 12, 44);
        foreach (var v in _validations)
        {
            _listRows.Add("  " + TuiKit.Shorten(v.Name, nameWidth - 1).PadRight(nameWidth) + v.Summary);
        }
        if (_listRows.Count > 0)
        {
            _list.SelectedItem = Math.Clamp(keep ?? 0, 0, _listRows.Count - 1);
        }
    }

    private ValidationInfo? Selected => _list.SelectedItem is { } i && i >= 0 && i < _validations.Count ? _validations[i] : null;

    private void OpenSelected()
    {
        if (Selected is not { } v)
        {
            return;
        }
        _output.Text = "";
        Session.Show(v.Directory);
        _tabs.Value = _resultsTab;
    }

    private void UseSelectedAsBaseline()
    {
        if (Selected is not { } v)
        {
            return;
        }
        if (!Form.IsLocal)
        {
            if (v.Remote is not { } link || link.Server != Form.Target)
            {
                TuiKit.Info("Validate", "A baseline on a server is one of its own validations: choose one that ran there, or choose it under Settings.");
                return;
            }
            Form.RemoteBaseline = link.Run;
            Changed();
            TuiKit.Say($"The next validation measures its change from {link.Run} on the server.");
            return;
        }
        if (!v.HasReport)
        {
            TuiKit.Info("Validate", $"{v.Name} has no report.json (it did not finish).");
            return;
        }
        Form.Baseline = v.ReportPath;
        Changed();
        TuiKit.Say($"The next validation measures its change from {v.Name}.");
    }

    private void ChangeFolder()
    {
        if (TuiKit.PickPath("Where validations are kept", directory: true, ValidationSession.Folder, mustExist: false) is { Length: > 0 } path)
        {
            Saved.Folder = path;
            SuggestOut();
            Changed();
            TuiKit.GuardAsync(RefreshListAsync);
        }
    }
}
