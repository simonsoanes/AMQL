using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Data;
using System.Windows.Media;
using Amql.Classify;
using Amql.Gui.Classify;
using Amql.Gui.Services;
using Microsoft.Win32;
using Ellipse = System.Windows.Shapes.Ellipse;

namespace Amql.Gui.Pages;

/// <summary>
/// Bulk classification of plain data: data files (each detected and shown), the classifier's server and model, the
/// rules (a file, a working copy kept in the settings, and the <see cref="RulesEditor"/>), a preview of the first
/// rows, and a run of <c>amql-cli classify run</c> followed live, paused, resumed or stopped, with the earlier runs
/// below. A finished or paused run's training outputs go to the Train page with "Train on this". The run itself
/// comes from <see cref="ClassifySession"/>, which the text UI shares.
/// </summary>
public partial class ClassifyPage : UserControl
{
    private readonly MainWindow _window;
    private readonly RulesEditor _editor = new();
    private readonly Dictionary<string, (DetectedData? Data, string? Error)> _detected = new(StringComparer.OrdinalIgnoreCase);
    private IReadOnlyList<string> _columns = [];
    private string? _fileJson;
    private bool _loading = true;
    private bool _settingName;
    private bool _wasActive;
    private bool _lookedForLiveRun;
    private int _detecting, _listing;
    private string? _shownKey;

    private static ClassifySession Session => ClassifySession.Instance;
    private readonly Pipeline.StageBinding? _stage;

    /// <summary>The page's settings: a pipeline stage's when the page was opened for one, else the Classify page's own.</summary>
    private ClassifyPageSettings Saved => _stage?.Stage.Classify ?? AppSettings.Current.Classify;

    /// <summary>Where runs are listed from and new runs go: the stage's folder for a stage, else the chosen runs folder.</summary>
    private string RunsFolder => _stage?.RunsFolder ?? ClassifyTools.RunsFolderOf(Saved);

    /// <summary>The new run's folder, or empty when it has no name.</summary>
    private string RunDirectory => Saved.RunName.Trim().Length == 0 ? "" : Path.Combine(RunsFolder, Saved.RunName.Trim());

    /// <summary>Where the working copy of the rules is written for a run: the stage's own for a stage.</summary>
    private string StagingRules => _stage is null ? ClassifyTools.StagingRulesPath : Path.Combine(_stage.RunsFolder, "working" + ClassifyRules.Extension);

    /// <summary>Saves the settings where they belong: the pipeline for a stage, else settings.json.</summary>
    private void SaveSettings()
    {
        if (_stage is not null)
        {
            _stage.Save();
        }
        else
        {
            AppSettings.Current.Save();
        }
    }
    private static ClassifyHistory History => ClassifyHistory.Instance;

    public ClassifyPage(MainWindow window, Pipeline.StageBinding? stage = null)
    {
        _window = window;
        _stage = stage;
        if (stage is not null)
        {
            // The runs folder is the stage's, so a run started here is the stage's run.
            stage.Stage.Classify!.RunsFolder = stage.RunsFolder;
        }
        InitializeComponent();
        if (stage is not null)
        {
            ChangeRunsFolderButton.Visibility = Visibility.Collapsed;
        }
        WheelScrolling.Attach(PageScroll);
        EditorHost.Content = _editor;
        LoadForm();
        _loading = false;
        _editor.Changed += OnRulesChanged;

        Session.Changed += OnSessionChanged;
        Session.OutputLine += AppendOutput;
        RemoteServers.Changed += OnServersChanged;
        ServerController.Instance.PropertyChanged += OnLocalServerChanged;
        OutputBox.Text = string.Join(Environment.NewLine, Session.Output);
        RefreshRun();
        UpdateHistory();
        Loaded += async (_, _) =>
        {
            UpdateHistory();
            await RefreshRunsAsync();
        };
        // Leaving the page keeps the configuration in the history when it changed.
        Unloaded += (_, _) =>
        {
            if (History.RecordIfChanged(Saved))
            {
                UpdateHistory();
            }
            SaveSettings();
        };
        // And as the app closes with the page still open.
        if (System.Windows.Application.Current is { } app)
        {
            app.Exit += (_, _) => History.RecordIfChanged(Saved);
        }
    }

    // ── form ⇄ settings ─────────────────────────────────────────────────────

    private static string Num(double v) => v.ToString("0.############", CultureInfo.InvariantCulture);

    /// <summary>Fills every control from the settings (on opening the page, and when the history is stepped).</summary>
    private void LoadForm()
    {
        bool was = _loading;
        _loading = true;
        var rules = ClassifyTools.LoadWorking(Saved);
        _fileJson = ReadFileJson(Saved.RulesFile);
        _detected.Clear();
        _editor.Load(rules, _columns);
        FillDataList(Saved.DataList, 0);
        ShowInput(rules.Input);
        FillServers();
        UrlBox.Text = Saved.ServerUrl;
        ModelBox.Text = Saved.Model;
        if (Saved.AutoName && (Saved.DataList.Count > 0 || !string.IsNullOrWhiteSpace(rules.Name)))
        {
            Saved.RunName = ClassifyTools.SuggestName(Saved, rules, Saved.DataList.FirstOrDefault());
        }
        RunNameBox.Text = Saved.RunName;
        BatchBox.Text = Saved.Batch is { } b ? b.ToString(CultureInfo.InvariantCulture) : "";
        ConcurrencyBox.Text = Saved.Concurrency is { } c ? c.ToString(CultureInfo.InvariantCulture) : "";
        BlockRowsBox.Text = Saved.BlockRows is { } r ? r.ToString(CultureInfo.InvariantCulture) : "";
        BlockMbBox.Text = Saved.BlockMegabytes is { } mb ? Num(mb) : "";
        LimitBox.Text = Saved.Limit is { } l ? l.ToString(CultureInfo.InvariantCulture) : "";
        PreviewRowsBox.Text = Saved.PreviewRows.ToString(CultureInfo.InvariantCulture);
        PreviewGrid.Visibility = Visibility.Collapsed;
        PreviewText.Visibility = Visibility.Collapsed;
        _loading = was;
        ApplyServerToRules(save: false);
        UpdateRulesFileText();
        UpdateDerived();
        _ = DetectAllAsync();
        _ = RefreshModelsAsync();
    }

    private void ShowInput(InputSpec input)
    {
        Select(FormatBox, input.Format.ToLowerInvariant());
        DelimiterBox.Text = input.Delimiter ?? "";
        Select(HeaderBox, input.Header is { } h ? (h ? "true" : "false") : "");
        RecordPathBox.Text = input.RecordPath ?? "";
    }

    private static void Select(ComboBox box, string tag) =>
        box.SelectedItem = box.Items.OfType<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == tag) ?? (box.Items.Count > 0 ? box.Items[0] : null);

    private static string TagOf(ComboBox box, string fallback) => (box.SelectedItem as ComboBoxItem)?.Tag as string ?? fallback;

    private static string? ReadFileJson(string path)
    {
        try
        {
            return path.Length > 0 && File.Exists(path) ? ClassifyRules.Load(path).ToJsonText() : null;
        }
        catch (Exception e) when (e is ClassifyRulesException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Reads the run settings' boxes. A box that does not hold a number keeps the last good value and, when
    /// <paramref name="problems"/> is given, says so there.</summary>
    private void ReadForm(List<string>? problems = null)
    {
        if (_stage is { Retired: true })
        {
            return;     // let go by the Pipeline page: the stage's settings are no longer this page's to write
        }
        long? Whole(TextBox box, string label, long? current, long min)
        {
            string t = box.Text.Trim();
            if (t.Length == 0)
            {
                return null;
            }
            if (long.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out long v) && v >= min)
            {
                return v;
            }
            problems?.Add($"{label}: '{t}' is not a whole number, {min} or more.");
            return current;
        }
        double? Number(TextBox box, string label, double? current)
        {
            string t = box.Text.Trim();
            if (t.Length == 0)
            {
                return null;
            }
            if (double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v) && v > 0)
            {
                return v;
            }
            problems?.Add($"{label}: '{t}' is not a number more than 0.");
            return current;
        }
        Saved.Batch = (int?)Whole(BatchBox, "Rows a request", Saved.Batch, 1);
        Saved.Concurrency = (int?)Whole(ConcurrencyBox, "Requests at once", Saved.Concurrency, 1);
        Saved.BlockRows = Whole(BlockRowsBox, "Block rows", Saved.BlockRows, 1);
        Saved.BlockMegabytes = Number(BlockMbBox, "Block megabytes", Saved.BlockMegabytes);
        Saved.Limit = Whole(LimitBox, "Pause after (rows)", Saved.Limit, 1);
        Saved.PreviewRows = (int)(Whole(PreviewRowsBox, "Rows to try", Saved.PreviewRows, 1) ?? ClassifyArguments.DefaultPreviewRows);
        Saved.RunName = RunNameBox.Text.Trim();
        Saved.DataFiles = DataFiles();
        Saved.ServerUrl = UrlBox.Text.Trim();
        Saved.Model = ModelBox.Text.Trim();
    }

    private void OnSettingChanged(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        UpdateDerived();
        SaveSettings();
    }

    /// <summary>The rules changed in the editor: the working copy is kept, and what follows from them is shown again.</summary>
    private void OnRulesChanged()
    {
        if (_loading)
        {
            return;
        }
        bool decisions = _editor.Rules.Classifier.IsDecisions;
        SaveWorking();
        if (decisions != _listedForDecisions && !_editor.Rules.Classifier.IsNone)
        {
            _ = RefreshModelsAsync();
        }
    }

    /// <summary>Rules that ask no classifier need no server and no model: the card says so in their place.</summary>
    private void ShowClassifierKind()
    {
        bool none = _editor.Rules.Classifier.IsNone;
        ServerModelPanel.Visibility = none ? Visibility.Collapsed : Visibility.Visible;
        NoClassifierText.Visibility = none ? Visibility.Visible : Visibility.Collapsed;
    }

    private void SaveWorking()
    {
        Saved.RulesJson = _editor.Rules.ToJsonText();
        SaveSettings();
        UpdateRulesFileText();
        UpdateDerived();
    }

    /// <summary>The rules file's name, and a mark when the working copy is not what the file holds.</summary>
    private void UpdateRulesFileText()
    {
        string file = Saved.RulesFile;
        bool changed = file.Length == 0 || _fileJson is null || _fileJson != _editor.Rules.ToJsonText();
        RulesFileText.Text = file.Length == 0 ? "Not saved in a file yet"
            : Path.GetFileName(file) + (changed ? "  ·  changed, not saved" : "");
        RulesFileText.ToolTip = file.Length == 0 ? null : file;
        if (changed && file.Length > 0)
        {
            RulesFileText.Foreground = (Brush)FindResource("WarnBrush");
        }
        else
        {
            RulesFileText.ClearValue(TextBlock.ForegroundProperty);
        }
    }

    /// <summary>What follows from the settings: the run's folder, the command line, what stops a run.</summary>
    private void UpdateDerived()
    {
        ShowClassifierKind();
        string dir = RunDirectory;
        RunPathText.Text = dir.Length == 0
            ? $"The run's folder (in {RunsFolder}) holds a folder of blocks for each output, failed/ for rows that could not be decided, the log and the rules it ran with."
            : ClassifyRuns.IsRun(dir)
                ? $"{dir} already holds a run. Resume it from the list of runs, or give this one another name."
                : $"Each output's blocks, failed/, the log and the rules go in {dir}";
        var request = Request("<rules file>");
        CommandLineText.Text = ClassifyArguments.CommandLine(ClassifyArguments.Run(request with
        {
            Data = request.Data.Count == 0 ? new[] { "<data file>" } : request.Data,
            Out = request.Out.Length == 0 ? "<run folder>" : request.Out,
        }));
        var problems = Problems(forPreview: false);
        bool active = Session.IsActive;
        ProblemsText.Text = problems.Count == 0 ? "" : "To fix before a run can start:" + Environment.NewLine + string.Join(Environment.NewLine, problems.Select(p => "• " + p));
        ProblemsText.Visibility = problems.Count == 0 ? Visibility.Collapsed : Visibility.Visible;
        StartButton.IsEnabled = !active && problems.Count == 0;
        StartButton.ToolTip = problems.Count == 0 ? "Classify every row of the data files with the rules below" : problems[0];
        var previewProblems = Problems(forPreview: true);
        PreviewButton.IsEnabled = previewProblems.Count == 0;
        PreviewButton.ToolTip = previewProblems.Count == 0
            ? "Runs 'amql-cli classify preview': classifies the first rows of the selected data file and shows what the rules make of them. Nothing is written."
            : previewProblems[0];
    }

    /// <summary>The run the form describes, with <paramref name="rules"/> as its rules file.</summary>
    private ClassifyRunRequest Request(string rules) => new()
    {
        Rules = rules,
        Data = Saved.DataList,
        Out = RunDirectory,
        Limit = Saved.Limit,
        Batch = Saved.Batch,
        Concurrency = Saved.Concurrency,
        BlockRows = Saved.BlockRows,
        BlockMegabytes = Saved.BlockMegabytes,
    };

    /// <summary>What stops a run (or, with <paramref name="forPreview"/>, a preview) from starting, in words.</summary>
    private List<string> Problems(bool forPreview)
    {
        var problems = new List<string>();
        var data = Saved.DataList;
        if (data.Count == 0)
        {
            problems.Add("Add a data file.");
        }
        foreach (var file in data)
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
        bool none = _editor.Rules.Classifier.IsNone;
        if (!none && Resolved() is null)
        {
            problems.Add(Saved.Server == ClassifierServers.UrlId ? "Give the classifier's server address (http://… or https://…)." : "Choose the classifier's server.");
        }
        if (!none && Saved.Model.Trim().Length == 0)
        {
            problems.Add("Choose the model that classifies.");
        }
        problems.AddRange(_editor.Problems);
        if (!forPreview)
        {
            var problemsList = new List<string>();
            ReadFormChecked(problemsList);
            problems.AddRange(problemsList);
            string name = Saved.RunName.Trim();
            if (name.Length == 0)
            {
                problems.Add("Give the run a name: its folder in the runs folder.");
            }
            else if (name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            {
                problems.Add("The run name is a folder name: it cannot hold \\ / : * ? \" < > |.");
            }
            else if (ClassifyRuns.IsRun(RunDirectory))
            {
                problems.Add($"{RunDirectory} already holds a run: resume it from the list of runs, or give this run another name.");
            }
        }
        return problems.Distinct().ToList();
    }

    private void ReadFormChecked(List<string> problems)
    {
        bool was = _loading;
        _loading = true;
        ReadForm(problems);
        _loading = was;
    }

    // ── history ─────────────────────────────────────────────────────────────

    private void UpdateHistory()
    {
        HistoryText.Text = History.Describe();
        EarlierButton.IsEnabled = History.CanEarlier;
        LaterButton.IsEnabled = History.CanLater;
    }

    private void OnHistoryEarlier(object sender, RoutedEventArgs e) => StepHistory(later: false);

    private void OnHistoryLater(object sender, RoutedEventArgs e) => StepHistory(later: true);

    /// <summary>Loads the configuration before or after the one shown. A configuration changed since it was shown is kept
    /// first, as the newest entry, so stepping away from it loses nothing.</summary>
    private void StepHistory(bool later)
    {
        if (Session.IsActive)
        {
            return;
        }
        ReadForm();
        History.RecordIfChanged(Saved);
        if (later ? History.Later(Saved) : History.Earlier(Saved))
        {
            SaveSettings();
            LoadForm();
        }
        UpdateHistory();
    }

    // ── data ────────────────────────────────────────────────────────────────

    private const string DataFilter = "Plain data (*.csv;*.tsv;*.jsonl;*.json;*.parquet;*.gz;*.txt)|*.csv;*.tsv;*.jsonl;*.json;*.parquet;*.gz;*.txt|All files (*.*)|*.*";

    private void FillDataList(IReadOnlyList<string> files, int select)
    {
        DataList.Items.Clear();
        foreach (var file in files)
        {
            DataList.Items.Add(new ListBoxItem { Content = Amql.Hf.Datasets.DataFiles.Display(file), Tag = file, ToolTip = file });
        }
        if (DataList.Items.Count > 0)
        {
            DataList.SelectedIndex = Math.Clamp(select, 0, DataList.Items.Count - 1);
        }
    }

    private List<string> DataFiles() => DataList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();

    private void SetData(List<string> files, int select)
    {
        FillDataList(files, select);
        Saved.DataFiles = files;
        SuggestRunName();
        UpdateDerived();
        SaveSettings();
        _ = DetectAllAsync();
    }

    private void OnAddData(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Title = "Data to classify", Filter = DataFilter, Multiselect = true };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            var files = DataFiles();
            files.AddRange(dlg.FileNames);
            SetData(files, files.Count - 1);
        }
    }

    /// <summary>"Dataset…": a Hugging Face dataset at the end of the list, streamed from the Hub as it is read.</summary>
    private void OnAddDataset(object sender, RoutedEventArgs e)
    {
        var dlg = new Dialogs.HfDatasetDialog("to classify") { Owner = Window.GetWindow(this) };
        if (dlg.ShowDialog() == true && dlg.Spec is { } spec)
        {
            var files = DataFiles();
            files.Add(spec);
            SetData(files, files.Count - 1);
        }
    }

    private void OnRemoveData(object sender, RoutedEventArgs e)
    {
        int i = DataList.SelectedIndex;
        if (i >= 0)
        {
            var files = DataFiles();
            files.RemoveAt(i);
            SetData(files, i);
        }
    }

    private void OnDataUp(object sender, RoutedEventArgs e) => MoveData(-1);

    private void OnDataDown(object sender, RoutedEventArgs e) => MoveData(+1);

    private void MoveData(int by)
    {
        int i = DataList.SelectedIndex, j = i + by;
        var files = DataFiles();
        if (i < 0 || j < 0 || j >= files.Count)
        {
            return;
        }
        (files[i], files[j]) = (files[j], files[i]);
        SetData(files, j);
    }

    private void OnDataSelected(object sender, SelectionChangedEventArgs e) => ShowSelectedDetection();

    /// <summary>The input overrides changed: they go into the rules, and every file is detected again with them.</summary>
    private void OnInputChanged(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        var input = _editor.Rules.Input;
        input.Format = TagOf(FormatBox, "auto");
        input.Delimiter = DelimiterBox.Text.Length == 0 ? null : DelimiterBox.Text;
        string header = TagOf(HeaderBox, "");
        input.Header = header.Length == 0 ? null : header == "true";
        input.RecordPath = RecordPathBox.Text.Trim().Length == 0 ? null : RecordPathBox.Text.Trim();
        _editor.Recheck();
        _detected.Clear();
        SaveWorking();
        _ = DetectAllAsync();
    }

    /// <summary>
    /// Detects every data file not detected yet (off the UI thread, with the rules' overrides). The columns the files
    /// share, in the first file's order, are the editor's columns and the rules' <c>input.columns</c>.
    /// </summary>
    private async Task DetectAllAsync()
    {
        int ticket = ++_detecting;
        var files = Saved.DataList;
        var overrides = ClassifyTools.Overrides(_editor.Rules);
        foreach (var file in files.Where(f => !_detected.ContainsKey(f)).ToList())
        {
            var result = Amql.Hf.Datasets.DataFiles.Exists(file) ? await ClassifyTools.DetectAsync(file, overrides) : (null, "the file does not exist");
            if (ticket != _detecting)
            {
                return;
            }
            _detected[file] = result;
        }
        IReadOnlyList<string> columns = [];
        var found = files.Select(f => _detected.TryGetValue(f, out var d) ? d.Data : null).Where(d => d is not null).ToList();
        if (found.Count > 0)
        {
            columns = found[0]!.Columns.Select(c => c.Name)
                .Where(name => found.All(d => d!.Columns.Any(c => c.Name == name))).ToList();
        }
        if (!columns.SequenceEqual(_columns))
        {
            _columns = columns;
            if (columns.Count > 0)
            {
                _editor.Rules.Input.Columns = columns.ToList();
            }
            _editor.Columns = columns;
            if (!_loading)
            {
                SaveWorking();
            }
        }
        ShowSelectedDetection();
        UpdateDerived();
    }

    /// <summary>The selected file's detection: its layout, columns and first rows.</summary>
    private void ShowSelectedDetection()
    {
        string path = (DataList.SelectedItem as ListBoxItem)?.Tag as string ?? "";
        if (path.Length == 0 || !_detected.TryGetValue(path, out var d))
        {
            DetectText.Visibility = Visibility.Collapsed;
            SampleTitle.Visibility = SampleGrid.Visibility = Visibility.Collapsed;
            return;
        }
        DetectText.Visibility = Visibility.Visible;
        if (d.Data is not { } data)
        {
            DetectText.Text = $"{Amql.Hf.Datasets.DataFiles.Display(path)} cannot be read: {d.Error}";
            DetectText.Foreground = (Brush)FindResource("WarnBrush");
            SampleTitle.Visibility = SampleGrid.Visibility = Visibility.Collapsed;
            return;
        }
        DetectText.ClearValue(TextBlock.ForegroundProperty);
        DetectText.Text = (DataList.Items.Count > 1 ? Amql.Hf.Datasets.DataFiles.Display(path) + ": " : "") + ClassifyText.Detection(data);
        SampleGrid.Columns.Clear();
        var names = data.Columns.Select(c => c.Name).ToList();
        for (int i = 0; i < names.Count; i++)
        {
            SampleGrid.Columns.Add(new DataGridTextColumn
            {
                Header = new TextBlock { Text = names[i] },
                Binding = new Binding($"[{i}]"),
                MaxWidth = 320,
            });
        }
        SampleGrid.ItemsSource = data.Sample.Take(20).Select(row => names.Select(n => Shorten(row[n])).ToArray()).ToList();
        SampleTitle.Text = $"The first rows ({Math.Min(20, data.Sample.Count)} of the {data.Sample.Count} read to detect it)";
        SampleTitle.Visibility = SampleGrid.Visibility = names.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private static string? Shorten(string? text) =>
        text is null ? null : text.Length > 200 ? text[..199].Replace('\n', ' ') + "…" : text.Replace('\n', ' ');

    // ── server and model ────────────────────────────────────────────────────

    private (string Url, string? ApiKey)? Resolved() => ClassifierServers.Resolve(Saved.Server, Saved.ServerUrl);

    private void FillServers()
    {
        bool was = _loading;
        _loading = true;
        ServerBox.Items.Clear();
        foreach (var (id, label) in ClassifierServers.Choices(Saved.Server))
        {
            ServerBox.Items.Add(new ComboBoxItem { Content = label, Tag = id });
        }
        if (Saved.Server.Length == 0 && ServerBox.Items.Count > 0)
        {
            Saved.Server = (string)((ComboBoxItem)ServerBox.Items[0]).Tag;
        }
        Select(ServerBox, Saved.Server);
        Saved.Server = TagOf(ServerBox, ClassifierServers.UrlId);
        _loading = was;
        ShowServer();
    }

    private void ShowServer()
    {
        bool url = Saved.Server == ClassifierServers.UrlId;
        UrlPanel.Visibility = url ? Visibility.Visible : Visibility.Collapsed;
        ServerInfo.Text = Saved.Server switch
        {
            ClassifierServers.LocalId when !ServerController.Instance.IsRunning =>
                "This computer's server is not running: start it on the Server page with the classifier model ticked, or choose another server.",
            ClassifierServers.LocalId => $"This computer's server, at {ServerController.Instance.BaseUrl}. Its API key, if it has one, is given to amql-cli in the environment.",
            ClassifierServers.UrlId => "Any server, by its address, without an API key. A server that needs a key: add it with Connect to remote server (Home page), so its key is kept safely, and choose it here.",
            _ => RemoteServers.Find(Saved.Server) is { } r
                ? $"{r.Label}, at {r.Settings.Url}. Its API key, if it has one, is given to amql-cli in the environment, never on the command line."
                : "Choose the server.",
        };
    }

    private void OnServersChanged()
    {
        FillServers();
        ApplyServerToRules(save: true);
        _ = RefreshModelsAsync();
    }

    private bool _localRunning = ServerController.Instance.IsRunning;

    private void OnLocalServerChanged(object? sender, PropertyChangedEventArgs e)
    {
        bool running = ServerController.Instance.IsRunning;
        if (running == _localRunning)
        {
            return;
        }
        _localRunning = running;
        Dispatcher.Invoke(() =>
        {
            FillServers();
            if (Saved.Server == ClassifierServers.LocalId)
            {
                _ = RefreshModelsAsync();
            }
        });
    }

    private void OnServerChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        Saved.Server = TagOf(ServerBox, ClassifierServers.UrlId);
        ShowServer();
        ApplyServerToRules(save: true);
        _ = RefreshModelsAsync();
    }

    private void OnUrlChanged(object sender, RoutedEventArgs e)
    {
        if (_loading || Saved.ServerUrl == UrlBox.Text.Trim())
        {
            return;
        }
        Saved.ServerUrl = UrlBox.Text.Trim();
        ApplyServerToRules(save: true);
        _ = RefreshModelsAsync();
    }

    private void OnModelChanged(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        // A model chosen from the list shows as its id once the selection lands.
        string model = e is SelectionChangedEventArgs && ModelBox.SelectedItem is string id ? id : ModelBox.Text.Trim();
        if (model == Saved.Model)
        {
            return;
        }
        Saved.Model = model;
        ApplyServerToRules(save: true);
    }

    /// <summary>The chosen server's address and the model go into the rules (where they are run, kept with them; the key never is).</summary>
    private void ApplyServerToRules(bool save)
    {
        var c = _editor.Rules.Classifier;
        if (Resolved() is { } server)
        {
            c.Server = server.Url;
        }
        if (Saved.Model.Trim().Length > 0)
        {
            c.Model = Saved.Model.Trim();
        }
        _editor.Recheck();
        if (save && !_loading)
        {
            SaveWorking();
        }
        else
        {
            UpdateDerived();
        }
    }

    private bool _listedForDecisions;

    private async void OnRefreshModels(object sender, RoutedEventArgs e) => await RefreshModelsAsync();

    /// <summary>Lists the server's models that can classify (or decide), in-process from /v1/models.</summary>
    private async Task RefreshModelsAsync()
    {
        int ticket = ++_listing;
        bool decisions = _listedForDecisions = _editor.Rules.Classifier.IsDecisions;
        if (Resolved() is not { } server)
        {
            ModelInfo.Text = "Choose the server first; its models are listed here.";
            return;
        }
        ModelInfo.Text = $"Asking {server.Url} for its models…";
        var (models, problem) = await ClassifyTools.ModelsAsync(server.Url, server.ApiKey, decisions);
        if (ticket != _listing)
        {
            return;
        }
        bool was = _loading;
        _loading = true;
        string keep = Saved.Model;
        ModelBox.Items.Clear();
        foreach (var m in models)
        {
            ModelBox.Items.Add(m.Id);
        }
        ModelBox.SelectedItem = ModelBox.Items.OfType<string>().FirstOrDefault(i => i == keep);
        ModelBox.Text = keep;
        _loading = was;
        ModelInfo.Text = problem ?? $"{models.Count} model{(models.Count == 1 ? "" : "s")} on {server.Url} can {(decisions ? "answer decisions" : "classify")}. " +
                         "A model the server has not loaded is loaded by the first request.";
        if (keep.Length == 0 && models.Count == 1)
        {
            Saved.Model = models[0].Id;
            ModelBox.Text = Saved.Model;
            ApplyServerToRules(save: true);
        }
    }

    // ── rules file ──────────────────────────────────────────────────────────

    private const string RulesFilter = "Classification rules (*.classify.json)|*.classify.json|JSON (*.json)|*.json|All files (*.*)|*.*";

    private void Tell(string message, MessageBoxImage image = MessageBoxImage.Information) =>
        MessageBox.Show(Window.GetWindow(this), message, "Classify", MessageBoxButton.OK, image);

    private bool ConfirmDiscard()
    {
        var rules = _editor.Rules;
        if ((Saved.RulesFile.Length > 0 && _fileJson == rules.ToJsonText()) ||
            (rules.Before.Count == 0 && rules.Rules.Count == 0 && rules.Outputs.Count == 0))
        {
            return true;
        }
        return MessageBox.Show(Window.GetWindow(this),
            "The rules shown are not saved in a file. Replace them anyway?" + Environment.NewLine + Environment.NewLine +
            "They stay in the history (Earlier) either way.", "Classify", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) == MessageBoxResult.Yes;
    }

    private void OnNewRules(object sender, RoutedEventArgs e)
    {
        if (!ConfirmDiscard())
        {
            return;
        }
        string server = Resolved()?.Url ?? "";
        var rules = RulesEditorDialog.ChooseStart(Window.GetWindow(this), _columns, server, Saved.Model);
        if (rules is null)
        {
            return;
        }
        History.RecordIfChanged(Saved);
        if (_columns.Count > 0)
        {
            rules.Input.Columns = _columns.ToList();
        }
        Saved.RulesFile = "";
        _fileJson = null;
        _editor.Load(rules, _columns);
        ShowInput(rules.Input);
        SaveWorking();
        SuggestRunName();
        UpdateHistory();
    }

    private void OnOpenRules(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Title = "Classification rules", Filter = RulesFilter };
        if (Saved.RulesFile.Length > 0 && Path.GetDirectoryName(Saved.RulesFile) is { Length: > 0 } dir && Directory.Exists(dir))
        {
            dlg.InitialDirectory = dir;
        }
        if (ConfirmDiscard() && dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            OpenRules(dlg.FileName);
        }
    }

    private void OpenRules(string path)
    {
        ClassifyRules rules;
        try
        {
            rules = ClassifyRules.Load(path);
        }
        catch (Exception ex) when (ex is ClassifyRulesException or IOException or UnauthorizedAccessException)
        {
            Tell($"{path} cannot be read as classification rules: {ex.Message}", MessageBoxImage.Warning);
            return;
        }
        History.RecordIfChanged(Saved);
        Saved.RulesFile = Path.GetFullPath(path);
        Saved.AddRecent(path);
        _fileJson = rules.ToJsonText();
        // The file's server and model become the page's choice.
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
                UrlBox.Text = url;
            }
        }
        if (rules.Classifier.Model is { Length: > 0 } model)
        {
            Saved.Model = model;
            ModelBox.Text = model;
        }
        _loading = true;
        _editor.Load(rules, _columns);
        ShowInput(rules.Input);
        FillServers();
        _loading = false;
        _detected.Clear();
        SaveWorking();
        SuggestRunName();
        _ = DetectAllAsync();
        _ = RefreshModelsAsync();
        UpdateHistory();
    }

    private void OnRecentRules(object sender, RoutedEventArgs e)
    {
        var menu = new ContextMenu { PlacementTarget = RecentButton, Placement = PlacementMode.Bottom };
        if (Saved.RecentRules.Count == 0)
        {
            menu.Items.Add(new MenuItem { Header = "No rules files opened yet", IsEnabled = false });
        }
        foreach (var path in Saved.RecentRules)
        {
            var item = new MenuItem { Header = Path.GetFileName(path) + "  —  " + Path.GetDirectoryName(path), IsEnabled = File.Exists(path), ToolTip = path };
            string file = path;
            item.Click += (_, _) =>
            {
                if (ConfirmDiscard())
                {
                    OpenRules(file);
                }
            };
            menu.Items.Add(item);
        }
        menu.IsOpen = true;
    }

    private void OnSaveRules(object sender, RoutedEventArgs e)
    {
        if (Saved.RulesFile.Length == 0)
        {
            OnSaveRulesAs(sender, e);
            return;
        }
        SaveRulesTo(Saved.RulesFile);
    }

    private void OnSaveRulesAs(object sender, RoutedEventArgs e)
    {
        var dlg = new SaveFileDialog
        {
            Title = "Save the classification rules",
            Filter = RulesFilter,
            FileName = (string.IsNullOrWhiteSpace(_editor.Rules.Name) ? "rules" : _editor.Rules.Name) + ClassifyRules.Extension,
        };
        if (Saved.RulesFile.Length > 0 && Path.GetDirectoryName(Saved.RulesFile) is { Length: > 0 } dir && Directory.Exists(dir))
        {
            dlg.InitialDirectory = dir;
            dlg.FileName = Path.GetFileName(Saved.RulesFile);
        }
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        string path = dlg.FileName;
        if (!path.EndsWith(ClassifyRules.Extension, StringComparison.OrdinalIgnoreCase) && path.EndsWith(".json", StringComparison.OrdinalIgnoreCase) is false)
        {
            path += ClassifyRules.Extension;
        }
        SaveRulesTo(path);
    }

    private void SaveRulesTo(string path)
    {
        try
        {
            var rules = _editor.Rules;
            if (string.IsNullOrWhiteSpace(rules.Name))
            {
                string name = Path.GetFileName(path);
                rules.Name = name.EndsWith(ClassifyRules.Extension, StringComparison.OrdinalIgnoreCase) ? name[..^ClassifyRules.Extension.Length] : Path.GetFileNameWithoutExtension(name);
            }
            rules.Save(path);
            Saved.RulesFile = Path.GetFullPath(path);
            Saved.AddRecent(path);
            _fileJson = rules.ToJsonText();
            SaveWorking();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Tell($"The rules could not be saved to {path}: {ex.Message}", MessageBoxImage.Warning);
        }
    }

    // ── preview ─────────────────────────────────────────────────────────────

    private async void OnPreview(object sender, RoutedEventArgs e)
    {
        ReadForm();
        var problems = Problems(forPreview: true);
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems));
            return;
        }
        string data = (DataList.SelectedItem as ListBoxItem)?.Tag as string ?? Saved.DataList[0];
        var server = Resolved()!.Value;
        string rules;
        try
        {
            rules = ClassifyTools.RulesFileFor(Saved, _editor.Rules, StagingRules);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Tell($"The rules could not be written for the preview: {ex.Message}", MessageBoxImage.Warning);
            return;
        }
        int rows = Saved.PreviewRows;
        PreviewButton.IsEnabled = false;
        PreviewText.Visibility = Visibility.Visible;
        PreviewText.Text = $"Classifying the first {rows} rows of {Amql.Hf.Datasets.DataFiles.Display(data)} with {Saved.Model} on {server.Url}…";
        PreviewText.ClearValue(TextBlock.ForegroundProperty);
        try
        {
            var (list, result) = await Session.PreviewAsync(rules, data, rows, server.ApiKey);
            if (list is null)
            {
                PreviewGrid.Visibility = Visibility.Collapsed;
                PreviewText.Foreground = (Brush)FindResource("WarnBrush");
                PreviewText.Text = (result.Ok
                    ? "amql-cli classify preview finished, but what it printed is not a list of rows:"
                    : $"amql-cli classify preview ended with exit code {result.ExitCode?.ToString(CultureInfo.InvariantCulture) ?? "?"}:") +
                    Environment.NewLine + (result.Text.Length > 0 ? result.Text : "(it printed nothing)");
                return;
            }
            PreviewGrid.ItemsSource = list;
            PreviewGrid.Visibility = list.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
            int failed = list.Count(r => r.Failed);
            var outputs = list.Where(r => !r.Failed).GroupBy(r => r.Output ?? "dropped").Select(g => $"{g.Key} {g.Count()}");
            PreviewText.Text = list.Count == 0
                ? "The file has no rows to preview."
                : $"{list.Count} row{(list.Count == 1 ? "" : "s")}: {string.Join(", ", outputs)}" + (failed > 0 ? $", {failed} failed (the reason is in Goes to)" : "") + ". Nothing was written.";
        }
        finally
        {
            UpdateDerived();
        }
    }

    // ── start, pause, resume, stop ──────────────────────────────────────────

    /// <summary>Runs a session action, showing what stops it instead of failing.</summary>
    private void Do(Action action)
    {
        try
        {
            action();
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or UnauthorizedAccessException)
        {
            Tell(ex.Message, MessageBoxImage.Warning);
        }
    }

    private void OnStart(object sender, RoutedEventArgs e)
    {
        var problems = new List<string>();
        ReadForm(problems);
        problems.AddRange(Problems(forPreview: false));
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems.Distinct()));
            return;
        }
        var server = Resolved()!.Value;
        Do(() =>
        {
            string rules = ClassifyTools.RulesFileFor(Saved, _editor.Rules, StagingRules);
            var request = Request(rules);
            History.Record(Saved, $"started run {Saved.RunName}");
            UpdateHistory();
            OutputBox.Clear();
            Session.Start(request, server.ApiKey);
            PageScroll.ScrollToTop();
        });
    }

    private void OnPause(object sender, RoutedEventArgs e) => Do(Session.Pause);

    private void OnResume(object sender, RoutedEventArgs e)
    {
        if (Session.RunDirectory is { } dir)
        {
            ResumeRun(dir);
        }
    }

    private void ResumeRun(string directory)
    {
        var (_, key) = ClassifyTools.ServerOfRun(directory);
        OutputBox.Clear();
        Do(() => Session.Resume(directory, key));
        PageScroll.ScrollToTop();
    }

    private void OnStop(object sender, RoutedEventArgs e)
    {
        if (!Session.CanStop)
        {
            return;
        }
        if (MessageBox.Show(Window.GetWindow(this), Session.StopQuestion(), "Stop the run", MessageBoxButton.YesNo,
                MessageBoxImage.Warning, MessageBoxResult.No) == MessageBoxResult.Yes)
        {
            Session.Stop();
        }
    }

    private void OnCopyCommandLine(object sender, RoutedEventArgs e) => Clipboard.SetText(CommandLineText.Text);

    private void OnCopyRunCommandLine(object sender, RoutedEventArgs e) => Clipboard.SetText(RunCommandLine.Text);

    // ── the run on screen ───────────────────────────────────────────────────

    private void OnSessionChanged()
    {
        RefreshRun();
        bool active = Session.IsActive;
        if (_wasActive != active)
        {
            if (!active)
            {
                SuggestRunName();      // the run's folder is taken now
            }
            UpdateDerived();
            _ = RefreshRunsAsync();
        }
        _wasActive = active;
    }

    private void AppendOutput(string line)
    {
        OutputBox.AppendText(line + Environment.NewLine);
        OutputBox.ScrollToEnd();
        OutputExpander.Visibility = Visibility.Visible;
    }

    private void RefreshRun()
    {
        var s = Session;
        var p = s.Progress;
        bool active = s.IsActive;
        bool shown = s.RunDirectory is not null;

        StatusText.Text = s.Describe();
        StatusDot.Fill = (Brush)FindResource(s.State switch
        {
            ClassifyState.Running or ClassifyState.Finished => "GoodBrush",
            ClassifyState.Starting or ClassifyState.Pausing or ClassifyState.Paused or ClassifyState.Stopped => "WarnBrush",
            ClassifyState.Failed => "BadBrush",
            _ => "IdleBrush",
        });
        RunFolderText.Text = s.RunDirectory ?? "";
        RunFolderText.ToolTip = s.RunDirectory;
        IdleHint.Visibility = shown ? Visibility.Collapsed : Visibility.Visible;
        RunPanel.Visibility = shown && (p.Started || active) ? Visibility.Visible : Visibility.Collapsed;
        RunProgress.Visibility = shown && (p.Started || active) ? Visibility.Visible : Visibility.Collapsed;
        RunProgress.IsIndeterminate = s.State == ClassifyState.Starting;
        RunProgress.Value = p.Fraction;

        StartButton.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        PauseButton.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        PauseButton.IsEnabled = s.CanPause;
        PauseText.Text = s.State == ClassifyState.Pausing ? "Pausing…" : "Pause";
        StopButton.Visibility = s.CanStop ? Visibility.Visible : Visibility.Collapsed;
        ResumeButton.Visibility = s.CanResume ? Visibility.Visible : Visibility.Collapsed;
        SettingsPanel.IsEnabled = !active;
        HistoryPanel.IsEnabled = !active;

        ReadValue.Text = p.Started ? p.Read.ToString("N0") : "–";
        ReadSub.Text = p.BytesTotal > 0 ? $"{p.Fraction * 100:0.#}% of {ClassifyText.Bytes(p.BytesTotal)}" : "";
        DecidedValue.Text = p.Started ? p.Decided.ToString("N0") : "–";
        DecidedSub.Text = p.Started ? $"{p.Skipped:N0} by before-rules · {p.Dropped:N0} dropped" + ClassifyText.Duplicates(p) : "";
        FailedValue.Text = p.Started ? p.Failed.ToString("N0") : "–";
        FailedSub.Text = p.Failed > 0 ? "in failed/, with the reason" : "";
        SpeedValue.Text = p.RowsPerSecond is { } speed ? $"{speed:N0} rows/s" : "–";
        SpeedSub.Text = active && p.InFlight > 0 ? $"{p.InFlight:N0} rows in flight" : "";
        EtaValue.Text = active && p.Remaining is { } left ? ClassifyText.Duration(left) : s.State == ClassifyState.Finished ? "Done" : "–";
        EtaSub.Text = active && p.Remaining is { } remaining ? $"done about {DateTime.Now + remaining:HH:mm}" : "";
        OutputsText.Text = p.Outputs.Count == 0 ? "" : "Outputs: " + string.Join("  ·  ", p.Outputs.Select(o => $"{o.Key} {o.Value:N0}"));
        LabelsText.Text = p.Labels.Count == 0 ? "" : "Labels: " + string.Join("  ·  ", p.Labels.OrderByDescending(l => l.Value).Select(l => $"{l.Key} {l.Value:N0}"));
        BlocksText.Text = p.Blocks.Count == 0 ? "" : $"{p.Blocks.Count:N0} block{(p.Blocks.Count == 1 ? "" : "s")} written, the latest {p.Blocks[^1].File} ({p.Blocks[^1].Rows:N0} rows)";
        ErrorsText.Text = p.Errors.Count == 0 ? "" : "Latest errors:" + Environment.NewLine + string.Join(Environment.NewLine, p.Errors.TakeLast(3));
        ErrorsText.Visibility = p.Errors.Count == 0 ? Visibility.Collapsed : Visibility.Visible;

        MessageText.Text = s.Message ?? "";
        MessageText.Visibility = s.Message is { Length: > 0 } ? Visibility.Visible : Visibility.Collapsed;
        RunCommandLine.Text = s.CommandLine ?? "";
        if (s.Output.Count > 0)
        {
            OutputExpander.Visibility = Visibility.Visible;
        }
        if (s.State == ClassifyState.Failed)
        {
            OutputExpander.IsExpanded = true;
        }

        // What can be done with a run that is not going is read from its folder, once per change of state.
        string key = $"{s.RunDirectory}|{s.State}";
        if (key != _shownKey)
        {
            _shownKey = key;
            TrainOnButtons.Children.Clear();
            bool done = !active && s.RunDirectory is not null && s.State is ClassifyState.Finished or ClassifyState.Paused;
            if (done)
            {
                var info = ClassifyRuns.Describe(s.RunDirectory!, _ => false);
                foreach (var button in TrainOnButtonsFor(info))
                {
                    TrainOnButtons.Children.Add(button);
                }
            }
            TrainOnPanel.Visibility = TrainOnButtons.Children.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
            // The report of a run that is not going: what each output holds, the labels, what was dropped, the lengths.
            var report = done ? ClassifyReport.Of(s.RunDirectory!) : null;
            ReportText.Text = report is null ? "" : string.Join(Environment.NewLine, report.Describe());
            ReportExpander.Visibility = report is null ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    /// <summary>A "Train on" button for each output a run's rules mark for training.</summary>
    private List<Button> TrainOnButtonsFor(ClassifyRunInfo run)
    {
        var buttons = new List<Button>();
        foreach (var output in ClassifyTrainOn.TrainOutputs(run.Directory))
        {
            var files = ClassifyTrainOn.Files(run, output);
            long rows = run.Blocks.Where(b => b.Output == output).Sum(b => b.Rows);
            var button = new Button
            {
                Content = $"Train on {output} ({files.Count:N0} block{(files.Count == 1 ? "" : "s")}, {rows:N0} rows)",
                Margin = new Thickness(0, 0, 8, 6), Padding = new Thickness(14, 5, 14, 5), IsEnabled = files.Count > 0,
                ToolTip = files.Count > 0 ? $"Make these {files.Count} files the Train page's training data and open it" : "No block of this output is closed yet",
            };
            button.SetResourceReference(StyleProperty, "AccentButtonStyle");
            button.Click += (_, _) => TrainOn(output, files, run);
            buttons.Add(button);
        }
        return buttons;
    }

    private void TrainOn(string output, List<string> files, ClassifyRunInfo run)
    {
        var current = AppSettings.Current.Training.Form.DataList;
        var (heldOut, note) = ClassifyTrainOn.HeldOut(run, output);
        if ((current.Count > 0 && !current.SequenceEqual(files, StringComparer.OrdinalIgnoreCase)) || note is not null)
        {
            string message = (current.Count > 0
                ? $"The Train page's training data ({current.Count} file{(current.Count == 1 ? "" : "s")}) will be replaced by the {files.Count} block{(files.Count == 1 ? "" : "s")} of {output}."
                : $"The Train page's training data will be the {files.Count} block{(files.Count == 1 ? "" : "s")} of {output}.") +
                (note is null ? "" : "\n\n" + note) + "\n\nGo on?";
            if (MessageBox.Show(Window.GetWindow(this), message, "Train on this", MessageBoxButton.OKCancel, MessageBoxImage.Question,
                    MessageBoxResult.OK) != MessageBoxResult.OK)
            {
                return;
            }
        }
        ClassifyTools.TrainOn(files, heldOut);
        _window.OpenFresh("train");
    }

    // ── run name ────────────────────────────────────────────────────────────

    private void SuggestRunName()
    {
        if (!Saved.AutoName || (Saved.DataList.Count == 0 && string.IsNullOrWhiteSpace(_editor.Rules.Name)))
        {
            return;
        }
        _settingName = true;
        Saved.RunName = ClassifyTools.SuggestName(Saved, _editor.Rules, Saved.DataList.FirstOrDefault());
        RunNameBox.Text = Saved.RunName;
        _settingName = false;
        UpdateDerived();
    }

    private void OnRunNameChanged(object sender, TextChangedEventArgs e)
    {
        if (_loading || _settingName)
        {
            return;
        }
        Saved.AutoName = RunNameBox.Text.Trim().Length == 0;
        OnSettingChanged(sender, e);
    }

    // ── runs on disk ────────────────────────────────────────────────────────

    private async void OnRefreshRuns(object sender, RoutedEventArgs e) => await RefreshRunsAsync();

    private void OnOpenRunsFolder(object sender, RoutedEventArgs e)
    {
        Do(() => Directory.CreateDirectory(RunsFolder));
        OpenInShell(RunsFolder);
    }

    private async void OnChangeRunsFolder(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "The folder classification runs are kept in" };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        Saved.RunsFolder = dlg.FolderName;
        SuggestRunName();
        UpdateDerived();
        SaveSettings();
        await RefreshRunsAsync();
    }

    private async Task RefreshRunsAsync()
    {
        string folder = RunsFolder;
        var runs = await Task.Run(() => ClassifyRuns.List(folder));
        if (!_lookedForLiveRun)
        {
            // A run left going when the app last closed (or started in a terminal) is followed again.
            _lookedForLiveRun = true;
            if (Session.RunDirectory is null && runs.FirstOrDefault(r => r.State == ClassifyRunState.Running) is { } live)
            {
                Do(() => Session.Attach(live.Directory));
            }
        }
        RunsFolderText.Text = runs.Count == 0
            ? $"No runs yet in {folder}. A run you start appears here, and can be resumed after a pause, a stop or a restart of the computer."
            : $"{runs.Count} run{(runs.Count == 1 ? "" : "s")} in {folder}";
        RunRows.Children.Clear();
        foreach (var run in runs)
        {
            RunRows.Children.Add(RunRow(run));
        }
    }

    private static bool SamePath(string a, string b) =>
        string.Equals(Path.GetFullPath(a).TrimEnd('/', '\\'), Path.GetFullPath(b).TrimEnd('/', '\\'), StringComparison.OrdinalIgnoreCase);

    private FrameworkElement RunRow(ClassifyRunInfo run)
    {
        bool onScreen = Session.RunDirectory is { } current && SamePath(current, run.Directory);
        var row = new DockPanel { Margin = new Thickness(0, 5, 0, 5) };
        void Add(string text, string tip, Action click, bool accent = false)
        {
            var button = new Button { Content = text, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center };
            if (accent)
            {
                button.SetResourceReference(StyleProperty, "AccentButtonStyle");
            }
            button.Click += (_, _) => click();
            DockPanel.SetDock(button, Dock.Right);
            row.Children.Add(button);
        }
        Add("Open folder", run.Directory, () => OpenInShell(run.Directory));
        if (!(onScreen && Session.IsActive))
        {
            if (run.State == ClassifyRunState.Running)
            {
                Add("Follow", "Another process is classifying this run: show its progress above", () => ShowRun(() => Session.Attach(run.Directory)));
            }
            else
            {
                if (run.State is ClassifyRunState.Finished or ClassifyRunState.Paused)
                {
                    var outputs = ClassifyTrainOn.TrainOutputs(run.Directory);
                    if (outputs.Count > 0)
                    {
                        Add("Train on this", "Put the blocks of an output marked to train on into the Train page's data files", () =>
                        {
                            if (outputs.Count == 1)
                            {
                                TrainOn(outputs[0], ClassifyTrainOn.Files(run, outputs[0]), run);
                                return;
                            }
                            var menu = new ContextMenu();
                            foreach (var b in TrainOnButtonsFor(run))
                            {
                                var item = new MenuItem { Header = b.Content, IsEnabled = b.IsEnabled };
                                var target = b;
                                item.Click += (_, _) => target.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
                                menu.Items.Add(item);
                            }
                            menu.IsOpen = true;
                        });
                    }
                }
                if (run.State != ClassifyRunState.NotStarted && !onScreen)
                {
                    Add("Show", "Show this run's numbers above", () => ShowRun(() => Session.Show(run.Directory)));
                }
                if (run.State is ClassifyRunState.Paused or ClassifyRunState.Stopped or ClassifyRunState.Interrupted)
                {
                    Add("Resume", "Continue from the run's last commit, with the rules and data it was started with", () => ResumeRun(run.Directory), accent: true);
                }
            }
        }

        var text = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        var title = new StackPanel { Orientation = Orientation.Horizontal };
        title.Children.Add(new Ellipse
        {
            Width = 9, Height = 9, Margin = new Thickness(0, 0, 8, 0), VerticalAlignment = VerticalAlignment.Center,
            Fill = (Brush)FindResource(run.State switch
            {
                ClassifyRunState.Running or ClassifyRunState.Finished => "GoodBrush",
                ClassifyRunState.Paused or ClassifyRunState.Interrupted or ClassifyRunState.Stopped => "WarnBrush",
                _ => "IdleBrush",
            }),
        });
        title.Children.Add(new TextBlock { Text = run.Name, FontWeight = FontWeights.SemiBold });
        title.Children.Add(new TextBlock
        {
            Text = "  " + ClassifyText.Run(run) + (onScreen ? " · shown above" : ""),
            Style = (Style)FindResource("Caption"), TextWrapping = TextWrapping.NoWrap, TextTrimming = TextTrimming.CharacterEllipsis,
            VerticalAlignment = VerticalAlignment.Center,
        });
        text.Children.Add(title);
        var facts = new List<string>();
        if (run.RulesName is { Length: > 0 } rules) facts.Add("rules " + rules);
        if (run.Inputs.Count > 0) facts.Add(Amql.Hf.Datasets.DataFiles.Display(run.Inputs[0].Path) + (run.Inputs.Count > 1 ? $" and {run.Inputs.Count - 1} more" : ""));
        if (run.Blocks.Count > 0) facts.Add($"{run.Blocks.Count:N0} blocks");
        if (run.Started is { } started) facts.Add("started " + started.ToLocalTime().ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture));
        text.Children.Add(new TextBlock
        {
            Text = string.Join(" · ", facts), Style = (Style)FindResource("Caption"), Margin = new Thickness(17, 1, 0, 0),
            TextWrapping = TextWrapping.NoWrap, TextTrimming = TextTrimming.CharacterEllipsis, ToolTip = run.Directory,
        });
        row.Children.Add(text);
        return row;
    }

    private void ShowRun(Action show)
    {
        OutputBox.Clear();
        OutputExpander.Visibility = Visibility.Collapsed;
        Do(show);
        PageScroll.ScrollToTop();
        _ = RefreshRunsAsync();
    }

    private static void OpenInShell(string path)
    {
        try
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo { FileName = path, UseShellExecute = true });
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException or FileNotFoundException)
        {
        }
    }
}
