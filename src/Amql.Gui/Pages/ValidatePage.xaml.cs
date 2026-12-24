using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Classify;
using Amql.Gui.Services;
using Amql.Gui.Training;
using Microsoft.Win32;
using Ellipse = System.Windows.Shapes.Ellipse;

namespace Amql.Gui.Pages;

/// <summary>A group of a report as the Validate page's table shows it.</summary>
public sealed record ValidateGroupRow(string Name, long Rows, long Tokens, string Loss, string Baseline, string Change, string BitsPerByte,
    string Median, string P90, string Failing)
{
    private static string L(double? v) => ValidationTableRow.Loss3(v);

    public static ValidateGroupRow From(ValidationGroupView g) => new(
        g.Name, g.Rows, g.Tokens, L(g.Loss), L(g.Change is { } c ? g.Loss - c : null), ValidationTableRow.Signed(g.Change),
        g.BitsPerByte is { } b ? b.ToString("0.000", CultureInfo.InvariantCulture) : "–", L(g.RowLossMedian), L(g.RowLossP90),
        g.Failing is { } f ? f.ToString("N0", CultureInfo.CurrentCulture) : "–");
}

/// <summary>A row of the worst-rows table.</summary>
public sealed record ValidateWorstRow(string File, long Ordinal, string Class, long Tokens, string Loss, string Preview)
{
    public static ValidateWorstRow From(ValidationRowView r) => new(
        Path.GetFileName(r.File), r.Ordinal, r.Class ?? "", r.Tokens, ValidationTableRow.Loss3(r.Loss), (r.Preview ?? "").ReplaceLineEndings(" "));
}

/// <summary>
/// Corpus validation on its own (<c>amql-cli validate</c>, docs/corpus-validation.md): a model, or a training run's
/// weights, scored on files of text row by row, with the report by class and by file, the worst rows, and earlier
/// validations to open or measure the change from. The run and its reading are <see cref="ValidationSession"/>'s, which
/// the text UI shares.
/// </summary>
public partial class ValidatePage : UserControl
{
    private readonly MainWindow _window;
    private bool _loading = true;
    private bool _settingOut;
    private string _shownReport = "";
    private List<TrainingRunInfo> _runs = new();
    private int _listingModels;

    private static ValidationSession Session => ValidationSession.Instance;
    private readonly Pipeline.StageBinding? _stage;

    /// <summary>The page's settings: a pipeline stage's when the page was opened for one, else the Validate page's own.</summary>
    private ValidatePageSettings Saved => _stage?.Stage.Validate ?? AppSettings.Current.Validate;
    private ValidateSettings Form => Saved.Form;

    /// <summary>Where validations are listed from and new ones go: the stage's folder for a stage, else the chosen folder.</summary>
    private string ValidationsFolder => _stage?.RunsFolder ?? ValidationSession.Folder;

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

    public ValidatePage(MainWindow window, Pipeline.StageBinding? stage = null)
    {
        _window = window;
        _stage = stage;
        InitializeComponent();
        if (stage is not null)
        {
            ChangeFolderButton.Visibility = Visibility.Collapsed;      // a stage's validations live in the pipeline's folder
        }
        WheelScrolling.Attach(PageScroll);
        FillRunOn();
        LoadForm();
        _loading = false;
        SuggestOut();
        ReadForm();
        UpdateDerived();
        Session.Changed += OnSessionChanged;
        Session.OutputLine += AppendOutput;
        RemoteServers.Changed += OnServersChanged;
        OutputBox.Text = string.Join(Environment.NewLine, Session.Output);
        Refresh();
        Loaded += async (_, _) =>
        {
            await RescanModelsAsync();
            await RefreshRunsAsync();
            RefreshList();
            if (!Form.IsLocal)
            {
                await RefreshRemoteAsync();
            }
            if (Form.Classify.Enabled)
            {
                _ = RefreshClassifyModelsAsync();
            }
        };
    }

    // ── form ⇄ settings ─────────────────────────────────────────────────────

    private static string Num(double v) => TrainingArguments.Number(v);

    private static void Select(ComboBox box, string tag) =>
        box.SelectedItem = box.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == tag) ?? (box.Items.Count > 0 ? box.Items[0] : null);

    private static string TagOf(ComboBox box, string fallback) => (box.SelectedItem as ComboBoxItem)?.Tag as string ?? fallback;

    private void LoadForm()
    {
        var f = Form;
        SelectModel(f.Container);
        Select(WeightsBox, f.Weights.ToString());
        SelectRun(f.RunDirectory);
        FillCheckpoints();
        PatchBox.Text = f.Patch;
        FillDataList(f.DataList);
        TextFieldBox.Text = f.TextField;
        ClassFieldBox.Text = f.ClassField;
        EosCheck.IsChecked = f.Eos;
        ClassifyCheck.IsChecked = f.Classify.Enabled;
        RulesBox.Text = f.Classify.RulesFile;
        FillClassifyServers();
        ClassifyModelBox.Text = f.Classify.Model;
        ClassByLabelCheck.IsChecked = f.ClassByLabel;
        BaselineBox.Text = f.Baseline;
        FailBox.Text = f.FailAbove is { } fail ? Num(fail) : "";
        SeqLenBox.Text = f.SeqLen?.ToString(CultureInfo.InvariantCulture) ?? "";
        BatchBox.Text = f.Batch?.ToString(CultureInfo.InvariantCulture) ?? "";
        LimitBox.Text = f.Limit?.ToString(CultureInfo.InvariantCulture) ?? "";
        Select(DeviceBox, f.Device);
        GpuMemoryBox.Text = f.GpuMemory is { } gb ? Num(gb) : "";
        ExtraArgsBox.Text = f.ExtraArguments;
        OutBox.Text = f.OutDirectory;
    }

    /// <summary>Reads the controls into the settings; a box that holds no number says so in <paramref name="problems"/>.</summary>
    private void ReadForm(List<string>? problems = null)
    {
        if (_stage is { Retired: true })
        {
            return;     // let go by the Pipeline page: the stage's settings are no longer this page's to write
        }
        var f = Form;
        int? Whole(TextBox box, string label, int? current)
        {
            string t = box.Text.Trim();
            if (t.Length == 0) return null;
            if (int.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n)) return n;
            problems?.Add($"{label}: '{t}' is not a whole number.");
            return current;
        }
        double? Number(TextBox box, string label, double? current)
        {
            string t = box.Text.Trim();
            if (t.Length == 0) return null;
            if (double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && double.IsFinite(d)) return d;
            problems?.Add($"{label}: '{t}' is not a number (write it like 3 or 2.5).");
            return current;
        }
        f.Target = TagOf(RunOnBox, "");
        if (!f.IsLocal)
        {
            f.RemoteContainer = TagOf(RemoteModelBox, f.RemoteContainer);
            f.RemoteRun = TagOf(RemoteRunBox, f.RemoteRun);
            f.RemoteBaseline = TagOf(RemoteBaselineBox, f.RemoteBaseline);
        }
        f.Container = TagOf(ModelBox, "");
        f.Weights = Enum.TryParse<ValidationWeights>(TagOf(WeightsBox, "Model"), out var w) ? w : ValidationWeights.Model;
        f.RunDirectory = TagOf(RunBox, f.RunDirectory);
        f.Checkpoint = CheckpointBox.SelectedItem as string ?? "";
        f.Patch = PatchBox.Text.Trim();
        f.DataFiles = DataList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
        f.TextField = TextFieldBox.Text.Trim();
        f.ClassField = ClassFieldBox.Text.Trim();
        f.Eos = EosCheck.IsChecked == true;
        var c = f.Classify;
        c.Enabled = ClassifyCheck.IsChecked == true;
        c.RulesFile = RulesBox.Text.Trim();
        string server = TagOf(ClassifyServerBox, "");
        c.Server = server == ClassifierServers.UrlId ? ClassifyUrlBox.Text.Trim() : server;
        c.Model = ClassifyModelBox.Text.Trim();
        f.ClassByLabel = ClassByLabelCheck.IsChecked == true;
        f.Baseline = BaselineBox.Text.Trim();
        f.FailAbove = Number(FailBox, "Fail above", f.FailAbove);
        f.SeqLen = Whole(SeqLenBox, "Sequence length", f.SeqLen);
        f.Batch = Whole(BatchBox, "Batch", f.Batch);
        f.Limit = Whole(LimitBox, "Rows at most", f.Limit);
        f.Device = TagOf(DeviceBox, "auto");
        f.GpuMemory = Number(GpuMemoryBox, "GPU memory", f.GpuMemory);
        f.ExtraArguments = ExtraArgsBox.Text.Trim();
        f.OutDirectory = OutBox.Text.Trim();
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

    private void UpdateDerived()
    {
        var f = Form;
        bool remote = !f.IsLocal;
        Visibility Shown(bool on) => on ? Visibility.Visible : Visibility.Collapsed;
        LocalModelPanel.Visibility = Shown(!remote);
        RemoteModelPanel.Visibility = Shown(remote);
        LocalRunPanel.Visibility = Shown(!remote);
        RemoteRunPanel.Visibility = Shown(remote);
        PatchPanel.Visibility = Shown(!remote);
        LocalBaselinePanel.Visibility = Shown(!remote);
        RemoteBaselinePanel.Visibility = Shown(remote);
        RunPanel.Visibility = f.FromRun ? Visibility.Visible : Visibility.Collapsed;
        CheckpointPanel.Visibility = f.Weights == ValidationWeights.RunCheckpoint ? Visibility.Visible : Visibility.Collapsed;
        ClassifyPanel.Visibility = f.Classify.Enabled ? Visibility.Visible : Visibility.Collapsed;
        ClassifyUrlPanel.Visibility = TagOf(ClassifyServerBox, "") == ClassifierServers.UrlId ? Visibility.Visible : Visibility.Collapsed;
        var shown = f.Clone();
        if (shown.Container.Length == 0) shown.Container = "<model>";
        if (shown.DataList.Count == 0) shown.DataFiles = ["<files>"];
        if (shown.OutDirectory.Length == 0) shown.OutDirectory = "<folder>";
        if (shown.FromRun && shown.RunDirectory.Length == 0) shown.RunDirectory = "<run>";
        if (shown.Classify.Enabled)
        {
            ValidationSession.ResolveClassifier(shown);     // the address only; the key never reaches the command line
            if (shown.Classify.RulesFile.Length == 0) shown.Classify.RulesFile = "<rules file>";
        }
        CommandLineText.Text = remote && RemoteServers.Find(f.Target) is { } server
            ? RemoteValidation.CommandLine(server.Label, shown)
            : ValidationArguments.CommandLine(ValidationArguments.Start(shown));
    }

    // ── run on ──────────────────────────────────────────────────────────────

    private const string LocalInfo = "amql-cli validate runs here, on this computer's GPU or CPU.";

    /// <summary>The Run on list: this computer first, then each remote server.</summary>
    private void FillRunOn()
    {
        bool was = _loading;
        _loading = true;
        RunOnBox.Items.Clear();
        RunOnBox.Items.Add(new ComboBoxItem { Content = "This computer", Tag = "" });
        foreach (var server in RemoteServers.All)
        {
            RunOnBox.Items.Add(new ComboBoxItem { Content = $"{server.Label}  ·  {server.Settings.Url}", Tag = server.Settings.Id });
        }
        Select(RunOnBox, Form.Target);      // a server removed since leaves the choice on this computer
        _loading = was;
    }

    private void OnServersChanged()
    {
        FillRunOn();
        ReadForm();
        UpdateDerived();
        _ = RefreshRemoteAsync();
    }

    private void OnRunOnChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
        SuggestOut();
        _ = RefreshRemoteAsync();
    }

    private async void OnRefreshRemote(object sender, RoutedEventArgs e) => await RefreshRemoteAsync();

    private int _describing;

    /// <summary>The server's runs and the files of each (for their checkpoints), by run name.</summary>
    private readonly Dictionary<string, List<string>> _remoteCheckpoints = new(StringComparer.Ordinal);

    /// <summary>Asks the chosen server for its store, its training runs and its validations, and fills the lists.</summary>
    private async Task RefreshRemoteAsync()
    {
        int ticket = ++_describing;
        if (Form.IsLocal || RemoteServers.Find(Form.Target) is not { } server)
        {
            RunOnInfo.Text = LocalInfo;
            return;
        }
        RunOnInfo.Text = $"Asking {server.Label} what it has…";
        var client = server.Client;
        var store = await client.GetStoreAsync();
        var training = await client.GetTrainingAsync();
        var validations = await client.GetValidationRunsAsync();
        if (ticket != _describing)
        {
            return;
        }
        bool was = _loading;
        _loading = true;
        RemoteModelBox.Items.Clear();
        RemoteModelBox.Items.Add(new ComboBoxItem { Content = "(the run's own)", Tag = "" });
        foreach (var c in store.Ok ? store.Value!.Containers : [])
        {
            RemoteModelBox.Items.Add(new ComboBoxItem
            {
                Content = c.Name + (c.Models.Count > 0 ? $"  ·  served as {string.Join(", ", c.Models)}" : ""), Tag = c.Name,
            });
        }
        KeepItem(RemoteModelBox, Form.RemoteContainer);
        RemoteRunBox.Items.Clear();
        foreach (var r in training.Ok ? training.Value!.Runs : [])
        {
            RemoteRunBox.Items.Add(new ComboBoxItem
            {
                Content = $"{r.Name}  ·  {r.State}" + (r.CheckpointStep is { } step ? $" · checkpoint at step {step:N0}" : " · no checkpoint") +
                          (r.Container is { Length: > 0 } c ? $" · {RemoteTraining.ContainerName(c)}" : ""),
                Tag = r.Name,
            });
        }
        KeepItem(RemoteRunBox, Form.RemoteRun);
        RemoteBaselineBox.Items.Clear();
        RemoteBaselineBox.Items.Add(new ComboBoxItem { Content = "(none)", Tag = "" });
        foreach (var v in validations.Ok ? validations.Value! : [])
        {
            RemoteBaselineBox.Items.Add(new ComboBoxItem { Content = $"{v.Name}  ·  {v.State}" + (v.Container is { Length: > 0 } c ? $" · {RemoteTraining.ContainerName(c)}" : ""), Tag = v.Name });
        }
        KeepItem(RemoteBaselineBox, Form.RemoteBaseline);
        _loading = was;
        var lines = new List<string>();
        if (!validations.Ok)
        {
            lines.Add(validations.Code == "no_training" ? $"{server.Label} does not run validations: it was started with --no-train."
                : validations.RouteMissing ? $"{server.Label}'s version cannot run validations: update it."
                : $"{server.Label}: {validations.Error}");
        }
        else
        {
            lines.Add($"{server.Label} validates (amql-cli validate there): the files are sent (a dataset is named, never sent), its log is followed here, " +
                      "and its report and rows are fetched into the folder below.");
        }
        if (!store.Ok)
        {
            lines.Add($"Its model store did not answer: {store.Error}");
        }
        RunOnInfo.Text = string.Join(" ", lines);
        await RefreshRemoteCheckpointsAsync();
        ReadForm();
        UpdateDerived();
    }

    /// <summary>Selects the item tagged <paramref name="tag"/>, adding it when the server did not list it (it may be gone).</summary>
    private static void KeepItem(ComboBox box, string tag)
    {
        var item = box.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == tag);
        if (item is null && tag.Length > 0)
        {
            item = new ComboBoxItem { Content = tag + "  ·  (not listed by the server)", Tag = tag };
            box.Items.Add(item);
        }
        box.SelectedItem = item ?? (box.Items.Count > 0 ? box.Items[0] : null);
    }

    private void OnRemoteModelChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        SuggestOut();
        OnSettingChanged(sender, e);
    }

    private async void OnRemoteRunChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        SuggestOut();
        OnSettingChanged(sender, e);
        await RefreshRemoteCheckpointsAsync();
    }

    /// <summary>The checkpoints of the chosen remote run, from its files on the server.</summary>
    private async Task RefreshRemoteCheckpointsAsync()
    {
        string run = Form.RemoteRun.Trim();
        if (Form.IsLocal || run.Length == 0 || RemoteServers.Find(Form.Target) is not { } server)
        {
            return;
        }
        if (!_remoteCheckpoints.ContainsKey(run))
        {
            var files = await server.Client.GetTrainingFilesAsync(run);
            _remoteCheckpoints[run] = files.Ok ? RemoteValidation.Checkpoints(files.Value!) : [];
        }
        FillCheckpoints();
    }

    // ── model and weights ───────────────────────────────────────────────────

    private static bool SamePath(string a, string b) =>
        string.Equals(a.TrimEnd('/', '\\'), b.TrimEnd('/', '\\'), StringComparison.OrdinalIgnoreCase);

    private void SelectModel(string path)
    {
        var item = ModelBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => SamePath((string)i.Tag, path));
        if (item is null && path.Length > 0)
        {
            item = new ComboBoxItem { Content = Path.GetFileName(path.TrimEnd('/', '\\')), Tag = path, ToolTip = path };
            ModelBox.Items.Add(item);
        }
        ModelBox.SelectedItem = item;
    }

    private async void OnRescanModels(object sender, RoutedEventArgs e) => await RescanModelsAsync();

    private async Task RescanModelsAsync()
    {
        var found = await ModelLibrary.ScanAsync(AppSettings.Current);
        bool was = _loading;
        _loading = true;
        ModelBox.Items.Clear();
        foreach (var m in found)
        {
            ModelBox.Items.Add(new ComboBoxItem { Content = m.Name, Tag = m.Path, ToolTip = $"{m.Path}\n{m.Summary}" });
        }
        SelectModel(Form.Container);
        _loading = was;
    }

    private void OnBrowseModel(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "A container folder (it holds index.json)" };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        if (!File.Exists(Path.Combine(dlg.FolderName, "index.json")))
        {
            Tell("That folder is not a container (it has no index.json).");
            return;
        }
        SelectModel(dlg.FolderName);
    }

    private void OnModelChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        SuggestOut();
        OnSettingChanged(sender, e);
    }

    private void OnWeightsChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
        if (Form.FromRun && _runs.Count == 0)
        {
            _ = RefreshRunsAsync();
        }
    }

    /// <summary>The runs of the Train page's runs folder, with the one chosen kept even when it is elsewhere.</summary>
    private async Task RefreshRunsAsync()
    {
        string folder = TrainingTools.RunsFolder;
        _runs = await Task.Run(() => TrainingRuns.List(folder, _ => false));
        bool was = _loading;
        _loading = true;
        RunBox.Items.Clear();
        foreach (var run in _runs.Where(r => r.Remote is null && r.CheckpointStep is not null))
        {
            RunBox.Items.Add(new ComboBoxItem { Content = $"{run.Name}  ·  {run.Summary}", Tag = run.Directory, ToolTip = run.Directory });
        }
        SelectRun(Form.RunDirectory);
        _loading = was;
        FillCheckpoints();
    }

    private void SelectRun(string path)
    {
        var item = RunBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => SamePath((string)i.Tag, path));
        if (item is null && path.Length > 0)
        {
            item = new ComboBoxItem { Content = Path.GetFileName(path.TrimEnd('/', '\\')), Tag = path, ToolTip = path };
            RunBox.Items.Add(item);
        }
        RunBox.SelectedItem = item;
    }

    private void OnBrowseRun(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "A training run's folder", InitialDirectory = TrainingTools.RunsFolder };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        if (!TrainingRuns.IsRun(dlg.FolderName))
        {
            Tell("That folder is not a training run's (it has no run.json or train.log.jsonl).");
            return;
        }
        SelectRun(dlg.FolderName);
    }

    private void OnRunChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        // The run's own model is the one its weights belong to.
        if (Form.RunDirectory.Length > 0 && TrainingRuns.Describe(Form.RunDirectory, _ => false) is { Container: { Length: > 0 } container })
        {
            bool was = _loading;
            _loading = true;
            SelectModel(container);
            _loading = was;
        }
        FillCheckpoints();
        ReadForm();
        SuggestOut();
        OnSettingChanged(sender, e);
    }

    private void FillCheckpoints()
    {
        bool was = _loading;
        _loading = true;
        string keep = Form.Checkpoint;
        CheckpointBox.Items.Clear();
        bool remote = !Form.IsLocal;
        string run = remote ? Form.RemoteRun.Trim() : Form.RunDirectory.Trim();
        var names = run.Length == 0 ? []
            : remote ? _remoteCheckpoints.GetValueOrDefault(run) ?? []
            : ValidationFolders.Checkpoints(run);
        foreach (var name in names)
        {
            CheckpointBox.Items.Add(name);
        }
        CheckpointBox.SelectedItem = names.Contains(keep) ? keep : names.LastOrDefault();
        _loading = was;
        if (remote)
        {
            RunInfo.Text = run.Length == 0 ? "The server's training runs. Its latest checkpoint, its best weights or a named checkpoint is scored."
                : $"{names.Count} checkpoint{(names.Count == 1 ? "" : "s")} listed on the server.";
        }
        else if (run.Length == 0)
        {
            RunInfo.Text = "Runs with a checkpoint, from the Train page's runs folder. Choosing one chooses its model too.";
        }
        else
        {
            var info = TrainingRuns.Describe(run, _ => false);
            RunInfo.Text = info.Summary + $" · {names.Count} checkpoint{(names.Count == 1 ? "" : "s")}" + (info.HasBest ? " · best weights kept" : " · no best weights");
        }
    }

    private void OnBrowsePatch(object sender, RoutedEventArgs e) =>
        Browse(PatchBox, "A weight patch to start from", "Weight patch (*.safetensors)|*.safetensors|All files (*.*)|*.*");

    // ── data ────────────────────────────────────────────────────────────────

    private const string DataFilter =
        "Text to validate (*.jsonl;*.json;*.parquet;*.csv;*.tsv;*.gz;*.txt;*.md)|*.jsonl;*.json;*.parquet;*.csv;*.tsv;*.gz;*.txt;*.md|All files (*.*)|*.*";

    private void FillDataList(IReadOnlyList<string> files)
    {
        DataList.Items.Clear();
        foreach (var file in files)
        {
            DataList.Items.Add(new ListBoxItem { Content = Amql.Hf.Datasets.DataFiles.Display(file), Tag = file, ToolTip = file });
        }
    }

    private void OnAddData(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Title = "Files to validate", Filter = DataFilter, Multiselect = true };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        var files = DataList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
        files.AddRange(dlg.FileNames.Where(f => !files.Contains(f, StringComparer.OrdinalIgnoreCase)));
        FillDataList(files);
        OnSettingChanged(sender, e);
    }

    /// <summary>"Dataset…": a Hugging Face dataset at the end of the list, streamed from the Hub as it is scored.</summary>
    private void OnAddDataset(object sender, RoutedEventArgs e)
    {
        var dlg = new Dialogs.HfDatasetDialog("to validate") { Owner = Window.GetWindow(this) };
        if (dlg.ShowDialog() == true && dlg.Spec is { } spec)
        {
            var files = DataList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
            if (!files.Contains(spec, StringComparer.Ordinal))
            {
                files.Add(spec);
            }
            FillDataList(files);
            OnSettingChanged(sender, e);
        }
    }

    private void OnRemoveData(object sender, RoutedEventArgs e)
    {
        int i = DataList.SelectedIndex;
        if (i < 0)
        {
            return;
        }
        DataList.Items.RemoveAt(i);
        if (DataList.Items.Count > 0)
        {
            DataList.SelectedIndex = Math.Min(i, DataList.Items.Count - 1);
        }
        OnSettingChanged(sender, e);
    }

    // ── classes from a classifier ───────────────────────────────────────────

    private const string RulesFilter = "Classification rules (*.classify.json)|*.classify.json|JSON (*.json)|*.json|All files (*.*)|*.*";

    /// <summary>The rules file's own server first, then the servers Studio knows, then an address typed in.</summary>
    private void FillClassifyServers()
    {
        bool was = _loading;
        _loading = true;
        string server = Form.Classify.Server.Trim();
        ClassifyServerBox.Items.Clear();
        ClassifyServerBox.Items.Add(new ComboBoxItem { Content = "The rules file's own", Tag = "" });
        foreach (var (id, label) in ClassifierServers.Choices(server))
        {
            ClassifyServerBox.Items.Add(new ComboBoxItem { Content = label, Tag = id });
        }
        string select = ClassifyServerBox.Items.Cast<ComboBoxItem>().Any(i => (string)i.Tag == server && server.Length > 0) ? server
            : ClassifyTrainingSettings.IsAddress(server) ? ClassifierServers.UrlId
            : "";
        if (select == ClassifierServers.UrlId)
        {
            ClassifyUrlBox.Text = server;
        }
        Select(ClassifyServerBox, select);
        _loading = was;
    }

    private void OnClassifyToggled(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
        if (Form.Classify.Enabled && ClassifyModelBox.Items.Count == 0)
        {
            _ = RefreshClassifyModelsAsync();
        }
    }

    private void OnClassifyServerChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
        _ = RefreshClassifyModelsAsync();
    }

    private void OnClassifyModelChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        _ = Dispatcher.InvokeAsync(() => OnSettingChanged(sender, e));       // the selection reaches the text after this event
    }

    private async void OnClassifyRefreshModels(object sender, RoutedEventArgs e) => await RefreshClassifyModelsAsync();

    private async Task RefreshClassifyModelsAsync()
    {
        int ticket = ++_listingModels;
        string server = TagOf(ClassifyServerBox, ""), typed = ClassifyUrlBox.Text.Trim();
        if (server.Length == 0)
        {
            ClassifyModelInfo.Text = "The server and model the rules file names are used. Choose a server to use another.";
            return;
        }
        ClassifyModelInfo.Text = "Asking the server for its models…";
        var list = await TrainingClassify.ListModelsAsync(server, typed);
        if (ticket != _listingModels)
        {
            return;
        }
        bool was = _loading;
        _loading = true;
        string model = ClassifyModelBox.Text;
        ClassifyModelBox.Items.Clear();
        foreach (var m in list.Models)
        {
            ClassifyModelBox.Items.Add(m.Id);
        }
        ClassifyModelBox.Text = model;
        _loading = was;
        ClassifyModelInfo.Text = list.Info + " Empty: the rules file's own model.";
    }

    private void OnBrowseRules(object sender, RoutedEventArgs e) => Browse(RulesBox, "Rules that sort the rows into classes", RulesFilter);

    // ── scoring and folder ──────────────────────────────────────────────────

    private void OnBrowseBaseline(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "An earlier validation's report",
            Filter = "Validation report (report.json)|report.json|JSON (*.json)|*.json|All files (*.*)|*.*",
            InitialDirectory = Directory.Exists(ValidationsFolder) ? ValidationsFolder : null,
        };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            BaselineBox.Text = dlg.FileName;
        }
    }

    private void OnClearBaseline(object sender, RoutedEventArgs e) => BaselineBox.Text = "";

    private void OnBrowseOut(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "A folder for the validation (empty, or new)" };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            OutBox.Text = dlg.FolderName;
        }
    }

    private void OnOutChanged(object sender, TextChangedEventArgs e)
    {
        if (_loading || _settingOut)
        {
            return;
        }
        Saved.AutoName = OutBox.Text.Trim().Length == 0;
        OnSettingChanged(sender, e);
    }

    /// <summary>Names the folder after the model and the time, until it has been typed by hand.</summary>
    private void SuggestOut()
    {
        if (!Saved.AutoName && OutBox.Text.Trim().Length > 0)
        {
            return;
        }
        _settingOut = true;
        string model = Form.IsLocal ? TagOf(ModelBox, "")
            : Form.RemoteContainer.Length > 0 ? Form.RemoteContainer
            : Form.FromRun ? Form.RemoteRun : "";
        OutBox.Text = ValidationFolders.Suggest(ValidationsFolder, model, DateTime.Now);
        _settingOut = false;
        Form.OutDirectory = OutBox.Text;
    }

    private void OnCopyCommandLine(object sender, RoutedEventArgs e) => Clipboard.SetText(CommandLineText.Text);

    private void Browse(TextBox box, string title, string filter)
    {
        var dlg = new OpenFileDialog { Title = title, Filter = filter };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            box.Text = dlg.FileName;
        }
    }

    // ── validate and stop ───────────────────────────────────────────────────

    private void Tell(string message, MessageBoxImage image = MessageBoxImage.Information) =>
        MessageBox.Show(Window.GetWindow(this), message, "Validate", MessageBoxButton.OK, image);

    private void OnValidate(object sender, RoutedEventArgs e)
    {
        if (Saved.AutoName)
        {
            SuggestOut();       // a fresh folder for each validation, at the time it starts
        }
        var problems = new List<string>();
        ReadForm(problems);
        ValidationSession.ResolveClassifier(Form);
        problems.AddRange(ValidationArguments.Problems(Form));
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems.Distinct()));
            return;
        }
        OutputBox.Clear();
        try
        {
            Session.Start(Form.Clone());
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or UnauthorizedAccessException)
        {
            Tell(ex.Message, MessageBoxImage.Warning);
            return;
        }
        SaveSettings();
        PageScroll.ScrollToTop();
    }

    private void OnStop(object sender, RoutedEventArgs e) => Session.Stop();

    // ── the validation on screen ────────────────────────────────────────────

    private bool _wasActive;

    private void OnSessionChanged()
    {
        Refresh();
        if (_wasActive && !Session.IsActive)
        {
            SuggestOut();
            UpdateDerived();
            RefreshList();
        }
        _wasActive = Session.IsActive;
    }

    private void AppendOutput(string line)
    {
        OutputBox.AppendText(line + Environment.NewLine);
        OutputBox.ScrollToEnd();
        OutputExpander.Visibility = Visibility.Visible;
    }

    private void OnByChanged(object sender, RoutedEventArgs e)
    {
        if (GroupGrid is null)
        {
            return;     // still being built
        }
        _shownReport = "";
        Refresh();
    }

    private void Refresh()
    {
        var s = Session;
        var p = s.Progress;
        bool active = s.IsActive;
        StatusText.Text = s.Describe();
        StatusDot.Fill = (Brush)FindResource(s.State switch
        {
            ValidationSessionState.Running or ValidationSessionState.Finished => "GoodBrush",
            ValidationSessionState.Starting or ValidationSessionState.Stopping or ValidationSessionState.Stopped => "WarnBrush",
            ValidationSessionState.Failed => "BadBrush",
            _ => "IdleBrush",
        });
        FolderText.Text = s.Directory ?? "";
        FolderText.ToolTip = s.Directory;
        IdleHint.Visibility = s.Directory is null ? Visibility.Visible : Visibility.Collapsed;
        Progress.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        Progress.IsIndeterminate = s.State == ValidationSessionState.Starting || (active && p.RowsOf == 0);
        Progress.Value = p.Fraction;
        ValidateButton.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        StopButton.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        StopButton.IsEnabled = s.State != ValidationSessionState.Stopping;
        StopText.Text = s.State == ValidationSessionState.Stopping ? "Stopping…" : "Stop";
        SettingsPanel.IsEnabled = !active;

        var report = s.Report;
        ResultsPanel.Visibility = report is not null || p.Started ? Visibility.Visible : Visibility.Collapsed;
        if (report is { } r)
        {
            var all = r.All;
            LossValue.Text = TrainingRuns.Loss(all.Loss);
            LossSub.Text = all.Change is { } change ? $"change {ValidationTableRow.Signed(change)} from the baseline" : "nats a token";
            BitsValue.Text = all.BitsPerByte is { } bpb ? bpb.ToString("0.000", CultureInfo.InvariantCulture) : "–";
            PerplexityValue.Text = all.Perplexity is { } ppl ? ppl.ToString(ppl < 100 ? "0.00" : "N0", CultureInfo.CurrentCulture) : "–";
            FailingValue.Text = all.Failing is { } failing ? failing.ToString("N0") : "–";
            FailingSub.Text = r.FailAbove is { } limit ? $"above {TrainingArguments.Number(limit)} nats" : "no limit set";
            RowsValue.Text = r.Rows.ToString("N0");
            RowsSub.Text = string.Join(" · ", new[]
            {
                $"{all.Tokens:N0} tokens",
                r.Unusable > 0 ? $"{r.Unusable:N0} unusable" : "",
                r.Unclassified > 0 ? $"{r.Unclassified:N0} unclassified" : "",
            }.Where(x => x.Length > 0));
        }
        else
        {
            LossValue.Text = BitsValue.Text = PerplexityValue.Text = FailingValue.Text = "–";
            LossSub.Text = FailingSub.Text = "";
            RowsValue.Text = p.Started ? p.RowsDone.ToString("N0") : "–";
            RowsSub.Text = p.Started ? (p.RowsOf > 0 ? $"of {p.RowsOf:N0}" : "") + (p.Remaining is { } left ? $" · {TrainingRuns.Duration(left)} left" : "") : "";
        }
        ShowTables(report, s.Directory);

        MessageText.Text = s.Message ?? "";
        MessageText.Visibility = s.Message is { Length: > 0 } ? Visibility.Visible : Visibility.Collapsed;
        RunCommandLine.Text = s.CommandLine ?? "";
        RunCommandLine.Visibility = s.CommandLine is null ? Visibility.Collapsed : Visibility.Visible;
        if (s.Output.Count > 0 || s.CommandLine is not null)
        {
            OutputExpander.Visibility = Visibility.Visible;
        }
        if (s.State == ValidationSessionState.Failed && s.Output.Count > 0)
        {
            OutputExpander.IsExpanded = true;
        }
    }

    /// <summary>The classes (or files) table and the worst rows, once per report shown.</summary>
    private void ShowTables(ValidationReportView? report, string? directory)
    {
        bool files = ByFile.IsChecked == true;
        string key = report is null ? "" : $"{directory}|{files}|{report.Rows}|{report.Seconds}";
        if (key == _shownReport)
        {
            return;
        }
        _shownReport = key;
        TablePanel.Visibility = report is null ? Visibility.Collapsed : Visibility.Visible;
        WorstExpander.Visibility = Visibility.Collapsed;
        if (report is null)
        {
            return;
        }
        bool baseline = report.Groups(files).Any(g => g.Change is not null);
        TableTitle.Text = (files ? "By file" : "By class") + (baseline && report.Baseline is { Length: > 0 } b ? $" · change from {Path.GetFileName(Path.GetDirectoryName(b)) ?? b}" : "");
        GroupNameColumn.Header = files ? "File" : "Class";
        BaselineColumn.Visibility = ChangeColumn.Visibility = baseline ? Visibility.Visible : Visibility.Collapsed;
        GroupGrid.ItemsSource = report.Groups(files).Select(ValidateGroupRow.From).ToList();
        if (directory is not null)
        {
            string rows = Path.Combine(directory, ValidationFolders.RowsFile);
            _ = ShowWorstAsync(rows, key);
        }
    }

    private async Task ShowWorstAsync(string rowsFile, string key)
    {
        var worst = await Task.Run(() => ValidationRowView.Worst(rowsFile, 50));
        if (key != _shownReport)
        {
            return;
        }
        WorstGrid.ItemsSource = worst.Select(ValidateWorstRow.From).ToList();
        WorstExpander.Visibility = worst.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        WorstExpander.Header = $"The worst {worst.Count} rows (highest mean loss)";
    }

    // ── earlier validations ─────────────────────────────────────────────────

    private void OnRefreshList(object sender, RoutedEventArgs e) => RefreshList();

    private void OnOpenFolder(object sender, RoutedEventArgs e)
    {
        Directory.CreateDirectory(ValidationsFolder);
        OpenInShell(ValidationsFolder);
    }

    private void OnChangeFolder(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Where validations are kept" };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            Saved.Folder = dlg.FolderName;
            SaveSettings();
            SuggestOut();
            ReadForm();
            UpdateDerived();
            RefreshList();
        }
    }

    private async void RefreshList()
    {
        string folder = ValidationsFolder;
        var list = await Task.Run(() => ValidationFolders.List(folder));
        ListFolderText.Text = list.Count == 0 ? $"None yet in {folder}" : $"{list.Count} in {folder}";
        ListPanel.Children.Clear();
        foreach (var v in list)
        {
            ListPanel.Children.Add(Row(v));
        }
    }

    private FrameworkElement Row(ValidationInfo v)
    {
        var row = new DockPanel { Margin = new Thickness(0, 5, 0, 5) };
        void Add(string text, string tip, Action click)
        {
            var button = new Button { Content = text, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center };
            button.Click += (_, _) => click();
            DockPanel.SetDock(button, Dock.Right);
            row.Children.Add(button);
        }
        Add("Open folder", v.Directory, () => OpenInShell(v.Directory));
        if (v.HasReport && Form.IsLocal)
        {
            Add("Use as baseline", "Measure the next validation's change from this one (--baseline " + v.ReportPath + ")", () =>
            {
                BaselineBox.Text = v.ReportPath;
                PageScroll.ScrollToTop();
            });
        }
        else if (!Form.IsLocal && v.Remote is { } link && link.Server == Form.Target)
        {
            Add("Use as baseline", $"Measure the next validation's change from this one, on the server ({link.Run})", () =>
            {
                bool was = _loading;
                _loading = true;
                KeepItem(RemoteBaselineBox, link.Run);
                _loading = was;
                OnSettingChanged(this, new RoutedEventArgs());
                PageScroll.ScrollToTop();
            });
        }
        if (!Session.IsActive)
        {
            Add(v.State == ValidationState.Running ? "Follow" : "Open", "Show this validation's results above", () =>
            {
                try
                {
                    OutputBox.Clear();
                    OutputExpander.Visibility = Visibility.Collapsed;
                    Session.Show(v.Directory);
                    PageScroll.ScrollToTop();
                }
                catch (InvalidOperationException ex)
                {
                    Tell(ex.Message);
                }
            });
        }
        var text = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        var title = new StackPanel { Orientation = Orientation.Horizontal };
        title.Children.Add(new Ellipse
        {
            Width = 9, Height = 9, Margin = new Thickness(0, 0, 8, 0), VerticalAlignment = VerticalAlignment.Center,
            Fill = (Brush)FindResource(v.State switch
            {
                ValidationState.Running or ValidationState.Finished => "GoodBrush",
                ValidationState.Stopped or ValidationState.Interrupted => "WarnBrush",
                _ => "IdleBrush",
            }),
        });
        title.Children.Add(new TextBlock { Text = v.Name, FontWeight = FontWeights.SemiBold });
        text.Children.Add(title);
        text.Children.Add(new TextBlock
        {
            Text = v.Summary + (v.Started is { } at ? " · " + at.ToLocalTime().ToString("yyyy-MM-dd HH:mm") : ""),
            Style = (Style)FindResource("Caption"), Margin = new Thickness(17, 1, 0, 0),
            TextWrapping = TextWrapping.NoWrap, TextTrimming = TextTrimming.CharacterEllipsis, ToolTip = v.Directory,
        });
        row.Children.Add(text);
        return row;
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
