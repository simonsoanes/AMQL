using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Ellipse = System.Windows.Shapes.Ellipse;
using Amql.Gui.Services;
using Amql.Gui.Training;
using Amql.Gui.Windows;
using Microsoft.Win32;

namespace Amql.Gui.Pages;

/// <summary>
/// Fine-tuning for someone doing it the first time: a model, a file of
/// examples and a few plain choices become an <c>amql-cli train</c> run, which
/// is followed live (step, loss, held-out loss, speed, time left, a chart),
/// paused, resumed or stopped, and turned into a new model when it is done.
/// The run itself, and everything said about it, comes from
/// <see cref="TrainingSession"/>, which the text UI shares.
/// </summary>
public partial class TrainPage : UserControl
{
    private bool _loading = true;
    private bool _settingName;
    private bool _scanned;
    private bool _wasActive;
    private bool _lookedForLiveRun;
    private string? _shownKey;
    private TrainingRunInfo? _shown;

    private static TrainingSession Session => TrainingSession.Instance;
    private static TrainingPageSettings Saved => AppSettings.Current.Training;
    private static TrainingSettings Form => Saved.Form;

    private VoiceTrainPanel? _voice;

    /// <summary>Shows the voice panel in place of the rest of the page, or the page again.</summary>
    private void OnKindChanged(object sender, RoutedEventArgs e)
    {
        if (PageStack is null || KindVoice is null)
        {
            return;   // still being built
        }
        bool voice = KindVoice.IsChecked == true;
        if (voice && _voice is null)
        {
            _voice = new VoiceTrainPanel();
            PageStack.Children.Insert(PageStack.Children.IndexOf(KindPanel) + 1, _voice);
        }
        foreach (UIElement child in PageStack.Children)
        {
            if (child != KindPanel)
            {
                child.Visibility = (child == _voice) == voice ? Visibility.Visible : Visibility.Collapsed;
            }
        }
    }

    public TrainPage()
    {
        InitializeComponent();
        WheelScrolling.Attach(PageScroll);
        TrainSwatch.Fill = LossChart.TrainBrush;
        EvalSwatch.Fill = LossChart.EvalBrush;
        DataHelp.Text = TrainingData.FormatHelp;
        LoadForm();
        _loading = false;
        ReadForm();         // the run name may have been suggested afresh: its folder follows
        UpdateDerived();
        DescribeSelectedData();
        DescribeData(EvalBox, EvalInfo);

        Session.Changed += OnSessionChanged;
        Session.OutputLine += AppendOutput;
        RemoteServers.Changed += OnServersChanged;
        OutputBox.Text = string.Join(Environment.NewLine, Session.Output);
        RefreshRun();
        Loaded += async (_, _) =>
        {
            if (!_scanned)
            {
                _scanned = true;
                await RescanModelsAsync();
            }
            await RefreshRunsAsync();
            _ = DescribeTargetAsync();
        };
    }

    // ── form ⇄ settings ─────────────────────────────────────────────────────

    private static string Num(double v) => TrainingArguments.Number(v);

    private static string Num(int v) => v.ToString(CultureInfo.InvariantCulture);

    private void LoadForm()
    {
        var f = Form;
        FillRunOn();
        TpLocalBox.Text = f.TpLocal;
        TpNodesBox.Text = f.TpNodes;
        TpCapacitiesBox.Text = f.TpCapacities;
        SelectModel(f.Container);
        FillDataList(f.DataList, 0);
        MixCheck.IsChecked = f.MixData;
        EvalBox.Text = f.EvalFile;
        EosCheck.IsChecked = f.Eos;
        TeacherBox.Text = f.Teacher;
        SamplesBox.Text = Num(f.Samples);
        MaxNewBox.Text = Num(f.MaxNew);
        SyncEveryBox.Text = Num(f.SyncEvery);
        string runs = TrainingTools.RunsFolder;
        RunNameBox.Text = f.RunDirectory.Length > 0 ? Path.GetFileName(f.RunDirectory.TrimEnd('/', '\\')) : "";
        if (Saved.AutoName && (f.Container.Length > 0 || f.DataFile.Length > 0))
        {
            RunNameBox.Text = TrainingRuns.SuggestName(runs, f.Container, f.DataFile);
        }
        EpochsRadio.IsChecked = f.Length == TrainingLength.Epochs;
        StepsRadio.IsChecked = f.Length == TrainingLength.Steps;
        EpochsBox.Text = Num(f.Epochs);
        StepsBox.Text = Num(f.Steps);
        LearningRateBox.Text = Num(f.LearningRate);
        SeqLenBox.Text = Num(f.SeqLen);
        Select(ScopeBox, f.Scope.ToString());
        TrainOnlyBox.Text = f.TrainOnly;
        FreezeBox.Text = f.Freeze;
        TrainRowsBox.Text = f.TrainRows;
        BatchBox.Text = Num(f.Batch);
        AccumulateBox.Text = Num(f.Accumulate);
        Select(DeviceBox, f.Device);
        WarmupBox.Text = Num(f.Warmup);
        Select(ScheduleBox, f.Schedule);
        MinLrBox.Text = Num(f.MinLearningRate);
        WeightDecayBox.Text = Num(f.WeightDecay);
        ClipBox.Text = Num(f.Clip);
        EvalEveryBox.Text = Num(f.EvalEvery);
        SaveEveryBox.Text = Num(f.SaveEvery);
        SaveMinutesBox.Text = Num(f.SaveMinutes);
        KeepBox.Text = Num(f.Keep);
        SeedBox.Text = Num(f.Seed);
        MaxMinutesBox.Text = f.MaxMinutes is { } minutes ? Num(minutes) : "";
        ThreadsBox.Text = f.Threads is { } threads ? Num(threads) : "";
        StartPatchBox.Text = f.StartPatch;
        Tf32Check.IsChecked = f.Tf32;
        NoRecomputeCheck.IsChecked = f.NoRecompute;
        ExtraArgsBox.Text = f.ExtraArguments;
        Select(ResultBox, f.Result.ToString());
        NewModelFormBox.Text = f.NewModel;
    }

    /// <summary>
    /// Fills the form from another page (the Tokenizer page's Start pre-training… and its
    /// re-training stages): the model, data, run folder, length and what to train come
    /// from <paramref name="settings"/>; the rest of the form stays as it was. Nothing
    /// starts: the run is started here with Start, after a look.
    /// </summary>
    public void Prefill(TrainingSettings settings)
    {
        if (Session.IsActive)
        {
            MessageBox.Show(Window.GetWindow(this),
                "A training run is going, so the form cannot be changed now. The run this was for:" + Environment.NewLine + Environment.NewLine +
                TrainingArguments.CommandLine(TrainingArguments.Start(settings)),
                "Train", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        var f = Form;
        f.Container = settings.Container;
        f.DataFiles = settings.DataList.ToList();
        f.RunDirectory = settings.RunDirectory;
        f.Length = settings.Length;
        f.Epochs = settings.Epochs;
        f.Steps = settings.Steps;
        f.Scope = settings.Scope;
        f.TrainOnly = settings.TrainOnly;
        f.Freeze = settings.Freeze;
        f.TrainRows = settings.TrainRows;
        f.Result = settings.Result;
        f.NewModel = settings.NewModel;
        Saved.AutoName = settings.RunDirectory.Length == 0;
        _loading = true;
        LoadForm();
        _loading = false;
        ReadForm();
        UpdateDerived();
        DescribeSelectedData();
        AppSettings.Current.Save();
        PageScroll.ScrollToTop();
    }

    private static void Select(ComboBox box, string tag) =>
        box.SelectedItem = box.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == tag) ?? box.Items[0];

    private static string TagOf(ComboBox box, string fallback) => (box.SelectedItem as ComboBoxItem)?.Tag as string ?? fallback;

    /// <summary>Reads the controls into the settings. A box that does not hold a number keeps the
    /// last good value and, when <paramref name="problems"/> is given, says so there.</summary>
    private void ReadForm(List<string>? problems = null)
    {
        var f = Form;
        double Number(TextBox box, string label, double current, bool wanted = true)
        {
            if (double.TryParse(box.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v))
            {
                return v;
            }
            if (wanted)
            {
                problems?.Add($"{label}: '{box.Text.Trim()}' is not a number (write it like 0.5 or 1e-5).");
            }
            return current;
        }
        int Whole(TextBox box, string label, int current, bool wanted = true)
        {
            if (int.TryParse(box.Text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v))
            {
                return v;
            }
            if (wanted)
            {
                problems?.Add($"{label}: '{box.Text.Trim()}' is not a whole number.");
            }
            return current;
        }

        f.Container = TagOf(ModelBox, "");
        f.DataFiles = DataList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
        f.MixData = MixCheck.IsChecked == true;
        f.EvalFile = EvalBox.Text.Trim();
        f.Eos = EosCheck.IsChecked == true;
        f.Teacher = TeacherBox.Text.Trim();
        f.Samples = Whole(SamplesBox, "Continuations per prompt", f.Samples, f.OnPolicy);
        f.MaxNew = Whole(MaxNewBox, "New tokens per continuation", f.MaxNew, f.OnPolicy);
        f.SyncEvery = Whole(SyncEveryBox, "Sync every", f.SyncEvery, f.OnPolicy);
        string name = RunNameBox.Text.Trim();
        if (name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
        {
            problems?.Add("The run name is a folder name: it cannot hold \\ / : * ? \" < > |.");
            f.RunDirectory = "";
        }
        else
        {
            f.RunDirectory = name.Length == 0 ? "" : Path.Combine(TrainingTools.RunsFolder, name);
        }
        f.Length = StepsRadio.IsChecked == true ? TrainingLength.Steps : TrainingLength.Epochs;
        f.Epochs = Number(EpochsBox, "Epochs", f.Epochs, f.Length == TrainingLength.Epochs);
        f.Steps = Whole(StepsBox, "Steps", f.Steps, f.Length == TrainingLength.Steps);
        f.LearningRate = Number(LearningRateBox, "Learning rate", f.LearningRate);
        f.SeqLen = Whole(SeqLenBox, "Sequence length", f.SeqLen);
        f.Scope = Enum.TryParse<TrainingScope>(TagOf(ScopeBox, "Everything"), out var scope) ? scope : TrainingScope.Everything;
        f.TrainOnly = TrainOnlyBox.Text.Trim();
        f.Freeze = FreezeBox.Text.Trim();
        f.TrainRows = TrainRowsBox.Text.Trim();
        f.Batch = Whole(BatchBox, "Batch", f.Batch);
        f.Accumulate = Whole(AccumulateBox, "Accumulation", f.Accumulate);
        f.Device = TagOf(DeviceBox, "auto");
        f.Warmup = Whole(WarmupBox, "Warm-up steps", f.Warmup);
        f.Schedule = TagOf(ScheduleBox, "cosine");
        f.MinLearningRate = Number(MinLrBox, "Lowest learning rate", f.MinLearningRate);
        f.WeightDecay = Number(WeightDecayBox, "Weight decay", f.WeightDecay);
        f.Clip = Number(ClipBox, "Gradient clip", f.Clip);
        f.EvalEvery = Whole(EvalEveryBox, "Score held-out every", f.EvalEvery);
        f.SaveEvery = Whole(SaveEveryBox, "Checkpoint every", f.SaveEvery);
        f.SaveMinutes = Number(SaveMinutesBox, "Checkpoint minutes", f.SaveMinutes);
        f.Keep = Whole(KeepBox, "Checkpoints kept", f.Keep);
        f.Seed = Whole(SeedBox, "Seed", f.Seed);
        f.MaxMinutes = MaxMinutesBox.Text.Trim().Length == 0 ? null : Number(MaxMinutesBox, "Pause after (minutes)", f.MaxMinutes ?? 0);
        f.Threads = ThreadsBox.Text.Trim().Length == 0 ? null : Whole(ThreadsBox, "CPU threads", f.Threads ?? 0);
        f.StartPatch = StartPatchBox.Text.Trim();
        f.Tf32 = Tf32Check.IsChecked == true;
        f.NoRecompute = NoRecomputeCheck.IsChecked == true;
        f.ExtraArguments = ExtraArgsBox.Text.Trim();
        f.Result = Enum.TryParse<TrainingResult>(TagOf(ResultBox, "UpdateModel"), out var result) ? result : TrainingResult.UpdateModel;
        f.NewModel = NewModelFormBox.Text.Trim();
        f.Target = TagOf(RunOnBox, "");
        f.TpLocal = TpLocalBox.Text.Trim();
        f.TpNodes = TpNodesBox.Text.Trim();
        f.TpCapacities = TpCapacitiesBox.Text.Trim();
    }

    private void OnSettingChanged(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        UpdateDerived();
        AppSettings.Current.Save();
    }

    /// <summary>What follows from the settings: which boxes apply, the run's folder, the command line.</summary>
    private void UpdateDerived()
    {
        var f = Form;
        TeacherPanel.Visibility = f.OnPolicy ? Visibility.Visible : Visibility.Collapsed;
        DataLabel.Text = f.OnPolicy ? "Training prompts" : "Training data";
        DataHelp.Text = f.OnPolicy ? TrainingData.PromptsHelp : TrainingData.FormatHelp;
        EvalHelp.Text = f.OnPolicy ? TeacherEvalHelp : EvalHelpText;
        // The model writes its own endings with a teacher: --eos means nothing then.
        EosCheck.IsEnabled = !f.OnPolicy;
        long perStep = (long)Math.Max(1, f.Batch) * Math.Max(1, f.Accumulate);
        PerStepText.Text = f.OnPolicy
            ? $"= {perStep:N0} prompt{(perStep == 1 ? "" : "s")} a step, {perStep * Math.Max(1, f.Samples):N0} sequences"
            : $"= {perStep:N0} sequence{(perStep == 1 ? "" : "s")} a step";
        CustomScopePanel.Visibility = f.Scope == TrainingScope.Custom ? Visibility.Visible : Visibility.Collapsed;
        NewModelFormPanel.Visibility = f.Result == TrainingResult.NewModel ? Visibility.Visible : Visibility.Collapsed;
        NewModelFormLabel.Text = f.IsLocal ? "New model's folder" : "New model's name";
        NewModelFormBrowse.Visibility = f.IsLocal ? Visibility.Visible : Visibility.Collapsed;
        ResultHelp.Text = f.Result switch
        {
            TrainingResult.NewModel => f.IsLocal
                ? "The finished weights are baked into a copy of the model in this folder, which must be empty or not exist yet; the copy takes as much disk as the model."
                : "The server writes a new model of this name into its store from the finished weights; the model trained stays as it is.",
            TrainingResult.PatchOnly => "The finished weights stay a patch in the run's folder; Make a model turns it into a model later.",
            _ => f.IsLocal
                ? "The finished weights are written into the model trained (it must not be open in a server), and the weights they replace are kept in the run's folder to put back."
                : "The server updates its store's copy of the model with the finished weights; models it serves from it are given them.",
        };
        EpochsBox.IsEnabled = f.Length == TrainingLength.Epochs;
        StepsBox.IsEnabled = f.Length == TrainingLength.Steps;
        RunPathText.Text = f.RunDirectory.Length == 0
            ? "The run's folder holds its checkpoints, its log and the finished weight patch."
            : TrainingRuns.IsRun(f.RunDirectory)
                ? $"{f.RunDirectory} already holds a run. Resume it from the list of runs, or give this one another name."
                : $"Checkpoints, the log and the finished weight patch go in {f.RunDirectory}";
        // Shown with what is still to be chosen named, not as empty quotes.
        var shown = f.Clone();
        if (shown.Container.Length == 0) shown.Container = "<model>";
        if (shown.DataList.Count == 0) shown.DataFile = "<training data>";
        if (shown.RunDirectory.Length == 0) shown.RunDirectory = "<run folder>";
        bool remote = !f.IsLocal;
        PartnersPanel.Visibility = remote ? Visibility.Visible : Visibility.Collapsed;
        SendModelButton.Visibility = remote ? Visibility.Visible : Visibility.Collapsed;
        CommandLineText.Text = remote && RemoteServers.Find(f.Target) is { } server
            ? TrainingSession.RemoteCommandLine(server.Label, Path.GetFileName(shown.Container.TrimEnd('/', '\\')),
                TrainingArguments.RemoteArguments(shown), TrainingArguments.RemoteTp(shown))
            : TrainingArguments.CommandLine(TrainingArguments.Start(shown));
    }

    private const string EvalHelpText =
        "A second file of the same kind that the model is not trained on. Its loss is scored as the run goes: when it stops falling while the training loss still does, the model is memorising. The weights that scored best are kept, and the new model is made from them.";

    private const string TeacherEvalHelp =
        "A second file of prompts that the model is not trained on. Its score is the mean reverse KL to the teacher of the model's own continuations: lower is closer to the teacher. The weights that scored best are kept, and the new model is made from them.";

    // ── where it trains ─────────────────────────────────────────────────────

    private const string LocalInfo =
        "This computer trains the run, as amql-cli train. For a larger run, choose a remote server (one added with Connect to remote server): " +
        "it trains there, across its GPUs and cluster partners if you choose, and the run is followed and its results fetched here.";

    private const string LocalDevicesHelp =
        "Empty trains on one device, as usual. GPU numbers separated by commas (0,1, or 0,cpu) spread the model across them (--tp-local), for a model too large for one.";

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
        // A server that has been removed since leaves the choice on this computer.
        Select(RunOnBox, Form.Target);
        _loading = was;
    }

    private void OnServersChanged()
    {
        FillRunOn();
        ReadForm();
        UpdateDerived();
        _ = DescribeTargetAsync();
    }

    private void OnRunOnChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
        _ = DescribeTargetAsync();
    }

    private int _describing;

    /// <summary>Says what the chosen server has: whether it trains, whether the model is in its store, its GPUs.</summary>
    private async Task DescribeTargetAsync()
    {
        int ticket = ++_describing;
        if (Form.IsLocal || RemoteServers.Find(Form.Target) is not { } server)
        {
            RunOnInfo.Text = LocalInfo;
            DevicesHelp.Text = LocalDevicesHelp;
            return;
        }
        RunOnInfo.Text = $"Asking {server.Label} what it has…";
        var client = server.Client;
        var training = await client.GetTrainingAsync();
        var store = await client.GetStoreAsync();
        var system = await client.GetSystemAsync();
        if (ticket != _describing)
        {
            return;
        }
        var lines = new List<string>();
        if (!training.Ok)
        {
            lines.Add(training.Code == "no_training"
                ? $"{server.Label} does not train: it was started with --no-train."
                : training.RouteMissing ? $"{server.Label}'s version cannot train runs: update it."
                : $"{server.Label}: {training.Error}");
        }
        else
        {
            lines.Add($"{server.Label} trains the run (amql-cli train there); its log, output and progress are followed here, and its results are fetched into the run's folder when it pauses or finishes.");
        }
        string name = Path.GetFileName(Form.Container.TrimEnd('/', '\\'));
        if (name.Length > 0 && store.Ok)
        {
            lines.Add(store.Value!.Containers.Any(c => string.Equals(c.Name, name, StringComparison.Ordinal))
                ? $"{name} is in its model store."
                : $"{name} is not in its model store: send it first (Send model…).");
        }
        RunOnInfo.Text = string.Join(" ", lines);
        if (system.Ok)
        {
            var gpus = system.Value!.Gpus;
            string list = gpus.Count == 0 ? "no GPU" : string.Join(", ", gpus.Select(g =>
                $"{g.Index}: {g.Name}" + (g.TotalBytes is { } total ? $" ({Format.Bytes(g.UsedBytes ?? 0)} of {Format.Bytes(total)} in use)" : "")));
            DevicesHelp.Text = $"{server.Label}'s devices: {list}; and cpu. Empty trains on one device, as usual; numbers separated by commas spread the model across them (--tp-local)." +
                               (gpus.Any(g => g.UsedBytes > 1L << 30) ? " A served model shares the GPU with the run: the server does not refuse it, but both need room." : "");
        }
        else
        {
            DevicesHelp.Text = LocalDevicesHelp;
        }
    }

    private void OnSendModel(object sender, RoutedEventArgs e)
    {
        ReadForm();
        var server = RemoteServers.Find(Form.Target);
        ModelEntry? model = Form.Container.Length == 0 ? null
            : new ModelEntry { Path = Form.Container, Name = Path.GetFileName(Form.Container.TrimEnd('/', '\\')) };
        new Dialogs.SendModelDialog(model, null, server) { Owner = Window.GetWindow(this) }.ShowDialog();
        _ = DescribeTargetAsync();
    }

    private void OnCopyCommandLine(object sender, RoutedEventArgs e) => Clipboard.SetText(CommandLineText.Text);

    // ── model ───────────────────────────────────────────────────────────────

    private void SelectModel(string path)
    {
        var item = ModelBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => SamePath((string)i.Tag, path));
        if (item is null && path.Length > 0)
        {
            item = ModelItem(Path.GetFileName(path.TrimEnd('/', '\\')), path);
            ModelBox.Items.Add(item);
        }
        ModelBox.SelectedItem = item;
    }

    private static ComboBoxItem ModelItem(string name, string path) => new() { Content = name, Tag = path, ToolTip = path };

    private static bool SamePath(string a, string b) =>
        string.Equals(a.TrimEnd('/', '\\'), b.TrimEnd('/', '\\'), StringComparison.OrdinalIgnoreCase);

    private async void OnRescanModels(object sender, RoutedEventArgs e) => await RescanModelsAsync();

    private async Task RescanModelsAsync()
    {
        var found = await ModelLibrary.ScanAsync(AppSettings.Current);
        bool was = _loading;
        _loading = true;
        ModelBox.Items.Clear();
        foreach (var m in found)
        {
            var item = ModelItem(m.Name, m.Path);
            item.ToolTip = $"{m.Path}\n{m.Summary}";
            ModelBox.Items.Add(item);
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
            Tell("That folder is not a container (it has no index.json). Make one with Tools ▸ encode or from-gguf.");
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
        CheckResult.Visibility = Visibility.Collapsed;
        ReadForm();
        SuggestRunName();
        UpdateDerived();
        AppSettings.Current.Save();
    }

    private async void OnCheckModel(object sender, RoutedEventArgs e)
    {
        ReadForm();
        if (Form.Container.Length == 0)
        {
            Tell("Choose the model to check.");
            return;
        }
        if (Session.IsActive)
        {
            Tell("A run is training. The check loads the model too, and would compete with the run for the device: pause the run first.");
            return;
        }
        CheckButton.IsEnabled = false;
        CheckResult.Visibility = Visibility.Visible;
        CheckResult.Text = "Checking: loading the model, comparing it with the inference runtime and testing its gradients…";
        try
        {
            var result = await TrainingTools.CheckAsync(Form.Container, Form.Device, null);
            string head = result.ExitCode switch
            {
                0 => "This model can be trained. What amql-cli train check found:",
                1 => "The check did not pass. What amql-cli train check said:",
                _ => $"The check could not run (exit code {result.ExitCode?.ToString(CultureInfo.InvariantCulture) ?? "none"}). What amql-cli said:",
            };
            CheckResult.Text = head + Environment.NewLine + Environment.NewLine + (result.Text.Length > 0 ? result.Text : "(nothing)");
        }
        finally
        {
            CheckButton.IsEnabled = true;
        }
    }

    // ── data and run name ───────────────────────────────────────────────────

    private const string DataFilter = "Training data (*.jsonl;*.json;*.txt;*.md)|*.jsonl;*.json;*.txt;*.md|All files (*.*)|*.*";

    private void Browse(TextBox box, string title, string filter)
    {
        var dlg = new OpenFileDialog { Title = title, Filter = filter };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            box.Text = dlg.FileName;
        }
    }

    private void FillDataList(IReadOnlyList<string> files, int select)
    {
        DataList.Items.Clear();
        foreach (var file in files)
        {
            DataList.Items.Add(new ListBoxItem { Content = Path.GetFileName(file), Tag = file, ToolTip = file });
        }
        if (DataList.Items.Count > 0)
        {
            DataList.SelectedIndex = Math.Clamp(select, 0, DataList.Items.Count - 1);
        }
    }

    private List<string> DataFiles() => DataList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();

    /// <summary>The list changed: the settings, the run name and the description follow.</summary>
    private void SetData(List<string> files, int select)
    {
        FillDataList(files, select);
        OnDataChanged(this, null!);
    }

    private void OnBrowseData(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Title = "Training data", Filter = DataFilter, Multiselect = true };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            var files = DataFiles();
            files.AddRange(dlg.FileNames);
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

    private void OnDataSelected(object sender, SelectionChangedEventArgs e) => DescribeSelectedData();

    /// <summary>Says what the selected data file holds.</summary>
    private async void DescribeSelectedData()
    {
        string path = (DataList.SelectedItem as ListBoxItem)?.Tag as string ?? "";
        if (path.Length == 0)
        {
            DataInfo.Visibility = Visibility.Collapsed;
            return;
        }
        bool prompts = Form.OnPolicy;
        string text = await Task.Run(() => TrainingData.Describe(path, prompts));
        if (((DataList.SelectedItem as ListBoxItem)?.Tag as string) == path)
        {
            DataInfo.Text = (DataList.Items.Count > 1 ? Path.GetFileName(path) + ": " : "") + text;
            DataInfo.Visibility = Visibility.Visible;
        }
    }

    private void OnBrowseEval(object sender, RoutedEventArgs e) => Browse(EvalBox, "Held-out data", DataFilter);

    private void OnBrowsePatch(object sender, RoutedEventArgs e) =>
        Browse(StartPatchBox, "A weight patch to start from", "Weight patch (*.safetensors)|*.safetensors|All files (*.*)|*.*");

    private void OnBrowseTeacher(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "The teacher's container folder (it holds index.json)" };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        if (!File.Exists(Path.Combine(dlg.FolderName, "index.json")))
        {
            Tell("That folder is not a container (it has no index.json). Make one with Tools ▸ encode or from-gguf.");
            return;
        }
        TeacherBox.Text = dlg.FolderName;
    }

    /// <summary>A teacher named or cleared: the data files are read as prompts, or as examples again.</summary>
    private void OnTeacherChanged(object sender, TextChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
        DescribeSelectedData();
        DescribeData(EvalBox, EvalInfo);
    }

    private void OnDataChanged(object sender, RoutedEventArgs? e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        SuggestRunName();
        UpdateDerived();
        AppSettings.Current.Save();
        DescribeSelectedData();
    }

    private void OnEvalChanged(object sender, TextChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        OnSettingChanged(sender, e);
        DescribeData(EvalBox, EvalInfo);
    }

    /// <summary>Says what a data file holds (its kind, how many examples), read off the UI thread.</summary>
    private static async void DescribeData(TextBox box, TextBlock info)
    {
        string path = box.Text.Trim();
        bool prompts = Form.OnPolicy;
        if (path.Length == 0)
        {
            info.Text = "";
            info.Visibility = Visibility.Collapsed;
            return;
        }
        string text = await Task.Run(() => TrainingData.Describe(path, prompts));
        if (box.Text.Trim() == path)
        {
            info.Text = text;
            info.Visibility = Visibility.Visible;
        }
    }

    /// <summary>Names the run after the model and the data file, until the name has been typed by hand.</summary>
    private void SuggestRunName()
    {
        if (!Saved.AutoName || (Form.Container.Length == 0 && Form.DataFile.Length == 0))
        {
            return;
        }
        _settingName = true;
        RunNameBox.Text = TrainingRuns.SuggestName(TrainingTools.RunsFolder, Form.Container, Form.DataFile);
        _settingName = false;
        ReadForm();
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

    // ── start, pause, resume, stop ──────────────────────────────────────────

    private void Tell(string message, MessageBoxImage image = MessageBoxImage.Information) =>
        MessageBox.Show(Window.GetWindow(this), message, "Train", MessageBoxButton.OK, image);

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
        problems.AddRange(TrainingArguments.Problems(Form));
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems.Distinct()));
            return;
        }
        if (!Form.IsLocal)
        {
            StartRemote();
            return;
        }
        OutputBox.Clear();
        Do(() => Session.Start(Form.Clone()));
        PageScroll.ScrollToTop();
    }

    /// <summary>Starts the run on the chosen server, once its store is known to hold the model (else offers to send it).</summary>
    private async void StartRemote()
    {
        var settings = Form.Clone();
        var problems = TrainingArguments.RemoteProblems(settings);
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems.Distinct()));
            return;
        }
        if (RemoteServers.Find(settings.Target) is not { } server)
        {
            Tell("The server chosen under Run on is no longer in the list of remote servers. Choose where to train again.");
            return;
        }
        string name = Path.GetFileName(settings.Container.TrimEnd('/', '\\'));
        StartButton.IsEnabled = false;
        try
        {
            var store = await server.Client.GetStoreAsync();
            if (!store.Ok)
            {
                Tell($"{server.Label} did not list its model store: {store.Error}", MessageBoxImage.Warning);
                return;
            }
            if (!store.Value!.Containers.Any(c => string.Equals(c.Name, name, StringComparison.Ordinal)))
            {
                var answer = MessageBox.Show(Window.GetWindow(this),
                    $"{name} is not in {server.Label}'s model store, and the run trains from there.{Environment.NewLine}{Environment.NewLine}Send it now? Start the run again once it is there.",
                    "Train", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.Yes);
                if (answer == MessageBoxResult.Yes)
                {
                    OnSendModel(this, new RoutedEventArgs());
                }
                return;
            }
        }
        finally
        {
            StartButton.IsEnabled = true;
        }
        OutputBox.Clear();
        Do(() => Session.StartRemote(settings));
        PageScroll.ScrollToTop();
    }

    private async void OnFetchResults(object sender, RoutedEventArgs e)
    {
        await Session.FetchResultsAsync();
        await RefreshRunsAsync();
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
        OutputBox.Clear();
        Do(() => Session.Resume(directory));
        PageScroll.ScrollToTop();
    }

    private void OnStop(object sender, RoutedEventArgs e)
    {
        if (!Session.CanStop)
        {
            return;
        }
        var answer = MessageBox.Show(Window.GetWindow(this), Session.StopQuestion(), "Stop the run", MessageBoxButton.YesNo,
            MessageBoxImage.Warning, MessageBoxResult.No);
        if (answer == MessageBoxResult.Yes)
        {
            Session.Stop();
        }
    }

    // ── the run on screen ───────────────────────────────────────────────────

    private void OnSessionChanged()
    {
        RefreshRun();
        bool active = Session.IsActive;
        if (_wasActive && !active)
        {
            // The run's folder is now taken, and the list of runs has a new state to show.
            SuggestRunName();
            UpdateDerived();
            _ = RefreshRunsAsync();
        }
        else if (!_wasActive && active)
        {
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
            TrainingState.Running or TrainingState.Finished => "GoodBrush",
            TrainingState.Starting or TrainingState.Pausing or TrainingState.Paused or TrainingState.Stopped => "WarnBrush",
            TrainingState.Failed => "BadBrush",
            _ => "IdleBrush",
        });
        RunFolderText.Text = s.RunDirectory ?? "";
        RemotePanel.Visibility = s.Remote is null ? Visibility.Collapsed : Visibility.Visible;
        RemoteText.Text = s.Remote is null ? "" : $"Trains on {s.RemoteServerName}, as the run named {s.Remote.Run} there; this folder mirrors it." +
                                                (s.FetchStatus is { } fetch ? " " + fetch : "");
        FetchButton.IsEnabled = s.Remote is not null && !s.Fetching;
        RunFolderText.ToolTip = s.RunDirectory;
        IdleHint.Visibility = shown ? Visibility.Collapsed : Visibility.Visible;
        RunPanel.Visibility = shown && (p.Started || active) ? Visibility.Visible : Visibility.Collapsed;
        RunProgress.Visibility = shown && (p.Started || active) ? Visibility.Visible : Visibility.Collapsed;
        RunProgress.IsIndeterminate = s.State == TrainingState.Starting;
        RunProgress.Value = p.Fraction;

        StartButton.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        PauseButton.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        PauseButton.IsEnabled = s.CanPause;
        PauseText.Text = s.State == TrainingState.Pausing ? "Pausing…" : "Pause";
        StopButton.Visibility = s.CanStop ? Visibility.Visible : Visibility.Collapsed;
        SettingsPanel.IsEnabled = !active;

        StepValue.Text = p.Started ? p.Step.ToString("N0") : "–";
        StepSub.Text = p.TotalSteps > 0
            ? $"of {p.TotalSteps:N0}" + (p.LearningRate is { } lr ? $" · rate {lr.ToString("0.##e+0", CultureInfo.InvariantCulture)}" : "")
            : "";
        LossValue.Text = p.Loss is { } loss ? TrainingRuns.Loss(loss) : "–";
        LossSub.Text = p.LossPoints.Count > 1 ? $"from {TrainingRuns.Loss(p.LossPoints[0].Loss)} at step {p.LossPoints[0].Step:N0}" : "";
        EvalValue.Text = p.EvalLoss is { } eval ? TrainingRuns.Loss(eval) : "–";
        EvalSub.Text = p.BestEvalLoss is { } best ? $"best {TrainingRuns.Loss(best)} at step {p.BestEvalStep:N0}"
            : p.Started && p.EvalSequences == 0 ? "no held-out file" : "";
        SpeedValue.Text = p.TokensPerSecond is { } speed ? $"{speed:N0} tok/s" : "–";
        SpeedSub.Text = p.SecondsPerStep is { } perStep ? $"{perStep:0.0#} s a step" : "";
        EtaValue.Text = active && p.Remaining is { } left ? TrainingRuns.Duration(left) : s.State == TrainingState.Finished ? "Done" : "–";
        EtaSub.Text = p.Remaining is { } remaining && active ? $"done about {DateTime.Now + remaining:HH:mm}" : "";
        Chart.Show(p.LossPoints.ToList(), p.EvalPoints.ToList(), p.TotalSteps);

        var facts = new List<string>();
        if (p.Device is { Length: > 0 } device) facts.Add(device);
        if (p.Parameters > 0) facts.Add($"{p.Trained:N0} of {p.Parameters:N0} weights trained");
        if (p.Sequences > 0) facts.Add($"{p.Sequences:N0} training sequences" + (p.EvalSequences > 0 ? $", {p.EvalSequences:N0} held out" : ""));
        if (p.Checkpoints.Count > 0) facts.Add($"last checkpoint at step {p.Checkpoints[^1].Step:N0}");
        if (p.ReverseKl is { } kl)
        {
            facts.Add($"latest continuations: reverse KL to the teacher {TrainingRuns.Loss(kl)}" +
                      (p.RolloutMeanLength is { } length ? $", {length:N0} tokens on average" : "") +
                      (p.RolloutStopped is { } stopped ? $", {stopped * 100:0}% ended on their own" : ""));
        }
        DetailText.Text = string.Join(" · ", facts);
        NotesText.Text = string.Join(Environment.NewLine, p.Notes.TakeLast(3));
        NotesText.Visibility = p.Notes.Count > 0 ? Visibility.Visible : Visibility.Collapsed;

        MessageText.Text = s.Message ?? "";
        MessageText.Visibility = s.Message is { Length: > 0 } ? Visibility.Visible : Visibility.Collapsed;
        RunCommandLine.Text = s.CommandLine ?? "";
        RunCommandLine.Visibility = s.CommandLine is null ? Visibility.Collapsed : Visibility.Visible;
        if (s.Output.Count > 0)
        {
            OutputExpander.Visibility = Visibility.Visible;
        }
        if (s.State == TrainingState.Failed)
        {
            OutputExpander.IsExpanded = true;
        }

        // What can be done with a run that is not going is read from its folder, once per change of state.
        string key = $"{s.RunDirectory}|{s.State}|{s.Fetching}";
        if (key != _shownKey)
        {
            string? before = _shown?.Directory;
            _shownKey = key;
            _shown = !active && s.RunDirectory is { } dir ? TrainingRuns.Describe(dir, _ => false) : null;
            ResumeButton.Visibility = _shown is { CanResume: true } ? Visibility.Visible : Visibility.Collapsed;
            MakeModelPanel.Visibility = _shown is { CanExport: true } ? Visibility.Visible : Visibility.Collapsed;
            if (_shown is { CanExport: true } run)
            {
                MakeModelHelp.Text =
                    (run.HasBest
                        ? $"Writes a copy of the model with the weights that scored the best held-out loss{(run.BestEvalStep is { } step ? $" (step {step:N0})" : "")} baked in."
                        : $"Writes a copy of the model with the run's latest checkpoint (step {run.CheckpointStep:N0}) baked in.") +
                    (run.State == TrainingRunState.Finished ? "" : " The run is not finished: this makes a model from where it stands.");
                UpdateModelHelp.Text = run.Remote is { } link
                    ? $"Into {link.Container ?? "the model"} in {link.ServerName ?? "the server"}'s store, where models served from it are given the weights."
                    : $"Into {run.Container ?? "the model trained"} itself (not open in a server); the weights replaced are kept in the run's folder.";
                if (before != run.Directory || NewModelBox.Text.Trim().Length == 0)
                {
                    NewModelBox.Text = TrainingTools.SuggestModelFolder(run.Name);
                    MakeModelResult.Visibility = Visibility.Collapsed;
                }
            }
        }
    }

    // ── a model from the run ────────────────────────────────────────────────

    private void OnBrowseNewModelForm(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "An empty folder for the new model" };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            NewModelFormBox.Text = dlg.FolderName;
        }
    }

    private void OnBrowseNewModel(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "An empty folder for the new model" };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            NewModelBox.Text = dlg.FolderName;
        }
    }

    private async void OnUpdateModel(object sender, RoutedEventArgs e)
    {
        if (_shown is not { CanExport: true } run)
        {
            return;
        }
        if (Session.IsActive)
        {
            Tell("A run is training. Update the model once it has finished or been paused.");
            return;
        }
        UpdateModelButton.IsEnabled = MakeModelButton.IsEnabled = false;
        MakeModelResult.Visibility = Visibility.Visible;
        MakeModelResult.Text = "Writing the trained weights into the model…";
        try
        {
            var (_, summary) = await TrainingTools.UpdateModelAsync(run, AppendOutput);
            MakeModelResult.Text = summary;
        }
        finally
        {
            UpdateModelButton.IsEnabled = MakeModelButton.IsEnabled = true;
        }
    }

    private async void OnMakeModel(object sender, RoutedEventArgs e)
    {
        if (_shown is not { CanExport: true } run)
        {
            return;
        }
        string target = NewModelBox.Text.Trim();
        if (target.Length == 0)
        {
            Tell("Give the new model a folder.");
            return;
        }
        if (Session.IsActive)
        {
            Tell("A run is training. Make the model once it has finished or been paused.");
            return;
        }
        MakeModelButton.IsEnabled = false;
        MakeModelResult.Visibility = Visibility.Visible;
        MakeModelResult.Text = "Writing the new model: exporting the weights, copying the model and baking them in…";
        try
        {
            var (result, summary) = await TrainingTools.MakeModelAsync(run, target, AppendOutput);
            MakeModelResult.Text = summary;
            if (result.Ok)
            {
                await RescanModelsAsync();
            }
        }
        finally
        {
            MakeModelButton.IsEnabled = true;
        }
    }

    // ── runs on disk ────────────────────────────────────────────────────────

    private async void OnRefreshRuns(object sender, RoutedEventArgs e) => await RefreshRunsAsync();

    private void OnOpenRunsFolder(object sender, RoutedEventArgs e)
    {
        Do(() => Directory.CreateDirectory(TrainingTools.RunsFolder));
        OpenInShell(TrainingTools.RunsFolder);
    }

    private async void OnChangeRunsFolder(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "The folder training runs are kept in" };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        Saved.RunsFolder = dlg.FolderName;
        ReadForm();
        SuggestRunName();
        UpdateDerived();
        AppSettings.Current.Save();
        await RefreshRunsAsync();
    }

    private async Task RefreshRunsAsync()
    {
        string folder = TrainingTools.RunsFolder;
        var runs = await Task.Run(() => TrainingRuns.List(folder));
        if (!_lookedForLiveRun)
        {
            // A run left training when the app last closed (or started in a terminal) is followed again.
            _lookedForLiveRun = true;
            if (Session.RunDirectory is null && runs.FirstOrDefault(r => r.State == TrainingRunState.Running) is { } live)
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

    private FrameworkElement RunRow(TrainingRunInfo run)
    {
        bool onScreen = Session.RunDirectory is { } current && SamePath(current, run.Directory);
        var row = new DockPanel { Margin = new Thickness(0, 5, 0, 5) };
        void Add(string text, string tip, Action click, bool accent = false)
        {
            var button = new Button { Content = text, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center };
            if (accent)
            {
                button.Style = (Style)FindResource("AccentButtonStyle");
            }
            button.Click += (_, _) => click();
            DockPanel.SetDock(button, Dock.Right);
            row.Children.Add(button);
        }
        Add("Open folder", run.Directory, () => OpenInShell(run.Directory));
        if (!(onScreen && Session.IsActive))
        {
            if (run.Remote is { } remote)
            {
                Add("Fetch results", $"Download this run's results from {remote.ServerName ?? remote.Server} into its folder here",
                    async () =>
                    {
                        var (_, status) = await TrainingSession.FetchAsync(run.Directory, remote);
                        Tell(status);
                        await RefreshRunsAsync();
                    });
                if (run.State != TrainingRunState.Finished || !onScreen)
                {
                    Add(run.State == TrainingRunState.Finished ? "Show" : "Follow",
                        $"Ask {remote.ServerName ?? remote.Server} how this run stands, and follow it above if it is going",
                        () => ShowRun(() => Session.Show(run.Directory)));
                }
                if (run.CanResume)
                {
                    Add("Resume", $"Continue on {remote.ServerName ?? remote.Server} from its latest checkpoint", () => ResumeRun(run.Directory), accent: true);
                }
            }
            else if (run.State == TrainingRunState.Running)
            {
                Add("Follow", "Another process is training this run: show its progress here", () => ShowRun(() => Session.Attach(run.Directory)));
            }
            else
            {
                if (run.State != TrainingRunState.NotStarted && !onScreen)
                {
                    Add("Show", "Show this run's numbers and loss curve above" + (run.CanExport ? ", and make a model from it" : ""),
                        () => ShowRun(() => Session.Show(run.Directory)));
                }
                if (run.CanResume)
                {
                    Add("Resume", $"Continue from the checkpoint at step {run.CheckpointStep}", () => ResumeRun(run.Directory), accent: true);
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
                TrainingRunState.Running or TrainingRunState.Finished => "GoodBrush",
                TrainingRunState.Paused or TrainingRunState.Interrupted => "WarnBrush",
                _ => "IdleBrush",
            }),
        });
        title.Children.Add(new TextBlock { Text = run.Name, FontWeight = FontWeights.SemiBold });
        title.Children.Add(new TextBlock
        {
            Text = "  " + run.Summary + (onScreen ? " · shown above" : ""),
            Style = (Style)FindResource("Caption"), TextWrapping = TextWrapping.NoWrap, VerticalAlignment = VerticalAlignment.Center,
        });
        text.Children.Add(title);
        var facts = new List<string>();
        if (run.Container is { Length: > 0 } container) facts.Add(Path.GetFileName(container.TrimEnd('/', '\\')));
        if (run.DataFile is { Length: > 0 } data) facts.Add(Path.GetFileName(data) + (run.DataFiles.Count > 1 ? $" and {run.DataFiles.Count - 1} more" : ""));
        if (run.Started is { } started) facts.Add("started " + started.ToLocalTime().ToString("yyyy-MM-dd HH:mm"));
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
