using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using Amql.Gui.Services;
using Amql.Gui.Tokenizing;
using Amql.Gui.Training;
using Amql.Gui.Windows;
using Microsoft.Win32;
using Ellipse = System.Windows.Shapes.Ellipse;

namespace Amql.Gui.Pages;

/// <summary>
/// The tokenizer generator without the command line: a new model's tokenizer
/// before pre-training, or a change to a trained model's, as an
/// <c>amql-cli tokenizer generate</c> or <c>adapt</c> run that is followed live
/// (the curve over the vocabulary size, the estimates of the model it makes),
/// steered while it goes (control.json), and followed by what it calls for: the
/// tokenizer put into the model and pre-training, or the re-training stages and
/// Undo. Everything said about the run comes from <see cref="TokenizerSession"/>,
/// which the text UI shares.
/// </summary>
public partial class TokenizerPage : UserControl
{
    private readonly MainWindow _main;
    private bool _loading = true;
    private bool _settingName;
    private bool _scanned;
    private bool _wasActive;
    private bool _wasControllable;
    private bool _lookedForLiveRun;
    private bool _liveLoading;
    private string? _shownKey;
    private string? _levelSyncedFor;
    private TokenizerEstimate? _estimate;
    private int? _rollbackPick;
    private List<string> _fileLongest = new();
    private readonly ObservableCollection<StageRow> _stages = new();

    private static TokenizerSession Session => TokenizerTools.Session;
    private readonly Pipeline.StageBinding? _stage;

    /// <summary>The page's settings: a pipeline stage's when the page was opened for one, else the Tokenizer page's own.</summary>
    private TokenizerPageSettings Saved => _stage?.Stage.Tokenizer ?? TokenizerTools.Saved;

    /// <summary>Where runs are listed from and new runs go: the stage's folder for a stage, else the training runs' folder.</summary>
    private string RunsFolder => _stage?.RunsFolder ?? TokenizerTools.RunsFolder;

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
    private TokenizerSettings Form => Saved.Form;

    /// <summary>A row of the stages table.</summary>
    public sealed class StageRow
    {
        public string Level { get; set; } = "subwords";
        public string Until { get; set; } = "";
        public string MaxBytes { get; set; } = "";
    }

    public TokenizerPage(MainWindow main, Pipeline.StageBinding? stage = null)
    {
        _main = main;
        _stage = stage;
        InitializeComponent();
        WheelScrolling.Attach(PageScroll);
        BytesSwatch.Fill = TokenizerChart.BytesBrush;
        CostSwatch.Fill = TokenizerChart.CostBrush;
        ShareSwatch.Fill = TokenizerChart.ShareBrush;
        foreach (var level in TokenizerLevels.All)
        {
            LiveLevelBox.Items.Add(new ComboBoxItem { Content = TokenizerLevels.Title(level), Tag = level });
        }
        StageLevelColumn.ItemsSource = TokenizerLevels.All.Select(TokenizerLevels.Name).ToList();
        StagesGrid.ItemsSource = _stages;
        LoadForm();
        _loading = false;
        ReadForm();
        UpdateDerived();
        DescribeSelectedData();

        Session.Changed += OnSessionChanged;
        Session.OutputLine += AppendOutput;
        Chart.PointClicked += OnChartPoint;
        LiveTargetSlider.AddHandler(Thumb.DragCompletedEvent, new DragCompletedEventHandler((_, _) => SendSliderTarget()));
        LiveTargetSlider.PreviewMouseLeftButtonUp += (_, _) => SendSliderTarget();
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
        };
    }

    // ── form ⇄ settings ─────────────────────────────────────────────────────

    private static string Num(long v) => v.ToString(CultureInfo.InvariantCulture);

    private static string Num(double v) => TrainingArguments.Number(v);

    private void LoadForm()
    {
        var f = Form;
        NewModeRadio.IsChecked = f.Mode == TokenizerMode.New;
        AdjustModeRadio.IsChecked = f.Mode == TokenizerMode.Adjust;
        SelectModel(f.Container);
        FillDataList(f.DataList, 0);
        RunNameBox.Text = f.RunDirectory.Length > 0 ? Path.GetFileName(f.RunDirectory.TrimEnd('/', '\\')) : "";
        if (Saved.AutoName && (f.Container.Length > 0 || f.DataList.Count > 0))
        {
            RunNameBox.Text = TokenizerRuns.SuggestName(RunsFolder, f.Container, f.DataList.FirstOrDefault() ?? "");
        }
        Select(ChangeBox, f.Change.ToString());
        ChangeByBox.Text = Num(f.ChangeBy);
        PinListBox.Text = TokenizerText.JoinLines(f.Pin);
        BanListBox.Text = TokenizerText.JoinLines(f.Ban);
        Select(OutputChoiceBox, f.Output.ToString());
        NewModelFormBox.Text = f.NewModel;
        LevelSlider.Value = (int)f.Level;
        SweetSpotRadio.IsChecked = f.VocabAuto;
        NumberRadio.IsChecked = !f.VocabAuto;
        VocabBox.Text = Num(f.Vocab);
        Select(SplitBox, f.Split.ToString());
        SplitRegexBox.Text = f.SplitRegex;
        SplittersBox.Text = TokenizerText.JoinWords(f.Splitters);
        UserTokensBox.Text = TokenizerText.JoinLines(f.UserTokens);
        SampleBox.Text = Num(Math.Max(1, f.SampleBytes >> 20));
        MinVocabBox.Text = f.MinVocab is { } min ? Num(min) : "";
        MaxVocabBox.Text = Num(f.MaxVocab);
        MaxTokenBytesBox.Text = Num(f.MaxTokenBytes);
        MaxWordBytesBox.Text = Num(f.MaxWordBytes);
        MaxWordsBox.Text = Num(f.MaxWords);
        DigitGroupBox.Text = Num(f.DigitGroup);
        HardSplittersBox.Text = TokenizerText.JoinWords(f.HardSplitters);
        MinCountBox.Text = Num(f.MinCount);
        SupportBox.Text = Num(f.Support);
        Select(InitBox, f.Init);
        KeepRemovedCheck.IsChecked = f.KeepRemoved;
        DropDependentsCheck.IsChecked = f.DropDependents;
        MaxShareBox.Text = Num(f.MaxEmbeddingShare);
        TrainTokensBox.Text = f.TrainTokens is { } tt ? Num(tt) : "";
        EpochsBox.Text = Num(f.Epochs);
        PatienceBox.Text = f.Patience is { } p ? Num(p) : "";
        Select(NormalizerBox, f.Normalizer);
        ReservedBox.Text = Num(f.Reserved);
        ReportEveryBox.Text = Num(f.ReportEvery);
        NoChatTemplateCheck.IsChecked = f.NoChatTemplate;
        ApplyAtEndCheck.IsChecked = f.ApplyAtEnd;
        HiddenBox.Text = f.Hidden is { } hidden ? Num(hidden) : "";
        BodyParamsBox.Text = f.BodyParams is { } body ? Num(body) : "";
        LayersBox.Text = f.Layers is { } layers ? Num(layers) : "";
        ContextBox.Text = f.Context is { } context ? Num(context) : "";
        UntiedCheck.IsChecked = f.Untied;
        _stages.Clear();
        foreach (var stage in f.Stages)
        {
            _stages.Add(new StageRow { Level = TokenizerLevels.Name(stage.Level), Until = stage.UntilVocab, MaxBytes = stage.MaxTokenBytes is { } m ? Num(m) : "" });
        }
        ExtraArgsBox.Text = f.ExtraArguments;
    }

    private static void Select(ComboBox box, string tag) =>
        box.SelectedItem = box.Items.Cast<ComboBoxItem>().FirstOrDefault(i => i.Tag?.ToString() == tag) ?? box.Items[0];

    private static string TagOf(ComboBox box, string fallback) => (box.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? fallback;

    /// <summary>Reads the controls into the settings. A box that does not hold a number keeps the last good value and says so in <paramref name="problems"/>.</summary>
    private void ReadForm(List<string>? problems = null)
    {
        if (_stage is { Retired: true })
        {
            return;     // let go by the Pipeline page: the stage's settings are no longer this page's to write
        }
        var f = Form;
        long Whole(TextBox box, string label, long current, bool wanted = true)
        {
            if (long.TryParse(box.Text.Trim().Replace(",", ""), NumberStyles.Integer, CultureInfo.InvariantCulture, out long v))
            {
                return v;
            }
            if (wanted)
            {
                problems?.Add($"{label}: '{box.Text.Trim()}' is not a whole number.");
            }
            return current;
        }
        long? Optional(TextBox box, string label, long? current) =>
            box.Text.Trim().Length == 0 ? null : Whole(box, label, current ?? 0);

        f.Mode = AdjustModeRadio.IsChecked == true ? TokenizerMode.Adjust : TokenizerMode.New;
        f.Container = TagOf(ModelBox, "");
        f.DataFiles = DataList.Items.Cast<ListBoxItem>().Select(i => (string)i.Tag).ToList();
        string name = RunNameBox.Text.Trim();
        if (name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
        {
            problems?.Add("The run name is a folder name: it cannot hold \\ / : * ? \" < > |.");
            f.RunDirectory = "";
        }
        else
        {
            f.RunDirectory = name.Length == 0 ? "" : Path.Combine(RunsFolder, name);
        }
        f.Change = Enum.TryParse<TokenizerChangeKind>(TagOf(ChangeBox, "Grow"), out var change) ? change : TokenizerChangeKind.Grow;
        f.ChangeBy = (int)Whole(ChangeByBox, "Size", f.ChangeBy, f.Mode == TokenizerMode.Adjust && f.Change is TokenizerChangeKind.Grow or TokenizerChangeKind.Shrink or TokenizerChangeKind.ToSize);
        f.Pin = TokenizerText.Lines(PinListBox.Text);
        f.Ban = TokenizerText.Lines(BanListBox.Text);
        f.Output = Enum.TryParse<TokenizerOutput>(TagOf(OutputChoiceBox, "InPlace"), out var output) ? output : TokenizerOutput.InPlace;
        f.NewModel = NewModelFormBox.Text.Trim();
        f.Level = (TokenizerLevel)(int)Math.Round(LevelSlider.Value);
        f.VocabAuto = NumberRadio.IsChecked != true;
        f.Vocab = (int)Whole(VocabBox, "Tokens", f.Vocab, !f.VocabAuto && f.Mode == TokenizerMode.New);
        f.Split = Enum.TryParse<TokenizerSplit>(TagOf(SplitBox, "Modern"), out var split) ? split : TokenizerSplit.Modern;
        f.SplitRegex = SplitRegexBox.Text;
        f.Splitters = TokenizerText.Words(SplittersBox.Text);
        f.UserTokens = TokenizerText.Lines(UserTokensBox.Text);
        f.SampleBytes = Math.Max(1, Whole(SampleBox, "Sample (MB)", Math.Max(1, f.SampleBytes >> 20))) << 20;
        f.MinVocab = (int?)Optional(MinVocabBox, "Smallest size", f.MinVocab);
        f.MaxVocab = (int)Whole(MaxVocabBox, "Largest size", f.MaxVocab);
        f.MaxTokenBytes = (int)Whole(MaxTokenBytesBox, "Longest subword", f.MaxTokenBytes);
        f.MaxWordBytes = (int)Whole(MaxWordBytesBox, "Longest word", f.MaxWordBytes);
        f.MaxWords = (int)Whole(MaxWordsBox, "Pieces a phrase", f.MaxWords);
        f.DigitGroup = (int)Whole(DigitGroupBox, "Digit group", f.DigitGroup);
        f.HardSplitters = TokenizerText.Words(HardSplittersBox.Text);
        f.MinCount = (int)Whole(MinCountBox, "Least count", f.MinCount);
        if (TokenizerText.ParseCount(SupportBox.Text) is { } support)
        {
            f.Support = support;
        }
        else
        {
            problems?.Add($"Support: '{SupportBox.Text.Trim()}' is not a count (100, 2k, 1.5M).");
        }
        f.Init = TagOf(InitBox, "mean");
        f.KeepRemoved = KeepRemovedCheck.IsChecked == true;
        f.DropDependents = DropDependentsCheck.IsChecked == true;
        if (double.TryParse(MaxShareBox.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double share))
        {
            f.MaxEmbeddingShare = share;
        }
        else
        {
            problems?.Add($"Largest embedding share: '{MaxShareBox.Text.Trim()}' is not a number (write 0.3 for 30%).");
        }
        f.TrainTokens = Optional(TrainTokensBox, "Training tokens", f.TrainTokens);
        if (double.TryParse(EpochsBox.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double epochs) && epochs > 0)
        {
            f.Epochs = epochs;
        }
        else
        {
            problems?.Add($"Epochs: '{EpochsBox.Text.Trim()}' is not a number above 0 (1, 2.5).");
        }
        f.Patience = (int?)Optional(PatienceBox, "Patience", f.Patience);
        f.Normalizer = TagOf(NormalizerBox, "nfc");
        f.Reserved = (int)Whole(ReservedBox, "Reserved slots", f.Reserved);
        f.ReportEvery = (int)Whole(ReportEveryBox, "Point every", f.ReportEvery);
        f.NoChatTemplate = NoChatTemplateCheck.IsChecked == true;
        f.ApplyAtEnd = ApplyAtEndCheck.IsChecked == true;
        f.Hidden = (int?)Optional(HiddenBox, "Hidden size", f.Hidden);
        f.BodyParams = Optional(BodyParamsBox, "Other weights", f.BodyParams);
        f.Layers = (int?)Optional(LayersBox, "Layers", f.Layers);
        f.Context = (int?)Optional(ContextBox, "Context", f.Context);
        f.Untied = UntiedCheck.IsChecked == true;
        var stages = new List<TokenizerStage>();
        foreach (var row in _stages)
        {
            string spec = row.Level + ":" + row.Until.Trim() + (row.MaxBytes.Trim().Length > 0 ? ":" + row.MaxBytes.Trim() : "");
            if (TokenizerStage.Parse(spec.TrimEnd(':')) is { } stage)
            {
                stages.Add(stage);
            }
            else
            {
                problems?.Add($"The stage '{spec.TrimEnd(':')}' is not one: a level, a size (or auto, or empty) and a longest token in bytes (or empty).");
            }
        }
        f.Stages = stages;
        f.ExtraArguments = ExtraArgsBox.Text.Trim();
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

    private void OnModeChanged(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        ReadForm();
        _estimate = null;
        UpdateDerived();
        RefreshRun();
        SaveSettings();
    }

    private void OnLevelChanged(object sender, RoutedPropertyChangedEventArgs<double> e) => OnSettingChanged(sender, e);

    private void OnStageEdited(object? sender, DataGridCellEditEndingEventArgs e) =>
        Dispatcher.BeginInvoke(() => OnSettingChanged(this, new RoutedEventArgs()), System.Windows.Threading.DispatcherPriority.Background);

    private void OnAddStage(object sender, RoutedEventArgs e)
    {
        string level = _stages.Count == 0 ? "characters" : TokenizerLevels.Name((TokenizerLevel)Math.Min(4, (int)(TokenizerLevels.Parse(_stages[^1].Level) ?? TokenizerLevel.Words) + 1));
        _stages.Add(new StageRow { Level = level });
        OnSettingChanged(sender, e);
    }

    private void OnRemoveStage(object sender, RoutedEventArgs e)
    {
        if (StagesGrid.SelectedItem is StageRow row)
        {
            _stages.Remove(row);
        }
        else if (_stages.Count > 0)
        {
            _stages.RemoveAt(_stages.Count - 1);
        }
        OnSettingChanged(sender, e);
    }

    /// <summary>What follows from the settings: which parts apply, the help, the run's folder, the command line.</summary>
    private void UpdateDerived()
    {
        var f = Form;
        bool adjust = f.Mode == TokenizerMode.Adjust;
        bool hasModel = f.Container.Length > 0;
        // An adjustment starts at the model's own level (it is kept unless changed here).
        if (adjust && f.Container != _levelSyncedFor)
        {
            _levelSyncedFor = f.Container;
            if (TokenizerModelSpec.Level(f.Container) is { } modelLevel && modelLevel != f.Level)
            {
                LevelSlider.Value = (int)modelLevel;
                return;     // the slider's change runs this again
            }
        }
        ModeHelp.Text = adjust
            ? "For a trained model: its tokenizer is the starting point (its merges are kept as the first merges), the change is made, and the model's embedding and head are re-calculated to match: tokens it had keep their rows, new tokens start from the mean of the rows of their pieces. The page then says what to re-train."
            : "For a new, untrained model (made with create-model, or New empty model… below): a tokenizer from the data, from bytes up to several words a token. The model is optional; with it, the estimates are for its real size.";
        StartText.Text = adjust ? "Adjust" : "Generate";
        AdjustCard.Visibility = adjust ? Visibility.Visible : Visibility.Collapsed;
        SizeRow.Visibility = adjust ? Visibility.Collapsed : Visibility.Visible;
        SizeHelp.Visibility = SizeRow.Visibility;
        ModelLabel.Text = adjust ? "Trained model" : "Model (optional)";
        NewModelButton.Visibility = adjust ? Visibility.Collapsed : Visibility.Visible;
        ModelInfo.Text = adjust
            ? "The model whose tokenizer changes. It must not be open in a server while the change is written."
            : hasModel
                ? "The estimates use this model's size, and Put it in the model writes the tokenizer into it when the run is done."
                : "None: the model's size for the estimates is taken from Advanced (hidden size, other weights), or left out.";
        ChangeByBox.IsEnabled = f.Change is TokenizerChangeKind.Grow or TokenizerChangeKind.Shrink or TokenizerChangeKind.ToSize;
        ChangeHelp.Text = f.Change switch
        {
            TokenizerChangeKind.Grow => "More merges made on the data, after the model's own: new tokens get new ids at the end; no existing id moves.",
            TokenizerChangeKind.Shrink => "The latest merges are taken off: their tokens are dropped and the text they covered is written with the tokens they were built from.",
            TokenizerChangeKind.ToSize => "Grows or shrinks to this many tokens.",
            TokenizerChangeKind.SweetSpot => "Grows or shrinks to the sweet spot for this model on this data.",
            _ => "The size stays: the level, the limits, tokens to add or remove and new data change which merges there are.",
        };
        NewModelFormPanel.Visibility = adjust && f.Output == TokenizerOutput.NewModel ? Visibility.Visible : Visibility.Collapsed;
        LevelHelp.Text = TokenizerLevels.Title(f.Level) + ": " + TokenizerLevels.Describe(f.Level, f);
        VocabBox.IsEnabled = !f.VocabAuto;
        SplitRegexBox.Visibility = f.Split == TokenizerSplit.Custom ? Visibility.Visible : Visibility.Collapsed;
        SplitHelp.Text = f.Split switch
        {
            TokenizerSplit.Whitespace => "Pieces are cut at white space only: punctuation stays with the word beside it.",
            TokenizerSplit.None => "No split: a token may span anything but a hard splitter. Use with care below the phrases level.",
            TokenizerSplit.Custom => "Each match of the regular expression is a piece.",
            _ => $"The modern norm: contractions, runs of letters, digits in groups of up to {f.DigitGroup}, punctuation, and runs of white space, with a leading space joined to the word after it.",
        };
        RefreshSystemTokens();
        NoModelPanel.Visibility = hasModel ? Visibility.Collapsed : Visibility.Visible;
        ApplyAtEndCheck.Visibility = !adjust && hasModel ? Visibility.Visible : Visibility.Collapsed;
        RunPathText.Text = f.RunDirectory.Length == 0
            ? "The run's folder holds its log, its saved merges and the tokenizer it writes."
            : TokenizerRuns.IsRun(f.RunDirectory)
                ? $"{f.RunDirectory} already holds a tokenizer run. Show it from the list of runs, or give this one another name."
                : $"The log, the saved merges and the tokenizer go in {f.RunDirectory}";
        var shown = f.Clone();
        if (shown.Container.Length == 0 && adjust) shown.Container = "<model>";
        if (shown.DataList.Count == 0) shown.DataFiles = new List<string> { "<data>" };
        if (shown.RunDirectory.Length == 0) shown.RunDirectory = "<run folder>";
        CommandLineText.Text = TokenizerArguments.CommandLine(TokenizerArguments.Start(shown));
    }

    private void OnCopyCommandLine(object sender, RoutedEventArgs e) => Clipboard.SetText(CommandLineText.Text);

    // ── model ───────────────────────────────────────────────────────────────

    private void SelectModel(string path)
    {
        if (ModelBox.Items.Count == 0 || ((ComboBoxItem)ModelBox.Items[0]).Tag as string != "")
        {
            ModelBox.Items.Insert(0, new ComboBoxItem { Content = "(none)", Tag = "" });
        }
        var item = ModelBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => SamePath((string)i.Tag, path));
        if (item is null && path.Length > 0)
        {
            item = new ComboBoxItem { Content = Path.GetFileName(path.TrimEnd('/', '\\')), Tag = path, ToolTip = path };
            ModelBox.Items.Add(item);
        }
        ModelBox.SelectedItem = item ?? ModelBox.Items[0];
    }

    private static bool SamePath(string a, string b) =>
        string.Equals(a.TrimEnd('/', '\\'), b.TrimEnd('/', '\\'), StringComparison.OrdinalIgnoreCase);

    private async void OnRescanModels(object sender, RoutedEventArgs e) => await RescanModelsAsync();

    private async Task RescanModelsAsync()
    {
        var found = await ModelLibrary.ScanAsync(AppSettings.Current);
        bool was = _loading;
        _loading = true;
        ModelBox.Items.Clear();
        ModelBox.Items.Add(new ComboBoxItem { Content = "(none)", Tag = "" });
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
            Tell("That folder is not a container (it has no index.json). New empty model… makes one.");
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
        SuggestRunName();
        UpdateDerived();
        SaveSettings();
    }

    private void OnNewEmptyModel(object sender, RoutedEventArgs e) => _main.OpenCommand("create-model");

    // ── data and run name ───────────────────────────────────────────────────

    private const string DataFilter = "Text data (*.txt;*.jsonl;*.json;*.parquet;*.md)|*.txt;*.jsonl;*.json;*.parquet;*.md|All files (*.*)|*.*";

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
        if (_loading)
        {
            return;
        }
        ReadForm();
        SuggestRunName();
        UpdateDerived();
        SaveSettings();
        DescribeSelectedData();
    }

    private void OnBrowseData(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Title = "Data for the tokenizer", Filter = DataFilter, Multiselect = true };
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
        var dlg = new Dialogs.HfDatasetDialog("to make the tokenizer from") { Owner = Window.GetWindow(this) };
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

    private void OnDataSelected(object sender, SelectionChangedEventArgs e) => DescribeSelectedData();

    private async void DescribeSelectedData()
    {
        string path = (DataList.SelectedItem as ListBoxItem)?.Tag as string ?? "";
        if (path.Length == 0)
        {
            DataInfo.Visibility = Visibility.Collapsed;
            return;
        }
        string text = await Task.Run(() => TrainingData.Describe(path));
        if (((DataList.SelectedItem as ListBoxItem)?.Tag as string) == path)
        {
            DataInfo.Text = (DataList.Items.Count > 1 ? Path.GetFileName(path) + ": " : "") + text;
            DataInfo.Visibility = Visibility.Visible;
        }
    }

    private void SuggestRunName()
    {
        if (!Saved.AutoName || (Form.Container.Length == 0 && Form.DataList.Count == 0))
        {
            return;
        }
        _settingName = true;
        RunNameBox.Text = TokenizerRuns.SuggestName(RunsFolder, Form.Container, Form.DataList.FirstOrDefault() ?? "");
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

    private void OnBrowseNewModel(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "An empty folder for the new model" };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            NewModelFormBox.Text = dlg.FolderName;
        }
    }

    // ── estimate ────────────────────────────────────────────────────────────

    private async void OnEstimate(object sender, RoutedEventArgs e)
    {
        var problems = new List<string>();
        ReadForm(problems);
        problems.AddRange(TokenizerArguments.Problems(Form, estimate: true));
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems.Distinct()));
            return;
        }
        EstimateButton.IsEnabled = false;
        EstimateText.Text = $"Estimating on {Form.SampleBytes >> 20} MB of the data: {TokenizerArguments.CommandLine(TokenizerArguments.Estimate(Form))}";
        try
        {
            var (result, estimate) = await TokenizerCommands.EstimateAsync(TokenizerTools.Host, Form.Clone());
            if (estimate is null)
            {
                EstimateText.Text = result.Ok
                    ? "The estimate printed no curve this page can read:" + Environment.NewLine + Shorten(result.StandardOutput, 600)
                    : $"amql-cli tokenizer estimate ended with exit code {result.ExitCode?.ToString(CultureInfo.InvariantCulture) ?? "?"}:" + Environment.NewLine + Shorten(result.Text, 1200);
                return;
            }
            _estimate = estimate;
            EstimateText.Text = estimate.Summary() + ". The curve is drawn above.";
            RefreshRun();
            PageScroll.ScrollToTop();
        }
        finally
        {
            EstimateButton.IsEnabled = true;
        }
    }

    private static string Shorten(string text, int max) => text.Length <= max ? text : text[..max] + "…";

    // ── start, pause, resume, stop ──────────────────────────────────────────

    private void Tell(string message, MessageBoxImage image = MessageBoxImage.Information) =>
        MessageBox.Show(Window.GetWindow(this), message, "Tokenizer", MessageBoxButton.OK, image);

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
        problems.AddRange(TokenizerArguments.Problems(Form));
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems.Distinct()));
            return;
        }
        if (Form.Mode == TokenizerMode.Adjust && Form.Output == TokenizerOutput.InPlace)
        {
            var answer = MessageBox.Show(Window.GetWindow(this),
                $"Adjust {Form.Container} in place?{Environment.NewLine}{Environment.NewLine}When the run finishes, {TokenizerRemapText.Rewritten(Form.Container, fresh: false)}" +
                $"{Environment.NewLine}{Environment.NewLine}Check first says what would be refused or left stale, without writing anything.",
                "Adjust in place", MessageBoxButton.OKCancel, MessageBoxImage.Question, MessageBoxResult.OK);
            if (answer != MessageBoxResult.OK)
            {
                return;
            }
        }
        OutputBox.Clear();
        Do(() =>
        {
            Saved.Remember(Form);
            SaveSettings();
            Session.Start(Form.Clone());
        });
        PageScroll.ScrollToTop();
    }

    private void OnPause(object sender, RoutedEventArgs e) => Do(() => Session.SetPaused(Session.State != TokenizerSessionState.Paused));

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
        Do(() => Session.Resume(directory, Saved.Find(directory)));
        PageScroll.ScrollToTop();
    }

    private void OnKill(object sender, RoutedEventArgs e)
    {
        if (!Session.CanKill)
        {
            return;
        }
        var answer = MessageBox.Show(Window.GetWindow(this),
            "End the process now, without writing the tokenizer?" + Environment.NewLine + Environment.NewLine +
            "The merges so far stay in the run folder, and Resume continues from them. Stop here and Stop at the best so far, under Live adjustments, finish properly and write the tokenizer.",
            "Stop the run", MessageBoxButton.YesNo, MessageBoxImage.Warning, MessageBoxResult.No);
        if (answer == MessageBoxResult.Yes)
        {
            Session.Kill();
        }
    }

    // ── live adjustments ────────────────────────────────────────────────────

    private void Send(TokenizerControlRequest request) => Do(() => Session.Send(request));

    private int SliderMin => Form.MinVocab ?? 256;

    private int SliderMax => Form.MaxVocab;

    private void OnLiveSliderMoved(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (_liveLoading)
        {
            return;
        }
        LiveTargetBox.Text = Num(TokenizerText.SliderToVocab(LiveTargetSlider.Value, SliderMin, SliderMax));
    }

    private int? _lastSliderSent;

    private void SendSliderTarget()
    {
        if (!Session.CanControl)
        {
            return;
        }
        int vocab = TokenizerText.SliderToVocab(LiveTargetSlider.Value, SliderMin, SliderMax);
        if (vocab == _lastSliderSent)
        {
            return;
        }
        _lastSliderSent = vocab;
        LiveAutoCheck.IsChecked = false;
        Send(new TokenizerControlRequest { Vocab = Num(vocab) });
    }

    private void OnLiveSetTarget(object sender, RoutedEventArgs e)
    {
        if (!int.TryParse(LiveTargetBox.Text.Trim().Replace(",", ""), NumberStyles.Integer, CultureInfo.InvariantCulture, out int vocab) || vocab < 256)
        {
            Tell("The target size is a whole number of tokens, 256 or more.");
            return;
        }
        LiveAutoCheck.IsChecked = false;
        SetSlider(vocab);
        Send(new TokenizerControlRequest { Vocab = Num(vocab) });
    }

    private void OnLiveAuto(object sender, RoutedEventArgs e)
    {
        if (LiveAutoCheck.IsChecked == true)
        {
            Send(new TokenizerControlRequest { Vocab = "auto" });
        }
        else
        {
            OnLiveSetTarget(sender, e);
        }
    }

    private void OnLiveLevel(object sender, SelectionChangedEventArgs e)
    {
        if (_liveLoading || !Session.CanControl || LiveLevelBox.SelectedItem is not ComboBoxItem { Tag: TokenizerLevel level })
        {
            return;
        }
        Send(new TokenizerControlRequest { Level = level });
    }

    private void OnLiveLimits(object sender, RoutedEventArgs e)
    {
        var r = new TokenizerControlRequest();
        var problems = new List<string>();
        int? Whole(TextBox box, string label)
        {
            if (box.Text.Trim().Length == 0) return null;
            if (int.TryParse(box.Text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v >= 0) return v;
            problems.Add($"{label}: '{box.Text.Trim()}' is not a whole number.");
            return null;
        }
        r.MaxTokenBytes = Whole(LiveMaxTokenBytes, "Token bytes");
        r.MaxWordBytes = Whole(LiveMaxWordBytes, "Word bytes");
        r.MaxWords = Whole(LiveMaxWords, "Words");
        r.Support = Whole(LiveSupport, "Support");
        if (LiveShare.Text.Trim().Length > 0)
        {
            if (double.TryParse(LiveShare.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double share) && share is > 0 and <= 1) r.MaxEmbeddingShare = share;
            else problems.Add($"Embedding share: '{LiveShare.Text.Trim()}' is not a number above 0 and at most 1.");
        }
        // Only what differs from what the run was last given.
        var sent = _liveSent;
        if (r.MaxTokenBytes == sent.MaxTokenBytes) r.MaxTokenBytes = null;
        if (r.MaxWordBytes == sent.MaxWordBytes) r.MaxWordBytes = null;
        if (r.MaxWords == sent.MaxWords) r.MaxWords = null;
        if (r.Support == sent.Support) r.Support = null;
        if (r.MaxEmbeddingShare == sent.MaxEmbeddingShare) r.MaxEmbeddingShare = null;
        if (problems.Count > 0)
        {
            Tell(string.Join(Environment.NewLine, problems));
            return;
        }
        if (r.IsEmpty)
        {
            Tell("The limits are as the run has them already.");
            return;
        }
        _liveSent = _liveSent.Merge(r);
        Send(r);
    }

    private TokenizerControlRequest _liveSent = new();

    private void OnStopHere(object sender, RoutedEventArgs e) => Send(new TokenizerControlRequest { Stop = "here" });

    private void OnStopBest(object sender, RoutedEventArgs e) => Send(new TokenizerControlRequest { Stop = "best" });

    private void OnSnapshot(object sender, RoutedEventArgs e) => Send(new TokenizerControlRequest { Snapshot = true });

    private void OnChartPoint(int vocab)
    {
        if (!Session.CanControl)
        {
            return;
        }
        RollbackBox.Text = Num(vocab);
    }

    private void OnRollbackTyped(object sender, TextChangedEventArgs e)
    {
        _rollbackPick = int.TryParse(RollbackBox.Text.Trim().Replace(",", ""), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : null;
        RefreshChart();
    }

    private void OnRollback(object sender, RoutedEventArgs e)
    {
        if (_rollbackPick is not { } vocab || vocab < 256)
        {
            Tell("Give the size to roll back to (click a point on the chart).");
            return;
        }
        var answer = MessageBox.Show(Window.GetWindow(this),
            $"Roll back to {vocab:N0} tokens? The merges past it are removed, and the run continues from there with the settings it has now.",
            "Roll back", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.Yes);
        if (answer == MessageBoxResult.Yes)
        {
            Send(new TokenizerControlRequest { Rollback = vocab });
        }
    }

    private void OnBan(object sender, RoutedEventArgs e)
    {
        if (BanBox.Text.Length > 0)
        {
            Send(new TokenizerControlRequest { Ban = { BanBox.Text } });
            BanBox.Clear();
        }
    }

    private void OnPin(object sender, RoutedEventArgs e)
    {
        if (PinBox.Text.Length > 0)
        {
            Send(new TokenizerControlRequest { Pin = { PinBox.Text } });
            PinBox.Clear();
        }
    }

    private void SetSlider(int vocab)
    {
        _liveLoading = true;
        LiveTargetSlider.Value = TokenizerText.VocabToSlider(vocab, SliderMin, SliderMax);
        _liveLoading = false;
    }

    /// <summary>The live controls start from the settings the run was started with.</summary>
    private void LoadLiveControls()
    {
        var f = Form;
        _liveLoading = true;
        LiveAutoCheck.IsChecked = f.Mode == TokenizerMode.New ? f.VocabAuto : f.Change == TokenizerChangeKind.SweetSpot;
        int target = Session.Progress.Latest?.Vocab is { } v && f.VocabAuto ? v : f.Vocab;
        LiveTargetBox.Text = Num(target);
        LiveTargetSlider.Value = TokenizerText.VocabToSlider(target, SliderMin, SliderMax);
        LiveLevelBox.SelectedItem = LiveLevelBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (TokenizerLevel)i.Tag == f.Level);
        LiveMaxTokenBytes.Text = Num(f.MaxTokenBytes);
        LiveMaxWordBytes.Text = Num(f.MaxWordBytes);
        LiveMaxWords.Text = Num(f.MaxWords);
        LiveSupport.Text = Num(f.Support);
        LiveShare.Text = Num(f.MaxEmbeddingShare);
        _liveSent = new TokenizerControlRequest
        {
            MaxTokenBytes = f.MaxTokenBytes, MaxWordBytes = f.MaxWordBytes, MaxWords = f.MaxWords, Support = (int)Math.Min(int.MaxValue, f.Support), MaxEmbeddingShare = f.MaxEmbeddingShare,
        };
        _lastSliderSent = null;
        RollbackBox.Clear();
        _liveLoading = false;
    }

    // ── the run on screen ───────────────────────────────────────────────────

    private void OnSessionChanged()
    {
        bool active = Session.IsActive;
        bool controllable = Session.CanControl;
        if (controllable && !_wasControllable)
        {
            LoadLiveControls();
        }
        _wasControllable = controllable;
        if (active && !_wasActive)
        {
            _fileLongest.Clear();
            _ = RefreshRunsAsync();
        }
        else if (_wasActive && !active)
        {
            SuggestRunName();
            UpdateDerived();
            _ = RefreshRunsAsync();
        }
        _wasActive = active;
        RefreshRun();
    }

    private void AppendOutput(string line)
    {
        OutputBox.AppendText(line + Environment.NewLine);
        OutputBox.ScrollToEnd();
        OutputExpander.Visibility = Visibility.Visible;
    }

    /// <summary>The curve on screen: the run's when it has points, else the estimate's.</summary>
    private (IReadOnlyList<TokenizerPoint> Points, bool FromRun) Curve()
    {
        var p = Session.Progress;
        if (Session.RunDirectory is not null && p.Points.Count > 0)
        {
            return (p.Points, true);
        }
        return (_estimate?.Points ?? (IReadOnlyList<TokenizerPoint>)Array.Empty<TokenizerPoint>(), false);
    }

    private void RefreshChart()
    {
        var (points, fromRun) = Curve();
        var p = Session.Progress;
        double shareLimit = fromRun ? p.MaxEmbeddingShare : _estimate?.MaxEmbeddingShare ?? Form.MaxEmbeddingShare;
        int? target = !fromRun ? null
            : Session.Control?.Entries.LastOrDefault(e => e.Answer?.Applied.Contains("vocab") == true)?.Request?.Vocab is { } applied
              && int.TryParse(applied, NumberStyles.Integer, CultureInfo.InvariantCulture, out int t) ? t
            : Form.Mode == TokenizerMode.New && !Form.VocabAuto ? Form.Vocab : null;
        Chart.Show(points, new TokenizerChart.Marks
        {
            CostMinimum = TokenizerCurve.CostMinimum(points)?.Vocab,
            SupportBound = TokenizerCurve.SupportBound(points),
            ShareBound = TokenizerCurve.ShareBound(points, shareLimit),
            Best = fromRun ? (p.SweetSpot ?? p.Best)?.Vocab : _estimate?.SweetSpot?.Vocab,
            Target = target,
            Rollback = fromRun && Session.CanControl ? _rollbackPick : null,
        });
    }

    private void RefreshRun()
    {
        var s = Session;
        var p = s.Progress;
        bool active = s.IsActive;
        bool shown = s.RunDirectory is not null;

        StatusText.Text = shown ? s.Describe() : _estimate is not null ? "Estimate" : "No run yet";
        StatusDot.Fill = (Brush)FindResource(s.State switch
        {
            TokenizerSessionState.Running or TokenizerSessionState.Finished => "GoodBrush",
            TokenizerSessionState.Starting or TokenizerSessionState.Paused or TokenizerSessionState.Stopping or TokenizerSessionState.Stopped => "WarnBrush",
            TokenizerSessionState.Failed => "BadBrush",
            _ => "IdleBrush",
        });
        RunFolderText.Text = s.RunDirectory ?? "";
        RunFolderText.ToolTip = s.RunDirectory;
        RunProgress.Visibility = s.State is TokenizerSessionState.Starting or TokenizerSessionState.Stopping || (active && p.End == TokenizerEnd.Finished)
            ? Visibility.Visible : Visibility.Collapsed;

        var (points, fromRun) = Curve();
        IdleHint.Visibility = shown || points.Count > 0 ? Visibility.Collapsed : Visibility.Visible;
        CurvePanel.Visibility = points.Count > 0 || (shown && (p.Started || active)) ? Visibility.Visible : Visibility.Collapsed;

        StartButton.Visibility = active ? Visibility.Collapsed : Visibility.Visible;
        PauseButton.Visibility = s.CanControl ? Visibility.Visible : Visibility.Collapsed;
        bool paused = s.State == TokenizerSessionState.Paused;
        PauseText.Text = paused ? "Continue" : "Pause";
        PauseIcon.Text = paused ? "" : "";
        LivePauseButton.Content = paused ? "Continue" : "Pause";
        KillButton.Visibility = s.CanKill ? Visibility.Visible : Visibility.Collapsed;
        SettingsPanel.IsEnabled = !active;
        EstimateButton.IsEnabled = !active;

        ShowTiles(points, fromRun);
        RefreshChart();
        CurveSource.Text = fromRun
            ? ""
            : _estimate is not null
                ? $"Estimated on a sample of the data ({TokenizerFormat.Bytes(Form.SampleBytes)}); no files were written. {_estimate.Summary()}."
                : "";

        var facts = new List<string>();
        if (fromRun)
        {
            if (p.StageLevel is { } level) facts.Add($"stage {(p.StageIndex ?? 0) + 1}: {level}" + (p.StageUntil is { Length: > 0 } u ? $" until {u}" : ""));
            if (p.Corpus is { } corpus) facts.Add($"{TokenizerFormat.Bytes(corpus.Bytes)} of text in {Math.Max(corpus.FileCount, corpus.Files.Count)} file{(Math.Max(corpus.FileCount, corpus.Files.Count) == 1 ? "" : "s")}, {corpus.DistinctPieces:N0} distinct pieces");
            if (p.Latest?.MergesPerSecond is { } mps) facts.Add($"{mps:N0} merges a second");
            if (p.Latest?.EtaSeconds is { } eta && active) facts.Add($"{TrainingRuns.Duration(TimeSpan.FromSeconds(eta))} left");
            if (p.ResumedFrom is { } resumed) facts.Add($"resumed from {resumed}");
            if (p.SweetSpot is { } spot) facts.Add($"sweet spot {spot.Vocab:N0} ({TokenizerFormat.Bound(spot.BoundBy)})");
        }
        DetailText.Text = string.Join(" · ", facts);

        var newest = fromRun ? p.Newest.Take(16).ToList() : new List<string>();
        NewestText.Text = newest.Count == 0 ? "–" : string.Join("   ", newest.Select(TokenizerFormat.Visible));
        if (!active && s.State == TokenizerSessionState.Finished && _fileLongest.Count == 0 && s.RunDirectory is { } runDir)
        {
            _fileLongest = TokenizerFiles.Longest(Path.Combine(runDir, TokenizerRuns.TokenizerFile), 12);
        }
        var longest = _fileLongest.Count > 0 ? _fileLongest : fromRun ? p.Longest.ToList() : new List<string>();
        LongestText.Text = longest.Count == 0 ? "–" : string.Join("   ", longest.Select(TokenizerFormat.Visible));
        NotesText.Text = string.Join(Environment.NewLine, p.Notes.TakeLast(3));
        NotesText.Visibility = fromRun && p.Notes.Count > 0 ? Visibility.Visible : Visibility.Collapsed;

        LivePanel.Visibility = s.CanControl ? Visibility.Visible : Visibility.Collapsed;
        if (s.Control is { } control)
        {
            var lines = control.Entries.TakeLast(6).Select(e => (e.Refused ? "✗ " : e.Answer is null ? "… " : "✓ ") + e.Summary).ToList();
            if (control.QueuedDescription is { } queued)
            {
                lines.Add("… waiting to send: " + queued);
            }
            AnswersText.Text = string.Join(Environment.NewLine, lines);
        }
        else
        {
            AnswersText.Text = "";
        }

        MessageText.Text = s.Message ?? "";
        MessageText.Visibility = s.Message is { Length: > 0 } ? Visibility.Visible : Visibility.Collapsed;
        RunCommandLine.Text = s.CommandLine ?? "";
        RunCommandLine.Visibility = s.CommandLine is null ? Visibility.Collapsed : Visibility.Visible;
        if (s.Output.Count > 0)
        {
            OutputExpander.Visibility = Visibility.Visible;
        }
        if (s.State == TokenizerSessionState.Failed)
        {
            OutputExpander.IsExpanded = true;
        }

        string key = $"{s.RunDirectory}|{s.State}";
        if (key != _shownKey)
        {
            _shownKey = key;
            ShowFinished();
        }
    }


    /// <summary>The tiles: the latest point of a run, or the sweet spot of an estimate.</summary>
    private void ShowTiles(IReadOnlyList<TokenizerPoint> points, bool fromRun)
    {
        var p = Session.Progress;
        TokenizerPoint? at = fromRun ? p.Latest
            : _estimate?.SweetSpot is { } spot ? points.LastOrDefault(x => x.Vocab <= spot.Vocab) ?? points.LastOrDefault()
            : points.LastOrDefault();
        var corpus = fromRun ? p.Corpus : _estimate?.Corpus;
        var model = fromRun ? p.Model : _estimate?.Model;
        var best = fromRun ? p.SweetSpot ?? p.Best : _estimate?.SweetSpot;
        string Dash(string? text) => text ?? "–";

        VocabValue.Text = Dash(at is null ? null : at.Vocab.ToString("N0", CultureInfo.CurrentCulture));
        VocabSub.Text = best is { } b ? $"best {b.Vocab:N0}" + (b.BoundBy is { Length: > 0 } by ? $" ({TokenizerFormat.Bound(by)})" : "") : fromRun ? "" : "at the sweet spot";
        BytesValue.Text = Dash(at?.BytesPerToken?.ToString("0.00", CultureInfo.CurrentCulture));
        BytesSub.Text = at?.EntropyBitsPerByte is { } entropy ? $"{entropy:0.00} bits a byte" + (at.WordCoverage is { } wc ? $" · {wc * 100:0}% whole words" : "")
            : at?.WordCoverage is { } coverage ? $"{coverage * 100:0}% whole words" : "";
        TokensValue.Text = Dash(at?.Tokens is { } tokens ? TokenizerFormat.Count(tokens) : null);
        TokensSub.Text = corpus is { Bytes: > 0 } c ? $"for {TokenizerFormat.Bytes(c.Bytes)} of text" : "";
        ModelValue.Text = Dash(at?.Params is { } prm ? TokenizerFormat.Count(prm) : null);
        ModelSub.Text = string.Join(" · ", new[]
        {
            at?.ModelBytes is { } mb ? TokenizerFormat.Bytes(mb) : null,
            at?.EmbeddingShare is { } share ? $"embedding {share * 100:0.#}%" : null,
        }.OfType<string>());
        CostValue.Text = Dash(at?.CostRelative is { } rel ? rel.ToString("0.000", CultureInfo.CurrentCulture) + "×" : null);
        var least = TokenizerCurve.CostMinimum(points);
        CostSub.Text = least is not null ? $"least at {least.Vocab:N0}" : "of the bytes-only tokenizer";
        MemoryValue.Text = Dash(at?.TrainBytes is { } tb ? TokenizerFormat.Bytes(tb) : null);
        MemorySub.Text = at?.TrainBytes is not null ? "f32 AdamW, every weight" : "";
        double? reach = model?.ContextLength is { } ctx && at?.BytesPerToken is { } bpt ? ctx * bpt : null;
        ReachValue.Text = Dash(reach is { } r ? TokenizerFormat.Bytes(r) : null);
        ReachSub.Text = model?.ContextLength is { } context ? $"{context:N0} tokens of context" : "no model chosen";
    }

    /// <summary>What can follow a run that is not going: into the model and pre-training, or the change report, re-training and Undo.</summary>
    private void ShowFinished()
    {
        var s = Session;
        FinishedNewPanel.Visibility = Visibility.Collapsed;
        FinishedAdjustPanel.Visibility = Visibility.Collapsed;
        ApplyResult.Visibility = Visibility.Collapsed;
        UndoResult.Visibility = Visibility.Collapsed;
        NewUndoPanel.Visibility = Visibility.Collapsed;
        LeftoversText.Visibility = Visibility.Collapsed;
        StageRows.Children.Clear();
        if (s.State != TokenizerSessionState.Finished || s.RunDirectory is not { } run)
        {
            return;
        }
        var record = s.Record ?? Saved.Find(run);
        if (record?.Mode == TokenizerMode.Adjust)
        {
            FinishedAdjustPanel.Visibility = Visibility.Visible;
            string container = record.ChangedContainer;
            var report = TokenizerChangeReport.Read(container);
            if (report is null)
            {
                ChangeText.Text = $"No {TokenizerChangeReport.FileName} in {container}: the change was not written into the model (see what amql-cli printed).";
                UndoButton.IsEnabled = false;
                return;
            }
            ChangeText.Text = report.Summary() + ".";
            ShowLeftovers(LeftoversText, report);
            foreach (var stage in TokenizerRecommendations.For(report, container, record.DataFiles, TrainingTools.RunsFolder))
            {
                StageRows.Children.Add(RetrainRow(stage));
            }
            if (report.Recommended.Count == 0)
            {
                StageRows.Children.Add(new TextBlock { Text = "The report recommends no re-training: no token is new.", Style = (Style)FindResource("Caption") });
            }
            bool inPlace = record.Output == TokenizerOutput.InPlace && report.Undo is not null;
            UndoButton.IsEnabled = inPlace;
            UndoHelp.Text = inPlace
                ? $"Puts back the tokenizer, embedding and head {Path.GetFileName(container.TrimEnd('/', '\\'))} had before (tokenizer apply --restore {report.Undo})."
                : $"The change went into a new model ({container}); the model it came from is as it was.";
            return;
        }
        if (!File.Exists(Path.Combine(run, TokenizerRuns.TokenizerFile)))
        {
            return;
        }
        FinishedNewPanel.Visibility = Visibility.Visible;
        string target = record?.Container is { Length: > 0 } c ? c : Form.Container;
        ApplyButton.IsEnabled = target.Length > 0;
        ApplyCheckButton.IsEnabled = target.Length > 0;
        PretrainButton.IsEnabled = target.Length > 0;
        ApplyHelp.Text = target.Length > 0
            ? $"Writes the tokenizer into {Path.GetFileName(target.TrimEnd('/', '\\'))} and makes its embedding and head the new size, initialised as create-model does (tokenizer apply --fresh --in-place). Undo puts it back."
            : "Choose the model above (a create-model container; New empty model… makes one), then put the tokenizer in it.";
        // Already in the model (from here, or generate --apply): the report says so.
        if (target.Length > 0 && TokenizerChangeReport.Read(target) is { } applied && SameFolder(applied.Tokenizer, run))
        {
            ShowApplied(target, applied);
        }
    }

    private static bool SameFolder(string? a, string b) =>
        a is { Length: > 0 } && string.Equals(Path.GetFullPath(a).TrimEnd('/', '\\'), Path.GetFullPath(b).TrimEnd('/', '\\'),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    private static void ShowLeftovers(TextBlock block, TokenizerChangeReport report)
    {
        var lines = report.Leftovers();
        block.Text = string.Join(Environment.NewLine, lines);
        block.Visibility = lines.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    /// <summary>A new tokenizer is in the model: what the report says, Undo, and pre-training from its recommendation.</summary>
    private void ShowApplied(string target, TokenizerChangeReport report)
    {
        ApplyResult.Visibility = Visibility.Visible;
        var text = new List<string> { $"{target} has the tokenizer: {report.Summary()}." };
        text.AddRange(report.Leftovers());
        if (report.Recommended.FirstOrDefault() is { } pre)
        {
            text.Add($"Pre-training (stage {pre.Stage}): {pre.Why}.");
            text.Add(pre.Command);
        }
        ApplyResult.Text = string.Join(Environment.NewLine, text);
        bool undo = report.Undo is not null;
        NewUndoPanel.Visibility = undo ? Visibility.Visible : Visibility.Collapsed;
        NewUndoButton.IsEnabled = undo;
        NewUndoHelp.Text = $"Puts back what {Path.GetFileName(target.TrimEnd('/', '\\'))} had before the tokenizer went in (tokenizer apply --restore {report.Undo}).";
    }

    private FrameworkElement RetrainRow(TokenizerRetrainStage stage)
    {
        var row = new DockPanel { Margin = new Thickness(0, 4, 0, 6) };
        var button = new Button
        {
            Content = "Set up on the Train page", Margin = new Thickness(12, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center,
            ToolTip = "Opens the Train page with exactly what amql-cli recommended (model, data, run folder, learning rate, warm-up, epochs, the weights it trains), ready to start",
        };
        if (stage.Stage == 1)
        {
            button.Style = (Style)FindResource("AccentButtonStyle");
        }
        button.Click += (_, _) => _main.OpenTrain(stage.Settings);
        DockPanel.SetDock(button, Dock.Right);
        row.Children.Add(button);
        var text = new StackPanel();
        text.Children.Add(new TextBlock { Text = stage.Title, FontWeight = FontWeights.SemiBold });
        text.Children.Add(new TextBlock { Text = stage.Why, Style = (Style)FindResource("Caption"), TextWrapping = TextWrapping.Wrap });
        text.Children.Add(new TextBlock { Text = stage.Command, FontFamily = (FontFamily)FindResource("MonoFont"), FontSize = 11, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 2, 0, 0) });
        row.Children.Add(text);
        return row;
    }

    private (string Target, List<string> Data)? ApplyTarget()
    {
        if (Session.RunDirectory is not { } run)
        {
            return null;
        }
        var record = Session.Record ?? Saved.Find(run);
        string target = record?.Container is { Length: > 0 } c ? c : Form.Container;
        if (target.Length == 0)
        {
            Tell("Choose the model to put the tokenizer in.");
            return null;
        }
        return (target, record?.DataFiles is { Count: > 0 } files ? files : Form.DataList);
    }

    /// <summary>Check first: tokenizer apply --dry-run, the report or the refusals, nothing written.</summary>
    private async void OnApplyCheck(object sender, RoutedEventArgs e)
    {
        if (ApplyTarget() is not var (target, data) || Session.RunDirectory is not { } run)
        {
            return;
        }
        ApplyCheckButton.IsEnabled = false;
        ApplyResult.Visibility = Visibility.Visible;
        ApplyResult.Text = "Checking (nothing is written)…";
        try
        {
            var (result, report) = await TokenizerCommands.ApplyFreshAsync(TokenizerTools.Host, target, run, Form, data, dryRun: true, AppendOutput);
            ApplyResult.Text = report is not null
                ? string.Join(Environment.NewLine, new[] { $"It can go in: {report.Summary()}." }.Concat(report.Leftovers()).Append("Nothing was written."))
                : "It would be refused:" + Environment.NewLine + TokenizerCommands.Refusal(result);
        }
        finally
        {
            ApplyCheckButton.IsEnabled = true;
        }
    }

    private async void OnApplyFresh(object sender, RoutedEventArgs e)
    {
        if (ApplyTarget() is not var (target, data) || Session.RunDirectory is not { } run)
        {
            return;
        }
        var answer = MessageBox.Show(Window.GetWindow(this),
            $"Put this tokenizer in {target}?{Environment.NewLine}{Environment.NewLine}{TokenizerRemapText.Rewritten(target, fresh: true)}",
            "Put it in the model", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.Yes);
        if (answer != MessageBoxResult.Yes)
        {
            return;
        }
        ApplyButton.IsEnabled = false;
        ApplyResult.Visibility = Visibility.Visible;
        ApplyResult.Text = "Writing the tokenizer into the model…";
        try
        {
            var (result, report) = await TokenizerCommands.ApplyFreshAsync(TokenizerTools.Host, target, run, Form, data, dryRun: false, AppendOutput);
            if (result.Ok && _stage is { } bound && bound.Stage.Runs.LastOrDefault(r => Pipeline.PipelinePlan.SameFolder(r.Directory, run)) is { } made)
            {
                // Put in from the stage's own page: the stage is done, as when the pipeline puts it in.
                made.Applied = true;
                made.Stats.RemoveAll(st => st.Name == "Put in the model");
                made.Stats.Add(new("Put in the model", target));
                bound.Save();
                Pipeline.PipelineRunner.Instance.Refresh();
            }
            if (report is not null)
            {
                ShowApplied(target, report);
            }
            else
            {
                ApplyResult.Text = result.Ok
                    ? $"{target} has the tokenizer, but the report could not be read:" + Environment.NewLine + result.Text
                    : "amql-cli tokenizer apply refused:" + Environment.NewLine + TokenizerCommands.Refusal(result);
            }
        }
        finally
        {
            ApplyButton.IsEnabled = true;
        }
    }

    /// <summary>Check first, for an adjustment: the model's own tokenizer applied to it with --dry-run.</summary>
    private async void OnAdjustCheck(object sender, RoutedEventArgs e)
    {
        ReadForm();
        if (Form.Container.Length == 0)
        {
            Tell("Choose the trained model first.");
            return;
        }
        AdjustCheckButton.IsEnabled = false;
        AdjustCheckResult.Visibility = Visibility.Visible;
        AdjustCheckResult.Text = "Checking the model (nothing is generated or written)…";
        try
        {
            var problems = TokenizerArguments.Problems(Form).Where(p => !p.Contains("run a folder", StringComparison.Ordinal)).ToList();
            var (result, report) = await TokenizerCommands.ApplyAsync(TokenizerTools.Host, TokenizerArguments.CheckAdjust(Form), AppendOutput);
            var lines = new List<string>(problems);
            if (report is not null)
            {
                lines.Add(Form.Output == TokenizerOutput.InPlace
                    ? "The model takes a change in place; Undo will put it back."
                    : $"The change can be written to {Form.NewModel}.");
                lines.AddRange(report.Leftovers());
            }
            else
            {
                lines.Add("amql-cli would refuse the change:");
                lines.Add(TokenizerCommands.Refusal(result));
            }
            AdjustCheckResult.Text = string.Join(Environment.NewLine, lines);
        }
        finally
        {
            AdjustCheckButton.IsEnabled = true;
        }
    }

    private void OnPretrain(object sender, RoutedEventArgs e)
    {
        if (Session.RunDirectory is not { } run)
        {
            return;
        }
        var record = Session.Record ?? Saved.Find(run);
        string target = record?.Container is { Length: > 0 } c ? c : Form.Container;
        var data = record?.DataFiles is { Count: > 0 } files ? files : Form.DataList;
        var report = target.Length > 0 && TokenizerChangeReport.Read(target) is { } r && SameFolder(r.Tokenizer, run) ? r : null;
        _main.OpenTrain(TokenizerRecommendations.PreTraining(target, data, TrainingTools.RunsFolder, report));
    }

    private async void OnUndo(object sender, RoutedEventArgs e)
    {
        if (Session.RunDirectory is not { } run || (Session.Record ?? Saved.Find(run)) is not { } record)
        {
            return;
        }
        string container = record.Container.Length > 0 ? record.Container : Form.Container;
        var report = TokenizerChangeReport.Read(container);
        var answer = MessageBox.Show(Window.GetWindow(this),
            $"Put back {container}'s tokenizer, embedding and head as they were before this change?",
            "Undo", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No);
        if (answer != MessageBoxResult.Yes)
        {
            return;
        }
        bool adjust = record.Mode == TokenizerMode.Adjust;
        var box = adjust ? UndoResult : ApplyResult;
        var button = adjust ? UndoButton : NewUndoButton;
        button.IsEnabled = false;
        box.Visibility = Visibility.Visible;
        box.Text = "Putting the model back…";
        string? undo = report?.Undo is { } u ? Path.GetFileName(u.TrimEnd('/', '\\')) : null;
        var result = await TokenizerCommands.RestoreAsync(TokenizerTools.Host, container, AppendOutput, undo);
        if (!result.Ok && TokenizerCommands.RestoreNeedsForce(result) &&
            MessageBox.Show(Window.GetWindow(this),
                $"{TokenizerCommands.Refusal(result)}{Environment.NewLine}{Environment.NewLine}The model was written to after the change (a training run on it, say). " +
                "Put the old tokenizer, embedding and head back anyway? What was learnt since in those files is lost.",
                "Undo anyway", MessageBoxButton.YesNo, MessageBoxImage.Warning, MessageBoxResult.No) == MessageBoxResult.Yes)
        {
            result = await TokenizerCommands.RestoreAsync(TokenizerTools.Host, container, AppendOutput, undo, force: true);
        }
        box.Text = result.Ok
            ? $"{container} is as it was before the change." + (result.Text.Length > 0 ? Environment.NewLine + result.Text : "")
            : "amql-cli tokenizer apply --restore refused:" + Environment.NewLine + TokenizerCommands.Refusal(result);
        button.IsEnabled = !result.Ok;
    }

    // ── runs on disk ────────────────────────────────────────────────────────

    private async void OnRefreshRuns(object sender, RoutedEventArgs e) => await RefreshRunsAsync();

    private void OnOpenRunsFolder(object sender, RoutedEventArgs e)
    {
        Do(() => Directory.CreateDirectory(RunsFolder));
        OpenInShell(RunsFolder);
    }

    private async Task RefreshRunsAsync()
    {
        string folder = RunsFolder;
        var runs = await Task.Run(() => TokenizerRuns.List(folder));
        if (!_lookedForLiveRun)
        {
            // A run left going when the app last closed (or started in a terminal) is followed again.
            _lookedForLiveRun = true;
            if (Session.RunDirectory is null && runs.FirstOrDefault(r => r.State is TokenizerRunState.Running or TokenizerRunState.Paused) is { } live)
            {
                Do(() => Session.Attach(live.Directory, Saved.Find(live.Directory)));
            }
        }
        RunsFolderText.Text = runs.Count == 0
            ? $"No tokenizer runs yet in {folder}. A run you start appears here, and one started in a terminal (amql-cli tokenizer generate --out {folder}\\<name>) is followed the same way."
            : $"{runs.Count} tokenizer run{(runs.Count == 1 ? "" : "s")} in {folder} (the Train page's runs folder)";
        RunRows.Children.Clear();
        foreach (var run in runs)
        {
            RunRows.Children.Add(RunRow(run));
        }
    }

    private FrameworkElement RunRow(TokenizerRunInfo run)
    {
        bool onScreen = Session.RunDirectory is { } current && SamePath(current, run.Directory);
        var record = Saved.Find(run.Directory);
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
            if (run.State is TokenizerRunState.Running or TokenizerRunState.Paused)
            {
                Add("Follow", "Another process is running this: show it here and steer it", () => ShowRun(() => Session.Attach(run.Directory, record)));
            }
            else
            {
                if (run.State != TokenizerRunState.NotStarted && !onScreen)
                {
                    Add("Show", "Show this run's curve and numbers above, and what can follow it", () => ShowRun(() => Session.Show(run.Directory, record)));
                }
                if (run.CanResume && record?.Mode != TokenizerMode.Adjust)
                {
                    Add("Resume", "Continue from the merges it saved", () => ResumeRun(run.Directory), accent: true);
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
                TokenizerRunState.Running or TokenizerRunState.Finished => "GoodBrush",
                TokenizerRunState.Paused or TokenizerRunState.Interrupted => "WarnBrush",
                TokenizerRunState.Failed => "BadBrush",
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
        if (record?.Mode == TokenizerMode.Adjust) facts.Add("adjustment");
        string? container = record?.Container is { Length: > 0 } rc ? rc : run.Container;
        if (container is { Length: > 0 }) facts.Add(Path.GetFileName(container.TrimEnd('/', '\\')));
        var data = record?.DataFiles is { Count: > 0 } rd ? rd : run.DataFiles;
        if (data.Count > 0) facts.Add(Path.GetFileName(data[0]) + (data.Count > 1 ? $" and {data.Count - 1} more" : ""));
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
        _fileLongest.Clear();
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
