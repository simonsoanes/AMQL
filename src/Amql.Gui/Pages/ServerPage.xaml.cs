using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Services;
using Microsoft.Win32;

namespace Amql.Gui.Pages;

/// <summary>
/// Sets up and runs amql-server: which models load (each container's kind
/// read from its system graph), how much RAM and GPU memory they may take,
/// and — under Advanced — networking, request defaults and the server's
/// optional behaviours. Every change is saved straight away.
/// </summary>
public partial class ServerPage : UserControl
{
    private static readonly (string Label, string Help, Func<ServerProfile, bool> Get, Action<ServerProfile, bool> Set)[] Behaviours = ServerOptions.Behaviours;

    private readonly MainWindow _shell;
    private readonly List<CheckBox> _behaviourChecks = new();
    private List<ModelEntry> _found = new();
    private bool _loading = true;
    private bool _changedWhileRunning;
    private double _gpuTotalGb;
    private ServerState _lastState;
    private readonly ServerVersionPanel _version;
    private readonly ServerPeersPanel _peers;
    private bool _versionShown;

    private static AppSettings Settings => AppSettings.Current;
    private static ServerProfile Profile => Settings.Server;

    public ServerPage(MainWindow shell)
    {
        _shell = shell;
        InitializeComponent();
        WheelScrolling.Attach(PageScroll);
        foreach (var b in Behaviours)
        {
            var check = new CheckBox { Content = b.Label, ToolTip = b.Help, Margin = new Thickness(0, 2, 24, 2), MinWidth = 210 };
            check.Checked += OnSettingChanged;
            check.Unchecked += OnSettingChanged;
            _behaviourChecks.Add(check);
            BehaviourPanel.Children.Add(check);
        }
        RamSlider.Maximum = Math.Max(4, Math.Floor(SystemInfo.TotalRamBytes / (double)(1L << 30)));
        LoadSettings();
        _loading = false;
        InitClusters();
        _version = new ServerVersionPanel(() => ServerController.Instance.IsRunning ? ServerClient.ForRunningServer() : null, "this computer's server");
        VersionHost.Content = _version;
        _peers = new ServerPeersPanel(() => ServerController.Instance.IsRunning ? ServerClient.ForRunningServer() : null);
        PeersHost.Content = _peers;

        ServerController.Instance.PropertyChanged += OnServerChanged;
        ServerController.Instance.ConsoleLine += OnConsoleLine;
        RefreshServer();
        RefreshTools();
        ConsoleBox.Text = string.Join(Environment.NewLine, ServerController.Instance.ConsoleSnapshot());
        Loaded += async (_, _) =>
        {
            if (_found.Count == 0)
            {
                await RescanAsync();
            }
        };
        _ = InitGpuAsync();
    }

    // ── settings ⇄ controls ─────────────────────────────────────────────────

    private void LoadSettings()
    {
        GpuRadio.IsChecked = Profile.Device != "cpu";
        CpuRadio.IsChecked = Profile.Device == "cpu";
        SelectGpuDevice();
        RamLimitCheck.IsChecked = Profile.MaxRamGb is not null;
        RamSlider.Value = Profile.MaxRamGb ?? Math.Min(10, RamSlider.Maximum);
        GpuLimitCheck.IsChecked = Profile.GpuMemoryGb is not null;
        GpuSlider.Value = Profile.GpuMemoryGb ?? Math.Min(8, GpuSlider.Maximum);
        PortBox.Text = Profile.Port.ToString(CultureInfo.InvariantCulture);
        NetworkCheck.IsChecked = Profile.ListenOnNetwork;
        ApiKeyBox.Password = Profile.ApiKey;
        StopOnExitCheck.IsChecked = Profile.StopOnExit;
        ThinkCheck.IsChecked = Profile.Think;
        MaxTokensBox.Text = Profile.MaxTokens?.ToString(CultureInfo.InvariantCulture) ?? "";
        TemperatureBox.Text = Num(Profile.Temperature);
        TopPBox.Text = Num(Profile.TopP);
        TopKBox.Text = Profile.TopK?.ToString(CultureInfo.InvariantCulture) ?? "";
        VoteBox.Text = Profile.Vote?.ToString(CultureInfo.InvariantCulture) ?? "";
        VoteTemperatureBox.Text = Num(Profile.VoteTemperature);
        GpuFormatBox.SelectedItem = GpuFormatBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == Profile.GpuFormat) ?? GpuFormatBox.Items[0];
        KvFormatBox.SelectedItem = KvFormatBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == Profile.KvFormat) ?? KvFormatBox.Items[0];
        NgramPinBox.SelectedItem = NgramPinBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == Profile.NgramPin) ?? NgramPinBox.Items[0];
        NgramFormatBox.SelectedItem = NgramFormatBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == Profile.NgramFormat) ?? NgramFormatBox.Items[0];
        KvGpuReserveBox.Text = Num(Profile.KvGpuReserveGb);
        KvGpuBudgetBox.Text = Num(Profile.KvGpuBudgetGb);
        KvIdleBox.Text = Num(Profile.KvIdleSeconds);
        KvDiskBudgetBox.Text = Num(Profile.KvDiskBudgetGb);
        KvExpireBox.Text = Num(Profile.KvExpireSeconds);
        for (int i = 0; i < Behaviours.Length; i++)
        {
            _behaviourChecks[i].IsChecked = Behaviours[i].Get(Profile);
        }
        ThinkingBudgetBox.Text = Profile.ThinkingBudget?.ToString(CultureInfo.InvariantCulture) ?? "";
        StallRuleBox.Text = Profile.StallRule?.ToString(CultureInfo.InvariantCulture) ?? "";
        LoopIterationsBox.Text = Profile.LoopIterations?.ToString(CultureInfo.InvariantCulture) ?? "";
        LoopExitBox.Text = Profile.LoopExit;
        CheckBeforeFinishBox.Text = string.Join(Environment.NewLine, Profile.CheckBeforeFinish);
        ContrastBox.Text = Num(Profile.ContextContrast);
        ContrastMessagesBox.Text = Profile.ContrastMessages;
        ContrastThinkingCheck.IsChecked = Profile.ContrastThinking;
        NGramBox.Text = string.Join(Environment.NewLine, Profile.NGramPacks);
        MemoryPacksBox.Text = string.Join(Environment.NewLine, Profile.MemoryPacks ?? []);
        SeenValuesBox.Text = Profile.SeenValues;
        ExtraArgsBox.Text = Profile.ExtraArguments;
        UpdateMemoryText();
        UpdateCommandLine();
    }

    private void OnSettingChanged(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        Profile.Device = CpuRadio.IsChecked == true ? "cpu" : "gpu";
        Profile.GpuDevice = (GpuDeviceBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        Profile.MaxRamGb = RamLimitCheck.IsChecked == true ? RamSlider.Value : null;
        Profile.GpuMemoryGb = GpuLimitCheck.IsChecked == true ? GpuSlider.Value : null;
        if (int.TryParse(PortBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int port) && port is > 0 and < 65536)
        {
            Profile.Port = port;
        }
        Profile.ListenOnNetwork = NetworkCheck.IsChecked == true;
        Profile.ApiKey = ApiKeyBox.Password;
        Profile.StopOnExit = StopOnExitCheck.IsChecked == true;
        Profile.Think = ThinkCheck.IsChecked == true;
        Profile.MaxTokens = Int(MaxTokensBox.Text);
        Profile.Temperature = Double(TemperatureBox.Text);
        Profile.TopP = Double(TopPBox.Text);
        Profile.TopK = Int(TopKBox.Text);
        Profile.Vote = Int(VoteBox.Text);
        Profile.VoteTemperature = Double(VoteTemperatureBox.Text);
        Profile.GpuFormat = (GpuFormatBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        Profile.KvFormat = (KvFormatBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        Profile.NgramPin = (NgramPinBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        Profile.NgramFormat = (NgramFormatBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        Profile.KvGpuReserveGb = Double(KvGpuReserveBox.Text);
        Profile.KvGpuBudgetGb = Double(KvGpuBudgetBox.Text);
        Profile.KvIdleSeconds = Double(KvIdleBox.Text);
        Profile.KvDiskBudgetGb = Double(KvDiskBudgetBox.Text);
        Profile.KvExpireSeconds = Double(KvExpireBox.Text);
        for (int i = 0; i < Behaviours.Length; i++)
        {
            Behaviours[i].Set(Profile, _behaviourChecks[i].IsChecked == true);
        }
        Profile.ThinkingBudget = Int(ThinkingBudgetBox.Text) is > 0 and var thinkingBudget ? thinkingBudget : null;
        Profile.StallRule = Int(StallRuleBox.Text) is > 0 and var stall ? stall : null;
        Profile.LoopIterations = Int(LoopIterationsBox.Text) is > 0 and var passes ? passes : null;
        Profile.LoopExit = LoopExitBox.Text.Trim();
        Profile.CheckBeforeFinish = CheckBeforeFinishBox.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        Profile.ContextContrast = Double(ContrastBox.Text) is > 0 and var contrast ? contrast : null;
        Profile.ContrastMessages = ContrastMessagesBox.Text.Trim();
        Profile.ContrastThinking = ContrastThinkingCheck.IsChecked == true;
        Profile.NGramPacks = NGramBox.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        Profile.MemoryPacks = MemoryPacksBox.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        Profile.SeenValues = SeenValuesBox.Text;
        Profile.ExtraArguments = ExtraArgsBox.Text;
        Changed();
        if (ReferenceEquals(sender, GpuDeviceBox))
        {
            _ = UpdateGpuMemoryAsync();
        }
    }

    private void OnSliderChanged(object sender, RoutedPropertyChangedEventArgs<double> e) => OnSettingChanged(sender, e);

    /// <summary>A change to what the server runs: saved, and flagged if it needs a restart.</summary>
    private void Changed()
    {
        Settings.Save();
        UpdateMemoryText();
        UpdateSelectionText();
        UpdateCommandLine();
        if (ServerController.Instance.State is ServerState.Running or ServerState.Starting)
        {
            _changedWhileRunning = true;
            RefreshServer();
        }
    }

    private static string Num(double? v) => v?.ToString("0.###", CultureInfo.InvariantCulture) ?? "";

    private static int? Int(string text) =>
        int.TryParse(text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out var v) ? v : null;

    private static double? Double(string text) =>
        double.TryParse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : null;

    // ── memory ───────────────────────────────────────────────────────────────

    private GpuListing? _gpus;

    /// <summary>Selects the profile's GPU in the list; one the list has not got (yet, or any more)
    /// is kept as an entry of its own, so it is not lost before the GPUs are listed.</summary>
    private void SelectGpuDevice()
    {
        string want = Profile.GpuDevice ?? "";
        var item = GpuDeviceBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == want);
        if (item is null)
        {
            item = new ComboBoxItem
            {
                Content = _gpus is null ? $"{want} (looking for GPUs…)" : $"{want} (not found on this computer)",
                Tag = want,
            };
            GpuDeviceBox.Items.Add(item);
        }
        GpuDeviceBox.SelectedItem = item;
    }

    private async Task InitGpuAsync()
    {
        var listing = await GpuList.GetAsync();
        _gpus = listing;
        _loading = true;
        GpuDeviceBox.Items.Clear();
        GpuDeviceBox.Items.Add(new ComboBoxItem { Content = listing?.AutomaticLabel ?? "Automatic", Tag = "" });
        foreach (var g in listing?.Gpus ?? [])
        {
            GpuDeviceBox.Items.Add(new ComboBoxItem { Content = g.Label, Tag = g.Id });
        }
        SelectGpuDevice();
        _loading = false;
        var problems = listing?.Problems.Where(p => listing.Gpus.All(g => g.Vendor != p.Key))
            .Select(p => $"{(p.Key == "amd" ? "AMD" : "NVIDIA")}: {p.Value}").ToList() ?? [];
        GpuDeviceHelp.Text = string.Join(Environment.NewLine, problems);
        GpuDeviceHelp.Visibility = problems.Count > 0 && listing!.Gpus.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        await UpdateGpuMemoryAsync();
    }

    /// <summary>Sizes the GPU memory slider to the GPU the server will use.</summary>
    private async Task UpdateGpuMemoryAsync()
    {
        var chosen = _gpus?.For(Profile.GpuDevice);
        // nvidia-smi reports an NVIDIA GPU's memory as the driver sees it; others come from amql-cli gpus.
        var smi = chosen is null || chosen.Vendor == "nvidia" ? await SystemInfo.SampleGpuAsync() : null;
        long bytes = smi?.TotalBytes ?? chosen?.MemoryBytes ?? 0;
        if (bytes <= 0)
        {
            GpuSlider.IsEnabled = false;
            GpuLimitCheck.IsEnabled = false;
            _gpuTotalGb = 0;
            GpuHelp.Text = "No GPU was found (NVIDIA or AMD), so models run on the CPU.";
            return;
        }
        GpuSlider.IsEnabled = true;
        GpuLimitCheck.IsEnabled = true;
        _gpuTotalGb = bytes / (double)(1L << 30);
        _loading = true;
        GpuSlider.Maximum = Math.Max(1, Math.Floor(_gpuTotalGb));
        GpuSlider.Value = Profile.GpuMemoryGb ?? Math.Min(8, GpuSlider.Maximum);
        _loading = false;
        GpuRadio.Content = chosen is null ? $"Use the GPU ({smi!.Name}, {_gpuTotalGb:0} GB)" : "Use the GPU";
        UpdateMemoryText();
    }

    private void UpdateMemoryText()
    {
        double totalRam = SystemInfo.TotalRamBytes / (double)(1L << 30);
        RamValueText.Text = RamLimitCheck.IsChecked == true ? $"{RamSlider.Value:0} GB" : "No limit";
        RamHelp.Text = RamLimitCheck.IsChecked == true
            ? $"The server aims to stay under {RamSlider.Value:0} of {totalRam:0} GB: weights stream through a cache sized to fit. Slower, but runs models larger than memory."
            : $"Models are held in memory whole ({totalRam:0} GB installed). Limit it to run models bigger than that, or to leave room for other work.";
        GpuValueText.Text = GpuLimitCheck.IsChecked == true ? $"{GpuSlider.Value:0.#} GB" : "Use free memory";
        if (_gpuTotalGb > 0)
        {
            GpuHelp.Text = GpuLimitCheck.IsChecked == true
                ? (GpuSlider.Value == 0
                    ? "0 GB keeps every weight on the host; the GPU still computes."
                    : $"Weights may take up to {GpuSlider.Value:0.#} of {_gpuTotalGb:0} GB on the GPU; the rest stays on the host.")
                : "The server takes the GPU's free memory, less a margin.";
        }
    }

    // ── models ───────────────────────────────────────────────────────────────

    private async void OnRescan(object sender, RoutedEventArgs e) => await RescanAsync();

    /// <summary>A new micromodel as a container in a model folder: listed at once, served when ticked.</summary>
    private async void OnNewMicroModel(object sender, RoutedEventArgs e)
    {
        if (Settings.ModelFolders.Count == 0)
        {
            MessageBox.Show(Window.GetWindow(this), "Add a model folder first (Add folder): the micromodel's container is made in one.",
                "New micromodel", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        var dlg = new Dialogs.NewMicroModelDialog("in a model folder of this computer", Settings.ModelFolders.ToList()) { Owner = Window.GetWindow(this) };
        if (dlg.ShowDialog() != true || dlg.Spec is null || dlg.Folder is null)
        {
            return;
        }
        var spec = Amql.MicroModel.Hosting.MicroModelSpec.Parse(dlg.Spec);
        string dir = Path.Combine(dlg.Folder, spec.Key);
        try
        {
            if (Directory.Exists(dir))
            {
                throw new IOException($"{dir} already exists");
            }
            Amql.MicroModel.Hosting.MicroModelContainer.Create(dir, spec);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or Amql.MicroModel.Hosting.MicroModelException)
        {
            MessageBox.Show(Window.GetWindow(this), ex.Message, "New micromodel", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        await RescanAsync();
    }

    private async Task RescanAsync()
    {
        FoldersText.Text = "Looking for models…";
        _found = await ModelLibrary.ScanAsync(Settings);
        // Models chosen earlier but no longer under a scanned folder stay listed.
        foreach (var served in Profile.Models.Where(m => _found.All(f => !SamePath(f.Path, m.Path))).ToList())
        {
            if (Directory.Exists(served.Path))
            {
                _found.Add(ModelLibrary.Describe(served.Path));
            }
        }
        BuildRows();
        BuildFolderRows();
        FoldersText.Text = Settings.ModelFolders.Count == 0 && Settings.ExtraModels.Count == 0
            ? "No folders to search yet: add the folder your containers are in."
            : $"Searching {Settings.ModelFolders.Count} folder{(Settings.ModelFolders.Count == 1 ? "" : "s")}" +
              (Settings.ExtraModels.Count > 0 ? $" and {Settings.ExtraModels.Count} added model{(Settings.ExtraModels.Count == 1 ? "" : "s")}" : "") +
              $" · {_found.Count} model{(_found.Count == 1 ? "" : "s")} found";
        if (Settings.ModelFolders.Count == 0 && Settings.ExtraModels.Count == 0)
        {
            FoldersExpander.IsExpanded = true;
        }
    }

    /// <summary>The searched folders and the models added one at a time, each with its count and a way to take it off the list.</summary>
    private void BuildFolderRows()
    {
        FolderRows.Children.Clear();
        foreach (string folder in Settings.ModelFolders.ToList())
        {
            int count = _found.Count(m => Under(m.Path, folder));
            string state = !Directory.Exists(folder) ? "not found" : $"{count} model{(count == 1 ? "" : "s")}";
            FolderRows.Children.Add(FolderRow("", folder, state, "Stop searching this folder (nothing is deleted)", () =>
            {
                Settings.ModelFolders.RemoveAll(f => SamePath(f, folder));
                // Models from it that were never ticked or set up go with it; chosen ones stay listed.
                Profile.Models.RemoveAll(s => !s.Enabled && Under(s.Path, folder));
                Settings.Save();
                _ = RescanAsync();
            }));
        }
        foreach (string model in Settings.ExtraModels.ToList())
        {
            string state = Directory.Exists(model) ? "added model" : "added model · not found";
            FolderRows.Children.Add(FolderRow("", model, state, "Take this model off the list (nothing is deleted)", () =>
            {
                ModelDeletion.Forget(model, Settings);
                Changed();
                _ = RescanAsync();
            }));
        }
        if (FolderRows.Children.Count == 0)
        {
            FolderRows.Children.Add(new TextBlock { Text = "Nothing yet. Use Add folder or Add model.", Style = (Style)FindResource("Caption") });
        }
    }

    private FrameworkElement FolderRow(string icon, string path, string state, string removeTip, Action remove)
    {
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
        var removeButton = new Button
        {
            Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") },
            ToolTip = removeTip,
            Margin = new Thickness(6, 0, 0, 0),
        };
        removeButton.Click += (_, _) => remove();
        DockPanel.SetDock(removeButton, Dock.Right);
        row.Children.Add(removeButton);
        var open = new Button
        {
            Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") },
            ToolTip = "Open in File Explorer",
            Margin = new Thickness(6, 0, 0, 0),
            IsEnabled = Directory.Exists(path),
        };
        open.Click += (_, _) => OpenInShell(path);
        DockPanel.SetDock(open, Dock.Right);
        row.Children.Add(open);
        var label = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        label.Children.Add(new TextBlock { Text = icon, Style = (Style)FindResource("Icon"), Margin = new Thickness(0, 0, 8, 0), VerticalAlignment = VerticalAlignment.Center });
        label.Children.Add(new TextBlock { Text = path, ToolTip = path, VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis });
        label.Children.Add(new TextBlock { Text = "  " + state, Style = (Style)FindResource("Caption"), VerticalAlignment = VerticalAlignment.Center });
        row.Children.Add(label);
        return row;
    }

    private static bool Under(string path, string folder)
    {
        try
        {
            string p = Path.GetFullPath(path).TrimEnd('\\', '/') + "\\", f = Path.GetFullPath(folder).TrimEnd('\\', '/') + "\\";
            return p.StartsWith(f, StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return false;
        }
    }

    private static void OpenInShell(string path)
    {
        try
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo { FileName = path, UseShellExecute = true });
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
        }
    }

    private async Task DeleteModelAsync(ModelEntry m)
    {
        var plan = await Task.Run(() => ModelDeletion.Prepare(m.Path, Settings));
        var dlg = new Dialogs.DeleteModelDialog(plan) { Owner = Window.GetWindow(this) };
        if (dlg.ShowDialog() != true)
        {
            return;
        }
        FoldersText.Text = $"Deleting {plan.Name}…";
        try
        {
            await Task.Run(() => ModelDeletion.Delete(plan, Settings));
            Changed();
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            MessageBox.Show(Window.GetWindow(this), $"{plan.Name} was not deleted completely: {e.Message}", "Delete model",
                MessageBoxButton.OK, MessageBoxImage.Warning);
        }
        await RescanAsync();
    }

    private async Task RenameModelAsync(ModelEntry m)
    {
        var dlg = new Dialogs.RenameModelDialog(m.Path, Settings) { Owner = Window.GetWindow(this) };
        if (dlg.ShowDialog() != true)
        {
            return;
        }
        var plan = dlg.Plan;
        FoldersText.Text = $"Renaming {plan.Name} to {plan.NewName}…";
        try
        {
            await Task.Run(() => ModelRename.Rename(plan, Settings));
            Changed();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            MessageBox.Show(Window.GetWindow(this), $"{plan.Name} was not renamed: {e.Message}" +
                (e is IOException ? "\n\nA program may have a file in it open (the Explorer page, a training run, File Explorer)." : ""),
                "Rename model", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
        await RescanAsync();
    }

    private static bool SamePath(string a, string b) =>
        string.Equals(Path.GetFullPath(a).TrimEnd('\\', '/'), Path.GetFullPath(b).TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase);

    private static string ShortPath(string p) => p.Length > 48 ? "…" + p[^46..] : p;

    private ServedModel? Served(ModelEntry m) => Profile.Models.FirstOrDefault(s => SamePath(s.Path, m.Path));

    private void BuildRows()
    {
        ModelRows.Children.Clear();
        if (_found.Count == 0)
        {
            ModelRows.Children.Add(new TextBlock
            {
                Text = "No containers found. Add a folder that holds them, or make one with Tools ▸ encode (Hugging Face) or from-gguf.",
                Style = (Style)FindResource("Caption"),
            });
        }
        foreach (var m in _found)
        {
            ModelRows.Children.Add(BuildRow(m));
        }
        UpdateSelectionText();
    }

    private FrameworkElement BuildRow(ModelEntry m)
    {
        bool servable = m.Kind is not (ModelKind.Unservable or ModelKind.Diffusion);
        var served = Served(m);
        var outer = new StackPanel { Margin = new Thickness(0, 0, 0, 2) };
        var row = new DockPanel { Margin = new Thickness(0, 3, 0, 3) };

        var delete = new Button
        {
            Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") },
            ToolTip = "Delete this model from disk…",
            Margin = new Thickness(6, 0, 0, 0),
        };
        delete.Click += async (_, _) => await DeleteModelAsync(m);
        DockPanel.SetDock(delete, Dock.Right);
        row.Children.Add(delete);
        var rename = new Button
        {
            Content = new TextBlock { Text = "\uE8AC", Style = (Style)FindResource("Icon") },
            ToolTip = "Rename this model's folder…",
            Margin = new Thickness(6, 0, 0, 0),
        };
        rename.Click += async (_, _) => await RenameModelAsync(m);
        DockPanel.SetDock(rename, Dock.Right);
        row.Children.Add(rename);

        var options = new Button
        {
            Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") },
            ToolTip = m.Kind == ModelKind.Micromodel ? "A micromodel has no serving options: open it with the gauge button" : "Options for this model",
            IsEnabled = servable && m.Kind != ModelKind.Micromodel,
            Margin = new Thickness(6, 0, 0, 0),
        };
        DockPanel.SetDock(options, Dock.Right);
        row.Children.Add(options);
        var explore = new Button
        {
            Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") },
            ToolTip = "Open in the Explorer",
            Margin = new Thickness(6, 0, 0, 0),
        };
        explore.Click += (_, _) => ((ExplorerPage)_shell.Navigate("explorer")).Open(m.Path);
        DockPanel.SetDock(explore, Dock.Right);
        row.Children.Add(explore);
        var settings = new Button
        {
            Content = new TextBlock { Text = "\uE9E9", Style = (Style)FindResource("Icon") },
            ToolTip = m.Kind == ModelKind.Micromodel ? "A micromodel carries no serving settings" : "Model settings: drafters, replies, memory and tool rules, kept in its container",
            IsEnabled = servable && m.Kind != ModelKind.Micromodel,
            Margin = new Thickness(6, 0, 0, 0),
        };
        settings.Click += async (_, _) => new Dialogs.ModelSettingsWindow(await Explorer.ExplorerSource.ForSettingsAsync(Profile, m.Path))
            { Owner = Window.GetWindow(this) }.Show();
        DockPanel.SetDock(settings, Dock.Right);
        row.Children.Add(settings);
        var across = new Button
        {
            Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") },
            ToolTip = m.Kind == ModelKind.Chat ? "Run across servers…" : "Only chat models run across servers",
            IsEnabled = m.Kind == ModelKind.Chat,
            Margin = new Thickness(6, 0, 0, 0),
        };
        across.Click += (_, _) => RunAcrossServers(m);
        DockPanel.SetDock(across, Dock.Right);
        if (m.Kind != ModelKind.Micromodel)
        {
            row.Children.Add(across);   // a micromodel never runs across servers: no button, as on a remote server's page
        }
        if (m.Kind == ModelKind.Micromodel)
        {
            bool live = ServerController.Instance.IsRunning && served?.Enabled == true;
            var open = new Button
            {
                Content = new TextBlock { Text = "\uEC4A", Style = (Style)FindResource("Icon") },
                ToolTip = live ? "Open the micromodel: live counters, versions, try a prediction" : "Serve it (tick it) and start the server to watch it live",
                IsEnabled = live,
                Margin = new Thickness(6, 0, 0, 0),
            };
            ToolTipService.SetShowOnDisabled(open, true);
            open.Click += (_, _) => new Dialogs.MicroModelWindow(() => ServerClient.ForRunningServer(),
                served is { Id.Length: > 0 } s ? s.Id : m.Name, "this computer") { Owner = Window.GetWindow(this) }.Show();
            DockPanel.SetDock(open, Dock.Right);
            row.Children.Add(open);
        }
        var send = new Button
        {
            Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") },
            ToolTip = "Send to remote servers…",
            Margin = new Thickness(6, 0, 0, 0),
        };
        send.Click += (_, _) =>
        {
            var local = Served(m) is { } s ? ServerLaunch.ModelEntry(s) : null;
            new Dialogs.SendModelDialog(m, local, null) { Owner = Window.GetWindow(this) }.ShowDialog();
        };
        DockPanel.SetDock(send, Dock.Right);
        row.Children.Add(send);

        var check = new CheckBox { IsChecked = served?.Enabled == true, IsEnabled = servable, VerticalAlignment = VerticalAlignment.Center };
        var label = new StackPanel { Orientation = Orientation.Horizontal };
        label.Children.Add(new TextBlock { Text = served is { Id.Length: > 0 } ? served.Id : m.Name, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center });
        label.Children.Add(Badge(m.KindLabel, m.Kind));
        foreach (var input in m.Inputs)
        {
            label.Children.Add(InputBadge(input));
        }
        label.Children.Add(new TextBlock
        {
            Text = "  " + (m.MicroShape is { } shape ? shape + " · " : "") + m.SizeLabel + (m.ContextLength is { } c ? $" · {c / 1024}K context" : "") + (m.StoredFormat is { } f ? $" · {f.ToUpperInvariant()}" : "")
                   + (m.Problem is { } p ? $" · {p}" : ""),
            Style = (Style)FindResource("Caption"),
            VerticalAlignment = VerticalAlignment.Center,
            TextTrimming = TextTrimming.CharacterEllipsis,
        });
        check.Content = label;
        check.ToolTip = m.Path;
        row.Children.Add(check);
        outer.Children.Add(row);

        var panel = BuildOptions(m);
        panel.Visibility = Visibility.Collapsed;
        outer.Children.Add(panel);
        options.Click += (_, _) => panel.Visibility = panel.Visibility == Visibility.Visible ? Visibility.Collapsed : Visibility.Visible;

        check.Checked += (_, _) => SetEnabled(m, true);
        check.Unchecked += (_, _) => SetEnabled(m, false);
        return outer;
    }

    private Border Badge(string text, ModelKind kind)
    {
        var color = kind switch
        {
            ModelKind.Chat => Color.FromRgb(0x3B, 0x82, 0xF6),
            ModelKind.Embedding => Color.FromRgb(0x8B, 0x5C, 0xF6),
            ModelKind.Classifier => Color.FromRgb(0xD9, 0x77, 0x06),
            ModelKind.Decision => Color.FromRgb(0x10, 0x9E, 0x6E),
            ModelKind.Transcription => Color.FromRgb(0x08, 0x91, 0xB2),
            ModelKind.ImageGeneration => Color.FromRgb(0x0D, 0x94, 0x88),
            ModelKind.Speech => Color.FromRgb(0xDB, 0x27, 0x77),
            ModelKind.Micromodel => Color.FromRgb(0xEA, 0x58, 0x0C),
            _ => Color.FromRgb(0x8A, 0x8F, 0x98),
        };
        return new Border
        {
            Style = (Style)FindResource("Badge"),
            Background = new SolidColorBrush(Color.FromArgb(0x30, color.R, color.G, color.B)),
            Child = new TextBlock { Text = text, FontSize = 11.5, Foreground = new SolidColorBrush(color), FontWeight = FontWeights.SemiBold },
        };
    }

    /// <summary>One input the model takes (text, image, audio, video): an outlined pill
    /// beside the kind, so the two read apart.</summary>
    private Border InputBadge(string input)
    {
        var badge = new Border
        {
            Style = (Style)FindResource("Badge"),
            Background = Brushes.Transparent,
            BorderBrush = (Brush)FindResource("CardStrokeColorDefaultBrush"),
            BorderThickness = new Thickness(1),
            Margin = new Thickness(4, 0, 0, 0),
            ToolTip = $"Takes {input} input",
            Child = new TextBlock { Text = input, FontSize = 11, Opacity = 0.8 },
        };
        return badge;
    }

    private ServedModel Ensure(ModelEntry m)
    {
        var served = Served(m);
        if (served is null)
        {
            served = new ServedModel { Path = m.Path, Enabled = false };
            Profile.Models.Add(served);
        }
        return served;
    }

    private void SetEnabled(ModelEntry m, bool enabled)
    {
        Ensure(m).Enabled = enabled;
        // Unticked models with nothing set are dropped, so the list does not fill with leftovers.
        Profile.Models.RemoveAll(s => !s.Enabled && s.Id.Length == 0 && s.Format.Length == 0 && s.MaxContext.Length == 0 && s.Think is null && s.MaxTokens is null
                                      && s.Temperature is null && s.TopP is null && s.TopK is null && s.Adapters.Count == 0);
        Changed();
    }

    /// <summary>The per-model panel: name, 4-bit format, defaults, adapters.</summary>
    private FrameworkElement BuildOptions(ModelEntry m)
    {
        var s = Served(m) ?? new ServedModel { Path = m.Path };
        var grid = new Grid { Margin = new Thickness(28, 4, 40, 10) };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(160) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        int row = 0;
        void Add(string label, FrameworkElement editor, string? help = null)
        {
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            var l = new TextBlock { Text = label, Style = (Style)FindResource("FieldLabel"), ToolTip = help };
            Grid.SetRow(l, row);
            grid.Children.Add(l);
            editor.Margin = new Thickness(0, 2, 0, 2);
            editor.ToolTip ??= help;
            Grid.SetRow(editor, row);
            Grid.SetColumn(editor, 1);
            grid.Children.Add(editor);
            row++;
        }
        TextBox Box(string text, Action<string> set, double width = 120)
        {
            var b = new TextBox { Text = text, Width = width, HorizontalAlignment = HorizontalAlignment.Left };
            b.TextChanged += (_, _) => { set(b.Text); Changed(); };
            return b;
        }

        Add("Name", Box(s.Id, v => Ensure(m).Id = v.Trim(), 240), $"The id requests use (\"model\": …). Empty uses '{m.Name}'.");
        var format = new ComboBox { MinWidth = 200, HorizontalAlignment = HorizontalAlignment.Left };
        foreach (var (text, tag) in new[] { ("Server default", ""), ("As stored / FP16", "fp16"), ("NVFP4 (4-bit)", "nvfp4"), ("MXFP4 (4-bit)", "mxfp4") })
        {
            format.Items.Add(new ComboBoxItem { Content = text, Tag = tag });
        }
        format.SelectedItem = format.Items.Cast<ComboBoxItem>().First(i => (string)i.Tag == s.Format);
        format.SelectionChanged += (_, _) => { Ensure(m).Format = (string)((ComboBoxItem)format.SelectedItem).Tag; Changed(); };
        Add("GPU format", format, "A 4-bit format serves a GPTQ-rounded copy, built beside the container the first time");

        if (m.Kind == ModelKind.Chat)
        {
            var think = new ComboBox { MinWidth = 200, HorizontalAlignment = HorizontalAlignment.Left };
            foreach (var (text, value) in new (string, bool?)[] { ("Server default", null), ("Think", true), ("Don't think", false) })
            {
                think.Items.Add(new ComboBoxItem { Content = text, Tag = value });
            }
            think.SelectedItem = think.Items.Cast<ComboBoxItem>().First(i => (bool?)i.Tag == s.Think);
            think.SelectionChanged += (_, _) => { Ensure(m).Think = (bool?)((ComboBoxItem)think.SelectedItem).Tag; Changed(); };
            Add("Reasoning", think);
            var context = new StackPanel { Orientation = Orientation.Horizontal };
            var contextChoice = new ComboBox { MinWidth = 200 };
            foreach (var (text, tag) in new[] { ("The model's own (default)", ""), ("512K tokens", "512K"), ("1M tokens", "1M"), ("Other…", "other") })
            {
                contextChoice.Items.Add(new ComboBoxItem { Content = text, Tag = tag });
            }
            contextChoice.SelectedItem = contextChoice.Items.Cast<ComboBoxItem>()
                .FirstOrDefault(i => string.Equals((string)i.Tag, s.MaxContext.Trim(), StringComparison.OrdinalIgnoreCase)) ?? contextChoice.Items[^1];
            var contextBox = Box(s.MaxContext, v => Ensure(m).MaxContext = v.Trim());
            contextBox.Margin = new Thickness(6, 0, 0, 0);
            contextBox.ToolTip = "A token count, or K and M: 1048576, 768K, 1M";
            contextBox.Visibility = ReferenceEquals(contextChoice.SelectedItem, contextChoice.Items[^1]) ? Visibility.Visible : Visibility.Collapsed;
            contextChoice.SelectionChanged += (_, _) =>
            {
                string tag = (string)((ComboBoxItem)contextChoice.SelectedItem).Tag;
                contextBox.Visibility = tag == "other" ? Visibility.Visible : Visibility.Collapsed;
                if (tag != "other")
                {
                    contextBox.Text = tag;
                }
            };
            context.Children.Add(contextChoice);
            context.Children.Add(contextBox);
            Add("Context length", context,
                "How many tokens the model can hold. Longer than the model was trained to needs the GPU memory for it: see Prompt state (KV) format under Defaults.");
            Add("Max reply tokens", Box(s.MaxTokens?.ToString(CultureInfo.InvariantCulture) ?? "", v => Ensure(m).MaxTokens = Int(v)));
            Add("Temperature", Box(Num(s.Temperature), v => Ensure(m).Temperature = Double(v)));
            Add("Top-p", Box(Num(s.TopP), v => Ensure(m).TopP = Double(v)));
            Add("Top-k", Box(s.TopK?.ToString(CultureInfo.InvariantCulture) ?? "", v => Ensure(m).TopK = Int(v)));

            var adapters = new DockPanel();
            var adapterBox = new TextBox { Text = string.Join("; ", s.Adapters) };
            var browse = new Button { Content = new TextBlock { Text = "", Style = (Style)FindResource("Icon") }, Margin = new Thickness(6, 0, 0, 0), ToolTip = "Add an adapter folder" };
            browse.Click += (_, _) =>
            {
                var dlg = new OpenFolderDialog { Title = "Entail adapter folder" };
                if (dlg.ShowDialog(Window.GetWindow(this)) == true)
                {
                    adapterBox.Text = string.Join("; ", adapterBox.Text.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Append(dlg.FolderName));
                }
            };
            adapterBox.TextChanged += (_, _) =>
            {
                Ensure(m).Adapters = adapterBox.Text.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
                Changed();
            };
            DockPanel.SetDock(browse, Dock.Right);
            adapters.Children.Add(browse);
            adapters.Children.Add(adapterBox);
            Add("Entail adapters", adapters, "Adapter folders run beside the model, separated by ';'");
        }
        grid.Children.Add(new TextBlock()); // keeps the grid non-empty for non-chat models
        return grid;
    }

    private void UpdateSelectionText()
    {
        var chosen = _found.Where(f => Served(f)?.Enabled == true).ToList();
        if (chosen.Count == 0)
        {
            SelectionText.Text = "No models chosen — tick the ones to load.";
            return;
        }
        long bytes = chosen.Sum(c => c.SizeBytes);
        var kinds = chosen.GroupBy(c => c.KindLabel).Select(g => $"{g.Count()} {g.Key.ToLowerInvariant()}");
        string fit = "";
        if (RamLimitCheck.IsChecked != true && bytes > SystemInfo.TotalRamBytes * 0.7)
        {
            fit = " — more than fits comfortably in memory; consider a RAM limit";
        }
        SelectionText.Text = $"{chosen.Count} model{(chosen.Count == 1 ? "" : "s")} chosen ({string.Join(", ", kinds)}) · {Format.Bytes(bytes)} on disk{fit}";
    }

    private void OnAddFolder(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "A folder that holds containers" };
        if (dlg.ShowDialog(Window.GetWindow(this)) == true && !Settings.ModelFolders.Contains(dlg.FolderName, StringComparer.OrdinalIgnoreCase))
        {
            Settings.ModelFolders.Add(dlg.FolderName);
            Settings.Save();
            _ = RescanAsync();
        }
    }

    private void OnAddContainer(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "A container folder (it holds index.json)" };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true) return;
        if (!File.Exists(Path.Combine(dlg.FolderName, "index.json")))
        {
            MessageBox.Show(Window.GetWindow(this), "That folder is not a container (it has no index.json). Make one with Tools ▸ encode or from-gguf.",
                "Add model", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        Settings.ExtraModels.Add(dlg.FolderName);
        Settings.Save();
        _ = RescanAsync();
    }

    // ── server state ────────────────────────────────────────────────────────

    private void OnServerChanged(object? sender, PropertyChangedEventArgs e) => RefreshServer();

    private void RefreshServer()
    {
        var server = ServerController.Instance;
        StatusText.Text = server.Detail;
        StatusDot.Fill = (Brush)FindResource(server.State switch
        {
            ServerState.Running or ServerState.External => "GoodBrush",
            ServerState.Starting or ServerState.Stopping => "WarnBrush",
            ServerState.Failed => "BadBrush",
            _ => "IdleBrush",
        });
        bool stop = server.State is ServerState.Running or ServerState.Starting;
        StartStopText.Text = server.State switch
        {
            ServerState.Stopping => "Stopping…",
            ServerState.External => server.CanStop ? "Stop server…" : "Forget server",
            _ when stop => "Stop server",
            _ => "Start server",
        };
        StartStopIcon.Text = stop ? "" : "";
        StartStopButton.IsEnabled = server.State != ServerState.Stopping;
        LoadProgress.Visibility = server.State == ServerState.Starting ? Visibility.Visible : Visibility.Collapsed;
        LoadProgress.IsIndeterminate = server.ModelsTotal == 0;
        LoadProgress.Maximum = Math.Max(1, server.ModelsTotal);
        LoadProgress.Value = server.ModelsLoaded;
        EndpointPanel.Visibility = server.IsRunning ? Visibility.Visible : Visibility.Collapsed;
        EndpointText.Text = server.BaseUrl + "/v1";
        // The build it runs, asked once each time it comes up.
        if (server.IsRunning != _versionShown)
        {
            _versionShown = server.IsRunning;
            VersionHost.Visibility = server.IsRunning ? Visibility.Visible : Visibility.Collapsed;
            if (server.IsRunning)
            {
                _ = _version.RefreshAsync();
            }
            else
            {
                _version.Clear();
            }
            // The peers as the server holds them, read again each time it comes up (and stopped: says so).
            _ = _peers.RefreshAsync();
        }
        if (!server.IsRunning && server.State != ServerState.Starting)
        {
            _changedWhileRunning = false;
        }
        if (server.State == ServerState.Failed && _lastState != ServerState.Failed)
        {
            // Show the server's output, which says why.
            AdvancedExpander.IsExpanded = true;
        }
        _lastState = server.State;
        RestartHint.Visibility = _changedWhileRunning ? Visibility.Visible : Visibility.Collapsed;
    }

    private void RefreshTools()
    {
        var found = ToolLocator.Find(ToolLocator.Server);
        ToolText.Text = found is null
            ? "amql-server was not found. Build src/Amql.Server (dotnet build) or put amql-server on PATH."
            : "Using " + found.Describe();
    }

    private void UpdateCommandLine()
    {
        var models = Profile.Models.Where(m => m.Enabled).Select(m => $"{m.EffectiveId}={m.Path}");
        CommandLineText.Text = "amql-server --config <" + string.Join(", ", models) + "> " +
                               string.Join(' ', ServerLaunch.Arguments(Profile).Select(a => a.Contains(' ') ? $"\"{a}\"" : a));
        if (ServerController.Instance.LastCommandLine is { Length: > 0 } last)
        {
            CommandLineText.Text += Environment.NewLine + Environment.NewLine + "Last started as:" + Environment.NewLine + last;
        }
    }

    private void OnConsoleLine(string line)
    {
        if (ConsoleBox.LineCount > 2000)
        {
            ConsoleBox.Text = string.Join(Environment.NewLine, ServerController.Instance.ConsoleSnapshot());
        }
        else
        {
            ConsoleBox.AppendText((ConsoleBox.Text.Length > 0 ? Environment.NewLine : "") + line);
        }
        ConsoleBox.ScrollToEnd();
        if (line.StartsWith("> ", StringComparison.Ordinal))
        {
            UpdateCommandLine();
        }
    }

    private async void OnStartStop(object sender, RoutedEventArgs e)
    {
        if (ServerController.Instance.CanStart)
        {
            ToolLocator.Refresh();
            RefreshTools();
            ConsoleBox.Clear();
        }
        await _shell.ToggleServerAsync();
    }

    private void OnOpenMonitor(object sender, RoutedEventArgs e) => _shell.OpenMonitor();

    private void OnCopyEndpoint(object sender, RoutedEventArgs e) => Clipboard.SetText(EndpointText.Text);

    private void OnCopyConsole(object sender, RoutedEventArgs e) => Clipboard.SetText(ConsoleBox.Text);
}
