using System.ComponentModel;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Pages;
using Amql.Gui.Services;
using Amql.Gui.Windows;

namespace Amql.Gui;

/// <summary>
/// The shell: a navigation rail on the left (with the server's state always
/// in view), and the selected page on the right. Pages are built on first
/// visit and kept, so a half-typed chat or command form survives switching.
/// </summary>
public partial class MainWindow : Window
{
    private sealed record NavEntry(string Key, string Glyph, string Title, Func<FrameworkElement> Create);

    private readonly List<NavEntry> _entries;
    private readonly Dictionary<string, FrameworkElement> _pages = new();
    private ServerMonitorWindow? _monitor;
    private readonly Dictionary<string, ServerMonitorWindow> _remoteMonitors = new(StringComparer.Ordinal);

    /// <summary>A remote server's page key: <c>remote:</c> and its id.</summary>
    public static string RemoteKey(RemoteServer server) => "remote:" + server.Settings.Id;

    public MainWindow()
    {
        InitializeComponent();
        _entries = new()
        {
            new("home", "", "Home", () => new HomePage(this)),
            new("dashboard", "", "Dashboard", () => new DashboardPage(this)),
            new("server", "", "Server", () => new ServerPage(this)),
            new("chat", "", "Playground", () => new PlaygroundPage(this)),
            new("pipeline", "\uE9D5", "Pipeline", () => new PipelinePage(this)),
            new("train", "", "Train", () => new TrainPage()),
            new("tokenizer", "\uE8D2", "Tokenizer", () => new TokenizerPage(this)),
            new("classify", "\uE71C", "Classify", () => new ClassifyPage(this)),
            new("validate", "\uE9D9", "Validate", () => new ValidatePage(this)),
            new("persona", "\uE77B", "Persona", () => new PersonaPage(this)),
            new("tools", "", "Tools", () => new ToolsPage()),
            new("explorer", "", "Explorer", () => new ExplorerPage(this)),
        };
        BuildNav();
        RemoteServers.Changed += OnRemoteServersChanged;

        ApplySavedBounds();
        ServerController.Instance.PropertyChanged += OnServerChanged;
        RefreshServerState();
        Navigate(AppSettings.Current.LastPage ?? "home");
        OpenPipelineLeftOpen();
        Loaded += async (_, _) => await ServerController.Instance.DetectExternalAsync(AppSettings.Current.Server);
    }

    /// <summary>The rail: the app's pages, then one entry per remote server.</summary>
    private void BuildNav()
    {
        NavList.Items.Clear();
        foreach (var entry in _entries)
        {
            NavList.Items.Add(NavItem(entry));
        }
        var remotes = RemoteServers.All;
        if (remotes.Count > 0)
        {
            NavList.Items.Add(new ListBoxItem
            {
                Content = new TextBlock { Text = "REMOTE SERVERS", Style = (Style)FindResource("Caption"), FontSize = 11, Margin = new Thickness(2, 10, 0, 0) },
                IsEnabled = false,
                Focusable = false,
            });
        }
        foreach (var remote in remotes)
        {
            var server = remote;
            NavList.Items.Add(NavItem(new NavEntry(RemoteKey(server), "", server.Label, () => new RemoteServerPage(this, server))));
        }
    }

    private ListBoxItem NavItem(NavEntry entry)
    {
        var row = new StackPanel { Orientation = Orientation.Horizontal };
        row.Children.Add(new TextBlock { Text = entry.Glyph, Style = (Style)FindResource("Icon"), FontSize = 16, Margin = new Thickness(0, 0, 12, 0) });
        row.Children.Add(new TextBlock { Text = entry.Title, FontSize = 14, VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis, MaxWidth = 160 });
        return new ListBoxItem { Content = row, Tag = entry, ToolTip = entry.Key.StartsWith("remote:", StringComparison.Ordinal) ? entry.Title : null };
    }

    /// <summary>A remote server added, renamed or removed: the rail is built again, and a removed one's page and monitor go.</summary>
    private void OnRemoteServersChanged()
    {
        string? current = (NavList.SelectedItem as ListBoxItem)?.Tag is NavEntry e ? e.Key : null;
        var live = RemoteServers.All.Select(RemoteKey).ToHashSet(StringComparer.Ordinal);
        foreach (var key in _pages.Keys.Where(k => k.StartsWith("remote:", StringComparison.Ordinal) && !live.Contains(k)).ToList())
        {
            _pages.Remove(key);
            if (_remoteMonitors.Remove(key, out var monitor))
            {
                monitor.Close();
            }
        }
        _navigating = true;
        BuildNav();
        _navigating = false;
        Navigate(current is not null && (live.Contains(current) || !current.StartsWith("remote:", StringComparison.Ordinal)) ? current : "home");
    }

    private bool _navigating;

    /// <summary>Puts the window where it was last time, if that is still on a screen.</summary>
    private void ApplySavedBounds()
    {
        if (AppSettings.Current.WindowBounds is [var left, var top, var width, var height]
            && width >= MinWidth && height >= MinHeight
            && left >= SystemParameters.VirtualScreenLeft && top >= SystemParameters.VirtualScreenTop
            && left + 100 <= SystemParameters.VirtualScreenLeft + SystemParameters.VirtualScreenWidth
            && top + 100 <= SystemParameters.VirtualScreenTop + SystemParameters.VirtualScreenHeight)
        {
            WindowStartupLocation = WindowStartupLocation.Manual;
            Left = left;
            Top = top;
            Width = width;
            Height = height;
        }
        if (AppSettings.Current.WindowMaximized)
        {
            WindowState = WindowState.Maximized;
        }
    }

    public ToolsPage Tools => (ToolsPage)Page("tools");

    /// <summary>Shows a page by key (home, server, chat, train, tools, explorer).</summary>
    public FrameworkElement Navigate(string key)
    {
        var item = NavList.Items.Cast<ListBoxItem>().FirstOrDefault(i => i.Tag is NavEntry e && e.Key == key)
                   ?? (ListBoxItem)NavList.Items[0];
        NavList.SelectedItem = item;
        return Page(((NavEntry)item.Tag).Key);
    }

    /// <summary>Shows a page with what the settings say now, so it shows what another page just put there (the Classify
    /// page's "Train on this"): a kept page that can reload its form does; any other is dropped and built afresh.</summary>
    public FrameworkElement OpenFresh(string key)
    {
        if (_pages.TryGetValue(key, out var kept) && kept is IReloadsSettings reloads)
        {
            reloads.ReloadFromSettings();
            return Navigate(key);
        }
        if (_pages.Remove(key, out var old) && PageHost.Content == old)
        {
            PageHost.Content = null;
        }
        _navigating = true;
        NavList.SelectedItem = null;
        _navigating = false;
        return Navigate(key);
    }

    /// <summary>Opens the Tools page on one command.</summary>
    public void OpenCommand(string command)
    {
        Navigate("tools");
        Tools.SelectCommandByName(command);
    }

    private Pages.DrafterPage? _drafter;

    /// <summary>Opens the Drafter page on its own (from the Tools page): it is not in the rail, so no rail entry is selected.</summary>
    public void OpenDrafter()
    {
        _drafter ??= new Pages.DrafterPage();
        _navigating = true;
        NavList.SelectedItem = null;
        _navigating = false;
        PageHost.Content = _drafter;
    }

    /// <summary>Opens the Train page with these settings in its form (from the Tokenizer page: pre-training, or a re-training stage).</summary>
    public void OpenTrain(Training.TrainingSettings settings)
    {
        if (Navigate("train") is TrainPage train)
        {
            train.Prefill(settings);
        }
    }

    /// <summary>Opens the Train page with its Persona group filled with this spec (the Persona page's Train with this…).</summary>
    public void OpenTrainPersona(string container, string spec)
    {
        if (Navigate("train") is TrainPage train)
        {
            train.PrefillPersona(container, spec);
        }
    }

    private FrameworkElement Page(string key)
    {
        if (!_pages.TryGetValue(key, out var page))
        {
            var entry = _entries.FirstOrDefault(e => e.Key == key)
                        ?? NavList.Items.Cast<ListBoxItem>().Select(i => i.Tag).OfType<NavEntry>().First(e => e.Key == key);
            page = entry.Create();
            _pages[key] = page;
        }
        return page;
    }

    private void OnNavigate(object sender, SelectionChangedEventArgs e)
    {
        if (_navigating)
        {
            return;
        }
        if (NavList.SelectedItem is ListBoxItem { Tag: NavEntry entry })
        {
            PageHost.Content = Page(entry.Key);
            AppSettings.Current.LastPage = entry.Key;
        }
    }

    // ── server ──────────────────────────────────────────────────────────────

    private void OnServerChanged(object? sender, PropertyChangedEventArgs e) => RefreshServerState();

    private void RefreshServerState()
    {
        var server = ServerController.Instance;
        ServerDetailText.Text = server.Detail;
        ServerDetailText.ToolTip = server.Detail;
        ServerDot.Fill = (Brush)FindResource(server.State switch
        {
            ServerState.Running or ServerState.External => "GoodBrush",
            ServerState.Starting or ServerState.Stopping => "WarnBrush",
            ServerState.Failed => "BadBrush",
            _ => "IdleBrush",
        });
        ServerToggleButton.Content = server.State switch
        {
            ServerState.Running or ServerState.Starting => "Stop",
            ServerState.Stopping => "Stopping…",
            ServerState.External => server.CanStop ? "Stop…" : "Forget",
            _ => "Start",
        };
        ServerToggleButton.IsEnabled = server.State != ServerState.Stopping;
    }

    private async void OnToggleServer(object sender, RoutedEventArgs e) => await ToggleServerAsync();

    /// <summary>Starts the server with the chosen models, or stops it.</summary>
    public async Task ToggleServerAsync()
    {
        var server = ServerController.Instance;
        try
        {
            if (server.State == ServerState.External)
            {
                if (!server.CanStop)
                {
                    server.Detach();
                    return;
                }
                // Not started here: stopping it may end someone else's work, so say so and offer to only forget it.
                var answer = MessageBox.Show(this,
                    $"This server was started outside AMQL Studio (process {server.ExternalProcessId}).\n\n" +
                    "Yes: stop it (anything using it loses its connection).\nNo: only forget it here; it keeps running.",
                    "Stop the server?", MessageBoxButton.YesNoCancel, MessageBoxImage.Question, MessageBoxResult.Cancel);
                if (answer == MessageBoxResult.Yes)
                {
                    await server.StopAsync();
                }
                else if (answer == MessageBoxResult.No)
                {
                    server.Detach();
                }
            }
            else if (server.CanStop)
            {
                await server.StopAsync();
            }
            else if (server.CanStart)
            {
                var profile = AppSettings.Current.Server;
                if (!profile.Models.Any(m => m.Enabled) && !profile.Cluster.AcceptJoins)
                {
                    // Nothing chosen yet: the Server page is where models are picked.
                    Navigate("server");
                    MessageBox.Show(this, "Tick the models you want to load, then press Start.", "AMQL Studio",
                        MessageBoxButton.OK, MessageBoxImage.Information);
                    return;
                }
                AppSettings.Current.Save();
                ToolLocator.Refresh();      // pick up a build made since the app started
                await server.StartAsync(profile);
            }
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "AMQL Studio", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    private void OnOpenMonitor(object sender, RoutedEventArgs e) => OpenMonitor();

    private void OnAbout(object sender, RoutedEventArgs e) => new Dialogs.AboutDialog { Owner = this }.ShowDialog();

    public void OpenMonitor()
    {
        if (_monitor is { IsLoaded: true })
        {
            _monitor.Activate();
            return;
        }
        // Not owned: the monitor is a window of its own that can sit on another screen or behind this one.
        _monitor = new ServerMonitorWindow();
        _monitor.Show();
    }

    /// <summary>Opens (or brings forward) the monitor of a remote server.</summary>
    public void OpenMonitor(RemoteServer server)
    {
        string key = RemoteKey(server);
        if (_remoteMonitors.TryGetValue(key, out var open) && open.IsLoaded)
        {
            open.Activate();
            return;
        }
        var monitor = new ServerMonitorWindow(server);
        monitor.Closed += (_, _) => _remoteMonitors.Remove(key);
        _remoteMonitors[key] = monitor;
        monitor.Show();
    }

    /// <summary>Opens the page of a remote server.</summary>
    public void OpenRemote(RemoteServer server) => Navigate(RemoteKey(server));

    /// <summary>
    /// A training run does not end with the window: it is paused (it saves at the end of
    /// its step and exits by itself) or left going, to be followed again from the Train
    /// page next time. False when the user would rather keep the app open.
    /// </summary>
    private bool ConfirmCloseWhileTraining()
    {
        var training = Training.TrainingSession.Instance;
        if (!training.IsActive || !training.OwnsProcess)
        {
            return true;
        }
        var answer = MessageBox.Show(this,
            "A training run is going.\n\n" +
            "Yes: pause it. It stops at the end of the current step, saves, and can be resumed from the Train page.\n" +
            "No: leave it training in the background. The Train page shows it again next time (Follow, in the list of runs).\n" +
            "Cancel: keep AMQL Studio open.",
            "AMQL Studio", MessageBoxButton.YesNoCancel, MessageBoxImage.Question, MessageBoxResult.Cancel);
        if (answer == MessageBoxResult.Cancel)
        {
            return false;
        }
        if (answer == MessageBoxResult.Yes)
        {
            training.PauseOnExit();
        }
        return true;
    }

    /// <summary>
    /// A tokenizer run started here is left going when the window closes (its log and
    /// control.json are in its folder, and the Tokenizer page follows it again next
    /// time). False when the user would rather keep the app open.
    /// </summary>
    private bool ConfirmCloseWhileTokenizing()
    {
        var session = Tokenizing.TokenizerTools.Session;
        if (!session.IsActive || !session.OwnsProcess)
        {
            return true;
        }
        var answer = MessageBox.Show(this,
            "A tokenizer run is going.\n\n" +
            "OK: leave it running. The Tokenizer page follows it again next time (Follow, in the list of runs).\n" +
            "Cancel: keep AMQL Studio open.",
            "AMQL Studio", MessageBoxButton.OKCancel, MessageBoxImage.Question, MessageBoxResult.Cancel);
        return answer == MessageBoxResult.OK;
    }

    /// <summary>
    /// A pipeline Studio is running all of: it stops advancing while Studio is closed (the stage running is left to the
    /// prompts that follow), and carries on when Studio is opened again. False when the user would rather keep it open.
    /// </summary>
    /// <summary>The pipeline left open is followed from the start (a stage left running, Run all carrying on), not only
    /// once its page is visited.</summary>
    private static void OpenPipelineLeftOpen()
    {
        var runner = Pipeline.PipelineRunner.Instance;
        if (runner.Pipeline is null && AppSettings.Current.Pipeline.Open is { } open && Pipeline.PipelineStore.IsPipeline(open))
        {
            try
            {
                runner.Open(open);
            }
            catch (Exception e) when (e is System.IO.IOException or System.IO.InvalidDataException or UnauthorizedAccessException)
            {
                // the page says so when it is opened
            }
        }
    }

    private bool ConfirmCloseWhilePipelineRuns()
    {
        var runner = Pipeline.PipelineRunner.Instance;
        if (runner.Pipeline is { ServerPipeline: not null } handed && handed.Orchestrator == Pipeline.PipelineOrchestrators.LocalServer
            && AppSettings.Current.Server.StopOnExit && ServerController.Instance.IsRunning)
        {
            var stop = MessageBox.Show(this,
                $"{handed.Name} is handed to this computer's server, which Studio stops as it closes (Server: stop it on exit).\n\n" +
                "OK: close. The run going on its server carries on, but no more stages start and its result is not put into the store; " +
                "continue the pipeline when Studio is open again.\n" +
                "Cancel: keep AMQL Studio open.",
                "AMQL Studio", MessageBoxButton.OKCancel, MessageBoxImage.Warning, MessageBoxResult.Cancel);
            return stop == MessageBoxResult.OK;
        }
        if (runner.Pipeline is not { RunAll: true } pipeline || !runner.StudioOrchestrates)
        {
            return true;
        }
        var answer = MessageBox.Show(this,
            $"{pipeline.Name} is running all its stages, from this window.\n\n" +
            "OK: close. No stage starts while Studio is closed; opened again, the pipeline follows the stage left running and carries on.\n" +
            "Cancel: keep AMQL Studio open.",
            "AMQL Studio", MessageBoxButton.OKCancel, MessageBoxImage.Question, MessageBoxResult.Cancel);
        return answer == MessageBoxResult.OK;
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        base.OnClosing(e);
        if (_pages.TryGetValue("tools", out var tools) && !((ToolsPage)tools).ConfirmClose())
        {
            e.Cancel = true;
            return;
        }
        if (!ConfirmCloseWhilePipelineRuns() || !ConfirmCloseWhileTraining() || !ConfirmCloseWhileTokenizing())
        {
            e.Cancel = true;
            return;
        }
        // A classification run started here is paused: it finishes the rows in flight, closes its blocks and exits by
        // itself, and the Classify page's list of runs resumes it.
        if (Classify.ClassifySession.Instance is { IsActive: true, OwnsProcess: true } classify)
        {
            classify.PauseOnExit();
        }
        // A validation started here is asked to stop after its batch: it writes its report of the rows scored and exits.
        Training.ValidationSession.Instance.StopOnExit();
        Pipeline.PipelineRunner.Instance.Save();
        var bounds = WindowState == WindowState.Normal ? new Rect(Left, Top, Width, Height) : RestoreBounds;
        AppSettings.Current.WindowBounds = new[] { bounds.Left, bounds.Top, bounds.Width, bounds.Height };
        AppSettings.Current.WindowMaximized = WindowState == WindowState.Maximized;
        AppSettings.Current.Save();
        _monitor?.Close();
        foreach (var monitor in _remoteMonitors.Values.ToList())
        {
            monitor.Close();
        }
        if (AppSettings.Current.Server.StopOnExit)
        {
            ServerController.Instance.StopNow();
        }
    }
}

/// <summary>A page that can fill its form from the settings again after another page changed them.</summary>
public interface IReloadsSettings
{
    void ReloadFromSettings();
}
