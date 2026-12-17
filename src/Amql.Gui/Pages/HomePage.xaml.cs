using System.ComponentModel;
using System.Windows;
using System.Windows.Controls;
using Amql.Gui.Services;

namespace Amql.Gui.Pages;

/// <summary>The start page: the three steps to a running model, shortcuts to common tools, and what this machine has.</summary>
public partial class HomePage : UserControl
{
    private static readonly (string Glyph, string Title, string Text, string Command)[] Jobs =
    {
        ("", "Import from Hugging Face", "Download a model by URL, or use a local checkpoint folder (encode)", "encode"),
        ("", "Import a GGUF file", "Make a container from a .gguf (from-gguf)", "from-gguf"),
        ("", "Benchmark a model", "Prefill and decode tokens per second (bench)", "bench"),
        ("", "Generate from a prompt", "One-off generation with logits and traces (generate)", "generate"),
        ("", "Make a 4-bit copy", "Quantise weights to NVFP4/MXFP4 with GPTQ (quantise)", "quantise"),
        ("", "Export", "Write an HF checkpoint, GGUF or ONNX file (export)", "export"),
    };

    private readonly MainWindow _shell;

    public HomePage(MainWindow shell)
    {
        _shell = shell;
        InitializeComponent();
        WheelScrolling.Attach(PageScroll);
        foreach (var job in Jobs)
        {
            var button = new Button
            {
                Width = 320,
                Height = 84,
                VerticalContentAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 10, 10),
                Padding = new Thickness(14, 12, 14, 12),
                HorizontalContentAlignment = HorizontalAlignment.Left,
            };
            var row = new DockPanel();
            var icon = new TextBlock { Text = job.Glyph, Style = (Style)FindResource("Icon"), FontSize = 22, Margin = new Thickness(0, 0, 14, 0) };
            DockPanel.SetDock(icon, Dock.Left);
            row.Children.Add(icon);
            var text = new StackPanel();
            text.Children.Add(new TextBlock { Text = job.Title, FontWeight = FontWeights.SemiBold });
            text.Children.Add(new TextBlock { Text = job.Text, Style = (Style)FindResource("Caption") });
            row.Children.Add(text);
            button.Content = row;
            string command = job.Command;
            button.Click += (_, _) => _shell.OpenCommand(command);
            Shortcuts.Children.Add(button);
        }

        RamText.Text = $"{Format.Bytes(SystemInfo.TotalRamBytes)} installed";
        ServerController.Instance.PropertyChanged += OnServerChanged;
        RefreshServer();
        RemoteServers.Changed += () => _ = RefreshRemotesAsync();
        NodeStatsHub.Start();
        NodeStatsHub.Updated += ShowLoad;
        IsVisibleChanged += async (_, _) =>
        {
            if (IsVisible)
            {
                await RefreshAsync();
            }
        };
    }

    private async Task RefreshAsync()
    {
        _ = RefreshRemotesAsync();
        var cli = ToolLocator.Find(ToolLocator.Cli);
        var server = ToolLocator.Find(ToolLocator.Server);
        CliText.Text = cli?.Describe() ?? "Not found — build src/Amql.Cli or put amql-cli on PATH";
        ServerToolText.Text = server?.Describe() ?? "Not found — build src/Amql.Server or put amql-server on PATH";

        var gpu = await SystemInfo.SampleGpuAsync();
        GpuText.Text = gpu is null
            ? "No NVIDIA GPU found — models run on the CPU"
            : $"{gpu.Name} · {Format.Bytes(gpu.TotalBytes)} ({Format.Bytes(gpu.TotalBytes - gpu.UsedBytes)} free)";

        var models = await ModelLibrary.ScanAsync(AppSettings.Current);
        int chosen = AppSettings.Current.Server.Models.Count(m => m.Enabled);
        var byKind = models.Where(m => m.Kind != ModelKind.Unservable).GroupBy(m => m.KindLabel)
            .Select(g => $"{g.Count()} {g.Key.ToLowerInvariant()}");
        ModelsText.Text = models.Count == 0
            ? "No models found yet. Add the folder that holds your containers, or import one below."
            : $"Found {string.Join(", ", byKind)}. {(chosen == 0 ? "None chosen to load yet." : $"{chosen} chosen to load.")}";
    }

    // ── remote servers ──────────────────────────────────────────────────────

    /// <summary>Each remote server with whether it answers; a click opens its page.</summary>
    private readonly List<(RemoteServer Server, Windows.UtilisationMeter Meter, TextBlock Percent, Windows.RequestBars Bars)> _load = new();

    /// <summary>Each remote row's utilisation and requests-per-minute bars, from the shared sampler. Every row's bars share one
    /// scale, so they compare how the traffic is split between the servers.</summary>
    private void ShowLoad()
    {
        var rows = _load.Select(l => (Row: l, Node: NodeStatsHub.Find(l.Server))).ToList();
        long scale = Math.Max(1, rows.Where(r => r.Node is not null).SelectMany(r => r.Node!.RequestsPerMinute).DefaultIfEmpty(0).Max());
        foreach (var (row, node) in rows)
        {
            if (node is null)
            {
                continue;
            }
            row.Meter.Set(node.Utilisation);
            row.Percent.Text = node.Utilisation is { } u ? $"{u:0}%" : "–";
            var avg = node.Averages();
            row.Meter.ToolTip = row.Percent.ToolTip = node.Utilisation is { } now
                ? $"{node.UtilisationSource} {now:0}% now" + (avg.Utilisation is { } a ? $", {a:0}% on average" : "") +
                  $" · {node.Active} generating · {node.TokensPerSecond:0} tok/s"
                : "Not known yet";
            row.Bars.Set(node.RequestsPerMinute, scale);
        }
    }

    private async Task RefreshRemotesAsync()
    {
        _load.Clear();
        var remotes = RemoteServers.All;
        RemoteRows.Children.Clear();
        if (remotes.Count == 0)
        {
            RemoteRows.Children.Add(new TextBlock
            {
                Text = "None yet. Connect to an amql-server running on another machine to load and unload its models, send it models from here, " +
                       "run models across servers from it and watch its machine. This computer's own server is not affected.",
                Style = (Style)FindResource("Caption"),
                TextWrapping = TextWrapping.Wrap,
            });
            return;
        }
        var states = new List<(RemoteServer Server, System.Windows.Shapes.Ellipse Dot, TextBlock State)>();
        foreach (var r in remotes)
        {
            var server = r;
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
            var open = new Button { Content = "Open", Padding = new Thickness(12, 2, 12, 2) };
            open.Click += (_, _) => _shell.OpenRemote(server);
            DockPanel.SetDock(open, Dock.Right);
            row.Children.Add(open);
            var bars = new Windows.RequestBars { Margin = new Thickness(12, 0, 12, 0), VerticalAlignment = VerticalAlignment.Center };
            DockPanel.SetDock(bars, Dock.Right);
            row.Children.Add(bars);
            var load = new StackPanel { Width = 64, VerticalAlignment = VerticalAlignment.Center };
            var percent = new TextBlock { Text = "–", Style = (Style)FindResource("Caption"), HorizontalAlignment = HorizontalAlignment.Right };
            var meter = new Windows.UtilisationMeter { Width = 64, Margin = new Thickness(0, 2, 0, 0) };
            load.Children.Add(percent);
            load.Children.Add(meter);
            DockPanel.SetDock(load, Dock.Right);
            row.Children.Add(load);
            _load.Add((server, meter, percent, bars));
            var dot = new System.Windows.Shapes.Ellipse
            {
                Width = 10, Height = 10, Margin = new Thickness(0, 0, 10, 0), VerticalAlignment = VerticalAlignment.Center,
                Fill = (System.Windows.Media.Brush)FindResource("IdleBrush"),
            };
            row.Children.Add(dot);
            var text = new StackPanel();
            text.Children.Add(new TextBlock { Text = server.Label, FontWeight = FontWeights.SemiBold });
            var state = new TextBlock { Text = server.Settings.Url + " · asking…", Style = (Style)FindResource("Caption") };
            text.Children.Add(state);
            row.Children.Add(text);
            RemoteRows.Children.Add(row);
            states.Add((server, dot, state));
        }
        ShowLoad();
        await Task.WhenAll(states.Select(async s =>
        {
            var models = await s.Server.Client.GetModelInfosAsync();
            s.Dot.Fill = (System.Windows.Media.Brush)FindResource(models.Ok ? "GoodBrush" : models.Status == 0 ? "IdleBrush" : "BadBrush");
            s.State.Text = s.Server.Settings.Url + " · " + (models.Ok
                ? $"{models.Value!.Count} model{(models.Value!.Count == 1 ? "" : "s")}, {models.Value!.Count(m => m.State == "loaded")} loaded"
                : models.Status == 401 ? "the API key was refused" : "no answer");
        }));
    }

    private void OnConnectRemote(object sender, RoutedEventArgs e)
    {
        var dialog = new Dialogs.RemoteServerDialog(null) { Owner = Window.GetWindow(this) };
        if (dialog.ShowDialog() == true && dialog.Server is { } server)
        {
            _shell.OpenRemote(server);
        }
    }

    private void OnServerChanged(object? sender, PropertyChangedEventArgs e) => RefreshServer();

    private void RefreshServer()
    {
        var server = ServerController.Instance;
        ServerText.Text = server.State switch
        {
            ServerState.Running or ServerState.External => $"{server.Detail}. Clients connect to {server.BaseUrl}/v1.",
            ServerState.Starting => server.Detail,
            ServerState.Failed => server.Detail,
            _ => "Loads the chosen models and serves them at an OpenAI-compatible endpoint.",
        };
        StartButton.Content = server.State switch
        {
            ServerState.Running or ServerState.Starting => "Stop server",
            ServerState.Stopping => "Stopping…",
            ServerState.External => server.CanStop ? "Stop server…" : "Forget server",
            _ => "Start server",
        };
        StartButton.IsEnabled = server.State != ServerState.Stopping;
        if (IsLoaded)
        {
            }
    }

    private void OnChooseModels(object sender, RoutedEventArgs e) => _shell.Navigate("server");

    private async void OnStart(object sender, RoutedEventArgs e) => await _shell.ToggleServerAsync();

    private void OnChat(object sender, RoutedEventArgs e) => _shell.Navigate("chat");

    private void OnCodingAgent(object sender, RoutedEventArgs e) =>
        new Dialogs.CodingAgentDialog { Owner = Window.GetWindow(this) }.ShowDialog();

    private void OnMonitor(object sender, RoutedEventArgs e) => _shell.OpenMonitor();
}
