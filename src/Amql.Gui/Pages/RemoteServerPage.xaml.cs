using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Amql.Gui.Services;

namespace Amql.Gui.Pages;

/// <summary>
/// One remote amql-server: its machine (CPU, memory, GPUs, the store's disk, from <c>GET /amql/system</c>), its models
/// with load, unload, remove and run across servers, the containers in its store (add one as a model, delete one,
/// send one from this computer), and the Clusters card the Server page shows, over this server and its own partners.
/// Polled every two seconds while on screen.
/// </summary>
public partial class RemoteServerPage : UserControl
{
    private readonly MainWindow _shell;
    private readonly RemoteServer _server;
    private readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromSeconds(2) };
    private bool _polling;
    private bool _answers;
    private int _tick;
    private string _modelsShown = "";
    private string _storeShown = "";
    private StoreListing? _store;
    private readonly ServerVersionPanel _version;
    private readonly ServerPeersPanel _peers;

    public RemoteServerPage(MainWindow shell, RemoteServer server)
    {
        _shell = shell;
        _server = server;
        InitializeComponent();
        WheelScrolling.Attach(PageScroll);
        _version = new ServerVersionPanel(() => _server.Client, server.Label);
        VersionHost.Content = _version;
        _peers = new ServerPeersPanel(() => _server.Client);
        PeersHost.Content = _peers;
        ShowTitle();
        ClusterCard.Attach(server.Cluster, () => _answers, null,
            "Run a chat model across the GPUs of several AMQL servers, coordinated by this one, with the network button beside it above. " +
            "Each server here must accept cluster joins, hold the same cluster key, and have the same container (send it to each).");
        RemoteServers.Changed += ShowTitle;
        _timer.Tick += async (_, _) => await PollAsync();
        IsVisibleChanged += async (_, _) =>
        {
            if (IsVisible)
            {
                _timer.Start();
                await PollAsync();
            }
            else
            {
                _timer.Stop();
            }
        };
        Unloaded += (_, _) => _timer.Stop();
    }

    public RemoteServer Server => _server;

    private void ShowTitle()
    {
        TitleText.Text = _server.Label;
    }

    private Brush Res(string key) => (Brush)FindResource(key);

    // ── polling ─────────────────────────────────────────────────────────────

    private async void OnRefresh(object sender, RoutedEventArgs e)
    {
        _modelsShown = _storeShown = "";
        _tick = 0;
        await PollAsync();
    }

    private async Task PollAsync()
    {
        if (_polling)
        {
            return;
        }
        _polling = true;
        try
        {
            var client = _server.Client;
            var models = await client.GetRemoteModelsAsync();
            bool answered = models.Ok;
            if (answered != _answers)
            {
                _answers = answered;
                ClusterCard.UpdatePolling();
            }
            ShowState(models);
            if (models.Ok)
            {
                ShowModels(models.Value!);
                var system = await client.GetSystemAsync();
                ShowSystem(system);
                if (_tick % 5 == 0)
                {
                    await _version.RefreshAsync();
                    // The peers as the server holds them (each peer's /health probed by the server).
                    await _peers.RefreshAsync();
                }
                if (_tick++ % 3 == 0)
                {
                    var store = await client.GetStoreAsync();
                    ShowStore(store);
                }
            }
            else
            {
                _version.Clear();
            }
        }
        finally
        {
            _polling = false;
        }
    }

    private void ShowState(ApiResult<IReadOnlyList<RemoteModel>> models)
    {
        if (models.Ok)
        {
            int loaded = models.Value!.Count(m => m.Info.State == "loaded");
            StateDot.Fill = Res("GoodBrush");
            StateText.Text = $"{_server.Settings.Url} · {models.Value!.Count} model{(models.Value!.Count == 1 ? "" : "s")}, {loaded} loaded";
            return;
        }
        StateDot.Fill = Res(models.Status == 0 ? "IdleBrush" : "BadBrush");
        StateText.Text = models.Status switch
        {
            0 => $"{_server.Settings.Url} does not answer: {models.Error}",
            401 => $"{_server.Settings.Url} refused the API key: edit it with the pencil button",
            _ => $"{_server.Settings.Url}: {models.Error}",
        };
        HostText.Text = CpuText.Text = GpuText.Text = ProcessText.Text = StoreDiskText.Text = "–";
    }

    private void ShowSystem(ApiResult<HostSystem> result)
    {
        if (!result.Ok)
        {
            HostText.Text = result.RouteMissing ? "This server's build does not report its machine: update its amql-server" : result.Error ?? "–";
            CpuText.Text = GpuText.Text = ProcessText.Text = StoreDiskText.Text = "–";
            return;
        }
        var s = result.Value!;
        HostText.Text = $"{s.Host} · {s.Os} · {s.Processors} logical processors" +
                        (s.UptimeSeconds is { } up ? $" · server up {Format.Duration(TimeSpan.FromSeconds(up))}" : "");
        CpuText.Text = (s.CpuPercent is { } cpu ? $"CPU {cpu:0}%" : "CPU –") +
                       (s.MemoryTotalBytes is { } total
                           ? s.MemoryAvailableBytes is { } free
                               ? $" · memory {Format.Bytes(total - free)} of {Format.Bytes(total)} in use"
                               : $" · {Format.Bytes(total)} memory"
                           : "");
        GpuText.Text = s.Gpus.Count == 0
            ? "No NVIDIA GPU found (or nvidia-smi is not on the server's PATH)"
            : string.Join(Environment.NewLine, s.Gpus.Select(GpuLine));
        ProcessText.Text = (s.ProcessId is { } pid ? $"pid {pid}" : "") +
                           (s.ProcessWorkingSetBytes is { } ws ? $" · {Format.Bytes(ws)} memory" : "") +
                           (s.ProcessGpuBytes is { } g ? $" · {Format.Bytes(g)} on the GPU" : "");
        StoreDiskText.Text = s.StorePath is { } store
            ? $"{store}" + (s.StoreFreeBytes is { } f ? $" · {Format.Bytes(f)} free" : "")
            : "None: start the server with --model-store <folder> to send models to it";
    }

    public static string GpuLine(HostGpu g) =>
        $"{g.Index}: {g.Name}" +
        (g.UtilisationPercent is { } u ? $" · {u}% busy" : "") +
        (g.TotalBytes is { } t ? $" · {Format.Bytes(g.UsedBytes ?? 0)} of {Format.Bytes(t)}{(g.Unified ? " (shared with the system)" : "")}" : "") +
        (g.TemperatureC is { } c ? $" · {c}°C" : "") +
        (g.PowerWatts is { } w ? $" · {w:0} W" : "");

    // ── models ──────────────────────────────────────────────────────────────

    private void ShowModels(IReadOnlyList<RemoteModel> models)
    {
        string shown = string.Join("\n", models.Select(m => $"{m.Id}|{m.Info.State}|{m.Info.Error}|{m.Info.InFlight}|{string.Join(",", m.Capabilities)}|{m.Info.Cluster?.State}"));
        if (shown == _modelsShown)
        {
            return;
        }
        _modelsShown = shown;
        ModelRows.Children.Clear();
        if (models.Count == 0)
        {
            ModelRows.Children.Add(new TextBlock
            {
                Text = "None. Add one from the containers below, or send one from this computer.",
                Style = (Style)FindResource("Caption"),
            });
            return;
        }
        foreach (var m in models)
        {
            ModelRows.Children.Add(ModelRow(m));
        }
    }

    private FrameworkElement ModelRow(RemoteModel m)
    {
        var info = m.Info;
        var row = new DockPanel { Margin = new Thickness(0, 3, 0, 3) };
        row.Children.Add(Dot(info.State switch
        {
            "loaded" => "GoodBrush",
            "loading" or "waiting" or "unloading" => "WarnBrush",
            "failed" => "BadBrush",
            _ => "IdleBrush",
        }));
        var buttons = new StackPanel { Orientation = Orientation.Horizontal };
        bool loaded = info.State is "loaded" or "loading" or "waiting";
        buttons.Children.Add(TextButton(loaded ? "Unload" : "Load",
            loaded ? "Free its memory; it stays listed and loads again at its next request" : "Load it now",
            () => RunModelAction(m.Id, loaded ? "unloading" : "loading",
                c => loaded ? Wrap(c.UnloadModelAsync(m.Id)) : Wrap(c.LoadModelAsync(m.Id)))));
        if (m.IsMicromodel)
        {
            buttons.Children.Add(IconButton("", "Open the micromodel: live counters, versions, try a prediction",
                () => new Dialogs.MicroModelWindow(() => _server.Client, m.Id, _server.Label) { Owner = Window.GetWindow(this) }.Show()));
        }
        else
        {
            var across = IconButton("", m.IsChat || m.Capabilities.Count == 0 ? "Run across servers…" : "Only chat models run across servers",
                () => ClusterCard.RunAcrossServers(new ClusterRun(m.Id, null)));
            across.IsEnabled = m.IsChat || m.Capabilities.Count == 0;
            buttons.Children.Add(across);
            buttons.Children.Add(IconButton("\uE9E9", "Model settings: drafters, replies, memory and tool rules, kept in its container",
                () => new Dialogs.ModelSettingsWindow(new Explorer.ServerModelSource(_server.Client, _server.Label, m.Id)) { Owner = Window.GetWindow(this) }.Show()));
        }
        buttons.Children.Add(IconButton("", "Remove it from the server (its container stays on disk)", () =>
        {
            if (MessageBox.Show(Window.GetWindow(this), $"Remove {m.Id} from {_server.Label}?\n\nIt is unloaded and taken off the server's list. Its container stays on disk.",
                    "Remove model", MessageBoxButton.OKCancel, MessageBoxImage.Question) == MessageBoxResult.OK)
            {
                RunModelAction(m.Id, "removing", c => Wrap(c.RemoveModelAsync(m.Id)));
            }
        }));
        DockPanel.SetDock(buttons, Dock.Right);
        row.Children.Add(buttons);
        var text = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        var name = new StackPanel { Orientation = Orientation.Horizontal };
        name.Children.Add(new TextBlock { Text = m.Id, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center });
        if (m.IsMicromodel)
        {
            name.Children.Add(MicroBadge());
        }
        text.Children.Add(name);
        text.Children.Add(new TextBlock
        {
            Text = string.Join(" · ", new[]
            {
                info.State,
                m.Capabilities.Count > 0 && !m.IsMicromodel ? string.Join(", ", m.Capabilities) : "",
                info.InFlight > 0 ? $"{info.InFlight} in flight" : "",
                info.Cluster is { } c ? $"across servers: {c.State}" : "",
                info.Error ?? "",
            }.Where(x => x.Length > 0)),
            Style = (Style)FindResource("Caption"),
            TextWrapping = TextWrapping.Wrap,
            Foreground = info.Error is not null ? Res("BadBrush") : Res("TextFillColorSecondaryBrush"),
        });
        row.Children.Add(text);
        return row;
    }

    private static async Task<ApiResult<bool>> Wrap<T>(Task<ApiResult<T>> call) => (await call).Map(_ => true);

    private async void RunModelAction(string id, string doing, Func<ServerClient, Task<ApiResult<bool>>> action)
    {
        ModelActionText.Foreground = Res("TextFillColorSecondaryBrush");
        ModelActionText.Text = $"{id}: {doing}…";
        var r = await action(_server.Client);
        ModelActionText.Text = r.Ok ? $"{id}: done" : $"{id}: {r.Error}";
        ModelActionText.Foreground = Res(r.Ok ? "GoodBrush" : "BadBrush");
        _modelsShown = _storeShown = "";
        _tick = 0;
        await PollAsync();
    }

    // ── the store ───────────────────────────────────────────────────────────

    private void ShowStore(ApiResult<StoreListing> result)
    {
        string shown = result.Ok
            ? string.Join("\n", result.Value!.Containers.Select(c => $"{c.Name}|{c.Bytes}|{string.Join(",", c.Models)}")
                .Concat(result.Value!.Incoming.Select(i => $"incoming|{i.Name}|{i.Received}")))
            : "error|" + result.Error;
        if (shown == _storeShown)
        {
            return;
        }
        _storeShown = shown;
        StoreRows.Children.Clear();
        _store = result.Ok ? result.Value : null;
        if (!result.Ok)
        {
            StoreText.Text = result.Code switch
            {
                "no_model_store" => "This server has no model store. Start it with --model-store <folder> (or AMQL_MODEL_STORE) to send models to it and list them here.",
                "management_needs_api_key" => "This server has no API key, so only its own machine may manage it. Start it with --api-key to manage it from here.",
                _ when result.RouteMissing => "This server's build has no model store: update its amql-server.",
                _ => result.Error ?? "",
            };
            return;
        }
        var store = result.Value!;
        StoreText.Text = $"In {store.Store}" + (store.FreeBytes is { } free ? $" · {Format.Bytes(free)} free" : "") +
                         ". Add a container as a model to serve it; a cluster node finds a coordinator's container here by its name.";
        if (store.Containers.Count == 0 && store.Incoming.Count == 0)
        {
            StoreRows.Children.Add(new TextBlock { Text = "No containers yet. Send one from this computer.", Style = (Style)FindResource("Caption") });
        }
        foreach (var c in store.Containers)
        {
            StoreRows.Children.Add(ContainerRow(c));
        }
        foreach (var i in store.Incoming)
        {
            var row = new DockPanel { Margin = new Thickness(0, 3, 0, 3) };
            var abort = TextButton("Discard", "Delete what has arrived of this upload", async () =>
            {
                var r = await _server.Client.AbortUploadAsync(i.Name);
                StoreAction(r.Ok ? $"{i.Name}: upload discarded" : $"{i.Name}: {r.Error}", r.Ok);
            });
            DockPanel.SetDock(abort, Dock.Right);
            row.Children.Add(abort);
            row.Children.Add(Dot("WarnBrush"));
            row.Children.Add(new TextBlock
            {
                Text = $"{i.Name} · arriving: {Format.Bytes(i.Received)} of {Format.Bytes(i.Bytes)} (sending it again resumes)",
                VerticalAlignment = VerticalAlignment.Center,
            });
            StoreRows.Children.Add(row);
        }
    }

    private FrameworkElement ContainerRow(StoredContainer c)
    {
        var outer = new StackPanel { Margin = new Thickness(0, 2, 0, 2) };
        var row = new DockPanel { Margin = new Thickness(0, 1, 0, 1) };
        var buttons = new StackPanel { Orientation = Orientation.Horizontal };
        var addPanel = AddModelPanel(c);
        addPanel.Visibility = Visibility.Collapsed;
        buttons.Children.Add(TextButton("Add as model…", "Serve this container on the server", () =>
            addPanel.Visibility = addPanel.Visibility == Visibility.Visible ? Visibility.Collapsed : Visibility.Visible));
        var delete = IconButton("", c.Models.Count > 0 ? "Served as a model: remove the model first" : "Delete this container from the server's disk", () =>
        {
            if (MessageBox.Show(Window.GetWindow(this), $"Delete {c.Name} ({Format.Bytes(c.Bytes)}) from {_server.Label}'s disk?\n\nThis cannot be undone.",
                    "Delete container", MessageBoxButton.OKCancel, MessageBoxImage.Warning) == MessageBoxResult.OK)
            {
                _ = DeleteContainerAsync(c.Name);
            }
        });
        delete.IsEnabled = c.Models.Count == 0;
        buttons.Children.Add(delete);
        DockPanel.SetDock(buttons, Dock.Right);
        row.Children.Add(buttons);
        row.Children.Add(Dot(c.Models.Count > 0 ? "GoodBrush" : "IdleBrush"));
        var text = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        var name = new StackPanel { Orientation = Orientation.Horizontal };
        name.Children.Add(new TextBlock { Text = c.Name, FontWeight = FontWeights.SemiBold, ToolTip = c.Path, VerticalAlignment = VerticalAlignment.Center });
        if (c.IsMicromodel)
        {
            name.Children.Add(MicroBadge());
        }
        text.Children.Add(name);
        text.Children.Add(new TextBlock
        {
            Text = $"{Format.Bytes(c.Bytes)} · {c.Files} files" + (c.Models.Count > 0 ? $" · served as {string.Join(", ", c.Models)}" : " · not served"),
            Style = (Style)FindResource("Caption"),
        });
        row.Children.Add(text);
        outer.Children.Add(row);
        outer.Children.Add(addPanel);
        return outer;
    }

    private FrameworkElement AddModelPanel(StoredContainer c)
    {
        var panel = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(28, 4, 0, 8) };
        panel.Children.Add(new TextBlock { Text = "Name", VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) });
        var id = new TextBox { Text = c.Name, Width = 200, ToolTip = "The id requests use (\"model\": …)" };
        panel.Children.Add(id);
        var load = new CheckBox { Content = "Load now", IsChecked = true, Margin = new Thickness(12, 0, 12, 0), VerticalAlignment = VerticalAlignment.Center };
        panel.Children.Add(load);
        var add = new Button { Content = "Add", Padding = new Thickness(14, 2, 14, 2) };
        add.Click += (_, _) =>
        {
            string modelId = id.Text.Trim();
            if (modelId.Length == 0)
            {
                return;
            }
            var entry = new JsonObject { ["path"] = c.Path, ["load"] = load.IsChecked == true };
            RunModelAction(modelId, load.IsChecked == true ? "adding and loading" : "adding", cl => Wrap(cl.PutModelAsync(modelId, entry)));
        };
        panel.Children.Add(add);
        return panel;
    }

    private async Task DeleteContainerAsync(string name)
    {
        StoreAction($"{name}: deleting…", null);
        var r = await _server.Client.DeleteContainerAsync(name);
        StoreAction(r.Ok ? $"{name}: deleted" : $"{name}: {r.Error}", r.Ok);
    }

    private async void StoreAction(string text, bool? ok)
    {
        StoreActionText.Text = text;
        StoreActionText.Foreground = Res(ok switch { true => "GoodBrush", false => "BadBrush", _ => "TextFillColorSecondaryBrush" });
        if (ok is not null)
        {
            _storeShown = "";
            ShowStore(await _server.Client.GetStoreAsync());
        }
    }

    private async void OnNewMicroModel(object sender, RoutedEventArgs e)
    {
        var dlg = new Dialogs.NewMicroModelDialog($"in {_server.Label}'s model store") { Owner = Window.GetWindow(this) };
        if (dlg.ShowDialog() != true || dlg.Spec is null)
        {
            return;
        }
        string id = dlg.Spec["key"]!.GetValue<string>();
        ModelActionText.Foreground = Res("TextFillColorSecondaryBrush");
        ModelActionText.Text = $"{id}: creating…";
        var r = await _server.Client.CreateMicroModelAsync(dlg.Spec);
        ModelActionText.Text = r.Ok ? $"{id}: created and loaded" : $"{id}: {(r.Code == "no_model_store" ? "this server has no model store: start it with --model-store <folder>" : r.Error)}";
        ModelActionText.Foreground = Res(r.Ok ? "GoodBrush" : "BadBrush");
        _modelsShown = _storeShown = "";
        _tick = 0;
        await PollAsync();
    }

    private void OnSendModel(object sender, RoutedEventArgs e)
    {
        new Dialogs.SendModelDialog(null, null, _server) { Owner = Window.GetWindow(this) }.ShowDialog();
        _storeShown = _modelsShown = "";
        _tick = 0;
        _ = PollAsync();
    }

    // ── header ──────────────────────────────────────────────────────────────

    private void OnMonitor(object sender, RoutedEventArgs e) => _shell.OpenMonitor(_server);

    private void OnPlayground(object sender, RoutedEventArgs e) => ((PlaygroundPage)_shell.Navigate("chat")).UseServer(_server);

    private void OnEdit(object sender, RoutedEventArgs e)
    {
        if (new Dialogs.RemoteServerDialog(_server) { Owner = Window.GetWindow(this) }.ShowDialog() == true)
        {
            _modelsShown = _storeShown = "";
            _tick = 0;
            _ = PollAsync();
        }
    }

    private void OnDisconnect(object sender, RoutedEventArgs e)
    {
        if (MessageBox.Show(Window.GetWindow(this), $"Take {_server.Label} off the list?\n\nNothing on the server changes: it keeps running with its models. Connect to it again from the Home page.",
                "Remote server", MessageBoxButton.OKCancel, MessageBoxImage.Question) == MessageBoxResult.OK)
        {
            _timer.Stop();
            RemoteServers.Remove(_server);
        }
    }

    // ── bits ────────────────────────────────────────────────────────────────

    private System.Windows.Shapes.Ellipse Dot(string brush) => new()
    {
        Width = 10,
        Height = 10,
        Margin = new Thickness(0, 0, 10, 0),
        VerticalAlignment = VerticalAlignment.Center,
        Fill = Res(brush),
    };

    /// <summary>The "Micro" pill the model lists put beside a micromodel (the same colour as on the Server page).</summary>
    private Border MicroBadge()
    {
        var color = Color.FromRgb(0xEA, 0x58, 0x0C);
        return new Border
        {
            Style = (Style)FindResource("Badge"),
            Background = new SolidColorBrush(Color.FromArgb(0x30, color.R, color.G, color.B)),
            Child = new TextBlock { Text = "Micro", FontSize = 11.5, Foreground = new SolidColorBrush(color), FontWeight = FontWeights.SemiBold },
        };
    }

    private Button IconButton(string glyph, string tip, Action click)
    {
        var b = new Button { Content = new TextBlock { Text = glyph, Style = (Style)FindResource("Icon") }, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0) };
        ToolTipService.SetShowOnDisabled(b, true);
        b.Click += (_, _) => click();
        return b;
    }

    private static Button TextButton(string text, string tip, Action click)
    {
        var b = new Button { Content = text, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(10, 2, 10, 2) };
        b.Click += (_, _) => click();
        return b;
    }
}
