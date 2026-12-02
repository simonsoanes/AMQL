using System.ComponentModel;
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Amql.Gui.Services;

namespace Amql.Gui.Pages;

// The Clusters card (docs/tensor-parallel.md, "The GUI"): the other servers with what the probe says of
// each, the models that run across servers with their state and actions, this host's memberships, and
// this server's part (joins, capacity, the key). The logic is ClusterModel's; this file only shows it.
public partial class ServerPage
{
    private readonly ClusterModel _cluster = Clusters.Current;

    // Polled at the Monitor's rate while the page is on screen and a server answers.
    private readonly DispatcherTimer _clusterTimer = new() { Interval = TimeSpan.FromSeconds(1) };
    private readonly Dictionary<string, DistributedRow> _distributedRows = new(StringComparer.Ordinal);
    private string _serverRowsShown = "";
    private string? _distributedPlaceholder;
    private bool _clusterLoading;
    private bool _wasRunning;

    private sealed record DistributedRow(FrameworkElement Root, System.Windows.Shapes.Ellipse Dot, TextBlock State, StackPanel Nodes, Button Retry, Button Unload);

    private void InitClusters()
    {
        _clusterLoading = true;
        var c = _cluster.Settings;
        AcceptJoinsCheck.IsChecked = c.AcceptJoins;
        ClusterListenBox.Text = c.ListenAddress;
        ClusterPortBox.Text = c.ListenPort.ToString(CultureInfo.InvariantCulture);
        ClusterCapacityBox.Text = Num(c.CapacityGb);
        _clusterLoading = false;
        ThisServerExpander.IsExpanded = c.AcceptJoins || c.HasKey;

        _cluster.Changed += RenderClusters;
        _clusterTimer.Tick += async (_, _) => await _cluster.RefreshAsync();
        IsVisibleChanged += (_, _) => UpdateClusterPolling();
        ServerController.Instance.PropertyChanged += OnServerChangedForClusters;
        Unloaded += (_, _) => _clusterTimer.Stop();
        Loaded += (_, _) => UpdateClusterPolling();
        RenderClusters();
    }

    private void OnServerChangedForClusters(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName == nameof(ServerController.State))
        {
            UpdateClusterPolling();
        }
    }

    /// <summary>Polls while the page shows and a server answers; a server that has just come up is probed once.</summary>
    private void UpdateClusterPolling()
    {
        bool running = ServerController.Instance.IsRunning;
        if (IsVisible && running)
        {
            if (!_clusterTimer.IsEnabled)
            {
                _clusterTimer.Start();
                _ = _cluster.RefreshAsync();
            }
            if (!_wasRunning)
            {
                _ = _cluster.ProbeAsync();
            }
        }
        else
        {
            _clusterTimer.Stop();
            if (!running)
            {
                _ = _cluster.RefreshAsync();   // clears what a stopped server showed
            }
        }
        _wasRunning = running;
    }

    private Brush ToneBrush(string state) => (Brush)FindResource(ClusterModel.Tone(state) switch
    {
        "good" => "GoodBrush",
        "warn" => "WarnBrush",
        "bad" => "BadBrush",
        _ => "IdleBrush",
    });

    private void RenderClusters()
    {
        bool running = ServerController.Instance.IsRunning;
        var info = _cluster.Info;
        ClusterStateText.Text = _cluster.Unavailable is { } why
            ? why
            : _cluster.RefreshError is { } error
                ? error
                : info is null
                    ? "Reading the server's clusters…"
                    : (info.Listening is { } listening ? $"This server accepts cluster joins on {listening}" : "This server accepts no cluster joins")
                      + (info.Keys.Count == 0 ? " · no cluster key set: it can neither join nor be joined" : $" · keys: {string.Join(", ", info.Keys)}");
        if (_cluster.RefreshError is not null) ClusterStateText.Foreground = (Brush)FindResource("BadBrush"); else ClusterStateText.ClearValue(TextBlock.ForegroundProperty);

        RenderServerRows(running);
        RenderDistributedRows(running && _cluster.Unavailable is null);
        RenderMemberships(info);
        ClusterKeyText.Text = _cluster.Settings.HasKey
            ? "A key is saved, protected with Windows DPAPI for your account; the server gets it when it starts."
            : "No key saved. Without one this server can neither run a model across servers nor accept joins.";
        ClearKeyButton.IsEnabled = _cluster.Settings.HasKey || info?.Keys.Count > 0;
    }

    private void RenderServerRows(bool running)
    {
        ProbeButton.IsEnabled = running && _cluster.ProbeUnsupported is null && !_cluster.Probing;
        ProbeText.Text = _cluster.ProbeUnsupported is { } none
            ? none + ": reachability, build and memory cannot be shown; running across servers still works."
            : _cluster.ProbeError is { } error ? "Probe: " + error
            : !running && _cluster.Settings.Servers.Count > 0 ? "The probe runs from this server: start it to see the others' state."
            : _cluster.Probing ? "Asking the servers…" : "";

        var servers = _cluster.Settings.Servers;
        string shown = string.Join("\n", servers.Select(s => s.Name + "|" + s.Address + "|" + _cluster.Summarize(s.Address)));
        if (shown == _serverRowsShown && ClusterServerRows.Children.Count > 0)
        {
            return;
        }
        _serverRowsShown = shown;
        ClusterServerRows.Children.Clear();
        if (servers.Count == 0)
        {
            ClusterServerRows.Children.Add(new TextBlock
            {
                Text = "No other servers yet. Add each one by the address it accepts cluster joins on (its --cluster-listen).",
                Style = (Style)FindResource("Caption"),
            });
            return;
        }
        for (int i = 0; i < servers.Count; i++)
        {
            int index = i;
            var s = servers[i];
            var summary = _cluster.Summarize(s.Address);
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
            row.Children.Add(Dot(summary.Good switch { true => "GoodBrush", false => "BadBrush", _ => "IdleBrush" }));
            var remove = IconButton("\uE74D", "Take this server off the list", () =>
            {
                if (MessageBox.Show(Window.GetWindow(this), $"Take {s.Label} off the list?\n\nModels already set to run across it keep their distribution.",
                        "Other servers", MessageBoxButton.OKCancel, MessageBoxImage.Question) == MessageBoxResult.OK)
                {
                    _cluster.RemoveServer(index);
                }
            });
            DockPanel.SetDock(remove, Dock.Right);
            row.Children.Add(remove);
            var edit = IconButton("\uE70F", "Edit this server's name or address", () =>
            {
                if (new Dialogs.ClusterServerDialog(_cluster, index) { Owner = Window.GetWindow(this) }.ShowDialog() == true)
                {
                    _ = _cluster.ProbeAsync();
                }
            });
            DockPanel.SetDock(edit, Dock.Right);
            row.Children.Add(edit);
            var text = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            text.Children.Add(new TextBlock
            {
                Text = s.Label == s.Address ? s.Address : $"{s.Label}  ·  {s.Address}",
                FontWeight = FontWeights.SemiBold,
            });
            text.Children.Add(new TextBlock
            {
                Text = string.Join(" · ", new[] { summary.Status, summary.Build, summary.Device, summary.Free }.Where(x => x.Length > 0)),
                Style = (Style)FindResource("Caption"),
                Foreground = summary.Good == false ? (Brush)FindResource("BadBrush") : (Brush)FindResource("TextFillColorSecondaryBrush"),
            });
            row.Children.Add(text);
            ClusterServerRows.Children.Add(row);
        }
    }

    private void RenderDistributedRows(bool available)
    {
        var models = _cluster.Distributed;
        string placeholder = models.Count > 0 ? ""
            : available ? "None. Use the network button beside a chat model above to run one across servers."
            : "None shown: " + (_cluster.Unavailable ?? "the server does not answer");
        bool sameSet = models.Count == _distributedRows.Count && models.All(m => _distributedRows.ContainsKey(m.Id))
                       && placeholder == _distributedPlaceholder;
        if (!sameSet)
        {
            DistributedRows.Children.Clear();
            _distributedRows.Clear();
            _distributedPlaceholder = placeholder;
            foreach (var m in models)
            {
                var row = BuildDistributedRow(m.Id);
                _distributedRows[m.Id] = row;
                DistributedRows.Children.Add(row.Root);
            }
            if (placeholder.Length > 0)
            {
                DistributedRows.Children.Add(new TextBlock { Text = placeholder, Style = (Style)FindResource("Caption") });
            }
        }
        var now = DateTimeOffset.Now;
        foreach (var m in models)
        {
            var row = _distributedRows[m.Id];
            var c = m.Cluster!;
            row.Dot.Fill = ToneBrush(c.State);
            row.State.Text = ClusterModel.StateText(m, now);
            row.Retry.IsEnabled = c.State is "waiting" or "failed" or "unloaded";
            row.Unload.IsEnabled = m.State is "loaded" or "loading" or "waiting" || c.State is "waiting" or "forming" or "ready";
            row.Nodes.Children.Clear();
            foreach (var n in c.Nodes)
            {
                var line = new DockPanel { Margin = new Thickness(0, 1, 0, 1) };
                line.Children.Add(Dot(ClusterModel.Tone(n.State ?? "") switch { "good" => "GoodBrush", "warn" => "WarnBrush", "bad" => "BadBrush", _ => "IdleBrush" }, 7));
                line.Children.Add(new TextBlock
                {
                    Text = _cluster.NodeText(n),
                    Style = (Style)FindResource("Caption"),
                    Foreground = n.Error is not null ? (Brush)FindResource("BadBrush") : (Brush)FindResource("TextFillColorSecondaryBrush"),
                });
                row.Nodes.Children.Add(line);
            }
        }
    }

    private DistributedRow BuildDistributedRow(string id)
    {
        var root = new StackPanel { Margin = new Thickness(0, 3, 0, 6) };
        var head = new DockPanel();
        var dot = Dot("IdleBrush");
        head.Children.Add(dot);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal };
        var retry = TextButton("Retry now", "Try to form the cluster now instead of at the next attempt", () => RunClusterAction(id, _cluster.RetryAsync));
        var local = TextButton("Run locally", "Remove the distribution: the model is unloaded and loads on this server alone next time",
            () => RunClusterAction(id, _cluster.RunLocallyAsync, $"Run {id} on this server alone again?\n\nIt is unloaded now (its shards released on every server) and loads here alone at its next request."));
        var unload = TextButton("Unload", "Unload the model: its shards are released on every server; it stays set to run across them",
            () => RunClusterAction(id, _cluster.UnloadAsync));
        buttons.Children.Add(retry);
        buttons.Children.Add(local);
        buttons.Children.Add(unload);
        DockPanel.SetDock(buttons, Dock.Right);
        head.Children.Add(buttons);
        var title = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        title.Children.Add(new TextBlock { Text = id, FontWeight = FontWeights.SemiBold });
        var state = new TextBlock { TextWrapping = TextWrapping.Wrap };
        title.Children.Add(state);
        head.Children.Add(title);
        root.Children.Add(head);
        var nodes = new StackPanel { Margin = new Thickness(18, 2, 0, 0) };
        root.Children.Add(nodes);
        return new DistributedRow(root, dot, state, nodes, retry, unload);
    }

    private void RenderMemberships(ClusterInfo? info)
    {
        MembershipRows.Children.Clear();
        if (info is null || info.Memberships.Count == 0)
        {
            return;
        }
        MembershipRows.Children.Add(new TextBlock { Text = "Shares this server holds for other servers", FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 4, 0, 2) });
        foreach (var m in info.Memberships)
        {
            MembershipRows.Children.Add(new TextBlock
            {
                Text = $"{m.Model} for {m.Coordinator ?? "another server"}" +
                       (m.BytesHeld is { } b ? " · " + ClusterModel.Share(b, m.Capacity) : "") +
                       (m.Since is { } since ? $" · since {since.ToLocalTime():HH:mm}" : ""),
                Style = (Style)FindResource("Caption"),
            });
        }
    }

    private async void RunClusterAction(string id, Func<string, CancellationToken, Task<ActionOutcome>> action, string? confirm = null)
    {
        if (confirm is not null && MessageBox.Show(Window.GetWindow(this), confirm, "Clusters", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
        {
            return;
        }
        ClusterActionText.Foreground = (Brush)FindResource("TextFillColorSecondaryBrush");
        ClusterActionText.Text = $"{id}: working…";
        ShowOutcome(await action(id, CancellationToken.None));
    }

    private void ShowOutcome(ActionOutcome outcome)
    {
        ClusterActionText.Text = outcome.Message;
        ClusterActionText.Foreground = (Brush)FindResource(outcome.Ok ? "GoodBrush" : "BadBrush");
    }

    private System.Windows.Shapes.Ellipse Dot(string brush, double size = 10) => new()
    {
        Width = size,
        Height = size,
        Margin = new Thickness(0, 0, 10, 0),
        VerticalAlignment = VerticalAlignment.Center,
        Fill = (Brush)FindResource(brush),
    };

    private Button IconButton(string glyph, string tip, Action click)
    {
        var b = new Button { Content = new TextBlock { Text = glyph, Style = (Style)FindResource("Icon") }, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0) };
        b.Click += (_, _) => click();
        return b;
    }

    private static Button TextButton(string text, string tip, Action click)
    {
        var b = new Button { Content = text, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(10, 2, 10, 2) };
        b.Click += (_, _) => click();
        return b;
    }

    // ── a model across servers ──────────────────────────────────────────────

    private void RunAcrossServers(ModelEntry m)
    {
        if (!ServerController.Instance.IsRunning)
        {
            MessageBox.Show(Window.GetWindow(this), ClusterModel.NotRunning + "\n\nA model across servers is set on the running server, which then coordinates it.",
                "Run across servers", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        if (_cluster.Unavailable is { } why)
        {
            MessageBox.Show(Window.GetWindow(this), why, "Run across servers", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        var run = Clusters.NewRun(m);
        new Dialogs.RunAcrossServersDialog(_cluster, run) { Owner = Window.GetWindow(this) }.ShowDialog();
        _ = _cluster.RefreshAsync();
    }

    // ── this server ─────────────────────────────────────────────────────────

    private void OnClusterSettingChanged(object sender, RoutedEventArgs e)
    {
        if (_clusterLoading || _loading)
        {
            return;
        }
        var c = _cluster.Settings;
        c.AcceptJoins = AcceptJoinsCheck.IsChecked == true;
        if (ClusterListenBox.Text.Trim() is { Length: > 0 } address && !address.Any(char.IsWhiteSpace))
        {
            c.ListenAddress = address;
        }
        if (Int(ClusterPortBox.Text) is { } port && port is > 0 and < 65536)
        {
            c.ListenPort = port;
        }
        c.CapacityGb = Double(ClusterCapacityBox.Text) is > 0 and var gb ? gb : null;
        Changed();
    }

    private async void OnSetClusterKey(object sender, RoutedEventArgs e)
    {
        string key = ClusterKeyBox.Password;
        ClusterKeyBox.Clear();
        ShowOutcome(await _cluster.SetKeyAsync(key));
    }

    private async void OnClearClusterKey(object sender, RoutedEventArgs e)
    {
        if (MessageBox.Show(Window.GetWindow(this), "Remove the cluster key?\n\nThis server then accepts no joins and cannot run a model across servers until a key is set again.",
                "Cluster key", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
        {
            return;
        }
        ShowOutcome(await _cluster.ClearKeyAsync());
    }

    private void OnAddClusterServer(object sender, RoutedEventArgs e)
    {
        if (new Dialogs.ClusterServerDialog(_cluster, null) { Owner = Window.GetWindow(this) }.ShowDialog() == true)
        {
            _ = _cluster.ProbeAsync();
        }
    }

    private async void OnProbeServers(object sender, RoutedEventArgs e) => await _cluster.ProbeAsync();
}
