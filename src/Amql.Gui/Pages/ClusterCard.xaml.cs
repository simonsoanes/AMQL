using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Amql.Gui.Services;

namespace Amql.Gui.Pages;

/// <summary>
/// The Clusters card (docs/tensor-parallel.md, "The GUI"): the other servers with what the probe says of
/// each, the models that run across servers with their state and actions, the host's memberships, and —
/// for this machine's own server — its part (joins, capacity, the key). The logic is
/// <see cref="ClusterModel"/>'s; this control only shows it, so the Server page and each remote server's
/// page show the same card over their own model.
/// </summary>
public partial class ClusterCard : UserControl
{
    // Polled at the Monitor's rate while the card is on screen and its server answers.
    private readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromSeconds(1) };
    private readonly Dictionary<string, DistributedRow> _distributedRows = new(StringComparer.Ordinal);
    private ClusterModel _cluster = null!;
    private Func<bool> _serving = () => false;
    private Action? _settingsChanged;
    private string _serverRowsShown = "";
    private string? _distributedPlaceholder;
    private bool _loading;
    private bool _wasServing;
    private int _ticks;
    private const int ProbeEveryTicks = 10;

    private sealed record DistributedRow(FrameworkElement Root, System.Windows.Shapes.Ellipse Dot, TextBlock State, StackPanel Nodes, Button Retry, Button Unload);

    public ClusterCard()
    {
        InitializeComponent();
    }

    public ClusterModel Model => _cluster;

    /// <summary>Shows <paramref name="cluster"/>. <paramref name="serving"/> says whether its server can be asked now.
    /// <paramref name="settingsChanged"/> is given for this machine's own server, whose part in clusters is set here
    /// (and saved by the caller); without it (a remote server) that part is left out, since a server's key and
    /// listen address are set on its own machine.</summary>
    public void Attach(ClusterModel cluster, Func<bool> serving, Action? settingsChanged, string? intro = null)
    {
        _cluster = cluster;
        _serving = serving;
        _settingsChanged = settingsChanged;
        if (intro is not null)
        {
            IntroText.Text = intro;
        }
        if (settingsChanged is null)
        {
            ThisServerExpander.Visibility = Visibility.Collapsed;
        }
        else
        {
            _loading = true;
            var c = _cluster.Settings;
            AcceptJoinsCheck.IsChecked = c.AcceptJoins;
            ClusterListenBox.Text = c.ListenAddress;
            ClusterPortBox.Text = c.ListenPort.ToString(CultureInfo.InvariantCulture);
            ClusterCapacityBox.Text = c.CapacityGb?.ToString("0.###", CultureInfo.InvariantCulture) ?? "";
            _loading = false;
            ThisServerExpander.IsExpanded = c.AcceptJoins || c.HasKey;
        }

        _cluster.Changed += Render;
        _timer.Tick += async (_, _) =>
        {
            await _cluster.RefreshAsync();
            // A remote server's partners are probed through that server (never from here), so keep it current:
            // the GUI may have no route to the nodes at all. This machine's own card is probed on demand only.
            if (!_cluster.ProbeFromHere && _serving() && ++_ticks % ProbeEveryTicks == 0)
            {
                await _cluster.ProbeAsync();
            }
        };
        IsVisibleChanged += (_, _) => UpdatePolling();
        Unloaded += (_, _) => _timer.Stop();
        Loaded += (_, _) => UpdatePolling();
        Render();
    }

    /// <summary>Polls while the card shows and its server answers; a server that has just come up is probed once.
    /// The page calls it when its server's state changes.</summary>
    public void UpdatePolling()
    {
        bool serving = _serving();
        if (IsVisible && serving)
        {
            if (!_timer.IsEnabled)
            {
                _timer.Start();
                _ = _cluster.RefreshAsync();
            }
            if (!_wasServing)
            {
                _ = _cluster.ProbeAsync();
            }
        }
        else
        {
            _timer.Stop();
            if (!serving)
            {
                _ = _cluster.RefreshAsync();   // clears what a stopped server showed
            }
        }
        _wasServing = serving;
    }

    private Brush ToneBrush(string state) => (Brush)FindResource(ClusterModel.Tone(state) switch
    {
        "good" => "GoodBrush",
        "warn" => "WarnBrush",
        "bad" => "BadBrush",
        _ => "IdleBrush",
    });

    private void Render()
    {
        bool serving = _serving();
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

        RenderServerRows(serving);
        RenderDistributedRows(serving && _cluster.Unavailable is null);
        RenderMemberships(info);
        if (_settingsChanged is not null)
        {
            ClusterKeyText.Text = _cluster.Settings.HasKey
                ? "A key is saved, protected with Windows DPAPI for your account; the server gets it when it starts."
                : "No key saved. Without one this server can neither run a model across servers nor accept joins.";
            ClearKeyButton.IsEnabled = _cluster.Settings.HasKey || info?.Keys.Count > 0;
        }
    }

    private void RenderServerRows(bool serving)
    {
        bool canProbe = serving ? _cluster.ProbeUnsupported is null : _cluster.ProbeFromHere;
        ProbeButton.IsEnabled = canProbe && !_cluster.Probing;
        ProbeText.Text = _cluster.ProbeUnsupported is { } none
            ? none + ": reachability, build and memory cannot be shown; running across servers still works."
            : _cluster.ProbeError is { } error ? "Probe: " + error
            : !serving && !_cluster.ProbeFromHere && _cluster.Settings.Servers.Count > 0 ? "The probe runs from this server. " + _cluster.NoServer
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
            var remove = IconButton("", "Take this server off the list", () =>
            {
                if (MessageBox.Show(Window.GetWindow(this), $"Take {s.Label} off the list?\n\nModels already set to run across it keep their distribution.",
                        "Other servers", MessageBoxButton.OKCancel, MessageBoxImage.Question) == MessageBoxResult.OK)
                {
                    _cluster.RemoveServer(index);
                }
            });
            DockPanel.SetDock(remove, Dock.Right);
            row.Children.Add(remove);
            var edit = IconButton("", "Edit this server's name or address", () =>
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
        var retry = TextButton("Retry now", "Try to form the cluster now instead of at the next attempt", () => RunAction(id, _cluster.RetryAsync));
        var local = TextButton("Run locally", "Remove the distribution: the model is unloaded and loads on its coordinating server alone next time",
            () => RunAction(id, _cluster.RunLocallyAsync, $"Run {id} on its coordinating server alone again?\n\nIt is unloaded now (its shards released on every server) and loads there alone at its next request."));
        var unload = TextButton("Unload", "Unload the model: its shards are released on every server; it stays set to run across them",
            () => RunAction(id, _cluster.UnloadAsync));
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

    private async void RunAction(string id, Func<string, CancellationToken, Task<ActionOutcome>> action, string? confirm = null)
    {
        if (confirm is not null && MessageBox.Show(Window.GetWindow(this), confirm, "Clusters", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
        {
            return;
        }
        ClusterActionText.Foreground = (Brush)FindResource("TextFillColorSecondaryBrush");
        ClusterActionText.Text = $"{id}: working…";
        ShowOutcome(await action(id, CancellationToken.None));
    }

    public void ShowOutcome(ActionOutcome outcome)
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

    /// <summary>Runs a model across servers through this card's server: the dialog over its model, then a refresh.</summary>
    public void RunAcrossServers(ClusterRun run, string title = "Run across servers")
    {
        if (!_serving())
        {
            MessageBox.Show(Window.GetWindow(this), _cluster.NoServer + "\n\nA model across servers is set on the server that coordinates it.",
                title, MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        if (_cluster.Unavailable is { } why)
        {
            MessageBox.Show(Window.GetWindow(this), why, title, MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        new Dialogs.RunAcrossServersDialog(_cluster, run) { Owner = Window.GetWindow(this) }.ShowDialog();
        _ = _cluster.RefreshAsync();
    }

    // ── this server (this machine's own only) ───────────────────────────────

    private void OnClusterSettingChanged(object sender, RoutedEventArgs e)
    {
        if (_loading || _settingsChanged is null)
        {
            return;
        }
        var c = _cluster.Settings;
        c.AcceptJoins = AcceptJoinsCheck.IsChecked == true;
        if (ClusterListenBox.Text.Trim() is { Length: > 0 } address && !address.Any(char.IsWhiteSpace))
        {
            c.ListenAddress = address;
        }
        if (int.TryParse(ClusterPortBox.Text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int port) && port is > 0 and < 65536)
        {
            c.ListenPort = port;
        }
        c.CapacityGb = double.TryParse(ClusterCapacityBox.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double gb) && gb > 0 ? gb : null;
        _settingsChanged();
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
