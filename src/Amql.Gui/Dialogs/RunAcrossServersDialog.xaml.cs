using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>
/// Runs a model across servers: tick the other servers, optionally give capacities and a context, see the
/// plan the server would make (bytes per node, what divides, what is whole, each node's problem) and Apply.
/// The preview follows the ticks by itself; the logic is <see cref="ClusterModel"/>'s.
/// </summary>
public partial class RunAcrossServersDialog : Window
{
    private readonly ClusterModel _cluster;
    private readonly ClusterRun _run;
    private readonly DispatcherTimer _debounce = new() { Interval = TimeSpan.FromMilliseconds(600) };
    private readonly List<(string Address, CheckBox Check, TextBox Capacity, TextBlock Status)> _rows = new();
    private int _previewVersion;
    private bool _busy;

    public RunAcrossServersDialog(ClusterModel cluster, ClusterRun run)
    {
        _cluster = cluster;
        _run = run;
        InitializeComponent();
        HeaderText.Text = $"Run {run.Model} across servers";
        ThisServerCheck.IsChecked = run.ThisServer;
        _debounce.Tick += async (_, _) =>
        {
            _debounce.Stop();
            await PreviewAsync();
        };
        BuildServerRows();
        ShowEmptyPreview();
        Loaded += async (_, _) =>
        {
            // What each server can give, before anything is ticked.
            await _cluster.ProbeAsync();
            UpdateServerStatus();
        };
        Closed += (_, _) => _debounce.Stop();
    }

    private Brush Res(string key) => (Brush)FindResource(key);

    private void BuildServerRows()
    {
        ServerGrid.Children.Clear();
        ServerGrid.RowDefinitions.Clear();
        _rows.Clear();
        var servers = _cluster.Settings.Servers;
        NoServersPanel.Visibility = servers.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        if (servers.Count == 0)
        {
            return;
        }
        ServerGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        var header = new TextBlock { Text = "Capacity (GB, optional)", Style = (Style)FindResource("Caption"), Margin = new Thickness(0, 0, 0, 2) };
        Grid.SetColumn(header, 1);
        ServerGrid.Children.Add(header);
        int row = 1;
        foreach (var server in servers)
        {
            ServerGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            var label = new StackPanel();
            label.Children.Add(new TextBlock
            {
                Text = server.Label == server.Address ? server.Address : $"{server.Label}  ({server.Address})",
                FontWeight = FontWeights.SemiBold,
            });
            var status = new TextBlock { Style = (Style)FindResource("Caption"), TextWrapping = TextWrapping.Wrap };
            label.Children.Add(status);
            var check = new CheckBox
            {
                Content = label,
                IsChecked = _run.Nodes.Contains(server.Address, StringComparer.OrdinalIgnoreCase),
                Margin = new Thickness(0, 3, 12, 3),
                VerticalContentAlignment = VerticalAlignment.Top,
            };
            string address = server.Address;
            check.Checked += (_, _) => { _run.Tick(address, true); PreviewSoon(); };
            check.Unchecked += (_, _) => { _run.Tick(address, false); PreviewSoon(); };
            Grid.SetRow(check, row);
            ServerGrid.Children.Add(check);
            var capacity = new TextBox
            {
                Text = _run.Capacities.GetValueOrDefault(address, ""),
                Margin = new Thickness(0, 3, 0, 3),
                VerticalAlignment = VerticalAlignment.Top,
                ToolTip = "What this server gives the model: GB (12) or a size (12GiB). Empty: its default.",
            };
            capacity.TextChanged += (_, _) => { _run.Capacities[address] = capacity.Text; PreviewSoon(); };
            Grid.SetRow(capacity, row);
            Grid.SetColumn(capacity, 1);
            ServerGrid.Children.Add(capacity);
            _rows.Add((address, check, capacity, status));
            row++;
        }
        UpdateServerStatus();
    }

    private void UpdateServerStatus()
    {
        foreach (var (address, _, _, status) in _rows)
        {
            var s = _cluster.Summarize(address);
            status.Text = string.Join(" · ", new[] { s.Status, s.Build, s.Device, s.Free }.Where(x => x.Length > 0));
            status.Foreground = s.Good switch { true => Res("GoodBrush"), false => Res("BadBrush"), _ => (Brush)FindResource("TextFillColorSecondaryBrush") };
        }
        if (_cluster.ProbeError is { } error)
        {
            StatusText.Text = "Probe: " + error;
        }
    }

    private void OnTextChanged(object sender, TextChangedEventArgs e)
    {
        _run.CoordinatorCapacity = OwnCapacityBox.Text;
        _run.Context = ContextBox.Text;
        PreviewSoon();
    }

    private void OnThisServerChanged(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || OwnCapacityBox is null)
        {
            return;
        }
        _run.ThisServer = ThisServerCheck.IsChecked == true;
        OwnCapacityBox.IsEnabled = OwnCapacityLabel.IsEnabled = _run.ThisServer;
        ThisServerNote.Text = _run.ThisServer
            ? "Holds a share of the layers, as well as coordinating."
            : "Coordinates only: keeps the embedding, head and norms; the layers go to the ticked servers.";
        PreviewSoon();
    }

    private void PreviewSoon()
    {
        _debounce.Stop();
        _debounce.Start();
    }

    private async void OnPreview(object sender, RoutedEventArgs e) => await PreviewAsync();

    private void ShowEmptyPreview()
    {
        PreviewRows.Children.Clear();
        PreviewRows.Children.Add(new TextBlock { Text = "Tick at least one server to see the plan.", Style = (Style)FindResource("Caption") });
        DivisionsText.Text = PreviewNote.Text = "";
        PlanTextExpander.Visibility = Visibility.Collapsed;
        ApplyButton.IsEnabled = false;
    }

    private async Task PreviewAsync()
    {
        if (_busy)
        {
            return;
        }
        if (_run.Nodes.Count == 0)
        {
            ShowEmptyPreview();
            StatusText.Text = "";
            return;
        }
        int version = ++_previewVersion;
        StatusText.Text = "Asking the server for the plan…";
        ApplyButton.IsEnabled = false;
        var preview = await _cluster.PreviewAsync(_run);
        if (version != _previewVersion || !IsLoaded)
        {
            return;   // ticked again meanwhile: a newer preview follows
        }
        UpdateServerStatus();
        PreviewRows.Children.Clear();
        foreach (var node in preview.Nodes)
        {
            PreviewRows.Children.Add(PreviewRow(node));
        }
        DivisionsText.Text = preview.Divisions;
        PreviewNote.Text = preview.Note ?? (preview.HasProblems
            ? "Applied as it is, the model waits for the servers marked here and forms when they are ready."
            : "");
        PlanTextBox.Text = preview.PlanText ?? "";
        PlanTextExpander.Visibility = string.IsNullOrEmpty(preview.PlanText) ? Visibility.Collapsed : Visibility.Visible;
        StatusText.Text = preview.Error ?? "";
        StatusText.Foreground = preview.Error is null ? (Brush)FindResource("TextFillColorSecondaryBrush") : Res("BadBrush");
        ApplyButton.IsEnabled = _cluster.Validate(_run) is null;
    }

    private FrameworkElement PreviewRow(PreviewNode node)
    {
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
        var dot = new Ellipse
        {
            Width = 9,
            Height = 9,
            Margin = new Thickness(0, 0, 8, 0),
            VerticalAlignment = VerticalAlignment.Center,
            Fill = node.Problem is null ? Res("GoodBrush") : Res("BadBrush"),
        };
        row.Children.Add(dot);
        var share = new TextBlock { Text = node.Share, FontWeight = FontWeights.SemiBold, Margin = new Thickness(12, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center };
        DockPanel.SetDock(share, Dock.Right);
        row.Children.Add(share);
        var text = new StackPanel();
        text.Children.Add(new TextBlock { Text = node.Address.Length == 0 || node.Label == node.Address ? node.Label : $"{node.Label}  ({node.Address})" });
        if (node.Problem is { } problem)
        {
            text.Children.Add(new TextBlock { Text = problem, Foreground = Res("BadBrush"), TextWrapping = TextWrapping.Wrap });
        }
        row.Children.Add(text);
        return row;
    }

    private async void OnApply(object sender, RoutedEventArgs e)
    {
        if (_cluster.Validate(_run) is { } invalid)
        {
            StatusText.Text = invalid;
            return;
        }
        _busy = true;
        _debounce.Stop();
        ApplyButton.IsEnabled = PreviewButton.IsEnabled = false;
        StatusText.Foreground = (Brush)FindResource("TextFillColorSecondaryBrush");
        StatusText.Text = "Applying: forming the cluster and loading every share. This can take minutes; the Server page shows its progress.";
        try
        {
            var outcome = await _cluster.ApplyAsync(_run);
            StatusText.Text = outcome.Message;
            StatusText.Foreground = outcome.Ok ? Res("GoodBrush") : Res("BadBrush");
            if (outcome.Ok)
            {
                CloseButton.Content = "Done";
            }
        }
        finally
        {
            _busy = false;
            PreviewButton.IsEnabled = true;
            ApplyButton.IsEnabled = IsLoaded && _cluster.Validate(_run) is null;
        }
    }

    private void OnAddServer(object sender, RoutedEventArgs e)
    {
        if (new ClusterServerDialog(_cluster, null) { Owner = this }.ShowDialog() == true)
        {
            BuildServerRows();
            _ = ProbeAndShowAsync();
        }
    }

    private async Task ProbeAndShowAsync()
    {
        await _cluster.ProbeAsync();
        UpdateServerStatus();
    }
}
