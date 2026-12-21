using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>
/// One micromodel on a server (this computer's or a remote one), live: its shape, ticks a second, loss, data seen,
/// predictions, growth and latency (p50/p99), read from <c>GET /amql/micromodels/{id}</c> every second while open; its
/// versions with snapshot, promote and roll back; checkpoint and delete; and a box to try a prediction.
/// The numbers are <see cref="MicroModelStatus"/>'s, so the window only lays them out.
/// </summary>
public sealed class MicroModelWindow : Window
{
    private readonly Func<ServerClient> _client;
    private readonly string _id;
    private readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromSeconds(1) };
    private MicroModelStatus? _status;
    private bool _polling;
    private string _versionsShown = "";

    private readonly TextBlock _state = new() { TextWrapping = TextWrapping.Wrap };
    private readonly TextBlock _shape = new() { TextWrapping = TextWrapping.Wrap, FontWeight = FontWeights.SemiBold };
    private readonly TextBlock _ticks = new();
    private readonly TextBlock _data = new() { TextWrapping = TextWrapping.Wrap };
    private readonly TextBlock _loss = new();
    private readonly TextBlock _latency = new();
    private readonly TextBlock _lastError = new() { TextWrapping = TextWrapping.Wrap };
    private readonly TextBlock _versionsLine = new();
    private readonly StackPanel _versions = new();
    private readonly TextBlock _action = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 8, 0, 0) };
    private readonly TextBox _try = new() { Width = 320 };
    private readonly ComboBox _tryVersion = new() { Width = 110, Margin = new Thickness(8, 0, 0, 0) };
    private readonly TextBlock _tryResult = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 0) };

    /// <param name="client">The server's client (asked again each poll, so an edited API key is used).</param>
    /// <param name="where">The server, for the title ("this computer", a remote server's name).</param>
    public MicroModelWindow(Func<ServerClient> client, string id, string where)
    {
        _client = client;
        _id = id;
        Title = $"Micromodel {id} · {where}";
        Width = 760;
        Height = 640;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;

        var page = new StackPanel { Margin = new Thickness(18) };
        page.Children.Add(new TextBlock { Text = id, FontSize = 20, FontWeight = FontWeights.SemiBold });
        page.Children.Add(_state);
        page.Children.Add(Card("Model", _shape, _lastError));
        page.Children.Add(Card("Live", _ticks, _data, _loss, _latency));

        var versionButtons = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 6, 0, 0) };
        versionButtons.Children.Add(Text("Snapshot", "Freeze the live weights as the next version", () => Act("snapshot", c => Wrap(c.SnapshotMicroModelAsync(_id, false)))));
        versionButtons.Children.Add(Text("Snapshot and promote", "Freeze the live weights and make that version the one clients use",
            () => Act("snapshot and promote", c => Wrap(c.SnapshotMicroModelAsync(_id, true)))));
        versionButtons.Children.Add(Text("Checkpoint", "Write the live weights into its container now (do this before sending or copying it)",
            () => Act("checkpoint", c => c.CheckpointMicroModelAsync(_id))));
        page.Children.Add(Card("Versions", _versionsLine, _versions, versionButtons));

        var tryRow = new StackPanel { Orientation = Orientation.Horizontal };
        _try.FontFamily = (FontFamily)FindResource("MonoFont");
        _try.ToolTip = "One value per feature, separated by commas";
        tryRow.Children.Add(_try);
        _tryVersion.ItemsSource = new[] { "promoted", "live" };
        _tryVersion.SelectedIndex = 1;
        _tryVersion.ToolTip = "Which weights answer: the live model (it is still learning) or the promoted version";
        tryRow.Children.Add(_tryVersion);
        tryRow.Children.Add(Text("Predict", "Ask it for this row (it does not learn from a prediction)", () => _ = TryAsync()));
        page.Children.Add(Card("Try it", tryRow, _tryResult));

        var bottom = new DockPanel { Margin = new Thickness(0, 12, 0, 0) };
        var delete = Text("Delete…", "Take it off the server and delete its container and versions", () => _ = DeleteAsync());
        DockPanel.SetDock(delete, Dock.Right);
        bottom.Children.Add(delete);
        bottom.Children.Add(_action);
        page.Children.Add(bottom);

        var scroll = new ScrollViewer { Content = page, VerticalScrollBarVisibility = ScrollBarVisibility.Auto };
        Content = scroll;
        _timer.Tick += async (_, _) => await PollAsync();
        Loaded += async (_, _) =>
        {
            _timer.Start();
            await PollAsync();
        };
        Closed += (_, _) => _timer.Stop();
    }

    private Brush Res(string key) => (Brush)FindResource(key);

    private Border Card(string title, params UIElement[] children)
    {
        var stack = new StackPanel();
        stack.Children.Add(new TextBlock { Text = title, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 6) });
        foreach (var c in children)
        {
            stack.Children.Add(c);
        }
        return new Border { Style = (Style)FindResource("Card"), Child = stack, Margin = new Thickness(0, 12, 0, 0) };
    }

    private static Button Text(string text, string tip, Action click)
    {
        var b = new Button { Content = text, ToolTip = tip, Margin = new Thickness(0, 0, 6, 0), Padding = new Thickness(10, 2, 10, 2) };
        b.Click += (_, _) => click();
        return b;
    }

    private static async Task<ApiResult<bool>> Wrap<T>(Task<ApiResult<T>> call) => (await call).Map(_ => true);

    private async Task PollAsync()
    {
        if (_polling)
        {
            return;
        }
        _polling = true;
        try
        {
            var r = await _client().GetMicroModelAsync(_id);
            if (!r.Ok)
            {
                _state.Text = r.RouteMissing ? "This server's build has no micromodels: update its amql-server." : r.Error;
                _state.Foreground = Res("BadBrush");
                return;
            }
            _status = MicroModelStatus.From(_id, r.Value!, _status, DateTime.UtcNow);
            Show(_status);
        }
        finally
        {
            _polling = false;
        }
    }

    private void Show(MicroModelStatus s)
    {
        _state.Text = $"Live · schema {s.SchemaHash}";
        _state.Foreground = Res("TextFillColorSecondaryBrush");
        _shape.Text = s.ShapeLine;
        _lastError.Text = s.LastError ?? "";
        _lastError.Foreground = Res("BadBrush");
        _lastError.Visibility = s.LastError is null ? Visibility.Collapsed : Visibility.Visible;
        _ticks.Text = s.TicksLine;
        _data.Text = s.DataLine;
        _loss.Text = s.LossLine;
        _latency.Text = s.LatencyLine;
        _versionsLine.Text = s.VersionsLine;
        string shown = string.Join("\n", s.Versions.Select(v => v.Label));
        if (shown == _versionsShown)
        {
            return;
        }
        _versionsShown = shown;
        _versions.Children.Clear();
        foreach (var v in s.Versions.AsEnumerable().Reverse())
        {
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
            var buttons = new StackPanel { Orientation = Orientation.Horizontal };
            var promote = Text("Promote", "Clients' caches move to this version", () => Act($"promote v{v.Version}", c => c.PromoteMicroModelAsync(_id, v.Version)));
            promote.IsEnabled = !v.Promoted;
            buttons.Children.Add(promote);
            buttons.Children.Add(Text("Roll back to it", "The live model takes this version's weights and keeps learning from there", () =>
            {
                if (MessageBox.Show(this, $"Roll {_id} back to v{v.Version}?\n\nThe live weights are replaced by v{v.Version}'s; what it learnt since is lost unless it was snapshotted.",
                        "Roll back", MessageBoxButton.OKCancel, MessageBoxImage.Question) == MessageBoxResult.OK)
                {
                    Act($"roll back to v{v.Version}", c => c.RollbackMicroModelAsync(_id, v.Version));
                }
            }));
            DockPanel.SetDock(buttons, Dock.Right);
            row.Children.Add(buttons);
            row.Children.Add(new TextBlock { Text = v.Label, VerticalAlignment = VerticalAlignment.Center, FontWeight = v.Promoted ? FontWeights.SemiBold : FontWeights.Normal });
            _versions.Children.Add(row);
        }
        // the choice stays across refreshes (the list is rebuilt each time); a version that went falls back to live
        var choices = new[] { "live", "promoted" }.Concat(s.Versions.Select(v => v.Version.ToString())).ToArray();
        string? chosen = _tryVersion.SelectedItem as string;
        if (_tryVersion.ItemsSource is not string[] was || !was.SequenceEqual(choices))
        {
            _tryVersion.ItemsSource = choices;
        }
        _tryVersion.SelectedIndex = Math.Max(0, Array.IndexOf(choices, chosen));
    }

    private async void Act(string doing, Func<ServerClient, Task<ApiResult<bool>>> action)
    {
        _action.Foreground = Res("TextFillColorSecondaryBrush");
        _action.Text = $"{doing}…";
        var r = await action(_client());
        _action.Text = r.Ok ? $"{doing}: done" : $"{doing}: {r.Error}";
        _action.Foreground = Res(r.Ok ? "GoodBrush" : "BadBrush");
        _versionsShown = "";
        await PollAsync();
    }

    private async Task TryAsync()
    {
        if (_status is null)
        {
            return;
        }
        var x = _status.ParseFeatures(_try.Text, out var error);
        if (x is null)
        {
            _tryResult.Text = error;
            _tryResult.Foreground = Res("BadBrush");
            return;
        }
        var r = await _client().PredictMicroModelAsync(_id, x, _tryVersion.SelectedItem as string ?? "live", _status.SchemaHash);
        _tryResult.Text = r.Ok ? _status.OutputsLine(r.Value!) : r.Error;
        _tryResult.Foreground = Res(r.Ok ? "TextFillColorPrimaryBrush" : "BadBrush");
    }

    private async Task DeleteAsync()
    {
        if (MessageBox.Show(this, $"Delete the micromodel {_id}?\n\nIt is taken off the server and its container, with every version, is deleted. This cannot be undone.",
                "Delete micromodel", MessageBoxButton.OKCancel, MessageBoxImage.Warning) != MessageBoxResult.OK)
        {
            return;
        }
        _timer.Stop();
        var r = await _client().DeleteMicroModelAsync(_id);
        if (r.Ok)
        {
            Close();
            return;
        }
        _action.Text = $"delete: {r.Error}";
        _action.Foreground = Res("BadBrush");
        _timer.Start();
    }
}
