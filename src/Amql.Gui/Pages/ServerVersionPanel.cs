using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Amql.Gui.Services;

namespace Amql.Gui.Pages;

/// <summary>
/// A server's build (<c>GET /amql/version</c>) with <b>Check for updates</b> (<c>POST /amql/update/check</c>: the server
/// fetches its branch and says how far behind it is) and, where the server can rebuild and replace itself and a newer
/// build is waiting, <b>Update now</b> (<c>POST /amql/update</c>, followed until it ends). Shared by the Server page
/// (this computer's server) and a remote server's page.
/// </summary>
public sealed class ServerVersionPanel : StackPanel
{
    private readonly Func<ServerClient?> _client;
    private readonly string _label;
    private readonly TextBlock _version = new() { TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center, Text = "–" };
    private readonly TextBlock _result = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 0), Visibility = Visibility.Collapsed };
    private readonly StackPanel _commits = new() { Margin = new Thickness(12, 2, 0, 0) };
    private readonly Button _check;
    private readonly Button _update;
    private readonly DispatcherTimer _follow = new() { Interval = TimeSpan.FromSeconds(3) };
    private ServerVersion? _shown;
    private UpdateCheck? _lastCheck;
    private bool _busy;
    private DateTimeOffset? _startedBefore;

    /// <param name="client">The server to ask; null while it is not running.</param>
    /// <param name="label">How the server is named in the update question.</param>
    public ServerVersionPanel(Func<ServerClient?> client, string label)
    {
        _client = client;
        _label = label;
        _check = Button("Check for updates", "Ask the server to fetch its branch and compare it with the build it runs", OnCheck);
        _update = Button("Update now…", "Rebuild the server from its branch and replace it (its peers first), keeping its models", OnUpdate);
        _update.Visibility = Visibility.Collapsed;
        var top = new DockPanel();
        var buttons = new StackPanel { Orientation = Orientation.Horizontal };
        buttons.Children.Add(_check);
        buttons.Children.Add(_update);
        DockPanel.SetDock(buttons, Dock.Right);
        top.Children.Add(buttons);
        top.Children.Add(_version);
        Children.Add(top);
        Children.Add(_result);
        Children.Add(_commits);
        _follow.Tick += async (_, _) => await FollowAsync();
        Unloaded += (_, _) => _follow.Stop();
    }

    private static Button Button(string text, string tip, RoutedEventHandler click)
    {
        var b = new Button { Content = text, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(10, 2, 10, 2) };
        ToolTipService.SetShowOnDisabled(b, true);
        b.Click += click;
        return b;
    }

    private Brush Res(string key) => (Brush)FindResource(key);

    /// <summary>Asks the server for its build again (call it when the page polls; cheap).</summary>
    public async Task RefreshAsync()
    {
        if (_client() is not { } client)
        {
            Show(null, "–");
            return;
        }
        var r = await client.GetVersionAsync();
        Show(r.Ok ? r.Value : null, r.Ok ? null : r.Error ?? "–");
    }

    /// <summary>The server stopped or does not answer.</summary>
    public void Clear() => Show(null, "–");

    private void Show(ServerVersion? v, string? error)
    {
        _shown = v;
        _version.Text = v?.Describe() ?? error ?? "–";
        _check.IsEnabled = v is { CanCheck: true } && !_busy;
        _check.ToolTip = v is null ? "The server does not answer"
            : v.CanCheck ? "Ask the server to fetch its branch and compare it with the build it runs"
            : v.Reason ?? "This server cannot check for updates";
        if (v?.LastCheck is { } last && (_lastCheck is null || last.Checked > _lastCheck.Checked))
        {
            ShowCheck(last);
        }
        ShowUpdateButton();
        if (v is { Phase: not ("idle" or "done" or "failed") } && !_follow.IsEnabled)
        {
            _follow.Start();
        }
    }

    private void ShowUpdateButton()
    {
        bool waiting = _lastCheck is { Available: true };
        _update.Visibility = waiting ? Visibility.Visible : Visibility.Collapsed;
        _update.IsEnabled = waiting && _shown is { CanUpdate: true, Phase: "idle" or "done" or "failed" } && !_busy;
        _update.ToolTip = _shown is { CanUpdate: false } s
            ? s.Reason ?? "This server cannot update itself"
            : "Rebuild the server from its branch and replace it (its peers first), keeping its models";
    }

    private void ShowCheck(UpdateCheck c)
    {
        _lastCheck = c;
        _result.Visibility = Visibility.Visible;
        _result.Text = c.Describe() + (c.Checked is { } at ? $" · checked {at.ToLocalTime():HH:mm}" : "");
        _result.Foreground = Res(c.Behind is null && c.Available is null ? "BadBrush" : c.Available == true ? "WarnBrush" : "GoodBrush");
        _commits.Children.Clear();
        foreach (var commit in c.Commits.Take(8))
        {
            _commits.Children.Add(new TextBlock
            {
                Text = $"{commit.Short}  {commit.Subject}",
                Style = (Style)FindResource("Caption"),
                TextTrimming = TextTrimming.CharacterEllipsis,
                ToolTip = commit.Date is { } d ? $"{commit.Commit}\n{d.ToLocalTime():d MMM yyyy HH:mm}" : commit.Commit,
            });
        }
        if (c.Commits.Count > 8 || c.Behind > c.Commits.Count)
        {
            _commits.Children.Add(new TextBlock { Text = $"… and {Math.Max(c.Behind ?? 0, c.Commits.Count) - 8} more", Style = (Style)FindResource("Caption") });
        }
        ShowUpdateButton();
    }

    private async void OnCheck(object sender, RoutedEventArgs e)
    {
        if (_client() is not { } client)
        {
            return;
        }
        _busy = true;
        _check.IsEnabled = false;
        _result.Visibility = Visibility.Visible;
        _result.Foreground = Res("TextFillColorSecondaryBrush");
        _result.Text = "Checking: the server is fetching its branch…";
        try
        {
            var r = await client.CheckForUpdateAsync();
            if (r.Ok)
            {
                ShowCheck(r.Value!);
            }
            else
            {
                _result.Text = r.RouteMissing ? "This server's build predates update checks: update it by hand once" : r.Error;
                _result.Foreground = Res("BadBrush");
            }
        }
        finally
        {
            _busy = false;
            _check.IsEnabled = _shown is { CanCheck: true };
            ShowUpdateButton();
        }
    }

    private async void OnUpdate(object sender, RoutedEventArgs e)
    {
        if (_client() is not { } client || _lastCheck is not { } check)
        {
            return;
        }
        string what = check.Behind is { } n ? $"{n} newer commit{(n == 1 ? "" : "s")}" : "the newer build";
        if (MessageBox.Show(Window.GetWindow(this),
                $"Update {_label} to {what} on origin/{check.Ref ?? "main"}?\n\n" +
                "The server builds the branch, updates the peers it is configured with first, then drains its requests and replaces itself, " +
                "loading its models again. Its models are unavailable for a short time while each server restarts.",
                "Update server", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
        {
            return;
        }
        _busy = true;
        _update.IsEnabled = _check.IsEnabled = false;
        _result.Foreground = Res("TextFillColorSecondaryBrush");
        _result.Text = "Starting the update…";
        _startedBefore = _shown?.Started;
        var r = await client.StartUpdateAsync();
        _busy = false;
        if (!r.Ok)
        {
            _result.Text = r.Error;
            _result.Foreground = Res("BadBrush");
            ShowUpdateButton();
            return;
        }
        ShowRun(r.Value!);
        _follow.Start();
    }

    private async Task FollowAsync()
    {
        if (_client() is not { } client)
        {
            _follow.Stop();
            return;
        }
        var r = await client.GetUpdateAsync();
        if (!r.Ok)
        {
            // The server is between processes while it replaces itself.
            _result.Text = "Updating: waiting for the server to come back…";
            return;
        }
        var run = r.Value!;
        if (run.Running)
        {
            ShowRun(run);
            return;
        }
        if (run.Phase == "failed")
        {
            ShowRun(run);
            _follow.Stop();
            return;
        }
        // "done" from the old process (it stops a moment later) or "idle" from its successor: done only once a server
        // started after the update was asked for answers.
        var v = await client.GetVersionAsync();
        if (v.Ok && (_startedBefore is null || v.Value!.Started != _startedBefore))
        {
            _follow.Stop();
            _lastCheck = null;
            Show(v.Value, null);
            _result.Text = $"Updated: now {v.Value!.Describe()}";
            _result.Foreground = Res("GoodBrush");
            _commits.Children.Clear();
            ShowUpdateButton();
            return;
        }
        _result.Text = "Updating: waiting for the new server to start…";
    }

    private void ShowRun(UpdateRunStatus run)
    {
        _result.Visibility = Visibility.Visible;
        _commits.Children.Clear();
        string last = run.Log.LastOrDefault() ?? "";
        _result.Text = run.Phase switch
        {
            "failed" => $"The update failed: {run.Error}",
            "done" or "idle" => "Updated" + (run.TargetBuild is { } b ? $" to {b}" : ""),
            _ => $"Updating: {run.Phase}" + (last.Length > 0 ? $" · {last}" : ""),
        };
        _result.Foreground = Res(run.Phase == "failed" ? "BadBrush" : run.Running ? "WarnBrush" : "GoodBrush");
    }
}
