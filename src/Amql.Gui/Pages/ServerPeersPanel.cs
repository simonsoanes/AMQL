using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using Amql.Gui.Services;

namespace Amql.Gui.Pages;

/// <summary>
/// A server's peers (docs/server.md, "Peers"): the other servers it repeats adapter changes and updates on, as the
/// node itself reports them (<c>GET /amql/peers</c>), each with whether it answers and its build. Add and Remove edit
/// a draft; Save sends it to the node (<c>PUT</c>), which keeps it in its state file, and the list is read again from
/// the node. Nothing is saved on this computer. Shared by the Server page and a remote server's page; the logic is
/// <see cref="PeersModel"/>'s.
/// </summary>
public sealed class ServerPeersPanel : StackPanel
{
    private readonly PeersModel _model;
    private readonly TextBlock _summary = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 6) };
    private readonly StackPanel _rows = new();
    private readonly TextBox _address = new() { MinWidth = 260, Margin = new Thickness(0, 0, 6, 0), VerticalContentAlignment = VerticalAlignment.Center };
    private readonly Button _add;
    private readonly Button _save;
    private readonly Button _revert;
    private readonly Button _reset;
    private readonly Button _refresh;
    private readonly TextBlock _message = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0), Visibility = Visibility.Collapsed };

    public PeersModel Model => _model;

    /// <param name="client">The server to ask; null while it is not running.</param>
    public ServerPeersPanel(Func<ServerClient?> client)
    {
        _model = new PeersModel(client);
        _add = Button("Add", "Add this address to the list (Save sends the list to the server)", (_, _) => OnAdd());
        _save = Button("Save", "Send the list to the server, which keeps it in its state file, then read it back", async (_, _) => await _model.SaveAsync());
        _revert = Button("Revert", "Throw away the changes: the server's list again", (_, _) => _model.Revert());
        _reset = Button("Use start settings", "Ask the server to forget the list saved at run time and use its --peers / AMQL_PEERS / --config list again",
            async (_, _) => await OnResetAsync());
        _refresh = Button("", "Ask the server again", async (_, _) => await _model.RefreshAsync());
        var icon = new TextBlock { Text = "\uE72C" };   // refresh
        icon.SetResourceReference(StyleProperty, "Icon");
        _refresh.Content = icon;

        _address.KeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter)
            {
                e.Handled = true;
                OnAdd();
            }
        };
        var caption = new TextBlock
        {
            Text = "The other servers this one repeats adapter changes on (and updates first). The list is the server's own, read from it each time; " +
                   "Save sends it there and the server keeps it across restarts.",
            TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(0, 0, 0, 6),
        };
        caption.SetResourceReference(StyleProperty, "Caption");
        Children.Add(caption);
        Children.Add(_summary);
        Children.Add(_rows);
        var add = new DockPanel { Margin = new Thickness(0, 6, 0, 0) };
        var buttons = new StackPanel { Orientation = Orientation.Horizontal };
        buttons.Children.Add(_add);
        buttons.Children.Add(_save);
        buttons.Children.Add(_revert);
        buttons.Children.Add(_reset);
        buttons.Children.Add(_refresh);
        DockPanel.SetDock(buttons, Dock.Right);
        add.Children.Add(buttons);
        _address.ToolTip = "A peer's base URL, such as http://10.0.0.3:8010 (http:// is added when no scheme is given)";
        add.Children.Add(_address);
        Children.Add(add);
        Children.Add(_message);
        _model.Changed += Render;
        Render();
    }

    private static Button Button(string text, string tip, RoutedEventHandler click)
    {
        var b = new Button { Content = text, ToolTip = tip, Margin = new Thickness(6, 0, 0, 0), Padding = new Thickness(10, 2, 10, 2) };
        ToolTipService.SetShowOnDisabled(b, true);
        b.Click += click;
        return b;
    }

    private Brush Res(string key) => (Brush)FindResource(key);

    /// <summary>Reads the node's list again (the page calls it when the server comes up and now and then).</summary>
    public Task RefreshAsync(bool probe = true) => _model.RefreshAsync(probe);

    private void OnAdd()
    {
        if (_model.Add(_address.Text) is { } problem)
        {
            ShowMessage(problem, error: true);
            return;
        }
        _address.Clear();
    }

    private async Task OnResetAsync()
    {
        if (_model.Node is not { } n)
        {
            return;
        }
        string to = n.Start.Count == 0 ? "no peers" : string.Join(", ", n.Start);
        if (MessageBox.Show(Window.GetWindow(this),
                $"Forget the peers saved on the server and use its start settings' list ({to}) again?",
                "Peers", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
        {
            return;
        }
        await _model.ResetAsync();
    }

    private void ShowMessage(string text, bool error)
    {
        _message.Visibility = Visibility.Visible;
        _message.Text = text;
        _message.Foreground = Res(error ? "BadBrush" : "GoodBrush");
    }

    private void Render()
    {
        _summary.Text = _model.Summary;
        _summary.Foreground = _model.Error is null ? TryFindResource("TextFillColorPrimaryBrush") as Brush ?? Brushes.Black : Res("BadBrush");
        _rows.Children.Clear();
        bool editable = _model.CanChange && !_model.Busy;
        foreach (var (url, status) in _model.Rows)
        {
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
            var dot = new Ellipse
            {
                Width = 9,
                Height = 9,
                Margin = new Thickness(0, 0, 8, 0),
                VerticalAlignment = VerticalAlignment.Center,
                Fill = status?.Reachable switch { true => Res("GoodBrush"), false => Res("BadBrush"), _ => Res("WarnBrush") },
            };
            row.Children.Add(dot);
            var remove = Button("Remove", "Take it off the list (Save sends the list to the server)", (_, _) => _model.Remove(url));
            remove.IsEnabled = editable;
            DockPanel.SetDock(remove, Dock.Right);
            row.Children.Add(remove);
            var text = new StackPanel();
            text.Children.Add(new TextBlock { Text = url, FontWeight = FontWeights.SemiBold });
            var detail = new TextBlock { Text = PeersModel.StatusText(status), TextWrapping = TextWrapping.Wrap };
            detail.SetResourceReference(StyleProperty, "Caption");
            text.Children.Add(detail);
            row.Children.Add(text);
            _rows.Children.Add(row);
        }
        _address.IsEnabled = _add.IsEnabled = editable;
        _save.IsEnabled = editable && _model.Dirty;
        _revert.IsEnabled = !_model.Busy && _model.Dirty;
        _reset.IsEnabled = editable && _model.Node is { Source: "state" };
        _refresh.IsEnabled = !_model.Busy;
        if (_model.Message is { } m)
        {
            ShowMessage(m, _model.MessageIsError);
        }
        else if (_model.Busy)
        {
            ShowMessage("Asking the server…", error: false);
            _message.Foreground = (Brush)FindResource("TextFillColorSecondaryBrush");
        }
        else
        {
            _message.Visibility = Visibility.Collapsed;
        }
    }
}
