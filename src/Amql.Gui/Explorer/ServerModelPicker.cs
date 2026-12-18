using System.Windows;
using System.Windows.Controls;
using Amql.Gui.Services;

namespace Amql.Gui.Explorer;

/// <summary>Chooses a model (or a model-store container) on a server, this machine's or a remote one, to explore.</summary>
public sealed class ServerModelPicker : Window
{
    private sealed record ServerChoice(string Label, string Name, Func<ServerClient> Client)
    {
        public override string ToString() => Label;
    }

    private sealed record Item(string Label, string Name, bool Container)
    {
        public override string ToString() => Label;
    }

    private readonly ComboBox _servers = new() { Margin = new Thickness(0, 0, 0, 8) };
    private readonly ListBox _items = new() { Height = 300 };
    private readonly TextBlock _status = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 8, 0, 0), Foreground = System.Windows.Media.Brushes.Gray };
    private readonly Button _open = new() { Content = "Explore", IsDefault = true, MinWidth = 80, Padding = new Thickness(8, 4, 8, 4), Margin = new Thickness(0, 0, 8, 0), IsEnabled = false };
    private int _loads;

    public ExplorerSource? Chosen { get; private set; }

    public ServerModelPicker()
    {
        Title = "Explore a model on a server";
        Width = 520;
        SizeToContent = SizeToContent.Height;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        SetResourceReference(BackgroundProperty, "SolidBackgroundFillColorBaseBrush");

        if (ServerController.Instance.IsRunning)
        {
            _servers.Items.Add(new ServerChoice("This machine's server", "this machine's server", ServerClient.ForRunningServer));
        }
        foreach (var remote in RemoteServers.All)
        {
            var r = remote;
            _servers.Items.Add(new ServerChoice($"{r.Label} ({r.Settings.Url})", r.Label, () => r.Client));
        }

        var panel = new StackPanel { Margin = new Thickness(16) };
        panel.Children.Add(new TextBlock
        {
            Text = "The server reads the container on its own disk and sends what is in it; the weights stay there.",
            TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(0, 0, 0, 12),
        });
        panel.Children.Add(new TextBlock { Text = "Server", FontWeight = FontWeights.SemiBold });
        panel.Children.Add(_servers);
        panel.Children.Add(new TextBlock { Text = "Model", FontWeight = FontWeights.SemiBold });
        panel.Children.Add(_items);
        panel.Children.Add(_status);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
        var cancel = new Button { Content = "Cancel", IsCancel = true, MinWidth = 80, Padding = new Thickness(8, 4, 8, 4) };
        buttons.Children.Add(_open);
        buttons.Children.Add(cancel);
        panel.Children.Add(buttons);
        Content = panel;

        _servers.SelectionChanged += async (_, _) => await LoadAsync();
        _items.SelectionChanged += (_, _) => _open.IsEnabled = _items.SelectedItem is Item;
        _items.MouseDoubleClick += (_, _) => Accept();
        _open.Click += (_, _) => Accept();
        if (_servers.Items.Count == 0)
        {
            _status.Text = "No server to ask: start this machine's server on the Server page, or add a remote server.";
        }
        else
        {
            _servers.SelectedIndex = 0;
        }
    }

    private async Task LoadAsync()
    {
        if (_servers.SelectedItem is not ServerChoice server)
        {
            return;
        }
        int load = ++_loads;
        _items.Items.Clear();
        _status.Text = "Asking the server…";
        var client = server.Client();
        var models = await client.GetRemoteModelsAsync();
        var store = await client.GetStoreAsync();
        if (load != _loads)
        {
            return;
        }
        if (!models.Ok)
        {
            _status.Text = $"The server did not list its models: {models.Error}";
            return;
        }
        foreach (var m in models.Value!)
        {
            _items.Items.Add(new Item($"{m.Id}  ·  {m.Info.State}", m.Id, false));
        }
        if (store.Ok)
        {
            foreach (var c in store.Value!.Containers)
            {
                _items.Items.Add(new Item($"Store: {c.Name}  ·  {Format.Bytes(c.Bytes)}" + (c.Models.Count > 0 ? $"  ·  served as {string.Join(", ", c.Models)}" : ""), c.Name, true));
            }
        }
        _status.Text = _items.Items.Count == 0 ? "The server serves no models." : "";
    }

    private void Accept()
    {
        if (_servers.SelectedItem is not ServerChoice server || _items.SelectedItem is not Item item)
        {
            return;
        }
        string label = server.Name;
        Chosen = item.Container
            ? new ServerContainerSource(server.Client(), label, item.Name)
            : new ServerModelSource(server.Client(), label, item.Name);
        DialogResult = true;
    }
}
