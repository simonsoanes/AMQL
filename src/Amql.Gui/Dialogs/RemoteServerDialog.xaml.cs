using System.Windows;
using System.Windows.Media;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>Connects to an amql-server on another machine (name, URL, API key), or edits one: the server is asked
/// first, and saved when it answers (or when the user saves it anyway, to connect later).</summary>
public partial class RemoteServerDialog : Window
{
    private readonly RemoteServer? _existing;

    public RemoteServerDialog(RemoteServer? existing)
    {
        _existing = existing;
        InitializeComponent();
        if (existing is not null)
        {
            Title = "Remote server";
            SaveButton.Content = "Save";
            NameBox.Text = existing.Settings.Name;
            UrlBox.Text = existing.Settings.Url;
            KeyBox.Password = existing.Key ?? "";
            HfTokenBox.IsChecked = existing.Settings.SendHfToken;
        }
        Loaded += (_, _) => (existing is null ? NameBox : UrlBox).Focus();
    }

    /// <summary>The server saved, once the dialog closes with true.</summary>
    public RemoteServer? Server { get; private set; }

    private async Task<(string? Url, ConnectionCheck? Check)> TestAsync()
    {
        string? url = RemoteServer.NormalizeUrl(UrlBox.Text, out var problem);
        if (url is null)
        {
            Show(problem!, "BadBrush");
            return (null, null);
        }
        TestButton.IsEnabled = SaveButton.IsEnabled = false;
        Show("Asking the server…", "TextFillColorSecondaryBrush");
        try
        {
            var check = await RemoteServer.CheckAsync(new ServerClient(url, KeyBox.Password.Trim()));
            Show(check.Message, check.Manageable ? "GoodBrush" : check.Reachable ? "WarnBrush" : "BadBrush");
            return (url, check);
        }
        finally
        {
            TestButton.IsEnabled = SaveButton.IsEnabled = true;
        }
    }

    private void Show(string text, string brush)
    {
        CheckText.Text = text;
        CheckText.Foreground = (Brush)FindResource(brush);
    }

    private async void OnTest(object sender, RoutedEventArgs e) => await TestAsync();

    private async void OnSave(object sender, RoutedEventArgs e)
    {
        var (url, check) = await TestAsync();
        if (url is null)
        {
            return;
        }
        if (check is { Manageable: false } &&
            MessageBox.Show(this, (check.Reachable ? check.Message : $"{url} does not answer now.") + "\n\nSave it anyway?", Title,
                MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes)
        {
            return;
        }
        string name = NameBox.Text.Trim().Length > 0 ? NameBox.Text.Trim() : new Uri(url).Host;
        if (_existing is null)
        {
            Server = RemoteServers.Add(name, url, KeyBox.Password.Trim(), HfTokenBox.IsChecked == true);
        }
        else
        {
            RemoteServers.Update(_existing, name, url, KeyBox.Password.Trim(), HfTokenBox.IsChecked == true);
            Server = _existing;
        }
        DialogResult = true;
    }
}
