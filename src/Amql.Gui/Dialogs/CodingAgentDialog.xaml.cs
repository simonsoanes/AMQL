using System.IO;
using System.Net.Http;
using System.Windows;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>Picks a chat model of this machine's server or a remote one, and a folder, then starts the Ariadne coding agent on them,
/// downloading Ariadne first (after asking, the first time) when it is not installed.</summary>
public partial class CodingAgentDialog : Window
{
    private CancellationTokenSource? _download;

    /// <summary>A server the agent can use: this computer's, or a remote one (Remote is null for local).</summary>
    private sealed record Target(string Label, RemoteServer? Remote)
    {
        public string? Id => Remote?.Settings.Id;
        public bool Available => Remote is not null || ServerController.Instance.IsRunning;
        public string BaseUrl => Remote?.Settings.Url ?? ServerController.Instance.BaseUrl;
        public string ApiKey => Remote is null ? ServerController.Instance.ApiKey : Remote.Key ?? "";
    }

    public CodingAgentDialog()
    {
        InitializeComponent();
        FolderBox.Text = AppSettings.Current.Ariadne.Folder ?? "";
        StartButton.IsEnabled = false;
        var targets = new List<Target> { new("This computer", null) };
        targets.AddRange(RemoteServers.All.Select(r => new Target(r.Label, r)));
        ServerLabel.Visibility = ServerBox.Visibility = targets.Count > 1 ? Visibility.Visible : Visibility.Collapsed;
        ServerBox.ItemsSource = targets;
        var lastId = AppSettings.Current.Ariadne.ServerId;
        // choosing the server loads its models, once the window is up
        Loaded += (_, _) => ServerBox.SelectedItem = targets.FirstOrDefault(t => t.Id == lastId) ?? targets[0];
        Closing += (_, _) => _download?.Cancel();
    }

    private Target? Selected => ServerBox.SelectedItem as Target;

    private async void OnServerChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (Selected is { } target)
        {
            await LoadModelsAsync(target);
        }
    }

    private async Task LoadModelsAsync(Target target)
    {
        ModelBox.ItemsSource = null;
        StartButton.IsEnabled = false;
        if (!target.Available)
        {
            StatusText.Text = "Start the server first: the agent uses one of its chat models.";
            return;
        }
        StatusText.Text = $"Asking {(target.Remote is null ? "the server" : target.Label)} for its models…";
        List<string> chat;
        try
        {
            var models = await new ServerClient(target.BaseUrl, target.ApiKey).GetModelsAsync();
            chat = models.Where(m => m.Capabilities.Length == 0 || m.Capabilities.Any(c => c.Contains("chat", StringComparison.OrdinalIgnoreCase)))
                .Select(m => m.Id).ToList();
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
        {
            if (Selected == target)
            {
                StatusText.Text = $"{target.Label} did not answer: {e.Message}";
            }
            return;
        }
        if (Selected != target)
        {
            return; // another server was picked while this one was answering
        }
        var last = AppSettings.Current.Ariadne.Model;
        ModelBox.ItemsSource = chat;
        ModelBox.SelectedItem = last is not null && chat.Contains(last) ? last : chat.FirstOrDefault();
        StartButton.IsEnabled = chat.Count > 0;
        StatusText.Text = chat.Count == 0
            ? "The server has no chat model loaded."
            : AriadneAgent.FindInstalled() is { } exe ? $"Ariadne is installed ({exe})." : "Ariadne is not installed yet; it is downloaded when you start it.";
    }

    private void OnBrowse(object sender, RoutedEventArgs e)
    {
        var dialog = new Microsoft.Win32.OpenFolderDialog { Title = "Folder for the coding agent to work in" };
        if (dialog.ShowDialog(this) == true)
        {
            FolderBox.Text = dialog.FolderName;
        }
    }

    private void OnCancel(object sender, RoutedEventArgs e)
    {
        if (_download is not null)
        {
            _download.Cancel();
            return;
        }
        DialogResult = false;
    }

    private async void OnStart(object sender, RoutedEventArgs e)
    {
        if (ModelBox.SelectedItem is not string model || Selected is not { } target || _download is not null)
        {
            return;
        }
        var settings = AppSettings.Current.Ariadne;
        string? folder = string.IsNullOrWhiteSpace(FolderBox.Text) ? null : FolderBox.Text.Trim();
        if (folder is not null && !Directory.Exists(folder))
        {
            StatusText.Text = $"The folder {folder} does not exist.";
            return;
        }
        settings.Model = model;
        settings.Folder = folder;
        settings.ServerId = target.Id;
        AppSettings.Current.Save();

        var exe = AriadneAgent.FindInstalled();
        if (exe is null)
        {
            if (!settings.DownloadAccepted)
            {
                var answer = MessageBox.Show(this,
                    "The Ariadne coding agent is a separate app that is not open source and does not come with AMQL Studio.\n\n" +
                    $"Download it (about 220 MB) from\n{settings.DownloadUrl}\nand run it?\n\n" +
                    "It runs on this computer against the model you chose, and is kept for next time.",
                    "Download Ariadne?", MessageBoxButton.YesNo, MessageBoxImage.Question);
                if (answer != MessageBoxResult.Yes)
                {
                    return;
                }
                settings.DownloadAccepted = true;
                AppSettings.Current.Save();
            }
            _download = new CancellationTokenSource();
            StartButton.IsEnabled = ModelBox.IsEnabled = FolderBox.IsEnabled = ServerBox.IsEnabled = false;
            try
            {
                var progress = new Progress<(long Done, long? Total)>(p => StatusText.Text = p.Total is { } t && t > 0
                    ? $"Downloading Ariadne… {p.Done * 100 / t}% of {Format.Bytes(t)}"
                    : $"Downloading Ariadne… {Format.Bytes(p.Done)}");
                exe = await AriadneAgent.DownloadAsync(settings.DownloadUrl, progress, _download.Token);
            }
            catch (OperationCanceledException)
            {
                StatusText.Text = "Download cancelled.";
                return;
            }
            catch (Exception ex) when (ex is HttpRequestException or IOException or InvalidDataException or UnauthorizedAccessException)
            {
                StatusText.Text = $"Could not download Ariadne: {ex.Message}";
                return;
            }
            finally
            {
                _download.Dispose();
                _download = null;
                StartButton.IsEnabled = ModelBox.IsEnabled = FolderBox.IsEnabled = ServerBox.IsEnabled = true;
            }
        }

        try
        {
            AriadneAgent.Launch(exe, target.BaseUrl, target.ApiKey, model, folder);
            DialogResult = true;
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            StatusText.Text = $"Could not start Ariadne: {ex.Message}";
        }
    }
}
