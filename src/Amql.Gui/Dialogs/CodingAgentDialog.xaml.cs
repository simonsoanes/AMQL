using System.IO;
using System.Net.Http;
using System.Windows;
using Amql.Gui.Services;

namespace Amql.Gui.Dialogs;

/// <summary>Picks a chat model of this machine's server and a folder, then starts the Ariadne coding agent on them,
/// downloading Ariadne first (after asking, the first time) when it is not installed.</summary>
public partial class CodingAgentDialog : Window
{
    private CancellationTokenSource? _download;

    public CodingAgentDialog()
    {
        InitializeComponent();
        FolderBox.Text = AppSettings.Current.Ariadne.Folder ?? "";
        StartButton.IsEnabled = false;
        Loaded += async (_, _) => await LoadModelsAsync();
        Closing += (_, _) => _download?.Cancel();
    }

    private async Task LoadModelsAsync()
    {
        var server = ServerController.Instance;
        if (!server.IsRunning)
        {
            StatusText.Text = "Start the server first: the agent uses one of its chat models.";
            return;
        }
        StatusText.Text = "Asking the server for its models…";
        List<string> chat;
        try
        {
            var models = await new ServerClient(server.BaseUrl, server.ApiKey).GetModelsAsync();
            chat = models.Where(m => m.Capabilities.Length == 0 || m.Capabilities.Any(c => c.Contains("chat", StringComparison.OrdinalIgnoreCase)))
                .Select(m => m.Id).ToList();
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
        {
            StatusText.Text = $"The server did not answer: {e.Message}";
            return;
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
        if (ModelBox.SelectedItem is not string model || _download is not null)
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
            StartButton.IsEnabled = ModelBox.IsEnabled = FolderBox.IsEnabled = false;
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
                StartButton.IsEnabled = ModelBox.IsEnabled = FolderBox.IsEnabled = true;
            }
        }

        try
        {
            var server = ServerController.Instance;
            AriadneAgent.Launch(exe, server.BaseUrl, server.ApiKey, model, folder);
            DialogResult = true;
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            StatusText.Text = $"Could not start Ariadne: {ex.Message}";
        }
    }
}
