using System.ComponentModel;
using System.IO;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Services;
using Microsoft.Win32;

namespace Amql.Gui.Dialogs;

/// <summary>
/// Sends a container from this computer to the stores of one or more remote servers (<see cref="ContainerTransfer"/>):
/// the files are hashed once, sent to each ticked server in turn with its own progress, and checked by each server
/// before they appear there; then, optionally, the model is added on one of them with this computer's settings for it.
/// A send stopped (Stop, or the dialog closed) resumes where it stopped when sent again.
/// </summary>
public partial class SendModelDialog : Window
{
    private sealed record TargetRow(RemoteServer Server, CheckBox Check, ProgressBar Bar, TextBlock Text);

    private readonly List<TargetRow> _targets = new();
    private readonly JsonObject? _localEntry;
    private CancellationTokenSource? _cts;
    private string? _path;

    /// <param name="model">The model to send, from the Server page; null: chosen here.</param>
    /// <param name="localEntry">Its --config entry on this computer (settings carried over), when it has one.</param>
    /// <param name="target">A server to tick at the start.</param>
    public SendModelDialog(ModelEntry? model, JsonObject? localEntry, RemoteServer? target)
    {
        _localEntry = localEntry;
        InitializeComponent();
        foreach (var server in RemoteServers.All)
        {
            var row = new StackPanel { Margin = new Thickness(0, 2, 0, 4) };
            var check = new CheckBox { Content = $"{server.Label}  ·  {server.Settings.Url}", IsChecked = ReferenceEquals(server, target) };
            check.Checked += (_, _) => FillRegister();
            check.Unchecked += (_, _) => FillRegister();
            var bar = new ProgressBar { Height = 4, Maximum = 1, Margin = new Thickness(24, 3, 0, 0), Visibility = Visibility.Collapsed };
            var text = new TextBlock { Style = (Style)FindResource("Caption"), Margin = new Thickness(24, 2, 0, 0), TextWrapping = TextWrapping.Wrap };
            row.Children.Add(check);
            row.Children.Add(bar);
            row.Children.Add(text);
            TargetRows.Children.Add(row);
            _targets.Add(new TargetRow(server, check, bar, text));
        }
        if (_targets.Count == 0)
        {
            TargetRows.Children.Add(new TextBlock
            {
                Text = "No remote servers yet: connect to one from the Home page first.",
                Style = (Style)FindResource("Caption"),
            });
            SendButton.IsEnabled = false;
        }
        FillRegister();
        if (model is not null)
        {
            ModelBox.Items.Add(new ComboBoxItem { Content = model.Name, Tag = model.Path });
            ModelBox.SelectedIndex = 0;
            IdBox.Text = localEntry?["id"]?.GetValue<string>() ?? model.Name;
        }
        else
        {
            Loaded += async (_, _) => await FillModelsAsync();
        }
    }

    private async Task FillModelsAsync()
    {
        ModelText.Text = "Looking for this computer's models…";
        var models = await ModelLibrary.ScanAsync(AppSettings.Current);
        foreach (var m in models.Where(m => m.Kind != ModelKind.Unservable))
        {
            ModelBox.Items.Add(new ComboBoxItem { Content = $"{m.Name}  ({m.KindLabel.ToLowerInvariant()}, {m.SizeLabel})", Tag = m.Path, ToolTip = m.Path });
        }
        ModelText.Text = ModelBox.Items.Count == 0 ? "No models found on this computer: choose a container folder with the folder button." : "";
    }

    private void OnBrowse(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "A container folder (it holds index.json)" };
        if (dlg.ShowDialog(this) != true)
        {
            return;
        }
        if (!File.Exists(Path.Combine(dlg.FolderName, "index.json")))
        {
            MessageBox.Show(this, "That folder is not a container (it has no index.json).", Title, MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        var item = new ComboBoxItem { Content = Path.GetFileName(dlg.FolderName), Tag = dlg.FolderName, ToolTip = dlg.FolderName };
        ModelBox.Items.Add(item);
        ModelBox.SelectedItem = item;
    }

    private void OnModelChosen(object sender, SelectionChangedEventArgs e)
    {
        _path = (ModelBox.SelectedItem as ComboBoxItem)?.Tag as string;
        if (_path is null)
        {
            return;
        }
        NameBox.Text = ContainerTransfer.StoreName(_path);
        if (_localEntry is null || IdBox.Text.Length == 0)
        {
            IdBox.Text = ServerOptions.Served(AppSettings.Current.Server, _path)?.EffectiveId ?? Path.GetFileName(_path.TrimEnd('\\', '/'));
        }
        try
        {
            var files = ContainerTransfer.Files(_path);
            ModelText.Text = $"{_path} · {files.Count} files · {Format.Bytes(files.Sum(f => f.Bytes))}" +
                             (Directory.Exists(Path.Combine(_path, "kv-cache")) ? " (its kv-cache folder stays here)" : "");
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            ModelText.Text = ex.Message;
        }
    }

    private void FillRegister()
    {
        var keep = (RegisterBox.SelectedItem as ComboBoxItem)?.Tag;
        RegisterBox.Items.Clear();
        RegisterBox.Items.Add(new ComboBoxItem { Content = "None: only send it", Tag = null });
        foreach (var t in _targets.Where(t => t.Check.IsChecked == true))
        {
            RegisterBox.Items.Add(new ComboBoxItem { Content = t.Server.Label, Tag = t.Server });
        }
        RegisterBox.SelectedItem = RegisterBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => i.Tag is not null && ReferenceEquals(i.Tag, keep))
                                   ?? (RegisterBox.Items.Count == 2 ? RegisterBox.Items[1] : RegisterBox.Items[0]);
    }

    private void Status(string text, string brush = "TextFillColorSecondaryBrush")
    {
        StatusText.Text = text;
        StatusText.Foreground = (Brush)FindResource(brush);
    }

    private async void OnSend(object sender, RoutedEventArgs e)
    {
        if (_cts is not null)
        {
            _cts.Cancel();
            return;
        }
        if (_path is null)
        {
            Status("Choose a model to send.", "BadBrush");
            return;
        }
        string name = NameBox.Text.Trim();
        if (ContainerTransfer.ValidateName(name) is { } invalid)
        {
            Status(invalid, "BadBrush");
            return;
        }
        var chosen = _targets.Where(t => t.Check.IsChecked == true).ToList();
        if (chosen.Count == 0)
        {
            Status("Tick at least one server.", "BadBrush");
            return;
        }
        var register = (RegisterBox.SelectedItem as ComboBoxItem)?.Tag as RemoteServer;
        string modelId = IdBox.Text.Trim();
        if (register is not null && modelId.Length == 0)
        {
            Status("Give the model a name, or choose not to add it.", "BadBrush");
            return;
        }

        _cts = new CancellationTokenSource();
        SetBusy(true);
        bool update = UpdateCheck.IsChecked == true;
        bool replace = update || ReplaceCheck.IsChecked == true;
        var outcomes = new List<TransferOutcome>();
        try
        {
            if (Amql.MicroModel.Hosting.MicroModelContainer.Is(_path) && ServerController.Instance.IsRunning)
            {
                // a micromodel this computer's server has open learns in memory: its weights as of now go to its
                // container first, so the copy sent is current (a model it does not have open is already on disk)
                string localId = _localEntry?["id"]?.GetValue<string>() ?? System.IO.Path.GetFileName(_path.TrimEnd('\\', '/'));
                Status("Writing the micromodel's live weights to its container…");
                _ = await ServerClient.ForRunningServer().CheckpointMicroModelAsync(localId, _cts.Token);
            }
            var files = await Task.Run(() => ContainerTransfer.Files(_path));
            var hashes = new TransferHashes();   // taken as the files are read to send: one read, not two

            foreach (var t in chosen)
            {
                t.Bar.Visibility = Visibility.Visible;
                t.Bar.Value = 0;
                var started = DateTime.UtcNow;
                long startBytes = -1;
                var progress = new Progress<TransferProgress>(p =>
                {
                    t.Bar.Value = p.Total == 0 ? 1 : p.Done / (double)p.Total;
                    if (startBytes < 0) startBytes = p.Done;
                    double seconds = (DateTime.UtcNow - started).TotalSeconds;
                    string rate = seconds > 1 && p.Done > startBytes ? $" · {Format.Bytes((long)((p.Done - startBytes) / seconds))}/s" : "";
                    t.Text.Text = p.Phase switch
                    {
                        "sending" => $"Sending {Format.Bytes(p.Done)} of {Format.Bytes(p.Total)}{rate}",
                        "hashing" => $"Reading what {t.Server.Label} already holds of {p.File}, to check it arrives whole…",
                        "comparing" => $"Comparing {p.File} with {t.Server.Label}'s copy…",
                        "checking" => update ? "The server is checking every file, then swapping them under its models…" : "The server is checking every file…",
                        "done" => "Arrived",
                        _ => t.Text.Text,
                    };
                });
                Status($"Sending to {t.Server.Label}…");
                var outcome = await Task.Run(() => ContainerTransfer.SendAsync(files, hashes, name,
                    new TransferTarget(t.Server.Label, t.Server.Client), replace, progress, _cts.Token, update));
                outcomes.Add(outcome);
                t.Text.Text = outcome.Message;
                t.Text.Foreground = (Brush)FindResource(outcome.Ok ? "GoodBrush" : "BadBrush");
            }

            if (register is not null && !update && outcomes.FirstOrDefault(o => o.Target == register.Label) is { Ok: true, Stored: { } stored })
            {
                Status($"Adding {modelId} on {register.Label}{(LoadCheck.IsChecked == true ? " and loading it" : "")}…");
                var put = await register.Client.PutModelAsync(modelId, ContainerTransfer.RemoteEntry(_localEntry, stored.Path, LoadCheck.IsChecked == true), _cts.Token);
                Status(put.Ok ? $"{modelId} is on {register.Label} ({put.Value!.State})." : $"Sent, but adding {modelId} on {register.Label} failed: {put.Error}",
                    put.Ok ? "GoodBrush" : "BadBrush");
            }
            else
            {
                int ok = outcomes.Count(o => o.Ok);
                Status(ok == outcomes.Count ? $"Sent to {ok} server{(ok == 1 ? "" : "s")}." : $"Sent to {ok} of {outcomes.Count} servers; see each above.",
                    ok == outcomes.Count ? "GoodBrush" : "BadBrush");
            }
        }
        catch (OperationCanceledException)
        {
            Status("Stopped. What arrived is kept on each server: send again to carry on from there.", "WarnBrush");
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            Status(ex.Message, "BadBrush");
        }
        finally
        {
            _cts.Dispose();
            _cts = null;
            SetBusy(false);
        }
    }

    private void SetBusy(bool busy)
    {
        SendButton.Content = busy ? "Stop" : "Send";
        SendButton.IsDefault = !busy;
        ModelBox.IsEnabled = NameBox.IsEnabled = ReplaceCheck.IsEnabled = UpdateCheck.IsEnabled = RegisterBox.IsEnabled = IdBox.IsEnabled = LoadCheck.IsEnabled = !busy;
        foreach (var t in _targets)
        {
            t.Check.IsEnabled = !busy;
        }
    }

    private void OnClose(object sender, RoutedEventArgs e) => Close();

    protected override void OnClosing(CancelEventArgs e)
    {
        if (_cts is not null)
        {
            if (MessageBox.Show(this, "Stop sending?\n\nWhat has arrived is kept on each server, and sending again carries on from there.", Title,
                    MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
            {
                e.Cancel = true;
                return;
            }
            _cts.Cancel();
        }
        base.OnClosing(e);
    }
}
