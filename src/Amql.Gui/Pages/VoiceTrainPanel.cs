using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Windows;
using System.Windows.Controls;
using Amql.Gui.Services;
using Microsoft.Win32;

namespace Amql.Gui.Pages;

/// <summary>
/// The Train page's voice mode (docs/voice.md, "Training a voice"): a voice cloned from recordings of one speaker
/// by a server's speech model, its pace set and its likeness and intelligibility measured there
/// (<c>POST /amql/voices/train</c>, as <c>amql-cli train voice</c> does). The voice is kept in that server's voice
/// store, so it trains on the server that will speak it: Studio's own server, or a remote one.
/// </summary>
public sealed class VoiceTrainPanel : StackPanel
{
    private static readonly string[] Audio = [".wav", ".flac", ".mp3", ".ogg", ".opus", ".zip"];
    private const string AudioFilter = "Recordings (*.wav;*.flac;*.mp3;*.ogg;*.opus;*.zip)|*.wav;*.flac;*.mp3;*.ogg;*.opus;*.zip|All files|*.*";

    private readonly ComboBox _runOn = new() { MinWidth = 320, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _name = new();
    private readonly TextBox _aliases = new() { ToolTip = "Other names the voice answers to, comma-separated (for example the Piper name a client sends)" };
    private readonly ComboBox _language = new() { IsEditable = true, MinWidth = 200, HorizontalAlignment = HorizontalAlignment.Left,
        ToolTip = "Leave empty to let the model follow the text" };
    private readonly ListBox _recordings = new() { MinHeight = 70, MaxHeight = 160 };
    private readonly ComboBox _pace = new() { MinWidth = 320, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _wpm = new() { Width = 70, Text = "180", Margin = new Thickness(8, 0, 0, 0) };
    private readonly ListBox _paceRecordings = new() { MinHeight = 50, MaxHeight = 120 };
    private readonly DockPanel _paceRow;
    private readonly TextBox _sentences = new() { AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, MinHeight = 60, MaxHeight = 140,
        VerticalScrollBarVisibility = ScrollBarVisibility.Auto };
    private readonly TextBox _attribution = new(), _license = new(), _source = new();
    private readonly TextBox _referenceSeconds = new() { Width = 70, Text = "18", HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _heldOut = new() { Width = 70, Text = "6", HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _model = new() { ToolTip = "The speech model (empty: the server's one speech model)" };
    private readonly TextBox _transcriber = new() { ToolTip = "The transcription model (empty: the server's one; none: no transcription)" };
    private readonly Button _start;
    private readonly Button _cancel;
    private readonly TextBox _log = new() { IsReadOnly = true, TextWrapping = TextWrapping.Wrap, MinHeight = 80, MaxHeight = 320,
        VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Visibility = Visibility.Collapsed };
    private readonly TextBlock _status = new() { FontSize = 15, FontWeight = FontWeights.SemiBold, Text = "No voice trained yet", TextWrapping = TextWrapping.Wrap };
    private CancellationTokenSource? _running;

    public VoiceTrainPanel()
    {
        _start = new Button { Content = "Train voice", Padding = new Thickness(20, 7, 20, 7), MinWidth = 150, Margin = new Thickness(8, 0, 0, 0) };
        _start.SetResourceReference(StyleProperty, "AccentButtonStyle");
        _start.Click += async (_, _) => await StartAsync();
        _cancel = new Button { Content = "Cancel", Padding = new Thickness(14, 7, 14, 7), Visibility = Visibility.Collapsed };
        _cancel.Click += (_, _) => _running?.Cancel();

        foreach (string language in new[] { "", "English", "German", "French", "Spanish", "Italian", "Portuguese", "Russian", "Chinese", "Japanese", "Korean" })
        {
            _language.Items.Add(language);
        }
        _pace.Items.Add(new ComboBoxItem { Content = "The speaker's own pace (measured from their recordings)", Tag = "own" });
        _pace.Items.Add(new ComboBoxItem { Content = "Match other recordings (another voice it stands in for)", Tag = "match" });
        _pace.Items.Add(new ComboBoxItem { Content = "As the model says it (speed 1)", Tag = "model" });
        _pace.Items.Add(new ComboBoxItem { Content = "Words a minute:", Tag = "fixed" });
        _pace.SelectedIndex = 0;
        _pace.SelectionChanged += (_, _) => ShowPace();

        var header = new DockPanel { Margin = new Thickness(0, 0, 0, 4) };
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Top };
        buttons.Children.Add(_cancel);
        buttons.Children.Add(_start);
        DockPanel.SetDock(buttons, Dock.Right);
        header.Children.Add(buttons);
        var titles = new StackPanel();
        titles.Children.Add(Styled(new TextBlock { Text = "Train a voice" }, "PageTitle"));
        titles.Children.Add(Styled(new TextBlock
        {
            Text = "Clone a voice from recordings of one speaker. The server takes the voice from the first 18 seconds or so, holds the rest back, " +
                   "sets the voice's pace, and checks the clone: how alike it sounds to the held-back recordings and how well its words are understood. " +
                   "The voice is kept on that server, ready for speech requests by its name.",
        }, "PageSubtitle"));
        header.Children.Add(titles);
        Children.Add(header);

        var run = Card();
        run.Children.Add(_status);
        run.Children.Add(_log);
        Children.Add(run.Parent as UIElement);

        var where = Card();
        where.Children.Add(Row("Run on", _runOn));
        where.Children.Add(Help("The server that trains the voice and keeps it: this computer's server (started on the Server page, with a speech model that has a speaker encoder and, for pace and checks, a transcription model), or a remote one."));
        Children.Add(where.Parent as UIElement);

        var voice = Card();
        voice.Children.Add(Section("Recordings and voice"));
        voice.Children.Add(Row("Recordings", _recordings, Buttons(
            ("Add files…", "Add recordings or zips of them", (_, _) => AddFiles(_recordings)),
            ("Add folder…", "Add every recording in a folder", (_, _) => AddFolder(_recordings)),
            ("Remove", "Remove the chosen recording", (_, _) => Remove(_recordings)))));
        voice.Children.Add(Help("One speaker, as clean as can be: a few minutes is plenty (a minute at the least). Long recordings are cut at their pauses; the pieces go in file name order."));
        voice.Children.Add(Row("Voice name", _name));
        voice.Children.Add(Row("Also answers to", _aliases));
        voice.Children.Add(Row("Language", _language));
        _paceRow = Row("Pace", _pace, null);
        var paceLine = new StackPanel { Orientation = Orientation.Horizontal };
        _paceRow.Children.Remove(_pace);
        paceLine.Children.Add(_pace);
        paceLine.Children.Add(_wpm);
        _paceRow.Children.Add(paceLine);
        voice.Children.Add(_paceRow);
        voice.Children.Add(Row("Recordings to match", _paceRecordings, Buttons(
            ("Add files…", "Add recordings whose pace the voice should match", (_, _) => AddFiles(_paceRecordings)),
            ("Remove", "Remove the chosen recording", (_, _) => Remove(_paceRecordings)))));
        voice.Children.Add(Row("Lines to test with", _sentences));
        voice.Children.Add(Help("Optional, one a line, in the voice's language. Left empty, the clone says what the held-back recordings say (as the transcription model hears it)."));
        Children.Add(voice.Parent as UIElement);

        var credit = Card();
        credit.Children.Add(Section("Whose recordings"));
        credit.Children.Add(Row("Attribution", _attribution));
        credit.Children.Add(Row("Licence", _license));
        credit.Children.Add(Row("Source", _source));
        credit.Children.Add(Help("For recordings that are not your own: how the voice must be credited, the licence the recordings are under, and where they came from. Kept with the voice. Use only recordings whose licence allows a cloned voice."));
        Children.Add(credit.Parent as UIElement);

        var advanced = new StackPanel();
        advanced.Children.Add(Row("Reference seconds", _referenceSeconds));
        advanced.Children.Add(Row("Pieces held back", _heldOut));
        advanced.Children.Add(Row("Speech model", _model));
        advanced.Children.Add(Row("Transcription model", _transcriber));
        var expander = new Expander { Header = "Advanced", Content = advanced, Margin = new Thickness(0, 0, 0, 12) };
        Children.Add(expander);

        FillRunOn();
        RemoteServers.Changed += () => Dispatcher.Invoke(FillRunOn);
        ShowPace();
    }

    private void FillRunOn()
    {
        string? was = (_runOn.SelectedItem as ComboBoxItem)?.Tag as string;
        _runOn.Items.Clear();
        _runOn.Items.Add(new ComboBoxItem { Content = "This computer's server", Tag = "" });
        foreach (var server in RemoteServers.All)
        {
            _runOn.Items.Add(new ComboBoxItem { Content = $"{server.Label}  ·  {server.Settings.Url}", Tag = server.Settings.Id });
        }
        _runOn.SelectedItem = _runOn.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == was) ?? _runOn.Items[0];
    }

    private string PaceTag => (_pace.SelectedItem as ComboBoxItem)?.Tag as string ?? "own";

    private void ShowPace()
    {
        _wpm.Visibility = PaceTag == "fixed" ? Visibility.Visible : Visibility.Collapsed;
        if (_paceRecordings.Parent is DockPanel line)
        {
            line.Visibility = PaceTag == "match" ? Visibility.Visible : Visibility.Collapsed;
        }
    }

    private ServerClient? Client()
    {
        string id = (_runOn.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        if (id.Length == 0)
        {
            return ServerController.Instance.IsRunning ? ServerClient.ForRunningServer() : null;
        }
        return RemoteServers.Find(id)?.Client;
    }

    private async Task StartAsync()
    {
        var client = Client();
        var recordings = _recordings.Items.Cast<string>().ToList();
        var pace = _paceRecordings.Items.Cast<string>().ToList();
        string? problem = client is null ? "This computer's server is not running: start it on the Server page, or choose a remote server."
            : recordings.Count == 0 ? "Add the speaker's recordings."
            : string.IsNullOrWhiteSpace(_name.Text) ? "Give the voice a name."
            : PaceTag == "match" && pace.Count == 0 ? "Add the recordings whose pace the voice should match, or choose another pace."
            : PaceTag == "fixed" && !double.TryParse(_wpm.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out _) ? "Give the pace as a number of words a minute."
            : null;
        if (problem is not null)
        {
            _status.Text = problem;
            return;
        }
        var fields = new Dictionary<string, string>
        {
            ["name"] = _name.Text,
            ["aliases"] = _aliases.Text,
            ["language"] = _language.Text,
            ["pace"] = PaceTag == "fixed" ? _wpm.Text : PaceTag,
            ["sentences"] = _sentences.Text,
            ["attribution"] = _attribution.Text,
            ["license"] = _license.Text,
            ["source"] = _source.Text,
            ["reference_seconds"] = _referenceSeconds.Text,
            ["held_out"] = _heldOut.Text,
            ["model"] = _model.Text,
            ["transcriber"] = _transcriber.Text,
        };
        _running = new CancellationTokenSource();
        _start.Visibility = Visibility.Collapsed;
        _cancel.Visibility = Visibility.Visible;
        _log.Visibility = Visibility.Visible;
        _log.Text = "";
        _status.Text = $"Training '{_name.Text.Trim()}': sending {recordings.Count} recordings…";
        void Line(string text)
        {
            _log.AppendText(text + Environment.NewLine);
            _log.ScrollToEnd();
        }
        try
        {
            var done = await client!.TrainVoiceAsync(fields, recordings, PaceTag == "match" ? pace : [], m => Dispatcher.Invoke(() =>
            {
                _status.Text = $"Training '{_name.Text.Trim()}': {m}";
                Line(m);
            }), _running.Token);
            var report = done["report"]!.AsObject();
            var similarity = report["similarity"] as JsonObject;
            _status.Text = $"Voice '{done["voice"]?["name"]}' is ready: speed {(double?)report["speed"]:F2}" +
                (report["error_rate"] is { } er ? $", {(double)er:P1} of words misheard" : "") +
                (similarity?["clone"] is { } c ? $", likeness {c} (real recordings {similarity["real"]?.ToString() ?? "-"})" : "") +
                ". Try it on the Playground's speech tab.";
            Line("");
            Line(report.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (OperationCanceledException)
        {
            _status.Text = "Cancelled. The voice is stored as far as the run got.";
        }
        catch (Exception e)
        {
            _status.Text = "The voice was not trained";
            Line(e.Message);
        }
        finally
        {
            _running = null;
            _start.Visibility = Visibility.Visible;
            _cancel.Visibility = Visibility.Collapsed;
        }
    }

    private static void AddFiles(ListBox list)
    {
        var dialog = new OpenFileDialog { Filter = AudioFilter, Multiselect = true, Title = "Recordings" };
        if (dialog.ShowDialog() == true)
        {
            foreach (string file in dialog.FileNames.Order(StringComparer.Ordinal))
            {
                list.Items.Add(file);
            }
        }
    }

    private static void AddFolder(ListBox list)
    {
        var dialog = new OpenFolderDialog { Title = "A folder of recordings" };
        if (dialog.ShowDialog() == true)
        {
            foreach (string file in Directory.EnumerateFiles(dialog.FolderName).Where(f => Audio.Contains(Path.GetExtension(f).ToLowerInvariant()))
                         .Order(StringComparer.Ordinal))
            {
                list.Items.Add(file);
            }
        }
    }

    private static void Remove(ListBox list)
    {
        if (list.SelectedItem is { } item)
        {
            list.Items.Remove(item);
        }
    }

    private static T Styled<T>(T element, string style) where T : FrameworkElement
    {
        element.SetResourceReference(StyleProperty, style);
        return element;
    }

    /// <summary>A card's inner stack (its <c>Parent</c> is the card).</summary>
    private static StackPanel Card()
    {
        var inner = new StackPanel();
        Styled(new Border { Child = inner }, "Card");
        return inner;
    }

    private static TextBlock Section(string text) => Styled(new TextBlock { Text = text }, "SectionTitle");

    private static TextBlock Help(string text) =>
        Styled(new TextBlock { Text = text, Margin = new Thickness(200, 0, 0, 8), TextWrapping = TextWrapping.Wrap }, "HelpText");

    private static StackPanel Buttons(params (string Text, string Tip, RoutedEventHandler Click)[] buttons)
    {
        var stack = new StackPanel { Margin = new Thickness(6, 0, 0, 0) };
        foreach (var (text, tip, click) in buttons)
        {
            var b = new Button { Content = text, ToolTip = tip, Margin = new Thickness(0, 0, 0, 4) };
            b.Click += click;
            stack.Children.Add(b);
        }
        return stack;
    }

    private static DockPanel Row(string label, FrameworkElement field, FrameworkElement? right = null)
    {
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 6) };
        var text = Styled(new TextBlock { Text = label, Width = 188, VerticalAlignment = VerticalAlignment.Top }, "FieldLabel");
        DockPanel.SetDock(text, Dock.Left);
        row.Children.Add(text);
        if (right is not null)
        {
            DockPanel.SetDock(right, Dock.Right);
            row.Children.Add(right);
        }
        row.Children.Add(field);
        return row;
    }
}
