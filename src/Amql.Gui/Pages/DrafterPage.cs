using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Pipeline;
using Amql.Gui.Services;
using Amql.Gui.Training;
using Path = System.IO.Path;

namespace Amql.Gui.Pages;

/// <summary>
/// A block drafter trained on a server (<c>/amql/drafter-runs</c>, src/Amql.Server/DrafterRunRoutes.cs) against a model
/// it has loaded: the run's settings, then the run as it goes (tokens seen of its budget, held-out loss, how often a
/// whole block was kept, each row's rate given the one before, the trainer's and the data maker's speeds apart, memory),
/// its measure against the gate figure by figure, and its promotion. Promoting and rolling back are explicit buttons,
/// each confirmed; a run never promotes itself. Opened from the Tools page on its own, or as a pipeline drafter stage's
/// settings (bound to the stage, saved with the pipeline). The run is <see cref="DrafterSession"/>'s.
/// </summary>
public sealed class DrafterPage : UserControl
{
    /// <summary>The note the server gives with every status, as it read when this was written; the run's own is shown
    /// in its place once one is known.</summary>
    private const string KnownNote = "Since 2026-12-29 the engine and the trainer are compared from the same taps, the engine's own at each anchor: " +
        "run r1 agreed on 97.6% that way, just over the gate's 97% (87.6% from training's taps, read from a differently chunked prompt pass). " +
        "How far a whole-sequence prompt pass's taps (training's default) are from the engine's is shown beside it (taps apart), and is not gated.";

    private readonly StageBinding? _stage;
    private bool _loading = true;

    private static DrafterSession Session => DrafterSession.Instance;

    private DrafterPageSettings Saved => _stage?.Stage.Drafter ?? AppSettings.Current.Drafter;
    private DrafterSettings Form => Saved.Form;

    /// <summary>The folder runs are kept in: the stage's, else the page's own.</summary>
    private string RunsFolder => _stage?.RunsFolder ?? DrafterSession.Folder;

    // the form
    private readonly ComboBox _server = new() { MinWidth = 320, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly ComboBox _model = new() { MinWidth = 320, IsEditable = true, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly RadioButton _useDataset = new() { Content = "A Hugging Face dataset", GroupName = "DrafterData", Margin = new Thickness(0, 0, 18, 0) };
    private readonly RadioButton _useFiles = new() { Content = "Files in the server's training folder", GroupName = "DrafterData" };
    private readonly TextBox _dataset = new() { MinWidth = 420, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _files = new() { MinWidth = 420, MinHeight = 54, AcceptsReturn = true, TextWrapping = TextWrapping.NoWrap, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly PasswordBox _hfToken = new() { MinWidth = 320, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _tokens = new() { MinWidth = 160, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly ComboBox _start = new() { MinWidth = 220, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _heldOut = new() { MinWidth = 420, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _selectorRank = new() { MinWidth = 100, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _layers = new() { MinWidth = 100, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _window = new() { MinWidth = 100, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _anchorShare = new() { MinWidth = 100, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly ComboBox _weighting = new() { MinWidth = 220, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly ComboBox _tokenLoss = new() { MinWidth = 220, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBox _lr = new() { MinWidth = 100, HorizontalAlignment = HorizontalAlignment.Left };
    private readonly TextBlock _formProblems = new() { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 8, 0, 0) };

    // the run on screen
    private readonly StackPanel _results = new();
    private readonly TextBlock _note = new() { TextWrapping = TextWrapping.Wrap };
    private readonly StackPanel _earlier = new();

    public DrafterPage(StageBinding? stage = null)
    {
        _stage = stage;
        var page = new StackPanel { Margin = new Thickness(28, 22, 28, 24), MaxWidth = 1040 };
        var head = new DockPanel { Margin = new Thickness(0, 0, 0, 12) };
        if (stage is null)
        {
            var start = Button("Start", "Start a drafter run on the server with the settings below; it is measured once it finishes, and never promoted by itself",
                () => _ = StartAsync(), "\uE768", accent: true);
            DockPanel.SetDock(start, Dock.Right);
            start.VerticalAlignment = VerticalAlignment.Top;
            head.Children.Add(start);
        }
        var titles = new StackPanel();
        titles.Children.Add(new TextBlock { Text = "Train a block drafter", Style = Res<Style>("PageTitle") });
        titles.Children.Add(new TextBlock
        {
            Style = Res<Style>("PageSubtitle"),
            Text = "A drafter for a model a server has loaded, trained there on a chat dataset, then measured against the gate: agreement with " +
                   "the trainer, a lossless bench and speed. Promoting it into service is a separate, explicit step; a run never promotes itself.",
        });
        head.Children.Add(titles);
        page.Children.Add(head);

        // The known problem, always in view.
        var noteCard = new Border { Style = Res<Style>("Card") };
        var noteStack = new StackPanel();
        noteStack.Children.Add(new TextBlock { Text = "Before you promote", Style = Res<Style>("SectionTitle") });
        _note.Foreground = Res<Brush>("WarnBrush");
        noteStack.Children.Add(_note);
        noteCard.Child = noteStack;
        page.Children.Add(noteCard);

        page.Children.Add(new Border { Style = Res<Style>("Card"), Child = _results });
        page.Children.Add(SettingsCard());
        page.Children.Add(new Border { Style = Res<Style>("Card"), Child = _earlier });

        var scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = page };
        WheelScrolling.Attach(scroll);
        Content = scroll;

        LoadForm();
        _loading = false;
        Session.Changed += Render;
        RemoteServers.Changed += () =>
        {
            _loading = true;
            FillServers();
            _loading = false;
        };
        Render();
        RenderEarlier();
        Loaded += async (_, _) => await RefreshModelsAsync();
    }

    private T Res<T>(string key) => (T)FindResource(key);

    private static Button Button(string text, string? tip, Action click, string? glyph = null, bool accent = false)
    {
        var button = new Button { Padding = new Thickness(12, 6, 12, 6), Margin = new Thickness(0, 0, 8, 6), ToolTip = tip };
        if (glyph is null)
        {
            button.Content = text;
        }
        else
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal };
            row.Children.Add(new TextBlock { Text = glyph, FontFamily = new FontFamily("Segoe Fluent Icons, Segoe MDL2 Assets"), VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) });
            row.Children.Add(new TextBlock { Text = text, VerticalAlignment = VerticalAlignment.Center });
            button.Content = row;
        }
        if (accent)
        {
            button.SetResourceReference(StyleProperty, "AccentButtonStyle");
        }
        button.Click += (_, _) => click();
        return button;
    }

    private TextBlock Caption(string text, double top = 0) =>
        new() { Text = text, Style = Res<Style>("Caption"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, top, 0, 0) };

    private void Tell(string message, MessageBoxImage image = MessageBoxImage.Information) =>
        MessageBox.Show(Window.GetWindow(this), message, "Drafter", MessageBoxButton.OK, image);

    // ── the form ────────────────────────────────────────────────────────────

    private DockPanel Field(string label, FrameworkElement control, string? tip = null)
    {
        var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
        row.Children.Add(new TextBlock { Text = label, Style = Res<Style>("FieldLabel"), Width = 188, ToolTip = tip });
        control.ToolTip ??= tip;
        row.Children.Add(control);
        return row;
    }

    private FrameworkElement SettingsCard()
    {
        var card = new Border { Style = Res<Style>("Card") };
        var stack = new StackPanel();
        stack.Children.Add(new TextBlock { Text = "Settings", Style = Res<Style>("SectionTitle") });
        stack.Children.Add(Field("Server", _server, "This computer's server, or a remote one (Connect to remote server adds one); the model must be loaded there"));
        var modelRow = new StackPanel { Orientation = Orientation.Horizontal };
        modelRow.Children.Add(_model);
        modelRow.Children.Add(Button("Refresh", "List the models the server has loaded", () => _ = RefreshModelsAsync(), "\uE72C"));
        stack.Children.Add(Field("Model", modelRow, "The id of the loaded model the drafter is for"));

        var data = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 4, 0, 2) };
        data.Children.Add(_useDataset);
        data.Children.Add(_useFiles);
        stack.Children.Add(Field("Data", data));
        stack.Children.Add(Field("Dataset", _dataset, "hf://datasets/owner/name: the server streams it, nothing is downloaded here. " +
                                                     "The default is the public Tulu 3 mixture, with its refusal and multilingual parts left out"));
        stack.Children.Add(Field("Files", _files, "One a line: files or folders in the server's training folder (send them there first)"));
        stack.Children.Add(Field("Hugging Face token", _hfToken, "Only for a gated dataset: sent with the request, held in memory only and never saved"));
        stack.Children.Add(Caption("A token given here is sent with the start (and a resume) and kept in memory only: it is never written to settings or a pipeline.", 0));
        stack.Children.Add(Field("Token budget", _tokens, "How many tokens of the data the run trains on (default 5,000,000)"));
        foreach (var s in DrafterSettings.Starts)
        {
            _start.Items.Add(new ComboBoxItem
            {
                Tag = s,
                Content = s switch { "mtp" => "From the model's one-token drafter (mtp)", "plain" => "Fresh (plain)", _ => "From the drafter it serves (current)" },
            });
        }
        stack.Children.Add(Field("Start", _start));
        stack.Children.Add(Field("Held-out prompts", _heldOut, "Optional: a file of prompts in the server's training folder, a line each. Empty: the first user turns of the data, kept out of training"));

        var advanced = new StackPanel { Margin = new Thickness(0, 6, 0, 0) };
        advanced.Children.Add(Field("Selector rank", _selectorRank, "0 for none (default 0)"));
        advanced.Children.Add(Field("Layers", _layers, "The drafter's layers (default 3)"));
        advanced.Children.Add(Field("Window", _window, "Positions it attends over (default 2,048)"));
        advanced.Children.Add(Field("Anchor share", _anchorShare, "The share of positions trained as anchors (default 0.25)"));
        foreach (var w in DrafterSettings.Weightings)
        {
            _weighting.Items.Add(new ComboBoxItem { Tag = w, Content = w });
        }
        advanced.Children.Add(Field("Weighting", _weighting, "How the places of a block are weighted (default decay)"));
        foreach (var l in DrafterSettings.TokenLosses)
        {
            _tokenLoss.Items.Add(new ComboBoxItem { Tag = l, Content = l });
        }
        advanced.Children.Add(Field("Token loss", _tokenLoss, "The loss of each drafted token (default ce)"));
        advanced.Children.Add(Field("Learning rate", _lr, "Default 3e-4"));
        stack.Children.Add(new Expander { Header = "Advanced", Content = advanced, Margin = new Thickness(0, 8, 0, 0) });
        stack.Children.Add(Caption(_stage is null
            ? "Start sends these settings to the server. The run is measured once it finishes; Promote below is the only way it goes into service."
            : "Run this stage (above) sends these settings to the server. Promote if the gate passes is the stage's own choice, off unless ticked.", 8));
        _formProblems.Foreground = Res<Brush>("WarnBrush");
        stack.Children.Add(_formProblems);
        card.Child = stack;

        // Every change goes into the settings at once.
        foreach (var box in new[] { _dataset, _files, _tokens, _heldOut, _selectorRank, _layers, _window, _anchorShare, _lr })
        {
            box.LostFocus += (_, _) => Commit();
        }
        _model.LostFocus += (_, _) => Commit();
        _model.SelectionChanged += (_, _) =>
        {
            if (!_loading && (_model.SelectedItem as ComboBoxItem)?.Tag is string id)
            {
                _model.Text = id;
                Commit();
            }
        };
        foreach (var box in new[] { _server, _start, _weighting, _tokenLoss })
        {
            box.SelectionChanged += (_, _) => Commit();
        }
        _useDataset.Checked += (_, _) => Commit();
        _useFiles.Checked += (_, _) => Commit();
        _hfToken.PasswordChanged += (_, _) => Form.HfToken = _hfToken.Password.Length > 0 ? _hfToken.Password : null;
        _server.SelectionChanged += async (_, _) =>
        {
            if (!_loading)
            {
                await RefreshModelsAsync();
            }
        };
        return card;
    }

    private static string Num(double v) => v.ToString("0.#########", CultureInfo.InvariantCulture);

    private static void Select(ComboBox box, string tag) =>
        box.SelectedItem = box.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == tag) ?? (box.Items.Count > 0 ? box.Items[0] : null);

    private static string TagOf(ComboBox box, string fallback) => (box.SelectedItem as ComboBoxItem)?.Tag as string ?? fallback;

    private void FillServers()
    {
        string current = Form.Target;
        _server.Items.Clear();
        _server.Items.Add(new ComboBoxItem { Tag = "", Content = "This computer's server" });
        foreach (var s in RemoteServers.All)
        {
            _server.Items.Add(new ComboBoxItem { Tag = s.Settings.Id, Content = s.Label });
        }
        if (current.Length > 0 && RemoteServers.Find(current) is null)
        {
            _server.Items.Add(new ComboBoxItem { Tag = current, Content = "A remote server no longer in the list" });
        }
        Select(_server, current);
    }

    private void LoadForm()
    {
        var f = Form;
        FillServers();
        _model.Text = f.Model;
        _useDataset.IsChecked = f.UseDataset;
        _useFiles.IsChecked = !f.UseDataset;
        _dataset.Text = f.Dataset;
        _files.Text = string.Join(Environment.NewLine, f.DataFiles);
        if (f.HfToken is { } token)
        {
            _hfToken.Password = token;
        }
        _tokens.Text = f.Tokens.ToString(CultureInfo.InvariantCulture);
        Select(_start, f.Start);
        _heldOut.Text = f.HeldOut;
        _selectorRank.Text = f.SelectorRank.ToString(CultureInfo.InvariantCulture);
        _layers.Text = f.Layers.ToString(CultureInfo.InvariantCulture);
        _window.Text = f.Window.ToString(CultureInfo.InvariantCulture);
        _anchorShare.Text = Num(f.AnchorShare);
        Select(_weighting, f.Weighting);
        Select(_tokenLoss, f.TokenLoss);
        _lr.Text = Num(f.LearningRate);
    }

    /// <summary>Reads the controls into the settings and saves them (the pipeline for a stage, else settings.json). A box
    /// that holds no number keeps the value before, and says so.</summary>
    private void Commit()
    {
        if (_loading || _stage is { Retired: true })
        {
            return;
        }
        var f = Form;
        var problems = new List<string>();
        T Parse<T>(TextBox box, string label, T current, Func<string, (bool, T)> parse)
        {
            var (ok, v) = parse(box.Text.Trim());
            if (ok)
            {
                return v;
            }
            problems.Add($"{label}: '{box.Text.Trim()}' is not a number.");
            return current;
        }
        (bool, int) Whole(string t) => (int.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n), n);
        (bool, long) Long(string t) => (long.TryParse(t.Replace(",", "").Replace("_", ""), NumberStyles.Integer, CultureInfo.InvariantCulture, out long n), n);
        (bool, double) Real(string t) => (double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && double.IsFinite(d), d);

        f.Target = TagOf(_server, f.Target);
        f.Model = _model.Text.Trim();
        f.UseDataset = _useDataset.IsChecked == true;
        f.Dataset = _dataset.Text.Trim();
        f.DataFiles = _files.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        f.Tokens = Parse(_tokens, "Token budget", f.Tokens, Long);
        f.Start = TagOf(_start, f.Start);
        f.HeldOut = _heldOut.Text.Trim();
        f.SelectorRank = Parse(_selectorRank, "Selector rank", f.SelectorRank, Whole);
        f.Layers = Parse(_layers, "Layers", f.Layers, Whole);
        f.Window = Parse(_window, "Window", f.Window, Whole);
        f.AnchorShare = Parse(_anchorShare, "Anchor share", f.AnchorShare, Real);
        f.Weighting = TagOf(_weighting, f.Weighting);
        f.TokenLoss = TagOf(_tokenLoss, f.TokenLoss);
        f.LearningRate = Parse(_lr, "Learning rate", f.LearningRate, Real);
        _dataset.IsEnabled = f.UseDataset;
        _files.IsEnabled = !f.UseDataset;
        problems.AddRange(f.Problems());
        _formProblems.Text = string.Join(Environment.NewLine, problems);
        _formProblems.Visibility = problems.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        if (_stage is not null)
        {
            _stage.Save();
        }
        else
        {
            AppSettings.Current.Save();
        }
    }

    private async Task RefreshModelsAsync()
    {
        var (client, _, _) = DrafterSession.ServerFor(Form.Target);
        if (client is null)
        {
            return;
        }
        var r = await client.GetModelInfosAsync();
        if (!r.Ok)
        {
            return;
        }
        string text = _model.Text;
        _loading = true;
        _model.Items.Clear();
        foreach (var m in r.Value!.Where(m => m.State == "loaded"))
        {
            _model.Items.Add(new ComboBoxItem { Tag = m.Id, Content = m.Id });
        }
        _model.Text = text;
        _loading = false;
    }

    private async Task StartAsync()
    {
        Commit();
        string dir;
        try
        {
            Directory.CreateDirectory(RunsFolder);
            dir = DrafterSession.NewDirectory(RunsFolder, Form.Model, DateTime.Now);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Tell($"The run's folder could not be made in {RunsFolder}: {e.Message}", MessageBoxImage.Warning);
            return;
        }
        if (await Session.StartAsync(Form.Clone(), dir, promoteIfGatePasses: false) is { } problem)
        {
            Tell(problem, MessageBoxImage.Warning);
        }
        RenderEarlier();
    }

    // ── the run on screen ───────────────────────────────────────────────────

    /// <summary>The record shown: the session's when it shows a run of this page's folder, else (for a stage) its latest run's.</summary>
    private (string? Dir, DrafterRunRecord? Record) Shown()
    {
        if (Session.Directory is { } d && Session.Record is { } r
            && (_stage is null || PipelinePlan.SameFolder(Path.GetDirectoryName(d.TrimEnd('/', '\\')) ?? "", RunsFolder)))
        {
            return (d, r);
        }
        if (_stage?.Stage.Latest is { } latest && DrafterRuns.Read(latest.Directory) is { } rec)
        {
            return (latest.Directory, rec);
        }
        return (null, null);
    }

    private void Render()
    {
        var (dir, record) = Shown();
        var info = record?.Status;
        _note.Text = info?.Note is { Length: > 0 } note ? note : KnownNote;
        _results.Children.Clear();
        _results.Children.Add(new TextBlock { Text = "The run", Style = Res<Style>("SectionTitle") });
        if (record is null || dir is null)
        {
            _results.Children.Add(Caption(_stage is null
                ? "No run yet. Choose the server and model below, then Start. Earlier runs are listed at the bottom: open one to see it again."
                : "No run yet. Set the stage up below, then Run this stage (or Run all from the pipeline)."));
            return;
        }
        bool shownBySession = Session.Directory is { } sd && PipelinePlan.SameFolder(sd, dir);
        string state = info?.State ?? "started";
        var top = new DockPanel();
        top.Children.Add(new TextBlock
        {
            Text = $"{record.Run} · {state}" + (shownBySession && Session.IsActive ? " · followed" : ""),
            FontSize = 15, FontWeight = FontWeights.SemiBold, TextWrapping = TextWrapping.Wrap,
        });
        _results.Children.Add(top);
        _results.Children.Add(Caption($"{record.Model} on {record.ServerLabel} · started {record.Started.ToString("g", CultureInfo.CurrentCulture)}" +
                                      (record.Orchestrated is { } o ? $" · handed to {o}" : "") + $" · {dir}", 2));
        if (info?.Folder is { Length: > 0 } folder)
        {
            _results.Children.Add(Caption("Its folder on the server: " + folder, 2));
        }

        if (info is not null)
        {
            var progress = new ProgressBar { Height = 6, Minimum = 0, Maximum = 1, Value = Math.Clamp(info.Progress, 0, 1), Margin = new Thickness(0, 10, 0, 4) };
            _results.Children.Add(progress);
            var tiles = new WrapPanel { Margin = new Thickness(0, 6, 0, 0) };
            void Tile(string name, string value, string? sub = null)
            {
                var t = new StackPanel { MinWidth = 150, Margin = new Thickness(0, 0, 24, 8) };
                t.Children.Add(new TextBlock { Text = name, Style = Res<Style>("TileLabel") });
                t.Children.Add(new TextBlock { Text = value, Style = Res<Style>("TileValue") });
                if (sub is not null)
                {
                    t.Children.Add(Caption(sub));
                }
                tiles.Children.Add(t);
            }
            Tile("Tokens seen", info.TokensSeen.ToString("N0", CultureInfo.CurrentCulture), $"of {info.TokensBudget:N0} ({DrafterFlow.Percent(info.Progress)})");
            Tile("Anchors trained", info.AnchorsTrained.ToString("N0", CultureInfo.CurrentCulture), $"step {info.Step:N0}");
            Tile("Held-out loss", info.HeldOut?.Loss is { } loss ? loss.ToString("0.0000", CultureInfo.InvariantCulture) : "–",
                info.HeldOut is { } h ? $"at {h.Tokens:N0} tokens" : null);
            Tile("Drafts kept a block", info.HeldOut?.KeptABlock is { } kept ? DrafterFlow.Percent(kept) : "–");
            Tile("Trainer", info.TrainerAnchorsPerSecond is { } a ? $"{a:N1} anchors/s" : "–");
            Tile("Data making", info.MakingTokensPerSecond is { } m ? $"{m:N1} tokens/s" : "–");
            _results.Children.Add(tiles);
            if (info.SpeedNote is { Length: > 0 } speedNote)
            {
                _results.Children.Add(Caption("Speeds: " + speedNote + ".", 0));
            }
            if (info.HeldOut is { RowsGivenPrevious.Count: > 0 } held)
            {
                _results.Children.Add(Caption("Each row's rate given the row before was kept: " +
                    string.Join(" · ", held.RowsGivenPrevious.Select((v, i) => $"row {i + 1} {(double.IsNaN(v) ? "–" : DrafterFlow.Percent(v))}")), 4));
            }
            if (info.Memory.Count > 0)
            {
                _results.Children.Add(Caption("Memory: " + string.Join(" · ", info.Memory.Select(x => $"{x.Name} {x.Value}")), 4));
            }
            if (info.Message is { Length: > 0 } why)
            {
                _results.Children.Add(new TextBlock { Text = why, Foreground = Res<Brush>("BadBrush"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0) });
            }
            if (info.Measure is { } measure)
            {
                _results.Children.Add(GateTable(measure));
            }
            if (info.Promotion is { } promotion)
            {
                _results.Children.Add(new TextBlock
                {
                    Text = DrafterFlow.Describe(promotion), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 8, 0, 0),
                    Foreground = promotion.Promoted ? Res<Brush>("GoodBrush") : Res<Brush>("WarnBrush"),
                });
            }
            else if (info.State is "measured" or "rejected")
            {
                _results.Children.Add(Caption(DrafterFlow.WhereItIs(record.Run, record.ServerLabel, info.Folder), 8));
            }
        }
        if (record.Problem is { Length: > 0 } problem)
        {
            _results.Children.Add(new TextBlock { Text = problem, Foreground = Res<Brush>("WarnBrush"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 0) });
        }
        if (shownBySession && Session.Message is { Length: > 0 } said)
        {
            _results.Children.Add(new TextBlock { Text = said, Foreground = Res<Brush>("WarnBrush"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 0) });
        }

        var buttons = new WrapPanel { Margin = new Thickness(0, 12, 0, 0) };
        bool handed = record.Orchestrated is not null && info?.Going != false;
        string s = info?.State ?? "";
        if (!handed)
        {
            if (info?.Training == true)
            {
                buttons.Children.Add(Button("Pause", "Pause at the end of the step in hand; its state is saved", () => _ = Do(dir, () => Session.PauseAsync()), "\uE769"));
            }
            if (s is "paused" or "interrupted")
            {
                buttons.Children.Add(Button("Resume", "Resume from the saved state (the token above goes with it, if one is given)", () => _ = Do(dir, () => Session.ResumeAsync(Form.HfToken)), "\uE768"));
            }
            if (info?.Going == true)
            {
                buttons.Children.Add(Button("Stop", "Stop the training or the measure going", () => _ = Confirmed("Stop the run on its server? Training stopped this way does not resume.", dir, () => Session.StopAsync()), "\uE71A"));
            }
            if (s is "finished" or "stopped" or "measured" or "rejected")
            {
                buttons.Children.Add(Button("Measure", "Measure it again: agreement with the trainer, a lossless bench and speed, against the gate", () => _ = Do(dir, () => Session.MeasureAsync()), "\uE9D9"));
            }
            buttons.Children.Add(Button("Promote…", "Put this drafter into service on its server (confirmed first); refused unless the measure passed the gate",
                () => _ = PromoteAsync(dir, record), "\uE898"));
            if (info?.Going != true)
            {
                buttons.Children.Add(Button("Delete", "Delete the run on its server (its folder here stays)", () => _ = Confirmed($"Delete {record.Run} on {record.ServerLabel}? Its saved state and measure are removed there.", dir, () => Session.DeleteAsync()), "\uE74D"));
            }
        }
        buttons.Children.Add(Button("Roll back drafter…", "Put the model back on the store version a drafter promotion replaced", () => _ = RollbackAsync(record.Target, record.Model), "\uE7A7"));
        buttons.Children.Add(Button("Refresh", "Read the run's status again", () => _ = Do(dir, () => Task.FromResult<string?>(null)), "\uE72C"));
        _results.Children.Add(buttons);
        if (handed)
        {
            _results.Children.Add(Caption($"It runs in the pipeline on {record.Orchestrated}: that server measures it, and promotes it only when the stage asks.", 2));
        }
    }

    /// <summary>The measure's gate, a row per figure: its name, value, bar, a bar drawn to scale, pass or fail, and the server's words.</summary>
    private FrameworkElement GateTable(DrafterMeasure measure)
    {
        var stack = new StackPanel { Margin = new Thickness(0, 12, 0, 0) };
        stack.Children.Add(new TextBlock
        {
            Text = (measure.Passed ? "The gate passed" : "The gate refused it") + (measure.Measured is { } at ? $" · measured {at}" : ""),
            FontWeight = FontWeights.SemiBold, Foreground = measure.Passed ? Res<Brush>("GoodBrush") : Res<Brush>("BadBrush"),
        });
        var grid = new Grid { Margin = new Thickness(0, 6, 0, 0) };
        foreach (var w in new[] { 150.0, 90, 90, 160, 60 })
        {
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(w) });
        }
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        void Cell(int row, int col, UIElement e)
        {
            Grid.SetRow(e, row);
            Grid.SetColumn(e, col);
            grid.Children.Add(e);
        }
        grid.RowDefinitions.Add(new RowDefinition());
        string[] heads = ["Figure", "Value", "Bar", "", "", "Detail"];
        for (int c = 0; c < heads.Length; c++)
        {
            Cell(0, c, new TextBlock { Text = heads[c], Style = Res<Style>("TileLabel") });
        }
        int r = 1;
        foreach (var f in measure.Figures)
        {
            grid.RowDefinitions.Add(new RowDefinition());
            Cell(r, 0, new TextBlock { Text = f.Name, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 3, 8, 3) });
            Cell(r, 1, new TextBlock { Text = f.Value, Margin = new Thickness(0, 3, 8, 3) });
            Cell(r, 2, new TextBlock { Text = f.Bar ?? "none", Margin = new Thickness(0, 3, 8, 3) });
            if (f.ValueNumber is { } v && f.BarNumber is { } bar && bar > 0)
            {
                // The value against its bar: the bar's mark at four fifths of the width.
                double max = Math.Max(bar * 1.25, v);
                var meter = new Grid { Height = 10, Width = 150, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 8, 0) };
                meter.Children.Add(new ProgressBar { Minimum = 0, Maximum = max, Value = Math.Max(0, v), Height = 10,
                    Foreground = f.Pass == false ? Res<Brush>("BadBrush") : Res<Brush>("GoodBrush") });
                meter.Children.Add(new Border { Width = 2, Background = Brushes.Black, HorizontalAlignment = HorizontalAlignment.Left, Margin = new Thickness(150 * bar / max - 1, 0, 0, 0) });
                Cell(r, 3, meter);
            }
            Cell(r, 4, new TextBlock
            {
                Text = f.Pass switch { true => "pass", false => "fail", _ => "–" }, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 3, 8, 3),
                Foreground = f.Pass switch { true => Res<Brush>("GoodBrush"), false => Res<Brush>("BadBrush"), _ => Res<Brush>("IdleBrush") },
            });
            Cell(r, 5, new TextBlock { Text = f.Detail ?? "", TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 3, 0, 3) });
            r++;
        }
        stack.Children.Add(grid);
        return stack;
    }

    /// <summary>Makes the run the session's (when it is not already), then takes the step.</summary>
    private async Task Do(string dir, Func<Task<string?>> step)
    {
        try
        {
            if (Session.Directory is not { } d || !PipelinePlan.SameFolder(d, dir))
            {
                if (Session.IsActive)
                {
                    Tell($"The Drafter page is following {Session.Record?.Run}: let it end first, or act on it from where it was started.");
                    return;
                }
                Session.Show(dir);
            }
        }
        catch (InvalidOperationException e)
        {
            Tell(e.Message, MessageBoxImage.Warning);
            return;
        }
        if (await step() is { } problem)
        {
            Tell(problem, MessageBoxImage.Warning);
        }
        Render();
    }

    private async Task Confirmed(string question, string dir, Func<Task<string?>> step)
    {
        if (MessageBox.Show(Window.GetWindow(this), question, "Drafter", MessageBoxButton.OKCancel, MessageBoxImage.Warning, MessageBoxResult.Cancel) == MessageBoxResult.OK)
        {
            await Do(dir, step);
        }
    }

    /// <summary>Promote: a destructive step, confirmed with what it does (the reload and its wait, the kept conversations
    /// that are not carried over, this node only).</summary>
    private Task PromoteAsync(string dir, DrafterRunRecord record) =>
        Confirmed(DrafterFlow.PromoteWarning(record.Run, record.Model, record.ServerLabel), dir, () => Session.PromoteAsync());

    private async Task RollbackAsync(string target, string model)
    {
        var (_, label, _) = DrafterSession.ServerFor(target);
        if (MessageBox.Show(Window.GetWindow(this),
                $"Roll {model} on {label} back to the store version its last drafter promotion replaced?{Environment.NewLine}{Environment.NewLine}" +
                "The model reloads (its requests wait, and its kept conversations are not carried over); only this node changes.",
                "Roll back drafter", MessageBoxButton.OKCancel, MessageBoxImage.Warning, MessageBoxResult.Cancel) != MessageBoxResult.OK)
        {
            return;
        }
        var (done, problem) = await DrafterSession.RollbackAsync(target, model);
        Tell(done ?? problem ?? "", problem is null ? MessageBoxImage.Information : MessageBoxImage.Warning);
    }

    // ── earlier runs ────────────────────────────────────────────────────────

    private void RenderEarlier()
    {
        _earlier.Children.Clear();
        _earlier.Children.Add(new TextBlock { Text = "Earlier runs", Style = Res<Style>("SectionTitle") });
        var runs = new List<(string Dir, DrafterRunRecord Record)>();
        try
        {
            if (Directory.Exists(RunsFolder))
            {
                foreach (var d in Directory.EnumerateDirectories(RunsFolder))
                {
                    if (DrafterRuns.Read(d) is { } r)
                    {
                        runs.Add((d, r));
                    }
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        if (runs.Count == 0)
        {
            _earlier.Children.Add(Caption($"None in {RunsFolder}."));
            return;
        }
        foreach (var (d, r) in runs.OrderByDescending(x => x.Record.Started))
        {
            var row = new DockPanel { Margin = new Thickness(0, 3, 0, 3) };
            var open = Button("Open", d, () =>
            {
                if (Session.IsActive && !(Session.Directory is { } sd && PipelinePlan.SameFolder(sd, d)))
                {
                    Tell($"The Drafter page is following {Session.Record?.Run}: let it end first.");
                    return;
                }
                try
                {
                    Session.Show(d);
                }
                catch (InvalidOperationException e)
                {
                    Tell(e.Message, MessageBoxImage.Warning);
                }
            });
            DockPanel.SetDock(open, Dock.Right);
            row.Children.Add(open);
            row.Children.Add(new TextBlock
            {
                Text = $"{r.Run} · {r.Status?.State ?? "started"} · {r.Model} on {r.ServerLabel} · {r.Started.ToString("g", CultureInfo.CurrentCulture)}",
                VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis,
            });
            _earlier.Children.Add(row);
        }
    }
}
