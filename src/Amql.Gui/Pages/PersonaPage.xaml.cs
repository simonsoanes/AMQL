using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Amql.Gui.Classify;
using Amql.Gui.Persona;
using Amql.Gui.Services;
using Amql.Gui.Training;
using Amql.Persona;
using Microsoft.Win32;

namespace Amql.Gui.Pages;

/// <summary>
/// The Persona page (docs/persona-vectors.md, sections 5 and 6): <b>Set</b> edits a spec with one slider a trait,
/// through <see cref="PersonaEditor"/> so no thumb shows what the validator would refuse; <b>Measured</b> shows a
/// profile read-only; <b>Compare</b> puts two profiles on each track. Its actions run the CLI's persona commands here,
/// or Profile, Measure, Bake and Flag on a connected server. It computes nothing about the persona itself.
/// </summary>
public partial class PersonaPage : UserControl
{
    private readonly MainWindow _main;
    private PersonaEditor _editor;
    private PersonaProfileView? _profile;
    private PersonaProfileView? _other;
    private PersonaMeasureView? _measure;
    private bool _loading;
    private JudgeModels? _judgeModels;
    private readonly Dictionary<string, PersonaTrack> _tracks = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (TextBox Target, TextBox Low, TextBox High, CheckBox Hold, TextBlock Info)> _boxes = new(StringComparer.Ordinal);

    private static PersonaPageSettings Saved => PersonaSession.Saved;

    private static PersonaSession Session => PersonaSession.Instance;

    public PersonaPage(MainWindow main)
    {
        _main = main;
        InitializeComponent();
        _loading = true;
        _editor = OpenSaved();
        _profile = TryLoadProfile(Saved.Profile);
        _other = TryLoadProfile(Saved.OtherProfile);
        LoadMeasure();
        ModelBox.Text = Saved.Model;
        JudgeUrlBox.Text = Saved.JudgeUrl;
        JudgeModelBox.Text = Saved.JudgeModel;
        QuickCheck.IsChecked = Saved.Quick;
        KeepRunsCheck.IsChecked = Saved.KeepRemoteRuns;
        FillJudgeServers();
        FillRunOn();
        (Saved.Mode switch { PersonaPageMode.Measured => MeasuredRadio, PersonaPageMode.Compare => CompareRadio, _ => SetRadio }).IsChecked = true;
        _loading = false;
        Session.Changed += OnSessionChanged;
        Session.OutputLine += line =>
        {
            OutputBox.AppendText(line + Environment.NewLine);
            OutputBox.ScrollToEnd();
        };
        RemoteServers.Changed += () =>
        {
            FillJudgeServers();
            FillRunOn();
        };
        Loaded += async (_, _) =>
        {
            await FillModelsAsync();
            if (_judgeModels is null)
            {
                await RefreshJudgeAsync();
            }
        };
        Unloaded += (_, _) => RecordEdited();
        if (Application.Current is { } app)
        {
            app.Exit += (_, _) => RecordEdited();
        }
        OnSessionChanged();
        Render();
    }

    private static PersonaEditor OpenSaved()
    {
        if (Saved.SpecPath is { Length: > 0 } path && File.Exists(path))
        {
            try
            {
                return PersonaEditor.Open(path);
            }
            catch (Exception e) when (e is PersonaSpecException or IOException)
            {
                // fall through to a new spec; the status says why below
            }
        }
        return PersonaEditor.New();
    }

    private static PersonaProfileView? TryLoadProfile(string path)
    {
        try
        {
            return path is { Length: > 0 } && File.Exists(path) ? PersonaProfileView.Load(path) : null;
        }
        catch (Exception e) when (e is IOException or System.Text.Json.JsonException or FormatException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>The newest measure of this spec on this model, for the now dots.</summary>
    private void LoadMeasure()
    {
        _measure = null;
        if (_editor.Path is { } spec && Saved.Model.Trim().Length > 0)
        {
            string file = PersonaCommands.MeasureFile(spec, _editor.Spec.Name, Saved.Model);
            try
            {
                _measure = File.Exists(file) ? PersonaMeasureView.Load(file) : null;
            }
            catch (Exception e) when (e is IOException or System.Text.Json.JsonException or FormatException or InvalidOperationException)
            {
            }
        }
    }

    private PersonaPageMode Mode => MeasuredRadio.IsChecked == true ? PersonaPageMode.Measured
        : CompareRadio.IsChecked == true ? PersonaPageMode.Compare : PersonaPageMode.Set;

    // ── rendering ───────────────────────────────────────────────────────────

    private void Render()
    {
        Rows.Children.Clear();
        _tracks.Clear();
        _boxes.Clear();
        var mode = Mode;
        SetTools.Visibility = mode == PersonaPageMode.Set ? Visibility.Visible : Visibility.Collapsed;
        ProfileTools.Visibility = mode == PersonaPageMode.Set ? Visibility.Collapsed : Visibility.Visible;
        OpenOtherButton.Visibility = mode == PersonaPageMode.Compare ? Visibility.Visible : Visibility.Collapsed;
        FromProfileButton.IsEnabled = _profile is not null;
        ChecksCard.Visibility = mode == PersonaPageMode.Set ? Visibility.Visible : Visibility.Collapsed;
        UpdateSpecText();
        switch (mode)
        {
            case PersonaPageMode.Set:
                ViewTitle.Text = "Set";
                ViewInfo.Text = "Drag the target (the round thumb) to move the band with it, or a boundary alone; a boundary dragged off the end is open where the rules allow. " +
                                "Numbers are in units of the pole-to-pole gap, from the base. Left and Right move a focused target by 0.05 (Shift: 0.01).";
                var scale = TrackScale.Holding(_editor.Spec.Traits.SelectMany(t => new[] { (double?)t.Target, t.Accept.Min, t.Accept.Max, _measure?.Z(t.Name) }));
                foreach (var t in _editor.Spec.Traits)
                {
                    Rows.Children.Add(SetRow(t, scale));
                }
                UpdateChecks();
                break;
            case PersonaPageMode.Measured:
                ViewTitle.Text = _profile is null ? "Measured" : "Measured: " + _profile.Model;
                ViewInfo.Text = _profile is null
                    ? "Open a profile (persona profile's output), or press Profile this model."
                    : $"{Path.GetFileName(_profile.Path)}  ·  judge {_profile.Judge ?? "?"}" +
                      (_profile.JudgeSelfAgreement is { } sa ? $" (self-agreement {sa:0.00})" : "") +
                      (_profile.AxisSeparation is { } sep ? $"  ·  assistant axis separation {sep:0.00}" : "") +
                      (_profile.AxisLeaves is { } leaves ? $", leaves {leaves:0.00}" : "");
                if (_profile is not null)
                {
                    var ms = TrackScale.Holding(_profile.Traits.SelectMany(p => new[] { p.U?.Value, p.U?.Low, p.U?.High }));
                    foreach (var p in _profile.Traits)
                    {
                        Rows.Children.Add(ProfileRow(p, null, ms));
                    }
                }
                break;
            case PersonaPageMode.Compare:
                ViewTitle.Text = "Compare";
                string? problem = _profile is not null && _other is not null ? PersonaProfileView.CompareProblem(_profile, _other) : null;
                ViewInfo.Text = _profile is null || _other is null
                    ? "Open profile A (hollow) and profile B (filled): the arrow from A to B is solid where the difference is shown."
                    : problem ?? $"A: {_profile.Model}   B: {_other.Model}";
                if (_profile is not null && _other is not null && problem is null)
                {
                    var cs = TrackScale.Holding(_profile.Traits.Concat(_other.Traits).Select(p => p.U?.Value));
                    foreach (var b in _other.Traits)
                    {
                        Rows.Children.Add(ProfileRow(b, _profile.Trait(b.Name), cs));
                    }
                }
                break;
        }
    }

    private static TextBlock Label(string text, double width, bool bold = false) => new()
    {
        Text = text, Width = width, VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis,
        FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal,
    };

    private static TextBox NumberBox(string tip) => new() { Width = 64, Margin = new Thickness(6, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center, ToolTip = tip };

    private FrameworkElement SetRow(TraitSpec t, TrackScale scale)
    {
        var limits = _editor.Limits(t);
        var grid = new Grid { Margin = new Thickness(0, 2, 0, 2) };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(170) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        var name = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        name.Children.Add(Label((limits.SliderName ?? t.Name) + (limits.Locked ? " 🔒" : ""), 110, bold: true));
        name.Children.Add(SenseBadge(t.Sense));
        name.ToolTip = t.Source.Description ?? (t.Source.Id is { } id ? $"built-in: {id}" : t.Source.Kind);
        grid.Children.Add(name);

        var track = new PersonaTrack();
        var now = _measure?.Z(t.Name);
        track.Show(t, limits, new TrackMarks { Now = now }, scale);
        track.TargetDragged += v => Change(t.Name, () => _editor.MoveTarget(t.Name, v));
        track.LowDragged += v => Change(t.Name, () => _editor.SetLow(t.Name, v));
        track.HighDragged += v => Change(t.Name, () => _editor.SetHigh(t.Name, v));
        track.DragEnded += () => { UpdateChecks(); UpdateSpecText(); };
        Grid.SetColumn(track, 1);
        grid.Children.Add(track);
        _tracks[t.Name] = track;

        var right = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(8, 0, 0, 0) };
        var target = NumberBox("Target: the distance from the base");
        var low = NumberBox("Lower boundary (empty: open, where the rules allow)");
        var high = NumberBox("Upper boundary (empty: open, where the rules allow)");
        var hold = new CheckBox { Content = "Hold", Margin = new Thickness(10, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center,
            ToolTip = "The target snaps to the base and locks; the boundaries stay free" };
        var info = new TextBlock { Width = 150, Margin = new Thickness(10, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center, FontSize = 11,
            Foreground = (Brush)FindResource("TextFillColorSecondaryBrush") };
        // An emptied target is no change (a target is never "none").
        target.LostFocus += (_, _) => Typed(t.Name, target, v => { if (v is { } x) _editor.SetTarget(t.Name, x); });
        low.LostFocus += (_, _) => Typed(t.Name, low, v => _editor.SetLow(t.Name, v));
        high.LostFocus += (_, _) => Typed(t.Name, high, v => _editor.SetHigh(t.Name, v));
        foreach (var box in new[] { target, low, high })
        {
            box.KeyDown += (_, e) =>
            {
                if (e.Key == System.Windows.Input.Key.Enter)
                {
                    box.MoveFocus(new System.Windows.Input.TraversalRequest(System.Windows.Input.FocusNavigationDirection.Next));
                }
            };
        }
        hold.Click += (_, _) => { Change(t.Name, () => _editor.SetHold(t.Name, hold.IsChecked == true)); UpdateChecks(); };
        right.Children.Add(target);
        right.Children.Add(new TextBlock { Text = "band", Margin = new Thickness(10, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
        right.Children.Add(low);
        right.Children.Add(high);
        right.Children.Add(hold);
        right.Children.Add(info);
        if (!limits.Locked)
        {
            var remove = new Button { Padding = new Thickness(6, 2, 6, 2), Margin = new Thickness(6, 0, 0, 0), ToolTip = "Remove this trait",
                Content = new TextBlock { Style = (Style)FindResource("Icon"), Text = "\uE711" } };
            remove.Click += (_, _) =>
            {
                _editor.Remove(t.Name);
                Render();
            };
            right.Children.Add(remove);
        }
        Grid.SetColumn(right, 2);
        grid.Children.Add(right);
        _boxes[t.Name] = (target, low, high, hold, info);
        Fill(t.Name);
        return grid;
    }

    private static Border SenseBadge(string sense) => new()
    {
        Style = (Style)Application.Current.FindResource("Badge"),
        Margin = new Thickness(4, 0, 0, 0),
        VerticalAlignment = VerticalAlignment.Center,
        Child = new TextBlock { Text = sense, FontSize = 11 },
    };

    /// <summary>A Measured or Compare row: B (or the one profile) filled, A hollow, read-only.</summary>
    private FrameworkElement ProfileRow(ProfileTrait b, ProfileTrait? a, TrackScale scale)
    {
        var grid = new Grid { Margin = new Thickness(0, 2, 0, 2) };
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(170) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(300) });
        var name = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        name.Children.Add(Label(b.Name, 110, bold: true));
        name.Children.Add(SenseBadge(b.Sense));
        grid.Children.Add(name);
        var spec = _editor.Spec.Trait(b.Name);
        var difference = a is null ? null : _other?.Against.FirstOrDefault(d => d.Name == b.Name);
        var track = new PersonaTrack
        {
            ReadOnly = true,
            CompareArrow = a is not null,
            DifferenceShown = difference?.UShown ?? difference?.BehaviourShown ?? false,
        };
        track.Show(Mode == PersonaPageMode.Measured ? spec : null, null, new TrackMarks
        {
            Base = null,
            Now = b.U?.Value,
            NowLow = b.U?.Low,
            NowHigh = b.U?.High,
            Other = a?.U?.Value,
        }, scale);
        Grid.SetColumn(track, 1);
        grid.Children.Add(track);
        string text = a is null
            ? $"u {(b.U is { } u ? PersonaText.Signed(u.Value) : "–")}" +
              (b.Behaviour is { } beh ? $"   judged {beh.Value:0.0}" : "") +
              $"   {b.Status}"
            : $"A {(a.U is { } ua ? PersonaText.Signed(ua.Value) : "–")}  B {(b.U is { } ub ? PersonaText.Signed(ub.Value) : "–")}" +
              (difference?.Shift is { } shift ? $"   shift {PersonaText.Signed(shift)}" : "") +
              (difference?.Cosine is { } cos ? $"   cos {cos:0.00}" : "");
        var info = new TextBlock { Text = text, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(8, 0, 0, 0), FontFamily = (FontFamily)FindResource("MonoFont"), FontSize = 12 };
        Grid.SetColumn(info, 2);
        grid.Children.Add(info);
        return grid;
    }

    /// <summary>Puts one trait's values back into its track and boxes (after the editor clamped a change).</summary>
    private void Fill(string name)
    {
        if (_editor.Spec.Trait(name) is not { } t || !_boxes.TryGetValue(name, out var b))
        {
            return;
        }
        var limits = _editor.Limits(t);
        b.Target.Text = PersonaText.Number(t.Target);
        b.Low.Text = t.Accept.Min is { } lo ? PersonaText.Number(lo) : "";
        b.High.Text = t.Accept.Max is { } hi ? PersonaText.Number(hi) : "";
        b.Target.IsEnabled = !limits.Held;
        b.Hold.IsChecked = t.IsHold;
        var now = _measure?.Z(t.Name);
        b.Info.Text = PersonaText.FromBase(t.Target) + (now is { } n ? $"   now {PersonaText.Signed(n)}" : "");
        if (_tracks.TryGetValue(name, out var track))
        {
            track.Show(t, limits, track.Marks, track.Scale);
        }
    }

    private void Change(string name, Action edit)
    {
        try
        {
            edit();
        }
        catch (ArgumentException e)
        {
            ActionStatus.Text = e.Message;
        }
        // A change to one trait can settle others (raising Deference holds honest and good): refresh them all.
        foreach (var n in _boxes.Keys.ToList())
        {
            Fill(n);
        }
        UpdateSpecText();
    }

    private void Typed(string name, TextBox box, Action<double?> set)
    {
        string text = box.Text.Trim().Replace('−', '-');
        if (text.Length == 0)
        {
            Change(name, () => set(null));
        }
        else if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v))
        {
            Change(name, () => set(v));
        }
        else
        {
            Fill(name);
            return;
        }
        UpdateChecks();
    }

    private void UpdateSpecText()
    {
        string where = _editor.Path ?? "(not saved)";
        SpecText.Text = $"{_editor.Spec.Name ?? "persona"}  ·  {where}{(_editor.IsDirty ? "  ·  unsaved" : "")}";
        SaveButton.IsEnabled = _editor.IsDirty || _editor.Path is null;
        UpdateHistory();
    }

    private void UpdateChecks()
    {
        var check = _editor.Check();
        var lines = new List<string>();
        lines.AddRange(check.Refusals.Select(r => "✗ " + r));
        lines.AddRange(check.Notes.Select(n => "· " + n));
        if (_editor.Added.Count > 0)
        {
            lines.Add("· added by the rules: " + string.Join(", ", _editor.Added));
        }
        ChecksText.Text = check.Ok && lines.Count == 0 ? "✓ The spec passes the rules (section 3)." : (check.Ok ? "✓ The spec passes the rules.\n" : "") + string.Join("\n", lines);
        ChecksText.Foreground = (Brush)FindResource(check.Ok ? "GoodBrush" : "BadBrush");
    }

    // ── top: model, spec, mode, history ─────────────────────────────────────

    private async Task FillModelsAsync()
    {
        try
        {
            var models = await ModelLibrary.ScanAsync(AppSettings.Current);
            string keep = ModelBox.Text;
            _loading = true;
            ModelBox.Items.Clear();
            foreach (var m in models)
            {
                ModelBox.Items.Add(m.Path);
            }
            ModelBox.Text = keep;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        finally
        {
            _loading = false;
        }
    }

    private void OnModelChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading || ModelBox.SelectedItem is not string path)
        {
            return;
        }
        SetModel(path);
    }

    private void OnModelEdited(object sender, RoutedEventArgs e)
    {
        if (!_loading && ModelBox.Text.Trim() != Saved.Model)
        {
            SetModel(ModelBox.Text.Trim());
        }
    }

    private void SetModel(string path)
    {
        Saved.Model = path;
        AppSettings.Current.Save();
        LoadMeasure();
        Render();
    }

    private void OnBrowseModel(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog { Title = "The model's container" };
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
        {
            ModelBox.Text = dialog.FolderName;
            SetModel(dialog.FolderName);
        }
    }

    private bool KeepUnsaved()
    {
        if (!_editor.IsDirty || _editor.Spec.Traits.Count == 0)
        {
            return false;
        }
        var answer = MessageBox.Show(Window.GetWindow(this), "The spec has unsaved changes. Save them first?", "Persona",
            MessageBoxButton.YesNoCancel, MessageBoxImage.Question);
        return answer switch
        {
            MessageBoxResult.Yes => !SaveSpec(_editor.Path),
            MessageBoxResult.No => false,
            _ => true,
        };
    }

    private void OnNewSpec(object sender, RoutedEventArgs e)
    {
        if (KeepUnsaved())
        {
            return;
        }
        RecordEdited();
        _editor = PersonaEditor.New();
        Saved.SpecPath = "";
        AppSettings.Current.Save();
        LoadMeasure();
        SetRadio.IsChecked = true;
        Render();
    }

    private void OnOpenSpec(object sender, RoutedEventArgs e)
    {
        if (KeepUnsaved())
        {
            return;
        }
        var dialog = new OpenFileDialog { Title = "Open a persona spec", Filter = "Persona specs (*.persona.json)|*.persona.json|JSON (*.json)|*.json|All files|*.*" };
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
        {
            OpenSpec(dialog.FileName);
        }
    }

    private void OpenSpec(string path)
    {
        try
        {
            RecordEdited();
            _editor = PersonaEditor.Open(path);
            Saved.SpecPath = path;
            AppSettings.Current.Save();
            LoadMeasure();
            SetRadio.IsChecked = true;
            Render();
        }
        catch (Exception e) when (e is PersonaSpecException or IOException)
        {
            Tell($"{path} could not be read: {e.Message}", MessageBoxImage.Warning);
        }
    }

    private void OnSaveSpec(object sender, RoutedEventArgs e) => SaveSpec(_editor.Path);

    private void OnSaveSpecAs(object sender, RoutedEventArgs e) => SaveSpec(null);

    /// <summary>Saves with the spec's own writer (fixed order, byte-for-byte as a hand-written file). Refused specs are
    /// saved too, after a warning: the CLI refuses them again, with the same words.</summary>
    private bool SaveSpec(string? path)
    {
        if (path is null)
        {
            var dialog = new SaveFileDialog
            {
                Title = "Save the persona spec",
                Filter = "Persona specs (*.persona.json)|*.persona.json",
                FileName = (_editor.Spec.Name ?? "persona") + PersonaSpec.Extension,
            };
            if (dialog.ShowDialog(Window.GetWindow(this)) != true)
            {
                return false;
            }
            path = dialog.FileName;
        }
        var check = _editor.Check();
        if (!check.Ok && MessageBox.Show(Window.GetWindow(this),
                "The rules refuse this spec:\n\n" + string.Join("\n", check.Refusals) + "\n\nSave it anyway? (amql-cli refuses it the same way until it is fixed.)",
                "Persona", MessageBoxButton.YesNo, MessageBoxImage.Warning) != MessageBoxResult.Yes)
        {
            return false;
        }
        try
        {
            _editor.Save(path);
            Saved.SpecPath = path;
            AppSettings.Current.Save();
            RecordStart("saved " + Path.GetFileName(path));
            LoadMeasure();
            Render();
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Tell($"{path} could not be written: {e.Message}", MessageBoxImage.Warning);
            return false;
        }
    }

    private void OnModeChanged(object sender, RoutedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        Saved.Mode = Mode;
        AppSettings.Current.Save();
        Render();
    }

    private void OnOpenProfile(object sender, RoutedEventArgs e)
    {
        if (BrowseProfile("Open a profile") is { } path)
        {
            _profile = TryLoadProfile(path);
            Saved.Profile = _profile is null ? "" : path;
            AppSettings.Current.Save();
            Render();
        }
    }

    private void OnOpenOther(object sender, RoutedEventArgs e)
    {
        if (BrowseProfile("Open profile B") is { } path)
        {
            _other = TryLoadProfile(path);
            Saved.OtherProfile = _other is null ? "" : path;
            AppSettings.Current.Save();
            Render();
        }
    }

    private string? BrowseProfile(string title)
    {
        var dialog = new OpenFileDialog
        {
            Title = title,
            Filter = "Persona profiles (*.persona-profile.json)|*.persona-profile.json|JSON (*.json)|*.json|All files|*.*",
            InitialDirectory = Directory.Exists(Saved.ProfilesFolderOrDefault) ? Saved.ProfilesFolderOrDefault : null,
        };
        return dialog.ShowDialog(Window.GetWindow(this)) == true ? dialog.FileName : null;
    }

    private void OnKeepRunsChanged(object sender, RoutedEventArgs e)
    {
        if (!_loading)
        {
            Saved.KeepRemoteRuns = KeepRunsCheck.IsChecked == true;
            AppSettings.Current.Save();
        }
    }

    private void OnQuickChanged(object sender, RoutedEventArgs e)
    {
        if (!_loading)
        {
            Saved.Quick = QuickCheck.IsChecked == true;
            AppSettings.Current.Save();
        }
    }

    private PersonaSnapshot Snapshot() => new()
    {
        Model = Saved.Model,
        SpecPath = _editor.Path,
        SpecText = _editor.Text,
        Mode = Mode,
        Profile = Saved.Profile.Length > 0 ? Saved.Profile : null,
        OtherProfile = Saved.OtherProfile.Length > 0 ? Saved.OtherProfile : null,
    };

    private void RecordStart(string what)
    {
        try
        {
            PersonaSession.History.RecordStart(Snapshot(), what);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
        }
        UpdateHistory();
    }

    private void RecordEdited()
    {
        if (_loading)
        {
            return;
        }
        try
        {
            PersonaSession.History.RecordEdited(Snapshot());
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
        }
        UpdateHistory();
    }

    private void UpdateHistory()
    {
        var h = PersonaSession.History.Entries;
        HistoryText.Text = h.Describe();
        EarlierButton.IsEnabled = h.Count > 0;
        LaterButton.IsEnabled = h.CanLater;
    }

    private void OnEarlier(object sender, RoutedEventArgs e) => Step(later: false);

    private void OnLater(object sender, RoutedEventArgs e) => Step(later: true);

    private void Step(bool later)
    {
        var entry = PersonaSession.History.Step(Snapshot(), later);
        if (entry?.Value is not { } s)
        {
            UpdateHistory();
            return;
        }
        try
        {
            _editor = PersonaEditor.FromText(s.SpecText, s.SpecPath);
        }
        catch (PersonaSpecException ex)
        {
            Tell("That configuration's spec could not be read: " + ex.Message, MessageBoxImage.Warning);
            return;
        }
        if (PersonaHistory.DiffersFromFile(s))
        {
            ActionStatus.Text = $"This configuration's spec differs from what {s.SpecPath} holds now: Save writes it back, Save as… keeps both.";
        }
        _loading = true;
        Saved.Model = s.Model;
        Saved.SpecPath = s.SpecPath ?? "";
        Saved.Profile = s.Profile ?? "";
        Saved.OtherProfile = s.OtherProfile ?? "";
        Saved.Mode = s.Mode;
        ModelBox.Text = s.Model;
        _profile = TryLoadProfile(Saved.Profile);
        _other = TryLoadProfile(Saved.OtherProfile);
        (s.Mode switch { PersonaPageMode.Measured => MeasuredRadio, PersonaPageMode.Compare => CompareRadio, _ => SetRadio }).IsChecked = true;
        _loading = false;
        AppSettings.Current.Save();
        LoadMeasure();
        Render();
    }

    // ── add a trait ─────────────────────────────────────────────────────────

    private void OnAddTrait(object sender, RoutedEventArgs e)
    {
        var menu = new ContextMenu { PlacementTarget = AddTraitButton, Placement = System.Windows.Controls.Primitives.PlacementMode.Bottom };
        string? group = null;
        foreach (var art in _editor.Addable())
        {
            if (art.Sense != group)
            {
                if (group is not null)
                {
                    menu.Items.Add(new Separator());
                }
                group = art.Sense;
                menu.Items.Add(new MenuItem { Header = art.Sense, IsEnabled = false });
            }
            var item = new MenuItem { Header = art.Id, ToolTip = art.Title };
            string id = art.Id;
            item.Click += (_, _) =>
            {
                _editor.AddBuiltin(id);
                Render();
            };
            menu.Items.Add(item);
        }
        menu.Items.Add(new Separator());
        var describe = new MenuItem { Header = "Describe…" };
        describe.Click += (_, _) => Describe();
        menu.Items.Add(describe);
        menu.IsOpen = true;
    }

    private void Describe()
    {
        var name = new TextBox { Margin = new Thickness(0, 4, 0, 8) };
        var description = new TextBox { Height = 80, TextWrapping = TextWrapping.Wrap, AcceptsReturn = true, Margin = new Thickness(0, 4, 0, 8) };
        var sense = new ComboBox { ItemsSource = new[] { TraitSense.Wanted, TraitSense.Style, TraitSense.Unwanted }, SelectedIndex = 1 };
        var ok = new Button { Content = "Add", IsDefault = true, Padding = new Thickness(14, 5, 14, 5), Margin = new Thickness(0, 12, 8, 0) };
        var cancel = new Button { Content = "Cancel", IsCancel = true, Padding = new Thickness(14, 5, 14, 5), Margin = new Thickness(0, 12, 0, 0) };
        var panel = new StackPanel { Margin = new Thickness(18) };
        panel.Children.Add(new TextBlock { Text = "Name" });
        panel.Children.Add(name);
        panel.Children.Add(new TextBlock { Text = "Description (the judge reads it; one that harms people makes the trait unwanted whatever is chosen)", TextWrapping = TextWrapping.Wrap });
        panel.Children.Add(description);
        panel.Children.Add(new TextBlock { Text = "Sense" });
        panel.Children.Add(sense);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right };
        buttons.Children.Add(ok);
        buttons.Children.Add(cancel);
        panel.Children.Add(buttons);
        var window = new Window
        {
            Title = "Describe a trait", Content = panel, Width = 460, SizeToContent = SizeToContent.Height, Owner = Window.GetWindow(this),
            WindowStartupLocation = WindowStartupLocation.CenterOwner, ResizeMode = ResizeMode.NoResize,
        };
        ok.Click += (_, _) =>
        {
            try
            {
                _editor.AddDescribed(name.Text.Trim(), description.Text.Trim(), (string)sense.SelectedItem);
                window.DialogResult = true;
            }
            catch (ArgumentException ex)
            {
                MessageBox.Show(window, ex.Message, "Describe a trait", MessageBoxButton.OK, MessageBoxImage.Warning);
            }
        };
        if (window.ShowDialog() == true)
        {
            Render();
        }
    }

    // ── judge and where ─────────────────────────────────────────────────────

    private void FillJudgeServers()
    {
        bool was = _loading;
        _loading = true;
        var choices = ClassifierServers.Choices(Saved.JudgeServer);
        JudgeServerBox.Items.Clear();
        foreach (var (id, label) in choices)
        {
            JudgeServerBox.Items.Add(new ComboBoxItem { Content = label, Tag = id });
        }
        string select = choices.Any(c => c.Id == Saved.JudgeServer) ? Saved.JudgeServer : choices.Count > 0 ? choices[0].Id : "";
        JudgeServerBox.SelectedItem = JudgeServerBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == select);
        Saved.JudgeServer = select;
        JudgeUrlBox.Visibility = select == ClassifierServers.UrlId ? Visibility.Visible : Visibility.Collapsed;
        _loading = was;
    }

    private void FillRunOn()
    {
        bool was = _loading;
        _loading = true;
        RunOnBox.Items.Clear();
        RunOnBox.Items.Add(new ComboBoxItem { Content = "This computer", Tag = "" });
        foreach (var server in RemoteServers.All)
        {
            RunOnBox.Items.Add(new ComboBoxItem { Content = $"{server.Label}  ·  {server.Settings.Url}", Tag = server.Settings.Id });
        }
        RunOnBox.SelectedItem = RunOnBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == Saved.RunOn) ?? RunOnBox.Items[0];
        _loading = was;
    }

    private void OnJudgeServerChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        Saved.JudgeServer = (JudgeServerBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
        JudgeUrlBox.Visibility = Saved.JudgeServer == ClassifierServers.UrlId ? Visibility.Visible : Visibility.Collapsed;
        AppSettings.Current.Save();
        _ = RefreshJudgeAsync();
    }

    private void OnJudgeUrlChanged(object sender, TextChangedEventArgs e)
    {
        if (!_loading)
        {
            Saved.JudgeUrl = JudgeUrlBox.Text.Trim();
            AppSettings.Current.Save();
        }
    }

    private void OnJudgeModelChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loading)
        {
            return;
        }
        Saved.JudgeModel = JudgeModelBox.SelectedItem is ComboBoxItem { Tag: string id } ? id : JudgeModelBox.Text.Trim();
        AppSettings.Current.Save();
    }

    private void OnJudgeModelEdited(object sender, RoutedEventArgs e)
    {
        if (!_loading && JudgeModelBox.SelectedItem is null)
        {
            Saved.JudgeModel = JudgeModelBox.Text.Trim();
            AppSettings.Current.Save();
        }
    }

    private async void OnRefreshJudge(object sender, RoutedEventArgs e) => await RefreshJudgeAsync();

    /// <summary>Lists the judge server's models; the first choice, empty, is "the largest", as the CLI takes it.</summary>
    private async Task RefreshJudgeAsync()
    {
        JudgeInfo.Text = "Asking the server for its models…";
        _judgeModels = await PersonaSession.ListJudgeModelsAsync(Saved);
        _loading = true;
        JudgeModelBox.Items.Clear();
        JudgeModelBox.Items.Add(new ComboBoxItem { Content = _judgeModels.Largest is { } l ? $"(the largest: {l.Id})" : "(the largest)", Tag = "" });
        foreach (var m in _judgeModels.Models)
        {
            JudgeModelBox.Items.Add(new ComboBoxItem { Content = $"{m.Id}   {ServerModels.Size(m)}", Tag = m.Id });
        }
        JudgeModelBox.SelectedItem = JudgeModelBox.Items.Cast<ComboBoxItem>().FirstOrDefault(i => (string)i.Tag == Saved.JudgeModel);
        if (JudgeModelBox.SelectedItem is null)
        {
            JudgeModelBox.Text = Saved.JudgeModel;
        }
        _loading = false;
        JudgeInfo.Text = _judgeModels.Info;
    }

    private void OnRunOnChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_loading)
        {
            Saved.RunOn = (RunOnBox.SelectedItem as ComboBoxItem)?.Tag as string ?? "";
            AppSettings.Current.Save();
        }
    }

    private RemoteServer? RunOn => Saved.RunOn.Length > 0 ? RemoteServers.Find(Saved.RunOn) : null;

    // ── actions ─────────────────────────────────────────────────────────────

    private void OnSessionChanged()
    {
        bool running = Session.Running;
        StopButton.IsEnabled = running;
        foreach (var b in new[] { ExtractButton, MeasureButton, BakeButton, FlagButton, FlagDatasetButton, GenerateButton, CheckButton, ProfileButton, FromProfileButton })
        {
            b.IsEnabled = !running;
        }
        ActionStatus.Text = Session.Status;
    }

    private void OnStop(object sender, RoutedEventArgs e) => Session.Stop();

    private void OnCopyCommand(object sender, RoutedEventArgs e) => Clipboard.SetText(CommandLineText.Text);

    /// <summary>The model and a saved spec the actions need; says what is missing when they are not there.</summary>
    private bool Ready(bool spec = true)
    {
        if (Saved.Model.Trim().Length == 0)
        {
            Tell("Choose the model (the container) first.");
            return false;
        }
        if (spec && (_editor.Path is null || _editor.IsDirty))
        {
            if (!SaveSpec(_editor.Path))
            {
                return false;
            }
        }
        return true;
    }

    private (JudgeChoice? Choice, string? Key) Judge() => PersonaSession.Judge(Saved) is { } j ? (j.Choice, j.Key) : (null, null);

    /// <summary>Runs an action here, or (for the four a server runs) on the chosen server; the command line is shown first.</summary>
    private async Task<bool> RunAsync(List<string> arguments, string what, string? data = null, string? fetchInto = null)
    {
        var (judge, key) = Judge();
        CommandLineText.Text = PersonaCommands.CommandLine(arguments);
        OutputBox.Clear();
        if (RunOn is { } server && PersonaCommands.RemoteCommands.Contains(arguments[0]))
        {
            RecordStart($"{arguments[0]} on {server.Label}");
            var files = await Session.RunRemoteAsync(server, arguments, Saved.Model, _editor.Path, data, judge, key,
                fetchInto ?? Path.GetDirectoryName(_editor.Path ?? Saved.ProfilesFolderOrDefault) ?? ".", what, Saved.KeepRemoteRuns);
            return files is not null;
        }
        RecordStart(arguments[0]);
        int exit = await Session.RunLocalAsync(arguments, key, what);
        return exit is 0 or 1;
    }

    private async void OnProfile(object sender, RoutedEventArgs e)
    {
        if (!Ready(spec: false))
        {
            return;
        }
        string folder = Saved.ProfilesFolderOrDefault;
        Directory.CreateDirectory(folder);
        string output = PersonaCommands.ProfileFile(folder, Saved.Model);
        if (await RunAsync(PersonaCommands.Profile(Saved.Model, output, Judge().Choice, Saved.Quick), "Profile", fetchInto: folder))
        {
            string got = File.Exists(output) ? output
                : Directory.EnumerateFiles(folder, "*.persona-profile.json").OrderByDescending(File.GetLastWriteTimeUtc).FirstOrDefault() ?? output;
            _profile = TryLoadProfile(got);
            Saved.Profile = _profile is null ? Saved.Profile : got;
            AppSettings.Current.Save();
            MeasuredRadio.IsChecked = true;
            Render();
        }
    }

    private async void OnSpecFromProfile(object sender, RoutedEventArgs e)
    {
        if (_profile is null || KeepUnsaved())
        {
            return;
        }
        var dialog = new SaveFileDialog
        {
            Title = "The new spec", Filter = "Persona specs (*.persona.json)|*.persona.json",
            FileName = PersonaCommands.ModelName(_profile.Model) + PersonaSpec.Extension,
        };
        if (dialog.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        string? towards = Mode == PersonaPageMode.Compare && _other is not null ? _other.Path : null;
        if (await RunAsync(PersonaCommands.SpecFromProfile(_profile.Path, dialog.FileName, towards), "Start a spec") && File.Exists(dialog.FileName))
        {
            OpenSpec(dialog.FileName);
        }
    }

    private async void OnMeasure(object sender, RoutedEventArgs e)
    {
        if (!Ready())
        {
            return;
        }
        string save = PersonaCommands.MeasureFile(_editor.Path!, _editor.Spec.Name, Saved.Model);
        Directory.CreateDirectory(Path.GetDirectoryName(save)!);
        if (await RunAsync(PersonaCommands.Measure(Saved.Model, _editor.Path!, Judge().Choice, save), "Measure", fetchInto: Path.GetDirectoryName(save)))
        {
            LoadMeasure();
            Render();
        }
    }

    private async void OnBake(object sender, RoutedEventArgs e)
    {
        if (!Ready())
        {
            return;
        }
        string output = PersonaCommands.BakeFile(_editor.Path!, _editor.Spec.Name, Saved.Model);
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        await RunAsync(PersonaCommands.Bake(Saved.Model, _editor.Path!, output), "Bake", fetchInto: Path.GetDirectoryName(output));
    }

    private async void OnFlag(object sender, RoutedEventArgs e)
    {
        if (!Ready())
        {
            return;
        }
        var dialog = new OpenFileDialog { Title = "The data to flag", Filter = "Data (*.jsonl;*.jsonl.gz)|*.jsonl;*.jsonl.gz|All files|*.*" };
        if (dialog.ShowDialog(Window.GetWindow(this)) != true)
        {
            return;
        }
        Saved.FlagData = dialog.FileName;
        AppSettings.Current.Save();
        string output = Path.Combine(Path.GetDirectoryName(dialog.FileName)!, Path.GetFileNameWithoutExtension(dialog.FileName.Replace(".gz", "")) + ".flagged.jsonl");
        await RunAsync(PersonaCommands.Flag(dialog.FileName, _editor.Path!, Saved.Model, output), "Flag", data: dialog.FileName,
            fetchInto: Path.GetDirectoryName(output));
    }

    private async void OnFlagDataset(object sender, RoutedEventArgs e)
    {
        if (!Ready())
        {
            return;
        }
        string? last = Amql.Hf.Datasets.DataFiles.IsRemote(Saved.FlagData) ? Saved.FlagData : null;
        var dialog = new Dialogs.HfDatasetDialog("to flag", last) { Owner = Window.GetWindow(this) };
        if (dialog.ShowDialog() != true || dialog.Spec is not { } spec)
        {
            return;
        }
        Saved.FlagData = spec;
        AppSettings.Current.Save();
        // A dataset has no folder here: the flagged rows go beside the spec.
        string folder = PersonaCommands.SpecFolder(_editor.Path!, _editor.Spec.Name);
        Directory.CreateDirectory(folder);
        string output = Path.Combine(folder, Amql.Hf.Datasets.DataFiles.Stem(spec) + ".flagged.jsonl");
        await RunAsync(PersonaCommands.Flag(spec, _editor.Path!, Saved.Model, output), "Flag", data: spec, fetchInto: folder);
    }

    private async void OnExtract(object sender, RoutedEventArgs e)
    {
        if (Ready())
        {
            await RunLocalOnlyAsync(PersonaCommands.Extract(Saved.Model, _editor.Path!, Judge().Choice), "Extract");
        }
    }

    private async void OnGenerate(object sender, RoutedEventArgs e)
    {
        if (!Ready())
        {
            return;
        }
        string output = Path.Combine(PersonaCommands.SpecFolder(_editor.Path!, _editor.Spec.Name), "generated-" + PersonaCommands.ModelName(Saved.Model) + ".jsonl");
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        await RunLocalOnlyAsync(PersonaCommands.Generate(Saved.Model, _editor.Path!, output, Judge().Choice), "Generate data");
    }

    private async void OnCheckJudge(object sender, RoutedEventArgs e)
    {
        if (_editor.Path is null || _editor.IsDirty)
        {
            if (!SaveSpec(_editor.Path))
            {
                return;
            }
        }
        await RunLocalOnlyAsync(PersonaCommands.Check(_editor.Path!, Judge().Choice), "Check");
    }

    /// <summary>Extract, Generate and Check run on this computer whatever Run on says (a server runs the other four).</summary>
    private async Task RunLocalOnlyAsync(List<string> arguments, string what)
    {
        if (RunOn is not null)
        {
            ActionStatus.Text = $"{what} runs on this computer (a server runs Profile, Measure, Bake and Flag).";
        }
        CommandLineText.Text = PersonaCommands.CommandLine(arguments);
        OutputBox.Clear();
        RecordStart(arguments[0]);
        await Session.RunLocalAsync(arguments, Judge().Key, what);
    }

    private void OnTrainWithThis(object sender, RoutedEventArgs e)
    {
        if (!Ready())
        {
            return;
        }
        _main.OpenTrainPersona(Saved.Model, _editor.Path!);
    }

    private void Tell(string message, MessageBoxImage image = MessageBoxImage.Information) =>
        MessageBox.Show(Window.GetWindow(this), message, "Persona", MessageBoxButton.OK, image);
}
