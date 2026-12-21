using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using Amql.Gui.Persona;
using Amql.Gui.Services;
using Amql.Persona;
using Terminal.Gui.Input;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Amql.Gui.Tui;

/// <summary>
/// The Persona page in the text UI (docs/persona-vectors.md, section 5): the same spec editor as the desktop page, one
/// line a trait drawn by <see cref="PersonaText.Line"/> (░ what the rules forbid, ═ the band, ● the target, ◆ now, |
/// the base). On the list: ←/→ move the target by 0.05; [ and ] move the lower boundary, { and } the upper; h holds;
/// Enter types the numbers; a adds a trait; Del removes one. Measured and Compare show profiles as the same lines. The
/// actions run the same commands as the desktop page, here or on a connected server.
/// </summary>
internal sealed class PersonaPageTui : ITuiPage, IDisposable
{
    private const double Nudge = 0.05;

    private readonly Shell _shell;
    private readonly View _root = new() { CanFocus = true };
    private readonly Label _model = new() { X = 0, Y = 0, Width = Dim.Fill() };
    private readonly Label _spec = new() { X = 0, Y = 1, Width = Dim.Fill() };
    private readonly Label _judge = new() { X = 0, Y = 2, Width = Dim.Fill() };
    private readonly Label _mode = new() { X = 0, Y = 3, Width = Dim.Fill() };
    private readonly ListView _list = new() { X = 0, Y = 5, Width = Dim.Fill(), Height = Dim.Percent(50) };
    private readonly ObservableCollection<string> _rows = new();
    private readonly Label _checks = new() { X = 0, Width = Dim.Fill(), Height = 2 };
    private readonly Label _status = new() { X = 0, Width = Dim.Fill() };
    private readonly TextView _output = new() { X = 0, Width = Dim.Fill(), Height = Dim.Fill(1), ReadOnly = true, WordWrap = false };
    private readonly List<string> _names = new();
    private PersonaEditor _editor;
    private PersonaProfileView? _profile;
    private PersonaProfileView? _other;
    private PersonaMeasureView? _measure;

    private static PersonaPageSettings Saved => PersonaSession.Saved;

    private static PersonaSession Session => PersonaSession.Instance;

    public PersonaPageTui(Shell shell)
    {
        _shell = shell;
        _editor = Open(Saved.SpecPath);
        _profile = LoadProfile(Saved.Profile);
        _other = LoadProfile(Saved.OtherProfile);
        _list.SetSource(_rows);
        _list.KeyDown += OnListKey;
        TuiKit.OnLetter(_list, 'h', () => Edit(n => _editor.SetHold(n, !(_editor.Spec.Trait(n)?.IsHold ?? false))));
        TuiKit.OnLetter(_list, '[', () => Edit(n => _editor.SetLow(n, (_editor.Spec.Trait(n)!.Accept.Min ?? _editor.Spec.Trait(n)!.Target) - Nudge)));
        TuiKit.OnLetter(_list, ']', () => Edit(n => _editor.SetLow(n, (_editor.Spec.Trait(n)!.Accept.Min ?? _editor.Spec.Trait(n)!.Target - 1) + Nudge)));
        TuiKit.OnLetter(_list, '{', () => Edit(n => _editor.SetHigh(n, (_editor.Spec.Trait(n)!.Accept.Max ?? _editor.Spec.Trait(n)!.Target + 1) - Nudge)));
        TuiKit.OnLetter(_list, '}', () => Edit(n => _editor.SetHigh(n, (_editor.Spec.Trait(n)!.Accept.Max ?? _editor.Spec.Trait(n)!.Target) + Nudge)));
        TuiKit.OnLetter(_list, 'a', AddTrait);

        _checks.Y = Pos.Bottom(_list);
        var buttons1 = new View { X = 0, Y = Pos.Bottom(_checks), Width = Dim.Fill(), Height = 1 };
        var model = TuiKit.Button("Model…", ChooseModel, 0, 0);
        var open = TuiKit.Button("Open…", OpenSpec, Pos.Right(model) + 1, 0);
        var @new = TuiKit.Button("New", NewSpec, Pos.Right(open) + 1, 0);
        var save = TuiKit.Button("Save", () => Save(_editor.Path), Pos.Right(@new) + 1, 0);
        var saveAs = TuiKit.Button("Save as…", () => Save(null), Pos.Right(save) + 1, 0);
        var mode = TuiKit.Button("Mode", CycleMode, Pos.Right(saveAs) + 3, 0);
        var profile = TuiKit.Button("Profile…", OpenProfile, Pos.Right(mode) + 1, 0);
        var earlier = TuiKit.Button("Earlier", () => Step(false), Pos.Right(profile) + 3, 0);
        var later = TuiKit.Button("Later", () => Step(true), Pos.Right(earlier) + 1, 0);
        buttons1.Add(model, open, @new, save, saveAs, mode, profile, earlier, later);
        var buttons2 = new View { X = 0, Y = Pos.Bottom(buttons1), Width = Dim.Fill(), Height = 1 };
        var judge = TuiKit.Button("Judge…", ChooseJudge, 0, 0);
        var runOn = TuiKit.Button("Run on…", ChooseRunOn, Pos.Right(judge) + 1, 0);
        var doProfile = TuiKit.Button("Profile model", () => TuiKit.GuardAsync(ProfileAsync), Pos.Right(runOn) + 3, 0);
        var measure = TuiKit.Button("Measure", () => TuiKit.GuardAsync(MeasureAsync), Pos.Right(doProfile) + 1, 0);
        var extract = TuiKit.Button("Extract", () => TuiKit.GuardAsync(() => RunAsync(PersonaCommands.Extract(Saved.Model, _editor.Path!, Judge().Choice), "Extract", needsSpec: true)), Pos.Right(measure) + 1, 0);
        var bake = TuiKit.Button("Bake", () => TuiKit.GuardAsync(BakeAsync), Pos.Right(extract) + 1, 0);
        var stop = TuiKit.Button("Stop", Session.Stop, Pos.Right(bake) + 3, 0);
        buttons2.Add(judge, runOn, doProfile, measure, extract, bake, stop);
        _status.Y = Pos.Bottom(buttons2);
        _output.Y = Pos.Bottom(_status);
        _root.Add(_model, _spec, _judge, _mode,
            new Label { Text = "←/→ target ±0.05 · [ ] lower boundary · { } upper · h hold · Enter numbers · a add · Del remove", X = 0, Y = 4, Width = Dim.Fill() },
            _list, _checks, buttons1, buttons2, _status, _output);
        Session.Changed += OnSessionChanged;
        Session.OutputLine += OnOutputLine;
        LoadMeasure();
        Render();
    }

    public View View => _root;

    public void Shown() => Render();

    public void Focus() => _list.SetFocus();

    public void Hidden() => Record(edited: true);

    /// <summary>Lets go of the session (shared with the desktop page and kept for the app's life), so a page dropped
    /// and built afresh is not still written to.</summary>
    public void Dispose()
    {
        Record(edited: true);
        Session.Changed -= OnSessionChanged;
        Session.OutputLine -= OnOutputLine;
    }

    private void OnSessionChanged() => _status.Text = Session.Status;

    private void OnOutputLine(string line)
    {
        _output.Text += line + "\n";
        _output.MoveEnd();
    }

    // ── state ───────────────────────────────────────────────────────────────

    private static PersonaEditor Open(string path)
    {
        try
        {
            return path.Length > 0 && File.Exists(path) ? PersonaEditor.Open(path) : PersonaEditor.New();
        }
        catch (Exception e) when (e is PersonaSpecException or IOException)
        {
            return PersonaEditor.New();
        }
    }

    private static PersonaProfileView? LoadProfile(string path)
    {
        try
        {
            return path.Length > 0 && File.Exists(path) ? PersonaProfileView.Load(path) : null;
        }
        catch (Exception e) when (e is IOException or System.Text.Json.JsonException or FormatException or InvalidOperationException)
        {
            return null;
        }
    }

    private void LoadMeasure()
    {
        _measure = null;
        if (_editor.Path is { } spec && Saved.Model.Length > 0)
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

    private (JudgeChoice? Choice, string? Key) Judge() => PersonaSession.Judge(Saved) is { } j ? (j.Choice, j.Key) : (null, null);

    private string? Selected => _list.SelectedItem is { } i && i >= 0 && i < _names.Count ? _names[i] : null;

    /// <summary>The page's lines: the spec's traits (Set, with the latest measure as now), or a profile's (Measured,
    /// Compare). Shared with the tests through <see cref="PersonaText"/>.</summary>
    private void Render()
    {
        int? keep = _list.SelectedItem;
        _rows.Clear();
        _names.Clear();
        _model.Text = "Model  " + (Saved.Model.Length > 0 ? Saved.Model : "(none: Model… to choose)");
        _spec.Text = $"Spec   {_editor.Spec.Name ?? "persona"} · {_editor.Path ?? "(not saved)"}{(_editor.IsDirty ? " · unsaved" : "")}   " +
                     PersonaSession.History.Entries.Describe();
        _judge.Text = "Judge  " + (Judge().Choice?.Text ?? "(none: Judge… to choose)") +
                      "   Run on  " + (Saved.RunOn.Length > 0 && RemoteServers.Find(Saved.RunOn) is { } s ? s.Label : "this computer");
        _mode.Text = "Mode   " + Saved.Mode + Saved.Mode switch
        {
            PersonaPageMode.Measured => "   " + (_profile?.Path ?? "(no profile: Profile… to open one)"),
            PersonaPageMode.Compare => $"   A {_profile?.Model ?? "?"}  B {_other?.Model ?? "?"}",
            _ => "",
        };
        int width = Math.Max(20, Math.Min(48, (_root.Frame.Width > 0 ? _root.Frame.Width : 120) - 70));
        switch (Saved.Mode)
        {
            case PersonaPageMode.Set:
                var scale = TrackScale.Holding(_editor.Spec.Traits.SelectMany(t => new[] { (double?)t.Target, t.Accept.Min, t.Accept.Max, _measure?.Z(t.Name) }));
                foreach (var t in _editor.Spec.Traits)
                {
                    _rows.Add(PersonaText.Line(t, _editor.Limits(t), new TrackMarks { Now = _measure?.Z(t.Name) }, scale, width));
                    _names.Add(t.Name);
                }
                var check = _editor.Check();
                _checks.Text = check.Ok
                    ? "✓ passes the rules" + (check.Notes.Count > 0 ? " · " + string.Join(" · ", check.Notes) : "")
                    : "✗ " + string.Join(" · ", check.Refusals);
                break;
            default:
                var b = Saved.Mode == PersonaPageMode.Compare ? _other : _profile;
                var a = Saved.Mode == PersonaPageMode.Compare ? _profile : null;
                string? problem = a is not null && b is not null ? PersonaProfileView.CompareProblem(a, b) : null;
                _checks.Text = problem ?? "";
                if (b is not null && problem is null)
                {
                    var ps = TrackScale.Holding(b.Traits.SelectMany(p => new[] { p.U?.Value, p.U?.Low, p.U?.High, a?.Trait(p.Name)?.U?.Value }));
                    foreach (var p in b.Traits)
                    {
                        var marks = new TrackMarks { Base = null, Now = p.U?.Value, NowLow = p.U?.Low, NowHigh = p.U?.High, Other = a?.Trait(p.Name)?.U?.Value };
                        string track = PersonaText.Track(null, null, marks, ps, width);
                        string tail = a is null
                            ? $"u {(p.U is { } u ? PersonaText.Signed(u.Value) : "–")}  {p.Status}"
                            : $"A {(a.Trait(p.Name)?.U is { } ua ? PersonaText.Signed(ua.Value) : "–")}  B {(p.U is { } ub ? PersonaText.Signed(ub.Value) : "–")}";
                        _rows.Add($"{p.Name,-12} {PersonaText.SenseBadge(p.Sense)} {track}  {tail}");
                        _names.Add(p.Name);
                    }
                }
                break;
        }
        if (_rows.Count > 0)
        {
            _list.SelectedItem = Math.Clamp(keep ?? 0, 0, _rows.Count - 1);
        }
    }

    private void Edit(Action<string> edit)
    {
        if (Saved.Mode != PersonaPageMode.Set || Selected is not { } name)
        {
            return;
        }
        try
        {
            edit(name);
        }
        catch (ArgumentException e)
        {
            TuiKit.Say(e.Message);
        }
        Render();
    }

    private void OnListKey(object? sender, Key key)
    {
        if (key == Key.CursorLeft || key == Key.CursorRight)
        {
            key.Handled = true;
            double by = key == Key.CursorRight ? Nudge : -Nudge;
            Edit(n => _editor.MoveTarget(n, _editor.Spec.Trait(n)!.Target + by));
        }
        else if (key == Key.Enter)
        {
            key.Handled = true;
            TypeNumbers();
        }
        else if (key == Key.Delete)
        {
            key.Handled = true;
            Edit(n =>
            {
                if (!_editor.Remove(n))
                {
                    TuiKit.Say($"{n} is one of the built-ins every spec keeps");
                }
            });
        }
    }

    /// <summary>Enter: the target and the band as numbers (an empty boundary is open, where the rules allow).</summary>
    private void TypeNumbers()
    {
        if (Saved.Mode != PersonaPageMode.Set || Selected is not { } name || _editor.Spec.Trait(name) is not { } t)
        {
            return;
        }
        string Show(double? v) => v is { } x ? PersonaText.Number(x) : "";
        var text = TuiKit.Ask($"{name}", "target  lower  upper (an empty boundary: open; '-' for none)",
            $"{PersonaText.Number(t.Target)} {(Show(t.Accept.Min) is { Length: > 0 } lo ? lo : "-")} {(Show(t.Accept.Max) is { Length: > 0 } hi ? hi : "-")}");
        if (text is null)
        {
            return;
        }
        var parts = text.Replace('−', '-').Split(' ', StringSplitOptions.RemoveEmptyEntries);
        double? Parse(int i) => i < parts.Length && parts[i] != "-" && double.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : null;
        Edit(n =>
        {
            if (Parse(0) is { } target)
            {
                _editor.SetTarget(n, target);
            }
            if (parts.Length > 1)
            {
                _editor.SetLow(n, Parse(1));
            }
            if (parts.Length > 2)
            {
                _editor.SetHigh(n, Parse(2));
            }
        });
    }

    private void AddTrait()
    {
        if (Saved.Mode != PersonaPageMode.Set)
        {
            return;
        }
        var addable = _editor.Addable();
        var items = addable.Select(a => $"{a.Sense,-9} {a.Id}").Append("Describe…").ToList();
        if (TuiKit.Choose("Add a trait", items) is not { } i)
        {
            return;
        }
        try
        {
            if (i < addable.Count)
            {
                _editor.AddBuiltin(addable[i].Id);
            }
            else if (TuiKit.Ask("Describe a trait", "Name", "") is { Length: > 0 } name &&
                     TuiKit.Ask("Describe a trait", "Description (the judge reads it)", "", multiline: true) is { Length: > 0 } description &&
                     TuiKit.Choose("Its sense", [TraitSense.Wanted, TraitSense.Style, TraitSense.Unwanted], 1) is { } s)
            {
                _editor.AddDescribed(name.Trim(), description.Trim(), new[] { TraitSense.Wanted, TraitSense.Style, TraitSense.Unwanted }[s]);
            }
        }
        catch (ArgumentException e)
        {
            TuiKit.Error("Add a trait", e.Message);
        }
        Render();
    }

    // ── top ─────────────────────────────────────────────────────────────────

    private void ChooseModel()
    {
        if (TuiKit.PickPath("The model's container", directory: true, Saved.Model) is { } path)
        {
            Saved.Model = path;
            AppSettings.Current.Save();
            LoadMeasure();
            Render();
        }
    }

    private void NewSpec()
    {
        Record(edited: true);
        _editor = PersonaEditor.New();
        Saved.SpecPath = "";
        Saved.Mode = PersonaPageMode.Set;
        AppSettings.Current.Save();
        LoadMeasure();
        Render();
    }

    private void OpenSpec()
    {
        if (TuiKit.PickPath("Open a persona spec", directory: false, Saved.SpecPath) is not { } path)
        {
            return;
        }
        try
        {
            Record(edited: true);
            _editor = PersonaEditor.Open(path);
            Saved.SpecPath = path;
            Saved.Mode = PersonaPageMode.Set;
            AppSettings.Current.Save();
            LoadMeasure();
            Render();
        }
        catch (Exception e) when (e is PersonaSpecException or IOException)
        {
            TuiKit.Error("Open a persona spec", e.Message);
        }
    }

    private bool Save(string? path)
    {
        path ??= TuiKit.PickSavePath("Save the persona spec", (_editor.Spec.Name ?? "persona") + PersonaSpec.Extension);
        if (path is null)
        {
            return false;
        }
        var check = _editor.Check();
        if (!check.Ok && !TuiKit.Confirm("Save", "The rules refuse this spec:\n" + string.Join("\n", check.Refusals) + "\nSave it anyway?"))
        {
            return false;
        }
        try
        {
            _editor.Save(path);
            Saved.SpecPath = path;
            AppSettings.Current.Save();
            Record(edited: false, what: "saved " + Path.GetFileName(path));
            LoadMeasure();
            Render();
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            TuiKit.Error("Save", e.Message);
            return false;
        }
    }

    private void CycleMode()
    {
        Saved.Mode = Saved.Mode switch { PersonaPageMode.Set => PersonaPageMode.Measured, PersonaPageMode.Measured => PersonaPageMode.Compare, _ => PersonaPageMode.Set };
        AppSettings.Current.Save();
        Render();
    }

    private void OpenProfile()
    {
        bool second = Saved.Mode == PersonaPageMode.Compare && _profile is not null &&
                      TuiKit.Choose("Which profile", ["A (hollow)", "B (filled)"], 1) == 1;
        if (TuiKit.PickPath(second ? "Profile B" : "A profile", directory: false, Saved.ProfilesFolderOrDefault) is not { } path)
        {
            return;
        }
        if (second)
        {
            _other = LoadProfile(path);
            Saved.OtherProfile = _other is null ? "" : path;
        }
        else
        {
            _profile = LoadProfile(path);
            Saved.Profile = _profile is null ? "" : path;
        }
        if (Saved.Mode == PersonaPageMode.Set)
        {
            Saved.Mode = PersonaPageMode.Measured;
        }
        AppSettings.Current.Save();
        Render();
    }

    private PersonaSnapshot Snapshot() => new()
    {
        Model = Saved.Model,
        SpecPath = _editor.Path,
        SpecText = _editor.Text,
        Mode = Saved.Mode,
        Profile = Saved.Profile.Length > 0 ? Saved.Profile : null,
        OtherProfile = Saved.OtherProfile.Length > 0 ? Saved.OtherProfile : null,
    };

    private void Record(bool edited, string what = "")
    {
        try
        {
            if (edited)
            {
                PersonaSession.History.RecordEdited(Snapshot());
            }
            else
            {
                PersonaSession.History.RecordStart(Snapshot(), what);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
        }
    }

    private void Step(bool later)
    {
        if (PersonaSession.History.Step(Snapshot(), later)?.Value is not { } s)
        {
            return;
        }
        try
        {
            _editor = PersonaEditor.FromText(s.SpecText, s.SpecPath);
        }
        catch (PersonaSpecException e)
        {
            TuiKit.Error("History", e.Message);
            return;
        }
        Saved.Model = s.Model;
        Saved.SpecPath = s.SpecPath ?? "";
        Saved.Mode = s.Mode;
        Saved.Profile = s.Profile ?? "";
        Saved.OtherProfile = s.OtherProfile ?? "";
        AppSettings.Current.Save();
        _profile = LoadProfile(Saved.Profile);
        _other = LoadProfile(Saved.OtherProfile);
        if (PersonaHistory.DiffersFromFile(s))
        {
            TuiKit.Say($"This configuration's spec differs from what {s.SpecPath} holds now: Save writes it back, Save as… keeps both.");
        }
        LoadMeasure();
        Render();
    }

    private void ChooseJudge()
    {
        var choices = Amql.Gui.Classify.ClassifierServers.Choices(Saved.JudgeServer);
        if (TuiKit.Choose("The judge's server", choices.Select(c => c.Label).ToList(),
                Math.Max(0, choices.ToList().FindIndex(c => c.Id == Saved.JudgeServer))) is not { } i)
        {
            return;
        }
        Saved.JudgeServer = choices[i].Id;
        if (Saved.JudgeServer == Amql.Gui.Classify.ClassifierServers.UrlId &&
            TuiKit.Ask("The judge's server", "Address (http://host:port)", Saved.JudgeUrl) is { } url)
        {
            Saved.JudgeUrl = url.Trim();
        }
        TuiKit.GuardAsync(async () =>
        {
            var models = await PersonaSession.ListJudgeModelsAsync(Saved);
            var items = models.Models.Select(m => $"{m.Id}   {ServerModels.Size(m)}").Prepend("(the largest" + (models.Largest is { } l ? $": {l.Id})" : ")")).ToList();
            if (TuiKit.Choose("The judge model", items, help: models.Info) is { } k)
            {
                Saved.JudgeModel = k == 0 ? "" : models.Models[k - 1].Id;
            }
            AppSettings.Current.Save();
            Render();
        });
    }

    private void ChooseRunOn()
    {
        var servers = RemoteServers.All;
        var items = servers.Select(s => $"{s.Label}  ·  {s.Settings.Url}").Prepend("This computer").ToList();
        if (TuiKit.Choose("Run Profile, Measure, Bake and Flag on", items) is { } i)
        {
            Saved.RunOn = i == 0 ? "" : servers[i - 1].Settings.Id;
            AppSettings.Current.Save();
            Render();
        }
    }

    // ── actions ─────────────────────────────────────────────────────────────

    private async Task<bool> RunAsync(List<string> arguments, string what, bool needsSpec, string? fetchInto = null)
    {
        if (Saved.Model.Length == 0)
        {
            TuiKit.Info(what, "Choose the model first (Model…).");
            return false;
        }
        if (needsSpec && (_editor.Path is null || _editor.IsDirty) && !Save(_editor.Path))
        {
            return false;
        }
        _output.Text = "";
        var (judge, key) = Judge();
        Record(edited: false, what: arguments[0]);
        if (Saved.RunOn.Length > 0 && RemoteServers.Find(Saved.RunOn) is { } server && PersonaCommands.RemoteCommands.Contains(arguments[0]))
        {
            return await Session.RunRemoteAsync(server, arguments, Saved.Model, _editor.Path, null, judge, key,
                fetchInto ?? Saved.ProfilesFolderOrDefault, what, Saved.KeepRemoteRuns) is not null;
        }
        return await Session.RunLocalAsync(arguments, key, what) is 0 or 1;
    }

    private async Task ProfileAsync()
    {
        string folder = Saved.ProfilesFolderOrDefault;
        Directory.CreateDirectory(folder);
        string output = PersonaCommands.ProfileFile(folder, Saved.Model);
        if (await RunAsync(PersonaCommands.Profile(Saved.Model, output, Judge().Choice, Saved.Quick), "Profile", needsSpec: false, fetchInto: folder))
        {
            _profile = LoadProfile(output) ?? _profile;
            Saved.Profile = _profile?.Path ?? Saved.Profile;
            Saved.Mode = PersonaPageMode.Measured;
            AppSettings.Current.Save();
            Render();
        }
    }

    private async Task MeasureAsync()
    {
        if ((_editor.Path is null || _editor.IsDirty) && !Save(_editor.Path))
        {
            return;
        }
        string save = PersonaCommands.MeasureFile(_editor.Path!, _editor.Spec.Name, Saved.Model);
        Directory.CreateDirectory(Path.GetDirectoryName(save)!);
        if (await RunAsync(PersonaCommands.Measure(Saved.Model, _editor.Path!, Judge().Choice, save), "Measure", needsSpec: true, fetchInto: Path.GetDirectoryName(save)))
        {
            LoadMeasure();
            Render();
        }
    }

    private async Task BakeAsync()
    {
        if ((_editor.Path is null || _editor.IsDirty) && !Save(_editor.Path))
        {
            return;
        }
        string output = PersonaCommands.BakeFile(_editor.Path!, _editor.Spec.Name, Saved.Model);
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        await RunAsync(PersonaCommands.Bake(Saved.Model, _editor.Path!, output), "Bake", needsSpec: true, fetchInto: Path.GetDirectoryName(output));
    }
}
