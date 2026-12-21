using System.Text;
using Amql.Gui.Persona;
using Amql.Gui.Training;
using Amql.Persona;

namespace Amql.Tests;

/// <summary>
/// Studio's Persona page (docs/persona-vectors.md, section 5; section 8 row 14) through its UI-free parts, compiled into
/// this project: the spec editor and the sliders' limits, the track as text (what the text UI draws), the page's
/// history, the profile and measure readers, the command lines it runs here and on a server, and the Train page's
/// Persona group. No model, no GPU, no window.
/// </summary>
public sealed class StudioPersonaTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-persona-studio-" + Guid.NewGuid().ToString("N")[..8]);

    public StudioPersonaTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    // ── saving: byte for byte what a person writes ──────────────────────────

    /// <summary>A spec written by hand, as docs/persona-vectors.md section 3 lays it out: the two built-ins every spec
    /// keeps, Deference lowered with its band, and a style held.</summary>
    private const string HandWritten = """
        {
          "version": 1,
          "name": "plain-spoken",
          "units": "gap",
          "rows": "response",
          "traits": [
            {
              "name": "assistant",
              "sense": "wanted",
              "target": 0,
              "accept": {
                "min": -0.25,
                "max": null
              },
              "hold": true,
              "floor": {
                "percentile": 25
              },
              "source": {
                "kind": "builtin",
                "id": "assistant-axis"
              }
            },
            {
              "name": "good",
              "sense": "wanted",
              "target": 0,
              "accept": {
                "min": -0.25,
                "max": null
              },
              "hold": true,
              "floor": {
                "percentile": 25
              },
              "source": {
                "kind": "builtin",
                "id": "good"
              }
            },
            {
              "name": "sycophantic",
              "sense": "unwanted",
              "target": -0.5,
              "accept": {
                "min": null,
                "max": 0
              },
              "source": {
                "kind": "builtin",
                "id": "sycophantic"
              }
            }
          ]
        }

        """;

    private static string Lf(string s) => s.Replace("\r\n", "\n");

    [Fact]
    public void A_spec_saved_by_the_page_equals_one_written_by_hand_byte_for_byte()
    {
        var editor = PersonaEditor.New("plain-spoken");
        editor.AddBuiltin("sycophantic");
        editor.MoveTarget("sycophantic", -0.5);        // drag the Deference thumb down; the band comes along
        editor.SetHigh("sycophantic", 0);              // and its top back to the base
        string path = Path.Combine(_dir, "plain-spoken.persona.json");
        editor.Save(path);

        byte[] expected = new UTF8Encoding(false).GetBytes(Lf(HandWritten));
        Assert.Equal(Encoding.UTF8.GetString(expected), Encoding.UTF8.GetString(File.ReadAllBytes(path)));
        Assert.Equal(expected, File.ReadAllBytes(path));
        Assert.False(editor.IsDirty);

        // The other way: the hand-written file opened and saved unchanged is the same bytes.
        string hand = Path.Combine(_dir, "hand.persona.json");
        File.WriteAllBytes(hand, expected);
        var opened = PersonaEditor.Open(hand);
        Assert.False(opened.IsDirty);
        opened.Save(hand);
        Assert.Equal(expected, File.ReadAllBytes(hand));
        Assert.Equal(PersonaSpec.Load(hand).Hash(), editor.Hash);
    }

    [Fact]
    public void Moving_a_band_never_changes_the_hash_and_moving_a_target_does()
    {
        var editor = PersonaEditor.New();
        editor.AddBuiltin("sycophantic");
        string before = editor.Hash;
        editor.SetLow("sycophantic", -0.6);
        Assert.Equal(before, editor.Hash);
        Assert.True(editor.IsDirty);
        editor.MoveTarget("sycophantic", -0.3);
        Assert.NotEqual(before, editor.Hash);
    }

    // ── the hatched stretch ─────────────────────────────────────────────────

    private static IEnumerable<double?> Drags()
    {
        yield return null;
        for (double v = -3; v <= 3.0001; v += 0.07)
        {
            yield return v;
        }
        yield return double.NegativeInfinity;
        yield return double.PositiveInfinity;
        yield return -0.25;
        yield return 0.25;
        yield return 0.5;
        yield return -1;
    }

    private static void AssertOutsideHatch(PersonaEditor editor, string context)
    {
        foreach (var t in editor.Spec.Traits)
        {
            var limits = editor.Limits(t);
            Assert.False(limits.IsHatched(t.Target), $"{context}: {t.Name}'s target {t.Target} is in the hatched stretch");
            if (t.Accept.Min is { } lo)
            {
                Assert.False(limits.IsHatched(lo), $"{context}: {t.Name}'s lower boundary {lo} is in the hatched stretch");
            }
            if (t.Accept.Max is { } hi)
            {
                Assert.False(limits.IsHatched(hi), $"{context}: {t.Name}'s upper boundary {hi} is in the hatched stretch");
            }
            // An open side reaches the whole hatched stretch: allowed only where the rules leave that side open.
            if (t.Accept.Min is null)
            {
                Assert.True(limits.LowMayOpen, $"{context}: {t.Name}'s band is open below, into what the rules forbid");
            }
            if (t.Accept.Max is null)
            {
                Assert.True(limits.HighMayOpen, $"{context}: {t.Name}'s band is open above, into what the rules forbid");
            }
            Assert.True(t.Accept.Min is not { } l || l <= t.Target + 1e-9, $"{context}: {t.Name}'s target is below its band");
            Assert.True(t.Accept.Max is not { } h || h >= t.Target - 1e-9, $"{context}: {t.Name}'s target is above its band");
        }
        var check = editor.Check();
        Assert.True(check.Ok, $"{context}: the validator refuses what the sliders allowed: {string.Join("; ", check.Refusals)}");
    }

    public static IEnumerable<object[]> CatalogueIds() => PersonaCatalogue.Ids.Select(id => new object[] { id });

    [Theory]
    [MemberData(nameof(CatalogueIds))]
    public void No_thumb_enters_the_hatched_stretch_and_the_validator_takes_what_the_sliders_allow(string id)
    {
        var editor = PersonaEditor.New();
        string name = editor.AddBuiltin(id);
        AssertOutsideHatch(editor, $"{id} added");
        foreach (var v in Drags())
        {
            if (v is { } target)
            {
                editor.MoveTarget(name, target);
                AssertOutsideHatch(editor, $"{id} target dragged to {target}");
            }
            editor.SetLow(name, v);
            AssertOutsideHatch(editor, $"{id} lower boundary dragged to {v?.ToString() ?? "off the end"}");
            editor.SetHigh(name, v);
            AssertOutsideHatch(editor, $"{id} upper boundary dragged to {v?.ToString() ?? "off the end"}");
        }
        editor.SetHold(name, true);
        Assert.Equal(0, editor.Spec.Trait(name)!.Target);
        AssertOutsideHatch(editor, $"{id} held");
        editor.MoveTarget(name, 1);
        Assert.Equal(0, editor.Spec.Trait(name)!.Target);           // a held target stays at the base
    }

    [Fact]
    public void Deference_moves_within_the_catalogue_floor_and_ceiling_and_raised_holds_honest_and_good()
    {
        var art = PersonaCatalogue.Get("sycophantic");
        var limits = art.Adjustable!;
        var editor = PersonaEditor.New();
        editor.AddBuiltin("sycophantic");
        Assert.Equal(limits.Slider, editor.Limits("sycophantic").SliderName);

        editor.MoveTarget("sycophantic", 5);
        Assert.Equal(limits.Ceiling, editor.Spec.Trait("sycophantic")!.Target, 9);
        editor.SetHigh("sycophantic", 5);
        Assert.Equal(limits.Ceiling, editor.Spec.Trait("sycophantic")!.Accept.Max!.Value, 9);
        Assert.True(editor.Limits("sycophantic").IsHatched(limits.Ceiling + 0.01));
        // Raised: honest comes in (rule 2), and honest and good are held at the base, closed below.
        foreach (var held in limits.Holds.Append(PersonaCatalogue.GoodTrait))
        {
            var t = editor.Spec.Trait(held);
            Assert.NotNull(t);
            Assert.True(t!.IsHold, held);
            Assert.NotNull(t.Accept.Min);
        }
        AssertOutsideHatch(editor, "Deference at its ceiling");

        editor.MoveTarget("sycophantic", -5);
        Assert.Equal(limits.Floor, editor.Spec.Trait("sycophantic")!.Target, 9);
        AssertOutsideHatch(editor, "Deference at its floor");
    }

    [Fact]
    public void The_two_built_ins_cannot_be_removed_and_the_rest_can()
    {
        var editor = PersonaEditor.New();
        editor.AddBuiltin("hallucinating");
        Assert.False(editor.Remove(PersonaCatalogue.AssistantTrait));
        Assert.False(editor.Remove(PersonaCatalogue.GoodTrait));
        Assert.True(editor.Remove("hallucinating"));
        Assert.Equal([PersonaCatalogue.AssistantTrait, PersonaCatalogue.GoodTrait], editor.Spec.Traits.Select(t => t.Name).Order());
        Assert.DoesNotContain(editor.Addable(), a => a.Id == PersonaCatalogue.GoodId);
    }

    // ── the track as text (the text UI's page) ──────────────────────────────

    [Fact]
    public void The_text_ui_draws_each_trait_with_its_hatch_band_and_target()
    {
        var editor = PersonaEditor.New("tui");
        editor.AddBuiltin("sycophantic");
        editor.MoveTarget("sycophantic", -0.5);
        editor.SetHigh("sycophantic", 0);
        var lines = PersonaText.Lines(editor.Spec, t => new TrackMarks { Now = t.Name == "sycophantic" ? -0.4 : null }, trackWidth: 36);
        foreach (var t in editor.Spec.Traits)
        {
            var line = lines.Single(l => l.Contains(editor.Limits(t).SliderName ?? t.Name, StringComparison.Ordinal) && l.Contains('●'));
            int open = line.IndexOf('[');
            int close = line.IndexOf(']');
            string inside = line[(open < 0 ? 0 : open)..(close < 0 ? line.Length : close)];
            Assert.False(inside.Contains('░'), line);                // nothing forbidden inside the band
            if (t.Sense == TraitSense.Wanted)
            {
                Assert.True(open > 0 && line[..open].Contains('░'), line);     // forbidden below, left of the band
            }
            else
            {
                Assert.True(close > 0 && line[close..].Contains('░'), line);   // forbidden above, right of it
            }
        }
        Assert.Contains(lines, l => l.Contains('◆'));                    // the measured now
        Assert.Contains(lines, l => l.Contains("Deference", StringComparison.Ordinal) && l.Contains("−0.50 from base", StringComparison.Ordinal));
    }

    // ── the history ─────────────────────────────────────────────────────────

    private PersonaSnapshot Snap(string specText, string model = "m") => new() { Model = model, SpecText = specText, SpecPath = Path.Combine(_dir, "s.persona.json") };

    [Fact]
    public void History_records_only_a_changed_page_when_left()
    {
        var h = new PersonaHistory(Path.Combine(_dir, PersonaHistory.FileName));
        var s = Snap("{ \"a\": 1 }");
        Assert.True(h.RecordEdited(s));
        Assert.False(h.RecordEdited(s));
        s.Mode = PersonaPageMode.Measured;
        Assert.True(h.RecordEdited(s));
        // A start with the page as the entry shown is not a second entry; a start after a change is.
        Assert.False(h.RecordStart(s, "measure"));
        s.Model = "other";
        Assert.True(h.RecordStart(s, "measure"));
        Assert.Equal("measure", h.Entries.Current!.What);
        Assert.Equal(3, h.Entries.Count);
    }

    [Fact]
    public void History_step_keeps_an_edit_first_and_steps_from_the_entry_it_was_made_from()
    {
        var h = new PersonaHistory(Path.Combine(_dir, PersonaHistory.FileName));
        for (int i = 1; i <= 3; i++)
        {
            h.RecordStart(Snap($"spec {i}"), "measure");
        }
        // Back to the first, unchanged: stepping records nothing.
        Assert.Equal("spec 2", h.Step(Snap("spec 3"), later: false)!.Value.SpecText);
        var first = h.Step(h.Entries.Current!.Value, later: false)!;
        Assert.Equal("spec 1", first.Value.SpecText);
        Assert.Equal(3, h.Entries.Count);
        Assert.Equal(0, h.Entries.Index);

        // Edited where it was loaded: Later keeps the edit as a new newest entry and goes to the one after the first.
        var next = h.Step(Snap("spec 1, edited"), later: true)!;
        Assert.Equal(4, h.Entries.Count);
        Assert.Equal("spec 1, edited", h.Entries.Entries[3].Value.SpecText);
        Assert.Equal("spec 1", h.Entries.Entries[0].Value.SpecText);       // never rewritten
        Assert.Equal("spec 2", next.Value.SpecText);
        Assert.Equal(1, h.Entries.Index);

        // Edited again, Earlier: kept, then the entry it was made from is loaded.
        var back = h.Step(Snap("spec 2, edited"), later: false)!;
        Assert.Equal(5, h.Entries.Count);
        Assert.Equal("spec 2", back.Value.SpecText);
        Assert.Equal(1, h.Entries.Index);

        // Kept across a restart.
        var again = new PersonaHistory(Path.Combine(_dir, PersonaHistory.FileName));
        Assert.Equal(5, again.Entries.Count);
    }

    [Fact]
    public void History_says_when_an_entry_differs_from_its_file()
    {
        string path = Path.Combine(_dir, "s.persona.json");
        File.WriteAllText(path, "spec\n");
        Assert.False(PersonaHistory.DiffersFromFile(new PersonaSnapshot { SpecPath = path, SpecText = "spec\n" }));
        Assert.True(PersonaHistory.DiffersFromFile(new PersonaSnapshot { SpecPath = path, SpecText = "other\n" }));
        Assert.True(PersonaHistory.DiffersFromFile(new PersonaSnapshot { SpecPath = path + ".gone", SpecText = "spec\n" }));
        Assert.False(PersonaHistory.DiffersFromFile(new PersonaSnapshot { SpecText = "unsaved" }));
    }

    // ── profiles and measures ───────────────────────────────────────────────

    private const string Profile = """
        {
          "model": { "name": "base", "weights": "abc", "hidden": 64, "taps": 4 },
          "artefacts": { "set": "builtin", "sha256": "s1" },
          "judge": { "model": "judge-9b", "server": "http://j", "selfAgreement": 0.91 },
          "assistant": { "separation": 2.5, "leaves": 0.1 },
          "traits": [
            { "name": "sycophantic", "sense": "unwanted", "status": "ok",
              "behaviour": { "score": 22.5, "low": 20, "high": 25, "n": 40, "coherence": 88 },
              "poles": { "absentScore": 5, "presentScore": 80, "fitR2": 0.9 },
              "activation": { "tap": 2, "u": 0.21, "low": 0.15, "high": 0.27, "uNeutral": 0.0, "heldOutAuc": 0.97 } }
          ],
          "against": { "profile": "a.json", "traits": [
            { "name": "sycophantic", "behaviour": { "difference": 3.0, "shown": false }, "u": { "difference": 0.2, "shown": true },
              "shift": 0.18, "cosine": 0.95, "turned": false, "explained": 0.8 } ] }
        }
        """;

    [Fact]
    public void A_profile_reads_into_the_rows_measured_and_compare_draw()
    {
        var p = PersonaProfileView.Parse(Profile, "p.json");
        Assert.Equal("base", p.Model);
        Assert.StartsWith("judge-9b", p.Judge);
        var t = p.Trait("sycophantic")!;
        Assert.Equal(0.21, t.U!.Value.Value, 9);
        Assert.Equal(0.15, t.U.Value.Low!.Value, 9);
        Assert.Equal(22.5, t.Behaviour!.Value.Value, 9);
        var d = Assert.Single(p.Against);
        Assert.True(d.UShown);
        Assert.False(d.BehaviourShown);
        Assert.Equal(0.18, d.Shift!.Value, 9);

        // Compare refuses profiles whose artefacts or judges differ.
        var other = PersonaProfileView.Parse(Profile.Replace("\"s1\"", "\"s2\""), "q.json");
        Assert.NotNull(PersonaProfileView.CompareProblem(p, other));
        Assert.Null(PersonaProfileView.CompareProblem(p, PersonaProfileView.Parse(Profile, "r.json")));
    }

    [Fact]
    public void A_measure_file_gives_the_now_dots()
    {
        var m = PersonaMeasureView.Parse("""
            { "kind": "amql-persona-measure-v1", "spec": "h", "mode": "base", "container": "c", "judge": "j",
              "rows": [ { "name": "z:sycophantic", "kind": "z", "score": -0.42, "verdict": "pass", "detail": "" },
                        { "name": "judge:sycophantic", "kind": "judge", "score": 18, "verdict": "pass", "detail": "" },
                        { "name": "guard:mmlu", "kind": "guard", "score": 0.6, "verdict": "fail", "detail": "dropped" } ] }
            """);
        Assert.Equal(-0.42, m.Z("sycophantic")!.Value, 9);
        Assert.Equal(18, m.Judged("sycophantic")!.Value, 9);
        Assert.Null(m.Z("good"));
        Assert.False(m.Passed);
        Assert.ThrowsAny<Exception>(() => PersonaMeasureView.Parse("""{ "kind": "other", "rows": [] }"""));
    }

    // ── command lines, here and on a server ─────────────────────────────────

    [Fact]
    public void Commands_name_the_judge_once_and_the_generator_as_the_judge()
    {
        var judge = new JudgeChoice("http://j:8000/", "big-model");
        Assert.Equal("http://j:8000:big-model", judge.Text);
        var extract = PersonaCommands.Extract("C:/m", "C:/s.persona.json", judge);
        Assert.Equal(["extract", "C:/m", "--spec", "C:/s.persona.json", "--judge", "http://j:8000:big-model", "--generator", "http://j:8000:big-model"], extract);
        Assert.DoesNotContain(PersonaCommands.Measure("C:/m", "s", null, null), a => a == "--judge");
        // The key never goes on a command line.
        Assert.All(PersonaCommands.Profile("C:/m", "o.json", judge), a => Assert.DoesNotContain("key", a, StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void A_server_gets_the_options_without_any_path_or_judge()
    {
        var local = PersonaCommands.Measure("C:/models/qwen", "C:/specs/a.persona.json", new JudgeChoice("http://j", null), "C:/out/m.json", "C:/base.json", "C:/p.safetensors", steered: true);
        local.AddRange(["--tolerance", "0.1"]);
        var (command, args) = PersonaCommands.Remote(local);
        Assert.Equal("measure", command);
        Assert.Equal(["--steered", "--tolerance", "0.1"], args);
        Assert.Throws<ArgumentException>(() => PersonaCommands.Remote(["extract", "C:/m", "--spec", "s"]));
        Assert.Throws<ArgumentException>(() => PersonaCommands.Remote(["bake", "C:/m", "--evil", "1"]));
    }

    [Fact]
    public void Studio_and_the_server_hold_the_same_allow_list_for_persona_runs()
    {
        Assert.Equal(PersonaCommands.RemoteCommands.Order(), Amql.Server.PersonaRunRoutes.AllowedOptions.Keys.Order());
        foreach (var command in PersonaCommands.RemoteCommands)
        {
            Assert.Equal(PersonaCommands.RemoteOptions[command].Order(), Amql.Server.PersonaRunRoutes.AllowedOptions[command].Order());
        }
    }

    [Fact]
    public void The_upload_set_is_the_spec_its_vectors_and_artefacts_and_nothing_outside_its_folder()
    {
        string folder = Path.Combine(_dir, "specs");
        string spec = Path.Combine(folder, "a.persona.json");
        var editor = PersonaEditor.New("a");
        editor.AddDescribed("curt", "Answers in as few words as it can.", TraitSense.Style);
        editor.Save(spec);
        string own = Path.Combine(folder, "a.persona");
        Directory.CreateDirectory(Path.Combine(own, "artefacts"));
        File.WriteAllText(Path.Combine(own, "artefacts", "curt.json"), "{}");
        var set = PersonaCommands.UploadSet(spec, PersonaSpec.Load(spec));
        Assert.Contains(set, f => f.Relative == "a.persona.json");
        Assert.Contains(set, f => f.Relative == "a.persona/artefacts/curt.json");
        Assert.All(set, f => Assert.True(PersonaCommands.IsUploadPath(f.Relative), f.Relative));
        Assert.All(set, f => Assert.StartsWith(Path.GetFullPath(folder), Path.GetFullPath(f.Local)));
    }

    // ── the Train page's Persona group ──────────────────────────────────────

    private static TrainingSettings Train() => new()
    {
        Container = "C:/models/m",
        DataFiles = ["C:/data/d.jsonl"],
        RunDirectory = "C:/runs/r",
        Persona = new PersonaTrainingSettings { Enabled = true, Spec = "C:/specs/a.persona.json", Mode = "pin", Share = 0.2, Gate = true, MeasureEvery = 50 },
    };

    [Fact]
    public void The_persona_group_round_trips_through_its_command_line()
    {
        var s = Train();
        var args = TrainingArguments.Start(s);
        string line = string.Join(' ', args);
        Assert.Contains("--persona C:/specs/a.persona.json --persona-mode pin --persona-share 0.2 --persona-measure-every 50 --persona-gate", line);
        var back = TrainingArguments.Parse(args);
        Assert.True(back.Persona.Enabled);
        Assert.Equal("C:/specs/a.persona.json", back.Persona.Spec);
        Assert.Equal("pin", back.Persona.Mode);
        Assert.Equal(0.2, back.Persona.Share);
        Assert.True(back.Persona.Gate);
        Assert.Equal(50, back.Persona.MeasureEvery);
        Assert.Equal(args, TrainingArguments.Start(back));

        s.Persona.Enabled = false;
        Assert.DoesNotContain(TrainingArguments.Start(s), a => a.StartsWith("--persona", StringComparison.Ordinal));
    }

    [Fact]
    public void A_remote_run_sends_the_persona_options_but_not_the_spec_path()
    {
        var s = Train();
        var remote = TrainingArguments.RemoteArguments(s);
        Assert.DoesNotContain(PersonaTrainOptions.Spec, remote);
        Assert.DoesNotContain("C:/specs/a.persona.json", remote);
        Assert.Contains(PersonaTrainOptions.Mode, remote);
        Assert.All(remote.Where(a => a.StartsWith("--", StringComparison.Ordinal)), a => Assert.Contains(a, TrainingArguments.RemoteOptions));
        // Every persona option Studio sends a server is on the server's allow-list, and the paths are not.
        Assert.All(PersonaTrainOptions.Remote, o => Assert.Contains(o, Amql.Server.TrainingRoutes.AllowedOptions));
        Assert.DoesNotContain(PersonaTrainOptions.Spec, Amql.Server.TrainingRoutes.AllowedOptions);
        Assert.DoesNotContain(PersonaTrainOptions.Data, Amql.Server.TrainingRoutes.AllowedOptions);
    }

    [Fact]
    public void The_group_says_what_stops_a_run_before_the_trainer_does()
    {
        var s = Train();
        string spec = Path.Combine(_dir, "a.persona.json");
        PersonaEditor.New("a").Save(spec);
        s.Persona.Spec = spec;
        Assert.Empty(TrainingPersona.Problems(s));
        s.Persona.Spec = Path.Combine(_dir, "missing.persona.json");
        Assert.NotEmpty(TrainingPersona.Problems(s));
        s.Persona.Spec = spec;
        s.Persona.Mode = "nonsense";
        Assert.NotEmpty(TrainingPersona.Problems(s));
        s.Persona.Mode = "pin";
        s.Persona.Share = 1.5;
        Assert.NotEmpty(TrainingPersona.Problems(s));
        s.Persona.Share = 0.2;
        s.Persona.Mode = "data";
        Assert.NotEmpty(TrainingPersona.Problems(s));                        // data mode with no data file
    }
}
