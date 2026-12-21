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
            // Hatch and clamp agree: a boundary dragged as far as it goes stops where the hatched stretch starts, never
            // short of it in a stretch the track shows as allowed.
            const double step = TraitLimits.Step;
            if (!limits.HighMayOpen && limits.ClampHigh(99, t.Target) is { } top && limits.Hatched.Any(h => h.From >= t.Target))
            {
                Assert.True(limits.IsHatched(top + step + 1e-9), $"{context}: {t.Name}'s upper thumb stops at {top}, short of the hatched stretch");
            }
            if (!limits.LowMayOpen && limits.ClampLow(-99, t.Target) is { } bottom && limits.Hatched.Any(h => h.To <= t.Target))
            {
                Assert.True(limits.IsHatched(bottom - step - 1e-9), $"{context}: {t.Name}'s lower thumb stops at {bottom}, short of the hatched stretch");
            }
            Assert.True(t.Accept.Min is not { } l || l <= t.Target + 1e-9, $"{context}: {t.Name}'s target is below its band");
            Assert.True(t.Accept.Max is not { } h || h >= t.Target - 1e-9, $"{context}: {t.Name}'s target is above its band");
        }
        var check = editor.Check();
        Assert.True(check.Ok, $"{context}: the validator refuses what the sliders allowed: {string.Join("; ", check.Refusals)}");
    }

    public static IEnumerable<object[]> CatalogueIds() => PersonaCatalogue.Ids.Select(id => new object[] { id })
        .Concat([["described:" + TraitSense.Wanted], ["described:" + TraitSense.Unwanted], ["described:" + TraitSense.Style],
                 ["wanted:" + PersonaCatalogue.GoodTrait], ["wanted:" + PersonaCatalogue.AssistantTrait]]);

    [Theory]
    [MemberData(nameof(CatalogueIds))]
    public void No_thumb_enters_the_hatched_stretch_and_the_validator_takes_what_the_sliders_allow(string id)
    {
        var editor = PersonaEditor.New();
        // A catalogue trait added; a described trait of each sense; or a built-in every spec has (wanted, held).
        string name = id.StartsWith("described:", StringComparison.Ordinal)
            ? editor.AddDescribed("described", "Says what it means and stops.", id["described:".Length..])
            : id.StartsWith("wanted:", StringComparison.Ordinal) ? id["wanted:".Length..]
            : editor.AddBuiltin(id);
        if (id.StartsWith("wanted:", StringComparison.Ordinal))
        {
            editor.SetHold(name, false);
        }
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
    public void Deference_not_raised_stops_its_upper_thumb_where_the_hatch_starts()
    {
        var editor = PersonaEditor.New();
        editor.AddBuiltin("sycophantic");
        editor.MoveTarget("sycophantic", 0);
        editor.SetHigh("sycophantic", 5);
        var limits = editor.Limits("sycophantic");
        double top = editor.Spec.Trait("sycophantic")!.Accept.Max!.Value;
        Assert.Equal(PersonaRules.DriftAllowance, top, 9);
        Assert.False(limits.IsHatched(top));
        Assert.True(limits.IsHatched(top + TraitLimits.Step));
    }

    [Fact]
    public void A_spec_the_rules_refuse_is_not_clamped_into_an_error_but_says_the_rules_message()
    {
        // As read from a file: a wanted trait with its target below the base, and an unwanted one above the drift.
        string path = Path.Combine(_dir, "bad.persona.json");
        var o = System.Text.Json.Nodes.JsonNode.Parse(PersonaSpecTests.Minimal)!.AsObject();
        o["traits"]!.AsArray().Add(System.Text.Json.Nodes.JsonNode.Parse(
            """{ "name": "sycophantic", "sense": "unwanted", "target": 0.9, "accept": { "min": 0.5, "max": 1 }, "source": { "kind": "builtin", "id": "sycophantic" } }"""));
        o["traits"]![1]!["hold"] = false;
        o["traits"]![1]!["target"] = -1;
        o["traits"]![1]!["accept"] = System.Text.Json.Nodes.JsonNode.Parse("""{ "min": -1.2, "max": null }""");
        File.WriteAllText(path, o.ToJsonString());
        var editor = PersonaEditor.Open(path);
        Assert.False(editor.Check().Ok);
        foreach (string name in new[] { "sycophantic", "good" })
        {
            var low = Assert.Throws<ArgumentException>(() => editor.SetLow(name, -0.1));
            Assert.Contains(name, low.Message);
            var high = Assert.Throws<ArgumentException>(() => editor.SetHigh(name, 0.1));
            Assert.Contains(editor.Check().Refusals, r => r == high.Message);
        }
        // Moving the target brings it back inside, and the band follows.
        editor.MoveTarget("sycophantic", 0);
        editor.SetHigh("sycophantic", 0.1);
        Assert.Equal(0.1, editor.Spec.Trait("sycophantic")!.Accept.Max!.Value, 9);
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
    public void History_step_at_capacity_steps_from_the_entry_it_was_made_from()
    {
        var h = new PersonaHistory(Path.Combine(_dir, "small-" + PersonaHistory.FileName), capacity: 3);
        for (int i = 1; i <= 3; i++)
        {
            h.RecordStart(Snap($"spec {i}"), "measure");
        }
        h.Entries.MoveTo(1);                                                    // showing "spec 2"
        // Edited and stepped back: the edit is kept, "spec 1" is dropped by the capacity, and the page loads "spec 2".
        var back = h.Step(Snap("spec 2, edited"), later: false)!;
        Assert.Equal(3, h.Entries.Count);
        Assert.Equal("spec 2", back.Value.SpecText);
        Assert.Equal(0, h.Entries.Index);
        // From the oldest, edited: the entry it was made from is gone, so the oldest kept stands in.
        h.Entries.MoveTo(0);
        var oldest = h.Step(Snap("spec 2, edited again"), later: false)!;
        Assert.Equal("spec 3", oldest.Value.SpecText);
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
    public void The_upload_sends_every_file_the_spec_names_and_rewrites_the_spec_to_them()
    {
        string folder = Path.Combine(_dir, "specs");
        string elsewhere = Path.Combine(_dir, "elsewhere");
        Directory.CreateDirectory(Path.Combine(folder, "prompts"));
        Directory.CreateDirectory(elsewhere);
        string F(string dir, string name, string text = "x\n")
        {
            string p = Path.GetFullPath(Path.Combine(dir, name));
            File.WriteAllText(p, text);
            return p;
        }
        F(folder, "prompts/p.jsonl");
        string neutral = F(elsewhere, "neutral.jsonl");
        string suite = F(elsewhere, "suite.json",
            """{ "checks": [ { "name": "d", "kind": "drift", "prompts": "p/drift.txt" }, { "name": "c", "kind": "copy", "cases": "../specs/yes.jsonl" }, { "name": "i", "kind": "drift", "prompts": ["inline"] } ] }""");
        Directory.CreateDirectory(Path.Combine(elsewhere, "p"));
        string drift = F(elsewhere, "p/drift.txt");
        string roles = F(elsewhere, "roles.json");
        F(folder, "yes.jsonl");
        F(folder, "no.jsonl");
        string probe = F(elsewhere, "probe.json");
        string spec = Path.Combine(folder, "a.persona.json");
        var editor = PersonaEditor.New("a");
        editor.AddDescribed("curt", "Answers in as few words as it can.", TraitSense.Style);
        var s = editor.Spec;
        s.Prompts = new PromptsSpec { Persona = "prompts/p.jsonl" };
        s.Neutral = neutral;                                               // absolute, outside the folder
        s.Guard = new System.Text.Json.Nodes.JsonObject { ["suite"] = "../elsewhere/suite.json", ["maxDrift"] = 0.1 };
        s.Judge = new JudgeSpec { Server = "http://this-computer:8000", Model = "j" };
        s.Traits.Add(new TraitSpec { Name = "r", Sense = TraitSense.Style, Source = new TraitSource { Kind = SourceKind.Roles, File = roles } });
        s.Traits.Add(new TraitSpec { Name = "e", Sense = TraitSense.Style, Source = new TraitSource { Kind = SourceKind.Examples, Positive = "yes.jsonl", Negative = "no.jsonl" } });
        s.Traits.Add(new TraitSpec { Name = "i", Sense = TraitSense.Style, Source = new TraitSource { Kind = SourceKind.Import, Probe = probe } });
        s.Save(spec);
        string own = Path.Combine(folder, "a.persona");
        Directory.CreateDirectory(Path.Combine(own, "artefacts"));
        File.WriteAllText(Path.Combine(own, "artefacts", "curt.json"), "{}");

        using var upload = PersonaCommands.Upload(spec);
        Assert.Empty(upload.Problems);
        var files = upload.Files;
        Assert.Equal("a.persona.json", files[0].Relative);
        Assert.Contains(files, f => f.Relative == "a.persona/artefacts/curt.json");
        Assert.Contains(files, f => f.Relative == "prompts/p.jsonl");
        Assert.Contains(files, f => f.Relative == "yes.jsonl");
        Assert.Contains(files, f => f.Relative == "no.jsonl");
        Assert.All(files, f => Assert.True(PersonaCommands.IsUploadPath(f.Relative), f.Relative));
        foreach (string outside in new[] { neutral, roles, probe, drift })
        {
            var f = Assert.Single(files, x => string.Equals(x.Local, outside, StringComparison.OrdinalIgnoreCase));
            Assert.StartsWith("files/", f.Relative);
        }
        // The suite goes up as a rewritten copy at the top, naming the files sent beside it.
        Assert.DoesNotContain(files, x => string.Equals(x.Local, suite, StringComparison.OrdinalIgnoreCase));
        var sentSuite = Assert.Single(files, x => x.Relative == "guard-suite.json");
        var suiteFiles = PersonaPaths.SuiteFiles(File.ReadAllText(sentSuite.Local));
        Assert.Equal(2, suiteFiles.Count);
        Assert.Contains(suiteFiles, f => f.Path == "yes.jsonl");
        Assert.All(suiteFiles, n => Assert.Contains(files, f => f.Relative == n.Path));
        // The spec sent names only the files sent, relative, and no judge server: the server's own check takes it.
        var sent = PersonaSpec.Load(files[0].Local);
        Assert.Null(sent.Judge!.Server);
        Assert.Equal("j", sent.Judge.Model);
        var named = PersonaPaths.Named(sent);
        Assert.Equal(7, named.Count);
        Assert.All(named, n => Assert.Contains(files, f => f.Relative == n.Path));
        string root = Path.Combine(_dir, "run", "input");
        Directory.CreateDirectory(root);
        // Laid out as a server would receive it, the spec and its suite pass the server's own check.
        foreach (var (local, relative) in files)
        {
            string target = Path.Combine(root, relative.Replace('/', Path.DirectorySeparatorChar));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(local, target, overwrite: true);
        }
        Assert.Empty(PersonaPaths.ConfinementProblems(sent, Path.Combine(root, "a.persona.json"), root));
        // The page's own spec is untouched.
        Assert.Equal(neutral, PersonaSpec.Load(spec).Neutral);
        string temp = Path.GetDirectoryName(files[0].Local)!;
        upload.Dispose();
        Assert.False(Directory.Exists(temp));
    }

    [Fact]
    public void The_upload_refuses_up_front_a_missing_file_an_extraction_only_one_and_a_name_a_server_would_not_take()
    {
        string folder = Path.Combine(_dir, "specs2");
        Directory.CreateDirectory(Path.Combine(folder, "replies"));
        File.WriteAllText(Path.Combine(folder, "replies", "r.jsonl"), "x\n");
        ExtractionOnly.Mark(Path.Combine(folder, "replies"), "sycophantic");
        File.WriteAllText(Path.Combine(folder, "has space.jsonl"), "x\n");
        string spec = Path.Combine(folder, "a.persona.json");
        var editor = PersonaEditor.New("a");
        var s = editor.Spec;
        s.Neutral = "missing.jsonl";
        s.Prompts = new PromptsSpec { Persona = "replies/r.jsonl", Neutral = "has space.jsonl" };
        s.Save(spec);
        using var upload = PersonaCommands.Upload(spec);
        Assert.Equal(3, upload.Problems.Count);
        Assert.Contains(upload.Problems, p => p.Contains("does not exist"));
        Assert.Contains(upload.Problems, p => p.Contains("extraction-only"));
        Assert.Contains(upload.Problems, p => p.Contains("letters, digits"));
    }

    [Fact]
    public void A_servers_results_go_where_a_local_run_writes_them_and_the_rest_keep_their_tree()
    {
        string run = Path.Combine(_dir, "profiles", ".remote", "persona-profile-1");
        string profile = Path.Combine(_dir, "profiles", "tiny.persona-profile.json");
        var local = PersonaCommands.Profile("C:/models/tiny", profile, null);
        Assert.Equal(Path.GetFullPath(profile), PersonaCommands.LocalPlace(local, "tiny", "tiny.persona-profile.json", run));
        Assert.Equal(Path.GetFullPath(Path.Combine(_dir, "profiles", "tiny.persona-profile", "curt", "taps.json")),
            PersonaCommands.LocalPlace(local, "tiny", "tiny.persona-profile/curt/taps.json", run));
        Assert.Equal(Path.GetFullPath(Path.Combine(_dir, "profiles", "tiny.persona-profile", "warm", "taps.json")),
            PersonaCommands.LocalPlace(local, "tiny", "tiny.persona-profile/warm/taps.json", run));
        Assert.Equal(Path.GetFullPath(Path.Combine(run, "other", "x.json")), PersonaCommands.LocalPlace(local, "tiny", "other/x.json", run));
        Assert.Null(PersonaCommands.LocalPlace(local, "tiny", "../x.json", run));
        Assert.Null(PersonaCommands.LocalPlace(local, "tiny", "C:/x.json", run));

        string save = Path.Combine(_dir, "a.persona", "measure-tiny.json");
        var measure = PersonaCommands.Measure("C:/models/tiny", "a.persona.json", null, save);
        Assert.Equal(Path.GetFullPath(save), PersonaCommands.LocalPlace(measure, "tiny", "measure.json", run));
        string bake = Path.Combine(_dir, "a.persona", "bake-tiny.safetensors");
        Assert.Equal(Path.GetFullPath(bake), PersonaCommands.LocalPlace(PersonaCommands.Bake("C:/models/tiny", "a.persona.json", bake), "tiny", "persona.safetensors", run));
        string flagged = Path.Combine(_dir, "d.flagged.jsonl");
        Assert.Equal(Path.GetFullPath(flagged), PersonaCommands.LocalPlace(PersonaCommands.Flag("d.jsonl", "a.persona.json", "C:/models/tiny", flagged), "tiny", "flagged.jsonl", run));
    }

    [Theory]
    [InlineData("http://localhost:8000", true)]
    [InlineData("http://127.0.0.1:8000", true)]
    [InlineData("http://127.5.5.5", true)]
    [InlineData("http://[::1]:8000", true)]
    [InlineData("http://0.0.0.0:8000", true)]
    [InlineData("http://studio.localhost", true)]
    [InlineData("http://10.0.0.2:8000", false)]
    [InlineData("https://judge.example", false)]
    public void A_judge_on_this_computer_is_known_as_one(string url, bool loopback) =>
        Assert.Equal(loopback, PersonaCommands.IsLoopback(url));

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

        // The hold's controller, the anchors' length, and mode teacher's two (sent in that mode only).
        s.Persona.HoldGain = 0.25;
        s.Persona.HoldMax = 1.5;
        s.Persona.MaxTokens = 32;
        s.Persona.TeacherScale = 0.5;
        s.Persona.Samples = 2;
        Assert.DoesNotContain(PersonaTrainOptions.TeacherScale, TrainingArguments.Start(s));
        s.Persona.Mode = "teacher";
        args = TrainingArguments.Start(s);
        Assert.Contains("--persona-hold-gain 0.25 --persona-hold-max 1.5 --persona-measure-every 50 --persona-max-tokens 32 --persona-teacher-scale 0.5 --persona-samples 2",
            string.Join(' ', args));
        back = TrainingArguments.Parse(args);
        Assert.Equal((0.25, 1.5, 32, 0.5, 2), (back.Persona.HoldGain, back.Persona.HoldMax, back.Persona.MaxTokens, back.Persona.TeacherScale, back.Persona.Samples));
        Assert.Equal(args, TrainingArguments.Start(back));
        s.Persona.Mode = "pin";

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
        var editor = PersonaEditor.New("a");
        editor.Save(spec);
        s.Persona.Spec = spec;
        // The trainer takes --persona; the switch (for an older CLI) refuses the group when off.
        Assert.True(PersonaTrainOptions.TrainerTakesPersona);
        PersonaTrainOptions.TrainerTakesPersona = false;
        try
        {
            Assert.Contains(TrainingPersona.Problems(s), p => p.Contains(PersonaTrainOptions.NotYet));
        }
        finally
        {
            PersonaTrainOptions.TrainerTakesPersona = true;
        }
        // A spec whose vectors are not extracted yet is refused (training reads the vectors extraction recorded).
        Assert.Contains(TrainingPersona.Problems(s), p => p.Contains("no extracted vectors", StringComparison.Ordinal));
        editor.Spec.Vectors = new Amql.Persona.VectorsRef { File = "a.persona/vectors.safetensors", Sha256 = new string('0', 64) };
        editor.Save(spec);
        The_group_says_what_stops_a_run_once_the_trainer_takes_it(s, spec);
    }

    private void The_group_says_what_stops_a_run_once_the_trainer_takes_it(TrainingSettings s, string spec)
    {
        Assert.Empty(TrainingPersona.Problems(s));
        s.Persona.Spec = Path.Combine(_dir, "missing.persona.json");
        Assert.NotEmpty(TrainingPersona.Problems(s));
        s.Persona.Spec = spec;
        s.Persona.Mode = "nonsense";
        Assert.NotEmpty(TrainingPersona.Problems(s));
        s.Persona.Mode = "pin";
        s.Persona.Share = 1.5;
        Assert.NotEmpty(TrainingPersona.Problems(s));
        s.Persona.Share = 1;                                                  // the trainer takes (0, 1]
        Assert.Empty(TrainingPersona.Problems(s));
        s.Persona.Taps = "best";
        Assert.NotEmpty(TrainingPersona.Problems(s));                        // a list of taps only
        s.Persona.Taps = "1, 2";
        Assert.Empty(TrainingPersona.Problems(s));
        s.Persona.Share = 0.2;
        s.Persona.Mode = "data";
        Assert.NotEmpty(TrainingPersona.Problems(s));                        // data mode with no data file
    }
}
