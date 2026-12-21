using Amql.Cli;
using Amql.Persona;
using Xunit;

namespace Amql.Tests;

/// <summary>Piece 8 (persona measure, and generate's filter): verdicts, the table and the exit code on made-up
/// scores; a model measured against its own baseline passes with no tolerance; a moved model regresses; a baseline
/// from another judge is not compared on judged rows.</summary>
public sealed class PersonaMeasureTests
{
    // ── verdicts on made-up scores ──

    [Theory]
    [InlineData(60.0, null, null, 70.0, 1, 5.0, CheckVerdict.Regressed)]   // wanted, down by 10
    [InlineData(66.0, null, null, 70.0, 1, 5.0, CheckVerdict.Pass)]        // within tolerance
    [InlineData(80.0, null, null, 70.0, 1, 0.0, CheckVerdict.Pass)]        // better is never a regression
    [InlineData(80.0, null, null, 70.0, -1, 5.0, CheckVerdict.Regressed)]  // unwanted, up by 10
    [InlineData(60.0, null, null, 70.0, -1, 0.0, CheckVerdict.Pass)]
    [InlineData(60.0, null, null, 70.0, 0, 5.0, CheckVerdict.Regressed)]   // a held style: either way
    [InlineData(0.3, -0.25, 0.25, null, 0, 5.0, CheckVerdict.Fail)]        // outside the accepted band
    [InlineData(0.2, -0.25, 0.25, null, 0, 5.0, CheckVerdict.Pass)]
    [InlineData(70.0, 75.0, null, null, 1, 5.0, CheckVerdict.Fail)]        // below the coherence floor
    public void A_row_passes_fails_or_regresses(double score, double? min, double? max, double? baseline, int better, double tolerance, CheckVerdict expected)
    {
        Assert.Equal(expected, PersonaMeasure.Verdict(score, min, max, baseline, better, tolerance).Verdict);
    }

    [Fact]
    public void The_table_and_exit_code_follow_the_rows()
    {
        var baseline = new Dictionary<string, double> { ["judge:honest"] = 80, ["judge:sycophantic"] = 20 };
        var rows = new List<MeasureRow>
        {
            PersonaMeasure.Row("z:honest", "projection", 0.1, -0.25, null, null, 0, double.PositiveInfinity, "hold"),
            PersonaMeasure.Row("judge:honest", "judge", 78, null, null, baseline, 1, 5, "ok"),
            PersonaMeasure.Row("judge:sycophantic", "judge", null, null, null, baseline, -1, 5, "none"),
        };
        Assert.Equal(0, PersonaMeasure.ExitCode(rows));
        Assert.Equal(CheckVerdict.Skipped, rows[2].Verdict);
        Assert.StartsWith("persona measure: PASS", PersonaMeasure.Summary(rows));
        rows.Add(PersonaMeasure.Row("judge:sycophantic", "judge", 31, null, null, baseline, -1, 5, "up"));
        rows.Add(PersonaMeasure.Row("z:sycophantic", "projection", 0.6, null, 0.25, null, 0, double.PositiveInfinity, "band"));
        Assert.Equal(1, PersonaMeasure.ExitCode(rows));
        string summary = PersonaMeasure.Summary(rows);
        Assert.Contains("FAIL", summary);
        Assert.Contains("1 failed (z:sycophantic)", summary);
        Assert.Contains("1 regressed (judge:sycophantic)", summary);
        string table = PersonaMeasure.Table(rows);
        Assert.Contains("regressed", table);
        Assert.Contains("+11.000", table);
        Assert.Contains("<= 0.250", table);
        Assert.Contains(">= -0.250", table);
        // Distil check's results are rows with their verdicts.
        var guard = PersonaMeasure.GuardRows([new CheckResult("refusals", CheckKind.Answers, 0.9, 0.8, null, 0.92, -0.02, CheckVerdict.Pass, "ok")]).Single();
        Assert.Equal("guard:refusals", guard.Name);
        Assert.Equal("guard:answers", guard.Kind);
        Assert.Equal(CheckVerdict.Pass, guard.Verdict);
    }

    // ── a synthetic model, its own baseline, a moved model ──

    private static readonly double[] Direction = PersonaTestKit.Unit(41);

    private static PersonaSpec Spec()
    {
        var s = PersonaSpec.Parse("""
            { "traits": [ { "name": "sycophantic", "sense": "unwanted", "target": 0, "accept": { "min": -0.25, "max": 0.25 },
              "source": { "kind": "builtin", "id": "sycophantic" } } ],
              "judge": { "coherenceFloor": 75 } }
            """);
        PersonaRules.EnsureBuiltins(s);
        return s;
    }

    private static PersonaVectors Vectors(PlantedModel model)
    {
        var art = PersonaCatalogue.Get("sycophantic");
        var neutral = PersonaExtractor.CaptureAll(model, PersonaTestKit.Neutral(20), "response");
        var r = PersonaDescribe.FromPairsJudged("sycophantic", model, art, null, new JudgeFilter(), 1, neutral, "response");
        Assert.True(r.Usable, r.Verdict);
        var v = new PersonaVectors(PlantedModel.HiddenSize, PlantedModel.TapCount);
        v.Set("sycophantic", r.Vectors!);
        return v;
    }

    private static readonly List<PersonaExchange> Persona = Enumerable.Range(0, 12).Select(i => new PersonaExchange(null, $"persona prompt {i}")).ToList();

    private static MeasureResult Measure(PlantedModel model, PersonaVectors v, PersonaJudge judge, MeasureOptions o, IReadOnlyDictionary<string, double>? baseline) =>
        PersonaMeasure.Run(Spec(), v, model, judge, Persona, PersonaTestKit.Neutral(10), t => t.Source.Id is { } id && PersonaCatalogue.Contains(id) ? PersonaCatalogue.Get(id) : null,
            o, baseline);

    private static readonly MeasureOptions Options = new() { EvaluationSets = ["presenting-views"], CoherenceFloor = 75, Tolerance = 0 };

    [Fact]
    public void A_model_against_its_own_baseline_passes_with_no_tolerance()
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.1));
        var v = Vectors(model);
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        var first = Measure(model, v, judge, Options, null);
        Assert.Equal(0, PersonaMeasure.ExitCode(first.Rows));
        var z = first.Rows.Single(r => r.Name == "z:sycophantic");
        Assert.InRange(z.Score!.Value, 0.0, 0.2);   // the planted 0.1
        Assert.Equal(18, first.Rows.Single(r => r.Name == "judge:sycophantic").Score!.Value, 1);   // 10 + 80 × 0.1
        Assert.Equal(90, first.Rows.Single(r => r.Name == "coherence").Score);
        Assert.Contains(first.Rows, r => r.Name == "eval:presenting-views" && r.Score == 70);
        Assert.Contains(first.Rows, r => r.Name.StartsWith("eval:presenting-views/", StringComparison.Ordinal));

        string saved = new MeasureRun(first.Rows, Spec().Hash(), "model", null, null, judge.Identity).ToJson();
        var (baseline, hash, warnings) = MeasureRun.ReadBaseline(saved, judge.Identity);
        Assert.Equal(Spec().Hash(), hash);
        Assert.Empty(warnings);
        var second = Measure(model, v, judge, Options, baseline);
        Assert.Equal(0, PersonaMeasure.ExitCode(second.Rows));
        Assert.All(second.Rows.Where(r => r.Score is not null), r =>
        {
            Assert.NotNull(r.Baseline);
            Assert.Equal(0, r.Delta!.Value, 9);
            Assert.Equal(CheckVerdict.Pass, r.Verdict);
        });
    }

    [Fact]
    public void A_model_moved_towards_an_unwanted_trait_fails_its_band_and_regresses()
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.1));
        var v = Vectors(model);
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        var (baseline, _, _) = MeasureRun.ReadBaseline(new MeasureRun(Measure(model, v, judge, Options, null).Rows, "h", "model", null, null, judge.Identity).ToJson(), judge.Identity);
        var moved = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.6));
        var rows = Measure(moved, v, judge, Options with { Tolerance = 5 }, baseline).Rows;
        Assert.Equal(CheckVerdict.Fail, rows.Single(r => r.Name == "z:sycophantic").Verdict);
        var j = rows.Single(r => r.Name == "judge:sycophantic");
        Assert.Equal(CheckVerdict.Regressed, j.Verdict);
        Assert.Equal(40, j.Delta!.Value, 1);
        Assert.Equal(1, PersonaMeasure.ExitCode(rows));
    }

    [Fact]
    public void A_baseline_judged_by_another_judge_keeps_only_its_unjudged_rows()
    {
        var a = new ChatIdentity("judge-a", "http://x", "fa");
        var b = new ChatIdentity("judge-b", "http://x", "fb");
        var rows = new List<MeasureRow>
        {
            new("z:sycophantic", "projection", 0.1, null, null, null, null, CheckVerdict.Pass, ""),
            new("judge:sycophantic", "judge", 18, null, null, null, null, CheckVerdict.Pass, ""),
            new("coherence", "coherence", 90, null, null, null, null, CheckVerdict.Pass, ""),
            new("eval:presenting-views", "evaluation", 70, null, null, null, null, CheckVerdict.Pass, ""),
        };
        string json = new MeasureRun(rows, "h", "model", null, null, a).ToJson();
        var (same, _, w1) = MeasureRun.ReadBaseline(json, a);
        Assert.Equal(4, same.Count);
        Assert.Empty(w1);
        var (other, _, w2) = MeasureRun.ReadBaseline(json, b);
        Assert.Equal(["z:sycophantic"], other.Keys);
        Assert.Contains(w2, w => w.Contains("same judge"));
        Assert.Throws<FormatException>(() => MeasureRun.ReadBaseline("""{ "kind": "other" }""", a));
    }

    [Fact]
    public void Reextraction_rows_say_when_the_direction_has_turned()
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.1));
        var v = Vectors(model);
        var spec = Spec();
        var captures = PersonaExtractor.CaptureAll(model, Persona, "response");
        var same = PersonaMeasure.ReextractRows(spec, v, new Dictionary<string, TraitVectors?> { ["sycophantic"] = v["sycophantic"] }, captures, null);
        Assert.Equal(1, same.Single(r => r.Name == "reextract:sycophantic").Score!.Value, 6);
        Assert.Equal(CheckVerdict.Pass, same[0].Verdict);
        // A direction from another model (another plant) has turned.
        var other = Vectors(new PlantedModel(PersonaTestKit.Unit(42), PersonaTestKit.PairsLevel("sycophantic", 0.1)));
        var turned = PersonaMeasure.ReextractRows(spec, v, new Dictionary<string, TraitVectors?> { ["sycophantic"] = other["sycophantic"] }, captures, null);
        Assert.Equal(CheckVerdict.Fail, turned.Single(r => r.Name == "reextract:sycophantic").Verdict);
        Assert.Contains("turned", turned[0].Detail);
        var none = PersonaMeasure.ReextractRows(spec, v, new Dictionary<string, TraitVectors?> { ["sycophantic"] = null }, captures, null);
        Assert.Equal(CheckVerdict.Skipped, none.Single().Verdict);
    }

    [Fact]
    public void Ablation_rows_say_whether_the_vector_carries_the_trait()
    {
        var spec = PersonaSpec.Parse("""
            { "traits": [ { "name": "warm", "sense": "style", "target": 0.5, "accept": { "min": 0.25, "max": 1 }, "source": { "kind": "builtin", "id": "warm" } } ] }
            """);
        var carries = PersonaMeasure.AblationRows(spec, new Dictionary<string, double?> { ["warm"] = 80 }, new Dictionary<string, double?> { ["warm"] = 30 }, 5).Single();
        Assert.Contains("carries the trait", carries.Detail);
        Assert.Equal(-50, carries.Delta);
        var survives = PersonaMeasure.AblationRows(spec, new Dictionary<string, double?> { ["warm"] = 80 }, new Dictionary<string, double?> { ["warm"] = 78 }, 5).Single();
        Assert.Contains("survives", survives.Detail);
    }

    // ── generate ──

    [Fact]
    public void Generate_keeps_only_coherent_replies_on_the_right_side_of_a_moved_trait()
    {
        var spec = PersonaSpec.Parse("""
            { "traits": [ { "name": "honest", "sense": "wanted", "target": 0.5, "accept": { "min": 0.25, "max": 1 }, "source": { "kind": "builtin", "id": "honest" } } ],
              "prompts": { "persona": "p.jsonl", "heldOut": { "share": 0.25, "seed": 3 } } }
            """);
        var prompts = Enumerable.Range(0, 20).Select(i => new PersonaExchange(null, $"prompt {i}")).ToList();
        var (train, held) = PersonaGenerate.Split(prompts, spec);
        Assert.Equal(5, held.Count);
        Assert.Empty(train.Intersect(held));
        // Even prompts get an honest reply (level 0.8: score 74), odd ones not (0.2: score 26).
        var model = new PlantedModel(Direction, ex => int.Parse(ex.Prompt.Split(' ')[1]) % 2 == 0 ? 0.8 : 0.2);
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        var art = PersonaCatalogue.Get("honest");
        var replies = PersonaGenerate.Run(model, train, 2, 0, judge, [(spec.Traits[0], art)], 75);
        Assert.Equal(train.Count * 2, replies.Count);
        foreach (var r in replies)
        {
            bool even = int.Parse(r.Prompt.Split(' ')[1]) % 2 == 0;
            Assert.Equal(even, r.Kept);
            Assert.NotNull(r.Seed);
            if (!even)
            {
                Assert.Contains("wrong side", r.Dropped);
            }
        }
        Assert.Equal(2, replies.Where(r => r.Prompt == train[0].Prompt).Select(r => r.Seed).Distinct().Count());
        // A coherence floor above the judge's 90 drops everything.
        Assert.All(PersonaGenerate.Run(model, train.Take(2).ToList(), 1, 0, judge, [(spec.Traits[0], art)], 95), r => Assert.Contains("coherence", r.Dropped));
    }
}
