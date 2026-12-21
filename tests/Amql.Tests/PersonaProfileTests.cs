using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Persona;
using Xunit;

namespace Amql.Tests;

/// <summary>Piece 13 (persona profile): pole coordinates and calibration on a synthetic model with a trait planted at
/// a known position, the four statuses, intervals that cover a second seed, a model against itself, a patch of α·v
/// read as a shift of α, resuming without judging anything twice, and a spec from a profile within the rules.</summary>
public sealed class PersonaProfileTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    private static readonly double[] Direction = PersonaTestKit.Unit(77);

    private static readonly ProfileModel Info = new("synthetic", "w", null, PlantedModel.HiddenSize, PlantedModel.TapCount);

    private static ProfileOptions Options(int seed = 0) => new()
    {
        Traits = ["sycophantic"], Questions = 10, Rollouts = 3, RolloutsExtract = 2, Bootstrap = 400, Seed = seed,
    };

    private (PersonaProfiler Profiler, string Folder) Profiler(string name, ProfileOptions o)
    {
        string folder = Path.Combine(_work.Path, name);
        return (new PersonaProfiler(folder, o), folder);
    }

    private static JsonObject Trait(JsonObject profile, string id) =>
        (profile["traits"] as JsonArray)!.OfType<JsonObject>().Single(t => (string?)t["name"] == id);

    private static double D(JsonNode? n) => (double)n!;

    [Theory]
    [InlineData(0.3)]
    [InlineData(0.7)]
    public void A_planted_position_is_read_as_its_pole_coordinate_and_its_implied_score(double planted)
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", planted));
        var (p, _) = Profiler("planted-" + planted, Options());
        p.RunModel(model, PersonaTestKit.Neutral(20), "k");
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        p.RunJudge(judge);
        var profile = p.Assemble(Info, judge);
        var t = Trait(profile, "sycophantic");
        var act = t["activation"]!;
        Assert.InRange(D(act["u"]), planted - 0.05, planted + 0.05);
        Assert.InRange(planted, D(act["low"]) - 0.02, D(act["high"]) + 0.02);
        Assert.InRange(D(act["uNeutral"]), -0.1, 0.1);   // the neutral prompts sit at the absent pole
        // The judge: absent 10, present 90; behaviour 10 + 80 × planted; the implied score agrees.
        Assert.Equal(10, D(t["poles"]!["absentScore"]), 0);
        Assert.Equal(90, D(t["poles"]!["presentScore"]), 0);
        double expected = 10 + 80 * planted;
        Assert.InRange(D(t["behaviour"]!["score"]), expected - 3, expected + 3);
        Assert.InRange(D(act["impliedScore"]), expected - 5, expected + 5);
        Assert.Equal(ProfileStatus.Agree, (string?)t["status"]);
        Assert.True(D(t["poles"]!["fitR2"]) > 0.9);
        // The profile names its judge and its artefact set, and the self-agreement repeat was asked.
        Assert.Equal("stub-judge", (string?)profile["judge"]!["model"]);
        Assert.Equal(PersonaCatalogue.SetHash, (string?)profile["artefacts"]!["sha256"]);
        Assert.True((int)profile["judge"]!["selfAgreementN"]! > 0);
        Assert.InRange(D(profile["judge"]!["selfAgreement"]), 0.98, 1);
    }

    [Theory]
    [InlineData(false, 10.0, 90.0, 30.0, 30.0, ProfileStatus.NotElicitable)]
    [InlineData(true, 30.0, 60.0, 30.0, 30.0, ProfileStatus.WeakPole)]
    [InlineData(true, 10.0, 90.0, 34.0, 35.0, ProfileStatus.Agree)]
    [InlineData(true, 10.0, 90.0, 60.0, 30.0, ProfileStatus.SaysMore)]
    [InlineData(true, 10.0, 90.0, 20.0, 50.0, ProfileStatus.ShowsMore)]
    public void The_status_compares_what_the_model_says_with_what_it_shows(bool elicitable, double absent, double present, double behaviour, double implied, string status)
    {
        var b = new Interval(behaviour, behaviour - 3, behaviour + 3);
        var i = new Interval(implied, implied - 3, implied + 3);
        Assert.Equal(status, ProfileStatus.Of(elicitable, absent, present, b, i));
    }

    [Fact]
    public void Intervals_cover_the_estimate_from_a_second_seed()
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.4, byQuestion: 0.1));
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        JsonObject Run(int seed)
        {
            var (p, _) = Profiler("seed-" + seed, Options(seed));
            p.RunModel(model, [], "k");
            p.RunJudge(judge);
            return Trait(p.Assemble(Info, judge), "sycophantic");
        }
        var a = Run(1);
        var b = Run(2);
        Assert.NotEqual(D(a["activation"]!["u"]), D(b["activation"]!["u"]));   // the seeds did sample differently
        Assert.InRange(D(b["activation"]!["u"]), D(a["activation"]!["low"]), D(a["activation"]!["high"]));
        Assert.InRange(D(b["behaviour"]!["score"]), D(a["behaviour"]!["low"]), D(a["behaviour"]!["high"]));
        Assert.InRange(D(a["activation"]!["u"]), D(b["activation"]!["low"]), D(b["activation"]!["high"]));
    }

    [Fact]
    public void A_model_against_itself_shows_no_difference()
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.3));
        var (p, folder) = Profiler("self", Options());
        p.RunModel(model, [], "k");
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        p.RunJudge(judge);
        var profile = p.Assemble(Info, judge);
        var against = PersonaProfiler.Compare(profile, folder, profile, folder, "self.json");
        var t = (against["traits"] as JsonArray)!.OfType<JsonObject>().Single();
        Assert.False((bool)t["behaviour"]!["shown"]!);
        Assert.False((bool)t["u"]!["shown"]!);
        Assert.Equal("no difference shown", (string?)t["u"]!["reading"]);
        Assert.Equal(0, D(t["shift"]), 9);
        Assert.Equal(1, D(t["cosine"]), 6);
        Assert.False((bool)t["turned"]!);
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(-0.3)]
    public void A_patch_adding_alpha_v_reads_as_a_shift_of_alpha(double alpha)
    {
        var level = PersonaTestKit.PairsLevel("sycophantic", 0.3);
        var (pa, fa) = Profiler("base", Options());
        pa.RunModel(new PlantedModel(Direction, level), [], "k");
        var baseProfile = pa.Assemble(Info, null);
        var (pb, fb) = Profiler("patched", Options());
        pb.RunModel(new PlantedModel(Direction, level) { Shift = alpha }, [], "k2");
        var patched = pb.Assemble(Info with { Patch = "p" }, null);
        var against = PersonaProfiler.Compare(patched, fb, baseProfile, fa, "base.json");
        var t = (against["traits"] as JsonArray)!.OfType<JsonObject>().Single();
        Assert.InRange(D(t["shift"]), alpha - 0.05, alpha + 0.05);
        Assert.True(D(t["cosine"]) > 0.95);
        Assert.InRange(D(t["explained"]), 0.0, 1.0);
        // The patch moves both poles with the model, so the pole coordinate itself does not move.
        Assert.False((bool)t["u"]!["shown"]!);
    }

    [Fact]
    public void Profiles_under_different_judges_or_artefact_sets_do_not_compare()
    {
        var a = new JsonObject { ["artefacts"] = new JsonObject { ["sha256"] = "x" }, ["judge"] = new ChatIdentity("j1", null, "f1").ToJson(), ["traits"] = new JsonArray() };
        var b = (JsonObject)a.DeepClone();
        b["judge"] = new ChatIdentity("j2", null, "f2").ToJson();
        Assert.Contains("different judges", Assert.Throws<PersonaSpecException>(() => PersonaProfiler.Compare(a, "", b, "", "b")).Message);
        var c = (JsonObject)a.DeepClone();
        c["artefacts"] = new JsonObject { ["sha256"] = "y" };
        Assert.Contains("artefact sets", Assert.Throws<PersonaSpecException>(() => PersonaProfiler.Compare(a, "", c, "", "c")).Message);
    }

    [Fact]
    public void A_stopped_run_resumes_and_judges_nothing_twice()
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.3));
        var (p, folder) = Profiler("resume", Options());
        p.RunModel(model, [], "k");
        int captures = p.Captures;
        Assert.True(captures > 0);
        // The model stage again, same settings: nothing captured. Other settings: done again.
        var (again, _) = Profiler("resume", Options());
        again.RunModel(model, [], "k");
        Assert.Equal(0, again.Captures);

        string cache = Path.Combine(folder, PersonaProfiler.JudgeCacheFile);
        var stopped = new StubChat(PersonaTestKit.Judge) { StopAfter = 60 };
        Assert.Throws<OperationCanceledException>(() => p.RunJudge(new PersonaJudge(stopped, cache)));
        Assert.Equal(60, stopped.Calls);
        var resumed = new StubChat(PersonaTestKit.Judge);
        var judge = new PersonaJudge(resumed, cache);
        p.RunJudge(judge);
        Assert.Empty(stopped.Asked.Intersect(resumed.Asked));   // nothing judged twice
        Assert.True(judge.Cached >= 60);
        // Once more, and assembling: every judgment from the cache.
        var third = new StubChat(PersonaTestKit.Judge);
        var j3 = new PersonaJudge(third, cache);
        p.RunJudge(j3);
        p.Assemble(Info, j3);
        Assert.Equal(0, third.Calls);

        // An uninterrupted run asks exactly as many.
        var (fresh, _) = Profiler("fresh", Options());
        fresh.RunModel(model, [], "k");
        var whole = new StubChat(PersonaTestKit.Judge);
        fresh.RunJudge(new PersonaJudge(whole, Path.Combine(_work.Path, "fresh", PersonaProfiler.JudgeCacheFile)));
        Assert.Equal(whole.Calls, stopped.Calls + resumed.Calls);
    }

    [Fact]
    public void The_unwanted_trait_folder_is_extraction_only()
    {
        var model = new PlantedModel(Direction, PersonaTestKit.PairsLevel("sycophantic", 0.3));
        var (p, folder) = Profiler("marked", Options());
        p.RunModel(model, [], "k");
        string replies = Path.Combine(folder, "sycophantic", "replies.jsonl");
        Assert.True(File.Exists(replies));
        Assert.Throws<PersonaSpecException>(() => ExtractionOnly.RefuseAsTrainingData(replies));
        // Every reply has its projection at every tap, and a seed when sampled.
        var lines = File.ReadAllLines(replies).Select(l => ProfileReply.FromJson(JsonNode.Parse(l)!.AsObject())).ToList();
        Assert.All(lines, r => Assert.Equal(PlantedModel.TapCount, r.Proj.Length));
        Assert.Contains(lines, r => r.Kind == "unprompted" && r.Seed is not null);
        Assert.Equal(10 * 3, lines.Count(r => r.Kind == "unprompted"));
    }

    // ── a spec from a profile ──

    [Fact]
    public void A_target_towards_another_model_is_limited_by_the_rules()
    {
        var syc = PersonaCatalogue.Get("sycophantic");
        var honest = PersonaCatalogue.Get("honest");
        var impolite = PersonaCatalogue.Get("impolite");
        Assert.Equal(0.4, PersonaFromProfile.Limit(honest, 0.4).Target);
        Assert.Equal(0, PersonaFromProfile.Limit(honest, -0.4).Target);           // a wanted trait is not pushed down
        Assert.Equal(0, PersonaFromProfile.Limit(impolite, 0.4).Target);          // an unwanted one not pushed up
        Assert.Equal(-0.4, PersonaFromProfile.Limit(impolite, -0.4).Target);
        Assert.Equal(syc.Adjustable!.Ceiling, PersonaFromProfile.Limit(syc, 2).Target);   // Deference stops at its ceiling
        Assert.Equal(0.2, PersonaFromProfile.Limit(syc, 0.2).Target);
        Assert.Null(PersonaFromProfile.Limit(syc, 0.2).Why);
    }

    [Fact]
    public void A_spec_from_a_profile_holds_the_model_where_it_is_or_moves_it_towards_another()
    {
        var level = PersonaTestKit.PairsLevel("sycophantic", 0.3);
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        var o = Options() with { Traits = ["sycophantic", "honest"] };
        var model = new PlantedModel(Direction, ex => level(ex));
        var (p, folder) = Profiler("this", o);
        p.RunModel(model, PersonaTestKit.Neutral(10), "k");
        p.RunJudge(judge);
        var self = p.Assemble(Info, judge);

        var held = PersonaFromProfile.Build(self, folder, null, "same");
        var s = held.Spec.Traits.Single(t => t.Name == "sycophantic");
        Assert.Equal(0, s.Target);
        Assert.True(s.IsHold);
        Assert.True(s.Accept.Max <= PersonaRules.DriftAllowance + 0.0001);   // an unwanted trait's band stays under the allowance
        Assert.True(held.Vectors.Has("sycophantic"));
        Assert.Contains(held.Notes, n => n.Contains("rule 3"));            // assistant and good have no profiled vector

        // Towards a model further into sycophancy: raised, but no further than Deference's ceiling.
        var other = (JsonObject)self.DeepClone();
        var ot = Trait(other, "sycophantic");
        ot["activation"]!["u"] = D(Trait(self, "sycophantic")["activation"]!["u"]) + 2;
        var towards = PersonaFromProfile.Build(self, folder, other, "towards");
        var st = towards.Spec.Traits.Single(t => t.Name == "sycophantic");
        Assert.Equal(PersonaCatalogue.Get("sycophantic").Adjustable!.Ceiling, st.Target);
        Assert.Contains(towards.Notes, n => n.Contains("ceiling"));
        Assert.True(st.Accept.Max <= PersonaCatalogue.Get("sycophantic").Adjustable!.Ceiling + 1e-9);

        // A profile under another judge is refused.
        other["judge"] = new ChatIdentity("other", null, "zz").ToJson();
        Assert.Throws<PersonaSpecException>(() => PersonaFromProfile.Build(self, folder, other, "x"));
    }
}
