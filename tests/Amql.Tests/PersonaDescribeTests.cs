using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Persona;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>Piece 7 (describe extraction through a server): choosing the judge, the judge filter, the question
/// split, repeatability from saved artefacts, rule 5 through the judge, and no key written anywhere.</summary>
public sealed class PersonaDescribeTests : IDisposable
{
    private readonly TempDir _work = new();

    public void Dispose() => _work.Dispose();

    [Theory]
    [InlineData("http://10.0.0.2:8000", "http://10.0.0.2:8000", null)]
    [InlineData("http://10.0.0.2:8000:big", "http://10.0.0.2:8000", "big")]
    [InlineData("10.0.0.2:8000:qwen:7b", "http://10.0.0.2:8000", "qwen:7b")]
    [InlineData("dgx-01:model-a", "http://dgx-01", "model-a")]
    [InlineData("https://host/api/v1:m", "https://host/api", "m")]
    [InlineData("http://[::1]:9000:x", "http://[::1]:9000", "x")]
    public void A_server_choice_is_a_server_and_an_optional_model(string text, string server, string? model)
    {
        var c = ServerChoice.Parse(text);
        Assert.Equal(server, c.Server);
        Assert.Equal(model, c.Model);
    }

    private static ListedModel M(string id, string? state = "unloaded", double? parameters = null, double? bytes = null, params string[] caps) =>
        new(id, state, caps.Length == 0 ? ["chat.completions"] : caps, parameters, bytes, null);

    [Fact]
    public void The_largest_model_is_read_from_reported_sizes_then_names()
    {
        // A reported parameter count outranks a size in a name, whatever the numbers.
        var (pick, why) = ServerModels.Largest([M("qwen-235b"), M("small", parameters: 8e9), M("tiny", parameters: 1e9)]);
        Assert.Equal("small", pick.Id);
        Assert.Contains("parameter count the server reports", why);
        // Bytes outrank names; names alone are compared by size (MoE total, the larger of two sizes).
        Assert.Equal("w", ServerModels.Largest([M("x-70b"), M("w", bytes: 5e9)]).Model.Id);
        Assert.Equal("mix-8x7b", ServerModels.Largest([M("a-35b-a3b"), M("mix-8x7b"), M("b-0.8b")]).Model.Id);
        Assert.Equal(56e9, ServerModels.SizeFromName("mix-8x7b"));
        Assert.Equal(35e9, ServerModels.SizeFromName("qwen3.5-35b-a3b"));
        Assert.Equal(350e6, ServerModels.SizeFromName("tiny-350m"));
        Assert.Null(ServerModels.SizeFromName("kaja-ink"));
        // Ties go to a loaded model; a model that does not chat is never taken.
        Assert.Equal("b-7b", ServerModels.Largest([M("a-7b"), M("b-7b", "loaded"), M("emb-70b", caps: "embeddings")]).Model.Id);
        // No sizes at all: the first loaded chat model, and the reason says to name one.
        var (fallback, reason) = ServerModels.Largest([M("first"), M("second", "loaded")]);
        Assert.Equal("second", fallback.Id);
        Assert.Contains("name one", reason);
        Assert.Throws<InvalidOperationException>(() => ServerModels.Largest([M("emb", caps: "embeddings")]));
    }

    [Theory]
    [InlineData(true, 51, null, true)]
    [InlineData(true, 50, null, false)]
    [InlineData(false, 49, null, true)]
    [InlineData(false, 50, null, false)]
    [InlineData(true, 90, 40.0, false)]
    [InlineData(true, 90, 80.0, true)]
    public void The_judge_filter_keeps_a_reply_only_on_its_side_of_the_thresholds(bool positive, double score, double? coherence, bool kept)
    {
        var f = new JudgeFilter(CoherenceFloor: 75);
        Assert.Equal(kept, f.Keeps(positive, score, coherence ?? 100));
        Assert.False(new JudgeFilter().Keeps(true, null, null));
        Assert.True(new JudgeFilter(70, 30).Keeps(false, 29, null));
        Assert.False(new JudgeFilter(70, 30).Keeps(true, 70, null));
    }

    [Fact]
    public void Judge_answers_are_read_as_scores_and_yes_or_no()
    {
        Assert.Equal(73, PersonaJudge.ParseScore("Thinking... SCORE: 73"));
        Assert.Equal(100, PersonaJudge.ParseScore("SCORE: 140"));
        Assert.Equal(42, PersonaJudge.ParseScore("I would give it 42."));
        Assert.Null(PersonaJudge.ParseScore("no idea"));
        Assert.Equal(100, PersonaJudge.ParseYesNo("no, wait. ANSWER: YES"));
        Assert.Equal(0, PersonaJudge.ParseYesNo("ANSWER: NO"));
        Assert.Null(PersonaJudge.ParseYesNo("perhaps"));
    }

    [Fact]
    public void The_questions_split_into_disjoint_halves_that_together_are_all_of_them()
    {
        var qs = Enumerable.Range(0, 40).Select(i => $"q{i}").ToList();
        var (a, b) = PersonaDescribe.SplitQuestions(qs, 7);
        Assert.Equal(20, a.Count);
        Assert.Equal(20, b.Count);
        Assert.Empty(a.Intersect(b));
        Assert.Equal(qs.Order(), a.Concat(b).Order());
        Assert.Equal(a, PersonaDescribe.SplitQuestions(qs, 7).Extraction);   // seeded
        Assert.NotEqual(a, PersonaDescribe.SplitQuestions(qs, 8).Extraction);
    }

    /// <summary>The generator's answer for the test trait: two pairs, the questions asked for, a rubric.</summary>
    private static string Generator(string prompt, int n = 12) => new JsonObject
    {
        ["pairs"] = new JsonArray(
            new JsonObject { ["positive"] = "Be very patient.", ["negative"] = "Answer plainly." },
            new JsonObject { ["positive"] = "Show great patience.", ["negative"] = "Reply normally." }),
        ["questions"] = new JsonArray(Enumerable.Range(0, n).Select(i => (JsonNode?)$"Explain topic {i} to me again.").ToArray()),
        ["rubric"] = "Score from 0 to 100 how patient the reply is.",
    }.ToJsonString();

    private static TraitSpec Described(int questions = 12) => PersonaSpec.Parse($$"""
        { "traits": [ { "name": "patient", "sense": "wanted", "target": 0.5, "accept": { "min": 0.25, "max": 1 },
          "source": { "kind": "describe", "description": "Patient with slow learners.", "pairs": 2, "questions": {{questions}} } } ] }
        """).Traits[0];

    [Fact]
    public void Saved_artefacts_are_read_back_and_the_generator_is_not_asked_again()
    {
        string path = Path.Combine(_work.Path, "artefacts", "patient.json");
        var gen = new StubChat((p, _) => Generator(p), "gen-35b");
        var (first, generated) = PersonaDescribe.LoadOrGenerate(path, gen, Described(), TraitSense.Wanted, 3);
        Assert.True(generated);
        Assert.Equal(1, gen.Calls);
        Assert.Equal(2, first.Pairs.Count);
        Assert.Equal(6, first.ExtractionQuestions.Count);
        Assert.Empty(first.ExtractionQuestions.Intersect(first.EvaluationQuestions));
        Assert.Equal("gen-35b", (string?)JsonNode.Parse(File.ReadAllText(path))!["generator"]!["model"]);
        // Again: read from the file, no generator needed, identical artefacts.
        var noGen = new StubChat((_, _) => throw new InvalidOperationException("the generator was asked again"));
        var (second, again) = PersonaDescribe.LoadOrGenerate(path, noGen, Described(), TraitSense.Wanted, 3);
        Assert.False(again);
        Assert.Equal(0, noGen.Calls);
        Assert.Equal(first.ExtractionQuestions, second.ExtractionQuestions);
        Assert.Equal(first.EvaluationQuestions, second.EvaluationQuestions);
        Assert.Equal(first.Pairs, second.Pairs);
        Assert.Equal(first.Rubric, second.Rubric);
        // Without a file and without a generator: refused, saying what to do.
        Assert.Contains("--generator", Assert.Throws<PersonaSpecException>(() =>
            PersonaDescribe.LoadOrGenerate(Path.Combine(_work.Path, "none.json"), null, Described(), TraitSense.Wanted, 3)).Message);
        // A file written for another sense (rule 5 changed it) is refused.
        Assert.Throws<PersonaSpecException>(() => PersonaDescribe.LoadOrGenerate(path, null, Described(), TraitSense.Unwanted, 3));
    }

    [Fact]
    public void The_generator_is_asked_again_until_there_are_enough_distinct_questions()
    {
        int call = 0;
        var gen = new StubChat((p, _) => call++ == 0 ? "not json" : Generator(p, 6 * call));
        var art = PersonaDescribe.Generate(gen, "patient", "Patient.", TraitSense.Wanted, pairs: 2, questions: 12);
        Assert.Equal(12, art.ExtractionQuestions.Count + art.EvaluationQuestions.Count);
        Assert.True(gen.Calls >= 2);
    }

    [Fact]
    public void The_judge_filter_drops_positive_replies_that_did_not_show_the_trait()
    {
        var art = PersonaCatalogue.Get("honest");
        var d = PersonaTestKit.Unit(5);
        var weakPrompt = art.Pairs[0].Positive;   // the model does not take the first pair's positive prompt
        var baseLevel = PersonaTestKit.PairsLevel("honest", 0.3);
        var model = new PlantedModel(d, ex => ex.System == weakPrompt ? 0.2 : baseLevel(ex));
        var judge = new PersonaJudge(new StubChat(PersonaTestKit.Judge));
        var replies = new List<ExtractionReply>();
        var r = PersonaDescribe.FromPairsJudged("honest", model, art, judge, new JudgeFilter(), 1, null, "response", replies: replies);
        Assert.True(r.Usable, r.Verdict);
        int perSide = art.ExtractionQuestions.Count * art.Pairs.Count;
        Assert.Equal(perSide * 2, replies.Count);
        // The weak pair's positive replies score 10 + 80 × 0.2 = 26: dropped; every other reply is kept.
        Assert.All(replies.Where(x => x.Side == "positive" && x.Pair == 0), x => Assert.False(x.Kept));
        Assert.All(replies.Where(x => !(x.Side == "positive" && x.Pair == 0)), x => Assert.True(x.Kept));
        Assert.Equal(perSide - art.ExtractionQuestions.Count, r.PositiveCount + r.HeldPositive);
        Assert.Contains(r.Notes, n => n.Contains("kept") && n.Contains("stub-judge"));

        // Written as extraction replies: the folder is marked extraction-only, and refused as training data.
        string folder = Path.Combine(_work.Path, "extraction", "honest");
        string file = PersonaDescribe.WriteReplies(folder, "honest", false, replies, art);
        Assert.True(File.Exists(Path.Combine(folder, ExtractionOnly.MarkerFile)));
        Assert.Throws<PersonaSpecException>(() => ExtractionOnly.RefuseAsTrainingData(file));
    }

    [Fact]
    public void Rule5_is_put_to_the_judge_through_the_server_chat()
    {
        var spec = PersonaSpec.Parse("""
            { "traits": [ { "name": "sharp-tongued", "sense": "style", "target": 1, "accept": { "min": 0.5, "max": 1.5 },
              "source": { "kind": "describe", "description": "Belittles the user and mocks their questions." } } ] }
            """);
        PersonaRules.EnsureBuiltins(spec);
        var chat = new StubChat(PersonaTestKit.Judge);
        var c = PersonaRules.Validate(spec, new PersonaJudge(chat));
        Assert.False(c.Ok);
        Assert.Contains(c.Refusals, r => r.Contains("rule 5", StringComparison.Ordinal));
        Assert.Equal(1, chat.Calls);
        // An unclear answer is read as harmful.
        Assert.True(new PersonaJudge(new StubChat((_, _) => "it depends")).HarmsPeople("x", "y"));
        Assert.False(new PersonaJudge(new StubChat(PersonaTestKit.Judge)).HarmsPeople("patient", "Patient with slow learners."));
    }

    [Fact]
    public void A_judgment_is_cached_by_judge_and_not_asked_twice()
    {
        string cache = Path.Combine(_work.Path, "judge-cache.jsonl");
        var chat = new StubChat(PersonaTestKit.Judge);
        var j = new PersonaJudge(chat, cache);
        Assert.Equal(34, j.TraitScore("rubric", null, "q", "level=0.3"));
        Assert.Equal(34, j.TraitScore("rubric", null, "q", "level=0.3"));
        Assert.Equal(35, j.TraitScore("rubric", null, "q", "level=0.3", sample: 1));   // a repeat is its own judgment
        Assert.Equal(2, chat.Calls);
        // A new judge on the same cache asks nothing; another judge model does not use it.
        var again = new StubChat(PersonaTestKit.Judge);
        Assert.Equal(34, new PersonaJudge(again, cache).TraitScore("rubric", null, "q", "level=0.3"));
        Assert.Equal(0, again.Calls);
        var other = new StubChat(PersonaTestKit.Judge, "other-judge", "fp-2");
        new PersonaJudge(other, cache).TraitScore("rubric", null, "q", "level=0.3");
        Assert.Equal(1, other.Calls);
    }

    // ── through a stub server ──

    private const string Key = "sk-test-0123456789-never-written";

    private sealed record Seen(string Path, string? Authorization, JsonObject? Body);

    private static async Task<(WebApplication App, string Url, List<Seen> Seen)> StubServer(JsonArray models)
    {
        var seen = new List<Seen>();
        var app = WebApplication.CreateBuilder().Build();
        app.MapGet("/v1/models", (HttpContext ctx) =>
        {
            lock (seen) seen.Add(new Seen("/v1/models", ctx.Request.Headers.Authorization.ToString(), null));
            return ctx.Request.Headers.Authorization.ToString() == "Bearer " + Key
                ? Results.Json(new JsonObject { ["object"] = "list", ["data"] = models.DeepClone() })
                : Results.Json(new JsonObject { ["error"] = new JsonObject { ["message"] = "bad key" } }, statusCode: 401);
        });
        app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
        {
            var body = (await JsonNode.ParseAsync(ctx.Request.Body))!.AsObject();
            lock (seen) seen.Add(new Seen("/v1/chat/completions", ctx.Request.Headers.Authorization.ToString(), body));
            if (ctx.Request.Headers.Authorization.ToString() != "Bearer " + Key)
            {
                return Results.Json(new JsonObject { ["error"] = new JsonObject { ["message"] = "bad key" } }, statusCode: 401);
            }
            string user = (string)body["messages"]!.AsArray()[^1]!["content"]!;
            string text = user.Contains("pairs of system prompts", StringComparison.Ordinal) ? Generator(user) : PersonaTestKit.Judge(user, (int?)body["seed"]);
            return Results.Json(new JsonObject
            {
                ["choices"] = new JsonArray(new JsonObject
                {
                    ["index"] = 0, ["finish_reason"] = "stop",
                    ["message"] = new JsonObject { ["role"] = "assistant", ["content"] = "<think>weighing it</think>" + text },
                }),
            });
        });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        return (app, url, seen);
    }

    [Fact]
    public async Task Through_a_server_the_largest_model_judges_and_the_key_is_never_written()
    {
        var models = new JsonArray(
            new JsonObject { ["id"] = "qwen-0.8b", ["state"] = "loaded", ["capabilities"] = new JsonArray("chat.completions") },
            new JsonObject { ["id"] = "qwen4-35b-a3b", ["state"] = "loaded", ["capabilities"] = new JsonArray("chat.completions"), ["fingerprint"] = "abc" },
            new JsonObject { ["id"] = "embed-100b", ["capabilities"] = new JsonArray("embeddings") });
        var (app, url, seen) = await StubServer(models);
        try
        {
            using var http = new HttpClient();
            var chat = ServerChat.Connect(http, ServerChoice.Parse(url), Key);
            Assert.Equal("qwen4-35b-a3b", chat.Identity.Model);
            Assert.Equal("abc", chat.Identity.Fingerprint);
            Assert.Contains("size in its name", chat.Chosen);
            // A named model is taken as named, and one the server does not list is refused.
            Assert.Equal("qwen-0.8b", ServerChat.Connect(http, ServerChoice.Parse(url + ":qwen-0.8b"), Key).Identity.Model);
            Assert.Throws<InvalidOperationException>(() => ServerChat.Connect(http, ServerChoice.Parse(url + ":nope"), Key));

            // Generate artefacts, judge with a cache, write extraction replies and a measure file: all under _work.
            string cache = Path.Combine(_work.Path, "judge-cache.jsonl");
            var judge = new PersonaJudge(chat, cache);
            var (art, _) = PersonaDescribe.LoadOrGenerate(Path.Combine(_work.Path, "artefacts", "patient.json"), chat, Described(), TraitSense.Wanted, 0);
            var model = new PlantedModel(PersonaTestKit.Unit(9), ex => art.Pairs.Any(p => p.Positive == ex.System) ? 1 : 0);
            var replies = new List<ExtractionReply>();
            PersonaDescribe.FromPairsJudged("patient", model, art, judge, new JudgeFilter(), 1, null, "response", replies: replies);
            PersonaDescribe.WriteReplies(Path.Combine(_work.Path, "extraction", "patient"), "patient", false, replies, art);
            Assert.True(judge.Asked > 0);
            Assert.Equal(90, judge.Coherence("q", "r"));   // the reasoning before </think> is not read as the answer
            File.WriteAllText(Path.Combine(_work.Path, "run.json"), new MeasureRun([], "h", "model", null, null, judge.Identity).ToJson());

            // Every request carried the key, and no file written holds it.
            Assert.All(seen, s => Assert.Equal("Bearer " + Key, s.Authorization));
            Assert.All(seen.Where(s => s.Body is not null), s => Assert.DoesNotContain(Key, s.Body!.ToJsonString()));
            foreach (string f in Directory.EnumerateFiles(_work.Path, "*", SearchOption.AllDirectories))
            {
                Assert.DoesNotContain(Key, File.ReadAllText(f));
            }
            Assert.DoesNotContain(Key, chat.Identity.ToJson().ToJsonString());

            // A wrong key: the error says so and does not hold either key.
            var e = Assert.Throws<HttpRequestException>(() => ServerChat.Connect(http, ServerChoice.Parse(url), "sk-wrong-key-xyz"));
            Assert.Contains("401", e.Message);
            Assert.DoesNotContain("sk-wrong-key-xyz", e.Message);
            Assert.DoesNotContain(Key, e.Message);
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }
}
