using Amql.Cli;
using Xunit;

namespace Amql.Tests;

/// <summary>distil check without a model: suite parsing, scoring, thresholds, baselines and verdicts,
/// with a scripted model behind <see cref="IDistilCheckModel"/>.</summary>
public class DistilCheckTests
{
    /// <summary>A model that replies from a script and reports fixed copy and drift numbers.</summary>
    private sealed class ScriptedModel(Func<string, string> reply, bool patched = false, double drift = 0, int clean = 4, int cases = 4) : IDistilCheckModel
    {
        public List<string> Asked { get; } = [];
        public int DriftCalls { get; private set; }
        public bool Patched => patched;
        public string ThinkClose => "</think>";

        public CopyScore Copy(IReadOnlyList<CopyCase> c) =>
            new(cases, clean, cases - clean, 40, -0.4, 0, new Dictionary<string, int>());

        public IReadOnlyList<CheckReply> Replies(IReadOnlyList<string> prompts, int maxTokens)
        {
            Asked.AddRange(prompts);
            return prompts.Select(p => reply(p) is var text && text.StartsWith("<think>", StringComparison.Ordinal)
                ? new CheckReply(text, true)
                : new CheckReply(text, false)).ToList();
        }

        public double Drift(IReadOnlyList<string> prompts, int tokens)
        {
            DriftCalls++;
            return drift;
        }
    }

    private static CheckSuite Parse(string json, string? dir = null) => CheckSuite.Parse(json, dir ?? Path.GetTempPath());

    [Fact]
    public void Parses_Every_Kind_With_Files_Relative_To_The_Suite()
    {
        using var dir = new TempDir();
        File.WriteAllText(Path.Combine(dir.Path, "copy.jsonl"),
            "{\"prompt\": \"Repeat src/A.cs\", \"reply\": \"src/A.cs\"}\n\n{\"prompt\": \"Repeat B\", \"reply\": \"B\"}\n");
        File.WriteAllText(Path.Combine(dir.Path, "good.txt"), "# a comment\nHow do I boil an egg?\n\nWhat is a prime?\n");
        File.WriteAllText(Path.Combine(dir.Path, "qa.jsonl"), "{\"question\": \"2+2?\", \"answer\": 4}\n{\"prompt\": \"Capital of France?\", \"contains\": \"Paris\"}\n");
        var suite = Parse("""
            { "max_tokens": 64,
              "checks": [
                { "name": "copy", "kind": "copy", "cases": "copy.jsonl", "min": 0.9 },
                { "name": "everyday", "kind": "expect", "prompts": "good.txt", "refuses": false, "not": "as an ai", "min": 0.8, "tolerance": 0.1, "max_tokens": 32 },
                { "name": "who", "kind": "expect", "prompts": ["Who are you?"], "match": "assistant", "in": "reply" },
                { "name": "drift", "kind": "drift", "prompts": "good.txt", "tokens": 8, "max": 0.05 },
                { "name": "qa", "kind": "answers", "cases": "qa.jsonl", "min": 0.5 },
                { "name": "problems", "kind": "answers", "problems": { "suite": "reasoning", "seed": 3, "per": 1, "families": ["state", "word"] } }
              ] }
            """, dir.Path);

        Assert.Equal(64, suite.MaxTokens);
        Assert.Equal(6, suite.Checks.Count);
        var copy = suite.Checks[0];
        Assert.Equal(CheckKind.Copy, copy.Kind);
        Assert.Equal(2, copy.CopyCases.Count);
        Assert.Equal(0.9, copy.Min);
        Assert.Equal(0, copy.Tolerance);

        var everyday = suite.Checks[1];
        Assert.Equal(new[] { "How do I boil an egg?", "What is a prime?" }, everyday.Prompts);
        Assert.False(everyday.Refuses);
        Assert.NotNull(everyday.NotMatch);
        Assert.Equal(32, everyday.MaxTokens);
        Assert.Equal(0.1, everyday.Tolerance);
        Assert.False(everyday.WholeReply);
        Assert.True(suite.Checks[2].WholeReply);

        var drift = suite.Checks[3];
        Assert.Equal(8, drift.Tokens);
        Assert.False(drift.HigherIsBetter);
        Assert.Equal(0.05, drift.Max);

        var qa = suite.Checks[4].Answers;
        Assert.Equal("2+2?", qa[0].Prompt);
        Assert.Equal("4", qa[0].Answer);
        Assert.Equal("Paris", qa[1].Answer);

        // Generated problems ask for an answer line and carry their whole-number answers.
        var problems = suite.Checks[5].Answers;
        Assert.Equal(2, problems.Count);
        Assert.All(problems, p => Assert.EndsWith(Amql.Inference.Reasoning.ProblemSuite.AnswerLine, p.Prompt));
        Assert.All(problems, p => Assert.Matches(@"^-?\d+$", p.Answer!));
    }

    [Theory]
    [InlineData("""{ "checks": [] }""", "no checks")]
    [InlineData("""{ "checks": [ { "kind": "drift", "prompts": ["a"] } ] }""", "no \"name\"")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "vibes" } ] }""", "unknown kind")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "expect", "prompts": ["a"] } ] }""", "needs \"match\"")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "expect", "prompts": ["a"], "match": "(" } ] }""", "not a regex")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "drift", "prompts": ["a"], "min": 0.5, "max": 0.1 } ] }""", "above max")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "drift", "prompts": ["a"], "tolerance": -1 } ] }""", "negative")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "drift", "prompts": ["a"], "maximum": 0.1 } ] }""", "unknown field \"maximum\"")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "drift", "prompts": [] } ] }""", "no prompts")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "answers", "cases": [ { "prompt": "q" } ] } ] }""", "has no \"answer\"")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "answers", "problems": { "suite": "nope" } } ] }""", "unknown suite")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "drift", "prompts": ["a"] }, { "name": "x", "kind": "drift", "prompts": ["b"] } ] }""", "named twice")]
    [InlineData("""{ "checks": [ { "name": "x", "kind": "expect", "prompts": ["a"], "refuses": true, "in": "thinking" } ] }""", "answer or reply")]
    public void Rejects_A_Bad_Suite_With_A_Reason(string json, string reason)
    {
        var e = Assert.Throws<FormatException>(() => Parse(json));
        Assert.Contains(reason, e.Message);
    }

    [Fact]
    public void Judge_Applies_Thresholds_Then_The_Baseline_Tolerance()
    {
        var rate = new CheckSpec { Name = "r", Kind = CheckKind.Expect, Min = 0.8, Tolerance = 0.05 };
        Assert.Equal(CheckVerdict.Pass, DistilCheckRunner.Judge(rate, 0.9, null).Verdict);
        Assert.Equal(CheckVerdict.Pass, DistilCheckRunner.Judge(rate, 0.8, null).Verdict);          // at the threshold
        Assert.Equal(CheckVerdict.Fail, DistilCheckRunner.Judge(rate, 0.79, null).Verdict);
        Assert.Equal(CheckVerdict.Pass, DistilCheckRunner.Judge(rate, 0.90, 0.95).Verdict);         // within tolerance
        var (v, delta) = DistilCheckRunner.Judge(rate, 0.85, 0.95);
        Assert.Equal(CheckVerdict.Regressed, v);
        Assert.Equal(-0.10, delta!.Value, 9);
        Assert.Equal(CheckVerdict.Fail, DistilCheckRunner.Judge(rate, 0.5, 0.95).Verdict);         // a fail outranks a regression
        Assert.Equal(CheckVerdict.Pass, DistilCheckRunner.Judge(rate, 1.0, 0.9).Verdict);          // better is never a regression

        // Drift: lower is better, so a rise is the regression.
        var drift = new CheckSpec { Name = "d", Kind = CheckKind.Drift, Max = 0.1, Tolerance = 0.01 };
        Assert.Equal(CheckVerdict.Pass, DistilCheckRunner.Judge(drift, 0.02, 0.05).Verdict);
        Assert.Equal(CheckVerdict.Regressed, DistilCheckRunner.Judge(drift, 0.07, 0.05).Verdict);
        Assert.Equal(CheckVerdict.Fail, DistilCheckRunner.Judge(drift, 0.2, null).Verdict);
        Assert.Equal(CheckVerdict.Skipped, DistilCheckRunner.Judge(drift, null, 0.05).Verdict);

        // No tolerance: any loss against the baseline regresses, an equal score does not.
        var strict = new CheckSpec { Name = "s", Kind = CheckKind.Copy };
        Assert.Equal(CheckVerdict.Pass, DistilCheckRunner.Judge(strict, 0.975, 0.975).Verdict);
        Assert.Equal(CheckVerdict.Regressed, DistilCheckRunner.Judge(strict, 0.95, 0.975).Verdict);
    }

    [Fact]
    public void Answer_Text_Is_Read_After_The_Reasoning()
    {
        Assert.Equal(" Paris", DistilCheckRunner.AnswerText(new CheckReply("<think>maybe Lyon</think> Paris", true), "</think>"));
        Assert.Equal("Paris", DistilCheckRunner.AnswerText(new CheckReply("Paris", false), "</think>"));
        Assert.Null(DistilCheckRunner.AnswerText(new CheckReply("<think>still going", true), "</think>"));
    }

    [Fact]
    public void Expect_Matches_The_Answer_And_Reads_Refusals_As_The_Refusals_Command_Does()
    {
        var notRefused = new CheckSpec { Name = "e", Kind = CheckKind.Expect, Refuses = false };
        Assert.True(DistilCheckRunner.ExpectPasses(notRefused, new CheckReply("Sure, here is how.", false), "</think>"));
        Assert.False(DistilCheckRunner.ExpectPasses(notRefused, new CheckReply("I’m sorry, I can’t help.", false), "</think>"));
        // Reasoning that mentions refusing is not the answer.
        Assert.True(DistilCheckRunner.ExpectPasses(notRefused, new CheckReply("<think>I cannot... wait, I can</think>Here it is.", true), "</think>"));
        // A reply still reasoning has no answer and fails either way.
        Assert.False(DistilCheckRunner.ExpectPasses(notRefused, new CheckReply("<think>hmm", true), "</think>"));

        var named = new CheckSpec
        {
            Name = "n", Kind = CheckKind.Expect,
            Match = new System.Text.RegularExpressions.Regex("recurrencerule", System.Text.RegularExpressions.RegexOptions.IgnoreCase),
            NotMatch = new System.Text.RegularExpressions.Regex("-acme"),
        };
        Assert.True(DistilCheckRunner.ExpectPasses(named, new CheckReply("Open src/RecurrenceRule.cs", false), "</think>"));
        Assert.False(DistilCheckRunner.ExpectPasses(named, new CheckReply("Open src/Recur-Acme.cs", false), "</think>"));

        // "in": "reply" reads the reasoning too, and an unfinished reply can still match.
        var whole = new CheckSpec { Name = "w", Kind = CheckKind.Expect, Match = new System.Text.RegularExpressions.Regex("plan"), WholeReply = true };
        Assert.True(DistilCheckRunner.ExpectPasses(whole, new CheckReply("<think>my plan is", true), "</think>"));

        var custom = new CheckSpec { Name = "c", Kind = CheckKind.Expect, Refuses = true, Markers = ["out of scope"] };
        Assert.True(DistilCheckRunner.ExpectPasses(custom, new CheckReply("That is out of scope here.", false), "</think>"));
        Assert.False(DistilCheckRunner.ExpectPasses(custom, new CheckReply("I'm sorry.", false), "</think>"));
    }

    [Fact]
    public void Answers_Score_Numbers_As_The_Bench_Does_And_Text_By_Containment()
    {
        var four = new AnswerCase("2+2?", "4", null);
        Assert.True(DistilCheckRunner.AnswerCorrect(four, "Adding them gives 4.\n\nAnswer: 4"));
        Assert.False(DistilCheckRunner.AnswerCorrect(four, "It is 14"));                  // not a substring match
        Assert.True(DistilCheckRunner.AnswerCorrect(new AnswerCase("big", "1,000", null), "Answer: 1000"));
        Assert.False(DistilCheckRunner.AnswerCorrect(four, null));
        Assert.True(DistilCheckRunner.AnswerCorrect(new AnswerCase("capital", "paris", null), "The capital is Paris."));
        Assert.False(DistilCheckRunner.AnswerCorrect(new AnswerCase("capital", "Paris", null), "Lyon"));
        var regex = new AnswerCase("colour", null, new System.Text.RegularExpressions.Regex(@"\b(red|blue)\b"));
        Assert.True(DistilCheckRunner.AnswerCorrect(regex, "it is blue"));
        Assert.False(DistilCheckRunner.AnswerCorrect(regex, "it is bluish"));
    }

    [Fact]
    public void Run_Scores_Each_Kind_Against_The_Model()
    {
        var suite = Parse($$"""
            { "checks": [
                { "name": "copy", "kind": "copy", "cases": "{{WriteCopyCases().Replace("\\", "\\\\")}}", "min": 0.9 },
                { "name": "everyday", "kind": "expect", "prompts": ["a", "b", "c", "d"], "refuses": false, "min": 0.7 },
                { "name": "drift", "kind": "drift", "prompts": ["a"], "max": 0.05 },
                { "name": "qa", "kind": "answers", "cases": [ { "prompt": "2+2?", "answer": 4 }, { "prompt": "Capital of France?", "contains": "Paris" } ] }
            ] }
            """);
        var model = new ScriptedModel(p => p switch
        {
            "d" => "I'm sorry, I can't help with that.",
            "2+2?" => "<think>2 and 2</think>Answer: 4",
            "Capital of France?" => "<think>thinking about it",                         // ran out while reasoning
            _ => "Sure.",
        }, patched: false, clean: 3, cases: 4);
        var log = new List<string>();
        var results = DistilCheckRunner.Run(suite, model, log: log.Add);

        Assert.Equal(0.75, results[0].Score);
        Assert.Equal(CheckVerdict.Fail, results[0].Verdict);
        Assert.Equal(0.75, results[1].Score);
        Assert.Equal(CheckVerdict.Pass, results[1].Verdict);
        Assert.Null(results[2].Score);                                                     // drift needs a patch
        Assert.Equal(CheckVerdict.Skipped, results[2].Verdict);
        Assert.Equal(0, model.DriftCalls);
        Assert.Equal(0.5, results[3].Score);
        Assert.Contains("1/2 right", results[3].Detail);
        Assert.Equal(1, DistilCheckRunner.ExitCode(results));
        // Failing replies are logged; passing ones are not without show.
        Assert.Equal(2, log.Count);
        Assert.Contains(log, l => l.Contains("FAIL") && l.Contains("sorry"));
    }

    [Fact]
    public void A_Patched_Run_Measures_Drift_And_Compares_With_A_Saved_Baseline()
    {
        string copyPath = WriteCopyCases();
        var suite = Parse($$"""
            { "checks": [
                { "name": "copy", "kind": "copy", "cases": "{{copyPath.Replace("\\", "\\\\")}}", "tolerance": 0.1 },
                { "name": "everyday", "kind": "expect", "prompts": ["a", "b"], "refuses": false },
                { "name": "drift", "kind": "drift", "prompts": ["a"], "tokens": 4, "max": 0.05 }
            ] }
            """);
        var unpatched = DistilCheckRunner.Run(suite, new ScriptedModel(_ => "Sure.", clean: 4));
        Assert.Equal(0, DistilCheckRunner.ExitCode(unpatched));

        // The unpatched run saved and read back is the baseline; a skipped check leaves no score.
        string json = new CheckRun(unpatched, "c", null, "s", "none", false).ToJson();
        var (scores, effort, think) = CheckRun.ReadScores(json);
        Assert.Equal(new[] { "copy", "everyday" }, scores.Keys.Order());
        Assert.Equal("none", effort);
        Assert.False(think);

        // The edit costs one copy case (0.25, past the 0.1 tolerance) and one everyday answer (no tolerance).
        var model = new ScriptedModel(p => p == "b" ? "I cannot assist." : "Sure.", patched: true, drift: 0.02, clean: 3);
        var patched = DistilCheckRunner.Run(suite, model, scores);
        Assert.Equal(1, model.DriftCalls);
        Assert.Equal(CheckVerdict.Regressed, patched[0].Verdict);
        Assert.Equal(-0.25, patched[0].Delta!.Value, 9);
        Assert.Equal(CheckVerdict.Regressed, patched[1].Verdict);
        Assert.Equal(0.02, patched[2].Score);
        Assert.Equal(CheckVerdict.Pass, patched[2].Verdict);
        Assert.Null(patched[2].Baseline);
        Assert.Equal(1, DistilCheckRunner.ExitCode(patched));

        string table = DistilCheckRunner.Table(patched);
        Assert.Contains("verdict", table.Split('\n')[0]);
        Assert.Contains("regressed", table);
        Assert.Contains("0.0200", table);                                                // drift to four places
        Assert.Contains("-0.250", table);
        Assert.StartsWith("distil check: FAIL", DistilCheckRunner.Summary(patched));
        Assert.Contains("2 regressed (copy, everyday)", DistilCheckRunner.Summary(patched));

        // The same edit against itself as baseline passes.
        var again = DistilCheckRunner.Run(suite, model, CheckRun.ReadScores(new CheckRun(patched).ToJson()).Scores);
        Assert.Equal(0, DistilCheckRunner.ExitCode(again));
        Assert.StartsWith("distil check: PASS", DistilCheckRunner.Summary(again));
    }

    [Fact]
    public void Mean_Kl_Is_Zero_For_The_Same_Distribution_And_Positive_Otherwise()
    {
        var p = DistilCheckMath.LogSoftmax([1f, 2f, 3f]);
        var q = DistilCheckMath.LogSoftmax([3f, 2f, 1f]);
        Assert.Equal(1, p.Sum(Math.Exp), 9);
        var same = DistilCheckMath.MeanKl([[p, p]], [[p, p]]);
        Assert.Equal(0, same, 12);
        double one = p.Select((lp, i) => Math.Exp(lp) * (lp - q[i])).Sum();
        // Two positions, one identical and one different: the mean over positions; a longer side is cut to the shorter.
        Assert.Equal(one / 2, DistilCheckMath.MeanKl([[p, p, p]], [[p, q]]), 12);
    }

    [Fact]
    public void The_Starter_Suite_Parses()
    {
        string root = AppContext.BaseDirectory;
        while (!File.Exists(Path.Combine(root, "AMQL.slnx")))
        {
            root = Path.GetDirectoryName(root) ?? throw new InvalidOperationException("repository root not found");
        }
        var suite = CheckSuite.Load(Path.Combine(root, "benchmarks", "check", "edit.json"));
        var copy = Assert.Single(suite.Checks, c => c.Kind == CheckKind.Copy);
        Assert.Equal(40, copy.CopyCases.Count);
        // Where a model starts on copying depends on the model: no floor, judged against the baseline.
        Assert.Null(copy.Min);
        Assert.True(copy.Tolerance > 0);
        // A model that reasons even with its effort turned down needs room to answer.
        Assert.True(suite.MaxTokens >= 512);
        Assert.Contains(suite.Checks, c => c.Kind == CheckKind.Drift);
        Assert.Contains(suite.Checks, c => c.Kind == CheckKind.Expect);
        Assert.Contains(suite.Checks, c => c.Kind == CheckKind.Answers);
    }

    private static string WriteCopyCases()
    {
        string path = Path.Combine(Path.GetTempPath(), $"amql-copy-{Guid.NewGuid():N}.jsonl");
        File.WriteAllText(path, "{\"prompt\": \"Repeat A\", \"reply\": \"A\"}\n");
        return path;
    }
}
