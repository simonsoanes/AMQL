using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Entail.Authoring;

namespace Amql.Tests;

// CPU-only, deterministic: recorded replies, no model and no serving engine.
public class EntailAuthorTests
{
    private static readonly AuthorLimits Limits = new();

    private static string Example(params string[] parts) => EntailTests.RepoFile(["examples", "entail-author", .. parts]);

    private static string TinyTokenizer => EntailTests.RepoFile("tests", "Amql.Tests", "fixtures", "qwen-lm-tiny");

    private static AuthorContract Load(params string[] parts) => AuthorContract.Parse(File.ReadAllText(Example(parts)));

    private static AuthorReplayProposer Replies(params string[] parts) => AuthorReplayProposer.FromJsonl(File.ReadAllText(Example(parts)));

    private static string TempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "amql-author-test-" + Guid.NewGuid().ToString("N")[..10]);
        return dir;
    }

    /// <summary>The translator alone, independent of any task: every operator, lowered, compiled and run, against direct evaluation.</summary>
    [Theory]
    [InlineData("dd", "digit", "min(9, abs(a - b) + max(a, b) - min(a, b))")]
    [InlineData("dd", "bool", "a < b or a == b and not (a != 3)")]
    [InlineData("bd", "digit", "if(a, b, 9 - b)")]
    [InlineData("bb", "bool", "a == b")]
    [InlineData("ddd", "bool", "a + b >= c and c > 0")]
    [InlineData("b", "bool", "a")]
    [InlineData("dd", "digit", "max(a, b, 3) - min(a, b, 3)")]
    public void LoweringMatchesDirectEvaluationOnEveryTuple(string types, string output, string expression)
    {
        var slots = types.Select(c => c == 'b' ? AuthorType.Bool : AuthorType.Digit).ToList();
        var want = output == "bool" ? AuthorType.Bool : AuthorType.Digit;
        var parsed = AuthorParser.Parse(expression, AuthorScope.Local(slots), want, Limits);
        var source = AuthorLowering.Source("lowering_test", slots, want, parsed.Root, AuthorFrame.Default, Limits.MaxProgramChars);
        var program = EntailCompiler.Compile(source);
        foreach (var xs in AuthorDomain.Tuples(slots))
        {
            int expected = AuthorEval.Run(parsed.Root, xs, Limits.IntermediateBound);
            if (want == AuthorType.Digit && expected is < 0 or > 9)
                continue;
            Assert.Equal(expected.ToString(), EntailInterpreter.Answer(program, AuthorFrame.Default.Write(xs).Select(c => c.ToString()), 2));
        }
    }

    [Fact]
    public void SharedSubexpressionsAreOneNode()
    {
        var parsed = AuthorParser.Parse("abs(a - b) + abs(a - b)", AuthorScope.Local([AuthorType.Digit, AuthorType.Digit]), AuthorType.Digit, Limits);
        Assert.Equal(5, AuthorTree.Order(parsed.Root).Count); // a, b, a-b, abs, +
    }

    // ── the worked fixture ──

    [Fact]
    public async Task TheWorkedFixtureQualifiesExportsAndReopens()
    {
        var contract = Load("entry_permission.json");
        string dir = TempDir(), outDir = TempDir();
        try
        {
            var outcome = await AuthorRunner.RunAsync(contract, Replies("entry_permission.replies.jsonl"), new AuthorRunOptions { Search = "off", Tokenizer = TinyTokenizer }, dir);
            Assert.Equal("qualified", outcome.Status);
            Assert.Equal(0, outcome.ExitCode);
            Assert.Equal("verified", (string?)outcome.State["operations"]!["anyvalid"]);
            Assert.Equal("verified", (string?)outcome.State["operations"]!["unblocked"]);
            Assert.Equal("replay", (string?)outcome.State["plan_source"]);
            Assert.Equal(8, (int)outcome.State["qualification"]!["tuples"]!);
            Assert.Equal(8, (int)outcome.State["qualification"]!["adapter_tuples"]!);
            var attempts = AuthorRunner.ReadAttempts(dir);
            Assert.All(attempts.Where(a => (string?)a["kind"] == "rule"), a => Assert.Equal(4, (int)a["check"]!["tuples"]!));

            var export = AuthorRunner.Export(dir, outDir, TinyTokenizer);
            Assert.Equal("structured-only", (string?)export["training_handoff"]!["status"]);
            Assert.False((bool)export["active"]!);
            // Reopened from disk, through the partner's tokens, it answers all eight cases and nothing else.
            using var adapter = EntailSparseAdapter.Open(outDir, TinyTokenizer);
            var tokenizer = Amql.Hf.HfTokenizer.FromModelDir(TinyTokenizer);
            var goal = contract.GoalTable;
            int i = 0;
            foreach (var xs in AuthorDomain.Tuples(contract.InputTypes))
            {
                adapter.Reset();
                var verdict = adapter.Prefill(tokenizer.EncodeToIds(contract.Frame.Write(xs)).ToArray());
                Assert.Equal(tokenizer.EncodeToIds(goal[i++].ToString()).Single(), verdict.Say);
            }
            // Export writes only to a new destination.
            Assert.Throws<AuthorException>(() => AuthorRunner.Export(dir, outDir, TinyTokenizer));
        }
        finally
        {
            Clean(dir, outDir);
        }
    }

    [Fact]
    public async Task TheWrongWiringIsACompositionFailureWithItsWitnessAndKeepsBothOperations()
    {
        var contract = Load("entry_permission.json");
        string dir = TempDir();
        try
        {
            var outcome = await AuthorRunner.RunAsync(contract, Replies("entry_permission.wrong.jsonl"), new AuthorRunOptions { Search = "off" }, dir);
            Assert.Equal("unresolved", outcome.Status);
            Assert.Equal(3, outcome.ExitCode);
            Assert.Equal("verified", (string?)outcome.State["operations"]!["anyvalid"]);
            Assert.Equal("verified", (string?)outcome.State["operations"]!["unblocked"]);
            var plan = outcome.State["plan_first"]!;
            Assert.StartsWith("composition:", (string?)plan["diagnostic"]);
            Assert.Equal("[0,0,1]", plan["witness"]!["input"]!.ToJsonString());
            Assert.Equal(0, (int)plan["witness"]!["expected"]!);
            Assert.Equal(1, (int)plan["witness"]!["actual"]!);
            Assert.False(File.Exists(Path.Combine(dir, AuthorRunner.CandidateDir, "program.entail.txt")));
        }
        finally
        {
            Clean(dir);
        }
    }

    [Fact]
    public async Task SearchRepairsTheWrongWiring()
    {
        var contract = Load("entry_permission.json");
        string dir = TempDir();
        try
        {
            var outcome = await AuthorRunner.RunAsync(contract, Replies("entry_permission.wrong.jsonl"), new AuthorRunOptions { Search = "on-failure" }, dir);
            Assert.Equal("qualified", outcome.Status);
            Assert.Equal("search", (string?)outcome.State["plan_source"]);
        }
        finally
        {
            Clean(dir);
        }
    }

    // ── generality and regression ──

    public static TheoryData<string> Goals => new() { "routes", "exclusive", "distance", "spread", "threshold" };

    /// <summary>The recorded control plans of the prototype (docs/entail-decomposition-results.json) pass on every tuple.</summary>
    [Theory]
    [MemberData(nameof(Goals))]
    public async Task RecordedControlPlansQualify(string goal)
    {
        var contract = Load("decomposition", goal + ".json");
        string dir = TempDir();
        try
        {
            var outcome = await AuthorRunner.RunAsync(contract, Replies("decomposition", goal + ".control.jsonl"), new AuthorRunOptions { Search = "off" }, dir);
            Assert.Equal("qualified", outcome.Status);
            Assert.Equal(6, ((JsonObject)outcome.State["operations"]!).Count(kv => (string?)kv.Value == "verified"));
        }
        finally
        {
            Clean(dir);
        }
    }

    /// <summary>The model's own first plans are judged as the prototype judged them: one of five exact (spread).</summary>
    [Fact]
    public async Task RecordedModelPlansMatchThePrototypesVerdicts()
    {
        var results = JsonNode.Parse(File.ReadAllText(EntailTests.RepoFile("docs", "entail-decomposition-results.json")))!["goals"]!;
        int exact = 0;
        foreach (var goal in new[] { "routes", "exclusive", "distance", "spread", "threshold" })
        {
            var contract = Load("decomposition", goal + ".json");
            string dir = TempDir();
            try
            {
                var outcome = await AuthorRunner.RunAsync(contract, Replies("decomposition", goal + ".plan.jsonl"), new AuthorRunOptions { Search = "off" }, dir);
                bool passed = outcome.Status == "qualified";
                var recorded = results[goal]!["plan"]!;
                Assert.Equal((int?)recorded["errors"] == 0, passed);
                exact += passed ? 1 : 0;
            }
            finally
            {
                Clean(dir);
            }
        }
        Assert.Equal(1, exact);
    }

    [Theory]
    [MemberData(nameof(Goals))]
    public void SearchSolvesEachGoalWithinTheDefaultBudget(string goal)
    {
        var o = JsonNode.Parse(File.ReadAllText(Example("decomposition", goal + ".json")))!.AsObject();
        if (Environment.GetEnvironmentVariable("AMQL_AUTHOR_MEASURE") is { } m)
            o["limits"] = JsonNode.Parse($$"""{"search_candidates": {{m}}}""");
        var contract = AuthorContract.Parse(o.ToJsonString());
        var catalogue = VerifyAll(contract, "decomposition", "rules.jsonl");
        var found = AuthorEngine.Search(contract, catalogue, CancellationToken.None);
        Assert.True(found.Status == "found", $"{found.Status} after {found.Tried} candidates");
        Console.WriteLine($"search {goal}: {found.Tried} tried, {found.Pruned} pruned, {found.Distinct} distinct, {found.Seconds:F2}s: {found.Plan}");
        Assert.True(AuthorEngine.Compose(contract, catalogue, found.Plan!).Check.Passed);
    }

    /// <summary>A goal added from a data file alone: three mixed-type inputs, an asymmetric tree the old pair search cannot express.</summary>
    [Fact]
    public void ANewGoalFromDataAloneIsSolvedBySearch()
    {
        var contract = Load("gated_gap.json");
        var catalogue = VerifyAll(contract, "decomposition", "rules.jsonl");
        var found = AuthorEngine.Search(contract, catalogue, CancellationToken.None);
        Assert.Equal("found", found.Status);
        var composed = AuthorEngine.Compose(contract, catalogue, found.Plan!);
        Assert.True(composed.Check.Passed);
        Assert.True(AuthorEngine.Qualify(contract, composed.Inlined!, null, CancellationToken.None).Passed);
    }

    [Fact]
    public void ARepeatedInputAndAUnaryChainCompose()
    {
        var contract = Load("gated_gap.json");
        var catalogue = VerifyAll(contract, "decomposition", "rules.jsonl");
        // large(gap(left, left)) is always false: a valid repeated-input plan that fails the goal with a witness.
        var wrong = AuthorEngine.Compose(contract, catalogue, "both(large(gap(a, a)), c)");
        Assert.False(wrong.Check.Passed);
        Assert.NotNull(wrong.Check.Witness);
        Assert.True(AuthorEngine.Compose(contract, catalogue, "both(large(gap(left, right)), armed)").Check.Passed);
    }

    private static Dictionary<string, AuthorVerified> VerifyAll(AuthorContract contract, params string[] replies)
    {
        var catalogue = new Dictionary<string, AuthorVerified>(StringComparer.Ordinal);
        foreach (var line in File.ReadAllLines(Example(replies)).Where(l => l.Length > 0))
        {
            var o = JsonNode.Parse(line)!;
            if (contract.Operation((string)o["target"]!) is not { } op)
                continue;
            var (check, v) = AuthorEngine.VerifyOperation(contract, op, (string)o["expression"]!);
            Assert.True(check.Passed, check.Diagnostic);
            catalogue[op.Id] = v!;
        }
        return catalogue;
    }

    // ── negative and mutation tests ──

    [Theory]
    [InlineData("\"extra\": 1,", "unknown field 'extra'")]
    [InlineData("\"version\": 2,", "$.version")]
    public void AContractWithAnUnknownOrWrongFieldIsRefused(string insert, string expected)
    {
        string json = File.ReadAllText(Example("entry_permission.json")).Replace("\"version\": 1,", insert.StartsWith("\"version\"") ? insert : "\"version\": 1, " + insert);
        var problems = new List<string>();
        Assert.Null(AuthorContract.TryParse(json, problems));
        Assert.Contains(problems, p => p.Contains(expected));
    }

    [Theory]
    [InlineData("[0,0,1,0,1,0,1]", "7 entries")]
    [InlineData("[0,0,1,0,1,0,1,2]", "outside the result's domain")]
    public void AnIncompleteOrOutOfDomainTableIsRefused(string values, string expected)
    {
        var o = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json")))!.AsObject();
        o["checker"]!["values"] = JsonNode.Parse(values);
        var problems = new List<string>();
        Assert.Null(AuthorContract.TryParse(o.ToJsonString(), problems));
        Assert.Contains(problems, p => p.Contains(expected));
    }

    [Fact]
    public void DuplicateReservedAndCollidingNamesAreRefused()
    {
        var o = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json")))!.AsObject();
        o["inputs"]![1]!["name"] = "badge";
        o["inputs"]![2]!["name"] = "max";
        o["operations"]![1]!["id"] = "anyvalid";
        var problems = new List<string>();
        Assert.Null(AuthorContract.TryParse(o.ToJsonString(), problems));
        Assert.Contains(problems, p => p.Contains("used twice"));
        Assert.Contains(problems, p => p.Contains("not a usable name"));
        Assert.Contains(problems, p => p.Contains("collides"));
    }

    [Fact]
    public void ABuiltinCheckerResolvesByIdentityAndAnUnknownOneIsRefused()
    {
        var o = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json")))!.AsObject();
        o["checker"] = JsonNode.Parse("""{"kind":"builtin","id":"parity","version":1}""");
        var contract = AuthorContract.Parse(o.ToJsonString());
        Assert.Equal([0, 1, 1, 0, 1, 0, 0, 1], contract.GoalTable);
        o["checker"] = JsonNode.Parse("""{"kind":"builtin","id":"oracle","version":1}""");
        var problems = new List<string>();
        Assert.Null(AuthorContract.TryParse(o.ToJsonString(), problems));
        Assert.Contains(problems, p => p.Contains("no built-in checker 'oracle'"));
    }

    [Theory]
    [InlineData("a + b", AuthorFault.TypeError)]                 // a number where a Boolean is wanted
    [InlineData("a and 1", AuthorFault.TypeError)]               // no implicit conversion
    [InlineData("a if b else a", AuthorFault.UnsupportedSyntax)] // not Python
    [InlineData("__import__('os')", AuthorFault.UnsupportedSyntax)]
    [InlineData("lambda: a", AuthorFault.UnsupportedSyntax)]
    [InlineData("c or a", AuthorFault.UnsupportedSyntax)]        // a slot the operation does not have
    [InlineData("a == b == a", AuthorFault.UnsupportedSyntax)]
    [InlineData("and(a, b)", AuthorFault.UnsupportedSyntax)]          // an infix word called like a function   // no chained comparisons
    public void ABadRuleIsRejectedWithItsFault(string expression, AuthorFault fault)
    {
        var contract = Load("entry_permission.json");
        var (check, verified) = AuthorEngine.VerifyOperation(contract, contract.Operation("anyvalid")!, expression);
        Assert.Null(verified);
        Assert.Equal(fault, check.Fault);
        Assert.StartsWith("$", check.Diagnostic);
    }

    [Fact]
    public void AWrongRuleGivesItsFirstCounterexample()
    {
        var contract = Load("entry_permission.json");
        var (check, verified) = AuthorEngine.VerifyOperation(contract, contract.Operation("unblocked")!, "a and b");
        Assert.Null(verified);
        Assert.Equal(AuthorFault.VerifierFailure, check.Fault);
        Assert.Equal([1, 0], check.Witness!.Input);
    }

    [Fact]
    public void APlanCallingAnUnverifiedOrUnknownOperationIsRefused()
    {
        var contract = Load("entry_permission.json");
        var only = VerifyOne(contract, "anyvalid", "a or b");
        Assert.False(AuthorEngine.Compose(contract, only, "unblocked(anyvalid(a,b),c)").Check.Passed);
        Assert.Contains("unknown operation 'unblocked'", AuthorEngine.Compose(contract, only, "unblocked(anyvalid(a,b),c)").Check.Diagnostic);
        Assert.Contains("unknown operation 'oracle'", AuthorEngine.Compose(contract, only, "oracle(a,b,c)").Check.Diagnostic);
    }

    [Fact]
    public void ADigitInputGivenANumberOutsideItsDomainIsABindingError()
    {
        var contract = Load("decomposition", "distance.json");
        var catalogue = VerifyAll(contract, "decomposition", "rules.jsonl");
        var composed = AuthorEngine.Compose(contract, catalogue, "capped(gap(a,b)+gap(c,d),9)");
        Assert.False(composed.Check.Passed);
        Assert.Contains("outside the domain of capped", composed.Check.Diagnostic);
    }

    [Fact]
    public void BudgetsAreEnforced()
    {
        var o = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json")))!.AsObject();
        o["limits"] = JsonNode.Parse("""{"max_nodes": 3}""");
        var contract = AuthorContract.Parse(o.ToJsonString());
        var (check, _) = AuthorEngine.VerifyOperation(contract, contract.Operation("anyvalid")!, "a or b or a or b");
        Assert.Equal(AuthorFault.BudgetExhausted, check.Fault);
        o["limits"] = JsonNode.Parse("""{"max_nodes": 100000000}""");
        var problems = new List<string>();
        Assert.Null(AuthorContract.TryParse(o.ToJsonString(), problems));
        Assert.Contains(problems, p => p.Contains("above the ceiling"));
    }

    [Fact]
    public void SearchStopsAtItsCandidateBudget()
    {
        var o = JsonNode.Parse(File.ReadAllText(Example("decomposition", "distance.json")))!.AsObject();
        o["limits"] = JsonNode.Parse("""{"search_candidates": 3}""");
        var contract = AuthorContract.Parse(o.ToJsonString());
        var found = AuthorEngine.Search(contract, VerifyAll(contract, "decomposition", "rules.jsonl"), CancellationToken.None);
        Assert.Equal("exhausted", found.Status);
        Assert.Equal(3, found.Tried);
    }

    // ── lifecycle ──

    [Fact]
    public async Task ACancelledRunResumesWithoutAskingAgain()
    {
        var contract = Load("entry_permission.json");
        string dir = TempDir();
        try
        {
            using var cts = new CancellationTokenSource();
            int asked = 0;
            var replay = Replies("entry_permission.replies.jsonl");
            // Answers the rules, then cancels before the plan.
            var first = new AuthorDelegateProposer("replay", async (r, c) =>
            {
                if (r.Kind == "plan")
                {
                    cts.Cancel();
                    c.ThrowIfCancellationRequested();
                }
                asked++;
                return await replay.ProposeAsync(r, c);
            });
            var stopped = await AuthorRunner.RunAsync(contract, first, new AuthorRunOptions { Search = "off" }, dir, cancel: cts.Token);
            Assert.Equal("cancelled", stopped.Status);
            Assert.Equal(5, stopped.ExitCode);
            Assert.Equal(2, asked);

            // Resumed: the two rules come from the record; only the plan is asked.
            var plans = Replies("entry_permission.replies.jsonl");
            var second = new AuthorDelegateProposer("replay", (r, c) =>
            {
                Assert.Equal("plan", r.Kind);
                return plans.ProposeAsync(r, c);
            });
            var resumed = await AuthorRunner.RunAsync(contract, second, new AuthorRunOptions { Search = "off" }, dir);
            Assert.Equal("qualified", resumed.Status);
            Assert.Equal(2, AuthorRunner.ReadAttempts(dir).Count(a => (bool?)a["replayed"] == true));
        }
        finally
        {
            Clean(dir);
        }
    }

    [Fact]
    public async Task ResumingWithChangedLimitsOrContractIsRefused()
    {
        var contract = Load("entry_permission.json");
        string dir = TempDir();
        try
        {
            await AuthorRunner.RunAsync(contract, Replies("entry_permission.replies.jsonl"), new AuthorRunOptions { Search = "off" }, dir);
            var o = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json")))!.AsObject();
            o["limits"] = JsonNode.Parse("""{"repairs": 1}""");
            var changed = await AuthorRunner.RunAsync(AuthorContract.Parse(o.ToJsonString()), Replies("entry_permission.replies.jsonl"), new AuthorRunOptions { Search = "off" }, dir);
            Assert.Equal("invalid", changed.Status);
            var other = await AuthorRunner.RunAsync(contract, Replies("entry_permission.replies.jsonl"), new AuthorRunOptions { Search = "only" }, dir);
            Assert.Equal("invalid", other.Status);
        }
        finally
        {
            Clean(dir);
        }
    }

    [Fact]
    public async Task ATamperedRunIsRefusedAtExport()
    {
        var contract = Load("entry_permission.json");
        string dir = TempDir(), outDir = TempDir();
        try
        {
            await AuthorRunner.RunAsync(contract, Replies("entry_permission.replies.jsonl"), new AuthorRunOptions { Search = "off" }, dir);
            string op = Path.Combine(dir, "catalogue", "unblocked.json");
            File.WriteAllText(op, File.ReadAllText(op).Replace("a and not b", "a and b"));
            var e = Assert.Throws<AuthorException>(() => AuthorRunner.Export(dir, outDir, null));
            Assert.Equal(AuthorFault.Tampered, e.Fault);
            Assert.False(Directory.Exists(outDir));

            File.WriteAllText(op, File.ReadAllText(op).Replace("a and b", "a and not b"));
            string contractFile = Path.Combine(dir, AuthorRunner.ContractFile);
            File.WriteAllText(contractFile, File.ReadAllText(contractFile).Replace("suspension blocks entry", "anything goes"));
            Assert.Equal(AuthorFault.Tampered, Assert.Throws<AuthorException>(() => AuthorRunner.Export(dir, outDir, null)).Fault);
        }
        finally
        {
            Clean(dir, outDir);
        }
    }

    [Fact]
    public async Task TwoRunsAtOnceShareNothing()
    {
        string a = TempDir(), b = TempDir();
        try
        {
            var results = await Task.WhenAll(
                AuthorRunner.RunAsync(Load("entry_permission.json"), Replies("entry_permission.replies.jsonl"), new AuthorRunOptions { Search = "off" }, a),
                AuthorRunner.RunAsync(Load("entry_permission.json"), Replies("entry_permission.wrong.jsonl"), new AuthorRunOptions { Search = "off" }, b));
            Assert.Equal("qualified", results[0].Status);
            Assert.Equal("unresolved", results[1].Status);
        }
        finally
        {
            Clean(a, b);
        }
    }

    [Fact]
    public void TheProposersReplyIsCleanedOfReasoningAndFences()
    {
        Assert.Equal("a or b", AuthorPrompts.Clean("<think>hmm</think>\n```python\na or b\n```"));
        Assert.Equal("unblocked(anyvalid(a,b),c)", AuthorPrompts.Clean("Plan: unblocked(anyvalid(a,b),c)"));
    }

    private static Dictionary<string, AuthorVerified> VerifyOne(AuthorContract contract, string id, string expression)
    {
        var (check, v) = AuthorEngine.VerifyOperation(contract, contract.Operation(id)!, expression);
        Assert.True(check.Passed);
        return new Dictionary<string, AuthorVerified>(StringComparer.Ordinal) { [id] = v! };
    }

    private static void Clean(params string[] dirs)
    {
        foreach (var d in dirs)
            if (Directory.Exists(d))
                Directory.Delete(d, recursive: true);
    }
}
