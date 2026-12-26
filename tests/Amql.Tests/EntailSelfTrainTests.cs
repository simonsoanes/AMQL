using Amql.Cli;
using Amql.Entail;

namespace Amql.Tests;

public class EntailSelfTrainTests
{
    private static readonly Func<string, IReadOnlyList<string>> Chars = t => t.Select(c => c.ToString()).ToList();
    private static readonly SelfTrainSettings Small = new() { TrainCount = 30, DevCount = 10, TestCount = 20, ExploreStates = 1500, ExploreDepth = 12 };

    private static (EntailProgram, SelfTrainInterface) Load(string folder, string name)
    {
        var program = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", folder, name + ".entail.txt")));
        var path = EntailTests.RepoFile("scripts", "entail", folder, name + ".interface.json");
        return (program, SelfTrainInterface.Parse(File.ReadAllText(path), path));
    }

    // A program outside the cognition set with another input grammar: no frame, no digits, no value slots.
    private const string Tally = """
        program tally
        state plus, minus, ask, count, prev, out[10]
        token "+" means plus = 1
        token "-" means minus = 1
        token "?" means ask = 1
        carry prev from count
        entail count = prev when not plus, not minus
        entail count = prev + 1 when plus, prev <= 8
        entail count = prev - 1 when minus, prev >= 1
        for i in 0 to 9
            entail out[i] when ask, prev == i
            emit "{i}" when out[i]
        end
        """;

    private const string TallyInterface = """
        {
          "program": "tally", "description": "count people arriving and leaving a room",
          "length": [1, 4],
          "events": [
            { "role": "arrive", "encode": "+", "phrases": ["Someone came in.", "{who} arrived.", "Another guest walked in."] },
            { "role": "leave", "encode": "-", "phrases": ["Someone left.", "{who} went home.", "One guest walked out."] }
          ],
          "query": { "encode": "?", "phrases": ["How many are in the room?", "How many guests are here now?"] },
          "domains": [
            { "family": "party", "who": ["Ann", "Bo"] }, { "family": "meeting", "who": ["the chair", "Kim"] },
            { "family": "shop", "who": ["a customer", "the courier"] }, { "family": "class", "who": ["a pupil", "the teacher"] }
          ]
        }
        """;

    [Theory]
    [InlineData("memory", "ledger")]
    [InlineData("reasoning", "goal-stack")]
    [InlineData("reasoning", "answer-lock")]
    public void CognitionInterfacesMatchTheirPrograms(string folder, string name)
    {
        var (program, face) = Load(folder, name);
        var contract = EntailSelfTrain.Contract(program, face, Small, Chars);
        Assert.Equal(EntailCallKind.Callable, contract.Kind);
        Assert.Empty(contract.Problems);
        Assert.NotEmpty(contract.Probes);
        // Every probe exploration reports really answers that way.
        foreach (var (input, output) in contract.Probes)
            Assert.Equal(output, EntailInterpreter.Answer(program, Chars(input), 8));
    }

    [Fact]
    public void GeneratedRecordsAreExecutedCheckedAndSplitByFamily()
    {
        var programs = new[] { Load("memory", "ledger"), Load("reasoning", "goal-stack"), Load("reasoning", "answer-lock") };
        var (accepted, rejected, shortages) = EntailSelfTrain.Generate(programs, Small, Chars);
        Assert.Empty(shortages);
        Assert.Equal(Small.TrainCount + Small.DevCount + Small.TestCount, accepted.Count);

        // Positives: the recorded answer is the interpreter's, from the facts' own encodings, and valid.
        foreach (var r in accepted.Where(r => r.Kind.StartsWith("execute")))
        {
            var (program, face) = programs.Single(p => p.Item2.Label == r.Candidate);
            Assert.Equal(face.Frame + string.Concat(r.Facts.Select(f => f.Encoded)) + face.QueryEncode, r.Encoded);
            Assert.Equal(r.Observed, EntailInterpreter.Answer(program, Chars(r.Encoded!), 8));
            Assert.DoesNotContain(r.Observed, face.Invalid);
            foreach (var f in r.Facts)
                Assert.Contains(f.Evidence, r.Request);
        }
        // Clarifications name what is missing and never carry an answer.
        var clarify = accepted.Where(r => r.Class == SelfTrainLabels.Clarify).ToList();
        Assert.NotEmpty(clarify);
        Assert.All(clarify, r => { Assert.NotEmpty(r.Missing); Assert.Null(r.Observed); Assert.NotNull(r.Candidate); });
        Assert.Contains(accepted, r => r.Class == SelfTrainLabels.Normal && r.Kind == "quoted");
        // Minimal pairs: a clarification's complete twin (same group, its facts plus the missing one) is a positive in the same split.
        var twins = accepted.Where(r => r.Kind == "execute-twin").ToList();
        Assert.NotEmpty(twins);
        foreach (var t in twins)
        {
            var c = Assert.Single(clarify, r => r.Group == t.Group && r.Split == t.Split && t.Request.EndsWith(r.Request.Split(". ")[^1]) &&
                                                r.Facts.All(f => t.Request.Contains(f.Evidence)));
            Assert.All(c.Missing, m => Assert.Contains(t.Facts, f => f.Role == m));
        }

        // No request twice, anywhere; held-out families never reach train.
        Assert.Equal(accepted.Count, accepted.Select(r => EntailSelfTrain.Normalize(r.Request)).Distinct().Count());
        foreach (var (_, face) in programs)
        {
            var families = EntailSelfTrain.AssignFamilies(face);
            var test = families.Where(f => f.Value == "test").Select(f => f.Key).ToHashSet();
            Assert.NotEmpty(test);
            Assert.DoesNotContain(accepted, r => r.Split == "train" && (r.Candidate == face.Label) && test.Contains(r.Family));
        }
        Assert.All(rejected, r => Assert.Contains(r.Reason, new[] { "duplicate", "result-invalid", "silent", "not-actually-missing" }));
    }

    [Fact]
    public void SameSeedSameData()
    {
        var programs = new[] { Load("memory", "ledger") };
        var a = EntailSelfTrain.Generate(programs, Small, Chars).Accepted.Select(r => r.Request);
        var b = EntailSelfTrain.Generate(programs, Small, Chars).Accepted.Select(r => r.Request);
        Assert.Equal(a, b);
    }

    [Fact]
    public void AnUnseenGrammarNeedsNoCodeChange()
    {
        var program = EntailCompiler.Compile(Tally);
        var face = SelfTrainInterface.Parse(TallyInterface, "tally.interface.json");
        var contract = EntailSelfTrain.Contract(program, face, Small, Chars);
        Assert.Empty(contract.Problems);
        var (accepted, _, shortages) = EntailSelfTrain.Generate(new[] { (program, face) }, Small, Chars);
        Assert.Contains(accepted, r => r.Kind == "execute");
        // No required fact: no clarification class, and no shortage for one.
        Assert.DoesNotContain(accepted, r => r.Class == SelfTrainLabels.Clarify);
        foreach (var r in accepted.Where(r => r.Kind == "execute"))
        {
            int count = r.Facts.Aggregate(0, (n, f) => f.Role == "arrive" ? Math.Min(n + 1, 9) : Math.Max(n - 1, 0));
            Assert.Equal(count.ToString(), r.Observed);   // an independent reference computation
        }
        Assert.DoesNotContain(shortages, s => s.Contains("clarify"));
    }

    [Fact]
    public void AControllerIsRefusedWithAReason()
    {
        var program = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "reasoning", "commit.entail.txt")));
        var contract = EntailSelfTrain.Contract(program, null, Small, Chars);
        Assert.Equal(EntailCallKind.Controller, contract.Kind);
        Assert.Contains("shapes the model's own reply", contract.Unsupported);
    }

    [Fact]
    public void AProgramThatAnswersByPreferringIsCallable()
    {
        // Beside an emit, preferences are proposed answers (read as said) and a mask only keeps the model to them.
        var program = EntailCompiler.Compile("""
            program offer
            state ask
            token "?" means ask = 1
            state say
            token "!" means say = 1
            emit "7" when say
            prefer "7" at 0.1 when ask
            forbid "8" when ask
            """);
        Assert.Equal(EntailCallKind.Callable, EntailSelfTrain.Classify(program).Kind);
        Assert.Equal("7", EntailInterpreter.Answer(program, ["?"], 1, proposals: true));
        Assert.Equal("", EntailInterpreter.Answer(program, ["?"], 1));
    }

    [Fact]
    public void DuplicatesKeepSymbols()
    {
        Assert.NotEqual(EntailSelfTrain.Normalize("( [ ) ] Is it balanced?"), EntailSelfTrain.Normalize("{ [ ( ] } Is it balanced?"));
        Assert.Equal(EntailSelfTrain.Normalize("Add 5. What now?"), EntailSelfTrain.Normalize("add 5   what now"));
    }

    [Theory]
    [InlineData("calculator")]
    [InlineData("calendar")]
    [InlineData("programmer")]
    [InlineData("boolean")]
    [InlineData("brackets")]
    [InlineData("reverse")]
    public void TheQwen4AdaptersHaveInterfacesThatParse(string name)
    {
        var path = EntailTests.RepoFile("scripts", "entail", name + ".interface.json");
        var face = SelfTrainInterface.Parse(File.ReadAllText(path), path);
        Assert.Equal(name, face.Program);
        Assert.Equal("SAY=1", face.Constants);
    }

    [Fact]
    public void AnEncodingTheProgramCannotReadIsAProblem()
    {
        var program = EntailCompiler.Compile(Tally);
        var face = SelfTrainInterface.Parse(TallyInterface.Replace("\"encode\": \"-\"", "\"encode\": \"~\""), "bad.json");
        var contract = EntailSelfTrain.Contract(program, face, Small, Chars);
        Assert.Contains(contract.Problems, p => p.Contains("'~'"));
    }

    [Fact]
    public void AMissingInterfaceGetsASkeleton()
    {
        var program = EntailCompiler.Compile(Tally);
        var contract = EntailSelfTrain.Contract(program, null, Small, Chars);
        Assert.Contains(contract.Problems, p => p.Contains("no interface file"));
        var skeleton = EntailSelfTrain.Skeleton(program, contract);
        Assert.Equal("tally", (string?)skeleton["program"]);
        Assert.NotNull((string?)skeleton["_found"]!["shortestAnsweringInput"]);
    }

    [Theory]
    [InlineData("{ \"program\": \"x\", \"description\": \"d\", \"events\": [ { \"role\": \"r\", \"encode\": \"{n}\", \"phrases\": [\"p {n}\"] } ], \"query\": { \"encode\": \"?\", \"phrases\": [\"q\"] } }", "not a declared value")]
    [InlineData("{ \"program\": \"x\", \"description\": \"d\", \"values\": { \"n\": [0, 3] }, \"events\": [ { \"role\": \"r\", \"encode\": \"{n}\", \"phrases\": [\"no number\"] } ], \"query\": { \"encode\": \"?\", \"phrases\": [\"q\"] } }", "does not state {n}")]
    [InlineData("{ \"program\": \"x\", \"description\": \"d\", \"events\": [ { \"role\": \"r\", \"encode\": \"+\", \"phrases\": [\"{who} came\"] } ], \"query\": { \"encode\": \"?\", \"phrases\": [\"q\"] } }", "neither a value nor a word")]
    [InlineData("not json", "not a JSON object")]
    public void MalformedInterfacesAreRefused(string json, string message)
    {
        var e = Assert.Throws<InvalidDataException>(() => SelfTrainInterface.Parse(json, "x.json"));
        Assert.Contains(message, e.Message);
    }

    [Fact]
    public void AnUnreachableQuotaIsReportedNotPadded()
    {
        var program = EntailCompiler.Compile(Tally);
        // One family, one phrase each, at most one event: only a handful of distinct requests exist.
        var face = SelfTrainInterface.Parse("""
            { "program": "tally", "description": "count", "length": [1, 1],
              "events": [ { "role": "arrive", "encode": "+", "phrases": ["Someone came in."] } ],
              "query": { "encode": "?", "phrases": ["How many?"] } }
            """, "tiny.json");
        var (accepted, rejected, shortages) = EntailSelfTrain.Generate(new[] { (program, face) },
            new SelfTrainSettings { TrainCount = 20, DevCount = 0, TestCount = 0, AttemptsPerRecord = 20 }, Chars);
        Assert.NotEmpty(shortages);
        Assert.Contains(rejected, r => r.Reason == "duplicate");
        Assert.Equal(accepted.Count, accepted.Select(r => EntailSelfTrain.Normalize(r.Request)).Distinct().Count());
    }

    [Fact]
    public void GenerationCanBeCancelled()
    {
        using var cancel = new CancellationTokenSource();
        cancel.Cancel();
        Assert.Throws<OperationCanceledException>(() => EntailSelfTrain.Generate(new[] { Load("memory", "ledger") }, Small, Chars, cancel.Token));
    }

    [Theory]
    // Two template shapes: the label goes after different prompt endings.
    [InlineData("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>")]
    [InlineData("<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n")]
    public void LabelsAreSingleTokensAfterThePrompt(string rendered)
    {
        int[] Encode(string t) => t.Select(c => (int)c).ToArray();   // one token per character
        var labels = EntailSelfTrain.ChooseLabels(new[] { "ledger", "goal_stack", "logbook" }, Encode, rendered);
        Assert.Equal("L", labels.ByClass["ledger"]);
        Assert.Equal("G", labels.ByClass["goal_stack"]);
        Assert.Equal("O", labels.ByClass["logbook"]);   // L is taken; the next letter of its name
        Assert.Equal("Q", labels.ByClass[SelfTrainLabels.Clarify]);
        Assert.Equal("N", labels.ByClass[SelfTrainLabels.Normal]);
        Assert.Equal(labels.ByClass.Count, labels.ByClass.Values.Distinct().Count());
    }

    [Fact]
    public void ALabelThatMergesWithThePromptIsSkipped()
    {
        // A tokenizer that merges "\nL" into one token, and has no single token for anything but L, G, Q, N, X.
        int[] Encode(string t)
        {
            var ids = new List<int>();
            for (int i = 0; i < t.Length; i++)
            {
                if (t[i] == '\n' && i + 1 < t.Length && t[i + 1] == 'L') { ids.Add(1000); i++; continue; }
                ids.Add("LGQNX".Contains(t[i]) || !char.IsAsciiLetterUpper(t[i]) ? t[i] : -1);
                if (ids[^1] == -1) { ids[^1] = t[i]; ids.Add(t[i]); }   // other capitals are two tokens
            }
            return ids.ToArray();
        }
        var labels = EntailSelfTrain.ChooseLabels(new[] { "ledger" }, Encode, "prompt\n");
        Assert.NotEqual("L", labels.ByClass["ledger"]);
        Assert.Throws<InvalidOperationException>(() => EntailSelfTrain.ChooseLabels(new[] { "a", "b", "c", "d" }, Encode, "prompt\n"));
    }

    [Fact]
    public void TheStudentPromptListsEveryChoiceAndOnlyTheRequest()
    {
        var (_, ledger) = Load("memory", "ledger");
        var (_, stack) = Load("reasoning", "goal-stack");
        var labels = new SelfTrainLabels(new Dictionary<string, string> { ["ledger"] = "L", ["goal_stack"] = "G", ["clarify"] = "Q", ["normal"] = "N" });
        var prompt = EntailSelfTrain.StudentPrompt(new[] { ledger, stack }, labels, "I had 3 pens.", new Random(1));
        foreach (var expected in new[] { "L = ", "G = ", "Q = ", "N = ", "Request: I had 3 pens." })
            Assert.Contains(expected, prompt);
        Assert.DoesNotContain("@2L", prompt);   // no program syntax reaches the student
        var record = new SelfTrainRecord("id", "train", "g", "f", "ledger", "ledger", "r", Array.Empty<SelfTrainFact>(), "@2L", "3", Array.Empty<string>(), "execute");
        var line = EntailSelfTrain.TrainingLine(record, "rendered", labels);
        Assert.Equal("L", (string?)line["completion"]);
        Assert.Equal(1, (int)line["max_tokens"]!);
    }

    // ── The routine: scoring a candidate's report, choosing on dev, the gate on the sealed test, finding what to teach.

    private static string RoutineFixture(string dir, params (string Id, string Expected, string Before, string After)[] cases)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "labels.json"),
            """{"labels":{"ledger":"L","goal-stack":"G","clarify":"Q","normal":"N"}}""");
        var eval = new System.Text.Json.Nodes.JsonArray(cases.Select(c => (System.Text.Json.Nodes.JsonNode?)new System.Text.Json.Nodes.JsonObject
        {
            ["id"] = c.Id, ["expected"] = c.Expected, ["before"] = c.Before, ["after"] = c.After,
        }).ToArray());
        string report = Path.Combine(dir, "report.json");
        File.WriteAllText(report, new System.Text.Json.Nodes.JsonObject { ["eval"] = eval }.ToJsonString());
        return report;
    }

    [Fact]
    public void A_routine_scores_only_its_split_reads_the_first_word_and_counts_false_executions()
    {
        string dir = Path.Combine(Path.GetTempPath(), "st-routine-" + Guid.NewGuid().ToString("N"));
        try
        {
            string report = RoutineFixture(dir,
                ("dev-1", "L", "N", "L and more"), ("dev-2", "Q", "L", "Q"), ("dev-3", "N", "G", "N"),
                ("test-1", "Q", "L", "G"), ("test-2", "N", "N", "L"), ("test-3", "L", "L", "L"));
            var devBefore = SelfTrainRun.ScoreOf(dir, report, "dev", "before");
            var devAfter = SelfTrainRun.ScoreOf(dir, report, "dev", "after");
            var testAfter = SelfTrainRun.ScoreOf(dir, report, "test", "after");
            Assert.Equal((0, 3, 1, 1), (devBefore.Correct, devBefore.Of, devBefore.IncompleteExecuted, devBefore.OrdinaryExecuted));
            Assert.Equal((3, 3, 0, 0), (devAfter.Correct, devAfter.Of, devAfter.IncompleteExecuted, devAfter.OrdinaryExecuted));
            Assert.Equal((1, 3, 1, 1), (testAfter.Correct, testAfter.Of, testAfter.IncompleteExecuted, testAfter.OrdinaryExecuted));
            Assert.Equal((1, 1), testAfter.Classes["ledger"]);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static SelfTrainRun.Score S(int correct, int of, int incomplete = 0, int ordinary = 0, params (string, int, int)[] classes) =>
        new(correct, of, classes.ToDictionary(c => c.Item1, c => (c.Item2, c.Item3)), incomplete, ordinary);

    [Fact]
    public void The_winner_is_best_on_dev_then_fewest_false_executions_then_first()
    {
        Assert.Equal(1, SelfTrainRun.PickWinner([S(70, 84), S(80, 84), S(79, 84)]));
        Assert.Equal(2, SelfTrainRun.PickWinner([S(80, 84, 2), S(80, 84, 1, 1), S(80, 84, 1, 0)]));
        Assert.Equal(0, SelfTrainRun.PickWinner([S(80, 84), S(80, 84)]));
        // With a floor, a candidate that clears it beats a higher score that leaves a class behind.
        Assert.Equal(1, SelfTrainRun.PickWinner([S(50, 60, 0, 0, ("ledger", 1, 9)), S(49, 59, 0, 0, ("ledger", 9, 9), ("clarify", 7, 12))], 0.5));
    }

    [Fact]
    public void The_gate_needs_a_gain_no_class_collapse_and_no_new_false_executions()
    {
        var gate = new SelfTrainRun.Gate();
        var before = S(20, 36, 3, 2, ("clarify", 4, 9), ("ledger", 3, 6));
        Assert.True(SelfTrainRun.Check(before, S(33, 35, 2, 0, ("clarify", 8, 8), ("ledger", 6, 6)), gate, out var none));
        Assert.Empty(none);

        Assert.False(SelfTrainRun.Check(before, S(21, 36, 0, 0, ("clarify", 8, 9), ("ledger", 6, 6)), gate, out var small));
        Assert.Contains(small, r => r.Contains("not 5% above"));

        // The 0.8B seed that lost clarify: a big overall gain that the gate still refuses.
        Assert.False(SelfTrainRun.Check(before, S(27, 35, 8, 0, ("clarify", 0, 8), ("ledger", 6, 6)), gate, out var collapse));
        Assert.Contains(collapse, r => r.StartsWith("clarify fell"));
        Assert.Contains(collapse, r => r.StartsWith("more incomplete"));

        // The 0.8B candidate that passed before the floor: 29/36, but it never picks ledger.
        Assert.False(SelfTrainRun.Check(before, S(29, 36, 0, 0, ("clarify", 7, 8), ("ledger", 0, 5)), gate, out var floor));
        Assert.Contains("ledger is 0/5, below the floor of 50%", floor.Select(r => r.Replace("50 %", "50%")));

        Assert.False(SelfTrainRun.Check(before, S(0, 0), gate, out var noTest));
        Assert.Contains(noTest, r => r.Contains("empty"));
    }

    [Fact]
    public void Discover_finds_adapters_with_an_interface_and_names_those_without()
    {
        string root = Path.Combine(Path.GetTempPath(), "st-discover-" + Guid.NewGuid().ToString("N"));
        try
        {
            foreach (var (name, face) in new[] { ("ledger", "program.interface.json"), ("goal-stack", "goal-stack.interface.json"), ("calc", null), ("lora", "") })
            {
                string d = Path.Combine(root, name);
                Directory.CreateDirectory(d);
                if (face != "")
                    File.WriteAllText(Path.Combine(d, "program.entail.txt"), "x");
                if (face is { Length: > 0 })
                    File.WriteAllText(Path.Combine(d, face), "{}");
            }
            var (programs, interfaces) = SelfTrainRun.Discover(Directory.GetDirectories(root).Order(), out var missing);
            Assert.Equal(["goal-stack", "ledger"], programs.Select(p => Path.GetFileName(Path.GetDirectoryName(p))));
            Assert.Equal(2, interfaces.Count);
            Assert.Equal(["calc"], missing);
            string hash = SelfTrainRun.TeachingHash(programs, interfaces);
            Assert.Equal(hash, SelfTrainRun.TeachingHash(programs.AsEnumerable().Reverse(), interfaces.AsEnumerable().Reverse()));
            File.WriteAllText(interfaces[0], "{\"changed\":1}");
            Assert.NotEqual(hash, SelfTrainRun.TeachingHash(programs, interfaces));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
