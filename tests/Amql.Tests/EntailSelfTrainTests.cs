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
}
