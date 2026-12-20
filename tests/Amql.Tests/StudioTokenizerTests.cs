using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Amql.Gui.Tokenizing;
using Amql.Gui.Training;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's Tokenizer page without its UI (src/Amql.Gui/Tokenizing, compiled into this project):
/// the amql-cli tokenizer arguments its settings become, the generator's log lines and the numbers they
/// build, the control requests and their answers, run folders, the change report and the re-training rule.
/// The contract is docs/tokenizer-generator.md.
/// </summary>
public sealed class StudioTokenizerTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-tok-" + Guid.NewGuid().ToString("N"));

    public StudioTokenizerTests() => Directory.CreateDirectory(_dir);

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

    private string Run(string name = "run")
    {
        string run = Path.Combine(_dir, name);
        Directory.CreateDirectory(run);
        return run;
    }

    // ── command lines ───────────────────────────────────────────────────────

    [Fact]
    public void Generate_WithDefaults_NamesOnlyTheDataAndTheRun()
    {
        var s = new TokenizerSettings { DataFiles = { "d.txt" }, RunDirectory = "runs/t" };
        Assert.Equal(new[] { "generate", "--data", "d.txt", "--out", "runs/t" }, TokenizerArguments.Start(s));
    }

    [Fact]
    public void Generate_WithEverythingChanged_SaysEachSetting()
    {
        var s = new TokenizerSettings
        {
            Container = "containers/new",
            DataFiles = { "a.txt", "b.jsonl" },
            RunDirectory = "runs/t",
            Level = TokenizerLevel.Phrases,
            VocabAuto = false,
            Vocab = 48000,
            MinVocab = 300,
            MaxVocab = 65536,
            Split = TokenizerSplit.Custom,
            SplitRegex = @"\p{L}+|\s+",
            DigitGroup = 1,
            Splitters = { ";", "::" },
            HardSplitters = new() { "\\n", "\\t" },
            MaxTokenBytes = 8,
            MaxWordBytes = 24,
            MaxWords = 2,
            MinCount = 5,
            Support = 50,
            Stages = { new TokenizerStage { Level = TokenizerLevel.Characters }, new TokenizerStage { Level = TokenizerLevel.Subwords, UntilVocab = "8000", MaxTokenBytes = 8 } },
            Normalizer = "none",
            Reserved = 32,
            SystemTokens = TokenizerSystemTokens.Set(TokenizerSystemTokens.SetGroup(TokenizerSystemTokens.Defaults(), "vision", true), null, "<|user|>"),
            UserTokens = { "AMQL" },
            NoChatTemplate = true,
            MaxEmbeddingShare = 0.2,
            TrainTokens = 1_000_000,
            Epochs = 3,
            Patience = 500,
            ReportEvery = 100,
            Hidden = 512,           // ignored: the container is read for the model's size
            ApplyAtEnd = true,
            ExtraArguments = "--seed 7",
        };
        Assert.Equal(new[]
        {
            "generate", "containers/new", "--data", "a.txt", "--data", "b.jsonl", "--out", "runs/t",
            "--level", "phrases", "--vocab", "48000", "--min-vocab", "300", "--max-vocab", "65536",
            "--split", @"regex:\p{L}+|\s+", "--digit-group", "1", "--splitter", ";", "--splitter", "::",
            "--hard-splitter", "\\n", "--hard-splitter", "\\t",
            "--max-token-bytes", "8", "--max-word-bytes", "24", "--max-words", "2", "--min-count", "5", "--support", "50",
            "--stage", "characters", "--stage", "subwords:8000:8",
            "--normalizer", "none", "--reserved", "32", "--system-token-group", "vision", "--system-token", "<|user|>", "--token", "AMQL",
            "--no-chat-template", "--max-embedding-share", "0.2", "--train-tokens", "1000000", "--epochs", "3",
            "--patience", "500", "--report-every", "100", "--apply", "--seed", "7",
        }, TokenizerArguments.Start(s));
    }

    [Fact]
    public void Generate_WithoutAContainer_TakesTheModelSizeFromTheSettings()
    {
        var s = new TokenizerSettings { DataFiles = { "d.txt" }, RunDirectory = "r", Hidden = 512, BodyParams = 20_000_000, Layers = 8, Untied = true, Context = 4096, ApplyAtEnd = true };
        // --body-params wins over --layers; --apply needs a container.
        Assert.Equal(new[] { "generate", "--data", "d.txt", "--out", "r", "--hidden", "512", "--body-params", "20000000", "--untied", "--context", "4096" }, TokenizerArguments.Start(s));
        s.BodyParams = null;
        Assert.Equal(new[] { "generate", "--data", "d.txt", "--out", "r", "--hidden", "512", "--layers", "8", "--untied", "--context", "4096" }, TokenizerArguments.Start(s));
        Assert.DoesNotContain(TokenizerArguments.Problems(s), p => p.Contains("layers") || p.Contains("sweet spot"));
        // The hidden size alone is not a model, and the sweet spot needs one.
        s.Layers = null;
        Assert.Contains(TokenizerArguments.Problems(s), p => p.Contains("layers"));
        Assert.Contains(TokenizerArguments.Problems(new TokenizerSettings { DataFiles = { "d.txt" }, RunDirectory = "r" }), p => p.Contains("sweet spot"));
        Assert.DoesNotContain(TokenizerArguments.Problems(new TokenizerSettings { DataFiles = { "d.txt" }, RunDirectory = "r", VocabAuto = false }), p => p.Contains("sweet spot"));
    }

    [Fact]
    public void Adapt_WithDefaults_GrowsInPlace()
    {
        var s = new TokenizerSettings { Mode = TokenizerMode.Adjust, Container = "m", DataFiles = { "d.txt" }, RunDirectory = "runs/a" };
        Assert.Equal(new[] { "adapt", "m", "--data", "d.txt", "--out-run", "runs/a", "--grow", "1024", "--in-place" }, TokenizerArguments.Start(s));
    }

    [Theory]
    [InlineData(TokenizerChangeKind.Shrink, "--shrink", "500")]
    [InlineData(TokenizerChangeKind.ToSize, "--vocab", "500")]
    [InlineData(TokenizerChangeKind.SweetSpot, "--vocab", "auto")]
    public void Adapt_EachChange(TokenizerChangeKind change, string flag, string value)
    {
        var s = new TokenizerSettings { Mode = TokenizerMode.Adjust, Container = "m", DataFiles = { "d.txt" }, RunDirectory = "r", Change = change, ChangeBy = 500 };
        Assert.Equal(new[] { "adapt", "m", "--data", "d.txt", "--out-run", "r", flag, value, "--in-place" }, TokenizerArguments.Start(s));
    }

    [Fact]
    public void Adapt_WithEverythingChanged()
    {
        var s = new TokenizerSettings
        {
            Mode = TokenizerMode.Adjust, Container = "m", DataFiles = { "d.txt" }, RunDirectory = "r",
            Change = TokenizerChangeKind.Settings, Level = TokenizerLevel.Subwords, VocabAuto = false, Vocab = 9999,
            Pin = { "hello world" }, Ban = { "xx" }, Output = TokenizerOutput.NewModel, NewModel = "containers/m2",
            Hidden = 64,            // there is a container: not said
        };
        // A new tokenizer's size (--vocab) belongs to New: an adjustment says its size through the change.
        Assert.Equal(new[]
        {
            "adapt", "m", "--data", "d.txt", "--out-run", "r", "--level", "subwords", "--pin", "hello world", "--ban", "xx", "--out", "containers/m2",
        }, TokenizerArguments.Start(s));
    }

    [Fact]
    public void Estimate_SamplesAndAsksForJson()
    {
        var s = new TokenizerSettings { DataFiles = { "d.txt" }, RunDirectory = "ignored", SampleBytes = 1 << 20, Level = TokenizerLevel.Characters };
        Assert.Equal(new[] { "estimate", "--data", "d.txt", "--sample-bytes", "1048576", "--json", "--level", "characters" }, TokenizerArguments.Estimate(s));
    }

    [Fact]
    public void Apply_Restore_Resume_Status_Inspect()
    {
        Assert.Equal(new[] { "apply", "m", "--tokenizer", "runs/t", "--in-place", "--fresh", "--json" }, TokenizerArguments.Apply("m", "runs/t", fresh: true));
        var remap = new TokenizerSettings { Init = "first", KeepRemoved = true, DropDependents = true };
        Assert.Equal(new[] { "apply", "m", "--tokenizer", "runs/t", "--in-place", "--init", "first", "--keep-removed", "--drop-dependents", "--data", "d.txt", "--dry-run", "--json" },
            TokenizerArguments.Apply("m", "runs/t", fresh: false, remap, new[] { "d.txt" }, dryRun: true));
        Assert.Equal(new[] { "apply", "m", "--tokenizer", "m", "--out", "m2", "--dry-run", "--json" },
            TokenizerArguments.CheckAdjust(new TokenizerSettings { Mode = TokenizerMode.Adjust, Container = "m", Output = TokenizerOutput.NewModel, NewModel = "m2" }));
        Assert.Equal(new[] { "apply", "m", "--restore" }, TokenizerArguments.Restore("m"));
        Assert.Equal(new[] { "apply", "m", "--restore", "20261220-232237", "--force" }, TokenizerArguments.Restore("m", "20261220-232237", force: true));
        Assert.Equal(new[] { "generate", "m", "--data", "d.txt", "--out", "runs/t", "--resume" }, TokenizerArguments.Resume("runs/t", "m", new[] { "d.txt" }));
        Assert.Equal(new[] { "generate", "--out", "runs/t", "--resume" }, TokenizerArguments.Resume("runs/t", null, Array.Empty<string>()));
        Assert.Equal(new[] { "generate", "--out", "runs/t", "--resume", "--hidden", "64", "--body-params", "98304", "--untied", "--context", "512" },
            TokenizerArguments.Resume("runs/t", null, Array.Empty<string>(), new TokenizerModelInfo { Hidden = 64, BodyParams = 98304, Tied = false, ContextLength = 512 }));
        Assert.Equal(new[] { "status", "runs/t" }, TokenizerArguments.Status("runs/t"));
        Assert.Equal(new[] { "inspect", "m", "--data", "d.txt", "--top", "20" }, TokenizerArguments.Inspect("m", "d.txt", 20));
    }

    [Fact]
    public void CommandLine_QuotesWhatNeedsIt()
    {
        Assert.Equal("amql-cli tokenizer adapt m --pin \"a b\" --hard-splitter \"\"",
            TokenizerArguments.CommandLine(new[] { "adapt", "m", "--pin", "a b", "--hard-splitter", "" }));
    }

    [Fact]
    public void HardSplitters_TheDefaultAddsNothing_NoneIsSaid()
    {
        var s = new TokenizerSettings { DataFiles = { "d" }, RunDirectory = "r" };
        Assert.DoesNotContain("--hard-splitter", TokenizerArguments.Start(s));
        Assert.DoesNotContain("--no-hard-splitters", TokenizerArguments.Start(s));
        s.HardSplitters.Clear();
        var a = TokenizerArguments.Start(s);
        Assert.Contains("--no-hard-splitters", a);
        Assert.DoesNotContain("--hard-splitter", a);
    }

    [Theory]
    [InlineData("characters")]
    [InlineData("subwords:8000:8")]
    [InlineData("words:32000")]
    [InlineData("phrases:auto")]
    [InlineData("subwords::12")]
    public void Stage_RoundTrips(string spec) => Assert.Equal(spec, TokenizerStage.Parse(spec)!.Spec());

    [Theory]
    [InlineData("letters")]
    [InlineData("words:many")]
    [InlineData("words:100:0")]
    [InlineData("a:b:c:d")]
    public void Stage_RefusesWhatIsNotOne(string spec) => Assert.Null(TokenizerStage.Parse(spec));

    [Fact]
    public void Problems_NameWhatIsMissing()
    {
        var s = new TokenizerSettings { Mode = TokenizerMode.Adjust };
        var problems = TokenizerArguments.Problems(s);
        Assert.Contains(problems, p => p.Contains("trained model"));
        Assert.Contains(problems, p => p.Contains("data"));
        Assert.Contains(problems, p => p.Contains("folder"));
        string data = Path.Combine(_dir, "d.txt");
        File.WriteAllText(data, "hello");
        string container = Path.Combine(_dir, "m");
        Directory.CreateDirectory(container);
        File.WriteAllText(Path.Combine(container, "index.json"), "{}");
        var ok = new TokenizerSettings { Mode = TokenizerMode.Adjust, Container = container, DataFiles = { data }, RunDirectory = Path.Combine(_dir, "new-run") };
        // adapt continues a tokenizer the generator made: a model without tokenizer_spec.json is said, in words.
        Assert.Contains(TokenizerArguments.Problems(ok), p => p.Contains("not made by the tokenizer generator") && p.Contains("New tokenizer"));
        File.WriteAllText(Path.Combine(container, "tokenizer_spec.json"), "{}");
        Assert.Empty(TokenizerArguments.Problems(ok));
        ok.Init = "median";
        Assert.Contains(TokenizerArguments.Problems(ok), p => p.Contains("mean, first, last or random"));
        ok.Init = "mean";
        ok.Split = TokenizerSplit.Custom;
        ok.SplitRegex = "(";
        Assert.Contains(TokenizerArguments.Problems(ok), p => p.Contains("regular expression"));
        // An estimate needs no run folder.
        Assert.Empty(TokenizerArguments.Problems(new TokenizerSettings { DataFiles = { data }, VocabAuto = false }, estimate: true));
    }

    [Fact]
    public void TrainRows_IsATrainingSetting()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x", TrainRows = "new" };
        Assert.Equal(new[] { "c", "--data", "d.jsonl", "--out", "runs/x", "--epochs", "3", "--train-rows", "new" }, TrainingArguments.Start(s));
        Assert.Contains(TrainingArguments.RemoteProblems(s), p => p.Contains("--train-rows"));
        Assert.DoesNotContain("--train-rows", TrainingArguments.Start(new TrainingSettings { Container = "c", DataFile = "d", RunDirectory = "r" }));
    }

    // ── the log ─────────────────────────────────────────────────────────────

    /// <summary>A log with one line of every event the design names.</summary>
    private static readonly string[] EveryEvent =
    {
        """{"event":"start","time":"2026-12-20T10:00:00Z","spec":{"level":"words","vocab":"auto","max_embedding_share":0.25,"data":["a.txt","b.txt"]},"corpus":{"files":2,"documents":120,"bytes":1000000,"pieces":200000,"distinct_pieces":30000,"added_tokens":17,"hash":"abc"},"model":{"container":"containers/new","hidden":512,"tied":true,"body_params":20000000,"active_body_params":20000000,"context_length":2048},"resumed_from":null}""",
        """{"event":"stage","time":"2026-12-20T10:00:01Z","index":0,"level":"characters","until_vocab":1000,"limits":{"max_token_bytes":4}}""",
        """{"event":"point","time":"2026-12-20T10:00:02Z","vocab":1000,"merges":727,"tokens":600000,"bytes_per_token":1.6667,"cost":30.0,"cost_relative":0.7,"params":20512000,"embedding_params":512000,"embedding_share":0.025,"model_bytes":82048000,"train_bytes":328192000,"last_count":900,"support_ok":true,"entropy_bits_per_byte":2.1,"word_coverage":0.1,"longest_token_bytes":4,"newest":["the","and"],"merges_per_second":5000,"eta_seconds":null,"best":{"vocab":1000,"cost":30.0,"bound_by":"cost"},"stage":0,"level":"characters","context_bytes":3413.3}""",
        """{"event":"point","time":"2026-12-20T10:00:03Z","vocab":2000,"tokens":400000,"bytes_per_token":2.5,"cost":25.0,"cost_relative":0.58,"params":21024000,"embedding_share":0.05,"support_ok":true,"newest":[" there","ing"],"best":{"vocab":2000,"cost":25.0,"bound_by":"cost"}}""",
        """{"event":"control","time":"2026-12-20T10:00:04Z","seq":1,"applied":["vocab"],"refused":{"split":"needs the corpus read again: start again or use tokenizer adapt"}}""",
        """{"event":"paused","time":"2026-12-20T10:00:05Z","vocab":2000}""",
        """{"event":"resumed","time":"2026-12-20T10:00:06Z","vocab":2000}""",
        """{"event":"point","time":"2026-12-20T10:00:07Z","vocab":3000,"tokens":350000,"bytes_per_token":2.857,"cost":26.0,"cost_relative":0.6,"params":21536000,"embedding_share":0.3,"support_ok":false,"newest":[" international"],"best":{"vocab":2000,"cost":25.0,"bound_by":"cost"}}""",
        """{"event":"sweet_spot","time":"2026-12-20T10:00:08Z","vocab":2000,"bound_by":"cost","cost":25.0,"bytes_per_token":2.5,"params":21024000}""",
        """{"event":"snapshot","time":"2026-12-20T10:00:09Z","vocab":2000,"path":"runs/t/tokenizer.json"}""",
        """{"event":"done","time":"2026-12-20T10:00:10Z","vocab":2000,"tokens":400000,"bytes_per_token":2.5,"params":21024000,"embedding_share":0.05,"seconds":10.0,"files":["tokenizer.json","tokenizer_spec.json"],"stopped_because":"sweet_spot"}""",
    };

    [Fact]
    public void Log_ParsesEveryEvent()
    {
        var events = EveryEvent.Select(TokenizerLog.Parse).ToList();
        Assert.All(events, Assert.NotNull);
        Assert.Equal(new[] { "start", "stage", "point", "point", "control", "paused", "resumed", "point", "sweet_spot", "snapshot", "done" }, events.Select(e => e!.Kind));
        var start = events[0]!;
        Assert.Equal(new[] { "a.txt", "b.txt" }, start.Corpus!.Files);
        Assert.Equal(2, start.Corpus.FileCount);
        Assert.Equal(120, start.Corpus.Documents);
        Assert.Equal(17, start.Corpus.AddedTokens);
        Assert.Equal(1000000, start.Corpus.Bytes);
        Assert.Equal(512, start.Model!.Hidden);
        Assert.Equal(2048, start.Model.ContextLength);
        Assert.Null(start.ResumedFrom);
        Assert.Equal("4", events[1]!.Limits["max_token_bytes"]);
        Assert.Equal("1000", events[1]!.UntilVocab);
        var point = events[2]!.Point!;
        Assert.Equal(1000, point.Vocab);
        Assert.Equal(0.7, point.CostRelative);
        Assert.Equal(new[] { "the", "and" }, point.Newest);
        Assert.Null(point.EtaSeconds);
        Assert.Equal(new TokenizerBest(1000, 30.0, "cost"), point.Best);
        Assert.Equal(0, point.Stage);
        Assert.Equal("characters", point.Level);
        Assert.Equal(3413.3, point.ContextBytes);
        var control = events[4]!;
        Assert.Equal(1, control.Seq);
        Assert.Equal(new[] { "vocab" }, control.Applied);
        Assert.StartsWith("needs the corpus", control.Refused["split"]);
        Assert.Equal("sweet_spot", events[10]!.StoppedBecause);
        Assert.Equal(new[] { "tokenizer.json", "tokenizer_spec.json" }, events[10]!.Files);
        var error = TokenizerLog.Parse("""{"event":"error","time":"2026-12-20T10:00:00Z","message":"no data"}""");
        Assert.Equal("no data", error!.Message);
    }

    [Theory]
    [InlineData("")]
    [InlineData("{\"event\":\"point\",\"vocab\":")]
    [InlineData("{\"kind\":\"step\"}")]
    [InlineData("[1,2]")]
    public void Log_IgnoresWhatIsNotALine(string line) => Assert.Null(TokenizerLog.Parse(line));

    [Fact]
    public void Log_ControlAnswers_AreAListOfFields_AndATruncation()
    {
        var e = TokenizerLog.Parse("""{"event":"control","seq":4,"applied":["pause","level"],"refused":{},"truncated_to":1500}""")!;
        Assert.Equal(new[] { "pause", "level" }, e.Applied);
        Assert.Equal(1500, e.TruncatedTo);
    }

    [Fact]
    public void Progress_BuildsUpFromEveryEvent()
    {
        var p = new TokenizerProgress();
        p.Apply(EveryEvent.Select(TokenizerLog.Parse).OfType<TokenizerEvent>());
        Assert.True(p.Started);
        Assert.Equal(0.25, p.MaxEmbeddingShare);
        Assert.Equal(new[] { 1000, 2000, 3000 }, p.Points.Select(x => x.Vocab));
        Assert.Equal(2000, p.CostMinimum!.Vocab);
        Assert.Equal(2000, p.SupportBound);            // 3000's newest token could not be learned
        Assert.Equal(2000, p.ShareBound);              // 3000 passes 25%
        Assert.Equal(new TokenizerBest(2000, 25.0, "cost"), p.SweetSpot);
        Assert.Equal(2000, p.Best!.Vocab);
        Assert.False(p.Paused);
        Assert.Equal(TokenizerEnd.Finished, p.End);
        Assert.Equal(" international", p.Newest[0]);
        Assert.Equal(" international", p.Longest[0]);
        Assert.True(p.Answers.ContainsKey(1));
        Assert.Contains("refused split", p.Answers[1].Summary);
        Assert.Single(p.Snapshots);
        Assert.Equal(2048 * 2.857, p.ContextReachBytes!.Value, 6);
    }

    [Fact]
    public void Progress_PausedUntilResumed_AndARollbackDropsThePointsPastIt()
    {
        var p = new TokenizerProgress();
        p.Apply(EveryEvent.Take(4).Select(TokenizerLog.Parse).OfType<TokenizerEvent>());
        p.Apply(TokenizerLog.Parse("""{"event":"paused","vocab":2000}""")!);
        Assert.True(p.Paused);
        p.Apply(TokenizerLog.Parse("""{"event":"control","seq":2,"applied":["rollback"],"refused":{},"truncated_to":1500}""")!);
        Assert.Equal(new[] { 1000 }, p.Points.Select(x => x.Vocab));
        // A point at or below the last one also replaces what was past it.
        p.Apply(TokenizerLog.Parse("""{"event":"point","vocab":1800,"bytes_per_token":2.2}""")!);
        p.Apply(TokenizerLog.Parse("""{"event":"point","vocab":1200,"bytes_per_token":1.9}""")!);
        Assert.Equal(new[] { 1000, 1200 }, p.Points.Select(x => x.Vocab));
        p.Apply(TokenizerLog.Parse("""{"event":"error","message":"out of memory"}""")!);
        Assert.Equal(TokenizerEnd.Failed, p.End);
        Assert.Equal("out of memory", p.Error);
    }

    [Fact]
    public void LogReader_LeavesAPartialLine_AndFollowsAFileThatGrows()
    {
        string log = Path.Combine(Run(), TokenizerLog.FileName);
        var reader = new TokenizerLogReader(log);
        Assert.Empty(reader.ReadNew());     // not there yet
        File.WriteAllText(log, EveryEvent[0] + "\n" + EveryEvent[1] + "\n" + EveryEvent[2][..40]);
        Assert.Equal(new[] { "start", "stage" }, reader.ReadNew().Select(e => e.Kind));
        Assert.Empty(reader.ReadNew());
        using (var writer = new FileStream(log, FileMode.Append, FileAccess.Write, FileShare.ReadWrite))
        {
            var rest = Encoding.UTF8.GetBytes(EveryEvent[2][40..] + "\n" + EveryEvent[3] + "\n");
            writer.Write(rest);
        }
        var more = reader.ReadNew();
        Assert.Equal(new[] { "point", "point" }, more.Select(e => e.Kind));
        Assert.Equal(1000, more[0].Point!.Vocab);
        // Replaced by a shorter file: read again from its start.
        File.WriteAllText(log, EveryEvent[0] + "\n");
        Assert.Equal(new[] { "start" }, reader.ReadNew().Select(e => e.Kind));
    }

    // ── system tokens ───────────────────────────────────────────────────────

    private static List<string> Texts(IEnumerable<TokenizerSystemToken> t) => t.Select(x => (x.Purpose ?? "") + "=" + x.Text).ToList();

    [Fact]
    public void SystemTokens_TheDefaultsComeFromTheLibrary_AndAddNothing()
    {
        var defaults = TokenizerSystemTokens.Defaults();
        Assert.Equal(Amql.Hf.TokenizerBuild.SystemTokens.Defaults().Select(t => t.Text), defaults.Select(t => t.Text));
        Assert.Empty(TokenizerSystemTokens.Arguments(defaults));
        Assert.Empty(TokenizerSystemTokens.Arguments(new TokenizerSettings().SystemTokens));
        var args = TokenizerArguments.Start(new TokenizerSettings { DataFiles = { "d" }, RunDirectory = "r", VocabAuto = false });
        Assert.DoesNotContain(args, a => a.Contains("system-token"));
        Assert.True(TokenizerSystemTokens.IsOn(defaults, "chat"));
        Assert.False(TokenizerSystemTokens.IsOn(defaults, "vision"));
    }

    /// <summary>Every change is said as the difference, and amql-cli's reading of those options gives the same list.</summary>
    [Fact]
    public void SystemTokens_TheDifferenceRoundTripsThroughTheCliRules()
    {
        var cases = new List<List<TokenizerSystemToken>>();
        var d = TokenizerSystemTokens.Defaults();
        cases.Add(TokenizerSystemTokens.SetGroup(d, "vision", true));
        cases.Add(TokenizerSystemTokens.SetGroup(TokenizerSystemTokens.SetGroup(d, "thinking", false), "audio", true));
        cases.Add(TokenizerSystemTokens.SetGroup(TokenizerSystemTokens.SetGroup(TokenizerSystemTokens.SetGroup(d, "chat", false), "thinking", false), "tools", false));
        cases.Add(TokenizerSystemTokens.Set(d, "end_of_text", "<|eot|>"));
        cases.Add(TokenizerSystemTokens.Set(TokenizerSystemTokens.Set(d, null, "<|mine|>"), null, "line\nbreak\\x"));
        cases.Add(d.Where(t => t.Purpose is not ("pad" or "role_developer")).ToList());
        // A group turned off but one of its tokens kept, and a group's not-with-group purpose added.
        var partial = TokenizerSystemTokens.SetGroup(d, "tools", false);
        cases.Add(TokenizerSystemTokens.Set(partial, "tool_call_start", "<call>"));
        foreach (var want in cases)
        {
            var args = TokenizerSystemTokens.Arguments(want);
            Assert.Equal(Texts(TokenizerSystemTokens.Normalize(want)), Texts(TokenizerSystemTokens.FromArguments(args)));
        }
        Assert.Equal(new[] { "--system-token-group", "vision" }, TokenizerSystemTokens.Arguments(cases[0]));
        Assert.Equal(new[] { "--system-token", "end_of_text=<|eot|>" }, TokenizerSystemTokens.Arguments(cases[3]));
        Assert.Equal(new[] { "--system-token", "<|mine|>", "--system-token", "line\\nbreak\\\\x" }, TokenizerSystemTokens.Arguments(cases[4]));
        Assert.Equal(new[] { "--no-system-token", "role_developer" }, TokenizerSystemTokens.Arguments(cases[5]));     // pad is not a default
    }

    [Fact]
    public void SystemTokens_AreCheckedByTheLibrary()
    {
        var s = new TokenizerSettings { DataFiles = { "d" }, RunDirectory = "r", VocabAuto = false };
        Assert.Empty(TokenizerSystemTokens.Problems(s));
        s.SystemTokens = TokenizerSystemTokens.Set(s.SystemTokens, null, s.SystemTokens[0].Text);     // given twice
        Assert.NotEmpty(TokenizerArguments.Problems(s));
        s.SystemTokens = TokenizerSystemTokens.Defaults();
        s.SystemTokens.Add(new TokenizerSystemToken { Text = "" });                                      // empty
        Assert.NotEmpty(TokenizerSystemTokens.Problems(s));
        s.SystemTokens = TokenizerSystemTokens.Defaults();
        s.UserTokens = new() { s.SystemTokens[1].Text };                                                  // a system and a user token
        Assert.NotEmpty(TokenizerSystemTokens.Problems(s));
        s.UserTokens = new();
        s.SystemTokens.Add(new TokenizerSystemToken { Text = "x" });                                     // the same as a byte
        Assert.NotEmpty(TokenizerSystemTokens.Problems(s));
        s.SystemTokens = TokenizerSystemTokens.Defaults();
        s.SystemTokens.Add(new TokenizerSystemToken { Text = "pad=<p>" });                               // read as a purpose by amql-cli
        Assert.Contains(TokenizerSystemTokens.Problems(s), p => p.Contains("purpose"));
        // A file replaces the list: only --system-tokens is said, and it is checked by reading it.
        s.SystemTokens = TokenizerSystemTokens.Defaults();
        string file = Path.Combine(_dir, "system.json");
        File.WriteAllText(file, Amql.Hf.TokenizerBuild.SystemTokens.ToJson(Amql.Hf.TokenizerBuild.SystemTokens.ForGroups(["core"])).ToJsonString());
        s.SystemTokensFile = file;
        Assert.Empty(TokenizerSystemTokens.Problems(s));
        var args = TokenizerArguments.Start(s);
        Assert.Equal(file, args[args.IndexOf("--system-tokens") + 1]);
        Assert.DoesNotContain("--system-token", args);
        s.SystemTokensFile = Path.Combine(_dir, "missing.json");
        Assert.Contains(TokenizerSystemTokens.Problems(s), p => p.Contains("cannot be read"));
    }

    [Fact]
    public void SystemTokens_AnAdjustmentAddsToTheModels()
    {
        string model = Path.Combine(_dir, "model");
        Directory.CreateDirectory(model);
        var spec = new Amql.Hf.TokenizerBuild.TokenizerSpec { Reserved = 2, Tokens = { "AMQL" } };
        spec.Save(Path.Combine(model, Amql.Hf.TokenizerBuild.TokenizerSpec.FileName));
        Assert.Equal(spec.SystemTokens.Select(t => t.Text), TokenizerSystemTokens.FromModel(model)!.Select(t => t.Text));
        Assert.Equal((2, 1), TokenizerSystemTokens.SlotsOf(model));
        var s = new TokenizerSettings { Mode = TokenizerMode.Adjust, Container = model, DataFiles = { "d" }, RunDirectory = "r" };
        Assert.Empty(TokenizerSystemTokens.Problems(s));
        s.AddedSystemTokens.Add(new TokenizerSystemToken { Purpose = "image", Text = "<|image|>" });
        Assert.Empty(TokenizerSystemTokens.Problems(s));
        var args = TokenizerArguments.Start(s);
        Assert.Equal("image=<|image|>", args[args.IndexOf("--system-token") + 1]);
        s.AddedSystemTokens.Add(new TokenizerSystemToken { Text = "<|mine|>" });
        Assert.Contains(TokenizerSystemTokens.Problems(s), p => p.Contains("reserved slot"));       // one slot free, two asked for
        s.AddedSystemTokens = new() { new TokenizerSystemToken { Text = spec.SystemTokens[0].Text } };
        Assert.NotEmpty(TokenizerSystemTokens.Problems(s));                                         // already one of the model's
        Assert.Null(TokenizerSystemTokens.FromModel(Path.Combine(_dir, "nowhere")));
    }

    // ── estimate ────────────────────────────────────────────────────────────

    /// <summary>What amql-cli tokenizer estimate --json printed for a 30 KB file (trimmed to two points of its curve).</summary>
    private const string EstimateJson = """
        {"vocab":1798,"tokens":5600,"bytes":30009,"bytes_per_token":5.36,"params":1060000,"embedding_share":0.43,"seconds":0.4,"stopped_because":"sweet_spot",
         "corpus":{"files":1,"documents":1,"bytes":30009,"pieces":6000,"distinct_pieces":1800,"added_tokens":17,"hash":"ab"},
         "files":[],
         "sweet_spot":{"vocab":1500,"bound_by":"cost","cost":12.5},
         "model":{"container":null,"hidden":256,"tied":true,"body_params":3145728,"active_body_params":3145728,"context_length":null,"bytes_per_param":2},
         "curve":[
          {"event":"point","time":"2026-12-20T10:00:00Z","vocab":300,"tokens":20000,"bytes_per_token":1.5,"cost":20,"cost_relative":1.0,"params":3222528,"embedding_share":0.02,"support_ok":true,"newest":["th"],"best":{"vocab":300,"cost":20,"bound_by":"cost"},"stage":0,"level":"words","context_bytes":null},
          {"event":"point","time":"2026-12-20T10:00:01Z","vocab":1500,"tokens":6000,"bytes_per_token":5.0,"cost":12.5,"cost_relative":0.62,"params":3529728,"embedding_share":0.1,"support_ok":true,"newest":[" the"],"best":{"vocab":1500,"cost":12.5,"bound_by":"cost"},"stage":0,"level":"words","context_bytes":null}
         ]}
        """;

    [Fact]
    public void Estimate_ReadsWhatTheCliPrints()
    {
        var e = TokenizerEstimate.Parse(EstimateJson)!;
        Assert.Equal(new[] { 300, 1500 }, e.Points.Select(p => p.Vocab));
        Assert.Equal("words", e.Points[1].Level);
        Assert.Equal(new TokenizerBest(1500, 12.5, "cost"), e.SweetSpot);
        Assert.Equal("sweet_spot", e.StoppedBecause);
        Assert.Equal(1, e.Corpus!.FileCount);
        Assert.Equal(30009, e.Corpus.Bytes);
        Assert.Equal(256, e.Model!.Hidden);
        Assert.Equal(3145728, e.Model.BodyParams);
        Assert.Contains("Sweet spot 1,500", e.Summary());
        // Only that shape: a bare list, log lines or something else are not an estimate.
        Assert.Null(TokenizerEstimate.Parse("""[{"vocab":300,"cost":10}]"""));
        Assert.Null(TokenizerEstimate.Parse(string.Join("\n", EveryEvent)));
        Assert.Null(TokenizerEstimate.Parse("""{"points":[{"vocab":300}]}"""));
        Assert.Null(TokenizerEstimate.Parse("not json"));
        Assert.Null(TokenizerEstimate.Parse(""));
    }

    // ── control.json ────────────────────────────────────────────────────────

    [Fact]
    public void Control_WritesOneRequestWithARisingSeq_AndMatchesTheAnswer()
    {
        string run = Run();
        var now = new DateTime(2026, 12, 20, 10, 0, 0, DateTimeKind.Utc);
        var control = new TokenizerControl(run, () => now);
        var first = control.Send(new TokenizerControlRequest { Vocab = "24000", Level = TokenizerLevel.Phrases })!;
        Assert.Equal(1, first.Seq);
        using (var doc = JsonDocument.Parse(File.ReadAllText(control.Path)))
        {
            var o = doc.RootElement;
            Assert.Equal(1, o.GetProperty("seq").GetInt64());
            Assert.Equal(24000, o.GetProperty("vocab").GetInt32());
            Assert.Equal("phrases", o.GetProperty("level").GetString());
            Assert.False(o.TryGetProperty("pause", out _));
        }
        Assert.Empty(Directory.GetFiles(run, "*.tmp"));

        // A second request while the first is unanswered waits, merged with a third.
        Assert.Null(control.Send(new TokenizerControlRequest { Ban = { "foo" } }));
        Assert.Null(control.Send(new TokenizerControlRequest { Ban = { "bar" }, Snapshot = true }));
        Assert.True(control.HasQueued);
        Assert.Equal(1, TokenizerControl.ReadSeq(control.Path));

        var progress = new TokenizerProgress();
        Assert.Null(control.Tick(progress));        // still unanswered, not yet timed out
        progress.Apply(TokenizerLog.Parse("""{"event":"control","seq":1,"applied":["vocab"],"refused":{"level":"not while a stage runs"}}""")!);
        var second = control.Tick(progress)!;
        Assert.True(first.Refused);
        Assert.Contains("refused level: not while a stage runs", first.Summary);
        Assert.Equal(2, second.Seq);
        using (var doc = JsonDocument.Parse(File.ReadAllText(control.Path)))
        {
            Assert.Equal(new[] { "foo", "bar" }, doc.RootElement.GetProperty("ban").EnumerateArray().Select(x => x.GetString()));
            Assert.True(doc.RootElement.GetProperty("snapshot").GetBoolean());
        }
        Assert.False(control.HasQueued);
    }

    [Fact]
    public void Control_AQueuedRequestGoesAfterTheTimeout_AndSeqStartsAboveTheFile()
    {
        string run = Run();
        File.WriteAllText(Path.Combine(run, TokenizerControl.FileName), """{"seq":41,"pause":true}""");
        var now = new DateTime(2026, 12, 20, 10, 0, 0, DateTimeKind.Utc);
        var control = new TokenizerControl(run, () => now);
        Assert.Equal(42, control.Send(new TokenizerControlRequest { Pause = false })!.Seq);
        Assert.Null(control.Send(new TokenizerControlRequest { Stop = "best" }));
        var progress = new TokenizerProgress();
        Assert.Null(control.Tick(progress));
        now += TokenizerControl.AnswerTimeout;
        var late = control.Tick(progress)!;
        Assert.Equal(43, late.Seq);
        Assert.Equal("stop = best", late.Description);
        // An empty request writes nothing.
        Assert.Null(new TokenizerControl(Run("other")).Send(new TokenizerControlRequest()));
    }

    // ── run folders ─────────────────────────────────────────────────────────

    private string RunWith(string name, params string[] lines)
    {
        string run = Run(name);
        File.WriteAllText(Path.Combine(run, TokenizerLog.FileName), string.Join("\n", lines) + (lines.Length > 0 ? "\n" : ""));
        return run;
    }

    [Fact]
    public void Runs_StateFromTheLogAndTheWriter()
    {
        string notStarted = Run("a-not-started");
        File.WriteAllText(Path.Combine(notStarted, TokenizerRuns.SpecFile), "{}");
        string running = RunWith("b-running", EveryEvent.Take(4).ToArray());
        string paused = RunWith("c-paused", EveryEvent.Take(6).ToArray());
        string finished = RunWith("d-finished", EveryEvent);
        string failed = RunWith("e-failed", EveryEvent[0], """{"event":"error","message":"no data"}""");
        string interrupted = RunWith("f-interrupted", EveryEvent.Take(4).ToArray());
        Directory.CreateDirectory(Path.Combine(interrupted, "state"));
        File.WriteAllBytes(Path.Combine(interrupted, TokenizerRuns.MergesFile), new byte[] { 1 });
        Directory.CreateDirectory(Path.Combine(_dir, "not-a-run"));

        bool Writing(string log) => log.Contains("b-running") || log.Contains("c-paused");
        var runs = TokenizerRuns.List(_dir, Writing).ToDictionary(r => r.Name);
        Assert.Equal(6, runs.Count);
        Assert.Equal(TokenizerRunState.NotStarted, runs["a-not-started"].State);
        Assert.Equal(TokenizerRunState.Running, runs["b-running"].State);
        Assert.Equal(2000, runs["b-running"].Vocab);
        Assert.Equal(TokenizerRunState.Paused, runs["c-paused"].State);
        Assert.Equal(TokenizerRunState.Finished, runs["d-finished"].State);
        Assert.Contains("found the sweet spot", runs["d-finished"].Summary);
        Assert.Equal(TokenizerRunState.Failed, runs["e-failed"].State);
        Assert.Contains("no data", runs["e-failed"].Summary);
        Assert.Equal(TokenizerRunState.Interrupted, runs["f-interrupted"].State);
        Assert.True(runs["f-interrupted"].CanResume);
        Assert.False(runs["b-running"].CanResume);
        Assert.Equal("containers/new", runs["d-finished"].Container);
        Assert.Equal(new[] { "a.txt", "b.txt" }, runs["d-finished"].DataFiles);
    }

    [Fact]
    public void Runs_ALogWrittenAMomentAgoCountsAsGoing_WhenNothingHoldsIt()
    {
        string run = RunWith("recent", EveryEvent.Take(3).ToArray());
        var written = File.GetLastWriteTimeUtc(Path.Combine(run, TokenizerLog.FileName));
        Assert.Equal(TokenizerRunState.Running, TokenizerRuns.Describe(run, now: () => written + TimeSpan.FromSeconds(1)).State);
        Assert.Equal(TokenizerRunState.Interrupted, TokenizerRuns.Describe(run, now: () => written + TimeSpan.FromMinutes(1)).State);
    }

    [Fact]
    public void Runs_SuggestAFreeName()
    {
        Assert.Equal("new-corpus-tok", TokenizerRuns.SuggestName(_dir, "containers/new", "data/corpus.txt"));
        Directory.CreateDirectory(Path.Combine(_dir, "new-corpus-tok"));
        Assert.Equal("new-corpus-tok-2", TokenizerRuns.SuggestName(_dir, "containers/new", "data/corpus.txt"));
        Assert.Equal("corpus-tok", TokenizerRuns.SuggestName(_dir, "", "corpus.txt"));
    }

    // ── the change report and the re-training rule ──────────────────────────

    /// <summary>The report as the doc gives it (adapt --grow 200 --system-token-group vision on a 600-token model).</summary>
    private const string ChangeJson = """
        {
          "time": "2026-12-20T23:22:37.874Z",
          "container": "C:/m/c2", "from_container": "C:/m/c", "tokenizer": "C:/runs/adapt1",
          "fresh": false, "init": "mean", "tied": true,
          "old_size": 600, "new_size": 800, "rows": 800,
          "kept": 597, "new": 203, "dropped": 3, "moved": 13,
          "new_ids": [14, 15, 16, 600, 601],
          "kept_removed": [],
          "new_system_tokens": [{"id": 14, "text": "<|image_start|>"}, {"id": 15, "text": "<|image|>"}, {"id": 16, "text": "<|image_end|>"}],
          "data": {"files": ["C:/d/corpus.txt"], "bytes": 30000, "tokens_before": 13792, "tokens_after": 12016,
                   "tokens_per_byte_before": 0.459733, "tokens_per_byte_after": 0.400533, "affected": 0.126498},
          "affected": 0.126498,
          "level_changed": false, "split_changed": false,
          "recommended": [
            {"stage": 1, "why": "203 new tokens: their rows learn, every other weight is fixed",
             "command": "amql-cli train C:/m/c2 --data C:/d/corpus.txt --out C:/m/c2-retrain-1 --epochs 1 --train-rows new --lr 1e-3 --warmup 0",
             "args": ["train", "C:/m/c2", "--data", "C:/d/corpus.txt", "--out", "C:/m/c2-retrain-1", "--epochs", "1", "--train-rows", "new", "--lr", "1e-3", "--warmup", "0"]},
            {"stage": 2, "why": "12.6% of the data's tokens are new: the whole embedding and head",
             "command": "amql-cli train C:/m/c2 --data C:/d/corpus.txt --out C:/m/c2-retrain-2 --epochs 1 --train-only ^target\\.embedding/ --lr 1e-4",
             "args": ["train", "C:/m/c2", "--data", "C:/d/corpus.txt", "--out", "C:/m/c2-retrain-2", "--epochs", "1", "--train-only", "^target\\.embedding/", "--lr", "1e-4"]}
          ],
          "stale": ["C:/m/c2/kv-cache", "C:/m/c2-nvfp4-gptq"], "dropped_dependents": ["drafter"], "padding_dropped": null,
          "written": ["segments/target.embedding.bin", "index.json"],
          "undo": null
        }
        """;

    [Fact]
    public void ChangeReport_ReadsTheShapeAsBuilt()
    {
        var r = TokenizerChangeReport.Parse(ChangeJson)!;
        Assert.Equal(600, r.OldVocab);
        Assert.Equal(800, r.NewVocab);
        Assert.Equal((597, 203, 3, 13), (r.Kept!.Value, r.New!.Value, r.Dropped!.Value, r.Moved!.Value));
        Assert.Equal(new[] { 14, 15, 16, 600, 601 }, r.NewIds);
        Assert.Equal(new[] { "<|image_start|>", "<|image|>", "<|image_end|>" }, r.NewSystemTokens.Select(t => t.Text));
        Assert.Equal(0.400533, r.TokensPerByteAfter);
        Assert.Equal(new[] { "C:/d/corpus.txt" }, r.DataFiles);
        Assert.Equal(0.126498, r.Affected);
        Assert.False(r.LevelOrSplitChanged);
        Assert.Equal(new[] { 1, 2 }, r.Recommended.Select(x => x.Stage));
        Assert.StartsWith("203 new tokens", r.Recommended[0].Why);
        Assert.Equal("train", r.Recommended[0].Args[0]);
        Assert.Equal(new[] { "C:/m/c2/kv-cache", "C:/m/c2-nvfp4-gptq" }, r.Stale);
        Assert.Equal(new[] { "drafter" }, r.DroppedDependents);
        Assert.Null(r.Undo);
        Assert.False(r.DryRun);
        Assert.Contains("600 → 800 tokens", r.Summary().Replace('\u202F', ' ').Replace('\u00A0', ' ').Replace(",", ""));
        var leftovers = r.Leftovers();
        Assert.Contains(leftovers, l => l.Contains("kv-cache"));
        Assert.Contains(leftovers, l => l.Contains("Detached") && l.Contains("drafter"));
        // Strict: the shapes the page once guessed at are not a report.
        Assert.Null(TokenizerChangeReport.Parse("""{"old_vocab":32000,"new_vocab":33024,"kept":31990}"""));
        Assert.Null(TokenizerChangeReport.Parse("""{"new_size":120,"recommended":[1,3]}""")!.Recommended.FirstOrDefault());
        Assert.Null(TokenizerChangeReport.Parse("[]"));
        Assert.Null(TokenizerChangeReport.Parse("not json"));
    }

    [Theory]
    [InlineData(null, false, new[] { 1 })]
    [InlineData(0.03, false, new[] { 1 })]
    [InlineData(0.05, false, new[] { 1 })]
    [InlineData(0.06, false, new[] { 1, 2 })]
    [InlineData(0.25, false, new[] { 1, 2 })]
    [InlineData(0.30, false, new[] { 1, 2, 3 })]
    [InlineData(0.01, true, new[] { 1, 3 })]
    public void Recommendations_FallbackFollowsTheTable(double? affected, bool levelChanged, int[] stages) =>
        Assert.Equal(stages, TokenizerRecommendations.Stages(new TokenizerChangeReport { Affected = affected, LevelChanged = levelChanged }));

    [Fact]
    public void Recommendations_AreTheReportsOwn_PutOnTheTrainPageAsTheyAre()
    {
        var report = TokenizerChangeReport.Parse(ChangeJson)!;
        var stages = TokenizerRecommendations.For(report, "ignored", new[] { "ignored.txt" }, _dir);
        Assert.Equal(new[] { 1, 2 }, stages.Select(s => s.Stage));
        Assert.Equal(report.Recommended[1].Why, stages[1].Why);
        // What the Train page runs is what amql-cli recommended: the same options and values.
        for (int i = 0; i < stages.Count; i++)
        {
            Assert.Equal(Options(report.Recommended[i].Args.Skip(1).ToList()), Options(TrainingArguments.Start(stages[i].Settings)));
        }
        Assert.Equal("^target\\.embedding/", stages[1].Settings.TrainOnly);
        Assert.Equal(TrainingScope.Custom, stages[1].Settings.Scope);
        Assert.Equal("new", stages[0].Settings.TrainRows);
        Assert.Equal(0, stages[0].Settings.Warmup);
        Assert.Equal(1e-3, stages[0].Settings.LearningRate);
        Assert.Equal("C:/m/c2-retrain-1", stages[0].Settings.RunDirectory);
    }

    /// <summary>A train command line as its container and each option with its values, in a fixed order.</summary>
    private static List<string> Options(IReadOnlyList<string> args)
    {
        var groups = new List<string> { args[0] };
        for (int i = 1; i < args.Count; i++)
        {
            string a = args[i];
            if (i + 1 < args.Count && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
            {
                string v = args[++i];
                // Numbers compare by value: 1e-3 is 0.001.
                groups.Add(a + " " + (double.TryParse(v, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double d) ? d.ToString("R", System.Globalization.CultureInfo.InvariantCulture) : v));
            }
            else
            {
                groups.Add(a);
            }
        }
        return groups.OrderBy(g => g, StringComparer.Ordinal).ToList();
    }

    [Fact]
    public void Recommendations_WithoutTheReportsOwn_UseTheRule_AndAFreshModelGetsStage3()
    {
        var stages = TokenizerRecommendations.For(new TokenizerChangeReport { Affected = 0.5 }, "containers/m", new[] { "d.txt" }, _dir);
        Assert.Equal(new[] { 1, 2, 3 }, stages.Select(s => s.Stage));
        string run1 = Path.Combine(_dir, "m-retokenized-stage1");
        Assert.Equal(new[] { "containers/m", "--data", "d.txt", "--out", run1, "--epochs", "1", "--train-rows", "new" }, TrainingArguments.Start(stages[0].Settings));
        Assert.Contains("--train-only embedding --train-only output_head", stages[1].Command);
        Assert.DoesNotContain("--train-only", stages[2].Command);
        Assert.Equal(new[] { 3 }, TokenizerRecommendations.For(new TokenizerChangeReport { Fresh = true }, "containers/m", new[] { "d.txt" }, _dir).Select(s => s.Stage));
        var pre = TokenizerRecommendations.PreTraining("containers/new", new[] { "c.txt" }, _dir);
        Assert.Equal(new[] { "containers/new", "--data", "c.txt", "--out", Path.Combine(_dir, "new-pre"), "--epochs", "1" }, TrainingArguments.Start(pre));
    }

    [Fact]
    public void TrainArguments_ParseIsTheInverseOfStart()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFiles = { "a.txt", "b.txt" }, MixData = true, EvalFile = "e.txt", RunDirectory = "out dir", Length = TrainingLength.Steps, Steps = 60,
            LearningRate = 3e-5, SeqLen = 256, Batch = 4, Accumulate = 2, Eos = true, Scope = TrainingScope.Custom, TrainOnly = "attn, mlp", Freeze = "norm",
            Device = "cuda", Warmup = 5, Schedule = "linear", MinLearningRate = 0, WeightDecay = 0.01, Clip = 0.5, EvalEvery = 20, SaveEvery = 10, SaveMinutes = 5,
            Keep = 3, Seed = 7, Tf32 = true, NoRecompute = true, Threads = 8, MaxMinutes = 90, StartPatch = "p.safetensors", ExtraArguments = "--beta2 0.99 --tokenizer \"my tok\"",
        };
        var args = TrainingArguments.Start(s);
        Assert.Equal(args, TrainingArguments.Start(TrainingArguments.Parse(args)));
        var frozen = TrainingArguments.Parse(new[] { "c", "--data", "d", "--out", "o", "--freeze", "embedding" });
        Assert.Equal(TrainingScope.AllButEmbedding, frozen.Scope);
        Assert.Equal("--component x", TrainingArguments.Parse(new[] { "c", "--component", "x" }).ExtraArguments);
    }

    [Fact]
    public void PageText_SplittersTokensAndTheSizeSlider()
    {
        Assert.Equal(100, TokenizerText.ParseCount("100"));
        Assert.Equal(2_000, TokenizerText.ParseCount("2k"));
        Assert.Equal(1_500_000, TokenizerText.ParseCount("1.5M"));
        Assert.Equal(3_000_000_000, TokenizerText.ParseCount("3G"));
        Assert.Equal(12_000, TokenizerText.ParseCount("12,000"));
        Assert.Null(TokenizerText.ParseCount("lots"));
        Assert.Null(TokenizerText.ParseCount("-1"));
        Assert.Contains("--support", TokenizerArguments.Generate(new TokenizerSettings { DataFiles = { "d" }, RunDirectory = "r", Support = 2_000 }));
        var epochs = TokenizerArguments.Generate(new TokenizerSettings { DataFiles = { "d" }, RunDirectory = "r", Epochs = 2.5 });
        Assert.Equal("2.5", epochs[epochs.IndexOf("--epochs") + 1]);
        Assert.Equal(new[] { ";", "::", "\\n" }, TokenizerText.Words("  ;  ::\t\\n "));
        Assert.Equal(new[] { "<|a|>", " b c" }, TokenizerText.Lines("<|a|>\r\n\r\n b c\n"));
        // The slider is logarithmic between the smallest and the largest size, and its ends are those sizes.
        Assert.Equal(256, TokenizerText.SliderToVocab(0, 256, 262144));
        Assert.Equal(262144, TokenizerText.SliderToVocab(1000, 256, 262144));
        Assert.Equal(8192, TokenizerText.SliderToVocab(500, 256, 262144));
        Assert.Equal(500, TokenizerText.VocabToSlider(8192, 256, 262144), 6);
        Assert.Equal(32000, TokenizerText.SliderToVocab(TokenizerText.VocabToSlider(32000, 256, 262144), 256, 262144));
    }

    [Fact]
    public void RunRecord_TheChangedContainer()
    {
        var saved = new TokenizerPageSettings();
        var s = new TokenizerSettings { Mode = TokenizerMode.Adjust, Container = "m", RunDirectory = Path.Combine(_dir, "r"), Output = TokenizerOutput.NewModel, NewModel = "m2" };
        saved.Remember(s);
        saved.Remember(s);
        Assert.Single(saved.Runs);
        Assert.Equal("m2", saved.Find(Path.Combine(_dir, "r"))!.ChangedContainer);
        s.Output = TokenizerOutput.InPlace;
        saved.Remember(s);
        Assert.Equal("m", saved.Find(Path.Combine(_dir, "r") + Path.DirectorySeparatorChar)!.ChangedContainer);
    }

    // ── tokens ──────────────────────────────────────────────────────────────

    [Fact]
    public void Tokens_DecodeFromTheByteLevelAlphabet()
    {
        Assert.Equal(" the", TokenizerFiles.Decode("Ġthe"));
        Assert.Equal("\n", TokenizerFiles.Decode("Ċ"));
        Assert.Equal("é", TokenizerFiles.Decode("Ã©"));
        Assert.Equal("<|endoftext|>", TokenizerFiles.Decode("<|endoftext|>"));
        Assert.Equal("␣the⏎", TokenizerFormat.Visible(" the\n"));
        string json = Path.Combine(_dir, "tokenizer.json");
        File.WriteAllText(json, """{"model":{"type":"BPE","vocab":{"<|endoftext|>":0,"a":1,"Ġthe":2,"Ġinternational":3,"ing":4}}}""", new UTF8Encoding(false));
        Assert.Equal(new[] { " international", " the", "ing" }, TokenizerFiles.Longest(json, 3));
    }

    // ── the session, with a generator that writes its log as the contract says ─

    [Fact]
    public async Task Session_FollowsARun_SteersIt_AndFinishes()
    {
        string data = Path.Combine(_dir, "d.txt");
        File.WriteAllText(data, "hello world");
        var host = new ScriptedHost();
        var session = new TokenizerSession(host);
        var settings = new TokenizerSettings { DataFiles = { data }, RunDirectory = Path.Combine(_dir, "scripted"), Hidden = 64, Layers = 2 };
        host.Locked(() => session.Start(settings));
        Assert.Equal(TokenizerSessionState.Starting, session.State);
        Assert.Equal("amql-cli tokenizer generate --data " + data + " --out " + settings.RunDirectory + " --hidden 64 --layers 2", session.CommandLine);

        await Until(() => session.CanControl);
        Assert.Equal(TokenizerSessionState.Running, session.State);
        var entry = host.Locked(() => session.Send(new TokenizerControlRequest { Vocab = "1500", Level = TokenizerLevel.Bytes }))!;
        await Until(() => entry.Answer is not null);
        Assert.Equal(new[] { "vocab" }, entry.Answer!.Applied);
        Assert.Contains("level", entry.Answer.Refused.Keys);
        host.Locked(() => session.Send(new TokenizerControlRequest { Stop = "best" }));
        await Until(() => session.State == TokenizerSessionState.Finished);
        Assert.Equal(0, session.ExitCode);
        Assert.Equal("best", host.StopAsked);
        Assert.Equal(TokenizerEnd.Finished, session.Progress.End);
        Assert.Contains(session.Output, l => l.Contains("generator says hello"));
        Assert.Equal(TokenizerRunState.Finished, TokenizerRuns.Describe(settings.RunDirectory).State);
    }

    [Fact]
    public async Task Session_KillStopsTheProcess()
    {
        string data = Path.Combine(_dir, "d.txt");
        File.WriteAllText(data, "hello world");
        var host = new ScriptedHost();
        var session = new TokenizerSession(host);
        host.Locked(() => session.Start(new TokenizerSettings { DataFiles = { data }, RunDirectory = Path.Combine(_dir, "killed"), VocabAuto = false }));
        await Until(() => session.CanControl);
        host.Locked(session.Kill);
        await Until(() => session.State == TokenizerSessionState.Stopped);
        Assert.Contains("Stopped at once", session.Message);
    }

    private static async Task Until(Func<bool> condition, int seconds = 20)
    {
        var sw = Stopwatch.StartNew();
        while (!condition())
        {
            Assert.True(sw.Elapsed < TimeSpan.FromSeconds(seconds), "timed out");
            await Task.Delay(50);
        }
    }

    /// <summary>
    /// Stands in for amql-cli tokenizer generate: writes start and points to the run's log, reads control.json
    /// between "merges" and answers each request by seq (vocab applied, level refused), and finishes on stop.
    /// </summary>
    private sealed class ScriptedHost : ITokenizerHost
    {
        private readonly object _ui = new();

        public string? StopAsked { get; private set; }

        public T Locked<T>(Func<T> f)
        {
            lock (_ui)
            {
                return f();
            }
        }

        public void Locked(Action a)
        {
            lock (_ui)
            {
                a();
            }
        }

        public void Run(Action action)
        {
            lock (_ui)
            {
                action();
            }
        }

        public async Task<int> RunAsync(IReadOnlyList<string> arguments, Action<string> onLine, CancellationToken cancel)
        {
            string run = arguments[arguments.ToList().IndexOf("--out") + 1];
            Directory.CreateDirectory(run);
            string log = Path.Combine(run, TokenizerLog.FileName);
            string control = Path.Combine(run, TokenizerControl.FileName);
            onLine("generator says hello");
            using var writer = new StreamWriter(new FileStream(log, FileMode.Append, FileAccess.Write, FileShare.Read)) { AutoFlush = true };
            void Write(string json) => writer.WriteLine(json);
            Write("""{"event":"start","time":"2026-12-20T10:00:00Z","spec":{},"corpus":{"files":1,"bytes":11},"model":null}""");
            long answered = 0;
            for (int vocab = 300; vocab < 100_000; vocab += 10)
            {
                cancel.ThrowIfCancellationRequested();
                Write($$"""{"event":"point","vocab":{{vocab}},"bytes_per_token":1.5,"cost":{{100000.0 / vocab + vocab / 1000.0}},"support_ok":true,"newest":["t{{vocab}}"]}""");
                if (File.Exists(control))
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(control));
                    var o = doc.RootElement;
                    long seq = o.GetProperty("seq").GetInt64();
                    if (seq > answered)
                    {
                        answered = seq;
                        var applied = new List<string>();
                        var refused = new Dictionary<string, string>();
                        if (o.TryGetProperty("vocab", out _)) applied.Add("vocab");
                        if (o.TryGetProperty("level", out _)) refused["level"] = "not in this script";
                        if (o.TryGetProperty("stop", out var stop)) { applied.Add("stop"); StopAsked = stop.GetString(); }
                        Write(JsonSerializer.Serialize(new Dictionary<string, object> { ["event"] = "control", ["seq"] = seq, ["applied"] = applied, ["refused"] = refused }));
                        if (StopAsked is not null)
                        {
                            Write($$"""{"event":"done","vocab":{{vocab}},"stopped_because":"stopped"}""");
                            return 0;
                        }
                    }
                }
                await Task.Delay(30, cancel);
            }
            return 0;
        }
    }

    // ── the real generator ──────────────────────────────────────────────────

    /// <summary>
    /// Runs the real amql-cli tokenizer (built beside the tests) on a small file and follows it
    /// through the session: the start, points as they come, a pause, a live size change answered
    /// by its seq, continue, stop at the best size, done, and the files written.
    /// </summary>
    [TokenizerCliFact]
    public async Task RealGenerator_IsFollowedThroughTheSession()
    {
        string data = Path.Combine(_dir, "corpus.txt");
        var rng = new Random(11);
        // Enough distinct words that the merges outlast the steps below (about 40,000 merges to make).
        var words = Enumerable.Range(0, 40_000).Select(_ => new string(Enumerable.Range(0, rng.Next(4, 11)).Select(_ => (char)('a' + rng.Next(26))).ToArray())).ToArray();
        var text = new StringBuilder();
        for (int line = 0; line < 20_000; line++)
        {
            for (int w = 0; w < 12; w++)
            {
                text.Append(words[rng.Next(words.Length)]).Append(' ');
            }
            text.Append(".\n");
        }
        File.WriteAllText(data, text.ToString());
        var host = new RealCliHost();
        var session = new TokenizerSession(host);
        var settings = new TokenizerSettings
        {
            DataFiles = { data }, RunDirectory = Path.Combine(_dir, "real"), VocabAuto = false, Vocab = 60_000, Hidden = 64, Layers = 2, ReportEvery = 20,
        };
        Assert.Empty(TokenizerArguments.Problems(settings));
        host.Run(() => session.Start(settings));
        await Until(() => host.Locked(() => session.Progress.Points.Count > 0 || !session.IsActive), 120);
        Assert.True(host.Locked(() => session.CanControl), session.Message + Environment.NewLine + string.Join(Environment.NewLine, session.Output));
        Assert.True(session.Progress.Started);
        Assert.NotNull(session.Progress.Corpus);

        // Pause; the answer is matched by its seq.
        var pause = host.Locked(() => session.SetPaused(true))!;
        await Until(() => host.Locked(() => pause.Answer is not null && session.Progress.Paused), 60);
        Assert.Contains("pause", pause.Answer!.Applied);
        Assert.Equal(TokenizerSessionState.Paused, host.Locked(() => session.State));
        int pausedAt = host.Locked(() => session.Progress.Latest!.Vocab);

        // A live change while paused: a new size a little past where it stands.
        string target = (pausedAt + 20_000).ToString(CultureInfo.InvariantCulture);
        var change = host.Locked(() => session.Send(new TokenizerControlRequest { Vocab = target }))!;
        Assert.True(change.Seq > pause.Seq);
        await Until(() => host.Locked(() => change.Answer is not null), 60);
        Assert.Equal(change.Seq, change.Answer!.Seq);
        Assert.Contains("vocab", change.Answer.Applied);
        Assert.Empty(change.Answer.Refused);

        // Continue, then stop at the best size so far.
        var resume = host.Locked(() => session.SetPaused(false))!;
        await Until(() => host.Locked(() => resume.Answer is not null && !session.Progress.Paused), 60);
        var stop = host.Locked(() => session.Send(new TokenizerControlRequest { Stop = "best" }));
        await Until(() => host.Locked(() => session.State is TokenizerSessionState.Finished or TokenizerSessionState.Failed or TokenizerSessionState.Stopped), 120);
        Assert.True(session.State == TokenizerSessionState.Finished, session.Message + Environment.NewLine + string.Join(Environment.NewLine, session.Output));
        Assert.Equal(TokenizerEnd.Finished, session.Progress.End);
        Assert.Equal(0, session.ExitCode);
        Assert.NotNull(session.Progress.Done);
        Assert.True(session.Progress.Done!.Vocab <= int.Parse(target, CultureInfo.InvariantCulture));
        Assert.NotNull(stop);                                   // written at once: nothing was waiting for an answer
        Assert.True(session.Progress.Done.StoppedBecause == "stopped", $"ended {session.Progress.Done.StoppedBecause} at {session.Progress.Done.Vocab}, paused at {pausedAt}, {session.Progress.Points.Count} points");
        foreach (string file in new[] { TokenizerRuns.TokenizerFile, Amql.Hf.TokenizerBuild.TokenizerSpec.FileName, "tokenizer_config.json" })
        {
            Assert.True(File.Exists(Path.Combine(settings.RunDirectory, file)), file + " was not written");
        }
        Assert.Equal(TokenizerRunState.Finished, TokenizerRuns.Describe(settings.RunDirectory).State);
        Assert.NotEmpty(TokenizerFiles.Longest(Path.Combine(settings.RunDirectory, TokenizerRuns.TokenizerFile), 5));
        // The run's own system tokens are the defaults, read back the way Adjust reads a model's.
        Assert.Equal(TokenizerSystemTokens.Defaults().Select(t => t.Text), TokenizerSystemTokens.FromModel(settings.RunDirectory)!.Select(t => t.Text));
    }

    /// <summary>
    /// A command line the Train page would start, run by the real amql-cli for two steps on the CPU, small: the page's
    /// settings are kept, only the length, device and sizes are the test's, and the run goes into the test folder.
    /// </summary>
    private (int Code, string Output) RunTrainBriefly(TrainingSettings settings, string run)
    {
        var s = settings.Clone();
        s.Length = TrainingLength.Steps;
        s.Steps = 2;
        s.Device = "cpu";
        s.Threads = 4;
        s.SeqLen = 64;
        s.Batch = 4;
        s.RunDirectory = run;
        var psi = new ProcessStartInfo("dotnet") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
        psi.ArgumentList.Add(RealCliHost.Cli);
        psi.ArgumentList.Add(TrainingArguments.Command);
        foreach (var a in TrainingArguments.Start(s))
        {
            psi.ArgumentList.Add(a);
        }
        using var p = Process.Start(psi)!;
        try
        {
            p.PriorityClass = ProcessPriorityClass.BelowNormal;
        }
        catch (Exception)
        {
        }
        var err = p.StandardError.ReadToEndAsync();
        string output = p.StandardOutput.ReadToEnd();
        p.WaitForExit();
        return (p.ExitCode, TrainingArguments.CommandLine(TrainingArguments.Start(s)) + Environment.NewLine + output + err.Result);
    }

    private static void RunCli(params string[] args)
    {
        var psi = new ProcessStartInfo("dotnet") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
        psi.ArgumentList.Add(RealCliHost.Cli);
        foreach (var a in args)
        {
            psi.ArgumentList.Add(a);
        }
        using var p = Process.Start(psi)!;
        var err = p.StandardError.ReadToEndAsync();
        string output = p.StandardOutput.ReadToEnd();
        p.WaitForExit();
        Assert.True(p.ExitCode == 0, $"amql-cli {string.Join(' ', args)}: {output}{err.Result}");
    }

    /// <summary>A tiny untrained create-model container (no tokenizer yet), on the CPU in a second.</summary>
    private string TinyModel(string name)
    {
        string c = Path.Combine(_dir, name);
        RunCli("create-model", "--out", c, "--hidden", "64", "--layers", "2", "--heads", "4", "--kv-heads", "2", "--head-dim", "16", "--intermediate", "128", "--context", "256");
        return c;
    }

    private static async Task<TokenizerSession> Follow(RealCliHost host, TokenizerSettings settings)
    {
        var session = new TokenizerSession(host);
        host.Run(() => session.Start(settings));
        await Until(() => host.Locked(() => !session.IsActive), 300);
        Assert.True(session.State == TokenizerSessionState.Finished, session.Message + Environment.NewLine + string.Join(Environment.NewLine, session.Output));
        return session;
    }

    /// <summary>
    /// New tokenizer, end to end through the page's own classes and the real amql-cli: generate for a new model, Check
    /// first (nothing written), Put it in the model (the report read), and the Train page settings for pre-training
    /// (the report's own stage 3) accepted by train for two steps; then Undo.
    /// </summary>
    [TokenizerCliFact]
    public async Task RealNewTokenizer_GoesIntoTheModel_AndItsPreTrainingRuns()
    {
        string data = TokenizerRemapTests.Corpus(_dir, 1000, seed: 7);
        string c = TinyModel("new");
        var host = new RealCliHost();
        var settings = new TokenizerSettings { Container = c, DataFiles = { data }, RunDirectory = Path.Combine(_dir, "tok"), VocabAuto = false, Vocab = 600 };
        Assert.Empty(TokenizerArguments.Problems(settings));
        var session = await Follow(host, settings);
        Assert.True(File.Exists(Path.Combine(settings.RunDirectory, TokenizerRuns.TokenizerFile)));
        Assert.False(File.Exists(Path.Combine(c, "tokenizer.json")));

        // Check first: the report, marked a dry run, and nothing written.
        var (checkResult, check) = await TokenizerCommands.ApplyFreshAsync(host, c, settings.RunDirectory, settings, settings.DataFiles, dryRun: true);
        Assert.True(check is not null, checkResult.Text);
        Assert.True(check!.DryRun);
        Assert.Null(check.Written);
        Assert.False(File.Exists(Path.Combine(c, "tokenizer.json")));
        Assert.False(File.Exists(Path.Combine(c, TokenizerChangeReport.FileName)));

        // Put it in the model.
        byte[] indexBefore = File.ReadAllBytes(Path.Combine(c, "index.json"));
        var (result, report) = await TokenizerCommands.ApplyFreshAsync(host, c, settings.RunDirectory, settings, settings.DataFiles);
        Assert.True(report is not null, result.Text);
        Assert.True(report!.Fresh);
        Assert.Equal(600, report.NewVocab);
        Assert.NotNull(report.Written);
        Assert.Equal(new[] { 3 }, report.Recommended.Select(r => r.Stage));
        var onDisk = TokenizerChangeReport.Read(c)!;
        Assert.Equal(report.NewVocab, onDisk.NewVocab);
        Assert.Equal(Path.GetFullPath(settings.RunDirectory).TrimEnd('\\', '/'), Path.GetFullPath(onDisk.Tokenizer!).TrimEnd('\\', '/'));

        // Pre-training as the page sets it up: the report's stage 3, with its learning rate, accepted by train.
        var pre = TokenizerRecommendations.PreTraining(c, settings.DataFiles, _dir, onDisk);
        Assert.Equal(c, pre.Container);
        Assert.Equal(TokenizerRecommendations.FromArgs(onDisk.Recommended[0].Args).LearningRate, pre.LearningRate);
        var (code, output) = RunTrainBriefly(pre, Path.Combine(_dir, "pre"));
        Assert.True(code == 0, output);
        Assert.True(File.Exists(Path.Combine(_dir, "pre", "train.log.jsonl")), output);

        // Undo after training in place: refused so as not to lose it, and the page asks before --force.
        Assert.NotNull(onDisk.Undo);
        string undo = Path.GetFileName(onDisk.Undo!.TrimEnd('/', '\\'));
        var refused = await TokenizerCommands.RestoreAsync(host, c, null, undo);
        Assert.False(refused.Ok);
        Assert.True(TokenizerCommands.RestoreNeedsForce(refused), refused.Text);
        var restored = await TokenizerCommands.RestoreAsync(host, c, null, undo, force: true);
        Assert.True(restored.Ok, restored.Text);
        Assert.False(File.Exists(Path.Combine(c, "tokenizer.json")), "Undo left the tokenizer in the model: " + restored.Text);
        Assert.Equal(indexBefore, File.ReadAllBytes(Path.Combine(c, "index.json")));
        _ = session;
    }

    /// <summary>
    /// Adjust, end to end: Check first on the model, adapt --grow followed through the session with its log, the change
    /// report read, the stage 1 button's Train page settings accepted by train for two steps, and Undo putting the
    /// container back as it was.
    /// </summary>
    [TokenizerCliFact]
    public async Task RealAdjust_GrowsTheModel_Stage1Runs_AndUndoRestoresIt()
    {
        string data = TokenizerRemapTests.Corpus(_dir, 1000, seed: 7);
        string c = TinyModel("trained");
        RunCli("tokenizer", "generate", c, "--data", data, "--out", Path.Combine(_dir, "tok"), "--vocab", "600", "--apply");
        byte[] tokenizerBefore = File.ReadAllBytes(Path.Combine(c, "tokenizer.json"));
        byte[] indexBefore = File.ReadAllBytes(Path.Combine(c, "index.json"));
        var host = new RealCliHost();
        var settings = new TokenizerSettings
        {
            Mode = TokenizerMode.Adjust, Container = c, DataFiles = { data }, RunDirectory = Path.Combine(_dir, "adapt"),
            Change = TokenizerChangeKind.Grow, ChangeBy = 200, Output = TokenizerOutput.InPlace,
        };
        // The model's own level is kept: the page says no --level unless it is changed.
        settings.Level = TokenizerModelSpec.Level(c) ?? settings.Level;
        Assert.DoesNotContain("--level", TokenizerArguments.Start(settings));
        Assert.Empty(TokenizerArguments.Problems(settings));

        // Check first: the model takes a change; nothing is written.
        var (checkResult, check) = await TokenizerCommands.ApplyAsync(host, TokenizerArguments.CheckAdjust(settings));
        Assert.True(check is not null, checkResult.Text);
        Assert.True(check!.DryRun);
        Assert.Equal(tokenizerBefore, File.ReadAllBytes(Path.Combine(c, "tokenizer.json")));

        var session = await Follow(host, settings);
        Assert.True(session.Progress.Started);
        Assert.NotNull(session.Progress.Done);
        Assert.Equal(TokenizerEnd.Finished, session.Progress.End);
        var record = session.Record!;
        Assert.Equal(c, record.ChangedContainer);
        var report = TokenizerChangeReport.Read(record.ChangedContainer);
        Assert.NotNull(report);
        Assert.Equal(600, report!.OldVocab);
        Assert.Equal(800, report.NewVocab);
        Assert.NotNull(report.Undo);
        Assert.Contains(1, report.Recommended.Select(r => r.Stage));

        // The stage 1 button: the report's own arguments on the Train page, accepted by train.
        var stages = TokenizerRecommendations.For(report, record.ChangedContainer, record.DataFiles, _dir);
        var stage1 = stages.Single(st => st.Stage == 1);
        Assert.Equal(report.Recommended.Single(r => r.Stage == 1).Why, stage1.Why);
        Assert.Equal("new", stage1.Settings.TrainRows);
        var (code, output) = RunTrainBriefly(stage1.Settings, Path.Combine(_dir, "stage1"));
        Assert.True(code == 0, output);

        // Undo puts the container back. train wrote into the model (the recommendation keeps --out for its run, and
        // the result goes into the container), so the restore is refused until it is forced, as the page asks.
        string undo = Path.GetFileName(report.Undo!.TrimEnd('/', '\\'));
        var refused = await TokenizerCommands.RestoreAsync(host, c, null, undo);
        Assert.True(TokenizerCommands.RestoreNeedsForce(refused), refused.Text);
        var restored = await TokenizerCommands.RestoreAsync(host, c, null, undo, force: true);
        Assert.True(restored.Ok, restored.Text);
        Assert.Equal(tokenizerBefore, File.ReadAllBytes(Path.Combine(c, "tokenizer.json")));
        Assert.Equal(indexBefore, File.ReadAllBytes(Path.Combine(c, "index.json")));
    }

    /// <summary>tokenizer estimate --json from the real amql-cli, read by the page's parser.</summary>
    [TokenizerCliFact]
    public async Task RealEstimate_IsRead()
    {
        string data = Path.Combine(_dir, "est.txt");
        var text = new StringBuilder();
        for (int i = 0; i < 600; i++)
        {
            text.Append("the quick brown fox jumps over the lazy dog ").Append(i % 23).Append(". tokenizers learn the pieces of text that come up often.\n");
        }
        File.WriteAllText(data, text.ToString());
        var settings = new TokenizerSettings { DataFiles = { data }, Hidden = 128, Layers = 2, Context = 1024, MaxEmbeddingShare = 0.4 };
        Assert.Empty(TokenizerArguments.Problems(settings, estimate: true));
        var (result, estimate) = await TokenizerCommands.EstimateAsync(new RealCliHost(), settings);
        Assert.True(result.Ok, result.Text);
        Assert.NotNull(estimate);
        Assert.NotEmpty(estimate!.Points);
        Assert.NotNull(estimate.SweetSpot);
        Assert.Equal(128, estimate.Model!.Hidden);
        Assert.Equal(1024, estimate.Model.ContextLength);
        Assert.True(estimate.Corpus!.Bytes > 0);
        Assert.Equal(0.4, estimate.MaxEmbeddingShare);
        Assert.NotNull(estimate.StoppedBecause);
        Assert.All(estimate.Points, p => Assert.NotNull(p.Level));
        Assert.Contains(estimate.Points, p => p.ContextBytes is > 0);
    }

    /// <summary>The amql-cli built beside the tests, run through dotnet.</summary>
    private sealed class RealCliHost : ITokenizerHost
    {
        private readonly object _ui = new();

        public static string Cli => Path.Combine(AppContext.BaseDirectory, "amql-cli.dll");

        public T Locked<T>(Func<T> f)
        {
            lock (_ui)
            {
                return f();
            }
        }

        public void Run(Action action)
        {
            lock (_ui)
            {
                action();
            }
        }

        public async Task<int> RunAsync(IReadOnlyList<string> arguments, Action<string> onLine, CancellationToken cancel)
        {
            var psi = new ProcessStartInfo("dotnet") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
            psi.ArgumentList.Add(Cli);
            psi.ArgumentList.Add(TokenizerArguments.Command);
            foreach (var a in arguments)
            {
                psi.ArgumentList.Add(a);
            }
            using var p = Process.Start(psi)!;
            p.OutputDataReceived += (_, e) => { if (e.Data is not null) onLine(e.Data); };
            p.ErrorDataReceived += (_, e) => { if (e.Data is not null) onLine("[stderr] " + e.Data); };
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            try
            {
                await p.WaitForExitAsync(cancel);
            }
            catch (OperationCanceledException)
            {
                p.Kill(entireProcessTree: true);
                throw;
            }
            p.WaitForExit();
            return p.ExitCode;
        }
    }
}

/// <summary>A fact that is skipped while the amql-cli beside the tests has no <c>tokenizer</c> command.</summary>
public sealed class TokenizerCliFactAttribute : FactAttribute
{
    private static readonly Lazy<string?> Missing = new(() =>
    {
        string cli = Path.Combine(AppContext.BaseDirectory, "amql-cli.dll");
        if (!File.Exists(cli))
        {
            return $"{cli} is not built beside the tests.";
        }
        try
        {
            var psi = new ProcessStartInfo("dotnet") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
            psi.ArgumentList.Add(cli);
            psi.ArgumentList.Add("tokenizer");
            psi.ArgumentList.Add("--help");
            using var p = Process.Start(psi)!;
            var output = p.StandardOutput.ReadToEndAsync();
            var error = p.StandardError.ReadToEndAsync();
            if (!p.WaitForExit(30_000))
            {
                p.Kill(entireProcessTree: true);
                return "amql-cli tokenizer --help did not answer within 30 s.";
            }
            string said = output.Result + error.Result;
            return said.Contains("tokenizer generate", StringComparison.Ordinal) ? null
                : "amql-cli has no tokenizer command in this build (the generator is built separately; this test is enabled once it is merged).";
        }
        catch (Exception e)
        {
            return $"amql-cli could not be run: {e.Message}";
        }
    });

    public TokenizerCliFactAttribute()
    {
        if (Missing.Value is { } reason)
        {
            Skip = reason;
        }
    }
}
