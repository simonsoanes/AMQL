using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Classify;
using Amql.Gui.Classify;
using Amql.Gui.Training;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's Classify page without its UI (src/Amql.Gui/Classify/ClassifyModel.cs and ClassifySession.cs,
/// compiled into this project): the amql-cli arguments of everything it does, that the API key never reaches them,
/// the page's settings JSON old and new, the server choices, the two starting points for rules, the files "Train on
/// this" hands the Train page, what <c>classify preview --json</c> prints, and the session following a run's log.
/// </summary>
public sealed class StudioClassifyTests : IDisposable
{
    private const string Key = "sk-test-secret-0123";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-classify-page-" + Guid.NewGuid().ToString("N"));

    public StudioClassifyTests() => Directory.CreateDirectory(_dir);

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

    // The options AppSettings reads and writes settings.json with.
    private static readonly JsonSerializerOptions SettingsJson = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
    };

    // ── arguments ───────────────────────────────────────────────────────────

    [Fact]
    public void RunAtDefaultsNamesRulesDataAndFolderOnly()
    {
        var args = ClassifyArguments.Run(new ClassifyRunRequest { Rules = "r.classify.json", Data = new[] { "a.csv", " ", "b.jsonl.gz" }, Out = "runs/x" });
        Assert.Equal(new[] { "run", "--rules", "r.classify.json", "--data", "a.csv", "--data", "b.jsonl.gz", "--out", "runs/x" }, args);
    }

    [Fact]
    public void RunAwayFromDefaultsCarriesEveryOverride()
    {
        var args = ClassifyArguments.Run(new ClassifyRunRequest
        {
            Rules = "r.json", Data = new[] { "a.csv" }, Out = "o", Resume = true, Force = true, Limit = 5000,
            Server = "http://10.0.0.2:8000", Model = "m", Batch = 32, Concurrency = 4, BlockRows = 100000, BlockMegabytes = 256.5,
        });
        Assert.Equal(new[]
        {
            "run", "--rules", "r.json", "--data", "a.csv", "--out", "o", "--resume", "--force", "--limit", "5000",
            "--server", "http://10.0.0.2:8000", "--model", "m", "--batch", "32", "--concurrency", "4",
            "--block-rows", "100000", "--block-mb", "256.5",
        }, args);
    }

    [Fact]
    public void PreviewDetectAndModelsAskForJson()
    {
        Assert.Equal(new[] { "preview", "--rules", "r.json", "--data", "a.csv", "--json" }, ClassifyArguments.Preview("r.json", "a.csv"));
        Assert.Equal(new[] { "preview", "--rules", "r.json", "--data", "a.csv", "--rows", "5", "--json" }, ClassifyArguments.Preview("r.json", "a.csv", 5));
        Assert.Equal(new[] { "detect", "a.csv", "--json" }, ClassifyArguments.Detect("a.csv"));
        Assert.Equal(new[] { "detect", "a.csv", "--rows", "10", "--json" }, ClassifyArguments.Detect("a.csv", 10));
        Assert.Equal(new[] { "models", "--server", "http://h:1", "--json" }, ClassifyArguments.Models(" http://h:1 "));
    }

    [Fact]
    public void CommandLineQuotesWhatNeedsIt()
    {
        string line = ClassifyArguments.CommandLine(ClassifyArguments.Run(new ClassifyRunRequest { Rules = @"C:\my rules\r.json", Data = new[] { "a.csv" }, Out = "o" }));
        Assert.Equal("amql-cli classify run --rules \"C:\\my rules\\r.json\" --data a.csv --out o", line);
    }

    [Fact]
    public void TheKeyGoesOnlyInTheEnvironment()
    {
        Assert.Null(ClassifyArguments.Environment(null));
        Assert.Null(ClassifyArguments.Environment(""));
        var env = ClassifyArguments.Environment(Key)!;
        Assert.Equal(Key, env[ClassifyArguments.ApiKeyVariable]);
        Assert.Equal("AMQL_CLASSIFY_API_KEY", ClassifyArguments.ApiKeyVariable);

        // No argument list is ever given the key, so none can hold it; check the request type has nowhere to put one.
        Assert.DoesNotContain(typeof(ClassifyRunRequest).GetProperties(), p => p.Name.Contains("Key", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public async Task TheSessionPassesTheKeyInTheEnvironmentAndNeverOnTheCommandLine()
    {
        IReadOnlyList<string>? seenArgs = null;
        IReadOnlyDictionary<string, string>? seenEnv = null;
        var session = new ClassifySession((args, env, line, _) =>
        {
            seenArgs = args;
            seenEnv = env;
            line("[]");
            return Task.FromResult(0);
        }, a => a());
        var (rows, result) = await session.PreviewAsync("r.json", "a.csv", 20, Key);
        Assert.True(result.Ok);
        Assert.Empty(rows!);
        Assert.Equal(Key, seenEnv![ClassifyArguments.ApiKeyVariable]);
        Assert.DoesNotContain(seenArgs!, a => a.Contains(Key, StringComparison.Ordinal));
    }

    // ── settings ────────────────────────────────────────────────────────────

    [Fact]
    public void SettingsSurviveAJsonRoundTrip()
    {
        var s = new ClassifyPageSettings
        {
            DataFiles = { "a.csv", "b.jsonl" }, RulesFile = "r.classify.json", RulesJson = "{\"version\":1}",
            Server = "url", ServerUrl = "http://h:8000", Model = "m", RunsFolder = "runs", RunName = "first", AutoName = false,
            Batch = 16, Concurrency = 2, BlockRows = 1000, BlockMegabytes = 1.5, Limit = 99, PreviewRows = 7,
        };
        s.AddRecent(Path.Combine(_dir, "r.classify.json"));
        string json = JsonSerializer.Serialize(s, SettingsJson);
        Assert.DoesNotContain(Key, json);
        var back = JsonSerializer.Deserialize<ClassifyPageSettings>(json, SettingsJson)!;
        Assert.Equal(json, JsonSerializer.Serialize(back, SettingsJson));
        Assert.Equal(new[] { "a.csv", "b.jsonl" }, back.DataFiles);
        Assert.Equal(1.5, back.BlockMegabytes);
        Assert.False(back.AutoName);
    }

    [Fact]
    public void SettingsSavedBeforeThePageExistedLoadWithDefaults()
    {
        // settings.json written before the Classify page has no "classify" section; one with only some fields fills the rest.
        var empty = JsonSerializer.Deserialize<ClassifyPageSettings>("{}", SettingsJson)!;
        Assert.Empty(empty.DataFiles);
        Assert.Equal("", empty.RulesFile);
        Assert.Null(empty.RulesJson);
        Assert.True(empty.AutoName);
        Assert.Equal(ClassifyArguments.DefaultPreviewRows, empty.PreviewRows);
        Assert.Null(empty.Batch);

        var partial = JsonSerializer.Deserialize<ClassifyPageSettings>("{ \"model\": \"m\", \"unknownLater\": 3, }", SettingsJson)!;
        Assert.Equal("m", partial.Model);
        Assert.Empty(partial.RecentRules);
    }

    [Fact]
    public void RecentRulesAreNewestFirstWithoutRepeatsAndCapped()
    {
        var s = new ClassifyPageSettings();
        for (int i = 0; i < 12; i++)
        {
            s.AddRecent(Path.Combine(_dir, $"r{i}.classify.json"));
        }
        s.AddRecent(Path.Combine(_dir, "r5.classify.json"));
        Assert.Equal(ClassifyPageSettings.MaxRecent, s.RecentRules.Count);
        Assert.EndsWith("r5.classify.json", s.RecentRules[0]);
        Assert.Single(s.RecentRules, p => p.EndsWith("r5.classify.json"));
    }

    [Fact]
    public void ASnapshotRestoresTheConfigurationButNotTheRecentFiles()
    {
        var s = new ClassifyPageSettings { DataFiles = { "a.csv" }, RulesJson = "{}", Model = "m", RunName = "x", Limit = 5 };
        var snap = ClassifySnapshot.From(s);
        var other = new ClassifyPageSettings { Model = "n", RecentRules = { "keep.json" } };
        snap.ApplyTo(other);
        Assert.Equal("m", other.Model);
        Assert.Equal("{}", other.RulesJson);
        Assert.Equal(5, other.Limit);
        Assert.False(other.AutoName);
        Assert.Equal(new[] { "keep.json" }, other.RecentRules);
    }

    // ── servers ─────────────────────────────────────────────────────────────

    private static readonly KnownServer Local = new("local", "This computer", "http://127.0.0.1:8000", () => "local-key");
    private static readonly KnownServer[] Remotes = { new("dgx", "DGX", "http://dgx:8000", () => Key), new("open", "Open", "https://open:443", () => "") };

    [Fact]
    public void ChoicesListTheLocalServerWhenRunningThenRemotesThenAUrl()
    {
        var running = ClassifierServerList.Choices(Local, true, Remotes);
        Assert.Equal(new[] { "local", "dgx", "open", "url" }, running.Select(c => c.Id));
        Assert.Equal(new[] { "dgx", "open", "url" }, ClassifierServerList.Choices(Local, false, Remotes).Select(c => c.Id));
        Assert.Equal("local", ClassifierServerList.Choices(Local, false, Remotes, keep: "local")[0].Id);
        Assert.DoesNotContain(running, c => c.Label.Contains(Key));
    }

    [Fact]
    public void ResolveEachKindOfChoice()
    {
        Assert.Equal(("http://127.0.0.1:8000", "local-key"), ClassifierServerList.Resolve("local", Local, Remotes));
        Assert.Equal(("http://dgx:8000", Key), ClassifierServerList.Resolve("dgx", Local, Remotes));
        Assert.Equal(("https://open:443", (string?)null), ClassifierServerList.Resolve("open", Local, Remotes));
        Assert.Equal(("http://any:9/v", (string?)null), ClassifierServerList.Resolve(" http://any:9/v/ ", Local, Remotes));
        Assert.Equal(("HTTPS://x", (string?)null), ClassifierServerList.Resolve("HTTPS://x", Local, Remotes));
        Assert.Null(ClassifierServerList.Resolve("url", Local, Remotes));
        Assert.Null(ClassifierServerList.Resolve("", Local, Remotes));
        Assert.Null(ClassifierServerList.Resolve(null, Local, Remotes));
        Assert.Null(ClassifierServerList.Resolve("gone", Local, Remotes));
        Assert.Equal("dgx", ClassifierServerList.IdOf("http://dgx:8000/", Local, Remotes));
        Assert.Equal("local", ClassifierServerList.IdOf("http://127.0.0.1:8000", Local, Remotes));
        Assert.Null(ClassifierServerList.IdOf("http://elsewhere", Local, Remotes));
    }

    // ── starting points ─────────────────────────────────────────────────────

    [Fact]
    public void BothStartersValidateClean()
    {
        var columns = new[] { "question", "answer" };
        var sort = ClassifyStarters.SortByLabel(columns, new[] { "Billing", "Tech support", "billing", "" }, "http://h:8000", "m");
        Assert.Empty(sort.Validate(columns));
        Assert.Equal(new[] { "billing", "tech-support", "other" }, sort.Outputs.Keys);
        Assert.Equal("other", sort.Otherwise!.Output);

        var keep = ClassifyStarters.KeepOrDrop(columns, "http://h:8000", "m", 0.8, "good");
        Assert.Empty(keep.Validate(columns));
        Assert.True(keep.Outputs["keep"].Train);
        Assert.Null(keep.Otherwise!.Output);

        // They survive saving and loading.
        string path = Path.Combine(_dir, "k" + ClassifyRules.Extension);
        keep.Save(path);
        Assert.Empty(ClassifyRules.Load(path).Validate(columns));
    }

    [Fact]
    public void OutputNamesFromLabelsAreFolderNames()
    {
        Assert.Equal("tech-support", ClassifyStarters.OutputName("Tech Support", 0));
        Assert.Equal("label-3", ClassifyStarters.OutputName("???", 2));
        Assert.Equal("{text}", ClassifyStarters.TextTemplate(Array.Empty<string>()));
        Assert.Equal("{a}\n{b}", ClassifyStarters.TextTemplate(new[] { "a", "b" }));
    }

    // ── train on this ───────────────────────────────────────────────────────

    [Fact]
    public void TrainOnThisHandsTheTrainOutputsClosedBlocksThatExist()
    {
        string run = Path.Combine(_dir, "run");
        Directory.CreateDirectory(Path.Combine(run, "keep"));
        ClassifyStarters.KeepOrDrop(new[] { "text" }, "http://h", "m", 0.5).Save(Path.Combine(run, ClassifyRuns.RulesFile));
        File.WriteAllText(Path.Combine(run, "keep", "block-000001.jsonl"), "{\"text\":\"a\"}\n");
        File.WriteAllText(Path.Combine(run, "keep", "block-000002.jsonl"), "{\"text\":\"b\"}\n");
        var manifest = new ClassifyManifest
        {
            RulesHash = "h", Started = DateTime.UtcNow, Updated = DateTime.UtcNow, Finished = true,
            Blocks =
            {
                new BlockInfo("keep", Path.Combine("keep", "block-000001.jsonl"), 1, 13),
                new BlockInfo("keep", Path.Combine("keep", "block-000002.jsonl"), 1, 13),
                new BlockInfo("keep", Path.Combine("keep", "block-000003.jsonl"), 1, 13),      // listed, gone from disk
                new BlockInfo("other", Path.Combine("other", "block-000001.jsonl"), 1, 13),
            },
        };
        manifest.Save(run);

        var info = ClassifyRuns.Describe(run, _ => false);
        Assert.Equal(ClassifyRunState.Finished, info.State);
        Assert.Equal(new[] { "keep" }, ClassifyTrainOn.TrainOutputs(run));
        var files = ClassifyTrainOn.Files(info, "keep");
        Assert.Equal(new[] { Path.Combine(run, "keep", "block-000001.jsonl"), Path.Combine(run, "keep", "block-000002.jsonl") }, files);

        var form = new TrainingSettings { DataFiles = { "old.jsonl" } };
        ClassifyTrainOn.Into(form, files);
        Assert.Equal(files, form.DataFiles);

        Assert.Empty(ClassifyTrainOn.TrainOutputs(Path.Combine(_dir, "no-such-run")));
        Assert.Equal((null, null), ClassifyTrainOn.HeldOut(info, "keep"));   // no held-out twin: the held-out file is left alone
    }

    [Fact]
    public void TrainOnThis_FillsTheHeldOutFile_WithTheTwinsOneBlock_AndSaysWhyNotWithSeveral()
    {
        string run = Path.Combine(_dir, "held");
        var rules = ClassifyStarters.KeepOrDrop(new[] { "text" }, "http://h", "m", 0.5);
        rules.Outputs["keep"].HeldOut = new HeldOutSpec { Share = 0.1 };
        rules.Save(Path.Combine(run, ClassifyRuns.RulesFile));
        foreach (var (folder, name) in new[] { ("keep", "block-000001.jsonl"), ("keep-heldout", "block-000001.jsonl") })
        {
            Directory.CreateDirectory(Path.Combine(run, folder));
            File.WriteAllText(Path.Combine(run, folder, name), "{\"text\":\"a\"}\n");
        }
        var manifest = new ClassifyManifest
        {
            RulesHash = "h", Started = DateTime.UtcNow, Updated = DateTime.UtcNow, Finished = true,
            Blocks =
            {
                new BlockInfo("keep", Path.Combine("keep", "block-000001.jsonl"), 1, 13),
                new BlockInfo("keep-heldout", Path.Combine("keep-heldout", "block-000001.jsonl"), 1, 13),
            },
        };
        manifest.Save(run);
        var info = ClassifyRuns.Describe(run, _ => false);

        // The twin is not itself an output to train on.
        Assert.Equal(new[] { "keep" }, ClassifyTrainOn.TrainOutputs(run));
        var (file, note) = ClassifyTrainOn.HeldOut(info, "keep");
        Assert.Equal(Path.Combine(run, "keep-heldout", "block-000001.jsonl"), file);
        Assert.Contains("keep-heldout's block", note);
        var form = new TrainingSettings { DataFiles = { "old.jsonl" }, EvalFile = "old-eval.jsonl" };
        ClassifyTrainOn.Into(form, ClassifyTrainOn.Files(info, "keep"), file);
        Assert.Equal(file, form.EvalFile);

        // Several blocks: the one held-out file cannot take them, so it is left as it was, and the note says what to do.
        File.WriteAllText(Path.Combine(run, "keep-heldout", "block-000002.jsonl"), "{\"text\":\"b\"}\n");
        manifest.Blocks.Add(new BlockInfo("keep-heldout", Path.Combine("keep-heldout", "block-000002.jsonl"), 1, 13));
        manifest.Save(run);
        info = ClassifyRuns.Describe(run, _ => false);
        (file, note) = ClassifyTrainOn.HeldOut(info, "keep");
        Assert.Null(file);
        Assert.Contains("keep-heldout has 2 blocks", note);
        Assert.Contains("held-out file is left as it was", note);
        form = new TrainingSettings { EvalFile = "old-eval.jsonl" };
        ClassifyTrainOn.Into(form, ClassifyTrainOn.Files(info, "keep"), file);
        Assert.Equal("old-eval.jsonl", form.EvalFile);

        // The summary says what each output keeps, and that a run with no classifier asks nothing.
        var summary = ClassifyText.Summary(rules);
        Assert.Contains(summary, l => l.Contains("holds out 0.1 into keep-heldout", StringComparison.Ordinal));
        rules.Classifier.Kind = "none";
        rules.Outputs["keep"].Sample = 0.5;
        rules.Outputs["keep"].Limit = 1000;
        summary = ClassifyText.Summary(rules);
        Assert.StartsWith("Classifier: none (no server, no model, no request)", summary[0]);
        Assert.Contains(summary, l => l.Contains("keeps 0.5 of its rows; at most 1,000 rows", StringComparison.Ordinal));
    }

    // ── preview output ──────────────────────────────────────────────────────

    [Fact]
    public void PreviewParsesRowsAmongOtherLines()
    {
        string printed = "reading a.csv\n" + """
            {"rows":[
              {"row":1,"label":"good","confidence":0.91,"rule":{"name":"keep","stage":"rules","output":"keep"},"record":{"text":"hello"}},
              {"ordinal":2,"decision":{"label":"bad","confidence":0.2},"stage":"otherwise","output":null},
              {"row":3,"failed":true,"error":"timeout"}
            ]}
            """;
        var rows = ClassifyPreview.Parse(printed)!;
        Assert.Equal(3, rows.Count);
        Assert.Equal(("good", 0.91, "keep", "keep"), (rows[0].Label, rows[0].Confidence!.Value, rows[0].Rule, rows[0].Output));
        Assert.Equal("text=hello", rows[0].RecordText);
        Assert.Equal(2, rows[1].Row);
        Assert.Equal("bad", rows[1].Label);
        Assert.Equal("dropped", rows[1].Where);
        Assert.True(rows[2].Failed);
        Assert.Equal("failed: timeout", rows[2].Where);
        Assert.Null(ClassifyPreview.Parse("no json here"));
    }

    [Fact]
    public void PreviewParsesWhatAmqlCliPrints()
    {
        // The shape of `amql-cli classify preview --json` (src/Amql.Cli/Program.Classify.cs, PreviewJson).
        string printed = """
            {"rules":"r","rulesHash":"abc","data":"C:/d/a.csv","rows":[
              {"row":1,"columns":{"text":"hi"},"readError":null,"decision":{"label":"good","confidence":0.9,"scores":null,"answers":null,"error":null},
               "stage":"rules","rule":"keep","ruleIndex":0,"output":"keep","train":true,"record":{"text":"hi"}},
              {"row":2,"columns":{"text":"meh"},"decision":{"label":"bad","confidence":0.3,"error":null},
               "stage":"otherwise","rule":null,"ruleIndex":null,"output":null,"train":false,"record":null},
              {"row":3,"columns":{"text":"x"},"decision":{"label":null,"confidence":null,"error":"the server said 503"},
               "stage":"otherwise","rule":null,"ruleIndex":null,"output":"failed","train":false,"record":{"text":"x"}}
            ],"counts":{"read":3}}
            """;
        var rows = ClassifyPreview.Parse(printed)!;
        Assert.Equal(3, rows.Count);
        Assert.Equal("keep", rows[0].Rule);
        Assert.Equal("keep", rows[0].Where);
        Assert.Equal("text=hi", rows[0].RecordText);
        Assert.Equal("otherwise", rows[1].Rule);
        Assert.Equal("dropped", rows[1].Where);
        Assert.True(rows[2].Failed);
        Assert.Equal("failed: the server said 503", rows[2].Where);
    }

    [Fact]
    public void PreviewShowsWhatADuplicateRepeats()
    {
        // The shape amql-cli prints for rows the rules' dedupe found (PreviewJson's "duplicate").
        string printed = """
            {"rows":[
              {"row":1,"columns":{"text":"hi"},"decision":{"label":"good","confidence":0.9},"stage":"otherwise","duplicate":null,"output":"keep","record":{"text":"hi"}},
              {"row":2,"columns":{"text":"HI"},"decision":null,"stage":"duplicate","duplicate":{"kind":"exact","input":0,"row":1,"similarity":1},"output":null,"record":null},
              {"row":3,"columns":{"text":"hi!"},"decision":null,"stage":"duplicate","duplicate":{"kind":"fuzzy","input":1,"row":1,"similarity":0.9312},"output":"dups","record":{"text":"hi!"}}
            ]}
            """;
        var rows = ClassifyPreview.Parse(printed)!;
        Assert.Null(rows[0].Duplicate);
        Assert.Equal("same as row 1", rows[1].Rule);
        Assert.Equal("dropped", rows[1].Where);
        Assert.Equal("like row 1 of input 2 (0.93)", rows[2].Duplicate);
        Assert.Equal("dups", rows[2].Where);
    }

    [Fact]
    public void TheRulesSummaryAndTheRunsList_NameTheDuplicates()
    {
        var rules = new ClassifyRules();
        Assert.Contains("Duplicates: not looked for", ClassifyText.Summary(rules));
        rules.Dedupe = new DedupeSpec
        {
            Fields = ["question", "answer"], Output = "dups", MemoryMegabytes = 256,
            Fuzzy = new DedupeFuzzy { Enabled = true, Threshold = 0.85, Shingle = "chars", Size = 5 },
        };
        Assert.Contains("Duplicates: exact and fuzzy (0.85, character 5-shingles) on question, answer; ignoring case, whitespace, unicode; written to dups; 256 MB",
            ClassifyText.Summary(rules));
        rules.Dedupe = new DedupeSpec { Normalise = new DedupeNormalise { Case = false, Whitespace = false, Unicode = false } };
        Assert.Equal("Duplicates: exact on every column; compared as written; dropped; 512 MB", ClassifyText.Dedupe(rules.Dedupe));

        var counts = new ClassifyCounts { Read = 10, Decided = 6, ExactDuplicates = 3, FuzzyDuplicates = 1 };
        var run = new ClassifyRunInfo { Directory = _dir, State = ClassifyRunState.Finished, Counts = counts, Dedupe = "exact+fuzzy" };
        Assert.Contains("3 exact and 1 fuzzy duplicates", ClassifyText.Run(run));
        Assert.DoesNotContain("duplicates", ClassifyText.Run(new ClassifyRunInfo { Directory = _dir, Counts = new ClassifyCounts { Read = 10 } }));
        var progress = new ClassifyProgress();
        Assert.Equal("", ClassifyText.Duplicates(progress));
        progress.Apply(new ClassifyLogEvent("start") { Read = 0, ExactDuplicates = 0, FuzzyDuplicates = 0 });
        progress.Apply(new ClassifyLogEvent("progress") { Read = 10, ExactDuplicates = 3, FuzzyDuplicates = 1 });
        Assert.Equal(" · 3 exact and 1 fuzzy duplicates", ClassifyText.Duplicates(progress));
    }

    // ── the session ─────────────────────────────────────────────────────────

    private static string Line(ClassifyLogEvent e) => e.ToLine() + "\n";

    private static async Task Until(Func<bool> condition, string what)
    {
        for (int i = 0; i < 400 && !condition(); i++)
        {
            await Task.Delay(25);
        }
        Assert.True(condition(), "timed out waiting for " + what);
    }

    [Fact]
    public async Task TheSessionFollowsTheLogToTheFinish()
    {
        string run = Path.Combine(_dir, "follow");
        var go = new TaskCompletionSource();
        IReadOnlyDictionary<string, string>? env = null;
        var session = new ClassifySession(async (args, e, line, cancel) =>
        {
            env = e;
            string dir = args[args.ToList().IndexOf("--out") + 1];
            Directory.CreateDirectory(dir);
            string log = Path.Combine(dir, ClassifyLog.FileName);
            line("classifying");
            File.AppendAllText(log, Line(new ClassifyLogEvent("start") { RulesName = "r", Inputs = 1, BytesTotal = 1000 }));
            File.AppendAllText(log, Line(new ClassifyLogEvent("progress")
            {
                Read = 10, Decided = 9, Failed = 1, BytesRead = 500, BytesTotal = 1000, Seconds = 1, RowsPerSecond = 10,
                Outputs = new Dictionary<string, long> { ["keep"] = 9 }, Labels = new Dictionary<string, long> { ["good"] = 9 },
            }));
            await go.Task.WaitAsync(cancel);
            File.AppendAllText(log, Line(new ClassifyLogEvent("block") { Output = "keep", File = "keep/block-000001.jsonl", Rows = 9, Bytes = 90 }));
            File.AppendAllText(log, Line(new ClassifyLogEvent("finished") { Read = 20, Decided = 19, Failed = 1, Reason = "end of data" }));
            return 0;
        }, a => { lock (_dir) a(); }, TimeSpan.FromMilliseconds(20));

        var lines = new List<string>();
        session.OutputLine += lines.Add;
        session.Start(new ClassifyRunRequest { Rules = "r.json", Data = new[] { "a.csv" }, Out = run }, Key);
        Assert.True(session.IsActive);
        Assert.DoesNotContain(Key, session.CommandLine);
        Assert.StartsWith("amql-cli classify run --rules r.json", session.CommandLine);

        await Until(() => session.State == ClassifyState.Running && session.Progress.Read == 10, "the first progress");
        Assert.Equal(0.5, session.Progress.Fraction, 3);
        Assert.Equal(9, session.Progress.Outputs["keep"]);
        Assert.True(session.CanPause);
        Assert.True(session.CanStop);

        go.SetResult();
        await Until(() => session.State == ClassifyState.Finished, "the finish");
        Assert.False(session.IsActive);
        Assert.Equal(20, session.Progress.Read);
        Assert.Single(session.Progress.Blocks);
        Assert.Equal(new[] { "classifying" }, lines);
        Assert.Equal(Key, env![ClassifyArguments.ApiKeyVariable]);
        Assert.Contains("Finished", session.Describe());
    }

    [Fact]
    public async Task PauseWritesThePauseFileAndTheRunEndsPaused()
    {
        string run = Path.Combine(_dir, "pause");
        var session = new ClassifySession(async (args, _, _, cancel) =>
        {
            Directory.CreateDirectory(run);
            string log = Path.Combine(run, ClassifyLog.FileName);
            File.AppendAllText(log, Line(new ClassifyLogEvent("start")));
            File.AppendAllText(log, Line(new ClassifyLogEvent("progress") { Read = 5 }));
            string pause = Path.Combine(run, ClassifyRuns.PauseFile);
            while (!File.Exists(pause))
            {
                await Task.Delay(10, cancel);
            }
            File.AppendAllText(log, Line(new ClassifyLogEvent("paused") { Read = 7, Reason = "pause asked for" }));
            return 0;
        }, a => { lock (_dir) a(); }, TimeSpan.FromMilliseconds(20));

        session.Start(new ClassifyRunRequest { Rules = "r.json", Data = new[] { "a.csv" }, Out = run }, null);
        await Until(() => session.CanPause, "the run to start");
        session.Pause();
        Assert.Equal(ClassifyState.Pausing, session.State);
        await Until(() => session.State == ClassifyState.Paused, "the pause");
        Assert.Equal(7, session.Progress.Read);
        Assert.Contains("Paused at 7", session.Message);
    }

    [Fact]
    public async Task StopCancelsTheProcessAndAFailureKeepsWhatItSaid()
    {
        string run = Path.Combine(_dir, "stop");
        var session = new ClassifySession(async (_, _, _, cancel) =>
        {
            Directory.CreateDirectory(run);
            File.AppendAllText(Path.Combine(run, ClassifyLog.FileName), Line(new ClassifyLogEvent("start")));
            await Task.Delay(Timeout.Infinite, cancel);
            return 0;
        }, a => { lock (_dir) a(); }, TimeSpan.FromMilliseconds(20));
        session.Start(new ClassifyRunRequest { Rules = "r.json", Data = new[] { "a.csv" }, Out = run }, null);
        await Until(() => session.State == ClassifyState.Running, "the run to start");
        session.Stop();
        await Until(() => session.State == ClassifyState.Stopped, "the stop");

        string failing = Path.Combine(_dir, "fail");
        var failed = new ClassifySession((_, _, line, _) =>
        {
            line("[stderr] the rules file does not exist: r.json");
            return Task.FromResult(2);
        }, a => { lock (_dir) a(); }, TimeSpan.FromMilliseconds(20));
        failed.Start(new ClassifyRunRequest { Rules = "r.json", Data = new[] { "a.csv" }, Out = failing }, null);
        await Until(() => failed.State == ClassifyState.Failed, "the failure");
        Assert.Contains("the rules file does not exist: r.json", failed.Message);
        Assert.Contains("exit code 2", failed.Message);
    }

    [Fact]
    public void StartRefusesAFolderThatHoldsARunUnlessResuming()
    {
        string run = Path.Combine(_dir, "taken");
        Directory.CreateDirectory(run);
        new ClassifyManifest { RulesHash = "h", Started = DateTime.UtcNow, Paused = true }.Save(run);
        var session = new ClassifySession((_, _, _, _) => Task.FromResult(0), a => a());
        Assert.Throws<InvalidOperationException>(() => session.Start(new ClassifyRunRequest { Rules = "r.json", Data = new[] { "a.csv" }, Out = run }, null));
    }

    [Fact]
    public void AResumeRequestUsesTheRunsOwnRulesAndInputs()
    {
        string run = Path.Combine(_dir, "resume");
        Directory.CreateDirectory(run);
        string data = Path.Combine(_dir, "a.csv");
        File.WriteAllText(data, "text\nhello\n");
        ClassifyStarters.KeepOrDrop(new[] { "text" }, "http://h", "m", 0.5).Save(Path.Combine(run, ClassifyRuns.RulesFile));
        new ClassifyManifest { RulesHash = "h", Started = DateTime.UtcNow, Paused = true, Inputs = { ManifestInput.Of(data) } }.Save(run);

        var request = ClassifySession.ResumeRequest(ClassifyRuns.Describe(run, _ => false), server: "http://other:1");
        Assert.Equal(new[]
        {
            "run", "--rules", Path.Combine(run, ClassifyRuns.RulesFile), "--data", data, "--out", run, "--resume", "--server", "http://other:1",
        }, ClassifyArguments.Run(request));
    }
}
