using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;

namespace Amql.Tests;

/// <summary>Deduplication inside a classification run (docs/classify.md, part E): duplicates cost no request, go where
/// the rules say with what they repeat, are counted everywhere the run reports, and a crash at any point between and at
/// the commits resumes to exactly what an unbroken run writes.</summary>
public sealed class ClassifyDedupePipelineTests
{
    private static readonly string[] Vocabulary = Enumerable.Range(0, 500).Select(i => "v" + i.ToString(CultureInfo.InvariantCulture)).ToArray();

    /// <summary>Rows with an id, a question and a long answer: every tenth from row 2 repeats the row before it (case
    /// changed), every tenth from row 5 nearly repeats the row before it (its answer's last word changed), and
    /// every tenth from row 7 has an empty answer (dropped by a before-rule).</summary>
    private static string Data(TempDir dir, int rows, string name = "data.csv")
    {
        var random = new Random(rows);
        var q = new List<string>();
        var a = new List<string>();
        string Words(int n) => string.Join(' ', Enumerable.Range(0, n).Select(_ => Vocabulary[random.Next(Vocabulary.Length)]));
        for (int i = 0; i < rows; i++)
        {
            switch (i % 10)
            {
                case 2:
                    q.Add(q[i - 1].ToUpperInvariant());
                    a.Add(a[i - 1].ToUpperInvariant());
                    break;
                case 5:
                    q.Add(q[i - 1]);
                    a.Add(a[i - 1][..a[i - 1].LastIndexOf(' ')] + " changed");
                    break;
                case 7:
                    q.Add(Words(6));
                    a.Add("");
                    break;
                default:
                    q.Add(Words(6));
                    a.Add(Words(40) + (i % 3 == 0 ? " refuse" : ""));
                    break;
            }
        }
        string path = Path.Combine(dir.Path, name);
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        w.Write("id,question,answer\n");
        for (int i = 0; i < rows; i++)
        {
            w.Write($"{i},\"{q[i]}\",\"{a[i]}\"\n");
        }
        return path;
    }

    private static ClassifyRules Rules(string? output = "duplicates", bool fuzzy = true, int memoryMegabytes = 512, long blockRows = 100, int batch = 8) =>
        ClassifyRules.Parse($$"""
            {
              "version": 1, "name": "dedupe test",
              "input": { "format": "auto", "columns": ["id", "question", "answer"] },
              "classifier": { "kind": "classify", "server": "http://stub:8000", "model": "cls", "text": "{id}|{question}\n{answer}",
                              "batch": {{batch}}, "concurrency": 3, "timeoutSeconds": 30, "retries": 1 },
              "before": [ { "name": "empty answers", "when": { "all": [ { "field": "answer", "op": "empty" } ] }, "then": { "output": null } } ],
              "rules": [ { "name": "refusal", "when": { "all": [ { "field": "label", "op": "equals", "value": "refusal" } ] }, "then": { "output": "refusals" } } ],
              "otherwise": { "output": "answers" },
              "outputs": {
                "refusals": { "format": "jsonl", "record": { "id": "{id}", "prompt": "{question}", "completion": "{answer}" }, "train": true },
                "answers": { "format": "csv", "record": { "id": "{id}", "answer": "{answer}" } },
                "duplicates": { "format": "jsonl", "record": null }
              },
              "dedupe": { "fields": ["question", "answer"], "exact": true,
                          "fuzzy": { "enabled": {{(fuzzy ? "true" : "false")}}, "threshold": 0.8, "shingle": "words", "size": 3 },
                          "output": {{(output is null ? "null" : $"\"{output}\"")}}, "memoryMegabytes": {{memoryMegabytes}} },
              "block": { "rows": {{blockRows}}, "megabytes": 256 }
            }
            """);

    private static ClassifyPipeline Pipeline(ClassifyRules rules, string data, string folder, ClassifyStub stub, ClassifyRunOptions? options = null)
    {
        var p = new ClassifyPipeline(rules, [data], folder, new HttpClient(stub), null, options);
        p.Client.Delay = (_, _) => Task.CompletedTask;
        return p;
    }

    /// <summary>Every record of an output's closed blocks, in order, as text.</summary>
    private static List<string> Records(string folder, string output)
    {
        var list = new List<string>();
        string dir = Path.Combine(folder, output);
        if (!Directory.Exists(dir))
        {
            return list;
        }
        foreach (var file in Directory.GetFiles(dir, "part-*").Where(f => !f.EndsWith(".tmp", StringComparison.Ordinal)).Order(StringComparer.Ordinal))
        {
            list.AddRange(File.ReadLines(file).Where(l => !l.StartsWith("id,", StringComparison.Ordinal)));
        }
        return list;
    }

    private static readonly string[] AllOutputs = ["refusals", "answers", "duplicates", ClassifyRules.FailedOutput];

    /// <summary>The ids the classifier was asked about.</summary>
    private static List<int> Asked(ClassifyStub stub) => stub.Bodies
        .SelectMany(b => b!["input"] is JsonArray a ? a.ToList() : [b["input"]])
        .Select(i => int.Parse(((string)i!["text"]!).Split('|')[0], CultureInfo.InvariantCulture))
        .ToList();

    [Fact]
    public async Task Duplicates_NeverReachTheClassifier_AndGoToTheirOutputWithWhatTheyRepeat()
    {
        using var dir = new TempDir();
        string data = Data(dir, 1000);
        string folder = Path.Combine(dir.Path, "out");
        var stub = new ClassifyStub();
        var pipeline = Pipeline(Rules(), data, folder, stub);
        var events = new List<ClassifyLogEvent>();
        pipeline.Progress += e => { lock (events) events.Add(e); };
        var routed = new List<RoutedRow>();
        await foreach (var r in pipeline.RunRoutedAsync())
        {
            routed.Add(r);
        }
        var result = pipeline.Result!;
        var c = result.Counts;

        var duplicates = routed.Where(r => r.Match.Stage == RuleStage.Duplicate).ToList();
        Assert.Equal(100, duplicates.Count(r => r.Match.Duplicate!.Value.Kind == DedupeKind.Exact));  // rows 2, 12, 22, …
        Assert.InRange(duplicates.Count(r => r.Match.Duplicate!.Value.Kind == DedupeKind.Fuzzy), 85, 100);  // rows 5, 15, … (estimated)
        Assert.All(duplicates.Where(r => r.Match.Duplicate!.Value.Kind == DedupeKind.Exact),
            r => Assert.Equal(r.Row.Ordinal - 1, r.Match.Duplicate!.Value.Ordinal));
        Assert.All(duplicates.Where(r => r.Match.Duplicate!.Value.Kind == DedupeKind.Fuzzy), r =>
        {
            Assert.Equal(5, r.Row.Ordinal % 10);
            Assert.Equal(r.Row.Ordinal - 1, r.Match.Duplicate!.Value.Ordinal);
            Assert.InRange(r.Match.Duplicate!.Value.Similarity, 0.8, 1);
        });

        // No request for a duplicate, nor for a row a before-rule dropped; every other row asked once.
        var asked = Asked(stub);
        var expected = routed.Where(r => r.Match.Stage is RuleStage.Rules or RuleStage.Otherwise)
            .Select(r => int.Parse(r.Row["id"]!, CultureInfo.InvariantCulture)).ToList();
        Assert.Equal(expected.Order(), asked.Order());
        Assert.DoesNotContain(asked, id => duplicates.Any(d => d.Row.Ordinal == id));

        // The duplicates output: every column, then duplicateOf, duplicateKind and similarity.
        var written = Records(folder, "duplicates").Select(l => JsonNode.Parse(l)!.AsObject()).ToList();
        Assert.Equal(duplicates.Count, written.Count);
        var first = written[0];
        Assert.Equal(["id", "question", "answer", "duplicateOf", "duplicateKind", "similarity", "label", "confidence"], first.Select(p => p.Key));
        Assert.Equal("2", (string?)first["id"]);
        Assert.Equal("0:1", (string?)first["duplicateOf"]);
        Assert.Equal("exact", (string?)first["duplicateKind"]);
        Assert.Equal("1", (string?)first["similarity"]);
        var fuzzyRecord = written.First(w => (string?)w["duplicateKind"] == "fuzzy");
        Assert.True(double.Parse((string)fuzzyRecord["similarity"]!, CultureInfo.InvariantCulture) is >= 0.8 and < 1);

        // Counted in the result, the manifest, the log and the progress the pages read.
        Assert.Equal(duplicates.Count(r => r.Match.Duplicate!.Value.Kind == DedupeKind.Exact), c.ExactDuplicates);
        Assert.Equal(duplicates.Count(r => r.Match.Duplicate!.Value.Kind == DedupeKind.Fuzzy), c.FuzzyDuplicates);
        Assert.Equal(duplicates.Count, c.Outputs["duplicates"]);
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.Equal(c.ExactDuplicates, manifest.Counts.ExactDuplicates);
        Assert.Equal(c.FuzzyDuplicates, manifest.Counts.FuzzyDuplicates);
        Assert.Equal("exact+fuzzy", manifest.Dedupe);
        Assert.Equal(c.ExactDuplicates, events[^1].ExactDuplicates);
        var progress = ClassifyProgress.FromLog(Path.Combine(folder, ClassifyLog.FileName));
        Assert.True(progress.Dedupe);
        Assert.Equal(c.FuzzyDuplicates, progress.FuzzyDuplicates);
        var info = ClassifyRuns.Describe(folder);
        Assert.Equal(c.ExactDuplicates, info.Counts.ExactDuplicates);
        Assert.Equal("exact+fuzzy", info.Dedupe);
        Assert.True(File.Exists(Path.Combine(folder, Deduper.FolderName, Deduper.StateFile)));
    }

    [Fact]
    public async Task DroppedDuplicates_AreCounted_AndARunWithoutDedupeLogsNoCounts()
    {
        using var dir = new TempDir();
        string data = Data(dir, 300);
        var dropped = await Pipeline(Rules(output: null, fuzzy: false), data, Path.Combine(dir.Path, "a"), new ClassifyStub()).RunAsync();
        Assert.Equal(30, dropped.Counts.ExactDuplicates);
        Assert.Equal(0, dropped.Counts.FuzzyDuplicates);
        Assert.False(dropped.Counts.Outputs.ContainsKey("duplicates"));
        // Dropped: the before-rule's empty answers and the duplicates.
        Assert.Equal(30 + 30, dropped.Counts.Dropped);

        var rules = Rules();
        rules.Dedupe = null;
        var plain = await Pipeline(rules, data, Path.Combine(dir.Path, "b"), new ClassifyStub()).RunAsync();
        Assert.Equal(0, plain.Counts.ExactDuplicates);
        var progress = ClassifyProgress.FromLog(Path.Combine(dir.Path, "b", ClassifyLog.FileName));
        Assert.False(progress.Dedupe);
        Assert.DoesNotContain("Duplicates", File.ReadAllText(Path.Combine(dir.Path, "b", ClassifyLog.FileName)));
        Assert.False(Directory.Exists(Path.Combine(dir.Path, "b", Deduper.FolderName)));
    }

    [Fact]
    public async Task Preview_ShowsDuplicates_WithoutAskingForThem()
    {
        using var dir = new TempDir();
        string data = Data(dir, 30);
        var stub = new ClassifyStub();
        var client = new ClassifierClient(new HttpClient(stub), Rules().Classifier, null);
        var preview = await ClassifyPipeline.PreviewAsync(Rules(), data, 20, client);
        Assert.Equal(RuleStage.Duplicate, preview[2].Match.Stage);
        Assert.Equal("duplicates", preview[2].Output);
        Assert.Equal(DedupeKind.Exact, preview[2].Match.Duplicate!.Value.Kind);
        Assert.DoesNotContain(2, Asked(stub));
        Assert.Empty(Directory.GetDirectories(dir.Path));
    }

    [Fact]
    public async Task ChangingDedupe_RefusesAResume_UnlessForced()
    {
        using var dir = new TempDir();
        string data = Data(dir, 300);
        string folder = Path.Combine(dir.Path, "out");
        var paused = await Pipeline(Rules(), data, folder, new ClassifyStub(), new ClassifyRunOptions { Limit = 100 }).RunAsync();
        Assert.Equal(ClassifyRunState.Paused, paused.State);
        var off = Rules();
        off.Dedupe = null;
        var e = await Assert.ThrowsAsync<ClassifyException>(() => Pipeline(off, data, folder, new ClassifyStub(), new ClassifyRunOptions { Resume = true }).RunAsync());
        Assert.Contains("rules have changed", e.Message);
        // The memory budget is not part of what is written: a resume may change it.
        var more = await Pipeline(Rules(memoryMegabytes: 64), data, folder, new ClassifyStub(), new ClassifyRunOptions { Resume = true }).RunAsync();
        Assert.Equal(ClassifyRunState.Finished, more.State);
        Assert.Equal(300, more.Counts.Read);
    }

    /// <summary>
    /// A crash at each commit boundary, and between commits, resumes to exactly what an unbroken run writes: every
    /// output holds the same records in the same order, and the counts agree. The rows read again after the crash
    /// (those since the last commit) are the hard case: they were already in the dedupe state, and must be neither
    /// forgotten nor taken as duplicates of themselves.
    /// <list type="bullet">
    /// <item><c>routed</c>: mid-way between commits (the dedupe state holds rows the manifest does not).</item>
    /// <item><c>committing</c>: the dedupe state committed, the manifest not yet written.</item>
    /// <item><c>dedupe-commit</c>: the dedupe files synced, its state file not yet replaced.</item>
    /// <item><c>dedupe-spill</c>: a table spilled to runs on disk, the state not yet naming them.</item>
    /// </list>
    /// </summary>
    [Theory]
    [InlineData("routed")]
    [InlineData("committing")]
    [InlineData("dedupe-commit")]
    [InlineData("dedupe-spill")]
    public async Task ACrashAtACommitBoundary_ResumesToWhatAnUnbrokenRunWrites(string point)
    {
        using var dir = new TempDir();
        bool spill = point == "dedupe-spill";
        int rows = spill ? 9000 : 3000;
        string data = Data(dir, rows);
        ClassifyRules MakeRules() => Rules(memoryMegabytes: spill ? 1 : 512, blockRows: 150, batch: 16);

        string whole = Path.Combine(dir.Path, "whole");
        var unbroken = await Pipeline(MakeRules(), data, whole, new ClassifyStub()).RunAsync();
        Assert.Equal(ClassifyRunState.Finished, unbroken.State);

        string live = Path.Combine(dir.Path, "live");
        string crashed = Path.Combine(dir.Path, "crashed");
        int commits = 0;
        bool taken = false;
        void Take()
        {
            if (!taken)
            {
                taken = true;
                ClassifyDedupeTests.Copy(live, crashed);
            }
        }
        var options = new ClassifyRunOptions
        {
            CheckpointInterval = TimeSpan.FromHours(1),
            Routed = r => { if (point == "routed" && r.Row.Ordinal == rows / 2 + 37) Take(); },
            Committing = _ => { if (point == "committing" && ++commits == 6) Take(); },
            DedupeFault = f =>
            {
                if ((point == "dedupe-commit" && f == "commit" && ++commits == 6) || (point == "dedupe-spill" && f == "spill"))
                {
                    Take();
                }
            },
        };
        var first = await Pipeline(MakeRules(), data, live, new ClassifyStub(), options).RunAsync();
        Assert.Equal(ClassifyRunState.Finished, first.State);
        Assert.True(taken, $"the crash point {point} was reached");

        var manifest = ClassifyManifest.TryLoad(crashed)!;
        Assert.False(manifest.Finished);
        Assert.InRange(manifest.Position.Rows, 1, rows - 1);
        var stub = new ClassifyStub();
        var resumed = await Pipeline(MakeRules(), data, crashed, stub, new ClassifyRunOptions { Resume = true }).RunAsync();
        Assert.Equal(ClassifyRunState.Finished, resumed.State);

        foreach (var output in AllOutputs)
        {
            Assert.Equal(Records(whole, output), Records(crashed, output));
        }
        Assert.Equal(unbroken.Counts.ToJson().ToJsonString(), resumed.Counts.ToJson().ToJsonString());
        Assert.True(unbroken.Counts.ExactDuplicates > 0 && unbroken.Counts.FuzzyDuplicates > 0);
        // The resume asked only for rows after the manifest's position that are not duplicates.
        Assert.All(Asked(stub), id => Assert.True(id >= manifest.Position.Ordinal, $"row {id} was asked again"));
    }
}
