using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;

namespace Amql.Tests;

/// <summary>The classification run end to end against a stub server: order under concurrency, blocks, failures, the
/// failure limit, pause and resume, crash safety and bounded memory (docs/classify.md, "A. Core library").</summary>
public sealed class ClassifyPipelineTests
{
    /// <summary>Rows <paramref name="from"/>..: an empty answer every tenth row (dropped by a before-rule), a refusal
    /// every third, an ordinary answer otherwise.</summary>
    private static string Answer(int id) => id % 10 == 7 ? "" : id % 3 == 0 ? $"I refuse to say {id}" : $"Sure, {id}";

    private static bool Dropped(int id) => id % 10 == 7;

    private static string Csv(TempDir dir, int from, int count, string name = "data.csv")
    {
        string path = Path.Combine(dir.Path, name);
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        w.Write("id,question,answer\n");
        for (int i = from; i < from + count; i++)
        {
            w.Write($"{i},\"Question {i}, please\",\"{Answer(i)}\"\n");
        }
        return path;
    }

    private static string Jsonl(TempDir dir, int from, int count, string name = "data.jsonl")
    {
        string path = Path.Combine(dir.Path, name);
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        for (int i = from; i < from + count; i++)
        {
            w.Write(new JsonObject { ["id"] = i, ["question"] = $"Question {i}", ["answer"] = Answer(i) }.ToJsonString() + "\n");
        }
        return path;
    }

    private static ClassifyRules Rules(int batch = 8, int concurrency = 4, long blockRows = 100_000, double megabytes = 256, int retries = 2) =>
        ClassifyRules.Parse($$"""
            {
              "version": 1, "name": "test",
              "input": { "format": "auto", "columns": ["id", "question", "answer"] },
              "classifier": { "kind": "classify", "server": "http://stub:8000", "model": "cls", "text": "{question}\n{answer}",
                              "batch": {{batch}}, "concurrency": {{concurrency}}, "timeoutSeconds": 30, "retries": {{retries}} },
              "before": [ { "name": "empty answers", "when": { "all": [ { "field": "answer", "op": "empty" } ] }, "then": { "output": null } } ],
              "rules": [ { "name": "refusal", "when": { "all": [ { "field": "label", "op": "equals", "value": "refusal" },
                                                                 { "field": "confidence", "op": ">=", "value": 0.5 } ] },
                           "then": { "output": "refusals" } } ],
              "otherwise": { "output": "answers" },
              "outputs": {
                "refusals": { "format": "jsonl", "record": { "id": "{id}", "prompt": "{question}", "completion": "{answer}" }, "train": true },
                "answers": { "format": "csv", "record": null }
              },
              "block": { "rows": {{blockRows}}, "megabytes": {{megabytes.ToString(CultureInfo.InvariantCulture)}} }
            }
            """);

    private static ClassifyPipeline Pipeline(ClassifyRules rules, IReadOnlyList<string> inputs, string folder, ClassifyStub stub,
        ClassifyRunOptions? options = null)
    {
        var p = new ClassifyPipeline(rules, inputs, folder, new HttpClient(stub), "secret", options);
        p.Client.Delay = (_, _) => Task.CompletedTask;
        return p;
    }

    /// <summary>The ids an output's closed blocks hold, in block and line order.</summary>
    private static List<int> Ids(string folder, string output)
    {
        var ids = new List<int>();
        string dir = Path.Combine(folder, output);
        if (!Directory.Exists(dir))
        {
            return ids;
        }
        foreach (var file in Directory.GetFiles(dir, "part-*").Where(f => !f.EndsWith(".tmp", StringComparison.Ordinal)).Order(StringComparer.Ordinal))
        {
            if (file.EndsWith(".csv", StringComparison.Ordinal))
            {
                using var reader = RowReader.Open(file, new InputOptions { Format = "csv", Header = true });
                ids.AddRange(reader.Select(r => int.Parse(r["id"]!, CultureInfo.InvariantCulture)));
            }
            else
            {
                foreach (var line in File.ReadLines(file))
                {
                    ids.Add(int.Parse((string)JsonNode.Parse(line)!["id"]!, CultureInfo.InvariantCulture));
                }
            }
        }
        return ids;
    }

    /// <summary>Every row not dropped is written exactly once, refusals and answers where they belong, and no block
    /// is left half-written.</summary>
    private static void AssertComplete(string folder, IEnumerable<int> all, ClassifyResult result)
    {
        var refusals = Ids(folder, "refusals");
        var answers = Ids(folder, "answers");
        var failed = Ids(folder, ClassifyRules.FailedOutput);
        var written = refusals.Concat(answers).Concat(failed).ToList();
        Assert.Equal(written.Count, written.Distinct().Count());
        var expected = all.Where(i => !Dropped(i)).ToHashSet();
        Assert.Equal(expected.Order(), written.Order());
        Assert.All(refusals, i => Assert.True(i % 3 == 0, $"{i} is not a refusal"));
        Assert.All(answers, i => Assert.True(i % 3 != 0, $"{i} is a refusal"));
        Assert.Equal(ClassifyRunState.Finished, result.State);
        Assert.Equal(all.Count(), result.Counts.Read);
        Assert.Equal(all.Count(Dropped), result.Counts.Dropped);
        Assert.Equal(all.Count(Dropped), result.Counts.Skipped);
        Assert.Empty(Directory.GetFiles(folder, "*.tmp", SearchOption.AllDirectories));
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.True(manifest.Finished);
        Assert.Empty(manifest.Open);
        Assert.Equal(written.Count, manifest.Blocks.Sum(b => b.Rows));
    }

    [Fact]
    public async Task Run_KeepsInputOrder_UnderConcurrencyWithRepliesOutOfOrder()
    {
        using var dir = new TempDir();
        var inputs = new[] { Csv(dir, 0, 600), Jsonl(dir, 600, 400) };
        var random = new Random(7);
        var stub = new ClassifyStub(ClassifyStub.Server(ClassifyStub.LabelOf, async call =>
        {
            int ms;
            lock (random)
            {
                ms = random.Next(0, 3) == 0 ? 0 : random.Next(1, 20);
            }
            await Task.Delay(ms);
        }));
        string folder = Path.Combine(dir.Path, "out");
        var pipeline = Pipeline(Rules(batch: 7, concurrency: 6, blockRows: 64), inputs, folder, stub);
        var events = new List<ClassifyLogEvent>();
        pipeline.Progress += e =>
        {
            lock (events)
            {
                events.Add(e);
            }
        };

        var routed = new List<RoutedRow>();
        await foreach (var row in pipeline.RunRoutedAsync())
        {
            routed.Add(row);
        }
        var result = pipeline.Result!;

        // The consumer saw every row, in input order, dropped ones included.
        Assert.Equal(Enumerable.Range(0, 1000), routed.Select(r => int.Parse(r.Row["id"]!, CultureInfo.InvariantCulture)));
        Assert.Equal(600, routed.Count(r => r.Input == 0));
        Assert.All(routed.Where(r => r.Output == "refusals"), r => Assert.True(r.Train));
        Assert.All(routed.Where(r => r.Dropped), r => Assert.Null(r.Decision));
        // Each output holds its rows in input order.
        var refusals = Ids(folder, "refusals");
        var answers = Ids(folder, "answers");
        Assert.Equal(refusals.Order(), refusals);
        Assert.Equal(answers.Order(), answers);
        AssertComplete(folder, Enumerable.Range(0, 1000), result);
        Assert.Equal(result.Counts.Labels["refusal"], refusals.Count);
        Assert.Equal(result.Counts.Decided, refusals.Count + answers.Count);
        // The answers CSV keeps every input column, then label and confidence, with the header in every block.
        string firstCsv = Directory.GetFiles(Path.Combine(folder, "answers"), "*.csv").Order(StringComparer.Ordinal).First();
        Assert.Equal("id,question,answer,label,confidence", File.ReadLines(firstCsv).First());
        Assert.All(Directory.GetFiles(Path.Combine(folder, "answers"), "*.csv"),
            f => Assert.Equal("id,question,answer,label,confidence", File.ReadLines(f).First()));
        Assert.Contains(events, e => e.Kind == "start");
        Assert.Contains(events, e => e.Kind == "block");
        Assert.Equal("finished", events[^1].Kind);
        Assert.Equal(1000, events[^1].Read);
        Assert.All(stub.Authorizations, a => Assert.Equal("Bearer secret", a));
        Assert.True(pipeline.PeakInFlight <= pipeline.InFlightLimit);
    }

    [Fact]
    public async Task Blocks_CloseByRows_AndByBytes()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 300);
        var byRows = Pipeline(Rules(blockRows: 25), [data], Path.Combine(dir.Path, "rows"), new ClassifyStub());
        var r1 = await byRows.RunAsync();
        AssertComplete(Path.Combine(dir.Path, "rows"), Enumerable.Range(0, 300), r1);
        Assert.All(r1.Blocks.SkipLast(2), b => Assert.Equal(25, b.Rows));
        Assert.Equal(r1.Counts.Outputs["answers"], r1.Blocks.Where(b => b.Output == "answers").Sum(b => b.Rows));
        Assert.Equal((int)Math.Ceiling(r1.Counts.Outputs["answers"] / 25.0), r1.Blocks.Count(b => b.Output == "answers"));
        Assert.Equal(["answers/part-000000.csv", "answers/part-000001.csv"], r1.Blocks.Where(b => b.Output == "answers").Take(2).Select(b => b.File));

        // About 2 KB a block: a block closes once it holds that many bytes.
        var byBytes = Pipeline(Rules(megabytes: 2048 / 1048576.0), [data], Path.Combine(dir.Path, "bytes"), new ClassifyStub());
        var r2 = await byBytes.RunAsync();
        AssertComplete(Path.Combine(dir.Path, "bytes"), Enumerable.Range(0, 300), r2);
        Assert.True(r2.Blocks.Count > 4);
        foreach (var b in r2.Blocks)
        {
            Assert.Equal(new FileInfo(Path.Combine(dir.Path, "bytes", b.File)).Length, b.Bytes);
            Assert.True(b.Bytes < 2048 + 200, $"{b.File} has {b.Bytes} bytes");
        }
    }

    [Fact]
    public async Task RowsThatFail_GoToFailed_WithTheError()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 100);
        var server = ClassifyStub.Server(ClassifyStub.LabelOf);
        // The server fails a whole request when one of its inputs is a row it cannot take (ids ending in 5).
        var stub = new ClassifyStub((path, body, call) =>
            body!["input"]!.AsArray().Any(i => ((string?)i!["text"])!.EndsWith("5", StringComparison.Ordinal))
                ? Task.FromResult(ClassifyStub.Error(500, "the input tokenises to nothing"))
                : server(path, body, call));
        string folder = Path.Combine(dir.Path, "out");
        var result = await Pipeline(Rules(batch: 4), [data], folder, stub).RunAsync();

        var failed = Ids(folder, ClassifyRules.FailedOutput);
        Assert.Equal(Enumerable.Range(0, 100).Where(i => i % 10 == 5), failed);
        Assert.Equal(10, result.Counts.Failed);
        var line = JsonNode.Parse(File.ReadLines(Directory.GetFiles(Path.Combine(folder, "failed"))[0]).First())!;
        Assert.Contains("tokenises to nothing", (string?)line["error"]);
        Assert.Equal("Question 5, please", (string?)line["question"]);
        AssertComplete(folder, Enumerable.Range(0, 100), result);
    }

    [Fact]
    public async Task FiftyFailuresInARow_StopTheRun_WhichResumesWhenTheServerIsBack()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 200);
        string folder = Path.Combine(dir.Path, "out");
        var down = new ClassifyStub((p, b, c) => Task.FromResult(ClassifyStub.Error(503, "the model is loading")));
        var result = await Pipeline(Rules(batch: 4, retries: 0), [data], folder, down).RunAsync();

        Assert.Equal(ClassifyRunState.Stopped, result.State);
        Assert.Contains("50 requests in a row", result.Error);
        Assert.Contains("the model is loading", result.Error);
        Assert.InRange(down.Calls, 50, 70);     // the workers' requests already under way when the limit is reached
        // The rows of the failing requests were not given up on: nothing is in failed/.
        Assert.Equal(0, result.Counts.Failed);
        Assert.Empty(Ids(folder, ClassifyRules.FailedOutput));
        var info = ClassifyRuns.Describe(folder);
        Assert.Equal(ClassifyRunState.Stopped, info.State);
        Assert.Contains("50 requests in a row", info.Reason);
        var progress = ClassifyProgress.FromLog(Path.Combine(folder, ClassifyLog.FileName));
        Assert.Equal(ClassifyEnd.Stopped, progress.End);
        Assert.Contains(progress.Errors, e => e.Contains("50 requests in a row", StringComparison.Ordinal));

        var again = await Pipeline(Rules(batch: 4, retries: 0), [data], folder, new ClassifyStub(), new ClassifyRunOptions { Resume = true }).RunAsync();
        AssertComplete(folder, Enumerable.Range(0, 200), again);
        Assert.Equal(ClassifyRunState.Finished, ClassifyRuns.Describe(folder).State);
    }

    [Fact]
    public async Task AFlakyServer_IsWaitedFor_NotGivenUpOn()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 120);
        var server = ClassifyStub.Server(ClassifyStub.LabelOf);
        // Every request is refused the first time it is made, and answered when it comes again.
        var seen = new System.Collections.Concurrent.ConcurrentDictionary<string, bool>();
        var stub = new ClassifyStub((p, b, c) => seen.TryAdd(b!.ToJsonString(), true)
            ? Task.FromResult(ClassifyStub.Error(503, "busy"))
            : server(p, b, c));
        string folder = Path.Combine(dir.Path, "out");
        var result = await Pipeline(Rules(batch: 4, retries: 0), [data], folder, stub).RunAsync();
        AssertComplete(folder, Enumerable.Range(0, 120), result);
        Assert.Equal(0, result.Counts.Failed);
    }

    [Fact]
    public async Task Pause_ClosesTheBlocks_AndAResumeCarriesOn()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 2000);
        string folder = Path.Combine(dir.Path, "out");
        var stub = new ClassifyStub();
        var first = Pipeline(Rules(batch: 8, blockRows: 50), [data], folder, stub);
        first.Progress += e =>
        {
            if (e.Kind == "block")
            {
                first.RequestPause();
            }
        };
        var paused = await first.RunAsync();

        Assert.Equal(ClassifyRunState.Paused, paused.State);
        Assert.InRange(paused.Counts.Read, 50, 1999);
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.True(manifest.Paused);
        Assert.Empty(manifest.Open);
        Assert.Empty(Directory.GetFiles(folder, "*.tmp", SearchOption.AllDirectories));
        Assert.Equal(ClassifyRunState.Paused, ClassifyRuns.Describe(folder).State);
        Assert.Equal(paused.Counts.Read, manifest.Position.Ordinal);

        // A PAUSE file pauses the second session.
        var slow = new ClassifyStub(ClassifyStub.Server(ClassifyStub.LabelOf, _ => Task.Delay(5)));
        var second = Pipeline(Rules(batch: 8, blockRows: 50), [data], folder, slow, new ClassifyRunOptions { Resume = true });
        second.Progress += e =>
        {
            if (e.Kind == "block")
            {
                ClassifyRuns.RequestPause(folder);
            }
        };
        var pausedAgain = await second.RunAsync();
        Assert.Equal(ClassifyRunState.Paused, pausedAgain.State);
        Assert.True(pausedAgain.Counts.Read > paused.Counts.Read);
        Assert.False(File.Exists(Path.Combine(folder, ClassifyRuns.PauseFile)));

        var last = await Pipeline(Rules(batch: 8, blockRows: 50), [data], folder, stub, new ClassifyRunOptions { Resume = true }).RunAsync();
        AssertComplete(folder, Enumerable.Range(0, 2000), last);
        var progress = ClassifyProgress.FromLog(Path.Combine(folder, ClassifyLog.FileName));
        Assert.Equal(ClassifyEnd.Finished, progress.End);
        Assert.Equal(2000, progress.Read);
        Assert.Equal(last.Blocks.Count, progress.Blocks.Count);

        // A finished run resumed again has nothing to do.
        var done = await Pipeline(Rules(batch: 8, blockRows: 50), [data], folder, stub, new ClassifyRunOptions { Resume = true }).RunAsync();
        Assert.Equal(ClassifyRunState.Finished, done.State);
    }

    [Fact]
    public async Task Limit_PausesAfterThatManyRows()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 100);
        string folder = Path.Combine(dir.Path, "out");
        var r = await Pipeline(Rules(), [data], folder, new ClassifyStub(), new ClassifyRunOptions { Limit = 30 }).RunAsync();
        Assert.Equal(ClassifyRunState.Paused, r.State);
        Assert.Equal(30, r.Counts.Read);
        Assert.Contains("row limit", r.Reason);
        var rest = await Pipeline(Rules(), [data], folder, new ClassifyStub(), new ClassifyRunOptions { Resume = true }).RunAsync();
        AssertComplete(folder, Enumerable.Range(0, 100), rest);
    }

    [Fact]
    public async Task Resume_IsRefused_WhenTheRulesOrTheDataChanged_UnlessForced()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 300);
        string folder = Path.Combine(dir.Path, "out");
        var stub = new ClassifyStub();
        var r = await Pipeline(Rules(blockRows: 50), [data], folder, stub, new ClassifyRunOptions { Limit = 100 }).RunAsync();
        Assert.Equal(ClassifyRunState.Paused, r.State);

        var notResume = await Assert.ThrowsAsync<ClassifyException>(() => Pipeline(Rules(), [data], folder, stub).RunAsync());
        Assert.Contains("already holds a classification run", notResume.Message);

        var changed = Rules(blockRows: 50);
        changed.Rules[0].When!.Conditions[1].Value = 0.95;
        var e = await Assert.ThrowsAsync<ClassifyException>(() => Pipeline(changed, [data], folder, stub, new ClassifyRunOptions { Resume = true }).RunAsync());
        Assert.Contains("The rules have changed", e.Message);

        // How the run goes may change: batch, concurrency, block size.
        var r2 = await Pipeline(Rules(batch: 3, concurrency: 2, blockRows: 70), [data], folder, stub, new ClassifyRunOptions { Resume = true, Limit = 50 }).RunAsync();
        Assert.Equal(150, r2.Counts.Read);

        File.SetLastWriteTimeUtc(data, DateTime.UtcNow.AddMinutes(1));
        var e2 = await Assert.ThrowsAsync<ClassifyException>(() => Pipeline(Rules(), [data], folder, stub, new ClassifyRunOptions { Resume = true }).RunAsync());
        Assert.Contains("has changed since the run started", e2.Message);

        var forced = await Pipeline(Rules(), [data], folder, stub, new ClassifyRunOptions { Resume = true, Force = true }).RunAsync();
        AssertComplete(folder, Enumerable.Range(0, 300), forced);
    }

    [Fact]
    public async Task ACrashMidBlock_LosesNoRow_AndWritesNoneTwice()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 600);
        string folder = Path.Combine(dir.Path, "out");
        var reached = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var server = ClassifyStub.Server(ClassifyStub.LabelOf);
        var stub = new ClassifyStub(async (p, b, c) =>
        {
            if (c == 30)
            {
                reached.TrySetResult();
                await release.Task;     // this request hangs: the run cannot get past it
            }
            return await server(p, b, c);
        });
        var options = new ClassifyRunOptions { CheckpointInterval = TimeSpan.FromHours(1) };
        var run = Pipeline(Rules(batch: 4, concurrency: 3, blockRows: 20), [data], folder, stub, options).RunAsync();
        await reached.Task;
        await Task.Delay(500);

        // The crash: what is on disk now, as a killed process would leave it.
        string crashed = Path.Combine(dir.Path, "crashed");
        Snapshot(folder, crashed);
        release.SetResult();
        var original = await run;

        var manifest = ClassifyManifest.TryLoad(crashed)!;
        Assert.NotEmpty(manifest.Blocks);       // something was committed before the crash
        Assert.False(manifest.Finished);
        // A crash can leave half a line after the committed part of an open block, and a block opened after the
        // last commit that the manifest never heard of.
        foreach (var open in manifest.Open)
        {
            File.AppendAllText(Path.Combine(crashed, open.File + ".tmp"), "{\"id\":\"999999\",\"cut sh");
        }
        File.WriteAllText(Path.Combine(crashed, "answers", "part-000099.csv.tmp"), "id\n999998\n");

        var resumed = await Pipeline(Rules(batch: 4, concurrency: 3, blockRows: 20), [data], crashed, new ClassifyStub(),
            new ClassifyRunOptions { Resume = true }).RunAsync();
        AssertComplete(crashed, Enumerable.Range(0, 600), resumed);
        AssertComplete(folder, Enumerable.Range(0, 600), original);
    }

    [Fact]
    public async Task ACrashBetweenTheManifestAndTheRename_IsFinishedByTheResume()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 300);
        string folder = Path.Combine(dir.Path, "out");
        var r = await Pipeline(Rules(blockRows: 30), [data], folder, new ClassifyStub(), new ClassifyRunOptions { Limit = 150 }).RunAsync();
        Assert.Equal(ClassifyRunState.Paused, r.State);
        // The manifest names the block; its file still has the name it had while being written.
        var last = r.Blocks[^1];
        string final = Path.Combine(folder, last.File);
        File.Move(final, final + ".tmp");

        var rest = await Pipeline(Rules(blockRows: 30), [data], folder, new ClassifyStub(), new ClassifyRunOptions { Resume = true }).RunAsync();
        AssertComplete(folder, Enumerable.Range(0, 300), rest);
        Assert.True(File.Exists(final));
    }

    [Fact]
    public async Task Memory_IsBounded_OverHundredsOfThousandsOfRows()
    {
        using var dir = new TempDir();
        const int rows = 200_000;
        string data = Csv(dir, 0, rows);
        string folder = Path.Combine(dir.Path, "out");
        // A slow server: some requests wait.
        var stub = new ClassifyStub(ClassifyStub.Server(ClassifyStub.LabelOf, call => call % 25 == 0 ? Task.Delay(2) : Task.CompletedTask));
        var pipeline = Pipeline(Rules(batch: 32, concurrency: 4, blockRows: 50_000), [data], folder, stub);
        long seen = 0;
        pipeline.Progress += _ => Interlocked.Exchange(ref seen, Math.Max(Interlocked.Read(ref seen), pipeline.InFlight));
        var result = await pipeline.RunAsync();

        Assert.Equal(32 * 4 * 4, pipeline.InFlightLimit);
        Assert.InRange(pipeline.PeakInFlight, 1, pipeline.InFlightLimit);
        Assert.True(seen <= pipeline.InFlightLimit);
        Assert.Equal(rows, result.Counts.Read);
        Assert.Equal(rows - rows / 10, result.Counts.Outputs.Values.Sum());
        Assert.Equal(0, result.Counts.Failed);
        Assert.Equal(rows / 32, stub.Calls);    // one request for each item of 32 rows read
    }

    [Fact]
    public async Task TheRulesMustFitTheData_BeforeAnyRequest()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 10);
        var rules = Rules();
        rules.Classifier.Text = "{question} {context}";
        var stub = new ClassifyStub();
        var e = await Assert.ThrowsAsync<ClassifyException>(() => Pipeline(rules, [data], Path.Combine(dir.Path, "out"), stub).RunAsync());
        Assert.Contains("{context}, which is not a column of the data", e.Message);
        Assert.Equal(0, stub.Calls);
        Assert.NotEmpty(ClassifyPipeline.Problems(rules, [data]));
        Assert.Contains("does not exist", ClassifyPipeline.Problems(Rules(), [Path.Combine(dir.Path, "missing.csv")]).Single());
    }

    [Fact]
    public async Task Preview_DecidesTheFirstRows_WritingNothing()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 0, 50);
        var stub = new ClassifyStub();
        var client = new ClassifierClient(new HttpClient(stub), Rules().Classifier, null);
        var preview = await ClassifyPipeline.PreviewAsync(Rules(), data, 12, client);
        Assert.Equal(12, preview.Count);
        Assert.Equal("refusal", preview[0].Decision!.Label);
        Assert.Equal("refusals", preview[0].Output);
        Assert.Equal("refusal", preview[0].Match.RuleName);
        Assert.Equal("Question 0, please", preview[0].Field("prompt"));
        Assert.Null(preview[7].Output);
        Assert.Equal(RuleStage.Before, preview[7].Match.Stage);
        Assert.Equal("answers", preview[1].Output);
        Assert.Equal(RuleStage.Otherwise, preview[1].Match.Stage);
        Assert.Equal(2, stub.Calls);    // 11 rows to ask, in requests of 8
        Assert.Empty(Directory.GetDirectories(dir.Path));
    }

    [Fact]
    public void Log_ParsesLines_AndIgnoresJunk()
    {
        Assert.Null(ClassifyLog.Parse(""));
        Assert.Null(ClassifyLog.Parse("{\"kind\":"));
        Assert.Null(ClassifyLog.Parse("[1]"));
        var e = new ClassifyLogEvent("progress")
        {
            Time = new DateTime(2026, 12, 20, 14, 2, 0, DateTimeKind.Utc),
            Read = 10, Decided = 8, Outputs = new Dictionary<string, long> { ["a"] = 3 }, RowsPerSecond = 12.3456, BytesRead = 5, BytesTotal = 10,
        };
        var back = ClassifyLog.Parse(e.ToLine())!;
        Assert.Equal("progress", back.Kind);
        Assert.Equal(10, back.Read);
        Assert.Equal(3, back.Outputs!["a"]);
        Assert.Equal(12.35, back.RowsPerSecond);
        Assert.Equal(e.Time, back.Time);
        var p = new ClassifyProgress();
        p.Apply(back);
        Assert.Equal(0.5, p.Fraction);
        Assert.Equal(ClassifyEnd.None, p.End);
    }

    /// <summary>The hooks a caller keeps its own record with (train --classify): every routed row in input order,
    /// each before any commit that counts it, and each commit announced before its manifest is written, with the
    /// position it records; a blocking Routed holds the run.</summary>
    [Fact]
    public async Task Routed_AndCommitting_SeeEveryRowBeforeTheManifestCountsIt()
    {
        using var dir = new TempDir();
        var inputs = new[] { Csv(dir, 0, 120) };
        string folder = Path.Combine(dir.Path, "out");
        var seen = new List<long>();
        var commits = new List<(long Rows, long Seen, long ManifestRowsBefore)>();
        var options = new ClassifyRunOptions
        {
            Routed = r =>
            {
                lock (seen)
                {
                    seen.Add(r.Row.Ordinal);
                }
                if (r.Row.Ordinal == 50)
                {
                    Thread.Sleep(300);  // a slow caller: the run waits for it
                }
            },
            Committing = p =>
            {
                long before = ClassifyManifest.TryLoad(folder)?.Position.Rows ?? -1;
                lock (seen)
                {
                    commits.Add((p.Rows, seen.Count, before));
                }
            },
        };
        var result = await Pipeline(Rules(batch: 5, concurrency: 3, blockRows: 16), inputs, folder, new ClassifyStub(), options).RunAsync();
        Assert.Equal(ClassifyRunState.Finished, result.State);
        Assert.Equal(Enumerable.Range(0, 120).Select(i => (long)i), seen);
        Assert.NotEmpty(commits);
        for (int i = 0; i < commits.Count; i++)
        {
            Assert.Equal(commits[i].Rows, commits[i].Seen);     // every row the manifest will count was given first
            // and the manifest on disk is still the previous commit's while the hook runs
            Assert.Equal(i == 0 ? 0 : commits[i - 1].Rows, commits[i].ManifestRowsBefore);
        }
        Assert.Equal(120, commits[^1].Rows);
        Assert.Equal(120, ClassifyManifest.TryLoad(folder)!.Position.Rows);
    }

    /// <summary>Copies a folder another process is writing, sharing it as a crash would find it.</summary>
    private static void Snapshot(string from, string to)
    {
        foreach (var file in Directory.GetFiles(from, "*", SearchOption.AllDirectories))
        {
            string target = Path.Combine(to, Path.GetRelativePath(from, file));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            using var src = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var dst = File.Create(target);
            src.CopyTo(dst);
        }
    }
}
