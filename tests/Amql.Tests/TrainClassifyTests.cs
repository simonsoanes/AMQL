using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// <c>train --classify</c> (docs/classify.md, "In flight"): a classified row tokenised exactly as a JSONL line; the
/// sequence store (positions, pages, crashes); the stream over a stub classifier (arrival order, the total, the
/// read-ahead, a crash between any two of its writes); the trainer on a stream against the trainer on the same
/// sequences as a list; a paused or crashed run resumed against an unbroken one; the classifier stopping; and the
/// command line's refusals and records. No model but the tiny synthetic one, on the CPU.
/// </summary>
[Collection("classify-cli")]
public sealed class TrainClassifyTests
{
    // ── data, rules and helpers ──────────────────────────────────────────

    private static string Answer(int id) => id % 10 == 7 ? "" : id % 3 == 0 ? $"I refuse {id}" : $"Sure {id}";

    private static string Csv(TempDir dir, int count, string name = "data.csv")
    {
        string path = Path.Combine(dir.Path, name);
        var sb = new StringBuilder("id,question,answer\n");
        for (int i = 0; i < count; i++)
        {
            sb.Append(CultureInfo.InvariantCulture, $"{i},Q{i},{Answer(i)}\n");
        }
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        return path;
    }

    /// <summary>The ids that go to the training output, in input order.</summary>
    private static List<int> TrainIds(int count) => Enumerable.Range(0, count).Where(i => i % 10 != 7 && i % 3 == 0).ToList();

    private static string RulesJson(long blockRows = 100_000, bool train = true) => $$"""
        {
          "version": 1, "name": "inflight",
          "input": { "format": "auto", "columns": ["id", "question", "answer"] },
          "classifier": { "kind": "classify", "server": "http://stub:8000", "model": "cls", "text": "{question}\n{answer}",
                          "batch": 4, "concurrency": 2, "timeoutSeconds": 30, "retries": 0 },
          "before": [ { "name": "empty", "when": { "all": [ { "field": "answer", "op": "empty" } ] }, "then": { "output": null } } ],
          "rules": [ { "name": "refusal", "when": { "all": [ { "field": "label", "op": "equals", "value": "refusal" } ] },
                       "then": { "output": "refusals" } } ],
          "otherwise": { "output": "answers" },
          "outputs": {
            "refusals": { "format": "jsonl", "record": { "id": "{id}", "prompt": "{question}", "completion": "{answer}" }, "train": {{(train ? "true" : "false")}} },
            "answers": { "format": "csv", "record": null }
          },
          "block": { "rows": {{blockRows}}, "megabytes": 256 }
        }
        """;

    /// <summary>A character tokenizer inside the tiny model's 40-token vocabulary.</summary>
    private static IReadOnlyList<int> Encode(string s) => s.Select(c => c % 40).ToArray();

    private static Func<JsonObject, List<TrainSequence>, string?> Tokeniser(int seqLen, int? eos = null) =>
        (Func<JsonObject, List<TrainSequence>, string?>)ClassifyCli.Call("ClassifyTokeniser",
            [typeof(Func<string, IReadOnlyList<int>>), typeof(int), typeof(int?)], (Func<string, IReadOnlyList<int>>)Encode, seqLen, eos)!;

    /// <summary>The training sequences the rows give, in order, as the stream must store them.</summary>
    private static List<TrainSequence> Expected(int count, int seqLen)
    {
        var tokenise = Tokeniser(seqLen);
        var all = new List<TrainSequence>();
        foreach (int i in TrainIds(count))
        {
            var into = new List<TrainSequence>();
            Assert.Null(tokenise(new JsonObject { ["id"] = i.ToString(CultureInfo.InvariantCulture), ["prompt"] = $"Q{i}", ["completion"] = Answer(i) }, into));
            all.AddRange(into);
        }
        return all;
    }

    private static ClassifiedStream Stream(string data, string folder, HttpMessageHandler server, long ahead = 4096, bool resume = false,
        long blockRows = 100_000, int failureLimit = 50, Action<string>? fault = null, Action<string>? stopped = null, int seqLen = 16) =>
        new(ClassifyRules.Parse(RulesJson(blockRows)), [data], folder, new HttpClient(server), null, Tokeniser(seqLen),
            new ClassifiedStreamOptions
            {
                Ahead = ahead,
                Resume = resume,
                PageSequences = 4,
                MaxPages = 2,
                Pipeline = new ClassifyRunOptions { FailureLimit = failureLimit, CheckpointInterval = TimeSpan.FromMinutes(10) },
            })
        {
            Fault = fault,
            OnStopped = stopped,
        };

    /// <summary>Takes every sequence as training would, to the end.</summary>
    private static List<TrainSequence> Drain(ClassifiedStream stream, long from = 0)
    {
        var got = new List<TrainSequence>();
        long p = from;
        var deadline = DateTime.UtcNow.AddMinutes(2);
        while (true)
        {
            Assert.True(DateTime.UtcNow < deadline, "the stream did not finish");
            Assert.Null(stream.Stopped);
            if (!stream.WaitFor(p + 1, TimeSpan.FromMilliseconds(200)))
            {
                continue;
            }
            if (stream.Total is { } total && p >= total)
            {
                return got;
            }
            got.Add(stream.Read(p++));
        }
    }

    private static void AssertSame(IReadOnlyList<TrainSequence> expected, IReadOnlyList<TrainSequence> got)
    {
        Assert.Equal(expected.Count, got.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.True(expected[i].Tokens.SequenceEqual(got[i].Tokens), $"position {i}: tokens differ");
            Assert.True(expected[i].Learn.SequenceEqual(got[i].Learn), $"position {i}: learned tokens differ");
        }
    }

    /// <summary>The ids an output's closed blocks hold, in order.</summary>
    private static List<int> OutputIds(string folder, string output)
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
                ids.AddRange(File.ReadLines(file).Select(l => int.Parse((string)JsonNode.Parse(l)!["id"]!, CultureInfo.InvariantCulture)));
            }
        }
        return ids;
    }

    /// <summary>Every row in the outputs exactly once, where it belongs, and the store and manifest agree.</summary>
    private static void AssertOutputsComplete(string folder, int count)
    {
        Assert.Equal(TrainIds(count), OutputIds(folder, "refusals"));
        Assert.Equal(Enumerable.Range(0, count).Where(i => i % 10 != 7 && i % 3 != 0), OutputIds(folder, "answers"));
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.True(manifest.Finished);
        Assert.Equal(count, manifest.Counts.Read);
    }

    // ── tokenising ───────────────────────────────────────────────────────

    [Fact]
    public void A_Classified_Record_Is_Tokenised_As_ReadTrainSequences_Tokenises_Its_Line()
    {
        using var dir = new TempDir();
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny", "tokenizer.json"));
        var lines = new[]
        {
            new JsonObject { ["text"] = "A short line of text." },
            new JsonObject { ["text"] = string.Join(" ", Enumerable.Range(0, 60).Select(i => $"word{i}")) },     // windows
            new JsonObject { ["prompt"] = "Tell me", ["completion"] = "No." },
            new JsonObject { ["prompt"] = string.Join(" ", Enumerable.Range(0, 40).Select(i => $"p{i}")), ["completion"] = "A reply." },  // cut
        };
        const int seqLen = 16;
        foreach (int? eos in new int?[] { null, 7 })
        {
            string path = Path.Combine(dir.Path, $"data-{eos}.jsonl");
            File.WriteAllLines(path, lines.Select(l => l.ToJsonString()));
            var args = new object?[] { path, tokenizer, seqLen, eos, null };
            var fromFile = (List<TrainSequence>)ClassifyCli.Call("ReadTrainSequences",
                [typeof(string), typeof(HfTokenizer), typeof(int), typeof(int?), typeof(string).MakeByRefType()], args)!;
            var tokenise = (Func<JsonObject, List<TrainSequence>, string?>)ClassifyCli.Call("ClassifyTokeniser",
                [typeof(Func<string, IReadOnlyList<int>>), typeof(int), typeof(int?)], (Func<string, IReadOnlyList<int>>)tokenizer.EncodeToIds, seqLen, eos)!;
            var fromRows = new List<TrainSequence>();
            foreach (var line in lines)
            {
                Assert.Null(tokenise((JsonObject)line.DeepClone(), fromRows));
            }
            Assert.True(fromFile.Count > lines.Length, "the long text was not windowed");
            AssertSame(fromFile, fromRows);
        }
        // A completion longer than a sequence is a reason, not an error.
        var skipped = new List<TrainSequence>();
        string? why = Tokeniser(4)(new JsonObject { ["prompt"] = "p", ["completion"] = "far too long" }, skipped);
        Assert.Contains("longer than --seq-len 4", why);
        Assert.Empty(skipped);
        Assert.Contains("empty", Tokeniser(4)(new JsonObject { ["prompt"] = "p", ["completion"] = "" }, skipped));
    }

    // ── the store ────────────────────────────────────────────────────────

    private static TrainSequence Seq(int seed)
    {
        var rng = new Random(seed);
        var tokens = Enumerable.Range(0, 3 + rng.Next(9)).Select(_ => rng.Next(40)).ToArray();
        return new TrainSequence(tokens, tokens.Select((_, i) => i % 2 == 1).ToArray());
    }

    [Fact]
    public void The_Store_Reads_Each_Position_Back_Through_A_Bounded_Cache()
    {
        using var dir = new TempDir();
        var written = new List<TrainSequence>();
        using (var store = SequenceStore.Open(dir.Path, pageSequences: 4, maxPages: 2))
        {
            for (int row = 0; row < 30; row++)
            {
                var seqs = Enumerable.Range(0, 1 + row % 2).Select(k => Seq(row * 10 + k)).ToList();
                store.AddRow(0, row, seqs);
                written.AddRange(seqs);
                if (row == 12)
                {
                    store.Commit();
                    Assert.Throws<ArgumentOutOfRangeException>(() => store.Read(store.Durable));   // past the commit
                }
            }
            store.Commit();
            Assert.Equal(written.Count, store.Durable);
            AssertSame(written, Enumerable.Range(0, written.Count).Select(p => store.Read(p)).ToList());
            var rng = new Random(3);
            for (int i = 0; i < 200; i++)
            {
                int p = rng.Next(written.Count);
                Assert.True(written[p].Tokens.SequenceEqual(store.Read(p).Tokens));
                Assert.True(store.CachedPages <= 2, $"{store.CachedPages} pages held");
            }
            long loads = store.PageLoads;
            store.Read(0);
            store.Read(1);
            Assert.True(store.PageLoads <= loads + 1, "reads within a page loaded it again");
        }
        using var again = SequenceStore.Open(dir.Path);
        Assert.Equal(30, again.RowsSeen);
        Assert.Equal(30, again.Kept);
        Assert.Equal((0, 29L), again.Last);
        AssertSame(written, Enumerable.Range(0, written.Count).Select(p => again.Read(p)).ToList());
    }

    [Fact]
    public void A_Crash_Keeps_What_The_Store_Committed_And_Nothing_After()
    {
        using var dir = new TempDir();
        var written = new List<TrainSequence>();
        using (var store = SequenceStore.Open(dir.Path))
        {
            for (int row = 0; row < 10; row++)
            {
                written.Add(Seq(row));
                store.AddRow(0, row, [written[^1]]);
            }
            store.SkipRow(0, 10, StoreRow.Dropped);
            store.Commit();
            for (int row = 11; row < 16; row++)
            {
                store.AddRow(0, row, [Seq(row)]);     // never committed
            }
        }
        // Half a record more, as a crash mid-write leaves it.
        File.AppendAllText(Path.Combine(dir.Path, SequenceStore.DataFile), "garbage");
        File.AppendAllText(Path.Combine(dir.Path, SequenceStore.OffsetsFile), "xyz");
        using (var store = SequenceStore.Open(dir.Path))
        {
            Assert.Equal(10, store.Count);
            Assert.Equal(10, store.Durable);
            Assert.Equal(11, store.RowsSeen);
            Assert.Equal(1, store.Dropped);
            Assert.Equal((0, 10L), store.Last);
            AssertSame(written, Enumerable.Range(0, 10).Select(p => store.Read(p)).ToList());
            written.Add(Seq(99));
            store.AddRow(0, 11, [written[^1]]);
            store.Commit();
            AssertSame(written, Enumerable.Range(0, 11).Select(p => store.Read(p)).ToList());
        }
        // An index that counts more than the files hold is damage, not a crash.
        File.WriteAllBytes(Path.Combine(dir.Path, SequenceStore.OffsetsFile), new byte[8]);
        Assert.Throws<InvalidDataException>(() => SequenceStore.Open(dir.Path));
    }

    // ── the stream ───────────────────────────────────────────────────────

    [Fact]
    public void The_Stream_Stores_The_Training_Rows_In_Arrival_Order_And_Knows_The_Total_At_The_End()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 150);
        string folder = Path.Combine(dir.Path, "classified");
        using (var stream = Stream(data, folder, new ClassifyStub()))
        {
            Assert.Null(stream.Total);
            stream.Start();
            var got = Drain(stream);
            AssertSame(Expected(150, 16), got);
            Assert.Equal(got.Count, stream.Total);
            var record = stream.Snapshot();
            Assert.Equal((150L, (long)TrainIds(150).Count, 15L, 0L, true), (record.RowsRead, record.Kept, record.Dropped, record.Failed, record.Finished));
            Assert.Equal(got.Count, record.Sequences);
            Assert.Null(record.ExactDuplicates);      // the rules do not look for duplicates
        }
        AssertOutputsComplete(folder, 150);
        // Opened again, a finished store has the total and classifies nothing.
        var never = new ClassifyStub((_, _, _) => throw new InvalidOperationException("asked again"));
        using var again = Stream(data, folder, never, resume: true);
        again.Start();
        Assert.Equal(Expected(150, 16).Count, again.Total);
        Assert.Equal(0, never.Calls);
    }

    [Fact]
    public void Duplicates_Are_Not_Asked_About_Nor_Trained_On_And_Are_Counted_On_The_Classify_Line()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 150);
        // The first 30 rows again under new ids: the same question and answer.
        File.AppendAllText(data, string.Concat(Enumerable.Range(0, 30).Select(i => $"{150 + i},Q{i},{Answer(i)}\n")), new UTF8Encoding(false));
        string folder = Path.Combine(dir.Path, "classified");
        var rules = ClassifyRules.Parse(RulesJson());
        rules.Dedupe = new DedupeSpec { Fields = ["question", "answer"] };
        var stub = new ClassifyStub();
        using (var stream = new ClassifiedStream(rules, [data], folder, new HttpClient(stub), null, Tokeniser(16),
                   new ClassifiedStreamOptions { PageSequences = 4, MaxPages = 2 }))
        {
            stream.Start();
            AssertSame(Expected(150, 16), Drain(stream));
            var record = stream.Snapshot();
            Assert.Equal((180L, 15L + 30L, 30L, 0L), (record.RowsRead, record.Dropped, record.ExactDuplicates!.Value, record.FuzzyDuplicates!.Value));
        }
        Assert.Equal(150 - 15, stub.Bodies.Sum(b => b!["input"]!.AsArray().Count));
        Assert.Equal(30, ClassifyManifest.TryLoad(folder)!.Counts.ExactDuplicates);
    }

    [Fact]
    public void Classification_Runs_At_Most_The_Read_Ahead_Past_What_Training_Asked_For()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 600);
        string folder = Path.Combine(dir.Path, "classified");
        using var stream = Stream(data, folder, new ClassifyStub(), ahead: 5);
        stream.Start();
        long Settled()
        {
            long last = -1;
            for (int i = 0; i < 100; i++)
            {
                Thread.Sleep(50);
                long now = stream.Store.Count;
                if (now == last && now > 0)
                {
                    return now;
                }
                last = now;
            }
            return last;
        }
        Assert.Equal(5, Settled());
        Assert.True(stream.Store.RowsSeen < 600, "classification did not wait");
        Assert.True(stream.Pipeline!.PeakInFlight <= stream.Pipeline.InFlightLimit);
        Assert.True(stream.WaitFor(12, TimeSpan.FromSeconds(30)));
        Assert.Equal(17, Settled());
        Assert.Null(stream.Total);
        Assert.True(stream.WaitedSeconds >= 0);
    }

    /// <summary>A crash before the store's commit, between the store's commit and the manifest, and after training
    /// read (and so committed) past the manifest: the resumed stream holds the same sequence at every position as an
    /// unbroken one, and every row is written once.</summary>
    [Theory]
    [InlineData("store")]
    [InlineData("manifest")]
    [InlineData("training")]
    public void A_Crash_Between_Any_Two_Writes_Loses_And_Repeats_Nothing(string point)
    {
        using var dir = new TempDir();
        const int rows = 200;
        string data = Csv(dir, rows);
        string folder = Path.Combine(dir.Path, "classified");
        int commits = 0;
        Action<string>? fault = point == "training" ? null : at =>
        {
            if (at == point && Interlocked.Increment(ref commits) == 3)
            {
                throw new IOException($"crash at {at}");
            }
        };
        // Training's case: blocks that never fill, so the manifest stays where it began while the store moves on.
        long blockRows = point == "training" ? 100_000 : 7;
        var first = Stream(data, folder, new ClassifyStub(), ahead: point == "training" ? 9 : 4096, blockRows: blockRows, fault: fault);
        first.Start();
        long read = 0;
        if (point == "training")
        {
            Assert.True(first.WaitFor(20, TimeSpan.FromSeconds(30)));    // training read 20: the store committed them
            read = 20;
            Thread.Sleep(200);
        }
        else
        {
            var deadline = DateTime.UtcNow.AddSeconds(30);
            while (first.Stopped is null)
            {
                Assert.True(DateTime.UtcNow < deadline, "the crash did not happen");
                first.WaitFor(first.Store.Count + 1, TimeSpan.FromMilliseconds(100));
            }
            Assert.Contains("crash at", first.Stopped);
        }
        var before = Enumerable.Range(0, (int)first.Available).Select(p => first.Read(p)).ToList();
        first.Abandon();
        var manifest = ClassifyManifest.TryLoad(folder)!;
        using (var store = SequenceStore.Open(Path.Combine(folder, SequenceStore.FolderName)))
        {
            Assert.True(store.RowsSeen >= manifest.Position.Rows, "the store is behind the manifest");
            Assert.True(store.Durable >= read, "training read past the store's commit");
            if (point == "training")
            {
                Assert.True(store.RowsSeen > manifest.Position.Rows, "the case meant the store ahead of the manifest");
            }
        }

        using var resumed = Stream(data, folder, new ClassifyStub(), resume: true, blockRows: blockRows);
        resumed.Start();
        var all = Drain(resumed);
        var expected = Expected(rows, 16);
        AssertSame(expected, all);
        AssertSame(expected.Take(before.Count).ToList(), before);   // what training could see before the crash did not move
        resumed.Stop();
        AssertOutputsComplete(folder, rows);
        Assert.Equal(rows, resumed.Store.RowsSeen);
        if (point != "store")
        {
            Assert.True(resumed.SkippedOnResume > 0, "the resume skipped no row the store had");
        }
    }

    // ── the trainer on a stream ──────────────────────────────────────────

    private sealed class Loaded : IDisposable
    {
        public required Vindex3Container Container { get; init; }
        public required OperandStore Store { get; init; }
        public required TrainableModel Model { get; init; }

        public void Dispose()
        {
            Model.Dispose();
            Store.Dispose();
            Container.Dispose();
        }
    }

    private static Loaded Load(string container)
    {
        var c = Vindex3Container.Open(container);
        var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        return new Loaded { Container = c, Store = store, Model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32) };
    }

    private static TrainOptions Options(int steps) => new()
    {
        Steps = steps, LearningRate = 3e-3, MinLearningRate = 3e-3, WarmupSteps = 0, Schedule = LrSchedule.Constant, Batch = 2,
        Accumulate = 1, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Keep = 2, Seed = 1234,
    };

    private static float[][] Weights(Loaded l) => l.Model.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray();

    private static void AssertSameWeights(float[][] a, float[][] b)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(a[i].AsSpan().SequenceEqual(b[i]), $"weight {i} differs");
        }
    }

    /// <summary>Sequences revealed a few at a time as training waits for them, the total once all are.</summary>
    private sealed class SlowStream(IReadOnlyList<TrainSequence> all, int each) : ISequenceStream
    {
        private long _available;
        public int Waits;
        public long Available => _available;
        public long? Total => _available >= all.Count ? all.Count : null;
        public string? Stopped => null;

        public bool WaitFor(long end, TimeSpan timeout)
        {
            Waits++;
            if (_available < end)
            {
                _available = Math.Min(all.Count, _available + each);
            }
            return _available >= end || Total is not null;
        }

        public TrainSequence Read(long position) => position < _available ? all[(int)position] : throw new ArgumentOutOfRangeException(nameof(position));
    }

    private static List<TrainSequence> Random12()
    {
        var rng = new Random(9);
        return Enumerable.Range(0, 12).Select(_ =>
        {
            int n = 6 + rng.Next(8);
            var tokens = Enumerable.Range(0, n).Select(_ => rng.Next(40)).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
    }

    /// <summary>
    /// The case where the two must agree exactly: a list trainer's first epoch is its shuffle of the list, so a stream
    /// delivering the list in that order is the same first epoch; and from the second epoch on, the stream shuffles its
    /// positions as a list trainer shuffles the list of them in arrival order. Same losses, same weights, bit for bit.
    /// </summary>
    [Fact]
    public void A_Stream_Trains_Exactly_As_The_List_Of_Its_Sequences()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        var list = Random12();
        var arrival = Trainer.EpochOrder(list.Count, 1234, 0, null).Select(i => list[i]).ToList();

        using var a = Load(container);
        var stateA = new TrainState { Options = Options(6) };
        new Trainer(a.Model, stateA, list, [], Path.Combine(dir.Path, "a"), (_, _) => { }).Run(new PauseControl());
        Assert.Equal((0, 12), (stateA.Epoch, stateA.Cursor));
        // The second epoch, over the sequences in the order the stream gave them.
        stateA.Options.Steps = 15;
        (stateA.Epoch, stateA.Cursor) = (1, 0);
        new Trainer(a.Model, stateA, arrival, [], Path.Combine(dir.Path, "a"), (_, _) => { }).Run(new PauseControl());

        using var b = Load(container);
        var stateB = new TrainState { Options = Options(15) };
        var slow = new SlowStream(arrival, each: 3);
        var done = new Trainer(b.Model, stateB, slow, [], Path.Combine(dir.Path, "b"), (_, _) => { }).Run(new PauseControl());
        Assert.True(done.Finished);
        Assert.True(slow.Waits > 4, "the trainer never waited for the stream");
        Assert.Equal(15, stateB.History.Count);
        Assert.Equal(stateA.History.Select(h => h.Loss), stateB.History.Select(h => h.Loss));
        Assert.Equal(stateA.History.Select(h => h.GradNorm), stateB.History.Select(h => h.GradNorm));
        Assert.Equal((stateA.Epoch, stateA.Cursor), (stateB.Epoch, stateB.Cursor));
        AssertSameWeights(Weights(a), Weights(b));
    }

    [Fact]
    public void A_Stream_With_No_Sequence_Pauses_The_Run_With_The_Reason()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var l = Load(container);
        var state = new TrainState { Options = Options(3) };
        var done = new Trainer(l.Model, state, new SlowStream([], 1), [], Path.Combine(dir.Path, "run"), (_, _) => { }).Run(new PauseControl());
        Assert.False(done.Finished);
        Assert.Equal(0, done.Step);
        Assert.Contains("nothing to train on", done.StoppedBecause);
    }

    /// <summary>One session of a classified run: from scratch or from the latest checkpoint, until the run ends, a
    /// pause at <paramref name="pauseAt"/>, or a crash (an exception out of the trainer, the stream abandoned) at
    /// <paramref name="crashAt"/>.</summary>
    private static (TrainState State, float[][] Weights, List<TrainSequence> Stored) Session(string container, string run, string data,
        HttpMessageHandler server, int steps, int saveEvery, int? pauseAt = null, int? crashAt = null)
    {
        using var l = Load(container);
        bool resume = Trainer.LatestCheckpoint(run) is not null;
        TrainState state;
        if (resume)
        {
            string latest = Trainer.LatestCheckpoint(run)!;
            state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            state.Finished = false;
            Trainer.Restore(l.Model, latest, moments: true);
        }
        else
        {
            var o = Options(steps);
            o.SaveEvery = saveEvery;
            state = new TrainState { Options = o };
        }
        var pause = new PauseControl();
        var stream = Stream(data, Path.Combine(run, "classified"), server, ahead: 3, resume: resume);
        stream.Start();
        var trainer = new Trainer(l.Model, state, stream, [], run, (kind, payload) =>
        {
            if (kind == "step" && payload is StepRecord r)
            {
                if (r.Step == crashAt)
                {
                    throw new IOException("crash");
                }
                if (r.Step == pauseAt)
                {
                    pause.Request("test");
                }
            }
        });
        try
        {
            trainer.Run(pause);
        }
        catch (IOException) when (crashAt is not null)
        {
            stream.Abandon();
            return (state, [], []);
        }
        stream.Stop();
        var stored = Enumerable.Range(0, (int)stream.Available).Select(p => stream.Read(p)).ToList();
        stream.Dispose();
        return (state, Weights(l), stored);
    }

    /// <summary>A run paused and resumed, and one that crashed after a checkpoint and resumed from it, against an
    /// unbroken run: the same sequence at every position, the same losses and the same weights, through the end of
    /// the classification and into the shuffled epochs.</summary>
    [Fact]
    public void A_Resumed_Run_Sees_The_Same_Sequences_And_Trains_The_Same()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        const int rows = 60, steps = 16;   // 18 training sequences: steps 10 to 16 are in the second epoch, shuffled
        string data = Csv(dir, rows);

        var unbroken = Session(container, Path.Combine(dir.Path, "unbroken"), data, new ClassifyStub(), steps, saveEvery: 0);
        Assert.True(unbroken.State.Finished);
        Assert.True(unbroken.State.Epoch >= 1, "the run did not reach the shuffled epochs");
        AssertSame(Expected(rows, 16), unbroken.Stored);

        string paused = Path.Combine(dir.Path, "paused");
        var p1 = Session(container, paused, data, new ClassifyStub(), steps, saveEvery: 0, pauseAt: 4);
        Assert.False(p1.State.Finished);
        Assert.Equal(4, p1.State.Step);
        Assert.Null(ClassifyManifest.TryLoad(Path.Combine(paused, "classified"))!.Stopped);
        var p2 = Session(container, paused, data, new ClassifyStub(), steps, saveEvery: 0);

        string crashed = Path.Combine(dir.Path, "crashed");
        Session(container, crashed, data, new ClassifyStub(), steps, saveEvery: 3, crashAt: 5);
        Assert.Equal(3, Trainer.ReadState(Trainer.LatestCheckpoint(crashed)!).Step);
        var c2 = Session(container, crashed, data, new ClassifyStub(), steps, saveEvery: 3);

        foreach (var (name, resumed) in new[] { ("paused", p2), ("crashed", c2) })
        {
            Assert.True(resumed.State.Finished, name);
            AssertSame(unbroken.Stored, resumed.Stored);
            Assert.Equal(unbroken.State.History.Select(h => h.Loss), resumed.State.History.Select(h => h.Loss));
            Assert.Equal((unbroken.State.Epoch, unbroken.State.Cursor), (resumed.State.Epoch, resumed.State.Cursor));
            AssertSameWeights(unbroken.Weights, resumed.Weights);
        }
        AssertOutputsComplete(Path.Combine(crashed, "classified"), rows);
        AssertOutputsComplete(Path.Combine(paused, "classified"), rows);
    }

    /// <summary>The classifier stops (its server gone): the trainer pauses at the end of its step with a checkpoint
    /// and the reason, and a resume once the server is back finishes the run.</summary>
    [Fact]
    public void A_Classifier_That_Stops_Pauses_The_Run_Cleanly_And_A_Resume_Finishes_It()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string data = Csv(dir, 60);
        string run = Path.Combine(dir.Path, "run");
        var good = ClassifyStub.Server(ClassifyStub.LabelOf);
        var dying = new ClassifyStub((path, body, call) => call <= 3 ? good(path, body, call)
            : Task.FromResult(ClassifyStub.Error(503, "the server is going away")));

        TrainState state;
        using (var l = Load(container))
        {
            state = new TrainState { Options = Options(16) };
            var pause = new PauseControl();
            using var stream = Stream(data, Path.Combine(run, "classified"), dying, ahead: 3, failureLimit: 3, stopped: why => pause.Request(why));
            stream.Start();
            var done = new Trainer(l.Model, state, stream, [], run, (_, _) => { }).Run(pause);
            Assert.False(done.Finished);
            Assert.True(done.Step > 0);
            Assert.Contains("the classifier stopped", done.StoppedBecause);
            Assert.Contains("failed 3 requests in a row", done.StoppedBecause);
            Assert.NotNull(stream.Stopped);
        }
        var latest = Trainer.LatestCheckpoint(run)!;
        Assert.Equal(state.Step, Trainer.ReadState(latest).Step);
        Assert.NotNull(ClassifyManifest.TryLoad(Path.Combine(run, "classified"))!.Stopped);

        var resumed = Session(container, run, data, new ClassifyStub(), 16, 0);
        Assert.True(resumed.State.Finished);
        AssertSame(Expected(60, 16), resumed.Stored);
        AssertOutputsComplete(Path.Combine(run, "classified"), 60);
    }

    // ── the command line ─────────────────────────────────────────────────

    private static object? Setup(string[] args, string outDir, bool resume, List<string> data, TrainOptions o) =>
        ClassifyCli.Call("ClassifyTrainingFrom", [typeof(string[]), typeof(string), typeof(bool), typeof(List<string>), typeof(TrainOptions)],
            args, outDir, resume, data, o);

    private static string Refused(string[] args, string outDir, List<string> data, TrainOptions o)
    {
        var e = Assert.ThrowsAny<Exception>(() => Setup(args, outDir, false, data, o));
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    [Fact]
    public void The_Command_Line_Refuses_What_Cannot_Go_With_Classify_In_Words()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 20);
        string rules = Path.Combine(dir.Path, "r.classify.json");
        File.WriteAllText(rules, RulesJson());
        string outDir = Path.Combine(dir.Path, "run");
        var list = new List<string> { data };
        string[] Args(params string[] more) => ["container", "--classify", rules, .. more];

        Assert.Null(Setup(["container"], outDir, false, list, Options(5)));
        Assert.Contains("--classify <rules file>", Refused(["container", "--classify-server", "http://x"], outDir, list, Options(5)));
        Assert.Contains("--steps", Refused(Args("--epochs", "2"), outDir, list, Options(0)));
        Assert.Contains("--steps", Refused(Args(), outDir, list, Options(0)));
        var teacher = Options(5);
        teacher.Teacher = "teacher";
        Assert.Contains("--teacher", Refused(Args(), outDir, list, teacher));
        Assert.Contains("one node", Refused(Args("--tp", "a:1"), outDir, list, Options(5)));
        Assert.Contains("one node", Refused(Args("--tp-local", "0,1"), outDir, list, Options(5)));
        Assert.Contains("--data-mix", Refused(Args("--data-mix"), outDir, list, Options(5)));
        Assert.Contains("--classify-ahead", Refused(Args("--classify-ahead", "0"), outDir, list, Options(5)));
        Assert.Contains("--classify-batch", Refused(Args("--classify-batch", "2000"), outDir, list, Options(5)));
        Assert.Contains("--classify-concurrency", Refused(Args("--classify-concurrency", "0"), outDir, list, Options(5)));

        string noTrain = Path.Combine(dir.Path, "n.classify.json");
        File.WriteAllText(noTrain, RulesJson(train: false));
        Assert.Contains("\"train\": true", Refused(["container", "--classify", noTrain], outDir, list, Options(5)));
        string badColumn = Path.Combine(dir.Path, "b.classify.json");
        File.WriteAllText(badColumn, RulesJson().Replace("{question}\\n{answer}", "{question}\\n{reply}"));
        var message = Refused(["container", "--classify", badColumn], outDir, list, Options(5));
        Assert.Contains("reply", message);
        Assert.Contains("  - ", message);

        Directory.CreateDirectory(Path.Combine(outDir, "classified"));
        File.WriteAllText(Path.Combine(outDir, "classified", "manifest.json"), "{}");
        Assert.Contains("never reached a checkpoint", Refused(Args(), outDir, list, Options(5)));
    }

    [Fact]
    public void RunJson_Records_The_Rules_Path_And_Hash_Never_The_Key_And_The_Data_Hash_Reads_No_Content()
    {
        using var dir = new TempDir();
        string data = Csv(dir, 20);
        string rules = Path.Combine(dir.Path, "r.classify.json");
        File.WriteAllText(rules, RulesJson());
        string outDir = Path.Combine(dir.Path, "run");
        Directory.CreateDirectory(outDir);
        File.WriteAllText(Path.Combine(outDir, "run.json"), "{ \"model\": \"m\" }");
        const string key = "sk-never-written-42";
        var setup = Setup(["container", "--classify", rules, "--classify-api-key", key, "--classify-model", "m2", "--classify-ahead", "77",
            "--classify-batch", "5", "--classify-concurrency", "3"],
            outDir, false, [data], Options(5))!;
        ClassifyCli.Call("RecordClassifyRun", [typeof(string), setup.GetType()], outDir, setup);
        string text = File.ReadAllText(Path.Combine(outDir, "run.json"));
        Assert.DoesNotContain(key, text);
        var run = JsonNode.Parse(text)!;
        Assert.Equal("m", (string?)run["model"]);
        Assert.Equal(Path.GetFullPath(rules), (string?)run["classify"]!["rules"]);
        var withModel = ClassifyRules.Parse(RulesJson());
        withModel.Classifier.Model = "m2";
        Assert.Equal(withModel.Hash(), (string?)run["classify"]!["rulesHash"]);
        Assert.Equal("m2", (string?)run["classify"]!["model"]);
        Assert.Equal(77, (long)run["classify"]!["ahead"]!);
        Assert.Equal(5, (int)run["classify"]!["batch"]!);
        Assert.Equal(3, (int)run["classify"]!["concurrency"]!);
        var rulesOf = (ClassifyRules)setup.GetType().GetProperty("Rules")!.GetValue(setup)!;
        Assert.Equal((5, 3, "m2"), (rulesOf.Classifier.Batch, rulesOf.Classifier.Concurrency, rulesOf.Classifier.Model));

        // A resume takes the record back.
        var resumed = Setup(["container", "--resume"], outDir, true, [data], Options(5))!;
        var resumedRules = (ClassifyRules)resumed.GetType().GetProperty("Rules")!.GetValue(resumed)!;
        Assert.Equal((5, 3, "m2"), (resumedRules.Classifier.Batch, resumedRules.Classifier.Concurrency, resumedRules.Classifier.Model));
        string HashOf(object s) => (string)s.GetType().GetMethod("DataHash")!.Invoke(s, [16])!;
        Assert.Equal(HashOf(setup), HashOf(resumed));

        // The data hash is the rules' hash with each input's size and time: the same bytes count rewritten keep it,
        // a new time changes it.
        var time = File.GetLastWriteTimeUtc(data);
        string hash = HashOf(setup);
        Assert.StartsWith("classify-", hash);
        Assert.EndsWith("-16", hash);
        File.WriteAllText(data, File.ReadAllText(data).Replace("Sure", "Fine"));
        File.SetLastWriteTimeUtc(data, time);
        Assert.Equal(hash, HashOf(setup));
        File.SetLastWriteTimeUtc(data, time.AddMinutes(1));
        Assert.NotEqual(hash, HashOf(setup));
    }
}
