using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Prompt tuning and prefix tuning (docs/prompt-prefix-tuning.md), on the CPU backend over arch-zoo fixtures and
/// tiny create-model containers: the virtual tokens' gradients against central differences; the training forward
/// against the managed runtime primed with the same adapter; the runtime's priming against the plain runtime
/// (a prompt made of real tokens' rows, or a prefix made of their cached keys and values, is those tokens); the
/// adapter format's round trip and refusals; and a run of the trainer (the loss goes down, the model is left as it
/// was, a resumed run is the uninterrupted one bit for bit).
/// </summary>
public sealed class VirtualTokenTests(ITestOutputHelper output)
{
    private readonly ITestOutputHelper _output = output;

    /// <summary>Families without what virtual tokens refuse: per-head norms, a window and an embedding scale,
    /// gated delta-net layers beside softmax ones, routed experts.</summary>
    public static TheoryData<string> Families() => new() { "qwen3", "gemma3_text", "qwen3_5-gdn", "mixtral" };

    /// <summary>Families plus one with hyper-connections (four streams) and an n-gram embedding, which reads each
    /// virtual position as its end-of-sequence id: so not the tokens themselves, and left out of the real-tokens check.</summary>
    /// <summary>The kinds a family's plan takes.</summary>
    internal static VirtualTuning[] Taken(string family)
    {
        using var f = new TrainArchTests.Fixture(family);
        return new[] { VirtualTuning.Prompt, VirtualTuning.Prefix }.Where(t => VirtualTokenAdapter.PlanRefusal(f.Plan, t) is null).ToArray();
    }

    public static TheoryData<string> AllFamilies() => new() { "qwen3", "gemma3_text", "qwen3_5-gdn", "mixtral", "qwen4_exp-tiny", "qwen4_exp-gdn-tiny" };

    private static bool AllSoftmax(ComponentOpPlan plan) => plan.Layers.All(l => l.LinearAttention is null && l.Conv is null);

    private static int[] Ids(int count, int vocab, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(vocab)).ToArray();
    }

    /// <summary>A prefix over block-sparse attention is a whole number of blocks: <paramref name="tokens"/> rounded up.</summary>
    private static int Whole(ComponentOpPlan plan, VirtualTuning tuning, int tokens) =>
        tuning == VirtualTuning.Prefix && plan.Layers.Select(l => l.Attention?.Indexer?.CompressRatio).Max() is { } ratio
            ? (tokens + ratio - 1) / ratio * ratio : tokens;

    /// <summary>The longest training sequence up to <paramref name="want"/>: a prefix over block-sparse attention trains
    /// only while a sequence's own blocks fit the indexer's budget (TrainableModel.CheckSparsePrefix).</summary>
    private static int Longest(ComponentOpPlan plan, VirtualTuning tuning, int want) =>
        tuning == VirtualTuning.Prefix && plan.Layers.Select(l => l.Attention?.Indexer).FirstOrDefault(x => x is not null) is { } ix
            ? Math.Min(want, (ix.BlockTopK + 1) * ix.CompressRatio - 1) : want;

    private static VirtualTokens MakeVirtual(TrainableModel model, VirtualTuning tuning, int tokens, int seed)
    {
        var ids = Ids(tokens, model.Plan.Embedding!.VocabSize, seed);
        return tuning == VirtualTuning.Prompt
            ? VirtualTokens.ForPrompt(model.Backend, tokens, model.Plan.HiddenSize, model.EmbeddedRows(ids))
            : VirtualTokens.ForPrefix(model.Backend, tokens, model.Plan.HiddenSize, model.CachedRows(ids));
    }

    [Theory]
    [MemberData(nameof(AllFamilies))]
    public void The_Virtual_Gradients_Match_Central_Differences(string family)
    {
        foreach (var tuning in Taken(family))
        {
            using var f = new TrainArchTests.Fixture(family);
            var cpu = new CpuBackend(2);
            using var model = f.Model(cpu, selection: VirtualTokens.Frozen);
            Assert.Empty(model.Parameters.Trainable);
            using var v = MakeVirtual(model, tuning, Whole(f.Plan, tuning, 3), 7);
            model.Virtual = v;
            int vocab = f.Plan.Embedding!.VocabSize;
            int seq = Longest(f.Plan, tuning, 12);
            var ids = Ids(seq + 2, vocab, 3);
            var batch = new TokenBatch { Ids = ids[..^1].Concat(ids[1..^1]).ToArray()[..(2 * seq)], Targets = ids[1..].Concat(ids[2..]).ToArray()[..(2 * seq)], Batch = 2, Seq = seq };
            batch.Targets[4] = -1;
            float w = 1f / batch.TargetCount;
            v.ZeroGrads();
            model.Step(batch, w, backward: true);
            int probed = 0, failed = 0;
            var failures = new List<string>();
            var rng = new Random(5);
            foreach (var p in v.Parameters)
            {
                var values = p.Value.ToArray();
                var grad = p.Grad!.ToArray();
                int top = 0;
                for (int i = 1; i < grad.Length; i++)
                {
                    if (Math.Abs(grad[i]) > Math.Abs(grad[top])) top = i;
                }
                Assert.True(grad[top] != 0, $"{family} {tuning}: {p.Key} has no gradient at all");
                // The largest entry, the largest of every virtual row (each row is a position of its own), and two at random.
                int cols = p.Value.Cols;
                var probes = Enumerable.Range(0, p.Value.Rows)
                    .Select(r => r * cols + Enumerable.Range(0, cols).MaxBy(c => Math.Abs(grad[r * cols + c])))
                    .Prepend(top).Append(rng.Next(values.Length)).Append(rng.Next(values.Length)).Distinct();
                foreach (int j in probes)
                {
                    float keep = values[j];
                    double Numeric(double h)
                    {
                        values[j] = (float)(keep + h);
                        cpu.Upload(p.Value, values);
                        double up = model.Step(batch, w, backward: false);
                        values[j] = (float)(keep - h);
                        cpu.Upload(p.Value, values);
                        double down = model.Step(batch, w, backward: false);
                        values[j] = keep;
                        cpu.Upload(p.Value, values);
                        return (up - down) / (2 * h);
                    }
                    double step = Math.Max(1e-3, 1e-3 * Math.Abs(keep));
                    double numeric = Numeric(step);
                    double err = Math.Abs(numeric - grad[j]);
                    if (err > 2e-4 + 3e-2 * Math.Abs(numeric))
                    {
                        // f32 rounding in the loss over a small step: a wider one, as TrainArchTests does.
                        double wider = Numeric(10 * step);
                        if (Math.Abs(wider - grad[j]) < err)
                        {
                            numeric = wider;
                            err = Math.Abs(numeric - grad[j]);
                        }
                    }
                    probed++;
                    if (err > 2e-4 + 3e-2 * Math.Abs(numeric))
                    {
                        failed++;
                        failures.Add($"{p.Key}[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6}");
                    }
                }
            }
            _output.WriteLine($"{family} {tuning}: {probed} probes over {v.Parameters.Count} tensors, {failed} outside tolerance");
            Assert.True(failed == 0, $"{family} {tuning}:\n" + string.Join("\n", failures));
            // Nothing of the model took a gradient.
            Assert.All(model.Parameters.All, p => Assert.False(p.Trainable));
        }
    }

    [Theory]
    [MemberData(nameof(AllFamilies))]
    public void The_Training_Forward_Matches_The_Primed_Runtime(string family)
    {
        foreach (var tuning in Taken(family))
        {
            using var f = new TrainArchTests.Fixture(family);
            using var model = f.Model(new CpuBackend(2), selection: VirtualTokens.Frozen);
            using var v = MakeVirtual(model, tuning, Whole(f.Plan, tuning, 4), 9);
            // Moved off the real tokens' rows, so the check is not of the identity alone.
            var rng = new Random(2);
            foreach (var p in v.Parameters)
            {
                var values = p.Value.ToArray();
                for (int i = 0; i < values.Length; i++) values[i] += (float)(rng.NextDouble() - 0.5) * 0.2f;
                model.Backend.Upload(p.Value, values);
            }
            model.Virtual = v;
            var adapter = v.ToAdapter("t", f.Plan, f.Container.Index.Model, null);
            Assert.Null(adapter.Refusal(f.Plan, f.Container.Index.Model));
            var ids = Ids(Longest(f.Plan, tuning, 11) - 1, f.Plan.Embedding!.VocabSize, 4);   // one more is stepped
            var trained = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
            using var session = new DecodeSession(f.Plan, f.Store) { VirtualTokens = adapter };
            var served = session.PrefillLogits(ids).Data;
            Assert.Equal(adapter.Tokens + ids.Length, session.Position);
            Assert.Equal(served.Length, trained.Length);
            double worst = 0;
            for (int i = 0; i < served.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(served[i] - trained[i]));
                Assert.True(Math.Abs(served[i] - trained[i]) < 5e-4 + 1e-4 * Math.Abs(served[i]), $"{family} {tuning} logit {i}: served {served[i]}, trained {trained[i]}");
            }
            // A step after the prefill continues from the virtual tokens too.
            int next = ids[3];
            var stepped = session.Step(next).Data;
            var longer = ids.Append(next).ToArray();
            var trainedLonger = model.Logits(new TokenBatch { Ids = longer, Targets = new int[longer.Length], Batch = 1, Seq = longer.Length });
            int vocab = stepped.Length;
            for (int i = 0; i < vocab; i++)
            {
                Assert.True(Math.Abs(stepped[i] - trainedLonger[ids.Length * vocab + i]) < 5e-4 + 1e-4 * Math.Abs(stepped[i]),
                    $"{family} {tuning} step logit {i}: served {stepped[i]}, trained {trainedLonger[ids.Length * vocab + i]}");
            }
            _output.WriteLine($"{family} {tuning}: worst logit difference {worst:G3}");
        }
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void Virtual_Tokens_Made_Of_Real_Tokens_Are_Those_Tokens(string family)
    {
        using var f = new TrainArchTests.Fixture(family);
        using var model = f.Model(new CpuBackend(2), selection: VirtualTokens.Frozen);
        int vocab = f.Plan.Embedding!.VocabSize;
        var lead = Ids(3, vocab, 21);
        var ids = Ids(8, vocab, 22);
        var tunings = AllSoftmax(f.Plan) ? new[] { VirtualTuning.Prompt, VirtualTuning.Prefix } : new[] { VirtualTuning.Prompt };
        using var plain = new DecodeSession(f.Plan, f.Store);
        var whole = plain.PrefillLogits(lead.Concat(ids).ToArray()).Data;
        foreach (var tuning in tunings)
        {
            var adapter = tuning == VirtualTuning.Prompt
                ? VirtualTokenAdapter.ForPrompt("lead", f.Plan, null, model.EmbeddedRows(lead))
                : VirtualTokenAdapter.ForPrefix("lead", f.Plan, null, lead.Length, model.CachedRows(lead));
            using var primed = new DecodeSession(f.Plan, f.Store) { VirtualTokens = adapter };
            var got = primed.PrefillLogits(ids).Data;
            int offset = lead.Length * (got.Length / ids.Length);
            for (int i = 0; i < got.Length; i++)
            {
                Assert.True(Math.Abs(got[i] - whole[offset + i]) < 2e-4 + 1e-4 * Math.Abs(whole[offset + i]),
                    $"{family} {tuning} logit {i}: primed {got[i]}, with the tokens {whole[offset + i]}");
            }
        }
    }

    [Fact]
    public void An_Adapter_Round_Trips_And_Is_Refused_By_Another_Model()
    {
        using var f = new TrainArchTests.Fixture("qwen3");
        using var model = f.Model(new CpuBackend(2), selection: VirtualTokens.Frozen);
        using var dir = new TempDir();
        foreach (var tuning in new[] { VirtualTuning.Prompt, VirtualTuning.Prefix })
        {
            using var v = MakeVirtual(model, tuning, 2, 1);
            var adapter = v.ToAdapter("a", f.Plan, f.Container.Index.Model, new JsonObject { ["steps"] = 3 });
            string to = Path.Combine(dir.Path, tuning.ToString());
            adapter.Save(to);
            Assert.True(VirtualTokenAdapter.Is(to));
            Assert.False(LoraAdapter.IsLora(to));
            var back = VirtualTokenAdapter.Load(to);
            Assert.Equal(adapter.Tuning, back.Tuning);
            Assert.Equal(adapter.Tokens, back.Tokens);
            Assert.Equal(3, (int)back.Trained!["steps"]!);
            Assert.Null(back.Refusal(f.Plan, f.Container.Index.Model));
            Assert.Equal(adapter.Prompt, back.Prompt);
            Assert.Equal(adapter.Layers.Select(l => (l.Layer, l.KvDim)), back.Layers.Select(l => (l.Layer, l.KvDim)));
            Assert.All(adapter.Layers.Zip(back.Layers), p => { Assert.Equal(p.First.Keys, p.Second.Keys); Assert.Equal(p.First.Values, p.Second.Values); });
            Assert.NotNull(back.Refusal(f.Plan, "some-other-model"));
            using var other = new TrainArchTests.Fixture("gemma3_text");
            Assert.NotNull(back.Refusal(other.Plan, other.Container.Index.Model));
        }
    }

    [Fact]
    public void Bad_Configs_Dot_Names_And_Overlong_Prefixed_Sequences_Are_Refused()
    {
        using var f = new TrainArchTests.Fixture("qwen3");
        using var model = f.Model(new CpuBackend(2), selection: VirtualTokens.Frozen);   // training length 64
        using var dir = new TempDir();
        using (var v = MakeVirtual(model, VirtualTuning.Prefix, 8, 1))
        {
            // A number written as a string: a bad adapter (InvalidDataException), not an unhandled error.
            string bad = Path.Combine(dir.Path, "bad");
            v.ToAdapter("bad", f.Plan, f.Container.Index.Model, null).Save(bad);
            string config = Path.Combine(bad, VirtualTokenAdapter.ConfigFile);
            var o = JsonNode.Parse(File.ReadAllText(config))!.AsObject();
            o["hidden_size"] = o["hidden_size"]!.ToString();
            File.WriteAllText(config, o.ToJsonString());
            Assert.Throws<InvalidDataException>(() => VirtualTokenAdapter.Load(bad));

            // 8 virtual tokens and 60 real ones pass the rotary table of 64 positions: refused before it is read.
            model.Virtual = v;
            var ids = Ids(61, f.Plan.Embedding!.VocabSize, 2);
            var batch = new TokenBatch { Ids = ids[..60], Targets = ids[1..], Batch = 1, Seq = 60 };
            Assert.Throws<ArgumentException>(() => model.Step(batch, 1f / 60, backward: false));
            model.Virtual = null;
        }

        // "." and ".." name virtual-tokens/ and the container itself: never deleted.
        string container = Path.Combine(dir.Path, "c");
        Directory.CreateDirectory(Path.Combine(container, VirtualTokenDefaults.Folder, "kept"));
        File.WriteAllText(Path.Combine(container, "index.json"), "{}");
        Assert.False(VirtualTokenDefaults.Unbake(container, ".."));
        Assert.False(VirtualTokenDefaults.Unbake(container, "."));
        Assert.True(File.Exists(Path.Combine(container, "index.json")));
        Assert.True(Directory.Exists(Path.Combine(container, VirtualTokenDefaults.Folder, "kept")));
        Assert.Throws<InvalidDataException>(() => VirtualTokenDefaults.SetDefault(container, ".."));
    }

    [Fact]
    public void Hyper_Connections_And_An_Ngram_Embedding_Are_Taken_And_A_Visit_Schedule_Refused()
    {
        using var hyper = new TrainArchTests.Fixture("qwen4_exp-tiny");
        Assert.True(hyper.Plan.FinalMixer is not null && hyper.Plan.Layers.Any(l => l.Ngram is not null));
        Assert.Null(VirtualTokenAdapter.PlanRefusal(hyper.Plan, VirtualTuning.Prompt));
        Assert.Null(VirtualTokenAdapter.PlanRefusal(hyper.Plan, VirtualTuning.Prefix));
        // Over its block-sparse attention (blocks of 2) a prefix is a whole number of blocks.
        Assert.Null(VirtualTokenAdapter.PrefixRefusal(hyper.Plan, 4));
        Assert.Contains("whole number", VirtualTokenAdapter.PrefixRefusal(hyper.Plan, 3));
        Assert.Equal(hyper.Plan.Layers.First(l => l.Ngram is not null).Ngram!.Surface.EosTokenId, VirtualTokenAdapter.NgramStandIn(hyper.Plan));
        using var loop = new TrainArchTests.Fixture("inkling2_loop");
        Assert.NotNull(VirtualTokenAdapter.PlanRefusal(loop.Plan, VirtualTuning.Prefix));
    }

    /// <summary>Past the indexer's budget a prefix's blocks are kept by every query, on top of the budget, and never
    /// scored; the real tokens' blocks after them are chosen as ever. The trainer, whose masked attention takes square
    /// shapes only, refuses a prefix run whose sequences pass the budget, with the length that fits.</summary>
    [Theory]
    [InlineData("qwen4_exp-tiny")]
    [InlineData("qwen4_exp-gdn-tiny")]
    public void Past_The_Budget_A_Prefix_Over_Block_Sparse_Attention_Is_Always_Kept(string family)
    {
        using var f = new TrainArchTests.Fixture(family);
        var ix = f.Plan.Layers.Select(l => l.Attention?.Indexer).First(x => x is not null)!;
        int ratio = ix.CompressRatio, topK = ix.BlockTopK, p = 2 * ratio, forced = p / ratio;
        using var model = f.Model(new CpuBackend(2), selection: VirtualTokens.Frozen);
        using var v = MakeVirtual(model, VirtualTuning.Prefix, p, 31);
        var adapter = v.ToAdapter("t", f.Plan, f.Container.Index.Model, null);
        Assert.Null(adapter.Refusal(f.Plan, f.Container.Index.Model));
        var ids = Ids(14, f.Plan.Embedding!.VocabSize, 8);
        var seen = new List<(int Layer, int Position, int[] Blocks, double[]? Scores)>();
        using (var session = new DecodeSession(f.Plan, f.Store) { VirtualTokens = adapter })
        {
            session.Runtime.SparseSelectionTrace = (layer, position, blocks, scores) => { lock (seen) seen.Add((layer, position, blocks, scores)); };
            session.PrefillLogits(ids);
        }
        int checkedRows = 0;
        foreach (var (layer, position, blocks, scores) in seen)
        {
            int nb = (position + 1) / ratio;
            if (nb - forced <= topK)
            {
                Assert.Null(scores);   // within the budget (the prefix's blocks not counted): every key
                Assert.Equal(Enumerable.Range(0, nb), blocks);
                continue;
            }
            Assert.NotNull(scores);
            var want = Enumerable.Range(forced, nb - forced).OrderByDescending(b => scores![b]).ThenBy(b => b).Take(topK)
                .Concat(Enumerable.Range(0, forced)).Order().ToArray();
            Assert.Equal(want, blocks);
            Assert.Equal(topK + forced, blocks.Length);
            Assert.All(Enumerable.Range(0, forced), b => Assert.Contains(b, blocks));
            checkedRows++;
        }
        Assert.True(checkedRows > 0, "no query passed the budget");
        _output.WriteLine($"{family}: {checkedRows} rows past the budget kept the prefix's {forced} block(s) and {topK} chosen");

        model.Virtual = v;
        var longIds = Ids(12, f.Plan.Embedding!.VocabSize, 9);
        var e = Assert.Throws<ArgumentException>(() => model.Logits(new TokenBatch { Ids = longIds, Targets = new int[12], Batch = 1, Seq = 12 }));
        Assert.Contains("fit the indexer's budget", e.Message);
    }

    private static List<TrainSequence> Task(int vocab, int count, int seed)
    {
        // Every sequence repeats one short phrase, so a few virtual tokens can learn to expect it.
        var rng = new Random(seed);
        var phrase = new[] { 5 % vocab, 9 % vocab, 2 % vocab, 11 % vocab };
        var list = new List<TrainSequence>();
        for (int s = 0; s < count; s++)
        {
            var tokens = Enumerable.Range(0, 13).Select(i => i % 4 == 0 ? rng.Next(vocab) : phrase[i % 4]).ToArray();
            list.Add(new TrainSequence(tokens, Enumerable.Repeat(true, tokens.Length).ToArray()));
        }
        return list;
    }

    private static TrainOptions Options(Optimizer optimizer, int steps) => new()
    {
        Steps = steps, LearningRate = 3e-2, MinLearningRate = 3e-3, WarmupSteps = 1, Batch = 2, Accumulate = 2, SeqLen = 12,
        SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Optimizer = optimizer, RowanTrust = 0.05, ClipNorm = 1.0, Seed = 3,
    };

    [Theory]
    [InlineData(VirtualTuning.Prompt, Optimizer.Rowan)]
    [InlineData(VirtualTuning.Prefix, Optimizer.Rowan)]
    [InlineData(VirtualTuning.Prompt, Optimizer.AdamW)]
    public void A_Run_Lowers_The_Loss_Leaves_The_Model_And_Resumes_Exactly(VirtualTuning tuning, Optimizer optimizer)
    {
        using var f = new TrainArchTests.Fixture("qwen3_5-gdn");
        int vocab = f.Plan.Embedding!.VocabSize;
        var train = Task(vocab, 12, 1);
        var eval = Task(vocab, 4, 2);
        using var dir = new TempDir();
        VirtualTokenAdapter Whole(string name, int steps, int pauseAt, out Dictionary<string, float[]> before, out Dictionary<string, float[]> after)
        {
            string run = Path.Combine(dir.Path, name);
            Directory.CreateDirectory(run);
            using var model = f.Model(new CpuBackend(2), selection: VirtualTokens.Frozen);
            before = model.Parameters.All.ToDictionary(x => x.Key, x => x.Value.ToArray());
            var losses = new List<double>();
            var pause = new PauseControl();
            void Log(string kind, JsonObject o)
            {
                if (kind != "step") return;
                losses.Add((double)o["loss"]!);
                if ((int)o["step"]! == pauseAt) pause.Request("test");
            }
            VirtualTokenTrainer Make(VirtualTokens v) => new(model, v, Options(optimizer, steps), train, eval, run,
                rec => v.ToAdapter(name, f.Plan, f.Container.Index.Model, rec), Log);
            VirtualTokenAdapter result;
            using (var v = MakeVirtual(model, tuning, 3, 8))
            {
                var t = Make(v);
                string end = t.Run(pause);
                result = t.Adapter();
                Assert.Equal(pauseAt > 0 ? "paused" : "finished", end);
                model.Virtual = null;
            }
            if (pauseAt > 0)
            {
                // A new trainer over what the checkpoint holds, as a resumed run builds it.
                string checkpoint = Trainer.LatestCheckpoint(run)!;
                Assert.True(VirtualTokenTrainer.IsCheckpoint(checkpoint));
                using var resumed = VirtualTokens.From(model.Backend, VirtualTokenTrainer.SavedAdapter(checkpoint));
                var r = Make(resumed);
                r.Restore(checkpoint);
                Assert.Equal(pauseAt, r.Step);
                Assert.Equal("finished", r.Run(new PauseControl()));
                result = r.Adapter();
            }
            after = model.Parameters.All.ToDictionary(x => x.Key, x => x.Value.ToArray());
            _output.WriteLine($"{name}: losses {string.Join(", ", losses.Select(l => l.ToString("F3")))}");
            return result;
        }

        // The loss on held-out sequences of the same task goes down, and no weight of the model moved.
        using (var model = f.Model(new CpuBackend(2), selection: VirtualTokens.Frozen))
        {
            using var v = MakeVirtual(model, tuning, 3, 8);
            string run = Path.Combine(dir.Path, "loss");
            Directory.CreateDirectory(run);
            var t = new VirtualTokenTrainer(model, v, Options(optimizer, 30), train, eval, run,
                rec => v.ToAdapter("loss", f.Plan, f.Container.Index.Model, rec), (_, _) => { });
            double start = t.Evaluate();
            Assert.Equal("finished", t.Run(new PauseControl()));
            double end = t.Evaluate();
            _output.WriteLine($"{tuning} {optimizer}: held-out loss {start:F4} -> {end:F4}");
            Assert.True(end < start - 0.05, $"held-out loss {start} -> {end}");
            Assert.True(File.Exists(Path.Combine(Trainer.LatestCheckpoint(run)!, VirtualTokenAdapter.TensorsFile)));
        }

        var straight = Whole("straight", 6, 0, out var before, out var after);
        Assert.All(before, kv => Assert.Equal(kv.Value, after[kv.Key]));
        var resumedRun = Whole("resumed", 6, 3, out _, out _);
        var a = straight.Tuning == VirtualTuning.Prompt ? [straight.Prompt!] : straight.Layers.SelectMany(l => new[] { l.Keys, l.Values }).ToList();
        var b = resumedRun.Tuning == VirtualTuning.Prompt ? [resumedRun.Prompt!] : resumedRun.Layers.SelectMany(l => new[] { l.Keys, l.Values }).ToList();
        Assert.Equal(a.Count, b.Count);
        for (int i = 0; i < a.Count; i++)
        {
            Assert.Equal(a[i], b[i]);
        }
    }
}
