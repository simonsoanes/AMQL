using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Restart points (GpuEngine.Restarts.cs, BatchScheduler.Restarts.cs): a copy taken at one gives the logits of a prompt
/// read straight through, the sequence it came from still has its marks and points, its memory is counted and given
/// back, and a prompt that rewrites the middle of a kept conversation reads on from the last point before the change.
/// </summary>
[Collection("gpu")]
public class RestartPointTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData("qwen3", false, "f32", false)]
    [InlineData("qwen3_5-gdn", false, "f32", false)]
    [InlineData("qwen3_5-gdn", true, "f32", false)]
    [InlineData("qwen3_5-gdn", true, "nvfp4", false)]
    [InlineData("qwen3_5-gdn", false, "nvfp4", true)]
    [InlineData("qwen3_5-gdn", true, "fp16", true)]
    public void A_Copy_From_A_Point_Is_As_If_Read_Straight_Through(string family, bool mtp, string kv, bool indexed)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            output.WriteLine("skipped: no CUDA device");
            return;
        }
        const int first = 301, second = 602, mark = 900, length = 1000;
        string saved = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = kv;
        try
        {
            using var dir = new TempDir();
            string path = indexed ? IndexedFixture.Encode(dir, family: family, mtp: mtp) : Path.Combine(dir.Path, "c");
            if (!indexed)
            {
                ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), path, family,
                    new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = mtp });
            }
            if (mtp)
            {
                string with = Path.Combine(dir.Path, "mtp");
                GenerateMtp.Transform(path, with, Array.Empty<int>());
                path = with;
            }
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            var (ids, _) = ArchZooTests.Golden(family);
            using var host = new DecodeSession(Planner.Plan(container, "target", store), store);
            host.Prefill(new[] { ids[0] });
            var engine = host.DeviceEngine()!;
            engine.ExactPrefill = true;
            Assert.True(engine.KeepsRestarts);
            int[] Text(int from, int salt) => Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 50 + (i < from ? 0 : salt)) % ids.Length]).ToArray();
            int[] mine = Text(0, 0);
            // Reads to each stop in turn, then the rest and one step.
            float[] Rest(GpuSequence s, int[] text)
            {
                foreach (int stop in new[] { first, second, mark, length })
                {
                    if (s.Position < stop)
                    {
                        engine.Prefill(s, text.AsSpan(s.Position, stop - s.Position));
                    }
                }
                return engine.Step(new[] { s }, new[] { text[5] })[0];
            }
            float[] Straight(int[] text)
            {
                var s = engine.NewSequence();
                var logits = Rest(s, text);
                engine.Release(s);
                return logits;
            }

            var seq = engine.NewSequence();
            engine.Prefill(seq, mine.AsSpan(0, first));
            engine.KeepRestart(seq);
            engine.KeepRestart(seq);   // once is enough
            engine.Prefill(seq, mine.AsSpan(first, second - first));
            engine.KeepRestart(seq);
            engine.Prefill(seq, mine.AsSpan(second, mark - second));
            engine.Mark(seq);
            Assert.Equal(new[] { first, second }, seq.RestartPoints);
            Assert.Equal((-1, mark), (seq.EarlierMarkedAt, seq.MarkedAt));
            var expected = Straight(mine);
            Assert.Equal(expected, Rest(seq, mine));

            foreach (int at in new[] { second, first, second })
            {
                int[] other = Text(at, 3);
                var copy = engine.ForkAt(seq, at);
                Assert.Equal((at, at), (copy.Position, copy.MarkedAt));
                Assert.Equal(new[] { at }, copy.RestartPoints);
                Assert.Equal(Straight(other), Rest(copy, other));
                engine.Release(copy);
                Assert.Equal(new[] { first, second }, seq.RestartPoints);
                engine.Rewind(seq);
                Assert.Equal(mark, seq.Position);
                Assert.Equal(expected, Rest(seq, mine));
            }
            Assert.Throws<InvalidOperationException>(() => engine.ForkAt(seq, first + 1));

            // A copy keeps the rows before the point as they are, however many the new conversation wants exact.
            if (kv == "nvfp4")
            {
                foreach (int exact in new[] { 40, 700 })
                {
                    var few = engine.NewSequence();
                    engine.SetExactRows(few, exact);
                    engine.Prefill(few, mine.AsSpan(0, first));
                    engine.KeepRestart(few);
                    engine.Prefill(few, mine.AsSpan(first, second - first));
                    foreach (int want in new[] { 0, 40, 500, 900 })
                    {
                        var copy = engine.ForkAt(few, first, want);
                        Assert.Equal(exact < first ? exact : Math.Max(first, want), copy.ExactRows);
                        var whole = engine.NewSequence();
                        engine.SetExactRows(whole, copy.ExactRows);
                        Assert.Equal(Rest(whole, Text(first, 3)), Rest(copy, Text(first, 3)));
                        engine.Release(copy);
                        engine.Release(whole);
                    }
                    engine.Release(few);
                }
            }

            // Its memory is counted, and comes back.
            long with2 = engine.DeviceBytes(seq), points = engine.RestartBytes(seq);
            Assert.Equal(points, engine.DropRestarts(seq));
            Assert.Equal(with2 - points, engine.DeviceBytes(seq));
            Assert.Equal(family == "qwen3" ? 0 : 1, Math.Sign(points));
            Assert.Empty(seq.RestartPoints);
            engine.Rewind(seq);
            Assert.Equal(expected, Rest(seq, mine));

            // Points past where a sequence goes back to are gone.
            engine.Reset(seq);
            engine.Prefill(seq, mine.AsSpan(0, first));
            engine.Mark(seq);
            engine.KeepRestart(seq);
            engine.Prefill(seq, mine.AsSpan(first, second - first));
            engine.KeepRestart(seq);
            engine.Rewind(seq);
            Assert.Equal(new[] { first }, seq.RestartPoints);
            engine.Reset(seq);
            Assert.Empty(seq.RestartPoints);
            engine.Release(seq);
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
        }
    }

    private static string Words(int n, int salt) => string.Join(" ", Enumerable.Range(0, n).Select(i => $"item {i * 7 + salt} is here."));

    /// <summary>Where a prompt read by two servers stops for a point at 20,480, in chunks of 4,096 and shared from 16,384
    /// rows on: only where both sides are shared, and at the end of a whole chunk (0: it reads on).</summary>
    [Theory]
    [InlineData(0, 29_249, 0)]        // 8.8K would be left for one server
    [InlineData(0, 36_864, 0)]        // the last row is never shared: 12,288 rows would be
    [InlineData(0, 36_865, 20_480)]   // 16,384 are
    [InlineData(0, 42_823, 20_480)]
    [InlineData(2_963, 42_823, 23_443)]   // chunks from where the reading begins
    [InlineData(8_192, 60_000, 0)]    // too little before the point
    public void A_Shared_Read_Stops_Only_Where_Both_Sides_Are_Shared(int from, int to, int stop)
    {
        Assert.Equal(stop, BatchScheduler.SplitStopAt(from, to, 20_480, 4_096, 16_384));
    }

    [Theory]
    [InlineData("f32")]
    [InlineData("nvfp4")]
    public void A_Prompt_With_Its_Middle_Rewritten_Reads_On_From_A_Point(string kv)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TextGenerator.BatchingEnabled)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        var savedDisk = PrefixDisk.Defaults;
        var (at, room, gain) = (BatchScheduler.RestartAt, BatchScheduler.RestartRoom, BatchScheduler.RestartGain);
        using var model = new ServerClusterTests.ChatModel();
        GpuEngine.RequestedKvFormat = kv;
        PrefixDisk.Defaults = new PrefixDisk { Enabled = false };
        try
        {
            using var host = ModelHost.Load("lm", model.Lm);
            var g = host.Generator!;
            var p = new GenerationParams(8, 0f, 1f, 0, Array.Empty<string>());
            g.Generate(g.EncodePrompt([new ChatMessage("user", "hi")], false), p, null, CancellationToken.None);
            List<ChatMessage> Talk(int middle, int last) => [new("system", "Be brief."), new("user", Words(120, 1)),
                new("assistant", "It is noted."), new("user", Words(30, middle)), new("assistant", "Yes."), new("user", Words(30, last))];
            GenerationResult Ask(List<ChatMessage> talk, out int[] prompt) =>
                g.Generate(prompt = g.EncodePrompt(talk, false), p, null, CancellationToken.None);

            BatchScheduler.RestartAt = [512, 1024, 100_000];
            (BatchScheduler.RestartRoom, BatchScheduler.RestartGain) = (64, 64);
            Ask(Talk(3, 4), out var one);
            var changed = Ask(Talk(5, 6), out var two);
            int agrees = one.AsSpan().CommonPrefixLength(two);
            output.WriteLine($"{one.Length} then {two.Length} tokens, agreeing for {agrees}: {changed.CachedTokens} reused");
            Assert.True(agrees > 1024, $"the prompts agree for {agrees} tokens only");
            Assert.Equal(1024, changed.CachedTokens);
            // The first conversation is still kept whole.
            var again = Ask(Talk(3, 4), out _);
            Assert.True(again.CachedTokens > agrees, $"{again.CachedTokens} reused of the first conversation");
            BatchScheduler.PrefixReuse = false;
            Assert.Equal(Ask(Talk(5, 6), out _).Tokens, changed.Tokens);
            Assert.Equal(Ask(Talk(3, 4), out _).Tokens, again.Tokens);
            BatchScheduler.PrefixReuse = true;

            // The first message rewritten from its middle on, and longer: more of its rows would be exact in a new cache.
            List<ChatMessage> First(int n) => [new("system", "Be brief."), new("user", Words(100, 11) + " " + Words(n, 12)), new("assistant", "Yes."), new("user", Words(20, 13))];
            Ask(First(20), out var before);
            var longer = Ask(First(60).Select((m, i) => i == 1 ? m with { Content = m.Content + " more" } : m).ToList(), out var after);
            output.WriteLine($"{before.Length} then {after.Length} tokens, agreeing for {before.AsSpan().CommonPrefixLength(after)}: {longer.CachedTokens} reused");
            Assert.Equal(1024, longer.CachedTokens);

            // Switched off, the same change is read from the start.
            BatchScheduler.RestartAt = [];
            Ask(Talk(7, 8), out _);
            Assert.Equal(0, Ask(Talk(9, 10), out _).CachedTokens);
        }
        finally
        {
            BatchScheduler.PrefixReuse = true;
            (BatchScheduler.RestartAt, BatchScheduler.RestartRoom, BatchScheduler.RestartGain) = (at, room, gain);
            GpuEngine.RequestedKvFormat = saved;
            PrefixDisk.Defaults = savedDisk;
        }
    }
}
