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
/// Two marks on one sequence (before the newest message and after it): each rewinds to the logits it gave, a copy
/// taken at the earlier leaves the later as it was, and the scheduler reads each turn of a conversation on from the
/// end of the last one's prompt, whether or not another conversation opened with the same system prompt meanwhile.
/// </summary>
[Collection("gpu")]
public class EarlierMarkTests(ITestOutputHelper output)
{
    private static string Encode(TempDir dir, string family, bool mtp)
    {
        string plain = Path.Combine(dir.Path, "c"), withMtp = Path.Combine(dir.Path, "mtp");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), plain, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = mtp });
        if (mtp)
        {
            GenerateMtp.Transform(plain, withMtp, Array.Empty<int>());
        }
        return mtp ? withMtp : plain;
    }

    private static string Indexed(TempDir dir, string family, bool mtp)
    {
        string plain = IndexedFixture.Encode(dir, family: family, mtp: mtp), withMtp = Path.Combine(dir.Path, "mtp");
        if (mtp)
        {
            GenerateMtp.Transform(plain, withMtp, Array.Empty<int>());
        }
        return mtp ? withMtp : plain;
    }

    // The windowed family runs long enough for its caches to slide between the marks, and after them.
    [Theory]
    [InlineData("qwen3", false, "f32", 300, 600, 700)]
    [InlineData("qwen3_5-gdn", false, "f32", 300, 600, 700)]
    [InlineData("qwen3_5-gdn", true, "f32", 300, 600, 700)]
    [InlineData("qwen3_5-gdn", false, "nvfp4", 300, 600, 700)]
    [InlineData("gemma3_text", false, "f32", 1700, 1800, 1900)]
    [InlineData("gemma3_text", false, "nvfp4", 1700, 3000, 4300)]
    [InlineData("gemma3_text", false, "fp16", 1700, 3000, 3100)]
    public void Each_Mark_Rewinds_And_A_Fork_At_The_Earlier_Leaves_The_Later(string family, bool mtp, string kv, int early, int late, int length)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            output.WriteLine("skipped: no CUDA device");
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = kv;
        try
        {
            using var dir = new TempDir();
            using var container = Vindex3Container.Open(Encode(dir, family, mtp));
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var (ids, _) = ArchZooTests.Golden(family);
            int[] Text(int salt) => Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 50 + (i < early ? 0 : salt)) % ids.Length]).ToArray();
            int[] mine = Text(0), other = Text(3);
            using var host = new DecodeSession(plan, store);
            host.Prefill(new[] { ids[0] });
            var engine = host.DeviceEngine()!;
            engine.ExactPrefill = true;
            bool windowed = plan.Layers.Any(l => l.Attention?.Window is not null);
            void Same(float[] a, float[] b, string what) =>
                Assert.True(windowed ? a.Zip(b).All(p => Math.Abs(p.First - p.Second) < 1e-3) : a.AsSpan().SequenceEqual(b), what);
            float[] Rest(GpuSequence s, int[] text)
            {
                if (s.Position < late)
                {
                    engine.Prefill(s, text.AsSpan(s.Position, late - s.Position));
                }
                engine.Prefill(s, text.AsSpan(late));
                return engine.Step(new[] { s }, new[] { text[5] })[0];
            }

            var seq = engine.NewSequence();
            engine.Prefill(seq, mine.AsSpan(0, early));
            engine.Mark(seq);
            long one = engine.DeviceBytes(seq);
            engine.Prefill(seq, mine.AsSpan(early, late - early));
            engine.Mark(seq, keepEarlier: true);
            Assert.Equal((early, late), (seq.EarlierMarkedAt, seq.MarkedAt));
            var mineLogits = Rest(seq, mine);

            var straight = engine.NewSequence();
            engine.Prefill(straight, other.AsSpan(0, early));
            var otherLogits = Rest(straight, other);
            engine.Release(straight);
            Assert.False(mineLogits.AsSpan().SequenceEqual(otherLogits));

            engine.Rewind(seq);
            Assert.Equal(late, seq.Position);
            Same(mineLogits, Rest(seq, mine), "after a rewind to the later mark");

            // A copy at the earlier mark goes its own way; the sequence still has both.
            engine.Rewind(seq, earlier: true, keepLater: true);
            var fork = engine.Fork(seq);
            Assert.Equal((early, late), (seq.EarlierMarkedAt, seq.MarkedAt));
            Same(otherLogits, Rest(fork, other), "the fork");
            engine.Release(fork);
            engine.Rewind(seq);
            Same(mineLogits, Rest(seq, mine), "the later mark after a fork at the earlier");

            // Back to the earlier: the later is given up, and a new one can be kept beside it.
            engine.Rewind(seq, earlier: true);
            Assert.Equal((-1, early), (seq.EarlierMarkedAt, seq.MarkedAt));
            engine.Prefill(seq, other.AsSpan(early, late - early));
            engine.Mark(seq, keepEarlier: true);
            Same(otherLogits, Rest(seq, other), "after a rewind to the earlier mark");
            engine.Rewind(seq, earlier: true);
            Same(mineLogits, Rest(seq, mine), "the earlier mark a second time");
            engine.Reset(seq);
            Assert.Equal((-1, -1), (seq.EarlierMarkedAt, seq.MarkedAt));
            Assert.Throws<InvalidOperationException>(() => engine.Rewind(seq, earlier: true));
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
        }
    }

    /// <summary>A copy that stands behind another is taken on with the rows between them, and is then the same.</summary>
    [Theory]
    [InlineData("qwen3", false, "f32", 0)]
    [InlineData("qwen3_5-gdn", false, "fp16", 0)]
    [InlineData("qwen3_5-gdn", true, "f32", 0)]
    [InlineData("qwen3_5-gdn", true, "nvfp4", 0)]
    [InlineData("qwen3_5-gdn", true, "nvfp4", 100)]
    [InlineData("qwen3_5-gdn", true, "nvfp4", 450)]   // the exact rows end between the marks
    // With an indexer, the earlier mark inside one of its blocks: that block's key is among the rows sent.
    [InlineData("qwen3", false, "f32", 0, 302)]
    [InlineData("qwen3_5-gdn", false, "f32", 0, 303)]
    [InlineData("qwen3_5-gdn", false, "nvfp4", 100, 302)]
    [InlineData("qwen3_5-gdn", true, "nvfp4", 450, 301)]
    public void A_Copy_Behind_Is_Extended_In_Place(string family, bool mtp, string kv, int exact, int indexedAt = 0)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            output.WriteLine("skipped: no CUDA device");
            return;
        }
        const int late = 1200, length = 1300;
        int early = indexedAt > 0 ? indexedAt : 300;
        string saved = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = kv;
        try
        {
            using var dir = new TempDir();
            using var container = Vindex3Container.Open(indexedAt > 0 ? Indexed(dir, family, mtp) : Encode(dir, family, mtp));
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var (ids, _) = ArchZooTests.Golden(family);
            int[] text = Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 50) % ids.Length]).ToArray();
            using var host = new DecodeSession(plan, store);
            host.Prefill(new[] { ids[0] });
            var engine = host.DeviceEngine()!;
            engine.ExactPrefill = true;
            Assert.True(engine.ExtendsMarks);
            Assert.Equal(indexedAt > 0, plan.Layers.Any(l => l.Attention?.Indexer is not null));
            GpuSequence At(int position, int rows)
            {
                var s = engine.NewSequence();
                engine.SetExactRows(s, rows, f16: true);
                engine.Prefill(s, text.AsSpan(0, early));
                engine.Mark(s);
                if (position > early)
                {
                    engine.Prefill(s, text.AsSpan(early, position - early));
                    engine.Mark(s, keepEarlier: true);
                }
                return s;
            }
            float[] Rest(GpuSequence s)
            {
                engine.Prefill(s, text.AsSpan(s.Position));
                return engine.Step(new[] { s }, new[] { text[5] })[0];
            }
            static byte[] All(MemoryStream s) => s.ToArray();

            var ahead = At(late, exact);
            MemoryStream part = new(), whole = new();
            engine.SaveMark(ahead, part, from: early);
            engine.SaveMark(ahead, whole);
            Assert.Equal((early, 0), (GpuEngine.MarkFrom(part), GpuEngine.MarkFrom(whole)));
            output.WriteLine($"{part.Length} of {whole.Length} bytes");
            Assert.True(part.Length < whole.Length);
            Assert.Equal(whole.Length, engine.MarkBytes(ahead));
            var expected = Rest(ahead);

            var behind = At(early, exact);
            engine.ExtendMark(behind, part);
            Assert.Equal((early, late, late), (behind.EarlierMarkedAt, behind.MarkedAt, behind.Position));
            var again = new MemoryStream();
            engine.SaveMark(behind, again);
            if (kv != "nvfp4")   // whose rows have padding no one writes
            {
                Assert.Equal(All(whole), All(again));
            }
            Assert.Equal(expected, Rest(behind));
            engine.Rewind(behind);
            Assert.Equal(expected, Rest(behind));
            // And back at the mark it stood on.
            engine.Rewind(behind, earlier: true);
            Assert.Equal(early, behind.Position);
            Assert.Equal(expected, Restart(behind));
            float[] Restart(GpuSequence s)
            {
                engine.Prefill(s, text.AsSpan(early, late - early));
                return Rest(s);
            }

            // Cut short on the way, or for another place: refused, and the copy is as it was.
            engine.Rewind(behind);
            Assert.Throws<EndOfStreamException>(() => engine.ExtendMark(behind, new MemoryStream(All(part)[..(int)(part.Length * 2 / 3)])));
            Assert.Equal(early, behind.Position);
            Assert.Equal(expected, Restart(behind));
            Assert.Throws<InvalidOperationException>(() => engine.ExtendMark(behind, part));   // not at its mark
            var elsewhere = engine.NewSequence();
            engine.SetExactRows(elsewhere, exact, f16: true);
            engine.Prefill(elsewhere, text.AsSpan(0, early - 1));
            engine.Mark(elsewhere);
            Assert.Throws<InvalidDataException>(() => engine.ExtendMark(elsewhere, part));
            Assert.Throws<InvalidDataException>(() => engine.RestoreMark(part));
            if (kv == "nvfp4")
            {
                Assert.Throws<InvalidDataException>(() => engine.ExtendMark(At(early, exact + 37), part));
            }
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
        }
    }

    [Fact]
    public void The_Late_Mark_Is_After_The_Newest_Message()
    {
        const int turn = 9, result = 99, reply = 8;
        // system | user | notes | reply's turn
        Assert.Equal(8, PromptMark.Late([turn, 1, 2, turn, 3, 4, turn, 5, turn, 6], turn));
        // One turn: the mark is there already.
        Assert.Equal(0, PromptMark.Late([1, 2, 3, turn, 6], turn));
        Assert.Equal(0, PromptMark.Late([1, 2, 3], null));
        // The reply's turn opened by another token.
        Assert.Equal(5, PromptMark.Late([turn, 1, turn, 2, 3, reply, 6], turn, null, reply));
        // A call's result in the reply's own turn: all but the last token.
        Assert.Equal(7, PromptMark.Late([turn, 1, turn, 2, 99, 3, 99, 4], turn, result));
    }

    private static string Words(int n, int salt) => string.Join(" ", Enumerable.Range(0, n).Select(i => $"item {i * 7 + salt} is here."));

    [Fact]
    public void Each_Turn_Reads_On_From_The_End_Of_The_Last_Prompt()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TextGenerator.BatchingEnabled)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        var savedDisk = PrefixDisk.Defaults;
        using var model = new ServerClusterTests.ChatModel();
        GpuEngine.RequestedKvFormat = "f32";
        PrefixDisk.Defaults = new PrefixDisk { Enabled = false };
        try
        {
            using var host = ModelHost.Load("lm", model.Lm);
            var g = host.Generator!;
            g.Generate(g.EncodePrompt([new ChatMessage("user", "hi")], false), new GenerationParams(1, 0f, 1f, 0, []), null, CancellationToken.None);
            var p = new GenerationParams(8, 0f, 1f, 0, Array.Empty<string>());
            int start = g.EncodePrompt([new ChatMessage("user", "hi")], false)[0];

            GenerationResult Ask(List<ChatMessage> talk, out int[] prompt)
            {
                prompt = g.EncodePrompt(talk, false);
                return g.Generate(prompt, p, null, CancellationToken.None);
            }

            // A short system prompt, then one long enough to be worth copying.
            foreach (string system in new[] { "Be brief.", Words(60, 1) })
            {
                var talks = new[] { 2, 3 }.Select(s => new List<ChatMessage> { new("system", system), new("user", Words(70, s)) }).ToArray();
                var ends = new int[2];
                int block = 0;
                for (int turn = 0; turn < 3; turn++)
                {
                    for (int t = 0; t < 2; t++)
                    {
                        var r = Ask(talks[t], out var prompt);
                        output.WriteLine($"system {system.Length} chars, turn {turn}, talk {t}: {r.CachedTokens} of {prompt.Length} reused");
                        if (turn == 0)
                        {
                            block = Array.IndexOf(prompt, start, 1);
                            Assert.Equal(t == 1 && block >= BatchScheduler.MarkSpan ? block : 0, r.CachedTokens);
                        }
                        else
                        {
                            Assert.Equal(ends[t], r.CachedTokens);   // all of the last prompt, up to the reply's turn
                        }
                        ends[t] = Array.LastIndexOf(prompt, start);
                        // The same reply as when every token is read.
                        BatchScheduler.PrefixReuse = false;
                        try
                        {
                            Assert.Equal(g.Generate(prompt, p, null, CancellationToken.None).Tokens, r.Tokens);
                        }
                        finally
                        {
                            BatchScheduler.PrefixReuse = true;
                        }
                        talks[t].Add(new("assistant", "It is noted."));
                        talks[t].Add(new("user", Words(70, 10 * turn + t + 5)));
                    }
                }
            }

            // An agent that keeps its notes last: they move, and the prompt is read on from before them.
            var agent = new List<ChatMessage> { new("system", "Notes come last."), new("user", Words(70, 40)), new("user", Words(70, 41)) };
            Ask(agent, out var one);
            int notes = Array.LastIndexOf(one, start, Array.LastIndexOf(one, start) - 1);
            agent.InsertRange(2, [new("assistant", "Done."), new("user", Words(70, 42))]);
            Assert.Equal(notes, Ask(agent, out _).CachedTokens);
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
            PrefixDisk.Defaults = savedDisk;
        }
    }

    /// <summary>With <c>--kv-restart</c>, a conversation goes on after a restart without being read again: over an
    /// update, whose successor loads while the old process still has the model, and over a plain stop.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_Conversation_Outlives_A_Restart(bool update)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TextGenerator.BatchingEnabled)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        var savedDisk = PrefixDisk.Defaults;
        var savedPaging = (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled, KvPaging.Defaults);
        using var model = new ServerClusterTests.ChatModel();
        GpuEngine.RequestedKvFormat = "f32";
        PrefixDisk.Defaults = new PrefixDisk { Enabled = false };
        (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled, KvPaging.Defaults) = (null, false, true, new KvPaging());
        ModelHost? old = null, next = null;
        try
        {
            string folder = Path.Combine(model.Lm, "kv-cache");
            int Files() => Directory.Exists(folder) ? Directory.GetFiles(folder, "*.kvpage").Length : 0;
            var p = new GenerationParams(8, 0f, 1f, 0, Array.Empty<string>());
            GenerationResult Ask(ModelHost host, List<ChatMessage> talk) =>
                host.Generator!.Generate(host.Generator.EncodePrompt(talk, false), p, null, CancellationToken.None);

            var talk = new List<ChatMessage> { new("system", Words(120, 1)), new("user", Words(70, 2)) };
            old = ModelHost.Load("lm", model.Lm);
            Ask(old, talk);
            Assert.Equal(0, Files());   // nothing is written while it serves
            if (update)
            {
                Assert.Equal(1, old.SaveKept());
                Assert.Equal(1, Files());
                Assert.Equal(0, old.SaveKept());   // it is not kept here any more
            }
            else
            {
                old.Dispose();
                old = null;
                Assert.Equal(1, Files());
            }

            next = ModelHost.Load("lm", model.Lm);
            old?.Dispose();
            old = null;
            talk.Add(new("assistant", "It is noted."));
            talk.Add(new("user", Words(70, 9)));
            var after = Ask(next, talk);
            output.WriteLine($"{after.CachedTokens} tokens carried over");
            Assert.True(after.CachedTokens >= 512, $"{after.CachedTokens} tokens carried over");
            Assert.Equal(0, Files());   // taken: its file is gone
            BatchScheduler.PrefixReuse = false;
            try
            {
                Assert.Equal(Ask(next, talk).Tokens, after.Tokens);
            }
            finally
            {
                BatchScheduler.PrefixReuse = true;
            }
        }
        finally
        {
            old?.Dispose();
            next?.Dispose();
            GpuEngine.RequestedKvFormat = saved;
            PrefixDisk.Defaults = savedDisk;
            (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled, KvPaging.Defaults) = savedPaging;
        }
    }
}
