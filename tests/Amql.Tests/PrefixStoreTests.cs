using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The frequent-prefix store on its own: sightings counted, aged and bounded; nothing written before
/// the threshold's sighting; the count and byte caps with least-recently-used eviction weighted by
/// hits; what survives a restart; and files of another model, damaged or cut short, deleted and ignored.
/// </summary>
public class PrefixStoreTests
{
    private sealed class Clock
    {
        public DateTime Now = new(2026, 12, 1, 12, 0, 0, DateTimeKind.Utc);
    }

    private static PrefixStore Open(string dir, Clock clock, PrefixDisk? settings = null, string key = "model-a") =>
        new(dir, key, settings ?? new PrefixDisk(), clock: () => clock.Now, autosave: false);

    private static ChunkedBuffer State(int bytes, int seed)
    {
        var data = new byte[bytes];
        new Random(seed).NextBytes(data);
        var state = new ChunkedBuffer();
        state.Write(data);
        state.Position = 0;
        return state;
    }

    private static byte[] Bytes(ChunkedBuffer state)
    {
        var copy = new MemoryStream();
        state.View().CopyTo(copy);
        return copy.ToArray();
    }

    private static int[] Tokens(int n, int seed) => Enumerable.Range(0, n).Select(i => (i * 31 + seed) % 5000).ToArray();

    private static string[] Files(string dir) => Directory.GetFiles(dir, "*.prefix");

    private static void SeeTimes(PrefixStore store, string hash, int times)
    {
        for (int i = 0; i < times; i++)
        {
            store.Sight(hash);
        }
    }

    [Fact]
    public void Sightings_Are_Counted_Halved_Per_Idle_Day_And_Forgotten_After_A_Week()
    {
        using var dir = new TempDir();
        var clock = new Clock();
        using (var store = Open(dir.Path, clock))
        {
            string h = store.HashOf(Tokens(10, 1));
            Assert.Equal(1, store.Sight(h));
            Assert.Equal(2, store.Sight(h));
            store.Sight(h);
            Assert.Equal(4, store.Sight(h));
            clock.Now += TimeSpan.FromHours(23);
            Assert.Equal(4, store.Sightings(h));
            clock.Now += TimeSpan.FromHours(2);   // a day and an hour since the last
            Assert.Equal(2, store.Sightings(h));
            Assert.Equal(3, store.Sight(h));
            store.Save();
        }
        // The counts survive a restart, and are forgotten once unseen past the week.
        using (var again = Open(dir.Path, clock))
        {
            Assert.Equal(3, again.Sightings(again.HashOf(Tokens(10, 1))));
        }
        clock.Now += TimeSpan.FromDays(8);
        using (var later = Open(dir.Path, clock))
        {
            Assert.Equal(0, later.Sightings(later.HashOf(Tokens(10, 1))));
        }
    }

    [Fact]
    public void The_Sighting_Table_Is_Bounded_And_Forgets_The_Least_Seen()
    {
        using var dir = new TempDir();
        var clock = new Clock();
        using var store = Open(dir.Path, clock, new PrefixDisk { MaxSightings = 3 });
        var hashes = Enumerable.Range(0, 4).Select(i => store.HashOf(Tokens(5, i))).ToArray();
        SeeTimes(store, hashes[0], 3);
        SeeTimes(store, hashes[1], 1);
        SeeTimes(store, hashes[2], 2);
        store.Sight(hashes[3]);
        Assert.Equal(0, store.Sightings(hashes[1]));
        Assert.Equal(3, store.Sightings(hashes[0]));
        Assert.Equal(2, store.Sightings(hashes[2]));
        Assert.Equal(1, store.Sightings(hashes[3]));
    }

    [Fact]
    public void Nothing_Is_Written_Before_The_Thresholds_Sighting()
    {
        using var dir = new TempDir();
        var clock = new Clock();
        using var store = Open(dir.Path, clock);
        var tokens = Tokens(2000, 7);
        string h = store.HashOf(tokens);
        for (int seen = 1; seen < 3; seen++)
        {
            store.Sight(h);
            Assert.False(store.Wants(h));
            Assert.False(store.Put(h, tokens, State(1000, 1)));
            store.Flush();
            Assert.Empty(Files(dir.Path));
        }
        store.Sight(h);
        Assert.True(store.Wants(h));
        var state = State(100_000, 2);
        Assert.True(store.Put(h, tokens, state));
        Assert.False(store.Wants(h));
        Assert.False(store.Put(h, tokens, state));   // once
        store.Flush();
        Assert.Single(Files(dir.Path));
        Assert.Equal(Bytes(state), Bytes(store.Read(h, tokens)!));
        Assert.Null(store.Read(h, Tokens(2000, 8)));   // the same name for other tokens is never served
    }

    [Fact]
    public void Past_The_Count_Or_The_Budget_The_Least_Recently_Used_Goes_Weighted_By_Hits()
    {
        using var dir = new TempDir();
        var clock = new Clock();
        using var store = Open(dir.Path, clock, new PrefixDisk { MaxCount = 2, Threshold = 1 });
        string Put(int seed, int bytes = 10_000)
        {
            var tokens = Tokens(100, seed);
            string h = store.HashOf(tokens);
            store.Sight(h);
            Assert.True(store.Put(h, tokens, State(bytes, seed)));
            store.Flush();
            clock.Now += TimeSpan.FromMinutes(10);
            return h;
        }
        string a = Put(1), b = Put(2);
        // a is older than b but has been used: each hit is worth an hour.
        Assert.NotNull(store.Read(a, Tokens(100, 1)));
        clock.Now += TimeSpan.FromMinutes(1);
        string c = Put(3);
        Assert.True(store.Has(a));
        Assert.False(store.Has(b));
        Assert.True(store.Has(c));
        Assert.Equal(2, Files(dir.Path).Length);

        // A byte budget: one too large alone is refused; a new one that fits pushes out the lowest score.
        using var dir2 = new TempDir();
        using var small = Open(dir2.Path, clock, new PrefixDisk { MaxCount = 8, Threshold = 1, BudgetBytes = 50_000 });
        var big = Tokens(10, 9);
        string hb = small.HashOf(big);
        small.Sight(hb);
        Assert.False(small.Put(hb, big, State(60_000, 9)));
        var tokens = Enumerable.Range(0, 3).Select(i => Tokens(10, 20 + i)).ToArray();
        foreach (var t in tokens)
        {
            string h = small.HashOf(t);
            small.Sight(h);
            Assert.True(small.Put(h, t, State(20_000, t[0])));
            small.Flush();
            clock.Now += TimeSpan.FromMinutes(1);
        }
        Assert.False(small.Has(small.HashOf(tokens[0])));
        Assert.True(small.Has(small.HashOf(tokens[2])));
        Assert.True(small.Bytes <= 50_000);
    }

    [Fact]
    public void Stored_Prefixes_Survive_A_Restart_And_Another_Models_Are_Deleted()
    {
        using var dir = new TempDir();
        var clock = new Clock();
        var tokens = Tokens(1500, 3);
        var state = State(300_000, 3);
        string h;
        using (var store = Open(dir.Path, clock, new PrefixDisk { Threshold = 2 }))
        {
            h = store.HashOf(tokens);
            SeeTimes(store, h, 2);
            Assert.True(store.Put(h, tokens, state));
        }
        using (var again = Open(dir.Path, clock, new PrefixDisk { Threshold = 2 }))
        {
            Assert.True(again.Has(h));
            Assert.Equal(2, again.Sightings(h));
            Assert.Equal(Bytes(state), Bytes(again.Read(h, tokens)!));
        }
        // Another key (another container, engine geometry, adapters or KV settings): deleted at load.
        using (var other = Open(dir.Path, clock, key: "model-b"))
        {
            Assert.Equal(0, other.Count);
            Assert.Empty(Files(dir.Path));
            Assert.Equal(0, other.Sightings(h));
        }
    }

    [Fact]
    public void A_Damaged_Or_Truncated_File_Is_Deleted_And_Ignored()
    {
        using var dir = new TempDir();
        var clock = new Clock();
        var tokens = Tokens(1200, 4);
        string h;
        using (var store = Open(dir.Path, clock, new PrefixDisk { Threshold = 1 }))
        {
            h = store.HashOf(tokens);
            store.Sight(h);
            Assert.True(store.Put(h, tokens, State(200_000, 4)));
        }
        string file = Assert.Single(Files(dir.Path));
        // A byte flipped in the payload: the checksum catches it on reading.
        using (var fs = new FileStream(file, FileMode.Open, FileAccess.ReadWrite))
        {
            fs.Position = fs.Length - 1000;
            int b = fs.ReadByte();
            fs.Position -= 1;
            fs.WriteByte((byte)(b ^ 0x10));
        }
        using (var store = Open(dir.Path, clock, new PrefixDisk { Threshold = 1 }))
        {
            Assert.True(store.Has(h));
            Assert.Null(store.Read(h, tokens));
            Assert.False(store.Has(h));
            Assert.Empty(Files(dir.Path));
            store.Sight(h);
            Assert.True(store.Put(h, tokens, State(200_000, 4)));
        }
        // Cut short, a header altered, or not a prefix at all: deleted at load.
        file = Assert.Single(Files(dir.Path));
        using (var fs = new FileStream(file, FileMode.Open, FileAccess.ReadWrite))
        {
            fs.SetLength(fs.Length - 5);
        }
        File.WriteAllText(Path.Combine(dir.Path, "junk.prefix"), "not a prefix");
        File.WriteAllText(Path.Combine(dir.Path, "index.json"), "{ not json");
        using (var store = Open(dir.Path, clock, new PrefixDisk { Threshold = 1 }))
        {
            Assert.Equal(0, store.Count);
            Assert.Empty(Files(dir.Path));
        }
    }

    [Fact]
    public void The_Checksum_Is_The_Same_However_The_Bytes_Are_Cut()
    {
        var data = new byte[100_003];
        new Random(5).NextBytes(data);
        var whole = new Checksum();
        whole.Append(data);
        foreach (int piece in new[] { 1, 7, 31, 32, 33, 4096, 65_537 })
        {
            var cut = new Checksum();
            for (int at = 0; at < data.Length; at += piece)
            {
                cut.Append(data.AsSpan(at, Math.Min(piece, data.Length - at)));
            }
            Assert.Equal(whole.Value, cut.Value);
        }
        data[50_000] ^= 1;
        var changed = new Checksum();
        changed.Append(data);
        Assert.NotEqual(whole.Value, changed.Value);
        var shorter = new Checksum();
        shorter.Append(data.AsSpan(0, data.Length - 1));
        Assert.NotEqual(whole.Value, shorter.Value);
    }

    [Fact]
    public void The_Boundary_Is_The_First_User_Turn()
    {
        const int start = 1, user = 2, system = 3;
        int[] prompt = [start, system, 10, 11, 12, 99, start, user, 20, 21, 99, start, 4];
        Assert.Equal(6, PrefixBoundary.At(prompt, start, user));
        Assert.Equal(0, PrefixBoundary.At(prompt, null, user));
        Assert.Equal(0, PrefixBoundary.At([start, system, 10], start, user));
    }
}

/// <summary>
/// A system block's state stored and restored is the prompt's own: restoring it and reading the rest
/// gives the logits a fresh prefill of the whole prompt gives (to f32 rounding: the prompt is read in
/// two pieces), and the same greedy tokens after it, on softmax attention, a Gated DeltaNet hybrid and
/// the multi-stream gated residual with n-gram histories; with an NVFP4 cache, under the later prompt's
/// own exact rows. And the server's whole flow across a restart. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class PrefixRestoreTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static void AssertClose(float[] actual, float[] expected, string where, double tolerance = 2e-3)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(1.0, expected.Max(Math.Abs));
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
        }
        Assert.True(worst <= tolerance * scale, $"{where}: largest difference {worst:G4} against a peak of {scale:G4}");
    }

    [Theory]
    [InlineData("qwen3", "f32")]
    [InlineData("qwen3_5-gdn", "fp16")]
    [InlineData("qwen4_exp-gdn-tiny", "fp16")]
    [InlineData("qwen4_exp-gdn-tiny", "nvfp4")]
    [InlineData("qwen3_5-gdn", "nvfp4")]
    public void A_Restored_System_Block_Continues_As_A_Fresh_Prefill_Of_The_Whole_Prompt(string family, string kv)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            output.WriteLine("skipped: no CUDA device");
            return;
        }
        string savedFormat = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = kv;
        try
        {
            using var dir = new TempDir();
            string containerDir = Path.Combine(dir.Path, "c");
            ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            using var container = Vindex3Container.Open(containerDir);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var (ids, _) = ArchZooTests.Golden(family);
            // The block past a 512-row chunk and the chunked recurrence's 256-row threshold.
            const int boundary = 600, length = 900;
            var prompt = Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 13) % ids.Length]).ToArray();
            // A later prompt shares the block and goes on otherwise: its own exact rows reach further.
            var later = prompt.Take(boundary).Concat(Enumerable.Range(0, 250).Select(i => ids[(i * 3 + 1) % ids.Length])).ToArray();

            using var host = new DecodeSession(plan, store);
            host.Prefill(new[] { ids[0] });
            var engine = host.DeviceEngine()!;
            engine.ExactPrefill = true;

            (float[] Logits, int[] Greedy, List<float[]> Steps) Continue(GpuSequence seq, float[] logits)
            {
                var greedy = new List<int>();
                var steps = new List<float[]>();
                for (int i = 0; i < 6; i++)
                {
                    int next = Sampler.ArgMax(logits);
                    greedy.Add(next);
                    logits = engine.Step(new[] { seq }, new[] { next })[0];
                    steps.Add(logits);
                }
                return (logits, greedy.ToArray(), steps);
            }

            // The block's state, saved by an earlier prompt whose exact rows stop at its own first message.
            var first = engine.NewSequence();
            engine.SetExactRows(first, boundary + 40, true);
            engine.Prefill(first, prompt.AsSpan(0, boundary));
            engine.Mark(first);
            var saved = new ChunkedBuffer();
            engine.SaveMark(first, saved);
            engine.Release(first);

            foreach (var (whole, exact) in new[] { (prompt, boundary + 40), (later, boundary + 120) })
            {
                var fresh = engine.NewSequence();
                engine.SetExactRows(fresh, exact, true);
                var freshLogits = engine.Prefill(fresh, whole);
                var a = Continue(fresh, freshLogits);
                engine.Release(fresh);

                saved.Position = 0;
                var restored = engine.RestoreMark(saved.View(), exact);
                Assert.Equal(boundary, restored.Position);
                Assert.Equal(boundary, restored.MarkedAt);
                var restoredLogits = engine.Prefill(restored, whole.AsSpan(boundary));
                AssertClose(restoredLogits, freshLogits, $"{family} kv {kv}, {whole.Length} tokens, after the prompt");
                var b = Continue(restored, restoredLogits);
                Assert.Equal(a.Greedy, b.Greedy);
                for (int i = 0; i < a.Steps.Count; i++)
                {
                    AssertClose(b.Steps[i], a.Steps[i], $"{family} kv {kv}, step {i}");
                }
                engine.Release(restored);
            }

            // With an NVFP4 cache, exact rows that would lay the saved rows out otherwise are refused.
            if (kv == "nvfp4")
            {
                Assert.Throws<InvalidDataException>(() => engine.RestoreMark(saved.View(), boundary / 2));
            }
        }
        finally
        {
            GpuEngine.RequestedKvFormat = savedFormat;
        }
    }

    /// <summary>The server's flow: a long system block, three conversations that open with it (nothing on
    /// disk before the third), the state written at the third; the model loaded again (a restart) restores
    /// it for a fourth conversation instead of prefilling it, with the same reply the first load gave.</summary>
    [Fact]
    public void The_Server_Stores_A_Frequent_System_Block_And_Restores_It_After_A_Restart()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !TextGenerator.BatchingEnabled)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
            return;
        }
        string savedFormat = GpuEngine.RequestedKvFormat;
        var savedSettings = PrefixDisk.Defaults;
        using var model = new ServerClusterTests.ChatModel();
        using var dir = new TempDir();
        GpuEngine.RequestedKvFormat = "f32";
        PrefixDisk.Defaults = new PrefixDisk { Enabled = true, Root = dir.Path, MinTokens = 64, Threshold = 3 };
        try
        {
            string system = string.Join(" ", Enumerable.Range(0, 60).Select(i => $"Rule {i}: answer briefly and cite the section."));
            var questions = new[] { "What is two plus two?", "Name a colour.", "Tell me a story.", "Where is the river?" };
            string folder = Path.Combine(dir.Path, "lm");
            string[] Stored() => Directory.Exists(folder) ? Directory.GetFiles(folder, "*.prefix") : [];
            var p = new GenerationParams(8, 0f, 1f, 0, Array.Empty<string>());

            IReadOnlyList<int> fourth;
            using (var host = ModelHost.Load("lm", model.Lm))
            {
                var g = host.Generator!;
                var batch = g.Batch!;
                Assert.NotNull(batch.Prefixes);
                int[] Prompt(string q) => g.EncodePrompt([new ChatMessage("system", system), new ChatMessage("user", q)], false);
                for (int i = 0; i < 2; i++)
                {
                    g.Generate(Prompt(questions[i]), p, null, CancellationToken.None);
                    batch.Prefixes!.Flush();
                    Assert.Empty(Stored());   // seen once, then twice: nothing written
                }
                g.Generate(Prompt(questions[2]), p, null, CancellationToken.None);
                batch.Prefixes!.Flush();
                Assert.Single(Stored());
                Assert.Equal(1, batch.PrefixSaved);
                fourth = g.Generate(Prompt(questions[3]), p, null, CancellationToken.None).Tokens;
                Assert.Equal(0, batch.PrefixRestoredTokens);   // kept in GPU memory: nothing read from disk
            }

            // A restart: the store and its counts come back, and the fourth conversation restores the block.
            using (var host = ModelHost.Load("lm", model.Lm))
            {
                var g = host.Generator!;
                var batch = g.Batch!;
                Assert.Equal(1, batch.Prefixes!.Count);
                var prompt = g.EncodePrompt([new ChatMessage("system", system), new ChatMessage("user", questions[3])], false);
                var result = g.Generate(prompt, p, null, CancellationToken.None);
                Assert.True(batch.PrefixRestoredTokens > 0, "the block was not restored from disk");
                Assert.Equal(batch.PrefixRestoredTokens, result.CachedTokens);
                Assert.Equal(fourth, result.Tokens);

                // Cleared through the store: nothing left on disk.
                Assert.Equal(1, batch.Prefixes.Clear());
                Assert.Empty(Stored());
            }
        }
        finally
        {
            PrefixDisk.Defaults = savedSettings;
            GpuEngine.RequestedKvFormat = savedFormat;
        }
    }
}
