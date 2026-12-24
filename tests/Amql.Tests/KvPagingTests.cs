using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Paging prompt state out of GPU memory and back: a sequence restored from
/// what <see cref="GpuEngine.SaveMark"/> wrote carries on bit for bit as the
/// sequence that was saved (softmax attention, a Gated DeltaNet hybrid, and
/// with an MTP drafter); and the disk store keeps each model's states under
/// its fingerprint, oldest out first past the budget, gone after the expiry.
/// The engine tests skip without a CUDA device.
/// </summary>
[Collection("gpu")]
public class KvPagingTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static string Encode(TempDir dir, string family, bool mtp)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = mtp });
        if (!mtp)
        {
            return containerDir;
        }
        string withMtp = Path.Combine(dir.Path, "mtp");
        GenerateMtp.Transform(containerDir, withMtp, Array.Empty<int>());
        return withMtp;
    }

    [Theory]
    [InlineData("qwen3", false)]
    [InlineData("qwen3_5-gdn", false)]
    [InlineData("qwen3_5-gdn", true)]
    [InlineData("gemma3_text", false)]
    [InlineData("gemma4-moe", false)]
    public void A_Restored_Mark_Carries_On_As_The_Saved_Sequence(string family, bool mtp)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, family, mtp));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = ArchZooTests.Golden(family);
        // Past a 512-row chunk and the chunked recurrence's 256-row threshold.
        var prompt = Enumerable.Range(0, 700).Select(i => ids[i % ids.Length]).ToArray();
        const int mark = 600;

        using var host = new DecodeSession(plan, store);
        host.Prefill(new[] { ids[0] });
        var engine = host.DeviceEngine()!;
        engine.ExactPrefill = true;
        Assert.Equal(mtp, engine.HasDrafter);

        float[][] Steps(GpuSequence seq, float[] from, int n)
        {
            var all = new List<float[]>();
            for (int i = 0; i < n; i++)
            {
                from = engine.Step(new[] { seq }, new[] { Sampler.ArgMax(from) })[0];
                all.Add(from);
            }
            return all.ToArray();
        }

        var saved = engine.NewSequence();
        engine.Prefill(saved, prompt.AsSpan(0, mark));
        engine.Mark(saved);
        var first = engine.Prefill(saved, prompt.AsSpan(mark));
        var firstSteps = Steps(saved, first, 6);
        int[]? firstDrafts = mtp ? engine.Draft(saved, Sampler.ArgMax(firstSteps[^1]), 3) : null;

        var state = new ChunkedBuffer();
        engine.SaveMark(saved, state);
        Assert.Equal(engine.MarkBytes(saved), state.Length);
        engine.Release(saved);

        state.Position = 0;
        var restored = engine.RestoreMark(state);
        Assert.Equal(mark, restored.Position);
        Assert.Equal(mark, restored.MarkedAt);
        // A windowed cache comes back with its first row at another position, so a
        // step's attention sums its slices in other groups: equal to f32 rounding.
        bool windowed = plan.Layers.Any(l => l.Attention?.Window is not null);
        void Same(float[] a, float[] b)
        {
            if (windowed)
            {
                Assert.True(a.Zip(b).All(p => Math.Abs(p.First - p.Second) < 1e-3));
                return;
            }
            Assert.Equal(a, b);
        }
        var again = engine.Prefill(restored, prompt.AsSpan(mark));
        Same(first, again);
        var againSteps = Steps(restored, again, 6);
        for (int i = 0; i < firstSteps.Length; i++)
        {
            Same(firstSteps[i], againSteps[i]);
        }
        if (firstDrafts is not null)
        {
            Assert.Equal(firstDrafts, engine.Draft(restored, Sampler.ArgMax(againSteps[^1]), 3));
        }

        // The restored sequence keeps its mark: it rewinds there as the saved one would.
        engine.Rewind(restored);
        Same(first, engine.Prefill(restored, prompt.AsSpan(mark)));
        Assert.True(engine.DeviceBytes(restored) > engine.MarkBytes(restored) / 2);
        engine.Release(restored);
    }

    /// <summary>A windowed layer's cache stops growing and slides. A sequence that has
    /// slid before its mark, and again after it, rewinds and comes back from disk to
    /// the same logits (to rounding: see above), agrees with the managed path, and holds no more
    /// than the window needs.</summary>
    [Theory]
    [InlineData("fp16")]
    [InlineData("nvfp4")]
    [InlineData("f32")]
    public void A_Windowed_Cache_Slides_Past_A_Mark_And_Back(string kv)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = kv;
        try
        {
            using var dir = new TempDir();
            using var container = Vindex3Container.Open(Encode(dir, "gemma3_text", mtp: false));
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var (ids, _) = ArchZooTests.Golden("gemma3_text");
            var prompt = Enumerable.Range(0, 3000).Select(i => ids[(i * 7 + i / 50) % ids.Length]).ToArray();
            const int mark = 1700;
            using var host = new DecodeSession(plan, store);
            host.Prefill(new[] { ids[0] });
            var engine = host.DeviceEngine()!;
            engine.ExactPrefill = true;

            var seq = engine.NewSequence();
            engine.Prefill(seq, prompt.AsSpan(0, mark));
            engine.Mark(seq);
            var first = engine.Prefill(seq, prompt.AsSpan(mark));
            var step = engine.Step(new[] { seq }, new[] { prompt[5] })[0];
            var state = new ChunkedBuffer();
            engine.SaveMark(seq, state);
            Assert.Equal(engine.MarkBytes(seq), state.Length);
            engine.Rewind(seq);
            void Close(float[] a, float[] b) => Assert.True(a.Zip(b).All(p => Math.Abs(p.First - p.Second) < 1e-3));
            Close(first, engine.Prefill(seq, prompt.AsSpan(mark)));
            Close(step, engine.Step(new[] { seq }, new[] { prompt[5] })[0]);

            state.Position = 0;
            var restored = engine.RestoreMark(state);
            Close(first, engine.Prefill(restored, prompt.AsSpan(mark)));
            Close(step, engine.Step(new[] { restored }, new[] { prompt[5] })[0]);

            if (kv == "f32")
            {
                using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
                var expected = cpu.Prefill(prompt).FirstRow().ToArray();
                Assert.True(expected.Zip(first).All(p => Math.Abs(p.First - p.Second) < 1e-3));
            }
            // Three of the four layers are windowed: far less than 3,000 rows of each.
            long row = 2L * Enumerable.Range(0, plan.Layers.Count).Sum(i => engine.KvRowBytes(i));
            Assert.True(engine.DeviceBytes(seq) < row * 4096 * 0.6, $"{engine.DeviceBytes(seq)} bytes held");
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
        }
    }

    private static ChunkedBuffer Bytes(int n, byte fill)
    {
        var b = new ChunkedBuffer();
        b.Write(Enumerable.Repeat(fill, n).ToArray());
        b.Position = 0;
        return b;
    }

    private static byte[] All(ChunkedBuffer b)
    {
        var ms = new MemoryStream();
        b.CopyTo(ms);
        return ms.ToArray();
    }

    private static void Settle(KvPageStore store) => store.Dispose();

    [Fact]
    public void The_Store_Gives_Back_The_Longest_State_The_Prompt_Starts_With()
    {
        using var dir = new TempDir();
        var store = new KvPageStore(dir.Path, "fp", 1L << 30, 0);
        Assert.True(store.Put([1, 2, 3], Bytes(1000, 7), DateTime.UtcNow));
        Assert.True(store.Put([1, 2, 3, 4, 5], Bytes(2000, 9), DateTime.UtcNow));
        Settle(store);
        Assert.Equal(2, Directory.GetFiles(dir.Path, "*.kvpage").Length);

        // A restart finds them; a prompt that only reaches the shorter takes that one.
        store = new KvPageStore(dir.Path, "fp", 1L << 30, 0);
        Assert.Equal(2, store.Count);
        Assert.Null(store.Take([1, 2, 3]));            // must go past the saved tokens
        Assert.Null(store.Take([9, 2, 3, 4, 5, 6]));
        var hit = store.Take([1, 2, 3, 4, 5, 6]);
        Assert.Equal(5, hit!.Value.Mark);
        Assert.Equal(Enumerable.Repeat((byte)9, 2000), All(hit.Value.State));
        var other = store.Take([1, 2, 3, 4, 9]);
        Assert.Equal(3, other!.Value.Mark);
        Assert.Equal(0, store.Count);
        Settle(store);
        Assert.Empty(Directory.GetFiles(dir.Path, "*.kvpage"));
    }

    [Fact]
    public void A_State_Being_Written_Can_Be_Taken()
    {
        using var dir = new TempDir();
        using var store = new KvPageStore(dir.Path, "fp", 1L << 30, 0);
        store.Put([1, 2, 3], Bytes(40 << 20, 5), DateTime.UtcNow);
        var hit = store.Take([1, 2, 3, 4]);
        Assert.Equal(40 << 20, hit!.Value.State.Length);
        Assert.All(All(hit.Value.State), b => Assert.Equal(5, b));
    }

    [Fact]
    public void Past_The_Budget_The_Oldest_Goes_And_One_Too_Big_Is_Refused()
    {
        using var dir = new TempDir();
        var store = new KvPageStore(dir.Path, "fp", 5000, 0);
        var t = DateTime.UtcNow;
        Assert.True(store.Put([1], Bytes(2000, 1), t.AddSeconds(-30)));
        Assert.True(store.Put([2], Bytes(2000, 2), t.AddSeconds(-20)));
        Assert.True(store.Put([3], Bytes(2000, 3), t.AddSeconds(-10)));
        Assert.False(store.Put([4], Bytes(6000, 4), t));
        Assert.Equal(2, store.Count);
        Assert.Null(store.Take([1, 0]));
        Assert.NotNull(store.Take([2, 0]));
        Assert.NotNull(store.Take([3, 0]));
        Settle(store);
        Assert.Empty(Directory.GetFiles(dir.Path, "*.kvpage"));
    }

    [Fact]
    public void Expired_States_And_Other_Models_States_Are_Deleted()
    {
        using var dir = new TempDir();
        var store = new KvPageStore(dir.Path, "fp", 1L << 30, 60);
        store.Put([1, 2], Bytes(100, 1), DateTime.UtcNow.AddSeconds(-120));
        store.Put([3, 4], Bytes(100, 1), DateTime.UtcNow);
        Settle(store);
        Assert.Equal(2, Directory.GetFiles(dir.Path, "*.kvpage").Length);

        store = new KvPageStore(dir.Path, "fp", 1L << 30, 60);   // the expired one goes at load
        Assert.Equal(1, store.Count);
        store.Sweep(DateTime.UtcNow.AddSeconds(120));
        Assert.Equal(0, store.Count);
        Settle(store);

        store = new KvPageStore(dir.Path, "fp", 1L << 30, 0);
        store.Put([5, 6], Bytes(100, 1), DateTime.UtcNow);
        Settle(store);
        store = new KvPageStore(dir.Path, "another model", 1L << 30, 0);
        Assert.Equal(0, store.Count);
        Settle(store);
        Assert.Empty(Directory.GetFiles(dir.Path, "*.kvpage"));
    }

    [Fact]
    public void Each_Model_Pages_To_Its_Own_Folder()
    {
        var saved = (KvPaging.DiskRoot, KvPaging.DiskEnabled);
        try
        {
            KvPaging.DiskRoot = null;
            KvPaging.DiskEnabled = false;
            Assert.Null(KvPaging.For("a", "/models/a", null).DiskDir);
            Assert.Equal(Path.GetFullPath("/elsewhere/a"), KvPaging.For("a", "/models/a", "/elsewhere/a").DiskDir);
            KvPaging.DiskEnabled = true;
            Assert.Equal(Path.GetFullPath("/models/a/kv-cache"), KvPaging.For("a", "/models/a", null).DiskDir);
            KvPaging.DiskRoot = "/kv";
            Assert.Equal(Path.GetFullPath("/kv/b"), KvPaging.For("b", "/models/b", null).DiskDir);
        }
        finally
        {
            (KvPaging.DiskRoot, KvPaging.DiskEnabled) = saved;
        }
    }

    [Fact]
    public void Kept_For_Restarts_Only_Writes_When_The_Model_Closes()
    {
        var saved = (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled);
        try
        {
            (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled) = (null, false, true);
            var restart = KvPaging.For("a", "/models/a", null);
            Assert.Equal(Path.GetFullPath("/models/a/kv-cache"), restart.DiskDir);
            Assert.True(restart.RestartOnly);
            Assert.False(restart.Pages(closing: false));
            Assert.True(restart.Pages(closing: true));
            Assert.Equal(16L << 30, restart.DiskBudget);
            Assert.Equal(5, (restart with { DiskBudgetBytes = 5 }).DiskBudget);
            // A disk tier writes at any time, whatever the restart setting says.
            Assert.False(KvPaging.For("a", "/models/a", "/own").RestartOnly);
            KvPaging.DiskEnabled = true;
            var tier = KvPaging.For("a", "/models/a", null);
            Assert.True(tier.Pages(closing: false));
            Assert.Equal(1L << 30, tier.DiskBudget);
            (KvPaging.DiskEnabled, KvPaging.RestartEnabled) = (false, false);
            Assert.False(KvPaging.For("a", "/models/a", null).Pages(closing: true));
        }
        finally
        {
            (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled) = saved;
        }
    }

    /// <summary>A state is only good under the LoRAs that were in the weights when it was made.</summary>
    [Fact]
    public void A_State_Names_The_Loras_It_Was_Made_Under()
    {
        using var dir = new TempDir();
        string a = Directory.CreateDirectory(Path.Combine(dir.Path, "a")).FullName, b = Directory.CreateDirectory(Path.Combine(dir.Path, "b")).FullName;
        File.WriteAllText(Path.Combine(a, "w"), "1");
        File.WriteAllText(Path.Combine(b, "w"), "22");
        Assert.Equal("", ModelHost.LoraKey(null));
        Assert.Equal("", ModelHost.LoraKey([]));
        string one = ModelHost.LoraKey([new LoraSpec(a, 1f)]);
        Assert.Equal(one, ModelHost.LoraKey([new LoraSpec(a, 1f)]));
        Assert.NotEqual(one, ModelHost.LoraKey([new LoraSpec(a, 0.5f)]));
        Assert.NotEqual(one, ModelHost.LoraKey([new LoraSpec(b, 1f)]));
        Assert.NotEqual(ModelHost.LoraKey([new LoraSpec(a, 1f), new LoraSpec(b, 1f)]), one);
    }

    /// <summary>The reserve is for replies that are running: with none, a kept conversation that fills the
    /// device stays for its next turn instead of being read again from its first token.</summary>
    [Fact]
    public void A_Kept_Sequence_With_No_Disk_To_Go_To_Stays_For_The_Expiry_Time()
    {
        var unset = new KvPaging();
        Assert.Equal(300, unset.IdleFor(disk: true));
        Assert.Equal(unset.ExpireSeconds, unset.IdleFor(disk: false));
        Assert.Equal(1800, unset.IdleFor(disk: false));
        // An idle time that was asked for is the idle time, disk or not; 0 is never.
        Assert.Equal(60, (unset with { IdleSeconds = 60 }).IdleFor(disk: false));
        Assert.Equal(60, (unset with { IdleSeconds = 60 }).IdleFor(disk: true));
        Assert.Equal(0, (unset with { IdleSeconds = 0 }).IdleFor(disk: false));
        // On disk it does not outlive its expiry, so it does not wait in memory longer than that either.
        Assert.Equal(120, (unset with { ExpireSeconds = 120 }).IdleFor(disk: true));
        Assert.Equal(0, (unset with { ExpireSeconds = 0 }).IdleFor(disk: false));
    }

    /// <summary>Where a limit pushes kept sequences out anyway, the idle time alone does not: only once memory runs
    /// short, unless a time was asked for or there is a disk for them to go to.</summary>
    [Fact]
    public void An_Idle_Sequence_Stays_Until_Memory_Runs_Short_Where_A_Limit_Holds()
    {
        const long GiB = 1L << 30;
        var unset = new KvPaging();
        Assert.True(unset.IdleOnlyWhenShort(disk: false, limited: true));
        Assert.False(unset.IdleOnlyWhenShort(disk: true, limited: true));
        Assert.False(unset.IdleOnlyWhenShort(disk: false, limited: false));
        Assert.False((unset with { IdleSeconds = 1800 }).IdleOnlyWhenShort(disk: false, limited: true));
        Assert.False((unset with { ExpireSeconds = 1800 }).IdleOnlyWhenShort(disk: false, limited: true));
        var b = unset.BoundsFor(total: 120 * GiB, unified: true, freeAfterLoad: 60 * GiB);
        Assert.False(b.Short(free: 18 * GiB + 1));   // a twentieth for the limit, a tenth to spare
        Assert.True(b.Short(free: 17 * GiB));
    }

    [Fact]
    public void Kept_Sequences_Leave_For_The_Reserve_Only_While_A_Reply_Runs()
    {
        const long GiB = 1L << 30;
        var card = new KvPaging().BoundsFor(total: 32 * GiB, unified: false, freeAfterLoad: 2 * GiB);
        Assert.Equal(new KvBounds(GiB, 0, false), card);
        Assert.False(card.Leaves(free: GiB / 2, kept: GiB, working: 0));
        Assert.True(card.Leaves(free: GiB / 2, kept: GiB, working: 1));
        Assert.False(card.Leaves(free: 2 * GiB, kept: GiB, working: 3));
        Assert.True(card.Fits(need: 100 * GiB, free: 0, kept: 0));   // the card itself says when it is full
    }

    [Fact]
    public void A_Machine_That_Shares_Its_Memory_Keeps_A_Twentieth_Free()
    {
        const long GiB = 1L << 30;
        var b = new KvPaging().BoundsFor(total: 128 * GiB, unified: true, freeAfterLoad: 60 * GiB);
        Assert.InRange(b.Floor / (double)GiB, 6.39, 6.41);
        Assert.Equal((4 * GiB, true), (b.Minimum, b.Limited));

        // Over the limit the oldest leave, whether or not a reply runs, down to the minimum.
        Assert.False(b.Leaves(free: 7 * GiB, kept: 40 * GiB, working: 1));
        Assert.True(b.Leaves(free: 6 * GiB, kept: 40 * GiB, working: 0));
        Assert.False(b.Leaves(free: 6 * GiB, kept: 4 * GiB, working: 1));
        // With half the margin gone too, the machine comes before the minimum.
        Assert.True(b.Leaves(free: 3 * GiB, kept: 4 * GiB, working: 0));
        Assert.False(b.Leaves(free: 3 * GiB, kept: 0, working: 1));

        // A request takes what is kept above the minimum before it waits.
        Assert.True(b.Fits(need: 20 * GiB, free: 7 * GiB, kept: 24 * GiB));
        Assert.False(b.Fits(need: 21 * GiB, free: 7 * GiB, kept: 24 * GiB));
        Assert.False(b.Fits(need: 2 * GiB, free: 7 * GiB, kept: 3 * GiB));
    }

    [Fact]
    public void The_Memory_Limit_And_The_Minimum_Can_Be_Set()
    {
        const long GiB = 1L << 30;
        var set = new KvPaging { MemoryLimit = 0.75, GpuMinimumBytes = GiB };
        Assert.Equal(new KvBounds(8 * GiB, GiB, true, 32 * GiB / 10), set.BoundsFor(32 * GiB, unified: false, freeAfterLoad: 2 * GiB));   // on a card too
        Assert.Equal(12 * GiB, (set with { GpuReserveBytes = 12 * GiB }).BoundsFor(32 * GiB, false, 2 * GiB).Floor);
        Assert.False(set.BoundsFor(0, unified: false, freeAfterLoad: long.MaxValue).Limited);   // no device
    }
}
