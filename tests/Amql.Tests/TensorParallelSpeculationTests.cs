using System.Net;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Speculative decoding on a distributed model (docs/tensor-parallel.md, "Built: speculative
/// decoding"): the drafter runs whole on the coordinator, an MTP layer (its own weights and KV
/// cache) or a drafter that reads the model's caches (the layers it reads whole on the
/// coordinator); verify, accept, mark and rewind span the nodes. Greedy replies drafted and
/// verified on the cluster are the cluster's plain replies token for token and the single
/// engine's at exact prefill and f32 KV, over 2 and 3 nodes and with the head divided and the
/// coordinator holding none of it; logits after rejected drafts, partial accepts and rewinds are
/// the single engine's within 2e-3. The planner counts the drafter on the coordinator. GPU parts
/// skip without a CUDA device.
/// </summary>
[Collection("gpu")]
public class TensorParallelSpeculationTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };
    private const int Unit = 32;   // the fixtures' vocabularies are 128 rows

    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public TensorParallelSpeculationTests(ITestOutputHelper output)
    {
        _out = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled && Environment.GetEnvironmentVariable("AMQL_TEST_REQUIRE_GPU") is "1")
        {
            Assert.Fail("AMQL_TEST_REQUIRE_GPU=1 but no CUDA device is enabled");
        }
        return CudaShim.Enabled;
    }

    private static string Encode(TempDir dir, string family, bool mtp = false, string name = "c")
    {
        string containerDir = Path.Combine(dir.Path, name);
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = mtp });
        return containerDir;
    }

    /// <summary>A container with a drafter: "mtp" (qwen3_5-gdn with an MTP layer fitted to it) or
    /// "drafter" (gemma4-moe with the assistant that reads its caches).</summary>
    private static string WithDrafter(TempDir dir, string kind)
    {
        if (kind == "mtp")
        {
            string withMtp = Path.Combine(dir.Path, "mtp");
            GenerateMtp.Transform(Encode(dir, "qwen3_5-gdn", mtp: true), withMtp, Array.Empty<int>());
            return withMtp;
        }
        string containerDir = Encode(dir, "gemma4-moe");
        Attach.Drafter(containerDir, Path.Combine(AppContext.BaseDirectory, "fixtures", "gemma4-assistant"), null);
        return containerDir;
    }

    private static string FamilyOf(string kind) => kind == "mtp" ? "qwen3_5-gdn" : "gemma4-moe";

    private static ShardOptions Options(ComponentOpPlan plan, OperandStore store, bool drafter)
    {
        var o = new ShardOptions { PlannedContext = 2048, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store), VocabularyUnitRows = Unit };
        if (!drafter)
        {
            return o;
        }
        var (bytes, mixers, _) = GpuEngine.DrafterPieces(plan, store, TpCluster.DeviceBytes(store), o);
        return new ShardOptions
        {
            PlannedContext = o.PlannedContext, KvFormat = o.KvFormat, BytesOf = o.BytesOf, VocabularyUnitRows = Unit,
            DrafterBytes = bytes, CoordinatorMixers = mixers,
        };
    }

    // ── the planner (no device) ──────────────────────────────────────────────

    [Fact]
    public void The_Planner_Counts_The_Drafter_On_The_Coordinator_And_Keeps_What_It_Reads_There()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, "qwen3"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var plain = new ShardOptions { PlannedContext = 2048, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store), VocabularyUnitRows = Unit };
        long total = ShardPlanner.Build(plan, [long.MaxValue / 4], plain).Bytes[0];
        long[] caps = [total, total / 2, total / 2];
        var without = ShardPlanner.Build(plan, caps, plain);
        long drafterBytes = total / 20;

        // A drafter of a twentieth of the model: a fixed piece of node 0, in the fingerprint; none keeps the old one.
        var with = ShardPlanner.Build(plan, caps, new ShardOptions
        {
            PlannedContext = 2048, KvFormat = "f32", BytesOf = plain.BytesOf, VocabularyUnitRows = Unit, DrafterBytes = drafterBytes,
        });
        Assert.Equal(without.FixedBytes + drafterBytes, with.FixedBytes);
        Assert.Equal(drafterBytes, with.DrafterBytes);
        Assert.NotEqual(without.Fingerprint, with.Fingerprint);
        Assert.Equal(without.Fingerprint, ShardPlanner.Build(plan, caps, plain).Fingerprint);
        Assert.Contains(", the drafter ", with.Describe());

        // The layers a drafter reads: their mixers whole on node 0, divisible as they are.
        int[] read = [1, plan.Layers.Count - 1];
        Assert.All(read, l => Assert.True(without.Operators.Single(o => o.Layer == l && o.Slot == ShardSlot.Mixer).Divisible));
        var pinned = ShardPlanner.Build(plan, caps, new ShardOptions
        {
            PlannedContext = 2048, KvFormat = "f32", BytesOf = plain.BytesOf, VocabularyUnitRows = Unit, DrafterBytes = drafterBytes, CoordinatorMixers = read,
        });
        foreach (int l in read)
        {
            Assert.Equal(ShardKind.Whole, pinned.Mixer(l, 0).Kind);
            Assert.False(pinned.Mixer(l, 1).Holds || pinned.Mixer(l, 2).Holds);
            Assert.Empty(pinned.Holders(l, ffn: false));
        }
        Assert.Equal(read, pinned.CoordinatorMixers);
        Assert.Contains("the drafter reads its cache", pinned.Describe());

        // Round trip, and the join gives a worker the same plan.
        var back = ShardPlan.FromJson(pinned.ToJson());
        Assert.Equal(pinned.Fingerprint, back.Fingerprint);
        Assert.Equal(pinned.DrafterBytes, back.DrafterBytes);
        Assert.Equal(read, back.CoordinatorMixers);
        var join = new TpJoin
        {
            PlannedContext = 2048, PlannedSequences = 1, KvFormat = "f32", FfnUnitRows = 32, VocabularyUnitRows = Unit,
            Divisions = (int)pinned.Divisions, DrafterBytes = pinned.DrafterBytes, CoordinatorMixers = [.. pinned.CoordinatorMixers],
        };
        var json = System.Text.Json.JsonSerializer.Deserialize<TpJoin>(System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(join))!;
        Assert.Equal(pinned.Fingerprint, ShardPlanner.Build(plan, caps, json.Options(store, null)).Fingerprint);

        // A coordinator without room for them is refused with the numbers (its fixed pieces with the
        // embedding off its device, and a byte).
        long little = ShardPlanner.Build(plan, [total, total * 1000], plain).FixedBytes + 1;
        var refused = Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(plan, [little, total, total], new ShardOptions
        {
            PlannedContext = 2048, KvFormat = "f32", BytesOf = plain.BytesOf, VocabularyUnitRows = Unit, CoordinatorMixers = read,
        }));
        Assert.Contains("must be on the coordinator", refused.Message);
        var tooSmall = Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(plan, [1 << 10, total, total], new ShardOptions
        {
            PlannedContext = 2048, KvFormat = "f32", BytesOf = plain.BytesOf, VocabularyUnitRows = Unit, DrafterBytes = drafterBytes,
        }));
        Assert.Contains("the drafter", tooSmall.Message);
    }

    [Fact]
    public void The_Drafters_Pieces_Are_Its_Weights_Cache_And_Scratch()
    {
        if (!GpuAvailable())
        {
            return;   // fitting the MTP layer runs the model
        }
        foreach (string kind in new[] { "mtp", "drafter" })
        {
            using var dir = new TempDir();
            using var container = Vindex3Container.Open(WithDrafter(dir, kind));
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var o = new ShardOptions { PlannedContext = 2048, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store), VocabularyUnitRows = Unit };
            var (bytes, mixers, what) = GpuEngine.DrafterPieces(plan, store, TpCluster.DeviceBytes(store), o);
            string stack = kind == "mtp" ? "mtp.stack" : DrafterPlan.Stack;
            long weights = store.TensorNames(stack).Sum(n => TpCluster.DeviceBytes(store)(new OperandRef(stack, n)));
            _out.WriteLine($"{kind}: {bytes} bytes ({what}); weights {weights}; layers read {string.Join(",", mixers)}");
            Assert.True(bytes > weights, $"{kind}: {bytes} bytes for {weights} of weights");
            if (kind == "mtp")
            {
                Assert.Empty(mixers);   // its own cache: nothing of the model's
            }
            else
            {
                Assert.Equal(plan.Drafter!.Layers.Select(l => l.Source).Distinct().Order(), mixers);
            }
        }
    }

    // ── on the device ────────────────────────────────────────────────────────

    /// <summary>A cluster of the container over two nodes (the second in process), paging to
    /// <paramref name="pages"/>; <paramref name="drafter"/> false forms it as <c>AMQL_MTP=0</c> would.</summary>
    private static async Task<(TpCluster Cluster, TpNode Node)> FormPaged(string containerDir, string pages, bool drafter)
    {
        var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp, PageRoot = pages });
        string? before = Environment.GetEnvironmentVariable("AMQL_MTP");
        if (!drafter)
        {
            Environment.SetEnvironmentVariable("AMQL_MTP", "0");
        }
        try
        {
            var cluster = await TpCluster.FormAsync(containerDir,
                new TpClusterOptions { CoordinatorCapacityBytes = 1L << 30, Link = Tcp, KvFormat = "f32", PageRoot = pages, VocabularyUnitRows = Unit },
                [new TpPeer { EndPoint = node.EndPoint, CapacityBytes = 1L << 30 }], "sesame", 2048);
            return (cluster, node);
        }
        catch
        {
            await node.DisposeAsync();
            throw;
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_MTP", before);
        }
    }

    /// <summary>Drafts, verifies and accepts <paramref name="cycles"/> times from <paramref name="token"/>:
    /// the drafts of each cycle, every verify row's logits, and the next token.</summary>
    private static (List<int[]> Drafts, List<float[]> Logits, int Next) Speculate(GpuEngine e, GpuSequence seq, int token, int cycles, int k)
    {
        var drafts = new List<int[]>();
        var logits = new List<float[]>();
        for (int c = 0; c < cycles; c++)
        {
            var proposal = e.Draft(seq, token, k);
            drafts.Add(proposal);
            var rows = new[] { token }.Concat(proposal).ToArray();
            e.Verify(seq, rows);
            int keep = 0;
            while (true)
            {
                var row = e.HostLogits(keep).ToArray();
                logits.Add(row);
                int choice = Sampler.ArgMax(row);
                keep++;
                if (keep == rows.Length || choice != rows[keep])
                {
                    token = choice;
                    break;
                }
            }
            e.Accept(seq, keep);
        }
        return (drafts, logits, token);
    }

    /// <summary>KV paging with the drafter on the coordinator: its page carries the drafter's state as
    /// one engine's save does (an MTP layer's cache and pending state; a drafter that reads the caches
    /// reads layers whole on the coordinator, saved with its page), so a restored mark speculates on
    /// exactly as the unpaged sequence does; the sequence's device bytes, counted over every node, are
    /// one engine's, drafter included; and a page from a formation without the drafter (or with it)
    /// is refused by name on the other.</summary>
    [Theory]
    [InlineData("mtp")]
    [InlineData("drafter")]
    public async Task A_Paged_Mark_Carries_The_Drafter_And_Speculates_On_As_Unpaged(string kind)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = WithDrafter(dir, kind);
        string pages = Path.Combine(dir.Path, "pages");
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (cluster, node) = await FormPaged(containerDir, pages, drafter: true);
        try
        {
            var tp = cluster.Engine;
            Assert.True(tp.HasDrafter);
            using var session = new DecodeSession(plan, store);
            var local = session.DeviceEngine()!;
            tp.ExactPrefill = local.ExactPrefill = true;
            bool windowed = plan.Layers.Any(l => l.Attention?.Window is not null);
            var (ids, _) = ArchZooTests.Golden(FamilyOf(kind));
            var prompt = Enumerable.Range(0, 60).Select(i => ids[(i * 7 + 3) % ids.Length] % plan.Output!.VocabSize).ToArray();
            const int mark = 40;

            var a = tp.NewSequence();
            var b = local.NewSequence();
            tp.Prefill(a, prompt.AsSpan(0, mark));
            local.Prefill(b, prompt.AsSpan(0, mark));
            tp.Mark(a);
            local.Mark(b);
            // The sequence's bytes on every node are one engine's, the drafter's state on the coordinator included.
            Assert.Equal(local.DeviceBytes(b), tp.DeviceBytes(a));
            var record = new MemoryStream();
            tp.SaveMark(a, record);
            var saved = new MemoryStream();
            local.SaveMark(b, saved);
            long paged = tp.PagedBytes(new MemoryStream(record.ToArray()));
            _out.WriteLine($"{kind}: pages {paged:N0} bytes, one engine's mark {saved.Length:N0}");
            Assert.True(paged >= saved.Length, $"the pages ({paged}) hold less than one engine's mark ({saved.Length}): the drafter's state is missing");

            // The saved sequence speculates on past the mark, then both go back.
            var first = tp.Prefill(a, prompt.AsSpan(mark));
            Speculate(tp, a, Sampler.ArgMax(first), 5, 3);
            record.Position = 0;
            var r = tp.RestoreMark(record);
            Assert.Equal(mark, r.Position);
            tp.Rewind(a);
            local.Rewind(b);
            saved.Position = 0;
            var c = local.RestoreMark(saved);

            var fromPages = tp.Prefill(r, prompt.AsSpan(mark));
            var unpaged = tp.Prefill(a, prompt.AsSpan(mark));
            var oneRestored = local.Prefill(c, prompt.AsSpan(mark));
            if (!windowed)
            {
                Assert.True(fromPages.AsSpan().SequenceEqual(unpaged), $"{kind}: the prompt after the restore is not bit for bit");
            }
            Worst(fromPages, unpaged, $"{kind}: the prompt after the restore");
            Worst(fromPages, oneRestored, $"{kind}: the prompt after the restore, against one engine");
            int token = Sampler.ArgMax(unpaged);
            var p = Speculate(tp, r, token, 8, 3);
            var u = Speculate(tp, a, token, 8, 3);
            var o = Speculate(local, c, token, 8, 3);
            Assert.Equal(u.Drafts.Count, p.Drafts.Count);
            for (int i = 0; i < u.Drafts.Count; i++)
            {
                Assert.Equal(u.Drafts[i], p.Drafts[i]);
                Assert.Equal(o.Drafts[i], p.Drafts[i]);
            }
            Assert.Equal(u.Logits.Count, p.Logits.Count);
            for (int i = 0; i < u.Logits.Count; i++)
            {
                if (!windowed)
                {
                    Assert.True(p.Logits[i].AsSpan().SequenceEqual(u.Logits[i]), $"{kind}: verify row {i} after the restore is not bit for bit");
                }
                Worst(p.Logits[i], u.Logits[i], $"{kind}: verify row {i} after the restore");
                Worst(p.Logits[i], o.Logits[i], $"{kind}: verify row {i} after the restore, against one engine");
            }
            Assert.Equal(u.Next, p.Next);
            Assert.True(p.Drafts.Sum(d => d.Length) > 0);
            tp.Release(r);
            tp.Release(a);

            // A page saved without the drafter, restored with it, and the reverse: another formation and
            // another plan (the drafter is in the fingerprint), refused by name before anything changes.
            var (plainCluster, plainNode) = await FormPaged(containerDir, Path.Combine(dir.Path, "pages-plain"), drafter: false);
            try
            {
                Assert.False(plainCluster.Engine.HasDrafter);
                Assert.NotEqual(plainCluster.Plan.Fingerprint, cluster.Plan.Fingerprint);
                var s = plainCluster.Engine.NewSequence();
                plainCluster.Engine.Prefill(s, prompt.AsSpan(0, mark));
                plainCluster.Engine.Mark(s);
                var plainRecord = new MemoryStream();
                plainCluster.Engine.SaveMark(s, plainRecord);
                plainRecord.Position = 0;
                var refused = Assert.Throws<InvalidDataException>(() => tp.RestoreMark(plainRecord));
                Assert.Contains("another formation", refused.Message);
                var withDrafter = tp.NewSequence();
                tp.Prefill(withDrafter, prompt.AsSpan(0, mark));
                tp.Mark(withDrafter);
                var drafterRecord = new MemoryStream();
                tp.SaveMark(withDrafter, drafterRecord);
                drafterRecord.Position = 0;
                refused = Assert.Throws<InvalidDataException>(() => plainCluster.Engine.RestoreMark(drafterRecord));
                Assert.Contains("another formation", refused.Message);
                _out.WriteLine($"{kind}: refused: {refused.Message}");
            }
            finally
            {
                plainCluster.Dispose();
                await plainNode.DisposeAsync();
            }
        }
        finally
        {
            cluster.Dispose();
            await node.DisposeAsync();
        }
    }

    private static double Worst(ReadOnlySpan<float> a, ReadOnlySpan<float> b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0, scale = 1e-6;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs(b[i]));
        }
        Assert.True(worst <= 2e-3 * Math.Max(1, scale), $"{what}: logits differ by {worst:G3} (largest {scale:G3})");
        return worst;
    }

    /// <summary>Greedy decode of <paramref name="length"/> tokens after <paramref name="prompt"/>,
    /// plain steps (drafts 0) or drafting up to <paramref name="drafts"/> a step and verifying them,
    /// as the server does; the drafts made and kept.</summary>
    private static (List<int> Tokens, int Drafted, int Kept) Greedy(GpuEngine e, int[] prompt, int length, int drafts)
    {
        var seq = e.NewSequence();
        try
        {
            var got = new List<int>();
            int token = Sampler.ArgMax(e.Prefill(seq, prompt));
            int drafted = 0, kept = 0;
            while (got.Count < length)
            {
                if (drafts == 0)
                {
                    got.Add(token);
                    token = Sampler.ArgMax(e.Step(new[] { seq }, new[] { token })[0]);
                    continue;
                }
                var proposal = e.Draft(seq, token, drafts);
                drafted += proposal.Length;
                var rows = new[] { token }.Concat(proposal).ToArray();
                e.Verify(seq, rows);
                int keep = 0;
                while (true)
                {
                    got.Add(rows[keep]);
                    int choice = Sampler.ArgMax(e.HostLogits(keep).ToArray());
                    keep++;
                    if (keep == rows.Length || choice != rows[keep])
                    {
                        token = choice;
                        break;
                    }
                }
                kept += keep - 1;
                e.Accept(seq, keep);
            }
            return (got.Take(length).ToList(), drafted, kept);
        }
        finally
        {
            e.Release(seq);
        }
    }

    /// <summary>(drafter, capacities, variant): "none" gives the coordinator its fixed pieces (its
    /// norms and the drafter) and the layers the drafter reads, so it holds none of the head (and
    /// looks the embedding up on the host).</summary>
    public static TheoryData<string, double[], string> Shapes() => new()
    {
        { "mtp", new[] { 1.0, 1.0 }, "" },
        { "mtp", new[] { 1.0, 1.0, 1.0 }, "" },
        { "mtp", new[] { 0.0, 1.0, 1.0 }, "none" },
        { "drafter", new[] { 1.0, 1.0 }, "" },
        { "drafter", new[] { 1.0, 1.0, 1.0 }, "" },
        { "drafter", new[] { 0.0, 1.0, 1.0 }, "none" },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task Drafts_On_The_Coordinator_Change_No_Token(string kind, double[] shape, string variant)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = WithDrafter(dir, kind);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var options = Options(plan, store, drafter: true);
        Assert.True(options.DrafterBytes > 0);
        var whole = ShardPlanner.Build(plan, [long.MaxValue / 4], options);
        long total = whole.Bytes[0], fixedBytes = whole.FixedBytes;
        // The drafter's scratch is large beside a fixture's weights: the coordinator gets its fixed
        // pieces, and the rest is shared by the shape.
        var capacities = shape.Select(s => (long)((total - fixedBytes) * 1.3 * s / shape.Sum())).ToArray();
        capacities[0] += fixedBytes;
        bool none = variant.Contains("none");
        if (none)
        {
            // The fixed pieces and the mixers the drafter reads, nothing else.
            var free = ShardPlanner.Build(plan, [total, total * 1000], options);
            capacities[0] = free.FixedBytes + free.Operators.Where(o => o.Slot == ShardSlot.Mixer && options.CoordinatorMixers.Contains(o.Layer)).Sum(o => o.Bytes);
        }
        // The coordinator's staging buffers (ShardPlanner.StagingBytes, counted on node 0 beside the drafter) on top:
        // on these fixtures they are as large as the weights.
        capacities[0] += ShardPlanner.StagingBytes(plan, shape.Length,
            new ShardOptions { ExchangeBytes = (long)GpuEngine.ChunkRowsFor(plan) * plan.HiddenSize * 4 });
        var nodes = new List<TpNode>();
        double worst = 0;
        try
        {
            for (int i = 1; i < shape.Length; i++)
            {
                nodes.Add(TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp }));
            }
            var peers = nodes.Select((n, i) => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = capacities[i + 1] }).ToList();
            using var cluster = await TpCluster.FormAsync(containerDir,
                new TpClusterOptions { CoordinatorCapacityBytes = capacities[0], Link = Tcp, KvFormat = "f32", VocabularyUnitRows = Unit, Log = _out.WriteLine },
                peers, "sesame", 2048);
            _out.WriteLine(cluster.Plan.Describe());
            Assert.Equal(options.DrafterBytes, cluster.Plan.DrafterBytes);
            foreach (int l in options.CoordinatorMixers)
            {
                Assert.Equal(ShardKind.Whole, cluster.Plan.Mixer(l, 0).Kind);
            }
            if (none)
            {
                var head = cluster.Plan.Head ?? throw new InvalidOperationException("the head is not divided");
                Assert.False(cluster.Plan.HeadShard(0).Holds);
                Assert.False(head.EmbeddingOnDevice);
                Assert.Equal(capacities[0], cluster.Plan.Bytes[0]);
            }
            var tp = cluster.Engine;
            Assert.True(tp.HasDrafter, "the coordinator runs the drafter");
            Assert.True(tp.RowInvariant);
            using var session = new DecodeSession(plan, store);
            var local = session.DeviceEngine()!;
            Assert.True(local.HasDrafter);
            tp.ExactPrefill = local.ExactPrefill = true;

            var (ids, _) = ArchZooTests.Golden(FamilyOf(kind));
            ids = ids.Select(t => t % plan.Output!.VocabSize).ToArray();
            // A short prompt, and one of two chunks (the drafter catches up across the chunk's edge).
            foreach (int length in new[] { 30, GpuEngine.ChunkRowsFor(plan) + 188 })
            {
                var prompt = Enumerable.Range(0, length).Select(i => ids[(i * 5 + 1) % ids.Length]).ToArray();
                const int steps = 48;   // past the fixtures' windows (gemma4-moe's is 4) many times
                var plainTp = Greedy(tp, prompt, steps, 0).Tokens;
                var plainLocal = Greedy(local, prompt, steps, 0).Tokens;
                Assert.Equal(plainLocal, plainTp);
                foreach (int k in new[] { 1, 3, 7 })
                {
                    var (got, drafted, kept) = Greedy(tp, prompt, steps, k);
                    var (_, ldrafted, lkept) = Greedy(local, prompt, steps, k);
                    _out.WriteLine($"{kind} {string.Join(":", shape)} {variant}, {length}-token prompt, {k} drafts: cluster kept {kept} of {drafted}, one engine {lkept} of {ldrafted}");
                    Assert.Equal(plainTp, got);
                    Assert.True(drafted > 0);
                }
            }

            // The same drafts as one engine, and after rejected drafts, a partial accept and rewinds
            // the single engine's logits.
            var prompt2 = ids.Take(9).ToArray();
            var a = tp.NewSequence();
            var b = local.NewSequence();
            worst = Math.Max(worst, Worst(tp.Prefill(a, prompt2), local.Prefill(b, prompt2), $"{kind}: prompt"));
            tp.Mark(a);
            local.Mark(b);
            int token = ids[9];
            for (int cycle = 0; cycle < 6; cycle++)
            {
                var da = tp.Draft(a, token, 4);
                var db = local.Draft(b, token, 4);
                Assert.Equal(db, da);
                Assert.NotEmpty(da);
                if (kind == "drafter")
                {
                    var (_, la) = tp.DraftLogits(a, token, 2);
                    var (_, lb) = local.DraftLogits(b, token, 2);
                    for (int r = 0; r < 2; r++)
                    {
                        worst = Math.Max(worst, Worst(la[r], lb[r], $"{kind}: the drafter's logits, draft {r}"));
                    }
                }
                // Rows with a draft that cannot hold (a token the model gives little to), kept up to cycle % 4 + 1.
                int[] rows = [token, .. da];
                rows[^1] = (rows[^1] + 37) % plan.Output!.VocabSize;
                tp.Verify(a, rows);
                local.Verify(b, rows);
                for (int r = 0; r < rows.Length; r++)
                {
                    worst = Math.Max(worst, Worst(tp.HostLogits(r), local.HostLogits(r), $"{kind}: cycle {cycle}, verify row {r}"));
                }
                int keep = cycle % rows.Length + 1;
                tp.Accept(a, keep);
                local.Accept(b, keep);
                token = Sampler.ArgMax(local.HostLogits(keep - 1).ToArray());
                if (cycle == 3)
                {
                    tp.Rewind(a);
                    local.Rewind(b);
                    worst = Math.Max(worst, Worst(tp.Prefill(a, [ids[2], ids[3]]), local.Prefill(b, [ids[2], ids[3]]), $"{kind}: after a rewind"));
                    token = ids[4];
                }
            }
            worst = Math.Max(worst, Worst(tp.Step(new[] { a }, [token])[0], local.Step(new[] { b }, [token])[0], $"{kind}: a plain step after"));
            Assert.Empty(tp.Draft(a, token, 3));   // a plain step passes the drafter by, as on one engine
            Assert.Empty(local.Draft(b, token, 3));
            tp.Release(a);
            local.Release(b);

            // A batch of three stepped together (the drafter passed by), then one of them speculates again.
            var tps = Enumerable.Range(0, 3).Select(_ => tp.NewSequence()).ToList();
            var locals = Enumerable.Range(0, 3).Select(_ => local.NewSequence()).ToList();
            var tokens = new int[3];
            for (int s = 0; s < 3; s++)
            {
                var own = ids.Skip(s).Take(9).ToArray();
                tp.Prefill(tps[s], own);
                tokens[s] = Sampler.ArgMax(local.Prefill(locals[s], own));
            }
            for (int step = 0; step < 6; step++)
            {
                var ta = tp.Step(tps, tokens);
                var tb = local.Step(locals, tokens);
                for (int s = 0; s < 3; s++)
                {
                    worst = Math.Max(worst, Worst(ta[s], tb[s], $"{kind}: batch row {s}, step {step}"));
                    tokens[s] = Sampler.ArgMax(tb[s]);
                }
            }
            tp.Verify(tps[0], [tokens[0]]);
            local.Verify(locals[0], [tokens[0]]);
            worst = Math.Max(worst, Worst(tp.HostLogits(0), local.HostLogits(0), $"{kind}: a one-row verify after the batch"));
            tp.Accept(tps[0], 1);
            local.Accept(locals[0], 1);
            int next = Sampler.ArgMax(local.HostLogits(0).ToArray());
            // The drafter that reads the caches drafts again; an MTP layer waits for a reset or rewind, on both.
            Assert.Equal(local.Draft(locals[0], next, 3), tp.Draft(tps[0], next, 3));
            tps.ForEach(tp.Release);
            locals.ForEach(local.Release);
            _out.WriteLine($"{kind} {string.Join(":", shape)} {variant}: largest logit difference {worst:G3}");
        }
        finally
        {
            foreach (var n in nodes)
            {
                await n.DisposeAsync();
            }
        }
        Assert.All(nodes, n => Assert.Empty(n.Memberships));
    }
}
