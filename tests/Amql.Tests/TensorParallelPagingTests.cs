using System.Net;
using System.Text;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// KV paging across nodes (docs/tensor-parallel.md, "KV paging across nodes"): a distributed
/// engine's saved mark is each node's own part on its own disk and a record on the coordinator.
/// A restored sequence continues bit for bit as the same cluster's sequence rewound to that mark
/// (the state comes back exactly) and within the usual tolerance of the single engine; a restore
/// is refused by name, with no node changed, when a node's page is missing, truncated or of
/// another plan; pages go when dropped and when the membership ends. In-process nodes over
/// loopback; skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class TensorParallelPagingTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };

    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly Xunit.Abstractions.ITestOutputHelper _output;
    private double _worst;
    private bool _notAgainstOne;

    public TensorParallelPagingTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _output.WriteLine($"largest logit difference against the single engine: {_worst:G3}");
    }

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled && Environment.GetEnvironmentVariable("AMQL_TEST_REQUIRE_GPU") is "1")
        {
            Assert.Fail("AMQL_TEST_REQUIRE_GPU=1 but no CUDA device is enabled");
        }
        return CudaShim.Enabled;
    }

    private void AssertClose(ReadOnlySpan<float> a, ReadOnlySpan<float> b, string what, double tolerance = 2e-3)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0, scale = 1e-6;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs(b[i]));
        }
        _worst = Math.Max(_worst, worst / Math.Max(1, scale));
        if (_notAgainstOne)
        {
            // Known before any paging (below): only the cluster against itself is held here.
            _output.WriteLine($"{what}: {worst:G3} from one engine (not held)");
            return;
        }
        Assert.True(worst <= tolerance * Math.Max(1, scale), $"{what}: logits differ by {worst:G3} (largest {scale:G3})");
    }

    /// <summary>(family, capacities of the coordinator then each worker, KV format).</summary>
    public static TheoryData<string, double[], string> Shapes() => new()
    {
        { "qwen3", new[] { 1.0, 1.0 }, "f32" },
        { "qwen3", new[] { 1.0, 1.0, 1.0 }, "f32" },          // two KV heads over three nodes: one holds none of a layer
        { "qwen3", new[] { 1.0, 1.0 }, "fp16" },
        { "qwen3", new[] { 1.0, 1.0, 1.0 }, "nvfp4" },
        { "qwen3_5-gdn", new[] { 1.0, 1.0 }, "f32" },          // linear attention divided by key head
        { "qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 }, "f32" },     // the coordinator holds no head of some layer
        { "qwen3_5-gdn", new[] { 1.0, 1.0 }, "nvfp4" },
        { "gemma4-moe", new[] { 1.0, 1.0, 1.0 }, "f32" },      // routed experts divided by expert
        { "gemma4-moe", new[] { 1.0, 1.0 }, "fp16" },
        { "gemma4-moe", new[] { 1.0, 1.0 }, "f32" },
        { "gemma4-moe", new[] { 1.0, 1.0, 1.0 }, "fp16" },
        { "qwen3", new[] { 1.0, 1.0, 1.0 }, "fp16" },
        { "qwen3", new[] { 0.0, 1.0, 1.0 }, "f32" },          // the head divided by vocabulary, none of it (nor anything) on the coordinator
        { "qwen3_5-gdn", new[] { 0.0, 1.0, 1.0 }, "fp16" },
    };

    private sealed class Rig : IAsyncDisposable
    {
        public required TempDir Dir;
        public required Vindex3Container Container;
        public required OperandStore Store;
        public required ComponentOpPlan Plan;
        public required List<TpNode> Nodes;
        public required TpCluster Cluster;
        public required DecodeSession Session;
        public required string Pages;

        public GpuEngine Tp => Cluster.Engine;
        public GpuEngine Local => Session.DeviceEngine()!;

        /// <summary>Every node's page files (the coordinator's and each worker's folder).</summary>
        public string[] PageFiles(int? node = null) => Directory.Exists(Pages)
            ? Directory.GetFiles(Pages, "*.tppage", SearchOption.AllDirectories)
                .Where(f => node is null || Path.GetFileName(Path.GetDirectoryName(f)!).EndsWith($"~n{node}", StringComparison.Ordinal)).ToArray()
            : [];

        public async ValueTask DisposeAsync()
        {
            Session.Dispose();
            Cluster.Dispose();
            foreach (var n in Nodes)
            {
                await n.DisposeAsync();
            }
            Store.Dispose();
            Container.Dispose();
            Dir.Dispose();
        }
    }

    /// <summary>The coordinator given its fixed pieces' bytes and nothing more (shape[0] == 0): it
    /// holds none of the head (divided by vocabulary, units of 32 rows) nor of any operator.</summary>
    private static async Task<Rig> Form(string family, double[] shape, string kv, ShardDivisions divisions = ShardDivisions.All)
    {
        GpuEngine.RequestedKvFormat = kv;
        var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        var container = Vindex3Container.Open(containerDir);
        var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var options = new ShardOptions { PlannedContext = 2048, KvFormat = kv, BytesOf = TpCluster.DeviceBytes(store), Divisions = divisions, VocabularyUnitRows = 32 };
        long total = ShardPlanner.Build(plan, [long.MaxValue / 4], options).Bytes[0];
        var capacities = shape.Select(s => (long)(total * 1.3 * s / shape.Sum())).ToArray();
        if (shape[0] == 0)
        {
            capacities[0] = ShardPlanner.Build(plan, [total, total * 1000], options).FixedBytes;
        }
        // The coordinator's staging buffers (ShardPlanner.StagingBytes, counted on node 0) on top of its share: on
        // these fixtures they are as large as the weights.
        capacities[0] += ShardPlanner.StagingBytes(plan, shape.Length,
            new ShardOptions { Divisions = divisions, ExchangeBytes = (long)GpuEngine.ChunkRowsFor(plan) * plan.HiddenSize * 4 });
        string pages = Path.Combine(dir.Path, "pages");
        var nodes = new List<TpNode>();
        for (int i = 1; i < shape.Length; i++)
        {
            nodes.Add(TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp, PageRoot = pages }));
        }
        var peers = nodes.Select((n, i) => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = capacities[i + 1] }).ToList();
        var cluster = await TpCluster.FormAsync(containerDir,
            new TpClusterOptions { CoordinatorCapacityBytes = capacities[0], Link = Tcp, KvFormat = kv, PageRoot = pages, Divisions = divisions, VocabularyUnitRows = 32 },
            peers, "sesame", 2048);
        if (shape[0] == 0)
        {
            Assert.NotNull(cluster.Plan.Head);
            Assert.False(cluster.Plan.HeadShard(0).Holds);
        }
        var session = new DecodeSession(plan, store);
        var rig = new Rig
        {
            Dir = dir, Container = container, Store = store, Plan = plan, Nodes = nodes, Cluster = cluster, Session = session, Pages = pages,
        };
        rig.Tp.ExactPrefill = true;
        rig.Local.ExactPrefill = true;
        Assert.Equal(kv, rig.Tp.KvFormat);
        Assert.Equal(kv, rig.Local.KvFormat);
        return rig;
    }

    private static int[] Prompt(string family, int length, int salt = 0)
    {
        var (ids, _) = ArchZooTests.Golden(family);
        return Enumerable.Range(0, length).Select(i => ids[(i * 7 + salt + i / 50) % ids.Length]).ToArray();
    }

    // A windowed cache comes back with its first row at another position (as on one engine, KvPagingTests).
    private static void Same(float[] a, float[] b, bool windowed, string what)
    {
        if (windowed)
        {
            Assert.True(a.Zip(b).All(p => Math.Abs(p.First - p.Second) < 1e-3), $"{what}: differs");
            return;
        }
        Assert.True(a.AsSpan().SequenceEqual(b), $"{what}: not bit for bit");
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task A_Restored_Mark_Continues_As_The_Unpaged_Cluster_And_The_Single_Engine(string family, double[] shape, string kv)
    {
        if (!GpuAvailable())
        {
            return;
        }
        await using var rig = await Form(family, shape, kv);
        var (tp, local) = (rig.Tp, rig.Local);
        bool windowed = rig.Plan.Layers.Any(l => l.Attention?.Window is not null);
        _output.WriteLine(rig.Cluster.Plan.Describe());
        // gemma4-moe at FP16 KV: rounding-size differences (each node rounds f32 values summed in another
        // order) cross FP16 rounding boundaries, and this fixture's last layer amplifies them, up to swapping
        // a near-tied expert pick (TensorParallelKvFormatTests, docs/tensor-parallel.md "KV formats across
        // nodes"). Before anything is paged; paging is held to the cluster itself there, bit for bit as
        // everywhere, and the distance from one engine is reported, not asserted.
        _notAgainstOne = family == "gemma4-moe" && kv == "fp16";
        var prompt = Prompt(family, 700);
        const int mark = 600;

        var a = tp.NewSequence();
        var b = local.NewSequence();
        tp.Prefill(a, prompt.AsSpan(0, mark));
        local.Prefill(b, prompt.AsSpan(0, mark));
        tp.Mark(a);
        local.Mark(b);
        var first = tp.Prefill(a, prompt.AsSpan(mark));
        AssertClose(first, local.Prefill(b, prompt.AsSpan(mark)), $"{family} {kv}: the prompt");
        int token = Sampler.ArgMax(first);
        for (int s = 0; s < 3; s++)
        {
            var la0 = tp.Step(new[] { a }, [token])[0];
            AssertClose(la0, local.Step(new[] { b }, [token])[0], $"{family} {kv}: step {s} before any paging");
            token = Sampler.ArgMax(la0);
        }
        if (kv != "nvfp4")
        {
            // Every node's bytes are counted: as the single engine's, whose layout they divide.
            Assert.Equal(local.DeviceBytes(b), tp.DeviceBytes(a));
        }

        var record = new MemoryStream();
        tp.SaveMark(a, record);
        Assert.Equal(shape.Length, rig.PageFiles().Length);
        Assert.Single(rig.PageFiles(0));
        long paged = tp.PagedBytes(new MemoryStream(record.ToArray()));
        Assert.Equal(rig.PageFiles().Sum(f => new FileInfo(f).Length), paged);
        long single = local.MarkBytes(b);
        _output.WriteLine($"{family} {kv}: the record {record.Length} bytes; pages {paged:N0} bytes on {shape.Length} nodes; one engine's {single:N0}");
        // Each node's part is its heads' share, behind a short header (NVFP4 rows round up per node).
        Assert.True(paged >= single && (kv == "nvfp4" || paged < single + shape.Length * 4096), $"{paged} paged against one engine's {single}");

        // The saved sequence goes on: its state moves past what was saved.
        for (int s = 0; s < 2; s++)
        {
            tp.Step(new[] { a }, [token]);
        }

        record.Position = 0;
        var r = tp.RestoreMark(record);
        Assert.Equal(mark, r.Position);
        Assert.Equal(mark, r.MarkedAt);
        tp.Rewind(a);
        local.Rewind(b);
        var fromPages = tp.Prefill(r, prompt.AsSpan(mark));
        var unpaged = tp.Prefill(a, prompt.AsSpan(mark));
        var one = local.Prefill(b, prompt.AsSpan(mark));
        Same(fromPages, unpaged, windowed, $"{family} {kv}: the prompt after the restore");
        AssertClose(fromPages, one, $"{family} {kv}: the prompt after the restore, against one engine");
        int t = Sampler.ArgMax(one);
        for (int s = 0; s < 4; s++)
        {
            var lr = tp.Step(new[] { r }, [t])[0];
            var la = tp.Step(new[] { a }, [t])[0];
            var lb = local.Step(new[] { b }, [t])[0];
            Same(lr, la, windowed, $"{family} {kv}: step {s} after the restore");
            AssertClose(lr, lb, $"{family} {kv}: step {s} after the restore, against one engine");
            t = Sampler.ArgMax(lb);
        }
        // The restored sequence keeps its mark and rewinds there as the saved one does.
        tp.Rewind(r);
        tp.Rewind(a);
        Same(tp.Prefill(r, prompt.AsSpan(mark, 5)), tp.Prefill(a, prompt.AsSpan(mark, 5)), windowed, $"{family} {kv}: after a rewind");

        // Dropped: gone from every node.
        record.Position = 0;
        tp.DropSavedMark(record);
        Assert.Empty(rig.PageFiles());

        tp.Release(r);
        tp.Release(a);
        local.Release(b);
        Assert.Null(rig.Cluster.Fault);
    }

    [Fact]
    public async Task A_Restore_Is_Refused_By_Name_With_No_Node_Changed()
    {
        if (!GpuAvailable())
        {
            return;
        }
        const string family = "qwen3_5-gdn";
        await using var rig = await Form(family, [1.0, 1.0, 1.0], "f32");
        var tp = rig.Tp;
        var prompt = Prompt(family, 300);
        var a = tp.NewSequence();
        tp.Prefill(a, prompt.AsSpan(0, 200));
        tp.Mark(a);
        var after = tp.Prefill(a, prompt.AsSpan(200));

        // What each corruption does to one node's page, and the node the refusal names.
        var cases = new (string What, int Node, Action<string> Spoil, string Says)[]
        {
            ("missing on a worker", 2, File.Delete, "node 2 ("),
            ("truncated on a worker", 1, f => { using var fs = new FileStream(f, FileMode.Open); fs.SetLength(fs.Length - 100); }, "truncated"),
            ("of another plan on a worker", 2, f => SpoilFingerprint(f), "saved under plan"),
            ("missing on the coordinator", 0, File.Delete, "node 0"),
            ("truncated on the coordinator", 0, f => { using var fs = new FileStream(f, FileMode.Open); fs.SetLength(20); }, "truncated"),
        };
        foreach (var (what, node, spoil, says) in cases)
        {
            var record = new MemoryStream();
            tp.SaveMark(a, record);
            spoil(Assert.Single(rig.PageFiles(node)));
            record.Position = 0;
            var refused = Assert.Throws<InvalidDataException>(() => tp.RestoreMark(record));
            _output.WriteLine($"{what}: {refused.Message}");
            Assert.Contains(says, refused.Message);
            Assert.Contains($"node {node}", refused.Message);
            Assert.Null(rig.Cluster.Fault);
            // No node changed: the sequence goes on exactly as before, on every node.
            tp.Rewind(a);
            Assert.True(after.AsSpan().SequenceEqual(tp.Prefill(a, prompt.AsSpan(200))), $"{what}: the sequence changed");
            record.Position = 0;
            tp.DropSavedMark(record);
            Assert.Empty(rig.PageFiles());
        }

        // A record of another formation (or none) is refused too.
        Assert.Throws<InvalidDataException>(() => tp.RestoreMark(new MemoryStream(Encoding.ASCII.GetBytes("not a record at all, no"))));

        // And then an intact page restores: nothing was left behind by the refusals.
        var good = new MemoryStream();
        tp.SaveMark(a, good);
        good.Position = 0;
        var r = tp.RestoreMark(good);
        Assert.True(after.AsSpan().SequenceEqual(tp.Prefill(r, prompt.AsSpan(200))));
        Assert.Null(rig.Cluster.Fault);

        // Left saved at the release: each membership's end removes its folder.
        var kept = new MemoryStream();
        tp.SaveMark(r, kept);
        Assert.Equal(3 * 2, rig.PageFiles().Length);   // two saved marks on three nodes
        var nodes = rig.Nodes;
        rig.Cluster.Dispose();
        for (int i = 0; i < 400 && nodes.Any(n => n.Memberships.Count > 0); i++)
        {
            await Task.Delay(25);
        }
        Assert.Empty(rig.PageFiles());
        Assert.Empty(Directory.GetDirectories(rig.Pages));
    }

    /// <summary>Changes one character of the plan's fingerprint in a page's header (after the magic
    /// and the version, a length-prefixed string).</summary>
    private static void SpoilFingerprint(string file)
    {
        var bytes = File.ReadAllBytes(file);
        int at = 8 + 4 + 1;
        bytes[at] = (byte)(bytes[at] == (byte)'0' ? '1' : '0');
        File.WriteAllBytes(file, bytes);
    }

    [Fact]
    public async Task A_Batch_Of_Sequences_Each_With_Its_Own_Mark_Pages_Out_And_Back()
    {
        if (!GpuAvailable())
        {
            return;
        }
        const string family = "qwen3_5-gdn";
        await using var rig = await Form(family, [1.0, 1.0], "fp16");
        var tp = rig.Tp;
        int[] marks = [150, 260, 90];
        var seqs = new List<GpuSequence>();
        var records = new List<MemoryStream>();
        var prompts = new List<int[]>();
        for (int s = 0; s < 3; s++)
        {
            var p = Prompt(family, marks[s] + 20, salt: s * 11);
            prompts.Add(p);
            var seq = tp.NewSequence();
            tp.Prefill(seq, p.AsSpan(0, marks[s]));
            tp.Mark(seq);
            tp.Prefill(seq, p.AsSpan(marks[s]));
            seqs.Add(seq);
        }
        var tokens = new[] { 5, 9, 13 };
        tp.Step(seqs, tokens);
        foreach (var seq in seqs)
        {
            var record = new MemoryStream();
            tp.SaveMark(seq, record);
            records.Add(record);
        }
        Assert.Equal(3 * 2, rig.PageFiles().Length);
        tp.Step(seqs, tokens);   // they all move on

        var restored = records.Select(rec =>
        {
            rec.Position = 0;
            return tp.RestoreMark(rec);
        }).ToList();
        for (int s = 0; s < 3; s++)
        {
            Assert.Equal(marks[s], restored[s].Position);
            tp.Rewind(seqs[s]);
            Assert.True(tp.Prefill(restored[s], prompts[s].AsSpan(marks[s])).AsSpan()
                .SequenceEqual(tp.Prefill(seqs[s], prompts[s].AsSpan(marks[s]))), $"sequence {s}: the prompt after the restore");
        }
        for (int step = 0; step < 3; step++)
        {
            var lr = tp.Step(restored, tokens);
            var la = tp.Step(seqs, tokens);
            for (int s = 0; s < 3; s++)
            {
                Assert.True(lr[s].AsSpan().SequenceEqual(la[s]), $"batch row {s}, step {step}");
                tokens[s] = Sampler.ArgMax(la[s]);
            }
        }
        foreach (var rec in records)
        {
            rec.Position = 0;
            tp.DropSavedMark(rec);
        }
        Assert.Empty(rig.PageFiles());
        Assert.Null(rig.Cluster.Fault);
    }
}

/// <summary>Page folders without a GPU: a live folder is never removed; a stale one of the same lineage and
/// model goes at the next join; any unheld one goes after a day; a released one at once.</summary>
public class TpPagesTests
{
    [Fact]
    public void Stale_Folders_Go_And_Live_Ones_Stay()
    {
        using var dir = new TempDir();
        string root = dir.Path;
        var live = TpPages.Open(root, "host-a", "model-x", Guid.NewGuid(), 1);
        File.WriteAllText(Path.Combine(live.Folder, "00000001.tppage"), "x");
        // A previous life's folder of the same lineage and model, one of another model, and an old one of another lineage.
        string stale = Path.Combine(root, TpPages.Prefix("host-a", "model-x") + Guid.NewGuid().ToString("N") + "~n1");
        string other = Path.Combine(root, TpPages.Prefix("host-a", "model-y") + Guid.NewGuid().ToString("N") + "~n1");
        string old = Path.Combine(root, TpPages.Prefix("host-b", "model-x") + Guid.NewGuid().ToString("N") + "~n2");
        foreach (var d in new[] { stale, other, old })
        {
            Directory.CreateDirectory(d);
            File.WriteAllText(Path.Combine(d, "00000001.tppage"), "x");
        }
        Directory.SetLastWriteTimeUtc(old, DateTime.UtcNow.AddDays(-2));
        Directory.SetLastWriteTimeUtc(live.Folder, DateTime.UtcNow.AddDays(-3));   // live: kept however old

        Assert.True(TpPages.IsLive(live.Folder));
        Assert.Equal(1, TpPages.CleanStale(root, "host-a", "model-x", null));
        Assert.False(Directory.Exists(stale));
        Assert.True(Directory.Exists(other));
        Assert.True(Directory.Exists(live.Folder));

        Assert.Equal(1, TpPages.Sweep(root, TimeSpan.FromDays(1), null));
        Assert.False(Directory.Exists(old));
        Assert.True(Directory.Exists(other));
        Assert.True(Directory.Exists(live.Folder));

        live.Dispose();
        Assert.False(Directory.Exists(live.Folder));
    }
}
