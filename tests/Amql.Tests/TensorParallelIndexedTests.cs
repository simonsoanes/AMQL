using System.Net;
using Amql.Cluster.Transport;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Block-sparse attention divided by head across nodes (docs/tensor-parallel.md, "Indexed attention,
/// by head"): the indexer whole on the coordinator, which selects every row's blocks and sends the
/// block lists as the mixer exchange's side data; holders attend over them with their heads' KV only.
/// Against the single engine at exact prefill and f32 KV (2e-3 of the largest logit, as
/// <see cref="TensorParallelGpuTests"/>): prompts within and past the budget (700 tokens: two chunks
/// and most blocks dropped), steps, mark and rewind, a verify and accepting two rows, a fork, a batch of
/// three, a saved mark restored from every node's pages; then FP16 and NVFP4 KV as
/// <see cref="TensorParallelKvFormatTests"/> holds them. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class TensorParallelIndexedTests : IDisposable
{
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };
    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private double _worst;

    public TensorParallelIndexedTests(ITestOutputHelper output)
    {
        _out = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _out.WriteLine($"largest logit difference against the single engine, relative to its largest logit: {_worst:G3}");
    }

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private void Close(ReadOnlySpan<float> cluster, ReadOnlySpan<float> single, string what, double tolerance = 2e-3)
    {
        double d = IndexedFixture.Diff(cluster, single);
        _worst = Math.Max(_worst, d);
        Assert.True(d <= tolerance, $"{what}: {d:G3} of the largest logit");
    }

    [Fact]
    public void The_Plan_Divides_Indexed_Attention_Only_Where_Allowed()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(IndexedFixture.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var allowed = new ShardOptions { PlannedContext = 2048, KvFormat = "f32" };
        var none = new ShardOptions { PlannedContext = 2048, KvFormat = "f32", Divisions = ShardDivisions.None };
        long total = ShardPlanner.Build(plan, [long.MaxValue / 4], allowed).Bytes[0];
        var divided = ShardPlanner.Build(plan, [total / 2 + total / 4, total / 2 + total / 4], allowed);
        var whole = ShardPlanner.Build(plan, [total, total], none);
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            Assert.True(divided.SelectsOnCoordinator(l, plan));
            Assert.False(whole.SelectsOnCoordinator(l, plan));
            Assert.Contains("blocks selected on the coordinator", divided.Operators.Single(o => o.Layer == l && o.Slot == ShardSlot.Mixer).What);
            Assert.Contains("a sparse indexer", whole.Operators.Single(o => o.Layer == l && o.Slot == ShardSlot.Mixer).What);
        }
        // The indexer is a fixed piece where its attention divides; training's question (no options) keeps it whole.
        Assert.True(divided.FixedBytes > whole.FixedBytes);
        Assert.Equal("a sparse indexer", ShardPlanner.WholeAttentionReason(plan.Layers[0].Attention!));
        // The side data a divided exchange carries: each row's block list.
        Assert.Equal(TpWire.BlockListBytes(512, IndexedFixture.Budget / IndexedFixture.Ratio), TpWire.SideBytes(divided, plan, 512));
        Assert.Equal(0, TpWire.SideBytes(whole, plan, 512));
        _out.WriteLine(divided.Describe());
    }

    public static TheoryData<string, double[], ShardDivisions> Shapes() => new()
    {
        { "qwen3", new[] { 1.0, 1.0 }, ShardDivisions.All },        // one KV head each
        { "qwen3", new[] { 1.0, 1.0, 1.0 }, ShardDivisions.All },   // two KV heads over three nodes: one holds none of a layer
        { "qwen3", new[] { 0.3, 1.0, 1.0 }, ShardDivisions.All },   // the coordinator holding none: it selects for the others
        { "qwen3", new[] { 3.0, 1.0 }, ShardDivisions.All },        // uneven
        { "qwen3", new[] { 1.0, 1.0 }, ShardDivisions.None },       // whole on a node, its indexer with it
        { "qwen3_5-gdn", new[] { 1.0, 1.0 }, ShardDivisions.All },  // an output gate split per head, linear attention by key head beside
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task A_Cluster_Gives_The_Single_Engines_Logits(string family, double[] shape, ShardDivisions divisions)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = IndexedFixture.Encode(dir, family: family);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int[] Prompt(int length, int salt = 0) => IndexedFixture.Prompt(length, salt, family);
        var options = new ShardOptions { PlannedContext = 2048, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store), Divisions = divisions };
        long total = ShardPlanner.Build(plan, [long.MaxValue / 4], options).Bytes[0];
        var capacities = shape.Select(s => (long)(total * 1.3 * s / shape.Sum())).ToArray();
        capacities[0] = Math.Max(capacities[0], ShardPlanner.Build(plan, [total, total * 1000], options).FixedBytes + 1);
        capacities[0] += ShardPlanner.StagingBytes(plan, shape.Length,
            new ShardOptions { Divisions = divisions, ExchangeBytes = (long)GpuEngine.ChunkRowsFor(plan) * plan.HiddenSize * 4 });
        string pages = Path.Combine(dir.Path, "pages");
        var nodes = new List<TpNode>();
        try
        {
            for (int i = 1; i < shape.Length; i++)
            {
                nodes.Add(TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp, PageRoot = pages }));
            }
            var peers = nodes.Select((n, i) => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = capacities[i + 1] }).ToList();
            using var cluster = await TpCluster.FormAsync(containerDir,
                new TpClusterOptions { CoordinatorCapacityBytes = capacities[0], Link = Tcp, KvFormat = "f32", Divisions = divisions, PageRoot = pages },
                peers, "sesame", 2048);
            var shardPlan = cluster.Plan;
            _out.WriteLine(shardPlan.Describe());
            bool divided = divisions.HasFlag(ShardDivisions.IndexedAttention);
            var indexed = Enumerable.Range(0, plan.Layers.Count).Where(l => plan.Layers[l].Attention?.Indexer is not null).ToList();
            Assert.NotEmpty(indexed);
            foreach (int l in indexed)
            {
                Assert.Equal(divided, shardPlan.SelectsOnCoordinator(l, plan));
            }
            if (divided)
            {
                Assert.Contains(indexed, l => Enumerable.Range(0, shape.Length).Count(n => shardPlan.Mixer(l, n).Holds) > 1);
                if (shape.Length == 3)
                {
                    Assert.Contains(indexed, l => Enumerable.Range(0, 3).Any(n => !shardPlan.Mixer(l, n).Holds));
                }
                if (shape[0] < 0.5)
                {
                    Assert.Contains(indexed, l => !shardPlan.Mixer(l, 0).Holds);
                }
            }
            var tp = cluster.Engine;
            using var session = new DecodeSession(plan, store);
            var local = session.DeviceEngine()!;
            tp.ExactPrefill = local.ExactPrefill = true;
            string name = $"{family} {string.Join(":", shape)} {divisions}";

            foreach (int length in new[] { 5, 700 })
            {
                var prompt = Prompt(length);
                var a = tp.NewSequence();
                var b = local.NewSequence();
                var lb = local.Prefill(b, prompt);
                Close(tp.Prefill(a, prompt), lb, $"{name}: {length}-token prompt");
                if (length == 5)
                {
                    tp.Mark(a);
                    local.Mark(b);
                }
                int token = Prompt(1, salt: 5)[0];
                for (int step = 0; step < 6; step++)   // 5 + 6 crosses the blocks ending at 7 and 11
                {
                    var la = tp.Step(new[] { a }, [token])[0];
                    lb = local.Step(new[] { b }, [token])[0];
                    Close(la, lb, $"{name}: step {step} after {length}");
                    token = Sampler.ArgMax(lb);
                }
                if (length == 700)
                {
                    var fa = tp.Fork(a);
                    var fb = local.Fork(b);
                    for (int step = 0; step < 2; step++)
                    {
                        Close(tp.Step(new[] { fa }, [step + 1])[0], local.Step(new[] { fb }, [step + 1])[0], $"{name}: fork, step {step}");
                        Close(tp.Step(new[] { a }, [step + 3])[0], local.Step(new[] { b }, [step + 3])[0], $"{name}: fork's source, step {step}");
                    }
                    tp.Release(fa);
                    local.Release(fb);
                }
                if (length == 5)
                {
                    // Back to the mark (inside the block 4..7), a longer continuation, a verify across a block boundary.
                    tp.Rewind(a);
                    local.Rewind(b);
                    var more = Prompt(9, salt: 6);
                    var rb = local.Prefill(b, more);
                    Close(tp.Prefill(a, more), rb, $"{name}: after a rewind");
                    int again = Sampler.ArgMax(rb);
                    int[] rows = [again, more[0], more[1], more[2]];   // positions 14..17: the block 12..15 completes inside
                    tp.Verify(a, rows);
                    local.Verify(b, rows);
                    for (int r = 0; r < rows.Length; r++)
                    {
                        Close(tp.HostLogits(r), local.HostLogits(r), $"{name}: verify row {r}");
                    }
                    tp.Accept(a, 2);
                    local.Accept(b, 2);
                    Close(tp.Step(new[] { a }, [more[3]])[0], local.Step(new[] { b }, [more[3]])[0], $"{name}: a step after accepting two rows");

                    // The mark saved to every node's pages and restored as a new sequence.
                    tp.Mark(a);
                    local.Mark(b);
                    using var record = new MemoryStream();
                    tp.SaveMark(a, record);
                    record.Position = 0;
                    var restored = tp.RestoreMark(record);
                    for (int step = 0; step < 3; step++)
                    {
                        var both = tp.Step(new[] { a, restored }, [step + 2, step + 2]);
                        Assert.Equal(both[0], both[1]);
                        Close(both[1], local.Step(new[] { b }, [step + 2])[0], $"{name}: restored mark, step {step}");
                    }
                    tp.Release(restored);
                }
                tp.Release(a);
                local.Release(b);
            }

            // A batch of three sequences: one within its budget, one dropping blocks, one long.
            var lengths = new[] { 5, 37, 300 };
            var tps = lengths.Select(_ => tp.NewSequence()).ToList();
            var locals = lengths.Select(_ => local.NewSequence()).ToList();
            var tokens = new int[3];
            for (int s = 0; s < 3; s++)
            {
                var own = Prompt(lengths[s], salt: s);
                tp.Prefill(tps[s], own);
                tokens[s] = Sampler.ArgMax(local.Prefill(locals[s], own));
            }
            for (int step = 0; step < 5; step++)
            {
                var ta = tp.Step(tps, tokens);
                var tb = local.Step(locals, tokens);
                for (int s = 0; s < 3; s++)
                {
                    Close(ta[s], tb[s], $"{name}: batch row {s}, step {step}");
                    tokens[s] = Sampler.ArgMax(tb[s]);
                }
            }
            tps.ForEach(tp.Release);
            locals.ForEach(local.Release);
            Assert.True(cluster.ExchangeStats.Count > 0);
        }
        finally
        {
            foreach (var n in nodes)
            {
                await n.DisposeAsync();
            }
        }
    }

    /// <summary>FP16 and NVFP4 KV, as <see cref="TensorParallelKvFormatTests"/> holds a cluster: its
    /// largest distance from the single engine at the format, over a 700-token prompt and 8 steps,
    /// within a tenth of the format's own distance from f32 KV plus the f32 tolerance.</summary>
    [Theory]
    [InlineData("fp16", 2)]
    [InlineData("fp16", 3)]
    [InlineData("nvfp4", 2)]
    [InlineData("nvfp4", 3)]
    public async Task A_Cluster_Stores_The_Format_As_The_Single_Engine_Does(string kv, int nodeCount)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = IndexedFixture.Encode(dir);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var prompt = IndexedFixture.Prompt(700);
        var nodes = new List<TpNode>();
        try
        {
            GpuEngine.RequestedKvFormat = "f32";
            using var s32 = new DecodeSession(plan, store);
            var e32 = s32.DeviceEngine()!;
            GpuEngine.RequestedKvFormat = kv;
            using var sk = new DecodeSession(plan, store);
            var ek = sk.DeviceEngine()!;
            Assert.Equal(kv, ek.KvFormat);
            e32.ExactPrefill = ek.ExactPrefill = true;
            long total = ShardPlanner.Build(plan, [long.MaxValue / 4],
                new ShardOptions { PlannedContext = 2048, KvFormat = kv, BytesOf = TpCluster.DeviceBytes(store) }).Bytes[0];
            long each = (long)(total * 1.3 / nodeCount);
            nodes.AddRange(Enumerable.Range(1, nodeCount - 1)
                .Select(_ => TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "k", Link = Tcp })));
            long staging = ShardPlanner.StagingBytes(plan, nodeCount,
                new ShardOptions { ExchangeBytes = (long)GpuEngine.ChunkRowsFor(plan) * plan.HiddenSize * 4 });
            using var cluster = await TpCluster.FormAsync(containerDir,
                new TpClusterOptions { CoordinatorCapacityBytes = each + staging * 5 / 4, Link = Tcp, KvFormat = kv },
                nodes.Select(n => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = each }).ToList(), "k", 2048);
            Assert.True(cluster.Plan.SelectsOnCoordinator(0, plan));
            var tp = cluster.Engine;
            Assert.Equal(kv, tp.KvFormat);
            tp.ExactPrefill = true;
            var a = tp.NewSequence();
            var b = ek.NewSequence();
            var c = e32.NewSequence();
            var la = tp.Prefill(a, prompt);
            var lb = ek.Prefill(b, prompt);
            var lc = e32.Prefill(c, prompt);
            double worst = 0, format = 0, scale = 1;
            void Measure()
            {
                worst = Math.Max(worst, la.Zip(lb).Max(p => Math.Abs(p.First - p.Second)));
                format = Math.Max(format, lb.Zip(lc).Max(p => Math.Abs(p.First - p.Second)));
                scale = Math.Max(scale, lb.Max(x => Math.Abs(x)));
            }
            Measure();
            int t = Sampler.ArgMax(lc);
            for (int s = 0; s < 8; s++)
            {
                la = tp.Step(new[] { a }, [t])[0];
                lb = ek.Step(new[] { b }, [t])[0];
                lc = e32.Step(new[] { c }, [t])[0];
                Measure();
                t = Sampler.ArgMax(lc);
            }
            double bound = 2e-3 * scale + 0.1 * format;
            _out.WriteLine($"{kv} over {nodeCount} nodes: cluster {worst:G3} from one engine at {kv}; {kv} {format:G3} from f32 KV; bound {bound:G3}");
            Assert.True(worst <= bound, $"{kv} over {nodeCount} nodes: {worst:G3}, bound {bound:G3}");
            tp.Release(a);
            ek.Release(b);
            e32.Release(c);
        }
        finally
        {
            foreach (var n in nodes)
            {
                await n.DisposeAsync();
            }
        }
    }
}
