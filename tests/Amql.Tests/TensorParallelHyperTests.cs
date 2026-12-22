using System.Net;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Qwen4 (the gated residual, PLE, QSA, the sigmoid GDN gate and a shared expert)
/// across nodes: the hyper reads and writes, the final mixer and the n-gram
/// embedding whole on the coordinator, the operators divided as on any model
/// (docs/qwen4-device-tp.md). Against the single engine at exact prefill and f32
/// KV: prompts within and past the indexer's budget, steps, mark and rewind, a
/// verify and accepting two rows (the n-gram histories snap and restore with the
/// GDN state), a fork, a batch of three, a saved mark restored from every node's
/// pages. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class TensorParallelHyperTests : IDisposable
{
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };
    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private double _worst;

    public TensorParallelHyperTests(ITestOutputHelper output)
    {
        _out = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _out.WriteLine($"largest logit difference against the single engine, relative to its largest logit: {_worst:G3}");
    }

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private void Close(ReadOnlySpan<float> cluster, ReadOnlySpan<float> single, string what, double tolerance = 2e-3)
    {
        Assert.Equal(single.Length, cluster.Length);
        double scale = 1, worst = 0;
        for (int i = 0; i < single.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(single[i]));
            worst = Math.Max(worst, Math.Abs(cluster[i] - single[i]));
        }
        double d = worst / scale;
        _worst = Math.Max(_worst, d);
        Assert.True(d <= tolerance, $"{what}: {d:G3} of the largest logit");
    }

    public static TheoryData<double[], ShardDivisions> Shapes() => new()
    {
        { new[] { 1.0, 1.0 }, ShardDivisions.All },        // experts divided, the shared expert with the first holder
        { new[] { 1.0, 1.0, 1.0 }, ShardDivisions.All },   // a node holding none of a layer's mixer
        { new[] { 0.6, 1.0, 1.0 }, ShardDivisions.All },   // whole operators on the workers
        { new[] { 1.0, 1.0 }, ShardDivisions.None },       // every operator whole on a node
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task A_Cluster_Gives_The_Single_Engines_Logits(double[] shape, ShardDivisions divisions)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), containerDir, "qwen4_exp-gdn-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        int[] Prompt(int length, int salt = 0) => Enumerable.Range(0, length).Select(i => ids[(i + salt) % ids.Length]).ToArray();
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

            // The gated residual and the n-gram embedding are the coordinator's; a worker's
            // plan keeps the final mixer only for the hidden size and stream count.
            var coordinatorSlice = ShardSlicer.Slice(plan, shardPlan, 0);
            Assert.All(coordinatorSlice.Plan.Layers, l =>
            {
                Assert.NotNull(l.MixerHyperConnection);
                Assert.NotNull(l.FfnHyperConnection);
            });
            Assert.NotNull(coordinatorSlice.Plan.Layers[plan.Layers.ToList().FindIndex(l => l.Ngram is not null)].Ngram);
            if (shape.Length > 1)
            {
                var workerSlice = ShardSlicer.Slice(plan, shardPlan, 1);
                Assert.All(workerSlice.Plan.Layers, l =>
                {
                    Assert.Null(l.MixerHyperConnection);
                    Assert.Null(l.FfnHyperConnection);
                    Assert.Null(l.Ngram);
                });
                Assert.NotNull(workerSlice.Plan.FinalMixer);
            }

            var tp = cluster.Engine;
            using var session = new DecodeSession(plan, store);
            var local = session.DeviceEngine()!;
            tp.ExactPrefill = local.ExactPrefill = true;
            string name = $"qwen4 {string.Join(":", shape)} {divisions}";

            foreach (int length in new[] { 5, 700 })
            {
                var prompt = Prompt(length);
                var a = tp.NewSequence();
                var b = local.NewSequence();
                var lb = local.Prefill(b, prompt);
                Close(tp.Prefill(a, prompt), lb, $"{name}: {length}-token prompt");
                tp.Mark(a);
                local.Mark(b);
                int token = Prompt(1, salt: 5)[0];
                for (int step = 0; step < 6; step++)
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

                    // A second mark beside the first, on every node: back to the later, then to the earlier.
                    tp.Mark(a, keepEarlier: true);
                    local.Mark(b, keepEarlier: true);
                    Assert.Equal(700, a.EarlierMarkedAt);
                    foreach (bool earlier in new[] { false, true })
                    {
                        Close(tp.Step(new[] { a }, [6])[0], local.Step(new[] { b }, [6])[0], $"{name}: past the marks");
                        tp.Rewind(a, earlier);
                        local.Rewind(b, earlier);
                        Close(tp.Step(new[] { a }, [7])[0], local.Step(new[] { b }, [7])[0], $"{name}: back at the {(earlier ? "earlier" : "later")} mark");
                    }
                }
                if (length == 5)
                {
                    // Back to the mark, a longer continuation, a verify across rows the
                    // n-gram conv and token histories must snap and restore.
                    tp.Rewind(a);
                    local.Rewind(b);
                    var more = Prompt(9, salt: 6);
                    var rb = local.Prefill(b, more);
                    Close(tp.Prefill(a, more), rb, $"{name}: after a rewind");
                    int again = Sampler.ArgMax(rb);
                    int[] rows = [again, more[0], more[1], more[2]];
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

            // A batch of three sequences stepping together.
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
}
