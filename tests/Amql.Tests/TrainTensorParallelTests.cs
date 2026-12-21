using System.Net;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A training run across nodes (docs/tensor-parallel-training-review.md) on clusters of
/// in-process nodes over loopback TCP, each node on its own backend. Every check is against
/// an independent reference:
/// <list type="bullet">
/// <item>the loss and every trained weight's gradient against single-node training on the
/// same batch (the only legitimate difference is the order of sums across shards);</item>
/// <item>central differences of the distributed loss on elements of every trained weight on
/// every node that holds it;</item>
/// <item>several optimiser steps through <see cref="Trainer"/>: losses, weights and both
/// moments against single-node training;</item>
/// <item>checkpoints, resume, export, refusals and a node lost mid-run.</item>
/// </list>
/// </summary>
public class TrainTensorParallelTests
{
    private readonly ITestOutputHelper _output;

    public TrainTensorParallelTests(ITestOutputHelper output) => _output = output;

    internal static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    internal static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };

    /// <summary>
    /// Gradient tolerance, relative to the largest |gradient| of the weight (plus 1e-7 for
    /// all-but-zero weights). The distributed run computes the same terms as one node and
    /// only adds them in another order (partials over nodes, a divided matrix product's inner
    /// sum in pieces). The classical bound for a recursive f32 sum of n terms is n·u
    /// (u = 6e-8); with inner dimensions up to 128 here and a backward chain through four
    /// layers (about ten products deep) that is ≈ 6e-8 · 128 · 10 ≈ 8e-5 of the magnitudes
    /// summed. 1e-4 is that worst-case bound, rounded up; typical errors are far smaller and
    /// are printed.
    /// </summary>
    internal const double GradTolerance = 1e-4;

    /// <summary>The loss is a mean of f32 per-row losses summed in double: the same bound on
    /// the logits it is made from.</summary>
    internal const double LossTolerance = 1e-5;

    /// <summary>A container of an arch-zoo family, and nodes to train it on.</summary>
    internal sealed class Rig : IAsyncDisposable
    {
        private readonly TempDir _dir = new();
        private readonly List<TpNode> _nodes = [];

        public string Path { get; }
        public Vindex3Container Container { get; }
        public OperandStore Store { get; }
        public ComponentOpPlan Plan { get; }
        public TrainCluster? Cluster { get; private set; }

        /// <param name="nvfp4">The container quantised to NVFP4 (nearest rounding) after it is encoded.</param>
        public Rig(string family, bool nvfp4 = false)
        {
            Path = System.IO.Path.Combine(_dir.Path, "c");
            ModelToContainer.Encode(System.IO.Path.Combine(Zoo, family), Path, family,
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            if (nvfp4)
            {
                string f32 = Path + "-f32";
                Directory.Move(Path, f32);
                Amql.Merge.QuantiseContainer.Transform(f32, Path,
                    new Amql.Merge.QuantiseOptions(Amql.Merge.Fp4Format.Nvfp4) { Rounding = Amql.Merge.Fp4Rounding.Nearest });
            }
            Container = Vindex3Container.Open(Path);
            Store = Container.CreateOperandStore();
            Plan = Planner.Plan(Container, "target", Store);
        }

        public string Scratch => _dir.Path;

        /// <summary>Capacities in the proportions of <paramref name="shape"/> with 30% room.</summary>
        public long[] Capacities(double[] shape, TrainSelection selection, double room = 1.3)
        {
            long total = TrainShard.Plan(Plan, Store, selection, [long.MaxValue / 4]).Bytes[0];
            return shape.Select(s => (long)(total * room * s / shape.Sum())).ToArray();
        }

        /// <summary>Starts a node per worker (each training on the backend its factory makes)
        /// and forms the run; node 0 trains on <paramref name="coordinator"/>.</summary>
        public async Task<TrainCluster> Form(double[] shape, IBackend coordinator, Func<int, IBackend> worker, TrainSelection selection,
            int maxSeq = 16, int maxRows = 64, string key = "sesame", Func<int, ShardWorkerHooks?>? hooks = null,
            double room = 1.3, ShardPlan? resumePlan = null, bool nvfp4Aware = false, Nvfp4NativeSettings? nvfp4Native = null,
            StateFormat optimizerState = StateFormat.F32)
        {
            var capacities = Capacities(shape, selection, room);
            for (int i = 1; i < shape.Length; i++)
            {
                int node = i;
                _nodes.Add(TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
                {
                    Key = "sesame", Link = Tcp, Training = new TrainShardHost(() => worker(node)) { Hooks = hooks?.Invoke(node) },
                }));
            }
            var peers = _nodes.Select((n, i) => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = capacities[i + 1] }).ToList();
            Cluster = await TrainCluster.FormAsync(Path, coordinator, selection, maxSeq,
                new TrainClusterOptions
                {
                    CoordinatorCapacityBytes = capacities[0], MaxRows = maxRows, Link = Tcp, ResumePlan = resumePlan, Nvfp4Aware = nvfp4Aware,
                    Nvfp4Native = nvfp4Native, OptimizerState = optimizerState,
                }, peers, key);
            return Cluster;
        }

        public IReadOnlyList<TpNode> Nodes => _nodes;

        public TrainableModel Local(IBackend backend, TrainSelection selection, int maxSeq = 16, bool recompute = true, bool nvfp4Aware = false,
            Nvfp4NativeSettings? nvfp4Native = null) =>
            new(Plan, Store, backend, selection, maxSeq, nvfp4Aware: nvfp4Aware, nvfp4Native: nvfp4Native) { RecomputeLayers = recompute };

        public async ValueTask DisposeAsync()
        {
            Cluster?.Dispose();
            foreach (var n in _nodes)
            {
                await n.DisposeAsync();
            }
            Store.Dispose();
            Container.Dispose();
            _dir.Dispose();
        }
    }

    internal static TokenBatch Batch(int seed, int seqs, int seq, int vocab)
    {
        var rng = new Random(seed);
        var ids = Enumerable.Range(0, seqs * seq).Select(_ => 3 + rng.Next(vocab - 3)).ToArray();
        var targets = Enumerable.Range(0, seqs * seq).Select(_ => 3 + rng.Next(vocab - 3)).ToArray();
        targets[1] = -1;
        return new TokenBatch { Ids = ids, Targets = targets, Batch = seqs, Seq = seq };
    }

    /// <summary>A weight's gradient across the nodes, whole: the slices put together, a
    /// replicated weight's (reduced) gradient from its owner; a weight no node lists (one the
    /// coordinator first touches during the forward pass) from the coordinator.</summary>
    internal static float[] DistributedGrad(TrainCluster cluster, string key) =>
        cluster.Holders(key).Count > 0 ? cluster.Assemble(key, "grad") : cluster.Model.Parameters.Find(key)!.Grad!.ToArray();

    internal static float[] DistributedValue(TrainCluster cluster, string key, string what = "value") =>
        cluster.Holders(key).Count > 0 ? cluster.Assemble(key, what) : ShardTensor(cluster.Model, key, what).ToArray();

    internal static Tensor ShardTensor(TrainableModel m, string key, string what)
    {
        var p = m.Parameters.Find(key)!;
        return what switch { "value" => p.Value, "master" => p.Updated, "grad" => p.Grad!, "m" => p.M!, _ => p.V! };
    }

    /// <summary>Largest |a − b| over a weight, and that relative to the largest |a|.</summary>
    internal static (double Abs, double Rel, double Scale) Diff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0, scale = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs((double)a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs((double)a[i]));
        }
        return (worst, scale == 0 ? (worst == 0 ? 0 : double.PositiveInfinity) : worst / scale, scale);
    }

    /// <summary>
    /// One forward and backward on the cluster and on one node, same batch, same backend
    /// kind for the reference as the coordinator's: the loss and every trained weight's
    /// gradient (replicated weights reduced first) within <paramref name="tolerance"/>.
    /// Returns the worst relative gradient difference.
    /// </summary>
    internal static double CompareGradients(ITestOutputHelper output, Rig rig, TrainCluster cluster, TrainableModel local, TokenBatch batch,
        string what, double tolerance = GradTolerance)
    {
        float w = 1f / batch.TargetCount;
        local.Parameters.ZeroGrads();
        cluster.Model.Parameters.ZeroGrads();
        cluster.ZeroGrads();
        local.ScaleMagnitudes = [];
        double expected = local.Step(batch, w, backward: true);
        var magnitudes = local.ScaleMagnitudes;   // left set: a further pass accumulates into it
        double got = cluster.Model.Step(batch, w, backward: true);
        cluster.ReduceReplicated();
        Assert.True(Math.Abs(expected - got) <= LossTolerance * Math.Abs(expected), $"{what}: loss {got:R} across nodes, {expected:R} on one");
        double worstRel = 0, worstAbs = 0;
        int scalesHeldToOld = 0;
        int compared = 0;
        foreach (var p in local.Parameters.Trainable)
        {
            var reference = p.Grad!.ToArray();
            var distributed = DistributedGrad(cluster, p.Key);
            var (abs, rel, scale) = Diff(reference, distributed);
            compared++;
            worstAbs = Math.Max(worstAbs, abs);
            if (scale > 0)
            {
                worstRel = Math.Max(worstRel, rel);
            }
            if (reference.Length == 1 && magnitudes.TryGetValue(p.Key, out double summed))
            {
                // A one-value reduction (an output scale): the error model is 1e-4 of the magnitudes summed, Σ|dy·x|,
                // which |g| understates where the terms cancel (a scale feeding a norm that ignores its input's scale).
                output.WriteLine($"{what}: '{p.Key}' g {reference[0]:G4}, Σ|dy·x| {summed:G4}, Δ {abs:G3}");
                Assert.True(abs <= tolerance * summed + 1e-7, $"{what}: '{p.Key}' gradient differs by {abs:G3} (Σ|dy·x| {summed:G3})");
                scalesHeldToOld += abs <= tolerance * scale + 1e-7 ? 1 : 0;
                continue;
            }
            Assert.True(abs <= tolerance * scale + 1e-7, $"{what}: '{p.Key}' gradient differs by {abs:G3} (largest |g| {scale:G3}, relative {rel:G3})");
        }
        if (magnitudes.Count > 0)
        {
            // The rule is not vacuous: every output scale but the last layer's (which the final norm cancels) still
            // meets the old bound.
            Assert.True(scalesHeldToOld >= magnitudes.Count - 1, $"{what}: only {scalesHeldToOld} of {magnitudes.Count} output scales meet the old bound");
        }
        // A replicated weight's reduced gradient is on its owner (compared above); the other
        // copies' are zero, so the norm counts it once.
        foreach (var (key, owner) in cluster.Replicated)
        {
            foreach (var (node, p) in cluster.Holders(key))
            {
                if (p.Trainable && node != owner)
                {
                    Assert.All(cluster.Read(node, key, "grad"), g => Assert.Equal(0f, g));
                }
            }
        }
        Assert.Equal(local.Parameters.Trainable.Count(), cluster.Keys.Count(k => cluster.Holders(k)[0].Param.Trainable) +
            cluster.Model.Parameters.Trainable.Count(p => cluster.Holders(p.Key).Count == 0));
        output.WriteLine($"{what}: loss {got:R} vs {expected:R} (Δ {Math.Abs(got - expected):G3}); {compared} weights, " +
                         $"worst gradient Δ {worstAbs:G3}, worst relative {worstRel:G3} (tolerance {tolerance:G3})");
        return worstRel;
    }

    /// <summary>The shapes: family, capacities (coordinator first), and what each exercises.</summary>
    public static TheoryData<string, double[]> Shapes() => new()
    {
        { "qwen3", new[] { 1.0, 1.0 } },             // attention by KV-head groups, the FFN by 32-row units; per-head q/k norms replicated
        { "qwen3", new[] { 1.0, 1.0, 1.0 } },        // two KV groups over three nodes: one holds none of an attention
        { "qwen3", new[] { 3.0, 1.0 } },             // uneven
        { "qwen3_5-gdn", new[] { 1.0, 1.0 } },       // linear attention whole on a node, gated attention split per head
        { "qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 } },  // whole operators on the workers
        { "llama-bias", new[] { 1.0, 1.0 } },        // q/k/v biases divided, the o and down biases on one node
        { "gemma4-moe", new[] { 1.0, 1.0, 1.0 } },   // routed experts beside a dense FFN, whole on a node; the residual as a second input
        { "mixtral", new[] { 1.0, 1.0 } },           // routed experts, whole
        { "qwen4_exp-gdn-tiny", new[] { 1.0, 1.0 } },        // the gated residual, PLE and final mixer on the coordinator; QSA and the sigmoid GDN gate divided
        { "qwen4_exp-gdn-tiny", new[] { 0.6, 1.0, 1.0 } },   // whole operators (a routed FFN with its shared expert) on the workers
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task Gradients_Match_Single_Node_Cpu(string family, double[] shape)
    {
        await using var rig = new Rig(family);
        var selection = new TrainSelection();
        var cluster = await rig.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
        _output.WriteLine(cluster.Plan.Describe());
        var batch = Batch(3, 2, 9, Math.Min(rig.Plan.Output!.VocabSize, 120));
        foreach (bool recompute in new[] { true, false })
        {
            using var local = rig.Local(new CpuBackend(2), selection, recompute: recompute);
            cluster.Model.RecomputeLayers = recompute;
            CompareGradients(_output, rig, cluster, local, batch, $"{family} [{string.Join(",", shape)}] recompute={recompute}");
            // A second pass accumulates onto the first: gradients add over micro-batches.
            float w = 1f / batch.TargetCount;
            var second = Batch(4, 2, 9, Math.Min(rig.Plan.Output!.VocabSize, 120));
            double a = local.Step(second, w, backward: true);
            double b = cluster.Model.Step(second, w, backward: true);
            cluster.ReduceReplicated();
            Assert.True(Math.Abs(a - b) <= LossTolerance * Math.Abs(a));
            foreach (var p in local.Parameters.Trainable)
            {
                var (abs, _, scale) = Diff(p.Grad!.ToArray(), DistributedGrad(cluster, p.Key));
                // An output scale: 1e-4 of the magnitudes its gradient sums over both passes (see CompareGradients).
                double bound = local.ScaleMagnitudes!.TryGetValue(p.Key, out double summed) ? summed : scale;
                Assert.True(abs <= GradTolerance * bound + 1e-7, $"accumulated '{p.Key}' differs by {abs:G3} of {bound:G3}");
            }
        }
        if (family == "gemma4-moe")
        {
            // The case it is here for: a worker runs a routed FFN whole.
            Assert.Contains(Enumerable.Range(0, rig.Plan.Layers.Count), l => rig.Plan.Layers[l].Ffn?.Routed is not null &&
                Enumerable.Range(1, shape.Length - 1).Any(n => cluster.Plan.Ffn(l, n).Kind == ShardKind.Whole));
        }
        if (family == "qwen3")
        {
            Assert.NotEmpty(cluster.Replicated);
        }
    }

    public static TheoryData<string, string[], string[]> Selections() => new()
    {
        { "qwen3", Array.Empty<string>(), new[] { "self_attn" } },        // --freeze the attention: the FFN and norms train
        { "qwen3", new[] { "mlp", "norm" }, Array.Empty<string>() },      // --train-only the FFN and the norms
        { "qwen3", Array.Empty<string>(), new[] { "embed", @"/0\.input_layernorm" } },     // layer 0's mixer input wants no gradient (its weights do)
        { "qwen3", Array.Empty<string>(), new[] { "embed", @"/0\.input_layernorm", @"/0\.self_attn" } }, // layer 0's mixer wants no backward at all
        { "gemma4-moe", new[] { "experts" }, Array.Empty<string>() },     // only the routed experts
    };

    [Theory]
    [MemberData(nameof(Selections))]
    public async Task Selections_Apply_On_Every_Node(string family, string[] include, string[] exclude)
    {
        await using var rig = new Rig(family);
        var selection = TrainSelection.From(include, exclude);
        var cluster = await rig.Form([1.0, 1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), selection);
        using var local = rig.Local(new CpuBackend(2), selection);
        foreach (var key in cluster.Keys)
        {
            foreach (var (node, p) in cluster.Holders(key))
            {
                Assert.True(p.Trainable == selection.Trains(key), $"node {node}: '{key}' trained {p.Trainable}");
            }
        }
        var batch = Batch(5, 2, 9, Math.Min(rig.Plan.Output!.VocabSize, 120));
        CompareGradients(_output, rig, cluster, local, batch, $"{family} +[{string.Join(",", include)}] -[{string.Join(",", exclude)}]");
    }

    /// <summary>
    /// Central differences of the loss computed across the nodes, on every trained weight
    /// as each node holds it: for each node's part, the element with the largest gradient
    /// and one more, perturbed on that node alone (a replicated weight is one weight: it is
    /// perturbed on all its holders together and checked against the reduced gradient). The
    /// tolerances and the retry with a wider step are TrainArchTests'.
    /// </summary>
    [Theory]
    [InlineData("qwen3", new[] { 1.0, 1.0, 1.0 })]
    [InlineData("qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 })]
    [InlineData("llama-bias", new[] { 1.0, 1.0 })]
    [InlineData("gemma4-moe", new[] { 1.0, 1.0, 1.0 })]
    [InlineData("mixtral", new[] { 1.0, 1.0 })]
    public async Task Gradients_Match_Central_Differences_On_Every_Node(string family, double[] shape)
    {
        await using var rig = new Rig(family);
        var cluster = await rig.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), new TrainSelection());
        var model = cluster.Model;
        var batch = Batch(7, 2, 9, Math.Min(rig.Plan.Output!.VocabSize, 120));
        float w = 1f / batch.TargetCount;
        model.Parameters.ZeroGrads();
        cluster.ZeroGrads();
        model.Step(batch, w, backward: true);
        cluster.ReduceReplicated();
        cluster.Choices("record");
        model.Step(batch, w, backward: false);
        cluster.Choices("replay");

        var rng = new Random(11);
        int probed = 0, failed = 0;
        var nodesProbed = new HashSet<int>();
        var failures = new List<string>();
        double Loss() => model.Step(batch, w, backward: false);
        foreach (var key in cluster.Keys.Where(k => cluster.Holders(k)[0].Param.Trainable))
        {
            var holders = cluster.Holders(key);
            bool replicated = cluster.Replicated.ContainsKey(key);
            // One probe set per node's part; a replicated weight once, on all its holders.
            foreach (var (node, _) in replicated ? holders.Take(1) : holders)
            {
                var grad = cluster.Read(node, key, "grad");
                var values = cluster.Read(node, key, "value");
                int top = 0;
                for (int i = 1; i < grad.Length; i++)
                {
                    if (Math.Abs(grad[i]) > Math.Abs(grad[top])) top = i;
                }
                if (grad[top] == 0)
                {
                    continue;
                }
                foreach (int j in new[] { top, rng.Next(values.Length) })
                {
                    float keep = values[j];
                    void Set(float v)
                    {
                        values[j] = v;
                        foreach (var (n, _) in replicated ? holders : [(node, null!)])
                        {
                            cluster.Write(n, key, "value", values);
                        }
                    }
                    double Numeric(double h)
                    {
                        Set((float)(keep + h));
                        double up = Loss();
                        Set((float)(keep - h));
                        double down = Loss();
                        Set(keep);
                        return (up - down) / (2 * h);
                    }
                    double step = Math.Max(1e-3, 1e-3 * Math.Abs(keep));
                    double numeric = Numeric(step);
                    double err = Math.Abs(numeric - grad[j]);
                    if (err > 2e-4 + 3e-2 * Math.Abs(numeric))
                    {
                        double wider = Numeric(10 * step);
                        if (Math.Abs(wider - grad[j]) < err)
                        {
                            numeric = wider;
                            err = Math.Abs(numeric - grad[j]);
                        }
                    }
                    probed++;
                    nodesProbed.Add(node);
                    if (err > 2e-4 + 3e-2 * Math.Abs(numeric))
                    {
                        failed++;
                        failures.Add($"node {node} '{key}'[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6}");
                    }
                }
            }
        }
        _output.WriteLine($"{family}: {probed} probes on nodes {string.Join(",", nodesProbed.Order())}, {failed} outside tolerance");
        foreach (var line in failures.Take(40))
        {
            _output.WriteLine("  " + line);
        }
        Assert.Equal(shape.Length, nodesProbed.Count);
        Assert.True(failed <= Math.Max(1, probed / 100), $"{failed} of {probed} probes disagree:\n" + string.Join("\n", failures.Take(20)));
    }

    /// <summary>
    /// What each node loads: every weight a node holds is, bit for bit, its slice of the
    /// weight single-node training loads (rows, columns, a vector's elements), the slices of
    /// a weight tile it exactly (checked when the cluster forms), and assembled they are the
    /// whole weight. A node holds no weight it has no part of an operator for.
    /// </summary>
    [Theory]
    [InlineData("qwen3", new[] { 1.0, 1.0, 1.0 })]
    [InlineData("qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 })]
    [InlineData("llama-bias", new[] { 3.0, 1.0 })]
    [InlineData("gemma4-moe", new[] { 1.0, 1.0, 1.0 })]
    public async Task Each_Node_Holds_Exactly_Its_Slices(string family, double[] shape)
    {
        await using var rig = new Rig(family);
        var selection = new TrainSelection();
        var cluster = await rig.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
        using var local = rig.Local(new CpuBackend(2), selection);
        int sliced = 0;
        foreach (var key in cluster.Keys)
        {
            var whole = local.Parameters.Find(key)!.Value.ToArray();
            Assert.Equal(whole, cluster.Assemble(key, "value"));
            var (_, cols) = cluster.WholeShape(key);
            foreach (var (node, p) in cluster.Holders(key))
            {
                Assert.Equal(TrainCluster.Cut(whole, cols, p), cluster.Read(node, key, "value"));
                sliced += p.Slice is null ? 0 : 1;
            }
        }
        Assert.True(sliced > 0);
        Assert.Equal(local.Parameters.All.Select(p => p.Key).Order(StringComparer.Ordinal), cluster.Keys);
        // Workers hold no embedding, head, final norm or layer norm (the norms an operator has
        // inside it, such as the experts' own norms beside a dense FFN, go with the operator).
        var coordinatorOnly = new List<OperandRef?> { rig.Plan.Embedding!.Table, rig.Plan.Embedding.NormWeight, rig.Plan.Output!.Projection, rig.Plan.FinalNorm?.Weight };
        foreach (var l in rig.Plan.Layers)
        {
            coordinatorOnly.AddRange(new[] { l.PreAttentionNorm, l.PostAttentionNorm, l.PreFfnNorm, l.PostFfnNorm }.Select(n => n?.Weight));
        }
        foreach (var r in coordinatorOnly.OfType<OperandRef>())
        {
            Assert.All(cluster.Holders(r.ObjectId + "/" + r.TensorName), h => Assert.Equal(0, h.Node));
        }
    }

    // ── refusals ─────────────────────────────────────────────────────────

    [Theory]
    [InlineData("inkling2_loop", "runs by visit")]
    public async Task Models_That_Cannot_Be_Divided_Are_Refused_By_Name(string family, string reason)
    {
        await using var rig = new Rig(family);
        var why = TrainShard.Refusal(rig.Plan);
        Assert.NotNull(why);
        Assert.Contains(reason, why);
        _output.WriteLine($"{family}: {why}");
        var e = await Assert.ThrowsAsync<UnsupportedOperatorException>(() =>
            rig.Form([1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), new TrainSelection()));
        Assert.Contains(why, e.Message);
    }

    /// <summary>Qwen4's gated residual, final mixer and n-gram embedding are the
    /// coordinator's whole: no worker holds a piece of them.</summary>
    [Fact]
    public async Task Qwen4_Gated_Residual_And_Ngram_Are_The_Coordinators()
    {
        await using var rig = new Rig("qwen4_exp-gdn-tiny");
        var selection = new TrainSelection();
        var cluster = await rig.Form([1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), selection);
        var operands = new List<OperandRef?> { rig.Plan.FinalMixer!.Down, rig.Plan.FinalMixer.Up, rig.Plan.FinalMixer.Inject, rig.Plan.FinalMixer.Norm };
        foreach (var l in rig.Plan.Layers)
        {
            foreach (var hc in new[] { l.MixerHyperConnection, l.FfnHyperConnection })
            {
                operands.AddRange(new[] { hc!.Down, hc.Up, hc.Inject, hc.Norm });
            }
            if (l.Ngram is { } ng)
            {
                operands.AddRange(new[] { ng.KeyProj, ng.ValueProj, ng.NormKey, ng.NormQuery, ng.NormConv, ng.Conv });
                operands.AddRange(ng.Shards);
            }
        }
        foreach (var r in operands.OfType<OperandRef>())
        {
            var holders = cluster.Holders(r.ObjectId + "/" + r.TensorName);
            Assert.NotEmpty(holders);
            Assert.All(holders, h => Assert.Equal(0, h.Node));
        }
    }

    [Fact]
    public void Coverage_Names_What_Divides_And_What_Goes_Whole()
    {
        using var dir = new TempDir();
        foreach (var family in new[] { "qwen3", "qwen3_5-gdn", "gemma4-moe", "inkling2_loop" })
        {
            string path = Path.Combine(dir.Path, family);
            ModelToContainer.Encode(Path.Combine(Zoo, family), path, family, new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var lines = TrainShard.Coverage(plan, store);
            _output.WriteLine($"{family}:\n  " + string.Join("\n  ", lines));
            if (family == "inkling2_loop")
            {
                Assert.Contains(lines, l => l.Contains("refused") && l.Contains("runs by visit"));
            }
            else
            {
                Assert.Contains(lines, l => l.StartsWith("supported", StringComparison.Ordinal));
            }
        }
    }

    [Fact]
    public async Task A_Node_Without_A_Training_Host_Or_The_Key_Refuses()
    {
        await using var rig = new Rig("qwen3");
        var selection = new TrainSelection();
        var capacities = rig.Capacities([1.0, 1.0], selection);
        await using (var plain = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp }))
        {
            var e = await Assert.ThrowsAsync<TpException>(() => TrainCluster.FormAsync(rig.Path, new CpuBackend(2), selection, 16,
                new TrainClusterOptions { CoordinatorCapacityBytes = capacities[0], MaxRows = 64, Link = Tcp },
                [new TpPeer { EndPoint = plain.EndPoint, CapacityBytes = capacities[1] }], "sesame"));
            Assert.Contains("no training memberships", e.Message);
            Assert.Empty(plain.Memberships);
        }
        await using (var keyed = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0),
                         new TpNodeOptions { Key = "sesame", Link = Tcp, Training = new TrainShardHost(() => new CpuBackend(2)) }))
        {
            var e = await Assert.ThrowsAsync<TpException>(() => TrainCluster.FormAsync(rig.Path, new CpuBackend(2), selection, 16,
                new TrainClusterOptions { CoordinatorCapacityBytes = capacities[0], MaxRows = 64, Link = Tcp },
                [new TpPeer { EndPoint = keyed.EndPoint, CapacityBytes = capacities[1] }], "not-sesame"));
            Assert.Contains("key", e.Message);
        }
    }

    /// <summary>
    /// Training counts a norm like any other trained weight: its f32 value beside its gradient
    /// and both AdamW moments (16 bytes an element); a frozen one counts its value alone (4).
    /// Inference supplies no ElementBytesOf and still counts 4.
    /// </summary>
    [Fact]
    public async Task A_Trained_Norm_Is_Counted_At_Its_Gradient_And_Moments()
    {
        await using var rig = new Rig("qwen3");
        var norm = rig.Plan.FinalNorm;
        Assert.NotNull(norm);
        var trained = TrainShard.PlanOptions(rig.Store, new TrainSelection());
        var frozen = TrainShard.PlanOptions(rig.Store, TrainSelection.From([], [".*"]));
        Assert.Equal(16, trained.ElementBytesOf!(norm.Weight));
        Assert.Equal(4, frozen.ElementBytesOf!(norm.Weight));
        // And the plan counts it: with every weight trained the coordinator's fixed pieces grow.
        var allTrained = TrainShard.Plan(rig.Plan, rig.Store, new TrainSelection(), [long.MaxValue / 4]);
        var noneTrained = TrainShard.Plan(rig.Plan, rig.Store, TrainSelection.From([], [".*"]), [long.MaxValue / 4]);
        Assert.True(allTrained.FixedBytes > noneTrained.FixedBytes);
    }
}
