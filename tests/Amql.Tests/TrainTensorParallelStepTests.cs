using System.Net;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

using static Amql.Tests.TrainTensorParallelTests;

namespace Amql.Tests;

/// <summary>
/// Optimiser steps across nodes through <see cref="Trainer"/> (docs/tensor-parallel-training-review.md):
/// losses, gradient norms, weights and both moments against single-node training; replicated
/// weights identical on every holder; a non-finite step dropped on every node.
/// </summary>
public class TrainTensorParallelStepTests
{
    private readonly ITestOutputHelper _output;

    public TrainTensorParallelStepTests(ITestOutputHelper output) => _output = output;

    /// <summary>Runs <see cref="Trainer"/> on <paramref name="model"/> with the identity
    /// test's options (clipping on every step, weight decay, warm-up, accumulation of two
    /// micro-batches, evaluation) and returns the state.</summary>
    internal static TrainState RunTrainer(TrainableModel model, string family, string outDir, bool recompute, PauseControl? pause = null,
        TrainState? resume = null, Action<string, object>? log = null, int vocab = 120)
    {
        var options = TrainLocalIdentityTests.Options(0.05, recompute, []);
        var train = TrainLocalIdentityTests.Sequences(5, 10, 13, vocab);
        var eval = TrainLocalIdentityTests.Sequences(6, 3, 13, vocab);
        var state = resume ?? new TrainState { Model = family, Options = options };
        return new Trainer(model, state, train, eval, outDir, log ?? ((_, _) => { })).Run(pause ?? new PauseControl());
    }

    /// <summary>
    /// Weights after several AdamW steps. AdamW divides by √v̂, so an element whose gradient
    /// is at the level of the rounding differences can move differently (in the extreme, a
    /// sign flipped by rounding moves it by up to 2·lr a step): such elements are counted and
    /// printed. Every element must be within the gradient tolerance relative to the weight's
    /// largest value (<see cref="GradTolerance"/>), plus 1e-6.
    /// </summary>
    internal static (double Worst, int Over) CompareTensors(ITestOutputHelper output, string what, IEnumerable<(string Key, float[] Expected, float[] Got)> tensors)
    {
        double worst = 0;
        int over = 0, count = 0;
        foreach (var (key, expected, got) in tensors)
        {
            var (abs, _, scale) = Diff(expected, got);
            worst = Math.Max(worst, abs);
            count++;
            if (abs > GradTolerance * scale + 1e-6)
            {
                over++;
                output.WriteLine($"  {what} '{key}': Δ {abs:G3} of {scale:G3}");
            }
        }
        output.WriteLine($"{what}: {count} tensors, worst Δ {worst:G3}, {over} beyond {GradTolerance:G3} relative + 1e-6");
        return (worst, over);
    }

    [Theory]
    [InlineData("qwen3", new[] { 1.0, 1.0 }, true)]
    [InlineData("qwen3", new[] { 1.0, 1.0, 1.0 }, false)]
    [InlineData("qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 }, false)]
    [InlineData("llama-bias", new[] { 1.0, 1.0 }, true)]
    [InlineData("mixtral", new[] { 1.0, 1.0 }, true)]
    public async Task Steps_Match_Single_Node(string family, double[] shape, bool recompute)
    {
        await using var rig = new Rig(family);
        var selection = new TrainSelection();
        var cluster = await rig.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
        cluster.Model.RecomputeLayers = recompute;
        using var local = rig.Local(new CpuBackend(2), selection, recompute: recompute);
        var expected = RunTrainer(local, family, Path.Combine(rig.Scratch, "local"), recompute);
        var got = RunTrainer(cluster.Model, family, Path.Combine(rig.Scratch, "tp"), recompute);
        Assert.Equal(expected.History.Count, got.History.Count);
        for (int i = 0; i < expected.History.Count; i++)
        {
            var (e, g) = (expected.History[i], got.History[i]);
            _output.WriteLine($"step {e.Step}: loss {g.Loss:R} vs {e.Loss:R} (Δ {Math.Abs(g.Loss - e.Loss):G3}); |g| {g.GradNorm:R} vs {e.GradNorm:R}");
            Assert.True(Math.Abs(e.Loss - g.Loss) <= GradTolerance * Math.Abs(e.Loss), $"step {e.Step}: loss {g.Loss} across nodes, {e.Loss} on one");
            Assert.True(Math.Abs(e.GradNorm - g.GradNorm) <= GradTolerance * e.GradNorm, $"step {e.Step}: |g| {g.GradNorm} across nodes, {e.GradNorm} on one");
            Assert.True(e.GradNorm > 0.05, "the run is meant to clip on every step");
        }
        Assert.True(Math.Abs(expected.BestEval!.Value - got.BestEval!.Value) <= GradTolerance * expected.BestEval.Value);
        var keys = local.Parameters.Trainable.Select(p => p.Key).ToList();
        foreach (var what in new[] { "value", "m", "v" })
        {
            var (_, over) = CompareTensors(_output, $"{family} {what}", keys.Select(k =>
                (k, ShardTensor(local, k, what).ToArray(), DistributedValue(cluster, k, what))));
            Assert.Equal(0, over);
        }
        // Replicated weights: every copy the owner's, bit for bit.
        foreach (var (key, owner) in cluster.Replicated)
        {
            foreach (var what in new[] { "value", "m", "v" })
            {
                var reference = cluster.Read(owner, key, what);
                foreach (var (node, _) in cluster.Holders(key))
                {
                    Assert.Equal(reference, cluster.Read(node, key, what));
                }
            }
        }
    }

    /// <summary>A step whose gradient is not finite on one worker is dropped on every node:
    /// no weight or moment anywhere changes.</summary>
    [Fact]
    public async Task A_Non_Finite_Step_Is_Dropped_On_Every_Node()
    {
        await using var rig = new Rig("qwen3");
        var cluster = await rig.Form([1.0, 1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), new TrainSelection());
        // A worker's weight made infinite: its partial, the loss and the gradients follow.
        var (node, p) = cluster.Holders(cluster.Keys.First(k => k.Contains("mlp.up_proj") && cluster.Holders(k).Any(h => h.Node == 2)))
            .First(h => h.Node == 2);
        var values = cluster.Read(node, p.Key, "value");
        values[0] = float.PositiveInfinity;
        cluster.Write(node, p.Key, "value", values);
        var before = cluster.Keys.ToDictionary(k => k, k => cluster.Holders(k).Select(h => cluster.Read(h.Node, k, "value")).ToList());
        var messages = new List<string>();
        var options = TrainLocalIdentityTests.Options(0.05, true, []);
        options.Steps = 1;
        options.EvalEvery = 0;
        var state = new TrainState { Model = "qwen3", Options = options };
        var done = new Trainer(cluster.Model, state, TrainLocalIdentityTests.Sequences(5, 10, 13, 120), [], Path.Combine(rig.Scratch, "run"),
            (kind, payload) => messages.Add(kind)).Run(new PauseControl());
        Assert.Contains("skip", messages);
        Assert.DoesNotContain("step", messages);
        Assert.Equal(1, done.Step);
        foreach (var key in cluster.Keys.Where(k => cluster.Holders(k)[0].Param.Trainable))
        {
            var holders = cluster.Holders(key);
            for (int i = 0; i < holders.Count; i++)
            {
                Assert.Equal(before[key][i], cluster.Read(holders[i].Node, key, "value"));
                Assert.All(cluster.Read(holders[i].Node, key, "m"), m => Assert.Equal(0f, m));
                Assert.All(cluster.Read(holders[i].Node, key, "v"), v => Assert.Equal(0f, v));
            }
        }
    }
}

/// <summary>
/// Tensor-parallel training with nodes on the CUDA backend, in this process: one node on the
/// device and the others managed (the training kernels keep one native context per process,
/// so two in-process device nodes would share its handles from two threads; device on every
/// node is checked with worker processes, through <c>train check --tp-local</c>). Without a
/// device these return at once, as the repository's other device tests do.
/// </summary>
[Collection("gpu")]
public class TrainTensorParallelCudaTests
{
    private readonly ITestOutputHelper _output;

    public TrainTensorParallelCudaTests(ITestOutputHelper output) => _output = output;

    private static IBackend? Cuda() => CudaBackend.TryCreate(out _);

    /// <summary>The managed against the device backend: TrainArchTests' tolerance for the
    /// same model on the two backends (3e-3 of the largest gradient).</summary>
    private const double CrossBackend = 3e-3;

    public static TheoryData<string, double[], bool> Shapes() => new()
    {
        { "qwen3", new[] { 1.0, 1.0 }, true },              // the coordinator on the device, the worker managed
        { "qwen3", new[] { 1.0, 1.0 }, false },             // the coordinator managed, the worker on the device
        { "qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 }, true },   // linear attention whole on a managed worker
        { "qwen3_5-gdn", new[] { 0.6, 1.0 }, false },       // ... and on a device worker
        { "gemma4-moe", new[] { 1.0, 1.0, 1.0 }, true },    // routed experts beside a dense FFN, whole on a managed worker
    };

    /// <summary>Gradients against single-node training on the coordinator's backend, and
    /// against single-node training on the other backend.</summary>
    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task Gradients_Match_Single_Node_Across_Backends(string family, double[] shape, bool coordinatorOnDevice)
    {
        using (var probe = Cuda())
        {
            if (probe is null)
            {
                return;
            }
        }
        await using var rig = new TrainTensorParallelTests.Rig(family);
        var selection = new TrainSelection();
        var cluster = await rig.Form(shape, coordinatorOnDevice ? Cuda()! : new CpuBackend(2),
            node => !coordinatorOnDevice && node == 1 ? Cuda()! : new CpuBackend(2), selection);
        var batch = TrainTensorParallelTests.Batch(3, 2, 9, Math.Min(rig.Plan.Output!.VocabSize, 120));
        string what = $"{family} [{string.Join(",", shape)}] coordinator on {(coordinatorOnDevice ? "cuda" : "cpu")}";
        using (var cpu = rig.Local(new CpuBackend(2), selection))
        {
            TrainTensorParallelTests.CompareGradients(_output, rig, cluster, cpu, batch, what + " vs one node on cpu", CrossBackend);
        }
        using (var gpu = rig.Local(Cuda()!, selection))
        {
            TrainTensorParallelTests.CompareGradients(_output, rig, cluster, gpu, batch, what + " vs one node on cuda", CrossBackend);
        }
    }

    /// <summary>Steps with a device coordinator and managed workers: losses within the
    /// cross-backend tolerance of single-node training on the device, and every replicated
    /// weight's copies identical bit for bit on both backends (the owner's are copied).</summary>
    [Fact]
    public async Task Steps_On_Mixed_Backends_Keep_Replicas_Identical()
    {
        using (var probe = Cuda())
        {
            if (probe is null)
            {
                return;
            }
        }
        await using var rig = new TrainTensorParallelTests.Rig("qwen3");
        var selection = new TrainSelection();
        var cluster = await rig.Form([1.0, 1.0, 1.0], Cuda()!, _ => new CpuBackend(2), selection);
        using var local = rig.Local(Cuda()!, selection);
        var expected = TrainTensorParallelStepTests.RunTrainer(local, "qwen3", Path.Combine(rig.Scratch, "local"), true);
        var got = TrainTensorParallelStepTests.RunTrainer(cluster.Model, "qwen3", Path.Combine(rig.Scratch, "tp"), true);
        for (int i = 0; i < expected.History.Count; i++)
        {
            var (e, g) = (expected.History[i], got.History[i]);
            _output.WriteLine($"step {e.Step}: loss {g.Loss:R} vs {e.Loss:R} (Δ {Math.Abs(g.Loss - e.Loss):G3})");
            Assert.True(Math.Abs(e.Loss - g.Loss) <= CrossBackend * Math.Abs(e.Loss));
        }
        Assert.NotEmpty(cluster.Replicated);
        foreach (var (key, owner) in cluster.Replicated)
        {
            foreach (var what in new[] { "value", "m", "v" })
            {
                var reference = cluster.Read(owner, key, what);
                foreach (var (node, _) in cluster.Holders(key))
                {
                    Assert.Equal(reference, cluster.Read(node, key, what));
                }
            }
        }
    }
}
