using Amql.Inference;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

using static Amql.Tests.TrainTensorParallelStepTests;
using static Amql.Tests.TrainTensorParallelTests;

namespace Amql.Tests;

/// <summary>
/// Native NVFP4 training across nodes: each node holds its slices of an NVFP4 weight as codes with their share of the
/// block scales, and steps its own units. The references are single-node native training given the same gradients
/// (with elementwise state and nearest rounding, which draw nothing and pack nothing per block, so must agree bit for
/// bit), and a cluster's own checkpoint (restored state node by node, a patch that bakes with nothing lost).
/// </summary>
public class TrainTensorParallelNvfp4NativeTests
{
    private readonly ITestOutputHelper _output;

    public TrainTensorParallelNvfp4NativeTests(ITestOutputHelper output) => _output = output;

    /// <summary>A replicated native weight's summed gradient, written back to its node all zero, still steps (moment
    /// and weight decay), as one node steps a unit a backward reached whatever its gradient.</summary>
    [Fact]
    public void An_All_Zero_Summed_Gradient_Still_Steps_The_Unit()
    {
        var b = new CpuBackend(1);
        var unit = new Nvfp4Unit
        {
            FirstRow = 0, Rows = 2, Cols = 16, Global = 1f,
            Codes = PackedBytes.Upload(b, new byte[16]), Scales = PackedBytes.Upload(b, new byte[] { 0x38, 0x38 }),
        };
        var native = new Nvfp4Native { Key = "o/w", Rows = 2, Cols = 16, Units = [unit] };
        var p = new Parameter
        {
            Ref = new OperandRef("o", "w"), Shape = [2, 16], Var = Var.OfNative(b, native, 2, 16, true), Trainable = true, Native = native,
        };
        NativeWire.Write(b, p, "grad", new float[32], Nvfp4Residual.None);
        Assert.NotNull(unit.Grad);
        Assert.All(unit.Grad!.ToArray(), g => Assert.Equal(0f, g));
    }

    private static float[] Decoded(TrainableModel m, string key) =>
        ShardWorker.ReadValues(m, key, "value");

    [Theory]
    [InlineData("qwen3", new[] { 1.0, 1.0, 1.0 })]
    [InlineData("llama-bias", new[] { 1.0, 1.0 })]
    public async Task Native_Steps_Are_Bit_Identical_To_One_Node_Given_The_Same_Gradients(string family, double[] shape)
    {
        await using var rig = new Rig(family, nvfp4: true);
        var selection = new TrainSelection();
        var settings = new Nvfp4NativeSettings(Nvfp4Residual.Bf16, Nvfp4Rounding.Nearest);
        var cluster = await rig.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection, nvfp4Native: settings,
            optimizerState: StateFormat.Bf16);
        using var local = rig.Local(new CpuBackend(2), selection, nvfp4Native: settings);
        var native = local.Parameters.Native.Select(p => p.Key).ToHashSet();
        Assert.True(native.Count >= 4, $"{native.Count} native weights");
        int sliced = 0;
        foreach (var key in native)
        {
            Assert.All(cluster.Holders(key), h => Assert.True(h.Param.Native, $"'{key}' on node {h.Node} is not held as codes"));
            sliced += cluster.Holders(key).Count(h => h.Param.Slice is not null);
        }
        Assert.True(sliced > 0, "no native weight is divided between nodes");
        local.Parameters.AllocateMoments(StateFormat.Bf16);
        cluster.Model.Parameters.AllocateMoments(StateFormat.Bf16);
        var keys = cluster.Keys.Where(k => cluster.Holders(k)[0].Param.Trainable).ToList();
        var before = native.ToDictionary(k => k, k => Decoded(local, k));
        using var maps = new CpuBackend(2).Alloc(1, 512);
        new CpuBackend(1).Upload(maps, Nvfp4Codec.Maps());
        for (int step = 1; step <= 2; step++)
        {
            var batch = Batch(20 + step, 2, 9, 120);
            local.Parameters.ZeroGrads();
            local.Step(batch, 1f / batch.TargetCount, backward: true);
            foreach (var key in keys)
            {
                var g = ShardWorker.ReadValues(local, key, "grad");
                var (_, cols) = cluster.WholeShape(key);
                bool replicated = cluster.Replicated.ContainsKey(key);
                foreach (var (node, p) in cluster.Holders(key))
                {
                    cluster.Write(node, key, "grad", replicated && node != cluster.Replicated[key] ? new float[g.Length] : TrainCluster.Cut(g, cols, p));
                }
            }
            float s = 0.7f, lr = 0.05f, b1 = 0.9f, b2 = 0.95f, eps = 1e-8f, wd = 0.01f;
            float bias1 = (float)(1 - Math.Pow(b1, step)), bias2 = (float)(1 - Math.Pow(b2, step));
            var hyper = new Nvfp4Step.Hyper(lr, b1, b2, eps, wd, bias1, bias2);
            foreach (var m in new[] { local, cluster.Model })
            {
                using var stats = m.Backend.Zeros(1, 4);
                foreach (var g in m.Parameters.Gradients)
                {
                    m.Backend.Axpby(0f, g, s, g);
                }
                foreach (var p in m.Parameters.Trainable)
                {
                    if (p.Native is { } n)
                    {
                        foreach (var u in n.Units.Where(u => u.Grad is not null))
                        {
                            Nvfp4Step.AdamW(m.Backend, u, n.Id, settings, StateFormat.Bf16, maps, hyper, 7, step, stats);
                            u.ReleaseGrad();
                        }
                    }
                    else if (p.MomentFormat != StateFormat.F32)
                    {
                        m.Backend.AdamWCompact(p.Updated, p.Grad!, p.M!, p.V!, p.MomentFormat, maps, lr, b1, b2, eps, wd, bias1, bias2);
                    }
                    else
                    {
                        m.Backend.AdamW(p.Updated, p.Grad!, p.M!, p.V!, lr, b1, b2, eps, wd, bias1, bias2);
                    }
                }
            }
            cluster.Apply(true, s, lr, b1, b2, eps, wd, bias1, bias2, 7, step);
            foreach (var key in native)
            {
                // Elementwise state (BF16 moments and residual) of a sliced weight is the whole weight's sliced: the
                // decoded weight and, for weights held whole on every holder, the packed state too.
                Assert.True(Decoded(local, key).SequenceEqual(DistributedValue(cluster, key, "value")),
                    $"step {step}: '{key}' differs from single-node native training given the same gradients");
            }
        }
        long moved = 0;
        foreach (var key in native)
        {
            var value = DistributedValue(cluster, key, "value");
            moved += value.Where((v, i) => v != before[key][i]).Count();
        }
        _output.WriteLine($"{family}: {native.Count} native weights ({sliced} slices), {moved:N0} codes moved");
        Assert.True(moved > 0, "no code moved");
    }

    [Fact]
    public async Task A_Native_Run_Across_Nodes_Restores_Its_Own_State_And_Exports_Its_Codes()
    {
        const string family = "qwen3";
        await using var rig = new Rig(family, nvfp4: true);
        var selection = new TrainSelection();
        var settings = new Nvfp4NativeSettings(Nvfp4Residual.E4M3, Nvfp4Rounding.Stochastic);
        var cluster = await rig.Form([1.0, 1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), selection, nvfp4Native: settings,
            optimizerState: StateFormat.Blockwise8);
        string outDir = Path.Combine(rig.Scratch, "tp");
        var done = RunTrainer(cluster.Model, family, outDir, true, adjust: o =>
        {
            (o.Nvfp4Aware, o.Nvfp4Native, o.Nvfp4Residual, o.OptimizerState, o.LearningRate) = (false, true, Nvfp4Residual.E4M3, StateFormat.Blockwise8, 0.05);
        });
        Assert.True(done.Finished);
        Assert.All(done.History, h => Assert.True(double.IsFinite(h.Loss)));
        string latest = Trainer.LatestCheckpoint(outDir)!;
        var keys = cluster.Keys.Where(k => cluster.Holders(k)[0].Param.Trainable).ToList();
        var native = keys.Where(k => cluster.Holders(k).Any(h => h.Param.Native)).ToList();
        Assert.NotEmpty(native);
        var kinds = new[] { "value", "m", "v", "residual" };
        string[] KindsOf(string key) => native.Contains(key) ? kinds : ["value", "m", "v"];
        var saved = keys.ToDictionary(k => k, k => KindsOf(k).ToDictionary(w => w,
            w => cluster.Holders(k).Select(h => cluster.Read(h.Node, k, w)).ToList()));
        using (var file = SafetensorsFile.Open(Path.Combine(latest, Trainer.OptimizerFile)))
        {
            Assert.Equal(nameof(StateFormat.Blockwise8), file.Metadata![Trainer.StateFormatKey]);
            Assert.Contains(file.TensorNames, n => n.StartsWith("residual@", StringComparison.Ordinal));
        }

        // Spoil every node's codes and state, then restore.
        foreach (var key in native)
        {
            foreach (var (node, p) in cluster.Holders(key))
            {
                foreach (var what in kinds)
                {
                    long n = p.LengthOf(what, StateFormat.Blockwise8, Nvfp4Residual.E4M3);
                    cluster.Write(node, key, what == "value" ? "master" : what, new float[n]);
                }
            }
        }
        Trainer.Restore(cluster.Model, latest, moments: true);
        foreach (var key in keys)
        {
            foreach (var what in KindsOf(key))
            {
                var now = cluster.Holders(key).Select(h => cluster.Read(h.Node, key, what)).ToList();
                for (int i = 0; i < now.Count; i++)
                {
                    Assert.True(saved[key][what][i].AsSpan().SequenceEqual(now[i]), $"'{key}' {what} on holder {i} is not restored");
                }
            }
        }

        string fromCluster = Path.Combine(rig.Scratch, "cluster.safetensors"), fromCheckpoint = Path.Combine(rig.Scratch, "checkpoint.safetensors");
        Assert.Equal(Trainer.ExportPatch(latest, rig.Store, fromCheckpoint, family),
            Trainer.ExportPatch(cluster.Model, rig.Store, null, fromCluster, family));
        var a = WeightPatch.Load(fromCluster);
        var c = WeightPatch.Load(fromCheckpoint);
        long changed = 0;
        foreach (var key in native)
        {
            int slash = key.IndexOf('/');
            var operand = new OperandRef(key[..slash], key[(slash + 1)..]);
            Assert.True(a.TryGet(operand.ObjectId, operand.TensorName, out var ea));
            Assert.True(c.TryGet(operand.ObjectId, operand.TensorName, out var ec));
            Assert.Equal(ec.Delta, ea.Delta);
            var raw = rig.Store.ResolveRawFp4(operand.ObjectId, operand.TensorName, SegmentRead.Once)!.Value;
            var elements = (byte[])raw.Elements.Clone();
            var scales = (byte[])raw.Scales.Clone();
            var result = Nvfp4.AddInPlace(elements, scales, raw.Global, raw.Rows, raw.Cols, ea.Delta);
            Assert.Equal(0L, result.Rescaled);
            Assert.True(result.Missed <= 1e-6 * Math.Max(1, result.Wanted), $"'{key}': {result.Missed} of {result.Wanted} lost");
            changed += result.Changed;
            var baked = new ScaledMatrix(Dtype.FP4, elements, raw.Rows, raw.Cols, scales.Select(BitPattern.DecodeF8E4M3).ToArray(),
                raw.Rows, raw.Cols / 16, raw.Global).Dequant();
            Assert.Equal(DistributedValue(cluster, key, "value"), baked);
        }
        _output.WriteLine($"{native.Count} native weights, {changed:N0} codes changed by the run; the bake loses nothing");
        Assert.True(changed > 0);
    }
}
