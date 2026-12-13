using Amql.Inference;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

using static Amql.Tests.TrainTensorParallelStepTests;
using static Amql.Tests.TrainTensorParallelTests;

namespace Amql.Tests;

/// <summary>
/// NVFP4-aware training across nodes (Parameter.Master on each node's slices), on arch-zoo containers quantised to
/// NVFP4. The references are single-node aware training (TrainNvfp4AwareTests checks that against a plain f32 step)
/// and the host rounding (<see cref="Nvfp4.RoundMaster"/>) applied to the whole weight with the container's scales.
/// </summary>
public class TrainTensorParallelNvfp4Tests
{
    private readonly ITestOutputHelper _output;

    public TrainTensorParallelNvfp4Tests(ITestOutputHelper output) => _output = output;

    /// <summary>
    /// Each node holds its slices of the NVFP4 weights as masters, with its share of the block scales: given
    /// single-node aware training's gradients, two clipped AdamW steps leave every master, rounded value and moment
    /// bit-identical to one node's, codes have moved, and the gradients of the next pass (which read the rounded
    /// values, now unlike the masters) match one node's.
    /// </summary>
    [Theory]
    [InlineData("qwen3", new[] { 1.0, 1.0, 1.0 })]
    [InlineData("llama-bias", new[] { 1.0, 1.0 })]
    public async Task Aware_Steps_Are_Bit_Identical_To_One_Node_Given_The_Same_Gradients(string family, double[] shape)
    {
        await using var rig = new Rig(family, nvfp4: true);
        var selection = new TrainSelection();
        var cluster = await rig.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection, nvfp4Aware: true);
        using var local = rig.Local(new CpuBackend(2), selection, nvfp4Aware: true);
        var fp4 = local.Parameters.Nvfp4.Select(p => p.Key).ToHashSet();
        Assert.True(fp4.Count >= 4, $"{fp4.Count} NVFP4 weights");
        Assert.Equal(fp4.Count, cluster.Nvfp4Counts().Weights);
        int sliced = 0;
        foreach (var key in fp4)
        {
            // Every holder of an NVFP4 weight holds its part as a master, sliced or whole.
            Assert.All(cluster.Holders(key), h => Assert.True(h.Param.Nvfp4, $"'{key}' on node {h.Node} is not trained against its codes"));
            sliced += cluster.Holders(key).Count(h => h.Param.Slice is not null);
        }
        Assert.True(sliced > 0, "no NVFP4 weight is divided between nodes");
        local.Parameters.AllocateMoments();
        cluster.Model.Parameters.AllocateMoments();
        var keys = cluster.Keys.Where(k => cluster.Holders(k)[0].Param.Trainable).ToList();
        var before = fp4.ToDictionary(k => k, k => ShardTensor(local, k, "value").ToArray());
        var b = local.Backend;
        for (int step = 1; step <= 2; step++)
        {
            var batch = Batch(20 + step, 2, 9, 120);
            local.Parameters.ZeroGrads();
            local.Step(batch, 1f / batch.TargetCount, backward: true);
            foreach (var key in keys)
            {
                var g = local.Parameters.Find(key)!.Grad!.ToArray();
                var (_, cols) = cluster.WholeShape(key);
                bool replicated = cluster.Replicated.ContainsKey(key);
                foreach (var (node, p) in cluster.Holders(key))
                {
                    cluster.Write(node, key, "grad", replicated && node != cluster.Replicated[key] ? new float[g.Length] : TrainCluster.Cut(g, cols, p));
                }
            }
            // A learning rate large enough to move codes (a step is about a quarter of a value).
            float s = 0.7f, lr = 0.05f, b1 = 0.9f, b2 = 0.95f, eps = 1e-8f, wd = 0.01f;
            float bias1 = (float)(1 - Math.Pow(b1, step)), bias2 = (float)(1 - Math.Pow(b2, step));
            foreach (var m in new[] { local, cluster.Model })
            {
                foreach (var p in m.Parameters.Trainable)
                {
                    m.Backend.Axpby(0f, p.Grad!, s, p.Grad!);
                    m.Backend.AdamW(p.Updated, p.Grad!, p.M!, p.V!, lr, b1, b2, eps, wd, bias1, bias2);
                    p.Round(m.Backend);
                }
            }
            cluster.Apply(true, s, lr, b1, b2, eps, wd, bias1, bias2);
            foreach (var key in keys)
            {
                foreach (var what in new[] { "master", "value", "m", "v" })
                {
                    Assert.True(ShardTensor(local, key, what).ToArray().SequenceEqual(DistributedValue(cluster, key, what)),
                        $"step {step}: '{key}' {what} differs from single-node aware training given the same gradients");
                }
            }
        }
        long moved = 0, off = 0;
        foreach (var key in fp4)
        {
            var value = DistributedValue(cluster, key, "value");
            var master = DistributedValue(cluster, key, "master");
            moved += value.Where((v, i) => v != before[key][i]).Count();
            off += value.Where((v, i) => v != master[i]).Count();
        }
        _output.WriteLine($"{family}: {fp4.Count} NVFP4 weights ({sliced} slices), {moved:N0} codes moved, {off:N0} values unlike their masters");
        Assert.True(moved > 0, "no code moved");
        Assert.True(off > 0, "every master is on the grid: the next pass would not tell value from master");
        CompareGradients(_output, rig, cluster, local, Batch(40, 2, 9, 120), $"{family} aware, after two steps");
    }

    /// <summary>
    /// A run through <see cref="Trainer"/> across nodes: its checkpoint holds the masters whole and is marked aware;
    /// a cluster whose masters are spoilt and then restored from it is back bit for bit (values rounded again on
    /// every node); and the patch the cluster exports is the patch exported from the checkpoint, each NVFP4 weight
    /// the container's codes (RoundMaster of the master), so writing it back as NVFP4 loses nothing.
    /// </summary>
    [Fact]
    public async Task Checkpoint_Restore_And_Export_Across_Nodes_Are_The_Codes_Trained()
    {
        const string family = "qwen3";
        await using var rig = new Rig(family, nvfp4: true);
        var selection = new TrainSelection();
        var cluster = await rig.Form([1.0, 1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), selection, nvfp4Aware: true);
        string outDir = Path.Combine(rig.Scratch, "tp");
        // A learning rate that moves codes (a step is about a quarter of a value; the shared options take 3e-3).
        RunTrainer(cluster.Model, family, outDir, true, adjust: o => (o.Nvfp4Aware, o.LearningRate) = (true, 0.05));
        string latest = Trainer.LatestCheckpoint(outDir)!;
        var keys = cluster.Keys.Where(k => cluster.Holders(k)[0].Param.Trainable).ToList();
        var fp4 = keys.Where(k => cluster.Holders(k).Any(h => h.Param.Nvfp4)).ToList();
        Assert.NotEmpty(fp4);
        var masters = keys.ToDictionary(k => k, k => DistributedValue(cluster, k, "master"));
        var values = keys.ToDictionary(k => k, k => DistributedValue(cluster, k, "value"));
        using (var file = SafetensorsFile.Open(Path.Combine(latest, Trainer.WeightsFile)))
        {
            Assert.Equal("true", file.Metadata![Trainer.Nvfp4AwareKey]);
            foreach (var key in keys)
            {
                Assert.Equal(masters[key], file.DecodeF32(file.Tensors[key]));
            }
        }

        // Spoil every node's masters (zeros round to zeros), then restore.
        foreach (var key in fp4)
        {
            foreach (var (node, p) in cluster.Holders(key))
            {
                cluster.Write(node, key, "master", new float[(long)p.Rows * p.Cols]);
            }
            Assert.NotEqual(values[key], DistributedValue(cluster, key, "value"));
        }
        Trainer.Restore(cluster.Model, latest, moments: true);
        foreach (var key in keys)
        {
            Assert.Equal(masters[key], DistributedValue(cluster, key, "master"));
            Assert.Equal(values[key], DistributedValue(cluster, key, "value"));
        }

        string fromCluster = Path.Combine(rig.Scratch, "cluster.safetensors"), fromCheckpoint = Path.Combine(rig.Scratch, "checkpoint.safetensors");
        Assert.Equal(Trainer.ExportPatch(latest, rig.Store, fromCheckpoint, family),
            Trainer.ExportPatch(cluster.Model, rig.Store, null, fromCluster, family));
        var a = WeightPatch.Load(fromCluster);
        var c = WeightPatch.Load(fromCheckpoint);
        long changed = 0;
        foreach (var key in fp4)
        {
            int slash = key.IndexOf('/');
            var operand = new OperandRef(key[..slash], key[(slash + 1)..]);
            Assert.True(a.TryGet(operand.ObjectId, operand.TensorName, out var ea));
            Assert.True(c.TryGet(operand.ObjectId, operand.TensorName, out var ec));
            Assert.Equal(ec.Delta, ea.Delta);
            var stored = rig.Store.ResolveWidened(operand, SegmentRead.Once).Values;
            var raw = rig.Store.ResolveRawFp4(operand.ObjectId, operand.TensorName, SegmentRead.Once)!.Value;
            var rounded = new float[stored.Length];
            Nvfp4.RoundMaster((float[])masters[key].Clone(), raw.Scales.Select(BitPattern.DecodeF8E4M3).ToArray(), raw.Global, rounded);
            Assert.Equal(rounded, values[key]);
            // The patch is a delta in f32: stored + (rounded − stored) is the code to f32 rounding (an ulp or so; the
            // bake below takes each back to the nearest code, and must find it is that code).
            var (abs, _, scale) = Diff(rounded, stored.Select((v, i) => v + ea.Delta[i]).ToArray());
            Assert.True(abs <= 1e-6 * scale, $"'{key}': the patch is {abs:G3} from the codes trained");

            // Written back as NVFP4: every trained value is a code under its block's scale, so nothing is lost.
            var elements = (byte[])raw.Elements.Clone();
            var scales = (byte[])raw.Scales.Clone();
            var result = Nvfp4.AddInPlace(elements, scales, raw.Global, raw.Rows, raw.Cols, ea.Delta);
            Assert.Equal(0L, result.Rescaled);
            Assert.True(result.Missed <= 1e-6 * Math.Max(1, result.Wanted), $"'{key}': {result.Missed} of {result.Wanted} lost");
            changed += result.Changed;
        }
        _output.WriteLine($"{fp4.Count} NVFP4 weights, {changed:N0} codes changed by the run; the bake loses nothing");
        Assert.True(changed > 1000, $"the run moved {changed} codes");
    }
}
