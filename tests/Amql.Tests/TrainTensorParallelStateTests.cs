using System.Net;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

using static Amql.Tests.TrainTensorParallelStepTests;
using static Amql.Tests.TrainTensorParallelTests;

namespace Amql.Tests;

/// <summary>
/// Checkpoints, resume, export and a lost node across nodes (docs/tensor-parallel-training-review.md).
/// </summary>
public class TrainTensorParallelStateTests
{
    private readonly ITestOutputHelper _output;

    public TrainTensorParallelStateTests(ITestOutputHelper output) => _output = output;

    /// <summary>
    /// A resumed run is planned on its checkpoint's capacities, not on what the nodes offer
    /// when it restarts (measured capacities change from run to run). Nodes now offering more,
    /// and in other proportions: planned on what they offer, the plan differs and the resume is
    /// refused with both plans named; planned on the checkpoint's capacities, it resumes and
    /// ends bit-identical to an unbroken run. Fewer nodes, or a node offering less than its
    /// share, are refused by name.
    /// </summary>
    [Fact]
    public async Task A_Resume_Plans_On_The_Checkpoints_Capacities()
    {
        double[] shape = [1.0, 1.0, 1.0], later = [1.5, 1.0, 1.0];
        var selection = new TrainSelection();
        await using var scratch = new Rig("qwen3");
        string unbrokenDir = Path.Combine(scratch.Scratch, "unbroken"), pausedDir = Path.Combine(scratch.Scratch, "paused");
        TrainState unbroken;
        Dictionary<string, float[][]> unbrokenTensors;
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            unbroken = RunTrainer(c.Model, "qwen3", unbrokenDir, true);
            unbrokenTensors = c.Keys.Where(k => c.Holders(k)[0].Param.Trainable)
                .ToDictionary(k => k, k => new[] { c.Assemble(k, "value"), c.Assemble(k, "m"), c.Assemble(k, "v") });
        }
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            RunTrainer(c.Model, "qwen3", pausedDir, true, log: (kind, payload) =>
            {
                if (kind == "step" && ((StepRecord)payload).Step == 2)
                {
                    File.WriteAllText(Path.Combine(pausedDir, "PAUSE"), "");
                }
            });
        }
        File.Delete(Path.Combine(pausedDir, "PAUSE"));
        string latest = Trainer.LatestCheckpoint(pausedDir)!;
        var saved = ShardPlan.FromJson(File.ReadAllText(Path.Combine(latest, Trainer.ShardPlanFile)));
        {
            // Planned on what the nodes offer now: another plan, refused with both named.
            await using var r = new Rig("qwen3");
            var c = await r.Form(later, new CpuBackend(2), _ => new CpuBackend(2), selection, room: 2.0);
            Assert.NotEqual(saved.Fingerprint, c.Plan.Fingerprint);
            var e = Assert.Throws<InvalidDataException>(() => Trainer.Restore(c.Model, latest, moments: true));
            _output.WriteLine(e.Message);
            Assert.Contains("--tp-capacity", e.Message);
            Assert.Contains("3 nodes", e.Message);
        }
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(later, new CpuBackend(2), _ => new CpuBackend(2), selection, room: 2.0, resumePlan: saved);
            Assert.Equal(saved.Fingerprint, c.Plan.Fingerprint);
            Trainer.Restore(c.Model, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            var resumed = RunTrainer(c.Model, "qwen3", pausedDir, true, resume: state);
            Assert.True(resumed.Finished);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
            foreach (var (key, tensors) in unbrokenTensors)
            {
                Assert.Equal(tensors[0], c.Assemble(key, "value"));
                Assert.Equal(tensors[1], c.Assemble(key, "m"));
                Assert.Equal(tensors[2], c.Assemble(key, "v"));
            }
        }
        {
            await using var r = new Rig("qwen3");
            var e = await Assert.ThrowsAsync<TpException>(() => r.Form([1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), selection, resumePlan: saved));
            _output.WriteLine(e.Message);
            Assert.Contains("same number of nodes", e.Message);
        }
        {
            await using var r = new Rig("qwen3");
            var e = await Assert.ThrowsAsync<TpException>(() => r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection, room: 0.5, resumePlan: saved));
            _output.WriteLine(e.Message);
            Assert.Contains("--tp-capacity", e.Message);
        }
    }

    /// <summary>
    /// Pause, checkpoint and resume across nodes: a run paused after step 2 (a PAUSE file),
    /// its cluster released, a new cluster formed on the same capacities and resumed from the
    /// checkpoint, ends bit-identical to an unbroken run (weights, moments, every loss). The
    /// checkpoint is the single-node format (whole weights) with the shard plan beside it; a
    /// different plan and a single node both refuse it.
    /// </summary>
    [Theory]
    [InlineData("qwen3")]
    [InlineData("mixtral")]      // routed experts
    [InlineData("gemma4-moe")]   // routed experts beside a dense FFN
    public async Task Pause_And_Resume_Across_Nodes_Is_Exact(string family)
    {
        double[] shape = [1.0, 1.0, 1.0];
        var selection = SelectionFor(family);
        await using var rig = new Rig(family);
        string unbrokenDir = Path.Combine(rig.Scratch, "unbroken"), pausedDir = Path.Combine(rig.Scratch, "paused");
        TrainState unbroken;
        Dictionary<string, float[][]> unbrokenTensors;
        {
            await using var r = new Rig(family);
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            unbroken = RunTrainer(c.Model, family, unbrokenDir, true);
            unbrokenTensors = c.Keys.Where(k => c.Holders(k)[0].Param.Trainable)
                .ToDictionary(k => k, k => new[] { c.Assemble(k, "value"), c.Assemble(k, "m"), c.Assemble(k, "v") });
        }
        {
            await using var r = new Rig(family);
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            var paused = RunTrainer(c.Model, family, pausedDir, true, log: (kind, payload) =>
            {
                if (kind == "step" && ((StepRecord)payload).Step == 2)
                {
                    File.WriteAllText(Path.Combine(pausedDir, "PAUSE"), "");
                }
            });
            Assert.False(paused.Finished);
            Assert.Equal(2, paused.Step);
        }
        File.Delete(Path.Combine(pausedDir, "PAUSE"));
        string latest = Trainer.LatestCheckpoint(pausedDir)!;
        Assert.True(File.Exists(Path.Combine(latest, Trainer.ShardPlanFile)));
        {
            // A single node refuses it.
            using var single = rig.Local(new CpuBackend(2), selection);
            Assert.Contains("tensor-parallel", Assert.Throws<InvalidDataException>(() => Trainer.Restore(single, latest, moments: true)).Message);
        }
        {
            // So does another split.
            await using var r = new Rig(family);
            var c = await r.Form([3.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), selection);
            Assert.Contains("shard plan", Assert.Throws<InvalidDataException>(() => Trainer.Restore(c.Model, latest, moments: true)).Message);
        }
        {
            await using var r = new Rig(family);
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            Trainer.Restore(c.Model, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            var resumed = RunTrainer(c.Model, family, pausedDir, true, resume: state);
            Assert.True(resumed.Finished);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
            foreach (var (key, tensors) in unbrokenTensors)
            {
                Assert.Equal(tensors[0], c.Assemble(key, "value"));
                Assert.Equal(tensors[1], c.Assemble(key, "m"));
                Assert.Equal(tensors[2], c.Assemble(key, "v"));
            }
        }
        // The checkpoint is the single-node format: the ordinary export reads it.
        string patch = Path.Combine(rig.Scratch, "from-checkpoint.safetensors");
        Assert.True(Trainer.ExportPatch(Trainer.LatestCheckpoint(pausedDir)!, rig.Store, patch, family) > 0);
    }

    /// <summary>
    /// The export: one ordinary patch, the trained shards assembled, equal (within the
    /// tolerance of <see cref="Steps_Match_Single_Node"/>, on the trained weights the patch
    /// stands for: container + delta) to the patch single-node training of the same run
    /// writes; and a single engine serving it computes what the trained cluster computes.
    /// The deltas themselves (each weight's update over the run) are also asserted, relative to
    /// the delta's own largest value, within <see cref="TrainTensorParallelStepTests.UpdateTolerance"/>
    /// (3e-2, reasoned there: AdamW's division by √v̂ makes an element with a near-zero
    /// gradient move by a different fraction of a learning rate).
    /// </summary>
    [Theory]
    [InlineData("qwen3", new[] { 1.0, 1.0, 1.0 })]
    [InlineData("qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 })]
    [InlineData("llama-bias", new[] { 1.0, 1.0 })]
    public async Task Exported_Patch_Equals_Single_Node_And_Serves(string family, double[] shape)
    {
        await using var rig = new Rig(family);
        var selection = new TrainSelection();
        var cluster = await rig.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
        using var local = rig.Local(new CpuBackend(2), selection);
        RunTrainer(local, family, Path.Combine(rig.Scratch, "local"), true);
        RunTrainer(cluster.Model, family, Path.Combine(rig.Scratch, "tp"), true);
        string mine = Path.Combine(rig.Scratch, "tp.safetensors"), theirs = Path.Combine(rig.Scratch, "local.safetensors");
        int n = Trainer.ExportPatch(cluster.Model, rig.Store, null, mine, family);
        Assert.Equal(Trainer.ExportPatch(local, rig.Store, null, theirs, family), n);
        var a = WeightPatch.Load(theirs);
        var b = WeightPatch.Load(mine);
        var pairs = new List<(string, float[], float[])>();
        double worstDeltaRel = 0;
        foreach (var p in local.Parameters.Trainable)
        {
            Assert.True(a.TryGet(p.Ref.ObjectId, p.Ref.TensorName, out var ea));
            Assert.True(b.TryGet(p.Ref.ObjectId, p.Ref.TensorName, out var eb), $"the cluster's patch lacks '{p.Key}'");
            var stored = rig.Store.ResolveWidened(p.Ref, SegmentRead.Once).Values;
            var (deltaAbs, deltaRel, deltaScale) = Diff(ea.Delta, eb.Delta);
            worstDeltaRel = Math.Max(worstDeltaRel, deltaRel);
            Assert.True(deltaAbs <= UpdateTolerance * deltaScale, $"{family} '{p.Key}': the patch deltas differ by {deltaAbs:G3} of {deltaScale:G3} ({deltaRel:G3})");
            pairs.Add((p.Key, stored.Select((s, i) => s + ea.Delta[i]).ToArray(), stored.Select((s, i) => s + eb.Delta[i]).ToArray()));
        }
        Assert.Equal(0, CompareTensors(_output, $"{family} patched weights", pairs).Over);
        _output.WriteLine($"{family}: the deltas themselves differ by at most {worstDeltaRel:G3} of the largest delta of their weight (tolerance {UpdateTolerance:G3})");

        var ids = Batch(8, 1, 10, Math.Min(rig.Plan.Output!.VocabSize, 120)).Ids;
        var trained = cluster.Model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
        using var session = new DecodeSession(rig.Plan, rig.Store, b) { AllowGpuEngine = false };
        var served = session.Prefill(ids).FirstRow().ToArray();
        int last = (ids.Length - 1) * served.Length;
        double worst = 0;
        for (int i = 0; i < served.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(served[i] - trained[last + i]));
            Assert.True(Math.Abs(served[i] - trained[last + i]) < 5e-4 + 1e-4 * Math.Abs(served[i]), $"logit {i}: served {served[i]}, trained {trained[last + i]}");
        }
        _output.WriteLine($"{family}: the runtime with the cluster's patch, worst logit Δ {worst:G3} from the trained cluster");
    }

    /// <summary>
    /// A node lost in the middle of a run: the coordinator's next request to it fails, the
    /// run stops with a <see cref="TpException"/> and writes nothing more (the checkpoint the
    /// step would have written is left as an unfinished <c>.partial</c>, which latest.json
    /// never points at); a resume from the last checkpoint on a new cluster ends bit-identical
    /// to a run never interrupted.
    /// </summary>
    [Fact]
    public async Task A_Lost_Node_Ends_The_Run_At_The_Last_Checkpoint()
    {
        double[] shape = [1.0, 1.0, 1.0];
        var selection = new TrainSelection();
        await using var scratch = new Rig("qwen3");
        string unbrokenDir = Path.Combine(scratch.Scratch, "unbroken"), lostDir = Path.Combine(scratch.Scratch, "lost");
        Dictionary<string, float[]> unbrokenWeights;
        TrainState unbroken;
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            unbroken = RunTrainer(c.Model, "qwen3", unbrokenDir, true);
            unbrokenWeights = c.Keys.Where(k => c.Holders(k)[0].Param.Trainable).ToDictionary(k => k, k => c.Assemble(k, "value"));
        }
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            var options = TrainLocalIdentityTests.Options(0.05, true, []);
            options.SaveEvery = 1;
            var state = new TrainState { Model = "qwen3", Options = options };
            var trainer = new Trainer(c.Model, state, TrainLocalIdentityTests.Sequences(5, 10, 13, 120), TrainLocalIdentityTests.Sequences(6, 3, 13, 120),
                lostDir, (kind, payload) =>
                {
                    if (kind == "step" && ((StepRecord)payload).Step == 2)
                    {
                        // Node 2 leaves (as DELETE of its membership, or its process ending, would make it).
                        foreach (var m in r.Nodes[1].Memberships)
                        {
                            r.Nodes[1].Leave(m.Id);
                        }
                    }
                });
            var e = await Assert.ThrowsAsync<TpException>(() => Task.Run(() => trainer.Run(new PauseControl())));
            _output.WriteLine($"the run stopped: {e.Message}");
            Assert.NotNull(c.Fault);
        }
        string latest = Trainer.LatestCheckpoint(lostDir)!;
        Assert.EndsWith("step-0000001", latest);
        Assert.True(Directory.Exists(Path.Combine(lostDir, Trainer.CheckpointDir, "step-0000002.partial")));
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            Trainer.Restore(c.Model, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.Options.SaveEvery = 0;
            var resumed = RunTrainer(c.Model, "qwen3", lostDir, true, resume: state);
            Assert.True(resumed.Finished);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
            foreach (var (key, w) in unbrokenWeights)
            {
                Assert.Equal(w, c.Assemble(key, "value"));
            }
        }
    }
}
