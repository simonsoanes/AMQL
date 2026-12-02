using Amql.Inference.Distributed;
using Amql.Train;
using Xunit.Abstractions;

using static Amql.Tests.TrainTensorParallelTests;

namespace Amql.Tests;

/// <summary>
/// The coordinator's requests and the workers' answers stay matched, or the run stops
/// (docs/tensor-parallel-training-review.md, "Matching answers to requests"): a failure while
/// answers are unread fails the cluster, and an answer that does not echo its request's kind
/// and sequence number is refused.
/// </summary>
public class TrainTensorParallelFaultTests
{
    private readonly ITestOutputHelper _output;

    public TrainTensorParallelFaultTests(ITestOutputHelper output) => _output = output;

    /// <summary>Every call a caller could make after a failure refuses with the failure.</summary>
    private static void AssertRefusesEverything(TrainCluster cluster, TokenBatch batch, string key)
    {
        float w = 1f / batch.TargetCount;
        Assert.NotNull(cluster.Fault);
        var calls = new (string What, Action Call)[]
        {
            ("Step", () => cluster.Model.Step(batch, w, backward: true)),
            ("Logits", () => cluster.Model.Logits(batch)),
            ("ZeroGrads", cluster.ZeroGrads),
            ("ReduceReplicated", cluster.ReduceReplicated),
            ("SumSquares", () => cluster.SumSquares()),
            ("Apply", () => cluster.Apply(false, 1f, 1e-3f, 0.9f, 0.95f, 1e-8f, 0f, 0.1f, 0.05f)),
            ("Read", () => cluster.Read(1, key, "value")),
            ("Write", () => cluster.Write(0, key, "value", new float[1])),
            ("Assemble", () => cluster.Assemble(key, "value")),
            ("Choices", () => cluster.Choices("off")),
            ("ExportPatch", () => cluster.ExportPatch(Path.Combine(Path.GetTempPath(), $"amql-never-{Guid.NewGuid():N}.safetensors"), null)),
        };
        foreach (var (what, call) in calls)
        {
            var e = Assert.Throws<TpException>(call);
            Assert.Contains("has failed", e.Message);
        }
    }

    /// <summary>
    /// The coordinator's own part of an operator throws after the operator's input went to
    /// the workers (their answers unread): the cluster is failed, and every later call refuses
    /// rather than reading a stale answer.
    /// </summary>
    [Fact]
    public async Task A_Failure_In_The_Coordinators_Own_Part_Fails_The_Cluster()
    {
        await using var rig = new Rig("qwen3");
        var cluster = await rig.Form([1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), new TrainSelection());
        var plan = cluster.Plan;
        Assert.True(plan.Mixer(0, 0).Holds && plan.Mixer(0, 1).Holds, "layer 0's attention is divided between both nodes");
        // Breaks node 0's part of layer 0's attention: its next product throws.
        string q = cluster.Keys.First(k => k.Contains("/0.self_attn.q_proj.weight"));
        cluster.Model.Parameters.Find(q)!.Value.Dispose();
        var batch = Batch(3, 2, 9, 120);
        var e = Assert.ThrowsAny<Exception>(() => cluster.Model.Step(batch, 1f / batch.TargetCount, backward: true));
        _output.WriteLine($"the step threw {e.GetType().Name}: {e.Message}; the cluster: {cluster.Fault?.Message}");
        Assert.NotNull(cluster.Fault);
        AssertRefusesEverything(cluster, batch, cluster.Keys.First(k => cluster.Holders(k).Any(h => h.Node == 1)));
    }

    /// <summary>
    /// A gradient that is not finite on one worker only, while the loss is finite (an
    /// element of one of its weights' gradients made NaN after its backward): the norm across
    /// the nodes is not finite, the step is dropped on every node, and no weight or moment on
    /// any node changes.
    /// </summary>
    [Fact]
    public async Task A_Non_Finite_Gradient_On_A_Worker_Alone_Drops_The_Step_Everywhere()
    {
        await using var rig = new Rig("qwen3");
        var hooks = new ShardWorkerHooks
        {
            After = (op, model) =>
            {
                if (op == ShardOp.Backward)
                {
                    var p = model.Parameters.Trainable.First();
                    var g = p.Grad!.ToArray();
                    g[0] = float.NaN;
                    model.Backend.Upload(p.Grad!, g);
                }
            },
        };
        var cluster = await rig.Form([1.0, 1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), new TrainSelection(),
            hooks: node => node == 2 ? hooks : null);
        var before = cluster.Keys.ToDictionary(k => k, k => cluster.Holders(k).Select(h => cluster.Read(h.Node, k, "value")).ToList());
        var options = TrainLocalIdentityTests.Options(0.05, true, []);
        options.Steps = 1;
        options.EvalEvery = 0;
        var log = new List<(string Kind, object Payload)>();
        var done = new Trainer(cluster.Model, new TrainState { Model = "qwen3", Options = options }, TrainLocalIdentityTests.Sequences(5, 10, 13, 120),
            [], Path.Combine(rig.Scratch, "run"), (kind, payload) => log.Add((kind, payload))).Run(new PauseControl());
        var skip = log.Single(l => l.Kind == "skip").Payload.ToString()!;
        _output.WriteLine(skip);
        Assert.Matches(@"loss \d+\.\d+", skip);      // the loss itself was finite
        Assert.Contains("|g| NaN", skip);
        Assert.DoesNotContain(log, l => l.Kind == "step");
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

    /// <summary>
    /// A worker lost while it applies a step (it dies on its second Apply, before answering;
    /// the coordinator has already stepped its own weights): the run stops with a
    /// <see cref="TpException"/>, the last checkpoint (step 1) is byte for byte the one an
    /// unbroken run writes at step 1, and a resume from it on a new cluster ends bit-identical
    /// to the unbroken run.
    /// </summary>
    [Fact]
    public async Task A_Node_Lost_During_Apply_Resumes_From_The_Last_Checkpoint()
    {
        double[] shape = [1.0, 1.0, 1.0];
        var selection = new TrainSelection();
        await using var scratch = new Rig("qwen3");
        string unbrokenDir = Path.Combine(scratch.Scratch, "unbroken"), lostDir = Path.Combine(scratch.Scratch, "lost");
        TrainOptions Options()
        {
            var o = TrainLocalIdentityTests.Options(0.05, true, []);
            (o.SaveEvery, o.Keep) = (1, 10);
            return o;
        }
        TrainState Run(TrainableModel model, string dir, TrainState? resume = null) =>
            new Trainer(model, resume ?? new TrainState { Model = "qwen3", Options = Options() }, TrainLocalIdentityTests.Sequences(5, 10, 13, 120),
                TrainLocalIdentityTests.Sequences(6, 3, 13, 120), dir, (_, _) => { }).Run(new PauseControl());
        TrainState unbroken;
        Dictionary<string, float[]> unbrokenWeights;
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            unbroken = Run(c.Model, unbrokenDir);
            unbrokenWeights = c.Keys.Where(k => c.Holders(k)[0].Param.Trainable).ToDictionary(k => k, k => c.Assemble(k, "value"));
        }
        {
            int applies = 0;
            var dies = new ShardWorkerHooks { DieBefore = op => op == ShardOp.Apply && ++applies == 2 };
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection, hooks: node => node == 2 ? dies : null);
            var e = await Assert.ThrowsAsync<TpException>(() => Task.Run(() => Run(c.Model, lostDir)));
            _output.WriteLine($"the run stopped: {e.Message}");
            Assert.Equal(2, applies);
        }
        string latest = Trainer.LatestCheckpoint(lostDir)!;
        Assert.EndsWith("step-0000001", latest);
        string unbrokenStep1 = Path.Combine(unbrokenDir, Trainer.CheckpointDir, "step-0000001");
        foreach (var file in new[] { Trainer.WeightsFile, Trainer.OptimizerFile, Trainer.ShardPlanFile })
        {
            Assert.Equal(File.ReadAllBytes(Path.Combine(unbrokenStep1, file)), File.ReadAllBytes(Path.Combine(latest, file)));
        }
        {
            await using var r = new Rig("qwen3");
            var c = await r.Form(shape, new CpuBackend(2), _ => new CpuBackend(2), selection);
            Trainer.Restore(c.Model, latest, moments: true);
            var resumed = Run(c.Model, lostDir, Trainer.ReadState(latest));
            Assert.True(resumed.Finished);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
            foreach (var (key, w) in unbrokenWeights)
            {
                Assert.Equal(w, c.Assemble(key, "value"));
            }
        }
    }

    /// <summary>A training join gets the same computation checks as an inference join: a node
    /// running another build refuses it, by name.</summary>
    [Fact]
    public async Task A_Node_Of_Another_Build_Refuses_A_Training_Join()
    {
        await using var rig = new Rig("qwen3");
        var selection = new TrainSelection();
        var capacities = rig.Capacities([1.0, 1.0], selection);
        await using var other = TpNode.Start(new System.Net.IPEndPoint(System.Net.IPAddress.Loopback, 0), new TpNodeOptions
        {
            Key = "sesame", Link = Tcp, Build = "another-build", Training = new TrainShardHost(() => new CpuBackend(2)),
        });
        var e = await Assert.ThrowsAsync<TpException>(() => TrainCluster.FormAsync(rig.Path, new CpuBackend(2), selection, 16,
            new TrainClusterOptions { CoordinatorCapacityBytes = capacities[0], MaxRows = 64, Link = Tcp },
            [new TpPeer { EndPoint = other.EndPoint, CapacityBytes = capacities[1] }], "sesame"));
        _output.WriteLine(e.Message);
        Assert.Contains("same build", e.Message);
        Assert.Empty(other.Memberships);
    }

    /// <summary>An answer that names another request (its kind, or its sequence number) is
    /// refused and fails the cluster.</summary>
    [Theory]
    [InlineData("kind")]
    [InlineData("sequence")]
    public async Task A_Mismatched_Answer_Is_Refused(string which)
    {
        await using var rig = new Rig("qwen3");
        var hooks = new ShardWorkerHooks
        {
            Readdress = (kind, sequence) => kind != (byte)ShardOp.SumSquares ? (kind, sequence)
                : which == "kind" ? ((byte)ShardOp.ZeroGrads, sequence) : (kind, sequence - 1),
        };
        var cluster = await rig.Form([1.0, 1.0], new CpuBackend(2), _ => new CpuBackend(2), new TrainSelection(), hooks: _ => hooks);
        cluster.ZeroGrads();   // answered as asked
        var e = Assert.Throws<TpException>(() => cluster.SumSquares());
        _output.WriteLine(e.Message);
        Assert.Contains("answered request", e.Message);
        AssertRefusesEverything(cluster, Batch(3, 2, 9, 120), cluster.Keys.First(k => cluster.Holders(k).Any(h => h.Node == 1)));
    }
}
