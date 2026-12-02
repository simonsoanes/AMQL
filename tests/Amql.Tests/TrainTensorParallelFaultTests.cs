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
