using System.Diagnostics;
using Amql.Inference.Distributed;
using Amql.Train;

namespace Amql.Cli;

// ── train across nodes (docs/tensor-parallel.md, "Training") ────────────────
//
//   amql-cli train <container> … --tp host:port[,…] | --tp-local d|cpu[,…]
//            [--tp-key K] [--tp-capacity GB[,…]] [--tp-plan]
//   amql-cli train check <container> … --tp … | --tp-local …
//   amql-cli tp-worker … [--train-device auto|cpu|cuda] [--threads N]
//
// The cluster lives for the command, as it does for generate and bench.

internal static partial class Program
{
    /// <summary>The nodes of a training command: the run across them and any local workers.</summary>
    private sealed class TrainNodes : IDisposable
    {
        public required TrainCluster Cluster { get; init; }
        public required List<Process> Workers { get; init; }

        public void Dispose()
        {
            try
            {
                Cluster.Dispose();
            }
            finally
            {
                StopWorkers(Workers);
            }
        }
    }

    private static void StopWorkers(List<Process> workers)
    {
        foreach (var w in workers)
        {
            try
            {
                if (!w.HasExited)
                {
                    w.Kill(entireProcessTree: true);
                }
                w.WaitForExit(10_000);
            }
            catch (Exception)
            {
                // It is going anyway.
            }
            w.Dispose();
        }
        workers.Clear();
    }

    /// <summary>
    /// The workers a training command names: <c>--tp</c> endpoints, and <c>--tp-local</c>
    /// entries started here (a device ordinal trains on that device, <c>cpu</c> on the managed
    /// backend), each given its <c>--tp-capacity</c> (the first value is the coordinator's).
    /// </summary>
    private static (List<TpPeer> Peers, string Key, long? Coordinator) TrainPeers(string[] args, List<Process> workers)
    {
        var remote = (OptionValue(args, "--tp") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(ParseEndPoint).ToList();
        var local = (OptionValue(args, "--tp-local") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        if (remote.Count + local.Count == 0)
        {
            throw new CliException("--tp-plan needs --tp host:port[,…] or --tp-local <device|cpu>[,…]");
        }
        string? key = ClusterKey(args, "--tp-key");
        if (key is null && remote.Count > 0)
        {
            throw new CliException("--tp needs the cluster key: --tp-key K or AMQL_CLUSTER_KEY");
        }
        key ??= Convert.ToHexString(System.Security.Cryptography.RandomNumberGenerator.GetBytes(24));   // local workers only: a one-off key
        string? threads = OptionValue(args, "--threads");
        foreach (var entry in local)
        {
            bool cpu = entry.Equals("cpu", StringComparison.OrdinalIgnoreCase);
            int device = cpu ? 0 : int.TryParse(entry, out int d) && d >= 0 ? d
                : throw new CliException($"--tp-local takes device ordinals or 'cpu', not '{entry}'");
            var extra = new List<string> { "--train-device", cpu ? "cpu" : "cuda" };
            if (threads is not null)
            {
                extra.AddRange(["--threads", threads]);
            }
            remote.AddRange(StartLocalWorkers([device], key, workers, extra));
        }
        var capacities = (OptionValue(args, "--tp-capacity") ?? "").Split(',', StringSplitOptions.TrimEntries).Select(Gigabytes).ToList();
        var peers = remote.Select((endpoint, i) => new TpPeer { EndPoint = endpoint, CapacityBytes = i + 1 < capacities.Count ? capacities[i + 1] : null }).ToList();
        return (peers, key, capacities.Count > 0 ? capacities[0] : null);
    }

    /// <summary>Forms the run for a training command; null when the command names no nodes.
    /// <c>--tp-plan</c> prints the plan and returns null with <paramref name="planOnly"/> set.
    /// A resumed run (<paramref name="resumeCheckpoint"/>) is planned on its checkpoint's
    /// capacities unless <c>--tp-capacity</c> is given.</summary>
    private static TrainNodes? FormTrainNodes(string[] args, string containerDir, IBackend backend, TrainSelection selection, int maxSeq,
        int maxRows, out bool planOnly, string? resumeCheckpoint = null, bool nvfp4Aware = false, Nvfp4NativeSettings? nvfp4Native = null,
        StateFormat optimizerState = StateFormat.F32)
    {
        planOnly = false;
        if (!TensorParallelRequested(args))
        {
            return null;
        }
        if (OptionValue(args, "--patch") is not null)
        {
            throw new CliException("--patch cannot start a run across nodes: every node would need the patch file (bake it into a container first)");
        }
        var workers = new List<Process>();
        try
        {
            var (peers, key, coordinator) = TrainPeers(args, workers);
            var options = new TrainClusterOptions
            {
                Component = OptionValue(args, "--component") ?? "target",
                CoordinatorCapacityBytes = coordinator,
                MaxRows = maxRows,
                ResumePlan = ResumePlanOf(args, resumeCheckpoint),
                Log = CliProgress.Verbose ? line => Console.Error.WriteLine(line.TrimEnd()) : null,
                Nvfp4Aware = nvfp4Aware,
                Nvfp4Native = nvfp4Native,
                OptimizerState = optimizerState,
            };
            if (HasOption(args, "--tp-plan"))
            {
                Console.WriteLine(TrainCluster.PlanAsync(containerDir, backend, selection, options, peers, key).GetAwaiter().GetResult().Describe());
                planOnly = true;
                StopWorkers(workers);
                return null;
            }
            var clock = Stopwatch.StartNew();
            var cluster = TrainCluster.FormAsync(containerDir, backend, selection, maxSeq, options, peers, key).GetAwaiter().GetResult();
            Console.WriteLine($"nodes:     {cluster.Nodes} formed in {clock.Elapsed.TotalSeconds:F1} s (plan {cluster.Plan.Fingerprint}): node 0 here, " +
                              string.Join(", ", cluster.Describe()) +
                              (cluster.Replicated.Count > 0 ? $"; {cluster.Replicated.Count} weights replicated on their holders" : ""));
            return new TrainNodes { Cluster = cluster, Workers = workers };
        }
        catch
        {
            StopWorkers(workers);
            throw;
        }
    }

    /// <summary>The shard plan a resumed run keeps: its checkpoint's, unless --tp-capacity
    /// names new capacities (the resume then needs them to plan the same).</summary>
    private static ShardPlan? ResumePlanOf(string[] args, string? checkpoint)
    {
        if (checkpoint is null || OptionValue(args, "--tp-capacity") is not null)
        {
            return null;
        }
        string file = Path.Combine(checkpoint, Trainer.ShardPlanFile);
        if (!File.Exists(file))
        {
            throw new CliException($"{checkpoint} was written by single-node training; resume it without --tp/--tp-local");
        }
        var plan = ShardPlan.FromJson(File.ReadAllText(file));
        Console.WriteLine($"resume:    planning on the checkpoint's capacities ({string.Join(", ", plan.Capacities.Select(TrainCluster.Gb))}), plan {plan.Fingerprint}");
        return plan;
    }

    // ── tp-worker: the training host ────────────────────────────────────

    /// <summary>The backend a <c>tp-worker</c> trains its shard on: <c>--train-device</c>
    /// cpu, cuda, or auto (the device when the kernels and a GPU are there).</summary>
    private static TrainShardHost TrainWorkerHost(string[] args)
    {
        string device = OptionValue(args, "--train-device") ?? "auto";
        if (device is not ("auto" or "cpu" or "cuda"))
        {
            throw new CliException($"--train-device {device}: auto, cpu or cuda");
        }
        int? threads = IntOptionOrNull(args, "--threads");
        return new TrainShardHost(() =>
        {
            if (device == "cpu")
            {
                return new CpuBackend(threads);
            }
            if (CudaBackend.TryCreate(out string? why) is { } gpu)
            {
                return gpu;
            }
            return device == "cuda"
                ? throw new InvalidOperationException($"--train-device cuda: {why}")
                : new CpuBackend(threads);
        })
        {
            ReadData = ReplicaData,   // --dp-data local (Program.TrainDataParallel.cs)
        };
    }

    /// <summary>A worker that trains on the CPU offers the host's available memory (less the
    /// node's reserve) unless <c>--capacity</c> says otherwise; others offer their device's.</summary>
    private static long? TrainWorkerCapacity(string[] args) =>
        OptionValue(args, "--train-device") == "cpu" ? Math.Max(0, GC.GetGCMemoryInfo().TotalAvailableMemoryBytes - (3L << 29)) : null;

    // ── train check across nodes ────────────────────────────────────────

    /// <summary>
    /// The model's gradients across the nodes against one node's on the same batch: the loss,
    /// and for every trained weight the largest difference relative to its largest gradient.
    /// A weight passes within 1e-3 of that (see docs/tensor-parallel-training-review.md for
    /// why the real models' bound is wider than the unit tests' 1e-4).
    /// </summary>
    private static int TrainCheckAcrossNodes(TrainNodes nodes, TrainableModel local, TokenBatch batch)
    {
        const double tolerance = 1e-3;
        var cluster = nodes.Cluster;
        float w = 1f / batch.TargetCount;
        local.Parameters.ZeroGrads();
        cluster.Model.Parameters.ZeroGrads();
        cluster.ZeroGrads();
        double expected = local.Step(batch, w, backward: true);
        double got = cluster.Model.Step(batch, w, backward: true);
        cluster.ReduceReplicated();
        Console.WriteLine($"across nodes: loss {got:F6} (one node {expected:F6}, Δ {Math.Abs(got - expected):G3})");
        int failed = 0, compared = 0;
        double worst = 0;
        string worstKey = "";
        foreach (var p in local.Parameters.Trainable)
        {
            var a = p.Grad!.ToArray();
            var b = cluster.Holders(p.Key).Count > 0 ? cluster.Assemble(p.Key, "grad") : cluster.Model.Parameters.Find(p.Key)!.Grad!.ToArray();
            double diff = 0, scale = 0;
            for (int i = 0; i < a.Length; i++)
            {
                diff = Math.Max(diff, Math.Abs((double)a[i] - b[i]));
                scale = Math.Max(scale, Math.Abs((double)a[i]));
            }
            compared++;
            double rel = scale == 0 ? (diff == 0 ? 0 : double.PositiveInfinity) : diff / scale;
            if (rel > worst)
            {
                (worst, worstKey) = (rel, p.Key);
            }
            if (diff > tolerance * scale + 1e-7)
            {
                failed++;
                Console.WriteLine($"  BAD {p.Key}: gradient differs by {diff:G3} (largest |g| {scale:G3})");
            }
        }
        Console.WriteLine($"across nodes: {compared - failed} of {compared} weights' gradients within {tolerance:G1} of one node's " +
                          $"(worst {worst:G3}, {worstKey})");
        return failed == 0 && Math.Abs(got - expected) <= 1e-4 * Math.Abs(expected) ? 0 : 1;
    }
}
