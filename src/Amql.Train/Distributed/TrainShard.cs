using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>What a coordinator tells each worker it joins for training (TpJoin.Training).</summary>
public sealed class TrainShardSettings
{
    public List<string> TrainPatterns { get; set; } = [];
    public List<string> FreezePatterns { get; set; } = [];

    /// <summary>Longest sequence (the rotary tables are built for it).</summary>
    public int MaxSeq { get; set; }

    /// <summary>NVFP4 weights train against their own codes (TrainOptions.Nvfp4Aware).</summary>
    public bool Nvfp4Aware { get; set; }

    /// <summary>NVFP4 weights held and trained as their codes (TrainOptions.Nvfp4Native), with these settings.</summary>
    public bool Nvfp4Native { get; set; }
    public Nvfp4Residual Nvfp4Residual { get; set; }
    public Nvfp4Rounding Nvfp4Rounding { get; set; }

    /// <summary>AdamW's moments (TrainOptions.OptimizerState).</summary>
    public StateFormat OptimizerState { get; set; }

    /// <summary>A data-parallel replica (the whole model; <see cref="ReplicaWorker"/>) rather than a tensor-parallel
    /// shard. Null: a shard.</summary>
    public ReplicaSettings? Replica { get; set; }

    /// <summary>A streamed data-parallel replica (the head streams too): the replica's own budgets. Null: resident.</summary>
    public StreamReplicaSettings? Stream { get; set; }

    public TrainSelection Selection() => TrainSelection.From(TrainPatterns, FreezePatterns);
}

/// <summary>
/// A streamed data-parallel replica's budgets (<see cref="StreamOptions"/>). Zero (the default): the replica sizes it
/// on its own machine, as a node sizes its own stream (<see cref="StreamOptions.DefaultDeviceBytes"/>,
/// <see cref="StreamOptions.DefaultHostBytes"/>); a value given applies to every replica. Its disk spill is a directory
/// of its own under <see cref="SpillRoot"/>, bounded by the free space there.
/// </summary>
public sealed class StreamReplicaSettings
{
    public long DeviceBytes { get; set; }
    public long HostBytes { get; set; }

    /// <summary>The budgets a replica on this machine, with this backend, streams within.</summary>
    public (long Device, long Host) Resolve(IBackend backend) =>
        (DeviceBytes > 0 ? DeviceBytes : StreamOptions.DefaultDeviceBytes(backend), HostBytes > 0 ? HostBytes : StreamOptions.DefaultHostBytes());

    /// <summary>Where replicas spill: one directory per replica, named by its process, under the temp directory.</summary>
    public static string SpillRoot => Path.Combine(Path.GetTempPath(), "amql-dp-stream");

    /// <summary>
    /// A new replica's spill directory, under <see cref="SpillRoot"/>. Directories there left by a replica process
    /// that no longer runs (a crash: a replica that ends removes its own) are removed first.
    /// </summary>
    public static string NewSpillDirectory(Action<string>? log = null)
    {
        string root = SpillRoot;
        Directory.CreateDirectory(root);
        foreach (var dir in Directory.GetDirectories(root))
        {
            string name = Path.GetFileName(dir);
            int dash = name.IndexOf('-');
            if (dash <= 0 || !int.TryParse(name.AsSpan(0, dash), out int pid) || Running(pid))
            {
                continue;
            }
            try
            {
                Directory.Delete(dir, recursive: true);
                log?.Invoke($"removed {dir}, left by replica process {pid}");
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                log?.Invoke($"could not remove {dir}: {e.Message}");
            }
        }
        return Path.Combine(root, $"{Environment.ProcessId}-{Guid.NewGuid():N}");
    }

    /// <summary>Bytes a spill under <paramref name="directory"/> may hold: the drive's free space less a reserve (a
    /// tenth of it, at least 4 GiB), never under 1 GiB.</summary>
    public static long SpillBytes(string directory)
    {
        long free = new DriveInfo(Path.GetPathRoot(Path.GetFullPath(directory))!).AvailableFreeSpace;
        return Math.Max(1L << 30, free - Math.Max(4L << 30, free / 10));
    }

    private static bool Running(int pid)
    {
        try
        {
            using var p = System.Diagnostics.Process.GetProcessById(pid);
            return !p.HasExited;
        }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException)
        {
            return false;
        }
    }
}

/// <summary>
/// The pieces of tensor-parallel training that both sides compute the same way: what can be
/// trained distributed, the capacity plan's training costs, and each node's sliced plan.
/// </summary>
public static class TrainShard
{
    /// <summary>
    /// Why a model cannot be trained across nodes, or null. Besides what training itself
    /// does not cover: plans that run by visit (the planner refuses them). The gated
    /// residual, its final read and the n-gram embedding are the coordinator's whole
    /// (<see cref="ShardSlicer"/> carries them to node 0); the workers train their
    /// operators' shares as before.
    /// </summary>
    public static string? Refusal(ComponentOpPlan full)
    {
        if (TrainableModel.Unsupported(full) is { Count: > 0 } why)
        {
            return "training does not cover this model yet: " + string.Join("; ", why);
        }
        if (full.RunsByVisit)
        {
            return "a plan that runs by visit (a depth loop, a block residual or a row-exact layer op)";
        }
        for (int l = 0; l < full.Layers.Count; l++)
        {
            var layer = full.Layers[l];
            if (layer.Attention is null && layer.LinearAttention is null && layer.Conv is null)
            {
                return $"layer {l}: no token mixer";
            }
        }
        return null;
    }

    /// <summary>
    /// The planner's settings for training: a weight costs its f32 value, and when it is
    /// trained also its gradient and both AdamW moments (16 bytes an element, 4 when frozen);
    /// no KV cache. Norms and biases go through the same count (ElementBytesOf): a trained one
    /// costs its gradient and both moments beside its value, a frozen one its f32 alone.
    /// Activations are not planned.
    /// </summary>
    public static ShardOptions PlanOptions(OperandStore store, TrainSelection selection) => new()
    {
        PlannedContext = 0,
        PlannedSequences = 1,
        KvFormat = "f32",
        FfnUnitRows = 32,
        Divisions = 0,   // none of the second round's divisions: training's plans stay as reviewed
        BytesOf = operand =>
        {
            if (!store.ContainsTensor(operand.ObjectId, operand.TensorName))
            {
                return 0;
            }
            long elements = 1;
            foreach (long d in store.ShapeOf(operand.ObjectId, operand.TensorName))
            {
                elements = checked(elements * d);
            }
            return elements * (selection.Trains(operand.ObjectId + "/" + operand.TensorName) ? 16 : 4);
        },
        // Norms and biases (and any other small tensor the planner counts at its fixed 4): the
        // trainer loads and trains every operand the engine reads, so a trained one carries its
        // gradient and both moments on the device like any weight does.
        ElementBytesOf = operand => selection.Trains(operand.ObjectId + "/" + operand.TensorName) ? 16 : 4,
    };

    /// <summary>The training shard plan over <paramref name="capacities"/> (node 0 the coordinator).</summary>
    public static ShardPlan Plan(ComponentOpPlan full, OperandStore store, TrainSelection selection, IReadOnlyList<long> capacities)
    {
        if (Refusal(full) is { } why)
        {
            throw new UnsupportedOperatorException("tensor-parallel training: " + why);
        }
        return ShardPlanner.Build(full, capacities, PlanOptions(store, selection));
    }

    /// <summary>
    /// Node <paramref name="node"/>'s plan and slices. The coordinator's is
    /// <see cref="ShardSlicer"/>'s as it is (the embedding, every norm, the head, its share of
    /// the operators). A worker's keeps only its operators: the slicer gives a worker that
    /// holds routed experts the FFN's pre and post norms (inference sends it the residual), but
    /// in training every layer norm stays on the coordinator, so a worker holds no layer norm.
    /// (A divided attention's per-head q/k norm weights are inside the operator and every
    /// holder has them whole: those are the replicated weights TrainCluster reduces.) The final
    /// norm stays in a worker's plan only because the plan's hidden size is read from it; a
    /// worker never loads it.
    /// </summary>
    public static ShardSlice Slice(ComponentOpPlan full, ShardPlan plan, int node)
    {
        var slice = ShardSlicer.Slice(full, plan, node);
        if (node == 0)
        {
            return slice;
        }
        var layers = slice.Plan.Layers.Select(l => new LayerPlan
        {
            Attention = l.Attention,
            LinearAttention = l.LinearAttention,
            Conv = l.Conv,
            Ffn = l.Ffn,
            ParallelResidual = l.ParallelResidual,
        }).ToList();
        var workerPlan = new ComponentOpPlan
        {
            ComponentId = slice.Plan.ComponentId,
            Layers = layers,
            FinalNorm = full.FinalNorm,
            FinalMixer = full.FinalMixer,   // the hidden size and stream count; a worker never reads it
            ResidualScale = full.ResidualScale,
        };
        return new ShardSlice { Node = node, Plan = workerPlan, Slices = slice.Slices };
    }

    /// <summary>
    /// What tensor-parallel training does with this model, for <c>train check</c>: refused
    /// (and why), or supported with the operators it divides (by unit), the ones a node runs
    /// whole, and the weights every holder of a divided attention keeps a copy of.
    /// </summary>
    public static List<string> Coverage(ComponentOpPlan full, OperandStore store)
    {
        if (Refusal(full) is { } why)
        {
            return [$"refused: {why}"];
        }
        var plan = ShardPlanner.Build(full, [long.MaxValue / 4], PlanOptions(store, new TrainSelection()));
        var lines = new List<string> { $"supported: {full.Layers.Count} layers, {plan.Operators.Count} operators placed by the planner" };
        foreach (var group in plan.Operators.GroupBy(o => (o.Divisible, Kind: o.What.Split(',', '(')[0].Trim())).OrderBy(g => !g.Key.Divisible))
        {
            var layers = string.Join(",", group.Select(o => o.Layer));
            lines.Add(group.Key.Divisible
                ? $"divided: {group.Key.Kind} in {group.Count()} layers ({layers}), {group.First().What}"
                : $"whole on one node: {group.Key.Kind} in {group.Count()} layers ({layers}); {group.First().What}");
        }
        int replicated = full.Layers.Count(l => l.Attention is { } a && ShardPlanner.WholeAttentionReason(a) is null && (a.QNorm is not null || a.KNorm is not null));
        if (replicated > 0)
        {
            lines.Add($"replicated: the per-head q/k norm weights of {replicated} divided attentions (one copy on each holder, gradients summed into the first)");
        }
        lines.Add("not planned: activation memory (weights, gradients and both moments are)");
        return lines;
    }

    /// <summary>The inputs an FFN operator takes: its normed input, and the residual too
    /// when the experts sit beside a dense FFN (they read the residual).</summary>
    public static int FfnInputs(LayerPlan fullLayer) => fullLayer.Ffn?.Routed?.Hybrid is not null ? 2 : 1;
}
