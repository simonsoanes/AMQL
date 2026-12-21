using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

// ── whole weights across the nodes: checkpoints, resume, export ────────────────

public sealed partial class TrainCluster
{
    /// <summary>Elements trained and held across every node, each weight counted once (a
    /// divided weight whole, a replicated one once), and the trained weights.</summary>
    public (long Trained, long Total, int TrainedTensors) Counts()
    {
        long trained = 0, total = 0;
        int tensors = 0;
        foreach (var key in Keys)
        {
            var (rows, cols) = WholeShape(key);
            long n = (long)rows * cols;
            total += n;
            if (_holders[key][0].Param.Trainable)
            {
                trained += n;
                tensors++;
            }
        }
        return (trained, total, tensors);
    }

    /// <summary>The weights trained against their NVFP4 codes, whole (on any node), and their elements.</summary>
    public (int Weights, long Elements) Nvfp4Counts()
    {
        int weights = 0;
        long elements = 0;
        foreach (var key in Keys.Where(k => _holders[k].Any(h => h.Param.Nvfp4)))
        {
            var (rows, cols) = WholeShape(key);
            weights++;
            elements += (long)rows * cols;
        }
        return (weights, elements);
    }

    /// <summary>Checkpoint entries for every trained weight (whole), <paramref name="prefix"/>
    /// before the key as the single-node files have it ("" for weights, "m:" and "v:"). Weights are
    /// <c>master</c>: an NVFP4-aware weight's f32 master, as one node's checkpoint holds it.</summary>
    internal List<TensorFileWriter.Entry> Entries(string what, string prefix) =>
        Keys.Where(k => _holders[k][0].Param.Trainable).Select(k =>
        {
            var (rows, cols) = WholeShape(k);
            return new TensorFileWriter.Entry(prefix + k, new long[] { rows, cols }, () => Assemble(k, what));
        }).ToList();

    /// <summary>
    /// Whether a weight's optimiser state is saved node by node, as each node holds it: packed state (compact moments,
    /// a native NVFP4 weight's moments and residual), whose blocks follow each node's slice and so do not assemble into
    /// the whole weight's. A run resumes on the same plan only, so each node gets its own back.
    /// </summary>
    private bool StatePerNode(string key) =>
        _holders[key].Any(h => h.Param.Native || h.Param.LengthOf("m", StateFormat, ResidualKind) != (long)h.Param.Rows * h.Param.Cols);

    private IEnumerable<string> StateKinds(string key) =>
        _holders[key][0].Param.Native && ResidualKind != Nvfp4Residual.None ? ["m", "v", "residual"] : ["m", "v"];

    /// <summary>The name of a node's own state in the optimizer file (a replicated weight's is its owner's).</summary>
    private static string NodeStateName(string what, int node, string key) => $"{what}@{node}:{key}";

    /// <summary>The optimizer file's entries: whole moments as one node's file has them (<c>m:</c>, <c>v:</c>), and
    /// packed state per node (<see cref="StatePerNode"/>) as raw bytes.</summary>
    internal List<TensorFileWriter.Entry> StateEntries()
    {
        var whole = Keys.Where(k => _holders[k][0].Param.Trainable && !StatePerNode(k)).ToList();
        var entries = new List<TensorFileWriter.Entry>();
        foreach (var what in new[] { "m", "v" })
        {
            entries.AddRange(whole.Select(k =>
            {
                var (rows, cols) = WholeShape(k);
                return new TensorFileWriter.Entry(what + ":" + k, new long[] { rows, cols }, () => Assemble(k, what));
            }));
        }
        foreach (var key in Keys.Where(k => _holders[k][0].Param.Trainable && StatePerNode(k)))
        {
            var holders = Replicated.ContainsKey(key) ? _holders[key].Take(1) : _holders[key];
            foreach (var what in StateKinds(key))
            {
                foreach (var (node, p) in holders)
                {
                    long floats = p.LengthOf(what, StateFormat, ResidualKind);
                    entries.Add(TensorFileWriter.Entry.U8(NodeStateName(what, node, key), floats * 4,
                        () => System.Runtime.InteropServices.MemoryMarshal.AsBytes(Read(node, key, what).AsSpan()).ToArray()));
                }
            }
        }
        return entries;
    }

    /// <summary>Gives every node its part of each trained weight (and both moments) from a checkpoint; state saved
    /// node by node (<see cref="StateEntries"/>) comes from <paramref name="nodeState"/>.</summary>
    internal void Restore(Func<string, float[]> weights, Func<string, float[]>? moments, Func<string, byte[]>? nodeState = null) => Guard(() =>
    {
        foreach (var key in Keys.Where(k => _holders[k][0].Param.Trainable))
        {
            var (_, cols) = WholeShape(key);
            var w = weights(key);
            bool perNode = StatePerNode(key);
            var m = perNode ? null : moments?.Invoke("m:" + key);
            var v = perNode ? null : moments?.Invoke("v:" + key);
            foreach (var (node, p) in _holders[key])
            {
                Write(node, key, "master", Cut(w, cols, p));
                if (m is not null)
                {
                    Write(node, key, "m", Cut(m, cols, p));
                    Write(node, key, "v", Cut(v!, cols, p));
                }
                if (perNode && nodeState is not null)
                {
                    int from = Replicated.ContainsKey(key) ? _holders[key][0].Node : node;
                    foreach (var what in StateKinds(key))
                    {
                        var bytes = nodeState(NodeStateName(what, from, key));
                        Write(node, key, what, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(bytes).ToArray());
                    }
                }
            }
        }
    });

    /// <summary>
    /// The trained weights as one ordinary patch (amql-patch-v1): for each trained weight, the
    /// whole of it assembled from the nodes, minus the container's stored values (as
    /// <see cref="Trainer.ExportPatch(TrainableModel, OperandStore, WeightPatch?, string, string?)"/>). An NVFP4-aware
    /// weight's value is its master rounded to the codes, so the patch is exactly what was trained.
    /// </summary>
    public int ExportPatch(string path, string? modelId) => Guard(() =>
    {
        var entries = new List<TensorFileWriter.Entry>();
        foreach (var key in Keys.Where(k => _holders[k][0].Param.Trainable))
        {
            var first = _holders[key][0].Param;
            int slash = key.IndexOf('/');
            var operand = new OperandRef(key[..slash], key[(slash + 1)..]);
            entries.Add(new TensorFileWriter.Entry(key, first.StoredShape, () =>
            {
                var trained = Assemble(key, "value");
                var baseValues = _store.ResolveWidened(operand, SegmentRead.Once).Values;
                if (baseValues.LongLength != trained.LongLength)
                {
                    throw new InvalidDataException($"'{key}': {trained.LongLength} trained values, the container holds {baseValues.LongLength}");
                }
                for (long i = 0; i < trained.LongLength; i++)
                {
                    trained[i] -= baseValues[i];
                }
                return trained;
            }));
        }
        var meta = new Dictionary<string, string> { ["format"] = WeightPatch.PatchFormat };
        if (modelId is not null)
        {
            meta["model"] = modelId;
        }
        TensorFileWriter.Write(path, entries, meta);
        return entries.Count;
    });
}
