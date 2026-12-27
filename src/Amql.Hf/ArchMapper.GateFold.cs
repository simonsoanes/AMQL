using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Hf;

public static partial class ArchMapper
{
    /// <summary>The provenance key that records an output gate folded into the query projection on import.</summary>
    public const string FoldedOutputGate = "attention.output_gate";

    private const string GateStem = "self_attn.gate_proj.weight", QueryStem = "self_attn.q_proj.weight";

    /// <summary>
    /// An elementwise output gate with a projection of its own
    /// (<c>self_attn.gate_proj</c>, [heads·head_dim, hidden], read from the same
    /// input as the queries: <c>o(context ⊙ sigmoid(gate·x))</c>) is the gate the
    /// runtime already runs when it is stored in the query projection, each
    /// head's query rows followed by its gate rows. This binds the two
    /// checkpoint tensors as that one, a row range at a time and byte for byte,
    /// and drops the separate gate from the stack. Layers without such a gate
    /// (a per-head gate is [heads, hidden]) are left alone.
    /// <para>A quantised pair is refused: each tensor has its own tensor scale,
    /// and one stored matrix can carry only one.</para>
    /// </summary>
    /// <returns>Whether any layer's gate was folded.</returns>
    private static bool FoldElementGates(HfInventory inventory, string prefix, TextArchitectureFacts facts, List<NamedTensorData> stack)
    {
        if (facts.AttentionOutputGate)
        {
            return false;   // the config says the query projection already holds the gate
        }
        bool folded = false;
        foreach (var gate in stack.Where(t => t.Name.EndsWith("." + GateStem, StringComparison.Ordinal)).ToList())
        {
            string layer = gate.Name[..^(GateStem.Length + 1)];
            string queryName = $"{layer}.{QueryStem}";
            var query = stack.FirstOrDefault(t => t.Name == queryName);
            if (query is null || gate.Shape.Length != 2 || query.Shape.Length != 2 || gate.Shape[0] == facts.NumQueryHeads ||
                gate.Shape[0] != query.Shape[0] || gate.Shape[1] != query.Shape[1] || query.Shape[0] % facts.NumQueryHeads != 0)
            {
                continue;
            }
            string fullQuery = $"{prefix}.layers.{queryName}", fullGate = $"{prefix}.layers.{gate.Name}";
            var q = inventory.Get(fullQuery);
            var g = inventory.Get(fullGate);
            bool quantised = query.Dtype != q.Dtype || gate.Dtype != g.Dtype ||
                             new[] { fullQuery, fullGate }.Any(n => new[] { "_scale", "_scale_2", "_scale_inv" }.Any(s => inventory.TryGet(n + s, out _)));
            if (quantised || q.Dtype != g.Dtype || q.DataLength != g.DataLength)
            {
                throw new ModelConfigException(
                    $"layer {layer}: the output gate has a projection of its own ('{GateStem}') and the pair is stored quantised " +
                    "or in two formats. The gate is run from the query projection's rows, and a quantised matrix carries one " +
                    "tensor scale, so the two cannot be stored as one: import the full-precision checkpoint and quantise the container");
            }
            long rows = q.Shape[0];
            long blockBytes = rows / facts.NumQueryHeads * (q.DataLength / rows);
            var shape = (long[])q.Shape.Clone();
            shape[0] = 2 * rows;
            int at = stack.IndexOf(query);
            stack[at] = new NamedTensorData
            {
                Name = queryName,
                Dtype = q.Dtype,
                Shape = shape,
                SourceLength = 2 * q.DataLength,
                Source = (offset, count) => ReadInterleaved(inventory, fullQuery, fullGate, blockBytes, offset, count),
            };
            stack.Remove(gate);
            folded = true;
        }
        return folded;
    }

    /// <summary>Bytes of the matrix whose row blocks alternate between two tensors
    /// (block 2h is block h of the first, block 2h + 1 block h of the second).</summary>
    internal static byte[] ReadInterleaved(HfInventory inventory, string first, string second, long blockBytes, long offset, int count)
    {
        var buffer = new byte[count];
        int done = 0;
        while (done < count)
        {
            long block = (offset + done) / blockBytes, within = (offset + done) % blockBytes;
            int take = (int)Math.Min(count - done, blockBytes - within);
            var part = inventory.ReadBytes(block % 2 == 0 ? first : second, block / 2 * blockBytes + within, take);
            part.CopyTo(buffer, done);
            done += take;
        }
        return buffer;
    }

    /// <summary>The tensors between a vision tower and the text model when they are
    /// two modules beside the tower (<c>model.vision_adapter</c> and
    /// <c>model.vision_projection</c>): bound under <c>model</c> with their own names.</summary>
    private static List<NamedTensorData>? BindAdapterModules(HfInventory inventory)
    {
        const string root = "model.";
        var bound = inventory.TensorNames
            .Where(n => n.StartsWith("model.vision_adapter.", StringComparison.Ordinal) ||
                        n.StartsWith("model.vision_projection.", StringComparison.Ordinal))
            .Select(n => ToTensorData(inventory, n, n[root.Length..]))
            .ToList();
        return bound.Count > 0 ? bound : null;
    }
}
