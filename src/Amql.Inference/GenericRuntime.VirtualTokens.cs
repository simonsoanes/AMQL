namespace Amql.Inference;

// Virtual tokens (docs/prompt-prefix-tuning.md): a prompt-tuning or prefix-tuning adapter put before the prompt of a
// fresh session. TrainableModel.VirtualTokens.cs computes the same thing in training.

public sealed partial class GenericRuntime
{
    /// <summary>
    /// Puts <paramref name="adapter"/> before anything else in a fresh session, so that the prompt read next stands at
    /// positions P onwards. A prompt adapter's rows go through every layer as the first layer's input at positions
    /// 0 to P−1 (the softmax layers cache their keys and values, the others advance their state); a prefix adapter's
    /// keys and values go straight into each softmax-attention layer's cache at positions 0 to P−1, and the other layers
    /// start as they always do. Returns the last virtual row's hidden state for a prompt adapter (null for a prefix).
    /// </summary>
    public Tensor2D? PrimeVirtualTokens(VirtualTokenAdapter adapter)
    {
        if (SessionPosition != 0 || Kv.Position != 0)
        {
            throw new InvalidOperationException($"virtual tokens go before anything else: this session is at position {SessionPosition}");
        }
        if (adapter.Refusal(_plan, model: null) is { } why)
        {
            throw new UnsupportedOperatorException($"virtual-token adapter '{adapter.Name}': {why}");
        }
        int p = adapter.Tokens;
        if (adapter.Tuning == VirtualTuning.Prefix)
        {
            foreach (var layer in adapter.Layers)
            {
                var keys = new Tensor2D((float[])layer.Keys.Clone(), p, layer.KvDim);
                var values = new Tensor2D((float[])layer.Values.Clone(), p, layer.KvDim);
                AppendRows(layer.Layer, keys, values);
            }
            PrimeSparsePrefix(p);   // indexed layers keep the prefix's blocks (GenericRuntime.SparseAttention.cs)
            SessionPosition = p;
            return null;
        }
        var hidden = new Tensor2D((float[])adapter.Prompt!.Clone(), p, _plan.HiddenSize);
        // The rows stand where the embedding would: under hyper-connections every stream starts as a copy of them.
        if (_plan.ResidualStreams > 1)
        {
            hidden = RepeatStreams(hidden, _plan.ResidualStreams);
        }
        // An n-gram embedding reads each virtual position as the end-of-sequence id its history starts with.
        _passTokens = Enumerable.Repeat(VirtualTokenAdapter.NgramStandIn(_plan), p).ToArray();
        var positions = Enumerable.Range(0, p).ToArray();
        for (int layer = 0; layer < _plan.Layers.Count; layer++)
        {
            hidden = RunLayerInternal(hidden, layer, positions, positions, appendKv: true);
        }
        SessionPosition = p;
        return hidden;
    }
}
