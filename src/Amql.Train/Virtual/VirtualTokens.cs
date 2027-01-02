using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// The learned vectors of a prompt-tuning or prefix-tuning run (docs/prompt-prefix-tuning.md), as parameters on the
/// backend: for a prompt, one [P, hidden] matrix (the rows the first layer reads before the prompt); for a prefix, a
/// [P, kv dim] key matrix and value matrix for every softmax-attention layer (the rows that layer's cache holds before
/// the prompt, read as they are: no norm or rotary turn is applied to them). Nothing of the base model is a
/// parameter here: <see cref="TrainableModel.Virtual"/> puts these in its forward pass, and only these take a step.
/// Keys are <c>virtual/prompt</c> and <c>virtual/layers.{l}.key</c> / <c>.value</c>.
/// </summary>
public sealed class VirtualTokens : IDisposable
{
    public const string ObjectId = "virtual";

    /// <summary>The selection a virtual-token run builds its model with: no weight of the model trains.</summary>
    public static TrainSelection Frozen => new() { Exclude = [new System.Text.RegularExpressions.Regex("^", System.Text.RegularExpressions.RegexOptions.CultureInvariant)] };

    private readonly IBackend _b;
    private readonly Dictionary<int, (Parameter Key, Parameter Value)> _prefix = new();

    private VirtualTokens(IBackend backend, VirtualTuning tuning, int tokens, int hidden)
    {
        _b = backend;
        Tuning = tuning;
        Tokens = tokens;
        Hidden = hidden;
    }

    public VirtualTuning Tuning { get; }

    /// <summary>P: the virtual positions before the prompt.</summary>
    public int Tokens { get; }

    public int Hidden { get; }

    /// <summary>Prompt tuning's rows; null for a prefix.</summary>
    public Parameter? Prompt { get; private set; }

    /// <summary>Every parameter, in a fixed order (the prompt; or each layer's key then value, by layer).</summary>
    public IReadOnlyList<Parameter> Parameters => Prompt is { } p ? [p]
        : _prefix.OrderBy(e => e.Key).SelectMany(e => new[] { e.Value.Key, e.Value.Value }).ToList();

    /// <summary>The key and value parameters of a softmax-attention layer; null when the prefix has none there.</summary>
    public (Parameter Key, Parameter Value)? PrefixOf(int layer) => _prefix.TryGetValue(layer, out var kv) ? kv : null;

    public long Elements => Parameters.Sum(p => p.Elements);

    /// <summary>Prompt tuning from its initial rows ([tokens, hidden] row-major).</summary>
    public static VirtualTokens ForPrompt(IBackend backend, int tokens, int hidden, float[] rows)
    {
        if (tokens < 1 || rows.LongLength != (long)tokens * hidden)
        {
            throw new ArgumentException($"prompt rows of {rows.LongLength} values for {tokens} tokens of {hidden}");
        }
        var v = new VirtualTokens(backend, VirtualTuning.Prompt, tokens, hidden);
        v.Prompt = v.Make("prompt", tokens, hidden, rows);
        return v;
    }

    /// <summary>Prefix tuning from each layer's initial keys and values ([tokens, kv dim] row-major each).</summary>
    public static VirtualTokens ForPrefix(IBackend backend, int tokens, int hidden, IReadOnlyList<VirtualPrefixLayer> layers)
    {
        if (tokens < 1 || layers.Count == 0)
        {
            throw new ArgumentException("a prefix needs at least one token and one layer");
        }
        var v = new VirtualTokens(backend, VirtualTuning.Prefix, tokens, hidden);
        foreach (var l in layers)
        {
            if (l.Keys.LongLength != (long)tokens * l.KvDim || l.Values.LongLength != (long)tokens * l.KvDim)
            {
                throw new ArgumentException($"prefix layer {l.Layer}: {l.Keys.Length} keys and {l.Values.Length} values for {tokens}×{l.KvDim}");
            }
            v._prefix[l.Layer] = (v.Make($"layers.{l.Layer}.key", tokens, l.KvDim, l.Keys), v.Make($"layers.{l.Layer}.value", tokens, l.KvDim, l.Values));
        }
        return v;
    }

    /// <summary>The vectors of a saved adapter, to train on from them (a resume, or a run that starts from one).</summary>
    public static VirtualTokens From(IBackend backend, VirtualTokenAdapter adapter) => adapter.Tuning == VirtualTuning.Prompt
        ? ForPrompt(backend, adapter.Tokens, adapter.Hidden, adapter.Prompt!)
        : ForPrefix(backend, adapter.Tokens, adapter.Hidden, adapter.Layers);

    private Parameter Make(string name, int rows, int cols, float[] values)
    {
        var value = _b.Alloc(rows, cols);
        _b.Upload(value, values);
        var grad = _b.Zeros(rows, cols);
        return new Parameter
        {
            Ref = new OperandRef(ObjectId, name),
            Shape = [rows, cols],
            Var = new Var(value, true, grad),
            Trainable = true,
            Grad = grad,
            // Rows a step reaches unevenly (a virtual token is read by every sequence, but its gradient ranges widely):
            // f32 moments always, as an embedding keeps them.
            FullMoments = true,
        };
    }

    public void ZeroGrads()
    {
        foreach (var p in Parameters)
        {
            _b.Fill(p.Grad!, 0f);
        }
    }

    /// <summary>The vectors as an adapter for <paramref name="plan"/> (values copied from the backend).</summary>
    public VirtualTokenAdapter ToAdapter(string name, ComponentOpPlan plan, string? baseModel, JsonObject? trained) => Tuning == VirtualTuning.Prompt
        ? VirtualTokenAdapter.ForPrompt(name, plan, baseModel, Prompt!.Value.ToArray(), trained)
        : VirtualTokenAdapter.ForPrefix(name, plan, baseModel, Tokens,
            _prefix.OrderBy(e => e.Key).Select(e => new VirtualPrefixLayer(e.Key, e.Value.Key.Value.Cols, e.Value.Key.Value.ToArray(), e.Value.Value.Value.ToArray())).ToList(),
            trained);

    public void Dispose()
    {
        foreach (var p in Parameters)
        {
            p.Dispose();
        }
        _prefix.Clear();
        Prompt = null;
    }
}
