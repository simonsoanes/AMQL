namespace Amql.Train;

// Data-parallel streamed training (docs/training.md, "What runs together"): the head's stream adds the replicas'
// gradients and steps; a replica's stream computes its share's gradients, which the head reads unit by unit, and takes
// the weights the head's steps changed.
public sealed partial class ParameterStream
{
    private StreamParam Of(Parameter p) =>
        _params.TryGetValue(p, out var sp) ? sp : throw new KeyNotFoundException($"'{p.Key}' is not streamed here");

    /// <summary>A backward reached the weight in the step being taken: a native unit reached, a dense weight's unit touched.</summary>
    internal bool HasGradient(Parameter p)
    {
        var sp = Of(p);
        return p.Trainable && (sp.Native is { } u ? u.Reached : sp.Unit.Touched);
    }

    /// <summary>The weight is held as native NVFP4 codes (one unit).</summary>
    internal bool IsNative(Parameter p) => Of(p).Native is not null;

    /// <summary>The weight's gradient so far this step (zeros where nothing reached it).</summary>
    internal float[] ReadGradient(Parameter p) => ReadCurrent(Of(p).G ?? throw new InvalidOperationException($"'{p.Key}' is not trained"));

    /// <summary>
    /// The head: weights another replica's share reached, as if this node's had: their units are stepped this step
    /// (their gradients, zero here, take the replicas' in <see cref="StreamOptions.ReduceGradient"/>).
    /// </summary>
    internal void Touch(IEnumerable<Parameter> reached)
    {
        foreach (var p in reached)
        {
            var sp = Of(p);
            if (!p.Trainable)
            {
                throw new InvalidOperationException($"'{p.Key}' is not trained");
            }
            sp.Unit.Touched = true;
            if (sp.Native is { } u)
            {
                u.Reached = true;
            }
        }
    }

    /// <summary>A replica: a weight's new contents from the head (its master, f32 values or codes), as the stream's
    /// canonical copy here.</summary>
    internal void WriteWeight(Parameter p, ReadOnlySpan<float> values) => ServeWrite(p.Key, StreamPart.Weight, values);

    /// <summary>Floats in a weight's weight part (its codes, packed, for a native weight).</summary>
    internal long WeightLength(Parameter p) => Of(p).W.Shell.Length;

    private readonly Dictionary<StreamParam, int> _sent = new();

    /// <summary>
    /// The head: every trained weight whose weight part has changed since it was last given out (none at first that
    /// the container still holds), each with its current contents; every lagging unit caught up first, so a replica
    /// that reads one next step reads it as this node would.
    /// </summary>
    internal IEnumerable<(Parameter P, float[] Values)> ChangedWeights()
    {
        CatchUpAll();
        foreach (var sp in _trained)
        {
            var w = sp.W;
            bool fromContainer = w.OriginValid && w.Origin == SlotOrigin.Source;
            if (fromContainer || (_sent.TryGetValue(sp, out int version) && version == w.Version))
            {
                continue;
            }
            _sent[sp] = w.Version;
            yield return (sp.P, ReadCurrent(w));
        }
    }
}
