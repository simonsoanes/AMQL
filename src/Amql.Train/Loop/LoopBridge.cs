namespace Amql.Train;

/// <summary>
/// The shape of a loop adapter: layers [<see cref="Start"/>, <see cref="End"/>) run again after the first pass, over a
/// residual of <see cref="Streams"/> × <see cref="Hidden"/>, with the entry's low-rank read of rank
/// <see cref="EntryRank"/>, a mixer of rank <see cref="MixerRank"/> before each layer of <see cref="Mixers"/>, and
/// gate tables of <see cref="Slots"/> rows (0: the gates do not depend on the pass).
/// </summary>
public sealed record LoopBridgeShape(int Start, int End, int Streams, int Hidden, int EntryRank, int MixerRank,
    IReadOnlyList<int> Mixers, int Slots, double Eps)
{
    public int Width => Streams * Hidden;

    /// <summary>Why the shape cannot be built, or null.</summary>
    public string? Refusal()
    {
        if (Start < 0 || End <= Start)
        {
            return $"a loop over layers {Start} to {End - 1}";
        }
        if (Streams < 1 || Hidden < 1 || EntryRank < 1 || (Mixers.Count > 0 && MixerRank < 1) || Slots < 0)
        {
            return $"streams {Streams}, hidden {Hidden}, ranks {EntryRank}/{MixerRank}, slots {Slots}";
        }
        if (Mixers.Distinct().Count() != Mixers.Count)
        {
            return "a mixer layer named twice";
        }
        return Mixers.FirstOrDefault(l => l < Start || l >= End, -1) is var outside and >= 0
            ? $"a mixer before layer {outside}, outside the loop" : null;
    }
}

/// <summary>What a bridge tensor is to the optimiser (<see cref="LoopOptimizer"/> gives each its learning rate,
/// decay and clip set).</summary>
public enum LoopRole
{
    /// <summary>The entry's carry gate base (the reference's state gate): the fast one.</summary>
    CarryBase,

    /// <summary>The entry's inject gate base.</summary>
    InjectBase,

    /// <summary>A mixer's gain gate base.</summary>
    GainBase,

    /// <summary>A mixer's scale gate base (multiplies the residual itself).</summary>
    ScaleBase,

    /// <summary>A per-slot gate table (any gate's by-pass or by-left rows).</summary>
    SlotTable,

    /// <summary>A per-stream norm weight.</summary>
    Norm,

    /// <summary>A low-rank read's down or up matrix.</summary>
    LowRank,
}

/// <summary>One bridge tensor: its name in the adapter file, its value and gradient, and its role.</summary>
public sealed record LoopParameter(string Name, Var Var, LoopRole Role);

/// <summary>
/// The trainable tensors of a loop adapter, under the names of the adapter file the inference import reads
/// (<c>Amql.Inference.LoopAdapter</c>): <c>entry.previous_norm</c>, <c>entry.anchor_norm</c>, <c>entry.down</c>,
/// <c>entry.up</c>, <c>entry.carry.{base,by_pass,by_left}</c>, <c>entry.inject.*</c>, and per mixer layer l
/// <c>mixer.l.norm</c>, <c>mixer.l.down</c>, <c>mixer.l.up</c>, <c>mixer.l.gain.*</c>, <c>mixer.l.scale.*</c>. A norm
/// weight multiplies directly (its value is the scale; it starts at one).
///
/// <see cref="Create"/> starts every gate at zero, so every pass count gives the base model exactly at step 0 while
/// every gate already has a gradient; the low-rank reads start random (down ~ N(0, 1/inputs), up ~ N(0, 1/rank)),
/// their scale immaterial since what they read is RMS-matched.
/// </summary>
public sealed class LoopBridge : IDisposable
{
    private readonly List<LoopParameter> _parameters = new();

    private LoopBridge(LoopBridgeShape shape, IBackend backend)
    {
        Shape = shape;
        Backend = backend;
    }

    public LoopBridgeShape Shape { get; }
    public IBackend Backend { get; }
    public IReadOnlyList<LoopParameter> Parameters => _parameters;
    public LoopEntryWeights Entry { get; private set; } = null!;
    public IReadOnlyDictionary<int, LoopMixerWeights> Mixers { get; private set; } = null!;

    /// <summary>Trainable values in all.</summary>
    public long Count => _parameters.Sum(p => p.Var.Value.Length);

    public static LoopBridge Create(IBackend backend, LoopBridgeShape shape, int seed)
    {
        if (shape.Refusal() is { } why)
        {
            throw new ArgumentException($"loop bridge: {why}");
        }
        var bridge = new LoopBridge(shape, backend);
        var rng = new Random(seed);
        int w = shape.Width;
        bridge.Entry = new LoopEntryWeights(
            bridge.Add("entry.previous_norm", 1, w, LoopRole.Norm, 1f),
            bridge.Add("entry.anchor_norm", 1, w, LoopRole.Norm, 1f),
            bridge.Add("entry.down", shape.EntryRank, 2 * w, LoopRole.LowRank, 0f, rng, 1 / Math.Sqrt(2.0 * w)),
            bridge.Add("entry.up", w, shape.EntryRank, LoopRole.LowRank, 0f, rng, 1 / Math.Sqrt(shape.EntryRank)),
            bridge.Gate("entry.carry", LoopRole.CarryBase),
            bridge.Gate("entry.inject", LoopRole.InjectBase));
        var mixers = new SortedDictionary<int, LoopMixerWeights>();
        foreach (int l in shape.Mixers.Order())
        {
            mixers[l] = new LoopMixerWeights(
                bridge.Add($"mixer.{l}.norm", 1, w, LoopRole.Norm, 1f),
                bridge.Add($"mixer.{l}.down", shape.MixerRank, w, LoopRole.LowRank, 0f, rng, 1 / Math.Sqrt(w)),
                bridge.Add($"mixer.{l}.up", w, shape.MixerRank, LoopRole.LowRank, 0f, rng, 1 / Math.Sqrt(shape.MixerRank)),
                bridge.Gate($"mixer.{l}.gain", LoopRole.GainBase),
                bridge.Gate($"mixer.{l}.scale", LoopRole.ScaleBase));
        }
        bridge.Mixers = mixers;
        return bridge;
    }

    private LoopGateWeights Gate(string name, LoopRole role)
    {
        int w = Shape.Width;
        return new LoopGateWeights(Add(name + ".base", 1, w, role, 0f),
            Shape.Slots > 0 ? Add(name + ".by_pass", Shape.Slots, w, LoopRole.SlotTable, 0f) : null,
            Shape.Slots > 0 ? Add(name + ".by_left", Shape.Slots, w, LoopRole.SlotTable, 0f) : null);
    }

    private Var Add(string name, int rows, int cols, LoopRole role, float fill, Random? rng = null, double std = 0)
    {
        var values = new float[(long)rows * cols];
        if (rng is null)
        {
            Array.Fill(values, fill);
        }
        else
        {
            for (long i = 0; i < values.LongLength; i++)
            {
                values[i] = (float)(Normal(rng) * std);
            }
        }
        var value = Backend.Alloc(rows, cols);
        Backend.Upload(value, values);
        var v = new Var(value, true, Backend.Zeros(rows, cols));
        _parameters.Add(new LoopParameter(name, v, role));
        return v;
    }

    private static double Normal(Random rng)
    {
        double u = 1 - rng.NextDouble(), v = rng.NextDouble();
        return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * v);
    }

    /// <summary>Every tensor's values by its adapter-file name.</summary>
    public Dictionary<string, float[]> Values() => _parameters.ToDictionary(p => p.Name, p => p.Var.Value.ToArray());

    /// <summary>Sets the tensors named in <paramref name="values"/> (each must hold the tensor's own count).</summary>
    public void Load(IReadOnlyDictionary<string, float[]> values)
    {
        foreach (var p in _parameters)
        {
            if (values.TryGetValue(p.Name, out var v))
            {
                if (v.LongLength != p.Var.Value.Length)
                {
                    throw new ArgumentException($"loop bridge: {p.Name} given {v.LongLength} values, holds {p.Var.Value.Length}");
                }
                Backend.Upload(p.Var.Value, v);
            }
        }
    }

    public void ZeroGrad()
    {
        foreach (var p in _parameters)
        {
            Backend.Fill(p.Var.Grad!, 0f);
        }
    }

    public void Dispose()
    {
        foreach (var p in _parameters)
        {
            p.Var.Value.Dispose();
            p.Var.Grad?.Dispose();
        }
        _parameters.Clear();
    }
}
