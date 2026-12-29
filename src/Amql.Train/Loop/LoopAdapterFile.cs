using Amql.Inference;

namespace Amql.Train;

/// <summary>
/// A trained bridge as the inference side's adapter (<see cref="LoopAdapter"/>), written with its own
/// <see cref="LoopAdapter.Save"/> into <c>adapters/loops/&lt;name&gt;</c>, and an adapter read back into a bridge (to
/// start from one, or to check that what was written is what was trained). The tensor names are the same on both sides.
/// </summary>
public static class LoopAdapterFile
{
    /// <summary>The bridge's shape for an adapter read from disk.</summary>
    public static LoopBridgeShape ShapeOf(LoopAdapter a) => new(a.Start, a.End, a.Streams, a.Hidden, a.Entry.Rank,
        a.Mixers.Values.FirstOrDefault()?.Read.Rank ?? 1, a.Mixers.Keys.Order().ToArray(), a.Slots, a.Eps);

    /// <summary>Every tensor of an adapter by its file name.</summary>
    public static Dictionary<string, float[]> ValuesOf(LoopAdapter a)
    {
        var v = new Dictionary<string, float[]>(StringComparer.Ordinal)
        {
            ["entry.previous_norm"] = a.PreviousNorm,
            ["entry.anchor_norm"] = a.AnchorNorm,
            ["entry.down"] = a.Entry.Down,
            ["entry.up"] = a.Entry.Up,
        };
        void Gate(string name, LoopGate g)
        {
            v[name + ".base"] = g.Base;
            if (g.ByPass is not null)
            {
                v[name + ".by_pass"] = g.ByPass;
            }
            if (g.ByLeft is not null)
            {
                v[name + ".by_left"] = g.ByLeft;
            }
        }
        Gate("entry.carry", a.Carry);
        Gate("entry.inject", a.Inject);
        foreach (var (l, m) in a.Mixers)
        {
            v[$"mixer.{l}.norm"] = m.Norm;
            v[$"mixer.{l}.down"] = m.Read.Down;
            v[$"mixer.{l}.up"] = m.Read.Up;
            Gate($"mixer.{l}.gain", m.Gain);
            Gate($"mixer.{l}.scale", m.Scale);
        }
        return v;
    }

    /// <summary>A bridge holding an adapter's values (on <paramref name="backend"/>).</summary>
    public static LoopBridge Bridge(IBackend backend, LoopAdapter a)
    {
        var bridge = LoopBridge.Create(backend, ShapeOf(a), seed: 0);
        var values = ValuesOf(a);
        var missing = bridge.Parameters.Select(p => p.Name).Where(n => !values.ContainsKey(n)).ToList();
        if (missing.Count > 0)
        {
            bridge.Dispose();
            throw new ArgumentException($"loop adapter '{a.Name}' has no {string.Join(", ", missing)}");
        }
        bridge.Load(values);
        return bridge;
    }

    /// <summary>The bridge as an adapter the inference side reads.</summary>
    public static LoopAdapter Adapter(LoopBridge bridge, string name, string? source, int defaultPasses, int trainedPasses)
    {
        var s = bridge.Shape;
        var v = bridge.Values();
        float[]? Opt(string key) => v.TryGetValue(key, out var x) ? x : null;
        LoopGate Gate(string n) => new(v[n + ".base"], Opt(n + ".by_pass"), Opt(n + ".by_left"));
        return new LoopAdapter
        {
            Name = name, Source = source, Start = s.Start, End = s.End, Streams = s.Streams, Hidden = s.Hidden, Eps = (float)s.Eps,
            DefaultPasses = defaultPasses, TrainedPasses = trainedPasses, Slots = s.Slots,
            PreviousNorm = v["entry.previous_norm"], AnchorNorm = v["entry.anchor_norm"],
            Entry = new LoopLowRank(v["entry.down"], v["entry.up"], s.EntryRank, 2 * s.Width),
            Carry = Gate("entry.carry"), Inject = Gate("entry.inject"),
            Mixers = s.Mixers.Order().ToDictionary(l => l, l => new LoopMixer(v[$"mixer.{l}.norm"],
                new LoopLowRank(v[$"mixer.{l}.down"], v[$"mixer.{l}.up"], s.MixerRank, s.Width),
                Gate($"mixer.{l}.gain"), Gate($"mixer.{l}.scale"))),
        };
    }
}
