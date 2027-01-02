using System.Globalization;
using System.Text.RegularExpressions;
using Amql.Inference;

namespace Amql.Train;

/// <summary>One routed expert: the layer it is in and its index in that layer's router.</summary>
public readonly record struct ExpertChoice(int Layer, int Expert)
{
    public override string ToString() => $"{Layer}:{Expert}";
}

/// <summary>
/// The routed experts a run trains, named by the client (docs/expert-training.md): <c>layer:expert</c> for one expert, or a
/// concept of the container's expert map (<see cref="ExpertMap"/>), alias or group, as <c>name</c> for the one expert it uses
/// most or <c>name:N</c> for its N strongest (<see cref="ExpertMapDescription.StrongestOf"/>). Each chosen expert's gate, up and
/// down projections become the run's whole selection; the router and every other weight stay frozen.
/// </summary>
public static class ExpertSelection
{
    /// <summary>Resolves <paramref name="specs"/> (each may hold several, comma-separated) against the plan and the map, in
    /// order, without repeats. Throws <see cref="ArgumentException"/> for an expert the plan does not have, a concept the map
    /// does not know, a map of another shape, or a layer whose experts are packed into one stack.</summary>
    public static IReadOnlyList<ExpertChoice> Resolve(IEnumerable<string> specs, ComponentOpPlan plan, ExpertMap? map,
        Action<string>? log = null)
    {
        var chosen = new List<ExpertChoice>();
        foreach (string item in specs.SelectMany(s => s.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)))
        {
            int colon = item.LastIndexOf(':');
            string head = colon < 0 ? item : item[..colon];
            string tail = colon < 0 ? "" : item[(colon + 1)..];
            if (int.TryParse(head, NumberStyles.None, CultureInfo.InvariantCulture, out int layer))
            {
                if (!int.TryParse(tail, NumberStyles.None, CultureInfo.InvariantCulture, out int expert))
                {
                    throw new ArgumentException($"'{item}': an expert is layer:expert (two whole numbers) or a concept of the expert map");
                }
                chosen.Add(Check(plan, new ExpertChoice(layer, expert), item));
                continue;
            }
            int count = 1;
            if (colon >= 0 && (!int.TryParse(tail, NumberStyles.None, CultureInfo.InvariantCulture, out count) || count < 1))
            {
                throw new ArgumentException($"'{item}': a concept is name or name:N, N the number of its strongest experts (1 or more)");
            }
            if (map is null)
            {
                throw new ArgumentException($"'{item}': the container has no expert map (experts/map.json) to find the experts of a concept; " +
                    "measure one with expert-map, or name experts as layer:expert");
            }
            if (map.Layers != plan.Layers.Count)
            {
                throw new ArgumentException($"the expert map covers {map.Layers} layers, the model has {plan.Layers.Count}: it was measured on another model");
            }
            if (plan.Layers.Select(l => l.Ffn?.Routed?.NumExperts).FirstOrDefault(n => n is not null) is { } experts && experts != map.Experts)
            {
                throw new ArgumentException($"the expert map covers {map.Experts} experts a layer, the model has {experts}: it was measured on another model");
            }
            var strongest = ExpertMapDescription.StrongestOf(map, head, count);
            if (strongest.Count == 0)
            {
                throw new ArgumentException(map.Find(head).Count == 0
                    ? $"'{head}' is not a concept, alias or group of the expert map"
                    : $"'{head}': the expert map has no expert it uses more than usual");
            }
            if (strongest.Count < count)
            {
                log?.Invoke($"experts:   '{head}' has {strongest.Count} expert(s) it uses more than usual, not {count}: training those");
            }
            foreach (var s in strongest)
            {
                chosen.Add(Check(plan, new ExpertChoice(s.Layer, s.Expert), item));
                log?.Invoke($"experts:   {head} -> layer {s.Layer} expert {s.Expert} (value {s.Value:F2}, {s.Ahead:F2} ahead of the next concept)");
            }
        }
        if (chosen.Count == 0)
        {
            throw new ArgumentException("no expert is named");
        }
        return chosen.Distinct().ToList();
    }

    /// <summary>The keys (<c>object/tensor</c>, as <see cref="ParameterSet"/> names its parameters) of the chosen experts'
    /// gate, up and down projections, in order.</summary>
    public static IReadOnlyList<string> Keys(IReadOnlyList<ExpertChoice> chosen, ComponentOpPlan plan)
    {
        var keys = new List<string>();
        foreach (var c in chosen)
        {
            var r = Routed(plan, c.Layer, c.ToString());
            string stack = r.Router.ObjectId;
            keys.Add($"{stack}/{r.ExpertGatePrefix}{c.Expert}.{r.ExpertGateStem}");
            keys.Add($"{stack}/{r.ExpertUpPrefix}{c.Expert}.{r.ExpertUpStem}");
            keys.Add($"{stack}/{r.ExpertDownPrefix}{c.Expert}.{r.ExpertDownStem}");
        }
        return keys.Distinct(StringComparer.Ordinal).ToList();
    }

    /// <summary>Exact patterns (<see cref="TrainSelection.Include"/>) for <see cref="Keys"/>, and with <paramref name="routes"/>
    /// for <see cref="RouteRows"/>' routers too.</summary>
    public static List<string> Patterns(IReadOnlyList<ExpertChoice> chosen, ComponentOpPlan plan, bool routes = false) =>
        Keys(chosen, plan).Concat(routes ? RouteRows(chosen, plan).Select(r => r.Key) : [])
            .Select(k => "^" + Regex.Escape(k) + "$").ToList();

    /// <summary><c>--train-expert-routes</c>: each chosen layer's router (its key) with the rows of the chosen experts there,
    /// the rows <see cref="RowUpdateMask.ForRows"/> lets move.</summary>
    public static IReadOnlyList<(string Key, IReadOnlyCollection<int> Rows)> RouteRows(IReadOnlyList<ExpertChoice> chosen, ComponentOpPlan plan) =>
        chosen.GroupBy(c => c.Layer).Select(g =>
        {
            var r = Routed(plan, g.Key, g.First().ToString());
            return ($"{r.Router.ObjectId}/{r.Router.TensorName}", (IReadOnlyCollection<int>)g.Select(c => c.Expert).Distinct().Order().ToList());
        }).ToList();

    /// <summary>The choices a run kept (<see cref="TrainOptions.TrainExperts"/>, each <c>layer:expert</c>) read back.</summary>
    public static IReadOnlyList<ExpertChoice> Parse(IEnumerable<string> kept) =>
        kept.Select(k =>
        {
            int colon = k.IndexOf(':');
            return colon > 0 && int.TryParse(k[..colon], NumberStyles.None, CultureInfo.InvariantCulture, out int l) &&
                   int.TryParse(k[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out int e)
                ? new ExpertChoice(l, e)
                : throw new ArgumentException($"'{k}' is not layer:expert");
        }).ToList();

    private static ExpertChoice Check(ComponentOpPlan plan, ExpertChoice c, string item)
    {
        var r = Routed(plan, c.Layer, item);
        if (c.Expert >= r.NumExperts)
        {
            throw new ArgumentException($"'{item}': layer {c.Layer} has {r.NumExperts} experts (0 to {r.NumExperts - 1})");
        }
        return c;
    }

    private static RoutedFfnOp Routed(ComponentOpPlan plan, int layer, string item)
    {
        if (layer < 0 || layer >= plan.Layers.Count)
        {
            throw new ArgumentException($"'{item}': the model has layers 0 to {plan.Layers.Count - 1}");
        }
        var r = plan.Layers[layer].Ffn?.Routed
            ?? throw new ArgumentException($"'{item}': layer {layer} has no routed experts");
        if (r.Packed is not null)
        {
            // One parameter holds every expert of the layer: training one would widen, step and export the whole stack.
            throw new ArgumentException($"'{item}': layer {layer} packs its experts into one stack; training chosen experts is built for " +
                "experts stored apart (one tensor each), not yet for packed stacks");
        }
        return r;
    }
}
