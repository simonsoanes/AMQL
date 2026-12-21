using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>Where a rank-one edit of the mixer output projections goes for a target at one tap: the layers edited, each
/// layer's visits that reach the tap along the residual, the output conv's lags along the edit's direction, and the
/// projection's input width.</summary>
/// <param name="TapVisit">The tap (a visit index; a layer index on a plain stack).</param>
/// <param name="Layers">The layers edited, ascending.</param>
/// <param name="VisitsOf">Each edited layer's visits that reach the tap, ascending.</param>
/// <param name="Lags">Each edited layer's output conv lags along the direction ([1] without a conv).</param>
/// <param name="Widths">Each edited layer's projection input width (the key's length).</param>
/// <param name="Notes">Layers asked for and left alone, with why.</param>
public sealed record MixerEditLayout(int TapVisit, int[] Layers, IReadOnlyDictionary<int, int[]> VisitsOf, IReadOnlyDictionary<int, double[]> Lags,
    IReadOnlyDictionary<int, int> Widths, IReadOnlyList<string> Notes)
{
    /// <summary>The visit → layer map of every edited layer's reaching visits.</summary>
    public Dictionary<int, int> VisitLayer() => Layers.SelectMany(l => VisitsOf[l].Select(v => (v, l))).ToDictionary(x => x.v, x => x.l);

    /// <summary>The most rows any edited layer's key reads (its conv's lags).</summary>
    public int MaxLags => Lags.Values.Max(a => a.Length);
}

/// <summary>
/// The layer choice shared by <c>distil refuse</c> and <c>persona bake</c>: a layer's mixer output projection can take
/// a rank-one edit that lands in the residual unchanged when nothing but the residual join follows it (no post norm,
/// no gated residual, no output conv with input-dependent taps), and it helps a target at a tap only when one of its
/// visits reaches that tap along the residual (<see cref="DirectionalAblation.ReachingVisits"/>).
/// </summary>
public static class MixerEdit
{
    /// <summary>A layer's mixer output projection: the softmax attention's, or the linear attention's.</summary>
    public static OperandRef OutputProjection(ComponentOpPlan plan, int layer) =>
        plan.Layers[layer].Attention?.OProj ?? plan.Layers[layer].LinearAttention?.OutProj
        ?? throw new CliException($"layer {layer} has no mixer output projection");

    /// <summary>The output conv's lags along <paramref name="r"/> for a layer (one lag of 1 without a conv).</summary>
    public static double[] Lags(LayerPlan layer, WeightLoader weights, float[] r) =>
        layer.MixerOutputConv is { Weight: { } w } conv
            ? DirectionalAblation.ConvLags(weights.Vector(w, conv.Channels * conv.Kernel), conv.Channels, conv.Kernel, r)
            : [1];

    /// <summary>
    /// The layout for a target at <paramref name="tapVisit"/> along <paramref name="direction"/>: the layers asked for
    /// (those that cannot be edited are noted and left alone), or by default up to <paramref name="max"/> editable layers
    /// reaching the tap, nearest first, returned in ascending order.
    /// </summary>
    public static MixerEditLayout Layout(ComponentOpPlan plan, OperandStore store, WeightLoader weights, int tapVisit, float[] direction,
        IEnumerable<int>? asked = null, int max = 6)
    {
        var schedule = plan.Schedule;
        var reach = DirectionalAblation.ReachingVisits(schedule, l => plan.Layers[l].OpensBlock, plan.DepthLoop, tapVisit);
        var reachLayers = reach.Select(v => schedule[v].Layer).Distinct().ToList();   // nearest first
        var notes = new List<string>();
        string? Why(int l)
        {
            var L = plan.Layers[l];
            return L.Attention is null && L.LinearAttention is null ? "it has no attention"
                : L.PostAttentionNorm is not null || L.MixerHyperConnection is not null ? "a post norm or gated residual follows the mixer"
                : L.MixerOutputConv is { Weight: null } ? "its mixer's output conv has input-dependent taps"
                : !reachLayers.Contains(l) ? "no visit of it reaches the direction's along the residual"
                : null;
        }
        int[] layers;
        if (asked is not null)
        {
            var list = new List<int>();
            foreach (int l in asked)
            {
                if (Why(l) is { } why)
                {
                    notes.Add($"layer {l}: {why}; left alone");
                }
                else
                {
                    list.Add(l);
                }
            }
            layers = list.ToArray();
        }
        else
        {
            layers = reachLayers.Where(l => Why(l) is null).Take(max).OrderBy(l => l).ToArray();
        }
        if (layers.Length == 0) throw new CliException("no layer to edit");
        var visitsOf = layers.ToDictionary(l => l, l => reach.Where(v => schedule[v].Layer == l).OrderBy(v => v).ToArray());
        var lags = layers.ToDictionary(l => l, l => Lags(plan.Layers[l], weights, direction));
        var widths = layers.ToDictionary(l => l, l => (int)store.Resolve(OutputProjection(plan, l)).Shape[^1]);
        return new MixerEditLayout(tapVisit, layers, visitsOf, lags, widths, notes);
    }
}
