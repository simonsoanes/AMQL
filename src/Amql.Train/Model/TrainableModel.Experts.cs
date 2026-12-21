using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// Routed experts as the runtime computes them: the router's scores (a softmax over
/// every expert, or sigmoids), the top-k choice made on the host from those values
/// exactly as the runtime makes it (not differentiated), the chosen weights
/// (normalised over the chosen where the policy says, times the route and expert
/// scales), each chosen expert's FFN over the rows that chose it, and the weighted
/// sum; a shared expert and a dense FFN beside the experts. Gradients reach the
/// chosen experts and, through the chosen weights, the router.
/// </summary>
public sealed partial class TrainableModel
{
    /// <summary>Why the experts cannot be trained, or null.</summary>
    private static string? ExpertRefusal(RoutedFfnOp routed, OperandStore? store, bool nvfp4Native)
    {
        if (routed.GatePolicy is ExpertGateClampedGlu)
        {
            return "experts with a clamped GLU gate";
        }
        if (routed.Packed is { } packed &&
            new[] { packed.GateUp, packed.Down }.Any(o => o.Scale is not null || o.Amax is not null || o.Denominator is not null))
        {
            // Native NVFP4 training holds an NVFP4 stack as its codes (ParameterSet.GetPacked); MXFP8 and the rest
            // are not taken.
            bool nvfp4 = store is not null && new[] { packed.GateUp, packed.Down }.All(o =>
                store.DtypeOf(o.Elements.ObjectId, o.Elements.TensorName) == Amql.Safetensors.Dtype.FP4 &&
                o.Scale is not null && o.Amax is not null && o.Denominator is not null);
            if (!(nvfp4Native && nvfp4))
            {
                return nvfp4
                    ? "packed experts stored as NVFP4 (training needs them widened first, or --nvfp4 native to train their codes)"
                    : "packed experts stored in a scaled low-precision format other than NVFP4, such as MXFP8 (training needs them " +
                      "widened first; --nvfp4 native takes NVFP4 stacks only)";
            }
        }
        if (routed.TopK > routed.NumExperts)
        {
            return $"top-{routed.TopK} of {routed.NumExperts} experts";
        }
        if (routed.Activation == Activation.Relu)
        {
            return "experts with a gated ReLU";
        }
        return null;
    }

    /// <summary>
    /// The discrete choices a forward pass makes (experts, sparse keys), for checking
    /// gradients against finite differences: recorded on one pass and replayed on the
    /// next, so a perturbed weight is measured with the same choices the gradient
    /// was taken under. Null (the default) chooses afresh every time.
    /// </summary>
    internal sealed class ChoiceLog
    {
        public bool Replay { get; set; }
        public List<object> Items { get; } = new();
        internal int Next;
    }

    internal ChoiceLog? Choices { get; set; }

    private T Choose<T>(Func<T> make) where T : class
    {
        if (Choices is not { } log)
        {
            return make();
        }
        if (log.Replay)
        {
            return (T)log.Items[log.Next++];
        }
        var value = make();
        log.Items.Add(value);
        return value;
    }

    private static ActKind ActOf(Activation a) => a switch
    {
        Activation.Silu => ActKind.Silu,
        Activation.Gelu or Activation.GeluTanh => ActKind.GeluTanh,
        Activation.Relu => ActKind.Relu,
        _ => throw new UnsupportedOperatorException($"activation {a}"),
    };

    /// <summary>What the router scores (GenericRuntime.RouterInput).</summary>
    private Var RouterInput(Tape tape, Var x, RoutedFfnOp r)
    {
        int d = r.HiddenSize;
        var input = x;
        if (r.RouterInputNormEps is { } eps)
        {
            input = Ops.Norm(tape, input, NormKind.Rms, d, null, 0f, null, eps);
        }
        if (r.RouterScale is { } scale)
        {
            input = Ops.Scale(tape, Ops.MulRow(tape, input, W(scale, 1, d)), (float)(1.0 / Math.Sqrt(d)));
        }
        return input;
    }

    /// <summary>The routed FFN of <paramref name="x"/>; the router reads
    /// <paramref name="routeBy"/> when given (experts beside a dense FFN).</summary>
    private Var RoutedFfn(Tape tape, RoutedFfnOp r, Var x, Var? routeBy)
    {
        int n = x.Rows, d = r.HiddenSize, experts = r.NumExperts, topK = r.TopK;
        var logits = Ops.Linear(tape, RouterInput(tape, routeBy ?? x, r), W(r.Router, experts, d));
        bool sigmoid = r.RoutingPolicy == ExpertRoutingPolicy.SigmoidNormalisedOverSelected;
        var scores = sigmoid ? Ops.Act(tape, ActKind.Sigmoid, logits) : Ops.RowSoftmax(tape, logits);

        // The choice, on the host, from the same values the weights are made of.
        var chosen = Choose(() =>
        {
            var host = scores.Value.ToArray();
            float[]? selectionBias = r.SelectionBias is { } sb ? W(sb, 1, experts).Value.ToArray() : null;
            var result = new int[n * topK];
            var order = new int[experts];
            var key = new double[experts];
            for (int row = 0; row < n; row++)
            {
                for (int e = 0; e < experts; e++)
                {
                    order[e] = e;
                    key[e] = host[row * experts + e] + (selectionBias is null ? 0.0 : selectionBias[e]);
                }
                // Highest first, an earlier expert first among equals (a stable descending sort).
                var picked = order.OrderByDescending(e => key[e]).Take(topK).ToArray();
                picked.CopyTo(result, row * topK);
            }
            return result;
        });

        var flat = tape.Own(_b.Indices(Enumerable.Range(0, n * topK).Select(s => s / topK * experts + chosen[s]).ToArray()));
        var weights = Ops.Reshape(tape, Ops.Rows(tape, Ops.Reshape(tape, scores, n * experts, 1), flat), n, topK);
        if (sigmoid)
        {
            weights = Ops.SumNormalize(tape, weights, 1e-20f);
            if (r.RouteScale != 1.0)
            {
                weights = Ops.Scale(tape, weights, (float)r.RouteScale);
            }
        }
        else if (r.RoutingPolicy == ExpertRoutingPolicy.NormalisedOverSelected)
        {
            weights = Ops.SumNormalize(tape, weights, 0f);
        }
        if (r.ExpertScale is { } es)
        {
            var which = tape.Own(_b.Indices(chosen));
            weights = Ops.Mul(tape, weights, Ops.Reshape(tape, Ops.Rows(tape, Wd(es, experts, 1), which), n, topK));
        }
        var perSlot = Ops.Reshape(tape, weights, n * topK, 1);

        var users = new SortedDictionary<int, List<int>>();
        for (int s = 0; s < chosen.Length; s++)
        {
            if (!users.TryGetValue(chosen[s], out var list))
            {
                users[chosen[s]] = list = new List<int>();
            }
            list.Add(s);
        }
        var parts = new List<(Var, IndexTensor)>();
        foreach (var (e, slots) in users)
        {
            var rows = tape.Own(_b.Indices(slots.Select(s => s / topK).ToArray()));
            var slotIdx = tape.Own(_b.Indices(slots.ToArray()));
            var output = Expert(tape, r, e, Ops.Rows(tape, x, rows));
            var weight = Ops.BroadcastCol(tape, Ops.Rows(tape, perSlot, slotIdx), d);
            parts.Add((Ops.Mul(tape, output, weight), rows));
        }
        var y = Ops.ScatterRows(tape, parts, n, d);

        if (r.SharedExpert is { } shared)
        {
            var s = DenseFfn(tape, x, shared);
            if (r.SharedExpertGate is { } g)
            {
                var gate = Ops.Act(tape, ActKind.Sigmoid, Ops.Linear(tape, x, W(g, 1, d)));
                s = Ops.Mul(tape, s, Ops.BroadcastCol(tape, gate, d));
            }
            y = Ops.Add(tape, y, s);
        }
        return y;
    }

    /// <summary>One expert's FFN over the rows that chose it.</summary>
    private Var Expert(Tape tape, RoutedFfnOp r, int e, Var x)
    {
        int d = r.HiddenSize, width = r.ExpertIntermediateSize;
        Var gate, up;
        Func<Var, Var> down;
        if (r.Packed is { } packed)
        {
            var gateUp = Ops.LinearSlice(tape, x, Parameters.GetPacked(packed.GateUp, r.NumExperts, 2 * width, d), e * 2 * width, 2 * width);
            gate = Ops.GatherCols(tape, gateUp, packed.InterleavedGateUp
                ? Map($"even:{width}", () => Enumerable.Range(0, width).Select(j => 2 * j).ToArray())
                : Range(0, width));
            up = Ops.GatherCols(tape, gateUp, packed.InterleavedGateUp
                ? Map($"odd:{width}", () => Enumerable.Range(0, width).Select(j => 2 * j + 1).ToArray())
                : Range(width, width));
            var stack = Parameters.GetPacked(packed.Down, r.NumExperts, d, width);
            down = a => Ops.LinearSlice(tape, a, stack, e * d, d);
        }
        else
        {
            var (g, u, dn) = ExpertOperands(r, e);
            gate = Ops.Linear(tape, x, W(g, width, d));
            up = Ops.Linear(tape, x, W(u, width, d));
            var downWeight = W(dn, d, width);
            down = a => Ops.Linear(tape, a, downWeight);
        }
        Var inner = r.GatePolicy is ExpertGateSoftcappedGlu soft
            ? Ops.Mul(tape,
                Ops.Mul(tape, Ops.Softcap(tape, gate, (float)soft.GateCap), Ops.Act(tape, ActKind.Sigmoid, gate)),
                Ops.Softcap(tape, up, (float)soft.UpCap))
            : Ops.Glu(tape, ActOf(r.Activation), gate, up);
        return down(inner);
    }

    /// <summary>Expert <paramref name="e"/>'s gate, up and down operands, by the names the runtime reads.</summary>
    private static (OperandRef Gate, OperandRef Up, OperandRef Down) ExpertOperands(RoutedFfnOp r, int e)
    {
        string stack = r.Router.ObjectId;
        return (new OperandRef(stack, $"{r.ExpertGatePrefix}{e}.{r.ExpertGateStem}"),
            new OperandRef(stack, $"{r.ExpertUpPrefix}{e}.{r.ExpertUpStem}"),
            new OperandRef(stack, $"{r.ExpertDownPrefix}{e}.{r.ExpertDownStem}"));
    }

    /// <summary>GenericRuntime.RunHybridFfn: the dense FFN of the normalised input
    /// beside the experts of the residual.</summary>
    private Var HybridFfn(Tape tape, Var normed, Var residual, RoutedFfnOp routed, HybridFfn hybrid)
    {
        int hidden = routed.HiddenSize;
        var dense = DenseFfn(tape, normed, hybrid.Dense);
        if (hybrid.DenseOut is { } denseOut)
        {
            dense = Norm(tape, dense, denseOut, hidden);
        }
        var routedIn = hybrid.RoutedIn is { } inNorm ? Norm(tape, residual, inNorm, hidden) : residual;
        var experts = RoutedFfn(tape, routed, routedIn, residual);
        if (hybrid.RoutedOut is { } outNorm)
        {
            experts = Norm(tape, experts, outNorm, hidden);
        }
        return Ops.Add(tape, dense, experts);
    }

    /// <summary>Touches every expert weight, so each is a parameter from the first step.</summary>
    private void LoadExpertWeights(RoutedFfnOp r)
    {
        int d = r.HiddenSize, width = r.ExpertIntermediateSize;
        W(r.Router, r.NumExperts, d);
        Wo(r.SelectionBias, 1, r.NumExperts);
        Wdo(r.ExpertScale, r.NumExperts, 1);
        Wo(r.RouterScale, 1, d);
        Wo(r.SharedExpertGate, 1, d);
        if (r.Packed is { } packed)
        {
            Parameters.GetPacked(packed.GateUp, r.NumExperts, 2 * width, d);
            Parameters.GetPacked(packed.Down, r.NumExperts, d, width);
        }
        else
        {
            // Each expert its own unit under streaming (TrainableModel.Stream.cs): fetched only when chosen.
            string layerScope = Parameters.Scope;
            for (int e = 0; e < r.NumExperts; e++)
            {
                Parameters.Scope = ExpertUnit(layerScope, e);
                var (g, u, dn) = ExpertOperands(r, e);
                W(g, width, d);
                W(u, width, d);
                W(dn, d, width);
            }
            Parameters.Scope = layerScope;
        }
        foreach (var dense in new[] { r.SharedExpert, r.Hybrid?.Dense })
        {
            if (dense is not null)
            {
                Wo(dense.Gate, dense.IntermediateSize, d);
                W(dense.Up, dense.IntermediateSize, d);
                W(dense.Down, d, dense.IntermediateSize);
                Wo(dense.GateBias, 1, dense.IntermediateSize);
                Wo(dense.UpBias, 1, dense.IntermediateSize);
                Wo(dense.DownBias, 1, d);
            }
        }
        if (r.Hybrid is { } h)
        {
            foreach (var n in new[] { h.DenseOut, h.RoutedIn, h.RoutedOut })
            {
                if (n is not null) NormWeights(n);
            }
        }
    }
}
