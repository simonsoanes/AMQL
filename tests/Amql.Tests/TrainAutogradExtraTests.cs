using Amql.Train;

namespace Amql.Tests;

/// <summary>The operations of the architectures beyond the plain decoder (Ops.Extra.cs),
/// checked as every other operation is: against central differences, and CUDA against CPU.</summary>
public partial class TrainAutogradTests
{
    private static IEnumerable<Case> ExtraCases()
    {
        yield return new Case("matmul", new[] { (5, 4), (4, 3) }, (t, v) => Ops.MatMul(t, v[0], v[1]));
        yield return new Case("linear-slice", new[] { (5, 4), (9, 4) }, (t, v) => Ops.LinearSlice(t, v[0], v[1], 3, 4));
        yield return new Case("concat", new[] { (3, 2), (3, 4), (3, 1) }, (t, v) => Ops.Concat(t, v[0], v[1], v[2]));
        yield return new Case("mul-row", new[] { (4, 5), (1, 5) }, (t, v) => Ops.MulRow(t, v[0], v[1], 0.5f));
        // A layer's one-value output scale (gemma 4's layer_scalar), differentiated: ∂s = Σ dy·x.
        yield return new Case("output-scale", new[] { (4, 5), (1, 1) }, (t, v) => TrainableModel.OutputScale(t, v[0], v[1]));
        yield return new Case("broadcast-col", new[] { (4, 1), (4, 3) }, (t, v) => Ops.Mul(t, Ops.BroadcastCol(t, v[0], 3), v[1]));
        yield return new Case("scatter-rows", new[] { (2, 3), (3, 3) }, (t, v) => Ops.ScatterRows(t, new[]
        {
            (v[0], t.Own(t.Backend.Indices(new[] { 0, 2 }))),
            (v[1], t.Own(t.Backend.Indices(new[] { 1, 2, 3 }))),
        }, 5, 3));
        yield return new Case("row-softmax", new[] { (4, 5) }, (t, v) => Ops.RowSoftmax(t, Ops.Scale(t, v[0], 2f)));
        yield return new Case("clip-active", new[] { (6, 4) }, (t, v) => Ops.Clip(t, v[0], 4, 0.1));
        yield return new Case("clip-idle", new[] { (6, 4) }, (t, v) => Ops.Clip(t, v[0], 4, 10.0));
        yield return new Case("sum-normalize", new[] { (3, 4) }, (t, v) => Ops.SumNormalize(t, v[0], 1e-3f),
            Draw: (_, _, rng) => (float)(0.2 + rng.NextDouble()));
        yield return new Case("signed-root", new[] { (3, 5) }, (t, v) => Ops.SignedRoot(t, v[0], 1e-6f),
            Draw: (_, j, rng) => (float)((j % 2 == 0 ? 1 : -1) * (0.2 + rng.NextDouble())));
        // Two sequences of 5, six channels in two tap heads, three taps.
        yield return new Case("dynamic-conv", new[] { (10, 6), (3, 6), (10, 6) }, (t, v) => Ops.DynamicConv(t, v[0], v[1], v[2], 2, 5, 3, 2));
        yield return new Case("dilated-conv", new[] { (12, 3), (3, 3) }, (t, v) => Ops.DilatedConv(t, v[0], v[1], 2, 6, 3, 2));
        // q [B·T, 4 heads·8], k/v [B·T, 2 heads·8], profile [B·T, 4·3], sinks [B·T, 4].
        var shape = new AttentionShape(2, 5, 4, 2, 8, 0.35f, 0f, true, 0);
        yield return new Case("attn-bias-sinks", new[] { (10, 32), (10, 16), (10, 16), (10, 12), (10, 4) }, (t, v) =>
            Ops.AttentionEx(t, v[0], v[1], v[2], shape, v[3], 3, v[4]));
        yield return new Case("attn-bias-window", new[] { (10, 32), (10, 16), (10, 16), (10, 12) }, (t, v) =>
            Ops.AttentionEx(t, v[0], v[1], v[2], shape with { Window = 2 }, v[3], 3, null));
        yield return new Case("attn-sinks-softcap", new[] { (10, 32), (10, 16), (10, 16), (10, 4) }, (t, v) =>
            Ops.AttentionEx(t, v[0], v[1], v[2], shape with { Softcap = 3f }, null, 0, v[3]));
    }
}
