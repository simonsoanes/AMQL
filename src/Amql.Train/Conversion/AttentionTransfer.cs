using System.Diagnostics;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>What one layer's mixer saw and produced on the calibration windows: [windows·seq, hidden] each, row-major.</summary>
public sealed record MixerActivations(float[] Input, float[] Output, int Windows, int Seq, int Hidden);

/// <summary>How attention transfer trains one converted layer.</summary>
public sealed record TransferOptions(int Steps = 200, int Batch = 4, double LearningRate = 1e-3, double MinLearningRate = 1e-4,
    int Warmup = 10, double ClipNorm = 1.0, int Seed = 1234);

/// <summary>One layer's attention transfer on the held-out windows: the mean squared error against the attention output
/// as initialised, after the output-scale fit (<see cref="FittedLoss"/>, where training starts) and after training,
/// the first and last also relative to the output's mean square (the fraction of the attention output not reproduced).</summary>
public sealed record TransferResult(int Layer, double InitialLoss, double FinalLoss, double InitialRelative, double FinalRelative,
    int Steps, long Tokens, double Seconds, double FittedLoss = double.NaN);

/// <summary>
/// Attention transfer (LoLCATs, Zhang et al. 2024, stage 1; "The Mamba in the Llama", Wang et al. 2024): a converted
/// layer's new mixer is trained alone to reproduce the original layer's attention output from the same input, on
/// activations captured from the original model, everything else frozen. The loss is the mean squared error over every
/// element; its gradient seeds the tape's backward through the trainer's own operators (the gated delta rule, its gates,
/// conv and gated norm), and the update is the trainer's AdamW.
/// </summary>
public static class AttentionTransfer
{
    /// <summary>Runs the original model over <paramref name="windows"/> (equal-length token windows) and keeps, for
    /// each of <paramref name="layers"/>, the mixer's input (after the layer's input norm) and its output.</summary>
    public static Dictionary<int, MixerActivations> Capture(ComponentOpPlan plan, OperandStore store, IBackend backend,
        IReadOnlyList<int[]> windows, IReadOnlyCollection<int> layers, int batch = 4)
    {
        if (windows.Count == 0) throw new ArgumentException("no calibration windows");
        int seq = windows[0].Length;
        if (windows.Any(w => w.Length != seq)) throw new ArgumentException("calibration windows must have one length");
        int hidden = plan.HiddenSize;
        var inputs = layers.ToDictionary(l => l, _ => new float[(long)windows.Count * seq * hidden]);
        var outputs = layers.ToDictionary(l => l, _ => new float[(long)windows.Count * seq * hidden]);
        // Nothing is trained: an include pattern that matches no key freezes every weight.
        // The probe fires in the layer-major path only: a stack that runs by visit (a loop, a block residual, a
        // row-exact layer) never calls it, and its layers have no gated-delta counterpart there anyway.
        if (plan.RunsByVisit)
            throw new InvalidOperationException("the stack runs by visit (a loop, a block residual or a row-exact layer); its mixers cannot be captured");
        using var model = new TrainableModel(plan, store, backend, TrainSelection.From(["^$"], []), seq) { RecomputeLayers = false };
        var probed = layers.ToDictionary(l => l, _ => 0);
        for (int w0 = 0; w0 < windows.Count; w0 += batch)
        {
            int n = Math.Min(batch, windows.Count - w0);
            var ids = windows.Skip(w0).Take(n).SelectMany(w => w).ToArray();
            long offset = (long)w0 * seq * hidden;
            foreach (int l in layers) probed[l] = 0;
            model.MixerProbe = (layer, h, mix) =>
            {
                if (!inputs.TryGetValue(layer, out var input)) return;
                probed[layer]++;
                h.Value.ToArray().CopyTo(input, offset);
                mix.Value.ToArray().CopyTo(outputs[layer], offset);
            };
            using var tape = new Tape(backend) { Recording = false };
            model.Hidden(tape, new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = n, Seq = seq });
            // Every requested layer exactly once per batch: anything else leaves zeros or overwritten rows behind.
            foreach (var (l, times) in probed)
                if (times != 1)
                    throw new InvalidOperationException($"layer {l}'s mixer ran {times} times in a forward pass, not once; it cannot be captured");
        }
        return layers.ToDictionary(l => l, l => new MixerActivations(inputs[l], outputs[l], windows.Count, seq, hidden));
    }

    /// <summary>The selection that trains layer <paramref name="layer"/>'s gated-delta mixer only.</summary>
    public static TrainSelection MixerSelection(int layer) =>
        TrainSelection.From([$"/{layer}\\.linear_attn\\."], []);

    /// <summary>A plan of the converted layer alone (with the embedding, final norm and head, which the trainable model
    /// requires but the transfer never runs), so only that layer's weights are loaded.</summary>
    public static ComponentOpPlan LayerAlone(ComponentOpPlan plan, int layer) => new()
    {
        ComponentId = plan.ComponentId,
        Embedding = plan.Embedding,
        Layers = [plan.Layers[layer]],
        FinalNorm = plan.FinalNorm,
        Output = plan.Output,
        ResidualScale = plan.ResidualScale,
    };

    /// <summary>The mean squared error of the mixer on windows <paramref name="pick"/> of <paramref name="data"/>; with
    /// <paramref name="backward"/>, its gradient added to the trained weights'.</summary>
    public static double Loss(TrainableModel model, int layerInPlan, MixerActivations data, IReadOnlyList<int> pick, bool backward)
    {
        var b = model.Backend;
        int rows = pick.Count * data.Seq;
        long width = (long)data.Seq * data.Hidden;
        var x = new float[rows * data.Hidden];
        var y = new float[rows * data.Hidden];
        for (int i = 0; i < pick.Count; i++)
        {
            Array.Copy(data.Input, pick[i] * width, x, i * width, width);
            Array.Copy(data.Output, pick[i] * width, y, i * width, width);
        }
        using var tape = new Tape(b) { Recording = backward };
        var xt = b.Alloc(rows, data.Hidden);
        b.Upload(xt, x);
        var input = tape.Leaf(xt, requiresGrad: false);
        var output = model.MixerOf(tape, input, layerInPlan, pick.Count, data.Seq);
        using var diff = b.Alloc(rows, data.Hidden);
        b.Upload(diff, y);
        b.Axpby(1f, output.Value, -1f, diff);   // output − target
        double n = (double)rows * data.Hidden;
        double loss = b.SumSquares(diff) / n;
        if (backward && output.RequiresGrad)
        {
            b.Axpby(0f, diff, (float)(2.0 / n), diff);   // ∂(Σd²/n)/∂output = 2d/n
            tape.Backward(output, rootGrad: diff);
        }
        return loss;
    }

    /// <summary>
    /// The mixer's output is linear in its gated norm's weight, so one least-squares factor α = ⟨ŷ, y⟩ / ⟨ŷ, ŷ⟩ over
    /// some training windows puts the initialised output on the attention output's scale (the gated norm makes each
    /// head's output unit RMS, which an attention head's output is not). A non-positive α leaves the weight as it is.
    /// </summary>
    private static void FitOutputScale(TrainableModel model, int layer, MixerActivations data, IReadOnlyList<int> pick)
    {
        var b = model.Backend;
        int rows = pick.Count * data.Seq;
        long width = (long)data.Seq * data.Hidden;
        var x = new float[rows * data.Hidden];
        for (int i = 0; i < pick.Count; i++) Array.Copy(data.Input, pick[i] * width, x, i * width, width);
        float[] predicted;
        using (var tape = new Tape(b) { Recording = false })
        {
            var xt = b.Alloc(rows, data.Hidden);
            b.Upload(xt, x);
            predicted = model.MixerOf(tape, tape.Leaf(xt, requiresGrad: false), 0, pick.Count, data.Seq).Value.ToArray();
        }
        double dot = 0, self = 0;
        for (int i = 0; i < pick.Count; i++)
            for (long j = 0; j < width; j++)
            {
                double p = predicted[i * width + j];
                dot += p * data.Output[pick[i] * width + j];
                self += p * p;
            }
        if (!(dot > 0) || !(self > 0)) return;
        double alpha = Math.Clamp(dot / self, 1e-3, 1e3);
        var norm = model.Parameters.Find(model.Plan.Layers[0].LinearAttention!.NormWeight.ObjectId + "/" +
                                         model.Plan.Layers[0].LinearAttention!.NormWeight.TensorName)
                   ?? throw new InvalidOperationException($"layer {layer}: the gated norm's weight is not trained");
        b.Axpby(0f, norm.Value, (float)alpha, norm.Value);
    }

    /// <summary>
    /// Trains layer <paramref name="layer"/>'s mixer of <paramref name="convertedPlan"/> (a plan of the converted
    /// container) to match <paramref name="data"/>, and returns its trained tensors (keyed by name under
    /// <c>{layer}.linear_attn.</c>) with the losses. The last batch of windows is held out to measure the losses.
    /// </summary>
    public static (Dictionary<string, float[]> Weights, TransferResult Result) Train(ComponentOpPlan convertedPlan, OperandStore store,
        IBackend backend, int layer, MixerActivations data, TransferOptions options, Action<int, double>? progress = null)
    {
        if (convertedPlan.Layers[layer].LinearAttention is null)
            throw new ArgumentException($"layer {layer} of the converted plan is not a gated-delta layer");
        var clock = Stopwatch.StartNew();
        using var model = new TrainableModel(LayerAlone(convertedPlan, layer), store, backend, MixerSelection(layer), data.Seq);
        var trainable = model.Parameters.Trainable.ToList();
        if (trainable.Count == 0) throw new InvalidOperationException($"layer {layer}: no gated-delta weight to train");
        model.Parameters.AllocateMoments();

        // Held-out windows score the loss (and the ranking built on it); the rest train. At least one is held out.
        if (data.Windows < 2)
            throw new InvalidOperationException($"layer {layer}: attention transfer needs at least two calibration windows (one is held out)");
        int held = Math.Clamp(data.Windows / 4 + 1, 1, Math.Min(options.Batch, data.Windows - 1));
        var measure = Enumerable.Range(data.Windows - held, held).ToArray();
        var trainOn = Enumerable.Range(0, data.Windows - held).ToArray();
        double targetSquare = 0;
        foreach (int w in measure)
            for (long i = (long)w * data.Seq * data.Hidden, e = i + (long)data.Seq * data.Hidden; i < e; i++)
                targetSquare += (double)data.Output[i] * data.Output[i];
        targetSquare /= (double)measure.Length * data.Seq * data.Hidden;
        // A silent target is a capture that did not happen, never a perfect fit.
        if (!(targetSquare > 0))
            throw new InvalidOperationException($"layer {layer}: the captured attention output is zero on the held-out windows");
        double initial = Loss(model, 0, data, measure, backward: false);
        FitOutputScale(model, layer, data, trainOn.Take(Math.Max(1, 2 * options.Batch)).ToArray());
        double fitted = Loss(model, 0, data, measure, backward: false);

        var rng = new Random(options.Seed + layer);
        var order = trainOn.OrderBy(_ => rng.Next()).ToArray();
        int cursor = 0;
        long tokens = 0;
        for (int step = 1; step <= options.Steps; step++)
        {
            var pick = new List<int>();
            for (int i = 0; i < Math.Min(options.Batch, order.Length); i++)
            {
                if (cursor == order.Length)
                {
                    cursor = 0;
                    order = order.OrderBy(_ => rng.Next()).ToArray();
                }
                pick.Add(order[cursor++]);
            }
            model.Parameters.ZeroGrads();
            double loss = Loss(model, 0, data, pick, backward: true);
            tokens += (long)pick.Count * data.Seq;
            double norm = Math.Sqrt(trainable.Sum(p => backend.SumSquares(p.Grad!)));
            if (!double.IsFinite(norm)) throw new InvalidOperationException($"layer {layer}: the transfer gradient is not finite at step {step}");
            if (options.ClipNorm > 0 && norm > options.ClipNorm)
                foreach (var p in trainable) backend.Axpby(0f, p.Grad!, (float)(options.ClipNorm / norm), p.Grad!);
            double lr = step <= options.Warmup ? options.LearningRate * step / Math.Max(1, options.Warmup)
                : options.MinLearningRate + 0.5 * (options.LearningRate - options.MinLearningRate) *
                  (1 + Math.Cos(Math.PI * (step - options.Warmup) / Math.Max(1, options.Steps - options.Warmup)));
            float bias1 = (float)(1 - Math.Pow(0.9, step));
            float bias2 = (float)(1 - Math.Pow(0.999, step));
            foreach (var p in trainable)
                backend.AdamW(p.Value, p.Grad!, p.M!, p.V!, (float)lr, 0.9f, 0.999f, 1e-8f, 0f, bias1, bias2);
            progress?.Invoke(step, loss);
        }
        backend.Synchronize();
        double final = Loss(model, 0, data, measure, backward: false);
        string prefix = $"{layer}.linear_attn.";
        var weights = model.Parameters.Trainable.ToDictionary(p => p.Ref.TensorName[prefix.Length..], p => p.Value.ToArray());
        return (weights, new TransferResult(layer, initial, final, initial / targetSquare, final / targetSquare, options.Steps, tokens,
            clock.Elapsed.TotalSeconds, fitted));
    }
}
