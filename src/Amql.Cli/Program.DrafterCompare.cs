using System.Diagnostics;
using Amql.Train;
using Amql.Train.Block;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// <c>drafter train ... --compare-bf16 N [--compare-steps 60]</c>: BF16 products against f32 on the same
    /// sequences, cheaply. N sequences are made once (the model's prefill paid once) and kept. Then (1) each sequence's
    /// forward and backward under f32 and under BF16, no optimiser step: the loss difference, and for each weight tensor
    /// the cosine and the relative norm difference of the two gradients summed over the sequences; (2) only when every
    /// cosine is above 0.99, <c>--compare-steps</c> optimiser steps each from the same start on the same sequences,
    /// <c>--sequences-a-step</c> a step in turn, at the run's learning rate after its warm-up, comparing the losses and
    /// the anchors a second. Nothing is written past the log. <c>--compare-mode fused</c> compares the fused block
    /// attention (<see cref="BlockDrafterTrainer.FusedAttention"/>) against the gathered windows the same way, both in
    /// f32, in place of BF16 against f32.
    /// </summary>
    private static int DrafterCompareBf16(string[] args, CudaBackend gpu, DrafterTrainerParts parts, Func<Random, BlockSequence?> produce,
        int tapWidth, int chunk, DrafterJobOptions o, Random rng, string outDir, Action<string> log)
    {
        var trainer = parts.Trainer;
        var policy = parts.Policy;
        int count = IntOption(args, "--compare-bf16", 16), steps = IntOption(args, "--compare-steps", 60);
        int perStep = Math.Max(1, o.SequencesAStep > 0 ? o.SequencesAStep : 8);
        bool fusedMode = (OptionValue(args, "--compare-mode") ?? "bf16") switch
        {
            "bf16" => false,
            "fused" => true,
            var m => throw new CliException($"--compare-mode: bf16 or fused, not {m}"),
        };
        // The two sides: "f32" is the baseline, "bf16" the other (BF16 products, or the fused attention in f32).
        void Side(bool other)
        {
            if (fusedMode)
            {
                gpu.Bf16 = false;
                trainer.FusedAttention = other;
            }
            else
            {
                gpu.Bf16 = other;
            }
        }
        string la = fusedMode ? "gathered" : "f32", lb = fusedMode ? "fused" : "bf16";
        log($"compare:    {la} against {lb}");
        var made = Stopwatch.StartNew();
        var examples = new List<BlockExample>();
        while (examples.Count < count && produce(rng) is { } s)
        {
            if (s.AnchorsLeft > 0)
            {
                examples.Add(s.Take(s.AnchorsLeft, tapWidth));
            }
        }
        if (examples.Count == 0)
        {
            throw new CliException("--compare-bf16: no sequences made");
        }
        long anchorsAll = examples.Sum(e => (long)e.Anchors.Length), tokensAll = examples.Sum(e => (long)e.Tokens.Length);
        // Products a sequence costs a forward and backward, from the shapes: the context's rows through fc and each
        // layer's keys and values, each block's 8 rows through the rest of the trained weights (6 flops a weight a row),
        // the 7 drafted rows through the frozen head (4: forward and the gradient to its input), and the attention
        // (8 queries against the anchor's window, scores and values, forward and backward).
        long Weights(Func<string, bool> pick) => trainer.Parameters.Where(p => pick(p.Name)).Sum(p => (long)p.Var.Value.Length);
        long fc = Weights(n => n == "fc.weight"), kv = Weights(n => n.EndsWith("k_proj.weight") || n.EndsWith("v_proj.weight"));
        long blockWeights = Weights(n => !n.StartsWith("candidate_selector.") && n != "fc.weight");
        int qDim = policy.Heads * policy.HeadDim;
        double Flops(BlockExample e) =>
            6.0 * e.Tokens.Length * (fc + kv) + 6.0 * 8 * e.Anchors.Length * blockWeights + 4.0 * 7 * e.Anchors.Length * parts.Hidden * (double)parts.Vocab
            + 6.0 * 2 * 8 * parts.Layers * qDim * e.Anchors.Sum(a => (double)Math.Min(a, policy.Window) + policy.Block);
        double flopsAll = examples.Sum(Flops);
        log($"compare:    {examples.Count} sequences made once in {made.Elapsed.TotalSeconds:F0} s: {tokensAll:N0} tokens, {anchorsAll:N0} anchors");

        var start = Path.Combine(outDir, "compare-start");
        trainer.SaveState(start);

        // (1) One forward and backward a sequence, no step, each way.
        Dictionary<string, float[]> Gradients(bool bf16, out double loss, out double seconds)
        {
            Side(bf16);
            trainer.ZeroGrads();
            var watch = Stopwatch.StartNew();
            loss = 0;
            foreach (var ex in examples)
            {
                float share = (float)ex.Anchors.Length / anchorsAll;
                loss += share * trainer.RunSequence(ex, chunk, share);
            }
            gpu.Synchronize();
            seconds = watch.Elapsed.TotalSeconds;
            var g = trainer.Parameters.ToDictionary(p => p.Name, p => p.Var.Grad!.ToArray(), StringComparer.Ordinal);
            trainer.ZeroGrads();
            return g;
        }
        // The selector's held-out loss over every anchor, a chunk at a time (a whole sequence at once would not fit).
        double SelectorLoss()
        {
            double sum = 0;
            foreach (var ex in examples)
            {
                for (int at = 0; at < ex.Anchors.Length; at += chunk)
                {
                    var part = new BlockExample { Tokens = ex.Tokens, Taps = ex.Taps, Anchors = ex.Anchors[at..Math.Min(ex.Anchors.Length, at + chunk)], Predicted = ex.Predicted, Hidden = ex.Hidden };
                    sum += trainer.Evaluate(part).Selector * part.Anchors.Length;
                }
            }
            return sum / anchorsAll;
        }
        var f32 = Gradients(false, out double lossF, out double secF);
        double selF = SelectorLoss();
        var bf = Gradients(true, out double lossB, out double secB);
        double selB = SelectorLoss();
        Side(false);
        log($"compare:    loss {la} {lossF:F5}, {lb} {lossB:F5} (apart {Math.Abs(lossB - lossF) / Math.Max(1e-12, Math.Abs(lossF)):P3}); " +
            $"forward and backward {anchorsAll / secF:F0} anchors/s {la} ({flopsAll / secF / 1e12:F1} TFLOPS est.), {anchorsAll / secB:F0} {lb} ({flopsAll / secB / 1e12:F1})");
        double worst = 1;
        foreach (var (name, gf) in f32)
        {
            var gb = bf[name];
            double dot = 0, nf = 0, nb = 0, nd = 0;
            for (int i = 0; i < gf.Length; i++)
            {
                dot += (double)gf[i] * gb[i];
                nf += (double)gf[i] * gf[i];
                nb += (double)gb[i] * gb[i];
                nd += ((double)gb[i] - gf[i]) * ((double)gb[i] - gf[i]);
            }
            if (nf <= 0)
            {
                log($"gradient:   {name}: zero under {la}{(nb > 0 ? $", |{lb}| {Math.Sqrt(nb):E2}" : "")}");
                continue;
            }
            double cos = nb > 0 ? dot / Math.Sqrt(nf * nb) : 0;
            worst = Math.Min(worst, cos);
            log($"gradient:   {name}: cosine {cos:F5}, norm apart {Math.Sqrt(nd / nf):P2}, |{la}| {Math.Sqrt(nf):E3}");
        }
        log($"compare:    lowest cosine {worst:F5}; selector weight {trainer.SelectorWeight}, selector loss {la} {selF:F5}, {lb} {selB:F5}");
        if (steps <= 0)
        {
            return 0;
        }
        if (worst <= 0.99)
        {
            log("compare:    a cosine at or below 0.99: no steps run");
            return 0;
        }

        // (2) The same steps from the same start, each way.
        float rate = (float)o.LearningRate;
        (List<double> Losses, double AnchorsPerSecond, double Tflops) Steps(bool bf16)
        {
            trainer.LoadState(start);
            Side(bf16);
            var losses = new List<double>();
            long trained = 0;
            double flops = 0;
            var watch = Stopwatch.StartNew();
            for (int step = 0; step < steps; step++)
            {
                var batch = Enumerable.Range(0, perStep).Select(k => examples[(step * perStep + k) % examples.Count]).ToList();
                long anchors = batch.Sum(e => (long)e.Anchors.Length);
                double loss = 0;
                foreach (var ex in batch)
                {
                    float share = (float)ex.Anchors.Length / anchors;
                    loss += share * trainer.RunSequence(ex, chunk, share);
                }
                float lr = step < o.Warmup ? rate * (step + 1) / Math.Max(1, o.Warmup) : rate;
                trainer.Update(lr, 1f, (float)o.Beta1, (float)o.Beta2);
                trained += anchors;
                flops += batch.Sum(Flops);
                losses.Add(loss);
            }
            gpu.Synchronize();
            double secondsAll = watch.Elapsed.TotalSeconds;
            Side(false);
            return (losses, trained / secondsAll, flops / secondsAll / 1e12);
        }
        var a = Steps(false);
        var b = Steps(true);
        for (int i = 0; i < steps; i += Math.Max(1, steps / 12))
        {
            log($"steps:      {i + 1}: loss {la} {a.Losses[i]:F4}, {lb} {b.Losses[i]:F4}");
        }
        log($"steps:      {steps}: loss {la} {a.Losses[^1]:F4}, {lb} {b.Losses[^1]:F4}; mean of the last 10 {la} {a.Losses.TakeLast(10).Average():F4}, {lb} {b.Losses.TakeLast(10).Average():F4}");
        log($"steps:      {a.AnchorsPerSecond:F0} anchors/s {la} ({a.Tflops:F1} TFLOPS est.), {b.AnchorsPerSecond:F0} {lb} ({b.Tflops:F1}) ({perStep} sequences a step, {chunk} anchors a chunk, {o.Optimizer})");
        trainer.LoadState(start);
        return 0;
    }
}
