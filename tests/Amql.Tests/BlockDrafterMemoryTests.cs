using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The block drafter trainer's memory plan (<see cref="BlockDrafterMemory"/>) against what a step
/// really holds on the CUDA backend: the estimate must not be under the measured peak (a plan that
/// under-counts would let a run spill) and should not be far over it (one that over-counts wastes
/// anchors).
/// </summary>
public class BlockDrafterMemoryTests(ITestOutputHelper output)
{
    private const int Hidden = 256, Taps = 3, Vocab = 5000, Layers = 2;

    private static BlockDraftPolicy Policy() => new()
    {
        Block = 8, MaskToken = Vocab - 1, TapLayers = [1, 2, 3], Window = 96, Heads = 4, KvHeads = 1, HeadDim = 64, Intermediate = 512,
        RopeTheta = 10000.0, RotaryDim = 16, OutputGate = true, NormEps = 1e-6, ConvGroup = 16, TopK = 4, Rank = 0,
    };

    private static Dictionary<string, float[]> Weights(BlockDraftPolicy p, Random r)
    {
        float[] R(long n, double scale, double mean = 0) => Enumerable.Range(0, (int)n).Select(_ => (float)(mean + scale * (r.NextDouble() * 2 - 1))).ToArray();
        int qd = p.Heads * p.HeadDim, kv = p.KvHeads * p.HeadDim, g = Hidden / p.ConvGroup;
        var w = new Dictionary<string, float[]>
        {
            ["fc.weight"] = R((long)Hidden * Taps * Hidden, 0.05),
            ["hidden_norm.weight"] = R(Hidden, 0.1, 1),
            ["norm.weight"] = R(Hidden, 0.1, 1),
        };
        for (int i = 0; i < Layers; i++)
        {
            string l = $"layers.{i}.";
            w[l + "input_layernorm.weight"] = R(Hidden, 0.1, 1);
            w[l + "post_attention_layernorm.weight"] = R(Hidden, 0.1, 1);
            w[l + "self_attn.q_proj.weight"] = R(2L * qd * Hidden, 0.05);
            w[l + "self_attn.k_proj.weight"] = R((long)kv * Hidden, 0.05);
            w[l + "self_attn.v_proj.weight"] = R((long)kv * Hidden, 0.05);
            w[l + "self_attn.o_proj.weight"] = R((long)Hidden * qd, 0.05);
            w[l + "self_attn.q_norm.weight"] = R(p.HeadDim, 0.1, 1);
            w[l + "self_attn.k_norm.weight"] = R(p.HeadDim, 0.1, 1);
            w[l + "mlp.gate_proj.weight"] = R((long)p.Intermediate * Hidden, 0.05);
            w[l + "mlp.up_proj.weight"] = R((long)p.Intermediate * Hidden, 0.05);
            w[l + "mlp.down_proj.weight"] = R((long)Hidden * p.Intermediate, 0.05);
            foreach (string conv in new[] { "attention_conv", "mlp_conv" })
            {
                w[l + conv + ".base_kernel"] = R(4 * Hidden, 0.1, 0.5);
                w[l + conv + ".kernel_projection.weight"] = R(4L * g * Hidden, 0.05);
            }
        }
        return w;
    }

    [Fact]
    public void The_Fused_Plan_Drops_Only_The_Attentions_Gathered_Windows_And_Tables()
    {
        var p = Policy();
        var gathered = BlockDrafterMemory.Of(p, Hidden, Taps, Vocab, Layers, 400 + p.Block);
        var fused = BlockDrafterMemory.Of(p, Hidden, Taps, Vocab, Layers, 400 + p.Block, fusedAttention: true);
        long kv = p.KvHeads * p.HeadDim, span = Math.Min(p.Window, 400 + p.Block) + p.Block;
        Assert.Equal(gathered.FixedBytes, fused.FixedBytes);
        // An anchor: each layer's gathered window (keys, values, probabilities) and its block rows of the tables go;
        // a log-sum-exp a row and head comes; everything counted twice for its gradient.
        long perAnchor = Layers * (p.Block * (p.Heads - 2 * kv) - (2 * span * kv + (long)p.Heads * p.Block * span));
        Assert.Equal(gathered.PerAnchorBytes + 4 * 2 * perAnchor, fused.PerAnchorBytes);
        Assert.Equal(gathered.PerPositionBytes - 4 * 2 * Layers * 2 * kv, fused.PerPositionBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void The_Plan_Covers_A_Steps_Measured_Peak(bool fused)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;   // measured on the CUDA backend only
        }
        var p = Policy();
        var r = new Random(1);
        var w = Weights(p, r);
        var head = Enumerable.Range(0, Vocab * Hidden).Select(_ => (float)(r.NextDouble() * 0.1 - 0.05)).ToArray();
        var embed = Enumerable.Range(0, Vocab * Hidden).Select(_ => (float)(r.NextDouble() * 0.1 - 0.05)).ToArray();
        const int n = 400;
        var tokens = Enumerable.Range(0, n).Select(_ => r.Next(Vocab - 1)).ToArray();
        var taps = Enumerable.Range(0, n * Taps * Hidden).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray();
        var plan = BlockDrafterMemory.Of(p, Hidden, Taps, Vocab, Layers, n + p.Block, fusedAttention: fused);

        long Measure(int anchors)
        {
            long before = gpu.AllocatedBytes;
            gpu.ResetPeak();
            using (var t = new BlockDrafterTrainer(gpu, p, Hidden, Taps, w, head, Vocab, null, null,
                       ids => ids.SelectMany(id => embed.AsSpan(id * Hidden, Hidden).ToArray()).ToArray(), Layers, n + p.Block) { FusedAttention = fused })
            {
                // Anchors past the window, so every one attends over a whole window.
                var picks = Enumerable.Range(0, anchors).Select(i => p.Window + 1 + i * ((n - p.Window - p.Block - 2) / anchors)).ToArray();
                t.Run(new BlockExample { Tokens = tokens, Taps = taps, Anchors = picks }, backward: true);
                t.Update(1e-4f);
            }
            gpu.Synchronize();
            return gpu.PeakBytes - before;
        }

        long small = Measure(4), large = Measure(32);
        double slope = (large - small) / 28.0;
        output.WriteLine($"measured: 4 anchors {small:N0} B, 32 anchors {large:N0} B, {slope:N0} B an anchor");
        output.WriteLine($"planned:  4 anchors {plan.StepBytes(4, n):N0} B, 32 anchors {plan.StepBytes(32, n):N0} B, {plan.PerAnchorBytes:N0} B an anchor");
        Assert.True(plan.StepBytes(4, n) >= small, "the plan under-counts a step of 4 anchors");
        Assert.True(plan.StepBytes(32, n) >= large, "the plan under-counts a step of 32 anchors");
        Assert.True(plan.PerAnchorBytes >= slope, "the plan under-counts what an anchor adds");
        Assert.True(plan.PerAnchorBytes <= 2.0 * slope, $"the plan counts {plan.PerAnchorBytes / slope:F2} times what an anchor adds");
    }
}
