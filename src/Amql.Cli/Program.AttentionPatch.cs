using System.Text.RegularExpressions;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// Builds a weight patch that changes how attention binds, from the container's own tensors:
    /// <list type="bullet">
    /// <item><c>--sharpen S</c>: in every softmax-attention layer, the per-dimension query norm
    /// weight (which multiplies the attention logits with the key norm weight) is scaled so the
    /// logits grow by S: heads commit harder to their best match. <c>--sharpen-k</c> does the same
    /// to the key norm weight as well (logits by S in total when both are given the square root).</item>
    /// <item><c>--retain R</c>: in every gated-linear-attention layer, <c>A_log</c> is shifted by
    /// −ln R, so the state decays R times more slowly: a fact written earlier survives longer
    /// before it is needed.</item>
    /// <item><c>--dt-shift D</c>: adds D to every <c>dt_bias</c> in those layers (D below 0 slows
    /// the decay at the resting input).</item>
    /// </list>
    /// Only the small full-precision tensors are touched; the projections stay as quantised.
    /// </summary>
    private static int AttentionPatch(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("attention-patch requires a container directory");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("attention-patch requires --out <patch.safetensors>");
        double sharpen = DoubleOption(args, "--sharpen", 1), sharpenK = DoubleOption(args, "--sharpen-k", 1);
        double retain = DoubleOption(args, "--retain", 1), dtShift = DoubleOption(args, "--dt-shift", 0);
        if (sharpen <= 0 || sharpenK <= 0 || retain <= 0)
        {
            throw new CliException("--sharpen, --sharpen-k and --retain are factors above 0");
        }
        if (sharpen == 1 && sharpenK == 1 && retain == 1 && dtShift == 0)
        {
            throw new CliException("nothing to change: give --sharpen, --sharpen-k, --retain or --dt-shift");
        }
        string stack = OptionValue(args, "--object") ?? "target.decoder_stack";
        int[]? softmaxLayers = Layers(OptionValue(args, "--sharpen-layers"));
        int[]? gdnLayers = Layers(OptionValue(args, "--retain-layers"));
        float normOffset = (float)DoubleOption(args, "--norm-offset", 1);

        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var names = store.TensorNames(stack).ToList();
        if (names.Count == 0)
        {
            throw new CliException($"no object '{stack}' in {containerDir}: use --object");
        }
        float[] Read(string tensor)
        {
            var reader = new WeightReader(store, stack, tensor, 1 << 20, raw: false);
            float[]? all = null;
            reader.Each(0, reader.RowCount, v => all = v);
            return all ?? throw new CliException($"{tensor}: no values read");
        }
        long[] Shape(string tensor) => store.TensorInfo(stack, tensor).Shape;
        var entries = new List<WeightPatchEntry>();

        int qCount = 0;
        if (sharpen != 1 || sharpenK != 1)
        {
            // The logits are (q·wq)(k·wk) with wq, wk the effective norm weights (stored + offset):
            // scaling wq by S scales the logits by S, and so does scaling wk by K on top.
            double sq = sharpen, sk = sharpenK;
            var layers = names.Select(n => Regex.Match(n, @"^(\d+)\.self_attn\.q_norm\.weight$")).Where(m => m.Success)
                .Select(m => int.Parse(m.Groups[1].Value)).Distinct().OrderBy(x => x).Where(x => softmaxLayers is null || softmaxLayers.Contains(x));
            foreach (int layer in layers)
            {
                string prefix = $"{layer}.self_attn.";
                if (sharpen != 1)
                {
                    float[] w = Read(prefix + "q_norm.weight");
                    if (w.Count(v => v + normOffset <= 0) > w.Length / 4)
                    {
                        throw new CliException($"{prefix}q_norm.weight mostly at or below -{normOffset}: the norm offset is wrong for this model (stored = effective - offset is expected)");
                    }
                    entries.Add(new(stack, prefix + "q_norm.weight", Shape(prefix + "q_norm.weight"),
                        w.Select(v => (float)((sq - 1) * (v + normOffset))).ToArray()));
                }
                if (sharpenK != 1)
                {
                    float[] w = Read(prefix + "k_norm.weight");
                    if (w.Count(v => v + normOffset <= 0) > w.Length / 4)
                    {
                        throw new CliException($"{prefix}k_norm.weight mostly at or below -{normOffset}: the norm offset is wrong for this model (stored = effective - offset is expected)");
                    }
                    entries.Add(new(stack, prefix + "k_norm.weight", Shape(prefix + "k_norm.weight"),
                        w.Select(v => (float)((sk - 1) * (v + normOffset))).ToArray()));
                }
                qCount++;
            }
        }

        int gCount = 0;
        if (retain != 1 || dtShift != 0)
        {
            double shift = -Math.Log(retain);
            var layers = names.Select(n => Regex.Match(n, @"^(\d+)\.linear_attn\.A_log$")).Where(m => m.Success)
                .Select(m => int.Parse(m.Groups[1].Value)).Distinct().OrderBy(x => x).Where(x => gdnLayers is null || gdnLayers.Contains(x));
            foreach (int layer in layers)
            {
                string prefix = $"{layer}.linear_attn.";
                if (retain != 1)
                {
                    float[] w = Read(prefix + "A_log");
                    entries.Add(new(stack, prefix + "A_log", Shape(prefix + "A_log"), w.Select(_ => (float)shift).ToArray()));
                }
                if (dtShift != 0)
                {
                    float[] w = Read(prefix + "dt_bias");
                    entries.Add(new(stack, prefix + "dt_bias", Shape(prefix + "dt_bias"), w.Select(_ => (float)dtShift).ToArray()));
                }
                gCount++;
            }
        }

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
        WeightPatch.Save(outPath, entries, model: null, keepStoredPrecision: false);
        var check = WeightPatch.Load(outPath);
        check.ValidateAgainst(container);
        Console.WriteLine($"wrote {outPath}: {entries.Count} tensors" +
            (qCount > 0 ? $"; softmax layers {qCount} sharpened (q x {sharpen}, k x {sharpenK})" : "") +
            (gCount > 0 ? $"; linear-attention layers {gCount} retaining {retain}x longer (A_log {shiftText(retain)}), dt_bias {dtShift:+0.###;-0.###;0}" : ""));
        return ExitOk;

        static int[]? Layers(string? spec) => spec is null || spec == "all" ? null : spec.Split(',').Select(int.Parse).ToArray();
        static string shiftText(double r) => (-Math.Log(r)).ToString("+0.000;-0.000;0", System.Globalization.CultureInfo.InvariantCulture);
    }
}
