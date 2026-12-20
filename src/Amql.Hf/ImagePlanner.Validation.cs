using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Hf;

public sealed partial class ImagePlanner
{
    private static void Require(bool ok, string message)
    {
        if (!ok) throw new ImagePlanException(message);
    }

    // Validate the same contract against logical shapes before writing a plan and before
    // executing one. Packed storage and quantisation details belong to the operand store.
    public static void Validate(ImagePipeline pipeline, ImagePlan plan,
        Func<string, IReadOnlyCollection<string>> inventory, Func<string, string, long[]?> lookup)
    {
        try
        {
            var text = pipeline.Conditioner;
            if (text.TryGetProperty("text_config", out var nested)) text = nested;
            var t = plan.Conditioner;
            var f = plan.Denoiser;
            Require(f.Kind == ImagePlan.JointModulated, $"Unsupported image plan kind {f.Kind}.");
            ValidateText(new Network(ImagePipeline.Text, inventory, lookup), t, text);
            ValidateFlow(new Network(ImagePipeline.Flow, inventory, lookup), f, pipeline.Denoiser, t.Width);
            ValidateDecoder(new Network(ImagePipeline.Codec, inventory, lookup), plan.Decoder, pipeline.Autoencoder, f.Channels);
        }
        catch (Exception e) when (e is KeyNotFoundException or OverflowException or FormatException or InvalidOperationException)
        {
            throw new ImagePlanException($"Invalid image plan: {e.Message}");
        }
    }

    private sealed class Network(string id, Func<string, IReadOnlyCollection<string>> inventory,
        Func<string, string, long[]?> lookup)
    {
        private readonly IReadOnlyCollection<string> _names = inventory(id);

        public void Count(string pattern, int count, string token = "{i}") =>
            Require(Indexed(_names, pattern, token) == count, $"{pattern} does not have {count} entries.");

        private long[] Shape(string key) => lookup(id, key) ?? throw new ImagePlanException($"Missing {id} tensor {key}.");

        private void Check(string key, params long[] expected) =>
            Require(Shape(key).SequenceEqual(expected), $"Expected {id} tensor {key} to have shape [{string.Join(",", expected)}].");

        public void Norm(string stem, long width, string gain = "weight")
        {
            var shape = Shape(stem + "." + gain);
            Require(shape.Length > 0 && shape[0] == width && shape.Skip(1).All(x => x == 1)
                && lookup(id, stem + ".bias") == null, $"Invalid RMS norm {stem}.");
        }

        public long Rows(string stem)
        {
            var shape = Shape(stem + ".weight");
            Require(shape.Length > 0 && shape[0] is > 0 and <= int.MaxValue, $"Invalid width for {stem}.");
            return shape[0];
        }

        public void Linear(string stem, long rows, long cols)
        {
            Check(stem + ".weight", rows, cols);
            if (lookup(id, stem + ".bias") != null) Check(stem + ".bias", rows);
        }

        public void Mlp(Func<string, string> stem, long width, long? intermediate)
        {
            long hidden = intermediate ?? Rows(stem("ffn_gate"));
            Linear(stem("ffn_gate"), hidden, width);
            Linear(stem("ffn_up"), hidden, width);
            Linear(stem("ffn_down"), width, hidden);
        }

        public void Conv(string stem, long rows, long cols, int kernel)
        {
            Check(stem + ".weight", rows, cols, kernel, kernel);
            Check(stem + ".bias", rows);
        }
    }

    private static void Declared(JsonElement config, string key, int value)
    {
        if (config.TryGetProperty(key, out var field) && field.ValueKind != JsonValueKind.Null)
            Require(field.ValueKind == JsonValueKind.Number && field.TryGetInt32(out int n) && n == value,
                $"Expected {key} = {value}.");
    }

    private static void CheckActivation(JsonElement config)
    {
        foreach (string key in new[] { "hidden_act", "activation_fn", "mlp_activation", "act_fn" })
            if (Text(config, key) is { } act)
                Require(act is "silu" or "swiglu", $"Unsupported {key} {act}.");
    }

    private static void ValidateText(Network n, ConditionerPlan t, JsonElement config)
    {
        CheckActivation(config);
        Require(t.Width > 0 && t.Heads > 0 && t.KvHeads > 0 && t.Heads % t.KvHeads == 0 &&
            t.HeadDim > 0 && t.HeadDim % 2 == 0 && t.Eps > 0 && t.RopeTheta > 0 &&
            t.PromptTemplate.Contains("{prompt}") && !Bool(config, "use_sliding_window") &&
            (!config.TryGetProperty("is_causal", out var causal) || causal.ValueKind == JsonValueKind.True),
            "Unsupported conditioner geometry, attention or template.");
        Declared(config, "num_hidden_layers", t.Layers);
        Declared(config, "hidden_size", t.Width);
        Declared(config, "num_attention_heads", t.Heads);
        Declared(config, "num_key_value_heads", t.KvHeads);
        Declared(config, "head_dim", t.HeadDim);
        int w = t.Width, q = checked(t.Heads * t.HeadDim), kv = checked(t.KvHeads * t.HeadDim);
        long vocab = n.Rows(t.Embedding);
        Declared(config, "vocab_size", (int)vocab);
        n.Linear(t.Embedding, vocab, w);
        if (!t.BeforeFinalNorm || t.FinalNorm != null)
            n.Norm(t.FinalNorm ?? throw new ImagePlanException("Missing final norm."), w);
        foreach (var pattern in t.Roles.Values) n.Count(pattern, t.Layers);
        Require(t.Layers > 0, "Missing conditioner layers.");
        for (int i = 0; i < t.Layers; i++)
        {
            string L(string role) => Fill(t.Roles[role], i);
            n.Norm(L(TensorRoles.AttnIn), w);
            n.Norm(L(TensorRoles.FfnIn), w);
            n.Norm(L(TensorRoles.QNorm), t.HeadDim);
            n.Norm(L(TensorRoles.KNorm), t.HeadDim);
            n.Linear(L(TensorRoles.Q), q, w);
            n.Linear(L(TensorRoles.K), kv, w);
            n.Linear(L(TensorRoles.V), kv, w);
            n.Linear(L(TensorRoles.O), w, q);
            n.Mlp(L, w, config.TryGetProperty("intermediate_size", out var size) ? size.GetInt32() : null);
        }
    }

    private static void ValidateFlow(Network n, DenoiserPlan f, JsonElement config, int context)
    {
        CheckActivation(config);
        Require(!config.TryGetProperty("causal_condition", out var causal) || causal.ValueKind == JsonValueKind.True,
            "Joint attention requires causal_condition=true.");
        Require(f.Heads > 0 && f.HeadDim > 0 && f.Channels > 0 && f.Eps > 0 && f.RopeTheta > 0 &&
            f.TimeFeatures > 0 && f.TimeFeatures % 2 == 0 && f.RopeAxes.Length == 3 &&
            f.RopeAxes.All(a => a > 0 && a % 2 == 0) && f.RopeAxes.Sum() == f.HeadDim,
            "Unsupported joint attention or time embedding geometry.");
        if (config.TryGetProperty("axes_dims_rope", out var axes))
            Require(axes.EnumerateArray().Select(x => x.GetInt32()).SequenceEqual(f.RopeAxes), "Rotary axes differ from config.");
        Declared(config, "num_layers", f.Layers);
        Declared(config, "num_attention_heads", f.Heads);
        Declared(config, "attention_head_dim", f.HeadDim);
        Declared(config, "in_channels", f.Channels);
        Declared(config, "out_channels", f.Channels);
        Declared(config, "context_in_dim", context);
        Declared(config, "patch_size", 1);
        Declared(config, "modulation_chunks", 8);
        int w = checked(f.Heads * f.HeadDim);
        var a = f.Tensors;
        n.Linear(a["image_in"], w, f.Channels);
        n.Linear(a["out"], f.Channels, w);
        n.Norm(a["text_norm"], context);
        long hidden = n.Rows(a["text_in"]);
        n.Linear(a["text_in"], hidden, context);
        if (a.TryGetValue("text_out", out var output)) n.Linear(output, w, hidden);
        else Require(hidden == w, "Missing text projection.");
        n.Linear(a["time_in"], w, f.TimeFeatures);
        n.Linear(a["time_out"], w, w);
        n.Linear(a["out_modulation"], w, w);
        // Modulation consumes either one combined vector or a row per timestep.
        long rows = n.Rows(a["modulation"]);
        int times = f.ModulationReadsZeroTime ? 2 : 1;
        Require(rows == 8L * w || rows * times == 8L * w, "Expected eight modulation chunks.");
        n.Linear(a["modulation"], rows, rows == 8L * w ? times * (long)w : w);
        foreach (var pattern in f.Block.Values) n.Count(pattern, f.Layers);
        Require(f.Layers > 0, "Missing denoiser blocks.");
        long? ff = config.TryGetProperty("mlp_ratio", out var ratio) ? checked((long)(ratio.GetDouble() * w)) : null;
        for (int i = 0; i < f.Layers; i++)
        {
            string B(string role) => Fill(f.Block[role], i);
            foreach (string role in new[] { "q", "k", "v", "o" }) n.Linear(B(role), w, w);
            n.Norm(B("q_norm"), f.HeadDim);
            n.Norm(B("k_norm"), f.HeadDim);
            n.Mlp(B, w, ff);
        }
    }

    private static void ValidateDecoder(Network n, DecoderPlan d, JsonElement config, int channels)
    {
        CheckActivation(config);
        Require(d.Stages is > 0 and < 31 && d.Scale == 1 << (d.Stages - 1) &&
            d.TemporalUpsample.Length == d.Stages - 1 && d.LatentMean.Length == channels &&
            d.LatentStd.Length == channels && d.LatentStd.All(x => x > 0 && float.IsFinite(x)) &&
            d.LatentMean.All(float.IsFinite) && d.ResidualUpsample == Bool(config, "is_residual"),
            "Invalid decoder geometry or latent statistics.");
        Declared(config, "z_dim", channels);
        Declared(config, "latent_channels", channels);
        Declared(config, "scale_factor_spatial", d.Scale);
        Declared(config, "patch_size", 1);
        Declared(config, "num_res_blocks", d.Resnets - 1);
        if (config.TryGetProperty("dim_mult", out var dims))
            Require(dims.GetArrayLength() == d.Stages, "Decoder stage count differs from dim_mult.");
        if (config.TryGetProperty("attn_scales", out var scales))
            Require(scales.GetArrayLength() == 0, "Additional decoder stage attention is unsupported.");
        if (config.TryGetProperty("temperal_downsample", out var temporal) || config.TryGetProperty("temporal_downsample", out temporal))
            Require(temporal.EnumerateArray().Select(x => x.GetBoolean()).SequenceEqual(d.TemporalUpsample),
                "Temporal upsampling differs from config.");
        n.Count(d.Tensors["mid_resnet"], 2, "{j}");
        n.Count(d.Tensors["stage_resnet"], d.Stages);
        if (d.Stages > 1) n.Count(d.Tensors["stage_upsample"], d.Stages - 1);
        string Part(string stem, string role) => stem + d.Tensors[role];
        long Residual(string stem, long input)
        {
            n.Norm(Part(stem, "resnet_norm1"), input, d.NormGain);
            string first = Part(stem, "resnet_conv1");
            long width = n.Rows(first);
            n.Conv(first, width, input, 3);
            n.Norm(Part(stem, "resnet_norm2"), width, d.NormGain);
            n.Conv(Part(stem, "resnet_conv2"), width, width, 3);
            if (width != input) n.Conv(Part(stem, "resnet_shortcut"), width, input, 1);
            return width;
        }
        n.Conv(d.Stem("post_quant"), channels, channels, 1);
        long c = n.Rows(d.Stem("conv_in"));
        n.Conv(d.Stem("conv_in"), c, channels, 3);
        c = Residual(d.Stem("mid_resnet"), c);
        string mid = d.Stem("mid_attention");
        n.Norm(Part(mid, "attention_norm"), c, d.NormGain);
        n.Conv(Part(mid, "attention_qkv"), 3 * c, c, 1);
        n.Conv(Part(mid, "attention_proj"), c, c, 1);
        c = Residual(d.Stem("mid_resnet", resnet: 1), c);
        for (int i = 0; i < d.Stages; i++)
        {
            n.Count(d.Tensors["stage_resnet"].Replace("{i}", i.ToString()), d.Resnets, "{j}");
            long input = c;
            for (int j = 0; j < d.Resnets; j++) c = Residual(d.Stem("stage_resnet", i, j), c);
            if (dims.ValueKind == JsonValueKind.Array && config.TryGetProperty("decoder_base_dim", out var basis))
                Require(c == basis.GetInt64() * dims[d.Stages - 1 - i].GetInt32(), $"Decoder stage {i} width differs from config.");
            if (i == d.Stages - 1) break;
            Require(c * (d.TemporalUpsample[^(i + 1)] ? 8 : 4) % input == 0, "Invalid decoder upsampling ratio.");
            n.Conv(d.Stem("stage_upsample", i), c, c, 3);
        }
        n.Norm(d.Stem("norm_out"), c, d.NormGain);
        long colors = n.Rows(d.Stem("conv_out"));
        Require(colors is 3 or 4, "Expected RGB or RGBA decoder output.");
        Declared(config, "out_channels", (int)colors);
        n.Conv(d.Stem("conv_out"), colors, c, 3);
    }
}
