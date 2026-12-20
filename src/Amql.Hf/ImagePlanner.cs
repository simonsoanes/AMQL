using System.Text.Json;
using System.Text.RegularExpressions;
using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>
/// Judges an image pipeline's <see cref="ImagePlan"/> from what its checkpoint states: tensor
/// names (by role, through <c>image-roles.json</c>), shapes counted from those names, and the
/// three configs. What the checkpoint leaves unstated comes from the denoiser's
/// <c>image_generation</c> entry in <c>family-conventions.json</c>, and the plan records it.
/// No tensor spelling lives in code.
/// </summary>
public sealed partial class ImagePlanner
{
    private static readonly Lazy<JsonElement> Spellings = new(LoadSpellings);

    /// <summary>The plan, or an <see cref="ImagePlanException"/> naming what could not be judged.</summary>
    public static ImagePlan Judge(ImagePipeline pipeline, Func<string, IReadOnlyCollection<string>> tensorsOf,
        JsonElement? roles = null, JsonElement? conventions = null) =>
        new ImagePlanner(roles).Resolve(pipeline, tensorsOf, conventions);

    private ImagePlan Resolve(ImagePipeline pipeline, Func<string, IReadOnlyCollection<string>> tensorsOf,
        JsonElement? overrides)
    {
        string denoiserClass = Text(pipeline.Denoiser, "_class_name") ?? "(unnamed denoiser)";
        string source = $"family-conventions.json[{denoiserClass}]";
        var conventions = overrides is { } table && table.TryGetProperty(denoiserClass, out var entry)
            ? FamilyConventions.Parse(entry, source = $"image conventions[{denoiserClass}]")
            : FamilyConventions.For(denoiserClass);
        if (conventions.ImageGeneration is not { } facts)
            throw new UnsupportedImagePlanException($"{denoiserClass} has no image_generation entry in family-conventions.json: " +
                "its prompt layout, time embedding and modulation are not stated by the checkpoint.");
        source += ".image_generation";
        var provenance = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var fact in facts.EnumerateObject()) provenance[fact.Name] = source;

        var conditioner = JudgeConditioner(pipeline, new Names(tensorsOf(ImagePipeline.Text)), facts, provenance);
        var denoiser = JudgeDenoiser(pipeline, new Names(tensorsOf(ImagePipeline.Flow)), facts, denoiserClass);
        var decoder = JudgeDecoder(pipeline, new Names(tensorsOf(ImagePipeline.Codec)));
        if (conditioner.Width != Int(pipeline.Denoiser, "context_in_dim", conditioner.Width))
            throw new ImagePlanException("The conditioner's width differs from the denoiser's context width.");
        if (decoder.LatentMean.Length != denoiser.Channels)
            throw new ImagePlanException("The decoder's latent channels differ from the denoiser's.");
        return new ImagePlan { Conditioner = conditioner, Denoiser = denoiser, Decoder = decoder, Provenance = provenance };
    }

    private sealed class Names(IReadOnlyCollection<string> all)
    {
        private readonly HashSet<string> _set = new(all, StringComparer.Ordinal);
        private readonly string[] _all = all.ToArray();
        public bool Weight(string stem) => _set.Contains(stem + ".weight");
        public bool Any(string stem) => _all.Any(n => n.StartsWith(stem + ".", StringComparison.Ordinal));
        public IEnumerable<string> All => _all;
    }

    private string[] Spelled(string group, string role)
    {
        var list = new List<string>();
        foreach (var root in Roots())
            if (root.TryGetProperty(group, out var g) && g.TryGetProperty(role, out var r))
                list.AddRange(r.EnumerateArray().Select(x => x.GetString()!));
        return list.ToArray();
    }

    private readonly JsonElement? _roles;

    private ImagePlanner(JsonElement? roles)
    {
        if (roles == null && Environment.GetEnvironmentVariable("AMQL_IMAGE_ROLES") is { Length: > 0 } path)
        {
            try { roles = JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(path)); }
            catch (JsonException e) { throw new ImagePlanException($"Invalid image role table: {e.Message}"); }
        }
        _roles = roles;
        if (roles is not { } root) return;
        Require(root.ValueKind == JsonValueKind.Object, "Expected an image role table.");
        foreach (var group in root.EnumerateObject())
        {
            if (group.Name.StartsWith('_')) continue;
            if (group.Name == "norm_gain") CheckList(group.Name, "", group.Value);
            else
            {
                Require(group.Value.ValueKind == JsonValueKind.Object, $"Invalid role group {group.Name}.");
                foreach (var item in group.Value.EnumerateObject()) CheckList(group.Name, item.Name, item.Value);
            }
        }

        static void CheckList(string group, string role, JsonElement items)
        {
            Require(items.ValueKind == JsonValueKind.Array, $"Expected spellings for {group}.{role}.");
            foreach (var item in items.EnumerateArray())
            {
                string s = item.ValueKind == JsonValueKind.String ? item.GetString()! : "";
                bool layer = group == "conditioner" && role == "layers";
                bool i = layer || group == "denoiser_block" || group == "decoder" && role is "stage_resnet" or "stage_upsample";
                bool j = group == "decoder" && role is "stage_resnet" or "mid_resnet";
                if (group == "conditioner" && s.StartsWith("{p}")) s = s[3..];
                Require(!string.IsNullOrWhiteSpace(s) && (!layer || s.EndsWith("{i}.", StringComparison.Ordinal))
                    && s.Split("{i}").Length == (i ? 2 : 1) && s.Split("{j}").Length == (j ? 2 : 1)
                    && Fill(s).IndexOfAny(['{', '}']) < 0, $"Invalid placeholders for {group}.{role}: {s}");
            }
        }
    }

    private IEnumerable<JsonElement> Roots()
    {
        if (_roles is { } root) yield return root;
        yield return Spellings.Value;
    }

    private static JsonElement LoadSpellings()
    {
        using var stream = typeof(ImagePlanner).Assembly.GetManifestResourceStream("Amql.Hf.image-roles.json")
            ?? throw new InvalidOperationException("embedded image-roles.json is missing");
        return JsonDocument.Parse(stream).RootElement.Clone();
    }

    private static string Fill(string pattern, int i = 0, int j = 0, string p = "") =>
        pattern.Replace("{p}", p, StringComparison.Ordinal).Replace("{i}", i.ToString(), StringComparison.Ordinal)
            .Replace("{j}", j.ToString(), StringComparison.Ordinal);

    /// <summary>The first spelling of a role the tensors hold (checked at index 0), kept as a pattern.</summary>
    private string? Find(string group, string role, Func<string, bool> present, string p = "") =>
        Spelled(group, role).Select(s => s.Replace("{p}", p, StringComparison.Ordinal))
            .FirstOrDefault(s => present(Fill(s)));

    private static int Indexed(IEnumerable<string> names, string stem, string token)
    {
        Require(stem.Contains(token), $"Missing {token} in {stem}.");
        string pattern = Regex.Escape(stem);
        foreach (string key in new[] { "{i}", "{j}" })
            pattern = pattern.Replace(Regex.Escape(key), key == token ? "(?<index>[0-9]+)" : "[0-9]+");
        var matcher = new Regex("^" + pattern + @"\.", RegexOptions.NonBacktracking);
        var indices = new HashSet<int>();
        foreach (string name in names)
        {
            var match = matcher.Match(name);
            if (!match.Success) continue;
            Require(int.TryParse(match.Groups["index"].Value, out int index), $"Invalid index in {name}.");
            indices.Add(index);
        }
        Require(indices.Count > 0 && indices.Max() == indices.Count - 1, $"Missing indices in {stem}.");
        return indices.Count;
    }

    private ConditionerPlan JudgeConditioner(ImagePipeline pipeline, Names names, JsonElement facts,
        Dictionary<string, string> provenance)
    {
        var config = pipeline.Conditioner.TryGetProperty("text_config", out var nested) ? nested : pipeline.Conditioner;
        // The stack may sit under any prefix: find the embedding spelling, and the prefix is what precedes it.
        string? embedding = null, prefix = null;
        foreach (string spelling in Spelled("conditioner", "embedding"))
        {
            string tail = spelling.Replace("{p}", "", StringComparison.Ordinal) + ".weight";
            string? hit = names.All.FirstOrDefault(n => n.EndsWith(tail, StringComparison.Ordinal) &&
                (n.Length == tail.Length || n[n.Length - tail.Length - 1] == '.'));
            if (hit == null) continue;
            prefix = hit[..^tail.Length];
            embedding = hit[..^".weight".Length];
            break;
        }
        if (embedding == null || prefix == null) throw new ImagePlanException("The conditioner has no token embedding.");
        string layers = Find("conditioner", "layers", l => names.Any(l.TrimEnd('.')), prefix)
            ?? throw new ImagePlanException("The conditioner has no layers.");
        int count = Indexed(names.All, layers.TrimEnd('.'), "{i}");
        // Layer roles are judged by the generic text judge, from names relative to the layer.
        string head = layers[..layers.IndexOf("{i}", StringComparison.Ordinal)];
        var relative = names.All.Where(n => n.StartsWith(head, StringComparison.Ordinal)).Select(n => n[head.Length..]);
        var map = TensorRoles.Judge(relative);
        var roles = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string role in new[] { TensorRoles.AttnIn, TensorRoles.Q, TensorRoles.K, TensorRoles.V, TensorRoles.O,
                     TensorRoles.QNorm, TensorRoles.KNorm, TensorRoles.FfnIn, TensorRoles.Gate, TensorRoles.Up, TensorRoles.Down })
        {
            if (Find("conditioner_layer", role, s => names.Weight(layers.Replace("{i}", "0") + s)) is { } suffix)
            {
                roles[role] = layers + suffix;
                continue;
            }
            if (map.Name(role) is not { } name)
                throw new ImagePlanException($"The conditioner's layers have no {role} tensor.");
            roles[role] = head + "{i}." + name[..^".weight".Length];
        }
        string? final = Find("conditioner", "final_norm", names.Weight, prefix);

        string modelType = Text(config, "model_type") ?? "";
        var family = FamilyConventions.For(modelType);
        foreach (var (fact, from) in family.Provenance) provenance["conditioner." + fact] = from;
        int width = Int(config, "hidden_size"), heads = Int(config, "num_attention_heads");
        string template = Text(facts, "prompt_template") ?? throw new ImagePlanException("No prompt_template convention.");
        if (!template.Contains("{prompt}", StringComparison.Ordinal))
            throw new ImagePlanException("prompt_template has no {prompt}.");
        return new ConditionerPlan
        {
            Embedding = embedding, Layers = count, Roles = roles, FinalNorm = final,
            Width = width, Heads = heads, KvHeads = Int(config, "num_key_value_heads", heads),
            HeadDim = Int(config, "head_dim", width / Math.Max(1, heads)),
            Eps = Float(config, "rms_norm_eps", 1e-6f), RopeTheta = Float(config, "rope_theta", 10000),
            NormWeightOffset = family.NormWeightOffset, RopeInterleaved = family.RopeInterleaved,
            PromptTemplate = template, DropPrefix = Text(facts, "drop_prefix") ?? "",
            BeforeFinalNorm = Bool(facts, "condition_before_final_norm"),
        };
    }

    private DenoiserPlan JudgeDenoiser(ImagePipeline pipeline, Names names, JsonElement facts, string denoiserClass)
    {
        var config = pipeline.Denoiser;
        string kind = Text(facts, "kind") ?? throw new ImagePlanException("No kind convention for the denoiser.");
        if (Int(config, "patch_size", 1) != 1)
            throw new ImagePlanException($"{denoiserClass}: only unpatched latents are planned.");
        var tensors = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string role in new[] { "image_in", "out", "text_norm", "text_in", "text_out", "time_in", "time_out",
                     "modulation", "out_modulation" })
        {
            string? stem = role == "text_norm" ? Find("denoiser", role, names.Any) : Find("denoiser", role, names.Weight);
            if (stem != null) tensors[role] = stem;
            else if (role != "text_out")
                throw new ImagePlanException($"{denoiserClass} has no {role} tensor.");
        }
        var block = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string role in new[] { "q", "k", "v", "o", "q_norm", "k_norm", "ffn_gate", "ffn_up", "ffn_down" })
            block[role] = Find("denoiser_block", role, role.EndsWith("_norm") ? names.Any : names.Weight)
                ?? throw new ImagePlanException($"{denoiserClass} has no block {role} tensor.");
        int layers = Indexed(names.All, block["q"], "{i}");
        int heads = Int(config, "num_attention_heads"), dim = Int(config, "attention_head_dim");
        int[] axes = config.TryGetProperty("axes_dims_rope", out var a) ? a.Deserialize<int[]>()! : [dim];
        if (axes.Length != 3 || axes.Sum() != dim || axes.Any(x => x <= 0 || x % 2 != 0))
            throw new ImagePlanException($"{denoiserClass}: rotary axes do not cover the head.");
        return new DenoiserPlan
        {
            Kind = kind, Layers = layers, Tensors = tensors, Block = block, Heads = heads, HeadDim = dim,
            Channels = Int(config, "in_channels"), Eps = Float(config, "eps", 1e-6f), RopeAxes = axes,
            RopeTheta = Float(facts, "rope_theta", 10000), RopeFrameAfterText = Bool(facts, "rope_frame_after_text"),
            RopeCentred = Bool(facts, "rope_centred"), TextNormWeightOffset = Float(facts, "text_norm_weight_offset", 0),
            TimeFeatures = Int(facts, "time_features", 256), TimeScale = Float(facts, "time_scale", 1000),
            TimeCosFirst = Bool(facts, "time_cos_first"), ModulationReadsZeroTime = Bool(facts, "modulation_reads_zero_time"),
            GateTanh = Bool(facts, "gate_tanh"),
        };
    }

    private DecoderPlan JudgeDecoder(ImagePipeline pipeline, Names names)
    {
        var config = pipeline.Autoencoder;
        var tensors = new Dictionary<string, string>(StringComparer.Ordinal);
        string Need(string role, Func<string, bool> present) => tensors[role] = Find("decoder", role, present)
            ?? throw new ImagePlanException($"The decoder has no {role} tensor.");
        Need("post_quant", names.Weight);
        Need("conv_in", names.Weight);
        Need("mid_resnet", names.Any);
        Need("mid_attention", names.Any);
        Need("stage_resnet", names.Any);
        Need("norm_out", names.Any);
        Need("conv_out", names.Weight);
        int stages = Indexed(names.All, tensors["stage_resnet"], "{i}");
        int resnets = Indexed(names.All, tensors["stage_resnet"].Replace("{i}", "0"), "{j}");
        if (stages > 1) Need("stage_upsample", names.Weight);
        string resnet = Fill(tensors["mid_resnet"]), attention = Fill(tensors["mid_attention"]);
        foreach (string role in new[] { "resnet_norm1", "resnet_conv1", "resnet_norm2", "resnet_conv2" })
            tensors[role] = Find("decoder", role, s => names.Any(resnet + s))
                ?? throw new ImagePlanException($"The decoder's resnets have no {role} tensor.");
        // A shortcut appears only where a resnet changes width; take the first spelling any resnet holds.
        if (Spelled("decoder", "resnet_shortcut").FirstOrDefault(s => names.All.Any(n => n.Contains(s + ".", StringComparison.Ordinal))) is { } shortcut)
            tensors["resnet_shortcut"] = shortcut;
        foreach (string role in new[] { "attention_norm", "attention_qkv", "attention_proj" })
            tensors[role] = Find("decoder", role, s => names.Any(attention + s))
                ?? throw new ImagePlanException($"The decoder's attention has no {role} tensor.");
        string gain = Roots().Where(root => root.TryGetProperty("norm_gain", out _))
            .SelectMany(root => root.GetProperty("norm_gain").EnumerateArray()).Select(x => x.GetString()!)
            .FirstOrDefault(g => names.All.Contains(resnet + tensors["resnet_norm1"] + "." + g))
            ?? throw new ImagePlanException("The decoder's norms have no gain tensor.");

        float[] mean = config.TryGetProperty("latents_mean", out var m) ? m.Deserialize<float[]>()! : [];
        float[] std = config.TryGetProperty("latents_std", out var s) ? s.Deserialize<float[]>()! : [];
        int channels = Int(config, "z_dim", Int(config, "latent_channels", mean.Length));
        Require(channels > 0 && channels == Int(pipeline.Denoiser, "in_channels"), "Incompatible latent channels.");
        if (mean.Length == 0) mean = new float[channels];
        if (std.Length == 0) std = Enumerable.Repeat(1f, channels).ToArray();
        bool[] temporal = (config.TryGetProperty("temperal_downsample", out var t) || config.TryGetProperty("temporal_downsample", out t))
            ? t.Deserialize<bool[]>()! : new bool[Math.Max(0, stages - 1)];
        int scale = 1 << Math.Max(0, stages - 1);
        if (std.Length != mean.Length || temporal.Length != Math.Max(0, stages - 1) ||
            Int(config, "scale_factor_spatial", scale) != scale)
            throw new ImagePlanException("The decoder's geometry does not match its config.");
        return new DecoderPlan
        {
            Tensors = tensors, NormGain = gain, Stages = stages, Resnets = resnets, Scale = scale,
            LatentMean = mean, LatentStd = std, TemporalUpsample = temporal,
            ResidualUpsample = Bool(config, "is_residual"),
        };
    }

    private static string? Text(JsonElement e, string key) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
    private static int Int(JsonElement e, string key, int? fallback = null) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32()
            : fallback ?? throw new ImagePlanException($"The config has no {key}.");
    private static float Float(JsonElement e, string key, float fallback) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : fallback;
    private static bool Bool(JsonElement e, string key) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.True;
}

public class ImagePlanException(string message) : Exception(message);
internal sealed class UnsupportedImagePlanException(string message) : ImagePlanException(message);
