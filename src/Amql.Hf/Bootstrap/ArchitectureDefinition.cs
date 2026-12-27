using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

using Amql.Vindex3;

namespace Amql.Hf.Bootstrap;

/// <summary>Where a fact of the definition was read: a line of the source, kept as written.</summary>
public sealed record Evidence(string File, int Line, string Text);

/// <summary>
/// What a checkpoint leaves unstated about its architecture, read from the
/// source that defines it (<c>amql-cli bootstrap</c>): which config keys carry
/// the standard facts and what they default to, which tensors play which
/// role, and the modelling conventions of <see cref="FamilyConventions"/>.
/// It travels with the container as <c>architecture.json</c>.
/// <para>A definition only selects among things this build already computes.
/// Every name in it is a config key, a tensor stem or one of a closed set of
/// values; it holds no code, no path and no free text that is acted on.
/// It is validated in full on every read, whoever wrote it.</para>
/// </summary>
public sealed class ArchitectureDefinition
{
    public const string Schema = "amql.architecture/1";

    /// <summary>The file a definition is read from beside a checkpoint's config, and written to in a container.</summary>
    public const string CheckpointFile = "amql-architecture.json";
    public const string ContainerFile = "architecture.json";

    public required string ModelType { get; init; }

    /// <summary>A family this build already imports whose source this architecture's is, name for name:
    /// import treats the checkpoint as that family wherever it goes by a family's name, and that
    /// family's conventions apply under this definition's own. Null: judged on its own.</summary>
    public string? ComputedAs { get; init; }

    /// <summary>Standard config key → the key this checkpoint's config uses for it.</summary>
    public Dictionary<string, string> ConfigKeys { get; init; } = new(StringComparer.Ordinal);

    /// <summary>Standard config key → the value the source defaults it to, used when the config states neither.</summary>
    public Dictionary<string, JsonNode?> ConfigDefaults { get; init; } = new(StringComparer.Ordinal);

    /// <summary>Where the stack's tensors are and what each is; null when the checkpoint uses names this build already reads.</summary>
    public TensorNaming? Tensors { get; init; }

    /// <summary>The conventions, in the vocabulary of <c>family-conventions.json</c>.</summary>
    public Dictionary<string, JsonNode?> Conventions { get; init; } = new(StringComparer.Ordinal);

    /// <summary>What the source computes that this build has no operator for. A definition with any is not encoded.</summary>
    public List<string> Unserved { get; init; } = new();

    /// <summary>Fact → the source line it was read from.</summary>
    public Dictionary<string, Evidence> Evidence { get; init; } = new(StringComparer.Ordinal);

    /// <summary>How the definition was made: source files with their hashes, the entry class, the model that read them.</summary>
    public JsonObject? Source { get; init; }

    public sealed class TensorNaming
    {
        /// <summary>The prefix of the layers: tensors are <c>&lt;stack&gt;.N.&lt;stem&gt;.weight</c>.</summary>
        public required string Stack { get; init; }
        public required string Embedding { get; init; }
        public string? FinalNorm { get; init; }

        /// <summary>The output head's tensor stem; null when it is tied to the embedding.</summary>
        public string? Head { get; init; }

        /// <summary>Role → the layer-relative stem (<c>attn.query</c>).</summary>
        public Dictionary<string, string> Roles { get; init; } = new(StringComparer.Ordinal);
    }

    // ── the closed vocabulary ────────────────────────────────────────────

    /// <summary>The standard config keys a definition may map or default, with the kind of value each takes.</summary>
    public static readonly IReadOnlyDictionary<string, string> StandardKeys = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["hidden_size"] = "int", ["num_hidden_layers"] = "int", ["num_attention_heads"] = "int",
        ["num_key_value_heads"] = "int", ["head_dim"] = "int", ["intermediate_size"] = "int",
        ["vocab_size"] = "int", ["max_position_embeddings"] = "int", ["sliding_window"] = "int",
        ["hidden_act"] = "act", ["rms_norm_eps"] = "number", ["layer_norm_eps"] = "number",
        ["rope_theta"] = "number", ["partial_rotary_factor"] = "number",
        ["tie_word_embeddings"] = "bool", ["attention_bias"] = "bool", ["use_sliding_window"] = "bool",
        ["attention_multiplier"] = "number", ["embedding_multiplier"] = "number", ["residual_multiplier"] = "number",
        ["logits_scaling"] = "number", ["query_pre_attn_scalar"] = "number", ["attn_logit_softcapping"] = "number",
        ["final_logit_softcapping"] = "number", ["logit_scale"] = "number",
        ["num_experts"] = "int", ["num_experts_per_tok"] = "int", ["moe_intermediate_size"] = "int", ["norm_topk_prob"] = "bool",
    };

    public static readonly IReadOnlyList<string> Activations = new[]
    {
        "silu", "swish", "gelu", "gelu_pytorch_tanh", "gelu_new", "gelu_fast", "gelu_tanh", "relu",
    };

    /// <summary>The roles a definition may name, each with the spelling this build's importer reads it under.</summary>
    public static readonly IReadOnlyList<string> Roles = new[]
    {
        TensorRoles.Q, TensorRoles.K, TensorRoles.V, TensorRoles.O, TensorRoles.QNorm, TensorRoles.KNorm,
        TensorRoles.Gate, TensorRoles.Up, TensorRoles.Down,
        TensorRoles.AttnIn, TensorRoles.AttnOut, TensorRoles.FfnIn, TensorRoles.FfnOut,
    };

    /// <summary>Convention → the values it may take (null: any finite number).</summary>
    public static readonly IReadOnlyDictionary<string, string[]?> ConventionValues = new Dictionary<string, string[]?>(StringComparer.Ordinal)
    {
        ["norm_weight_offset"] = null,
        ["embed_scale"] = new[] { "sqrt_hidden" },
        ["rope_interleaved"] = new[] { "true", "false" },
        ["partial_rotary"] = new[] { "zero_tail" },
        ["rope_on_full_layers"] = new[] { "true", "false" },
        ["attention_scale"] = null,
        ["value_norm"] = new[] { "rms" },
        ["router_input_norm"] = new[] { "rms" },
        ["final_norm_weight_offset"] = null,
        ["embedding_norm"] = new[] { "rms" },
        ["qk_norm"] = new[] { "rms" },
    };

    private static readonly Regex Name = new(@"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,127}$", RegexOptions.Compiled);

    // ── reading and writing ──────────────────────────────────────────────

    public static ArchitectureDefinition Load(string path)
    {
        try
        {
            return Parse(File.ReadAllText(path), path);
        }
        catch (IOException e)
        {
            throw new ModelConfigException($"cannot read '{path}': {e.Message}", e);
        }
    }

    /// <summary>Reads a definition, refusing anything outside the closed vocabulary: an unknown member is an error, not ignored.</summary>
    public static ArchitectureDefinition Parse(string json, string source = "architecture definition")
    {
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json, documentOptions: new JsonDocumentOptions { MaxDepth = 16 });
        }
        catch (JsonException e)
        {
            throw new ModelConfigException($"{source}: not valid JSON: {e.Message}", e);
        }
        if (root is not JsonObject o)
        {
            throw new ModelConfigException($"{source}: the root is not an object");
        }
        ModelConfigException Bad(string what) => new($"{source}: {what}");
        foreach (var member in o)
        {
            if (member.Key is not ("schema" or "model_type" or "computed_as" or "config" or "tensors" or "conventions" or "unserved" or "evidence" or "source"))
            {
                throw Bad($"unknown member '{member.Key}'");
            }
        }
        if (o["schema"]?.GetValueKind() != JsonValueKind.String || o["schema"]!.GetValue<string>() != Schema)
        {
            throw Bad($"schema is not '{Schema}'");
        }
        string modelType = Text(o["model_type"], "model_type");
        string? computedAs = o["computed_as"] is null ? null : Text(o["computed_as"], "computed_as");
        if (computedAs is not null && !FamilyConventions.Known.Contains(computedAs))
        {
            throw Bad($"computed_as '{computedAs}' is not a family this build has an entry for");
        }

        string Text(JsonNode? node, string what)
        {
            if (node is not JsonValue v || !v.TryGetValue<string>(out var s) || !Name.IsMatch(s))
            {
                throw Bad($"{what} is not a name (letters, digits, '_', '.', '-')");
            }
            return s;
        }
        JsonObject? Object(JsonNode? node, string what, params string[] members)
        {
            if (node is null)
            {
                return null;
            }
            if (node is not JsonObject obj)
            {
                throw Bad($"{what} is not an object");
            }
            if (members.Length > 0 && obj.FirstOrDefault(m => !members.Contains(m.Key)).Key is { } unknown)
            {
                throw Bad($"{what}: unknown member '{unknown}'");
            }
            return obj;
        }

        var keys = new Dictionary<string, string>(StringComparer.Ordinal);
        var defaults = new Dictionary<string, JsonNode?>(StringComparer.Ordinal);
        if (Object(o["config"], "config", "keys", "defaults") is { } config)
        {
            foreach (var (standard, actual) in Object(config["keys"], "config.keys") ?? new JsonObject())
            {
                if (!StandardKeys.ContainsKey(standard))
                {
                    throw Bad($"config.keys: '{standard}' is not a standard key");
                }
                keys[standard] = Text(actual, $"config.keys.{standard}");
            }
            foreach (var (standard, value) in Object(config["defaults"], "config.defaults") ?? new JsonObject())
            {
                if (!StandardKeys.TryGetValue(standard, out var kind))
                {
                    throw Bad($"config.defaults: '{standard}' is not a standard key");
                }
                if (!ValueFits(kind, value))
                {
                    throw Bad($"config.defaults.{standard}: {value?.ToJsonString() ?? "null"} is not {Describe(kind)}");
                }
                defaults[standard] = value!.DeepClone();
            }
        }

        TensorNaming? tensors = null;
        if (Object(o["tensors"], "tensors", "stack", "embedding", "final_norm", "head", "roles") is { } t)
        {
            var roles = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var (role, stem) in Object(t["roles"], "tensors.roles") ?? new JsonObject())
            {
                if (!Roles.Contains(role))
                {
                    throw Bad($"tensors.roles: '{role}' is not a role ({string.Join(", ", Roles)})");
                }
                roles[role] = Text(stem, $"tensors.roles.{role}");
            }
            if (roles.Values.Distinct(StringComparer.Ordinal).Count() != roles.Count)
            {
                throw Bad("tensors.roles: one stem is given two roles");
            }
            tensors = new TensorNaming
            {
                Stack = Text(t["stack"], "tensors.stack"),
                Embedding = Text(t["embedding"], "tensors.embedding"),
                FinalNorm = t["final_norm"] is null ? null : Text(t["final_norm"], "tensors.final_norm"),
                Head = t["head"] is null ? null : Text(t["head"], "tensors.head"),
                Roles = roles,
            };
        }

        var conventions = new Dictionary<string, JsonNode?>(StringComparer.Ordinal);
        foreach (var (fact, value) in Object(o["conventions"], "conventions") ?? new JsonObject())
        {
            if (!ConventionValues.TryGetValue(fact, out var allowed))
            {
                throw Bad($"conventions: '{fact}' is not a convention");
            }
            bool fits = allowed is null
                ? ValueFits("number", value)
                : value is JsonValue cv && (cv.TryGetValue<string>(out var cs) ? allowed.Contains(cs) && cs is not ("true" or "false")
                    : cv.TryGetValue<bool>(out var cb) && allowed.Contains(cb ? "true" : "false"));
            if (!fits)
            {
                throw Bad($"conventions.{fact}: {value?.ToJsonString() ?? "null"} is not a value it takes");
            }
            conventions[fact] = value!.DeepClone();
        }

        var unserved = new List<string>();
        if (o["unserved"] is JsonArray list)
        {
            foreach (var item in list)
            {
                if (item is not JsonValue iv || !iv.TryGetValue<string>(out var what) || what.Length is 0 or > 200)
                {
                    throw Bad("unserved: each entry is a short text");
                }
                unserved.Add(what);
            }
        }
        else if (o["unserved"] is not null)
        {
            throw Bad("unserved is not a list");
        }

        var evidence = new Dictionary<string, Evidence>(StringComparer.Ordinal);
        foreach (var (fact, value) in Object(o["evidence"], "evidence") ?? new JsonObject())
        {
            if (Object(value, $"evidence.{fact}", "file", "line", "text") is not { } e ||
                e["file"] is not JsonValue ef || !ef.TryGetValue<string>(out var file) ||
                e["line"] is not JsonValue el || !el.TryGetValue<int>(out var line) ||
                e["text"] is not JsonValue et || !et.TryGetValue<string>(out var text) || fact.Length > 128 || file.Length > 260 || text.Length > 2000)
            {
                throw Bad($"evidence.{fact} is not {{file, line, text}}");
            }
            evidence[fact] = new Evidence(file, line, text);
        }

        return new ArchitectureDefinition
        {
            ModelType = modelType,
            ComputedAs = computedAs,
            ConfigKeys = keys,
            ConfigDefaults = defaults,
            Tensors = tensors,
            Conventions = conventions,
            Unserved = unserved,
            Evidence = evidence,
            Source = o["source"] is JsonObject src ? (JsonObject)src.DeepClone() : o["source"] is null ? null : throw Bad("source is not an object"),
        };
    }

    private static string Describe(string kind) => kind switch
    {
        "int" => "a whole number",
        "number" => "a number",
        "bool" => "true or false",
        _ => $"one of {string.Join(", ", Activations)}",
    };

    /// <summary>Whether a JSON value is of the kind a standard key takes.</summary>
    public static bool ValueFits(string kind, JsonNode? value)
    {
        if (value is not JsonValue v)
        {
            return false;
        }
        double number = double.NaN;
        bool isNumber = v.GetValueKind() == JsonValueKind.Number &&
                        double.TryParse(v.ToJsonString(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out number) &&
                        double.IsFinite(number);
        return kind switch
        {
            "int" => isNumber && number >= 0 && number < int.MaxValue && number == Math.Floor(number),
            "number" => isNumber,
            "bool" => v.GetValueKind() is JsonValueKind.True or JsonValueKind.False,
            "act" => v.TryGetValue<string>(out var s) && Activations.Contains(s),
            _ => false,
        };
    }

    public string ToJson()
    {
        var o = new JsonObject { ["schema"] = Schema, ["model_type"] = ModelType };
        if (ComputedAs is not null)
        {
            o["computed_as"] = ComputedAs;
        }
        if (ConfigKeys.Count > 0 || ConfigDefaults.Count > 0)
        {
            o["config"] = new JsonObject
            {
                ["keys"] = new JsonObject(ConfigKeys.OrderBy(k => k.Key, StringComparer.Ordinal)
                    .Select(k => KeyValuePair.Create(k.Key, (JsonNode?)k.Value))),
                ["defaults"] = new JsonObject(ConfigDefaults.OrderBy(k => k.Key, StringComparer.Ordinal)
                    .Select(k => KeyValuePair.Create(k.Key, k.Value?.DeepClone()))),
            };
        }
        if (Tensors is { } t)
        {
            var tensors = new JsonObject { ["stack"] = t.Stack, ["embedding"] = t.Embedding };
            if (t.FinalNorm is not null)
            {
                tensors["final_norm"] = t.FinalNorm;
            }
            if (t.Head is not null)
            {
                tensors["head"] = t.Head;
            }
            tensors["roles"] = new JsonObject(t.Roles.Select(r => KeyValuePair.Create(r.Key, (JsonNode?)r.Value)));
            o["tensors"] = tensors;
        }
        o["conventions"] = new JsonObject(Conventions.OrderBy(k => k.Key, StringComparer.Ordinal)
            .Select(k => KeyValuePair.Create(k.Key, k.Value?.DeepClone())));
        if (Unserved.Count > 0)
        {
            o["unserved"] = new JsonArray(Unserved.Select(u => (JsonNode?)u).ToArray());
        }
        if (Evidence.Count > 0)
        {
            o["evidence"] = new JsonObject(Evidence.OrderBy(k => k.Key, StringComparer.Ordinal).Select(e => KeyValuePair.Create(e.Key,
                (JsonNode?)new JsonObject { ["file"] = e.Value.File, ["line"] = e.Value.Line, ["text"] = e.Value.Text })));
        }
        if (Source is not null)
        {
            o["source"] = Source.DeepClone();
        }
        return o.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping });
    }

    // ── applying it ──────────────────────────────────────────────────────

    /// <summary>
    /// The text config with the standard keys filled in: each mapped key is
    /// copied under its standard name, then each default is added where the
    /// config still states nothing. A key the config already has is never changed.
    /// </summary>
    public JsonObject ApplyToConfig(JsonObject text)
    {
        var result = (JsonObject)text.DeepClone();
        if (ComputedAs is not null)
        {
            // Read as the family it is computed as; the config kept for export still says what it is.
            result["model_type"] = ComputedAs;
        }
        foreach (var (standard, actual) in ConfigKeys)
        {
            if (!result.ContainsKey(standard) && text[actual] is { } value &&
                StandardKeys.TryGetValue(standard, out var kind) && ValueFits(kind, value))
            {
                result[standard] = value.DeepClone();
            }
        }
        foreach (var (standard, value) in ConfigDefaults)
        {
            if (!result.ContainsKey(standard) && value is not null)
            {
                result[standard] = value.DeepClone();
            }
        }
        return result;
    }

    /// <summary>The conventions as the importer reads them, each marked as coming from this definition.</summary>
    public FamilyConventions ToConventions()
    {
        var facts = new JsonObject();
        if (ComputedAs is not null && FamilyConventions.Entry(ComputedAs) is { } family)
        {
            foreach (var fact in family.EnumerateObject())
            {
                facts[fact.Name] = JsonNode.Parse(fact.Value.GetRawText());
            }
        }
        foreach (var (fact, value) in Conventions)
        {
            facts[fact] = value?.DeepClone();
        }
        return FamilyConventions.Parse(JsonDocument.Parse(facts.ToJsonString()).RootElement,
            ComputedAs is null ? $"{ContainerFile}[{ModelType}]" : $"{ContainerFile}[{ModelType} as {ComputedAs}]");
    }

    /// <summary>The spelling the importer reads each norm site under, which depends on which sites the layer has.</summary>
    private static Dictionary<string, string> NormSpellings(IReadOnlyCollection<string> sites)
    {
        bool attnIn = sites.Contains(TensorRoles.AttnIn), attnOut = sites.Contains(TensorRoles.AttnOut);
        bool ffnIn = sites.Contains(TensorRoles.FfnIn), ffnOut = sites.Contains(TensorRoles.FfnOut);
        if (ffnIn && (attnOut || ffnOut))
        {
            return new(StringComparer.Ordinal)
            {
                [TensorRoles.AttnIn] = "input_layernorm", [TensorRoles.AttnOut] = "post_attention_layernorm",
                [TensorRoles.FfnIn] = "pre_feedforward_layernorm", [TensorRoles.FfnOut] = "post_feedforward_layernorm",
            };
        }
        if (ffnIn)
        {
            return new(StringComparer.Ordinal) { [TensorRoles.AttnIn] = "input_layernorm", [TensorRoles.FfnIn] = "post_attention_layernorm" };
        }
        if (!attnIn && attnOut && ffnOut)
        {
            return new(StringComparer.Ordinal) { [TensorRoles.AttnOut] = "post_attention_layernorm", [TensorRoles.FfnOut] = "post_feedforward_layernorm" };
        }
        if (attnIn && !attnOut && !ffnOut)
        {
            return new(StringComparer.Ordinal) { [TensorRoles.AttnIn] = "input_layernorm" };
        }
        throw new ModelConfigException(
            $"norm sites ({string.Join(", ", sites)}) are not a block shape this build runs (pre, sandwich, post or parallel)");
    }

    /// <summary>
    /// The names the importer reads, for a checkpoint's tensors: the name it
    /// should see → the name in the checkpoint. Tensors the definition does not
    /// place keep their own name. Empty when the definition names no tensors.
    /// </summary>
    public Dictionary<string, string> TensorRenames(IEnumerable<string> checkpointNames)
    {
        var renames = new Dictionary<string, string>(StringComparer.Ordinal);
        if (Tensors is not { } t)
        {
            return renames;
        }
        var norms = NormSpellings(t.Roles.Keys.Where(r => r.EndsWith("_norm", StringComparison.Ordinal) && r is not (TensorRoles.QNorm or TensorRoles.KNorm)).ToList());
        var stems = new Dictionary<string, string>(StringComparer.Ordinal);   // the checkpoint's stem → the importer's
        foreach (var (role, stem) in t.Roles)
        {
            stems[stem] = norms.TryGetValue(role, out var norm) ? norm : TensorRoles.Aliases[role][0];
        }
        string stack = t.Stack + ".";
        var taken = new HashSet<string>(StringComparer.Ordinal);
        foreach (var name in checkpointNames)
        {
            string? mapped = null;
            if (name.StartsWith(stack, StringComparison.Ordinal))
            {
                string rest = name[stack.Length..];
                int dot = rest.IndexOf('.');
                if (dot > 0 && int.TryParse(rest.AsSpan(0, dot), out _))
                {
                    string layer = rest[..dot], tail = rest[(dot + 1)..];
                    string? hit = stems.Keys.Where(s => tail.StartsWith(s + ".", StringComparison.Ordinal))
                        .OrderByDescending(s => s.Length).FirstOrDefault();
                    mapped = hit is null
                        ? $"model.layers.{layer}.{tail}"
                        : $"model.layers.{layer}.{stems[hit]}{tail[hit.Length..]}";
                }
            }
            else if (name.StartsWith(t.Embedding + ".", StringComparison.Ordinal))
            {
                mapped = "model.embed_tokens" + name[t.Embedding.Length..];
            }
            else if (t.FinalNorm is not null && name.StartsWith(t.FinalNorm + ".", StringComparison.Ordinal))
            {
                mapped = "model.norm" + name[t.FinalNorm.Length..];
            }
            else if (t.Head is not null && name.StartsWith(t.Head + ".", StringComparison.Ordinal))
            {
                mapped = "lm_head" + name[t.Head.Length..];
            }
            if (mapped is null || mapped == name)
            {
                continue;
            }
            if (!taken.Add(mapped))
            {
                throw new ModelConfigException($"two tensors would both be read as '{mapped}'");
            }
            renames[mapped] = name;
        }
        return renames;
    }
}
