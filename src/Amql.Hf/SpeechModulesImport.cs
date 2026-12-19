using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Hf;

/// <summary>
/// Import of the signal modules beside a speech generator: a speaker encoder (audio in, one
/// embedding out) and a codec decoder (codes in, samples out). Each becomes a perception component
/// whose program of generic tower steps is written from the conventions entry under the model_type
/// of the config that holds the module: the entry gives the order the reference runs its modules
/// in and the facts nothing in the checkpoint states (padding, dilations, epsilons); the tensors
/// give every size, the config every count it states. Nothing here names a model.
/// </summary>
public static class SpeechModulesImport
{
    public const string SpeakerComponent = "speaker", SpeakerTower = "speaker.perception_tower";
    public const string CodecComponent = "codec", CodecTower = "codec.perception_tower";

    /// <summary>The perception facts' <c>modality</c> of each module.</summary>
    public const string SpeakerModality = "audio_reference", CodecModality = "codec_codes";

    /// <summary>Adds the speaker encoder when <paramref name="config"/>'s model_type has a
    /// <c>speaker_encoder</c> entry; false when it has none. <paramref name="config"/> is the root
    /// config.json of the checkpoint the inventory reads.</summary>
    public static bool AddSpeakerEncoder(JsonElement config, HfInventory inventory, List<LogicalObject> objects,
        List<Component> components, List<RepresentationSpec> reps, string artifact = "model.safetensors",
        Func<string, List<NamedTensorData>>? bindUnder = null)
    {
        string modelType = Str(config, "model_type") ?? throw new ModelConfigException("the config states no model_type");
        if (FamilyConventions.For(modelType).SpeakerEncoder is not { } conventions)
        {
            return false;
        }
        string prefix = conventions.GetProperty("prefix").GetString()!;
        if (!inventory.TensorNames.Any(n => n.StartsWith(prefix + ".", StringComparison.Ordinal)))
        {
            return false;   // a checkpoint without the speaker encoder (it is only needed for cloning)
        }
        var section = Section(config, conventions);
        var names = Names(inventory, prefix);
        var frontEnd = SpeakerFrontEnd(conventions, section);
        var program = BuildProgram(conventions.GetProperty("program"), section, names, frontEnd.MelBins);
        if (conventions.TryGetProperty("out_width_key", out var outKey) && Int(section, outKey.GetString()!) is int stated &&
            stated != program.OutWidth)
        {
            throw new ModelConfigException($"the speaker encoder puts out {program.OutWidth} values; its config says {stated}");
        }
        var facts = new
        {
            modality = SpeakerModality,
            transform = new { kind = "speaker_embedding" },
            front_end = frontEnd.ToJson(),
            program = program.ToJson(),
            conventions = modelType,
        };
        Place(SpeakerComponent, SpeakerTower, artifact, prefix, inventory, program, facts, objects, components, reps, bindUnder);
        return true;
    }

    /// <summary>Adds the codec decoder when <paramref name="codecConfig"/>'s model_type has a
    /// <c>codec_decoder</c> entry; false when it has none. <paramref name="codecConfig"/> is the root
    /// config.json of the codec's own checkpoint, which <paramref name="inventory"/> reads.</summary>
    public static bool AddCodecDecoder(JsonElement codecConfig, HfInventory inventory, List<LogicalObject> objects,
        List<Component> components, List<RepresentationSpec> reps, string artifact = "speech_tokenizer/model.safetensors",
        Func<string, List<NamedTensorData>>? bindUnder = null)
    {
        string modelType = Str(codecConfig, "model_type") ?? throw new ModelConfigException("the codec's config states no model_type");
        if (FamilyConventions.For(modelType).CodecDecoder is not { } conventions)
        {
            return false;
        }
        var section = Section(codecConfig, conventions);
        string prefix = conventions.GetProperty("prefix").GetString()!;
        var names = Names(inventory, prefix);
        string codesKey = conventions.GetProperty("codes_key").GetString()!;
        int codebooks = Int(section, codesKey) ?? throw new ModelConfigException($"the codec's config states no '{codesKey}'");
        var program = BuildProgram(conventions.GetProperty("program"), section, names, codebooks);
        int Root(string key) => Int(codecConfig, conventions.GetProperty(key).GetString()!)
            ?? throw new ModelConfigException($"the codec's config states no '{conventions.GetProperty(key).GetString()}'");
        // Where the config does not state them: samples per frame as the product of the upsampling
        // factors it lists, and the rate as the conventions record it.
        int Product(JsonElement keys) => keys.EnumerateArray().Aggregate(1, (n, k) =>
            Config(section, k.GetString()!) is { ValueKind: JsonValueKind.Array } list
                ? list.EnumerateArray().Aggregate(n, (m, v) => m * v.GetInt32())
                : throw new ModelConfigException($"the codec's '{k.GetString()}' is not a list"));
        int samplesPerFrame = conventions.TryGetProperty("samples_per_frame_product", out var factors)
            ? Product(factors) : Root("samples_per_frame_key");
        int sampleRate = conventions.TryGetProperty("sample_rate", out var rate) ? rate.GetInt32() : Root("sample_rate_key");
        var chunk = conventions.GetProperty("decode_chunk");
        var facts = new
        {
            modality = CodecModality,
            transform = new { kind = "codec_decoder" },
            program = program.ToJson(),
            codebooks,
            samples_per_frame = samplesPerFrame,
            sample_rate = sampleRate,
            decode_chunk = new { frames = chunk.GetProperty("frames").GetInt32(), left_context = chunk.GetProperty("left_context").GetInt32() },
            conventions = modelType,
        };
        Place(CodecComponent, CodecTower, artifact, prefix, inventory, program, facts, objects, components, reps, bindUnder);
        return true;
    }

    /// <summary>Every tensor under <paramref name="stem"/>, named relative to it, read lazily from the checkpoint.</summary>
    public static List<NamedTensorData> Bind(HfInventory inventory, string stem) =>
        inventory.TensorNames
            .Where(n => n.StartsWith(stem, StringComparison.Ordinal))
            .Select(n =>
            {
                var info = inventory.Get(n);
                return new NamedTensorData
                {
                    Name = n[stem.Length..], Dtype = info.Dtype, Shape = info.Shape,
                    Source = (offset, count) => inventory.ReadBytes(n, offset, count), SourceLength = info.DataLength,
                };
            })
            .ToList();

    private static void Place(string componentId, string objectId, string artifact, string prefix, HfInventory inventory,
        TowerProgram program, object facts, List<LogicalObject> objects, List<Component> components, List<RepresentationSpec> reps,
        Func<string, List<NamedTensorData>>? bindUnder)
    {
        var tensors = (bindUnder ?? (stem => Bind(inventory, stem)))(prefix + ".");
        if (tensors.Count == 0)
        {
            throw new ModelConfigException($"the checkpoint has no tensors under '{prefix}.'");
        }
        string encoding = tensors[0].Dtype.Label();
        objects.Add(new LogicalObject
        {
            Id = objectId,
            Component = componentId,
            Kind = ObjectKind.PerceptionTower,
            SourceBindings = new List<SourceBinding>
            {
                new() { Artifact = artifact, TensorPrefix = prefix, Tensors = tensors.Count, Bytes = inventory.BytesUnder(prefix + ".") },
            },
            Representations = new List<Representation> { new() { Encoding = encoding, Fidelity = Fidelity.Canonical } },
        });
        components.Add(new Component
        {
            Id = componentId,
            Role = ComponentRole.Perception,
            SourceArtifact = artifact,
            NumLayers = 0,
            HiddenSize = program.OutWidth,
            Perception = JsonSerializer.SerializeToElement(facts, ViJson.Options),
        });
        reps.Add(new RepresentationSpec { ObjectId = objectId, Encoding = encoding, Tensors = tensors });
    }

    private static JsonElement Section(JsonElement config, JsonElement conventions)
    {
        string key = conventions.GetProperty("config").GetString()!;
        return config.TryGetProperty(key, out var section) && section.ValueKind == JsonValueKind.Object
            ? section
            : throw new ModelConfigException($"the config has no '{key}'");
    }

    private static Dictionary<string, long[]> Names(HfInventory inventory, string prefix) =>
        inventory.TensorNames.Where(n => n.StartsWith(prefix + ".", StringComparison.Ordinal))
            .ToDictionary(n => n[(prefix.Length + 1)..], n => inventory.Get(n).Shape, StringComparer.Ordinal);

    /// <summary>The speaker encoder's front end: the conventions' rule, the rate checked against the config.</summary>
    public static LogMelSpec SpeakerFrontEnd(JsonElement conventions, JsonElement section)
    {
        LogMelSpec spec;
        try
        {
            spec = LogMelSpec.FromJson(conventions.GetProperty("front_end"));
            spec.Check();
        }
        catch (Exception e) when (e is JsonException or ContainerException)
        {
            throw new ModelConfigException($"the speaker encoder's front end is not fully stated: {e.Message}", e);
        }
        if (conventions.TryGetProperty("sample_rate_key", out var rateKey) && Int(section, rateKey.GetString()!) is int rate &&
            rate != spec.SampleRate)
        {
            throw new ModelConfigException($"the speaker encoder hears at {rate} Hz; its front end's rule is for {spec.SampleRate}");
        }
        return spec;
    }

    // ── the program: the conventions' template, expanded over the checkpoint's tensors ──

    private static readonly HashSet<string> NumericFields = new(StringComparer.Ordinal)
    {
        "size", "stride", "padding", "max_timescale", "eps", "heads", "window", "count", "dilation", "groups", "trim",
        "start", "width", "first", "parts", "rope_theta", "min", "max",
    };

    /// <summary>The program for a module: <paramref name="template"/> (the conventions' <c>program</c>)
    /// expanded over <paramref name="names"/> (tensor names relative to the module's prefix, with
    /// shapes), config values read from <paramref name="section"/>, and every width checked from the
    /// tensors' shapes, starting from <paramref name="inWidth"/> columns.</summary>
    public static TowerProgram BuildProgram(JsonElement template, JsonElement section, IReadOnlyDictionary<string, long[]> names, int inWidth)
    {
        var steps = new List<TowerStep>();
        Expand(template, new Dictionary<string, string>(StringComparer.Ordinal), section, names, steps);
        int codesUsed = 0;
        for (int i = 0; i < steps.Count; i++)
        {
            steps[i] = Complete(steps[i], names, ref codesUsed);
        }
        var program = new TowerProgram { Steps = steps, OutWidth = 0, InWidth = inWidth };
        try
        {
            program.Check();
        }
        catch (ContainerException e)
        {
            throw new ModelConfigException(e.Message, e);
        }
        int outWidth = Widths(steps, names, inWidth);
        return new TowerProgram { Steps = steps, OutWidth = outWidth, InWidth = inWidth };
    }

    private static void Expand(JsonElement template, Dictionary<string, string> vars, JsonElement section,
        IReadOnlyDictionary<string, long[]> names, List<TowerStep> into)
    {
        foreach (var item in template.EnumerateArray())
        {
            if (item.TryGetProperty("for", out var forVar))
            {
                foreach (var bound in Loop(item, vars, section, names, forVar.GetString()!))
                {
                    Expand(item.GetProperty("steps"), bound, section, names, into);
                }
                continue;
            }
            var node = new JsonObject();
            foreach (var p in item.EnumerateObject())
            {
                node[p.Name] = p.Name == "names" ? ExpandNames(p.Value, vars, section, names) : Value(p.Name, p.Value, vars, section);
            }
            try
            {
                into.Add(node.Deserialize<TowerStep>(ViJson.Options)!);
            }
            catch (JsonException e)
            {
                throw new ModelConfigException($"a step of the module's program ({node.ToJsonString()}) is not valid: {e.Message}", e);
            }
        }
    }

    /// <summary>The variable bindings of a loop: one per index the checkpoint has for its stem, in order.</summary>
    private static IEnumerable<Dictionary<string, string>> Loop(JsonElement item, Dictionary<string, string> vars, JsonElement section,
        IReadOnlyDictionary<string, long[]> names, string variable)
    {
        string pattern = Resolve(item.GetProperty("in").GetString()!, vars, section);
        var indices = Present(pattern, variable, names);
        if (indices.Count == 0)
        {
            throw new ModelConfigException($"the checkpoint has no '{pattern}' for any {{{variable}}}");
        }
        var lists = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        if (item.TryGetProperty("with", out var with))
        {
            foreach (var w in with.EnumerateObject())
            {
                var list = w.Value.ValueKind == JsonValueKind.String
                    ? Config(section, Substitute(w.Value.GetString()!, vars)[1..])
                    : w.Value;
                if (list.ValueKind != JsonValueKind.Array)
                {
                    throw new ModelConfigException($"the module's '{w.Name}' values are not a list");
                }
                var values = list.EnumerateArray().Select(v => v.ValueKind == JsonValueKind.Number
                    ? v.GetDouble().ToString(CultureInfo.InvariantCulture) : v.GetString()!).ToList();
                if (values.Count != indices.Count)
                {
                    throw new ModelConfigException(
                        $"the checkpoint has {indices.Count} of '{pattern}' but {values.Count} values of '{w.Name}'");
                }
                lists[w.Name] = values;
            }
        }
        for (int ordinal = 0; ordinal < indices.Count; ordinal++)
        {
            var bound = new Dictionary<string, string>(vars, StringComparer.Ordinal)
            {
                [variable] = indices[ordinal].ToString(CultureInfo.InvariantCulture),
            };
            foreach (var (name, values) in lists)
            {
                bound[name] = values[ordinal];
            }
            yield return bound;
        }
    }

    /// <summary>The indices <c>{variable}</c> takes in tensor names under <paramref name="pattern"/>, ascending.</summary>
    private static List<int> Present(string pattern, string variable, IReadOnlyDictionary<string, long[]> names)
    {
        string token = "{" + variable + "}";
        var regex = new Regex("^" + Regex.Escape(pattern).Replace(Regex.Escape(token), @"(\d+)", StringComparison.Ordinal) + @"\.",
            RegexOptions.CultureInvariant);
        return names.Keys.Select(n => regex.Match(n)).Where(m => m.Success)
            .Select(m => int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture)).Distinct().Order().ToList();
    }

    private static JsonArray ExpandNames(JsonElement list, Dictionary<string, string> vars, JsonElement section,
        IReadOnlyDictionary<string, long[]> names)
    {
        var result = new JsonArray();
        foreach (var entry in list.EnumerateArray())
        {
            if (entry.ValueKind == JsonValueKind.Object)
            {
                foreach (var bound in Loop(entry, vars, section, names, entry.GetProperty("for").GetString()!))
                {
                    result.Add(Resolve(entry.GetProperty("name").GetString()!, bound, section));
                }
            }
            else
            {
                result.Add(Resolve(entry.GetString()!, vars, section));
            }
        }
        return result;
    }

    private static JsonNode? Value(string field, JsonElement value, Dictionary<string, string> vars, JsonElement section)
    {
        if (value.ValueKind != JsonValueKind.String)
        {
            return JsonNode.Parse(value.GetRawText());
        }
        string text = Resolve(value.GetString()!, vars, section);
        if (text.StartsWith('$'))
        {
            var stated = Config(section, text[1..]);
            if (field == "activation")
            {
                return Activation(stated.GetString());
            }
            return JsonNode.Parse(stated.GetRawText());
        }
        if (NumericFields.Contains(field) && double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double number))
        {
            return number % 1 == 0 && Math.Abs(number) < int.MaxValue ? JsonValue.Create((long)number) : JsonValue.Create(number);
        }
        if (field is "groups" or "trim" or "trim_start")
        {
            // Read from the weight's shape once the step is whole.
            return JsonValue.Create(text == "depthwise" ? -1 : text == "kernel_minus_stride" ? -1
                : throw new ModelConfigException($"the module's {field} '{text}' is not a value this build reads"));
        }
        return JsonValue.Create(text);
    }

    private static JsonElement Config(JsonElement section, string key) =>
        section.TryGetProperty(key, out var v) ? v : throw new ModelConfigException($"the module's config states no '{key}'");

    private static string Activation(string? configured) => configured switch
    {
        "gelu" => "gelu_erf",
        "gelu_new" or "gelu_pytorch_tanh" or "gelu_fast" => "gelu_tanh",
        "silu" or "swish" => "silu",
        "relu" => "relu",
        "tanh" => "tanh",
        "sigmoid" => "sigmoid",
        "elu" => "elu",
        _ => throw new ModelConfigException($"the module's activation '{configured}' is not one this build runs"),
    };

    /// <summary>Loop variables, then <c>{len:key+n}</c>: the length of the config's list <c>key</c> plus n.</summary>
    private static string Resolve(string text, Dictionary<string, string> vars, JsonElement section) =>
        Regex.Replace(Substitute(text, vars), @"\{len:([A-Za-z0-9_]+)([+-]\d+)?\}", m =>
        {
            var list = Config(section, m.Groups[1].Value);
            if (list.ValueKind != JsonValueKind.Array)
            {
                throw new ModelConfigException($"the module's config '{m.Groups[1].Value}' is not a list");
            }
            int offset = m.Groups[2].Success ? int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture) : 0;
            return (list.GetArrayLength() + offset).ToString(CultureInfo.InvariantCulture);
        });

    private static string Substitute(string text, Dictionary<string, string> vars)
    {
        foreach (var (name, value) in vars)
        {
            text = text.Replace("{" + name + "}", value, StringComparison.Ordinal);
        }
        return text;
    }

    /// <summary>What a step leaves to the tensors: depthwise groups, trims, codebook counts, parts.</summary>
    private static TowerStep Complete(TowerStep s, IReadOnlyDictionary<string, long[]> names, ref int codesUsed)
    {
        long[] Weight(string stem) => names.TryGetValue(stem + ".weight", out var shape)
            ? shape : throw new ModelConfigException($"the checkpoint has no '{stem}.weight'");
        int groups = s.Groups, trim = s.Trim, trimStart = s.TrimStart, count = s.Count, first = s.First, parts = s.Parts;
        if (s.Op == TowerStep.Ops.Conv1d && s.Groups < 0)
        {
            var w = Weight(s.Tensor!);
            if (w[1] != 1)
            {
                throw new ModelConfigException($"'{s.Tensor}' is said to be depthwise but takes {w[1]} channels a group");
            }
            groups = (int)w[0];
        }
        if (s.Op == TowerStep.Ops.ConvTranspose1d && s.Trim < 0)
        {
            trim = (int)Weight(s.Tensor!)[2] - s.Stride;
        }
        if (s.Op == TowerStep.Ops.ConvTranspose1d && s.TrimStart < 0)
        {
            trimStart = (int)Weight(s.Tensor!)[2] - s.Stride;
        }
        if (s.Op == TowerStep.Ops.CodeEmbedding)
        {
            var table = Weight(s.Tensor!);
            if (table.Length != 2 || (long)s.Count * s.Stride > table[0])
            {
                throw new ModelConfigException($"'{s.Tensor}.weight' has no {s.Count} codebooks of {s.Stride} entries");
            }
            first = codesUsed;
            codesUsed += s.Count;
        }
        if (s.Op == TowerStep.Ops.CodebookSum)
        {
            count = Present(s.Tensor!.Replace("{j}", "{__j}", StringComparison.Ordinal) + ".embedding_sum", "__j", names
                .Where(kv => kv.Key.EndsWith(".embedding_sum", StringComparison.Ordinal))
                .ToDictionary(kv => kv.Key + ".", kv => kv.Value)).Count;
            if (count == 0)
            {
                throw new ModelConfigException($"the checkpoint has no codebooks '{s.Tensor}'");
            }
            first = codesUsed;
            codesUsed += count;
        }
        if (s.Op == TowerStep.Ops.ChainedSplitConv1d)
        {
            parts = Present(s.Tensor!, "k", names).Count + 1;
        }
        if (s.Op == TowerStep.Ops.Linear && s.Tensor is not null)
        {
            Weight(s.Tensor);
        }
        return new TowerStep
        {
            Op = s.Op, Tensor = s.Tensor, Size = s.Size, Stride = s.Stride, Padding = s.Padding, Activation = s.Activation, Kind = s.Kind,
            MaxTimescale = s.MaxTimescale, Eps = s.Eps, Q = s.Q, K = s.K, V = s.V, O = s.O, Heads = s.Heads, Window = s.Window,
            Name = s.Name, Count = count, Steps = s.Steps, Dilation = s.Dilation, Groups = groups, PadMode = s.PadMode, Trim = trim,
            TrimStart = trimStart, Mean = s.Mean, Param = s.Param, Names = s.Names, Start = s.Start, Width = s.Width, First = first, Parts = parts,
            Causal = s.Causal, RopeTheta = s.RopeTheta, Min = s.Min, Max = s.Max,
        };
    }

    /// <summary>Follows the columns through the steps, checking each weight against what arrives; the width at the end.</summary>
    public static int Widths(IReadOnlyList<TowerStep> steps, IReadOnlyDictionary<string, long[]> names, int inWidth)
    {
        long[] Shape(string name) => names.TryGetValue(name, out var shape)
            ? shape : throw new ModelConfigException($"the checkpoint has no '{name}'");
        int w = inWidth;
        var registers = new Dictionary<string, int>(StringComparer.Ordinal);
        void Expect(bool ok, TowerStep s, string what)
        {
            if (!ok)
            {
                throw new ModelConfigException($"the module's '{s.Op}' step on '{s.Tensor ?? s.Param ?? s.Name ?? s.Q}' {what} ({w} columns arrive)");
            }
        }
        int Reg(string name) => registers.TryGetValue(name, out int width)
            ? width : throw new ModelConfigException($"the module's program reads a register '{name}' it never saved");
        foreach (var s in steps)
        {
            switch (s.Op)
            {
                case TowerStep.Ops.Conv1d:
                {
                    var shape = Shape(s.Tensor! + ".weight");
                    Expect(shape.Length == 3 && shape[1] * Math.Max(1, s.Groups) == w, s, "does not take them");
                    w = (int)shape[0];
                    break;
                }
                case TowerStep.Ops.ConvTranspose1d:
                {
                    var shape = Shape(s.Tensor! + ".weight");
                    Expect(shape.Length == 3 && shape[0] == w, s, "does not take them");
                    w = (int)shape[1];
                    break;
                }
                case TowerStep.Ops.ChainedSplitConv1d:
                    Expect(w % s.Parts == 0, s, $"cannot split them into {s.Parts}");
                    for (int k = 0; k < s.Parts - 1; k++)
                    {
                        var shape = Shape(s.Tensor!.Replace("{k}", k.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal) + ".weight");
                        Expect(shape.Length == 3 && shape[0] == w / s.Parts && shape[1] == w / s.Parts, s, "does not fit the parts");
                    }
                    break;
                case TowerStep.Ops.Linear:
                {
                    var shape = Shape(s.Tensor! + ".weight");
                    Expect(shape.Length == 2 && shape[1] == w, s, "does not take them");
                    w = (int)shape[0];
                    break;
                }
                case TowerStep.Ops.LayerNorm:
                case TowerStep.Ops.RmsNorm:
                    Expect(Shape(s.Tensor! + ".weight")[0] == w, s, "is another width");
                    break;
                case TowerStep.Ops.SnakeBeta:
                    Expect(Shape(s.Tensor! + ".alpha")[0] == w && Shape(s.Tensor! + ".beta")[0] == w, s, "is another width");
                    break;
                case TowerStep.Ops.Scale:
                    Expect(Shape(s.Param!) is [var n] && n == w, s, "is another width");
                    break;
                case TowerStep.Ops.Attention:
                {
                    var q = Shape(s.Q! + ".weight");
                    var o = Shape(s.O! + ".weight");
                    Expect(q[1] == w && q[0] % s.Heads == 0 && o[1] == q[0] && o[0] == w, s, "does not fit");
                    break;
                }
                case TowerStep.Ops.CodeEmbedding:
                    Expect(s.First + s.Count <= w, s, $"reads codebooks past {w}");
                    w = (int)Shape(s.Tensor! + ".weight")[1];
                    break;
                case TowerStep.Ops.CodebookSum:
                {
                    Expect(s.First + s.Count <= w, s, $"reads codebooks past {w}");
                    var shape = Shape(s.Tensor!.Replace("{j}", "0", StringComparison.Ordinal) + ".embedding_sum");
                    w = (int)shape[1];
                    break;
                }
                case TowerStep.Ops.Save:
                    registers[s.Name!] = w;
                    break;
                case TowerStep.Ops.Load:
                    w = Reg(s.Name!);
                    break;
                case TowerStep.Ops.Add:
                case TowerStep.Ops.Mul:
                    Expect(Reg(s.Name!) == w, s, $"meets '{s.Name}' of {Reg(s.Name!)}");
                    break;
                case TowerStep.Ops.SliceColumns:
                    Expect(s.Start + s.Width <= w, s, "are fewer than it takes");
                    w = s.Width;
                    break;
                case TowerStep.Ops.ConcatColumns:
                    w = s.Names!.Sum(Reg);
                    break;
                case TowerStep.Ops.PoolStats:
                    if (s.Name is not null)
                    {
                        Expect(Reg(s.Name) == w, s, $"meets weights of {Reg(s.Name)}");
                    }
                    w *= 2;
                    break;
                case TowerStep.Ops.MeanRows:
                case TowerStep.Ops.SoftmaxRows:
                case TowerStep.Ops.Activate:
                case TowerStep.Ops.Clamp:
                    break;
                default:
                    throw new ModelConfigException($"the module's program has a '{s.Op}' step, which a program over rows does not take");
            }
        }
        return w;
    }

    private static int? Int(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;

    private static string? Str(JsonElement e, string key) =>
        e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}
