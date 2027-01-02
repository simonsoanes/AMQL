using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>Which learned vectors a <see cref="VirtualTokenAdapter"/> holds.</summary>
public enum VirtualTuning
{
    /// <summary>Prompt tuning: P rows that enter the first layer before the prompt's own tokens, as if they were
    /// tokens (<c>amql-prompt-v1</c>).</summary>
    Prompt,

    /// <summary>Prefix tuning: P key and value rows in the cache of every softmax-attention layer, before the
    /// prompt's own rows (<c>amql-prefix-v1</c>).</summary>
    Prefix,
}

/// <summary>One softmax-attention layer's learned prefix: P rows of keys and of values, each <see cref="KvDim"/> wide,
/// as the layer's cache holds them (after the key norm and the rotary turn, so they are read as they are).</summary>
public sealed record VirtualPrefixLayer(int Layer, int KvDim, float[] Keys, float[] Values);

/// <summary>
/// A prompt-tuning or prefix-tuning adapter (docs/prompt-prefix-tuning.md): learned vectors, not changed weights.
/// A folder of <c>adapter_config.json</c> (<see cref="ConfigFile"/>) and <c>virtual_tokens.safetensors</c>
/// (<see cref="TensorsFile"/>; a LoRA's tensors file has another name, so no reader takes one for the other).
/// <list type="bullet">
/// <item><c>amql-prompt-v1</c>: <c>prompt</c> [P, hidden]: the rows the first layer reads before the prompt, where a
/// token's row would be after the embedding and its scale or norm. The prompt's own tokens stand at positions P
/// onwards.</item>
/// <item><c>amql-prefix-v1</c>: <c>layers.{l}.key</c> and <c>layers.{l}.value</c> [P, kv dim] for each
/// softmax-attention layer l: rows put in that layer's cache at positions 0 to P−1 before the prompt, read by every
/// query as cached rows are. Layers of another kind (linear attention, a short convolution) start as they always do;
/// the prompt's own tokens stand at positions P onwards.</item>
/// </list>
/// The base model's identity (the container's model name, hidden size, layer count, and for a prefix each layer's
/// key/value width) is kept in the config and checked against a plan before the adapter is used
/// (<see cref="Refusal"/>). Nothing here names a model family: the shapes come from the plan.
/// </summary>
public sealed class VirtualTokenAdapter
{
    public const string ConfigFile = "adapter_config.json";
    public const string TensorsFile = "virtual_tokens.safetensors";
    public const string PromptFormat = "amql-prompt-v1";
    public const string PrefixFormat = "amql-prefix-v1";

    private VirtualTokenAdapter(string name, VirtualTuning tuning, int tokens, int hidden, int layerCount, string? baseModel,
        float[]? prompt, IReadOnlyList<VirtualPrefixLayer> layers, JsonObject? trained)
    {
        Name = name;
        Tuning = tuning;
        Tokens = tokens;
        Hidden = hidden;
        LayerCount = layerCount;
        BaseModel = baseModel;
        Prompt = prompt;
        Layers = layers;
        Trained = trained;
    }

    public string Name { get; }
    public VirtualTuning Tuning { get; }

    /// <summary>P: how many virtual tokens (positions) the adapter takes before the prompt.</summary>
    public int Tokens { get; }

    public int Hidden { get; }

    /// <summary>The base model's layer count (checked on use).</summary>
    public int LayerCount { get; }

    /// <summary>The base container's model name, as its index records it; null when unrecorded.</summary>
    public string? BaseModel { get; }

    /// <summary>Prompt tuning: the rows, [P, hidden] row-major; null for a prefix.</summary>
    public float[]? Prompt { get; }

    /// <summary>Prefix tuning: one entry per softmax-attention layer, in layer order; empty for a prompt.</summary>
    public IReadOnlyList<VirtualPrefixLayer> Layers { get; }

    /// <summary>What the run that made it recorded (steps, loss, options); null when nothing was.</summary>
    public JsonObject? Trained { get; }

    /// <summary>The folder it was loaded from; null when made in memory.</summary>
    public string? Dir { get; private init; }

    /// <summary>SHA-256 of its tensors file as loaded (or of the values, made in memory): what tells two adapters of
    /// the same name apart.</summary>
    public string Fingerprint { get; private init; } = "";

    public string Format => Tuning == VirtualTuning.Prompt ? PromptFormat : PrefixFormat;

    /// <summary>The highest id that stands for a virtual token (<see cref="Ids"/>): every one is at or below it, and
    /// every image's id (<see cref="PreparedImage.Ids"/>, −1 down to −2^30) above it.</summary>
    public const int HighestId = -(1 << 30) - 1;

    /// <summary>Whether <paramref name="id"/> stands for a virtual token rather than a token or an image.</summary>
    public static bool IsVirtualId(int id) => id <= HighestId;

    /// <summary>The id an n-gram embedding reads at a virtual position: the end-of-sequence id its history starts with
    /// (the first n-gram layer's; 0 for a plan without one). What reads ids beside the embedding reads this too.</summary>
    public static int NgramStandIn(ComponentOpPlan plan) =>
        plan.Layers.Select(l => l.Ngram).FirstOrDefault(n => n is not null)?.Surface.EosTokenId ?? 0;

    /// <summary>
    /// The ids that stand for this adapter's P positions where a server writes them before a prompt (the batch path,
    /// docs/prompt-prefix-tuning.md): below zero, where no token is, below every image's id, and taken from the
    /// adapter's kind and values, so that a prompt run with another adapter, or with none, is another prompt. What keeps
    /// or shares a prompt's state by its ids (kept sequences, the disk store, peers) then tells them apart without
    /// knowing about adapters. Two adapters with the same values and kind are the same prompt.
    /// </summary>
    public int[] Ids()
    {
        var digest = SHA256.HashData(System.Text.Encoding.UTF8.GetBytes($"amql-virtual-ids-1|{Format}|{Tokens}|{Fingerprint}"));
        ulong key = BitConverter.ToUInt64(digest, 0);
        var ids = new int[Tokens];
        for (int i = 0; i < Tokens; i++)
        {
            ulong x = key + (ulong)i * 0x9E3779B97F4A7C15UL;
            x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9UL;
            x = (x ^ x >> 27) * 0x94D049BB133111EBUL;
            ids[i] = HighestId - (int)((x ^ x >> 31) & 0x3FFFFFFF);
        }
        return ids;
    }

    /// <summary>The prefix layer entry for <paramref name="layer"/>; null when it has none.</summary>
    public VirtualPrefixLayer? PrefixOf(int layer) => Layers.FirstOrDefault(l => l.Layer == layer);

    /// <summary>Whether <paramref name="dir"/> holds a prompt or prefix adapter (by its config's format).</summary>
    public static bool Is(string dir)
    {
        string config = Path.Combine(dir, ConfigFile);
        if (!File.Exists(config) || !File.Exists(Path.Combine(dir, TensorsFile)))
        {
            return false;
        }
        try
        {
            return JsonNode.Parse(File.ReadAllText(config))?["format"]?.GetValue<string>() is PromptFormat or PrefixFormat;
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException or FormatException)
        {
            return false;
        }
    }

    /// <summary>A prompt adapter made in memory ([tokens, hidden] row-major, copied).</summary>
    public static VirtualTokenAdapter ForPrompt(string name, ComponentOpPlan plan, string? baseModel, float[] rows, JsonObject? trained = null)
    {
        int hidden = plan.HiddenSize;
        if (rows.Length == 0 || rows.Length % hidden != 0)
        {
            throw new ArgumentException($"prompt rows of {rows.Length} values are not whole rows of {hidden}");
        }
        var copy = (float[])rows.Clone();
        return new VirtualTokenAdapter(name, VirtualTuning.Prompt, rows.Length / hidden, hidden, plan.Layers.Count, baseModel, copy, [], trained)
        {
            Fingerprint = FingerprintOf([copy]),
        };
    }

    /// <summary>A prefix adapter made in memory: one entry for each softmax-attention layer of the plan (copied).</summary>
    public static VirtualTokenAdapter ForPrefix(string name, ComponentOpPlan plan, string? baseModel, int tokens,
        IReadOnlyList<VirtualPrefixLayer> layers, JsonObject? trained = null)
    {
        var copies = layers.OrderBy(l => l.Layer).Select(l => l with { Keys = (float[])l.Keys.Clone(), Values = (float[])l.Values.Clone() }).ToList();
        var adapter = new VirtualTokenAdapter(name, VirtualTuning.Prefix, tokens, plan.HiddenSize, plan.Layers.Count, baseModel, null, copies, trained)
        {
            Fingerprint = FingerprintOf(copies.SelectMany(l => new[] { l.Keys, l.Values })),
        };
        adapter.CheckShapes();
        return adapter;
    }

    /// <summary>The softmax-attention layers a prefix reaches in <paramref name="plan"/>, with each one's key/value width.</summary>
    public static List<(int Layer, int KvDim)> PrefixLayers(ComponentOpPlan plan)
    {
        var list = new List<(int, int)>();
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var lp = plan.Layers[l];
            if (lp.LinearAttention is null && lp.Conv is null && lp.Attention is { } a)
            {
                list.Add((l, a.KvDim));
            }
        }
        return list;
    }

    /// <summary>
    /// Why this adapter cannot run on <paramref name="plan"/> (a container whose index names
    /// <paramref name="model"/>); null when it can. The shapes must be the plan's; a recorded base model name must be
    /// the container's. Besides that, what neither the trainer nor the runtime applies it to: see
    /// <see cref="PlanRefusal"/>.
    /// </summary>
    public string? Refusal(ComponentOpPlan plan, string? model)
    {
        if (BaseModel is not null && model is not null && BaseModel != model)
        {
            return $"it was made for the model '{BaseModel}', and this container holds '{model}'";
        }
        if (Hidden != plan.HiddenSize || LayerCount != plan.Layers.Count)
        {
            return $"it was made for a model of hidden size {Hidden} and {LayerCount} layers, and this one has {plan.HiddenSize} and {plan.Layers.Count}";
        }
        if ((PlanRefusal(plan, Tuning) ?? (Tuning == VirtualTuning.Prefix ? PrefixRefusal(plan, Tokens) : null)) is { } why)
        {
            return why;
        }
        if (Tuning == VirtualTuning.Prefix)
        {
            var expected = PrefixLayers(plan);
            if (expected.Count != Layers.Count || expected.Zip(Layers).Any(p => p.First.Layer != p.Second.Layer || p.First.KvDim != p.Second.KvDim))
            {
                return $"its prefix layers ({string.Join(",", Layers.Select(l => $"{l.Layer}:{l.KvDim}"))}) are not this model's softmax-attention " +
                       $"layers ({string.Join(",", expected.Select(l => $"{l.Layer}:{l.KvDim}"))})";
            }
        }
        return null;
    }

    /// <summary>
    /// Why a prefix of <paramref name="tokens"/> rows does not fit <paramref name="plan"/>; null when it does. Over
    /// block-sparse attention (a <see cref="SparseIndexerOp"/>) a prefix is a whole number of blocks: every query keeps
    /// them, on top of its budget, and no query scores them; the real tokens' blocks follow them and are chosen as ever.
    /// </summary>
    public static string? PrefixRefusal(ComponentOpPlan plan, int tokens)
    {
        foreach (var lp in plan.Layers)
        {
            if (lp.Attention?.Indexer is { } ix && tokens % ix.CompressRatio != 0)
            {
                return $"a prefix over block-sparse attention is a whole number of its {ix.CompressRatio}-position blocks, and {tokens} is not";
            }
        }
        return null;
    }

    /// <summary>
    /// Why virtual tokens of this kind are not built for <paramref name="plan"/>; null when they are. Both the trainer
    /// and the runtime refuse the same plans, so what trains is what serves: a plan that runs by visit schedule (a depth
    /// loop or a block residual); several residual streams other than hyper-connections' (a stream residual or a
    /// stream mix); a bidirectional (diffusion) stack. A prefix also needs at least one softmax-attention layer, and
    /// refuses a layer whose values are its keys, or whose keys an indexer chooses.
    /// <para>Under hyper-connections a prompt adapter's rows stand where the embedding would, so every stream starts as
    /// a copy of them, as it starts as a copy of a token's embedding. An n-gram embedding reads each virtual position
    /// as <see cref="NgramStandIn"/> (the end-of-sequence id its history starts with); a prefix runs no virtual
    /// position, so after one the n-gram embedding starts as at a sequence's start.</para>
    /// </summary>
    public static string? PlanRefusal(ComponentOpPlan plan, VirtualTuning tuning)
    {
        if (plan.Embedding is null || plan.Output is null)
        {
            return "the model has no embedding or no output head";
        }
        if (plan.RunsByVisit)
        {
            return "virtual tokens are not built for a model that runs by visit schedule";
        }
        if (plan.ResidualStreams > 1 && plan.FinalMixer is null)
        {
            return "virtual tokens are not built for several residual streams other than hyper-connections'";
        }
        if (plan.Diffusion is not null)
        {
            return "virtual tokens are not built for a bidirectional (diffusion) model";
        }
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            var lp = plan.Layers[l];
            if (lp.Ngram is { TokenClass: not null })
            {
                // The stand-in id would be read through the class table on one path and not on another.
                return $"layer {l} hashes token classes in its n-gram embedding, which virtual tokens are not built for";
            }
            if (lp.StreamResidual is not null || lp.StreamMix is not null)
            {
                return $"layer {l} mixes residual streams other than by hyper-connections, which virtual tokens are not built for";
            }
            if (lp.MixerHyperConnection is not null && plan.FinalMixer is null)
            {
                return $"layer {l} has hyper-connections the stack does not read back to one stream";
            }
            if (tuning == VirtualTuning.Prefix && lp.LinearAttention is null && lp.Conv is null && lp.Attention is { } a)
            {
                if (a.VFromK)
                {
                    return $"layer {l} reads its values from its keys: a prefix is not built for it";
                }
                if (a.TokenIndexer is not null)
                {
                    return $"layer {l} chooses its keys token by token with an indexer: a prefix is not built for it";
                }
                if (a.Position is PositionUnresolved)
                {
                    return $"layer {l} has a position policy this build does not resolve";
                }
            }
        }
        if (tuning == VirtualTuning.Prefix && PrefixLayers(plan).Count == 0)
        {
            return "the model has no softmax-attention layer to put a prefix in";
        }
        return null;
    }

    public static VirtualTokenAdapter Load(string dir, string? name = null)
    {
        try
        {
            return LoadChecked(dir, name);
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException or ArgumentException or OverflowException)
        {
            // A config field of the wrong JSON type (a number written as a string, say), or a tensors file that does
            // not read: a bad adapter, said as one, never an unhandled error.
            throw new InvalidDataException($"virtual-token adapter '{name ?? dir}': {e.Message}", e);
        }
    }

    private static VirtualTokenAdapter LoadChecked(string dir, string? name)
    {
        name ??= Path.GetFileName(Path.GetFullPath(dir).TrimEnd('/', '\\'));
        string configPath = Path.Combine(dir, ConfigFile), tensorsPath = Path.Combine(dir, TensorsFile);
        if (!File.Exists(configPath) || !File.Exists(tensorsPath))
        {
            throw new InvalidDataException($"virtual-token adapter '{name}': '{dir}' holds no {ConfigFile} + {TensorsFile}");
        }
        JsonObject config;
        try
        {
            config = JsonNode.Parse(File.ReadAllText(configPath))?.AsObject()
                ?? throw new InvalidDataException($"virtual-token adapter '{name}': {ConfigFile} is empty");
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"virtual-token adapter '{name}': {ConfigFile} is not JSON ({e.Message})", e);
        }
        string? format = (string?)config["format"];
        var tuning = format switch
        {
            PromptFormat => VirtualTuning.Prompt,
            PrefixFormat => VirtualTuning.Prefix,
            _ => throw new InvalidDataException($"virtual-token adapter '{name}': format '{format}' is not {PromptFormat} or {PrefixFormat}"),
        };
        int Int(string key) => (int?)config[key] is { } v && v > 0 ? v
            : throw new InvalidDataException($"virtual-token adapter '{name}': {ConfigFile} has no positive '{key}'");
        int tokens = Int("virtual_tokens"), hidden = Int("hidden_size"), layerCount = Int("num_layers");
        string? baseModel = (string?)config["base_model"];
        var trained = config["trained"]?.DeepClone() as JsonObject;
        using var file = SafetensorsFile.Open(tensorsPath);
        float[] Read(string tensor, long count)
        {
            if (!file.Contains(tensor))
            {
                throw new InvalidDataException($"virtual-token adapter '{name}': {TensorsFile} has no '{tensor}'");
            }
            var values = file.DecodeF32(tensor);
            if (values.LongLength != count)
            {
                throw new InvalidDataException($"virtual-token adapter '{name}': '{tensor}' holds {values.LongLength} values, not {count}");
            }
            if (values.Any(v => !float.IsFinite(v)))
            {
                throw new InvalidDataException($"virtual-token adapter '{name}': '{tensor}' holds a value that is not finite");
            }
            return values;
        }
        string fingerprint;
        using (var bytes = File.OpenRead(tensorsPath))
        {
            fingerprint = Convert.ToHexStringLower(SHA256.HashData(bytes));
        }
        if (tuning == VirtualTuning.Prompt)
        {
            return new VirtualTokenAdapter(name, tuning, tokens, hidden, layerCount, baseModel, Read("prompt", (long)tokens * hidden), [], trained)
            {
                Dir = dir, Fingerprint = fingerprint,
            };
        }
        if (config["layers"] is not JsonArray layerList || layerList.Count == 0)
        {
            throw new InvalidDataException($"virtual-token adapter '{name}': a prefix lists no layers");
        }
        var layers = new List<VirtualPrefixLayer>();
        foreach (var node in layerList)
        {
            int layer = (int?)node?["layer"] ?? -1, kvDim = (int?)node?["kv_dim"] ?? 0;
            if (layer < 0 || layer >= layerCount || kvDim <= 0 || layers.Any(l => l.Layer == layer))
            {
                throw new InvalidDataException($"virtual-token adapter '{name}': a prefix layer entry ({node?.ToJsonString()}) is not a new layer of the {layerCount} with a positive kv_dim");
            }
            layers.Add(new VirtualPrefixLayer(layer, kvDim, Read($"layers.{layer}.key", (long)tokens * kvDim), Read($"layers.{layer}.value", (long)tokens * kvDim)));
        }
        var adapter = new VirtualTokenAdapter(name, tuning, tokens, hidden, layerCount, baseModel, null, layers.OrderBy(l => l.Layer).ToList(), trained)
        {
            Dir = dir, Fingerprint = fingerprint,
        };
        return adapter;
    }

    /// <summary>Writes the adapter into <paramref name="dir"/> (created; its two files replaced whole, each written to a
    /// temporary file first).</summary>
    public void Save(string dir)
    {
        Directory.CreateDirectory(dir);
        var tensors = new List<TensorPayload>();
        void Add(string tensor, float[] values, int cols) => tensors.Add(new TensorPayload
        {
            Name = tensor, Dtype = Dtype.F32, Shape = [Tokens, cols], Data = MemoryMarshal.AsBytes(values.AsSpan()).ToArray(),
        });
        var config = new JsonObject
        {
            ["format"] = Format,
            ["base_model"] = BaseModel,
            ["hidden_size"] = Hidden,
            ["num_layers"] = LayerCount,
            ["virtual_tokens"] = Tokens,
        };
        if (Tuning == VirtualTuning.Prompt)
        {
            Add("prompt", Prompt!, Hidden);
        }
        else
        {
            var list = new JsonArray();
            foreach (var l in Layers)
            {
                Add($"layers.{l.Layer}.key", l.Keys, l.KvDim);
                Add($"layers.{l.Layer}.value", l.Values, l.KvDim);
                list.Add(new JsonObject { ["layer"] = l.Layer, ["kv_dim"] = l.KvDim });
            }
            config["layers"] = list;
        }
        if (Trained is not null)
        {
            config["trained"] = Trained.DeepClone();
        }
        string tensorsPath = Path.Combine(dir, TensorsFile), configPath = Path.Combine(dir, ConfigFile);
        SafetensorsWriter.Write(tensorsPath + ".tmp", tensors, new Dictionary<string, string> { ["format"] = Format });
        File.Move(tensorsPath + ".tmp", tensorsPath, overwrite: true);
        File.WriteAllText(configPath + ".tmp", config.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        File.Move(configPath + ".tmp", configPath, overwrite: true);
    }

    private void CheckShapes()
    {
        foreach (var l in Layers)
        {
            if (l.Keys.LongLength != (long)Tokens * l.KvDim || l.Values.LongLength != (long)Tokens * l.KvDim)
            {
                throw new ArgumentException($"prefix layer {l.Layer}: keys {l.Keys.Length} and values {l.Values.Length} are not {Tokens}×{l.KvDim}");
            }
        }
    }

    private static string FingerprintOf(IEnumerable<float[]> parts)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var p in parts)
        {
            hash.AppendData(MemoryMarshal.AsBytes(p.AsSpan()));
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }
}
