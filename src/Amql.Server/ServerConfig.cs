using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>One model of a <c>--config</c> file (or of <c>PUT /v1/models/{id}</c>): where it is, the
/// adapters beside it, its defaults, and how it is distributed. It is what the server needs to load
/// the model again after an unload.</summary>
public sealed record ConfiguredModel(string Id, string Path, IReadOnlyList<string>? Adapters, ModelDefaults Defaults)
{
    /// <summary>"nvfp4" or "mxfp4" to serve the container's GPTQ 4-bit copy
    /// (built beside it the first time), "fp16" for its weights as stored;
    /// null leaves it to --gpu-format / AMQL_GPU_FORMAT.</summary>
    public string? Format { get; init; }

    /// <summary>The model's own folder for paged-out prompt state, which turns
    /// its disk tier on; null leaves it to --kv-disk / --kv-dir.</summary>
    public string? KvDir { get; init; }

    /// <summary>A context length other than the model's own (<c>"max_context"</c>,
    /// with <c>"rope_extend"</c>); null leaves it to --max-context.</summary>
    public Amql.Vindex3.ContextExtension? Context { get; init; }

    /// <summary>The nodes the model is spread over (<c>"cluster"</c>); null loads it on this host alone.</summary>
    public ClusterSpec? Distribution { get; init; }

    /// <summary>LoRA adapters added to its weights (<c>"loras"</c>: paths, or <c>{"path", "weight"}</c>).</summary>
    public IReadOnlyList<LoraSpec>? Loras { get; init; }

    /// <summary>Adapters switched off (<c>"adapters_off"</c>): kept, with the weight a LoRA had, and not run.</summary>
    public IReadOnlyList<OffAdapter>? Off { get; init; }

    /// <summary>Weights trained in the server and not saved, for this load only (never in the model's settings):
    /// added to its weights before its LoRAs when they were trained over the container it loads.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public TrainedWeights? Trained { get; init; }

    /// <summary><see cref="Adapters"/> is the whole list (<c>"adapters_exact"</c>, written once adapters were changed
    /// while it served): <c>--adapter</c>'s are not added to it.</summary>
    public bool ExactAdapters { get; init; }

    /// <summary>Unloaded after this many minutes without a request (<c>"idle_minutes"</c>), and loaded again by the
    /// next one; null or 0 keeps it loaded.</summary>
    public double? IdleMinutes { get; init; }
}

/// <summary>A model's distribution: the other nodes, what each gives it, the context to plan for, and the
/// key they prove. The same shape in <c>--config</c> (a model's <c>"cluster"</c>) and in
/// <c>PUT /v1/models/{id}/cluster</c>.</summary>
/// <param name="Capacity">Bytes this host (the coordinator) gives the model; null: its default.</param>
/// <param name="Context">Tokens of KV cache to plan for; null: the model's own context.</param>
/// <param name="KeyName">A key of this host's ring to use (<c>"key_name"</c>); with neither this nor
/// <paramref name="Key"/> the ring's default key is used.</param>
/// <param name="Key">The distribution's own key (<c>"key"</c>), named after the model.</param>
public sealed record ClusterSpec(IReadOnlyList<ClusterPeer> Nodes, long? Capacity, int? Context, string? KeyName, ClusterKey? Key)
{
    /// <summary>The distribution had its own key (<c>"key"</c>) before a restart: keys are never written to the
    /// state file, so it has none until it is given again.</summary>
    public bool OwnKeyNotKept { get; init; }

    /// <summary>The key the nodes must prove, or why there is none (a setting of this host: waiting will not
    /// heal it, an operator will).</summary>
    public ClusterKey ResolveKey(ClusterKeyRing ring) =>
        OwnKeyNotKept
            ? throw new ClusterException("the distribution had its own key, which is never written to the state file: give it again " +
                                         "(PUT /v1/models/{id}/cluster with \"key\", or use \"key_name\")", lasting: true)
            : Key ?? ring.Get(KeyName ?? ClusterKeyRing.DefaultName)
              ?? throw new ClusterException(KeyName is null
                  ? "the distribution names no key and this host has no default cluster key (--cluster-key, AMQL_CLUSTER_KEY or PUT /v1/cluster/key)"
                  : $"this host has no cluster key named '{KeyName}'", lasting: true);

    /// <summary>The distribution as a <c>--config</c> entry writes it, for the state file: never the key's secret
    /// (a distribution with its own key is written without it).</summary>
    public JsonObject ToConfigJson()
    {
        var o = new JsonObject
        {
            ["nodes"] = new JsonArray(Nodes.Select(n => n.Capacity is { } c
                ? (JsonNode?)new JsonObject { ["address"] = n.Address, ["capacity"] = c }
                : n.Address).ToArray()),
        };
        if (Capacity is { } cap)
        {
            o["capacity"] = cap;
        }
        if (Context is { } ctx)
        {
            o["context"] = ctx;
        }
        if (KeyName is not null)
        {
            o["key_name"] = KeyName;
        }
        return o;
    }

    /// <summary>The distribution as reports show it: never the key's secret.</summary>
    public JsonObject ToJson() => new()
    {
        ["nodes"] = new JsonArray(Nodes.Select(n => (JsonNode?)new JsonObject { ["address"] = n.Address, ["capacity"] = n.Capacity }).ToArray()),
        ["capacity"] = Capacity,
        ["context"] = Context,
        ["key"] = Key is not null ? "own" : KeyName ?? ClusterKeyRing.DefaultName,
    };

    private static readonly HashSet<string> Known = new() { "nodes", "capacity", "context", "key_name", "key", "load" };

    /// <summary>Reads a distribution (<c>"load"</c> is allowed and left to the caller).</summary>
    public static ClusterSpec Parse(JsonElement e, string where, string modelId)
    {
        if (e.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException($"{where}: a distribution is an object with \"nodes\"");
        }
        if (e.EnumerateObject().Select(p => p.Name).FirstOrDefault(n => !Known.Contains(n)) is { } unknown)
        {
            throw new InvalidDataException($"{where}: unknown setting '{unknown}' ({string.Join(", ", Known)})");
        }
        if (!e.TryGetProperty("nodes", out var nodes) || nodes.ValueKind != JsonValueKind.Array || nodes.GetArrayLength() == 0)
        {
            throw new InvalidDataException($"{where}: \"nodes\" lists the other nodes (\"host:port\" or {{\"address\", \"capacity\"}})");
        }
        var peers = new List<ClusterPeer>();
        int i = 0;
        foreach (var n in nodes.EnumerateArray())
        {
            string at = $"{where}.nodes[{i++}]";
            var peer = n.ValueKind switch
            {
                JsonValueKind.String => new ClusterPeer(Address(n.GetString()!, at), null),
                JsonValueKind.Object when n.TryGetProperty("address", out var a) && a.ValueKind == JsonValueKind.String =>
                    new ClusterPeer(Address(a.GetString()!, at), n.TryGetProperty("capacity", out var c) ? Bytes(c, $"{at}.capacity") : null),
                _ => throw new InvalidDataException($"{at}: a node is \"host:port\" or {{\"address\": \"host:port\", \"capacity\": …}}"),
            };
            if (peers.Any(p => string.Equals(p.Address, peer.Address, StringComparison.OrdinalIgnoreCase)))
            {
                throw new InvalidDataException($"{at}: {peer.Address} is named twice");
            }
            peers.Add(peer);
        }
        // 0: this host coordinates and keeps its fixed pieces (embedding, head, norms) but holds none of the layers.
        long? capacity = e.TryGetProperty("capacity", out var cap)
            ? cap.ValueKind == JsonValueKind.Number && cap.TryGetInt64(out long none) && none == 0 ? 0 : Bytes(cap, $"{where}.capacity")
            : null;
        int? context = null;
        if (e.TryGetProperty("context", out var ctx))
        {
            context = ctx.ValueKind == JsonValueKind.Number && ctx.TryGetInt32(out int t) && t > 0 ? t
                : throw new InvalidDataException($"{where}.context: a token count");
        }
        string? keyName = null;
        if (e.TryGetProperty("key_name", out var kn))
        {
            keyName = kn.ValueKind == JsonValueKind.String && kn.GetString() is { Length: > 0 } s ? s
                : throw new InvalidDataException($"{where}.key_name: the name of one of this host's cluster keys");
        }
        ClusterKey? key = null;
        if (e.TryGetProperty("key", out var k))
        {
            key = k.ValueKind == JsonValueKind.String && k.GetString() is { Length: > 0 } secret ? new ClusterKey(modelId, secret)
                : throw new InvalidDataException($"{where}.key: the distribution's own shared secret, as text");
            if (keyName is not null)
            {
                throw new InvalidDataException($"{where}: give \"key\" or \"key_name\", not both");
            }
        }
        return new ClusterSpec(peers, capacity, context, keyName, key);
    }

    private static string Address(string text, string where)
    {
        int colon = text.LastIndexOf(':');
        return colon > 0 && int.TryParse(text[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out int port) && port is > 0 and < 65536
            ? text.Trim()
            : throw new InvalidDataException($"{where}: '{text}' is not host:port");
    }

    /// <summary>A size: a number of bytes, or text such as "12GiB", "512MB", "1.5 GB" (GB and GiB are both 2^30).</summary>
    public static long Bytes(JsonElement v, string where)
    {
        if (v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long b) && b > 0)
        {
            return b;
        }
        if (v.ValueKind == JsonValueKind.String && ParseSize(v.GetString()!) is { } parsed)
        {
            return parsed;
        }
        throw new InvalidDataException($"{where}: a size in bytes, or text such as \"12GiB\"");
    }

    public static long? ParseSize(string text)
    {
        string t = text.Trim().ToUpperInvariant().Replace(" ", "");
        (string suffix, long unit)[] units = [("GIB", 1L << 30), ("GB", 1L << 30), ("MIB", 1L << 20), ("MB", 1L << 20), ("KIB", 1L << 10), ("KB", 1L << 10), ("B", 1)];
        foreach (var (suffix, unit) in units)
        {
            if (t.EndsWith(suffix, StringComparison.Ordinal))
            {
                return double.TryParse(t[..^suffix.Length], NumberStyles.Float, CultureInfo.InvariantCulture, out double n) && n > 0 ? (long)(n * unit) : null;
            }
        }
        return long.TryParse(t, NumberStyles.None, CultureInfo.InvariantCulture, out long bytes) && bytes > 0 ? bytes : null;
    }
}

/// <summary>amql-server's <c>--config</c> file, for serving several models each with its own settings.</summary>
public static class ServerConfig
{
    private static readonly HashSet<string> Known = new()
    {
        "id", "path", "adapters", "think", "max_tokens", "temperature", "top_p", "top_k", "ngram_packs", "format", "kv_dir",
        "max_context", "rope_extend", "thinking_budget", "cluster", "loras", "adapters_exact", "dynamic_adapters",
        "dynamic_candidates", "dynamic_collect_after", "dynamic_examples", "idle_minutes", "adapters_off",
    };

    /// <summary>A model's settings as a <c>--config</c> entry (absolute paths), which <see cref="ParseModel"/> reads
    /// back to the same settings; a distribution's own key is left out (<paramref name="ownKeyLeftOut"/>).</summary>
    public static JsonObject ToJson(ConfiguredModel spec, out bool ownKeyLeftOut)
    {
        var o = new JsonObject { ["id"] = spec.Id, ["path"] = Path.GetFullPath(spec.Path) };
        if (spec.Adapters is { } adapters)
        {
            o["adapters"] = new JsonArray(adapters.Select(a => (JsonNode?)Path.GetFullPath(a)).ToArray());
        }
        if (spec.ExactAdapters)
        {
            o["adapters_exact"] = true;
        }
        if (spec.Loras is { Count: > 0 } loras)
        {
            o["loras"] = new JsonArray(loras.Select(l => (JsonNode?)(l.Weight == 1.0
                ? JsonValue.Create(Path.GetFullPath(l.Path))
                : new JsonObject { ["path"] = Path.GetFullPath(l.Path), ["weight"] = l.Weight })).ToArray());
        }
        if (spec.Off is { Count: > 0 } off)
        {
            o["adapters_off"] = new JsonArray(off.Select(a => (JsonNode?)new JsonObject
                { ["path"] = Path.GetFullPath(a.Path), ["kind"] = a.Kind, ["weight"] = a.Weight }).ToArray());
        }
        var d = spec.Defaults;
        if (d.Think is { } think) o["think"] = think;
        if (d.MaxTokens is { } mt) o["max_tokens"] = mt;
        if (d.Temperature is { } t) o["temperature"] = t;
        if (d.TopP is { } tp) o["top_p"] = tp;
        if (d.TopK is { } tk) o["top_k"] = tk;
        if (d.ThinkingBudget is { } tb) o["thinking_budget"] = tb;
        if (d.DynamicAdapters is { } da) o["dynamic_adapters"] = da;
        if (d.DynamicCandidates is { } dc) o["dynamic_candidates"] = dc;
        if (d.DynamicCollectAfter is { } dca) o["dynamic_collect_after"] = dca;
        if (d.DynamicExamples is { } dex) o["dynamic_examples"] = dex;
        if (d.NGramPacks is { } packs) o["ngram_packs"] = new JsonArray(packs.Select(p => (JsonNode?)p).ToArray());
        if (spec.Format is { } f) o["format"] = f;
        if (spec.KvDir is { } kv) o["kv_dir"] = Path.GetFullPath(kv);
        if (spec.IdleMinutes is { } idle) o["idle_minutes"] = idle;
        if (spec.Context is { } ctx)
        {
            o["max_context"] = ctx.Length.ToString(CultureInfo.InvariantCulture);
            o["rope_extend"] = ctx.Method;
        }
        ownKeyLeftOut = spec.Distribution is { } dist && (dist.Key is not null || dist.OwnKeyNotKept);
        if (spec.Distribution is { } distribution)
        {
            o["cluster"] = distribution.ToConfigJson();
        }
        return o;
    }

    /// <summary>The models of a <c>--config</c> file: <c>{"models": [{id, path, adapters?, think?, max_tokens?,
    /// temperature?, top_p?, top_k?, cluster?}]}</c>, with paths relative to the file.</summary>
    public static IReadOnlyList<ConfiguredModel> Read(string file) => Read(file, out _);

    /// <summary>As <see cref="Read(string)"/>, and the server's peers: <c>"peers"</c> at the top of the file,
    /// the other servers' base URLs (an adapter change is repeated on them; the default nodes of an update).</summary>
    public static IReadOnlyList<ConfiguredModel> Read(string file, out IReadOnlyList<string> peers)
    {
        string root = Path.GetDirectoryName(Path.GetFullPath(file))!;
        using var doc = JsonDocument.Parse(File.ReadAllText(file), new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
        var addresses = new List<string>();
        if (doc.RootElement.TryGetProperty("peers", out var pv))
        {
            if (pv.ValueKind != JsonValueKind.Array)
            {
                throw new InvalidDataException($"{file}: \"peers\" is an array of the other servers' base URLs");
            }
            int p = 0;
            foreach (var address in pv.EnumerateArray())
            {
                string where = $"{file}.peers[{p++}]";
                if (address.ValueKind != JsonValueKind.String)
                {
                    throw new InvalidDataException($"{where}: a peer is a base URL as text");
                }
                try
                {
                    addresses.Add(AdapterPeers.CheckAddress(address.GetString()!, where));
                }
                catch (ArgumentException e)
                {
                    throw new InvalidDataException(e.Message);
                }
            }
        }
        peers = addresses;
        if (!doc.RootElement.TryGetProperty("models", out var models) || models.ValueKind != JsonValueKind.Array)
        {
            throw new InvalidDataException($"{file} needs a \"models\" array");
        }
        var list = new List<ConfiguredModel>();
        int i = 0;
        foreach (var m in models.EnumerateArray())
        {
            list.Add(ParseModel(m, $"models[{i++}]", root, null));
        }
        return list;
    }

    /// <summary>One model's settings, as a <c>--config</c> entry or the body of <c>PUT /v1/models/{id}</c>
    /// (<paramref name="id"/> given; the body may then also carry <c>"load"</c>). Relative paths are
    /// taken from <paramref name="root"/>.</summary>
    public static ConfiguredModel ParseModel(JsonElement m, string where, string root, string? id)
    {
        string Resolve(string p) => Path.IsPathRooted(p) ? p : Path.GetFullPath(Path.Combine(root, p));
        if (m.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException($"{where}: a model is an object with a \"path\"");
        }
        if (m.EnumerateObject().Select(p => p.Name).FirstOrDefault(n => !Known.Contains(n) && !(id is not null && n == "load")) is { } unknown)
        {
            throw new InvalidDataException($"{where}: unknown setting '{unknown}' ({string.Join(", ", Known)})");
        }
        string path = m.TryGetProperty("path", out var pv) && pv.ValueKind == JsonValueKind.String ? Resolve(pv.GetString()!)
            : throw new InvalidDataException($"{where} needs a \"path\"");
        string? named = m.TryGetProperty("id", out var iv) && iv.ValueKind == JsonValueKind.String ? iv.GetString()! : null;
        if (id is not null && named is not null && named != id)
        {
            throw new InvalidDataException($"{where}: \"id\" is '{named}' but the route names '{id}'");
        }
        id ??= named ?? Path.GetFileName(path.TrimEnd('/', '\\'));
        var adapters = m.TryGetProperty("adapters", out var av) && av.ValueKind == JsonValueKind.Array
            ? av.EnumerateArray().Select(a => Resolve(a.GetString() ?? throw new InvalidDataException($"{where}: adapters are paths"))).ToList()
            : null;   // none named: the container's own (ShippedAdapters)
        float? Float(string name) => m.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : null;
        int? Int(string name) => m.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;
        bool? think = m.TryGetProperty("think", out var tv) && tv.ValueKind is JsonValueKind.True or JsonValueKind.False ? tv.GetBoolean() : null;
        var packs = m.TryGetProperty("ngram_packs", out var np) && np.ValueKind == JsonValueKind.Array
            ? np.EnumerateArray().Select(x => x.GetString()!).ToList()
            : null;
        string? format = m.TryGetProperty("format", out var fv) && fv.ValueKind == JsonValueKind.String ? fv.GetString()!.ToLowerInvariant() : null;
        if (format is not (null or "nvfp4" or "mxfp4" or "fp16"))
        {
            throw new InvalidDataException($"{where}: format is nvfp4, mxfp4 or fp16, not '{format}'");
        }
        string? Text(string name) => !m.TryGetProperty(name, out var v) ? null : v.ValueKind switch
        {
            JsonValueKind.String => v.GetString(),
            JsonValueKind.Number => v.GetRawText(),
            _ => throw new InvalidDataException($"{where}: {name} is a string or a number"),
        };
        Amql.Vindex3.ContextExtension? context = null;
        if (Text("max_context") is { } length)
        {
            try
            {
                context = Amql.Vindex3.ContextExtension.Parse(length, Text("rope_extend"));
            }
            catch (FormatException e)
            {
                throw new InvalidDataException($"{where}: {e.Message}");
            }
        }
        else if (m.TryGetProperty("rope_extend", out _))
        {
            throw new InvalidDataException($"{where}: rope_extend needs max_context");
        }
        var loras = m.TryGetProperty("loras", out var lv) && lv.ValueKind == JsonValueKind.Array
            ? lv.EnumerateArray().Select(l => l.ValueKind switch
            {
                JsonValueKind.String => new LoraSpec(Resolve(l.GetString()!)),
                JsonValueKind.Object when l.TryGetProperty("path", out var lp) && lp.ValueKind == JsonValueKind.String =>
                    new LoraSpec(Resolve(lp.GetString()!), l.TryGetProperty("weight", out var lw) && lw.ValueKind == JsonValueKind.Number ? lw.GetDouble() : 1.0),
                _ => throw new InvalidDataException($"{where}: a LoRA is a path or {{\"path\", \"weight\"}}"),
            }).ToList()
            : null;
        var off = m.TryGetProperty("adapters_off", out var ov) && ov.ValueKind == JsonValueKind.Array
            ? ov.EnumerateArray().Select(a => a.ValueKind == JsonValueKind.Object && a.TryGetProperty("path", out var ap) && ap.ValueKind == JsonValueKind.String &&
                a.TryGetProperty("kind", out var ak) && ak.ValueKind == JsonValueKind.String && ak.GetString() is "entail" or "lora"
                    ? new OffAdapter(Resolve(ap.GetString()!), ak.GetString()!, a.TryGetProperty("weight", out var aw) && aw.ValueKind == JsonValueKind.Number ? aw.GetDouble() : 1.0)
                    : throw new InvalidDataException($"{where}: an adapter switched off is {{\"path\", \"kind\": \"entail\" or \"lora\", \"weight\"}}")).ToList()
            : null;
        bool exact = m.TryGetProperty("adapters_exact", out var ev) && ev.ValueKind == JsonValueKind.True;
        if (exact && adapters is null)
        {
            throw new InvalidDataException($"{where}: adapters_exact needs adapters");
        }
        var distribution = m.TryGetProperty("cluster", out var cv) && cv.ValueKind != JsonValueKind.Null
            ? ClusterSpec.Parse(cv, $"{where}.cluster", id)
            : null;
        return new ConfiguredModel(id, path, adapters, new ModelDefaults(think, Int("max_tokens"), Float("temperature"), Float("top_p"), Int("top_k"))
        {
            NGramPacks = packs,
            ThinkingBudget = Int("thinking_budget") is { } tb ? tb >= 0 ? tb : throw new InvalidDataException($"{where}: thinking_budget is 0 (no limit) or more") : null,
            DynamicAdapters = m.TryGetProperty("dynamic_adapters", out var dv) && dv.ValueKind != JsonValueKind.Null
                ? dv.ValueKind == JsonValueKind.String && DynamicAdapterHost.ModeOf(dv.GetString()) is not null ? dv.GetString()!.ToLowerInvariant()
                    : throw new InvalidDataException($"{where}: dynamic_adapters is off, record, on or auto")
                : null,
            DynamicCandidates = m.TryGetProperty("dynamic_candidates", out var dcv) && dcv.ValueKind != JsonValueKind.Null
                ? dcv.ValueKind == JsonValueKind.String && DynamicAdapterHost.CandidatesOf(dcv.GetString()) is not null ? dcv.GetString()!.Trim().ToLowerInvariant()
                    : throw new InvalidDataException($"{where}: dynamic_candidates is memory or disk")
                : null,
            DynamicCollectAfter = Int("dynamic_collect_after") is { } dca ? dca >= 1 ? dca : throw new InvalidDataException($"{where}: dynamic_collect_after is 1 or more") : null,
            DynamicExamples = m.TryGetProperty("dynamic_examples", out var dex) && dex.ValueKind != JsonValueKind.Null
                ? dex.ValueKind == JsonValueKind.String && dex.GetString()!.Trim().Length > 0 ? dex.GetString()!.Trim()
                    : throw new InvalidDataException($"{where}: dynamic_examples is a Hugging Face dataset (hf://datasets/owner/name), a local file or folder, or none")
                : null,
        })
        {
            Format = format,
            Context = context,
            KvDir = m.TryGetProperty("kv_dir", out var kv) && kv.ValueKind == JsonValueKind.String ? Resolve(kv.GetString()!) : null,
            Distribution = distribution,
            Loras = loras,
            Off = off,
            ExactAdapters = exact,
            IdleMinutes = m.TryGetProperty("idle_minutes", out var idle) && idle.ValueKind == JsonValueKind.Number
                ? idle.GetDouble() >= 0 ? idle.GetDouble() : throw new InvalidDataException($"{where}: idle_minutes is 0 or more")
                : null,
        };
    }
}
