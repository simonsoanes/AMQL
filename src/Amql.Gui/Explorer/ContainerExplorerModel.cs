using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Gui.Explorer;

/// <summary>The explorer's tree, drawn from a container's description (<see cref="ContainerDescription"/>), which
/// comes from a folder on this machine or from a server that reads its own (<see cref="ExplorerSource"/>).</summary>
public sealed class ContainerExplorerModel : INotifyPropertyChanged
{
    private Vindex3Container? _container;
    private string _containerPath = string.Empty;

    /// <summary>The folder of a container on this machine; empty for one on a server.</summary>
    public string ContainerPath
    {
        get => _containerPath;
        private set { _containerPath = value; OnPropertyChanged(); }
    }

    public ObservableCollection<ExplorerNode> Roots { get; } = new();

    public bool IsLoaded => Source is not null;

    /// <summary>Whether the container's files are on this machine (inference, the tokenizer, layer types).</summary>
    public bool IsLocal => Source?.LocalPath is not null;

    /// <summary>Whether a prompt can be run and its inference displayed: here, or by the server that has the container.</summary>
    public bool CanRun => IsLocal || Source is { Traces: true };

    public ExplorerSource? Source { get; private set; }

    /// <summary>What the container's expert map covers (<see cref="ExpertMapDescription.Summary"/>); null when it has none that reads.</summary>
    public JsonObject? Experts => Description?["experts"] is JsonObject e && e["error"] is null ? e : null;

    public bool HasExperts => Experts is not null;

    /// <summary>The last description, as the source answered it.</summary>
    public JsonObject? Description { get; private set; }

    /// <summary>The container itself, open when it is on this machine.</summary>
    public Vindex3Container? Container => _container;

    /// <summary>Opens a container on this machine (synchronously: the TUI's way).</summary>
    public void Load(string containerPath)
    {
        var description = ContainerDescription.Describe(containerPath);
        Show(new LocalContainerSource(containerPath), description);
    }

    /// <summary>Reads the source's description and draws it.</summary>
    public async Task LoadAsync(ExplorerSource source, CancellationToken cancel = default)
    {
        var description = await source.DescribeAsync(cancel);
        Show(source, description);
    }

    /// <summary>Reads the same source again (after its adapters changed, say), keeping which branches were open.</summary>
    public async Task RefreshAsync(CancellationToken cancel = default)
    {
        if (Source is not { } source)
        {
            return;
        }
        var open = Roots.Where(r => r.IsExpanded).Select(r => r.Id).ToHashSet();
        var description = await source.DescribeAsync(cancel);
        Show(source, description);
        foreach (var root in Roots.Where(r => open.Contains(r.Id)))
        {
            root.IsExpanded = true;
        }
    }

    private void Show(ExplorerSource source, JsonObject description)
    {
        _container?.Dispose();
        _container = source.LocalPath is { } local ? Vindex3Container.Open(local) : null;
        Source = source;
        Description = description;
        ContainerPath = source.LocalPath ?? string.Empty;
        Roots.Clear();
        BuildTree(description);
        OnPropertyChanged(nameof(IsLoaded));
        OnPropertyChanged(nameof(IsLocal));
        OnPropertyChanged(nameof(CanRun));
        OnPropertyChanged(nameof(HasExperts));
        OnPropertyChanged(nameof(Source));
    }

    public void Unload()
    {
        _container?.Dispose();
        _container = null;
        Source = null;
        Description = null;
        ContainerPath = string.Empty;
        Roots.Clear();
        OnPropertyChanged(nameof(IsLoaded));
        OnPropertyChanged(nameof(IsLocal));
        OnPropertyChanged(nameof(CanRun));
        OnPropertyChanged(nameof(HasExperts));
        OnPropertyChanged(nameof(Source));
    }

    private static string? S(JsonNode? n, string key) => n?[key] is JsonValue v && v.TryGetValue<string>(out var s) ? s : n?[key]?.ToString();

    private static ExplorerNode Prop(string text) => new(text, NodeKind.Property, "");

    private void BuildTree(JsonObject d)
    {
        var index = d["index"] as JsonObject ?? new JsonObject();
        var indexNode = new ExplorerNode("Index", NodeKind.Index, "index.json")
        {
            Tooltip = $"Model: {S(index, "model")}, Family: {S(index, "family")}, Hidden: {S(index, "hidden_size")}, Layers: {S(index, "num_layers")}",
        };
        if (S(d, "model") is { } served)
        {
            indexNode.Children.Add(Prop($"Served as: {served} ({S(d, "state")})"));
        }
        indexNode.Children.Add(Prop($"Model: {S(index, "model")}"));
        indexNode.Children.Add(Prop($"Family: {S(index, "family")}"));
        indexNode.Children.Add(Prop($"Hidden Size: {S(index, "hidden_size")}"));
        indexNode.Children.Add(Prop($"Num Layers: {S(index, "num_layers")}"));
        indexNode.Children.Add(Prop($"Authority: {S(index, "authority")}"));
        if (S(index, "derived_from") is { } derived)
        {
            indexNode.Children.Add(Prop($"Derived From: {derived}"));
        }
        if (index["payload_bytes"] is JsonValue bytes && bytes.TryGetValue<long>(out long b))
        {
            indexNode.Children.Add(Prop($"Weights: {Format.Bytes(b)} in {S(index, "representations")} representations"));
        }
        if (S(d, "path") is { } path)
        {
            indexNode.Children.Add(Prop($"Folder: {path}"));
        }
        Roots.Add(indexNode);

        Roots.Add(AdaptersNode(d));

        if (d["experts"] is JsonObject experts)
        {
            Roots.Add(ExpertsNode(experts));
        }

        foreach (var c in (d["components"] as JsonArray ?? []).OfType<JsonObject>())
        {
            var compNode = new ExplorerNode($"{S(c, "role")}: {S(c, "id")}", NodeKind.Component, S(c, "id") ?? "")
            {
                Tooltip = $"Hidden: {S(c, "hidden_size")}, Layers: {S(c, "num_layers")}, Source: {S(c, "source")}",
            };
            compNode.Children.Add(Prop($"Hidden Size: {S(c, "hidden_size")}"));
            compNode.Children.Add(Prop($"Num Layers: {S(c, "num_layers")}"));
            compNode.Children.Add(Prop($"Source Artifact: {S(c, "source")}"));
            int l = 0;
            foreach (var p in (c["layers"] as JsonArray ?? []).OfType<JsonObject>())
            {
                var layerNode = new ExplorerNode($"Layer {l}: {S(p, "operator")}", NodeKind.Layer, $"layer.{l}")
                {
                    Tooltip = $"Operator: {S(p, "operator")}, Span: {S(p, "span")}",
                };
                layerNode.Children.Add(Prop($"Operator: {S(p, "operator")}"));
                layerNode.Children.Add(Prop($"Span: {S(p, "span")}" + (S(p, "window") is { } w ? $" (window {w})" : "")));
                if (S(p, "position") is { } pos)
                {
                    layerNode.Children.Add(Prop($"Position: {pos}"));
                }
                if (S(p, "kv_heads") is { } kv)
                {
                    layerNode.Children.Add(Prop($"Heads: KV={kv} Dim={S(p, "head_dim")}"));
                }
                compNode.Children.Add(layerNode);
                l++;
            }
            Roots.Add(compNode);
        }

        foreach (var obj in (d["objects"] as JsonArray ?? []).OfType<JsonObject>())
        {
            string id = S(obj, "id") ?? "";
            var reps = (obj["representations"] as JsonArray ?? []).Select(r => r?.ToString() ?? "").ToList();
            var objNode = new ExplorerNode($"{S(obj, "kind")}: {id}", NodeKind.Object, id)
            {
                Tooltip = $"Component: {S(obj, "component")}, Representations: {reps.Count}" +
                          (obj["bytes"] is JsonValue ob && ob.TryGetValue<long>(out long size) ? $", {S(obj, "tensors")} tensors, {Format.Bytes(size)}" : ""),
            };
            objNode.Children.Add(Prop($"Component: {S(obj, "component")}"));
            objNode.Children.Add(Prop($"Representations: {reps.Count}"));
            foreach (var rep in reps)
            {
                objNode.Children.Add(Prop(rep));
            }
            foreach (var source in (obj["sources"] as JsonArray ?? []))
            {
                objNode.Children.Add(Prop($"Source: {source}"));
            }
            Roots.Add(objNode);
        }

        foreach (var e in (d["edges"] as JsonArray ?? []).OfType<JsonObject>())
        {
            string layers = string.Join(",", (e["producer_layers"] as JsonArray ?? []).Select(x => x?.ToString()));
            var edgeNode = new ExplorerNode($"{S(e, "producer")} → {S(e, "consumer")}.{S(e, "consumer_object")}",
                NodeKind.Edge, $"{S(e, "producer")}>{S(e, "consumer")}")
            {
                Tooltip = $"Producer layers: [{layers}]",
            };
            edgeNode.Children.Add(Prop($"Producer layers: [{layers}]"));
            edgeNode.Children.Add(Prop($"Block size: {S(e, "block_size") ?? "none"}"));
            Roots.Add(edgeNode);
        }
    }

    /// <summary>The Experts branch: the concepts of the container's expert map by kind, each with the experts its text uses
    /// most against usual.</summary>
    private static ExplorerNode ExpertsNode(JsonObject e)
    {
        if (S(e, "error") is { } error)
        {
            var bad = new ExplorerNode("🧭 Experts ⚠", NodeKind.Experts, "experts") { Tooltip = "The container's expert map could not be read" };
            bad.Children.Add(Prop($"Could not be read: {error}"));
            return bad;
        }
        var concepts = (e["concepts"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        var node = new ExplorerNode($"🧭 Experts ({concepts.Count} concepts, {S(e, "layers")} layers × {S(e, "experts")})", NodeKind.Experts, "experts")
        {
            Tooltip = "What each routed expert is for, measured on the model itself",
        };
        if (S(e, "note") is { } note)
        {
            node.Children.Add(Prop($"Measured: {note}"));
        }
        node.Children.Add(Prop($"A request's hint: strength {S(e, "strength")}, for the reply's first {S(e, "reply_tokens")} tokens"));
        foreach (var kind in concepts.GroupBy(c => S(c, "kind") ?? "other"))
        {
            var group = new ExplorerNode($"{kind.Key} ({kind.Count()})", NodeKind.Experts, "experts." + kind.Key);
            foreach (var c in kind)
            {
                string name = S(c, "name") ?? "?";
                var aliases = (c["aliases"] as JsonArray ?? []).Select(a => a?.ToString()).ToList();
                var concept = new ExplorerNode(name + (aliases.Count > 0 ? $" (also {string.Join(", ", aliases)})" : ""), NodeKind.ExpertConcept, name)
                {
                    Tooltip = $"The experts text about {name} uses most, against usual (log-odds)",
                };
                foreach (var t in (c["top"] as JsonArray ?? []).OfType<JsonObject>())
                {
                    double ahead = t["ahead"]?.GetValue<double>() ?? 0;
                    string against = ahead < 0 ? $"{-ahead:0.00} behind another concept" : $"{ahead:0.00} ahead of its next concept";
                    concept.Children.Add(new ExplorerNode($"Layer {S(t, "layer")}, expert {S(t, "expert")}: +{t["value"]?.GetValue<double>():0.00}, {against}", NodeKind.Expert, $"{S(t, "layer")}.{S(t, "expert")}"));
                }
                group.Children.Add(concept);
            }
            node.Children.Add(group);
        }
        if (e["groups"] is JsonObject { Count: > 0 } groups)
        {
            var together = new ExplorerNode($"groups ({groups.Count})", NodeKind.Experts, "experts.groups") { Tooltip = "Names that stand for several concepts at once" };
            foreach (var (name, members) in groups)
            {
                together.Children.Add(new ExplorerNode($"{name}: {string.Join(", ", (members as JsonArray ?? []).Select(m => m?.ToString()))}", NodeKind.ExpertConcept, name));
            }
            node.Children.Add(together);
        }
        return node;
    }

    /// <summary>The Adapters branch: what a served model runs now (or will run once loaded), then what the
    /// container itself carries.</summary>
    private ExplorerNode AdaptersNode(JsonObject d)
    {
        var carried = (d["adapters"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        var running = d["running"] as JsonObject;
        // A model given no Entail list runs the ones its container carries.
        bool ownEntail = running is not null && running["entail"] is null;
        var entail = ownEntail ? carried : (running?["entail"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        var lora = (running?["lora"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        int count = running is null ? carried.Count : entail.Count + lora.Count;
        var node = new ExplorerNode($"🧩 Adapters ({count})", NodeKind.Adapters, "adapters")
        {
            Tooltip = Source?.AdapterChangeRefusal ?? (running is null ? "Select Adapters to add one, or select an adapter to remove it" : "Tick an adapter to run it, untick it to stop; right-click to add or remove one"),
            IsExpanded = true,
        };
        if (running is not null)
        {
            bool loaded = running["loaded"]?.GetValue<bool>() == true;
            var group = new ExplorerNode(loaded ? "Running now" : "Will run when loaded", NodeKind.AdapterGroup, "running") { IsExpanded = true };
            if (ownEntail && entail.Count > 0)
            {
                group.Children.Add(Prop("Entail: the container's own (it was given no list of its own)"));
            }
            foreach (var a in entail)
            {
                // The container's own are taken away from the container, not the model: not removable here.
                group.Children.Add(AdapterNode(a, "entail", live: !ownEntail, on: true));
            }
            foreach (var a in lora)
            {
                group.Children.Add(AdapterNode(a, "lora", live: true, on: true));
            }
            if (S(running, "router") is { } router)
            {
                group.Children.Add(Prop($"Router: picks the Entail adapter for each request ({router})"));
            }
            if (S(running, "entail_fixed") is { } ef)
            {
                group.Children.Add(Prop($"Entail adapters fixed while it serves: {ef}"));
            }
            if (S(running, "lora_fixed") is { } lf)
            {
                group.Children.Add(Prop($"LoRAs fixed while it serves: {lf}"));
            }
            if (S(running, "fingerprint") is { } fp)
            {
                group.Children.Add(Prop($"Fingerprint: {fp}"));
            }
            if (group.Children.Count == 0)
            {
                group.Children.Add(Prop("(none)"));
            }
            node.Children.Add(group);
            AddOff(node, d, running);
        }
        var shipped = running is null ? node : new ExplorerNode($"Carried by the container ({carried.Count})", NodeKind.AdapterGroup, "carried");
        foreach (var a in carried)
        {
            shipped.Children.Add(AdapterNode(a, S(a, "kind") ?? "entail", live: running is null));
        }
        if (carried.Count == 0)
        {
            shipped.Children.Add(Prop(running is null ? "(none — select Adapters to add one)" : "(none)"));
        }
        if (running is not null)
        {
            node.Children.Add(shipped);
        }
        // A container's own files: what servers gave its models. Switched on the model, not in the files.
        var given = (d["given"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        foreach (var model in given.GroupBy(a => S(a, "model") ?? "?"))
        {
            var group = new ExplorerNode($"Given to {model.Key} by a server ({model.Count()})", NodeKind.AdapterGroup, "given." + model.Key)
            {
                Tooltip = "Open the model from its server to switch these on and off",
                IsExpanded = true,
            };
            foreach (var a in model)
            {
                string state = a["on"] is JsonValue v && v.TryGetValue<bool>(out bool on) ? on ? " · on" : " · off" : "";
                group.Children.Add(AdapterNode(a, S(a, "kind") ?? "entail", live: false, note: state));
            }
            node.Children.Add(group);
        }
        return node;
    }

    /// <summary>What a served model has and does not run: adapters switched off or never switched on, those build runs made
    /// that it was not given, and its dynamic adapters (on and off).</summary>
    private static void AddOff(ExplorerNode node, JsonObject d, JsonObject running)
    {
        var inactive = (running["inactive"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        var built = (d["built"] as JsonArray ?? []).OfType<JsonObject>().ToList();
        var off = new ExplorerNode($"Not running ({inactive.Count + built.Count})", NodeKind.AdapterGroup, "inactive") { IsExpanded = true };
        foreach (var a in inactive)
        {
            string origin = S(a, "origin") switch { "built_in" => " · in the container", "path" => " · a folder of the server's", _ => "" };
            off.Children.Add(AdapterNode(a, S(a, "kind") ?? "entail", live: S(a, "origin") != "built_in", on: false, note: origin));
        }
        foreach (var r in built)
        {
            string kind = S(r, "kind") ?? "entail", name = S(r, "name") ?? "?";
            bool changed = S(r, "over_fingerprint") is { } then && S(running, "fingerprint") is { } now && then != now;
            var n = new ExplorerNode($"{Kind(kind)}: {name} · built, not added", NodeKind.Adapter, name)
            {
                AdapterKind = kind,
                Switch = new AdapterSwitch(name, kind, FromRun: true),
                Tooltip = "An adapter build run made it over this model. Switching it on adds it to the model." +
                          (changed ? " The model runs other adapters or weights now than when it was built." : ""),
            };
            if (S(r, "finished") is { } at)
            {
                n.Children.Add(Prop($"Built: {at}"));
            }
            if (changed)
            {
                n.Children.Add(Prop("The model or its adapters have changed since it was built"));
            }
            off.Children.Add(n);
        }
        if (off.Children.Count == 0)
        {
            off.Children.Add(Prop("(none)"));
        }
        node.Children.Add(off);

        if (d["dynamic"] is not JsonObject dynamic)
        {
            return;   // an older server
        }
        var nodes = new List<ExplorerNode>();
        foreach (var p in (dynamic["prefixes"] as JsonArray ?? []).OfType<JsonObject>())
        {
            string hash = S(p, "hash") ?? "?";
            string? active = S(p["active"], "version");
            foreach (var v in (p["versions"] as JsonArray ?? []).OfType<JsonObject>())
            {
                string version = S(v, "version") ?? "?", state = S(v, "state") ?? "?";
                bool on = version == active;
                // A rejected version is served only when it was baked to be kept all the same.
                bool can = on || state is "ready" or "previous" || (state == "rejected" && v["forced"] is JsonValue f && f.TryGetValue<bool>(out bool forced) && forced);
                string? failed = on ? S(p["active"], "error") : null;
                var n = new ExplorerNode($"Dynamic: {ServerModelSource.Short(hash)} {version} · {(on ? "served" : state)}{(failed is null ? "" : " ⚠")}", NodeKind.Adapter, $"{hash} {version}")
                {
                    AdapterKind = "dynamic",
                    IsOn = on,
                    Switch = can ? new AdapterSwitch(hash, "dynamic", Version: version) : null,
                    Tooltip = "Learned by the server for one prompt prefix (a system prompt with its tools, known by its hash)",
                };
                n.Children.Add(Prop($"Prefix: {hash}" + (S(p, "seen") is { } seen ? $" (seen {seen} times)" : "")));
                if (S(v, "at") is { } at)
                {
                    n.Children.Add(Prop($"Made: {at}"));
                }
                if (S(v, "reason") is { Length: > 0 } reason)
                {
                    n.Children.Add(Prop($"Reason: {reason}"));
                }
                if (on && S(p["active"], "saved_tokens") is { } saved)
                {
                    n.Children.Add(Prop($"Prompt tokens saved a request: {saved}"));
                }
                if (failed is not null)
                {
                    n.Children.Add(Prop($"Not loaded: {failed}"));
                }
                nodes.Add(n);
            }
        }
        var learned = new ExplorerNode($"Dynamic, learned while serving ({nodes.Count})", NodeKind.AdapterGroup, "dynamic") { IsExpanded = true };
        nodes.ForEach(learned.Children.Add);
        if (S(dynamic, "serving_refusal") is { } refusal)
        {
            learned.Children.Add(Prop($"Not served now: {refusal}"));
        }
        else if (nodes.Count == 0)
        {
            learned.Children.Add(Prop("(none)"));
        }
        node.Children.Add(learned);
    }

    private static string Kind(string kind) => kind switch { "lora" => "LoRA", "dynamic" => "Dynamic", _ => "Entail" };

    /// <param name="on">Whether the model runs it, where it can be switched; null where it cannot.</param>
    private static ExplorerNode AdapterNode(JsonObject a, string kind, bool live, bool? on = null, string note = "")
    {
        string name = S(a, "name") ?? "?";
        string size = a["bytes"] is JsonValue bv && bv.TryGetValue<long>(out long bytes) ? " · " + Format.Bytes(bytes) : "";
        string weight = kind == "lora" && S(a, "weight") is { } w ? $" ×{w}" : "";
        bool mismatch = a["tokenizer_matches"] is JsonValue tm && tm.TryGetValue<bool>(out bool matches) && !matches;
        string flag = a["missing"] is not null ? " ⚠ folder missing" : mismatch ? " ⚠ other tokenizer" : a["error"] is not null ? " ⚠" : "";
        var node = new ExplorerNode($"{Kind(kind)}: {name}{weight}{size}{note}{flag}", NodeKind.Adapter, name)
        {
            AdapterKind = kind,
            CanRemove = live,
            IsOn = on == true,
            Switch = on is null ? null : new AdapterSwitch(name, kind),
            Tooltip = S(a, "path"),
        };
        if (S(a, "program") is { } program)
        {
            node.Children.Add(Prop($"Program: {program}"));
        }
        if (S(a, "form") is { } form)
        {
            node.Children.Add(Prop($"Form: {form}"));
        }
        if (S(a, "rows") is { } rows)
        {
            node.Children.Add(Prop($"Rows read: {rows}"));
        }
        if (a["outputs"] is JsonArray outputs && outputs.Count > 0)
        {
            node.Children.Add(Prop($"Outputs: {string.Join(", ", outputs.Select(o => o?.ToString()))}"));
        }
        if (S(a, "tokenizer") is { } tok)
        {
            node.Children.Add(Prop($"Tokenizer: {tok}…" + (a["tokenizer_matches"] is JsonValue m && m.TryGetValue<bool>(out bool ok) ? ok ? " (matches the model's)" : " (NOT the model's tokenizer)" : "")));
        }
        if (a["config"] is JsonObject config)
        {
            foreach (string key in new[] { "format", "r", "rank", "lora_alpha", "alpha", "target_modules", "base_model_name_or_path" })
            {
                if (config[key] is { } value)
                {
                    node.Children.Add(Prop($"{key}: {(value is JsonArray arr ? string.Join(", ", arr.Select(x => x?.ToString())) : value.ToString())}"));
                }
            }
        }
        if (S(a, "sha256") is { } sha)
        {
            node.Children.Add(Prop($"SHA-256: {sha}"));
        }
        if (a["revision"] is JsonObject revision)
        {
            node.Children.Add(Prop($"Revision: {revision.ToJsonString()}"));
        }
        if (S(a, "error") is { } error)
        {
            node.Children.Add(Prop($"Could not be read: {error}"));
        }
        if (S(a, "path") is { } path)
        {
            node.Children.Add(Prop($"Folder: {path}"));
        }
        if (a["files"] is JsonArray files && files.Count > 0)
        {
            var filesNode = new ExplorerNode($"Files ({files.Count})", NodeKind.Property, "");
            foreach (var f in files.OfType<JsonObject>())
            {
                filesNode.Children.Add(Prop($"{S(f, "path")} · {(f["bytes"] is JsonValue fb && fb.TryGetValue<long>(out long n) ? Format.Bytes(n) : "?")}"));
            }
            node.Children.Add(filesNode);
        }
        return node;
    }

    /// <summary>An object's tensors (name, dtype, shape), from the source.</summary>
    public async Task<IReadOnlyList<TensorEntry>> ListTensorsAsync(string objectId, CancellationToken cancel = default) =>
        Source is null ? [] : Entries(await Source.TensorsAsync(objectId, cancel));

    /// <summary>A window of a tensor's values, from the source.</summary>
    public async Task<TensorData> ReadTensorAsync(string objectId, string tensorName, CancellationToken cancel = default) =>
        TensorData.FromJson(await (Source ?? throw new InvalidOperationException("no container is open")).TensorAsync(objectId, tensorName, cancel));

    /// <summary>A tensor's values for display (a container on this machine). Null if it can't be resolved.</summary>
    public TensorData? ReadTensor(string objectId, string tensorName)
    {
        if (Source?.LocalPath is not { } path)
        {
            return null;
        }
        try
        {
            return TensorData.FromJson(ContainerDescription.Tensor(path, objectId, tensorName));
        }
        catch
        {
            return null;
        }
    }

    /// <summary>An object's tensor names (a container on this machine).</summary>
    public IReadOnlyList<string> ListTensors(string objectId)
    {
        if (Source?.LocalPath is not { } path)
        {
            return [];
        }
        try
        {
            return Entries(ContainerDescription.Tensors(path, objectId)).Select(t => t.Name).ToList();
        }
        catch
        {
            return [];
        }
    }

    private static List<TensorEntry> Entries(JsonArray tensors) => tensors.OfType<JsonObject>().Select(t => new TensorEntry(
        S(t, "name") ?? "", S(t, "dtype") ?? "",
        (t["shape"] as JsonArray ?? []).Select(x => x?.GetValue<long>() ?? 0).ToArray(),
        t["bytes"]?.GetValue<long>() ?? 0)).ToList();

    // ── INotifyPropertyChanged ──────────────────────────────────────────

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
}

/// <summary>A tensor as its segment lists it.</summary>
public sealed record TensorEntry(string Name, string Dtype, long[] Shape, long Bytes)
{
    public string Label => $"{Name}  [{string.Join("×", Shape)}] {Dtype}";
}

/// <summary>A window of a tensor's values: <see cref="Shape"/> is the window's, <see cref="FullShape"/> the tensor's.</summary>
public sealed record TensorData(string ObjectId, string TensorName, Dtype Dtype, long[] Shape, float[] Values)
{
    public long[] FullShape { get; init; } = Shape;

    /// <summary>Statistics over the whole tensor, and how much of it the window shows.</summary>
    public string? Note { get; init; }

    public static TensorData FromJson(JsonObject o)
    {
        long[] Longs(string key) => (o[key] as JsonArray ?? []).Select(x => x?.GetValue<long>() ?? 0).ToArray();
        var window = Longs("window");
        var full = Longs("shape");
        var values = (o["values"] as JsonArray ?? []).Select(v => v is null ? float.NaN : v.GetValue<float>()).ToArray();
        string label = o["dtype"]?.GetValue<string>() ?? "F32";
        Dtype dtype;
        try
        {
            dtype = DtypeExtensions.FromLabel(label);
        }
        catch
        {
            dtype = Dtype.F32;
        }
        string? note = null;
        if (o["stats"] is JsonObject s)
        {
            note = $"min {s["min"]} · max {s["max"]} · mean {Num(s["mean"])} · std {Num(s["std"])}" +
                   (s["non_finite"]?.GetValue<long>() is > 0 and var nf ? $" · {nf} non-finite" : "");
        }
        if (!window.SequenceEqual(full))
        {
            note = $"showing [{string.Join(" × ", window)}] of [{string.Join(" × ", full)}]" + (note is null ? "" : " · " + note);
        }
        return new TensorData(o["object"]?.GetValue<string>() ?? "", o["name"]?.GetValue<string>() ?? "", dtype,
            window.Length > 0 ? window : full, values) { FullShape = full, Note = note };
    }

    private static string Num(JsonNode? n) => n is JsonValue v && v.TryGetValue<double>(out double d) ? d.ToString("G5") : "–";
}

public enum NodeKind
{
    Index, Component, Layer, Object, Edge, Property, Adapters, AdapterGroup, Adapter, Experts, ExpertConcept, Expert,
}

public sealed class ExplorerNode : INotifyPropertyChanged
{
    private bool _isExpanded;

    public string Label { get; set; }
    public NodeKind Kind { get; set; }
    public string Id { get; set; }
    public string? Tooltip { get; set; }
    public ObservableCollection<ExplorerNode> Children { get; } = new();

    /// <summary>An adapter's kind: entail or lora.</summary>
    public string? AdapterKind { get; init; }

    /// <summary>Whether this adapter can be taken away here (one a served model runs, or one a container on this
    /// machine carries; not a served model's container's own).</summary>
    public bool CanRemove { get; init; }

    /// <summary>What switching this adapter on or off changes; null when it is not one that is switched here.</summary>
    public AdapterSwitch? Switch { get; init; }

    public bool CanSwitch => Switch is not null;

    /// <summary>Whether the model runs it now (or will when it is loaded).</summary>
    public bool IsOn { get; init; }

    public bool IsExpanded
    {
        get => _isExpanded;
        set
        {
            if (_isExpanded != value)
            {
                _isExpanded = value;
                PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(IsExpanded)));
            }
        }
    }

    public ExplorerNode(string label, NodeKind kind, string id)
    {
        Label = label;
        Kind = kind;
        Id = id;
    }

    public event PropertyChangedEventHandler? PropertyChanged;
}
