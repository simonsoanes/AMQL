using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>
/// A new routed expert, named, one per routed layer of a model (docs/expert-training.md, "Adding an expert"): an
/// <c>amql-expert-v1</c> adapter, or the same merged into a new version of the container (<see cref="NewExpert"/>).
/// Each layer's expert starts as a copy of a source expert of that layer (the strongest of a concept of the expert map,
/// or one named), byte for byte in its stored form, with the source's row of the router and its per-expert scale and
/// selection bias where the layer has them. So the new expert routes as its source does until it is trained.
/// </summary>
public sealed class ExpertAdapter
{
    public const string Format = "amql-expert-v1";
    public const string ConfigFile = "adapter_config.json";
    public const string TensorsFile = "adapter_model.safetensors";

    /// <summary>A tensor of one layer's new expert: <see cref="Template"/> is its name in the layer's stack with the
    /// expert's index written <c>#</c> (<c>3.mlp.experts.#.gate_proj.weight</c>); routing tensors are named
    /// <see cref="RouterRow"/>, <see cref="ScaleEntry"/> and <see cref="BiasEntry"/>.</summary>
    public sealed record Piece(string Template, string Dtype, long[] Shape, byte[] Bytes);

    public sealed record Layer(int Index, int Source, IReadOnlyList<Piece> Pieces);

    public const string RouterRow = "@router";
    public const string ScaleEntry = "@expert_scale";
    public const string BiasEntry = "@selection_bias";

    public required string Name { get; init; }

    /// <summary>The concept of the expert map the sources were chosen by; null when they were named.</summary>
    public string? Concept { get; init; }

    /// <summary>The experts of each routed layer of the model it was made from.</summary>
    public required int BaseExperts { get; init; }

    public required int Hidden { get; init; }
    public required int ModelLayers { get; init; }
    public required IReadOnlyList<Layer> Layers { get; init; }

    /// <summary>The value the new expert's own concept of the expert map takes in each layer (the source's value for
    /// <see cref="Concept"/>, at least 1); null when the adapter was made without a map.</summary>
    public IReadOnlyDictionary<int, float>? MapValues { get; init; }

    public void Save(string dir)
    {
        if (Directory.Exists(dir) && Directory.EnumerateFileSystemEntries(dir).Any())
            throw new MergeException($"expert adapter: '{dir}' exists and is not empty");
        Directory.CreateDirectory(dir);
        var payloads = new List<TensorPayload>();
        var layers = new JsonArray();
        foreach (var l in Layers)
        {
            var pieces = new JsonArray();
            foreach (var p in l.Pieces)
            {
                string key = $"{l.Index}/{p.Template}";
                // Stored as their bytes: the container's forms (4-bit blocks, scales) are kept exactly, whatever they are.
                payloads.Add(new TensorPayload { Name = key, Dtype = Dtype.U8, Shape = [p.Bytes.LongLength], Data = p.Bytes });
                pieces.Add(new JsonObject
                {
                    ["template"] = p.Template, ["tensor"] = key, ["dtype"] = p.Dtype,
                    ["shape"] = new JsonArray(p.Shape.Select(s => (JsonNode)s).ToArray()),
                });
            }
            layers.Add(new JsonObject { ["layer"] = l.Index, ["source"] = l.Source, ["pieces"] = pieces });
        }
        SafetensorsWriter.Write(Path.Combine(dir, TensorsFile), payloads, new Dictionary<string, string> { ["format"] = Format });
        var config = new JsonObject
        {
            ["format"] = Format, ["name"] = Name, ["concept"] = Concept,
            ["base"] = new JsonObject { ["experts"] = BaseExperts, ["hidden"] = Hidden, ["layers"] = ModelLayers },
            ["layers"] = layers,
            ["map_values"] = MapValues is null ? null
                : new JsonObject(MapValues.Select(kv => KeyValuePair.Create(kv.Key.ToString(CultureInfo.InvariantCulture), (JsonNode?)kv.Value))),
        };
        File.WriteAllText(Path.Combine(dir, ConfigFile), config.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>Whether <paramref name="dir"/> holds an expert adapter (its config names this format).</summary>
    public static bool IsOne(string dir)
    {
        string path = Path.Combine(dir, ConfigFile);
        if (!File.Exists(path)) return false;
        try
        {
            return (string?)JsonNode.Parse(File.ReadAllText(path))?["format"] == Format;
        }
        catch (System.Text.Json.JsonException)
        {
            return false;
        }
    }

    public static ExpertAdapter Load(string dir)
    {
        string configPath = Path.Combine(dir, ConfigFile), tensorsPath = Path.Combine(dir, TensorsFile);
        if (!File.Exists(configPath) || !File.Exists(tensorsPath))
            throw new MergeException($"expert adapter: '{dir}' holds no {ConfigFile} + {TensorsFile}");
        var config = JsonNode.Parse(File.ReadAllText(configPath))!.AsObject();
        if ((string?)config["format"] != Format)
            throw new MergeException($"expert adapter: '{dir}' is not an {Format} adapter");
        using var file = SafetensorsFile.Open(tensorsPath);
        var layers = new List<Layer>();
        foreach (var l in config["layers"]!.AsArray())
        {
            var pieces = l!["pieces"]!.AsArray().Select(p => new Piece((string)p!["template"]!, (string)p["dtype"]!,
                p["shape"]!.AsArray().Select(s => (long)s!).ToArray(), file.ReadBytes((string)p["tensor"]!))).ToList();
            layers.Add(new Layer((int)l["layer"]!, (int)l["source"]!, pieces));
        }
        var b = config["base"]!;
        return new ExpertAdapter
        {
            Name = (string?)config["name"] ?? throw new MergeException($"expert adapter: '{dir}' records no name"),
            Concept = (string?)config["concept"],
            BaseExperts = (int)b["experts"]!, Hidden = (int)b["hidden"]!, ModelLayers = (int)b["layers"]!,
            Layers = layers,
            MapValues = config["map_values"] is JsonObject mv
                ? mv.ToDictionary(kv => int.Parse(kv.Key, CultureInfo.InvariantCulture), kv => (float)kv.Value!)
                : null,
        };
    }
}

/// <summary>What <see cref="NewExpert.Merge"/> wrote.</summary>
public sealed record NewExpertReport(string Container, IReadOnlyList<(string Name, int Index)> Experts, int ExpertsNow,
    IReadOnlyList<string> Segments, bool MapUpdated, IReadOnlyList<string> Notes);

/// <summary>
/// Makes new named experts (<see cref="ExpertAdapter"/>) and merges them into a container as experts of every routed layer
/// (docs/expert-training.md, "Adding an expert"). A model has one expert count for all its routed layers, so a new expert is
/// added to each of them; its index is the old count (the next one the count after that), and the router, the per-expert
/// scales and selection biases gain its row. Routed layers whose experts are stored apart only (one tensor each), with
/// routing tensors stored plainly (F32, BF16 or F16).
/// </summary>
public static class NewExpert
{
    /// <summary>The key of <c>index.json</c> that lists the experts merged into a container, oldest first.</summary>
    public const string RecordKey = "experts_added";

    /// <summary>The routed layers of the plan, refusing what this is not built for.</summary>
    public static IReadOnlyList<(int Layer, RoutedFfnOp Routed)> RoutedLayers(ComponentOpPlan plan)
    {
        var layers = new List<(int, RoutedFfnOp)>();
        int? experts = null;
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            if (plan.Layers[l].Ffn?.Routed is not { } r) continue;
            if (r.Packed is not null)
                throw new MergeException($"layer {l} packs its experts into one stack: a new expert is built for experts stored apart (one tensor each), not yet for packed stacks");
            if (r.StackOnly || r.FirstExpert != 0)
                throw new MergeException($"layer {l} holds a tensor-parallel share of its experts: add experts to the whole model");
            if (experts is { } n && n != r.NumExperts)
                throw new MergeException($"layer {l} has {r.NumExperts} experts, an earlier layer {n}: one count for every routed layer is expected");
            experts = r.NumExperts;
            layers.Add((l, r));
        }
        if (layers.Count == 0)
            throw new MergeException("the model has no routed experts");
        return layers;
    }

    /// <summary>
    /// The source expert of each routed layer: the one <paramref name="concept"/> (a concept, alias or group of the map) uses
    /// most in that layer, then any named in <paramref name="fromExperts"/> (<c>layer:expert</c>, comma-separated) in its place.
    /// Every routed layer needs one.
    /// </summary>
    public static IReadOnlyDictionary<int, int> Sources(ComponentOpPlan plan, ExpertMap? map, string? concept, IEnumerable<string> fromExperts)
    {
        var routed = RoutedLayers(plan);
        int n = routed[0].Routed.NumExperts;
        var sources = new Dictionary<int, int>();
        if (concept is not null)
        {
            if (map is null)
                throw new MergeException($"'{concept}': the container has no expert map (experts/map.json); name the sources as layer:expert instead");
            if (map.Layers != plan.Layers.Count || map.Experts != n)
                throw new MergeException($"the expert map is {map.Layers} layers × {map.Experts} experts, the model {plan.Layers.Count} × {n}: it was measured on another model");
            var values = map.ValuesNamed(concept) ?? throw new MergeException($"'{concept}' is not a concept, alias or group of the expert map");
            // The ranking --train-experts uses (ExpertMapDescription.StrongestOf): a layer's first is its strongest; a layer where
            // the concept uses no expert more than usual takes its highest value.
            var ranked = ExpertMapDescription.StrongestOf(map, concept, int.MaxValue);
            foreach (var (l, _) in routed)
            {
                int best = ranked.FirstOrDefault(r => r.Layer == l) is { Value: > 0 } first ? first.Expert : -1;
                if (best < 0)
                {
                    best = 0;
                    for (int e = 1; e < n; e++)
                        if (values[l * n + e] > values[l * n + best]) best = e;
                }
                sources[l] = best;
            }
        }
        foreach (string item in fromExperts.SelectMany(s => s.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)))
        {
            int colon = item.IndexOf(':');
            if (colon <= 0 || !int.TryParse(item[..colon], NumberStyles.None, CultureInfo.InvariantCulture, out int l) ||
                !int.TryParse(item[(colon + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out int e))
                throw new MergeException($"'{item}': a source expert is layer:expert");
            if (!routed.Any(r => r.Layer == l))
                throw new MergeException($"'{item}': layer {l} has no routed experts");
            if (e >= n)
                throw new MergeException($"'{item}': layer {l} has {n} experts (0 to {n - 1})");
            sources[l] = e;
        }
        if (routed.FirstOrDefault(r => !sources.ContainsKey(r.Layer)) is { Routed: not null } missing)
            throw new MergeException($"routed layer {missing.Layer} has no source expert: name a concept of the expert map, or list every routed layer as layer:expert");
        return sources;
    }

    /// <summary>A new expert named <paramref name="name"/>, each layer's a copy of its source (<see cref="Sources"/>).</summary>
    public static ExpertAdapter Make(string containerDir, string name, string? concept, IEnumerable<string> fromExperts, string component = "target")
    {
        CheckName(name);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, component, store);
        var map = ExpertMap.Of(containerDir);
        var sources = Sources(plan, map, concept, fromExperts);
        if (map is not null && map.Find(name).Count > 0)
            throw new MergeException($"'{name}' is already a concept, alias or group of the expert map: name the expert otherwise");
        var routed = RoutedLayers(plan);
        int n = routed[0].Routed.NumExperts;
        var segments = new Dictionary<string, SegmentFile>(StringComparer.Ordinal);
        try
        {
            SegmentFile Segment(string objectId)
            {
                string rep = container.CanonicalRepresentationId(objectId);
                if (!segments.TryGetValue(rep, out var s))
                    segments[rep] = s = SegmentFile.Open(Path.Combine(containerDir, container.Index.Representations[rep].Segment));
                return s;
            }
            var layers = new List<ExpertAdapter.Layer>();
            var mapValues = new Dictionary<int, float>();
            var conceptValues = concept is null ? null : map?.ValuesNamed(concept);
            foreach (var (l, r) in routed)
            {
                int s = sources[l];
                var stack = Segment(r.Router.ObjectId);
                var pieces = ExpertTensors(stack, r, s).Select(t => new ExpertAdapter.Piece(t.Template, t.Tensor.Dtype, t.Tensor.Shape,
                    stack.ReadBytes(t.Tensor.Name, SegmentRead.Once))).ToList();
                pieces.Add(RowOf(Segment(r.Router.ObjectId), r.Router, s, n, r.HiddenSize, ExpertAdapter.RouterRow));
                if (r.ExpertScale is { } scale) pieces.Add(RowOf(Segment(scale.ObjectId), scale, s, n, 1, ExpertAdapter.ScaleEntry));
                if (r.SelectionBias is { } bias) pieces.Add(RowOf(Segment(bias.ObjectId), bias, s, n, 1, ExpertAdapter.BiasEntry));
                layers.Add(new ExpertAdapter.Layer(l, s, pieces));
                if (map is not null)
                    mapValues[l] = Math.Clamp(conceptValues?[l * n + s] ?? 1f, 1f, ExpertMap.MostValue);
            }
            return new ExpertAdapter
            {
                Name = name, Concept = concept, BaseExperts = n, Hidden = plan.HiddenSize, ModelLayers = plan.Layers.Count,
                Layers = layers, MapValues = map is null ? null : mapValues,
            };
        }
        finally
        {
            foreach (var s in segments.Values) s.Dispose();
        }
    }

    /// <summary>
    /// Writes a new version of the container at <paramref name="outDir"/> with <paramref name="adapters"/> as experts
    /// <c>n</c>, <c>n+1</c>, … of every routed layer, where <c>n</c> is its count now; each adapter must have been made from a
    /// model of this shape. Every tensor not touched keeps its bytes; files are copied; the expert map, when the container has
    /// one, gains a column per expert (its source's values) and a concept per expert (named as it is); <c>index.json</c> records
    /// each in <see cref="RecordKey"/>. Written beside its final folder and moved there when whole.
    /// </summary>
    public static NewExpertReport Merge(string containerDir, IReadOnlyList<ExpertAdapter> adapters, string outDir, string component = "target",
        CancellationToken cancel = default)
    {
        containerDir = Path.GetFullPath(containerDir);
        outDir = Path.GetFullPath(outDir);
        if (adapters.Count == 0)
            throw new MergeException("expert merge: name at least one expert adapter");
        if (Directory.Exists(outDir) || File.Exists(outDir))
            throw new MergeException($"expert merge: '{outDir}' already exists");
        if ((outDir + Path.DirectorySeparatorChar).StartsWith(containerDir + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new MergeException($"expert merge: '{outDir}' is inside the container");
        if (adapters.GroupBy(a => a.Name, StringComparer.OrdinalIgnoreCase).FirstOrDefault(g => g.Count() > 1) is { } twice)
            throw new MergeException($"expert merge: '{twice.Key}' is named twice");
        foreach (var a in adapters) CheckName(a.Name);

        string temporary = outDir + ".merging";
        if (Directory.Exists(temporary))
            Directory.Delete(temporary, recursive: true);
        var notes = new List<string>();
        try
        {
            int n, k = adapters.Count;
            var rewritten = new List<string>();
            bool mapUpdated = false;
            using (var container = Vindex3Container.Open(containerDir))
            using (var store = container.CreateOperandStore())
            {
                var plan = Planner.Plan(container, component, store);
                var routed = RoutedLayers(plan);
                n = routed[0].Routed.NumExperts;
                var map = ExpertMap.Of(containerDir);
                if (map is not null && (map.Layers != plan.Layers.Count || map.Experts != n))
                    throw new MergeException($"expert merge: the container's expert map is {map.Layers} × {map.Experts}, the model {plan.Layers.Count} × {n}");
                foreach (var a in adapters)
                {
                    if (a.BaseExperts != n || a.Hidden != plan.HiddenSize || a.ModelLayers != plan.Layers.Count)
                        throw new MergeException($"expert merge: '{a.Name}' was made from a model of {a.ModelLayers} layers, {a.BaseExperts} experts, hidden {a.Hidden}; " +
                                                 $"this one has {plan.Layers.Count}, {n}, {plan.HiddenSize}");
                    if (map?.Find(a.Name).Count > 0)
                        throw new MergeException($"expert merge: '{a.Name}' is already a concept, alias or group of the expert map");
                    var covered = a.Layers.Select(l => l.Index).Order().ToList();
                    if (!covered.SequenceEqual(routed.Select(r => r.Layer)))
                        throw new MergeException($"expert merge: '{a.Name}' covers layers {string.Join(",", covered)}, the model routes in {string.Join(",", routed.Select(r => r.Layer))}");
                }

                // Per segment: tensors replaced (the routing tensors, a row longer for each expert) and added (the experts).
                var replaced = new Dictionary<string, Dictionary<string, NamedTensorData>>(StringComparer.Ordinal);
                var added = new Dictionary<string, List<NamedTensorData>>(StringComparer.Ordinal);
                var segments = new Dictionary<string, SegmentFile>(StringComparer.Ordinal);
                try
                {
                    SegmentFile Segment(string rep)
                    {
                        if (!segments.TryGetValue(rep, out var s))
                            segments[rep] = s = SegmentFile.Open(Path.Combine(containerDir, container.Index.Representations[rep].Segment));
                        return s;
                    }
                    string RepOf(string objectId)
                    {
                        var obj = container.Graph!.Object(objectId);
                        if (obj.Representations.Count != 1)
                            throw new MergeException($"expert merge: '{objectId}' is held in {obj.Representations.Count} representations; adding to one would leave the others stale");
                        return container.CanonicalRepresentationId(objectId);
                    }
                    foreach (var (l, r) in routed)
                    {
                        cancel.ThrowIfCancellationRequested();
                        string stackRep = RepOf(r.Router.ObjectId);
                        var stack = Segment(stackRep);
                        var siblings = ExpertTensors(stack, r, 0).ToDictionary(t => t.Template, t => t.Tensor, StringComparer.Ordinal);
                        var list = added.TryGetValue(stackRep, out var had) ? had : added[stackRep] = [];
                        for (int i = 0; i < k; i++)
                        {
                            var layer = adapters[i].Layers.Single(x => x.Index == l);
                            var experts = layer.Pieces.Where(p => !p.Template.StartsWith('@')).ToList();
                            var names = experts.Select(p => p.Template).ToHashSet(StringComparer.Ordinal);
                            if (!names.SetEquals(siblings.Keys))
                                throw new MergeException($"expert merge: '{adapters[i].Name}' layer {l} holds {string.Join(", ", names.Order())}; " +
                                                         $"the layer's experts are {string.Join(", ", siblings.Keys.Order())}");
                            foreach (var p in experts)
                            {
                                var like = siblings[p.Template];
                                if (p.Dtype != like.Dtype || !p.Shape.SequenceEqual(like.Shape) || p.Bytes.LongLength != like.Len)
                                    throw new MergeException($"expert merge: '{adapters[i].Name}' layer {l} {p.Template} is {p.Dtype} [{string.Join(",", p.Shape)}], " +
                                                             $"the layer's experts {like.Dtype} [{string.Join(",", like.Shape)}]");
                                list.Add(new NamedTensorData
                                {
                                    Name = p.Template.Replace("#", (n + i).ToString(CultureInfo.InvariantCulture)),
                                    Dtype = DtypeExtensions.FromLabel(p.Dtype), Shape = p.Shape, Data = p.Bytes,
                                });
                            }
                        }
                        Widen(r.Router, ExpertAdapter.RouterRow, r.HiddenSize);
                        if (r.ExpertScale is { } scale) Widen(scale, ExpertAdapter.ScaleEntry, 1);
                        if (r.SelectionBias is { } bias) Widen(bias, ExpertAdapter.BiasEntry, 1);

                        void Widen(OperandRef what, string entry, int width)
                        {
                            string rep = RepOf(what.ObjectId);
                            var seg = Segment(rep);
                            var t = seg.Header.Tensors.Single(x => x.Name == what.TensorName);
                            int size = PlainSize(t.Dtype, what);
                            if (t.Shape[0] != n || t.Len != (long)n * width * size)
                                throw new MergeException($"expert merge: layer {l}'s {what.TensorName} is [{string.Join(",", t.Shape)}], not {n} rows of {width}");
                            var bytes = new byte[(long)(n + k) * width * size];
                            seg.ReadBytes(t.Name, SegmentRead.Once).CopyTo(bytes, 0);
                            for (int i = 0; i < k; i++)
                            {
                                var row = adapters[i].Layers.Single(x => x.Index == l).Pieces.SingleOrDefault(p => p.Template == entry)
                                    ?? throw new MergeException($"expert merge: '{adapters[i].Name}' layer {l} has no {entry} row, which this layer needs");
                                if (row.Dtype != t.Dtype || row.Bytes.Length != width * size)
                                    throw new MergeException($"expert merge: '{adapters[i].Name}' layer {l} {entry} is {row.Dtype} of {row.Bytes.Length} bytes, the layer's {t.Dtype} rows {width * size}");
                                row.Bytes.CopyTo(bytes, (long)(n + i) * width * size);
                            }
                            var shape = (long[])t.Shape.Clone();
                            shape[0] = n + k;
                            if (!replaced.TryGetValue(rep, out var on)) replaced[rep] = on = new(StringComparer.Ordinal);
                            on[t.Name] = new NamedTensorData { Name = t.Name, Dtype = DtypeExtensions.FromLabel(t.Dtype), Shape = shape, Data = bytes };
                        }
                    }

                    // Every file but the segments rewritten, the index, the graph and the expert map, copied as it is.
                    var reps = replaced.Keys.Concat(added.Keys).Distinct().ToList();
                    var skip = reps.Select(r => container.Index.Representations[r].Segment.Replace('\\', '/')).ToHashSet(StringComparer.Ordinal);
                    string graphName = (container.Index.SystemGraph ?? "system_graph.json").Replace('\\', '/');
                    skip.UnionWith(["index.json", graphName, "experts/map.json", "experts/map.bin"]);
                    foreach (var file in ContainerState.ModelFiles(containerDir))
                    {
                        cancel.ThrowIfCancellationRequested();
                        string relative = Path.GetRelativePath(containerDir, file).Replace('\\', '/');
                        if (skip.Contains(relative)) continue;
                        string to = Path.Combine(temporary, relative);
                        Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                        File.Copy(file, to);
                    }

                    var index = JsonNode.Parse(File.ReadAllText(Path.Combine(containerDir, "index.json")))!.AsObject();
                    foreach (var rep in reps)
                    {
                        cancel.ThrowIfCancellationRequested();
                        var entry = container.Index.Representations[rep];
                        var old = Segment(rep);
                        var swap = replaced.GetValueOrDefault(rep);
                        var named = old.Header.Tensors.Select(t => swap?.GetValueOrDefault(t.Name) ?? new NamedTensorData
                        {
                            Name = t.Name, Dtype = DtypeExtensions.FromLabel(t.Dtype), Shape = t.Shape, SourceLength = t.Len,
                            Source = (offset, count) => old.ReadBytes(t.Name, offset, count, SegmentRead.Once),
                        }).Concat(added.GetValueOrDefault(rep) ?? []).ToList();
                        string to = Path.Combine(temporary, entry.Segment);
                        Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                        var result = SegmentWriter.Write(to, old.Header.Representation, named);
                        var node = index["representations"]![rep]!.AsObject();
                        node["tensor_count"] = named.Count;
                        node["payload_bytes"] = result.PayloadBytes;
                        node["payload_sha256"] = result.PayloadSha256Hex;
                        node["segment_sha256"] = result.SegmentSha256Hex;
                        rewritten.Add(entry.Segment);
                    }

                    // The graph: the component's expert count.
                    var graph = JsonNode.Parse(File.ReadAllText(Path.Combine(containerDir, graphName)))!.AsObject();
                    var moe = graph["components"]!.AsArray().FirstOrDefault(c => (string?)c!["id"] == component)?["execution"]?["ffn"]?["moe"]?.AsObject()
                        ?? throw new MergeException($"expert merge: the graph's component '{component}' records no execution.ffn.moe");
                    if ((int?)moe["experts"] != n)
                        throw new MergeException($"expert merge: the graph records {(int?)moe["experts"]} experts for '{component}', the plan {n}");
                    moe["experts"] = n + k;
                    File.WriteAllText(Path.Combine(temporary, graphName), graph.ToJsonString());

                    var all = index[RecordKey] as JsonArray ?? new JsonArray();
                    for (int i = 0; i < k; i++)
                    {
                        var a = adapters[i];
                        all.Add(new JsonObject
                        {
                            ["name"] = a.Name, ["index"] = n + i, ["concept"] = a.Concept, ["component"] = component,
                            ["sources"] = new JsonObject(a.Layers.Select(x => KeyValuePair.Create(x.Index.ToString(CultureInfo.InvariantCulture), (JsonNode?)x.Source))),
                            ["sha256"] = Sha256(a),
                        });
                    }
                    index[RecordKey] = all;
                    File.WriteAllText(Path.Combine(temporary, "index.json"), index.ToJsonString());

                    if (map is not null)
                    {
                        Widened(map, adapters, routed.Select(r => r.Layer).ToList()).Save(ExpertMap.FolderOf(temporary));
                        mapUpdated = true;
                    }
                    else
                    {
                        notes.Add("the container has no expert map: the new experts are named in index.json only, and --train-experts takes them as layer:expert");
                    }
                }
                finally
                {
                    foreach (var s in segments.Values) s.Dispose();
                }
            }

            // It plans as a model of n + k experts before it is put in place.
            using (var check = Vindex3Container.Open(temporary))
            using (var checkStore = check.CreateOperandStore())
            {
                var checkPlan = Planner.Plan(check, component, checkStore);
                if (RoutedLayers(checkPlan)[0].Routed.NumExperts != n + k)
                    throw new MergeException($"expert merge: the new container plans with {RoutedLayers(checkPlan)[0].Routed.NumExperts} experts, not {n + k}");
            }
            Directory.Move(temporary, outDir);
            return new NewExpertReport(outDir, adapters.Select((a, i) => (a.Name, n + i)).ToList(), n + k, rewritten, mapUpdated, notes);
        }
        catch
        {
            if (Directory.Exists(temporary))
                Directory.Delete(temporary, recursive: true);
            throw;
        }
    }

    /// <summary>The map with a column per new expert (its source's values for every concept) and a concept per new expert:
    /// its value in each routed layer at its own expert, nothing elsewhere.</summary>
    private static ExpertMap Widened(ExpertMap map, IReadOnlyList<ExpertAdapter> adapters, IReadOnlyList<int> routed)
    {
        int n = map.Experts, k = adapters.Count, e2 = n + k, layers = map.Layers, concepts = map.Concepts.Count;
        var values = new float[(long)(concepts + k) * layers * e2];
        for (int c = 0; c < concepts; c++)
        {
            var old = map.Values(c);
            for (int l = 0; l < layers; l++)
            {
                for (int e = 0; e < n; e++)
                    values[((long)c * layers + l) * e2 + e] = old[l * n + e];
                for (int i = 0; i < k; i++)
                    if (adapters[i].Layers.FirstOrDefault(x => x.Index == l) is { } layer)
                        values[((long)c * layers + l) * e2 + n + i] = old[l * n + layer.Source];
            }
        }
        for (int i = 0; i < k; i++)
        {
            foreach (int l in routed)
                values[((long)(concepts + i) * layers + l) * e2 + n + i] = adapters[i].MapValues?.GetValueOrDefault(l, 1f) ?? 1f;
        }
        var all = map.Concepts.Concat(adapters.Select(a => new ExpertMap.Concept(a.Name, "added"))).ToList();
        return new ExpertMap(layers, e2, map.Strength, map.Weighs, all, values, map.Aliases.ToDictionary(), map.Groups.ToDictionary(g => g.Key, g => g.Value.ToList()),
            map.Note, map.ReplyTokens);
    }

    /// <summary>The tensors of expert <paramref name="expert"/> of a layer in its stack's segment, each with its name as a
    /// template (<c>#</c> for the index): the gate, up and down projections and whatever is stored beside them under the same
    /// names (block scales, biases).</summary>
    private static List<(string Template, SegmentTensor Tensor)> ExpertTensors(SegmentFile stack, RoutedFfnOp r, int expert)
    {
        string e = expert.ToString(CultureInfo.InvariantCulture);
        var prefixes = new[] { r.ExpertGatePrefix, r.ExpertUpPrefix, r.ExpertDownPrefix }.Distinct().OrderByDescending(p => p.Length).ToList();
        var found = new List<(string, SegmentTensor)>();
        foreach (var t in stack.Header.Tensors)
        {
            foreach (var p in prefixes)
            {
                if (t.Name.StartsWith(p + e + ".", StringComparison.Ordinal))
                {
                    found.Add((p + "#." + t.Name[(p.Length + e.Length + 1)..], t));
                    break;
                }
            }
        }
        var stems = new[] { r.ExpertGateStem, r.ExpertUpStem, r.ExpertDownStem };
        foreach (var (p, stem) in new[] { (r.ExpertGatePrefix, r.ExpertGateStem), (r.ExpertUpPrefix, r.ExpertUpStem), (r.ExpertDownPrefix, r.ExpertDownStem) })
        {
            if (!found.Any(f => f.Item1 == p + "#." + stem))
                throw new MergeException($"expert {expert} of the layer has no {p}{expert}.{stem} in its stack");
        }
        return found;
    }

    private static ExpertAdapter.Piece RowOf(SegmentFile seg, OperandRef what, int row, int rows, int width, string entry)
    {
        var t = seg.Header.Tensors.SingleOrDefault(x => x.Name == what.TensorName)
            ?? throw new MergeException($"'{what.TensorName}' is not in '{what.ObjectId}''s segment");
        int size = PlainSize(t.Dtype, what);
        if (t.Shape[0] != rows || t.Len != (long)rows * width * size)
            throw new MergeException($"'{what.TensorName}' is [{string.Join(",", t.Shape)}], not {rows} rows of {width}");
        return new ExpertAdapter.Piece(entry, t.Dtype, width == 1 ? [1] : [1, width], seg.ReadBytes(t.Name, (long)row * width * size, width * size, SegmentRead.Once));
    }

    private static int PlainSize(string dtype, OperandRef what) => dtype switch
    {
        "F32" => 4,
        "BF16" or "F16" => 2,
        _ => throw new MergeException($"'{what.ObjectId}/{what.TensorName}' is stored as {dtype}: a new expert's routing row is added to F32, BF16 or F16 routing tensors only"),
    };

    private static void CheckName(string name)
    {
        if (string.IsNullOrWhiteSpace(name) || name.Length > 64 || name.Any(c => !(char.IsLetterOrDigit(c) || c is '-' or '_' or '.')) || name.Contains(':'))
            throw new MergeException($"'{name}': an expert is named with letters, digits, '-', '_' and '.' (64 at most)");
        if (int.TryParse(name, out _))
            throw new MergeException($"'{name}': a name that is a number reads as a layer; name the expert otherwise");
    }

    private static string Sha256(ExpertAdapter a)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var l in a.Layers)
            foreach (var p in l.Pieces)
            {
                hash.AppendData(System.Text.Encoding.UTF8.GetBytes($"{l.Index}/{p.Template}\n"));
                hash.AppendData(p.Bytes);
            }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }
}
