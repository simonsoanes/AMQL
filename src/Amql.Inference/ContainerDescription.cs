using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// What a container holds, as JSON a client can draw without opening the files itself: its index, the system
/// graph's components (with each layer's attention), objects and edges, the adapters it carries, and what its routed
/// experts are for when it has an expert map (<see cref="ExpertMapDescription"/>). The same
/// shape comes from a container on this machine and from a server describing one of its models
/// (<c>GET /amql/models/{id}/explore</c>), so Studio's Explorer draws both alike. Tensors are listed per object
/// and read as a window (the first rows and columns) with statistics over the whole tensor, never all of it.
/// </summary>
public static class ContainerDescription
{
    /// <summary>The rows and columns a tensor window holds unless asked for fewer.</summary>
    public const int DefaultRows = 256, DefaultCols = 256;

    /// <summary>The most a window may ask for either way.</summary>
    public const int MaxRows = 4096, MaxCols = 1024;

    public static JsonObject Describe(string containerDir)
    {
        using var container = Vindex3Container.Open(containerDir);
        var index = container.Index;
        var o = new JsonObject
        {
            ["path"] = Path.GetFullPath(containerDir),
            ["index"] = new JsonObject
            {
                ["model"] = index.Model,
                ["family"] = index.Family,
                ["hidden_size"] = index.HiddenSize,
                ["num_layers"] = index.NumLayers,
                ["authority"] = index.Authority.ToString(),
                ["derived_from"] = index.DerivedFromModel,
                ["representations"] = index.Representations.Count,
                ["payload_bytes"] = index.Representations.Values.Sum(r => r.PayloadBytes),
            },
        };
        if (container.Graph is { } graph)
        {
            o["components"] = new JsonArray(graph.Components.Select(c => (JsonNode?)new JsonObject
            {
                ["id"] = c.Id,
                ["role"] = c.Role.ToString(),
                ["hidden_size"] = c.HiddenSize,
                ["num_layers"] = c.NumLayers,
                ["source"] = c.SourceArtifact,
                ["layers"] = c.Attention is { } policies
                    ? new JsonArray(policies.Select(p => (JsonNode?)new JsonObject
                    {
                        ["operator"] = p.Operator,
                        ["span"] = p.Span?.ToString(),
                        ["window"] = p.Window,
                        ["position"] = p.Position?.ToString(),
                        ["kv_heads"] = p.Geometry?.NumKvHeads,
                        ["head_dim"] = p.Geometry?.HeadDim,
                    }).ToArray())
                    : null,
            }).ToArray());
            o["objects"] = new JsonArray(graph.Objects.Select(obj =>
            {
                index.Representations.TryGetValue(RepresentationId(obj), out var entry);
                return (JsonNode?)new JsonObject
                {
                    ["id"] = obj.Id,
                    ["kind"] = obj.Kind.ToString(),
                    ["component"] = obj.Component,
                    ["representations"] = new JsonArray(obj.Representations.Select(r => (JsonNode?)$"{r.Encoding} ({r.Fidelity})").ToArray()),
                    ["sources"] = new JsonArray(obj.SourceBindings.Select(b => (JsonNode?)$"{b.Artifact} ({b.Tensors} tensors, {b.TensorPrefix})").ToArray()),
                    ["tensors"] = entry?.TensorCount,
                    ["bytes"] = entry?.PayloadBytes,
                };
            }).ToArray());
            o["edges"] = new JsonArray(graph.Edges.Select(e => (JsonNode?)new JsonObject
            {
                ["producer"] = e.ProducerComponent,
                ["producer_layers"] = new JsonArray(e.ProducerLayers.Select(l => (JsonNode?)l).ToArray()),
                ["consumer"] = e.ConsumerComponent,
                ["consumer_object"] = e.ConsumerObject,
                ["block_size"] = e.BlockSize,
            }).ToArray());
        }
        o["adapters"] = new JsonArray(ShippedAdapters.List(containerDir)
            .Select(dir => (JsonNode?)Adapter(dir, Path.GetFileName(dir), containerDir)).ToArray());
        o["given"] = Given(containerDir);
        if (ExpertMapDescription.Summary(containerDir) is { } experts)
        {
            o["experts"] = experts;
        }
        return o;
    }

    /// <summary>The adapters servers were given for this container's models (<c>adapters/models/&lt;id&gt;/</c>), dynamic ones
    /// among them: each with its model and, for one a server was sent, whether that model runs it (<c>active.json</c>).</summary>
    private static JsonArray Given(string containerDir)
    {
        var list = new JsonArray();
        string root = ContainerState.ModelAdaptersRoot(containerDir);
        if (!Directory.Exists(root))
        {
            return list;
        }
        foreach (string model in Directory.EnumerateDirectories(root).Order(StringComparer.Ordinal))
        {
            var active = ReadJson(Path.Combine(model, "active.json")) as JsonObject;
            var runs = new[] { "entail", "loras" }.SelectMany(k => active?[k] as JsonArray ?? [])
                .Select(a => (a as JsonObject)?["added"]?.ToString()).OfType<string>().ToHashSet(StringComparer.Ordinal);
            foreach (string dir in Directory.EnumerateDirectories(model, "*@*").Where(d => !d.EndsWith(".unpacked", StringComparison.Ordinal)).Order(StringComparer.Ordinal))
            {
                string folder = Path.GetFileName(dir);
                var a = Adapter(dir, folder[..folder.IndexOf('@')], containerDir);
                a["model"] = Path.GetFileName(model);
                a["on"] = runs.Contains(folder);
                list.Add(a);
            }
            string baked = Path.Combine(model, "dynamic-adapters", "adapters");
            var versions = Directory.Exists(baked) ? Directory.EnumerateDirectories(baked).SelectMany(Directory.EnumerateDirectories) : [];
            foreach (string dir in versions.Order(StringComparer.Ordinal))
            {
                string prefix = Path.GetFileName(Path.GetDirectoryName(dir)!);
                var a = Adapter(dir, $"{prefix[..Math.Min(12, prefix.Length)]} {Path.GetFileName(dir)}");
                a["model"] = Path.GetFileName(model);
                a["kind"] = "dynamic";
                list.Add(a);
            }
        }
        return list;
    }

    /// <summary>An adapter folder: its kind, files and size, its revision.json, and what its manifest or config says.</summary>
    /// <param name="containerDir">When given, an Entail adapter says whether it was built for this container's tokenizer.</param>
    public static JsonObject Adapter(string dir, string name, string? containerDir = null)
    {
        var o = new JsonObject { ["name"] = name, ["path"] = dir };
        if (!Directory.Exists(dir))
        {
            o["missing"] = true;
            return o;
        }
        bool lora = LoraAdapter.IsLora(dir);
        o["kind"] = lora ? "lora" : "entail";
        var files = Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
            .Select(f => new FileInfo(f)).OrderBy(f => f.FullName, StringComparer.Ordinal).ToList();
        o["bytes"] = files.Sum(f => f.Length);
        o["files"] = new JsonArray(files.Select(f => (JsonNode?)new JsonObject
        {
            ["path"] = Path.GetRelativePath(dir, f.FullName).Replace('\\', '/'),
            ["bytes"] = f.Length,
        }).ToArray());
        o["revision"] = ReadJson(Path.Combine(dir, AdapterFiles.RevisionFile));
        try
        {
            if (lora)
            {
                // The config as written: PEFT's (r, lora_alpha, target_modules) or amql-lora-v1's. Passed on, not read into.
                o["config"] = ReadJson(Path.Combine(dir, LoraAdapter.ConfigFile));
            }
            else
            {
                var manifest = EntailAdapterManifest.Load(dir);
                o["program"] = manifest.Program;
                o["form"] = File.Exists(Path.Combine(dir, EntailSparseAdapter.ProgramFile)) ? "program" : "dense";
                o["rows"] = manifest.Rows.Count;
                o["outputs"] = new JsonArray(manifest.Outputs.GroupBy(x => x.Kind)
                    .Select(g => (JsonNode?)$"{g.Key.ToString().ToLowerInvariant()} ×{g.Count()}").ToArray());
                o["tokenizer"] = manifest.Tokenizer.Length > 12 ? manifest.Tokenizer[..12].ToLowerInvariant() : manifest.Tokenizer;
                if (containerDir is not null && File.Exists(Path.Combine(containerDir, "tokenizer.json")))
                {
                    o["tokenizer_matches"] = string.Equals(EntailAdapterManifest.TokenizerHash(containerDir), manifest.Tokenizer, StringComparison.OrdinalIgnoreCase);
                }
            }
        }
        catch (Exception e) when (e is EntailException or IOException or System.Text.Json.JsonException or InvalidOperationException or NullReferenceException)
        {
            o["error"] = e.Message;
        }
        return o;
    }

    /// <summary>An object's tensors as its segment's header lists them: name, dtype, shape and stored bytes.</summary>
    public static JsonArray Tensors(string containerDir, string objectId)
    {
        using var container = Vindex3Container.Open(containerDir);
        using var segment = SegmentOf(container, objectId);
        return new JsonArray(segment.Header.Tensors.Select(t => (JsonNode?)new JsonObject
        {
            ["name"] = t.Name,
            ["dtype"] = t.Dtype,
            ["shape"] = new JsonArray(t.Shape.Select(d => (JsonNode?)d).ToArray()),
            ["bytes"] = t.Len,
        }).ToArray());
    }

    /// <summary>A window of a tensor's values (widened to f32): its first <paramref name="rows"/> rows and
    /// <paramref name="cols"/> columns (a vector: its first <paramref name="rows"/> × <paramref name="cols"/> values),
    /// with min, max, mean and standard deviation over every value.</summary>
    public static JsonObject Tensor(string containerDir, string objectId, string tensorName, int rows = DefaultRows, int cols = DefaultCols)
    {
        rows = Math.Clamp(rows, 1, MaxRows);
        cols = Math.Clamp(cols, 1, MaxCols);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var r = store.ResolveWidened(objectId, tensorName);
        var values = r.Values;

        double sum = 0, sq = 0;
        float min = float.PositiveInfinity, max = float.NegativeInfinity;
        long nonFinite = 0;
        foreach (float v in values)
        {
            if (!float.IsFinite(v))
            {
                nonFinite++;
                continue;
            }
            sum += v;
            sq += (double)v * v;
            if (v < min) min = v;
            if (v > max) max = v;
        }
        long n = values.LongLength - nonFinite;
        double mean = n > 0 ? sum / n : 0;

        long[] window;
        float[] cut;
        if (r.Shape.Length == 2)
        {
            long height = Math.Min(r.Shape[0], rows), width = Math.Min(r.Shape[1], cols);
            window = [height, width];
            cut = new float[height * width];
            for (long i = 0; i < height; i++)
            {
                Array.Copy(values, i * r.Shape[1], cut, i * width, width);
            }
        }
        else
        {
            long length = Math.Min(values.LongLength, (long)rows * cols);
            window = [length];
            cut = values[..(int)length];
        }
        return new JsonObject
        {
            ["object"] = objectId,
            ["name"] = tensorName,
            ["dtype"] = r.Dtype.Label(),
            ["shape"] = new JsonArray(r.Shape.Select(d => (JsonNode?)d).ToArray()),
            ["window"] = new JsonArray(window.Select(d => (JsonNode?)d).ToArray()),
            ["values"] = new JsonArray(cut.Select(v => (JsonNode?)(float.IsFinite(v) ? v : null)).ToArray()),
            ["stats"] = new JsonObject
            {
                ["count"] = values.LongLength,
                ["min"] = n > 0 ? min : null,
                ["max"] = n > 0 ? max : null,
                ["mean"] = mean,
                ["std"] = n > 0 ? Math.Sqrt(Math.Max(0, sq / n - mean * mean)) : 0,
                ["non_finite"] = nonFinite,
            },
        };
    }

    private static string RepresentationId(LogicalObject obj) =>
        obj.Representations.Count > 0 ? $"{obj.Id}@{obj.Representations[0].Encoding}" : obj.Id;

    private static SegmentFile SegmentOf(Vindex3Container container, string objectId)
    {
        string id = container.CanonicalRepresentationId(objectId);
        if (!container.Index.Representations.TryGetValue(id, out var entry))
        {
            throw new ContainerException($"object '{objectId}' has no representation entry '{id}'");
        }
        return SegmentFile.Open(Path.Combine(container.Root, entry.Segment));
    }

    private static JsonNode? ReadJson(string path)
    {
        try
        {
            return File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) : null;
        }
        catch (Exception e) when (e is System.Text.Json.JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}
