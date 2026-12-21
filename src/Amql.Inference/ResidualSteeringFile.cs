using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Safetensors;

namespace Amql.Inference;

/// <summary>
/// Reads a <see cref="ResidualSteering"/> from a file. Three forms are read today:
/// <list type="bullet">
/// <item>a steering file (<c>"kind": "amql-steer-v1"</c>): the ops written out, each with its tap, vector and bounds
/// (<see cref="Write"/> writes one);</item>
/// <item>a persona vectors file (<c>vectors.safetensors</c>, docs/persona-vectors.md section 3): <c>m:&lt;trait&gt;</c>
/// [taps × hidden] raw mean differences, row 0 the embeddings and row t + 1 tap t. Adding scale·m at a tap moves the
/// trait's projection by scale gaps, the design's coefficient unit;</item>
/// <item>a probe file (<c>amql-probe-v1</c>, <c>distil probe</c>): a unit direction per tap, added at scale (raw units).</item>
/// </list>
/// The last two give a direction per tap, so they need the taps to steer at. A persona spec (<c>*.persona.json</c>)
/// is the seam for the spec library (piece 1 of the design): it turns a spec and its vectors into a
/// <see cref="ResidualSteering"/> through the same constructor.
/// </summary>
public static class ResidualSteeringFile
{
    public const string Format = "amql-steer-v1";

    /// <summary>How a file that gives directions (vectors, probe) is turned into addends.</summary>
    /// <param name="Taps">The taps to add at (required for vectors and probe files; refused for a steering file, whose
    /// ops name their own).</param>
    /// <param name="Scale">The addends' scale (a steering file's own scales are multiplied by it).</param>
    /// <param name="Trait">The trait of a vectors file with several (<c>m:&lt;trait&gt;</c>).</param>
    /// <param name="ResponseOnly">Whether the addends from a vectors or probe file act on response rows only (null: all
    /// rows; refused for a steering file, whose ops say their own rows).</param>
    public sealed record Options(int[]? Taps = null, float Scale = 1f, string? Trait = null, bool? ResponseOnly = null);

    /// <summary>Reads <paramref name="path"/> (a trailing <c>:trait</c> picks a vectors file's trait).</summary>
    public static ResidualSteering Load(string path, Options? options = null)
    {
        options ??= new Options();
        string file = path;
        string? trait = options.Trait;
        if (!File.Exists(file) && path.LastIndexOf(':') is var colon && colon > 1 && File.Exists(path[..colon]))
        {
            file = path[..colon];
            trait = path[(colon + 1)..];
        }
        if (!File.Exists(file))
        {
            throw new FileNotFoundException($"no steering file at {path}", path);
        }
        if (file.EndsWith(".persona.json", StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException(
                $"{file}: a persona spec is turned into steering by the spec library (docs/persona-vectors.md, piece 1); " +
                "give its vectors.safetensors with --steer-taps for now");
        }
        if (file.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return FromVectors(file, trait, options);
        }
        JsonNode root;
        try
        {
            root = JsonNode.Parse(File.ReadAllText(file), documentOptions: new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true,
            }) ?? throw new FormatException($"{file}: empty");
        }
        catch (JsonException e)
        {
            throw new FormatException($"{file}: not JSON ({e.Message})");
        }
        string? kind = (string?)root["kind"] ?? (string?)root["Kind"];
        return kind switch
        {
            Format => FromSteerFile(file, root.AsObject(), options),
            "amql-probe-v1" => FromProbe(file, root.AsObject(), options),
            _ => throw new FormatException($"{file}: not a steering file (\"kind\": \"{Format}\"), a probe file or a vectors.safetensors"),
        };
    }

    private static ResidualSteering FromSteerFile(string file, JsonObject o, Options options)
    {
        if (options.Taps is not null)
        {
            throw new ArgumentException($"{file}: a steering file names its own taps; --steer-taps is for vectors and probe files");
        }
        if (options.ResponseOnly is not null)
        {
            throw new ArgumentException($"{file}: a steering file names each op's rows; --steer-rows is for vectors and probe files");
        }
        int hidden = (int?)o["hidden"] ?? throw new FormatException($"{file}: \"hidden\" is required");
        var ops = new List<ResidualOp>();
        foreach (var (node, i) in (o["ops"]?.AsArray() ?? throw new FormatException($"{file}: \"ops\" is required")).Select((n, i) => (n!, i)))
        {
            string where = $"{file}: ops[{i}]";
            int tap = (int?)node["tap"] ?? throw new FormatException($"{where}: \"tap\" is required");
            bool response = ((string?)node["rows"] ?? "all") switch
            {
                "all" => false,
                "response" => true,
                var r => throw new FormatException($"{where}: rows \"{r}\" (all or response)"),
            };
            switch ((string?)node["op"])
            {
                case "add":
                    float scale = (float?)node["scale"] ?? 1f;
                    ops.Add(new ResidualAddend(tap, Floats(node["vector"], where + ".vector"), scale * options.Scale, response));
                    break;
                case "clamp":
                    ops.Add(new ResidualClamp(tap, Floats(node["direction"], where + ".direction"),
                        (float?)node["floor"], (float?)node["ceiling"], response));
                    break;
                case var other:
                    throw new FormatException($"{where}: op \"{other}\" (add or clamp)");
            }
        }
        return new ResidualSteering(hidden, ops);
    }

    private static ResidualSteering FromProbe(string file, JsonObject o, Options options)
    {
        var taps = (o["Taps"] ?? o["taps"])?.AsArray().Select(n => (int)n!).ToArray() ?? throw new FormatException($"{file}: no Taps");
        var dirs = (o["Directions"] ?? o["directions"])?.AsArray() ?? throw new FormatException($"{file}: no Directions");
        int hidden = (int?)(o["Hidden"] ?? o["hidden"]) ?? throw new FormatException($"{file}: no Hidden");
        var want = options.Taps ?? throw new ArgumentException($"{file}: a probe file needs the taps to steer at (--steer-taps)");
        var ops = new List<ResidualOp>();
        foreach (int tap in want)
        {
            int at = Array.IndexOf(taps, tap);
            if (at < 0)
            {
                throw new ArgumentException($"{file}: the probe has no tap {tap}");
            }
            ops.Add(new ResidualAddend(tap, Floats(dirs[at], $"{file}: Directions[{at}]"), options.Scale, options.ResponseOnly ?? false));
        }
        return new ResidualSteering(hidden, ops);
    }

    private static ResidualSteering FromVectors(string file, string? trait, Options options)
    {
        using var st = SafetensorsFile.Open(file);
        var traits = st.TensorNames.Where(n => n.StartsWith("m:", StringComparison.Ordinal)).Select(n => n[2..]).ToList();
        if (traits.Count == 0)
        {
            throw new FormatException($"{file}: no m:<trait> tensors (a persona vectors file)");
        }
        trait ??= traits.Count == 1 ? traits[0]
            : throw new ArgumentException($"{file}: name the trait (<file>:<trait>): {string.Join(", ", traits)}");
        if (!traits.Contains(trait))
        {
            throw new ArgumentException($"{file}: no trait '{trait}' ({string.Join(", ", traits)})");
        }
        // Rule 6 by the sense extraction recorded (after rule 5): never steer toward an unwanted trait.
        if (st.Metadata is { } meta && meta.TryGetValue("sense:" + trait, out var sense) && sense == "unwanted" && options.Scale > 0)
        {
            throw new ArgumentException($"{file}: '{trait}' was extracted as unwanted; steering toward it is refused (rule 6): use a negative --steer-scale to steer away");
        }
        var info = st.GetTensor("m:" + trait);
        if (info.Dtype != Dtype.F32 || info.Shape.Length != 2)
        {
            throw new FormatException($"{file}: m:{trait} must be F32 [taps x hidden]");
        }
        int rows = (int)info.Shape[0], hidden = (int)info.Shape[1];
        var all = new float[(long)rows * hidden];
        Buffer.BlockCopy(st.ReadBytes(info), 0, all, 0, all.Length * 4);
        var want = options.Taps ?? throw new ArgumentException($"{file}: a vectors file needs the taps to steer at (--steer-taps)");
        var ops = new List<ResidualOp>();
        foreach (int tap in want)
        {
            if (tap < 0 || tap + 1 >= rows)
            {
                throw new ArgumentException($"{file}: tap {tap} is outside the file's {rows - 1} visits");
            }
            ops.Add(new ResidualAddend(tap, all.AsSpan((tap + 1) * hidden, hidden).ToArray(), options.Scale, options.ResponseOnly ?? false));
        }
        return new ResidualSteering(hidden, ops);
    }

    private static float[] Floats(JsonNode? node, string where) =>
        node?.AsArray().Select(n => (float)n!).ToArray() ?? throw new FormatException($"{where} is required");

    /// <summary>Writes <paramref name="steering"/> as a steering file, every op with its own tap and vector (a clamp's
    /// direction as the unit vector it is held as).</summary>
    public static void Write(string path, ResidualSteering steering)
    {
        var ops = new JsonArray();
        foreach (var op in steering.Ops)
        {
            var o = new JsonObject { ["tap"] = op.Tap, ["rows"] = op.ResponseOnly ? "response" : "all" };
            switch (op)
            {
                case ResidualAddend a:
                    o["op"] = "add";
                    o["scale"] = a.Scale;
                    o["vector"] = new JsonArray(a.Vector.Select(v => (JsonNode?)v).ToArray());
                    break;
                case ResidualClamp c:
                    o["op"] = "clamp";
                    if (c.Floor is { } lo)
                    {
                        o["floor"] = lo;
                    }
                    if (c.Ceiling is { } hi)
                    {
                        o["ceiling"] = hi;
                    }
                    o["direction"] = new JsonArray(c.Direction.Select(v => (JsonNode?)v).ToArray());
                    break;
            }
            ops.Add(o);
        }
        var root = new JsonObject { ["kind"] = Format, ["hidden"] = steering.Hidden, ["ops"] = ops };
        File.WriteAllText(path, root.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }
}
