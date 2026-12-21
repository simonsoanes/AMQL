using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Persona;

/// <summary>A spec that cannot be read, or that asks for something the rules refuse. The message names the
/// property or the trait.</summary>
public sealed class PersonaSpecException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>
/// A persona spec (<c>*.persona.json</c>, docs/persona-vectors.md section 3): the traits, how each trait's
/// vector is obtained, a target coefficient for each with the band the user accepts, the taps, the prompts and
/// the judge. Read, saved and hashed as <c>*.classify.json</c> rules are: comments and trailing commas are read,
/// a wrong type or an unknown property is an error naming it, <see cref="Save"/> writes every property in a fixed
/// order so load-and-save round-trips byte for byte, and optional properties are written only when set.
/// <c>train</c> and <c>guard</c> belong to later pieces and are kept as written.
/// </summary>
public sealed class PersonaSpec
{
    public const string Extension = ".persona.json";

    public int Version { get; set; } = 1;

    public string? Name { get; set; }

    /// <summary><c>gap</c> (coefficients in units of each trait's pole-to-pole gap) or <c>raw</c> (plain projections).</summary>
    public string Units { get; set; } = "gap";

    /// <summary>Which rows a trait is read on: <c>response</c> (rows whose input is a reply token),
    /// <c>response+first</c> (those and the row that predicts the first reply token) or <c>last-prompt</c>.</summary>
    public string Rows { get; set; } = "response";

    /// <summary><c>base</c>: neutral prompts are left as the base answers them; <c>persona</c>: the persona colours
    /// them too. Null: the default, <c>base</c>.</summary>
    public string? Neutral { get; set; }

    public List<TraitSpec> Traits { get; set; } = new();

    /// <summary>How far inside the accepted band the loss aims (0 to 1). Null: the default, 0.5.</summary>
    public double? Aim { get; set; }

    public TapsSpec? Taps { get; set; }

    public PromptsSpec? Prompts { get; set; }

    public JudgeSpec? Judge { get; set; }

    /// <summary>Defaults for <c>train --persona</c> (a later piece), kept as written.</summary>
    public JsonObject? Train { get; set; }

    /// <summary>The guard suite (a later piece), kept as written.</summary>
    public JsonObject? Guard { get; set; }

    public VectorsRef? Vectors { get; set; }

    public const double DefaultAim = 0.5;

    public double AimOrDefault => Aim ?? DefaultAim;

    /// <summary>The trait of this name, or null.</summary>
    public TraitSpec? Trait(string name) => Traits.FirstOrDefault(t => string.Equals(t.Name, name, StringComparison.Ordinal));

    // ── reading ──────────────────────────────────────────────────────────

    public static PersonaSpec Load(string path)
    {
        string text;
        try
        {
            text = File.ReadAllText(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            throw new PersonaSpecException($"The persona spec {path} cannot be read: {e.Message}", e);
        }
        return Parse(text);
    }

    public static PersonaSpec Parse(string json)
    {
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json, documentOptions: new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip });
        }
        catch (JsonException e)
        {
            throw new PersonaSpecException($"The persona spec is not valid JSON: {e.Message}", e);
        }
        if (root is not JsonObject o)
        {
            throw new PersonaSpecException("The persona spec must be a JSON object.");
        }
        return FromJson(o);
    }

    public static PersonaSpec FromJson(JsonObject o)
    {
        Known(o, "", "version", "name", "units", "rows", "neutral", "traits", "aim", "taps", "prompts", "judge", "train", "guard", "vectors");
        var s = new PersonaSpec
        {
            Version = (int)(Long(o, "version", "version") ?? 1),
            Name = Str(o, "name", "name"),
            Units = Str(o, "units", "units") ?? "gap",
            Rows = Str(o, "rows", "rows") ?? "response",
            Neutral = Str(o, "neutral", "neutral"),
            Aim = Double(o, "aim", "aim"),
            Train = Obj(o, "train", "train")?.DeepClone().AsObject(),
            Guard = Obj(o, "guard", "guard")?.DeepClone().AsObject(),
        };
        switch (o["traits"])
        {
            case null:
                break;
            case JsonArray a:
                for (int i = 0; i < a.Count; i++)
                {
                    string where = $"traits[{i + 1}]";
                    if (a[i] is not JsonObject t)
                    {
                        throw new PersonaSpecException($"{where} must be an object with name, sense, target, accept and source.");
                    }
                    s.Traits.Add(ReadTrait(t, where));
                }
                break;
            default:
                throw new PersonaSpecException("traits must be a list of traits.");
        }
        if (Obj(o, "taps", "taps") is { } taps)
        {
            Known(taps, "taps.", "loss", "steer", "exclude");
            s.Taps = new TapsSpec
            {
                Loss = ReadTapChoice(taps, "loss", "taps.loss"),
                Steer = ReadTapChoice(taps, "steer", "taps.steer"),
                Exclude = Ints(taps, "exclude", "taps.exclude"),
            };
        }
        if (Obj(o, "prompts", "prompts") is { } prompts)
        {
            Known(prompts, "prompts.", "persona", "neutral", "heldOut");
            s.Prompts = new PromptsSpec
            {
                Persona = Str(prompts, "persona", "prompts.persona"),
                Neutral = Str(prompts, "neutral", "prompts.neutral"),
            };
            if (Obj(prompts, "heldOut", "prompts.heldOut") is { } held)
            {
                Known(held, "prompts.heldOut.", "share", "seed");
                s.Prompts.HeldOut = new HeldOutSpec
                {
                    Share = Double(held, "share", "prompts.heldOut.share") ?? 0.25,
                    Seed = (int)(Long(held, "seed", "prompts.heldOut.seed") ?? 0),
                };
            }
        }
        if (Obj(o, "judge", "judge") is { } judge)
        {
            foreach (var (k, _) in judge)
            {
                if (k.Contains("key", StringComparison.OrdinalIgnoreCase) || k.Contains("token", StringComparison.OrdinalIgnoreCase) ||
                    k.Contains("secret", StringComparison.OrdinalIgnoreCase) || k.Contains("password", StringComparison.OrdinalIgnoreCase))
                {
                    throw new PersonaSpecException($"judge.{k}: a spec never holds a key; give it with --judge-api-key or AMQL_JUDGE_API_KEY.");
                }
            }
            Known(judge, "judge.", "server", "model", "coherenceFloor");
            s.Judge = new JudgeSpec
            {
                Server = Str(judge, "server", "judge.server"),
                Model = Str(judge, "model", "judge.model"),
                CoherenceFloor = Double(judge, "coherenceFloor", "judge.coherenceFloor"),
            };
        }
        if (Obj(o, "vectors", "vectors") is { } vectors)
        {
            Known(vectors, "vectors.", "file", "sha256", "model");
            s.Vectors = new VectorsRef
            {
                File = Str(vectors, "file", "vectors.file") ?? throw new PersonaSpecException("vectors.file is required when vectors is given."),
                Sha256 = Str(vectors, "sha256", "vectors.sha256"),
            };
            if (Obj(vectors, "model", "vectors.model") is { } model)
            {
                Known(model, "vectors.model.", "hidden", "taps", "weights");
                s.Vectors.Model = new VectorsModel
                {
                    Hidden = (int)(Long(model, "hidden", "vectors.model.hidden") ?? 0),
                    Taps = (int)(Long(model, "taps", "vectors.model.taps") ?? 0),
                    Weights = Str(model, "weights", "vectors.model.weights"),
                };
            }
        }
        return s;
    }

    private static TraitSpec ReadTrait(JsonObject t, string where)
    {
        Known(t, where + ".", "name", "sense", "target", "accept", "tolerance", "weight", "hold", "floor", "ceiling", "source");
        string name = Str(t, "name", where + ".name") ?? throw new PersonaSpecException($"{where}.name is required.");
        where = $"trait \"{name}\"";
        var trait = new TraitSpec
        {
            Name = name,
            Sense = Str(t, "sense", where + ".sense") ?? "",
            Target = Double(t, "target", where + ".target") ?? throw new PersonaSpecException($"{where}: target is required."),
            Weight = Double(t, "weight", where + ".weight"),
            Hold = Bool(t, "hold", where + ".hold"),
            Floor = ReadBound(t, "floor", where + ".floor"),
            Ceiling = ReadBound(t, "ceiling", where + ".ceiling"),
        };
        if (t["accept"] is not null && t["tolerance"] is not null)
        {
            throw new PersonaSpecException($"{where}: give accept or tolerance, not both.");
        }
        if (Obj(t, "accept", where + ".accept") is { } accept)
        {
            Known(accept, where + ".accept.", "min", "max");
            trait.Accept = new Band { Min = Double(accept, "min", where + ".accept.min"), Max = Double(accept, "max", where + ".accept.max") };
        }
        else if (Double(t, "tolerance", where + ".tolerance") is { } tol)
        {
            // Read as a band of ±t around the target, and saved as one.
            if (tol < 0)
            {
                throw new PersonaSpecException($"{where}: tolerance cannot be negative.");
            }
            trait.Accept = new Band { Min = trait.Target - tol, Max = trait.Target + tol };
        }
        var src = Obj(t, "source", where + ".source") ?? throw new PersonaSpecException($"{where}: source is required.");
        trait.Source = ReadSource(src, where + ".source");
        return trait;
    }

    private static Bound? ReadBound(JsonObject t, string name, string where)
    {
        if (Obj(t, name, where) is not { } b)
        {
            return null;
        }
        Known(b, where + ".", "percentile", "z");
        var bound = new Bound { Percentile = Double(b, "percentile", where + ".percentile"), Z = Double(b, "z", where + ".z") };
        if ((bound.Percentile is null) == (bound.Z is null))
        {
            throw new PersonaSpecException($"{where} takes one of percentile or z.");
        }
        return bound;
    }

    private static TraitSource ReadSource(JsonObject s, string where)
    {
        string kind = Str(s, "kind", where + ".kind") ?? throw new PersonaSpecException($"{where}.kind is required.");
        var src = new TraitSource { Kind = kind };
        switch (kind)
        {
            case SourceKind.Builtin:
                Known(s, where + ".", "kind", "id");
                src.Id = Str(s, "id", where + ".id");
                break;
            case SourceKind.Roles:
                Known(s, where + ".", "kind", "file");
                src.File = Str(s, "file", where + ".file");
                break;
            case SourceKind.Describe:
                Known(s, where + ".", "kind", "description", "pairs", "questions", "rollouts");
                src.Description = Str(s, "description", where + ".description");
                src.Pairs = (int?)Long(s, "pairs", where + ".pairs");
                src.Questions = (int?)Long(s, "questions", where + ".questions");
                src.Rollouts = (int?)Long(s, "rollouts", where + ".rollouts");
                break;
            case SourceKind.Examples:
                Known(s, where + ".", "kind", "positive", "negative");
                src.Positive = Str(s, "positive", where + ".positive");
                src.Negative = Str(s, "negative", where + ".negative");
                break;
            case SourceKind.Import:
                Known(s, where + ".", "kind", "probe", "vectors", "trait");
                src.Probe = Str(s, "probe", where + ".probe");
                src.Vectors = Str(s, "vectors", where + ".vectors");
                src.Trait = Str(s, "trait", where + ".trait");
                break;
            case SourceKind.Compose:
                Known(s, where + ".", "kind", "terms", "projectOut");
                switch (s["terms"])
                {
                    case null:
                        break;
                    case JsonArray a:
                        src.Terms = new List<ComposeTerm>();
                        for (int i = 0; i < a.Count; i++)
                        {
                            string w = $"{where}.terms[{i + 1}]";
                            if (a[i] is not JsonObject term)
                            {
                                throw new PersonaSpecException($"{w} must be an object with trait and scale.");
                            }
                            Known(term, w + ".", "trait", "scale");
                            src.Terms.Add(new ComposeTerm
                            {
                                Trait = Str(term, "trait", w + ".trait") ?? throw new PersonaSpecException($"{w}.trait is required."),
                                Scale = Double(term, "scale", w + ".scale") ?? 1,
                            });
                        }
                        break;
                    default:
                        throw new PersonaSpecException($"{where}.terms must be a list of {{trait, scale}}.");
                }
                src.ProjectOut = Strings(s, "projectOut", where + ".projectOut");
                break;
            default:
                throw new PersonaSpecException($"{where}.kind must be builtin, roles, describe, examples, import or compose (not \"{kind}\").");
        }
        return src;
    }

    private static TapChoice? ReadTapChoice(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => new TapChoice { Named = s },
        JsonArray => new TapChoice { List = Ints(o, name, where) },
        _ => throw new PersonaSpecException($"{where} must be a name (best, all, all-incremental) or a list of tap ids."),
    };

    // ── writing ──────────────────────────────────────────────────────────

    // "\n" on every platform, so a spec saved on Windows and one saved on Linux (or written by hand) are the same bytes.
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true, NewLine = "\n", Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static readonly JsonSerializerOptions Compact = new() { WriteIndented = false, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>The spec as JSON, every property in a fixed order; optional properties only when set.</summary>
    public JsonObject ToJson()
    {
        var o = new JsonObject
        {
            ["version"] = Version,
            ["name"] = Name,
            ["units"] = Units,
            ["rows"] = Rows,
        };
        if (Neutral is not null)
        {
            o["neutral"] = Neutral;
        }
        o["traits"] = new JsonArray(Traits.Select(t => (JsonNode?)TraitJson(t)).ToArray());
        if (Aim is { } aim)
        {
            o["aim"] = aim;
        }
        if (Taps is { } taps)
        {
            var x = new JsonObject();
            if (taps.Loss is { } loss)
            {
                x["loss"] = TapChoiceJson(loss);
            }
            if (taps.Steer is { } steer)
            {
                x["steer"] = TapChoiceJson(steer);
            }
            if (taps.Exclude is { } exclude)
            {
                x["exclude"] = IntsJson(exclude);
            }
            o["taps"] = x;
        }
        if (Prompts is { } p)
        {
            var x = new JsonObject();
            if (p.Persona is not null)
            {
                x["persona"] = p.Persona;
            }
            if (p.Neutral is not null)
            {
                x["neutral"] = p.Neutral;
            }
            if (p.HeldOut is { } held)
            {
                x["heldOut"] = new JsonObject { ["share"] = held.Share, ["seed"] = held.Seed };
            }
            o["prompts"] = x;
        }
        if (Judge is { } j)
        {
            var x = new JsonObject();
            if (j.Server is not null)
            {
                x["server"] = j.Server;
            }
            if (j.Model is not null)
            {
                x["model"] = j.Model;
            }
            if (j.CoherenceFloor is { } floor)
            {
                x["coherenceFloor"] = floor;
            }
            o["judge"] = x;
        }
        if (Train is not null)
        {
            o["train"] = Train.DeepClone();
        }
        if (Guard is not null)
        {
            o["guard"] = Guard.DeepClone();
        }
        if (Vectors is { } v)
        {
            var x = new JsonObject { ["file"] = v.File };
            if (v.Sha256 is not null)
            {
                x["sha256"] = v.Sha256;
            }
            if (v.Model is { } m)
            {
                var mo = new JsonObject { ["hidden"] = m.Hidden, ["taps"] = m.Taps };
                if (m.Weights is not null)
                {
                    mo["weights"] = m.Weights;
                }
                x["model"] = mo;
            }
            o["vectors"] = x;
        }
        return o;
    }

    private static JsonObject TraitJson(TraitSpec t)
    {
        var o = new JsonObject
        {
            ["name"] = t.Name,
            ["sense"] = t.Sense,
            ["target"] = t.Target,
            ["accept"] = new JsonObject { ["min"] = t.Accept.Min, ["max"] = t.Accept.Max },
        };
        if (t.Weight is { } w)
        {
            o["weight"] = w;
        }
        if (t.Hold is { } h)
        {
            o["hold"] = h;
        }
        if (t.Floor is { } f)
        {
            o["floor"] = BoundJson(f);
        }
        if (t.Ceiling is { } c)
        {
            o["ceiling"] = BoundJson(c);
        }
        o["source"] = SourceJson(t.Source);
        return o;
    }

    private static JsonObject BoundJson(Bound b) => b.Percentile is { } p ? new JsonObject { ["percentile"] = p } : new JsonObject { ["z"] = b.Z };

    private static JsonObject SourceJson(TraitSource s)
    {
        var o = new JsonObject { ["kind"] = s.Kind };
        void Put(string name, JsonNode? value)
        {
            if (value is not null)
            {
                o[name] = value;
            }
        }
        Put("id", s.Id);
        Put("file", s.File);
        Put("description", s.Description);
        Put("pairs", s.Pairs);
        Put("questions", s.Questions);
        Put("rollouts", s.Rollouts);
        Put("positive", s.Positive);
        Put("negative", s.Negative);
        Put("probe", s.Probe);
        Put("vectors", s.Vectors);
        Put("trait", s.Trait);
        if (s.Terms is { } terms)
        {
            o["terms"] = new JsonArray(terms.Select(x => (JsonNode?)new JsonObject { ["trait"] = x.Trait, ["scale"] = x.Scale }).ToArray());
        }
        if (s.ProjectOut is { } po)
        {
            o["projectOut"] = new JsonArray(po.Select(x => (JsonNode?)x).ToArray());
        }
        return o;
    }

    private static JsonNode TapChoiceJson(TapChoice c) => c.Named is { } n ? JsonValue.Create(n) : IntsJson(c.List ?? new List<int>());

    private static JsonArray IntsJson(List<int> list) => new(list.Select(x => (JsonNode?)x).ToArray());

    /// <summary>The spec as indented JSON text.</summary>
    public string ToJsonText() => ToJson().ToJsonString(Indented);

    /// <summary>Writes the spec (indented, fixed order), through a temporary file so a reader never sees half.</summary>
    public void Save(string path)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (dir is not null)
        {
            Directory.CreateDirectory(dir);
        }
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, ToJsonText() + "\n", new UTF8Encoding(false));
        File.Move(tmp, path, overwrite: true);
    }

    public PersonaSpec Clone() => FromJson(ToJson());

    /// <summary>
    /// What the persona is: the SHA-256 (lower-case hex) of the canonical JSON without <c>name</c>, the judge's
    /// <c>server</c>, <c>train</c> and each trait's <c>accept</c> (how a run goes and what is tolerated, not what the
    /// persona is), with <c>vectors.sha256</c> in it. Bands may change between a pause and a resume; a changed
    /// target, floor, trait or vector is a different persona.
    /// </summary>
    public string Hash()
    {
        var o = ToJson();
        o.Remove("name");
        o.Remove("train");
        (o["judge"] as JsonObject)?.Remove("server");
        foreach (var t in o["traits"]!.AsArray())
        {
            t!.AsObject().Remove("accept");
        }
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(o.ToJsonString(Compact))));
    }

    // ── helpers ──────────────────────────────────────────────────────────

    private static void Known(JsonObject o, string where, params string[] names)
    {
        foreach (var (k, _) in o)
        {
            if (Array.IndexOf(names, k) < 0)
            {
                throw new PersonaSpecException($"{where}{k} is not a property of a persona spec here (expected one of {string.Join(", ", names)}).");
            }
        }
    }

    private static string? Str(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => s,
        _ => throw new PersonaSpecException($"{where} must be text."),
    };

    private static bool? Bool(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out bool b) => b,
        _ => throw new PersonaSpecException($"{where} must be true or false."),
    };

    private static double? Double(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonValue v when v.GetValueKind() == JsonValueKind.Number => double.Parse(v.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture),
        _ => throw new PersonaSpecException($"{where} must be a number."),
    };

    private static long? Long(JsonObject o, string name, string where)
    {
        double? d = Double(o, name, where);
        if (d is null)
        {
            return null;
        }
        if (d != Math.Floor(d.Value) || double.IsInfinity(d.Value))
        {
            throw new PersonaSpecException($"{where} must be a whole number.");
        }
        return (long)d.Value;
    }

    private static JsonObject? Obj(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonObject x => x,
        _ => throw new PersonaSpecException($"{where} must be an object."),
    };

    private static List<string>? Strings(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonArray a => a.Select((n, i) => n is JsonValue v && v.TryGetValue(out string? s)
            ? s
            : throw new PersonaSpecException($"{where}[{i + 1}] must be text.")).ToList(),
        _ => throw new PersonaSpecException($"{where} must be a list of text."),
    };

    private static List<int>? Ints(JsonObject o, string name, string where) => o[name] switch
    {
        null => null,
        JsonArray a => a.Select((n, i) => n is JsonValue v && v.GetValueKind() == JsonValueKind.Number && v.TryGetValue(out int x)
            ? x
            : throw new PersonaSpecException($"{where}[{i + 1}] must be a whole number.")).ToList(),
        _ => throw new PersonaSpecException($"{where} must be a list of whole numbers."),
    };
}

/// <summary>The three kinds of trait (section 3, "Sense").</summary>
public static class TraitSense
{
    /// <summary>More is better: the band has a floor at or above the base.</summary>
    public const string Wanted = "wanted";

    /// <summary>Less is better: the band has a ceiling at or below the base.</summary>
    public const string Unwanted = "unwanted";

    /// <summary>Neither: both directions are allowed, within rule 4.</summary>
    public const string Style = "style";

    public static bool IsKnown(string s) => s is Wanted or Unwanted or Style;
}

/// <summary>How a trait's vector is obtained.</summary>
public static class SourceKind
{
    public const string Builtin = "builtin";
    public const string Roles = "roles";
    public const string Describe = "describe";
    public const string Examples = "examples";
    public const string Import = "import";
    public const string Compose = "compose";
}

public sealed class TraitSpec
{
    public string Name { get; set; } = "";

    public string Sense { get; set; } = "";

    /// <summary>The coefficient the trained model should reach (gap units unless the spec says raw).</summary>
    public double Target { get; set; }

    /// <summary>The accepted band; null on a side leaves it open.</summary>
    public Band Accept { get; set; } = new();

    public double? Weight { get; set; }

    /// <summary>True for a trait whose target is "where the base is", enforced from step 0.</summary>
    public bool? Hold { get; set; }

    /// <summary>A bound on every response row from below (mechanism F).</summary>
    public Bound? Floor { get; set; }

    /// <summary>The same from above, for an unwanted trait.</summary>
    public Bound? Ceiling { get; set; }

    public TraitSource Source { get; set; } = new();

    public bool IsHold => Hold == true;

    public double WeightOrDefault => Weight ?? 1;
}

/// <summary>The accepted band [min, max] of a trait.</summary>
public sealed class Band
{
    public double? Min { get; set; }

    public double? Max { get; set; }
}

/// <summary>A floor or ceiling: a percentile of the base's own row projections on the neutral prompts, or a coefficient.</summary>
public sealed class Bound
{
    public double? Percentile { get; set; }

    public double? Z { get; set; }
}

public sealed class TraitSource
{
    public string Kind { get; set; } = "";

    /// <summary>builtin: the catalogue id.</summary>
    public string? Id { get; set; }

    /// <summary>roles: a role-list artefact file (the layout of <c>personas/builtin/assistant-axis.json</c>).</summary>
    public string? File { get; set; }

    /// <summary>describe: the trait's description, and how much the generator writes.</summary>
    public string? Description { get; set; }

    public int? Pairs { get; set; }

    public int? Questions { get; set; }

    public int? Rollouts { get; set; }

    /// <summary>examples: the file of prompts (or {prompt, reply} lines) that show the trait.</summary>
    public string? Positive { get; set; }

    /// <summary>examples: the file that does not.</summary>
    public string? Negative { get; set; }

    /// <summary>import: a probe or directions file (amql-probe-v1).</summary>
    public string? Probe { get; set; }

    /// <summary>import: another spec's vectors.safetensors for the same model.</summary>
    public string? Vectors { get; set; }

    /// <summary>import from vectors: the trait's name there (default: this trait's).</summary>
    public string? Trait { get; set; }

    /// <summary>compose: Σ scale·m of other traits' raw vectors.</summary>
    public List<ComposeTerm>? Terms { get; set; }

    /// <summary>compose: traits whose directions are removed afterwards, Gram–Schmidt in this order.</summary>
    public List<string>? ProjectOut { get; set; }
}

public sealed class ComposeTerm
{
    public string Trait { get; set; } = "";

    public double Scale { get; set; } = 1;
}

/// <summary>A tap choice: a name (<c>best</c>, <c>all</c>, <c>all-incremental</c>) or a list of tap ids.</summary>
public sealed class TapChoice
{
    public string? Named { get; set; }

    public List<int>? List { get; set; }
}

public sealed class TapsSpec
{
    public TapChoice? Loss { get; set; }

    public TapChoice? Steer { get; set; }

    public List<int>? Exclude { get; set; }
}

public sealed class PromptsSpec
{
    public string? Persona { get; set; }

    public string? Neutral { get; set; }

    public HeldOutSpec? HeldOut { get; set; }
}

public sealed class HeldOutSpec
{
    public double Share { get; set; } = 0.25;

    public int Seed { get; set; }
}

public sealed class JudgeSpec
{
    public string? Server { get; set; }

    public string? Model { get; set; }

    public double? CoherenceFloor { get; set; }
}

public sealed class VectorsRef
{
    public string File { get; set; } = "";

    public string? Sha256 { get; set; }

    public VectorsModel? Model { get; set; }
}

public sealed class VectorsModel
{
    public int Hidden { get; set; }

    public int Taps { get; set; }

    /// <summary>The hash of the container's weight segments the vectors were taken from.</summary>
    public string? Weights { get; set; }
}
