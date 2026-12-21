using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Gui.Persona;

// What the Persona page reads and never computes (docs/persona-vectors.md, sections 5 and 6): a profile
// (*.persona-profile.json, persona profile), a saved measurement (persona measure --save, amql-persona-measure-v1) and
// the persona lines of a run's train.log.jsonl. UI-free; the tests compile this file.

/// <summary>A value with its 95% interval (the profile's bootstrap over questions).</summary>
public readonly record struct Ranged(double Value, double? Low, double? High);

/// <summary>One trait of a profile.</summary>
public sealed record ProfileTrait(string Name, string Sense, string Status, Ranged? Behaviour, double? Coherence, Ranged? U,
    double? UNeutral, Ranged? Implied, int? Tap, double? HeldOutAuc, double? AbsentScore, double? PresentScore, double? FitR2);

/// <summary>One trait of a profile's <c>against</c> block: B's difference from A, and for a base and its fine-tune the
/// shift in spec units, the vector's cosine and the share the profiled traits explain.</summary>
public sealed record ProfileDifference(string Name, double? Behaviour, bool BehaviourShown, double? U, bool UShown, double? Shift,
    double? Cosine, bool Turned, double? Explained);

/// <summary>A profile file, as the Measured and Compare views show it.</summary>
public sealed class PersonaProfileView
{
    public string Path { get; init; } = "";

    public string Model { get; init; } = "";

    public string? Patch { get; init; }

    public int? Hidden { get; init; }

    public int? Taps { get; init; }

    public string? ArtefactsSha { get; init; }

    public string? Judge { get; init; }

    public double? JudgeSelfAgreement { get; init; }

    public IReadOnlyList<ProfileTrait> Traits { get; init; } = [];

    /// <summary>The assistant axis panel: separation (d′), how readily it leaves (share in role), drift per turn by
    /// conversation type (null until the conversations exist), share of rows below the floor.</summary>
    public double? AxisSeparation { get; init; }

    public double? AxisLeaves { get; init; }

    public IReadOnlyDictionary<string, double>? AxisDrift { get; init; }

    public double? AxisBelowFloor { get; init; }

    public string? AgainstPath { get; init; }

    public IReadOnlyList<ProfileDifference> Against { get; init; } = [];

    public ProfileTrait? Trait(string name) => Traits.FirstOrDefault(t => t.Name == name);

    /// <summary>Reads a profile; throws <see cref="FormatException"/> with what is wrong.</summary>
    public static PersonaProfileView Load(string path) => Parse(File.ReadAllText(path), path);

    public static PersonaProfileView Parse(string json, string path = "")
    {
        if (JsonRead.Parse(json) is not JsonObject root || root["traits"] is not JsonArray traits)
        {
            throw new FormatException("not a persona profile (it has no traits list)");
        }
        var list = new List<ProfileTrait>();
        foreach (var t in traits.OfType<JsonObject>())
        {
            var b = t["behaviour"] as JsonObject;
            var a = t["activation"] as JsonObject;
            var p = t["poles"] as JsonObject;
            list.Add(new ProfileTrait(
                JsonRead.Str(t, "name") ?? "", JsonRead.Str(t, "sense") ?? "", JsonRead.Str(t, "status") ?? "",
                JsonRead.Range(b, "score", "low", "high"), JsonRead.Num(b, "coherence"),
                JsonRead.Range(a, "u", "low", "high"), JsonRead.Num(a, "uNeutral"),
                JsonRead.Range(a, "impliedScore", "impliedLow", "impliedHigh"),
                (int?)JsonRead.Num(a, "tap"), JsonRead.Num(a, "heldOutAuc"),
                JsonRead.Num(p, "absentScore"), JsonRead.Num(p, "presentScore"), JsonRead.Num(p, "fitR2")));
        }
        var axis = root["assistant"] as JsonObject;
        Dictionary<string, double>? drift = null;
        if (axis?["driftPerTurn"] is JsonObject d)
        {
            drift = new Dictionary<string, double>(StringComparer.Ordinal);
            foreach (var (k, v) in d)
            {
                if (JsonRead.Value(v) is { } x)
                {
                    drift[k] = x;
                }
            }
        }
        var diffs = new List<ProfileDifference>();
        var against = root["against"] as JsonObject;
        foreach (var t in (against?["traits"] as JsonArray ?? []).OfType<JsonObject>())
        {
            var bd = t["behaviour"] as JsonObject;
            var ud = t["u"] as JsonObject;
            diffs.Add(new ProfileDifference(JsonRead.Str(t, "name") ?? "",
                JsonRead.Num(bd, "difference"), JsonRead.Bool(bd, "shown") == true,
                JsonRead.Num(ud, "difference"), JsonRead.Bool(ud, "shown") == true,
                JsonRead.Num(t, "shift"), JsonRead.Num(t, "cosine"), JsonRead.Bool(t, "turned") == true, JsonRead.Num(t, "explained")));
        }
        var model = root["model"] as JsonObject;
        var judge = root["judge"] as JsonObject;
        return new PersonaProfileView
        {
            Path = path,
            Model = JsonRead.Str(model, "name") ?? System.IO.Path.GetFileName(path),
            Patch = JsonRead.Str(model, "patch"),
            Hidden = (int?)JsonRead.Num(model, "hidden"),
            Taps = (int?)JsonRead.Num(model, "taps"),
            ArtefactsSha = JsonRead.Str(root["artefacts"] as JsonObject, "sha256"),
            Judge = JsonRead.Str(judge, "model") is { } jm ? jm + (JsonRead.Str(judge, "server") is { } js ? " at " + js : "") : null,
            JudgeSelfAgreement = JsonRead.Num(judge, "selfAgreement"),
            Traits = list,
            AxisSeparation = JsonRead.Num(axis, "separation"),
            AxisLeaves = JsonRead.Num(axis, "leaves"),
            AxisDrift = drift,
            AxisBelowFloor = JsonRead.Num(axis, "belowFloor"),
            AgainstPath = JsonRead.Str(against, "profile"),
            Against = diffs,
        };
    }

    /// <summary>
    /// Why two profiles cannot be put on one set of tracks (Compare refuses them as <c>--against</c> does), or null:
    /// different artefact versions, or different judges where both name one (behaviour scores compare only under one
    /// judge).
    /// </summary>
    public static string? CompareProblem(PersonaProfileView a, PersonaProfileView b)
    {
        if (a.ArtefactsSha is { } x && b.ArtefactsSha is { } y && x != y)
        {
            return "the two profiles were made from different versions of the shipped artefacts, so their numbers are not on one scale: profile both again with this build";
        }
        if (a.Judge is { } ja && b.Judge is { } jb && ja != jb)
        {
            return $"the two profiles were judged by different models ({ja}; {jb}): behaviour scores compare only under one judge";
        }
        return null;
    }
}

/// <summary>A saved measurement (<c>persona measure --save</c>, <c>amql-persona-measure-v1</c>): its rows by name.</summary>
public sealed class PersonaMeasureView
{
    public sealed record Row(string Name, string Kind, double? Score, string Verdict, string Detail);

    public string Path { get; init; } = "";

    public string? SpecHash { get; init; }

    public string? Mode { get; init; }

    public string? Container { get; init; }

    public string? Judge { get; init; }

    public IReadOnlyList<Row> Rows { get; init; } = [];

    /// <summary>The mean z of a trait on the held-out persona prompts (row <c>z:&lt;trait&gt;</c>), in the spec's units.</summary>
    public double? Z(string trait) => Score("z:" + trait);

    /// <summary>The judged trait score (row <c>judge:&lt;trait&gt;</c>), 0–100.</summary>
    public double? Judged(string trait) => Score("judge:" + trait);

    public double? Score(string row) => Rows.FirstOrDefault(r => r.Name == row)?.Score;

    public string? Verdict(string row) => Rows.FirstOrDefault(r => r.Name == row)?.Verdict;

    /// <summary>True when every row passed or was skipped (the command's exit code 0).</summary>
    public bool Passed => Rows.All(r => r.Verdict is "pass" or "skipped" or "warn");

    public static PersonaMeasureView Load(string path) => Parse(File.ReadAllText(path), path);

    public static PersonaMeasureView Parse(string json, string path = "")
    {
        if (JsonRead.Parse(json) is not JsonObject root || JsonRead.Str(root, "kind") != "amql-persona-measure-v1")
        {
            throw new FormatException("not a persona measure file (amql-persona-measure-v1)");
        }
        var rows = (root["rows"] as JsonArray ?? []).OfType<JsonObject>()
            .Select(r => new Row(JsonRead.Str(r, "name") ?? "", JsonRead.Str(r, "kind") ?? "", JsonRead.Num(r, "score"), JsonRead.Str(r, "verdict") ?? "", JsonRead.Str(r, "detail") ?? ""))
            .ToList();
        var judge = root["judge"] as JsonObject;
        return new PersonaMeasureView
        {
            Path = path,
            SpecHash = JsonRead.Str(root, "spec"),
            Mode = JsonRead.Str(root, "mode"),
            Container = JsonRead.Str(root, "container"),
            Judge = JsonRead.Str(judge, "model"),
            Rows = rows,
        };
    }
}

/// <summary>
/// The persona lines of a run's <c>train.log.jsonl</c> (section 5, "Logs and checkpoints"): the spec hash a run started
/// with, each trait's held-out z at every <c>persona-eval</c> (the page's "now" dot, sparkline and trail) and the
/// <c>persona-drift</c> warnings. The field names are the trainer's (PersonaTrainer: persona-start, persona-eval,
/// persona-drift), read leniently (see <see cref="ParseLine"/>).
/// </summary>
public sealed class PersonaRunLog
{
    public sealed record Point(int Step, double Z);

    public sealed record Drift(int Step, string Trait, double? Z, int? LastInside);

    public string? SpecHash { get; private set; }

    public string? Mode { get; private set; }

    public Dictionary<string, List<Point>> Series { get; } = new(StringComparer.Ordinal);

    public List<Drift> Drifts { get; } = new();

    public double? Latest(string trait) => Series.TryGetValue(trait, out var s) && s.Count > 0 ? s[^1].Z : null;

    public (double Low, double High)? Trail(string trait) =>
        Series.TryGetValue(trait, out var s) && s.Count > 0 ? (s.Min(p => p.Z), s.Max(p => p.Z)) : null;

    public static PersonaRunLog Read(string logPath)
    {
        var log = new PersonaRunLog();
        if (!File.Exists(logPath))
        {
            return log;
        }
        using var stream = new FileStream(logPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var reader = new StreamReader(stream);
        while (reader.ReadLine() is { } line)
        {
            log.ParseLine(line);
        }
        return log;
    }

    /// <summary>
    /// One log line. <c>persona-start</c>: <c>spec</c> (the spec's hash) and <c>mode</c>. <c>persona-eval</c>: a
    /// <c>traits</c> list, each with <c>trait</c> (or <c>name</c>) and <c>z</c>, the held-out z on the persona prompts at
    /// the first loss tap (or a <c>traits</c> object by name). <c>persona-drift</c>: <c>trait</c>, <c>z</c>,
    /// <c>lastInside</c>. Anything else is skipped.
    /// </summary>
    public void ParseLine(string line)
    {
        if (line.Length == 0 || line[0] != '{' || JsonRead.Parse(line) is not JsonObject o)
        {
            return;
        }
        int step = (int?)JsonRead.Num(o, "step") ?? 0;
        switch (JsonRead.Str(o, "kind") ?? JsonRead.Str(o, "event"))
        {
            case "persona-start":
                SpecHash = JsonRead.Str(o, "spec") ?? JsonRead.Str(o, "specHash");
                Mode = JsonRead.Str(o, "mode");
                break;
            case "persona-eval":
                foreach (var (name, t) in Traits(o["traits"]))
                {
                    if ((JsonRead.Num(t, "z") ?? JsonRead.Num(t, "persona")) is { } z)
                    {
                        if (!Series.TryGetValue(name, out var s))
                        {
                            Series[name] = s = new List<Point>();
                        }
                        s.Add(new Point(step, z));
                    }
                }
                break;
            case "persona-drift":
                if (JsonRead.Str(o, "trait") is { } trait)
                {
                    Drifts.Add(new Drift(step, trait, JsonRead.Num(o, "z"), (int?)JsonRead.Num(o, "lastInside")));
                }
                break;
        }
    }

    private static IEnumerable<(string, JsonObject?)> Traits(JsonNode? n)
    {
        if (n is JsonObject byName)
        {
            foreach (var (k, v) in byName)
            {
                yield return (k, v as JsonObject);
            }
        }
        else if (n is JsonArray list)
        {
            foreach (var t in list.OfType<JsonObject>())
            {
                if ((JsonRead.Str(t, "trait") ?? JsonRead.Str(t, "name")) is { } name)
                {
                    yield return (name, t);
                }
            }
        }
    }
}

/// <summary>Small JSON readers that never throw on a missing or mistyped field.</summary>
internal static class JsonRead
{
    public static JsonNode? Parse(string text)
    {
        try
        {
            return JsonNode.Parse(text, documentOptions: new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public static string? Str(JsonObject? o, string name) =>
        o?[name] is JsonValue v && v.TryGetValue(out string? s) ? s : null;

    public static double? Num(JsonObject? o, string name) => Value(o?[name]);

    public static double? Value(JsonNode? n)
    {
        if (n is not JsonValue v)
        {
            return null;
        }
        if (v.TryGetValue(out double d))
        {
            return double.IsFinite(d) ? d : null;
        }
        return v.TryGetValue(out string? s) && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out d) ? d : null;
    }

    public static bool? Bool(JsonObject? o, string name) => o?[name] is JsonValue v && v.TryGetValue(out bool b) ? b : null;

    public static Ranged? Range(JsonObject? o, string value, string low, string high) =>
        Num(o, value) is { } x ? new Ranged(x, Num(o, low), Num(o, high)) : null;
}
