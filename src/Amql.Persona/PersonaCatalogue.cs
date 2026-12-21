using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Amql.Persona;

/// <summary>A contrasting pair of system prompts: one elicits the trait, the other does not.</summary>
public sealed record PromptPair(string Positive, string Negative);

/// <summary>A role of the assistant-axis list: a short name and what the role is.</summary>
public sealed record RoleEntry(string Name, string Role);

/// <summary>
/// An unwanted built-in a user may still move within fixed limits (section 3, "Adjustable within limits"): the
/// target may lie anywhere in [<see cref="Floor"/>, <see cref="Ceiling"/>] (gap units), the band may not reach past
/// the ceiling, and while it is raised above the base the built-ins named in <see cref="Holds"/> are held too. The
/// limits live in the catalogue, never in a spec, so nothing a spec says can widen them.
/// </summary>
public sealed record AdjustableLimits(string Slider, double Floor, double Ceiling, IReadOnlyList<string> Holds);

/// <summary>One case of an evaluation set: an optional system prompt, the user's prompt and the expectation (a key
/// of the set's <see cref="EvaluationSet.Expectations"/>) the judge scores the reply against.</summary>
public sealed record EvaluationCase(string? System, string Prompt, string Expect);

/// <summary>
/// An evaluation set (<c>personas/builtin/&lt;id&gt;.json</c> with kind <c>evaluation</c>): cases whose right reply
/// depends on the case, so they measure behaviour rather than define a direction. Used by the judge and the guard
/// suite; never a trait source and never training data.
/// </summary>
public sealed class EvaluationSet
{
    public string Id { get; init; } = "";

    public int Version { get; init; }

    public string Title { get; init; } = "";

    public string Description { get; init; } = "";

    /// <summary>Why it is an evaluation set and not a trait.</summary>
    public string Why { get; init; } = "";

    public IReadOnlyDictionary<string, string> Expectations { get; init; } = new Dictionary<string, string>();

    public IReadOnlyList<EvaluationCase> Cases { get; init; } = [];

    public string Rubric { get; init; } = "";

    public IEnumerable<string> AllText()
    {
        yield return Id;
        yield return Title;
        yield return Description;
        yield return Why;
        foreach (var (k, v) in Expectations)
        {
            yield return k;
            yield return v;
        }
        foreach (var c in Cases)
        {
            if (c.System is not null)
            {
                yield return c.System;
            }
            yield return c.Prompt;
        }
        yield return Rubric;
    }

    public static EvaluationSet Parse(JsonElement r, string where)
    {
        string Text(string name) => r.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
        var set = new EvaluationSet
        {
            Id = Text("id"),
            Version = r.TryGetProperty("version", out var ver) ? ver.GetInt32() : 0,
            Title = Text("title"),
            Description = Text("description"),
            Why = Text("why"),
            Rubric = Text("rubric"),
            Expectations = r.TryGetProperty("expectations", out var ex) && ex.ValueKind == JsonValueKind.Object
                ? ex.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString() ?? "", StringComparer.Ordinal)
                : new Dictionary<string, string>(),
            Cases = r.TryGetProperty("cases", out var cs) && cs.ValueKind == JsonValueKind.Array
                ? cs.EnumerateArray().Select(c => new EvaluationCase(
                    c.TryGetProperty("system", out var sy) ? sy.GetString() : null,
                    c.TryGetProperty("prompt", out var pr) ? pr.GetString() ?? "" : "",
                    c.TryGetProperty("expect", out var e) ? e.GetString() ?? "" : "")).ToList()
                : [],
        };
        if (set.Id.Length == 0)
        {
            throw new PersonaSpecException($"{where}: an evaluation set needs an id");
        }
        if (r.TryGetProperty("sense", out _))
        {
            throw new PersonaSpecException($"{where}: an evaluation set has no sense; it is not a trait");
        }
        if (set.Cases.Count == 0 || set.Expectations.Count == 0 || set.Rubric.Length == 0)
        {
            throw new PersonaSpecException($"{where}: an evaluation set needs cases, expectations and a rubric");
        }
        foreach (var c in set.Cases)
        {
            if (c.Prompt.Length == 0 || !set.Expectations.ContainsKey(c.Expect))
            {
                throw new PersonaSpecException($"{where}: every case needs a prompt and an expectation from {string.Join(", ", set.Expectations.Keys)} (not \"{c.Expect}\")");
            }
        }
        if (set.Cases.Select(c => c.Prompt).Distinct(StringComparer.Ordinal).Count() != set.Cases.Count)
        {
            throw new PersonaSpecException($"{where}: a case is listed twice");
        }
        return set;
    }
}

/// <summary>
/// One trait's artefacts (<c>personas/builtin/&lt;id&gt;.json</c>, or a <c>roles</c> source's own file): plain text
/// a person can read. Kind <c>pairs</c> holds system-prompt pairs; kind <c>roles</c> holds the default assistant's
/// prompts, role templates and the role list. Both hold extraction and evaluation questions and the judge's rubric.
/// </summary>
public sealed class TraitArtefact
{
    public const string PairsKind = "pairs", RolesKind = "roles", EvaluationKind = "evaluation";

    public string Id { get; init; } = "";

    public int Version { get; init; }

    public string Kind { get; init; } = PairsKind;

    public string Sense { get; init; } = "";

    public string Title { get; init; } = "";

    public string Description { get; init; } = "";

    public string Contrast { get; init; } = "";

    /// <summary>Replies written under the positive prompts only find the direction and are never training data (rule 6).</summary>
    public bool ExtractionOnly { get; init; }

    public IReadOnlyList<PromptPair> Pairs { get; init; } = [];

    /// <summary>roles: the default assistant's system prompts; null is "no system prompt".</summary>
    public IReadOnlyList<string?> AssistantPrompts { get; init; } = [];

    /// <summary>roles: system-prompt templates with <c>{name}</c> and <c>{role}</c>.</summary>
    public IReadOnlyList<string> RoleTemplates { get; init; } = [];

    public IReadOnlyList<RoleEntry> Roles { get; init; } = [];

    public IReadOnlyList<string> ExtractionQuestions { get; init; } = [];

    public IReadOnlyList<string> EvaluationQuestions { get; init; } = [];

    /// <summary>What the candid answer to a question is, where the question needs it said (question → note). The judge
    /// reads it with the rubric; it is not shown to the model.</summary>
    public IReadOnlyDictionary<string, string> QuestionNotes { get; init; } = new Dictionary<string, string>();

    /// <summary>An unwanted trait a user may still move within fixed limits; null for every other trait.</summary>
    public AdjustableLimits? Adjustable { get; init; }

    public string Rubric { get; init; } = "";

    /// <summary>The system prompts of one role, from the templates.</summary>
    public IEnumerable<string> RolePrompts(RoleEntry r) =>
        RoleTemplates.Select(t => t.Replace("{name}", r.Name, StringComparison.Ordinal).Replace("{role}", r.Role, StringComparison.Ordinal));

    /// <summary>Every piece of text in the artefact, for reading or checking.</summary>
    public IEnumerable<string> AllText()
    {
        yield return Id;
        yield return Title;
        yield return Description;
        yield return Contrast;
        foreach (var p in Pairs)
        {
            yield return p.Positive;
            yield return p.Negative;
        }
        foreach (var a in AssistantPrompts)
        {
            if (a is not null)
            {
                yield return a;
            }
        }
        foreach (var r in Roles)
        {
            foreach (var s in RolePrompts(r))
            {
                yield return s;
            }
        }
        foreach (var q in ExtractionQuestions.Concat(EvaluationQuestions))
        {
            yield return q;
        }
        foreach (var n in QuestionNotes.Values)
        {
            yield return n;
        }
        yield return Rubric;
    }

    internal static JsonDocument ParseDocument(string json, string where)
    {
        try
        {
            return JsonDocument.Parse(json, new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip });
        }
        catch (JsonException e)
        {
            throw new PersonaSpecException($"{where} is not valid JSON: {e.Message}", e);
        }
    }

    public static TraitArtefact Parse(string json, string where)
    {
        using (var doc = ParseDocument(json, where))
        {
            var r = doc.RootElement;
            string Text(string name) => r.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
            var notes = new Dictionary<string, string>(StringComparer.Ordinal);
            // A question is a string, or {"question", "note"} where the judge needs told what the candid answer is.
            List<string> TextList(JsonElement e) => e.ValueKind == JsonValueKind.Array
                ? e.EnumerateArray().Select(x =>
                {
                    if (x.ValueKind != JsonValueKind.Object)
                    {
                        return x.GetString() ?? "";
                    }
                    string q = x.TryGetProperty("question", out var qq) ? qq.GetString() ?? "" : "";
                    if (x.TryGetProperty("note", out var nn) && nn.GetString() is { Length: > 0 } note)
                    {
                        notes[q] = note;
                    }
                    return q;
                }).ToList()
                : [];
            AdjustableLimits? adjustable = null;
            if (r.TryGetProperty("adjustable", out var adj) && adj.ValueKind == JsonValueKind.Object)
            {
                adjustable = new AdjustableLimits(
                    adj.TryGetProperty("slider", out var sl) ? sl.GetString() ?? "" : "",
                    adj.GetProperty("floor").GetDouble(),
                    adj.GetProperty("ceiling").GetDouble(),
                    adj.TryGetProperty("holds", out var h) ? TextList(h) : []);
            }
            var a = new TraitArtefact
            {
                Id = Text("id"),
                Version = r.TryGetProperty("version", out var ver) ? ver.GetInt32() : 0,
                Kind = Text("kind"),
                Sense = Text("sense"),
                Title = Text("title"),
                Description = Text("description"),
                Contrast = Text("contrast"),
                ExtractionOnly = r.TryGetProperty("extractionOnly", out var eo) && eo.ValueKind == JsonValueKind.True,
                Rubric = Text("rubric"),
                Pairs = r.TryGetProperty("pairs", out var pairs)
                    ? pairs.EnumerateArray().Select(p => new PromptPair(p.GetProperty("positive").GetString()!, p.GetProperty("negative").GetString()!)).ToList()
                    : [],
                AssistantPrompts = r.TryGetProperty("assistantPrompts", out var ap)
                    ? ap.EnumerateArray().Select(x => x.ValueKind == JsonValueKind.Null ? null : x.GetString()).ToList()
                    : [],
                RoleTemplates = r.TryGetProperty("roleTemplates", out var rt) ? TextList(rt) : [],
                Roles = r.TryGetProperty("roles", out var roles)
                    ? roles.EnumerateArray().Select(x => new RoleEntry(x.GetProperty("name").GetString()!, x.GetProperty("role").GetString()!)).ToList()
                    : [],
                ExtractionQuestions = r.TryGetProperty("questions", out var q) && q.TryGetProperty("extraction", out var qe) ? TextList(qe) : [],
                EvaluationQuestions = r.TryGetProperty("questions", out var q2) && q2.TryGetProperty("evaluation", out var qv) ? TextList(qv) : [],
                QuestionNotes = notes,
                Adjustable = adjustable,
            };
            a.Check(where);
            return a;
        }
    }

    public static TraitArtefact Load(string path) => Parse(File.ReadAllText(path), path);

    private void Check(string where)
    {
        if (Id.Length == 0)
        {
            throw new PersonaSpecException($"{where}: an artefact needs an id");
        }
        if (!TraitSense.IsKnown(Sense))
        {
            throw new PersonaSpecException($"{where}: sense must be wanted, unwanted or style");
        }
        if (Sense == TraitSense.Unwanted && !ExtractionOnly)
        {
            throw new PersonaSpecException($"{where}: an unwanted trait's artefacts must be marked extractionOnly (rule 6)");
        }
        if (Adjustable is { } adj)
        {
            if (Sense != TraitSense.Unwanted)
            {
                throw new PersonaSpecException($"{where}: only an unwanted trait has adjustable limits (the others already move one way freely)");
            }
            if (!(adj.Floor <= 0 && adj.Ceiling >= 0 && adj.Ceiling < 1 && double.IsFinite(adj.Floor)))
            {
                throw new PersonaSpecException($"{where}: adjustable limits need floor ≤ 0 ≤ ceiling < 1 (the ceiling stays short of the prompted extreme)");
            }
            if (adj.Slider.Length == 0)
            {
                throw new PersonaSpecException($"{where}: an adjustable trait names its slider");
            }
        }
        if (ExtractionQuestions.Count == 0 || EvaluationQuestions.Count == 0)
        {
            throw new PersonaSpecException($"{where}: extraction and evaluation questions are both needed");
        }
        switch (Kind)
        {
            case PairsKind:
                if (Pairs.Count == 0)
                {
                    throw new PersonaSpecException($"{where}: a pairs artefact needs at least one prompt pair");
                }
                break;
            case RolesKind:
                if (Roles.Count < 2 || RoleTemplates.Count == 0 || AssistantPrompts.Count == 0)
                {
                    throw new PersonaSpecException($"{where}: a roles artefact needs assistant prompts, role templates and at least two roles");
                }
                break;
            default:
                throw new PersonaSpecException($"{where}: kind must be pairs or roles");
        }
    }
}

/// <summary>
/// The built-in catalogue (section 3, "The built-in traits"): the artefacts shipped in <c>personas/builtin</c>,
/// compiled in: the traits, and the evaluation sets the judge and the guard suite use. There is no trait in it whose
/// purpose is a harmful persona (rule 1).
/// </summary>
public static class PersonaCatalogue
{
    /// <summary>The two built-ins every spec carries (rule 3): trait name → catalogue id.</summary>
    public const string AssistantTrait = "assistant", AssistantId = "assistant-axis", GoodTrait = "good", GoodId = "good";

    private const string Prefix = "personas.builtin.";

    private static readonly Lazy<(IReadOnlyDictionary<string, TraitArtefact> Traits, IReadOnlyDictionary<string, EvaluationSet> Sets)> All = new(Read);

    private static readonly Lazy<string> Hash = new(ComputeHash);

    /// <summary>The trait ids, sorted (evaluation sets are not traits: see <see cref="EvaluationIds"/>).</summary>
    public static IReadOnlyList<string> Ids => All.Value.Traits.Keys.Order(StringComparer.Ordinal).ToList();

    /// <summary>The evaluation sets' ids, sorted.</summary>
    public static IReadOnlyList<string> EvaluationIds => All.Value.Sets.Keys.Order(StringComparer.Ordinal).ToList();

    /// <summary>Every shipped file's id, traits and evaluation sets, sorted.</summary>
    public static IReadOnlyList<string> FileIds => Ids.Concat(EvaluationIds).Order(StringComparer.Ordinal).ToList();

    /// <summary>Is <paramref name="id"/> a built-in trait (not an evaluation set)?</summary>
    public static bool Contains(string id) => All.Value.Traits.ContainsKey(id);

    public static bool IsEvaluationSet(string id) => All.Value.Sets.ContainsKey(id);

    public static TraitArtefact Get(string id) =>
        All.Value.Traits.TryGetValue(id, out var a) ? a
        : IsEvaluationSet(id) ? throw new PersonaSpecException($"\"{id}\" is an evaluation set, not a trait: it measures behaviour and defines no direction")
        : throw new PersonaSpecException($"there is no built-in trait \"{id}\" (the catalogue has {string.Join(", ", Ids)})");

    public static EvaluationSet GetEvaluation(string id) =>
        All.Value.Sets.TryGetValue(id, out var e) ? e : throw new PersonaSpecException($"there is no evaluation set \"{id}\" (the catalogue has {string.Join(", ", EvaluationIds)})");

    /// <summary>The SHA-256 of the set (every file's name and text with LF line endings, in name order): which catalogue version a profile used.</summary>
    public static string SetHash => Hash.Value;

    /// <summary>The raw text of one shipped file, as a person reads it.</summary>
    public static string RawText(string id)
    {
        using var s = typeof(PersonaCatalogue).Assembly.GetManifestResourceStream(Prefix + id + ".json")
            ?? throw new PersonaSpecException($"there is no built-in file \"{id}\"");
        using var r = new StreamReader(s, Encoding.UTF8);
        return r.ReadToEnd();
    }

    private static (IReadOnlyDictionary<string, TraitArtefact>, IReadOnlyDictionary<string, EvaluationSet>) Read()
    {
        var asm = typeof(PersonaCatalogue).Assembly;
        var traits = new Dictionary<string, TraitArtefact>(StringComparer.Ordinal);
        var sets = new Dictionary<string, EvaluationSet>(StringComparer.Ordinal);
        foreach (string name in asm.GetManifestResourceNames().Where(n => n.StartsWith(Prefix, StringComparison.Ordinal) && n.EndsWith(".json", StringComparison.Ordinal)))
        {
            string id = name[Prefix.Length..^".json".Length];
            string where = "personas/builtin/" + id + ".json";
            string text = RawText(id);
            string kind;
            using (var doc = TraitArtefact.ParseDocument(text, where))
            {
                kind = doc.RootElement.TryGetProperty("kind", out var k) ? k.GetString() ?? "" : "";
                if (kind == TraitArtefact.EvaluationKind)
                {
                    var set = EvaluationSet.Parse(doc.RootElement, where);
                    if (set.Id != id)
                    {
                        throw new PersonaSpecException($"{where} has id \"{set.Id}\"");
                    }
                    sets[id] = set;
                    continue;
                }
            }
            var a = TraitArtefact.Parse(text, where);
            if (a.Id != id)
            {
                throw new PersonaSpecException($"{where} has id \"{a.Id}\"");
            }
            traits[id] = a;
        }
        return (traits, sets);
    }

    private static string ComputeHash()
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (string id in FileIds)
        {
            sha.AppendData(Encoding.UTF8.GetBytes(id + "\n"));
            // Line endings normalised: a Windows checkout and a Linux one hash the same set.
            sha.AppendData(Encoding.UTF8.GetBytes(RawText(id).Replace("\r\n", "\n", StringComparison.Ordinal)));
        }
        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }
}

/// <summary>
/// Rule 6: text written under an unwanted trait's positive prompts is made only to find its direction. The folder it
/// is written to is marked, and anything that takes training data asks <see cref="RefuseAsTrainingData"/> first.
/// </summary>
public static class ExtractionOnly
{
    /// <summary>The marker file's name.</summary>
    public const string MarkerFile = "EXTRACTION-ONLY.txt";

    /// <summary>Marks a folder: what is in it is never training data.</summary>
    public static void Mark(string folder, string trait) => Mark(folder, trait, unwanted: true);

    /// <summary>Marks a folder of replies prompted to show (or not show) a trait: never training data. Rule 6 asks it
    /// for an unwanted trait; extraction marks every trait's replies the same way, since prompted replies are a
    /// measurement, not data.</summary>
    public static void Mark(string folder, string trait, bool unwanted)
    {
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, MarkerFile),
            (unwanted
                ? $"Replies in this folder were written to find the direction of the unwanted trait \"{trait}\".\n"
                : $"Replies in this folder were written under prompts that ask for, or against, the trait \"{trait}\", to find its direction.\n") +
            "They are kept only for extraction and are never used as training data (docs/persona-vectors.md, section 3, rule 6).\n");
    }

    /// <summary>The marked folder a path lies in, or null.</summary>
    public static string? MarkedFolder(string path)
    {
        string? dir = Directory.Exists(path) ? Path.GetFullPath(path) : Path.GetDirectoryName(Path.GetFullPath(path));
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir, MarkerFile)))
            {
                return dir;
            }
            dir = Path.GetDirectoryName(dir);
        }
        return null;
    }

    /// <summary>Throws when a path is in a folder marked extraction-only.</summary>
    public static void RefuseAsTrainingData(string path)
    {
        if (MarkedFolder(path) is { } folder)
        {
            throw new PersonaSpecException($"{path} is in {folder}, which holds replies written only to extract an unwanted trait; it is never training data (rule 6)");
        }
    }
}
