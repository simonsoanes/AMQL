using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Entail;

namespace Amql.Cli;

// ── entail self-train: data for teaching a model when to call its own Entail programs ──
//
// Everything here is functional: no model is asked anything. A program's interface (what its
// inputs mean and how a person would say them) comes from a declarative interface file; the
// program itself is explored with the interpreter, every example is encoded, executed and
// checked, and the labels, prompts and splits are derived from the run. The model only enters
// later, as the student being trained (Program.EntailSelfTrain.cs).

/// <summary>What a program is, as far as calling it goes.</summary>
public enum EntailCallKind
{
    /// <summary>Reads a frame and writes an answer: examples can be executed.</summary>
    Callable,
    /// <summary>Masks, prefers, repeats or bans tokens: it shapes a reply, it answers nothing.</summary>
    Controller,
    /// <summary>Says nothing at all.</summary>
    Silent,
}

/// <summary>One event a person can report, as the interface file declares it.</summary>
/// <remarks><c>First</c>: a history begins with it. <c>Once</c>: it appears at most once.</remarks>
public sealed record SelfTrainEvent(string Role, string Encode, IReadOnlyList<string> Phrases, bool Required, bool First, bool Once = false);

/// <summary>A scenario family: the words that fill a phrase's other placeholders. Families are the unit of splitting.</summary>
public sealed record SelfTrainDomain(string Family, IReadOnlyDictionary<string, IReadOnlyList<string>> Words);

/// <summary>
/// A program's declared interface: a bounded mapping from typed events to the program's tokens, and
/// the phrases people use for them. Encodings are literal text with <c>{slot}</c> value placeholders
/// only; nothing in the file is evaluated.
/// </summary>
public sealed record SelfTrainInterface(
    string Program, string Label, string Description, string Frame,
    string QueryEncode, IReadOnlyList<string> QueryPhrases,
    IReadOnlyList<SelfTrainEvent> Events,
    IReadOnlyDictionary<string, (int Min, int Max)> Values,
    int MinEvents, int MaxEvents,
    IReadOnlyList<SelfTrainDomain> Domains,
    IReadOnlyList<string> Invalid,
    IReadOnlyList<string> Noise,
    string SourcePath,
    string? Needs = null,
    string? Constants = null)
{
    private static readonly Regex Slot = new(@"\{([A-Za-z_][A-Za-z0-9_]*)\}", RegexOptions.Compiled);

    public static SelfTrainInterface Parse(string json, string path)
    {
        JsonObject o;
        try
        {
            o = JsonNode.Parse(json)?.AsObject() ?? throw new InvalidDataException("empty");
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException or InvalidDataException)
        {
            throw new InvalidDataException($"{path}: not a JSON object ({e.Message})");
        }
        string Req(JsonObject n, string key) => (string?)n[key] is { Length: > 0 } s ? s
            : throw new InvalidDataException($"{path}: '{key}' is required");
        List<string> Strings(JsonNode? n, string key, bool required = true)
        {
            var list = n?.AsArray().Select(x => (string?)x ?? "").Where(x => x.Length > 0).ToList() ?? new List<string>();
            if (required && list.Count == 0)
                throw new InvalidDataException($"{path}: '{key}' needs at least one entry");
            return list;
        }

        var values = new Dictionary<string, (int, int)>(StringComparer.Ordinal);
        foreach (var (k, v) in o["values"]?.AsObject() ?? new JsonObject())
        {
            var range = v!.AsArray();
            int min = (int)range[0]!, max = (int)range[1]!;
            if (min > max)
                throw new InvalidDataException($"{path}: value '{k}' has min > max");
            values[k] = (min, max);
        }
        var query = o["query"]?.AsObject() ?? throw new InvalidDataException($"{path}: 'query' is required");
        var events = (o["events"]?.AsArray() ?? throw new InvalidDataException($"{path}: 'events' is required"))
            .Select(e => e!.AsObject())
            .Select(e => new SelfTrainEvent(Req(e, "role"), Req(e, "encode"), Strings(e["phrases"], "phrases"),
                (bool?)e["required"] ?? false, (string?)e["position"] == "first", (bool?)e["once"] ?? false))
            .ToList();
        if (events.Count == 0)
            throw new InvalidDataException($"{path}: 'events' needs at least one entry");
        if (events.Count(e => e.First) > 1)
            throw new InvalidDataException($"{path}: only one event can be 'first'");
        var domains = (o["domains"]?.AsArray() ?? new JsonArray()).Select(d => d!.AsObject()).Select(d =>
        {
            var words = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
            foreach (var (k, v) in d)
                if (k != "family")
                    words[k] = Strings(v, k);
            return new SelfTrainDomain(Req(d, "family"), words);
        }).ToList();
        if (domains.Count == 0)
            domains.Add(new SelfTrainDomain("default", new Dictionary<string, IReadOnlyList<string>>()));
        if (domains.Select(d => d.Family).Distinct().Count() != domains.Count)
            throw new InvalidDataException($"{path}: domain families must be distinct");
        var length = o["length"]?.AsArray();
        int minEvents = length is null ? 1 : (int)length[0]!, maxEvents = length is null ? 3 : (int)length[1]!;
        if (minEvents < 1 || maxEvents < minEvents)
            throw new InvalidDataException($"{path}: 'length' must be [min >= 1, max >= min]");

        var face = new SelfTrainInterface(Req(o, "program"), (string?)o["label"] ?? Req(o, "program"), Req(o, "description"),
            (string?)o["frame"] ?? "", Req(query, "encode"), Strings(query["phrases"], "query.phrases"), events, values,
            minEvents, maxEvents, domains, Strings(o["invalid"], "invalid", required: false), Strings(o["noise"], "noise", required: false), path,
            (string?)o["needs"], (string?)o["const"]);
        face.CheckPlaceholders();
        return face;
    }

    /// <summary>Every encode placeholder is a declared value; every phrase placeholder a value or a word every domain has.</summary>
    private void CheckPlaceholders()
    {
        foreach (var text in Events.Select(e => e.Encode).Append(QueryEncode).Append(Frame))
            foreach (Match m in Slot.Matches(text))
                if (!Values.ContainsKey(m.Groups[1].Value))
                    throw new InvalidDataException($"{SourcePath}: encoding '{text}' uses {{{m.Groups[1].Value}}}, which is not a declared value");
        foreach (var text in Events.SelectMany(e => e.Phrases).Concat(QueryPhrases))
            foreach (Match m in Slot.Matches(text))
            {
                string name = m.Groups[1].Value;
                if (!Values.ContainsKey(name) && Domains.Any(d => !d.Words.ContainsKey(name)))
                    throw new InvalidDataException($"{SourcePath}: phrase '{text}' uses {{{name}}}, which is neither a value nor a word of every domain");
            }
        foreach (var e in Events)
            foreach (var phrase in e.Phrases)
                foreach (Match m in Slot.Matches(e.Encode))
                    if (!phrase.Contains("{" + m.Groups[1].Value + "}", StringComparison.Ordinal))
                        throw new InvalidDataException($"{SourcePath}: phrase '{phrase}' for '{e.Role}' does not state {{{m.Groups[1].Value}}}, which its encoding needs");
    }

    /// <summary>Literal text with each <c>{name}</c> replaced (unknown names left as they are).</summary>
    public static string Fill(string text, IReadOnlyDictionary<string, string> with) =>
        Slot.Replace(text, m => with.TryGetValue(m.Groups[1].Value, out var v) ? v : m.Value);

    public static IEnumerable<string> Placeholders(string text) => Slot.Matches(text).Select(m => m.Groups[1].Value);
}

/// <summary>A program checked for calling: its kind, alphabet, outputs and what exploration found.</summary>
public sealed record SelfTrainContract(
    string Program, EntailCallKind Kind, string? Unsupported,
    IReadOnlyList<string> Alphabet, IReadOnlyList<string> Outputs,
    int StatesSeen, IReadOnlyList<(string Input, string Output)> Probes,
    IReadOnlyList<string> Problems)
{
    public JsonObject ToJson() => new()
    {
        ["program"] = Program,
        ["kind"] = Kind.ToString().ToLowerInvariant(),
        ["unsupported"] = Unsupported,
        ["alphabet"] = new JsonArray(Alphabet.Select(a => (JsonNode)a).ToArray()),
        ["outputs"] = new JsonArray(Outputs.Select(a => (JsonNode)a).ToArray()),
        ["statesSeen"] = StatesSeen,
        ["probes"] = new JsonArray(Probes.Select(p => (JsonNode)new JsonObject { ["input"] = p.Input, ["output"] = p.Output }).ToArray()),
        ["problems"] = new JsonArray(Problems.Select(a => (JsonNode)a).ToArray()),
    };
}

/// <summary>One typed event of a history, with the words that state it.</summary>
public sealed record SelfTrainFact(string Role, IReadOnlyDictionary<string, int> Values, string Encoded, string Evidence, int Start);

/// <summary>A generated example: what the student sees, the decision it should make, and how that was checked.</summary>
public sealed record SelfTrainRecord(
    string Id, string Split, string Group, string Family, string Class, string? Candidate,
    string Request, IReadOnlyList<SelfTrainFact> Facts, string? Encoded, string? Observed,
    IReadOnlyList<string> Missing, string Kind)
{
    public JsonObject ToJson() => new()
    {
        ["id"] = Id, ["split"] = Split, ["group"] = Group, ["family"] = Family, ["class"] = Class,
        ["candidate"] = Candidate, ["kind"] = Kind, ["request"] = Request,
        ["events"] = new JsonArray(Facts.Select(f => (JsonNode)new JsonObject
        {
            ["role"] = f.Role,
            ["values"] = new JsonObject(f.Values.Select(v => KeyValuePair.Create(v.Key, (JsonNode?)v.Value))),
            ["encoded"] = f.Encoded,
            ["evidence"] = f.Evidence,
            ["start"] = f.Start,
        }).ToArray()),
        ["encoded"] = Encoded, ["observed"] = Observed,
        ["missing"] = new JsonArray(Missing.Select(m => (JsonNode)m).ToArray()),
    };
}

public sealed record SelfTrainRejection(string Program, string Reason, string Detail);

/// <summary>The labels the student answers with: one single token each, checked after the rendered prompt.</summary>
public sealed record SelfTrainLabels(IReadOnlyDictionary<string, string> ByClass)
{
    public const string Clarify = "clarify";
    public const string Normal = "normal";
}

public sealed class SelfTrainSettings
{
    public int Seed { get; init; } = 1234;
    public int TrainCount { get; init; } = 300;
    public int DevCount { get; init; } = 12;
    public int TestCount { get; init; } = 36;
    /// <summary>Attempts allowed per wanted record before a shortage is reported.</summary>
    public int AttemptsPerRecord { get; init; } = 200;
    public int ExploreDepth { get; init; } = 14;
    public int ExploreStates { get; init; } = 4000;
    public double ClassWeightClarify { get; init; } = 1.5;
    public double ClassWeightNormal { get; init; } = 2.5;
    /// <summary>Each clarification leaves its complete twin for its program's quota (minimal pairs).</summary>
    public bool Twins { get; init; } = true;
    /// <summary>Show an interface's "needs" after its description.</summary>
    public bool Needs { get; init; } = true;
    /// <summary>Chance of a distractor sentence before each event of a positive.</summary>
    public double NoiseRate { get; init; } = 0.2;
    /// <summary>Descriptions in the interfaces' order in every prompt, as inference shows them, rather than shuffled
    /// (the 2026-12-26 sweep: shuffled order cost 10 to 15 of 85 dev requests on Qwen4).</summary>
    public bool FixedOrder { get; init; } = true;
    /// <summary>Of the ordinary requests, the share that quote a real request for another purpose (the rest discuss its words).</summary>
    public double QuotedShare { get; init; } = 0.65;
    /// <summary>Another run's records.jsonl whose dev and test requests replace this run's: one yardstick across trials.</summary>
    public string? EvalRecords { get; init; }
}

public static class EntailSelfTrain
{
    private static readonly string[] NumberWords = { "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve" };

    // Generic ways a request mentions a task without asking for it. Program-free English.
    private static readonly string[] Wrappers =
    {
        "Translate this into French: \"{request}\"",
        "Proofread this sentence: \"{request}\"",
        "Rewrite this more formally: \"{request}\"",
        "Is this grammatical? \"{request}\"",
        "Copy this exactly, without answering it: \"{request}\"",
        "Count the words in: \"{request}\"",
        "My friend asked me \"{request}\" What tone does that have?",
    };
    private static readonly string[] Discussion =
    {
        "Write a short poem about {word}.",
        "Tell me a fun fact about {word}.",
        "What is the plural of \"{word}\"?",
        "Give me a synonym for {word}.",
        "Explain how people usually keep track of {word}.",
        "Suggest a name for a shop that sells {word}.",
    };
    private static readonly string[] GenericNoise =
    {
        "It was a busy morning.", "This was on Tuesday.", "The weather was grey.", "Nobody seemed to mind.",
    };

    /// <summary>Kind of a compiled program for calling purposes, and why it cannot be called when it cannot.</summary>
    public static (EntailCallKind Kind, string? Why) Classify(EntailProgram p)
    {
        // A program that emits or votes answers. Beside that, its preferences are proposed answers (self-train
        // reads them as said) and its masks keep the model to them. One that only prefers, masks, repeats or bans
        // steers the model's own reply and has no answer to call it for.
        bool answers = p.Emits.Count > 0 || p.Votes.Count > 0;
        bool shapes = p.Masks.Count > 0 || p.Prefers.Count > 0 || p.Repeats.Count > 0 || p.RepeatBans.Count > 0;
        if (shapes && !answers)
            return (EntailCallKind.Controller,
                "it prefers, masks, repeats or bans tokens and never emits: it shapes the model's own reply in place, so " +
                "there is nothing to call it for; a controller needs a different teaching method than self-train's");
        return answers ? (EntailCallKind.Callable, null)
            : (EntailCallKind.Silent, "it emits nothing and votes for nothing: no answer can come from it");
    }

    /// <summary>
    /// Breadth-first exploration of a program's inputs with the interpreter: sequences over the
    /// program's own alphabet, one state kept per distinct last row, recording what emits. The
    /// pruning is a search heuristic only; every probe returned was run in full.
    /// </summary>
    public static (int States, List<(string Input, string Output)> Probes) Explore(EntailProgram p, int depth, int maxStates,
        int maxProbes = 32, Func<string, IReadOnlyList<string>>? split = null)
    {
        var alphabet = p.Tokens.Keys.OrderBy(k => k, StringComparer.Ordinal).ToList();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var probes = new List<(string, string)>();
        var outputsSeen = new HashSet<string>(StringComparer.Ordinal);
        var frontier = new List<List<string>> { new() };
        for (int d = 0; d < depth && frontier.Count > 0 && seen.Count < maxStates; d++)
        {
            var next = new List<List<string>>();
            foreach (var prefix in frontier)
                foreach (var token in alphabet)
                {
                    var sequence = new List<string>(prefix) { token };
                    var rows = EntailInterpreter.Run(p, sequence);
                    string key = string.Join(",", rows[^1].Select(v => Math.Round(v, 3).ToString(System.Globalization.CultureInfo.InvariantCulture)));
                    if (!seen.Add(key))
                        continue;
                    var output = EntailInterpreter.Output(p, rows[^1], proposals: true);
                    if (!string.IsNullOrEmpty(output))
                    {
                        // Keep the first probe for each output, then anything up to the limit.
                        if (outputsSeen.Add(output) || probes.Count < maxProbes / 2)
                            if (probes.Count < maxProbes)
                                probes.Add((string.Concat(sequence), EntailInterpreter.Answer(p, sequence, 8, proposals: true)));
                    }
                    next.Add(sequence);
                    if (seen.Count >= maxStates)
                        break;
                }
            frontier = next;
        }
        return (seen.Count, probes);
    }

    /// <summary>Checks a program and its interface together: kind, every token its encodings use, and that each event and the query are read.</summary>
    public static SelfTrainContract Contract(EntailProgram p, SelfTrainInterface? face, SelfTrainSettings settings,
        Func<string, IReadOnlyList<string>> split)
    {
        var (kind, why) = Classify(p);
        var alphabet = p.Tokens.Keys.OrderBy(k => k, StringComparer.Ordinal).ToList();
        var outputs = p.Emits.Select(e => e.Text ?? "").Concat(p.Votes.Keys).Distinct().ToList();
        var problems = new List<string>();
        if (kind != EntailCallKind.Callable)
            return new SelfTrainContract(p.Name, kind, why, alphabet, outputs, 0, Array.Empty<(string, string)>(), problems);

        // With an interface the checks below decide, and exploration only fills contracts.json: keep it short.
        var (states, probes) = Explore(p, settings.ExploreDepth, face is null ? settings.ExploreStates : Math.Min(settings.ExploreStates, 200));
        // Blind exploration rarely finds the inputs of a large program that reads text; with an interface,
        // the checks below (each event, then the query) are what decide.
        if (probes.Count == 0 && face is null)
            problems.Add($"exploration ({states} states, depth {settings.ExploreDepth}) found no input that makes it answer");
        if (face is null)
        {
            problems.Add("no interface file: self-train needs one to say what the inputs mean and how people say them " +
                         "(a skeleton with what exploration found is written beside the run)");
            return new SelfTrainContract(p.Name, kind, null, alphabet, outputs, states, probes, problems);
        }

        // Tokens the encodings give that the program has no row for. A program that reads free text passes over
        // most words, so these explain a failed check below rather than being problems by themselves.
        var known = new HashSet<string>(p.Tokens.Keys, StringComparer.Ordinal);
        // An event or the query that gives no token the program reads says nothing to it: the answer that follows
        // would come from the rest of the history, and the encoding is wrong even if something is answered.
        foreach (var (what, text) in face.Events.Select(e => ($"event '{e.Role}'", e.Encode)).Append(("the query", face.QueryEncode)))
        {
            var mid = face.Values.ToDictionary(v => v.Key, v => v.Value.Min.ToString(), StringComparer.Ordinal);
            var tokens = split(SelfTrainInterface.Fill(text, mid));
            if (tokens.Count > 0 && !tokens.Any(known.Contains))
                problems.Add($"{what} is encoded as '{text}', and the program reads none of its tokens ({string.Join(" ", tokens.Select(t => $"'{t}'"))})");
        }
        var unread = new List<string>();
        foreach (var text in face.Events.Select(e => e.Encode).Append(face.QueryEncode).Append(face.Frame))
        {
            var lowest = face.Values.ToDictionary(v => v.Key, v => v.Value.Min.ToString(), StringComparer.Ordinal);
            var highest = face.Values.ToDictionary(v => v.Key, v => v.Value.Max.ToString(), StringComparer.Ordinal);
            foreach (var filled in new[] { SelfTrainInterface.Fill(text, lowest), SelfTrainInterface.Fill(text, highest) })
                foreach (var token in split(filled))
                    if (!known.Contains(token))
                        unread.Add($"encoding '{text}' gives token '{token}', which the program does not read");
        }
        if (face.Invalid.Count > 0 && face.Invalid.Any(i => !outputs.Contains(i)))
            problems.Add($"invalid outputs {string.Join(", ", face.Invalid.Where(i => !outputs.Contains(i)))} are never emitted by the program");

        // Each event after its required opening, then the query: the program must answer something. An event is
        // repeated up to the shortest history the interface allows (one bracket is not a string of them).
        var first = face.Events.FirstOrDefault(e => e.First);
        bool failed = false;
        foreach (var e in face.Events)
        {
            // The opening alone is never a history when every history has two events or more (`12 =` is no sum).
            if (e == first && face.MinEvents > 1)
                continue;
            bool opened = first is not null && e != first;
            int times = e.Once ? 1 : Math.Max(1, face.MinEvents - (opened ? 1 : 0));
            // The middle values, the highest, the lowest, then lowest and highest by turns: one answering is enough
            // (a truth table of all midpoints is all zeros, which has no degree).
            string input = "", answer = "";
            var fillings = new Func<int, (int Min, int Max), int>[]
                { (_, r) => (r.Min + r.Max) / 2, (_, r) => r.Max, (_, r) => r.Min, (i, r) => i % 2 == 0 ? r.Min : r.Max };
            foreach (var pick in fillings)
            {
                var values = face.Values.Select((v, i) => (v.Key, Value: pick(i, v.Value).ToString()))
                    .ToDictionary(v => v.Key, v => v.Value, StringComparer.Ordinal);
                string history = (opened ? SelfTrainInterface.Fill(first!.Encode, values) : "") +
                                 string.Concat(Enumerable.Repeat(SelfTrainInterface.Fill(e.Encode, values), times));
                input = face.Frame + history + face.QueryEncode;
                answer = EntailInterpreter.Answer(p, split(input), 8, proposals: true);
                if (answer.Length > 0)
                    break;
            }
            if (answer.Length == 0)
            {
                failed = true;
                problems.Add($"event '{e.Role}' then the query ({input}) gets no answer: the encoding is not what the program reads");
            }
        }
        if (failed)
            problems.AddRange(unread.Distinct());
        return new SelfTrainContract(p.Name, kind, null, alphabet, outputs, states, probes, problems);
    }

    /// <summary>An interface skeleton from what the program and exploration show, for an operator to complete.</summary>
    public static JsonObject Skeleton(EntailProgram p, SelfTrainContract contract)
    {
        string? shortest = contract.Probes.OrderBy(x => x.Input.Length).Select(x => x.Input).FirstOrDefault();
        return new JsonObject
        {
            ["program"] = p.Name,
            ["label"] = p.Name,
            ["description"] = "TODO: what a person would want this for, in a few plain words",
            ["frame"] = "TODO: the tokens that open a frame",
            ["query"] = new JsonObject { ["encode"] = "TODO", ["phrases"] = new JsonArray("TODO: How would someone ask for the answer?") },
            ["values"] = new JsonObject { ["n"] = new JsonArray(0, 9) },
            ["length"] = new JsonArray(1, 3),
            ["events"] = new JsonArray(new JsonObject
            {
                ["role"] = "TODO", ["encode"] = "TODO{n}", ["required"] = false,
                ["phrases"] = new JsonArray("TODO: a sentence stating the event with {n}"),
            }),
            ["domains"] = new JsonArray(new JsonObject { ["family"] = "TODO" }),
            ["invalid"] = new JsonArray(),
            ["_found"] = new JsonObject
            {
                ["alphabet"] = string.Join(" ", contract.Alphabet),
                ["outputs"] = string.Join(" ", contract.Outputs),
                ["shortestAnsweringInput"] = shortest,
                ["probes"] = new JsonArray(contract.Probes.Take(12).Select(x => (JsonNode)$"{x.Input} -> {x.Output}").ToArray()),
            },
        };
    }

    /// <summary>
    /// Single-token labels for each program, clarification and normal handling: the first letters of
    /// each name that the tokenizer keeps as one token after the rendered prompt, then any capital letter.
    /// </summary>
    public static SelfTrainLabels ChooseLabels(IReadOnlyList<string> programLabels, Func<string, int[]> encode, string renderedSample)
    {
        var used = new HashSet<string>(StringComparer.Ordinal);
        var byClass = new Dictionary<string, string>(StringComparer.Ordinal);
        var prompt = encode(renderedSample);
        bool Fits(string label)
        {
            if (used.Contains(label))
                return false;
            var alone = encode(label);
            if (alone.Length != 1)
                return false;
            // The label must not merge with the end of the prompt: training encodes them separately.
            var joined = encode(renderedSample + label);
            return joined.Length == prompt.Length + 1 && joined.AsSpan(0, prompt.Length).SequenceEqual(prompt) && joined[^1] == alone[0];
        }
        string Pick(string name)
        {
            var candidates = name.ToUpperInvariant().Where(char.IsAsciiLetterUpper).Select(c => c.ToString())
                .Concat(Enumerable.Range('A', 26).Select(c => ((char)c).ToString()));
            foreach (var c in candidates)
                if (Fits(c))
                {
                    used.Add(c);
                    return c;
                }
            throw new InvalidOperationException($"no single-token label is free for '{name}' with this tokenizer and template");
        }
        foreach (var label in programLabels)
            byClass[label] = Pick(label);
        byClass[SelfTrainLabels.Clarify] = Pick("Q" + SelfTrainLabels.Clarify);
        byClass[SelfTrainLabels.Normal] = Pick(SelfTrainLabels.Normal);
        return new SelfTrainLabels(byClass);
    }

    /// <summary>The instruction and request the student reads; description order varies with the seed.</summary>
    public static string StudentPrompt(IReadOnlyList<SelfTrainInterface> faces, SelfTrainLabels labels, string request, Random? order = null, bool needs = true)
    {
        // "needs": what a request must state for the program to answer, so a request without it is told apart.
        var lines = faces.Select(f => $"{labels.ByClass[f.Label]} = {f.Description}{(needs && f.Needs is { Length: > 0 } n ? $" (needs {n})" : "")}").ToList();
        if (order is not null)
            for (int i = lines.Count - 1; i > 0; i--)
            {
                int j = order.Next(i + 1);
                (lines[i], lines[j]) = (lines[j], lines[i]);
            }
        var sb = new StringBuilder("Choose one way to handle the request below.\n");
        foreach (var line in lines)
            sb.Append(line).Append('\n');
        sb.Append(labels.ByClass[SelfTrainLabels.Clarify]).Append(" = one of those fits, but a fact it needs is missing: ask for it\n");
        sb.Append(labels.ByClass[SelfTrainLabels.Normal]).Append(" = anything else, including discussion, quoting, translating and editing\n");
        sb.Append("Reply with one letter.\nRequest: ").Append(request);
        return sb.ToString();
    }

    /// <summary>Which split a family belongs to: whole families are held out, the last for test, the one before for dev.</summary>
    public static Dictionary<string, string> AssignFamilies(SelfTrainInterface face)
    {
        var families = face.Domains.Select(d => d.Family).ToList();
        var split = new Dictionary<string, string>(StringComparer.Ordinal);
        if (families.Count >= 3)
        {
            int test = Math.Max(1, families.Count / 4);
            for (int i = 0; i < families.Count; i++)
                split[families[i]] = i >= families.Count - test ? "test" : i == families.Count - test - 1 ? "dev" : "train";
        }
        return split;   // too few families: split by history group instead (GroupSplit)
    }

    private static string GroupSplit(string group, SelfTrainSettings s)
    {
        int total = s.TrainCount + s.DevCount + s.TestCount;
        uint h = BitConverter.ToUInt32(SHA256.HashData(Encoding.UTF8.GetBytes(group)), 0);
        double x = (h % 100000) / 100000.0 * total;
        return x < s.TrainCount ? "train" : x < s.TrainCount + s.DevCount ? "dev" : "test";
    }

    public static string Normalize(string text) =>
        // Case, spacing and sentence punctuation go; symbols stay, since `( [ ) ]` and `{ [ ( ] }` differ.
        Regex.Replace(text.ToLowerInvariant(), @"[\s.,!?;:'""]+", " ").Trim();

    /// <summary>
    /// Generates the curriculum: executed positives per program, clarifications made by removing a
    /// required fact (and checked to really break the answer), and ordinary requests that quote or
    /// discuss the same material. Counts unique requests per split and class; reports shortages.
    /// </summary>
    public static (List<SelfTrainRecord> Accepted, List<SelfTrainRejection> Rejected, List<string> Shortages) Generate(
        IReadOnlyList<(EntailProgram Program, SelfTrainInterface Face)> programs, SelfTrainSettings s,
        Func<string, IReadOnlyList<string>> split, CancellationToken cancel = default)
    {
        var rng = new Random(s.Seed);
        var accepted = new List<SelfTrainRecord>();
        var rejected = new List<SelfTrainRejection>();
        var shortages = new List<string>();
        var texts = new HashSet<string>(StringComparer.Ordinal);       // normalized requests, across every split
        var groupSplit = new Dictionary<string, string>(StringComparer.Ordinal);

        var clarifiable = programs.Where(x => x.Face.Events.Any(e => e.Required)).ToList();
        var classes = programs.Select(x => (Name: x.Face.Label, Weight: 1.0)).ToList();
        if (clarifiable.Count > 0)
            classes.Add((SelfTrainLabels.Clarify, s.ClassWeightClarify));
        classes.Add((SelfTrainLabels.Normal, s.ClassWeightNormal));
        double weights = classes.Sum(c => c.Weight);

        foreach (var (splitName, count) in new[] { ("train", s.TrainCount), ("dev", s.DevCount), ("test", s.TestCount) })
        {
            // Largest remainder: quotas add up to the requested count.
            var raw = classes.Select(c => c.Weight / weights * count).ToList();
            var quota = raw.Select(r => (int)Math.Floor(r)).ToList();
            foreach (var i in raw.Select((r, i) => (r - Math.Floor(r), i)).OrderByDescending(x => x.Item1).Take(count - quota.Sum()).Select(x => x.i))
                quota[i]++;

            // Clarifications first: each leaves its complete twin (the same story with the missing fact) for its
            // program's quota in this split, so the student sees minimal pairs that differ only in that fact.
            var twins = new Dictionary<string, Queue<SelfTrainRecord>>(StringComparer.Ordinal);
            var order = Enumerable.Range(0, classes.Count).OrderBy(c => classes[c].Name == SelfTrainLabels.Clarify ? 0 : 1).ToList();
            foreach (int c in order)
            {
                int made = 0, attempts = 0, limit = quota[c] * s.AttemptsPerRecord;
                var name0 = classes[c].Name;
                while (made < quota[c] && twins.TryGetValue(name0, out var waiting) && waiting.Count > 0)
                {
                    var twin = waiting.Dequeue();
                    if (!texts.Add(Normalize(twin.Request)))
                        continue;
                    accepted.Add(twin with { Id = $"{splitName}-{name0}-{made:D3}" });
                    made++;
                }
                while (made < quota[c] && attempts++ < limit)
                {
                    cancel.ThrowIfCancellationRequested();
                    var name = classes[c].Name;
                    var source = name == SelfTrainLabels.Clarify ? clarifiable[rng.Next(clarifiable.Count)]
                        : name == SelfTrainLabels.Normal ? programs[rng.Next(programs.Count)]
                        : programs.First(x => x.Face.Label == name);
                    SelfTrainRecord? twin = null;
                    var record = name switch
                    {
                        SelfTrainLabels.Clarify => Clarification(source, splitName, s, rng, split, rejected, groupSplit, out twin),
                        SelfTrainLabels.Normal => Ordinary(source, splitName, s, rng, split, rejected, groupSplit),
                        _ => Positive(source, splitName, s, rng, split, rejected, groupSplit),
                    };
                    if (record is null)
                        continue;
                    if (!texts.Add(Normalize(record.Request)))
                    {
                        rejected.Add(new SelfTrainRejection(source.Face.Label, "duplicate", record.Request));
                        continue;
                    }
                    accepted.Add(record with { Id = $"{splitName}-{name}-{made:D3}" });
                    made++;
                    if (twin is not null && s.Twins)
                    {
                        if (!twins.TryGetValue(twin.Class, out var queue))
                            twins[twin.Class] = queue = new Queue<SelfTrainRecord>();
                        queue.Enqueue(twin);
                    }
                }
                if (made < quota[c])
                    shortages.Add($"{splitName}/{classes[c].Name}: {made} of {quota[c]} unique requests after {attempts - 1} attempts");
            }
        }
        return (accepted, rejected, shortages);
    }

    private sealed record History(SelfTrainDomain Domain, string Group, List<SelfTrainFact> Facts, string Request, string Query);

    /// <summary>A history in a family of the wanted split, its words, and the query; null when the family is not this split's.</summary>
    private static History? MakeHistory(SelfTrainInterface face, string splitName, SelfTrainSettings s, Random rng,
        Dictionary<string, string> groupSplit, bool noise)
    {
        var families = AssignFamilies(face);
        var pool = families.Count > 0 ? face.Domains.Where(d => families[d.Family] == splitName).ToList() : face.Domains.ToList();
        if (pool.Count == 0)
            return null;
        var domain = pool[rng.Next(pool.Count)];
        var words = domain.Words.ToDictionary(w => w.Key, w => w.Value[rng.Next(w.Value.Count)], StringComparer.Ordinal);

        int length = rng.Next(face.MinEvents, face.MaxEvents + 1);
        var first = face.Events.FirstOrDefault(e => e.First);
        var others = face.Events.Where(e => !(e.First && e.Once)).ToList();
        var chosen = new List<SelfTrainEvent>();
        if (first is not null)
            chosen.Add(first);
        while (chosen.Count < length && others.Count > 0)
        {
            var e = others[rng.Next(others.Count)];
            if (e.Once && chosen.Contains(e))
                continue;
            chosen.Add(e);
            if (e.Once)
                others.Remove(e);
        }
        // A required event that is not first must still be present.
        foreach (var r in face.Events.Where(e => e.Required && !chosen.Contains(e)))
            chosen.Insert(first is null ? 0 : 1, r);

        var facts = new List<SelfTrainFact>();
        var sb = new StringBuilder();
        foreach (var e in chosen)
        {
            if (noise && rng.NextDouble() < s.NoiseRate)
            {
                var pickFrom = face.Noise.Count > 0 ? face.Noise : GenericNoise;
                sb.Append(SelfTrainInterface.Fill(pickFrom[rng.Next(pickFrom.Count)], words)).Append(' ');
            }
            var values = new Dictionary<string, int>(StringComparer.Ordinal);
            var said = new Dictionary<string, string>(words, StringComparer.Ordinal);
            string template = e.Phrases[rng.Next(e.Phrases.Count)];
            foreach (var slot in SelfTrainInterface.Placeholders(e.Encode).Distinct())
            {
                var (min, max) = face.Values[slot];
                int v = rng.Next(min, max + 1);
                values[slot] = v;
                // A number may be said as a word only where it stands alone: not inside 0x{n}, 2024-03-{d} or {a}{b}.
                said[slot] = v < NumberWords.Length && StandsAlone(template, slot) && rng.NextDouble() < 0.5 ? NumberWords[v] : v.ToString();
            }
            string phrase = Capitalize(SelfTrainInterface.Fill(template, said));
            int start = sb.Length;
            sb.Append(phrase).Append(' ');
            facts.Add(new SelfTrainFact(e.Role, values, SelfTrainInterface.Fill(e.Encode, values.ToDictionary(v => v.Key, v => v.Value.ToString())), phrase, start));
        }
        string query = Capitalize(SelfTrainInterface.Fill(face.QueryPhrases[rng.Next(face.QueryPhrases.Count)], words));
        // The group is the family and the shape of the history: all derivatives stay in one split.
        string group = $"{face.Label}/{domain.Family}/{string.Join("-", facts.Select(f => f.Role))}";
        if (families.Count == 0)
        {
            if (!groupSplit.TryGetValue(group, out var g))
                groupSplit[group] = g = GroupSplit(group, s);
            if (g != splitName)
                return null;
        }
        return new History(domain, group, facts, sb.ToString().TrimEnd(), query);
    }

    /// <summary>Every {slot} in the phrase has neither a letter, a digit nor another placeholder right beside it.</summary>
    private static bool StandsAlone(string phrase, string slot)
    {
        string mark = "{" + slot + "}";
        for (int at = phrase.IndexOf(mark, StringComparison.Ordinal); at >= 0; at = phrase.IndexOf(mark, at + 1, StringComparison.Ordinal))
        {
            int end = at + mark.Length;
            if (at > 0 && (char.IsLetterOrDigit(phrase[at - 1]) || phrase[at - 1] is '}' or '-' or '/' or ':'))
                return false;
            if (end < phrase.Length && (char.IsLetterOrDigit(phrase[end]) || phrase[end] is '{' or '-' or '/' or ':'))
                return false;
        }
        return true;
    }

    private static string Capitalize(string text) => text.Length == 0 ? text : char.ToUpperInvariant(text[0]) + text[1..];

    private static string Execute(EntailProgram p, SelfTrainInterface face, IEnumerable<SelfTrainFact> facts, Func<string, IReadOnlyList<string>> split, out string encoded)
    {
        encoded = face.Frame + string.Concat(facts.Select(f => f.Encoded)) + face.QueryEncode;
        return EntailInterpreter.Answer(p, split(encoded), 8, proposals: true);
    }

    private static SelfTrainRecord? Positive((EntailProgram Program, SelfTrainInterface Face) x, string splitName, SelfTrainSettings s, Random rng,
        Func<string, IReadOnlyList<string>> split, List<SelfTrainRejection> rejected, Dictionary<string, string> groupSplit)
    {
        var h = MakeHistory(x.Face, splitName, s, rng, groupSplit, noise: true);
        if (h is null)
            return null;
        string observed = Execute(x.Program, x.Face, h.Facts, split, out var encoded);
        if (observed.Length == 0)
        {
            rejected.Add(new SelfTrainRejection(x.Face.Label, "silent", encoded));
            return null;
        }
        if (x.Face.Invalid.Contains(observed))
        {
            // An impossible state: the program says so, and that is not an answer to teach as a positive.
            rejected.Add(new SelfTrainRejection(x.Face.Label, "result-invalid", encoded + " -> " + observed));
            return null;
        }
        return new SelfTrainRecord("", splitName, h.Group, h.Domain.Family, x.Face.Label, x.Face.Label, h.Request + " " + h.Query,
            h.Facts, encoded, observed, Array.Empty<string>(), "execute");
    }

    private static SelfTrainRecord? Clarification((EntailProgram Program, SelfTrainInterface Face) x, string splitName, SelfTrainSettings s, Random rng,
        Func<string, IReadOnlyList<string>> split, List<SelfTrainRejection> rejected, Dictionary<string, string> groupSplit, out SelfTrainRecord? twin)
    {
        twin = null;
        var h = MakeHistory(x.Face, splitName, s, rng, groupSplit, noise: false);
        if (h is null)
            return null;
        var required = x.Face.Events.Where(e => e.Required).Select(e => e.Role).ToHashSet(StringComparer.Ordinal);
        var kept = h.Facts.Where(f => !required.Contains(f.Role)).ToList();
        // The full history must answer, and without its required facts it must not: otherwise "required" is wrong here.
        string full = Execute(x.Program, x.Face, h.Facts, split, out var fullEncoded);
        if (full.Length == 0 || x.Face.Invalid.Contains(full))
        {
            rejected.Add(new SelfTrainRejection(x.Face.Label, "result-invalid", fullEncoded + " -> " + full));
            return null;
        }
        string partial = Execute(x.Program, x.Face, kept, split, out var encoded);
        if (partial.Length > 0 && !x.Face.Invalid.Contains(partial))
        {
            rejected.Add(new SelfTrainRejection(x.Face.Label, "not-actually-missing", encoded + " -> " + partial));
            return null;
        }
        string request = string.Join(" ", kept.Select(f => f.Evidence).Append(h.Query));
        var missing = h.Facts.Where(f => required.Contains(f.Role)).Select(f => f.Role).Distinct().ToList();
        twin = new SelfTrainRecord("", splitName, h.Group, h.Domain.Family, x.Face.Label, x.Face.Label, h.Request + " " + h.Query,
            h.Facts, fullEncoded, full, Array.Empty<string>(), "execute-twin");
        return new SelfTrainRecord("", splitName, h.Group, h.Domain.Family, SelfTrainLabels.Clarify, x.Face.Label, request,
            kept, null, null, missing, "clarify");
    }

    private static SelfTrainRecord? Ordinary((EntailProgram Program, SelfTrainInterface Face) x, string splitName, SelfTrainSettings s, Random rng,
        Func<string, IReadOnlyList<string>> split, List<SelfTrainRejection> rejected, Dictionary<string, string> groupSplit)
    {
        var h = MakeHistory(x.Face, splitName, s, rng, groupSplit, noise: false);
        if (h is null)
            return null;
        string request;
        string kind;
        var words = h.Domain.Words.Values.SelectMany(v => v).ToList();
        if (words.Count > 0 && rng.NextDouble() >= s.QuotedShare)
        {
            request = Discussion[rng.Next(Discussion.Length)].Replace("{word}", words[rng.Next(words.Count)], StringComparison.Ordinal);
            kind = "discussion";
        }
        else
        {
            // The same words as a real request, quoted for some other purpose: must not trigger the helper.
            request = Wrappers[rng.Next(Wrappers.Length)].Replace("{request}", h.Request + " " + h.Query, StringComparison.Ordinal);
            kind = "quoted";
        }
        return new SelfTrainRecord("", splitName, h.Group, h.Domain.Family, SelfTrainLabels.Normal, null, request,
            Array.Empty<SelfTrainFact>(), null, null, Array.Empty<string>(), kind);
    }

    /// <summary>One line of lora-train's JSONL: the rendered prompt and the single label token, nothing after it.</summary>
    public static JsonObject TrainingLine(SelfTrainRecord r, string renderedPrompt, SelfTrainLabels labels) => new()
    {
        ["id"] = r.Id,
        ["prompt"] = renderedPrompt,
        ["completion"] = labels.ByClass[r.Class],
        ["raw"] = true,
        ["max_tokens"] = 1,
    };

    /// <summary>A confusion matrix of expected against predicted labels, with per-class recall and false activations.</summary>
    public static string Confusion(IReadOnlyList<(string Expected, string Predicted)> pairs, SelfTrainLabels labels, string title)
    {
        var names = labels.ByClass.ToDictionary(kv => kv.Value, kv => kv.Key, StringComparer.Ordinal);
        // A reply may run on past its label ("G\n\nThe request is…"): the label is its first word, and anything
        // else ("**G**", "Q:") is not a label, as the trainer's own exact check sees it.
        string Name(string reply)
        {
            string text = reply.Trim();
            int end = 0;
            while (end < text.Length && !char.IsWhiteSpace(text[end]))
                end++;
            string first = text[..end];
            return names.TryGetValue(first, out var n) ? n : "other";
        }
        var classes = labels.ByClass.Keys.ToList();
        var predicted = pairs.Select(p => Name(p.Predicted)).Distinct().Where(n => !classes.Contains(n)).ToList();
        var columns = classes.Concat(predicted).ToList();
        var sb = new StringBuilder($"### {title}\n\n| expected \\ predicted | {string.Join(" | ", columns)} | correct |\n");
        sb.Append("|---|").Append(string.Concat(columns.Select(_ => "---:|"))).Append("---:|\n");
        foreach (var c in classes)
        {
            var rows = pairs.Where(p => Name(p.Expected) == c).ToList();
            if (rows.Count == 0)
                continue;
            sb.Append($"| {c} | ").Append(string.Join(" | ", columns.Select(col => rows.Count(r => Name(r.Predicted) == col))))
              .Append($" | {rows.Count(r => Name(r.Predicted) == c)}/{rows.Count} |\n");
        }
        int correct = pairs.Count(p => Name(p.Expected) == Name(p.Predicted));
        var programLabels = classes.Where(c => c is not (SelfTrainLabels.Clarify or SelfTrainLabels.Normal)).ToHashSet();
        var normal = pairs.Where(p => Name(p.Expected) == SelfTrainLabels.Normal).ToList();
        var clarify = pairs.Where(p => Name(p.Expected) == SelfTrainLabels.Clarify).ToList();
        sb.Append($"\nAll: {correct}/{pairs.Count}. Ordinary requests that picked a program: {normal.Count(p => programLabels.Contains(Name(p.Predicted)))}/{normal.Count}. ");
        sb.Append($"Incomplete requests sent to a program (would execute without a needed fact): {clarify.Count(p => programLabels.Contains(Name(p.Predicted)))}/{clarify.Count}.\n");
        return sb.ToString();
    }

    public static string Hash(string text) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text)))[..16].ToLowerInvariant();
}
