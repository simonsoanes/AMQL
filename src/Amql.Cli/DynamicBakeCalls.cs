using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Inference.DynamicAdapters;

namespace Amql.Cli;

/// <summary>How one decoded reply measures against the call a candidate recorded.</summary>
/// <param name="Valid">The reply made a call where the candidate did, and every call it made is one the prefix's
/// full tools allow (<see cref="ToolCallCheck"/>).</param>
/// <param name="SameScenario">Its calls fall in the candidate's scenario (tools and argument shapes, in order).</param>
/// <param name="Exact">Its calls are the recorded ones, values and all.</param>
public sealed record DynamicCallScore(bool Valid, bool SameScenario, bool Exact, int Calls);

/// <summary>A group of held-out cases' rates (0 to 1); <see cref="N"/> 0 is a group not measured.</summary>
public sealed record DynamicRates(int N, double Valid, double SameScenario, double Exact)
{
    public bool Measured => N > 0;

    public static DynamicRates Of(IReadOnlyCollection<DynamicCallScore> scores)
    {
        double Rate(Func<DynamicCallScore, bool> hit) => (double)scores.Count(hit) / scores.Count;
        return scores.Count == 0
            ? new DynamicRates(0, 0, 0, 0)
            : new DynamicRates(scores.Count, Rate(s => s.Valid), Rate(s => s.SameScenario), Rate(s => s.Exact));
    }

    public JsonObject ToJson() => new()
    {
        ["n"] = N,
        ["valid"] = Math.Round(Valid, 4),
        ["same_scenario"] = Math.Round(SameScenario, 4),
        ["exact"] = Math.Round(Exact, 4),
    };
}

/// <summary>
/// The calls in a reply, read by the shape the model's chat template writes them in (<see cref="CallShape"/>,
/// learned by probing the template, never from a family's name): the reasoning is set aside by the dialect's
/// thinking marks, each call is found by its opener and its closing mark (or the end of its arguments' JSON), and
/// its name and arguments are read by the shape's argument style. This is the bake's own reader, written apart
/// from the server's, so the bake's verdict does not lean on the code that produced the reply. JSON and
/// parameter-pair styles are read as written; the marked and Python-call styles are read only where the model
/// fell back to a JSON object.
/// </summary>
public static class DynamicCalls
{
    /// <summary>The calls in <paramref name="reply"/>, by name and arguments, in order.</summary>
    public static List<(string Name, JsonObject Arguments)> Read(string reply, ChatDialect dialect, bool promptOpenedThink, JsonArray? tools)
    {
        var calls = new List<(string, JsonObject)>();
        if (dialect.Calls is not { } shape)
        {
            return calls;
        }
        string body = Answer(reply, dialect, promptOpenedThink);
        string opener = shape.Opener;
        // The last mark the calls end with (a closer can also hold the arguments' own end, which is read apart).
        string closer = Regex.Matches(shape.Closer, @"<[^<>\s=]+[>=]|<[^<>\s]+>|\[/?[A-Z][A-Z_]+\]").LastOrDefault()?.Value ?? "";
        int at = 0;
        while (at < body.Length)
        {
            int open;
            if (shape.AtStartOnly)
            {
                open = at == 0 && body.TrimStart().StartsWith(opener, StringComparison.Ordinal) ? body.Length - body.TrimStart().Length : -1;
            }
            else
            {
                open = body.IndexOf(opener, at, StringComparison.Ordinal);
            }
            if (open < 0)
            {
                break;
            }
            int from = shape.AtStartOnly ? open : open + opener.Length;
            int end, next;
            int json = shape.Style == ArgumentStyle.Json ? body.IndexOfAny(['{', '['], from) : -1;
            int jsonEnd = json < 0 ? -1 : CallShape.Balanced(body, json);
            if (closer.Length > 0)
            {
                // A string value may hold the closing mark, so it counts only after the arguments.
                int close = body.IndexOf(closer, jsonEnd > 0 ? jsonEnd : from, StringComparison.Ordinal);
                end = close < 0 ? body.Length : close;
                next = close < 0 ? body.Length : close + closer.Length;
            }
            else
            {
                end = jsonEnd > 0 ? jsonEnd : body.Length;
                next = end;
            }
            calls.AddRange(Inner(body[from..end], shape, tools));
            if (shape.AtStartOnly)
            {
                break;
            }
            at = Math.Max(next, from + 1);
        }
        return calls;
    }

    /// <summary>
    /// How a decoded reply measures against a held-out candidate: its calls read (<see cref="Read"/>), checked
    /// against the prefix's full tools, hashed into a scenario under the prefix, and compared with the recorded calls.
    /// </summary>
    public static DynamicCallScore Score(string reply, DynamicPrefix prefix, DynamicCandidate expected, ChatDialect dialect, bool promptOpenedThink)
    {
        var calls = Read(reply, dialect, promptOpenedThink, prefix.Tools);
        bool expectedCalls = expected.Calls is { Count: > 0 } || expected.Label != ScenarioHash.ReplyLabel;
        bool valid = (!expectedCalls || calls.Count > 0) &&
            calls.All(c => ToolCallCheck.Problem(prefix.Tools, c.Name, c.Arguments.ToJsonString()) is null);
        var (scenario, _) = ScenarioHash.Scenario(prefix.Hash, calls.Select(c => (c.Name, (JsonNode?)c.Arguments)).ToList());
        bool same = scenario == expected.Scenario;
        string got = ScenarioHash.CanonicalJson(new JsonArray(calls.Select(c => (JsonNode?)new JsonObject
        {
            ["name"] = c.Name,
            ["arguments"] = c.Arguments.DeepClone(),
        }).ToArray()));
        bool exact = got == Canonical(expected.Calls);
        return new DynamicCallScore(valid, same, exact, calls.Count);
    }

    /// <summary>The recorded calls as canonical <c>[{"arguments","name"}]</c> text, arguments as an object.</summary>
    public static string Canonical(JsonArray? calls)
    {
        var list = new JsonArray();
        foreach (var c in calls ?? new JsonArray())
        {
            JsonObject arguments;
            try
            {
                arguments = DynamicPrompts.ArgumentsObject(c?["arguments"]);
            }
            catch (Exception e) when (e is FormatException or JsonException)
            {
                arguments = new JsonObject { ["(unreadable)"] = c?["arguments"]?.ToJsonString() };
            }
            list.Add(new JsonObject
            {
                ["name"] = c?["name"]?.DeepClone(),
                ["arguments"] = arguments,
            });
        }
        return ScenarioHash.CanonicalJson(list);
    }

    /// <summary>A reply's answer, its reasoning set aside: from the dialect's thinking close on where the prompt
    /// opened the thinking or the reply opens it, nothing at all when it never closes.</summary>
    public static string Answer(string reply, ChatDialect dialect, bool promptOpenedThink)
    {
        string open = dialect.ThinkOpenMark, close = dialect.ThinkCloseMark;
        if (close.Length == 0)
        {
            return reply;
        }
        string lead = reply.TrimStart();
        bool opens = open.Length > 0 && lead.StartsWith(open, StringComparison.Ordinal);
        if (!promptOpenedThink && !opens)
        {
            return reply;
        }
        int c = lead.IndexOf(close, opens ? open.Length : 0, StringComparison.Ordinal);
        return c < 0 ? "" : lead[(c + close.Length)..];
    }

    private static IEnumerable<(string, JsonObject)> Inner(string inner, CallShape shape, JsonArray? tools) => shape.Style switch
    {
        ArgumentStyle.Pairs => Pairs(inner, shape, tools) is { Count: > 0 } pairs ? pairs : Objects(inner, shape),
        _ => Objects(inner, shape),
    };

    /// <summary>The calls written as JSON objects: one holding the name and its arguments (as an object, or a
    /// string holding one), or the arguments alone with the name written before them between the shape's marks.</summary>
    private static List<(string, JsonObject)> Objects(string inner, CallShape shape)
    {
        var found = new List<(string, JsonObject)>();
        int last = 0;
        for (int at = inner.IndexOfAny(['{', '[']); at >= 0;)
        {
            int end = CallShape.Balanced(inner, at);
            if (end < 0)
            {
                break;
            }
            JsonNode? node = null;
            try
            {
                node = JsonNode.Parse(inner[at..end]);
            }
            catch (JsonException)
            {
            }
            int before = found.Count;
            Collect(node, found);
            if (found.Count == before && node is JsonObject args && NameBefore(inner[last..at], shape) is { Length: > 0 } name)
            {
                found.Add((name, args));
            }
            last = end;
            at = end < inner.Length ? inner.IndexOfAny(['{', '['], end) : -1;
        }
        return found;
    }

    private static void Collect(JsonNode? node, List<(string, JsonObject)> found)
    {
        switch (node)
        {
            case JsonArray array:
                foreach (var item in array)
                {
                    Collect(item, found);
                }
                return;
            case JsonObject o when o["name"] is JsonValue v && v.TryGetValue(out string? tool) && tool.Trim().Length > 0:
                var args = o["arguments"] ?? o["parameters"] ?? o["args"];
                JsonObject? parsed = args as JsonObject;
                if (parsed is null && args is JsonValue s && s.TryGetValue(out string? text))
                {
                    try
                    {
                        parsed = JsonNode.Parse(text) as JsonObject;
                    }
                    catch (JsonException)
                    {
                    }
                }
                found.Add((tool.Trim(), (JsonObject?)parsed?.DeepClone() ?? new JsonObject()));
                return;
            case JsonObject o:
                foreach (var (_, inner) in o)
                {
                    if (inner is JsonObject)
                    {
                        Collect(inner, found);   // {"function": {"name": …}}
                    }
                }
                return;
        }
    }

    /// <summary>The name written before a call's arguments: the text there without the shape's fixed marks.</summary>
    private static string NameBefore(string text, CallShape shape)
    {
        foreach (string mark in new[] { shape.SectionOpen, shape.Lead, shape.AfterOpener, shape.AfterName, shape.Separator, shape.Head }
                     .Select(m => m.Trim()).Where(m => m.Length > 0).OrderByDescending(m => m.Length))
        {
            text = text.Replace(mark, "\n", StringComparison.Ordinal);
        }
        return text.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).LastOrDefault() ?? "";
    }

    /// <summary>Calls whose parameters are written one by one between marks, values as text: typed by the tool's schema.</summary>
    private static List<(string, JsonObject)> Pairs(string inner, CallShape shape, JsonArray? tools)
    {
        var found = new List<(string, JsonObject)>();
        string lead = shape.SectionOpen.Length > 0 ? shape.Lead : shape.AfterOpener;
        string after = Loose(shape.AfterName.Trim());
        if (after.Length == 0)
        {
            after = shape.PairOpen.Trim().Length > 0 ? $@"(?=\s*(?:{Loose(shape.PairOpen.Trim())}|$))" : @"(?=\s*\{)";
        }
        var head = new Regex($@"{(shape.SectionOpen.Length > 0 ? "" : @"^\s*")}{Loose(lead.Trim())}\s*([^\n]+?)\s*{after}");
        var pair = new Regex($@"{Loose(shape.PairOpen.Trim())}([^\n]+?){Loose(shape.KeyEnd.Trim())}(?:\s*<!\[CDATA\[(.*?)\]\]>\s*|(.*?)){Loose(shape.PairClose.Trim())}",
            RegexOptions.Singleline);
        var heads = head.Matches(inner);
        int count = shape.SectionOpen.Length > 0 ? heads.Count : Math.Min(1, heads.Count);
        for (int i = 0; i < count; i++)
        {
            string name = heads[i].Groups[1].Value.Trim();
            int from = heads[i].Index + heads[i].Length, to = i + 1 < count ? heads[i + 1].Index : inner.Length;
            var properties = Properties(tools, name);
            var args = new JsonObject();
            foreach (Match p in pair.Matches(inner[from..to]))
            {
                bool literal = p.Groups[2].Success;
                string value = literal ? p.Groups[2].Value : p.Groups[3].Value;
                if (!literal && value.StartsWith('\n'))
                {
                    value = value[1..];
                }
                if (!literal && value.EndsWith('\n'))
                {
                    value = value[..^1];
                }
                string key = p.Groups[1].Value.Trim();
                args[key] = Value(value, TypeOf(properties, key));
            }
            found.Add((name, args));
        }
        return found;
    }

    private static string Loose(string literal) => string.Join(@"\s*", Regex.Split(literal, @"\s+").Select(Regex.Escape));

    private static JsonObject? Properties(JsonArray? tools, string name)
    {
        var tool = tools?.FirstOrDefault(t => ScenarioHash.ToolName(t) == name);
        var function = tool?["function"] as JsonObject ?? tool as JsonObject;
        return function?["parameters"]?["properties"] as JsonObject;
    }

    private static string? TypeOf(JsonObject? properties, string key) => properties?[key]?["type"] switch
    {
        JsonValue v when v.TryGetValue(out string? s) => s,
        JsonArray a => a.Select(x => x is JsonValue xv && xv.TryGetValue(out string? s) ? s : null).FirstOrDefault(s => s is not null and not "null"),
        _ => null,
    };

    /// <summary>A parameter's text as the value its schema's type asks for; text that does not read as that type,
    /// or has no type, stays a string.</summary>
    private static JsonNode? Value(string text, string? type)
    {
        string t = text.Trim();
        switch (type)
        {
            case "integer" when long.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out long l):
                return JsonValue.Create(l);
            case "number" when double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && double.IsFinite(d):
                return long.TryParse(t, NumberStyles.Integer, CultureInfo.InvariantCulture, out long whole) ? JsonValue.Create(whole) : JsonValue.Create(d);
            case "boolean" when t.Equals("true", StringComparison.OrdinalIgnoreCase) || t.Equals("false", StringComparison.OrdinalIgnoreCase):
                return JsonValue.Create(t.Equals("true", StringComparison.OrdinalIgnoreCase));
            case "object" or "array":
                try
                {
                    if (JsonNode.Parse(t) is { } node && node is JsonObject or JsonArray)
                    {
                        return node;
                    }
                }
                catch (JsonException)
                {
                }
                return JsonValue.Create(text);
            case "null" when t is "null" or "None":
                return null;
            default:
                return JsonValue.Create(text);
        }
    }
}
