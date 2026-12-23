using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Cli;

namespace Amql.Server;

/// <summary>
/// Calls that have stopped telling the agent anything: the same call (tool and arguments) made at
/// least twice already with no new call made in between, whose latest result is one it has returned before (not only the time before:
/// a harness may answer a re-read with "unchanged since your last read", so the full file and that
/// note take turns, and the model read the same file eight times). A small model at
/// temperature 0 copies its own previous call from the conversation and goes round and round
/// ("run it again", the same output, "run it again"); a third identical call cannot return
/// anything new. A reply that makes one is generated again with calls closed, so it answers from
/// the results it already has.
/// <para>A call the conversation had not seen, made since, may have changed what this one returns: the tests are run
/// again after another edit though they failed the same way twice. Nothing here knows which tools change things, so
/// any call not made before counts, and the results before it no longer do.</para>
/// </summary>
public static class RepeatedCalls
{
    // Results differ in what changes every time (ids, hashes, dates, durations); those are not news. Other numbers are:
    // "3 failed" and "1 failed" are two results.
    private static readonly Regex Volatile = new(string.Join('|',
        @"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b",
        @"\d{4}-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:[.,]\d+)?)?(?:Z|[+-]\d\d:?\d\d)?)?",
        @"(?<![\w:.])\d{1,2}:\d\d(?::\d\d(?:[.,]\d+)?)?(?![\w:])",
        // a field that says it holds a time or a process: "durationMs":1077, elapsed = 0.4, pid: 5120
        @"(?<=(?:duration|elapsed|latency|timestamp|took|time|_ms|pid)[a-z_]{0,8}[""'\\]{0,2}\s{0,2}[:=]?\s{0,2}[""'\\]{0,2})\d+(?:[.,]\d+)?",
        @"\d+(?:[.,]\d+)?\s?(?:ms|µs|us|ns|s|secs?|seconds?|mins?|minutes?|hours?)\b",
        @"(?<![0-9a-z])(?=[0-9]*[a-f])(?=[a-f]*[0-9])[0-9a-f]{4,}(?![0-9a-z])",   // digits and hex letters together
        @"\d{6,}"), RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    /// <summary>The stale calls of a conversation, as <see cref="Key"/>s.</summary>
    public static HashSet<string> Stale(IReadOnlyList<ChatMessage> messages)
    {
        var results = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        var made = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < messages.Count; i++)
        {
            if (messages[i].Role != "assistant" || messages[i].ToolCalls is not { Count: > 0 } calls)
            {
                continue;
            }
            var keys = calls.Select(c => Key(c.Name, c.Arguments.ValueKind == JsonValueKind.Undefined ? "{}" : c.Arguments.GetRawText())).ToList();
            if (keys.Count(made.Add) > 0)
            {
                results.Clear();   // something not tried before: what calls returned until then may no longer hold
            }
            // The calls' results follow the turn, in order.
            for (int c = 0; c < calls.Count && i + 1 + c < messages.Count && messages[i + 1 + c].Role == "tool"; c++)
            {
                string key = keys[c];
                (results.TryGetValue(key, out var list) ? list : results[key] = new List<string>())
                    .Add(Volatile.Replace(messages[i + 1 + c].Content, "#"));
            }
        }
        var stale = new HashSet<string>(StringComparer.Ordinal);
        foreach (var (key, list) in results)
        {
            if (list.Count >= 2 && list.Take(list.Count - 1).Contains(list[^1]))
            {
                stale.Add(key);
            }
        }
        return stale;
    }

    /// <summary>A call as a comparable string: the tool's name and its arguments with keys sorted.</summary>
    public static string Key(string name, string arguments)
    {
        JsonNode? args;
        try
        {
            args = JsonNode.Parse(arguments);
        }
        catch (JsonException)
        {
            return name + " " + arguments;
        }
        return name + " " + Canonical(args);
    }

    // A harness may write a call back with its scalars as strings ({"id":"1"} for {"id":1}), so a
    // string that holds a number or a boolean is compared as that literal.
    private static string Canonical(JsonNode? node) => node switch
    {
        JsonObject o => "{" + string.Join(",", o.OrderBy(p => p.Key, StringComparer.Ordinal)
            .Select(p => JsonSerializer.Serialize(p.Key) + ":" + Canonical(p.Value))) + "}",
        JsonArray a => "[" + string.Join(",", a.Select(Canonical)) + "]",
        null => "null",
        JsonValue v when v.TryGetValue<string>(out var text) && Literal(text) is { } literal => literal,
        JsonValue v when v.GetValueKind() == JsonValueKind.Number && decimal.TryParse(v.ToJsonString(),
            System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var n) => n.ToString(System.Globalization.CultureInfo.InvariantCulture),
        _ => node.ToJsonString(),
    };

    private static string? Literal(string text) =>
        text is "true" or "false" ? text
        : decimal.TryParse(text, System.Globalization.NumberStyles.AllowLeadingSign | System.Globalization.NumberStyles.AllowDecimalPoint,
            System.Globalization.CultureInfo.InvariantCulture, out var n) && text.Trim() == text && text.Length > 0
            ? n.ToString(System.Globalization.CultureInfo.InvariantCulture)
            : null;
}
