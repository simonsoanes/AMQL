using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Cli;

namespace Amql.Server;

/// <summary>One call of a conversation and its result, in order.</summary>
public sealed record MadeCall(string Name, string Arguments, string Result);

/// <summary>Reads a conversation's calls and their results.</summary>
public static class ConversationCalls
{
    /// <summary>Every call with a result, in the order made: a turn's results follow it, in order.</summary>
    public static List<MadeCall> Made(IReadOnlyList<ChatMessage> messages)
    {
        var made = new List<MadeCall>();
        for (int i = 0; i < messages.Count; i++)
        {
            if (messages[i].Role != "assistant" || messages[i].ToolCalls is not { Count: > 0 } calls)
            {
                continue;
            }
            for (int c = 0; c < calls.Count && i + 1 + c < messages.Count && messages[i + 1 + c].Role == "tool"; c++)
            {
                string args = calls[c].Arguments.ValueKind == JsonValueKind.Undefined ? "{}" : calls[c].Arguments.GetRawText();
                made.Add(new MadeCall(calls[c].Name, args, messages[i + 1 + c].Content));
            }
        }
        return made;
    }

    /// <summary>The names of every call the conversation's assistant messages make, results or not, in order.</summary>
    public static List<string> Names(IReadOnlyList<ChatMessage> messages) =>
        messages.Where(m => m.Role == "assistant").SelectMany(m => m.ToolCalls ?? []).Select(c => c.Name).ToList();
}

/// <summary>What the stall rule rules for a reply: the tools it may not call, or no calls at all.</summary>
/// <param name="Streak">How many calls in a row, the latest last, have brought nothing new.</param>
/// <param name="Withheld">The tools those calls used, which the reply may not call.</param>
/// <param name="CloseCalls">The streak has gone on past being steered: the reply makes no call and says where things stand.</param>
public sealed record StallVerdict(int Streak, IReadOnlySet<string> Withheld, bool CloseCalls);

/// <summary>
/// The stall rule. An agent can read, list and search for a whole run and never act: every call
/// returns what it has seen already, the same few tools go round, and the tools that would change
/// something are never called. Nothing here knows what a tool does. A call has brought something
/// new when its result differs from the last result of the same call (something changed), or holds
/// at least two words seen nowhere before in the turn: not in an earlier result, and not in any
/// call's arguments (a search echoes its pattern, an edit its code). Once <c>K</c> calls in a row
/// bring nothing new, the tools they used are withheld, so the reply goes on with the others
/// (graded like the repeated-call guard); once <c>2K</c> do, the reply makes no call at all and
/// says where things stand, which hands the turn back.
/// </summary>
public static class StallRule
{
    // Build ids, hashes, line numbers, timings: not news.
    private static readonly Regex Volatile = new(@"[0-9a-fA-F]*\d[0-9a-fA-F]*", RegexOptions.Compiled);
    private static readonly Regex Word = new(@"[A-Za-z_]{3,}", RegexOptions.Compiled);

    /// <summary>Words a result must add to count as new.</summary>
    public const int NewWords = 2;

    /// <summary>For each call, whether it brought something new.</summary>
    public static List<bool> Novelty(IReadOnlyList<MadeCall> calls)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var last = new Dictionary<string, string>(StringComparer.Ordinal);
        var novel = new List<bool>(calls.Count);
        foreach (var call in calls)
        {
            string key = RepeatedCalls.Key(call.Name, call.Arguments);
            string result = Volatile.Replace(Text(call.Result), "#");
            foreach (Match w in Word.Matches(Volatile.Replace(Text(call.Arguments), "#")))
            {
                seen.Add(w.Value);
            }
            bool changed = last.TryGetValue(key, out var before) && before != result;
            int fresh = 0;
            foreach (Match w in Word.Matches(result))
            {
                if (seen.Add(w.Value))
                {
                    fresh++;
                }
            }
            novel.Add(changed || fresh >= NewWords);
            last[key] = result;
        }
        return novel;
    }

    /// <summary>
    /// The rule for the next reply of a turn (its messages since the user's message), with
    /// <paramref name="offered"/> the request's tools and <paramref name="k"/> the streak that
    /// sets it off (0: off). Null when it does not act.
    /// </summary>
    public static StallVerdict? Decide(IReadOnlyList<ChatMessage> turn, IReadOnlyCollection<string> offered, int k)
    {
        if (k <= 0 || offered.Count == 0)
        {
            return null;
        }
        var calls = ConversationCalls.Made(turn);
        var novel = Novelty(calls);
        int streak = 0;
        while (streak < novel.Count && !novel[novel.Count - 1 - streak])
        {
            streak++;
        }
        if (streak < k)
        {
            return null;
        }
        var used = calls.Skip(calls.Count - streak).Select(c => c.Name).ToHashSet(StringComparer.Ordinal);
        if (streak >= 2 * k)
        {
            return new StallVerdict(streak, offered.ToHashSet(StringComparer.Ordinal), CloseCalls: true);
        }
        // Nothing to steer to: every tool on offer went round in the streak. Wait for 2K.
        return offered.Any(t => !used.Contains(t)) ? new StallVerdict(streak, used, CloseCalls: false) : null;
    }

    /// <summary>A result's or arguments' text: a JSON value's keys and strings, unescaped; anything else as it is.</summary>
    public static string Text(string content)
    {
        string trimmed = content.TrimStart();
        if (trimmed.Length == 0 || trimmed[0] is not ('{' or '['))
        {
            return content;
        }
        JsonNode? node;
        try
        {
            node = JsonNode.Parse(content);
        }
        catch (JsonException)
        {
            return content;
        }
        var parts = new List<string>();
        void Walk(JsonNode? n)
        {
            switch (n)
            {
                case JsonObject o:
                    foreach (var (name, value) in o)
                    {
                        parts.Add(name);
                        Walk(value);
                    }
                    break;
                case JsonArray a:
                    foreach (var v in a)
                    {
                        Walk(v);
                    }
                    break;
                case JsonValue v when v.TryGetValue<string>(out var s):
                    parts.Add(s);
                    break;
                case JsonValue v:
                    parts.Add(v.ToJsonString());
                    break;
            }
        }
        Walk(node);
        return string.Join("\n", parts);
    }
}

/// <summary>
/// "After a call to one of <see cref="After"/>, the turn does not end before a call to one of
/// <see cref="Check"/>": an agent that edits must build or test before it stops. Each is a pattern
/// over tool names (<c>|</c> between alternatives, <c>*</c> for any run of characters). A call to one
/// of <see cref="Finish"/> (optional) counts as ending the turn, as a reply with no call does. The rule
/// steers a turn at most <see cref="Max"/> times.
/// </summary>
public sealed record CheckRelation(string After, string Check, string? Finish = null, int Max = CheckRelation.DefaultMax)
{
    public const int DefaultMax = 3;

    /// <summary><c>AFTER:CHECK[:FINISH[:MAX]]</c>, as <c>--check-before-finish</c> takes it.</summary>
    public static CheckRelation Parse(string spec)
    {
        var parts = spec.Split(':');
        if (parts.Length is < 2 or > 4 || parts[0].Trim().Length == 0 || parts[1].Trim().Length == 0)
        {
            throw new ArgumentException($"'{spec}' is not AFTER:CHECK[:FINISH[:MAX]] (patterns over tool names, | between alternatives, * for any run)");
        }
        int max = DefaultMax;
        if (parts.Length == 4 && (!int.TryParse(parts[3], out max) || max < 0))
        {
            throw new ArgumentException($"'{spec}': MAX must be a count (0 or more)");
        }
        string? finish = parts.Length >= 3 && parts[2].Trim().Length > 0 ? parts[2].Trim() : null;
        return new CheckRelation(parts[0].Trim(), parts[1].Trim(), finish, max);
    }

    /// <summary>The request's <c>check_before_finish</c>: a spec string, an object
    /// <c>{"after", "check", "finish"?, "max"?}</c>, or an array of either; <c>[]</c> for none.</summary>
    public static List<CheckRelation> FromJson(JsonElement value)
    {
        var list = new List<CheckRelation>();
        switch (value.ValueKind)
        {
            case JsonValueKind.Array:
                foreach (var item in value.EnumerateArray())
                {
                    list.AddRange(FromJson(item));
                }
                return list;
            case JsonValueKind.String:
                list.Add(Parse(value.GetString()!));
                return list;
            case JsonValueKind.Null:
                return list;
            case JsonValueKind.Object:
            {
                string? Field(string name) => value.TryGetProperty(name, out var f) && f.ValueKind == JsonValueKind.String ? f.GetString() : null;
                string after = Field("after") ?? throw new ArgumentException("a check_before_finish relation needs 'after'");
                string check = Field("check") ?? throw new ArgumentException("a check_before_finish relation needs 'check'");
                int max = DefaultMax;
                if (value.TryGetProperty("max", out var m) && (m.ValueKind != JsonValueKind.Number || !m.TryGetInt32(out max) || max < 0))
                {
                    throw new ArgumentException("check_before_finish 'max' must be a count (0 or more)");
                }
                list.Add(new CheckRelation(after, check, Field("finish") is { Length: > 0 } f ? f : null, max));
                return list;
            }
            default:
                throw new ArgumentException("check_before_finish is a relation (\"AFTER:CHECK[:FINISH[:MAX]]\" or {after, check, finish, max}) or an array of them");
        }
    }

    public override string ToString() => $"{After}:{Check}:{Finish}:{Max}";
}

/// <summary>The check-before-finish rule's decision for a turn.</summary>
public static class FinishCheck
{
    /// <summary>What the reply says before the check it is made to run; also how the rule counts
    /// the times it has steered a turn (a client sends the reply's text back).</summary>
    public const string Lead = "Before I finish, I will check my changes:";

    /// <summary>Whether a tool name matches a pattern: alternatives between <c>|</c>, <c>*</c> any run.</summary>
    public static bool Matches(string pattern, string name) =>
        pattern.Split('|').Any(p => p.Trim() is { Length: > 0 } alt &&
            Regex.IsMatch(name, "^" + string.Join(".*", alt.Split('*').Select(Regex.Escape)) + "$", RegexOptions.CultureInvariant));

    /// <summary>
    /// The relation the turn (its messages since the user's message) still owes: a call matching
    /// its <c>After</c> with no call matching its <c>Check</c> since, where the request offers a
    /// check tool, and the rule has not already steered the turn <c>Max</c> times. Null if none.
    /// </summary>
    public static CheckRelation? Owed(IReadOnlyList<ChatMessage> turn, IReadOnlyList<CheckRelation> relations, IReadOnlyCollection<string> offered)
    {
        if (relations.Count == 0 || offered.Count == 0)
        {
            return null;
        }
        var names = ConversationCalls.Names(turn);
        int steered = turn.Count(m => m.Role == "assistant" && m.Content.Contains(Lead, StringComparison.Ordinal));
        foreach (var r in relations)
        {
            if (steered >= r.Max || !offered.Any(t => Matches(r.Check, t)))
            {
                continue;
            }
            int lastAfter = names.FindLastIndex(n => Matches(r.After, n));
            int lastCheck = names.FindLastIndex(n => Matches(r.Check, n));
            if (lastAfter >= 0 && lastAfter > lastCheck)
            {
                return r;
            }
        }
        return null;
    }
}
