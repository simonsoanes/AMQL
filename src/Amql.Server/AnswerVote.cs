using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Server;

/// <summary>
/// Fork and vote: a reply reasons once, then at the point its reasoning closes it branches into
/// <see cref="Answers"/> answers that share the whole prefix (the reply's own, as it would have
/// gone on, and the rest sampled at <see cref="Temperature"/>), and the answer most of them agree
/// on is returned (<see cref="AnswerVote"/>).
/// </summary>
/// <param name="Answers">How many answers in all, the reply's own among them (3 to 8; 0 is off).</param>
/// <param name="Temperature">The other answers' sampling temperature.</param>
public sealed record VoteSettings(int Answers, float Temperature = VoteSettings.DefaultTemperature)
{
    public const float DefaultTemperature = 0.6f;

    /// <summary>The most answers: one batch step (<see cref="Amql.Inference.GpuEngine.MaxBatch"/>).</summary>
    public const int Most = Amql.Inference.GpuEngine.MaxBatch;

    /// <summary>Top-p and top-k for the sampled answers when the request does not narrow its own.</summary>
    public const float TopP = 0.95f;
    public const int TopK = 20;
}

/// <summary>How a vote went, for the response's usage and the log.</summary>
/// <param name="Answers">Answers generated (1 when the vote did not run).</param>
/// <param name="Agreed">Answers in the chosen one's group (1 when nothing agreed and the reply's own was kept; 0 when no answer could be read).</param>
/// <param name="Abstained">Answers that gave nothing to compare (empty, or cut at the token limit).</param>
/// <param name="Chosen">The answer returned: 0 is the reply's own.</param>
/// <param name="Key">What the chosen group agreed on, as compared.</param>
/// <param name="AnswerTokens">Tokens sampled for the other answers (the reply's own are its own).</param>
/// <param name="Note">Why the vote did not run, or how it fell back.</param>
public sealed record VoteReport(int Answers, int Agreed, int Abstained, int Chosen, string? Key, int AnswerTokens, string? Note)
{
    public JsonObject ToJson()
    {
        var o = new JsonObject
        {
            ["answers"] = Answers,
            ["agreed"] = Agreed,
            ["abstained"] = Abstained,
            ["chosen"] = Chosen,
            ["answer_tokens"] = AnswerTokens,
        };
        if (Key is not null)
        {
            o["key"] = Key;
        }
        if (Note is not null)
        {
            o["note"] = Note;
        }
        return o;
    }

    /// <summary>One line for the log.</summary>
    public string Summary() => Answers <= 1
        ? $"vote: not run ({Note})"
        : $"vote: {Agreed} of {Answers} answers agree{(Key is null ? "" : $" on {JsonSerializer.Serialize(Key.Length > 60 ? Key[..60] + "…" : Key)}")}" +
          $"{(Abstained > 0 ? $", {Abstained} abstained" : "")}; answer {Chosen} returned, {AnswerTokens} tokens for the other answers" +
          (Note is null ? "" : $" ({Note})");
}

/// <summary>
/// The choosing rule. Answers are free text, so each is reduced to a key and the keys are counted.
/// <list type="number">
/// <item>Where it says its answer — the last <c>\boxed{…}</c>, else the last line that gives one
/// (<c>Answer: 12</c>, <c>**Final answer:** B</c>, <c>The answer is 12.</c>) — that is the answer;
/// else its last line with a letter or digit (blank lines, code fences and rules skipped).</item>
/// <item>A number decides when there is one: the last in that span, as
/// <see cref="Amql.Inference.Reasoning.ReplyAnalysis.Extract"/> and <c>entail bench</c> score a
/// reply (thousands separators dropped, a whole decimal read whole), so "42", "**42**",
/// "The total is 42 apples." and "\boxed{42}" agree.</item>
/// <item>Otherwise the span itself, in lower case, its whitespace collapsed and markdown emphasis,
/// backticks, dollar signs and trailing punctuation removed ("B", "**B**." and "b" agree).</item>
/// </list>
/// An answer cut at the token limit, or empty, abstains. The largest group of two or more wins;
/// a tie goes to the group holding the reply's own answer, else to the earliest. When no two agree,
/// the reply's own answer (answer 0: greedy, or sampled as the request asked) is returned, so a vote
/// never does worse than the reply would have alone on a question where nothing agrees.
/// </summary>
public static class AnswerVote
{
    private static readonly Regex Number = new(@"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", RegexOptions.Compiled);
    // Innermost-brace content is enough for the answers a vote compares; nested braces are read as written.
    private static readonly Regex Boxed = new(@"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", RegexOptions.Compiled);
    private static readonly Regex AnswerLine = new(
        @"^[\s*#>_]*(?:the\s+)?(?:final\s+)?answer(?:[\s*_]*[:=]|\s+is\b)[\s*_]*(?<value>.+?)\s*$",
        RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.Multiline);
    private static readonly Regex Emphasis = new(@"[*_`$]+", RegexOptions.Compiled);
    private static readonly Regex Space = new(@"\s+", RegexOptions.Compiled);

    /// <summary>What an answer is compared by, or null when it gives nothing to compare.</summary>
    public static string? Key(string answer)
    {
        string text = answer.Trim();
        if (text.Length == 0)
        {
            return null;
        }
        string? span = null;
        var boxed = Boxed.Matches(text);
        if (boxed.Count > 0)
        {
            span = boxed[^1].Groups[1].Value;
        }
        else if (AnswerLine.Matches(text) is { Count: > 0 } lines)
        {
            span = lines[^1].Groups["value"].Value;
        }
        span ??= LastLine(text);
        if (span is null)
        {
            return null;
        }
        if (Number.Matches(span) is { Count: > 0 } numbers)
        {
            return "#" + NormaliseNumber(numbers[^1].Value);
        }
        string words = Words(span);
        return words.Length == 0 ? null : words;
    }

    /// <summary>The span in lower case, emphasis and trailing punctuation gone, whitespace collapsed.</summary>
    public static string Words(string span) =>
        Space.Replace(Emphasis.Replace(span, " "), " ").Trim().TrimEnd('.', '!', ';', ':', ',', ' ').Trim().ToLowerInvariant();

    private static string? LastLine(string text)
    {
        foreach (string raw in text.Split('\n').Reverse())
        {
            string line = raw.Trim();
            if (line.StartsWith("```", StringComparison.Ordinal))
            {
                continue;
            }
            if (line.Any(char.IsLetterOrDigit))
            {
                return line;
            }
        }
        return null;
    }

    private static string NormaliseNumber(string number)
    {
        string n = number.Replace(",", string.Empty, StringComparison.Ordinal);
        int dot = n.IndexOf('.');
        n = dot >= 0 && n[(dot + 1)..].All(c => c == '0') ? n[..dot] : n;
        return n is "-0" ? "0" : n;
    }

    /// <summary>
    /// The answer to return. <paramref name="answers"/>[0] is the reply's own; an answer that is not
    /// <c>Complete</c> (cut at the token limit) abstains. Returns its index, how many agreed with it,
    /// how many abstained, and the key they agreed on.
    /// </summary>
    public static (int Chosen, int Agreed, int Abstained, string? Key) Choose(IReadOnlyList<(string Text, bool Complete)> answers)
    {
        if (answers.Count == 0)
        {
            throw new ArgumentException("a vote needs at least one answer");
        }
        var keys = answers.Select(a => a.Complete ? Key(a.Text) : null).ToArray();
        int abstained = keys.Count(k => k is null);
        var groups = keys.Select((k, i) => (Key: k, Index: i))
            .Where(x => x.Key is not null)
            .GroupBy(x => x.Key!, StringComparer.Ordinal)
            .Select(g => (Key: g.Key, Members: g.Select(x => x.Index).ToList()))
            .ToList();
        var best = groups
            .OrderByDescending(g => g.Members.Count)
            .ThenByDescending(g => g.Members[0] == 0)
            .ThenBy(g => g.Members[0])
            .FirstOrDefault();
        if (best.Members is not { Count: >= 2 })
        {
            // Nothing agrees: the reply's own answer, as it would have been without a vote.
            return (0, keys[0] is null ? 0 : 1, abstained, keys[0]);
        }
        return (best.Members[0], best.Members.Count, abstained, best.Key);
    }

    /// <summary>
    /// A request's <c>vote</c>: a number of answers (<c>"vote": 5</c>), an object
    /// (<c>{"answers": 5, "temperature": 0.7}</c>), or 0 / false / null to turn a server default off.
    /// Absent: the server's default.
    /// </summary>
    public static VoteSettings? Read(JsonElement body, VoteSettings? serverDefault)
    {
        if (!body.TryGetProperty("vote", out var v))
        {
            return serverDefault;
        }
        int answers;
        float temperature = serverDefault?.Temperature ?? VoteSettings.DefaultTemperature;
        switch (v.ValueKind)
        {
            case JsonValueKind.Null or JsonValueKind.False:
                return null;
            case JsonValueKind.True:
                return serverDefault ?? new VoteSettings(5, temperature);
            case JsonValueKind.Number when v.TryGetInt32(out answers):
                break;
            case JsonValueKind.Object:
                answers = v.TryGetProperty("answers", out var a) && a.ValueKind == JsonValueKind.Number && a.TryGetInt32(out int n)
                    ? n : serverDefault?.Answers ?? 5;
                if (v.TryGetProperty("temperature", out var t))
                {
                    if (t.ValueKind != JsonValueKind.Number || !t.TryGetSingle(out temperature))
                    {
                        throw new ApiException(400, "'vote.temperature' must be a number", param: "vote");
                    }
                }
                break;
            default:
                throw new ApiException(400, "'vote' must be a number of answers, an object {\"answers\", \"temperature\"}, or 0", param: "vote");
        }
        return Validate(answers, temperature, msg => new ApiException(400, msg, param: "vote"));
    }

    /// <summary>Settings from numbers, or null for off; throws what <paramref name="fail"/> makes for a bad value.</summary>
    public static VoteSettings? Validate(int answers, float temperature, Func<string, Exception> fail)
    {
        if (answers is 0 or 1)
        {
            return null;
        }
        if (answers is < 3 or > VoteSettings.Most)
        {
            throw fail($"a vote takes 3 to {VoteSettings.Most} answers (0 turns it off; two cannot outvote each other)");
        }
        if (temperature is <= 0 or > 2)
        {
            throw fail("the vote's temperature must be in (0, 2]");
        }
        return new VoteSettings(answers, temperature);
    }

    /// <summary>The settings as the command line gives them, for the startup log.</summary>
    public static string Describe(VoteSettings s) =>
        $"{s.Answers} answers, the others at temperature {s.Temperature.ToString("0.##", CultureInfo.InvariantCulture)}";
}
