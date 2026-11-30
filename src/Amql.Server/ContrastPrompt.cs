using System.Globalization;
using System.Text.Json;
using Amql.Cli;

namespace Amql.Server;

/// <summary>How a request is contrasted with its context taken out (see <see cref="ContrastPrompt"/>).</summary>
/// <param name="Alpha">The contrast's strength a: (1 + a)·with − a·without.</param>
/// <param name="Messages">Which messages are the context: roles (<c>tool</c>, <c>user</c>, <c>system</c>,
/// <c>assistant</c>) or indices into the request's messages (negative from the end).</param>
/// <param name="Mode"><c>blank</c> (the message stays, its content empty) or <c>drop</c> (left out).</param>
/// <param name="Plausibility">Only tokens at least this fraction of the top token's probability
/// (with the context) may be chosen.</param>
/// <param name="InThinking">Contrast the reasoning too, not only the answer.</param>
public sealed record ContrastRequest(float Alpha, IReadOnlyList<string> Messages, string Mode = "blank", float Plausibility = 0.1f, bool InThinking = false);

/// <summary>A reply's contrast, ready to run: the prompt without its context, as tokens.</summary>
/// <param name="With">The prompt the plan was made for.</param>
/// <param name="Without">The same prompt with the context blanked or dropped.</param>
public sealed record ContrastPlan(int[] With, int[] Without, float Alpha, float Plausibility, bool InThinking, string What)
{
    /// <summary>The plan for a prompt that carries on from <see cref="With"/> (a reply generated again
    /// after part of it, say): the same tokens go after <see cref="Without"/>. Null when the prompt
    /// does not start with <see cref="With"/>.</summary>
    public ContrastPlan? For(int[] prompt)
    {
        if (prompt.Length < With.Length || !prompt.AsSpan(0, With.Length).SequenceEqual(With))
        {
            return null;
        }
        if (prompt.Length == With.Length)
        {
            return this;
        }
        return this with { With = prompt, Without = [.. Without, .. prompt.AsSpan(With.Length)] };
    }
}

/// <summary>
/// The prompt a contrasted reply is compared with: the request's own messages, with those named as
/// the context (all tool results by default) blanked or dropped, rendered by the same template with
/// the same tools and settings. Nothing here knows a model: what counts as the context is the
/// request's (<c>context_contrast</c>) or the server's (<c>--contrast-messages</c>) to say.
/// </summary>
public static class ContrastPrompt
{
    /// <summary>The strength used when a request turns the contrast on without one and the server has none.</summary>
    public const float DefaultAlpha = 0.5f;

    /// <summary>The server's defaults (<c>--contrast</c>, <c>--contrast-messages</c>, <c>--contrast-mode</c>,
    /// <c>--contrast-plausibility</c>, <c>--contrast-thinking</c>). Alpha 0: off unless a request asks.</summary>
    public static ContrastRequest Defaults { get; set; } = new(0, ["tool"]);

    public static readonly string[] Roles = ["system", "user", "assistant", "tool"];

    public static void Log(string line) => Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} contrast: {line}");

    /// <summary>
    /// The request's contrast: <c>context_contrast</c> as false or 0 (off), true (on, the server's
    /// settings), a number (the strength), or an object (<c>alpha</c>, <c>messages</c>, <c>mode</c>,
    /// <c>plausibility</c>, <c>thinking</c>; what it leaves out comes from the server). Without the
    /// field, the server's default (null when that is off). Throws <see cref="ArgumentException"/> for
    /// a field it cannot read.
    /// </summary>
    public static ContrastRequest? Parse(JsonElement body, ContrastRequest defaults)
    {
        if (!body.TryGetProperty("context_contrast", out var c) || c.ValueKind == JsonValueKind.Null)
        {
            return defaults.Alpha > 0 ? defaults : null;
        }
        var on = defaults with { Alpha = defaults.Alpha > 0 ? defaults.Alpha : DefaultAlpha };
        switch (c.ValueKind)
        {
            case JsonValueKind.False:
                return null;
            case JsonValueKind.True:
                return on;
            case JsonValueKind.Number:
            {
                float a = Strength(c);
                return a == 0 ? null : on with { Alpha = a };
            }
            case JsonValueKind.Object:
            {
                var r = on;
                foreach (var f in c.EnumerateObject())
                {
                    switch (f.Name)
                    {
                        case "alpha":
                            r = r with { Alpha = Strength(f.Value) };
                            break;
                        case "messages":
                            r = r with { Messages = Selectors(f.Value) };
                            break;
                        case "mode":
                            r = r with { Mode = f.Value.GetString() is "blank" or "drop" ? f.Value.GetString()! : throw new ArgumentException("'mode' is blank or drop") };
                            break;
                        case "plausibility":
                            r = r with { Plausibility = f.Value.ValueKind == JsonValueKind.Number && f.Value.GetSingle() is var b and >= 0 and <= 1 ? b : throw new ArgumentException("'plausibility' is a number from 0 to 1") };
                            break;
                        case "thinking":
                            r = r with { InThinking = f.Value.ValueKind is JsonValueKind.True or JsonValueKind.False ? f.Value.GetBoolean() : throw new ArgumentException("'thinking' is true or false") };
                            break;
                        default:
                            throw new ArgumentException($"unknown field '{f.Name}' (alpha, messages, mode, plausibility, thinking)");
                    }
                }
                return r.Alpha == 0 ? null : r;
            }
            default:
                throw new ArgumentException("is false, true, a strength, or an object");
        }
    }

    private static float Strength(JsonElement v) =>
        v.ValueKind == JsonValueKind.Number && v.GetSingle() is var a and >= 0 and <= 10 ? a : throw new ArgumentException("the strength is a number from 0 to 10");

    private static IReadOnlyList<string> Selectors(JsonElement v) => v.ValueKind switch
    {
        JsonValueKind.String => [v.GetString()!],
        JsonValueKind.Number when v.TryGetInt32(out int i) => [i.ToString(CultureInfo.InvariantCulture)],
        JsonValueKind.Array => v.EnumerateArray().Select(e => e.ValueKind switch
        {
            JsonValueKind.String => e.GetString()!,
            JsonValueKind.Number when e.TryGetInt32(out int i) => i.ToString(CultureInfo.InvariantCulture),
            _ => throw new ArgumentException("'messages' holds roles and message indices"),
        }).ToList(),
        _ => throw new ArgumentException("'messages' is a role, an index, or a list of them"),
    };

    /// <summary>Reads a comma-separated list of selectors (<c>--contrast-messages tool,0</c>).</summary>
    public static IReadOnlyList<string> SelectorList(string list)
    {
        var all = list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        foreach (var s in all)
        {
            if (!int.TryParse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out _) && !Roles.Contains(Role(s)))
            {
                throw new ArgumentException($"'{s}' is neither a role ({string.Join(", ", Roles)}) nor a message index");
            }
        }
        return all;
    }

    private static string Role(string s) => s == "developer" ? "system" : s;

    /// <summary>The indices of the messages the selectors name. Throws <see cref="ArgumentException"/>
    /// for an index past the conversation or an unknown role.</summary>
    public static IReadOnlySet<int> Select(IReadOnlyList<ChatMessage> messages, IReadOnlyList<string> selectors)
    {
        var chosen = new SortedSet<int>();
        foreach (var s in selectors)
        {
            if (int.TryParse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int i))
            {
                int at = i < 0 ? messages.Count + i : i;
                if (at < 0 || at >= messages.Count)
                {
                    throw new ArgumentException($"message {i} is past the conversation's {messages.Count}");
                }
                chosen.Add(at);
            }
            else if (Roles.Contains(Role(s)))
            {
                for (int m = 0; m < messages.Count; m++)
                {
                    if (messages[m].Role == Role(s))
                    {
                        chosen.Add(m);
                    }
                }
            }
            else
            {
                throw new ArgumentException($"'{s}' is neither a role ({string.Join(", ", Roles)}) nor a message index");
            }
        }
        return chosen;
    }

    /// <summary>The messages with those at <paramref name="chosen"/> marked as the context.</summary>
    public static List<ChatMessage> Mark(IReadOnlyList<ChatMessage> messages, IReadOnlySet<int> chosen) =>
        messages.Select((m, i) => chosen.Contains(i) ? m with { Contrast = true } : m).ToList();

    /// <summary>The conversation without its context: each marked message blanked (its words and
    /// reasoning emptied; an assistant's calls stay, so what answers them still has a question) or
    /// dropped.</summary>
    public static List<ChatMessage> Without(IReadOnlyList<ChatMessage> messages, string mode) => mode switch
    {
        "drop" => messages.Where(m => !m.Contrast).ToList(),
        "blank" => messages.Select(m => m.Contrast ? m with { Content = "", Reasoning = null, Parts = null } : m).ToList(),
        _ => throw new ArgumentException($"mode '{mode}' is blank or drop"),
    };

    /// <summary>
    /// The plan for a request: its prompt rendered again without the marked messages. Null, with
    /// the reason logged, when the reply is to run plain: no contrast asked for, nothing marked,
    /// images in the prompt (their places would differ), the template refuses the conversation
    /// without them, or the prompt comes out the same.
    /// </summary>
    public static ContrastPlan? Plan(ContrastRequest? request, IReadOnlyList<ChatMessage> messages, int[] prompt, bool hasImages,
        Func<IReadOnlyList<ChatMessage>, int[]> encode, Action<string>? log = null)
    {
        log ??= Log;
        if (request is null)
        {
            return null;
        }
        int marked = messages.Count(m => m.Contrast);
        if (marked == 0)
        {
            log($"runs plain: no message is the context ({string.Join(", ", request.Messages)})");
            return null;
        }
        if (hasImages)
        {
            log("runs plain: the prompt has images");
            return null;
        }
        string mode = request.Mode;
        int[] without;
        try
        {
            without = encode(Without(messages, mode));
        }
        catch (Exception e) when (mode == "drop" && e is ChatTemplateException or ArgumentException)
        {
            // A template that will not render a call without its result may render it blank.
            log($"the template refuses the conversation with the context dropped ({e.Message}); blanking it instead");
            mode = "blank";
            try
            {
                without = encode(Without(messages, mode));
            }
            catch (Exception again) when (again is ChatTemplateException or ArgumentException)
            {
                log($"runs plain: the template refuses the conversation without the context ({again.Message})");
                return null;
            }
        }
        catch (Exception e) when (e is ChatTemplateException or ArgumentException)
        {
            log($"runs plain: the template refuses the conversation without the context ({e.Message})");
            return null;
        }
        if (without.AsSpan().SequenceEqual(prompt))
        {
            log("runs plain: the prompt without the context is the same prompt");
            return null;
        }
        string what = $"{marked} message{(marked == 1 ? "" : "s")} {(mode == "drop" ? "dropped" : "blanked")}, {prompt.Length} -> {without.Length} tokens";
        return new ContrastPlan(prompt, without, request.Alpha, request.Plausibility, request.InThinking, what);
    }
}
