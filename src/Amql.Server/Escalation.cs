using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>
/// Effort escalation for a reply that looks unreliable: it is generated again at a reasoning effort the
/// request names, and the second reply is returned (streamed: follows the first) with a note of why.
/// <code>"amql": {"escalate": {"to": "high", "on": ["unfinished", "looped", "unconfident"], "entropy": 1.5}}</code>
/// or <code>"amql": {"escalate": "high"}</code>. The effort goes to the chat template as
/// <c>reasoning_effort</c>, as the request's own effort does, so any model whose template reads it
/// can escalate; the signals are model-agnostic: the reply did not finish, the loop guard stopped
/// it, or its mean token entropy was above the threshold (top-1 logprobs are read internally).
/// A reply with tool calls is never escalated (a call is an act, not an answer).
/// </summary>
internal sealed record Escalation(string To, bool Unfinished, bool Looped, bool Unconfident, float Entropy, string Say)
{
    public const float DefaultEntropy = 1.5f;

    /// <summary>What a streamed correction says before it reasons again; empty for nothing.</summary>
    public const string DefaultSay = "\n\n... I need to think harder about this.\n\n";

    public static Escalation? Parse(JsonElement body)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("amql", out var amql) || amql.ValueKind != JsonValueKind.Object ||
            !amql.TryGetProperty("escalate", out var e) || e.ValueKind is JsonValueKind.Null or JsonValueKind.False)
        {
            return null;
        }
        if (e.ValueKind == JsonValueKind.String)
        {
            string name = e.GetString() ?? "";
            if (name.Length == 0)
            {
                throw new ApiException(400, "'amql.escalate' names the effort to retry at", param: "amql.escalate");
            }
            return new Escalation(name, true, true, true, DefaultEntropy, DefaultSay);
        }
        if (e.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "'amql.escalate' is an effort or an object with 'to'", param: "amql.escalate");
        }
        if (!e.TryGetProperty("to", out var to) || to.ValueKind != JsonValueKind.String || string.IsNullOrEmpty(to.GetString()))
        {
            throw new ApiException(400, "'amql.escalate.to' names the effort to retry at", param: "amql.escalate.to");
        }
        // A signal misspelled, or a threshold that is none, would quietly never fire.
        HashSet<string>? named = null;
        if (e.TryGetProperty("on", out var on) && on.ValueKind != JsonValueKind.Null)
        {
            if (on.ValueKind != JsonValueKind.Array || on.GetArrayLength() == 0 ||
                on.EnumerateArray().Any(x => x.ValueKind != JsonValueKind.String || x.GetString() is not ("unfinished" or "looped" or "unconfident")))
            {
                throw new ApiException(400, "'amql.escalate.on' is a list of 'unfinished', 'looped' and 'unconfident'", param: "amql.escalate.on");
            }
            named = on.EnumerateArray().Select(x => x.GetString()!).ToHashSet(StringComparer.Ordinal);
        }
        bool On(string signal) => named is null || named.Contains(signal);
        float entropy = DefaultEntropy;
        if (e.TryGetProperty("entropy", out var en) && en.ValueKind != JsonValueKind.Null &&
            (en.ValueKind != JsonValueKind.Number || !en.TryGetSingle(out entropy) || !(entropy > 0)))
        {
            throw new ApiException(400, "'amql.escalate.entropy' is a number of nats above 0", param: "amql.escalate.entropy");
        }
        string say = e.TryGetProperty("say", out var sy) && sy.ValueKind == JsonValueKind.String ? sy.GetString()! : e.TryGetProperty("say", out var no) && no.ValueKind is JsonValueKind.False or JsonValueKind.Null ? "" : DefaultSay;
        return new Escalation(to.GetString()!, On("unfinished"), On("looped"), On("unconfident"), entropy, say);
    }

    /// <summary>Why this reply should be generated again, or null when it should stand.</summary>
    public string? Reason(GenerationResult result)
    {
        if (result.FinishReason is "cancelled" or "error")
        {
            return null;   // no one waits for it, or the model failed: neither is the reply's doing
        }
        if (Unfinished && result.FinishReason is not ("stop" or "tool_calls"))
        {
            return $"unfinished ({result.FinishReason})";
        }
        if (Looped && result.Looped is not null)
        {
            return "looped";
        }
        if (Unconfident && result.MeanEntropy is { } h && h > Entropy)
        {
            return $"unconfident (mean token entropy {h.ToString("F2", System.Globalization.CultureInfo.InvariantCulture)} nats, above {Entropy.ToString("0.##", System.Globalization.CultureInfo.InvariantCulture)})";
        }
        return null;
    }

    /// <summary>The note a completion carries when it was escalated.</summary>
    public static JsonObject Note(string? from, Escalation to, string because) => new()
    {
        ["escalated"] = new JsonObject { ["from"] = from ?? "default", ["to"] = to.To, ["because"] = because },
    };
}
