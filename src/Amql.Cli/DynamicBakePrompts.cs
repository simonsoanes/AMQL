using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference.DynamicAdapters;
using Amql.Merge;

namespace Amql.Cli;

/// <summary>
/// The prompts a dynamic adapter is trained on, rendered as the server renders a request against its prefix:
/// the model's own chat template applied to the prefix's system prompt and a candidate's messages, with the tools
/// either as the prefix holds them (canonical, name-sorted) or shrunk (<see cref="PrefixShrink.Tools"/>: the baked
/// tools without their parameter schemas), then tokenised.
/// </summary>
public sealed class DynamicPrompts
{
    private readonly ChatTemplate _template;
    private readonly HfTokenizer _tokenizer;
    private readonly DynamicPrefix _prefix;

    /// <summary>The prompts of <paramref name="prefix"/> with <paramref name="baked"/> shrunk out of its tools.</summary>
    public DynamicPrompts(ChatTemplate template, HfTokenizer tokenizer, DynamicPrefix prefix, IReadOnlyList<string> baked)
    {
        _template = template;
        _tokenizer = tokenizer;
        _prefix = prefix;
        Baked = baked;
        Whole = BakedTools.IsWhole(prefix.Hash, baked);
        FullTools = Elements(prefix.Tools);
        ShrunkTools = Whole ? [] : Elements(PrefixShrink.Tools(prefix.Tools, baked));
    }

    /// <summary>Whether the adapter carries the whole prefix (<see cref="BakedTools.WholePrefix"/>): its prompts leave out
    /// the system prompt and every tool, as the server renders a request on such a version.</summary>
    public bool Whole { get; }

    /// <summary>The tools baked into the adapter.</summary>
    public IReadOnlyList<string> Baked { get; }

    /// <summary>The prefix's tools as they are, in canonical order.</summary>
    public IReadOnlyList<JsonElement> FullTools { get; }

    /// <summary>The prefix's tools with the baked ones shrunk, in canonical order.</summary>
    public IReadOnlyList<JsonElement> ShrunkTools { get; }

    /// <summary>The text of a request: the prefix's system prompt (when it has one) then <paramref name="messages"/>,
    /// with the shrunk tools or the full ones. Shrunk, an adapter that carries the whole prefix has neither the system
    /// prompt nor any tool: <paramref name="messages"/> alone.</summary>
    public string Render(JsonArray messages, bool thinking, JsonObject? variables, bool shrunk = true)
    {
        var list = new List<ChatMessage>();
        if (_prefix.System.Length > 0 && !(shrunk && Whole))
        {
            list.Add(new ChatMessage("system", _prefix.System));
        }
        list.AddRange(Messages(messages));
        return _template.Apply(list, thinking, shrunk && Whole ? null : shrunk ? ShrunkTools : FullTools, Variables(variables));
    }

    /// <summary>The tokens of <see cref="Render"/>, as the server encodes a rendered prompt.</summary>
    public int[] Prompt(JsonArray messages, bool thinking, JsonObject? variables, bool shrunk = true) =>
        _tokenizer.EncodeToIds(Render(messages, thinking, variables, shrunk)).ToArray();

    /// <summary>
    /// The tokens one request saves with the baked tools shrunk: the prefix's system prompt and one short user
    /// message rendered with the full tools, less the same with the shrunk ones.
    /// </summary>
    public int SavedTokensPerRequest()
    {
        var probe = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "Hello." });
        return Prompt(probe, false, null, shrunk: false).Length - Prompt(probe, false, null, shrunk: true).Length;
    }

    /// <summary>
    /// A candidate as a training example: the shrunk prompt it was asked with, and the reply it got
    /// (<see cref="DynamicCandidate.ReplyTokens"/> as generated when recorded, else its text tokenised), ending
    /// in the stop token it ended in when that was recorded. Null, with why, when it cannot be one: its messages do
    /// not render, the prompt or the reply is empty, or the whole is longer than <paramref name="maxTokens"/>.
    /// </summary>
    public LoraExample? Example(string id, DynamicCandidate candidate, int maxTokens, out string? why)
    {
        int[] prompt;
        try
        {
            prompt = Prompt(candidate.Messages, Thinking(candidate), VariablesOf(candidate));
        }
        catch (Exception e) when (e is ChatTemplateException or FormatException or JsonException or InvalidOperationException)
        {
            why = "does not render: " + e.Message;
            return null;
        }
        int[] completion = Completion(candidate, _tokenizer);
        why = prompt.Length == 0 ? "empty prompt"
            : completion.Length == 0 ? "empty reply"
            : prompt.Length + completion.Length > maxTokens ? $"{prompt.Length + completion.Length} tokens, over {maxTokens}"
            : null;
        return why is null ? new LoraExample(id, prompt, completion) : null;
    }

    /// <summary>A candidate's reply as tokens: its recorded tokens as they are, else its text encoded; then its stop
    /// token when one was recorded and it is not already the last.</summary>
    public static int[] Completion(DynamicCandidate candidate, HfTokenizer tokenizer)
    {
        var ids = candidate.ReplyTokens is { } recorded ? recorded.ToList() : tokenizer.EncodeToIds(candidate.Reply).ToList();
        if (candidate.Extra?["stop_token"] is JsonValue stop && stop.TryGetValue(out int id) && (ids.Count == 0 || ids[^1] != id))
        {
            ids.Add(id);
        }
        return ids.ToArray();
    }

    /// <summary>Whether the request asked for thinking (<c>extra.thinking</c>).</summary>
    public static bool Thinking(DynamicCandidate candidate) =>
        candidate.Extra?["thinking"] is JsonValue v && v.TryGetValue(out bool b) && b;

    /// <summary>Whether the reply was generated with a dynamic adapter (<c>extra.adapted</c>).</summary>
    public static bool Adapted(DynamicCandidate candidate) =>
        candidate.Extra?["adapted"] is JsonValue v && v.TryGetValue(out bool b) && b;

    /// <summary>The request's template variables (<c>extra.variables</c>), or null.</summary>
    public static JsonObject? VariablesOf(DynamicCandidate candidate) => candidate.Extra?["variables"] as JsonObject;

    /// <summary>
    /// OpenAI-style messages as chat turns, as the server reads a request's: <c>developer</c> is <c>system</c>;
    /// content is a string or text parts (an image is refused: the bake has no picture to give); an assistant turn
    /// keeps its reasoning and its <c>tool_calls</c>, whose arguments are a JSON object or a string holding one; a
    /// <c>tool</c> turn keeps the call it answers.
    /// </summary>
    public static List<ChatMessage> Messages(JsonArray messages)
    {
        var list = new List<ChatMessage>();
        foreach (var node in messages)
        {
            if (node is not JsonObject m || m["role"] is not JsonValue roleValue || !roleValue.TryGetValue(out string? role))
            {
                throw new FormatException("a message has no role");
            }
            role = role == "developer" ? "system" : role;
            string content = m["content"] switch
            {
                null => "",
                JsonValue v when v.TryGetValue(out string? s) => s,
                JsonArray parts => string.Concat(parts.Select(Part)),
                _ => throw new FormatException("a message's content is neither text nor parts"),
            };
            var message = new ChatMessage(role, content);
            if (role == "tool")
            {
                message = message with { CallId = Text(m["tool_call_id"]), Name = Text(m["name"]) };
            }
            if (role == "assistant" && (Text(m["reasoning_content"]) ?? Text(m["reasoning"])) is { } reasoning)
            {
                message = message with { Reasoning = reasoning };
            }
            if (m["tool_calls"] is JsonArray { Count: > 0 } calls)
            {
                message = message with
                {
                    ToolCalls = calls.Select(c =>
                    {
                        var function = c?["function"] as JsonObject ?? throw new FormatException("a tool call has no function");
                        string name = Text(function["name"]) ?? throw new FormatException("a tool call has no name");
                        return new ChatToolCall(name, Element(ArgumentsObject(function["arguments"]))) { Id = Text(c!["id"]) };
                    }).ToList(),
                };
            }
            list.Add(message);
        }
        return list;

        static string Part(JsonNode? part) => part switch
        {
            JsonValue v when v.TryGetValue(out string? s) => s,
            JsonObject o when Text(o["type"]) is "text" or "input_text" or "output_text" && Text(o["text"]) is { } t => t,
            _ => throw new FormatException("a message holds an image or a part that is not text"),
        };
    }

    /// <summary>A call's arguments as an object: the object itself, or a string holding one (empty: none).</summary>
    public static JsonObject ArgumentsObject(JsonNode? arguments)
    {
        switch (arguments)
        {
            case null:
                return new JsonObject();
            case JsonObject o:
                return (JsonObject)o.DeepClone();
            case JsonValue v when v.TryGetValue(out string? s):
                if (string.IsNullOrWhiteSpace(s))
                {
                    return new JsonObject();
                }
                return JsonNode.Parse(s) as JsonObject ?? throw new FormatException("a call's arguments are not a JSON object");
            default:
                throw new FormatException("a call's arguments are not a JSON object");
        }
    }

    private static string? Text(JsonNode? node) => node is JsonValue v && v.TryGetValue(out string? s) ? s : null;

    private static JsonElement Element(JsonNode? node)
    {
        using var doc = JsonDocument.Parse(node?.ToJsonString() ?? "null");
        return doc.RootElement.Clone();
    }

    private static List<JsonElement> Elements(JsonArray array) => array.Select(Element).ToList();

    private static Dictionary<string, JsonElement>? Variables(JsonObject? variables) =>
        variables is null ? null : variables.ToDictionary(p => p.Key, p => Element(p.Value), StringComparer.Ordinal);
}
