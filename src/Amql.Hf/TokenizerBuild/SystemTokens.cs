using System.Text.Json.Nodes;

namespace Amql.Hf.TokenizerBuild;

/// <summary>
/// A token that is always one token, written exactly as given, at every level: carved out of the text
/// before any split, never merged with anything, and nothing merges across it. <see cref="Purpose"/> names
/// its role in the chat template and the generation config (<see cref="SystemTokens"/>); null is a custom
/// token with no role.
/// </summary>
public sealed record SystemToken(string? Purpose, string Text, bool Special = true)
{
    public JsonObject ToJson() => new() { ["purpose"] = Purpose, ["text"] = Text, ["special"] = Special };

    public static SystemToken FromJson(JsonObject o) =>
        new((string?)o["purpose"], (string?)o["text"] ?? throw new TokenizerException("a system token needs its text"),
            (bool?)o["special"] ?? true);
}

/// <summary>A known purpose: its group, the text it has by default, and what it is for.</summary>
public sealed record SystemTokenPurpose(string Name, string Group, string DefaultText, bool OnWithGroup, string Meaning);

/// <summary>
/// The known purposes of system tokens, their groups and default texts (docs/tokenizer-generator.md).
/// The list is in default id order. Groups <c>core</c>, <c>chat</c>, <c>thinking</c> and <c>tools</c> are
/// on by default; <c>vision</c> and <c>audio</c> are off (an empty model has no tower; a reserved slot
/// takes them later without moving an id).
/// </summary>
public static class SystemTokens
{
    public const string EndOfText = "end_of_text";
    public const string Pad = "pad";
    public const string TurnStart = "turn_start";
    public const string TurnEnd = "turn_end";
    public const string RoleSystem = "role_system";
    public const string RoleDeveloper = "role_developer";
    public const string RoleUser = "role_user";
    public const string RoleAssistant = "role_assistant";
    public const string RoleTool = "role_tool";
    public const string ThinkStart = "think_start";
    public const string ThinkEnd = "think_end";
    public const string ToolCallStart = "tool_call_start";
    public const string ToolCallEnd = "tool_call_end";
    public const string ToolResponseStart = "tool_response_start";
    public const string ToolResponseEnd = "tool_response_end";
    public const string ImageStart = "image_start";
    public const string Image = "image";
    public const string ImageEnd = "image_end";
    public const string AudioStart = "audio_start";
    public const string Audio = "audio";
    public const string AudioEnd = "audio_end";

    public const string Core = "core";

    public static readonly IReadOnlyList<string> Groups = ["core", "chat", "thinking", "tools", "vision", "audio"];

    public static readonly IReadOnlyList<string> DefaultGroups = ["core", "chat", "thinking", "tools"];

    public static readonly IReadOnlyList<SystemTokenPurpose> Purposes =
    [
        new(EndOfText, "core", "<|endoftext|>", true, "end of a document; also padding unless pad is given"),
        new(Pad, "core", "<|pad|>", false, "padding (off unless given)"),
        new(TurnStart, "chat", "<|im_start|>", true, "opens a turn"),
        new(TurnEnd, "chat", "<|im_end|>", true, "closes a turn; end of a reply"),
        new(RoleSystem, "chat", "<|system|>", true, "the system role"),
        new(RoleDeveloper, "chat", "<|developer|>", true, "the developer role"),
        new(RoleUser, "chat", "<|user|>", true, "the user role"),
        new(RoleAssistant, "chat", "<|assistant|>", true, "the assistant role"),
        new(RoleTool, "chat", "<|tool|>", true, "the role of a tool's result"),
        new(ThinkStart, "thinking", "<think>", true, "opens reasoning"),
        new(ThinkEnd, "thinking", "</think>", true, "closes reasoning"),
        new(ToolCallStart, "tools", "<tool_call>", true, "opens a tool call"),
        new(ToolCallEnd, "tools", "</tool_call>", true, "closes a tool call"),
        new(ToolResponseStart, "tools", "<tool_response>", true, "opens a tool's result"),
        new(ToolResponseEnd, "tools", "</tool_response>", true, "closes a tool's result"),
        new(ImageStart, "vision", "<|image_start|>", true, "opens an image"),
        new(Image, "vision", "<|image|>", true, "where an image's embeddings go"),
        new(ImageEnd, "vision", "<|image_end|>", true, "closes an image"),
        new(AudioStart, "audio", "<|audio_start|>", true, "opens audio"),
        new(Audio, "audio", "<|audio|>", true, "where audio's embeddings go"),
        new(AudioEnd, "audio", "<|audio_end|>", true, "closes audio"),
    ];

    /// <summary>The known purpose of this name, or null.</summary>
    public static SystemTokenPurpose? Known(string? name) => name is null ? null : Purposes.FirstOrDefault(p => p.Name == name);

    /// <summary>The default set: the purposes of the default groups, with their default texts.</summary>
    public static List<SystemToken> Defaults() => ForGroups(DefaultGroups);

    /// <summary>The purposes of these groups (core always), in the known order, with their default texts.</summary>
    public static List<SystemToken> ForGroups(IEnumerable<string> groups)
    {
        var on = new HashSet<string>(groups, StringComparer.Ordinal) { Core };
        foreach (string g in on)
        {
            if (!Groups.Contains(g))
            {
                throw new TokenizerException($"system token group '{g}' is not one of {string.Join(", ", Groups)}");
            }
        }
        return Purposes.Where(p => p.OnWithGroup && on.Contains(p.Group)).Select(p => new SystemToken(p.Name, p.DefaultText)).ToList();
    }

    /// <summary>Sets a purpose's text (or adds a custom token when <paramref name="purpose"/> is null).
    /// A known purpose not in the list goes in at its place in the known order; a custom one at the end.</summary>
    public static void Set(List<SystemToken> tokens, string? purpose, string text)
    {
        if (purpose is not null && tokens.FindIndex(t => t.Purpose == purpose) is var at and >= 0)
        {
            tokens[at] = tokens[at] with { Text = text };
            return;
        }
        var token = new SystemToken(purpose, text);
        if (Known(purpose) is null)
        {
            tokens.Add(token);
            return;
        }
        int rank = Rank(purpose);
        int insert = tokens.FindIndex(t => Known(t.Purpose) is null || Rank(t.Purpose) > rank);
        tokens.Insert(insert < 0 ? tokens.Count : insert, token);
    }

    private static int Rank(string? purpose)
    {
        for (int i = 0; i < Purposes.Count; i++)
        {
            if (Purposes[i].Name == purpose) return i;
        }
        return int.MaxValue;
    }

    /// <summary>Removes a purpose; <c>end_of_text</c> cannot be removed.</summary>
    public static void Remove(List<SystemToken> tokens, string purpose)
    {
        if (purpose == EndOfText)
        {
            throw new TokenizerException("end_of_text cannot be removed (core)");
        }
        if (tokens.RemoveAll(t => t.Purpose == purpose) == 0)
        {
            throw new TokenizerException($"there is no system token with purpose '{purpose}'");
        }
    }

    /// <summary>Turns a group on (its purposes not yet present are added) or off (removed).</summary>
    public static void SetGroup(List<SystemToken> tokens, string group, bool on)
    {
        if (!Groups.Contains(group))
        {
            throw new TokenizerException($"system token group '{group}' is not one of {string.Join(", ", Groups)}");
        }
        if (!on && group == Core)
        {
            throw new TokenizerException("the core group cannot be turned off");
        }
        foreach (var p in Purposes.Where(p => p.Group == group && p.OnWithGroup))
        {
            if (on && tokens.All(t => t.Purpose != p.Name))
            {
                Set(tokens, p.Name, p.DefaultText);
            }
            else if (!on)
            {
                tokens.RemoveAll(t => t.Purpose == p.Name);
            }
        }
    }

    /// <summary>Checks a list, by name: texts not empty and not given twice, purposes not given twice,
    /// <c>end_of_text</c> present.</summary>
    public static void Validate(IReadOnlyList<SystemToken> tokens)
    {
        var texts = new HashSet<string>(StringComparer.Ordinal);
        var purposes = new HashSet<string>(StringComparer.Ordinal);
        foreach (var t in tokens)
        {
            if (string.IsNullOrEmpty(t.Text))
            {
                throw new TokenizerException($"system token {(t.Purpose is null ? "" : $"'{t.Purpose}' ")}has no text");
            }
            if (!texts.Add(t.Text))
            {
                throw new TokenizerException($"system token text '{t.Text}' is given twice");
            }
            if (t.Purpose is { } p && !purposes.Add(p))
            {
                throw new TokenizerException($"system token purpose '{p}' is given twice");
            }
        }
        if (!purposes.Contains(EndOfText))
        {
            throw new TokenizerException("the system tokens must include end_of_text");
        }
    }

    /// <summary>The text of a purpose in this list, or null.</summary>
    public static string? TextOf(IReadOnlyList<SystemToken> tokens, string purpose) =>
        tokens.FirstOrDefault(t => t.Purpose == purpose)?.Text;

    public static JsonArray ToJson(IReadOnlyList<SystemToken> tokens) => new(tokens.Select(t => (JsonNode)t.ToJson()).ToArray());

    public static List<SystemToken> FromJson(JsonNode? node) => node switch
    {
        JsonArray a => a.Select(x => SystemToken.FromJson(x!.AsObject())).ToList(),
        JsonObject o when o["system_tokens"] is JsonArray a => FromJson(a),
        _ => throw new TokenizerException("system tokens must be a list of {purpose, text, special}"),
    };

    /// <summary>Reads the list from a file in the spec's form: a list, or an object with <c>system_tokens</c>.</summary>
    public static List<SystemToken> Load(string path) => FromJson(JsonNode.Parse(File.ReadAllText(path)));
}
