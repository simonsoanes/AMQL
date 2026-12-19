using System.Text;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The shrunk prefix a dynamic adapter is served and trained with: the tools whose calls are baked into the
/// adapter keep their name and a one-line description and lose their parameter schemas; the rest stay as they
/// are. The server renders a request's prompt with these tools and the offline bake renders its training prompts
/// with the same function, so both see the same tool text.
/// </summary>
public static class PrefixShrink
{
    /// <summary>The longest one-line description kept for a baked tool, in characters.</summary>
    public const int MaxDescription = 160;

    /// <summary>
    /// The tools in the given order (a prefix's canonical, name-sorted order, as <see cref="DynamicPrefix.Tools"/>
    /// holds them): a tool named in <paramref name="baked"/> becomes
    /// <c>{"type":"function","function":{"name","description"}}</c> with its description cut to one line
    /// (<see cref="OneLine"/>) and no <c>parameters</c>; any other is a deep copy of itself.
    /// </summary>
    public static JsonArray Tools(JsonArray canonicalTools, IReadOnlyCollection<string> baked)
    {
        var bakedSet = baked as ISet<string> ?? new HashSet<string>(baked, StringComparer.Ordinal);
        var shrunk = new JsonArray();
        foreach (var tool in canonicalTools)
        {
            string? name = ScenarioHash.ToolName(tool);
            if (name is null || !bakedSet.Contains(name))
            {
                shrunk.Add(tool?.DeepClone());
                continue;
            }
            var function = tool!["function"] as JsonObject ?? tool as JsonObject;
            string? description = function?["description"] is JsonValue d && d.TryGetValue(out string? s) ? s : null;
            shrunk.Add(new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject
                {
                    ["name"] = name,
                    ["description"] = OneLine(description),
                },
            });
        }
        return shrunk;
    }

    /// <summary>
    /// A description as one line: cut at its first line break, its runs of white space made one space, then cut
    /// after its first sentence (at the first ". ") and at <see cref="MaxDescription"/> characters; empty for none.
    /// </summary>
    public static string OneLine(string? description)
    {
        if (string.IsNullOrWhiteSpace(description))
        {
            return "";
        }
        string text = description.Trim();
        int newline = text.IndexOf('\n');
        if (newline >= 0)
        {
            text = text[..newline];
        }
        var sb = new StringBuilder(text.Length);
        bool space = false;
        foreach (char c in text)
        {
            if (char.IsWhiteSpace(c))
            {
                space = sb.Length > 0;
                continue;
            }
            if (space)
            {
                sb.Append(' ');
                space = false;
            }
            sb.Append(c);
        }
        text = sb.ToString();
        int sentence = text.IndexOf(". ", StringComparison.Ordinal);
        if (sentence >= 0)
        {
            text = text[..(sentence + 1)];
        }
        if (text.Length > MaxDescription)
        {
            int cut = char.IsHighSurrogate(text[MaxDescription - 1]) ? MaxDescription - 1 : MaxDescription;
            text = text[..cut].TrimEnd();
        }
        return text;
    }
}
