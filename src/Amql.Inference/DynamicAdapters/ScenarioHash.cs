using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The identities of a dynamic adapter's inputs: the static prefix (system prompt and toolset) a request is
/// made against, and the scenario (the sequence of tool calls, by tool and argument shape) a reply falls in.
/// Both are the first 24 lowercase hex characters of a SHA-256 over a canonical text, so differences that do
/// not change the meaning (tool order, key order, JSON whitespace, line endings, trailing spaces, argument
/// values) give the same hash and any change of wording, schema, tool set or call shape gives a different one.
/// </summary>
public static class ScenarioHash
{
    /// <summary>The number of hex characters kept of a SHA-256.</summary>
    public const int HashLength = 24;

    /// <summary>The label of a scenario whose reply makes no tool call.</summary>
    public const string ReplyLabel = "(reply)";

    /// <summary>
    /// A JSON node as canonical text: object keys sorted ordinally at every level, no insignificant
    /// whitespace, values as System.Text.Json writes them; a null node is <c>null</c>.
    /// </summary>
    public static string CanonicalJson(JsonNode? node)
    {
        var buffer = new System.Buffers.ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            WriteCanonical(writer, node);
        }
        return Encoding.UTF8.GetString(buffer.WrittenSpan);
    }

    private static void WriteCanonical(Utf8JsonWriter writer, JsonNode? node)
    {
        switch (node)
        {
            case null:
                writer.WriteNullValue();
                break;
            case JsonObject obj:
                writer.WriteStartObject();
                foreach (var pair in obj.OrderBy(p => p.Key, StringComparer.Ordinal))
                {
                    writer.WritePropertyName(pair.Key);
                    WriteCanonical(writer, pair.Value);
                }
                writer.WriteEndObject();
                break;
            case JsonArray array:
                writer.WriteStartArray();
                foreach (var item in array)
                {
                    WriteCanonical(writer, item);
                }
                writer.WriteEndArray();
                break;
            default:
                node.WriteTo(writer);
                break;
        }
    }

    /// <summary>
    /// A prompt with presentation differences removed: null is empty, CRLF and CR become LF, trailing spaces
    /// and tabs leave each line, and leading and trailing blank lines are dropped.
    /// </summary>
    public static string NormalizePrompt(string? text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return "";
        }
        string[] lines = text.Replace("\r\n", "\n").Replace('\r', '\n').Split('\n');
        for (int i = 0; i < lines.Length; i++)
        {
            lines[i] = lines[i].TrimEnd(' ', '\t');
        }
        int start = 0;
        int end = lines.Length;
        while (start < end && lines[start].Length == 0)
        {
            start++;
        }
        while (end > start && lines[end - 1].Length == 0)
        {
            end--;
        }
        return string.Join('\n', lines, start, end - start);
    }

    /// <summary>
    /// The canonical prefix of a system prompt and an OpenAI-style toolset
    /// (<c>[{"type":"function","function":{"name",...}}]</c>; a bare <c>{"name",...}</c> tool is taken as the
    /// <c>function</c> of a <c>{"type":"function"}</c> one). Each tool is canonical JSON, the tools are sorted
    /// by function name, and the hash covers the normalised prompt, a separator and the canonical tool array.
    /// </summary>
    public static DynamicPrefix Prefix(string? system, JsonArray? tools)
    {
        string prompt = NormalizePrompt(system);
        var canon = new List<(string Name, string Json)>();
        foreach (var tool in tools ?? new JsonArray())
        {
            JsonNode? shaped = tool;
            if (tool is JsonObject obj && obj["function"] is not JsonObject && obj["name"] is not null)
            {
                shaped = new JsonObject
                {
                    ["type"] = "function",
                    ["function"] = obj.DeepClone(),
                };
            }
            canon.Add((ToolName(shaped) ?? "", CanonicalJson(shaped)));
        }
        canon.Sort((a, b) =>
        {
            int byName = string.CompareOrdinal(a.Name, b.Name);
            return byName != 0 ? byName : string.CompareOrdinal(a.Json, b.Json);
        });
        string toolsJson = "[" + string.Join(",", canon.Select(c => c.Json)) + "]";
        string hash = Hash(prompt + "\n\u0000\n" + toolsJson);
        var array = (JsonArray)JsonNode.Parse(toolsJson)!;
        return new DynamicPrefix(hash, prompt, array, canon.Select(c => c.Name).ToList());
    }

    /// <summary>A tool's function name (<c>function.name</c>, else <c>name</c>), or null.</summary>
    public static string? ToolName(JsonNode? tool)
    {
        if (tool is not JsonObject obj)
        {
            return null;
        }
        JsonNode? name = obj["function"] is JsonObject fn ? fn["name"] : obj["name"];
        return name is JsonValue v && v.TryGetValue(out string? s) ? s : null;
    }

    /// <summary>
    /// The structure of a call's arguments without their values: an object is <c>{key:shape,...}</c> with keys
    /// sorted ordinally, an array is <c>[shape|shape]</c> over the distinct sorted shapes of its elements
    /// (<c>[]</c> when empty), and a scalar is <c>string</c>, <c>number</c>, <c>boolean</c> or <c>null</c>.
    /// </summary>
    public static string ArgumentShape(JsonNode? arguments)
    {
        var sb = new StringBuilder();
        AppendShape(sb, arguments);
        return sb.ToString();
    }

    private static void AppendShape(StringBuilder sb, JsonNode? node)
    {
        switch (node)
        {
            case null:
                sb.Append("null");
                break;
            case JsonObject obj:
                sb.Append('{');
                bool first = true;
                foreach (var pair in obj.OrderBy(p => p.Key, StringComparer.Ordinal))
                {
                    if (!first)
                    {
                        sb.Append(',');
                    }
                    first = false;
                    sb.Append(pair.Key).Append(':');
                    AppendShape(sb, pair.Value);
                }
                sb.Append('}');
                break;
            case JsonArray array:
                var shapes = array.Select(ArgumentShape).Distinct().OrderBy(s => s, StringComparer.Ordinal);
                sb.Append('[').Append(string.Join('|', shapes)).Append(']');
                break;
            default:
                sb.Append(node.GetValueKind() switch
                {
                    JsonValueKind.String => "string",
                    JsonValueKind.Number => "number",
                    JsonValueKind.True or JsonValueKind.False => "boolean",
                    _ => "null",
                });
                break;
        }
    }

    /// <summary>
    /// A reply's scenario under a prefix: the label is each call's tool and argument shape, in order, joined
    /// with <c> + </c> (<c>(reply)</c> for no calls), and the hash covers the prefix hash and the label, so
    /// argument values never change it and argument names, types and tools do.
    /// </summary>
    public static (string Hash, string Label) Scenario(string prefixHash, IReadOnlyList<(string Tool, JsonNode? Arguments)> calls)
    {
        string label = calls.Count == 0
            ? ReplyLabel
            : string.Join(" + ", calls.Select(c => c.Tool + ArgumentShape(c.Arguments)));
        return (Hash(prefixHash + "\n" + label), label);
    }

    /// <summary>
    /// A tool's name as a hash under a prefix: what a store that keeps no text (<see cref="DynamicCandidateStorage.Memory"/>)
    /// writes in its place. It is resolved against the tools of a request on the same prefix, so the name itself is
    /// never needed on disk; a name is the same tool under every prefix, but not the same hash.
    /// </summary>
    public static string ToolHash(string prefixHash, string toolName) => Hash(prefixHash + "\ntool\n" + toolName);

    private static string Hash(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)))[..HashLength];
}
