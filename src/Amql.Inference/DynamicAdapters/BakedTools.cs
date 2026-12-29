using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The tools a version bakes, as the store and the server pass them around: each is a tool's name, or a token
/// <c>#&lt;hash&gt;</c> of its name under the prefix (<see cref="ScenarioHash.ToolHash"/>) when the name is not kept, as in a
/// store that keeps no text. A tool name cannot start with <c>#</c>, so the two never meet. A request on the prefix
/// resolves the tokens against its own tools (<see cref="Names"/>).
/// </summary>
public static class BakedTools
{
    /// <summary>The first character of a hash token.</summary>
    public const char HashMark = '#';

    /// <summary>
    /// What a version bakes when it carries the whole prefix: its system prompt and every tool. A request on the prefix
    /// is then served with neither in its prompt. It is kept like a tool (by name, or as the hash of this name under the
    /// prefix), so the registry, its peers and the status carry it unchanged; no tool can be called this.
    /// </summary>
    public const string WholePrefix = "*prefix*";

    /// <summary>Whether <paramref name="tools"/> bake the whole prefix (<see cref="WholePrefix"/>, by name or hash).</summary>
    public static bool IsWhole(string prefixHash, IEnumerable<string> tools)
    {
        string whole = ScenarioHash.ToolHash(prefixHash, WholePrefix);
        return tools.Any(t => t == WholePrefix || Hash(prefixHash, t) == whole);
    }

    /// <summary>Whether a baked tool is a hash token rather than a name.</summary>
    public static bool IsHash(string tool) => tool.Length > 0 && tool[0] == HashMark;

    /// <summary>A baked tool's hash under the prefix: a token's own, else the hash of the name.</summary>
    public static string Hash(string prefixHash, string tool) => IsHash(tool) ? tool[1..] : ScenarioHash.ToolHash(prefixHash, tool);

    /// <summary>A baked tool as a hash token.</summary>
    public static string Token(string prefixHash, string tool) => HashMark + Hash(prefixHash, tool);

    /// <summary>Baked tools as hash tokens, sorted.</summary>
    public static List<string> Tokens(string prefixHash, IEnumerable<string> tools) =>
        tools.Select(t => Token(prefixHash, t)).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToList();

    /// <summary>The names of the prefix's tools that are among the baked ones (by name or by hash), in the prefix's order.</summary>
    public static List<string> Names(DynamicPrefix prefix, IEnumerable<string> tools)
    {
        var hashes = tools.Select(t => Hash(prefix.Hash, t)).ToHashSet(StringComparer.Ordinal);
        return prefix.ToolNames.Where(n => hashes.Contains(ScenarioHash.ToolHash(prefix.Hash, n))).Distinct(StringComparer.Ordinal).ToList();
    }

    /// <summary>Whether two lists bake the same tools, compared by hash.</summary>
    public static bool Same(string prefixHash, IEnumerable<string> a, IEnumerable<string> b) =>
        a.Select(t => Hash(prefixHash, t)).ToHashSet(StringComparer.Ordinal).SetEquals(b.Select(t => Hash(prefixHash, t)));

    /// <summary>
    /// Writes baked tools into <paramref name="obj"/>: as names under <paramref name="namesKey"/> when every one is a
    /// name and names may be kept, else as hashes (without the mark) under <paramref name="hashesKey"/>.
    /// </summary>
    public static void Write(JsonObject obj, string namesKey, string hashesKey, string prefixHash, IReadOnlyList<string> tools, bool hashesOnly)
    {
        if (!hashesOnly && tools.All(t => !IsHash(t)))
        {
            obj[namesKey] = new JsonArray(tools.Select(t => (JsonNode?)JsonValue.Create(t)).ToArray());
        }
        else
        {
            obj[hashesKey] = new JsonArray(tools.Select(t => (JsonNode?)JsonValue.Create(Hash(prefixHash, t)))
                .DistinctBy(n => n!.GetValue<string>()).ToArray());
        }
    }

    /// <summary>Baked tools read back from <paramref name="obj"/>: the names under <paramref name="namesKey"/>, else the
    /// hashes under <paramref name="hashesKey"/> as tokens, else null.</summary>
    public static List<string>? Read(JsonObject? obj, string namesKey, string hashesKey)
    {
        if (obj?[namesKey] is JsonArray names)
        {
            return names.Select(x => x?.GetValue<string>() ?? "").Where(x => x.Length > 0).ToList();
        }
        if (obj?[hashesKey] is JsonArray hashes)
        {
            return hashes.Select(x => x?.GetValue<string>() ?? "").Where(x => x.Length > 0).Select(h => HashMark + h).ToList();
        }
        return null;
    }

    /// <summary>The status's two lists of baked tools: the names known (none in a store that keeps no text) and the
    /// hashes of all of them.</summary>
    public static (JsonArray Names, JsonArray Hashes) ToJson(string prefixHash, IEnumerable<string> tools)
    {
        var list = tools.ToList();
        return (new JsonArray(list.Where(t => !IsHash(t)).Select(t => (JsonNode?)JsonValue.Create(t)).ToArray()),
                new JsonArray(list.Select(t => (JsonNode?)JsonValue.Create(Hash(prefixHash, t))).ToArray()));
    }
}
