using System.Text.Json.Nodes;

namespace Amql.Hf.TokenizerBuild;

/// <summary>One token present in both tokenizers: its id in each.</summary>
public readonly record struct TokenMatch(int OldId, int NewId);

/// <summary>
/// Two tokenizers compared token by token: tokens are matched by their bytes, added tokens by their
/// text, never by id. What the embedding re-map starts from.
/// </summary>
public sealed class TokenizerDiff
{
    public required IReadOnlyList<TokenMatch> Kept { get; init; }

    /// <summary>Ids in the new tokenizer with no counterpart in the old.</summary>
    public required IReadOnlyList<int> Added { get; init; }

    /// <summary>Ids in the old tokenizer with no counterpart in the new.</summary>
    public required IReadOnlyList<int> Removed { get; init; }

    public required int OldSize { get; init; }
    public required int NewSize { get; init; }

    /// <summary>Kept tokens whose id changed.</summary>
    public int Moved => Kept.Count(k => k.OldId != k.NewId);

    /// <summary>Compares the <c>tokenizer.json</c> files of two folders.</summary>
    public static TokenizerDiff Compare(string oldDir, string newDir) =>
        CompareFiles(Path.Combine(oldDir, "tokenizer.json"), Path.Combine(newDir, "tokenizer.json"));

    /// <summary>Compares two <c>tokenizer.json</c> files.</summary>
    public static TokenizerDiff CompareFiles(string oldFile, string newFile)
    {
        var oldKeys = Keys(oldFile);
        var newKeys = Keys(newFile);
        var newByKey = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (id, key) in newKeys)
        {
            newByKey.TryAdd(key, id);
        }
        var kept = new List<TokenMatch>();
        var removed = new List<int>();
        var matched = new HashSet<int>();
        foreach (var (id, key) in oldKeys.OrderBy(k => k.Key))
        {
            if (newByKey.TryGetValue(key, out int newId) && matched.Add(newId))
            {
                kept.Add(new TokenMatch(id, newId));
            }
            else
            {
                removed.Add(id);
            }
        }
        var added = newKeys.Keys.Where(id => !matched.Contains(id)).OrderBy(id => id).ToList();
        return new TokenizerDiff
        {
            Kept = kept,
            Added = added,
            Removed = removed,
            OldSize = oldKeys.Count,
            NewSize = newKeys.Count,
        };
    }

    /// <summary>Every id of a tokenizer file with its match key: "added:" and the text for an added
    /// token, "bytes:" and the bytes in hex for any other.</summary>
    public static Dictionary<int, string> Keys(string tokenizerFile)
    {
        var tokenizer = HfTokenizer.FromTokenizerFile(tokenizerFile);
        var root = JsonNode.Parse(File.ReadAllBytes(tokenizerFile))!.AsObject();
        var keys = new Dictionary<int, string>();
        foreach (var a in tokenizer.AddedTokens)
        {
            keys[a.Id] = "added:" + a.Content;
        }
        foreach (var (_, idNode) in root["model"]!["vocab"]!.AsObject())
        {
            int id = (int)idNode!;
            if (!keys.ContainsKey(id))
            {
                keys[id] = "bytes:" + Convert.ToHexString(tokenizer.DecodeBytes([id], skipSpecialTokens: false));
            }
        }
        return keys;
    }

    public JsonObject ToJson() => new()
    {
        ["old_size"] = OldSize,
        ["new_size"] = NewSize,
        ["kept"] = Kept.Count,
        ["moved"] = Moved,
        ["added"] = Added.Count,
        ["removed"] = Removed.Count,
    };
}
