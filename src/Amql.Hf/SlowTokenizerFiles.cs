using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Hf;

/// <summary>
/// A <c>tokenizer.json</c> made from a checkpoint's "slow" tokenizer files (<c>vocab.json</c>, <c>merges.txt</c> and the
/// added tokens of <c>tokenizer_config.json</c>), for checkpoints that ship only those and leave the fast file to be
/// built when the tokenizer is loaded, as transformers' converters do. Only byte-level BPE tokenizers whose
/// pre-tokenizer is known are converted: the split pattern is not in the slow files, it belongs to the tokenizer
/// class, so each class taken is listed with its pattern (checked against a checkpoint that ships both forms).
/// </summary>
public static class SlowTokenizerFiles
{
    /// <summary>The pre-tokenizer split pattern of each slow byte-level BPE tokenizer class converted, and whether its
    /// text is NFC-normalised first.</summary>
    private static readonly Dictionary<string, (string Pattern, bool Nfc)> Classes = new(StringComparer.Ordinal)
    {
        // transformers' Qwen2Tokenizer (PRETOKENIZE_REGEX) and its fast form's NFC normaliser.
        ["Qwen2Tokenizer"] = (@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", true),
    };

    /// <summary>Whether <paramref name="dir"/> has the slow files and no <c>tokenizer.json</c>.</summary>
    public static bool HasOnlySlow(string dir) =>
        !File.Exists(Path.Combine(dir, "tokenizer.json")) &&
        File.Exists(Path.Combine(dir, "vocab.json")) && File.Exists(Path.Combine(dir, "merges.txt")) &&
        File.Exists(Path.Combine(dir, "tokenizer_config.json"));

    /// <summary>The <c>tokenizer.json</c> for the slow files in <paramref name="dir"/>; null, with
    /// <paramref name="why"/>, when they are absent or of a class this does not convert.</summary>
    public static JsonObject? Convert(string dir, out string? why)
    {
        string vocabPath = Path.Combine(dir, "vocab.json"), mergesPath = Path.Combine(dir, "merges.txt"),
            configPath = Path.Combine(dir, "tokenizer_config.json");
        if (!File.Exists(vocabPath) || !File.Exists(mergesPath) || !File.Exists(configPath))
        {
            why = "no vocab.json, merges.txt and tokenizer_config.json";
            return null;
        }
        var config = JsonNode.Parse(File.ReadAllText(configPath))!.AsObject();
        string kind = (string?)config["tokenizer_class"] ?? "";
        if (!Classes.TryGetValue(kind, out var shape))
        {
            why = $"its tokenizer class '{kind}' is not one converted from slow files ({string.Join(", ", Classes.Keys)})";
            return null;
        }

        var vocab = JsonNode.Parse(File.ReadAllText(vocabPath))!.AsObject();
        var ordered = new JsonObject();
        foreach (var (token, id) in vocab.Select(p => (p.Key, (int)p.Value!)).OrderBy(p => p.Item2))
        {
            ordered[token] = id;
        }
        var merges = new JsonArray();
        foreach (string line in File.ReadLines(mergesPath))
        {
            if (line.StartsWith("#version", StringComparison.Ordinal) || line.Length == 0)
            {
                continue;
            }
            int space = line.IndexOf(' ');
            if (space <= 0)
            {
                why = $"merges.txt has a line that is not two pieces: '{line}'";
                return null;
            }
            merges.Add(new JsonArray(line[..space], line[(space + 1)..]));
        }
        var added = new JsonArray();
        foreach (var (key, entry) in (config["added_tokens_decoder"] as JsonObject ?? []).OrderBy(p => int.Parse(p.Key, System.Globalization.CultureInfo.InvariantCulture)))
        {
            var e = entry!.AsObject();
            added.Add(new JsonObject
            {
                ["id"] = int.Parse(key, System.Globalization.CultureInfo.InvariantCulture),
                ["content"] = (string?)e["content"],
                ["single_word"] = (bool?)e["single_word"] ?? false,
                ["lstrip"] = (bool?)e["lstrip"] ?? false,
                ["rstrip"] = (bool?)e["rstrip"] ?? false,
                ["normalized"] = (bool?)e["normalized"] ?? false,
                ["special"] = (bool?)e["special"] ?? false,
            });
        }

        why = null;
        return new JsonObject
        {
            ["version"] = "1.0",
            ["truncation"] = null,
            ["padding"] = null,
            ["added_tokens"] = added,
            ["normalizer"] = shape.Nfc ? new JsonObject { ["type"] = "NFC" } : null,
            ["pre_tokenizer"] = new JsonObject
            {
                ["type"] = "Sequence",
                ["pretokenizers"] = new JsonArray(
                    new JsonObject
                    {
                        ["type"] = "Split",
                        ["pattern"] = new JsonObject { ["Regex"] = shape.Pattern },
                        ["behavior"] = "Isolated",
                        ["invert"] = false,
                    },
                    new JsonObject { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["trim_offsets"] = true, ["use_regex"] = false }),
            },
            ["post_processor"] = new JsonObject
            {
                ["type"] = "TemplateProcessing",
                ["single"] = new JsonArray(new JsonObject { ["Sequence"] = new JsonObject { ["id"] = "A", ["type_id"] = 0 } }),
                ["pair"] = new JsonArray(
                    new JsonObject { ["Sequence"] = new JsonObject { ["id"] = "A", ["type_id"] = 0 } },
                    new JsonObject { ["Sequence"] = new JsonObject { ["id"] = "B", ["type_id"] = 1 } }),
                ["special_tokens"] = new JsonObject(),
            },
            ["decoder"] = new JsonObject { ["type"] = "ByteLevel", ["add_prefix_space"] = true, ["trim_offsets"] = true, ["use_regex"] = true },
            ["model"] = new JsonObject
            {
                ["type"] = "BPE",
                ["dropout"] = null,
                ["unk_token"] = null,
                ["continuing_subword_prefix"] = "",
                ["end_of_word_suffix"] = "",
                ["fuse_unk"] = false,
                ["byte_fallback"] = false,
                ["ignore_merges"] = false,
                ["vocab"] = ordered,
                ["merges"] = merges,
            },
        };
    }

    /// <summary>Writes the converted <c>tokenizer.json</c> into <paramref name="outDir"/>; false, with
    /// <paramref name="why"/>, when the slow files cannot be converted.</summary>
    public static bool Write(string checkpointDir, string outDir, out string? why)
    {
        var json = Convert(checkpointDir, out why);
        if (json is null)
        {
            return false;
        }
        File.WriteAllText(Path.Combine(outDir, "tokenizer.json"), json.ToJsonString(new JsonSerializerOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
        return true;
    }
}
