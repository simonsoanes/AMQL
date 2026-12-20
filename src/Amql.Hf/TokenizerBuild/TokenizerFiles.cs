using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf.Tokenizers;

namespace Amql.Hf.TokenizerBuild;

/// <summary>One id below the bytes: a special token, a user token or a reserved slot.</summary>
public sealed record TokenizerAddedEntry(int Id, string Content, bool Special);

/// <summary>
/// The id layout of a generated tokenizer, stable under growth: special tokens, then the reserved
/// slots (user tokens first, then <c>&lt;|reserved_N|&gt;</c>), then the 256 bytes, then the merges in
/// the order they were made.
/// </summary>
public sealed class TokenizerLayout
{
    public TokenizerLayout(IReadOnlyList<TokenizerAddedEntry> added)
    {
        Added = added;
        for (int i = 0; i < added.Count; i++)
        {
            if (added[i].Id != i)
            {
                throw new TokenizerException($"added token '{added[i].Content}' has id {added[i].Id}, expected {i}");
            }
        }
    }

    public IReadOnlyList<TokenizerAddedEntry> Added { get; }

    /// <summary>The id of byte 0.</summary>
    public int FirstByteId => Added.Count;

    /// <summary>The size with no merges: the added tokens and the 256 bytes.</summary>
    public int BaseVocab => Added.Count + 256;

    public int ByteId(byte b) => FirstByteId + b;

    public int? IdOf(string content) => Added.FirstOrDefault(a => a.Content == content)?.Id;

    public static TokenizerLayout FromSpec(TokenizerSpec spec)
    {
        var added = new List<TokenizerAddedEntry>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        void Add(string content, bool special)
        {
            if (content.Length == 0)
            {
                throw new TokenizerException("an added token cannot be empty");
            }
            if (content.Length == 1 && ByteLevel.TryByteFor(content[0], out _))
            {
                throw new TokenizerException($"added token '{content}' is written the same as a byte token");
            }
            if (!seen.Add(content))
            {
                throw new TokenizerException($"added token '{content}' is given twice");
            }
            added.Add(new TokenizerAddedEntry(added.Count, content, special));
        }
        foreach (var s in spec.Specials)
        {
            Add(s, true);
        }
        int slots = Math.Max(spec.Reserved, spec.Tokens.Count);
        foreach (var t in spec.Tokens)
        {
            Add(t, false);
        }
        for (int i = spec.Tokens.Count; i < slots; i++)
        {
            Add($"<|reserved_{i}|>", true);
        }
        return new TokenizerLayout(added);
    }
}

/// <summary>A tokenizer read back from its files: the spec, the layout, and the merges as byte-level
/// strings in order. What <see cref="TokenizerBuilder.FromTokenizer"/> continues from.</summary>
public sealed record GeneratedTokenizer(
    TokenizerSpec Spec,
    TokenizerLayout Layout,
    IReadOnlyList<(string Left, string Right)> Merges,
    bool PhraseSplit,
    int? SegmentsFrom);

/// <summary>Writes and reads the files of a generated tokenizer.</summary>
public static class TokenizerFiles
{
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };

    private const string ChatMlTemplate =
        "{%- for message in messages %}{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}{%- endfor %}" +
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";

    /// <summary>The pre-tokenizer of a level: the hard split, then (below phrases) the extra splitters
    /// and the soft split, then the byte-level mapping. A split that would leave none keeps every run whole.</summary>
    public static JsonObject PreTokenizerJson(TokenizerSpec spec, bool phrases)
    {
        var stages = new JsonArray();
        void Split(string pattern) => stages.Add(new JsonObject
        {
            ["type"] = "Split",
            ["pattern"] = new JsonObject { ["Regex"] = pattern },
            ["behavior"] = "Isolated",
            ["invert"] = false,
        });
        if (spec.HardPattern() is { } hard)
        {
            Split(hard);
        }
        if (!phrases)
        {
            if (spec.SplitterPattern() is { } splitters)
            {
                Split(splitters);
            }
            if (spec.SoftPattern() is { } soft)
            {
                Split(soft);
            }
        }
        if (stages.Count == 0)
        {
            Split("[\\s\\S]+");
        }
        stages.Add(ByteLevelJson());
        return new JsonObject { ["type"] = "Sequence", ["pretokenizers"] = stages };
    }

    private static JsonObject ByteLevelJson() => new()
    {
        ["type"] = "ByteLevel",
        ["add_prefix_space"] = false,
        ["trim_offsets"] = false,
        ["use_regex"] = false,
    };

    /// <summary>The <c>tokenizer.json</c> for these merges: standard HF byte-level BPE.</summary>
    public static JsonObject TokenizerJson(TokenizerSpec spec, TokenizerLayout layout, IReadOnlyList<(string Left, string Right)> merges, bool phrases)
    {
        var vocab = new JsonObject();
        foreach (var a in layout.Added)
        {
            vocab[a.Content] = a.Id;
        }
        for (int b = 0; b < 256; b++)
        {
            vocab[ByteLevel.CharFor((byte)b).ToString()] = layout.ByteId((byte)b);
        }
        var mergeArray = new JsonArray();
        int id = layout.BaseVocab;
        foreach (var (left, right) in merges)
        {
            string merged = left + right;
            if (vocab.ContainsKey(merged))
            {
                throw new TokenizerException($"merge '{left} {right}' makes a token that already exists");
            }
            vocab[merged] = id++;
            mergeArray.Add($"{left} {right}");
        }
        var added = new JsonArray();
        foreach (var a in layout.Added)
        {
            added.Add(new JsonObject
            {
                ["id"] = a.Id,
                ["content"] = a.Content,
                ["single_word"] = false,
                ["lstrip"] = false,
                ["rstrip"] = false,
                ["normalized"] = false,
                ["special"] = a.Special,
            });
        }
        return new JsonObject
        {
            ["version"] = "1.0",
            ["truncation"] = null,
            ["padding"] = null,
            ["added_tokens"] = added,
            ["normalizer"] = spec.Normalizer == "none"
                ? new JsonObject { ["type"] = "Sequence", ["normalizers"] = new JsonArray() }
                : new JsonObject { ["type"] = "NFC" },
            ["pre_tokenizer"] = PreTokenizerJson(spec, phrases),
            ["post_processor"] = ByteLevelJson(),
            ["decoder"] = ByteLevelJson(),
            ["model"] = new JsonObject
            {
                ["type"] = "BPE",
                ["dropout"] = null,
                ["unk_token"] = null,
                ["continuing_subword_prefix"] = null,
                ["end_of_word_suffix"] = null,
                ["fuse_unk"] = false,
                ["byte_fallback"] = false,
                ["ignore_merges"] = false,
                ["vocab"] = vocab,
                ["merges"] = mergeArray,
            },
        };
    }

    /// <summary>A tokenizer with no merges and the given level's split: what the generator counts
    /// pieces with, so its pieces are the encoder's.</summary>
    public static HfTokenizer PreTokenizer(TokenizerSpec spec, TokenizerLayout layout, bool phrases) =>
        HfTokenizer.FromTokenizerJson(Encoding.UTF8.GetBytes(TokenizerJson(spec, layout, [], phrases).ToJsonString()), "generated pre-tokenizer");

    /// <summary>Writes <c>tokenizer.json</c>, <c>tokenizer_config.json</c>, <c>generation_config.json</c>
    /// and <c>tokenizer_spec.json</c> into <paramref name="dir"/>. Returns the files written.</summary>
    public static IReadOnlyList<string> Write(string dir, TokenizerSpec spec, TokenizerLayout layout,
        IReadOnlyList<(string Left, string Right)> merges, bool phrases, int? segmentsFrom, long? contextLength = null)
    {
        Directory.CreateDirectory(dir);
        var files = new List<string>();
        void Put(string name, JsonNode node)
        {
            string path = Path.Combine(dir, name);
            string temp = path + ".tmp";
            File.WriteAllText(temp, node.ToJsonString(Indented), new UTF8Encoding(false));
            File.Move(temp, path, true);
            files.Add(path);
        }
        Put("tokenizer.json", TokenizerJson(spec, layout, merges, phrases));

        int? eos = layout.IdOf("<|endoftext|>") ?? layout.Added.FirstOrDefault(a => a.Special)?.Id;
        int? imEnd = layout.IdOf("<|im_end|>");
        bool chat = spec.ChatTemplate && layout.IdOf("<|im_start|>") is not null && imEnd is not null;
        var decoder = new JsonObject();
        foreach (var a in layout.Added)
        {
            decoder[a.Id.ToString(System.Globalization.CultureInfo.InvariantCulture)] = new JsonObject
            {
                ["content"] = a.Content,
                ["lstrip"] = false,
                ["normalized"] = false,
                ["rstrip"] = false,
                ["single_word"] = false,
                ["special"] = a.Special,
            };
        }
        string? eosText = eos is { } e ? layout.Added[e].Content : null;
        var config = new JsonObject
        {
            ["tokenizer_class"] = "PreTrainedTokenizerFast",
            ["add_bos_token"] = false,
            ["add_eos_token"] = false,
            ["add_prefix_space"] = false,
            ["bos_token"] = null,
            ["eos_token"] = chat ? "<|im_end|>" : eosText,
            ["pad_token"] = eosText,
            ["unk_token"] = null,
            ["clean_up_tokenization_spaces"] = false,
            ["model_max_length"] = contextLength ?? 131072,
            ["added_tokens_decoder"] = decoder,
        };
        if (chat)
        {
            config["chat_template"] = ChatMlTemplate;
        }
        Put("tokenizer_config.json", config);

        var eosIds = new JsonArray();
        if (eos is { } eosId) eosIds.Add(eosId);
        if (chat && imEnd is { } im && im != eos) eosIds.Add(im);
        Put("generation_config.json", new JsonObject
        {
            ["eos_token_id"] = eosIds.Count == 1 ? eosIds[0]!.DeepClone() : eosIds,
            ["pad_token_id"] = eos,
        });

        var saved = spec.Clone();
        var provenance = saved.Provenance ?? new JsonObject();
        provenance["vocab_size"] = layout.BaseVocab + merges.Count;
        provenance["merges"] = merges.Count;
        provenance["phrase_split"] = phrases;
        provenance["segments_from"] = segmentsFrom;
        saved.Provenance = provenance;
        saved.Save(Path.Combine(dir, TokenizerSpec.FileName));
        files.Add(Path.Combine(dir, TokenizerSpec.FileName));
        return files;
    }

    /// <summary>Reads a generated tokenizer back: <c>tokenizer_spec.json</c> and the merges of
    /// <c>tokenizer.json</c>. Refuses a tokenizer whose layout is not the generator's.</summary>
    public static GeneratedTokenizer Read(string dir)
    {
        string specPath = Path.Combine(dir, TokenizerSpec.FileName);
        string jsonPath = Path.Combine(dir, "tokenizer.json");
        if (!File.Exists(specPath) || !File.Exists(jsonPath))
        {
            throw new TokenizerException($"'{dir}' has no {TokenizerSpec.FileName} and tokenizer.json: it was not made by the tokenizer generator");
        }
        var spec = TokenizerSpec.Load(specPath);
        var layout = TokenizerLayout.FromSpec(spec);
        var root = JsonNode.Parse(File.ReadAllBytes(jsonPath))!.AsObject();
        var merges = new List<(string, string)>();
        foreach (var m in root["model"]!["merges"]!.AsArray())
        {
            string left, right;
            if (m is JsonArray pair)
            {
                left = (string)pair[0]!;
                right = (string)pair[1]!;
            }
            else
            {
                string s = (string)m!;
                int at = s.LastIndexOf(' ');
                left = s[..at];
                right = s[(at + 1)..];
            }
            merges.Add((left, right));
        }
        foreach (var a in root["added_tokens"]!.AsArray())
        {
            int id = (int)a!["id"]!;
            string content = (string)a["content"]!;
            if (id >= layout.Added.Count || layout.Added[id].Content != content)
            {
                throw new TokenizerException($"'{dir}': added token {id} '{content}' does not match the layout its {TokenizerSpec.FileName} describes");
            }
        }
        bool phrases = (bool?)spec.Provenance?["phrase_split"] ?? false;
        int? segmentsFrom = (int?)spec.Provenance?["segments_from"];
        return new GeneratedTokenizer(spec, layout, merges, phrases, segmentsFrom);
    }
}
