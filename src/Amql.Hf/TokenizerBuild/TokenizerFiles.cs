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
        foreach (var s in spec.SystemTokens)
        {
            Add(s.Text, s.Special);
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
    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>
    /// The default chat template, built from the system tokens' purposes; null without both
    /// <c>turn_start</c> and <c>turn_end</c>. A turn is turn_start, the role (its token, or its name as
    /// text when that role has no token), a newline, the content, turn_end and a newline. Tools go in the
    /// first system turn; calls are <c>{"name", "arguments"}</c> JSON between the tool-call tokens; a tool's
    /// result is a <c>tool</c> turn between the tool-response tokens; reasoning is written between the
    /// thinking tokens. The generation prompt opens the assistant turn and, with thinking tokens, opens
    /// reasoning, or with <c>enable_thinking</c> false writes an empty reasoning block.
    /// </summary>
    public static string? ChatTemplate(IReadOnlyList<SystemToken> tokens)
    {
        string? Text(string purpose) => SystemTokens.TextOf(tokens, purpose);
        if (Text(SystemTokens.TurnStart) is not { } ts || Text(SystemTokens.TurnEnd) is not { } te)
        {
            return null;
        }
        static string Lit(string s) => "'" + s.Replace("\\", "\\\\").Replace("'", "\\'").Replace("\n", "\\n").Replace("\r", "\\r").Replace("\t", "\\t") + "'";
        string Role(string name, string purpose) => $"{Lit(name)}: {Lit(Text(purpose) ?? name)}";
        string roles = "{" + string.Join(", ",
            Role("system", SystemTokens.RoleSystem), Role("developer", SystemTokens.RoleDeveloper), Role("user", SystemTokens.RoleUser),
            Role("assistant", SystemTokens.RoleAssistant), Role("tool", SystemTokens.RoleTool)) + "}";
        string thinkOpen = Text(SystemTokens.ThinkStart) ?? "<think>", thinkClose = Text(SystemTokens.ThinkEnd) ?? "</think>";
        bool thinking = Text(SystemTokens.ThinkStart) is not null && Text(SystemTokens.ThinkEnd) is not null;
        string callOpen = Text(SystemTokens.ToolCallStart) ?? "<tool_call>", callClose = Text(SystemTokens.ToolCallEnd) ?? "</tool_call>";
        string resultOpen = Text(SystemTokens.ToolResponseStart) ?? "<tool_response>", resultClose = Text(SystemTokens.ToolResponseEnd) ?? "</tool_response>";
        // Images and audio only with their tokens: without them the template renders none, so a probe
        // of the template finds no image or audio support.
        string? image = Text(SystemTokens.Image) is { } img ? string.Concat(Text(SystemTokens.ImageStart) ?? "", img, Text(SystemTokens.ImageEnd) ?? "") : null;
        string? audio = Text(SystemTokens.Audio) is { } aud ? string.Concat(Text(SystemTokens.AudioStart) ?? "", aud, Text(SystemTokens.AudioEnd) ?? "") : null;
        string TS = Lit(ts), TE = Lit(te);
        var sb = new StringBuilder();
        sb.Append("{%- set roles = ").Append(roles).Append(" %}");
        sb.Append("{%- macro content(c) %}{%- if c is string %}{{- c }}{%- elif c %}{%- for p in c %}")
          .Append("{%- if p.type == 'text' %}{{- p.text }}");
        if (image is not null)
        {
            sb.Append("{%- elif p.type == 'image' %}{{- ").Append(Lit(image)).Append(" }}");
        }
        if (audio is not null)
        {
            sb.Append("{%- elif p.type == 'audio' %}{{- ").Append(Lit(audio)).Append(" }}");
        }
        sb.Append("{%- endif %}{%- endfor %}{%- endif %}{%- endmacro %}");
        // Tools, in the first system turn.
        sb.Append("{%- if tools %}{{- ").Append(TS).Append(" + roles['system'] + '\\n' }}")
          .Append("{%- if messages[0].role == 'system' %}{{- content(messages[0].content) + '\\n\\n' }}{%- endif %}")
          .Append("{{- '# Tools\\n\\nYou may call one or more functions. Their signatures:\\n<tools>' }}")
          .Append("{%- for tool in tools %}{{- '\\n' + (tool | tojson) }}{%- endfor %}")
          .Append("{{- '\\n</tools>\\n\\nTo call a function, write its name and arguments as JSON between ' + ")
          .Append(Lit(callOpen)).Append(" + ' and ' + ").Append(Lit(callClose)).Append(" + ':\\n' + ").Append(Lit(callOpen))
          .Append(" + '\\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\\n' + ").Append(Lit(callClose)).Append(" + ")
          .Append(TE).Append(" + '\\n' }}")
          .Append("{%- elif messages[0].role == 'system' %}{{- ").Append(TS).Append(" + roles['system'] + '\\n' + content(messages[0].content) + ")
          .Append(TE).Append(" + '\\n' }}{%- endif %}");
        sb.Append("{%- for message in messages %}");
        sb.Append("{%- if message.role == 'system' and loop.first %}");
        sb.Append("{%- elif message.role == 'assistant' %}{{- ").Append(TS).Append(" + roles['assistant'] + '\\n' }}");
        sb.Append("{%- set reasoning = message.reasoning_content if message.reasoning_content is defined and message.reasoning_content is string else '' %}");
        sb.Append("{%- if reasoning %}{{- ").Append(Lit(thinkOpen)).Append(" + '\\n' + reasoning.strip() + '\\n' + ").Append(Lit(thinkClose)).Append(" + '\\n\\n' }}{%- endif %}");
        sb.Append("{{- content(message.content) }}");
        sb.Append("{%- if message.tool_calls %}{%- for call in message.tool_calls %}")
          .Append("{%- if not loop.first or message.content %}{{- '\\n' }}{%- endif %}")
          .Append("{%- set f = call.function if call.function is defined else call %}")
          .Append("{{- ").Append(Lit(callOpen)).Append(" + '\\n{\"name\": ' + (f.name | tojson) + ', \"arguments\": ' + (f.arguments if f.arguments is string else (f.arguments | tojson)) + '}\\n' + ")
          .Append(Lit(callClose)).Append(" }}{%- endfor %}{%- endif %}");
        sb.Append("{{- ").Append(TE).Append(" + '\\n' }}");
        sb.Append("{%- elif message.role == 'tool' %}{{- ").Append(TS).Append(" + roles['tool'] + '\\n' + ").Append(Lit(resultOpen))
          .Append(" + '\\n' + content(message.content) + '\\n' + ").Append(Lit(resultClose)).Append(" + ").Append(TE).Append(" + '\\n' }}");
        sb.Append("{%- else %}{{- ").Append(TS).Append(" + roles.get(message.role, message.role) + '\\n' + content(message.content) + ")
          .Append(TE).Append(" + '\\n' }}{%- endif %}");
        sb.Append("{%- endfor %}");
        sb.Append("{%- if add_generation_prompt %}{{- ").Append(TS).Append(" + roles['assistant'] + '\\n' }}");
        if (thinking)
        {
            sb.Append("{%- if enable_thinking is defined and enable_thinking is false %}{{- ").Append(Lit(thinkOpen + "\n\n" + thinkClose + "\n\n"))
              .Append(" }}{%- else %}{{- ").Append(Lit(thinkOpen + "\n")).Append(" }}{%- endif %}");
        }
        sb.Append("{%- endif %}");
        return sb.ToString();
    }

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

        // Everything below comes from the purposes, not from fixed texts.
        string? endText = SystemTokens.TextOf(spec.SystemTokens, SystemTokens.EndOfText);
        string? turnEndText = SystemTokens.TextOf(spec.SystemTokens, SystemTokens.TurnEnd);
        string? padText = SystemTokens.TextOf(spec.SystemTokens, SystemTokens.Pad) ?? endText;
        int? eos = endText is null ? null : layout.IdOf(endText);
        int? turnEnd = turnEndText is null ? null : layout.IdOf(turnEndText);
        int? pad = padText is null ? null : layout.IdOf(padText);
        string? template = spec.ChatTemplate ? ChatTemplate(spec.SystemTokens) : null;
        bool chat = template is not null;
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
        string? eosName = chat ? turnEndText : endText;
        var config = new JsonObject
        {
            ["tokenizer_class"] = "PreTrainedTokenizerFast",
            ["add_bos_token"] = false,
            ["add_eos_token"] = false,
            ["add_prefix_space"] = false,
            ["bos_token"] = null,
            ["eos_token"] = eosName,
            ["pad_token"] = padText,
            ["unk_token"] = null,
            ["additional_special_tokens"] = new JsonArray(spec.SystemTokens
                .Where(t => t.Special && t.Text != eosName && t.Text != padText).Select(t => (JsonNode)t.Text).ToArray()),
            ["clean_up_tokenization_spaces"] = false,
            ["model_max_length"] = contextLength ?? 131072,
            ["added_tokens_decoder"] = decoder,
        };
        if (chat)
        {
            config["chat_template"] = template;
        }
        Put("tokenizer_config.json", config);

        var eosIds = new JsonArray();
        if (eos is { } eosId) eosIds.Add(eosId);
        if (turnEnd is { } te && te != eos) eosIds.Add(te);
        Put("generation_config.json", new JsonObject
        {
            ["eos_token_id"] = eosIds.Count == 1 ? eosIds[0]!.DeepClone() : eosIds,
            ["pad_token_id"] = pad,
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
