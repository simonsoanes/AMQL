using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Hf.TokenizerBuild;

/// <summary>The ladder of what a merge may make, from the most flexible to the most efficient.</summary>
public enum TokenizerLevel
{
    /// <summary>No merges: the 256 bytes and the special tokens.</summary>
    Bytes = 0,

    /// <summary>A token lies inside one Unicode scalar's UTF-8 bytes.</summary>
    Characters = 1,

    /// <summary>A token lies inside one piece of the split, at most <c>max_token_bytes</c> long.</summary>
    Subwords = 2,

    /// <summary>As subwords, at most <c>max_word_bytes</c> long.</summary>
    Words = 3,

    /// <summary>A token spans at most <c>max_words</c> pieces of the split, never a hard splitter.</summary>
    Phrases = 4,
}

/// <summary>One stage of a schedule: a level and its limits, run until the vocabulary reaches
/// <see cref="UntilVocab"/> (null: until no merge is left at that level; for the last stage, the
/// spec's target), or until the sweet spot when <see cref="UntilAuto"/>.</summary>
public sealed class TokenizerStage
{
    public TokenizerLevel Level { get; set; }
    public int? UntilVocab { get; set; }
    public bool UntilAuto { get; set; }
    public int? MaxTokenBytes { get; set; }
    public int? MaxWordBytes { get; set; }
    public int? MaxWords { get; set; }
    public int? MinCount { get; set; }

    /// <summary>Parses <c>level[:until[:limit]]</c>, the CLI's <c>--stage</c> form: <c>until</c> is a
    /// size or <c>auto</c>; <c>limit</c> is the level's length limit (<c>max_token_bytes</c> for
    /// subwords, <c>max_word_bytes</c> for words, <c>max_words</c> for phrases).</summary>
    public static TokenizerStage Parse(string text)
    {
        var parts = text.Split(':');
        var stage = new TokenizerStage { Level = TokenizerSpec.ParseLevel(parts[0]) };
        if (parts.Length > 1 && parts[1].Length > 0)
        {
            if (parts[1].Equals("auto", StringComparison.OrdinalIgnoreCase))
            {
                stage.UntilAuto = true;
            }
            else
            {
                stage.UntilVocab = int.Parse(parts[1], CultureInfo.InvariantCulture);
            }
        }
        if (parts.Length > 2 && parts[2].Length > 0)
        {
            int limit = int.Parse(parts[2], CultureInfo.InvariantCulture);
            switch (stage.Level)
            {
                case TokenizerLevel.Subwords: stage.MaxTokenBytes = limit; break;
                case TokenizerLevel.Words: stage.MaxWordBytes = limit; break;
                case TokenizerLevel.Phrases: stage.MaxWords = limit; break;
                default: throw new TokenizerException($"stage '{text}': level {stage.Level} has no length limit");
            }
        }
        if (parts.Length > 3)
        {
            throw new TokenizerException($"stage '{text}' is not level[:until[:limit]]");
        }
        return stage;
    }

    public JsonObject ToJson() => new()
    {
        ["level"] = TokenizerSpec.LevelName(Level),
        ["until_vocab"] = UntilAuto ? "auto" : UntilVocab is { } u ? u : null,
        ["max_token_bytes"] = MaxTokenBytes,
        ["max_word_bytes"] = MaxWordBytes,
        ["max_words"] = MaxWords,
        ["min_count"] = MinCount,
    };

    public static TokenizerStage FromJson(JsonObject o)
    {
        var stage = new TokenizerStage { Level = TokenizerSpec.ParseLevel((string)o["level"]!) };
        switch (o["until_vocab"])
        {
            case JsonValue v when v.TryGetValue(out string? s) && s == "auto": stage.UntilAuto = true; break;
            case JsonValue v: stage.UntilVocab = (int)v; break;
        }
        stage.MaxTokenBytes = (int?)o["max_token_bytes"];
        stage.MaxWordBytes = (int?)o["max_word_bytes"];
        stage.MaxWords = (int?)o["max_words"];
        stage.MinCount = (int?)o["min_count"];
        return stage;
    }

    public TokenizerStage Clone() => (TokenizerStage)MemberwiseClone();
}

/// <summary>
/// The settings of a generated tokenizer (<c>tokenizer_spec.json</c>), every one a CLI option.
/// Defaults are the modern norm. See docs/tokenizer-generator.md.
/// </summary>
public sealed class TokenizerSpec
{
    public const string FileName = "tokenizer_spec.json";


    // ── what a merge may make ──
    public TokenizerLevel Level { get; set; } = TokenizerLevel.Words;

    /// <summary>Target size; null is <c>auto</c> (the sweet spot).</summary>
    public int? Vocab { get; set; }
    public int? MinVocab { get; set; }
    public int MaxVocab { get; set; } = 262144;
    public int MaxTokenBytes { get; set; } = 16;
    public int MaxWordBytes { get; set; } = 32;
    public int MaxWords { get; set; } = 3;
    public int MinCount { get; set; } = 2;
    public List<TokenizerStage> Stages { get; set; } = [];

    // ── how the text is cut (changing any of these needs the corpus read again) ──
    /// <summary><c>modern</c>, <c>whitespace</c>, <c>none</c>, or <c>regex:&lt;pattern&gt;</c>.</summary>
    public string Split { get; set; } = "modern";
    public int DigitGroup { get; set; } = 3;
    public List<string> Splitters { get; set; } = [];
    public List<string> HardSplitters { get; set; } = ["\n"];

    /// <summary><c>nfc</c> or <c>none</c>.</summary>
    public string Normalizer { get; set; } = "nfc";
    public int Reserved { get; set; } = 16;
    /// <summary>System tokens (<see cref="SystemToken"/>), in id order: the first ids.</summary>
    public List<SystemToken> SystemTokens { get; set; } = TokenizerBuild.SystemTokens.Defaults();

    /// <summary>User tokens: not special, always kept whole; they take reserved slots.</summary>
    public List<string> Tokens { get; set; } = [];
    public bool ChatTemplate { get; set; } = true;

    /// <summary>Token texts never made (control <c>ban</c>).</summary>
    public List<string> Ban { get; set; } = [];

    // ── the sweet spot ──
    /// <summary>0: derived (100).</summary>
    public long Support { get; set; }
    public double MaxEmbeddingShare { get; set; } = 0.30;
    public long? TrainTokens { get; set; }
    public double Epochs { get; set; } = 1;

    /// <summary>Merges past the minimum of the cost; null: 2% of the size, at least 256.</summary>
    public int? Patience { get; set; }

    // ── reporting ──
    public int ReportEvery { get; set; } = 250;

    // ── provenance (written by the generator) ──
    public List<string> Data { get; set; } = [];
    public long? SampleBytes { get; set; }
    public JsonObject? Provenance { get; set; }

    /// <summary>The support a token needs to count as learnable: the setting, or 100.</summary>
    public long EffectiveSupport => Support > 0 ? Support : 100;

    public static TokenizerLevel ParseLevel(string text) => text.Trim().ToLowerInvariant() switch
    {
        "bytes" or "0" => TokenizerLevel.Bytes,
        "characters" or "chars" or "1" => TokenizerLevel.Characters,
        "subwords" or "2" => TokenizerLevel.Subwords,
        "words" or "3" => TokenizerLevel.Words,
        "phrases" or "4" => TokenizerLevel.Phrases,
        _ => throw new TokenizerException($"level '{text}' is not bytes, characters, subwords, words or phrases"),
    };

    public static string LevelName(TokenizerLevel level) => level.ToString().ToLowerInvariant();

    /// <summary>The stages to run: the schedule, or one stage of <see cref="Level"/> up to the target.
    /// The last stage runs to the spec's target unless it names its own.</summary>
    public List<TokenizerStage> EffectiveStages()
    {
        if (Stages.Count == 0)
        {
            return [new TokenizerStage { Level = Level, UntilVocab = Vocab, UntilAuto = Vocab is null }];
        }
        var stages = Stages.Select(s => s.Clone()).ToList();
        var last = stages[^1];
        if (last.UntilVocab is null && !last.UntilAuto)
        {
            last.UntilVocab = Vocab;
            last.UntilAuto = Vocab is null;
        }
        return stages;
    }

    /// <summary>Whether the size is found by the generator (the last stage runs to the sweet spot).</summary>
    public bool IsAuto => EffectiveStages()[^1].UntilAuto;

    // ── the split patterns ──

    /// <summary>The soft split's pattern, or null for <c>none</c>.</summary>
    public string? SoftPattern()
    {
        string digits = DigitGroup > 0 ? $"\\p{{N}}{{1,{DigitGroup}}}" : "\\p{N}+";
        return Split switch
        {
            "modern" =>
                "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|" + digits +
                "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
            "whitespace" => " ?\\S+|\\s+(?!\\S)|\\s+",
            "none" => null,
            var s when s.StartsWith("regex:", StringComparison.Ordinal) => s["regex:".Length..],
            var other => throw new TokenizerException($"split '{other}' is not modern, whitespace, none or regex:<pattern>"),
        };
    }

    /// <summary>The hard splitters' pattern: a run of them is one piece. Null when there are none.</summary>
    public string? HardPattern() => HardSplitters.Count == 0 ? null : $"(?:{Alternation(HardSplitters)})+";

    /// <summary>The extra splitters' pattern: each occurrence is a piece. Null when there are none.</summary>
    public string? SplitterPattern() => Splitters.Count == 0 ? null : Alternation(Splitters);

    private static string Alternation(IEnumerable<string> texts) =>
        string.Join("|", texts.Where(t => t.Length > 0).Distinct().OrderByDescending(t => t.Length).ThenBy(t => t, StringComparer.Ordinal).Select(Regex.Escape));

    /// <summary>Checks the settings, by name.</summary>
    public void Validate()
    {
        if (MaxTokenBytes < 2 || MaxWordBytes < 2 || MaxWords < 1 || MinCount < 1)
        {
            throw new TokenizerException("max_token_bytes and max_word_bytes must be at least 2, max_words and min_count at least 1");
        }
        if (Normalizer is not ("nfc" or "none"))
        {
            throw new TokenizerException($"normalizer '{Normalizer}' is not nfc or none");
        }
        TokenizerBuild.SystemTokens.Validate(SystemTokens);
        if (Tokens.Intersect(SystemTokens.Select(t => t.Text)).FirstOrDefault() is { } both)
        {
            throw new TokenizerException($"'{both}' is both a system token and a user token");
        }
        if (Reserved < 0)
        {
            throw new TokenizerException("reserved must not be negative");
        }
        _ = SoftPattern() is { } p ? new Regex(p) : null;
        if (MaxEmbeddingShare is <= 0 or >= 1)
        {
            throw new TokenizerException("max_embedding_share must be between 0 and 1");
        }
        for (int i = 0; i + 1 < Stages.Count; i++)
        {
            if (Stages[i].UntilAuto)
            {
                throw new TokenizerException($"stage {i + 1}: only the last stage can run to the sweet spot (auto)");
            }
        }
        if (Stages.Zip(Stages.Skip(1)).Any(p => p.First.Level == TokenizerLevel.Phrases && p.Second.Level != TokenizerLevel.Phrases))
        {
            throw new TokenizerException("a stage after a phrases stage must be phrases too");
        }
    }

    // ── JSON ──

    public JsonObject ToJson()
    {
        var o = new JsonObject
        {
            ["level"] = LevelName(Level),
            ["vocab"] = Vocab is { } v ? v : "auto",
            ["min_vocab"] = MinVocab,
            ["max_vocab"] = MaxVocab,
            ["split"] = Split,
            ["digit_group"] = DigitGroup,
            ["splitters"] = new JsonArray(Splitters.Select(s => (JsonNode)s).ToArray()),
            ["hard_splitters"] = new JsonArray(HardSplitters.Select(s => (JsonNode)s).ToArray()),
            ["max_token_bytes"] = MaxTokenBytes,
            ["max_word_bytes"] = MaxWordBytes,
            ["max_words"] = MaxWords,
            ["min_count"] = MinCount,
            ["support"] = Support,
            ["stages"] = new JsonArray(Stages.Select(s => (JsonNode)s.ToJson()).ToArray()),
            ["normalizer"] = Normalizer,
            ["reserved"] = Reserved,
            ["system_tokens"] = TokenizerBuild.SystemTokens.ToJson(SystemTokens),
            ["tokens"] = new JsonArray(Tokens.Select(s => (JsonNode)s).ToArray()),
            ["chat_template"] = ChatTemplate,
            ["ban"] = new JsonArray(Ban.Select(s => (JsonNode)s).ToArray()),
            ["max_embedding_share"] = MaxEmbeddingShare,
            ["train_tokens"] = TrainTokens,
            ["epochs"] = Epochs,
            ["patience"] = Patience,
            ["report_every"] = ReportEvery,
            ["data"] = new JsonArray(Data.Select(s => (JsonNode)s).ToArray()),
            ["sample_bytes"] = SampleBytes,
        };
        if (Provenance is not null)
        {
            o["provenance"] = Provenance.DeepClone();
        }
        return o;
    }

    public static TokenizerSpec FromJson(JsonObject o)
    {
        static List<string> Strings(JsonNode? n) => n is JsonArray a ? a.Select(x => (string)x!).ToList() : [];
        var spec = new TokenizerSpec();
        if (o["level"] is { } level) spec.Level = ParseLevel((string)level!);
        spec.Vocab = o["vocab"] is JsonValue vv && vv.TryGetValue(out int vi) ? vi : null;
        spec.MinVocab = (int?)o["min_vocab"];
        spec.MaxVocab = (int?)o["max_vocab"] ?? spec.MaxVocab;
        spec.Split = (string?)o["split"] ?? spec.Split;
        spec.DigitGroup = (int?)o["digit_group"] ?? spec.DigitGroup;
        if (o.ContainsKey("splitters")) spec.Splitters = Strings(o["splitters"]);
        if (o.ContainsKey("hard_splitters")) spec.HardSplitters = Strings(o["hard_splitters"]);
        spec.MaxTokenBytes = (int?)o["max_token_bytes"] ?? spec.MaxTokenBytes;
        spec.MaxWordBytes = (int?)o["max_word_bytes"] ?? spec.MaxWordBytes;
        spec.MaxWords = (int?)o["max_words"] ?? spec.MaxWords;
        spec.MinCount = (int?)o["min_count"] ?? spec.MinCount;
        spec.Support = (long?)o["support"] ?? 0;
        if (o["stages"] is JsonArray stages) spec.Stages = stages.Select(s => TokenizerStage.FromJson(s!.AsObject())).ToList();
        spec.Normalizer = (string?)o["normalizer"] ?? spec.Normalizer;
        spec.Reserved = (int?)o["reserved"] ?? spec.Reserved;
        if (o["system_tokens"] is JsonArray system) spec.SystemTokens = TokenizerBuild.SystemTokens.FromJson(system);
        if (o.ContainsKey("tokens")) spec.Tokens = Strings(o["tokens"]);
        spec.ChatTemplate = (bool?)o["chat_template"] ?? spec.ChatTemplate;
        if (o.ContainsKey("ban")) spec.Ban = Strings(o["ban"]);
        spec.MaxEmbeddingShare = (double?)o["max_embedding_share"] ?? spec.MaxEmbeddingShare;
        spec.TrainTokens = (long?)o["train_tokens"];
        spec.Epochs = (double?)o["epochs"] ?? spec.Epochs;
        spec.Patience = (int?)o["patience"];
        spec.ReportEvery = (int?)o["report_every"] ?? spec.ReportEvery;
        if (o.ContainsKey("data")) spec.Data = Strings(o["data"]);
        spec.SampleBytes = (long?)o["sample_bytes"];
        spec.Provenance = o["provenance"]?.DeepClone().AsObject();
        return spec;
    }

    public static TokenizerSpec Load(string path) =>
        FromJson(JsonNode.Parse(File.ReadAllText(path))!.AsObject());

    public void Save(string path) =>
        File.WriteAllText(path, ToJson().ToJsonString(new JsonSerializerOptions { WriteIndented = true }), new UTF8Encoding(false));

    public TokenizerSpec Clone() => FromJson(JsonNode.Parse(ToJson().ToJsonString())!.AsObject());

    /// <summary>Reads the escapes a person types for a splitter (<c>\n</c>, <c>\t</c>, <c>\r</c>,
    /// <c>\\</c>, <c>\uXXXX</c>).</summary>
    public static string Unescape(string text)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < text.Length; i++)
        {
            if (text[i] != '\\' || i + 1 == text.Length)
            {
                sb.Append(text[i]);
                continue;
            }
            char c = text[++i];
            switch (c)
            {
                case 'n': sb.Append('\n'); break;
                case 't': sb.Append('\t'); break;
                case 'r': sb.Append('\r'); break;
                case '\\': sb.Append('\\'); break;
                case 'u' when i + 4 < text.Length &&
                              int.TryParse(text.AsSpan(i + 1, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out int code):
                    sb.Append((char)code);
                    i += 4;
                    break;
                default: sb.Append('\\').Append(c); break;
            }
        }
        return sb.ToString();
    }
}
