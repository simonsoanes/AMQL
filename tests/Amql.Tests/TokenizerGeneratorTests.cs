using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;
using Amql.Hf.Tokenizers;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The tokenizer generator (docs/tokenizer-generator.md): the trainer's counts against
/// <see cref="HfTokenizer"/>'s encoding at every level, the layout, round trips, determinism,
/// truncation, resume, every control.json field, stages and splitters, and the sweet spot against a
/// brute-force evaluation of the cost.
/// </summary>
public sealed class TokenizerGeneratorTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-tokgen-" + Guid.NewGuid().ToString("N")[..8]);

    public TokenizerGeneratorTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, true);
        }
        catch (IOException)
        {
        }
    }

    // ── the corpus ──

    private static readonly string[] Words =
    [
        "the", "of", "and", "to", "a", "in", "is", "that", "for", "it", "as", "with", "was", "on", "be", "by", "this",
        "tokenizer", "token", "tokens", "model", "models", "train", "training", "merge", "merges", "vocabulary",
        "embedding", "layer", "layers", "byte", "bytes", "piece", "pieces", "phrase", "phrases", "word", "words",
        "café", "naïve", "über", "日本語", "中文", "😀", "Ωmega", "straße", "don't", "it's", "we're", "I'll",
    ];

    private static readonly string[] Syllables = ["ka", "ri", "to", "men", "sa", "lo", "ve", "dra", "qu", "in", "or", "ble", "st", "an", "el", "zu"];

    /// <summary>The words above, then 400 made-up words of two to four syllables.</summary>
    private static readonly string[] Lexicon = Words.Concat(Enumerable.Range(0, 400).Select(i =>
    {
        var r = new Random(1000 + i);
        return string.Concat(Enumerable.Range(0, 2 + r.Next(3)).Select(_ => Syllables[r.Next(Syllables.Length)]));
    })).ToArray();

    /// <summary>A deterministic text with a skewed word distribution, numbers, punctuation, several
    /// scripts, blank lines, carriage returns and a few special tokens.</summary>
    private static string Text(int lines, int seed)
    {
        var rng = new Random(seed);
        var sb = new StringBuilder();
        for (int l = 0; l < lines; l++)
        {
            int n = 3 + rng.Next(14);
            for (int i = 0; i < n; i++)
            {
                // Zipf-like: low indices far more often.
                int w = (int)Math.Min(Lexicon.Length - 1, Math.Floor(Math.Pow(rng.NextDouble(), 2.2) * Lexicon.Length));
                if (i > 0) sb.Append(rng.Next(12) == 0 ? "  " : " ");
                if (rng.Next(9) == 0) sb.Append(char.ToUpperInvariant(Lexicon[w][0])).Append(Lexicon[w][1..]);
                else sb.Append(Lexicon[w]);
                switch (rng.Next(20))
                {
                    case 0: sb.Append(','); break;
                    case 1: sb.Append(rng.Next(100000)); break;
                    case 2: sb.Append(";"); break;
                    case 3: sb.Append("::"); break;
                }
            }
            sb.Append(rng.Next(15) switch { 0 => ".\r\n", 1 => "\n\n", 2 => " <|im_end|>\n", 3 => "<think>\n", _ => ".\n" });
        }
        return sb.ToString();
    }

    private List<string> Corpus(int lines = 900)
    {
        string text = Path.Combine(_dir, "corpus.txt");
        File.WriteAllText(text, Text(lines, 7), new UTF8Encoding(false));
        string jsonl = Path.Combine(_dir, "corpus.jsonl");
        var sb = new StringBuilder();
        for (int i = 0; i < 40; i++)
        {
            sb.AppendLine(i % 2 == 0
                ? new JsonObject { ["text"] = Text(4, 100 + i) }.ToJsonString()
                : new JsonObject { ["prompt"] = Text(2, 200 + i), ["completion"] = Text(1, 300 + i) }.ToJsonString());
        }
        File.WriteAllText(jsonl, sb.ToString(), new UTF8Encoding(false));
        return [text, jsonl];
    }

    private static TokenizerModelFacts SmallModel() => new(null, 64, true, 400_000, 400_000, 2048);

    private TokenizerRunResult Generate(TokenizerSpec spec, List<string> data, string? run = null, Action<JsonObject>? onEvent = null,
        TokenizerModelFacts? model = null, CancellationToken cancel = default, bool resume = false) =>
        TokenizerGenerator.Run(resume ? null : spec, data, null, new TokenizerRunOptions
        {
            RunDir = run,
            Resume = resume,
            Model = model,
            OnEvent = onEvent,
            Cancel = cancel,
            ControlSeconds = 0,
            KeepPoints = true,
        });

    /// <summary>Tokens HfTokenizer gives on the corpus's documents.</summary>
    private static long EncodedTokens(HfTokenizer tokenizer, List<string> data, TokenizerSpec spec) =>
        TokenizerCorpus.Documents(data, null, spec.HardSplitters).Sum(d => (long)tokenizer.EncodeToIds(d).Count);

    private static HfTokenizer Load(string dir) => HfTokenizer.FromTokenizerFile(Path.Combine(dir, "tokenizer.json"));

    // ── the trainer's count is the encoder's ──

    [Theory]
    [InlineData("bytes")]
    [InlineData("characters")]
    [InlineData("subwords")]
    [InlineData("words")]
    [InlineData("phrases")]
    public void TrainerTokenCount_EqualsEncoderCount_AtEveryLevel(string level)
    {
        var data = Corpus();
        var spec = new TokenizerSpec { Level = TokenizerSpec.ParseLevel(level), Vocab = 900, ReportEvery = 100 };
        string run = Path.Combine(_dir, "run-" + level);
        var result = Generate(spec, data, run);
        var tokenizer = Load(run);
        Assert.Equal(result.Vocab, tokenizer.VocabSize);
        Assert.Equal(result.Tokens, EncodedTokens(tokenizer, data, spec));
        if (level == "bytes")
        {
            Assert.Equal(result.Builder.Trainer.BaseVocab, result.Vocab);
            Assert.Equal("exhausted", result.StoppedBecause);
        }
        else if (level == "characters")
        {
            Assert.Equal("exhausted", result.StoppedBecause);
        }
        else
        {
            Assert.Equal(900, result.Vocab);
            Assert.Equal("target", result.StoppedBecause);
        }
        // The level's rule holds for every token made.
        var trainer = result.Builder.Trainer;
        for (int id = trainer.BaseVocab; id < trainer.Vocab; id++)
        {
            string repr = trainer.Repr(id);
            var pieces = new List<HfTokenizer.PreToken>();
            result.Builder.SoftSplit.PreTokenize(trainer.TokenText(id), pieces);
            switch (spec.Level)
            {
                case TokenizerLevel.Characters: Assert.True(BpeTrainer.InsideOneScalar(repr)); break;
                case TokenizerLevel.Subwords: Assert.True(repr.Length <= spec.MaxTokenBytes); break;
                case TokenizerLevel.Words: Assert.True(repr.Length <= spec.MaxWordBytes); break;
                case TokenizerLevel.Phrases:
                    Assert.True(pieces.Count <= spec.MaxWords, $"'{trainer.TokenText(id)}' spans {pieces.Count} pieces");
                    Assert.All(pieces, p => Assert.True((p.ByteLevelPiece?.Length ?? 0) <= spec.MaxWordBytes));
                    break;
            }
        }
        // And at every size along the way (a truncated file is the tokenizer of that size).
        foreach (int at in new[] { 0, 1, 37, 150 })
        {
            int vocab = result.Builder.Trainer.BaseVocab + Math.Min(at, result.Builder.Trainer.Merges.Count);
            string cut = Path.Combine(_dir, $"cut-{level}-{at}");
            result.Builder.Write(cut, vocab);
            long expected = vocab == result.Builder.Trainer.BaseVocab
                ? result.Builder.Trainer.BaseTokens
                : result.Builder.Trainer.Merges[vocab - result.Builder.Trainer.BaseVocab - 1].TokensAfter;
            Assert.Equal(expected, EncodedTokens(Load(cut), data, spec));
        }
    }

    [Fact]
    public void Stages_RunInOrder_AndCountsMatchTheEncoder()
    {
        var data = Corpus();
        var spec = new TokenizerSpec
        {
            Vocab = 1000,
            ReportEvery = 50,
            Stages =
            [
                TokenizerStage.Parse("characters"),
                TokenizerStage.Parse("subwords:500:6"),
                TokenizerStage.Parse("words:700"),
                TokenizerStage.Parse("phrases"),
            ],
        };
        string run = Path.Combine(_dir, "stages");
        var stages = new List<JsonObject>();
        var result = Generate(spec, data, run, e => { if ((string?)e["event"] == "stage") stages.Add(e); });
        Assert.Equal(["characters", "subwords", "words", "phrases"], stages.Select(s => (string)s["level"]!).ToArray());
        Assert.Equal(1000, result.Vocab);
        var t = result.Builder.Trainer;
        Assert.NotNull(t.SegmentsFrom);
        Assert.Equal(700 - t.BaseVocab, t.SegmentsFrom);
        // Merges of the subwords stage are at most 6 bytes.
        for (int id = t.BaseVocab; id < 500; id++)
        {
            Assert.True(t.Repr(id).Length <= 6, $"token {id} '{t.TokenText(id)}' is longer than the subwords limit");
        }
        // Some phrase token spans two pieces.
        bool spans = false;
        for (int id = 700; id < t.Vocab; id++)
        {
            var pieces = new List<HfTokenizer.PreToken>();
            result.Builder.SoftSplit.PreTokenize(t.TokenText(id), pieces);
            spans |= pieces.Count > 1;
        }
        Assert.True(spans, "no phrase token spans two pieces");
        Assert.Equal(result.Tokens, EncodedTokens(Load(run), data, spec));
    }

    // ── the layout and the files ──

    [Fact]
    public void Layout_SpecialsThenReservedThenBytesThenMerges()
    {
        var data = Corpus(200);
        var spec = new TokenizerSpec { Vocab = 400, Tokens = ["<user-token>"] };
        string run = Path.Combine(_dir, "layout");
        Generate(spec, data, run);
        var root = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "tokenizer.json")))!.AsObject();
        var vocab = root["model"]!["vocab"]!.AsObject();
        var added = root["added_tokens"]!.AsArray();
        var system = SystemTokens.Defaults();
        int s = system.Count + 16, baseVocab = s + 256;
        Assert.Equal(14, system.Count);
        Assert.Equal(s, added.Count);
        for (int i = 0; i < system.Count; i++)
        {
            Assert.Equal(system[i].Text, (string)added[i]!["content"]!);
            Assert.Equal(i, (int)vocab[system[i].Text]!);
            Assert.True((bool)added[i]!["special"]!);
        }
        Assert.Equal("<user-token>", (string)added[system.Count]!["content"]!);
        Assert.False((bool)added[system.Count]!["special"]!);
        Assert.Equal("<|reserved_1|>", (string)added[system.Count + 1]!["content"]!);
        for (int b = 0; b < 256; b++)
        {
            Assert.Equal(s + b, (int)vocab[ByteLevel.CharFor((byte)b).ToString()]!);
        }
        Assert.Equal(400, vocab.Count);
        var merges = root["model"]!["merges"]!.AsArray();
        Assert.Equal(400 - baseVocab, merges.Count);
        string first = (string)merges[0]!;
        Assert.Equal(baseVocab, (int)vocab[first.Replace(" ", "")]!);

        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "tokenizer_config.json")))!;
        Assert.Contains("<|im_start|>", (string)config["chat_template"]!);
        var generation = JsonNode.Parse(File.ReadAllText(Path.Combine(run, "generation_config.json")))!;
        Assert.Equal(0, (int)generation["pad_token_id"]!);
        Assert.Equal([0, 2], generation["eos_token_id"]!.AsArray().Select(x => (int)x!).ToArray());

        var tokenizer = Load(run);
        Assert.Equal([0], tokenizer.EncodeToIds("<|endoftext|>"));
        Assert.Equal([system.Count], tokenizer.EncodeToIds("<user-token>"));
        Assert.Equal("<|im_end|>", tokenizer.DecodeText([2], skipSpecialTokens: false));

        // Read back: the same merges and layout.
        var back = TokenizerFiles.Read(run);
        Assert.Equal(merges.Count, back.Merges.Count);
        Assert.Equal(baseVocab, back.Layout.BaseVocab);
    }

    [Theory]
    [InlineData("words", "nfc")]
    [InlineData("phrases", "nfc")]
    [InlineData("words", "none")]
    public void RoundTrip_AnyText(string level, string normalizer)
    {
        var data = Corpus(300);
        var spec = new TokenizerSpec { Level = TokenizerSpec.ParseLevel(level), Vocab = 700, Normalizer = normalizer };
        string run = Path.Combine(_dir, $"rt-{level}-{normalizer}");
        Generate(spec, data, run);
        var tokenizer = Load(run);
        var rng = new Random(11);
        for (int i = 0; i < 300; i++)
        {
            var sb = new StringBuilder();
            int n = rng.Next(1, 200);
            for (int j = 0; j < n; j++)
            {
                int kind = rng.Next(6);
                int code = kind switch
                {
                    0 => rng.Next(0, 128),
                    1 => rng.Next(0x80, 0x800),
                    2 => rng.Next(0x800, 0xD800),
                    3 => rng.Next(0x10000, 0x10FFFF),
                    4 => "é \n\t"[rng.Next(5)],
                    _ => Words[rng.Next(Words.Length)].EnumerateRunes().First().Value,
                };
                sb.Append(char.ConvertFromUtf32(code));
            }
            string text = sb.ToString();
            string expected = normalizer == "nfc" ? text.Normalize(NormalizationForm.FormC) : text;
            Assert.Equal(expected, tokenizer.DecodeText(tokenizer.EncodeToIds(text), skipSpecialTokens: false));
        }
        // Without a normaliser a decomposed character stays decomposed.
        if (normalizer == "none")
        {
            Assert.Equal("é", tokenizer.DecodeText(tokenizer.EncodeToIds("é")));
        }
    }

    // ── determinism, truncation, resume ──

    [Fact]
    public void SameDataAndSettings_SameFile()
    {
        var data = Corpus(400);
        var spec = new TokenizerSpec { Vocab = 800 };
        Generate(spec.Clone(), data, Path.Combine(_dir, "d1"));
        Generate(spec.Clone(), data, Path.Combine(_dir, "d2"));
        Assert.Equal(File.ReadAllBytes(Path.Combine(_dir, "d1", "tokenizer.json")), File.ReadAllBytes(Path.Combine(_dir, "d2", "tokenizer.json")));
    }

    [Theory]
    [InlineData("words")]
    [InlineData("phrases")]
    public void Truncation_EqualsARunStoppedAtThatSize(string level)
    {
        var data = Corpus(500);
        var big = Generate(new TokenizerSpec { Level = TokenizerSpec.ParseLevel(level), Vocab = 900 }, data, Path.Combine(_dir, "big"));
        big.Builder.Trainer.Truncate(600);
        big.Builder.Write(Path.Combine(_dir, "cut"));
        Generate(new TokenizerSpec { Level = TokenizerSpec.ParseLevel(level), Vocab = 600 }, data, Path.Combine(_dir, "small"));
        Assert.Equal(File.ReadAllBytes(Path.Combine(_dir, "small", "tokenizer.json")), File.ReadAllBytes(Path.Combine(_dir, "cut", "tokenizer.json")));
        // And the truncated trainer goes on exactly as the unbroken run did.
        while (big.Builder.Trainer.Vocab < 900 && big.Builder.Trainer.Step() is not null)
        {
        }
        big.Builder.Write(Path.Combine(_dir, "regrown"));
        Assert.Equal(File.ReadAllBytes(Path.Combine(_dir, "big", "tokenizer.json")), File.ReadAllBytes(Path.Combine(_dir, "regrown", "tokenizer.json")));
    }

    [Theory]
    [InlineData("words")]
    [InlineData("phrases")]
    public void Resume_EqualsAnUnbrokenRun(string level)
    {
        var data = Corpus(500);
        var spec = new TokenizerSpec { Level = TokenizerSpec.ParseLevel(level), Vocab = 900, ReportEvery = 40 };
        Generate(spec.Clone(), data, Path.Combine(_dir, "whole"));

        string run = Path.Combine(_dir, "broken");
        using var cancel = new CancellationTokenSource();
        var first = Generate(spec.Clone(), data, run, e =>
        {
            if ((string?)e["event"] == "point" && (int)e["vocab"]! >= 550)
            {
                cancel.Cancel();
            }
        }, cancel: cancel.Token);
        Assert.Equal("stopped", first.StoppedBecause);
        Assert.True(first.Vocab < 900);
        var resumed = Generate(spec, data, run, resume: true);
        Assert.Equal("target", resumed.StoppedBecause);
        Assert.Equal(File.ReadAllBytes(Path.Combine(_dir, "whole", "tokenizer.json")), File.ReadAllBytes(Path.Combine(run, "tokenizer.json")));
        Assert.Contains(File.ReadLines(Path.Combine(run, TokenizerGenerator.LogFile)), l => l.Contains("\"resumed_from\":" + first.Vocab));
    }

    [Fact]
    public void ContinuingFromATokenizer_EqualsAnUnbrokenRun()
    {
        var data = Corpus(500);
        Generate(new TokenizerSpec { Vocab = 900 }, data, Path.Combine(_dir, "whole"));
        Generate(new TokenizerSpec { Vocab = 600 }, data, Path.Combine(_dir, "part"));
        var builder = TokenizerBuilder.FromTokenizer(Path.Combine(_dir, "part"), data, null);
        Assert.Equal(600, builder.Trainer.Vocab);
        builder.Spec.Vocab = 900;
        var result = TokenizerGenerator.Run(builder, new TokenizerRunOptions { RunDir = Path.Combine(_dir, "continued") });
        Assert.Equal(900, result.Vocab);
        Assert.Equal(File.ReadAllBytes(Path.Combine(_dir, "whole", "tokenizer.json")), File.ReadAllBytes(Path.Combine(_dir, "continued", "tokenizer.json")));
    }

    [Fact]
    public void Diff_GrowthKeepsEveryIdAndAppends()
    {
        var data = Corpus(500);
        Generate(new TokenizerSpec { Vocab = 900 }, data, Path.Combine(_dir, "grown"));
        Generate(new TokenizerSpec { Vocab = 600 }, data, Path.Combine(_dir, "base"));
        var diff = TokenizerDiff.Compare(Path.Combine(_dir, "base"), Path.Combine(_dir, "grown"));
        Assert.Equal(600, diff.Kept.Count);
        Assert.Equal(0, diff.Moved);
        Assert.Empty(diff.Removed);
        Assert.Equal(Enumerable.Range(600, 300), diff.Added);

        // Shrinking the other way removes the tail; a ban elsewhere moves ids but matches by bytes.
        var back = TokenizerDiff.Compare(Path.Combine(_dir, "grown"), Path.Combine(_dir, "base"));
        Assert.Equal(Enumerable.Range(600, 300), back.Removed);
        Generate(new TokenizerSpec { Vocab = 600, Ban = ["the"] }, data, Path.Combine(_dir, "banned"));
        var banned = TokenizerDiff.Compare(Path.Combine(_dir, "base"), Path.Combine(_dir, "banned"));
        Assert.True(banned.Moved > 0);
        Assert.Equal(600, banned.Kept.Count + banned.Removed.Count);
        Assert.All(banned.Kept, k => Assert.Equal(
            Load(Path.Combine(_dir, "base")).DecodeBytes([k.OldId], false),
            Load(Path.Combine(_dir, "banned")).DecodeBytes([k.NewId], false)));
    }

    // ── splitters ──

    [Fact]
    public void Splitters_StandAlone_AndHardSplittersAreNeverCrossed()
    {
        var data = Corpus();
        foreach (var level in new[] { TokenizerLevel.Words, TokenizerLevel.Phrases })
        {
            var spec = new TokenizerSpec { Level = level, Vocab = 1000, Splitters = [";", "::"] };
            string run = Path.Combine(_dir, "split-" + level);
            var result = Generate(spec, data, run);
            var t = result.Builder.Trainer;
            for (int id = t.BaseVocab; id < t.Vocab; id++)
            {
                string text = t.TokenText(id);
                if (text.Contains('\n'))
                {
                    Assert.True(text.All(c => c == '\n'), $"token '{text}' crosses a hard splitter");
                }
                if (level != TokenizerLevel.Phrases && (text.Contains(';') || text.Contains("::")))
                {
                    Assert.True(text is "::", $"token '{text}' joins a splitter to something else");
                }
            }
            Assert.Equal(result.Tokens, EncodedTokens(Load(run), data, spec));
        }
    }

    [Fact]
    public void CharactersLevel_TokensLieInsideOneCharacter()
    {
        var data = Corpus(300);
        var result = Generate(new TokenizerSpec { Level = TokenizerLevel.Characters, Vocab = 5000 }, data, Path.Combine(_dir, "chars"));
        var t = result.Builder.Trainer;
        Assert.True(t.Vocab > t.BaseVocab, "no character was made");
        for (int id = t.BaseVocab; id < t.Vocab; id++)
        {
            Assert.True(BpeTrainer.InsideOneScalar(t.Repr(id)));
        }
        // Every multi-byte character of the data became one token.
        var tokenizer = Load(Path.Combine(_dir, "chars"));
        Assert.Single(tokenizer.EncodeToIds("日"));
        Assert.Equal(2, tokenizer.EncodeToIds("ab").Count);
    }

    // ── control.json ──

    /// <summary>Runs with a script of control requests, each written when a point reaches its size
    /// (or, for a trigger of -1, when the run reports it paused). Returns the run's events.</summary>
    private List<JsonObject> Scripted(TokenizerSpec spec, List<string> data, string run, TokenizerModelFacts? model,
        List<(int At, Func<List<JsonObject>, JsonObject> Request)> script, out TokenizerRunResult result)
    {
        var events = new List<JsonObject>();
        int next = 0;
        int seq = 0;
        result = Generate(spec, data, run, e =>
        {
            events.Add(e);
            if (next >= script.Count)
            {
                return;
            }
            var (at, request) = script[next];
            bool fire = at < 0 ? (string?)e["event"] == "paused" : (string?)e["event"] == "point" && (int)e["vocab"]! >= at;
            if (fire)
            {
                var body = request(events);
                body["seq"] = ++seq;
                File.WriteAllText(Path.Combine(run, TokenizerGenerator.ControlFile), body.ToJsonString());
                next++;
            }
        }, model);
        Assert.Equal(script.Count, next);
        return events;
    }

    private static JsonObject Answer(List<JsonObject> events, int seq) =>
        events.Single(e => (string?)e["event"] == "control" && (int?)e["seq"] == seq);

    private static string[] Applied(JsonObject answer) => answer["applied"]!.AsArray().Select(x => (string)x!).ToArray();

    [Fact]
    public void Control_EveryField()
    {
        var data = Corpus();
        string run = Path.Combine(_dir, "control");
        Directory.CreateDirectory(run);
        string banned = "";
        var script = new List<(int, Func<List<JsonObject>, JsonObject>)>
        {
            (350, _ => new JsonObject
            {
                ["level"] = "subwords", ["max_token_bytes"] = 6, ["max_word_bytes"] = 20, ["max_words"] = 2, ["min_count"] = 3,
                ["split"] = "none", ["system_tokens"] = new JsonArray(), ["bogus"] = 1,
            }),
            (420, _ => new JsonObject { ["pause"] = true }),
            (-1, _ => new JsonObject { ["pause"] = false }),
            (480, _ => new JsonObject { ["rollback"] = 430 }),
            (440, ev =>
            {
                var point = ev.Last(e => (string?)e["event"] == "point");
                banned = point["newest"]!.AsArray().Select(x => (string)x!).First(s => !s.Contains('\uFFFD') && Encoding.UTF8.GetByteCount(s) > 1);
                return new JsonObject { ["ban"] = new JsonArray(banned), ["pin"] = new JsonArray("zqxjv", "日本語 tokenizer") };
            }),
            (470, _ => new JsonObject
            {
                ["support"] = 5, ["max_embedding_share"] = 0.2, ["train_tokens"] = 100000, ["patience"] = 300, ["max_vocab"] = 5000,
                ["level"] = "words", ["max_token_bytes"] = 16,
            }),
            (480, _ => new JsonObject { ["snapshot"] = true }),
            (520, _ => new JsonObject { ["vocab"] = 500 }),
        };
        var events = Scripted(new TokenizerSpec { Vocab = 900, ReportEvery = 10 }, data, run, SmallModel(), script, out var result);

        var a1 = Answer(events, 1);
        Assert.Equal(["level", "max_token_bytes", "max_word_bytes", "max_words", "min_count"], Applied(a1));
        Assert.Contains("read again", (string)a1["refused"]!["split"]!);
        Assert.Contains("read again", (string)a1["refused"]!["system_tokens"]!);
        Assert.Equal("unknown field", (string)a1["refused"]!["bogus"]!);

        Assert.Equal(["pause"], Applied(Answer(events, 2)));
        Assert.Contains(events, e => (string?)e["event"] == "paused");
        Assert.Equal(["pause"], Applied(Answer(events, 3)));
        Assert.Contains(events, e => (string?)e["event"] == "resumed");

        var a4 = Answer(events, 4);
        Assert.Equal(430, (int)a4["truncated_to"]!);

        var a5 = Answer(events, 5);
        Assert.Equal(["ban", "pin"], Applied(a5));
        // A pin across two pieces of the split is refused below the phrases level: the encoder would never reach it.
        Assert.Contains("日本語 tokenizer", (string)a5["refused"]!["pin"]!);
        Assert.DoesNotContain("zqxjv", (string)a5["refused"]!["pin"]!);

        var a6 = Answer(events, 6);
        Assert.Equal(7, Applied(a6).Length);

        Assert.Equal(["snapshot"], Applied(Answer(events, 7)));
        Assert.Contains(events, e => (string?)e["event"] == "snapshot");

        var a8 = Answer(events, 8);
        Assert.Equal(500, (int)a8["truncated_to"]!);
        Assert.Equal(500, result.Vocab);
        Assert.Equal("target", result.StoppedBecause);

        // The effects: merges made under the subwords limit are at most 6 bytes; the pins are tokens,
        // the banned token is not; the spec on disk says what was last set.
        var t = result.Builder.Trainer;
        var tokenizer = Load(run);
        var pinned = tokenizer.EncodeToIds("zqxjv");
        Assert.True(pinned.Count == 1, string.Join(" | ", pinned.Select(id => $"{id}:{t.Repr(id)}")));
        Assert.Null(t.IdOfRepr(ByteLevel.EncodeWord(banned)));
        var saved = TokenizerSpec.Load(Path.Combine(run, TokenizerSpec.FileName));
        Assert.Equal(500, saved.Vocab);
        Assert.Equal(5000, saved.MaxVocab);
        Assert.Equal(5, saved.Support);
        Assert.Contains(banned, saved.Ban);
        Assert.Equal(TokenizerLevel.Words, saved.Level);
        Assert.Equal(result.Tokens, EncodedTokens(tokenizer, data, saved));
    }

    [Fact]
    public void Control_StopHere_StopBest_AndAuto()
    {
        var data = Corpus();
        // stop here: finishes at the size it is at.
        int stoppedAt = 0;
        var here = Scripted(new TokenizerSpec { Vocab = 1500, ReportEvery = 10 }, data, Path.Combine(_dir, "here"), SmallModel(),
            [(400, ev => { stoppedAt = (int)ev.Last()["vocab"]!; return new JsonObject { ["stop"] = "here" }; })], out var r1);
        Assert.Equal("stopped", r1.StoppedBecause);
        Assert.Equal(stoppedAt, r1.Vocab);

        // stop best: finishes at the best size so far, which never exceeds where it was.
        var best = Scripted(new TokenizerSpec { Vocab = 1500, ReportEvery = 10, Support = 1, Patience = 100000 }, data,
            Path.Combine(_dir, "best"), SmallModel(), [(700, _ => new JsonObject { ["stop"] = "best" })], out var r2);
        Assert.Equal("stopped", r2.StoppedBecause);
        var lastPoint = best.Last(e => (string?)e["event"] == "point" && (int)e["vocab"]! >= 700);
        Assert.True(r2.Vocab <= (int)lastPoint["vocab"]!);

        // vocab auto: a fixed target turned into the sweet spot.
        var auto = Scripted(new TokenizerSpec { Vocab = 100000, ReportEvery = 10 }, data, Path.Combine(_dir, "auto"), SmallModel(),
            [(300, _ => new JsonObject { ["vocab"] = "auto" })], out var r3);
        Assert.Equal(["vocab"], Applied(Answer(auto, 1)));
        Assert.Equal("sweet_spot", r3.StoppedBecause);
        Assert.Contains(auto, e => (string?)e["event"] == "sweet_spot");

        // Refusals: a size below the minimum, stop of an unknown kind, auto without a model.
        var refused = Scripted(new TokenizerSpec { Vocab = 600, ReportEvery = 10 }, data, Path.Combine(_dir, "refused"), null,
            [(350, _ => new JsonObject { ["vocab"] = 10, ["stop"] = "never", ["rollback"] = 99999 }),
             (360, _ => new JsonObject { ["vocab"] = "auto", ["normalizer"] = "none" })], out _);
        var a = Answer(refused, 1);
        Assert.Empty(Applied(a));
        Assert.NotNull(a["refused"]!["vocab"]);
        Assert.NotNull(a["refused"]!["stop"]);
        Assert.NotNull(a["refused"]!["rollback"]);
        var b = Answer(refused, 2);
        Assert.Contains("model", (string)b["refused"]!["vocab"]!);
        Assert.Contains("read again", (string)b["refused"]!["normalizer"]!);
    }

    [Fact]
    public void Log_PointsCarryTheContractFields()
    {
        var data = Corpus(300);
        string run = Path.Combine(_dir, "log");
        Generate(new TokenizerSpec { Vocab = 600, ReportEvery = 50 }, data, run, model: SmallModel());
        var lines = File.ReadAllLines(Path.Combine(run, TokenizerGenerator.LogFile)).Select(l => JsonNode.Parse(l)!.AsObject()).ToList();
        Assert.Equal("start", (string)lines[0]["event"]!);
        Assert.Equal("done", (string)lines[^1]["event"]!);
        foreach (var key in new[] { "spec", "corpus", "model", "resumed_from" })
        {
            Assert.True(lines[0].ContainsKey(key), key);
        }
        foreach (var key in new[] { "files", "bytes", "pieces", "distinct_pieces", "hash" })
        {
            Assert.True(lines[0]["corpus"]!.AsObject().ContainsKey(key), key);
        }
        var point = lines.Last(l => (string?)l["event"] == "point");
        foreach (var key in new[]
                 {
                     "vocab", "merges", "tokens", "bytes_per_token", "cost", "cost_relative", "params", "embedding_params",
                     "embedding_share", "model_bytes", "train_bytes", "last_count", "support_ok", "entropy_bits_per_byte",
                     "word_coverage", "longest_token_bytes", "newest", "merges_per_second", "eta_seconds", "best",
                 })
        {
            Assert.True(point.ContainsKey(key), key);
        }
        Assert.All(lines, l => Assert.True(DateTime.TryParse((string?)l["time"], out _)));
        var done = lines[^1];
        foreach (var key in new[] { "vocab", "tokens", "bytes_per_token", "params", "embedding_share", "seconds", "files", "stopped_because" })
        {
            Assert.True(done.ContainsKey(key), key);
        }
        Assert.True(File.Exists(Path.Combine(run, TokenizerGenerator.StateFile)));
        var (merges, _, _) = TokenizerGenerator.ReadState(Path.Combine(run, TokenizerGenerator.StateFile));
        Assert.Equal(600 - (SystemTokens.Defaults().Count + 16 + 256), merges.Count);
    }

    // ── the sweet spot ──

    [Fact]
    public void SweetSpot_MatchesABruteForceEvaluationOfTheCost()
    {
        var data = Corpus(250);
        var model = new TokenizerModelFacts(null, 64, true, 60_000, 60_000, 1024);
        var spec = new TokenizerSpec { Vocab = null, Support = 1, MaxEmbeddingShare = 0.95, Patience = 1_000_000, MinCount = 2 };
        var result = Generate(spec, data, Path.Combine(_dir, "sweet"), model: model);
        var spot = result.SweetSpot!;
        Assert.Equal("cost", spot.BoundBy);

        // Brute force: every size, encoded by HfTokenizer, C(V) = N/B·(A + V·h).
        var full = TokenizerBuilder.Open(new TokenizerSpec { Vocab = 100000 }, data, null);
        while (full.Trainer.Step() is not null)
        {
        }
        long bytes = full.Trainer.Bytes;
        int bestVocab = 0;
        double bestCost = double.PositiveInfinity;
        var docs = TokenizerCorpus.Documents(data, null, spec.HardSplitters).ToList();
        for (int vocab = full.Trainer.BaseVocab; vocab <= full.Trainer.Vocab; vocab++)
        {
            var json = TokenizerFiles.TokenizerJson(full.Spec, full.Layout, full.Trainer.MergeReprs(vocab - full.Trainer.BaseVocab), false);
            var tokenizer = HfTokenizer.FromTokenizerJson(Encoding.UTF8.GetBytes(json.ToJsonString()));
            long tokens = docs.Sum(d => (long)tokenizer.EncodeToIds(d).Count);
            double cost = (double)tokens / bytes * (model.ActiveBodyParams + (double)vocab * model.Hidden);
            if (cost < bestCost)
            {
                bestCost = cost;
                bestVocab = vocab;
            }
        }
        Assert.True(bestVocab > full.Trainer.BaseVocab && bestVocab < full.Trainer.Vocab, $"the brute-force minimum {bestVocab} is at an end of the curve");
        Assert.Equal(bestVocab, spot.Vocab);
        Assert.Equal(bestVocab, result.Vocab);
        Assert.Equal(bestCost, spot.Cost!.Value, 6);
    }

    [Fact]
    public void SweetSpot_BoundBySupportAndShare()
    {
        var data = Corpus(400);
        var model = SmallModel();
        var bySupport = Generate(new TokenizerSpec { Vocab = null, Support = 200 }, data, null, model: model);
        Assert.Equal("support", bySupport.SweetSpot!.BoundBy);
        // Every merge kept has at least the support; the next one did not.
        Assert.All(bySupport.Builder.Trainer.Merges, m => Assert.True(m.Count >= 200));

        var est = new TokenizerEstimator(model, 279, 1, 1) { MaxEmbeddingShare = 0.05 };
        int share = est.ShareVocab!.Value;
        var byShare = Generate(new TokenizerSpec { Vocab = null, Support = 1, MaxEmbeddingShare = 0.05, Patience = 1_000_000 }, data, null, model: model);
        Assert.Equal("share", byShare.SweetSpot!.BoundBy);
        Assert.Equal(share, byShare.Vocab);
        Assert.True(est.EmbeddingShare(share) <= 0.05 && est.EmbeddingShare(share + 1) > 0.05);
    }
}
