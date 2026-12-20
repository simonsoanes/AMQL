using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Hf.TokenizerBuild;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A tokenizer put into a trained container (<see cref="TokenizerRemap"/>, docs/tokenizer-generator.md, "Changing the
/// tokenizer of a trained model"): kept rows byte for byte, new rows as the stated init, the graph, index and configs
/// consistent and the container planning and running, the logits of kept tokens unchanged after a grow, restore, and
/// every refusal made before anything is written. Tiny create-model containers on the CPU backend.
/// </summary>
public sealed class TokenizerRemapTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-remap-" + Guid.NewGuid().ToString("N")[..8]);

    public TokenizerRemapTests() => Directory.CreateDirectory(_dir);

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

    // ── fixtures ──

    private static readonly string[] Words =
    [
        "the", "of", "and", "to", "a", "in", "is", "that", "for", "it", "as", "with", "was", "on", "be", "by", "this",
        "tokenizer", "token", "tokens", "model", "models", "train", "training", "merge", "merges", "vocabulary",
        "embedding", "layer", "layers", "byte", "bytes", "piece", "pieces", "phrase", "word", "words", "café", "über",
    ];

    private static readonly string[] Syllables = ["ka", "ri", "to", "men", "sa", "lo", "ve", "dra", "qu", "in", "or", "ble", "st", "an", "el", "zu"];

    /// <summary>The words above, then 400 made-up words of two to four syllables.</summary>
    private static readonly string[] Lexicon = Words.Concat(Enumerable.Range(0, 400).Select(i =>
    {
        var r = new Random(1000 + i);
        return string.Concat(Enumerable.Range(0, 2 + r.Next(3)).Select(_ => Syllables[r.Next(Syllables.Length)]));
    })).ToArray();

    internal static string Corpus(string dir, int lines = 700, int seed = 7)
    {
        var rng = new Random(seed);
        var sb = new StringBuilder();
        for (int l = 0; l < lines; l++)
        {
            int n = 4 + rng.Next(10);
            for (int i = 0; i < n; i++)
            {
                if (i > 0) sb.Append(' ');
                sb.Append(Lexicon[(int)Math.Floor(Math.Pow(rng.NextDouble(), 2.2) * Lexicon.Length)]);
                if (rng.Next(25) == 0) sb.Append(rng.Next(1000));
            }
            sb.Append(".\n");
        }
        string path = Path.Combine(dir, $"corpus-{seed}.txt");
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        return path;
    }

    internal static string Tokenizer(string dir, string name, IReadOnlyList<string> data, int vocab, Action<TokenizerSpec>? edit = null)
    {
        var spec = new TokenizerSpec { Vocab = vocab };
        edit?.Invoke(spec);
        string run = Path.Combine(dir, name);
        TokenizerGenerator.Run(spec, data, null, new TokenizerRunOptions { RunDir = run, ControlSeconds = 0 });
        return run;
    }

    internal static string Grown(string dir, string name, string from, IReadOnlyList<string> data, int vocab)
    {
        var builder = TokenizerBuilder.FromTokenizer(from, data, null);
        builder.Spec.Vocab = vocab;
        string run = Path.Combine(dir, name);
        TokenizerGenerator.Run(builder, new TokenizerRunOptions { RunDir = run, ControlSeconds = 0 });
        return run;
    }

    /// <summary>A create-model container with <paramref name="tokenizer"/>'s files and vocabulary (as create-model --tokenizer).</summary>
    internal static string Container(string dir, string name, string tokenizer, bool tied)
    {
        int vocab = TokenizerDiff.Keys(Path.Combine(tokenizer, "tokenizer.json")).Keys.Max() + 1;
        string c = Path.Combine(dir, name);
        ModelInitializer.Create(new ModelSpec("remap-test", "test", HiddenSize: 32, NumLayers: 2, NumQHeads: 2, NumKvHeads: 1, HeadDim: 16,
            IntermediateSize: 48, VocabSize: vocab, ContextLength: 64, NormEps: 1e-5, TieEmbeddings: tied,
            LayerTypes: ["full_attention", "full_attention"]), c);
        foreach (string f in TokenizerRemap.TokenizerFiles.Append("generation_config.json"))
        {
            if (File.Exists(Path.Combine(tokenizer, f))) File.Copy(Path.Combine(tokenizer, f), Path.Combine(c, f));
        }
        return c;
    }

    /// <summary>The f32 values of the embedding and the head (one entry when tied), and the model's vocabulary.</summary>
    private static (Dictionary<string, float[]> Weights, int Vocab, int Hidden) Load(string container, out List<string> keys)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        keys = RowUpdateMask.TokenWeightKeys(plan).ToList();
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16);
        var weights = keys.ToDictionary(k => k, k => model.Parameters.Find(k)!.Value.ToArray());
        return (weights, plan.Embedding!.VocabSize, plan.Embedding.HiddenSize);
    }

    private static float[] Logits(string container, int[] ids)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16);
        return model.Logits(new TokenBatch { Ids = ids, Targets = ids, Batch = 1, Seq = ids.Length });
    }

    private static Dictionary<string, string> Snapshot(string dir) =>
        Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories).ToDictionary(
            f => Path.GetRelativePath(dir, f).Replace('\\', '/'),
            f => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(f))));

    // ── the re-map ──

    [Theory]
    [InlineData(true, "mean")]
    [InlineData(false, "mean")]
    [InlineData(true, "first")]
    [InlineData(false, "last")]
    public void A_Grow_Keeps_Kept_Rows_Byte_For_Byte_And_Starts_New_Rows_From_Their_Pieces(bool tied, string init)
    {
        var data = new[] { Corpus(_dir) };
        string small = Tokenizer(_dir, "tok600", data, 600);
        string big = Grown(_dir, "tok800", small, data, 800);
        string c = Container(_dir, "c", small, tied);
        string grown = Path.Combine(_dir, "grown");
        var plan = TokenizerRemap.Plan(c, big, new TokenizerRemapOptions { OutDir = grown, Init = init });
        Assert.Equal(800, plan.NewSize);
        Assert.Equal(800, plan.Rows);
        Assert.Equal(200, plan.NewIds.Count);
        Assert.Equal(0, plan.Dropped);
        plan.Write();

        var (before, oldVocab, hidden) = Load(c, out var keys);
        var (after, newVocab, _) = Load(grown, out var keysAfter);
        Assert.Equal(600, oldVocab);
        Assert.Equal(800, newVocab);
        Assert.Equal(keys, keysAfter);
        Assert.Equal(tied ? 1 : 2, keys.Count);
        foreach (string k in keys)
        {
            var o = before[k];
            var n = after[k];
            Assert.Equal(800 * hidden, n.Length);
            int fromPieces = 0;
            for (int r = 0; r < 800; r++)
            {
                var row = n.AsSpan(r * hidden, hidden);
                if (plan.Source[r] >= 0)
                {
                    Assert.True(row.SequenceEqual(o.AsSpan(plan.Source[r] * hidden, hidden)), $"{k} row {r}: not the old row {plan.Source[r]}");
                    continue;
                }
                Assert.Contains(r, plan.NewIds);
                var parts = plan.Constituents[r];
                var use = init switch { "first" => parts[..1], "last" => parts[^1..], _ => parts };
                var expect = new float[hidden];
                foreach (int p in use)
                {
                    for (int j = 0; j < hidden; j++) expect[j] += o[p * hidden + j];
                }
                for (int j = 0; j < hidden; j++) expect[j] /= use.Length;
                Assert.Equal(expect, row.ToArray());
                fromPieces++;
            }
            Assert.Equal(200, fromPieces);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void After_A_Grow_The_Logits_Of_Kept_Tokens_Are_Unchanged(bool tied)
    {
        var data = new[] { Corpus(_dir) };
        string small = Tokenizer(_dir, "tok600", data, 600);
        string big = Grown(_dir, "tok800", small, data, 800);
        string c = Container(_dir, "c", small, tied);
        string grown = Path.Combine(_dir, "grown");
        var plan = TokenizerRemap.Plan(c, big, new TokenizerRemapOptions { OutDir = grown });
        plan.Write();
        // Text of kept tokens only: encoded with the old tokenizer, every id kept at the same id.
        var ids = HfTokenizer.FromTokenizerFile(Path.Combine(small, "tokenizer.json")).EncodeToIds("the tokenizer of the model was a merge of words").ToArray();
        Assert.All(ids, i => Assert.Equal(i, plan.Source[i]));
        var o = Logits(c, ids);
        var n = Logits(grown, ids);
        Assert.Equal(ids.Length * 600, o.Length);
        Assert.Equal(ids.Length * 800, n.Length);
        double worst = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            for (int v = 0; v < 600; v++)
            {
                worst = Math.Max(worst, Math.Abs(o[t * 600 + v] - n[t * 800 + plan.Source.AsSpan().IndexOf(v)]));
            }
        }
        Assert.True(worst <= 1e-5, $"max |Δlogit| {worst}");
    }

    [Fact]
    public void The_Graph_Index_And_Configs_Agree_And_The_Container_Trains()
    {
        var data = new[] { Corpus(_dir) };
        string small = Tokenizer(_dir, "tok600", data, 600);
        // Other system tokens: the image group takes three reserved slots.
        string other = Tokenizer(_dir, "tok700", data, 700, s => s.SystemTokens = SystemTokens.ForGroups([.. SystemTokens.DefaultGroups, "vision"]));
        string c = Container(_dir, "c", small, tied: false);
        File.WriteAllText(Path.Combine(c, "config.json"), new JsonObject { ["vocab_size"] = 600, ["text_config"] = new JsonObject { ["vocab_size"] = 600 } }.ToJsonString());
        var oldKeys = TokenizerDiff.Keys(Path.Combine(small, "tokenizer.json"));
        int imEnd = oldKeys.First(kv => kv.Value == "added:<|im_end|>").Key;
        File.WriteAllText(Path.Combine(c, "generation_config.json"), new JsonObject { ["eos_token_id"] = imEnd }.ToJsonString());
        string outDir = Path.Combine(_dir, "out");
        var plan = TokenizerRemap.Plan(c, other, new TokenizerRemapOptions { OutDir = outDir, Data = data });
        var report = plan.Write();

        // The graph's head, the index's sizes and hashes.
        var graph = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "system_graph.json")))!;
        var head = graph["components"]!.AsArray().First(x => (string?)x!["role"] == "primary_text")!["execution"]!["head"]!;
        Assert.Equal(plan.NewSize, (int)head["vocab_size"]!);
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "index.json")))!["representations"]!.AsObject();
        foreach (var (_, rep) in index)
        {
            string seg = Path.Combine(outDir, (string)rep!["segment"]!);
            Assert.Equal(((string)rep["segment_sha256"]!).ToUpperInvariant(), Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(seg))));
        }
        using (var opened = Vindex3Container.Open(outDir))
        using (var store = opened.CreateOperandStore())
        {
            var p = Planner.Plan(opened, "target", store);
            Assert.Equal(plan.NewSize, p.Embedding!.VocabSize);
            Assert.Equal(plan.NewSize, p.Output!.VocabSize);
        }
        // Configs: vocab_size, and ids by token text.
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "config.json")))!;
        Assert.Equal(plan.NewSize, (int)config["vocab_size"]!);
        Assert.Equal(plan.NewSize, (int)config["text_config"]!["vocab_size"]!);
        var newKeys = TokenizerDiff.Keys(Path.Combine(outDir, "tokenizer.json"));
        int eos = (int)JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, "generation_config.json")))!["eos_token_id"]!;
        Assert.Equal("added:<|im_end|>", newKeys[eos]);
        Assert.Equal(File.ReadAllBytes(Path.Combine(other, "tokenizer.json")), File.ReadAllBytes(Path.Combine(outDir, "tokenizer.json")));
        // The report.
        var saved = JsonNode.Parse(File.ReadAllText(Path.Combine(outDir, TokenizerRemap.ReportFile)))!;
        Assert.Equal(600, (int)saved["old_size"]!);
        Assert.Equal(plan.NewSize, (int)saved["new_size"]!);
        Assert.Equal(plan.NewIds.Count, saved["new_ids"]!.AsArray().Count);
        Assert.Contains(saved["new_system_tokens"]!.AsArray(), t => (string?)t!["text"] == "<|image|>");
        Assert.NotNull(saved["data"]?["tokens_per_byte_after"]);
        Assert.NotEmpty(saved["recommended"]!.AsArray());
        Assert.Equal(report.ToJsonString(), saved.ToJsonString());
        // The source container is untouched.
        Assert.False(File.Exists(Path.Combine(c, TokenizerRemap.ReportFile)));

        // It trains: one step's loss is finite with the new rows.
        using var c2 = Vindex3Container.Open(outDir);
        using var s2 = c2.CreateOperandStore();
        using var model = new TrainableModel(Planner.Plan(c2, "target", s2), s2, new CpuBackend(2), new TrainSelection(), 16);
        var ids = HfTokenizer.FromTokenizerFile(Path.Combine(outDir, "tokenizer.json")).EncodeToIds("<|image|> the model of words").ToArray();
        model.Parameters.ZeroGrads();
        double loss = model.Step(new TokenBatch { Ids = ids[..^1], Targets = ids[1..], Batch = 1, Seq = ids.Length - 1 }, 1f / (ids.Length - 1), backward: true);
        Assert.True(double.IsFinite(loss) && loss > 0);
    }

    [Fact]
    public void A_Shrink_Drops_Rows_And_Keep_Removed_Keeps_Them_Past_The_New_Tokens()
    {
        var data = new[] { Corpus(_dir) };
        string big = Tokenizer(_dir, "tok800", data, 800);
        string small = Tokenizer(_dir, "tok600", data, 600);
        string c = Container(_dir, "c", big, tied: true);
        var drop = TokenizerRemap.Plan(c, small, new TokenizerRemapOptions { OutDir = Path.Combine(_dir, "drop") });
        Assert.Equal(600, drop.Rows);
        Assert.Equal(200, drop.Dropped);
        Assert.Empty(drop.NewIds);
        var keep = TokenizerRemap.Plan(c, small, new TokenizerRemapOptions { OutDir = Path.Combine(_dir, "keep"), KeepRemoved = true });
        Assert.Equal(800, keep.Rows);
        Assert.Equal(0, keep.Dropped);
        keep.Write();
        var (before, _, hidden) = Load(c, out var k);
        var (after, vocab, _) = Load(Path.Combine(_dir, "keep"), out _);
        Assert.Equal(800, vocab);
        foreach (var m in keep.KeptRemoved)
        {
            Assert.True(after[k[0]].AsSpan(m.NewId * hidden, hidden).SequenceEqual(before[k[0]].AsSpan(m.OldId * hidden, hidden)));
        }
    }

    [Fact]
    public void In_Place_Then_Restore_Gives_Back_The_Container_File_For_File()
    {
        var data = new[] { Corpus(_dir) };
        string small = Tokenizer(_dir, "tok600", data, 600);
        string big = Grown(_dir, "tok800", small, data, 800);
        string c = Container(_dir, "c", small, tied: false);
        var original = Snapshot(c);
        TokenizerRemap.Plan(c, big, new TokenizerRemapOptions { InPlace = true }).Write();
        Assert.Equal(800, Load(c, out _).Vocab);
        Assert.True(Directory.Exists(Path.Combine(c, TokenizerRemap.UndoDir)));

        // A file written by the apply that changed since is not overwritten without force.
        string tok = Path.Combine(c, "tokenizer.json");
        byte[] written = File.ReadAllBytes(tok);
        File.AppendAllText(tok, " ");
        Assert.Throws<MergeException>(() => TokenizerRemap.Restore(c, null, force: false));
        File.WriteAllBytes(tok, written);

        TokenizerRemap.Restore(c, null, force: false);
        Assert.Equal(original, Snapshot(c));
        Assert.Equal(600, Load(c, out _).Vocab);
    }

    [Fact]
    public void Fresh_Initialises_The_Embedding_At_The_New_Size()
    {
        var data = new[] { Corpus(_dir) };
        string tok = Tokenizer(_dir, "tok", data, 500);
        string c = Path.Combine(_dir, "c");
        ModelInitializer.Create(new ModelSpec("remap-test", "test", 32, 2, 2, 1, 16, 48, 100, 64, 1e-5, true, ["full_attention", "full_attention"]), c);
        var plan = TokenizerRemap.Plan(c, tok, new TokenizerRemapOptions { InPlace = true, Fresh = true });
        Assert.Equal(500, plan.Rows);
        plan.Write();
        var (w, vocab, hidden) = Load(c, out var k);
        Assert.Equal(500, vocab);
        float scale = MathF.Sqrt(6f / (500 + hidden));
        Assert.All(w[k[0]], x => Assert.InRange(x, -scale, scale));
        Assert.True(w[k[0]].Count(x => x != 0) > w[k[0]].Length * 0.99);
    }

    // ── refusals: each made before anything is written ──

    public enum Refusal { NoOldTokenizer, OutNotEmpty, NgramEmbedding, Drafter, SecondComponent, Fp8Embedding, HeldOpen, NotATokenizer }

    [Theory]
    [InlineData(Refusal.NoOldTokenizer, "--fresh")]
    [InlineData(Refusal.OutNotEmpty, "not empty")]
    [InlineData(Refusal.NgramEmbedding, "n-gram")]
    [InlineData(Refusal.Drafter, "--drop-dependents")]
    [InlineData(Refusal.SecondComponent, "second component")]
    [InlineData(Refusal.Fp8Embedding, "widen it first")]
    [InlineData(Refusal.HeldOpen, "cannot be written")]
    [InlineData(Refusal.NotATokenizer, "no tokenizer.json")]
    public void A_Refusal_Writes_Nothing(Refusal refusal, string says)
    {
        var data = new[] { Corpus(_dir) };
        string small = Tokenizer(_dir, "tok600", data, 600);
        string big = Grown(_dir, "tok800", small, data, 800);
        string c = Container(_dir, "c", small, tied: false);
        string? outDir = null;
        string tokDir = big;
        FileStream? held = null;
        string graphPath = Path.Combine(c, "system_graph.json");
        var graph = JsonNode.Parse(File.ReadAllText(graphPath))!.AsObject();
        var primary = graph["components"]!.AsArray().First(x => (string?)x!["role"] == "primary_text")!;
        switch (refusal)
        {
            case Refusal.NoOldTokenizer:
                File.Delete(Path.Combine(c, "tokenizer.json"));
                break;
            case Refusal.OutNotEmpty:
                outDir = Path.Combine(_dir, "busy");
                Directory.CreateDirectory(outDir);
                File.WriteAllText(Path.Combine(outDir, "x"), "x");
                break;
            case Refusal.NgramEmbedding:
                primary["execution"]!["ngram_embedding"] = new JsonObject { ["buckets"] = 1024 };
                break;
            case Refusal.Drafter:
            case Refusal.SecondComponent:
                graph["components"]!.AsArray().Add(new JsonObject
                {
                    ["id"] = "extra", ["role"] = refusal == Refusal.Drafter ? "drafter" : "primary_vision",
                    ["execution"] = new JsonObject { ["head"] = new JsonObject { ["vocab_size"] = 600 } },
                });
                break;
            case Refusal.Fp8Embedding:
            {
                var index = JsonNode.Parse(File.ReadAllText(Path.Combine(c, "index.json")))!["representations"]!.AsObject();
                var rep = index.First(r => ((string)r.Value!["object"]!).EndsWith("embedding", StringComparison.Ordinal));
                string seg = Path.Combine(c, (string)rep.Value!["segment"]!);
                string name;
                using (var f = SegmentFile.Open(seg)) name = f.Header.Tensors[0].Name;
                SegmentWriter.Write(seg, rep.Key, [new NamedTensorData { Name = name, Dtype = Dtype.F8_E4M3, Shape = [600, 32], Data = new byte[600 * 32] }]);
                break;
            }
            case Refusal.HeldOpen:
                held = new FileStream(Path.Combine(c, "index.json"), FileMode.Open, FileAccess.Read, FileShare.Read);
                break;
            case Refusal.NotATokenizer:
                tokDir = Path.Combine(_dir, "empty");
                Directory.CreateDirectory(tokDir);
                break;
        }
        File.WriteAllText(graphPath, graph.ToJsonString());
        var before = Snapshot(_dir);
        try
        {
            var e = Assert.Throws<MergeException>(() =>
                TokenizerRemap.Plan(c, tokDir, new TokenizerRemapOptions { OutDir = outDir, InPlace = outDir is null }).Write());
            Assert.True(e.Message.Contains(says, StringComparison.Ordinal), e.Message);
        }
        finally
        {
            held?.Dispose();
        }
        Assert.Equal(before, Snapshot(_dir));
    }
}
