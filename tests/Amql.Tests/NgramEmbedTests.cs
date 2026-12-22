using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A hashed n-gram embedding added to a model that has none (<see cref="NgramEmbed"/>, docs/ngram-embedding.md):
/// the planner binds it on a plain residual (one stream), a zero value projection leaves every logit as it was,
/// the inference runtime, the training model and the device engine compute the same embedding once it is not
/// zero, its gradient matches central differences, a changed tokenizer is refused and removing it restores the
/// container. Tiny create-model containers; the device checks skip without CUDA.
/// </summary>
[Collection("gpu")]
public sealed class NgramEmbedTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-ngemb-" + Guid.NewGuid().ToString("N")[..8]);
    private readonly ITestOutputHelper _output;

    public NgramEmbedTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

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

    private (string Container, string Corpus) Model(string name)
    {
        string corpus = TokenizerRemapTests.Corpus(_dir);
        string tok = Path.Combine(_dir, "tok600");
        if (!Directory.Exists(tok))
        {
            TokenizerRemapTests.Tokenizer(_dir, "tok600", [corpus], 600);
        }
        return (TokenizerRemapTests.Container(_dir, name, tok, tied: false), corpus);
    }

    private static NgramEmbedOptions Options(string corpus, float valueInit = 0f) => new()
    {
        Data = [corpus], Layer = 1, NgramSize = 3, HeadsPerNgram = 2, EmbedDim = 32, ConvKernel = 3,
        RowsPerHead = 1000, Eos = "0", ValueInit = valueInit,
    };

    private static int[] Ids(string container, int count)
    {
        var tok = Amql.Hf.HfTokenizer.FromTokenizerFile(Path.Combine(container, "tokenizer.json"));
        var ids = tok.EncodeToIds("the model and the tokenizer of the training layer was a merge of bytes. the word is a piece").ToArray();
        return Enumerable.Range(0, count).Select(i => ids[i % ids.Length]).ToArray();
    }

    private static float[] TrainLogits(string container, int[] ids)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 64);
        return model.Logits(new TokenBatch { Ids = ids, Targets = ids, Batch = 1, Seq = ids.Length });
    }

    /// <summary>The inference runtime's logits for each prompt prefix, the last row of a prefill then steps.</summary>
    private static List<float[]> RuntimeLogits(string container, int[] ids, int prompt, bool gpu)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var session = gpu ? new DecodeSession(plan, store) { ExactGpuPrefill = true } : new DecodeSession(plan, store) { AllowGpuEngine = false };
        var outs = new List<float[]> { session.Prefill(ids[..prompt]).FirstRow().ToArray() };
        Assert.Equal(gpu ? "gpu" : "cpu", session.Backend);
        for (int t = prompt; t < ids.Length; t++)
        {
            outs.Add(session.Step(ids[t]).FirstRow().ToArray());
        }
        return outs;
    }

    private static void AssertClose(float[] a, float[] b, string where, double tol)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(Math.Abs(a[i] - b[i]) <= tol + tol * Math.Abs(b[i]), $"{where}, logit {i}: {a[i]} vs {b[i]}");
        }
    }

    [Fact]
    public void A_Built_Embedding_Is_Planned_On_A_Plain_Residual_And_Changes_Nothing_Until_Trained()
    {
        var (c, corpus) = Model("c");
        var ids = Ids(c, 24);
        var before = TrainLogits(c, ids);
        var cpuBefore = RuntimeLogits(c, ids, 10, gpu: false);

        var report = NgramEmbed.Build(c, Options(corpus));
        Assert.Equal(4, report.Heads);
        Assert.True(report.Distinct[0] > 100 && report.Distinct[1] > report.Distinct[0], string.Join(",", report.Distinct));
        Assert.All(report.RowsFilled, f => Assert.InRange(f, 0.01, 1.0));

        using (var container = Vindex3Container.Open(c))
        using (var store = container.CreateOperandStore())
        {
            var plan = Planner.Plan(container, "target", store);
            Assert.Null(plan.Layers[0].Ngram);
            var ng = plan.Layers[1].Ngram!;
            Assert.Equal(1, ng.Streams);
            Assert.Equal("target" + NgramEmbed.ObjectSuffix, ng.KeyProj.ObjectId);
            Assert.Equal(plan.HiddenSize, ng.Width);
            Assert.Empty(TrainableModel.Unsupported(plan));
        }
        // A zero value projection adds exact zeros: the logits are bit for bit those before.
        Assert.Equal(before, TrainLogits(c, ids));
        var cpuAfter = RuntimeLogits(c, ids, 10, gpu: false);
        for (int i = 0; i < cpuBefore.Count; i++)
        {
            Assert.Equal(cpuBefore[i], cpuAfter[i]);
        }
    }

    [Fact]
    public void The_Runtime_The_Training_Model_And_The_Device_Compute_The_Same_Embedding()
    {
        var (c, corpus) = Model("c");
        var ids = Ids(c, 30);
        var without = RuntimeLogits(c, ids, 12, gpu: false);
        NgramEmbed.Build(c, Options(corpus, valueInit: 1f));
        var cpu = RuntimeLogits(c, ids, 12, gpu: false);
        // It does something: the logits move.
        double moved = cpu.Zip(without).Max(p => p.First.Zip(p.Second).Max(q => Math.Abs(q.First - q.Second)));
        Assert.True(moved > 1e-3, $"the embedding moved no logit ({moved:G3})");

        // The training model over the whole sequence, against the runtime's prefill then steps.
        var train = TrainLogits(c, ids);
        int vocab = cpu[0].Length;
        for (int k = 0; k < cpu.Count; k++)
        {
            int t = 11 + k;
            AssertClose(train.AsSpan(t * vocab, vocab).ToArray(), cpu[k], $"training vs runtime, position {t}", 2e-4);
        }

        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            _output.WriteLine("no CUDA: the device checks skipped");
            return;
        }
        var gpu = RuntimeLogits(c, ids, 12, gpu: true);
        _output.WriteLine($"device: worst logit difference {gpu.Zip(cpu).Max(p => p.First.Zip(p.Second).Max(q => Math.Abs(q.First - q.Second))):G3}");
        for (int k = 0; k < cpu.Count; k++)
        {
            AssertClose(gpu[k], cpu[k], $"device vs runtime, row {k}", 2e-3);
        }
        // A batch step (one row per sequence, the histories in the batch table) matches stepping alone.
        using var container = Vindex3Container.Open(c);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        var lengths = new[] { 5, 9, 13 };
        var seqs = lengths.Select(_ => engine.NewSequence()).ToList();
        var alone = new List<float[]>();
        for (int s = 0; s < seqs.Count; s++)
        {
            engine.Prefill(seqs[s], ids.Take(lengths[s]).ToArray());
            var single = engine.NewSequence();
            engine.Prefill(single, ids.Take(lengths[s]).ToArray());
            alone.Add(engine.Step(new[] { single }, new[] { ids[lengths[s]] })[0]);
        }
        var batch = engine.Step(seqs, lengths.Select(n => ids[n]).ToArray());
        for (int s = 0; s < seqs.Count; s++)
        {
            AssertClose(batch[s], alone[s], $"batch row {s} vs alone", 1e-4);
        }
    }

    [Fact]
    public void Its_Gradients_Match_Central_Differences()
    {
        var (c, corpus) = Model("c");
        NgramEmbed.Build(c, Options(corpus, valueInit: 1f));
        using var container = Vindex3Container.Open(c);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        var selection = TrainSelection.From([@"\.ple\."], []);
        using var model = new TrainableModel(plan, store, cpu, selection, 64);
        var ids = Ids(c, 18);
        var batch = new TokenBatch { Ids = ids[..^1], Targets = ids[1..], Batch = 1, Seq = ids.Length - 1 };
        float w = 1f / batch.TargetCount;
        model.Parameters.ZeroGrads();
        model.Step(batch, w, backward: true);
        var trainable = model.Parameters.Trainable.ToList();
        Assert.Equal(7, trainable.Count);   // one table shard, two projections, three norms, the conv
        Assert.All(trainable, p => Assert.Contains(".ple.", p.Key));
        int probed = 0;
        var failures = new List<string>();
        foreach (var p in trainable)
        {
            var values = p.Value.ToArray();
            var grad = p.Grad!.ToArray();
            var order = Enumerable.Range(0, grad.Length).OrderByDescending(i => Math.Abs(grad[i])).Take(3);
            foreach (int j in order)
            {
                float keep = values[j];
                double h = Math.Max(1e-3, 1e-3 * Math.Abs(keep));
                values[j] = (float)(keep + h);
                cpu.Upload(p.Value, values);
                double up = model.Step(batch, w, backward: false);
                values[j] = (float)(keep - h);
                cpu.Upload(p.Value, values);
                double down = model.Step(batch, w, backward: false);
                values[j] = keep;
                cpu.Upload(p.Value, values);
                double numeric = (up - down) / (2 * h);
                probed++;
                if (Math.Abs(numeric - grad[j]) > 2e-4 + 3e-2 * Math.Abs(numeric))
                {
                    failures.Add($"{p.Key}[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6}");
                }
            }
        }
        _output.WriteLine($"{probed} probes, {failures.Count} outside tolerance");
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    [Fact]
    public void A_Changed_Tokenizer_Is_Refused_And_Removing_Restores_The_Container()
    {
        var (c, corpus) = Model("c");
        string graph = File.ReadAllText(Path.Combine(c, "system_graph.json"));
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(c, "index.json")))!;
        var segments = Directory.GetFiles(Path.Combine(c, "segments")).Select(Path.GetFileName).Order().ToList();
        NgramEmbed.Build(c, Options(corpus));
        Assert.Throws<MergeException>(() => NgramEmbed.Build(c, Options(corpus)));   // one there already
        NgramEmbed.Build(c, new NgramEmbedOptions
        {
            Data = [corpus], Layer = 0, NgramSize = 2, HeadsPerNgram = 2, EmbedDim = 16, RowsPerHead = 500, Eos = "0", Replace = true,
        });

        string tokFile = Path.Combine(c, "tokenizer.json");
        string tokText = File.ReadAllText(tokFile);
        File.WriteAllText(tokFile, tokText + "\n");
        using (var container = Vindex3Container.Open(c))
        using (var store = container.CreateOperandStore())
        {
            var e = Assert.Throws<ContainerException>(() => Planner.Plan(container, "target", store));
            Assert.Contains("another tokenizer", e.Message);
        }
        File.WriteAllText(tokFile, tokText);

        Assert.Equal("target" + NgramEmbed.ObjectSuffix, NgramEmbed.Remove(c));
        Assert.True(JsonNode.DeepEquals(JsonNode.Parse(graph), JsonNode.Parse(File.ReadAllText(Path.Combine(c, "system_graph.json")))));
        Assert.True(JsonNode.DeepEquals(index, JsonNode.Parse(File.ReadAllText(Path.Combine(c, "index.json")))));
        Assert.Equal(segments, Directory.GetFiles(Path.Combine(c, "segments")).Select(Path.GetFileName).Order().ToList());
        Assert.Throws<MergeException>(() => NgramEmbed.Remove(c));
    }
}

/// <summary>The n-gram embedding through a tokenizer change (<see cref="TokenizerRemap"/>): re-hashed over the
/// data, refused without it, and exact when the tokenizer is the same.</summary>
public sealed class NgramEmbedRemapTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-ngremap-" + Guid.NewGuid().ToString("N")[..8]);

    public NgramEmbedRemapTests() => Directory.CreateDirectory(_dir);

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

    private static float[] Table(string container)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        var ng = plan.Layers.First(l => l.Ngram is not null).Ngram!;
        return ng.Shards.SelectMany(s => store.ResolveWidened(s.ObjectId, s.TensorName).Values).ToArray();
    }

    [Fact]
    public void The_Same_Tokenizer_Re_Hashes_Every_Reached_Row_To_Itself()
    {
        string corpus = TokenizerRemapTests.Corpus(_dir);
        string tok = TokenizerRemapTests.Tokenizer(_dir, "tok600", [corpus], 600);
        string c = TokenizerRemapTests.Container(_dir, "c", tok, tied: false);
        NgramEmbed.Build(c, new NgramEmbedOptions { Data = [corpus], HeadsPerNgram = 2, EmbedDim = 32, RowsPerHead = 1000, Eos = "0" });
        var before = Table(c);

        Assert.Throws<MergeException>(() => TokenizerRemap.Plan(c, tok, new TokenizerRemapOptions { OutDir = Path.Combine(_dir, "none") }));
        string same = Path.Combine(_dir, "same");
        var plan = TokenizerRemap.Plan(c, tok, new TokenizerRemapOptions { OutDir = same, Data = [corpus] });
        Assert.NotNull(plan.NgramTarget);
        plan.Write();
        var after = Table(same);
        Assert.Equal(before.Length, after.Length);
        int reached = 0;
        for (int r = 0; r < before.Length / 8; r++)
        {
            var a = after.AsSpan(r * 8, 8);
            if (a.IndexOfAnyExcept(0f) < 0)
            {
                continue;
            }
            reached++;
            for (int k = 0; k < 8; k++)
            {
                Assert.True(Math.Abs(a[k] - before[r * 8 + k]) <= 1e-5f * (1 + Math.Abs(before[r * 8 + k])), $"row {r}[{k}]: {a[k]} vs {before[r * 8 + k]}");
            }
        }
        Assert.True(reached > 100, $"{reached} rows reached");
        Assert.Equal(plan.NgramFilled!.Value, (double)reached / (before.Length / 8), 6);
    }

    [Fact]
    public void A_Grown_Tokenizer_Takes_A_Re_Hashed_Table_The_Container_Plans_And_Runs()
    {
        string corpus = TokenizerRemapTests.Corpus(_dir);
        string small = TokenizerRemapTests.Tokenizer(_dir, "tok600", [corpus], 600);
        string big = TokenizerRemapTests.Grown(_dir, "tok800", small, [corpus], 800);
        string c = TokenizerRemapTests.Container(_dir, "c", small, tied: false);
        NgramEmbed.Build(c, new NgramEmbedOptions { Data = [corpus], HeadsPerNgram = 2, EmbedDim = 32, RowsPerHead = 1000, Eos = "0", ValueInit = 1f });
        string grown = Path.Combine(_dir, "grown");
        var plan = TokenizerRemap.Plan(c, big, new TokenizerRemapOptions { OutDir = grown, Data = [corpus] });
        var report = plan.Write();
        Assert.InRange(plan.NgramFilled!.Value, 0.01, 1.0);
        Assert.True((bool)report["ngram_embedding"]!["rehashed"]!);

        using var container = Vindex3Container.Open(grown);
        using var store = container.CreateOperandStore();
        var p = Planner.Plan(container, "target", store);
        var surface = p.Layers[1].Ngram!.Surface;
        Assert.Equal(800, surface.VocabSize);
        Assert.Equal(0, surface.EosTokenId);
        Assert.Equal(Planner.NgramTokenizerHash(Path.Combine(grown, "tokenizer.json")), surface.TokenizerSha256);
        var ids = Amql.Hf.HfTokenizer.FromTokenizerFile(Path.Combine(grown, "tokenizer.json")).EncodeToIds("the tokenizer of the model").ToArray();
        using var session = new DecodeSession(p, store) { AllowGpuEngine = false };
        var logits = session.Prefill(ids).FirstRow().ToArray();
        Assert.Equal(800, logits.Length);
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));
    }
}
