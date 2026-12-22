using System.Net;
using System.Text.Json.Nodes;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The head and the embedding divided by vocabulary (docs/tensor-parallel.md, second round),
/// on the GPU: lookups of rows read on the host are the device kernel's bits for every stored
/// form, and clusters whose head is divided (its rows over 2 and 3 nodes, uneven, a
/// coordinator holding none of them, tied and untied tables, a padded table, softcapping and a
/// multiplier) give the single engine's logits at exact prefill and f32 KV. The fixtures'
/// vocabularies are 128 rows, so the head divides in units of 32 rows here (1,024 by default).
/// Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class TensorParallelVocabularyTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };
    private const int Unit = 32;

    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly bool _int8Head = GpuEngine.Int8UntiedHead;

    public TensorParallelVocabularyTests(ITestOutputHelper output)
    {
        _out = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        GpuEngine.Int8UntiedHead = _int8Head;
    }

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled && Environment.GetEnvironmentVariable("AMQL_TEST_REQUIRE_GPU") is "1")
        {
            Assert.Fail("AMQL_TEST_REQUIRE_GPU=1 but no CUDA device is enabled");
        }
        return CudaShim.Enabled;
    }

    private static string Encode(TempDir dir, string family, string name = "c")
    {
        string containerDir = Path.Combine(dir.Path, name);
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return containerDir;
    }

    // ── lookups on the host ─────────────────────────────────────────────────

    private static void AssertSameBits(float[] a, float[] b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]))
            {
                Assert.Fail($"{what}: element {i} is {a[i]:R} on the device and {b[i]:R} through rows read on the host");
            }
        }
    }

    /// <summary>Every row of the matrix looked up both ways (in a shuffled order, with repeats),
    /// with and without an embedding scale: the same bits. Returns the device form.</summary>
    private static int CheckLookups(WeightLoader weights, OperandStore store, OperandRef table, string what)
    {
        var shape = store.ShapeOf(table.ObjectId, table.TensorName);
        int rows = (int)shape[0], cols = (int)shape[1];
        var ids = Enumerable.Range(0, rows).Select(i => (i * 37 + 11) % rows).Concat([0, rows - 1, 0]).Take(Math.Min(rows + 3, 512)).ToArray();
        int form = -1;
        foreach (float? scale in new float?[] { null, MathF.Sqrt(cols), 0.37f })
        {
            var (device, host, f) = GpuEngine.EmbedBothWays(weights, table, rows, cols, ids, scale);
            AssertSameBits(device, host, $"{what} (scale {scale?.ToString() ?? "none"})");
            Assert.Contains(device, v => v != 0f);
            form = f;
        }
        return form;
    }

    [Fact]
    public void Every_Stored_Form_Looks_Up_The_Same_Bits_On_The_Host()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        var forms = new HashSet<int>();

        // Stored BF16 (and patched: f32, the delta added), F16 and F32 (widened), and raw
        // NVFP4 with a tensor scale of 0.375, large enough to be read straight to the device.
        using (var container = Vindex3Container.Open(SegmentIoTests.WriteContainer(dir)))
        using (var store = container.CreateOperandStore())
        {
            const string stack = "target.decoder_stack";
            var weights = new WeightLoader(store);
            var bf16 = new OperandRef(stack, "big.bf16");
            Assert.Equal(0, CheckLookups(weights, store, bf16, "a BF16 table"));
            var shape = store.ShapeOf(bf16.ObjectId, bf16.TensorName);
            var delta = Enumerable.Range(0, (int)(shape[0] * shape[1])).Select(i => 0.01f * MathF.Sin(i * 0.7f)).ToArray();
            var patch = WeightPatch.FromEntries([new WeightPatchEntry(bf16.ObjectId, bf16.TensorName, shape, delta)]);
            Assert.Equal(1, CheckLookups(new WeightLoader(store, patch), store, bf16, "a patched BF16 table (f32)"));
            Assert.Equal(1, CheckLookups(weights, store, new OperandRef(stack, "big.f16"), "an F16 table"));
            Assert.Equal(1, CheckLookups(weights, store, new OperandRef(stack, "big.f32"), "an F32 table"));
            Assert.Equal(2, CheckLookups(weights, store, new OperandRef(stack, "big.fp4"), "raw NVFP4 with a tensor scale"));
            forms.UnionWith([0, 1, 2]);
        }

        // NVFP4 and MXFP4 as a quantised container stores them (elements, block scales, the tensor's scale).
        string bf16Dir = Encode(dir, "qwen3");
        foreach (var format in new[] { Fp4Format.Nvfp4, Fp4Format.Mxfp4 })
        {
            string q = Path.Combine(dir.Path, format.ToString());
            QuantiseContainer.Transform(bf16Dir, q, new QuantiseOptions(format) { Rounding = Fp4Rounding.Nearest });
            using var container = Vindex3Container.Open(q);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var weights = new WeightLoader(store);
            var operand = plan.Layers.Select(l => l.Attention?.QProj).OfType<OperandRef>()
                .First(o => store.ResolveRawFp4(o.ObjectId, o.TensorName) is not null);
            int form = CheckLookups(weights, store, operand, $"a {format} matrix");
            Assert.Equal(format == Fp4Format.Nvfp4 ? 2 : 3, form);
            forms.Add(form);
            // The embedding table itself, in whatever form the quantiser left it.
            CheckLookups(weights, store, plan.Embedding!.Table, $"the embedding of a {format} container");
        }

        // A quantised checkpoint: an MXFP8 projection (widened to f32 through its scales) and
        // NVFP4 experts with a tensor scale other than 1 (the kernel's row scale).
        using var checkpointDir = new TempDir();
        using (var container = Vindex3Container.Open(QuantisedCheckpointTests.Encode(checkpointDir)))
        using (var store = container.CreateOperandStore())
        {
            const string stack = "target.decoder_stack";
            var weights = new WeightLoader(store);
            Assert.Equal(1, CheckLookups(weights, store, new OperandRef(stack, "3.self_attn.q_proj.weight"), "an MXFP8 matrix"));
            var expert = new OperandRef(stack, "3.mlp.experts.0.gate_proj.weight");
            Assert.NotEqual(1f, store.ResolveScaled(expert)!.Global);
            int form = CheckLookups(weights, store, expert, "NVFP4 with a tensor scale");
            forms.Add(form);
            _out.WriteLine($"NVFP4 checkpoint experts read in form {form}");
        }
        Assert.Superset(new HashSet<int> { 0, 1, 2, 3 }, forms);
        Assert.Equal(4, forms.Count);
    }

    /// <summary>Rows cut from a table and quantised to int8 rows alone have the codes and scales
    /// those rows have in the whole table, patched or not; columns, and forms whose scales a cut
    /// could change, are refused.</summary>
    [Theory]
    [InlineData("big.bf16", false)]
    [InlineData("big.bf16", true)]
    [InlineData("big.f32", false)]
    public void Int8_Rows_Of_A_Slice_Are_The_Whole_Tables(string tensor, bool patched)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(SegmentIoTests.WriteContainer(dir));
        using var store = container.CreateOperandStore();
        var table = new OperandRef("target.decoder_stack", tensor);
        var shape = store.ShapeOf(table.ObjectId, table.TensorName);
        int rows = (int)shape[0], cols = (int)shape[1];
        WeightPatch? patch = null;
        if (patched)
        {
            var delta = Enumerable.Range(0, rows * cols).Select(i => 0.01f * MathF.Sin(i * 0.7f)).ToArray();
            patch = WeightPatch.FromEntries([new WeightPatchEntry(table.ObjectId, table.TensorName, shape, delta)]);
        }
        var weights = new WeightLoader(store, patch);
        var (codes, scales) = Int8Rows.Quantize(weights.StoredValues(table, rows, cols, rowsAlone: true), rows, cols);
        int start = rows / 3, count = rows / 2;
        var cut = weights.WithSlices(new Dictionary<OperandRef, TensorSlice> { [table] = new TensorSlice(false, start, count) });
        var (sliceCodes, sliceScales) = Int8Rows.Quantize(cut.StoredValues(table, count, cols, rowsAlone: true), count, cols);
        Assert.Equal(codes.AsSpan(start * cols, count * cols).ToArray(), sliceCodes);
        Assert.Equal(scales.AsSpan(start, count).ToArray(), sliceScales);
        Assert.Throws<UnsupportedOperatorException>(() => cut.StoredValues(table, count, cols));
        var columns = weights.WithSlices(new Dictionary<OperandRef, TensorSlice> { [table] = new TensorSlice(true, 0, cols / 2) });
        Assert.Throws<UnsupportedOperatorException>(() => columns.StoredValues(table, rows, cols / 2, rowsAlone: true));
    }

    // ── clusters with a divided head ────────────────────────────────────────

    /// <summary>Edits the head of the container's system graph (every surface that has one).</summary>
    private static void EditHead(string containerDir, Action<JsonObject> edit)
    {
        string path = Path.Combine(containerDir, "system_graph.json");
        var graph = JsonNode.Parse(File.ReadAllText(path))!;
        var heads = new List<JsonObject>();
        void Walk(JsonNode? node)
        {
            switch (node)
            {
                case JsonObject o:
                    foreach (var (key, value) in o)
                    {
                        if (key == "head" && value is JsonObject h && h.ContainsKey("vocab_size"))
                        {
                            heads.Add(h);
                        }
                        Walk(value);
                    }
                    break;
                case JsonArray a:
                    foreach (var item in a)
                    {
                        Walk(item);
                    }
                    break;
            }
        }
        Walk(graph);
        Assert.NotEmpty(heads);
        heads.ForEach(edit);
        File.WriteAllText(path, graph.ToJsonString());
    }

    private static double Worst(ReadOnlySpan<float> a, ReadOnlySpan<float> b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0, scale = 1e-6;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs(b[i]));
        }
        Assert.True(worst <= 2e-3 * Math.Max(1, scale), $"{what}: logits differ by {worst:G3} (largest {scale:G3})");
        return worst;
    }

    /// <summary>(family, capacities, variant): "none" gives the coordinator its norms' bytes and no
    /// more, so it holds none of the head (nor of any operator) and looks embeddings up on the host;
    /// "small" a sliver; "post" adds a multiplier and softcapping; "padded" scores 100 of 128 rows.</summary>
    public static TheoryData<string, double[], string> Shapes() => new()
    {
        { "qwen3", new[] { 1.0, 1.0 }, "" },                    // untied, embedding on the device
        { "qwen3", new[] { 1.0, 1.0, 1.0 }, "" },
        { "qwen3", new[] { 3.0, 1.0 }, "" },                    // uneven
        { "qwen3", new[] { 0.0, 1.0, 1.0 }, "none" },           // untied, rows read on the host
        { "qwen3", new[] { 0.0, 1.0, 1.0 }, "none post" },      // a multiplier and softcapping, applied once to rows from two workers
        { "qwen3", new[] { 1.0, 1.0 }, "post" },
        { "qwen3", new[] { 1.0, 1.0 }, "padded" },
        { "qwen3", new[] { 0.0, 1.0, 1.0 }, "none padded" },
        { "qwen3", new[] { 1.0, 1.0 }, "nvfp4" },               // 4-bit rows of the head
        { "qwen3", new[] { 1.0, 1.0 }, "int8" },                // the default form of an untied head: int8 rows
        { "qwen3", new[] { 0.0, 1.0, 1.0 }, "none int8" },
        { "gemma4-moe", new[] { 1.0, 1.0, 1.0 }, "" },          // tied, softcapping
        { "gemma4-moe", new[] { 0.02, 1.0, 1.0 }, "small" },    // tied, some rows on the coordinator: lookups on the host
        { "gemma4-moe", new[] { 0.0, 1.0, 1.0 }, "none" },
        { "gemma2", new[] { 1.0, 1.0 }, "" },                   // tied, softcapping
    };

    /// <summary>The norms' bytes, as the planner counts the coordinator's fixed pieces.</summary>
    private static long NormBytes(ComponentOpPlan plan)
    {
        static long Of(NormOp? n) => n is null ? 0 : n.Width * 4L * (n.Bias is null ? 1 : 2);
        return Of(plan.FinalNorm) + plan.Layers.Sum(l => Of(l.PreAttentionNorm) + Of(l.PostAttentionNorm) + Of(l.PreFfnNorm) + Of(l.PostFfnNorm));
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task A_Divided_Head_Gives_The_Single_Engines_Logits(string family, double[] shape, string variant)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Encode(dir, family);
        bool none = variant.Contains("none");
        GpuEngine.Int8UntiedHead = variant.Contains("int8");   // off for the test run (TestDefaults), on in a server
        if (variant.Contains("post"))
        {
            EditHead(containerDir, h =>
            {
                h["output_multiplier"] = 0.5;
                h["final_logit_softcapping"] = 20.0;
            });
        }
        if (variant.Contains("padded"))
        {
            EditHead(containerDir, h => h["unpadded_vocab_size"] = 100);
        }
        if (variant.Contains("nvfp4"))
        {
            string q = Path.Combine(dir.Path, "q");
            QuantiseContainer.Transform(containerDir, q, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
            containerDir = q;
        }
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        if (variant.Contains("padded"))
        {
            Assert.Equal((100, 128), (plan.Output!.VocabSize, plan.Output.StoredRows));
        }
        if (variant.Contains("post"))
        {
            Assert.Equal((0.5, 20f), (plan.Output!.Multiplier, plan.Output.LogitSoftcapping));
        }

        var options = new ShardOptions { PlannedContext = 2048, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store), VocabularyUnitRows = Unit };
        long total = ShardPlanner.Build(plan, [long.MaxValue / 4], options).Bytes[0];
        var capacities = shape.Select(s => (long)(total * 1.3 * s / shape.Sum())).ToArray();
        // The coordinator's fixed pieces with the embedding off its device: the norms, and the
        // routers beside divided experts (a plan where node 0's share is too small for the table).
        long fixedOnly = ShardPlanner.Build(plan, [total, total * 1000], options).FixedBytes;
        Assert.True(fixedOnly >= NormBytes(plan));
        // The coordinator's staging buffers, counted on node 0 (ShardPlanner.StagingBytes): fixed pieces too, and
        // large beside these tiny models' weights.
        long staging = ShardPlanner.StagingBytes(plan, shape.Length,
            new ShardOptions { ExchangeBytes = (long)GpuEngine.ChunkRowsFor(plan) * plan.HiddenSize * 4 });
        if (none)
        {
            capacities[0] = fixedOnly + staging;   // the fixed pieces and nothing else
        }
        else if (variant.Contains("small"))
        {
            capacities[0] += (fixedOnly + staging) * 3 / 2;  // a sliver beyond them (its target must clear them)
        }
        else
        {
            capacities[0] += staging;
        }
        var nodes = new List<TpNode>();
        double worst = 0;
        try
        {
            for (int i = 1; i < shape.Length; i++)
            {
                nodes.Add(TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp }));
            }
            var peers = nodes.Select((n, i) => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = capacities[i + 1] }).ToList();
            using var cluster = await TpCluster.FormAsync(containerDir,
                new TpClusterOptions { CoordinatorCapacityBytes = capacities[0], Link = Tcp, KvFormat = "f32", VocabularyUnitRows = Unit },
                peers, "sesame", 2048);
            var head = cluster.Plan.Head ?? throw new InvalidOperationException("the head is not divided");
            _out.WriteLine(cluster.Plan.Describe());
            if (none)
            {
                Assert.False(cluster.Plan.HeadShard(0).Holds);
                Assert.NotEmpty(cluster.Plan.HeadHolders());
                if (family == "qwen3")
                {
                    Assert.Equal(2, cluster.Plan.HeadHolders().Count());   // logits from two workers, in any order
                }
                Assert.False(head.EmbeddingOnDevice);
                Assert.Equal(fixedOnly + staging, cluster.Plan.Bytes[0]);
            }
            if (variant.Contains("small"))
            {
                Assert.True(cluster.Plan.HeadShard(0).Holds && cluster.Plan.HeadHolders().Any(), "the head is on the coordinator and a worker");
            }
            if (variant.Contains("post") || variant.Contains("padded") || variant.Contains("nvfp4"))
            {
                Assert.True(cluster.Plan.HeadHolders().Any(), "a worker holds part of the head");
            }
            var tp = cluster.Engine;
            using var session = new DecodeSession(plan, store);
            var local = session.DeviceEngine()!;
            tp.ExactPrefill = local.ExactPrefill = true;
            if (variant.Contains("int8"))
            {
                Assert.Equal((none ? 0 : 1, 1), (tp.Int8Matrices, local.Int8Matrices));
            }

            var (ids, _) = ArchZooTests.Golden(family);
            ids = ids.Select(t => t % plan.Output!.VocabSize).ToArray();
            foreach (int length in new[] { 5, 700 })
            {
                var prompt = Enumerable.Range(0, length).Select(i => ids[i % ids.Length]).ToArray();
                var a = tp.NewSequence();
                var b = local.NewSequence();
                var lb = local.Prefill(b, prompt);
                Assert.Equal(plan.Output!.VocabSize, lb.Length);
                worst = Math.Max(worst, Worst(tp.Prefill(a, prompt), lb, $"{variant}: {length}-token prompt"));
                if (length == 5)
                {
                    tp.Mark(a);
                    local.Mark(b);
                }
                int token = Sampler.ArgMax(lb);
                for (int step = 0; step < 4; step++)
                {
                    var la = tp.Step(new[] { a }, [token])[0];
                    lb = local.Step(new[] { b }, [token])[0];
                    worst = Math.Max(worst, Worst(la, lb, $"{variant}: step {step} after {length}"));
                    Assert.Equal(Sampler.ArgMax(lb), Sampler.ArgMax(la));
                    token = Sampler.ArgMax(lb);
                }
                if (length == 5)
                {
                    tp.Rewind(a);
                    local.Rewind(b);
                    var rb = local.Prefill(b, [ids[1]]);
                    worst = Math.Max(worst, Worst(tp.Prefill(a, [ids[1]]), rb, $"{variant}: after a rewind"));
                    int again = Sampler.ArgMax(rb);
                    // A verify of four rows (four rows of logits from every holder), then keeping two.
                    int[] drafts = [again, ids[2], ids[3], ids[4]];
                    tp.Verify(a, drafts);
                    local.Verify(b, drafts);
                    for (int r = 0; r < drafts.Length; r++)
                    {
                        worst = Math.Max(worst, Worst(tp.HostLogits(r), local.HostLogits(r), $"{variant}: verify row {r}"));
                    }
                    tp.Accept(a, 2);
                    local.Accept(b, 2);
                    worst = Math.Max(worst, Worst(tp.Step(new[] { a }, [ids[5]])[0], local.Step(new[] { b }, [ids[5]])[0], $"{variant}: after accepting"));
                }
                tp.Release(a);
                local.Release(b);
            }

            // A batch of three, stepped often enough that the captured segments replay.
            var tps = Enumerable.Range(0, 3).Select(_ => tp.NewSequence()).ToList();
            var locals = Enumerable.Range(0, 3).Select(_ => local.NewSequence()).ToList();
            var tokens = new int[3];
            for (int s = 0; s < 3; s++)
            {
                var own = ids.Skip(s).Take(9).ToArray();
                tp.Prefill(tps[s], own);
                tokens[s] = Sampler.ArgMax(local.Prefill(locals[s], own));
            }
            for (int step = 0; step < 6; step++)
            {
                var ta = tp.Step(tps, tokens);
                var tb = local.Step(locals, tokens);
                for (int s = 0; s < 3; s++)
                {
                    worst = Math.Max(worst, Worst(ta[s], tb[s], $"{variant}: batch row {s}, step {step}"));
                    tokens[s] = Sampler.ArgMax(tb[s]);
                }
            }
            tps.ForEach(tp.Release);
            locals.ForEach(local.Release);

            // A session over the cluster.
            using var over = cluster.OpenSession();
            over.ExactGpuPrefill = true;
            session.ExactGpuPrefill = true;
            session.Reset();
            var sa = over.Prefill(ids.Take(7).ToArray()).FirstRow().ToArray();
            var sb = session.Prefill(ids.Take(7).ToArray()).FirstRow().ToArray();
            worst = Math.Max(worst, Worst(sa, sb, $"{variant}: through a DecodeSession"));
            for (int step = 0; step < 4; step++)
            {
                int next = Sampler.ArgMax(sb);
                sa = over.Step(next).FirstRow().ToArray();
                sb = session.Step(next).FirstRow().ToArray();
                worst = Math.Max(worst, Worst(sa, sb, $"{variant}: a session's step {step}"));
            }
            _out.WriteLine($"{family} {string.Join(":", shape)} {variant}: largest logit difference {worst:G3}");
        }
        finally
        {
            foreach (var n in nodes)
            {
                await n.DisposeAsync();
            }
        }
        Assert.All(nodes, n => Assert.Empty(n.Memberships));
    }
}
