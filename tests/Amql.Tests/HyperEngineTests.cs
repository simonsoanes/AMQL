using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The device engine on Qwen4's gated residual (hyper-connections), its sigmoid
/// GDN gate and its shared expert: a PLE-off variant of the transformers-built
/// qwen4_exp-gdn-tiny fixture, held to the managed runtime (itself held to
/// transformers' logits below). The full fixture with the n-gram embedding runs
/// in GpuEngineTests' zoo sweep and TensorParallelHyperTests. Skips without CUDA.
/// </summary>
[Collection("gpu")]
public class HyperEngineTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    /// <summary>The fixture with ple_layer_ids emptied and every .ple. tensor
    /// removed (import refuses PLE tensors the config does not name).</summary>
    private static string PleOffFixture(TempDir dir)
    {
        string src = Path.Combine(Zoo, "qwen4_exp-gdn-tiny");
        string dst = Path.Combine(dir.Path, "qwen4_exp-ple-off");
        Directory.CreateDirectory(dst);
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(src, "config.json")))!.AsObject();
        config["ple_layer_ids"] = new JsonArray();
        File.WriteAllText(Path.Combine(dst, "config.json"), config.ToJsonString());
        using var st = SafetensorsFile.Open(Path.Combine(src, "model.safetensors"));
        var keep = st.Tensors.Values
            .Where(t => !t.Name.Contains(".ple.", StringComparison.Ordinal))
            .Select(t => new TensorPayload { Name = t.Name, Dtype = t.Dtype, Shape = t.Shape, Data = st.ReadBytes(t) })
            .ToList();
        SafetensorsWriter.Write(Path.Combine(dst, "model.safetensors"), keep);
        return dst;
    }

    private static (ComponentOpPlan Plan, OperandStore Store, Vindex3Container Container, TempDir Dir) EncodePleOff()
    {
        var dir = new TempDir();
        string fixture = PleOffFixture(dir);
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(fixture, containerDir, "qwen4_exp-ple-off",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        var container = Vindex3Container.Open(containerDir);
        var store = container.CreateOperandStore();
        return (Planner.Plan(container, "target", store), store, container, dir);
    }

    [Fact]
    public void Ple_Off_Qwen4_Is_Accepted_With_Its_Gated_Residual()
    {
        var (plan, store, container, dir) = EncodePleOff();
        using (dir)
        using (container)
        using (store)
        {
            Assert.NotNull(plan.FinalMixer);
            Assert.Equal(4, plan.ResidualStreams);
            Assert.All(plan.Layers, l =>
            {
                Assert.NotNull(l.MixerHyperConnection);
                Assert.NotNull(l.FfnHyperConnection);
                Assert.Null(l.Ngram);
                Assert.NotNull(l.Ffn?.Routed?.SharedExpert);
            });
            Assert.Contains(plan.Layers, l => l.LinearAttention is { SigmoidGate: true });
            Assert.Null(GpuEngine.Unsupported(plan));
        }
    }

    /// <summary>Prefill (GEMV and batched GEMM rows, the chunked Gated DeltaNet
    /// and QSA's block selection) and greedy decode steps, against the managed
    /// path; a reset reproduces the first run.</summary>
    [Fact]
    public void Engine_Matches_Managed_Path_Without_PLE()
    {
        if (!GpuAvailable())
        {
            return;
        }
        var (plan, store, container, dir) = EncodePleOff();
        using (dir)
        using (container)
        using (store)
        {
            Assert.Null(GpuEngine.Unsupported(plan));
            var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
            // Exact prompts: a random router scores its experts close together,
            // so BF16-rounded prompt activations can change a token's experts.
            foreach (int length in new[] { 3, 21, 800 })
            {
                var prompt = Enumerable.Range(0, length).Select(i => ids[i % ids.Length]).ToArray();
                using var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true };
                using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
                var a = gpu.Prefill(prompt).FirstRow().ToArray();
                var b = cpu.Prefill(prompt).FirstRow().ToArray();
                Assert.Equal("gpu", gpu.Backend);
                Assert.Equal("cpu", cpu.Backend);
                for (int step = 0; ; step++)
                {
                    AssertClose(a, b, $"ple-off qwen4, {length}-token prompt, step {step}");
                    if (step == 4)
                    {
                        break;
                    }
                    int next = Sampler.ArgMax(b);
                    a = gpu.Step(next).FirstRow().ToArray();
                    b = cpu.Step(next).FirstRow().ToArray();
                }
            }

            // A reset sequence reproduces the first one.
            var shortPrompt = ids.Take(5).ToArray();
            using (var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true })
            {
                var first = gpu.Prefill(shortPrompt).FirstRow().ToArray();
                gpu.Reset();
                var again = gpu.Prefill(shortPrompt).FirstRow().ToArray();
                Assert.Equal(first, again);
            }
        }
    }

    /// <summary>The managed path on the engine-geometry fixture against the
    /// transformers golden: the oracle the engine tests lean on, anchored.</summary>
    [Fact]
    public void Managed_Matches_Transformers_On_The_Gdn_Fixture()
    {
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), containerDir, "qwen4_exp-gdn-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        var (ids, golden) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        var got = ArchZooTests.RunPrefill(containerDir, ids);
        Assert.Equal(golden.Length, got.Length);
        for (int t = 0; t < golden.Length; t++)
        {
            for (int i = 0; i < golden[t].Length; i++)
            {
                Assert.True(Math.Abs(got[t][i] - golden[t][i]) < 2e-3,
                    $"position {t} logit {i}: transformers {golden[t][i]}, managed {got[t][i]}");
            }
        }
    }

    /// <summary>A batch of sequences stepping together matches each stepping
    /// alone (the sigmoid GDN gate's batched kernel among them).</summary>
    [Fact]
    public void Engine_Batch_Decode_Matches_Single()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), containerDir, "qwen4_exp-gdn-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        var lengths = new[] { 5, 9, 13 };
        var seqs = lengths.Select(n => engine.NewSequence()).ToList();
        var singles = new float[3][];
        for (int s = 0; s < 3; s++)
        {
            engine.Prefill(seqs[s], ids.Take(lengths[s]).ToArray());
        }
        // Step each alone first (fresh sequences), then the same tokens in a batch.
        var alone = lengths.Select(n => engine.NewSequence()).ToList();
        for (int s = 0; s < 3; s++)
        {
            engine.Prefill(alone[s], ids.Take(lengths[s]).ToArray());
            singles[s] = engine.Step(new[] { alone[s] }, new[] { ids[lengths[s]] })[0];
        }
        var tokens = lengths.Select(n => ids[n]).ToArray();
        var batch = engine.Step(seqs, tokens);
        for (int s = 0; s < 3; s++)
        {
            AssertClose(batch[s], singles[s], $"batch row {s} vs single");
        }
    }

    /// <summary>An n-gram table pinned in host memory and read by the device inside
    /// captured steps gives the resident engine's logits; quantised to Q8 or NVFP4
    /// (resident or pinned) it stays close to them.</summary>
    [Fact]
    public void Engine_Ngram_Table_Pinned_And_Quantised()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), containerDir, "qwen4_exp-gdn-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        var lengths = new[] { 5, 9, 13 };

        (List<float[]> Outs, string Placement) Run(bool pinned, string format)
        {
            GpuEngine.NgramForcePinned = pinned;
            GpuEngine.NgramFormat = format;
            try
            {
                using var container = Vindex3Container.Open(containerDir);
                using var store = container.CreateOperandStore();
                var plan = Planner.Plan(container, "target", store);
                using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
                var engine = session.DeviceEngine()!;
                var outs = new List<float[]>();
                var seqs = lengths.Select(_ => engine.NewSequence()).ToList();
                for (int s = 0; s < seqs.Count; s++)
                {
                    engine.Prefill(seqs[s], ids.Take(lengths[s]).ToArray());
                    outs.Add(engine.Step(new[] { seqs[s] }, new[] { ids[lengths[s]] })[0]);
                    outs.Add(engine.Step(new[] { seqs[s] }, new[] { ids[lengths[s] + 1] })[0]);   // a captured step
                }
                outs.AddRange(engine.Step(seqs, lengths.Select(n => ids[n + 2]).ToArray()));
                return (outs, string.Join("; ", engine.NgramPlacements));
            }
            finally
            {
                GpuEngine.NgramForcePinned = false;
                GpuEngine.NgramFormat = "stored";
            }
        }

        var resident = Run(false, "stored");
        Assert.StartsWith("device", resident.Placement.Replace("unified memory", "device"));
        var pinned = Run(true, "stored");
        Assert.StartsWith("pinned", pinned.Placement);
        for (int i = 0; i < resident.Outs.Count; i++)
        {
            AssertClose(pinned.Outs[i], resident.Outs[i], $"step {i}: pinned vs resident", 1e-6);
        }
        foreach (var (format, tol) in new[] { ("q8", 0.05), ("nvfp4", 0.25) })
        {
            foreach (bool pin in new[] { false, true })
            {
                var q = Run(pin, format);
                // NVFP4 needs rows a multiple of 16 values; other tables stay as stored.
                Assert.True(q.Placement.Contains(format) || format == "nvfp4", q.Placement);
                for (int i = 0; i < resident.Outs.Count; i++)
                {
                    AssertClose(q.Outs[i], resident.Outs[i], $"step {i}: {format}{(pin ? " pinned" : "")} vs resident", tol);
                }
            }
        }
    }

    /// <summary>An n-gram table kept in the container (read row by row each pass,
    /// as a table too large for the device is) gives the resident engine's logits:
    /// a prompt, single steps and a batch step, all uncaptured.</summary>
    [Fact]
    public void Engine_Ngram_Table_On_Host_Matches_Resident()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), containerDir, "qwen4_exp-gdn-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        var lengths = new[] { 5, 9, 13 };

        List<float[]> Run(bool onHost)
        {
            GpuEngine.NgramTablesOnHost = onHost;
            try
            {
                using var container = Vindex3Container.Open(containerDir);
                using var store = container.CreateOperandStore();
                var plan = Planner.Plan(container, "target", store);
                using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
                var engine = session.DeviceEngine()!;
                var outs = new List<float[]>();
                var seqs = lengths.Select(_ => engine.NewSequence()).ToList();
                for (int s = 0; s < seqs.Count; s++)
                {
                    engine.Prefill(seqs[s], ids.Take(lengths[s]).ToArray());
                    outs.Add(engine.Step(new[] { seqs[s] }, new[] { ids[lengths[s]] })[0]);
                }
                outs.AddRange(engine.Step(seqs, lengths.Select(n => ids[n + 1]).ToArray()));
                return outs;
            }
            finally
            {
                GpuEngine.NgramTablesOnHost = false;
            }
        }

        var resident = Run(false);
        var host = Run(true);
        Assert.Equal(resident.Count, host.Count);
        for (int i = 0; i < resident.Count; i++)
        {
            AssertClose(host[i], resident[i], $"step {i}: host table vs resident", 1e-5);
        }
    }

    /// <summary>The GDN fixture with its attention and linear-attention projections
    /// stored MXFP8, as the NVFP4-QAD checkpoint stores them (ModelOpt
    /// MIXED_PRECISION: E4M3 <c>weight</c>, E8M0 <c>weight_scale</c> per 32).</summary>
    internal static string Mxfp8Fixture(TempDir dir)
    {
        string src = Path.Combine(Zoo, "qwen4_exp-gdn-tiny");
        string dst = Path.Combine(dir.Path, "mxfp8");
        Directory.CreateDirectory(dst);
        foreach (var file in Directory.GetFiles(src).Where(f => !f.EndsWith(".safetensors") && !f.EndsWith("config.json")))
        {
            File.Copy(file, Path.Combine(dst, Path.GetFileName(file)));
        }
        string[] projections = [".linear_attn.in_proj_", ".linear_attn.out_proj.", ".self_attn.q_proj.",
            ".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.o_proj."];
        var layers = new JsonObject();
        var tensors = new List<TensorPayload>();
        using (var st = SafetensorsFile.Open(Path.Combine(src, "model.safetensors")))
        {
            foreach (var name in st.TensorNames)
            {
                var info = st.GetTensor(name);
                if (name.EndsWith(".weight") && info.Shape.Length == 2 && info.Shape[1] % 32 == 0 &&
                    projections.Any(name.Contains))
                {
                    int rows = (int)info.Shape[0], cols = (int)info.Shape[1];
                    var q = Mxfp8.Quantize(st.DecodeF32(name), rows, cols);
                    string stem = name[..^"weight".Length];
                    tensors.Add(new TensorPayload { Name = name, Dtype = Dtype.F8_E4M3, Shape = [rows, cols], Data = q.Elements });
                    tensors.Add(new TensorPayload { Name = stem + "weight_scale", Dtype = Dtype.U8, Shape = [rows, cols / 32], Data = q.Mxfp8ScaleBytes() });
                    layers[name[..^".weight".Length]] = new JsonObject { ["quant_algo"] = "MXFP8", ["group_size"] = 32 };
                }
                else
                {
                    tensors.Add(new TensorPayload { Name = name, Dtype = info.Dtype, Shape = info.Shape.ToArray(), Data = st.ReadBytes(name) });
                }
            }
        }
        SafetensorsWriter.Write(Path.Combine(dst, "model.safetensors"), tensors);
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(src, "config.json")))!.AsObject();
        config["quantization_config"] = new JsonObject
        {
            ["quant_method"] = "modelopt",
            ["quant_algo"] = "MIXED_PRECISION",
            ["quantized_layers"] = layers,
        };
        File.WriteAllText(Path.Combine(dst, "config.json"), config.ToJsonString());
        Assert.True(layers.Count >= 8, $"only {layers.Count} projections quantised");
        return dst;
    }

    /// <summary>MXFP8-stored projections run on the engine as stored (a byte an
    /// element, an exponent per 32): the single-row GEMV, the prompt GEMM and a
    /// batch match the managed path, which decodes the same bytes.</summary>
    [Fact]
    public void Engine_Runs_Mxfp8_Projections_As_Stored()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Mxfp8Fixture(dir), containerDir, "mxfp8-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        Assert.Equal(Dtype.F8_E4M3, store.DtypeOf("target.decoder_stack", "0.linear_attn.in_proj_qkv.weight"));
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        foreach (int length in new[] { 3, 40 })
        {
            var prompt = Enumerable.Range(0, length).Select(i => ids[i % ids.Length]).ToArray();
            using var gpu = new DecodeSession(plan, store) { ExactGpuPrefill = true };
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var a = gpu.Prefill(prompt).FirstRow().ToArray();
            var b = cpu.Prefill(prompt).FirstRow().ToArray();
            Assert.Equal("gpu", gpu.Backend);
            Assert.True(gpu.DeviceEngine()!.Mxfp8Matrices > 0, "no projection held as MXFP8");
            for (int step = 0; ; step++)
            {
                AssertClose(a, b, $"mxfp8 qwen4, {length}-token prompt, step {step}");
                if (step == 3)
                {
                    break;
                }
                int next = Sampler.ArgMax(b);
                a = gpu.Step(next).FirstRow().ToArray();
                b = cpu.Step(next).FirstRow().ToArray();
            }
        }
    }

    /// <summary>The two-launch read of a step's few rows (amql_hyper.cu) against the
    /// seven-launch path and the managed path: prompts of 1 to 8 rows (the GEMV rows),
    /// single steps (the second captured), a batch step of three sequences and a
    /// verify of four rows, on the full fixture (n-gram layer included); with the mixer's
    /// write fused in, bit for bit the same.</summary>
    [Fact]
    public void Engine_Few_Rows_Hyper_Read_Matches_Seven_Launches()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), containerDir, "qwen4_exp-gdn-tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");

        List<float[]> Run(bool fused, bool write = false)
        {
            bool was = GpuEngine.HyperFusedRead, wasWrite = GpuEngine.HyperFusedWrite;
            GpuEngine.HyperFusedRead = fused;
            GpuEngine.HyperFusedWrite = write;
            try
            {
                using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
                var engine = session.DeviceEngine()!;
                var outs = new List<float[]>();
                for (int length = 1; length <= 8; length++)
                {
                    var seq = engine.NewSequence();
                    outs.Add(engine.Prefill(seq, ids.Take(length).ToArray()));
                    outs.Add(engine.Step(new[] { seq }, new[] { ids[length] })[0]);
                    outs.Add(engine.Step(new[] { seq }, new[] { ids[length + 1] })[0]);
                    engine.Release(seq);
                }
                var seqs = new[] { 5, 9, 13 }.Select(n =>
                {
                    var s = engine.NewSequence();
                    engine.Prefill(s, ids.Take(n).ToArray());
                    return s;
                }).ToArray();
                outs.AddRange(engine.Step(seqs, new[] { ids[5], ids[9], ids[13] }));
                engine.Verify(seqs[0], ids.Skip(6).Take(4).ToArray());
                for (int r = 0; r < 4; r++)
                {
                    outs.Add(engine.HostLogits(r).ToArray());
                }
                return outs;
            }
            finally
            {
                GpuEngine.HyperFusedRead = was;
                GpuEngine.HyperFusedWrite = wasWrite;
            }
        }

        var fusedOuts = Run(true);
        var writeOuts = Run(true, write: true);
        var sevenOuts = Run(false);
        Assert.Equal(sevenOuts.Count, fusedOuts.Count);
        for (int i = 0; i < sevenOuts.Count; i++)
        {
            AssertClose(fusedOuts[i], sevenOuts[i], $"output {i}: two-launch vs seven-launch read", 2e-5);
            Assert.Equal(fusedOuts[i], writeOuts[i]);   // the fused write changes no bit
        }
        // And both held to the managed path: prompts of 1 to 8 rows, then two steps.
        for (int length = 1; length <= 8; length++)
        {
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            var expected = new List<float[]>
            {
                cpu.Prefill(ids.Take(length).ToArray()).FirstRow().ToArray(),
                cpu.Step(ids[length]).FirstRow().ToArray(),
                cpu.Step(ids[length + 1]).FirstRow().ToArray(),
            };
            for (int k = 0; k < 3; k++)
            {
                AssertClose(fusedOuts[(length - 1) * 3 + k], expected[k], $"{length}-row prompt, output {k}: two-launch vs managed");
            }
        }
    }

    /// <summary>On a real container named by <c>AMQL_HYPER_READ_CONTAINER</c> (skipped
    /// without it): greedy decode with the two-launch read gives the seven-launch path's
    /// tokens, step for step. The prompt is <c>AMQL_HYPER_READ_TEXT</c>'s first 512 tokens
    /// (random ids without it); <c>AMQL_HYPER_READ_STEPS</c> steps (default 128). Steps run
    /// uncaptured so both paths share one engine. Load nothing else on the GPU meanwhile.</summary>
    [Fact]
    public void Few_Rows_Hyper_Read_Decodes_The_Same_Tokens_On_A_Real_Container()
    {
        if (Environment.GetEnvironmentVariable("AMQL_HYPER_READ_CONTAINER") is not { Length: > 0 } path)
        {
            return;
        }
        CudaShim.Reset();
        Assert.True(CudaShim.Enabled);
        int steps = int.TryParse(Environment.GetEnvironmentVariable("AMQL_HYPER_READ_STEPS"), out int st) ? st : 128;
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int[] prompt;
        if (Environment.GetEnvironmentVariable("AMQL_HYPER_READ_TEXT") is { Length: > 0 } text)
        {
            var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(path, "tokenizer.json"));
            prompt = tokenizer.EncodeToIds(File.ReadAllText(text)).Take(512).ToArray();
        }
        else
        {
            var rng = new Random(11);
            prompt = Enumerable.Range(0, 512).Select(_ => rng.Next(1000, 30000)).ToArray();
        }
        using var session = new DecodeSession(plan, store);
        session.Prefill(new[] { 1000 });
        var engine = session.DeviceEngine()!;
        bool was = GpuEngine.HyperFusedRead;
        (List<int> Tokens, List<float[]> Logits) Run(bool fused)
        {
            GpuEngine.HyperFusedRead = fused;
            var seq = engine.NewSequence();
            try
            {
                var tokens = new List<int>();
                var logits = new List<float[]>();
                var l = engine.Prefill(seq, prompt);
                for (int s = 0; s < steps; s++)
                {
                    tokens.Add(Sampler.ArgMax(l));
                    l = engine.Prefill(seq, new[] { tokens[^1] });   // one row, uncaptured
                    if (s % 16 == 0)
                    {
                        logits.Add(l);
                    }
                }
                return (tokens, logits);
            }
            finally
            {
                engine.Release(seq);
                GpuEngine.HyperFusedRead = was;
            }
        }
        var seven = Run(false);
        var two = Run(true);
        int firstDiff = Enumerable.Range(0, steps).FirstOrDefault(i => seven.Tokens[i] != two.Tokens[i], -1);
        double worst = 0;
        for (int k = 0; k < seven.Logits.Count; k++)
        {
            double peak = seven.Logits[k].Max(Math.Abs);
            for (int i = 0; i < seven.Logits[k].Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(two.Logits[k][i] - seven.Logits[k][i]) / peak);
            }
        }
        if (Environment.GetEnvironmentVariable("AMQL_HYPER_READ_REPORT") is { Length: > 0 } report)
        {
            File.AppendAllText(report, $"{steps} steps, first differing token {firstDiff}, worst logit drift {worst:E3} of the peak{Environment.NewLine}");
        }
        Assert.True(firstDiff < 0, $"tokens differ from step {firstDiff}; worst logit drift {worst:P4} of the peak");
        Assert.True(worst < 0.01, $"worst logit drift {worst:P4} of the peak");
    }

    private static void AssertClose(float[] actual, float[] expected, string where, double tolerance = 1e-3)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = 1.0;
        foreach (var v in expected)
        {
            scale = Math.Max(scale, Math.Abs(v));
        }
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
        }
        Assert.True(worst <= tolerance * scale, $"{where}: worst logit diff {worst:G4} (largest logit {scale:G4})");
    }
}
