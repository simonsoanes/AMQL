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
