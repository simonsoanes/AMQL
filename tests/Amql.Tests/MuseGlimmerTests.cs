using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Server;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A tiny random-weight model of the Muse Glimmer 1.5 architecture
/// (<c>fixtures/muse-glimmer-tiny</c>, made by <c>make_muse_glimmer_tiny.py</c> with
/// Transformers): the import describes it with the generic surfaces, and the planned
/// CPU path reproduces Transformers' logits. Nothing here loads the real model.
/// </summary>
public class MuseGlimmerTests(ITestOutputHelper _output)
{
    internal static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "muse-glimmer-tiny");
    internal static readonly ArchMapper.EncodeOptions TextOnly = new() { IncludeVision = false, IncludeMtp = false };

    internal static (int[] Ids, float[][] Logits) Golden()
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        var ids = doc.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        var logits = doc.RootElement.GetProperty("logits").EnumerateArray()
            .Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
        return (ids, logits);
    }

    [Fact]
    public void Config_Facts_Are_Read()
    {
        var facts = ModelConfig.ReadTextFacts(Path.Combine(Fixture, "config.json"));
        Assert.Equal(1e-8, facts.PostNormEps);
        Assert.Equal(3.87, facts.QkScaleFactor);
        Assert.Equal(0.35, facts.OutputMultiplier);
        Assert.Equal(new[] { 500000.0, 500000.0, 500000.0, 0.0 }, facts.LayerRopeTheta);
        Assert.Equal(20.0, facts.FinalLogitSoftcapping);
    }

    [Fact]
    public void Import_Describes_The_Model_With_Generic_Surfaces()
    {
        using var temp = new TempDir();
        var dir = new { Path = System.IO.Path.Combine(temp.Path, "container") };
        ModelToContainer.Encode(Fixture, dir.Path, "tiny", TextOnly);
        using var container = Vindex3Container.Open(dir.Path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.False(plan.RunsByVisit);

        var embed = plan.Embedding!;
        Assert.Equal(NormType.RmsNorm, embed.Norm!.Kind);
        Assert.Equal(1e-5, embed.Norm.Eps);
        Assert.Null(embed.NormWeight);
        Assert.Null(embed.Scale);

        Assert.Equal(4, plan.Layers.Count);
        for (int l = 0; l < 4; l++)
        {
            var layer = plan.Layers[l];
            var attn = layer.Attention!;
            Assert.True(attn.OutputGate);                 // the gate, in the query projection's rows
            Assert.Null(attn.OutputGateProjection);
            Assert.Null(attn.HeadGate);
            Assert.Equal(2 * 64, attn.QProjWidth);
            Assert.True(attn.ParameterFreeQkNorm.Q);
            Assert.True(attn.ParameterFreeQkNorm.K);
            Assert.False(attn.ParameterFreeQkNorm.V);
            Assert.Null(attn.QNorm);
            Assert.Equal(1e-5, attn.ParameterFreeQkNormEps);
            Assert.Equal(3.87 / 4.0, attn.ScoreScale, 12);   // qk_scale_factor / sqrt(head_dim)
            if (l == 3)
            {
                Assert.IsType<PositionNone>(attn.Position);   // layer_rope_theta 0
                Assert.Null(attn.Window);
            }
            else
            {
                Assert.Equal(500000.0, Assert.IsType<PositionRope>(attn.Position).Theta);
                Assert.Equal(5, attn.Window);
            }
            // Input norms at rms_norm_eps, output norms at post_norm_eps, all (1 + w).
            Assert.Equal(1e-5, layer.PreAttentionNorm!.Eps);
            Assert.Equal(1e-8, layer.PostAttentionNorm!.Eps);
            Assert.Equal(1e-5, layer.PreFfnNorm!.Eps);
            Assert.Equal(1e-8, layer.PostFfnNorm!.Eps);
            Assert.All(new[] { layer.PreAttentionNorm, layer.PostAttentionNorm, layer.PreFfnNorm, layer.PostFfnNorm },
                n => Assert.Equal(1f, n!.WeightOffset));
        }
        Assert.Equal(0f, plan.FinalNorm!.WeightOffset);   // the final norm is a plain weight
        Assert.Equal(1e-5, plan.FinalNorm.Eps);
        Assert.Equal(0.35, plan.Output!.Multiplier);
        Assert.Equal(20f, plan.Output.LogitSoftcapping);
        Assert.False(plan.Output.ReusesEmbedding);

        // The device engine has an operator for all of it (a judgement of the plan: no device is touched).
        Assert.Null(GpuEngine.Unsupported(plan));
    }

    [Fact]
    public void The_Gate_Is_Stored_In_The_Query_Projection_Byte_For_Byte()
    {
        using var temp = new TempDir();
        var dir = new { Path = System.IO.Path.Combine(temp.Path, "container") };
        ModelToContainer.Encode(Fixture, dir.Path, "tiny", TextOnly);
        using var container = Vindex3Container.Open(dir.Path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var weights = new WeightLoader(store);
        using var st = SafetensorsFile.Open(Path.Combine(Fixture, "model.safetensors"));
        const int heads = 4, headDim = 16, hidden = 64;
        for (int l = 0; l < 4; l++)
        {
            var q = st.DecodeF32(st.GetTensor($"model.language_model.layers.{l}.self_attn.q_proj.weight"));
            var g = st.DecodeF32(st.GetTensor($"model.language_model.layers.{l}.self_attn.gate_proj.weight"));
            var attn = plan.Layers[l].Attention!;
            var fused = weights.Matrix(attn.QProj, attn.QProjWidth, hidden);
            for (int h = 0; h < heads; h++)
            {
                for (int r = 0; r < headDim; r++)
                {
                    int source = (h * headDim + r) * hidden;
                    Assert.True(fused.Row((2 * h) * headDim + r).SequenceEqual(q.AsSpan(source, hidden)), $"layer {l} head {h} query row {r}");
                    Assert.True(fused.Row((2 * h + 1) * headDim + r).SequenceEqual(g.AsSpan(source, hidden)), $"layer {l} head {h} gate row {r}");
                }
            }
        }
        var surface = container.Graph!.Components.First(c => c.Id == "target").Execution!;
        Assert.Contains(ArchMapper.FoldedOutputGate, surface.Provenance!.Keys);
    }

    [Fact]
    public void Matches_Transformers_Logits()
    {
        using var temp = new TempDir();
        var dir = new { Path = System.IO.Path.Combine(temp.Path, "container") };
        ModelToContainer.Encode(Fixture, dir.Path, "tiny", TextOnly);
        var (ids, golden) = Golden();
        var mine = ArchZooTests.RunPrefill(dir.Path, ids);
        double worst = ArchZooTests.WorstDiff(mine, golden);
        Assert.True(worst < 2e-3, $"prefill: worst logit diff {worst:G4}");

        // A token at a time, through the cache (the windows slide, the full layer grows).
        using var container = Vindex3Container.Open(dir.Path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var rows = new float[ids.Length][];
        rows[0] = session.Prefill([ids[0]]).FirstRow().ToArray();
        for (int t = 1; t < ids.Length; t++)
        {
            rows[t] = session.Step(ids[t]).FirstRow().ToArray();
        }
        worst = ArchZooTests.WorstDiff(rows, golden);
        Assert.True(worst < 2e-3, $"a token at a time: worst logit diff {worst:G4}");
    }

    [Fact]
    public void The_Tower_And_Its_Adapter_Are_Kept_With_The_Text_Model()
    {
        using var temp = new TempDir();
        var dir = new { Path = System.IO.Path.Combine(temp.Path, "container") };
        ModelToContainer.Encode(Fixture, dir.Path, "tiny");   // vision included
        using var container = Vindex3Container.Open(dir.Path);
        using var store = container.CreateOperandStore();
        Assert.True(store.ContainsTensor("vision.perception_tower", "layers.0.attn.q_proj.weight"));
        Assert.True(store.ContainsTensor("vision.projector", "vision_adapter.fc1.weight"));
        Assert.True(store.ContainsTensor("vision.projector", "vision_projection.weight"));
        var (ids, golden) = Golden();
        double worst = ArchZooTests.WorstDiff(ArchZooTests.RunPrefill(dir.Path, ids), golden);
        Assert.True(worst < 2e-3, $"text beside the tower: worst logit diff {worst:G4}");
        // No operator reads this tower yet: an image is refused by name, not misread.
        Assert.Null(VisionPlan.Build(container, store, out string? reason));
        Assert.False(string.IsNullOrEmpty(reason));
    }

    /// <summary>What the template reader learns from the model's own chat template, when
    /// <c>AMQL_TEST_CHAT_TEMPLATE</c> names the file (it is not kept in the tree): printed, and
    /// held only to rendering a plain exchange.</summary>
    [Fact]
    public void Real_Chat_Template_Is_Read()
    {
        if (Environment.GetEnvironmentVariable("AMQL_TEST_CHAT_TEMPLATE") is not { Length: > 0 } file)
        {
            return;
        }
        var template = ChatTemplate.Parse(File.ReadAllText(file), "<|begin_of_text|>", "<|end_of_text|>");
        var d = template.Dialect;
        _output.WriteLine($"tools={d.WritesTools} calls={d.WritesCalls} results={d.WritesResults} calls_refusal={d.CallsRefusal}");
        _output.WriteLine($"call shape: {(d.Calls is null ? "none" : System.Text.Json.JsonSerializer.Serialize(d.Calls))}");
        _output.WriteLine($"think open=[{d.ThinkOpen}] close=[{d.ThinkClose}] switch={d.ThinkSwitch} empty=[{d.EmptyThinking}]");
        _output.WriteLine($"after reply=[{d.AfterReply}] between=[{d.BetweenTurns}] before reply=[{d.BeforeReply}] before result=[{d.BeforeResult}] image=[{d.Image}]");
        string text = template.Render([new ChatMessage("system", "SYSTEM"), new ChatMessage("user", "QUESTION")], true, null, true);
        _output.WriteLine(text);
        Assert.Contains("QUESTION", text);
        Assert.EndsWith("<|start|>assistant", text);
    }

    [Fact]
    public void A_Quantised_Gate_Pair_Is_Refused_By_Name()
    {
        using var dir = new TempDir();
        string copy = Path.Combine(dir.Path, "checkpoint");
        Directory.CreateDirectory(copy);
        File.Copy(Path.Combine(Fixture, "config.json"), Path.Combine(copy, "config.json"));
        using (var st = SafetensorsFile.Open(Path.Combine(Fixture, "model.safetensors")))
        {
            var tensors = st.TensorNames.Order(StringComparer.Ordinal).Select(n =>
            {
                var info = st.GetTensor(n);
                return new TensorPayload { Name = n, Dtype = info.Dtype, Shape = info.Shape, Data = st.ReadBytes(info) };
            }).ToList();
            // A quantised checkpoint's tensor scale beside one layer's gate projection.
            tensors.Add(new TensorPayload
            {
                Name = "model.language_model.layers.0.self_attn.gate_proj.weight_scale_2", Dtype = Dtype.F32, Shape = [],
                Data = BitConverter.GetBytes(1f),
            });
            SafetensorsWriter.Write(Path.Combine(copy, "model.safetensors"), tensors);
        }
        var refused = Assert.ThrowsAny<Exception>(() => ModelToContainer.Encode(copy, Path.Combine(dir.Path, "out"), "tiny", TextOnly));
        Assert.Contains("output gate", refused.Message);
    }
}

/// <summary>
/// The same tiny model through the device engine: a prompt, one token at a time, and
/// several sequences decoding together, each against the planned CPU path at the
/// tolerance the device tests use (1e-3 of the largest logit with f32 rows and exact
/// prompts, 2e-2 with FP16 rows or BF16 prompts). Returns without running when there is no device.
/// </summary>
[Collection("gpu")]
public sealed class MuseGlimmerGpuTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public MuseGlimmerGpuTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private readonly List<string> _over = new();

    private void AssertClose(float[] actual, float[] expected, string where, double tolerance, ref double worstSeen)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = 1.0, worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
        }
        worstSeen = Math.Max(worstSeen, worst / scale);
        if (worst > tolerance * scale)
        {
            _over.Add($"{where}: worst logit diff {worst:G4} (largest logit {scale:G4}, held to {tolerance:G2} of it)");
        }
    }

    /// <summary>The CPU path's logits after each token of <paramref name="tokens"/>.</summary>
    private static float[][] Cpu(ComponentOpPlan plan, OperandStore store, int[] tokens)
    {
        using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
        var rows = new float[tokens.Length][];
        rows[0] = cpu.Prefill([tokens[0]]).FirstRow().ToArray();
        for (int t = 1; t < tokens.Length; t++)
        {
            rows[t] = cpu.Step(tokens[t]).FirstRow().ToArray();
        }
        return rows;
    }

    [Fact]
    public void Device_Engine_Matches_The_Cpu_Path()
    {
        if (!GpuAvailable())
        {
            _output.WriteLine("no device: not run");
            return;
        }
        using var temp = new TempDir();
        var dir = new { Path = System.IO.Path.Combine(temp.Path, "container") };
        // The engine keeps weights as FP16. Random weights under this model's sharp scores (normalised
        // queries and keys times 3.87) turn that rounding into 2e-3 of a logit, so both sides read a
        // checkpoint whose values are already FP16 values: what is left is the arithmetic.
        string rounded = System.IO.Path.Combine(temp.Path, "fp16-values");
        Directory.CreateDirectory(rounded);
        File.Copy(System.IO.Path.Combine(MuseGlimmerTests.Fixture, "config.json"), System.IO.Path.Combine(rounded, "config.json"));
        using (var st = SafetensorsFile.Open(System.IO.Path.Combine(MuseGlimmerTests.Fixture, "model.safetensors")))
        {
            var tensors = st.TensorNames.Order(StringComparer.Ordinal).Select(n =>
            {
                var info = st.GetTensor(n);
                var values = st.DecodeF32(info);
                var bytes = new byte[values.Length * 4];
                for (int i = 0; i < values.Length; i++)
                {
                    BitConverter.TryWriteBytes(bytes.AsSpan(i * 4), (float)(Half)values[i]);
                }
                return new TensorPayload { Name = n, Dtype = Dtype.F32, Shape = info.Shape, Data = bytes };
            }).ToList();
            SafetensorsWriter.Write(System.IO.Path.Combine(rounded, "model.safetensors"), tensors);
        }
        ModelToContainer.Encode(rounded, dir.Path, "tiny", MuseGlimmerTests.TextOnly);
        using var container = Vindex3Container.Open(dir.Path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store).With(null, null);
        var (ids, golden) = MuseGlimmerTests.Golden();
        // Three token streams of 28: the golden prompt and 12 more (past the window of 5 many
        // times over), and two others, so the sequences decoding together differ.
        var random = new Random(77);
        int[][] streams =
        [
            ids.Concat(Enumerable.Range(0, 12).Select(_ => random.Next(3, 126))).ToArray(),
            Enumerable.Range(0, 28).Select(_ => random.Next(3, 126)).ToArray(),
            Enumerable.Range(0, 28).Select(_ => random.Next(3, 126)).ToArray(),
        ];
        var reference = streams.Select(s => Cpu(plan, store, s)).ToArray();
        // Exact prompts agree with the CPU path to f32 rounding; the default rounds a prompt's
        // activations to BF16 (2e-2), as GpuEngineTests holds every other family.
        foreach (bool exact in new[] { true, false })
        foreach (var (format, rowTolerance) in new[] { ("f32", 1e-3), ("fp16", 2e-2) })
        {
            GpuEngine.RequestedKvFormat = format;   // read when the engine is made
            using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out string? reason)
                ?? throw new InvalidOperationException($"the device engine refused the plan: {reason}");
            gpu.ExactPrefill = exact;
            double tolerance = exact ? rowTolerance : 2e-2, worst = 0;
            // A prompt in two chunks of rows (512 + 288), the windows wrapped many times.
            var longPrompt = Enumerable.Range(0, 800).Select(i => streams[1][i % streams[1].Length]).ToArray();
            using (var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false })
            {
                AssertClose(gpu.Prefill(gpu.NewSequence(), longPrompt), cpu.Prefill(longPrompt).FirstRow().ToArray(),
                    $"{format}: 800-token prompt", tolerance, ref worst);
            }
            // A prompt of each length (1 .. 16, across the window and the full layer): its last logits,
            // and against Transformers too on the golden prompt.
            foreach (int length in new[] { 1, 2, 5, 6, 11, 16 })
            {
                var seq = gpu.NewSequence();
                var last = gpu.Prefill(seq, streams[0].AsSpan(0, length));
                AssertClose(last, reference[0][length - 1], $"{format}: {length}-token prompt", tolerance, ref worst);
                AssertClose(last, golden[length - 1], $"{format}: {length}-token prompt against Transformers (its weights are not rounded)", 2e-2, ref worst);
            }
            // A prompt, then one token at a time.
            var one = gpu.NewSequence();
            AssertClose(gpu.Prefill(one, streams[0].AsSpan(0, 7)), reference[0][6], $"{format}: prompt before steps", tolerance, ref worst);
            for (int t = 7; t < streams[0].Length; t++)
            {
                AssertClose(gpu.Step([one], [streams[0][t]])[0], reference[0][t], $"{format}: step at {t}", tolerance, ref worst);
            }
            // Three sequences with prompts of different lengths, then decoding together.
            int[] starts = [9, 3, 6];
            var seqs = starts.Select(_ => gpu.NewSequence()).ToArray();
            for (int s = 0; s < seqs.Length; s++)
            {
                AssertClose(gpu.Prefill(seqs[s], streams[s].AsSpan(0, starts[s])), reference[s][starts[s] - 1],
                    $"{format}: sequence {s}'s prompt", tolerance, ref worst);
            }
            for (int k = 0; k < 19; k++)
            {
                var tokens = seqs.Select((_, s) => streams[s][starts[s] + k]).ToArray();
                var rows = gpu.Step(seqs, tokens);
                for (int s = 0; s < seqs.Length; s++)
                {
                    AssertClose(rows[s], reference[s][starts[s] + k], $"{format}: sequence {s} of 3, step {k}", tolerance, ref worst);
                }
            }
            _output.WriteLine($"{format} rows, {(exact ? "exact" : "BF16")} prompts: worst difference {worst:G4} of the largest logit");
        }
        Assert.True(_over.Count == 0, string.Join("\n", _over));
    }
}
