using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// The trainable model against the inference runtime it mirrors, its whole-model
/// gradients against finite differences, the CUDA backend against the managed one,
/// and a paused-and-resumed run against an uninterrupted one.
/// </summary>
public class TrainModelTests
{
    private const int Vocab = 40;
    private const int Hidden = 64;

    /// <summary>A hybrid Qwen 3.5-shaped checkpoint: linear attention, gated full attention with
    /// q/k norms and partial rotary, linear attention again; random f32 weights.</summary>
    internal static string WriteHybrid(string root)
    {
        string modelDir = Path.Combine(root, "model");
        Directory.CreateDirectory(modelDir);
        var rng = new Random(7);
        var tensors = new List<TensorPayload>();
        void T(string name, long[] shape, double scale, double centre = 0)
        {
            long n = shape.Aggregate(1L, (a, b) => a * b);
            var v = new float[n];
            for (long i = 0; i < n; i++)
            {
                v[i] = (float)(centre + (rng.NextDouble() * 2 - 1) * scale);
            }
            var bytes = new byte[n * 4];
            Buffer.BlockCopy(v, 0, bytes, 0, bytes.Length);
            tensors.Add(new TensorPayload { Name = name, Dtype = Dtype.F32, Shape = shape, Data = bytes });
        }
        const string p = "model.language_model";
        string[] types = { "linear_attention", "full_attention", "linear_attention" };
        T($"{p}.embed_tokens.weight", new long[] { Vocab, Hidden }, 0.5);
        for (int l = 0; l < types.Length; l++)
        {
            string L = $"{p}.layers.{l}";
            T($"{L}.input_layernorm.weight", new long[] { Hidden }, 0.1);
            T($"{L}.post_attention_layernorm.weight", new long[] { Hidden }, 0.1);
            T($"{L}.mlp.gate_proj.weight", new long[] { 96, Hidden }, 0.15);
            T($"{L}.mlp.up_proj.weight", new long[] { 96, Hidden }, 0.15);
            T($"{L}.mlp.down_proj.weight", new long[] { Hidden, 96 }, 0.1);
            if (types[l] == "linear_attention")
            {
                T($"{L}.linear_attn.in_proj_qkv.weight", new long[] { 192, Hidden }, 0.2);
                T($"{L}.linear_attn.in_proj_z.weight", new long[] { 128, Hidden }, 0.2);
                T($"{L}.linear_attn.in_proj_a.weight", new long[] { 4, Hidden }, 0.2);
                T($"{L}.linear_attn.in_proj_b.weight", new long[] { 4, Hidden }, 0.2);
                T($"{L}.linear_attn.conv1d.weight", new long[] { 192, 1, 4 }, 0.4);
                T($"{L}.linear_attn.A_log", new long[] { 4 }, 0.3);
                T($"{L}.linear_attn.dt_bias", new long[] { 4 }, 0.3);
                T($"{L}.linear_attn.norm.weight", new long[] { 32 }, 0.1, 1.0);
                T($"{L}.linear_attn.out_proj.weight", new long[] { Hidden, 128 }, 0.1);
            }
            else
            {
                T($"{L}.self_attn.q_proj.weight", new long[] { 128, Hidden }, 0.2);
                T($"{L}.self_attn.k_proj.weight", new long[] { 32, Hidden }, 0.2);
                T($"{L}.self_attn.v_proj.weight", new long[] { 32, Hidden }, 0.2);
                T($"{L}.self_attn.o_proj.weight", new long[] { Hidden, 64 }, 0.1);
                T($"{L}.self_attn.q_norm.weight", new long[] { 16 }, 0.1);
                T($"{L}.self_attn.k_norm.weight", new long[] { 16 }, 0.1);
            }
        }
        T($"{p}.norm.weight", new long[] { Hidden }, 0.1);
        SafetensorsWriter.Write(Path.Combine(modelDir, "model.safetensors"), tensors);
        File.WriteAllText(Path.Combine(modelDir, "config.json"), $$"""
            {
              "architectures": ["Qwen3_5ForConditionalGeneration"],
              "model_type": "qwen3_5",
              "tie_word_embeddings": true,
              "text_config": {
                "attention_bias": false,
                "attn_output_gate": true,
                "dtype": "float32",
                "head_dim": 16,
                "hidden_act": "silu",
                "hidden_size": {{Hidden}},
                "intermediate_size": 96,
                "layer_types": [{{string.Join(", ", types.Select(t => $"\"{t}\""))}}],
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 32,
                "max_position_embeddings": 512,
                "model_type": "qwen3_5_text",
                "num_attention_heads": 4,
                "num_hidden_layers": {{types.Length}},
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": true,
                "vocab_size": {{Vocab}},
                "rope_parameters": { "rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25 }
              }
            }
            """);
        string container = Path.Combine(root, "container");
        ModelToContainer.Encode(modelDir, container, modelId: "synth-hybrid");
        return container;
    }

    private static readonly int[] Ids = { 3, 17, 5, 22, 9, 31, 1, 12, 7, 26, 4 };

    private static TokenBatch Batch(int seqs = 2)
    {
        int seq = Ids.Length - 1;
        var ids = new int[seqs * seq];
        var targets = new int[seqs * seq];
        for (int b = 0; b < seqs; b++)
        {
            for (int t = 0; t < seq; t++)
            {
                int k = (t + b * 3) % Ids.Length;
                ids[b * seq + t] = Ids[k];
                targets[b * seq + t] = Ids[(k + 1) % Ids.Length];
            }
        }
        targets[0] = -1;     // a position that learns nothing
        return new TokenBatch { Ids = ids, Targets = targets, Batch = seqs, Seq = seq };
    }

    [Fact]
    public void Forward_Matches_The_Inference_Runtime()
    {
        using var dir = new TempDir();
        string path = WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Empty(TrainableModel.Unsupported(plan));

        var rt = new GenericRuntime(plan, store);
        var ids = Ids[..10];
        var positions = Enumerable.Range(0, ids.Length).ToArray();
        var hidden = rt.Embed(ids);
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = rt.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
        }
        var expected = rt.FinalNormAndHead(hidden).Data;

        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16);
        var got = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < got.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - got[i]) < 2e-4 + 1e-4 * Math.Abs(expected[i]), $"logit {i}: runtime {expected[i]}, training {got[i]}");
        }
    }

    /// <summary>Parameters probed by the whole-model gradient check: one of each kind.</summary>
    private static readonly string[] Probed =
    {
        "target.embedding/weight",
        "target.decoder_stack/0.linear_attn.in_proj_qkv.weight",
        "target.decoder_stack/0.linear_attn.in_proj_a.weight",
        "target.decoder_stack/0.linear_attn.A_log",
        "target.decoder_stack/0.linear_attn.conv1d.weight",
        "target.decoder_stack/0.linear_attn.norm.weight",
        "target.decoder_stack/1.self_attn.q_proj.weight",
        "target.decoder_stack/1.self_attn.k_norm.weight",
        "target.decoder_stack/2.mlp.down_proj.weight",
        "target.final_norm/weight",
    };

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Whole_Model_Gradients_Match_Finite_Differences(bool recompute)
    {
        using var dir = new TempDir();
        string path = WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 16) { RecomputeLayers = recompute };
        var batch = Batch();
        float w = 1f / batch.TargetCount;
        model.Parameters.ZeroGrads();
        model.Step(batch, w, backward: true);
        var rng = new Random(3);
        int checkedCount = 0;
        foreach (var key in Probed)
        {
            var p = model.Parameters.Find(key);
            if (p is null)
            {
                // Names follow the encoder's objects; report what exists rather than silently skipping.
                Assert.Fail($"no parameter '{key}'; have: {string.Join(", ", model.Parameters.All.Select(a => a.Key).Take(12))}");
            }
            var values = p.Value.ToArray();
            var grad = p.Grad!.ToArray();
            for (int s = 0; s < 3; s++)
            {
                int j = key.EndsWith("embedding/weight") ? Ids[rng.Next(Ids.Length)] * Hidden + rng.Next(Hidden) : rng.Next(values.Length);
                float keep = values[j];
                double h = 2e-3;
                values[j] = (float)(keep + h);
                cpu.Upload(p.Value, values);
                double up = model.Step(batch, w, backward: false);
                values[j] = (float)(keep - h);
                cpu.Upload(p.Value, values);
                double down = model.Step(batch, w, backward: false);
                values[j] = keep;
                cpu.Upload(p.Value, values);
                double numeric = (up - down) / (2 * h);
                Assert.True(Math.Abs(numeric - grad[j]) <= 2e-3 + 3e-2 * Math.Abs(numeric),
                    $"{key}[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6}");
                checkedCount++;
            }
        }
        Assert.Equal(Probed.Length * 3, checkedCount);
    }

    [Fact]
    public void Cuda_Step_Matches_Cpu_Step()
    {
        var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        using var dir = new TempDir();
        string path = WriteHybrid(dir.Path);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var batch = Batch(3);
        float w = 1f / batch.TargetCount;
        using var onCpu = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16);
        using var onGpu = new TrainableModel(plan, store, gpu, new TrainSelection(), 16);
        onCpu.Parameters.ZeroGrads();
        onGpu.Parameters.ZeroGrads();
        double lc = onCpu.Step(batch, w, true);
        double lg = onGpu.Step(batch, w, true);
        Assert.Equal(lc, lg, 4);
        foreach (var pc in onCpu.Parameters.Trainable)
        {
            var pg = onGpu.Parameters.Find(pc.Key)!;
            var a = pc.Grad!.ToArray();
            var b = pg.Grad!.ToArray();
            double scale = Math.Max(1e-4, a.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < a.Length; i++)
            {
                Assert.True(Math.Abs(a[i] - b[i]) <= 3e-3 * scale + 1e-6, $"{pc.Key}[{i}]: cpu {a[i]:G6}, cuda {b[i]:G6}");
            }
        }
        gpu.Dispose();
    }

    internal static List<TrainSequence> Sequences()
    {
        var rng = new Random(9);
        return Enumerable.Range(0, 12).Select(_ =>
        {
            int n = 6 + rng.Next(8);
            var tokens = Enumerable.Range(0, n).Select(_ => rng.Next(Vocab)).ToArray();
            var learn = tokens.Select((_, i) => i >= 2).ToArray();
            return new TrainSequence(tokens, learn);
        }).ToList();
    }

    private static TrainState RunTrainer(string container, string outDir, int steps, int stopAfter, TrainState? resumeFrom)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        TrainState state;
        if (resumeFrom is not null)
        {
            string latest = Trainer.LatestCheckpoint(outDir)!;
            state = Trainer.ReadState(latest);
            Trainer.Restore(model, latest, moments: true);
        }
        else
        {
            state = new TrainState
            {
                Model = "synth-hybrid",
                Options = new TrainOptions
                {
                    Steps = steps, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = 2, Accumulate = 2,
                    SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 0, Keep = 1,
                },
            };
        }
        var pause = new PauseControl();
        var trainer = new Trainer(model, state, Sequences(), Array.Empty<TrainSequence>(), outDir, (kind, _) =>
        {
            if (kind == "step" && state.Step >= stopAfter)
            {
                pause.Request("test");
            }
        });
        return trainer.Run(pause);
    }

    [Fact]
    public void A_Paused_And_Resumed_Run_Ends_Where_An_Unbroken_One_Does()
    {
        using var dir = new TempDir();
        string container = WriteHybrid(dir.Path);
        string straight = Path.Combine(dir.Path, "straight");
        string broken = Path.Combine(dir.Path, "broken");

        var s1 = RunTrainer(container, straight, steps: 4, stopAfter: 99, resumeFrom: null);
        Assert.True(s1.Finished);
        Assert.True(s1.History[^1].Loss < s1.History[0].Loss, "four steps at this rate lower the loss");

        var p1 = RunTrainer(container, broken, steps: 4, stopAfter: 2, resumeFrom: null);
        Assert.False(p1.Finished);
        Assert.Equal(2, p1.Step);
        Assert.Equal("test", p1.StoppedBecause);
        var p2 = RunTrainer(container, broken, steps: 4, stopAfter: 99, resumeFrom: p1);
        Assert.True(p2.Finished);
        Assert.Equal(4, p2.Step);

        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(s1.History[i].Loss, p2.History[i].Loss, 6);
        }
        using var a = SafetensorsFile.Open(Path.Combine(Trainer.LatestCheckpoint(straight)!, Trainer.WeightsFile));
        using var b = SafetensorsFile.Open(Path.Combine(Trainer.LatestCheckpoint(broken)!, Trainer.WeightsFile));
        foreach (var name in a.TensorNames)
        {
            var va = a.DecodeF32(a.Tensors[name]);
            var vb = b.DecodeF32(b.Tensors[name]);
            for (int i = 0; i < va.Length; i++)
            {
                Assert.True(Math.Abs(va[i] - vb[i]) <= 1e-6 + 1e-5 * Math.Abs(va[i]), $"{name}[{i}]: {va[i]} vs {vb[i]}");
            }
        }
    }

    [Fact]
    public void The_Exported_Patch_Runs_As_Trained()
    {
        using var dir = new TempDir();
        string container = WriteHybrid(dir.Path);
        string outDir = Path.Combine(dir.Path, "run");
        RunTrainer(container, outDir, steps: 3, stopAfter: 99, resumeFrom: null);

        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        Trainer.Restore(model, Trainer.LatestCheckpoint(outDir)!, moments: false);
        string patchPath = Path.Combine(dir.Path, "trained.safetensors");
        int written = Trainer.ExportPatch(model, store, null, patchPath, "synth-hybrid");
        Assert.True(written > 10);

        var patch = WeightPatch.Load(patchPath);
        var rt = new GenericRuntime(plan, store, patch);
        var ids = Ids[..8];
        var positions = Enumerable.Range(0, ids.Length).ToArray();
        var hidden = rt.Embed(ids);
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = rt.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
        }
        var served = rt.FinalNormAndHead(hidden).Data;
        var trained = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
        for (int i = 0; i < served.Length; i++)
        {
            Assert.True(Math.Abs(served[i] - trained[i]) < 5e-4 + 1e-4 * Math.Abs(served[i]), $"logit {i}: served {served[i]}, trained {trained[i]}");
        }
    }
}
