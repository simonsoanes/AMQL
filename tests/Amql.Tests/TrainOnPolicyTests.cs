using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// On-policy distillation: the importance-weighted policy-gradient loss against an independent formula over the
/// logits, its gradients against central differences and against cross-entropy where the two must agree, CUDA against
/// CPU; the sampler and teacher's log-probabilities against the trainer's; and a short run that brings the student's
/// reverse KL to a teacher down.
/// </summary>
public class TrainOnPolicyTests
{
    private const int Vocab = 40;

    private static (Vindex3Container Container, OperandStore Store, ComponentOpPlan Plan) Open(string path)
    {
        var container = Vindex3Container.Open(path);
        var store = container.CreateOperandStore();
        return (container, store, Planner.Plan(container, "target", store));
    }

    /// <summary>Two sequences of 10 inputs; targets on the second half of each (a "completion"), with advantages of
    /// both signs and sample log-probabilities near the trainer's own (so the ratios are near, not at, 1).</summary>
    private static TokenBatch PolicyBatch(TrainableModel model, int seed, Func<int, float>? advantage = null, double ratioNoise = 0.3)
    {
        var rng = new Random(seed);
        const int seq = 10, n = 2;
        var ids = new int[n * seq];
        var targets = new int[n * seq];
        Array.Fill(targets, -1);
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = rng.Next(Vocab);
        }
        for (int b = 0; b < n; b++)
        {
            for (int t = seq / 2; t < seq; t++)
            {
                targets[b * seq + t] = t + 1 < seq ? ids[b * seq + t + 1] : rng.Next(Vocab);
            }
        }
        var plain = new TokenBatch { Ids = ids, Targets = targets, Batch = n, Seq = seq };
        var lp = TargetLogprobs(model, plain);
        var advantages = new float[ids.Length];
        var sampled = new float[ids.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            if (targets[i] >= 0)
            {
                advantages[i] = advantage?.Invoke(i) ?? (float)(rng.NextDouble() * 4 - 2);
                sampled[i] = (float)(lp[i] + (rng.NextDouble() * 2 - 1) * ratioNoise);
            }
        }
        return new TokenBatch { Ids = ids, Targets = targets, Batch = n, Seq = seq, Advantages = advantages, SampleLogprobs = sampled };
    }

    /// <summary>log softmax of the trainer's logits at each target, in double, from <see cref="TrainableModel.Logits"/>
    /// (no loss code involved).</summary>
    private static double[] TargetLogprobs(TrainableModel model, TokenBatch batch)
    {
        var logits = model.Logits(new TokenBatch { Ids = batch.Ids, Targets = new int[batch.Ids.Length], Batch = batch.Batch, Seq = batch.Seq });
        var result = new double[batch.Ids.Length];
        for (int i = 0; i < batch.Ids.Length; i++)
        {
            if (batch.Targets[i] < 0)
            {
                continue;
            }
            var row = logits.AsSpan(i * Vocab, Vocab);
            double max = double.NegativeInfinity;
            foreach (float x in row) max = Math.Max(max, x);
            double sum = 0;
            foreach (float x in row) sum += Math.Exp(x - max);
            result[i] = row[batch.Targets[i]] - (max + Math.Log(sum));
        }
        return result;
    }

    [Fact]
    public void The_Surrogate_Is_The_Importance_Weighted_Policy_Loss()
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16);
        var batch = PolicyBatch(model, 11);
        const float c = 0.05f;
        var lp = TargetLogprobs(model, batch);
        double expected = 0;
        for (int i = 0; i < batch.Ids.Length; i++)
        {
            if (batch.Targets[i] >= 0)
            {
                expected -= c * batch.Advantages![i] * Math.Exp(lp[i] - batch.SampleLogprobs![i]);
            }
        }
        double got = model.Step(batch, c, backward: false);
        Assert.True(Math.Abs(got - expected) <= 1e-5 + 1e-4 * Math.Abs(expected), $"surrogate {got:G8}, formula {expected:G8}");
    }

    private static readonly string[] Probed =
    {
        "target.embedding/weight",
        "target.decoder_stack/0.linear_attn.in_proj_qkv.weight",
        "target.decoder_stack/1.self_attn.q_proj.weight",
        "target.decoder_stack/2.mlp.down_proj.weight",
        "target.final_norm/weight",
    };

    [Fact]
    public void Policy_Gradients_Match_Finite_Differences()
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        var batch = PolicyBatch(model, 5);
        float w = 1f / batch.TargetCount;
        model.Parameters.ZeroGrads();
        model.Step(batch, w, backward: true);
        var rng = new Random(3);
        int checkedCount = 0;
        foreach (var key in Probed)
        {
            var p = model.Parameters.Find(key) ?? throw new InvalidOperationException($"no parameter '{key}'");
            var values = p.Value.ToArray();
            var grad = p.Grad!.ToArray();
            // The largest-gradient element and two random ones; the absolute tolerance is 1% of the tensor's largest
            // gradient (with a floor for f32 noise in the difference quotient), so a small element is still checked.
            int largest = Enumerable.Range(0, grad.Length).MaxBy(j => Math.Abs(grad[j]));
            double absTol = Math.Max(5e-5, 1e-2 * Math.Abs(grad[largest]));
            foreach (int j in new[] { largest, rng.Next(values.Length), rng.Next(values.Length) })
            {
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
                Assert.True(Math.Abs(numeric - grad[j]) <= absTol + 3e-2 * Math.Abs(numeric),
                    $"{key}[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6} (largest {grad[largest]:G4})");
                checkedCount++;
            }
        }
        Assert.Equal(Probed.Length * 3, checkedCount);
    }

    /// <summary>With A = +1 and the sampler's log-probabilities the trainer's own (ratio 1), the surrogate's gradient is
    /// exactly cross-entropy's (imitating the sample is supervised training on it): d(−c·A·r)/dℓ = −c, and ℓ = −CE, so
    /// the derivative in CE is c. Checked on each backend there is.</summary>
    [Fact]
    public void At_Ratio_One_And_Advantage_One_The_Gradient_Is_Cross_Entropy()
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        var backends = new List<IBackend> { new CpuBackend(2) };
        if (CudaBackend.TryCreate(out _) is { } gpu)
        {
            backends.Add(gpu);
        }
        foreach (var backend in backends)
        {
            using var model = new TrainableModel(plan, store, backend, new TrainSelection(), 16);
            var pg = PolicyBatch(model, 9, advantage: _ => 1f, ratioNoise: 0);
            // The trainer's own log-probabilities, from the trainer's own loss path (weight 1, per row).
            var own = new float[pg.Ids.Length];
            var lp = TargetLogprobs(model, pg);
            for (int i = 0; i < own.Length; i++)
            {
                own[i] = (float)lp[i];
            }
            pg = new TokenBatch { Ids = pg.Ids, Targets = pg.Targets, Batch = pg.Batch, Seq = pg.Seq, Advantages = pg.Advantages, SampleLogprobs = own };
            var ce = new TokenBatch { Ids = pg.Ids, Targets = pg.Targets, Batch = pg.Batch, Seq = pg.Seq };
            float w = 1f / ce.TargetCount;
            model.Parameters.ZeroGrads();
            model.Step(ce, w, backward: true);
            var ceGrads = model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Grad!.ToArray());
            model.Parameters.ZeroGrads();
            double surrogate = model.Step(pg, w, backward: true);
            // The surrogate is then −c·Σ r ≈ −1 (minus the mean of the ratios).
            Assert.True(Math.Abs(surrogate + 1) < 1e-3, $"{backend.Describe()}: surrogate {surrogate}");
            foreach (var p in model.Parameters.Trainable)
            {
                var a = ceGrads[p.Key];
                var b = p.Grad!.ToArray();
                double scale = Math.Max(1e-6, a.Max(v => Math.Abs((double)v)));
                for (int i = 0; i < a.Length; i++)
                {
                    // r = exp(ℓ − s) is 1 to f32 rounding of ℓ: the gradients agree to that.
                    Assert.True(Math.Abs(a[i] - b[i]) <= 1e-4 * scale + 1e-8, $"{backend.Describe()} {p.Key}[{i}]: cross-entropy {a[i]:G6}, policy {b[i]:G6}");
                }
            }
        }
        foreach (var backend in backends.OfType<IDisposable>())
        {
            backend.Dispose();
        }
    }

    [Fact]
    public void Cuda_Policy_Step_Matches_Cpu()
    {
        var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        using var onCpu = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16);
        using var onGpu = new TrainableModel(plan, store, gpu, new TrainSelection(), 16);
        var batch = PolicyBatch(onCpu, 21);
        float w = 1f / batch.TargetCount;
        onCpu.Parameters.ZeroGrads();
        onGpu.Parameters.ZeroGrads();
        double lc = onCpu.Step(batch, w, true);
        double lg = onGpu.Step(batch, w, true);
        Assert.Equal(lc, lg, 4);
        foreach (var pc in onCpu.Parameters.Trainable)
        {
            var a = pc.Grad!.ToArray();
            var b = onGpu.Parameters.Find(pc.Key)!.Grad!.ToArray();
            double scale = Math.Max(1e-4, a.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < a.Length; i++)
            {
                Assert.True(Math.Abs(a[i] - b[i]) <= 3e-3 * scale + 1e-6, $"{pc.Key}[{i}]: cpu {a[i]:G6}, cuda {b[i]:G6}");
            }
        }
        gpu.Dispose();
    }

    /// <summary>A patch over every weight of the hybrid: a deterministic perturbation, so the "teacher" is another
    /// model with the same vocabulary.</summary>
    private static WeightPatch Perturbation(TrainableModel model, OperandStore store, double scale, int seed)
    {
        var rng = new Random(seed);
        var entries = new List<WeightPatchEntry>();
        foreach (var p in model.Parameters.Trainable)
        {
            var baseValues = store.ResolveWidened(p.Ref, SegmentRead.Once).Values;
            var delta = baseValues.Select(v => (float)((rng.NextDouble() * 2 - 1) * scale * (Math.Abs(v) + 0.05))).ToArray();
            entries.Add(new WeightPatchEntry(p.Ref.ObjectId, p.Ref.TensorName, p.Shape, delta));
        }
        return WeightPatch.FromEntries(entries);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void The_Policy_Scores_As_The_Trainer_Computes(bool gpu)
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        using var policy = TokenPolicy.Open(plan, store, null, gpu);
        if (gpu && policy.Device != "gpu")
        {
            return;   // no device engine here (or it does not run this plan): the managed case covers the CPU
        }
        int[] prompt = { 3, 17, 5, 22 };
        int[] completion = { 9, 31, 1, 12, 7, 26 };
        var scored = policy.Score([(prompt, completion)])[0];
        var all = prompt.Concat(completion).ToArray();
        var targets = Enumerable.Repeat(-1, all.Length - 1).ToArray();
        for (int j = 0; j < completion.Length; j++)
        {
            targets[prompt.Length - 1 + j] = completion[j];
        }
        var lp = TargetLogprobs(model, new TokenBatch { Ids = all[..^1], Targets = targets, Batch = 1, Seq = all.Length - 1 });
        for (int j = 0; j < completion.Length; j++)
        {
            double expected = lp[prompt.Length - 1 + j];
            Assert.True(Math.Abs(scored[j] - expected) <= (gpu ? 2e-3 : 2e-4), $"token {j}: policy {scored[j]:G6}, trainer {expected:G6}");
        }
        // A sample's own log-probabilities are what scoring its tokens gives (the same code path: this checks the
        // sampling bookkeeping, not the numbers, which the trainer comparison above does).
        var samples = policy.Sample([prompt, prompt], [6, 6], new HashSet<int>(), new Random(4));
        var rescored = policy.Score(samples.Select(s => (prompt, s.Tokens)).ToList());
        for (int i = 0; i < samples.Count; i++)
        {
            Assert.Equal(6, samples[i].Tokens.Length);
            for (int j = 0; j < 6; j++)
            {
                Assert.True(Math.Abs(samples[i].Logprobs[j] - rescored[i][j]) <= 1e-4, $"sample {i} token {j}: {samples[i].Logprobs[j]} vs {rescored[i][j]}");
            }
        }
    }

    /// <summary>
    /// The whole loop on the CPU: the student (the hybrid) distilled toward a teacher (the hybrid with every weight
    /// perturbed). The reverse KL must fall well below its start; each step's surrogate must equal its rollout's
    /// reverse KL (the ratios are 1: the sampler holds the weights trained); and at the end the sampler must score as
    /// the trainer computes.
    /// </summary>
    [Fact]
    public void Distillation_Brings_The_Reverse_Kl_Down()
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(4), new TrainSelection(), 24) { RecomputeLayers = true };
        using var teacher = TokenPolicy.Open(plan, store, Perturbation(model, store, 0.6, 99), gpu: false);
        var prompts = new[] { new[] { 3, 17, 5 }, new[] { 22, 9 }, new[] { 31, 1, 12, 7 }, new[] { 26, 4, 3 } }
            .Select(p => new TrainSequence(p, new bool[p.Length])).ToList();
        var records = new List<RolloutRecord>();
        double maxLogRatio = 0;
        int ratioSteps = 0;
        void Log(string kind, object payload)
        {
            if (payload is RolloutRecord r)
            {
                records.Add(r);
            }
            if (kind == "ratios")
            {
                maxLogRatio = Math.Max(maxLogRatio, (double)payload.GetType().GetProperty("maxAbsLogRatio")!.GetValue(payload)!);
                ratioSteps++;
            }
        }
        var options = new OnPolicyOptions { Samples = 4, MaxNewTokens = 8, SyncEvery = 1 };
        using var distil = new OnPolicyDistiller(model, plan, store, null, teacher, prompts, new HashSet<int>(), 24, 1234, gpu: false, options, Log);
        var state = new TrainState
        {
            Options = new TrainOptions
            {
                Steps = 150, LearningRate = 1e-3, MinLearningRate = 1e-3, WarmupSteps = 0, Schedule = LrSchedule.Constant,
                Batch = 4, Accumulate = 1, SeqLen = 24, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 50, Teacher = "test", OnPolicy = options,
            },
        };
        var trainer = new Trainer(model, state, prompts, prompts, Path.Combine(dir.Path, "run"), Log)
        {
            Batches = distil.Rollout,
            Evaluation = () => distil.Evaluate(prompts),
        };
        double before = distil.Evaluate(prompts, samples: 64);
        var final = trainer.Run(new PauseControl());
        double after = distil.Evaluate(prompts, samples: 64);
        Assert.True(final.Finished);
        Assert.Equal(150, records.Count);
        // Measured with 64 continuations of each prompt, with a fixed seed (1.05 -> 0.37 after 300 steps when this
        // was written; 150 steps here). The rollouts' own estimate is noisy: only that the last ten average below the
        // first ten.
        Assert.True(after < 0.6 * before, $"64-sample reverse KL {before:F4} -> {after:F4}");
        double early = records.Take(10).Average(r => r.ReverseKl), late = records.TakeLast(10).Average(r => r.ReverseKl);
        Assert.True(late < early, $"rollout reverse KL {early:F4} -> {late:F4}");
        // Token by token, the sampler's log-probabilities are the trainer's (both f32 here, the same weights).
        Assert.Equal(150, ratioSteps);
        Assert.True(maxLogRatio < 1e-4, $"largest |log r| {maxLogRatio:G4}");
        // The sampler holds the weights being trained, so each ratio is 1 to rounding and the step's surrogate is the
        // rollout's mean reverse KL: −Σ c·A·r = mean(log π_sampler − log π_teacher).
        for (int i = 0; i < 150; i++)
        {
            Assert.True(Math.Abs(final.History[i].Loss - records[i].ReverseKl) <= 1e-3 * Math.Max(1, Math.Abs(records[i].ReverseKl)),
                $"step {i + 1}: surrogate {final.History[i].Loss:G6}, reverse KL {records[i].ReverseKl:G6}");
        }

        // The distiller's own sampler holds the trained weights: it scores as the trainer computes.
        _ = distil.Evaluate(prompts);   // puts the current weights in, as before a rollout
        int[] prompt = { 3, 17, 5 };
        int[] completion = { 9, 31, 1 };
        var scored = distil.Sampler.Score([(prompt, completion)])[0];
        var all = prompt.Concat(completion).ToArray();
        var lp = TargetLogprobs(model, new TokenBatch { Ids = all[..^1], Targets = new[] { -1, -1, 9, 31, 1 }, Batch = 1, Seq = all.Length - 1 });
        for (int j2 = 0; j2 < completion.Length; j2++)
        {
            Assert.True(Math.Abs(scored[j2] - lp[2 + j2]) <= 2e-4, $"token {j2}: sampler {scored[j2]:G6}, trainer {lp[2 + j2]:G6}");
        }
    }
}
