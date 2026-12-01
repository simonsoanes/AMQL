using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Training over the architectures beyond the plain decoder, on the models of
/// <c>fixtures/arch-zoo</c> (each a family no AMQL code names, whose runtime logits
/// <see cref="ArchZooTests"/> checks against transformers): the training model's
/// logits against the inference runtime's, whole-model gradients against central
/// differences on the managed backend, with and without layer recomputation, and
/// the CUDA backend against the managed one.
/// </summary>
public class TrainArchTests
{
    private readonly ITestOutputHelper _output;

    public TrainArchTests(ITestOutputHelper output) => _output = output;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    /// <summary>The families covered here and what each one exercises.</summary>
    public static TheoryData<string> Families() => new()
    {
        "inkling2_loop",   // a depth loop, a block residual, message gates, conditioned attention, packed sigmoid-routed experts
        "mixtral",         // softmax routing, top-2 normalised
        "olmoe",           // softmax then select, unnormalised
        "qwen2_moe",       // a gated shared expert
        "qwen3_moe",       // dense and routed layers
        "gemma4-moe",      // experts beside a dense FFN, router input norm and scale, per-expert scale
        "qwen4_exp-tiny",  // hyper-connections, an n-gram embedding, block-sparse attention, a shared expert
        "qwen4_exp-nvfp4-tiny", // the same with its weights stored in NVFP4
    };

    internal sealed class Fixture : IDisposable
    {
        private readonly TempDir _dir = new();
        public Vindex3Container Container { get; }
        public OperandStore Store { get; }
        public ComponentOpPlan Plan { get; }
        public string Path { get; }

        public Fixture(string family)
        {
            Path = System.IO.Path.Combine(_dir.Path, "c");
            ModelToContainer.Encode(System.IO.Path.Combine(Zoo, family), Path, family,
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            Container = Vindex3Container.Open(Path);
            Store = Container.CreateOperandStore();
            Plan = Planner.Plan(Container, "target", Store);
        }

        public TrainableModel Model(IBackend backend, bool recompute = true, TrainSelection? selection = null) =>
            new(Plan, Store, backend, selection ?? new TrainSelection(), 64) { RecomputeLayers = recompute };

        public void Dispose()
        {
            Store.Dispose();
            Container.Dispose();
            _dir.Dispose();
        }
    }

    private static TokenBatch Batch(int[] ids, int seqs, int seq)
    {
        var input = new int[seqs * seq];
        var targets = new int[seqs * seq];
        for (int b = 0; b < seqs; b++)
        {
            for (int t = 0; t < seq; t++)
            {
                int k = (t + b * 5) % ids.Length;
                input[b * seq + t] = ids[k];
                targets[b * seq + t] = ids[(k + 1) % ids.Length];
            }
        }
        targets[1] = -1;
        return new TokenBatch { Ids = input, Targets = targets, Batch = seqs, Seq = seq };
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void Train_Forward_Matches_The_Inference_Runtime(string family)
    {
        using var f = new Fixture(family);
        Assert.Empty(TrainableModel.Unsupported(f.Plan));
        var (ids, _) = ArchZooTests.Golden(family);
        var expected = ArchZooTests.RunPrefill(f.Path, ids);
        using var model = f.Model(new CpuBackend(2));
        var got = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
        int vocab = expected[0].Length;
        double worst = 0;
        for (int t = 0; t < ids.Length; t++)
        {
            for (int i = 0; i < vocab; i++)
            {
                double e = expected[t][i], g = got[t * vocab + i];
                worst = Math.Max(worst, Math.Abs(e - g));
                Assert.True(Math.Abs(e - g) < 3e-4 + 1e-4 * Math.Abs(e), $"{family} position {t} logit {i}: runtime {e}, training {g}");
            }
        }
        _output.WriteLine($"{family}: worst logit difference {worst:G3}");
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void Train_Gradients_Match_Finite_Differences(string family)
    {
        using var f = new Fixture(family);
        var cpu = new CpuBackend(2);
        var (ids, _) = ArchZooTests.Golden(family);
        var batch = Batch(ids, 2, 9);
        float w = 1f / batch.TargetCount;

        // The recomputed and the kept backward agree; the finite differences check one of them.
        using var kept = f.Model(cpu, recompute: false);
        kept.Parameters.ZeroGrads();
        kept.Step(batch, w, backward: true);
        using var model = f.Model(cpu, recompute: true);
        model.Parameters.ZeroGrads();
        model.Step(batch, w, backward: true);
        foreach (var p in model.Parameters.Trainable)
        {
            var a = p.Grad!.ToArray();
            var b = kept.Parameters.Find(p.Key)!.Grad!.ToArray();
            for (int i = 0; i < a.Length; i++)
            {
                Assert.True(Math.Abs(a[i] - b[i]) <= 1e-5 + 1e-4 * Math.Abs(a[i]), $"{p.Key}[{i}]: recomputed {a[i]:G6}, kept {b[i]:G6}");
            }
        }

        // The perturbed passes keep the experts (and sparse keys) the gradient was taken
        // under: the choice itself is not differentiated, so a probe straddling a change of
        // choice would measure a jump, not a slope.
        model.Choices = new TrainableModel.ChoiceLog();
        model.Step(batch, w, backward: false);
        model.Choices.Replay = true;

        // Every parameter, its largest-gradient element and one more: so routers, shared
        // weights and the chosen experts are all probed where the gradient is not noise.
        var rng = new Random(11);
        int probed = 0, failed = 0;
        double worstRel = 0;
        var failures = new List<string>();
        foreach (var p in model.Parameters.Trainable.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            var values = p.Value.ToArray();
            var grad = p.Grad!.ToArray();
            int top = 0;
            for (int i = 1; i < grad.Length; i++)
            {
                if (Math.Abs(grad[i]) > Math.Abs(grad[top])) top = i;
            }
            if (grad[top] == 0)
            {
                continue;
            }
            foreach (int j in new[] { top, rng.Next(values.Length) })
            {
                float keep = values[j];
                double Numeric(double h)
                {
                    values[j] = (float)(keep + h);
                    cpu.Upload(p.Value, values);
                    double up = model.Step(batch, w, backward: false);
                    values[j] = (float)(keep - h);
                    cpu.Upload(p.Value, values);
                    double down = model.Step(batch, w, backward: false);
                    values[j] = keep;
                    cpu.Upload(p.Value, values);
                    return (up - down) / (2 * h);
                }
                double step = Math.Max(1e-3, 1e-3 * Math.Abs(keep));
                double numeric = Numeric(step);
                double err = Math.Abs(numeric - grad[j]);
                if (err > 2e-4 + 3e-2 * Math.Abs(numeric))
                {
                    // An f32 forward through many layers has ~1e-6 of rounding in the
                    // loss, which a small step turns into ~1e-3 of slope: try a step ten
                    // times larger (ten times less rounding, still small for the curvature).
                    double wider = Numeric(10 * step);
                    if (Math.Abs(wider - grad[j]) < err)
                    {
                        numeric = wider;
                        err = Math.Abs(numeric - grad[j]);
                    }
                }
                probed++;
                if (Math.Abs(grad[j]) > 1e-3)
                {
                    worstRel = Math.Max(worstRel, err / Math.Abs(grad[j]));
                }
                if (err > 2e-4 + 3e-2 * Math.Abs(numeric))
                {
                    failed++;
                    failures.Add($"{p.Key}[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6}");
                }
            }
        }
        _output.WriteLine($"{family}: {probed} probes, {failed} outside tolerance, worst relative error {worstRel:G3} where |g| > 1e-3");
        foreach (var line in failures.Take(40))
        {
            _output.WriteLine("  " + line);
        }
        // A length clip's kink can fall inside a probe's step; a systematic error cannot hide.
        Assert.True(failed <= Math.Max(1, probed / 100), $"{failed} of {probed} probes disagree:\n" + string.Join("\n", failures.Take(20)));
    }

    /// <summary>A few optimiser steps, exported as a patch: the runtime with the patch
    /// computes what the trained model does (packed experts, shared loop weights and all).</summary>
    [Theory]
    [InlineData("inkling2_loop")]
    [InlineData("qwen4_exp-tiny")]
    [InlineData("mixtral")]
    public void Train_Exported_Patch_Runs_As_Trained(string family)
    {
        using var f = new Fixture(family);
        // The runtime reads a hashed n-gram table a row at a time and refuses a patch on
        // it (a baked copy serves one), so the patch run leaves those tables as they are.
        using var model = f.Model(new CpuBackend(2), selection: TrainSelection.From(Array.Empty<string>(), new[] { "ngram_embedding" }));
        var rng = new Random(9);
        var sequences = Enumerable.Range(0, 6).Select(_ =>
        {
            var tokens = Enumerable.Range(0, 10).Select(_ => 3 + rng.Next(100)).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
        var state = new TrainState
        {
            Model = family,
            Options = new TrainOptions
            {
                Steps = 3, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = 2, Accumulate = 1,
                SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 0, Keep = 1,
            },
        };
        using var dir = new TempDir();
        var done = new Trainer(model, state, sequences, Array.Empty<TrainSequence>(), dir.Path, (_, _) => { }).Run(new PauseControl());
        Assert.True(done.Finished);
        Assert.All(done.History, h => Assert.True(double.IsFinite(h.Loss)));

        string patchPath = Path.Combine(dir.Path, "trained.safetensors");
        Assert.True(Trainer.ExportPatch(model, f.Store, null, patchPath, family) > 0);
        var patch = WeightPatch.Load(patchPath);
        var ids = ArchZooTests.Golden(family).Ids[..10];
        var trained = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
        using var session = new DecodeSession(f.Plan, f.Store, patch) { AllowGpuEngine = false };
        var served = new List<float>(session.Prefill(ids).FirstRow().ToArray());
        int vocab = served.Count;
        if (f.Plan.RunsByVisit)
        {
            served.Clear();
            using var stepped = new DecodeSession(f.Plan, f.Store, patch) { AllowGpuEngine = false };
            served.AddRange(stepped.Prefill([ids[0]]).FirstRow().ToArray());
            for (int t = 1; t < ids.Length; t++)
            {
                served.AddRange(stepped.Step(ids[t]).FirstRow().ToArray());
            }
            for (int i = 0; i < served.Count; i++)
            {
                Assert.True(Math.Abs(served[i] - trained[i]) < 5e-4 + 1e-4 * Math.Abs(served[i]), $"{family} logit {i}: served {served[i]}, trained {trained[i]}");
            }
            return;
        }
        // Prefill returns the last position's logits.
        int last = (ids.Length - 1) * vocab;
        for (int i = 0; i < vocab; i++)
        {
            Assert.True(Math.Abs(served[i] - trained[last + i]) < 5e-4 + 1e-4 * Math.Abs(served[i]), $"{family} logit {i}: served {served[i]}, trained {trained[last + i]}");
        }
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void Train_Cuda_Step_Matches_Cpu_Step(string family)
    {
        var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        using var f = new Fixture(family);
        if (f.Plan.Layers.Any(l => l.LinearAttention is { HeadVDim: var v } && v % 32 != 0))
        {
            // The device delta rule takes value heads a multiple of 32 wide (one warp per
            // 32 columns); these tiny models' are 16. Their other operators are checked
            // on the device one by one in TrainAutogradTests.
            gpu.Dispose();
            return;
        }
        var (ids, _) = ArchZooTests.Golden(family);
        var batch = Batch(ids, 3, 10);
        float w = 1f / batch.TargetCount;
        using var onCpu = f.Model(new CpuBackend(2));
        using var onGpu = f.Model(gpu);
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
}
