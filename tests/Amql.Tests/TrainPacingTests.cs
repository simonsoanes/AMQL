using Amql.Inference;
using Amql.Inference.Scheduling;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A run on the GPU paced by the governor (docs/gpu-governor.md) against the same run unpaced: the pacer only decides
/// when work is queued, so what is trained (weights, moments, losses) is bit for bit the same, with the run stopped
/// between its kernels many times on the way through forward, backward, optimiser, evaluation and checkpoint work.
/// Skips without a CUDA device.
/// </summary>
public class TrainPacingTests
{
    private static (TrainState State, string Checkpoint) Run(string container, string outDir, GpuPacer? pacer)
    {
        using var gpu = CudaBackend.TryCreate(out _)!;
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        gpu.Pacer = pacer;
        // The embedding's backward adds its rows' gradients with atomics, in no fixed order, so two runs that train it
        // differ in its last bits paced or not: frozen here, so that any difference would be pacing's.
        using var model = new TrainableModel(plan, store, gpu,
            new TrainSelection { Exclude = [new System.Text.RegularExpressions.Regex("embedding")] }, 32);
        var state = new TrainState
        {
            Model = "synth-hybrid",
            Options = new TrainOptions
            {
                Steps = 6, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = 2, Accumulate = 2,
                SeqLen = 16, SaveEvery = 2, SaveMinutes = 0, EvalEvery = 2, ClipNorm = 1, Keep = 2,
            },
        };
        var eval = TrainModelTests.Sequences().Take(3).ToList();
        var trainer = new Trainer(model, state, TrainModelTests.Sequences(), eval, outDir, (_, _) => { });
        var final = trainer.Run(new PauseControl());
        gpu.Pacer = null;
        return (final, Trainer.LatestCheckpoint(outDir)!);
    }

    private static void SameFiles(string a, string b)
    {
        Assert.Equal(Directory.EnumerateFiles(a).Select(Path.GetFileName).Order(), Directory.EnumerateFiles(b).Select(Path.GetFileName).Order());
        foreach (string file in Directory.EnumerateFiles(a).Select(Path.GetFileName).Where(f => f != Trainer.StateFile)!)
        {
            if (File.ReadAllBytes(Path.Combine(a, file!)).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(b, file!))))
            {
                continue;
            }
            string what = "";
            if (file!.EndsWith(".safetensors", StringComparison.Ordinal))
            {
                using var x = Amql.Safetensors.SafetensorsFile.Open(Path.Combine(a, file));
                using var y = Amql.Safetensors.SafetensorsFile.Open(Path.Combine(b, file));
                what = string.Join("; ", x.TensorNames.Where(n => !x.DecodeF32(x.Tensors[n]).SequenceEqual(y.DecodeF32(y.Tensors[n])))
                    .Select(n => $"{n}: max |d| {x.DecodeF32(x.Tensors[n]).Zip(y.DecodeF32(y.Tensors[n])).Max(p => Math.Abs(p.First - p.Second)):G3}").Take(8));
            }
            Assert.Fail($"{file} differs between {a} and {b}: {what}");
        }
    }

    [Fact]
    public void A_paced_run_trains_bit_for_bit_what_an_unpaced_one_does()
    {
        using var probe = CudaBackend.TryCreate(out _);
        if (probe is null)
        {
            return;
        }
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        var (plain, plainAt) = Run(container, Path.Combine(dir.Path, "plain"), null);
        var (again, againAt) = Run(container, Path.Combine(dir.Path, "again"), null);
        // The baseline first: two unpaced runs agree, or pacing could not be judged by its result.
        SameFiles(plainAt, againAt);

        // A reply open and answering: training gets a small share, and a unit of no time, so the pacer drains and
        // waits at every point: after every kernel, copy and fill of every phase.
        var governor = new GpuGovernor { Options = new GpuGovernorOptions { LightUnitMs = 0 } };
        using var reply = governor.Open(GpuWork.Interactive);
        reply.Answers();
        using var pacer = new GpuPacer(governor);
        var (paced, pacedAt) = Run(container, Path.Combine(dir.Path, "paced"), pacer);

        Assert.True(pacer.Drains >= 1000 && pacer.WaitedSeconds > 0, $"the run was hardly paced: {pacer.Drains} drains, {pacer.WaitedSeconds:F3} s waited");
        Assert.Equal(GpuCondition.Light, governor.Next().Condition);
        SameFiles(plainAt, pacedAt);
        Assert.Equal(plain.History.Select(h => h.Loss), paced.History.Select(h => h.Loss));
        Assert.Equal(plain.History.Select(h => h.Eval), paced.History.Select(h => h.Eval));
        Assert.True(paced.Finished);
    }

    [Fact]
    public void Work_queued_on_another_thread_is_not_paced()
    {
        var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        var governor = new GpuGovernor();
        using var pacer = new GpuPacer(governor);
        gpu.Pacer = pacer;
        var t = gpu.Zeros(4, 4);
        long before = pacer.Drains;
        var other = new Thread(() =>
        {
            for (int i = 0; i < 2000; i++)
            {
                gpu.Fill(t, i);
            }
        });
        other.Start();
        other.Join();
        Assert.Equal(before, pacer.Drains);
        gpu.Release(t);
        gpu.Pacer = null;
        gpu.Dispose();
    }
}
