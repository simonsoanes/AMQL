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
    private static (TrainState State, string Checkpoint) Run(string container, string outDir, GpuPacer? pacer,
        Func<CudaBackend, TrainableModel, IDisposable?>? govern = null, Action<int>? stepped = null,
        Optimizer optimizer = Optimizer.AdamW, StateFormat format = StateFormat.F32)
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
                Optimizer = optimizer, OptimizerState = format,
            },
        };
        var eval = TrainModelTests.Sequences().Take(3).ToList();
        using var governed = govern?.Invoke(gpu, model);
        var trainer = new Trainer(model, state, TrainModelTests.Sequences(), eval, outDir, (kind, _) =>
        {
            if (kind == "step")
            {
                stepped?.Invoke(state.Step);
            }
        });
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
        var governor = new GpuGovernor { Options = new GpuGovernorOptions { ShareWithReplies = true, LightUnitMs = 0 } };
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

    [Fact]
    public void The_trainer_queues_on_a_stream_of_the_lowest_priority_the_device_has()
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        var (priority, least, greatest) = gpu.StreamPriority();
        Assert.Equal(least, priority);
        Assert.True(least >= greatest, $"range {least}..{greatest}");
        // An engine's stream is made one level below the highest, which is the micromodels': where the device has a
        // range, the GPU schedules its waiting blocks after theirs and before the trainer's (a lower number is a
        // higher priority).
        Assert.Equal(least - greatest >= 2 ? greatest + 1 : greatest, GpuEngine.ServingStreamPriority());
    }

    // ── memory (GovernedMemory) ──────────────────────────────────────────

    [Fact]
    public void Parked_state_frees_its_device_memory_and_comes_back_bit_for_bit_when_read()
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        var rng = new Random(3);
        var values = Enumerable.Range(0, 3 * 1024 * 1024).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var t = gpu.Alloc(3 * 1024, 1024);
        gpu.Upload(t, values);
        long held = gpu.AllocatedBytes;
        long freed = gpu.Park(t);
        Assert.Equal(12L << 20, freed);
        Assert.Equal(held - freed, gpu.AllocatedBytes);
        Assert.Equal(freed, gpu.ParkedBytes);
        Assert.Equal(0, gpu.Park(t));                       // once
        Assert.Equal(values, t.ToArray());                  // read where it is: still parked
        Assert.Equal(freed, gpu.ParkedBytes);
        var copy = gpu.Alloc(3 * 1024, 1024);
        gpu.Copy(t, copy);                                  // a kernel reads it: back on the device
        Assert.Equal(0, gpu.ParkedBytes);
        Assert.Equal(values, copy.ToArray());
        Assert.Equal(values, t.ToArray());
        gpu.Park(t);
        Assert.Equal(values.Take(1024), t.View(3 * 1024 * 1024, 1).ToArray().Take(1024));   // a view reads it back
        Assert.Equal(0, gpu.ParkedBytes);
        gpu.Park(t);
        gpu.Fill(t, 2f);                                    // written while parked: back first, then filled
        Assert.All(t.ToArray(), v => Assert.Equal(2f, v));
        gpu.Park(t);
        gpu.Upload(t, values);
        Assert.Equal(values, t.ToArray());
        gpu.Park(t);
        t.Dispose();                                        // disposed while parked: nothing left counted
        Assert.Equal(0, gpu.ParkedBytes);
        copy.Dispose();
    }

    [Theory]
    [InlineData(Optimizer.AdamW, StateFormat.F32)]
    [InlineData(Optimizer.AdamW, StateFormat.Blockwise8)]
    [InlineData(Optimizer.Rowan, StateFormat.F32)]
    [InlineData(Optimizer.SoapMuon, StateFormat.F32)]
    public void State_sent_to_the_host_at_any_point_of_a_run_trains_bit_for_bit_what_an_unpaced_run_does(Optimizer optimizer, StateFormat format)
    {
        using var probe = CudaBackend.TryCreate(out _);
        if (probe is null)
        {
            return;
        }
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        var (plain, plainAt) = Run(container, Path.Combine(dir.Path, "plain"), null, optimizer: optimizer, format: format);

        // Weight publications that do not fit, opened and closed at random times while the run trains: each stops it
        // wherever it is (between any two kernels, the optimiser's too), gives back its kept blocks, then its
        // optimiser state, which comes back as the run goes on once the publication has ended.
        bool shortOfMemory = false;
        var governor = new GpuGovernor { Memory = () => Volatile.Read(ref shortOfMemory) ? (0L, 1L << 30) : (64L << 30, 1L << 30) };
        using var pacer = new GpuPacer(governor);
        GovernedMemory? memory = null;
        long heldState = 0, heldRest = 0;
        using var running = new CancellationTokenSource();
        var publisher = Task.Run(async () =>
        {
            var rng = new Random(11);
            while (!running.IsCancellationRequested)
            {
                await Task.Delay(rng.Next(5, 40));
                Volatile.Write(ref shortOfMemory, true);
                using (governor.Hold(GpuHold.Publication, 0))
                {
                    await Task.Delay(rng.Next(20, 60));
                    Volatile.Write(ref shortOfMemory, false);
                }
            }
        });
        var (paced, pacedAt) = Run(container, Path.Combine(dir.Path, "paced"), pacer,
            (gpu, model) => memory = new GovernedMemory(gpu, governor, pacer, model.Parameters.OptimizerState) { LastingSeconds = 0.005 },
            step =>
            {
                if (step == 3)
                {
                    memory!.Report();
                    var held = governor.Status().Held;
                    (heldState, heldRest) = (held.GetValueOrDefault(GpuHold.OptimizerState), held.GetValueOrDefault(GpuHold.TrainingActivations));
                }
            }, optimizer, format);
        running.Cancel();
        publisher.Wait();
        Assert.True(memory!.Parks >= 3 && memory.LastParkedBytes > 0, $"the state went to the host {memory.Parks} times");
        Assert.True(heldState + heldRest > 0, $"held: state {heldState}, the rest {heldRest}");
        SameFiles(plainAt, pacedAt);
        Assert.Equal(plain.History.Select(h => h.Loss), paced.History.Select(h => h.Loss));
        Assert.Equal(plain.History.Select(h => h.Eval), paced.History.Select(h => h.Eval));
        // Reported while it ran, and no longer once it ended.
        Assert.False(governor.Status().Held.TryGetValue(GpuHold.OptimizerState, out long left) && left != 0);
    }

    [Fact]
    public void The_backend_gives_back_its_kept_blocks_before_growing_when_the_governor_says_there_is_no_room()
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        gpu.Trim();
        gpu.Alloc(1024, 1024).Dispose();                    // 4 MiB kept for reuse
        Assert.True(gpu.DeviceMemory().Cached >= 4L << 20);
        var asked = new List<long>();
        gpu.Room = bytes =>
        {
            asked.Add(bytes);
            return false;
        };
        var other = gpu.Alloc(2048, 1024);                   // another size: from the driver
        Assert.Equal(0, gpu.DeviceMemory().Cached);
        Assert.Equal([8L << 20], asked);
        other.Dispose();
        gpu.Room = null;
    }
}
