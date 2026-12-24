using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// Periodic checkpoints written by the background writer (Trainer.CheckpointWriter.cs) against the ones the training
/// thread writes itself: the same files, the same retention, a resume that ends where an unbroken run does, and blocks
/// kept from an expired checkpoint only where they hold the bytes the new one would.
/// </summary>
public class TrainCheckpointWriterTests
{
    private sealed record Ran(TrainState State, List<(int Step, long Reused)> Checkpoints);

    private static Ran Run(string container, string outDir, int queueMiB, int steps, double rate, int stopAfter = 99,
        bool resume = false, int keep = 2, int chunk = 1 << 20)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        // One thread: the two ways of saving are compared byte for byte, so the sums must be in one order.
        using var model = new TrainableModel(plan, store, new CpuBackend(1), new TrainSelection(), 32);
        TrainState state;
        if (resume)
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
                    Steps = steps, LearningRate = rate, MinLearningRate = rate, WarmupSteps = 0, Batch = 2, Accumulate = 2,
                    SeqLen = 16, SaveEvery = 1, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 0, Keep = keep,
                },
            };
        }
        var pause = new PauseControl();
        var saved = new List<(int, long)>();
        var trainer = new Trainer(model, state, TrainModelTests.Sequences(), Array.Empty<TrainSequence>(), outDir, (kind, value) =>
        {
            if (kind == "step" && state.Step >= stopAfter) pause.Request("test");
            if (kind == "checkpoint")
            {
                var type = value.GetType();
                saved.Add(((int)type.GetProperty("step")!.GetValue(value)!,
                    type.GetProperty("reusedBytes")?.GetValue(value) is long reused ? reused : -1));
            }
        })
        { CheckpointQueueMiB = queueMiB, ChunkBytes = chunk };
        return new Ran(trainer.Run(pause), saved);
    }

    private static Dictionary<string, byte[]> Tensors(string outDir)
    {
        string root = Path.Combine(outDir, Trainer.CheckpointDir);
        return Directory.GetFiles(root, "*.safetensors", SearchOption.AllDirectories)
            .ToDictionary(f => Path.GetRelativePath(root, f).Replace('\\', '/'), File.ReadAllBytes);
    }

    private static void AssertSameFiles(string expected, string actual)
    {
        var a = Tensors(expected);
        var b = Tensors(actual);
        Assert.Equal(a.Keys.OrderBy(k => k, StringComparer.Ordinal), b.Keys.OrderBy(k => k, StringComparer.Ordinal));
        foreach (var (name, bytes) in a) Assert.True(bytes.AsSpan().SequenceEqual(b[name]), name);
        // Nothing of the writer's is left beside the checkpoints.
        Assert.Equal(Directory.GetDirectories(Path.Combine(expected, Trainer.CheckpointDir)).Select(Path.GetFileName),
            Directory.GetDirectories(Path.Combine(actual, Trainer.CheckpointDir)).Select(Path.GetFileName));
        Assert.Equal(File.ReadAllText(Path.Combine(expected, Trainer.LatestFile)).Replace(expected, ""),
            File.ReadAllText(Path.Combine(actual, Trainer.LatestFile)).Replace(actual, ""));
    }

    [Fact]
    public void Queued_checkpoints_are_the_files_the_training_thread_writes()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string direct = Path.Combine(dir.Path, "direct"), queued = Path.Combine(dir.Path, "queued");
        var a = Run(container, direct, queueMiB: 0, steps: 7, rate: 3e-3);
        var b = Run(container, queued, queueMiB: 64, steps: 7, rate: 3e-3);
        // And in chunks of a few KiB behind a queue of two: hundreds a file, the producer waiting on the writer.
        string small = Path.Combine(dir.Path, "small");
        var c = Run(container, small, queueMiB: 2, steps: 7, rate: 3e-3, chunk: 4096);
        Assert.True(c.State.Finished);
        AssertSameFiles(direct, small);
        Assert.True(a.State.Finished && b.State.Finished);
        Assert.Equal(a.State.History.Select(h => h.Loss), b.State.History.Select(h => h.Loss));
        Assert.Equal(a.Checkpoints.Select(s => s.Step), b.Checkpoints.Select(s => s.Step));
        Assert.All(a.Checkpoints, s => Assert.Equal(-1, s.Reused));
        Assert.All(b.Checkpoints, s => Assert.True(s.Reused >= 0));
        Assert.Equal(2, Directory.GetDirectories(Path.Combine(queued, Trainer.CheckpointDir)).Length);
        AssertSameFiles(direct, queued);
        Assert.Equal(7, Trainer.ReadState(Trainer.LatestCheckpoint(queued)!).Step);
    }

    [Fact]
    public void A_run_paused_and_resumed_on_queued_checkpoints_ends_where_an_unbroken_one_does()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string straight = Path.Combine(dir.Path, "straight"), broken = Path.Combine(dir.Path, "broken");
        var whole = Run(container, straight, queueMiB: 0, steps: 8, rate: 3e-3);
        var first = Run(container, broken, queueMiB: 64, steps: 8, rate: 3e-3, stopAfter: 5);
        Assert.False(first.State.Finished);
        Assert.Equal(5, first.State.Step);
        // The pause's checkpoint is published before Run returns, and is the one a resume reads.
        Assert.Equal(5, Trainer.ReadState(Trainer.LatestCheckpoint(broken)!).Step);
        var second = Run(container, broken, queueMiB: 64, steps: 8, rate: 3e-3, resume: true);
        Assert.True(second.State.Finished);
        Assert.Equal(whole.State.History.Select(h => h.Loss), second.State.History.Select(h => h.Loss));
        AssertSameFiles(straight, broken);
    }

    /// <summary>At a rate of zero the weights never change and the moments do: the weight file of an expired checkpoint
    /// is kept block for block, the optimiser's is written again, and both read as a direct save's.</summary>
    [Fact]
    public void Blocks_of_an_expired_checkpoint_are_kept_only_where_they_match()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string direct = Path.Combine(dir.Path, "direct"), queued = Path.Combine(dir.Path, "queued");
        Run(container, direct, queueMiB: 0, steps: 6, rate: 0);
        var b = Run(container, queued, queueMiB: 1, steps: 6, rate: 0, chunk: 4096);
        long weights = new FileInfo(Path.Combine(Trainer.LatestCheckpoint(queued)!, Trainer.WeightsFile)).Length;
        long optimizer = new FileInfo(Path.Combine(Trainer.LatestCheckpoint(queued)!, Trainer.OptimizerFile)).Length;
        // Keep 2: the third save is the first with an expired checkpoint behind it.
        Assert.All(b.Checkpoints.Take(2), s => Assert.Equal(0, s.Reused));
        // The weight file whole; of the optimiser's, at most the blocks no gradient reached.
        Assert.All(b.Checkpoints.Skip(3), s => Assert.InRange(s.Reused, weights, weights + optimizer - 4096));
        AssertSameFiles(direct, queued);
    }

    /// <summary>A run that was killed leaves its scratch folder behind: the next run over the folder removes it.</summary>
    [Fact]
    public void Scratch_left_by_a_killed_run_is_removed()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string outDir = Path.Combine(dir.Path, "run");
        string stale = Path.Combine(outDir, Trainer.CheckpointDir, ".reuse-0123456789abcdef0123456789abcdef.partial");
        Directory.CreateDirectory(stale);
        File.WriteAllBytes(Path.Combine(stale, Trainer.WeightsFile), new byte[64]);
        var ran = Run(container, outDir, queueMiB: 64, steps: 4, rate: 3e-3);
        Assert.True(ran.State.Finished);
        Assert.False(Directory.Exists(stale));
        Assert.DoesNotContain(Directory.GetDirectories(Path.Combine(outDir, Trainer.CheckpointDir)),
            d => d.EndsWith(".partial", StringComparison.Ordinal));
    }
}
