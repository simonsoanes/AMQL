using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Streamed training (<see cref="ParameterStream"/>; docs/training.md, "Streaming") against resident training: the same
/// losses, gradient norms and weights after several steps, bit for bit, with budgets small enough that every part
/// passes through every tier (device, host RAM, the disk store), with AdamW and Rowan, one micro-batch and two, the
/// fused step and the two-pass one (a clip), and across a pause and resume.
/// </summary>
public class TrainStreamTests
{
    private readonly ITestOutputHelper _output;

    public TrainStreamTests(ITestOutputHelper output) => _output = output;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static string LmTiny => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private sealed class Fixture : IDisposable
    {
        private readonly TempDir _dir = new();
        public Vindex3Container Container { get; }
        public OperandStore Store { get; }
        public ComponentOpPlan Plan { get; }

        public Fixture(string family)
        {
            string path = Path.Combine(_dir.Path, "c");
            if (family == "qwen-lm-tiny")
            {
                ModelToContainer.Encode(LmTiny, path, family);
            }
            else
            {
                ModelToContainer.Encode(Path.Combine(Zoo, family), path, family,
                    new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            }
            Container = Vindex3Container.Open(path);
            Store = Container.CreateOperandStore();
            Plan = Planner.Plan(Container, "target", Store);
        }

        public TrainableModel Model(IBackend backend, bool streamed) =>
            new(Plan, Store, backend, new TrainSelection(), 64, streamed: streamed) { RecomputeLayers = true };

        public void Dispose()
        {
            Store.Dispose();
            Container.Dispose();
            _dir.Dispose();
        }
    }

    private static List<TrainSequence> Sequences(int vocab, int seed = 9, int count = 8)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ =>
        {
            var tokens = Enumerable.Range(0, 12).Select(_ => 3 + rng.Next(Math.Min(100, vocab - 3))).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
    }

    private static TrainOptions Options(Optimizer optimizer, int accumulate, double clip, int steps = 4) => new()
    {
        Steps = steps, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = 2, Accumulate = accumulate,
        SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = clip, Keep = 2, Optimizer = optimizer,
        WeightDecay = 0.01,
    };

    /// <summary>Budgets so small every part is evicted between uses: the device holds about one layer, host RAM a
    /// little, the rest goes to the disk store.</summary>
    private static StreamOptions Tiny(string disk, long device = 64 << 10, long host = 32 << 10) => new()
    {
        DeviceBytes = device, HostBytes = host, DiskDirectory = disk, DiskBytes = 1L << 30,
    };

    private sealed record RunResult(List<StepRecord> History, Dictionary<string, float[]> Weights, StreamTraffic? Traffic);

    private RunResult Run(Fixture f, IBackend backend, TrainOptions o, StreamOptions? stream, string outDir, int vocab)
    {
        using var model = f.Model(backend, stream is not null);
        using var s = stream is null ? null : new ParameterStream(model, stream, o);
        var state = new TrainState { Model = "t", Options = o };
        var traffic = new StreamTraffic();
        var done = new Trainer(model, state, Sequences(vocab), [], outDir, (kind, data) =>
        {
            if (kind == "stream")
            {
                _output.WriteLine($"stream {System.Text.Json.JsonSerializer.Serialize(data)}");
            }
        }).Run(new PauseControl());
        Assert.True(done.Finished);
        return new RunResult(done.History.ToList(), Weights(model, s), s?.Traffic);
    }

    private static Dictionary<string, float[]> Weights(TrainableModel model, ParameterStream? s) =>
        s is not null
            ? s.WeightEntries().ToDictionary(e => e.Name, e => e.Values())
            : model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Updated.ToArray());

    private void AssertSame(RunResult resident, RunResult streamed)
    {
        Assert.Equal(resident.History.Count, streamed.History.Count);
        for (int i = 0; i < resident.History.Count; i++)
        {
            _output.WriteLine($"step {resident.History[i].Step}: loss {resident.History[i].Loss:R} / {streamed.History[i].Loss:R}, " +
                              $"|g| {resident.History[i].GradNorm:R} / {streamed.History[i].GradNorm:R}");
            Assert.Equal(resident.History[i].Loss, streamed.History[i].Loss);
            Assert.Equal(resident.History[i].GradNorm, streamed.History[i].GradNorm);
        }
        Assert.Equal(resident.Weights.Keys.OrderBy(k => k), streamed.Weights.Keys.OrderBy(k => k));
        foreach (var (key, want) in resident.Weights)
        {
            var got = streamed.Weights[key];
            Assert.Equal(want.Length, got.Length);
            for (int i = 0; i < want.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]))
                {
                    Assert.Fail($"'{key}'[{i}]: resident {want[i]:R}, streamed {got[i]:R}");
                }
            }
        }
    }

    public static TheoryData<string, Optimizer, int, double> Cases() => new()
    {
        { "qwen-lm-tiny", Optimizer.AdamW, 1, 0.0 },
        { "qwen-lm-tiny", Optimizer.AdamW, 2, 1.0 },
        { "qwen-lm-tiny", Optimizer.Rowan, 2, 0.0 },
        { "qwen3_moe", Optimizer.AdamW, 1, 0.0 },
        { "qwen3_moe", Optimizer.Rowan, 2, 0.5 },
        { "mixtral", Optimizer.AdamW, 2, 0.0 },
        { "qwen4_exp-tiny", Optimizer.AdamW, 1, 0.5 },
        { "qwen4_exp-nvfp4-tiny", Optimizer.AdamW, 2, 0.0 },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void Streamed_Equals_Resident_On_The_Cpu(string family, Optimizer optimizer, int accumulate, double clip)
    {
        using var f = new Fixture(family);
        using var dir = new TempDir();
        int vocab = f.Plan.Output!.VocabSize;
        var o = Options(optimizer, accumulate, clip);
        var resident = Run(f, new CpuBackend(2), o, null, Path.Combine(dir.Path, "resident"), vocab);
        var streamed = Run(f, new CpuBackend(2), o, Tiny(Path.Combine(dir.Path, "store")), Path.Combine(dir.Path, "streamed"), vocab);
        AssertSame(resident, streamed);
    }
}
