using System.Security.Cryptography;
using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Single-node training is bit-for-bit what it was before tensor-parallel training was
/// added. <c>fixtures/train-local-identity.json</c> was written by this test (with
/// <c>AMQL_WRITE_TRAIN_IDENTITY</c> naming the file) at commit 2ee3fab, before any
/// training code changed: for each run below, every step's loss and gradient norm as
/// the bit patterns of the doubles, and for every trained weight a SHA-256 of the bit
/// patterns of its values and of both AdamW moments after the last step. The test runs
/// the same runs on the managed backend (two threads; every tensor of these models is
/// under the backend's 16,384-element split, so each reduction is one ordered sum and
/// the run is deterministic) and requires every hash and every number to be equal.
/// </summary>
public class TrainLocalIdentityTests
{
    private readonly ITestOutputHelper _output;

    public TrainLocalIdentityTests(ITestOutputHelper output) => _output = output;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static string FixturePath => Path.Combine(AppContext.BaseDirectory, "fixtures", "train-local-identity.json");

    /// <summary>A run: the family, recomputation, the frozen patterns, and options that
    /// make clipping, weight decay, warm-up, accumulation and evaluation all take part.</summary>
    public sealed record Run(string Name, string Family, bool Recompute, string[] Freeze, double Clip);

    public static readonly Run[] Runs =
    [
        new("qwen3-recompute-clip", "qwen3", true, [], 0.05),
        new("qwen3_5-gdn-kept-frozen-embedding", "qwen3_5-gdn", false, ["embed"], 1.0),
        new("qwen2_moe-recompute", "qwen2_moe", true, [], 0.5),
        new("mixtral-kept", "mixtral", false, [], 0.2),
    ];

    public sealed class RunResult
    {
        public List<string> Losses { get; set; } = [];
        public List<string> Norms { get; set; } = [];
        public string Eval { get; set; } = "";
        public SortedDictionary<string, string[]> Tensors { get; set; } = new(StringComparer.Ordinal);
    }

    private static string Bits(double d) => BitConverter.DoubleToInt64Bits(d).ToString("x16");

    private static string Hash(float[] values)
    {
        var bytes = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    }

    /// <summary>The training sequences of a run: fixed tokens, the first two not learned.</summary>
    internal static List<TrainSequence> Sequences(int seed, int count, int length, int vocab)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ =>
        {
            var tokens = Enumerable.Range(0, length).Select(_ => 3 + rng.Next(vocab - 3)).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
    }

    internal static TrainOptions Options(double clip, bool recompute, string[] freeze) => new()
    {
        Steps = 4, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, WeightDecay = 0.01, ClipNorm = clip,
        Batch = 2, Accumulate = 2, SeqLen = 12, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 2, Keep = 1,
        Recompute = recompute, FreezePatterns = [.. freeze],
    };

    private static RunResult Execute(Run run)
    {
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, run.Family), containerDir, run.Family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var options = Options(run.Clip, run.Recompute, run.Freeze);
        int vocab = Math.Min(plan.Output!.VocabSize, 120);
        var train = Sequences(5, 10, 13, vocab);
        var eval = Sequences(6, 3, 13, vocab);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), TrainSelection.From(options.TrainPatterns, options.FreezePatterns),
            options.SeqLen) { RecomputeLayers = run.Recompute };
        var state = new TrainState { Model = run.Family, Options = options };
        var outDir = Path.Combine(dir.Path, "run");
        var done = new Trainer(model, state, train, eval, outDir, (_, _) => { }).Run(new PauseControl());
        Assert.True(done.Finished);
        var result = new RunResult
        {
            Losses = done.History.Select(h => Bits(h.Loss)).ToList(),
            Norms = done.History.Select(h => Bits(h.GradNorm)).ToList(),
            Eval = Bits(done.BestEval ?? double.NaN),
        };
        foreach (var p in model.Parameters.Trainable)
        {
            result.Tensors[p.Key] = [Hash(p.Value.ToArray()), Hash(p.M!.ToArray()), Hash(p.V!.ToArray())];
        }
        return result;
    }

    [Fact]
    public void Local_Training_Is_Bit_Identical_To_The_Base_Commit()
    {
        var got = Runs.ToDictionary(r => r.Name, Execute);
        if (Environment.GetEnvironmentVariable("AMQL_WRITE_TRAIN_IDENTITY") is { Length: > 0 } write)
        {
            File.WriteAllText(write, JsonSerializer.Serialize(new SortedDictionary<string, RunResult>(got, StringComparer.Ordinal),
                new JsonSerializerOptions { WriteIndented = true }));
            _output.WriteLine($"wrote {write}");
            return;
        }
        Assert.True(File.Exists(FixturePath), $"the reference {FixturePath} is missing");
        var expected = JsonSerializer.Deserialize<Dictionary<string, RunResult>>(File.ReadAllText(FixturePath))!;
        Assert.Equal(expected.Keys.OrderBy(k => k, StringComparer.Ordinal), got.Keys.OrderBy(k => k, StringComparer.Ordinal));
        foreach (var (name, e) in expected)
        {
            var g = got[name];
            Assert.True(e.Tensors.Count > 0, $"{name}: the reference trains no weight");
            Assert.Equal(e.Losses, g.Losses);
            Assert.Equal(e.Norms, g.Norms);
            Assert.Equal(e.Eval, g.Eval);
            Assert.Equal(e.Tensors.Keys.OrderBy(k => k, StringComparer.Ordinal), g.Tensors.Keys.OrderBy(k => k, StringComparer.Ordinal));
            foreach (var (key, hashes) in e.Tensors)
            {
                Assert.True(hashes.SequenceEqual(g.Tensors[key]), $"{name}: '{key}' (weights, m, v) differs from the base commit");
            }
            _output.WriteLine($"{name}: {e.Losses.Count} steps, {e.Tensors.Count} weights and their moments bit-identical");
        }
    }
}
