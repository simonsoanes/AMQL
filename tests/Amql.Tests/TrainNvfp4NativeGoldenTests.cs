using System.Security.Cryptography;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Native NVFP4 training changes nothing when it is off: short CPU runs of the small hybrid model (in f32, and from
/// NVFP4 storage trained NVFP4-aware) end with checkpoints whose weights and optimiser files hash to what the trainer
/// wrote before native NVFP4 training existed (recorded at 981347f with this test's own code).
/// </summary>
public sealed class TrainNvfp4NativeGoldenTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    internal static string Run(string container, string outDir, bool aware, Optimizer optimizer = Optimizer.AdamW)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Inference.Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32, nvfp4Aware: aware);
        var state = new TrainState
        {
            Model = "synth-hybrid",
            Options = new TrainOptions
            {
                Steps = 3, LearningRate = 3e-2, MinLearningRate = 1e-3, WarmupSteps = 1, Batch = 2, Accumulate = 2,
                SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 1, Keep = 1, Nvfp4Aware = aware,
                Optimizer = optimizer, WeightDecay = 0.01,
            },
        };
        var rng = new Random(9);
        var data = Enumerable.Range(0, 12).Select(_ =>
        {
            var tokens = Enumerable.Range(0, 10).Select(_ => rng.Next(40)).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
        new Trainer(model, state, data, Array.Empty<TrainSequence>(), outDir, (_, _) => { }).Run(new PauseControl());
        string latest = Trainer.LatestCheckpoint(outDir)!;
        var parts = new List<string>();
        foreach (var file in new[] { Trainer.WeightsFile, Trainer.OptimizerFile })
        {
            string path = Path.Combine(latest, file);
            parts.Add(File.Exists(path) ? Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)))[..16] : "none");
        }
        return string.Join(",", parts);
    }

    private string Nvfp4Container()
    {
        string f32 = TrainModelTests.WriteHybrid(Path.Combine(_dir.Path, "f32src"));
        string quantised = Path.Combine(_dir.Path, "nvfp4");
        QuantiseContainer.Transform(f32, quantised, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        return quantised;
    }

    [Theory]
    [InlineData("f32", Optimizer.AdamW, "575B9FDD081D0F9A,670283BDA823677E")]
    [InlineData("nvfp4-aware", Optimizer.AdamW, "27EC55243E0EED46,CF64E4C7F258382B")]
    [InlineData("f32", Optimizer.Rowan, "FB74D4A7EB48D6A7,11090340EE88B15A")]
    public void Runs_Without_The_New_Options_Are_Unchanged(string kind, Optimizer optimizer, string expected)
    {
        string container = kind == "f32" ? TrainModelTests.WriteHybrid(Path.Combine(_dir.Path, "f32")) : Nvfp4Container();
        string a = Run(container, Path.Combine(_dir.Path, "a"), aware: kind != "f32", optimizer);
        string b = Run(container, Path.Combine(_dir.Path, "b"), aware: kind != "f32", optimizer);
        Assert.Equal(a, b);
        Assert.Equal(expected, a);
    }
}
