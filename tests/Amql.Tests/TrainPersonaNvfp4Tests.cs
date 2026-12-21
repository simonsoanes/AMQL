using Amql.Inference;
using Amql.Merge;
using Amql.Persona;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The persona on an NVFP4 container trained NVFP4-aware (the default for NVFP4 containers): the small hybrid
/// quantised to NVFP4. The persona's passes read the residual, not the weights' format, so with the weights on their
/// grid (as loaded) its loss and gradients in modes pin, counter and data are the plain f32 model's bit for bit (the
/// straight-through estimator gives the master the gradient of the rounded weight); and a paused and resumed aware
/// run with a persona ends where an unbroken one does. <c>--nvfp4 native</c> is refused.
/// </summary>
public sealed class TrainPersonaNvfp4Tests(ITestOutputHelper output) : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string Nvfp4Container()
    {
        string f32 = TrainModelTests.WriteHybrid(_dir.Path);
        string quantised = Path.Combine(_dir.Path, "nvfp4");
        QuantiseContainer.Transform(f32, quantised, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        return quantised;
    }

    private static List<PersonaAnchor> Data()
    {
        var rng = new Random(8);
        return Enumerable.Range(0, 12).Select(_ =>
        {
            var tokens = Enumerable.Range(0, 10).Select(_ => rng.Next(40)).ToArray();
            return new PersonaAnchor(tokens, tokens.Select((_, t) => t >= 4).ToArray(), false, false);
        }).ToList();
    }

    private static PersonaOptions Options(PersonaMode mode) => new()
    {
        Spec = "test", Mode = mode, Share = 0.5, Lambda = 4, Mu = 1, LossTaps = [1], Hold = PersonaHold.Both, MeasureEvery = 2,
    };

    private static PersonaTrainer Persona(TrainableModel model, string run, PersonaMode mode) =>
        new(PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(0.5, "humorous", "good"), model.TapCount, 64, PersonaHold.Both),
            TrainPersonaRunTests.Anchors(), run, data: mode == PersonaMode.Data ? Data() : null);

    [Theory]
    [InlineData(PersonaMode.Pin)]
    [InlineData(PersonaMode.Counter)]
    [InlineData(PersonaMode.Data)]
    public void The_Persona_On_Aware_Weights_Is_The_Plain_Models_Bit_For_Bit(PersonaMode mode)
    {
        string container = Nvfp4Container();
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        var cpu = new CpuBackend(2);
        (double Loss, Dictionary<string, float[]> Grads) Step(bool aware)
        {
            using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 32, nvfp4Aware: aware);
            if (aware) Assert.NotEmpty(model.Parameters.Nvfp4);
            var state = new TrainState { Options = new TrainOptions { Batch = 2, Accumulate = 2, Nvfp4Aware = aware, Persona = Options(mode) } };
            using var pt = Persona(model, Path.Combine(_dir.Path, $"{mode}-{aware}"), mode);
            pt.Begin(model, state, (_, _) => { });
            model.Parameters.ZeroGrads();
            double loss = pt.Gradients(1);
            return (loss, model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Grad!.ToArray()));
        }
        var plain = Step(false);
        var aware = Step(true);
        output.WriteLine($"{mode}: loss {plain.Loss:G9} plain, {aware.Loss:G9} aware");
        Assert.True(plain.Loss > 0);
        Assert.Equal(plain.Loss, aware.Loss);
        Assert.Equal(plain.Grads.Keys.Order(), aware.Grads.Keys.Order());
        foreach (var (k, g) in plain.Grads)
        {
            Assert.True(g.AsSpan().SequenceEqual(aware.Grads[k]), $"{k} differs");
        }
        Assert.Contains(plain.Grads.Values, g => g.Any(x => x != 0));
    }

    [Theory]
    [InlineData(PersonaMode.Pin)]
    [InlineData(PersonaMode.Counter)]
    [InlineData(PersonaMode.Data)]
    public void An_Aware_Persona_Run_Resumes_Bit_Identically(PersonaMode mode)
    {
        string container = Nvfp4Container();
        TrainState Run(string outDir, int stopAfter, bool resume)
        {
            using var c = Vindex3Container.Open(container);
            using var store = c.CreateOperandStore();
            var plan = Planner.Plan(c, "target", store);
            using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32, nvfp4Aware: true);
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
                    Options = new TrainOptions
                    {
                        Steps = 6, LearningRate = 3e-2, MinLearningRate = 1e-3, WarmupSteps = 1, Batch = 2, Accumulate = 2, SeqLen = 16,
                        SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 0, Keep = 1, Nvfp4Aware = true, Persona = Options(mode),
                    },
                };
            }
            using var pt = Persona(model, outDir, mode);
            var pause = new PauseControl();
            var chat = TrainModelTests.Sequences().Select(s => s with { Chat = true }).ToList();
            var trainer = new Trainer(model, state, chat, Array.Empty<TrainSequence>(), outDir, (kind, _) =>
            {
                if (kind == "step" && state.Step >= stopAfter) pause.Request("test");
            }) { Persona = pt };
            return trainer.Run(pause);
        }
        string straight = Path.Combine(_dir.Path, "straight"), broken = Path.Combine(_dir.Path, "broken");
        var s1 = Run(straight, 99, false);
        Run(broken, 3, false);
        var s2 = Run(broken, 99, true);
        Assert.True(s2.Finished);
        Assert.Equal(s1.History.Select(h => h.Loss), s2.History.Select(h => h.Loss));
        Assert.Equal(s1.Persona!.Beta, s2.Persona!.Beta);
        string a = Trainer.LatestCheckpoint(straight)!, b = Trainer.LatestCheckpoint(broken)!;
        foreach (var f in Directory.EnumerateFiles(a, "*.safetensors"))
        {
            Assert.True(File.ReadAllBytes(f).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(b, Path.GetFileName(f)))), $"{Path.GetFileName(f)} differs");
        }
    }

    [Fact]
    public void Native_Nvfp4_Is_Refused_With_A_Persona()
    {
        string container = Nvfp4Container();
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var why = PersonaTrainer.Refusal(new TrainOptions { Nvfp4Native = true, Persona = Options(PersonaMode.Pin) }, model, false, false, false);
        Assert.Contains("--nvfp4 native", why, StringComparison.Ordinal);
        Assert.Null(PersonaTrainer.Refusal(new TrainOptions { Nvfp4Aware = true, Persona = Options(PersonaMode.Pin) }, model, false, false, false));
    }
}
