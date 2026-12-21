using Amql.Inference;
using Amql.Persona;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Piece 9 of docs/persona-vectors.md: modes data and teacher. References (section 8): a teacher with a zero addend
/// gives reverse KL at the level of the existing |log r|; the policy loss and its gradient, as TrainOnPolicyTests checks
/// them, in a step mixed with the activation loss; the small hybrid's reverse KL to its steered self falls by more than
/// 40%. Mode data: a run trains on the steered base's replies, pauses and resumes bit-identically.
/// </summary>
public class TrainPersonaTeacherTests(ITestOutputHelper output)
{
    private static (Vindex3Container Container, OperandStore Store, ComponentOpPlan Plan) Open(string path)
    {
        var container = Vindex3Container.Open(path);
        var store = container.CreateOperandStore();
        return (container, store, Planner.Plan(container, "target", store));
    }

    private static List<TrainSequence> Prompts() =>
        new[] { new[] { 0, 3, 17, 5 }, new[] { 0, 22, 9 }, new[] { 0, 31, 1, 12, 7 }, new[] { 0, 26, 4, 3 } }
            .Select(p => new TrainSequence(p, new bool[p.Length])).ToList();

    [Fact]
    public void A_Teacher_With_A_Zero_Addend_Grades_At_The_Level_Of_The_Samplers_Own_Rounding()
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 24);
        var zero = new ResidualSteering(64, [new ResidualAddend(1, new float[64], 1f, true)]);
        using var teacher = TokenPolicy.Open(plan, store, null, gpu: false, steering: zero);
        var records = new List<RolloutRecord>();
        var options = new OnPolicyOptions { Samples = 4, MaxNewTokens = 8, SyncEvery = 1 };
        using var distil = new OnPolicyDistiller(model, plan, store, null, teacher, Prompts(), new HashSet<int>(), 24, 7, gpu: false, options,
            (_, p) => { if (p is RolloutRecord r) records.Add(r); });
        var batches = distil.Rollout(1, [[0, 1], [2, 3]]);
        Assert.Single(records);
        output.WriteLine($"reverse KL to the zero-addend teacher: {records[0].ReverseKl:G3} over {records[0].Tokens} tokens");
        // TrainOnPolicyTests holds the sampler against the trainer to |log r| < 1e-4: the same bound, a token's mean.
        Assert.True(Math.Abs(records[0].ReverseKl) < 1e-4);
        Assert.All(batches, b => Assert.All(b.Advantages!.Where((_, i) => b.Targets[i] >= 0), a => Assert.True(Math.Abs(a) < 1e-4)));
    }

    [Fact]
    public void The_Policy_Loss_With_The_Activation_Loss_In_One_Pass_Is_The_Sum_Of_The_Two()
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 24);
        var steering = PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(2.0, "humorous", "good"), model.TapCount, 64,
            PersonaHold.Both).Steering(1)!;
        using var teacher = TokenPolicy.Open(plan, store, null, gpu: false, steering: steering);
        var options = new OnPolicyOptions { Samples = 2, MaxNewTokens = 6, SyncEvery = 1 };
        using var distil = new OnPolicyDistiller(model, plan, store, null, teacher, Prompts(), new HashSet<int>(), 24, 7, gpu: false, options, (_, _) => { });
        var batch = distil.Rollout(1, [[0, 1, 2]])[0];
        Assert.Contains(batch.Advantages!, a => Math.Abs(a) > 1e-3);   // the steered teacher grades differently
        // Rows whose input is a sampled token, at the persona's targets (absolute form).
        var rows = Enumerable.Range(0, batch.Ids.Length).Where(r => r % batch.Seq > 0 && batch.Targets[r - 1] >= 0).ToArray();
        using var s = TrainPersonaLossTests.MakeSetup(model, cpu, batch, [0, 1]);
        var personaRows = new PersonaRows
        {
            Rows = rows, Sequence = rows.Select(r => r / batch.Seq).ToArray(), Targets = rows.Select(_ => new[] { 1.0, 0.0 }).ToArray(),
        };
        float w = 1f / batch.TargetCount;
        PersonaPass NewPass() => new() { Rows = personaRows, PassRows = batch.Ids.Length, Lambda = 1.5, NormRows = rows.Length, NormSequences = batch.Batch, Backward = true };
        Dictionary<string, float[]> Grads(Action run)
        {
            model.Parameters.ZeroGrads();
            run();
            return model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Grad!.ToArray());
        }
        double mixedLoss = 0, aMixed = 0, policyLoss = 0, aAlone = 0;
        var mixed = Grads(() =>
        {
            var pass = NewPass();
            mixedLoss = model.StepWith(batch, new TapHooks(model.TapCount) { Read = s.Taps.Reader(pass) }, w, true);
            aMixed = pass.Loss;
        });
        var policy = Grads(() => policyLoss = model.Step(batch, w, true));
        var activation = Grads(() =>
        {
            var pass = NewPass();
            model.StepWith(batch, new TapHooks(model.TapCount) { Read = s.Taps.Reader(pass), StopAfter = s.Taps.TopTap }, 0, true);
            aAlone = pass.Loss;
        });
        Assert.Equal(policyLoss, mixedLoss, 12);
        Assert.Equal(aAlone, aMixed, 12);
        Assert.True(aAlone > 0);
        foreach (var (key, g) in mixed)
        {
            double scale = Math.Max(1e-6, g.Max(x => Math.Abs((double)x)));
            for (int i = 0; i < g.Length; i++)
            {
                Assert.True(Math.Abs(g[i] - (policy[key][i] + activation[key][i])) <= 2e-5 * scale + 1e-8, $"{key}[{i}]");
            }
        }
    }

    [Fact]
    public void The_Small_Hybrids_Reverse_Kl_To_Its_Steered_Self_Falls()
    {
        using var dir = new TempDir();
        var (container, store, plan) = Open(TrainModelTests.WriteHybrid(dir.Path));
        using var _c = container;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(4), new TrainSelection(), 24) { RecomputeLayers = true };
        var personaPlan = PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(4.0, "humorous", "good"), model.TapCount, 64,
            PersonaHold.None);
        using var teacher = TokenPolicy.Open(plan, store, null, gpu: false, steering: personaPlan.Steering(1));
        var prompts = Prompts();
        var options = new OnPolicyOptions { Samples = 4, MaxNewTokens = 8, SyncEvery = 1 };
        var rollouts = new List<RolloutRecord>();
        var lines = new List<string>();
        using var distil = new OnPolicyDistiller(model, plan, store, null, teacher, prompts, new HashSet<int>(), 24, 1234, gpu: false, options,
            (_, p) => { if (p is RolloutRecord r) rollouts.Add(r); });
        var state = new TrainState
        {
            Options = new TrainOptions
            {
                Steps = 150, LearningRate = 1e-3, MinLearningRate = 1e-3, WarmupSteps = 0, Schedule = LrSchedule.Constant,
                Batch = 4, Accumulate = 1, SeqLen = 24, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0,
                Persona = new PersonaOptions
                {
                    Spec = "test", Mode = PersonaMode.Teacher, Share = 1, Lambda = 0, Mu = 1, LossTaps = [1], Hold = PersonaHold.None, MeasureEvery = 50,
                },
            },
        };
        using var persona = new PersonaTrainer(personaPlan, TrainPersonaRunTests.Anchors(), Path.Combine(dir.Path, "run"),
            teacher: new PersonaRollouts(prompts.Count, distil.Rollout));
        // The run's own data: the prompts' tokens as text (a little cross-entropy beside the distillation).
        var trainer = new Trainer(model, state, prompts.Select(p => new TrainSequence(p.Tokens, p.Tokens.Select(_ => true).ToArray())).ToList(),
            Array.Empty<TrainSequence>(), Path.Combine(dir.Path, "run"), (kind, o) => { if (kind == "persona-start") lines.Add(kind); })
        {
            Persona = persona,
        };
        double before = distil.Evaluate(prompts, samples: 64);
        var final = trainer.Run(new PauseControl());
        double after = distil.Evaluate(prompts, samples: 64);
        output.WriteLine($"64-sample reverse KL to the steered self: {before:F4} -> {after:F4}; rollouts {rollouts.Take(10).Average(r => r.ReverseKl):F4} -> {rollouts.TakeLast(10).Average(r => r.ReverseKl):F4}");
        Assert.True(final.Finished);
        Assert.Equal(150, rollouts.Count(r => r.Step > 0));
        Assert.True(after < 0.6 * before, $"reverse KL {before:F4} -> {after:F4}");
    }

    [Fact]
    public void Mode_Data_Trains_On_The_Steered_Replies_And_Resumes_Bit_Identically()
    {
        using var dir = new TempDir();
        string path = TrainModelTests.WriteHybrid(dir.Path);
        var rng = new Random(8);
        // B′: replies "the steered base wrote" (here any fixed text: the trainer only reads it).
        var data = Enumerable.Range(0, 12).Select(_ =>
        {
            var tokens = Enumerable.Range(0, 10).Select(_ => rng.Next(40)).ToArray();
            return new PersonaAnchor(tokens, tokens.Select((_, t) => t >= 4).ToArray(), false, false);
        }).ToList();
        TrainState Run(string run, int stopAfter, bool resume)
        {
            var (container, store, plan) = Open(path);
            using var _c = container;
            using var _s = store;
            using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
            TrainState state;
            if (resume)
            {
                string latest = Trainer.LatestCheckpoint(run)!;
                state = Trainer.ReadState(latest);
                Trainer.Restore(model, latest, moments: true);
            }
            else
            {
                state = new TrainState
                {
                    Options = new TrainOptions
                    {
                        Steps = 6, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = 2, Accumulate = 2, SeqLen = 16,
                        SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Keep = 1,
                        Persona = new PersonaOptions { Spec = "test", Mode = PersonaMode.Data, Share = 0.5, Lambda = 2, Mu = 1, LossTaps = [1], MeasureEvery = 3 },
                    },
                };
            }
            using var persona = new PersonaTrainer(PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(0.5, "humorous", "good"),
                model.TapCount, 64, PersonaHold.Both), TrainPersonaRunTests.Anchors(), run, data: data);
            var pause = new PauseControl();
            var trainer = new Trainer(model, state, TrainModelTests.Sequences(), Array.Empty<TrainSequence>(), run, (kind, o) =>
            {
                if (kind == "persona") output.WriteLine(System.Text.Json.JsonSerializer.Serialize(o));
                if (kind == "step" && state.Step >= stopAfter) pause.Request("test");
            }) { Persona = persona };
            return trainer.Run(pause);
        }
        string straight = Path.Combine(dir.Path, "a"), broken = Path.Combine(dir.Path, "b");
        var s1 = Run(straight, 99, false);
        Run(broken, 3, false);
        var s2 = Run(broken, 99, true);
        Assert.Equal(s1.History.Select(h => h.Loss), s2.History.Select(h => h.Loss));
        foreach (var f in Directory.EnumerateFiles(Trainer.LatestCheckpoint(straight)!, "*.safetensors"))
        {
            Assert.Equal(File.ReadAllBytes(f), File.ReadAllBytes(Path.Combine(Trainer.LatestCheckpoint(broken)!, Path.GetFileName(f))));
        }
        // Without the data, mode data is refused.
        var (c2, st2, p2) = Open(path);
        using var _c2 = c2;
        using var _st2 = st2;
        using var m2 = new TrainableModel(p2, st2, new CpuBackend(2), new TrainSelection(), 32);
        using var none = new PersonaTrainer(PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(0.5, "humorous", "good"),
            m2.TapCount, 64, PersonaHold.Both), TrainPersonaRunTests.Anchors(), Path.Combine(dir.Path, "c"));
        var e = Assert.Throws<PersonaSpecException>(() => none.Begin(m2,
            new TrainState { Options = new TrainOptions { Persona = new PersonaOptions { Mode = PersonaMode.Data, LossTaps = [1] } } }, (_, _) => { }));
        Assert.Contains("--persona-data", e.Message, StringComparison.Ordinal);
    }
}
