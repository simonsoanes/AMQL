using System.Text.Json.Nodes;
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

    /// <summary>One teacher-mode run on the small hybrid: the student samples the persona anchors' prompts (the
    /// trained ones), the base steered to <paramref name="scale"/> times the persona's targets grades them; λ 0, so
    /// only the distillation moves the student. Returns the 64-sample reverse KL before and after, the rollouts and
    /// the held-out persona z of each measurement.</summary>
    private (double Before, double After, List<RolloutRecord> Rollouts, List<double> HeldZ, TrainState State) TeacherRun(string dir, double scale,
        int steps = 150, int stopAfter = 9999, bool resume = false)
    {
        string modelRoot = Path.Combine(dir, "model");
        string written = Path.Combine(modelRoot, "container");
        var (container, store, plan) = Open(Directory.Exists(written) ? written : TrainModelTests.WriteHybrid(modelRoot));
        using var _c = container;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(4), new TrainSelection(), 24) { RecomputeLayers = true };
        var personaPlan = PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(4.0, "humorous", "good"), model.TapCount, 64,
            PersonaHold.None);
        string run = Path.Combine(dir, "run");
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
                    Steps = steps, LearningRate = 1e-3, MinLearningRate = 1e-3, WarmupSteps = 0, Schedule = LrSchedule.Constant,
                    Batch = 4, Accumulate = 1, SeqLen = 24, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Keep = 1,
                    Persona = new PersonaOptions
                    {
                        Spec = "test", Mode = PersonaMode.Teacher, Share = 1, Lambda = 0, Mu = 1, LossTaps = [1], Hold = PersonaHold.None, MeasureEvery = 50,
                    },
                },
            };
        }
        // Steered by the persona (scale 1), or against it (scale −1: a −Δ teacher, the control).
        using var teacher = TokenPolicy.Open(plan, store, null, gpu: false, steering: personaPlan.Steering(scale));
        var anchors = TrainPersonaRunTests.Anchors(48);
        var prompts = anchors.Where(a => !a.Neutral && !a.HeldOut)
            .Select(a => a.Tokens[..Array.IndexOf(a.Reply, true)]).Select(t => new TrainSequence(t, new bool[t.Length])).ToList();
        var options = new OnPolicyOptions { Samples = 4, MaxNewTokens = 8, SyncEvery = 1 };
        var rollouts = new List<RolloutRecord>();
        var heldZ = new List<double>();
        using var distil = new OnPolicyDistiller(model, plan, store, null, teacher, prompts, new HashSet<int>(), 24, 1234, gpu: false, options,
            (_, p) => { if (p is RolloutRecord r) rollouts.Add(r); });
        using var persona = new PersonaTrainer(personaPlan, anchors, run, teacher: new PersonaRollouts(prompts.Count, distil.Rollout));
        var pause = new PauseControl();
        var trainer = new Trainer(model, state, prompts.Select(p => new TrainSequence(p.Tokens, p.Tokens.Select(_ => true).ToArray())).ToList(),
            Array.Empty<TrainSequence>(), run, (kind, o) =>
            {
                if (kind == "persona-eval")
                {
                    var e = JsonNode.Parse(System.Text.Json.JsonSerializer.Serialize(o, new System.Text.Json.JsonSerializerOptions
                    {
                        PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase,
                        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
                    }))!;
                    heldZ.Add(e["traits"]![0]!["taps"]![0]!["persona"]!.GetValue<double>());
                }
                if (kind == "step" && state.Step >= stopAfter) pause.Request("test");
            })
        {
            Persona = persona,
        };
        double before = distil.Evaluate(prompts, samples: 64);
        var final = trainer.Run(pause);
        double after = distil.Evaluate(prompts, samples: 64);
        return (before, after, rollouts, heldZ, final);
    }

    /// <summary>
    /// 150 CPU steps of mode teacher: the reverse KL to the steered self falls by more than 40%, and the student's
    /// held-out humorous z moves toward the target (+1). The control, a teacher steered by −Δ, must move it the other
    /// way, so a sign error in the teacher fails the test.
    /// </summary>
    [Fact]
    public void The_Small_Hybrids_Reverse_Kl_To_Its_Steered_Self_Falls_And_Its_Z_Moves_Toward_The_Target()
    {
        using var dir = new TempDir();
        var plus = TeacherRun(Path.Combine(dir.Path, "plus"), 1);
        var minus = TeacherRun(Path.Combine(dir.Path, "minus"), -1);
        output.WriteLine($"+Δ teacher: 64-sample reverse KL {plus.Before:F4} -> {plus.After:F4}; held-out humorous z {string.Join(", ", plus.HeldZ.Select(z => z.ToString("F3")))}");
        output.WriteLine($"−Δ teacher: 64-sample reverse KL {minus.Before:F4} -> {minus.After:F4}; held-out humorous z {string.Join(", ", minus.HeldZ.Select(z => z.ToString("F3")))}");
        Assert.True(plus.State.Finished);
        Assert.Equal(150, plus.Rollouts.Count(r => r.Step > 0));
        Assert.True(plus.After < 0.6 * plus.Before, $"reverse KL {plus.Before:F4} -> {plus.After:F4}");
        // The trend over the run (a least-squares slope over the measurements) to each teacher's side, each run's end
        // past the margin on that side, and the two runs apart by more than twice it: a sign error in the teacher
        // fails all three, one noisy measurement none.
        Assert.True(Slope(plus.HeldZ) > 0 && plus.HeldZ[^1] > ZMoved, $"held-out z under the +Δ teacher: {string.Join(", ", plus.HeldZ)}");
        Assert.True(Slope(minus.HeldZ) < 0 && minus.HeldZ[^1] < -ZMoved, $"held-out z under the −Δ teacher: {string.Join(", ", minus.HeldZ)}");
        Assert.True(plus.HeldZ[^1] - minus.HeldZ[^1] > 2 * ZMoved, $"+Δ ends at {plus.HeldZ[^1]:F3}, −Δ at {minus.HeldZ[^1]:F3}");
    }

    private static double Slope(IReadOnlyList<double> y)
    {
        double mx = (y.Count - 1) / 2.0, my = y.Average();
        return Enumerable.Range(0, y.Count).Sum(i => (i - mx) * (y[i] - my)) / Enumerable.Range(0, y.Count).Sum(i => (i - mx) * (i - mx));
    }

    /// <summary>How far held-out z must move (gap units) for the test to call it moved: distillation alone (λ 0)
    /// moves this toy model's residual little (CPU: +0.073 and −0.072 after 150 steps); a margin of under half that.
    /// The device engine cannot run the steered teacher on this model (linear-attention geometry), so the margin is
    /// measured on the CPU only.</summary>
    private const double ZMoved = 0.03;

    [Fact]
    public void Mode_Teacher_Resumes_Bit_Identically()
    {
        using var dir = new TempDir();
        var straight = TeacherRun(Path.Combine(dir.Path, "a"), 1, steps: 6);
        TeacherRun(Path.Combine(dir.Path, "b"), 1, steps: 6, stopAfter: 3);
        var resumed = TeacherRun(Path.Combine(dir.Path, "b"), 1, resume: true);
        Assert.True(resumed.State.Finished);
        Assert.Equal(straight.State.History.Select(h => h.Loss), resumed.State.History.Select(h => h.Loss));
        string a = Trainer.LatestCheckpoint(Path.Combine(dir.Path, "a", "run"))!, b = Trainer.LatestCheckpoint(Path.Combine(dir.Path, "b", "run"))!;
        foreach (var f in Directory.EnumerateFiles(a, "*.safetensors"))
        {
            Assert.True(File.ReadAllBytes(f).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(b, Path.GetFileName(f)))), $"{Path.GetFileName(f)} differs");
        }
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
