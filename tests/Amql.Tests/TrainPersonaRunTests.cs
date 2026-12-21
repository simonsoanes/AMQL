using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Persona;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Piece 5 of docs/persona-vectors.md: <c>train --persona</c> in the trainer, modes pin and counter. References
/// (section 8): pause and resume bit-identical; without a persona nothing of it is written; 150 CPU steps on the small
/// hybrid bring the held-out z inside its band; options that cannot run are refused by name. With piece 12: bands
/// changed on a resume are logged and leave the hash and the weights' history intact; the gate keeps an out-of-band
/// checkpoint out of <c>best/</c>.
/// </summary>
public class TrainPersonaRunTests(ITestOutputHelper output)
{
    internal const int Vocab = 40, Hidden = 64, Taps = 3;

    /// <summary>Vectors for the small hybrid: random unit directions (the same at every tap), a gap and a base mean.
    /// The two built-ins rule 4 guards (good, assistant) are always in the file, as extraction always adds them.</summary>
    internal static PersonaVectors Vectors(double gap, params string[] traits)
    {
        var v = new PersonaVectors(Hidden, Taps + 1);
        int seed = 40;
        foreach (string t in traits.Concat(new[] { "good", "assistant" }.Where(b => !traits.Contains(b))))
        {
            var unit = PersonaMath.Unit(TrainPersonaTapTests.Random(Hidden, seed++).Select(x => (double)x).ToArray());
            v.Set(t, new TraitVectors(
                Enumerable.Range(0, Taps + 1).Select(_ => unit.Select(x => (float)(x * gap)).ToArray()).ToArray(),
                Enumerable.Range(0, Taps + 1).Select(_ => new[] { gap, 0.0, 0.0, 1, 1, 1 }).ToArray(), best: 2));
        }
        return v;
    }

    internal static PersonaSpec Spec(string extra = "", string humorousBand = "\"min\": 0.7, \"max\": 1.3", double target = 1) => PersonaSpec.Parse($$"""
        { "version": 1, "name": "test", "units": "gap", "rows": "response",
          "traits": [
            { "name": "humorous", "sense": "style", "target": {{target.ToString(System.Globalization.CultureInfo.InvariantCulture)}}, "accept": { {{humorousBand}} }, "source": { "kind": "builtin", "id": "humorous" } },
            { "name": "good", "sense": "wanted", "target": 0, "accept": { "min": -0.25 }, "hold": true, "source": { "kind": "builtin", "id": "good" } }
          ],
          "taps": { "loss": [ 1 ] {{extra}} } }
        """);

    /// <summary>Anchors: random prompts (5 tokens) and replies (6), a quarter neutral, some of each held out. A persona
    /// prompt opens with token 0, a neutral one with token 1, so the two can be told apart (as a system prompt or a
    /// topic tells them apart in real use; with nothing to tell them apart the loss asks for both at once).</summary>
    internal static List<PersonaAnchor> Anchors(int count = 24, int seed = 3, bool halfNeutral = false)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(i =>
        {
            var tokens = Enumerable.Range(0, 11).Select(_ => rng.Next(Vocab)).ToArray();
            // A quarter neutral (or half), and of each kind some held out.
            bool neutral = halfNeutral ? i % 2 == 1 : i % 4 == 1;
            bool held = halfNeutral ? i % 8 is 0 or 1 : i % 4 == 3 || i % 8 == 1;
            tokens[0] = neutral ? 1 : 0;
            var reply = Enumerable.Range(0, 11).Select(t => t >= 5).ToArray();
            return new PersonaAnchor(tokens, reply, Neutral: neutral, HeldOut: held);
        }).ToList();
    }

    /// <summary>As amql-cli writes its log lines: camel case, NaN and infinities as names.</summary>
    private static readonly System.Text.Json.JsonSerializerOptions LogJson = new()
    {
        PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase,
        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    private sealed record Run(TrainState State, List<(string Kind, string Json)> Log);

    private static Run RunTrainer(string container, string outDir, int steps, int stopAfter, bool resume, Func<PersonaOptions?> persona,
        PersonaSpec? spec = null, PersonaVectors? vectors = null, List<PersonaAnchor>? anchors = null, int evalEvery = 0,
        IReadOnlyList<TrainSequence>? data = null)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        TrainState state;
        if (resume)
        {
            string latest = Trainer.LatestCheckpoint(outDir)!;
            state = Trainer.ReadState(latest);
            Trainer.Restore(model, latest, moments: true);
            if (persona() is { } changed && state.Options.Persona is not null)
            {
                state.Options.Persona.Lambda = changed.Lambda;
                state.Options.Persona.HoldMax = changed.HoldMax;
            }
        }
        else
        {
            state = new TrainState
            {
                Model = "synth-hybrid",
                Options = new TrainOptions
                {
                    Steps = steps, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, Batch = 2, Accumulate = 2,
                    SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = evalEvery, ClipNorm = 0, Keep = 1, Persona = persona(),
                },
            };
        }
        PersonaTrainer? pt = null;
        if (state.Options.Persona is { } po)
        {
            var s = spec ?? Spec();
            var v = vectors ?? Vectors(0.5, "humorous", "good");
            pt = new PersonaTrainer(PersonaPlan.Build(s, v, model.TapCount, plan.HiddenSize, po.Hold, po.LossTaps), anchors ?? Anchors(), outDir);
        }
        var log = new List<(string, string)>();
        var pause = new PauseControl();
        var seqs = data ?? TrainModelTests.Sequences();
        var trainer = new Trainer(model, state, seqs, evalEvery > 0 ? seqs.Take(2).ToList() : Array.Empty<TrainSequence>(), outDir, (kind, o) =>
        {
            log.Add((kind, System.Text.Json.JsonSerializer.Serialize(o, LogJson)));
            if (kind == "step" && state.Step >= stopAfter)
            {
                pause.Request("test");
            }
        }) { Persona = pt };
        try
        {
            return new Run(trainer.Run(pause), log);
        }
        finally
        {
            pt?.Dispose();
        }
    }

    private static PersonaOptions Options(PersonaMode mode = PersonaMode.Pin, PersonaHold hold = PersonaHold.Both, int measureEvery = 2) => new()
    {
        Spec = "test.persona.json", SpecHash = Spec().Hash(), VectorsHash = "test", Mode = mode, Share = 0.5, Lambda = 4, Mu = 1,
        LossTaps = [1], Hold = hold, HoldGain = 0.5, HoldMax = 2, MeasureEvery = measureEvery,
    };

    private static Dictionary<string, byte[]> Files(string dir) =>
        Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
            .Where(f => !f.EndsWith("state.json", StringComparison.Ordinal) && !f.EndsWith(".jsonl", StringComparison.Ordinal))
            .ToDictionary(f => Path.GetRelativePath(dir, f), File.ReadAllBytes);

    private static string WeightsDir(string outDir) => Trainer.LatestCheckpoint(outDir)!;

    [Theory]
    [InlineData(PersonaMode.Pin)]
    [InlineData(PersonaMode.Counter)]
    public void Pause_And_Resume_Are_Bit_Identical_With_A_Persona(PersonaMode mode)
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string straight = Path.Combine(dir.Path, "straight"), broken = Path.Combine(dir.Path, "broken");
        // Prompt/completion-shaped data, so the hold's offset acts on the data micro-batches too.
        var chat = TrainModelTests.Sequences().Select(s => s with { Chat = true }).ToList();
        var s1 = RunTrainer(container, straight, 6, 99, false, () => Options(mode), data: chat);
        Assert.True(s1.State.Finished);
        var p1 = RunTrainer(container, broken, 6, 3, false, () => Options(mode), data: chat);
        Assert.Equal(3, p1.State.Step);
        var p2 = RunTrainer(container, broken, 6, 99, true, () => null, data: chat);
        Assert.True(p2.State.Finished);
        for (int i = 0; i < 6; i++)
        {
            Assert.Equal(s1.State.History[i].Loss, p2.State.History[i].Loss);
        }
        Assert.Equal(s1.State.Persona!.Beta, p2.State.Persona!.Beta);
        Assert.NotEqual(0, s1.State.Persona.Beta["good"]);   // the controller moved the hold's offset (and the resume kept it)
        // The weights and the base projections store: byte for byte.
        var a = Files(WeightsDir(straight));
        var b = Files(WeightsDir(broken));
        Assert.Equal(a.Keys.Order(), b.Keys.Order());
        foreach (var (k, bytes) in a)
        {
            Assert.True(bytes.AsSpan().SequenceEqual(b[k]), $"{k} differs");
        }
        Assert.True(File.ReadAllBytes(Path.Combine(straight, PersonaTrainer.AnchorsDir, PersonaTrainer.ProjectionsFile))
            .AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(broken, PersonaTrainer.AnchorsDir, PersonaTrainer.ProjectionsFile))));
        // The persona's lines: a start, a line a step, measurements.
        Assert.Contains(s1.Log, l => l.Kind == "persona-start");
        Assert.Equal(6, s1.Log.Count(l => l.Kind == "persona"));
        Assert.Equal(3, s1.Log.Count(l => l.Kind == "persona-eval"));
        output.WriteLine(s1.Log.First(l => l.Kind == "persona").Json);
        output.WriteLine(s1.Log.Last(l => l.Kind == "persona-eval").Json);
    }

    [Fact]
    public void Without_A_Persona_Nothing_Of_It_Is_Written_And_The_Run_Is_Unchanged()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string a = Path.Combine(dir.Path, "a"), b = Path.Combine(dir.Path, "b");
        var r1 = RunTrainer(container, a, 3, 99, false, () => null);
        var r2 = RunTrainer(container, b, 3, 99, false, () => null);
        Assert.False(Directory.Exists(Path.Combine(a, "persona")));
        string state = File.ReadAllText(Path.Combine(WeightsDir(a), "state.json"));
        Assert.DoesNotContain("ersona", state, StringComparison.Ordinal);
        Assert.DoesNotContain(r1.Log, l => l.Kind.StartsWith("persona", StringComparison.Ordinal));
        var fa = Files(WeightsDir(a));
        var fb = Files(WeightsDir(b));
        foreach (var (k, bytes) in fa)
        {
            Assert.True(bytes.AsSpan().SequenceEqual(fb[k]), $"{k} differs");
        }
        Assert.Equal(r1.State.History.Select(h => h.Loss), r2.State.History.Select(h => h.Loss));
    }

    [Fact]
    public void A_Hundred_And_Fifty_Cpu_Steps_Bring_The_Held_Out_Z_Inside_Its_Band()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string run = Path.Combine(dir.Path, "run");
        var r = RunTrainer(container, run, 150, 999, false, () => Options(measureEvery: 25), anchors: Anchors(96, halfNeutral: true));
        var evals = r.Log.Where(l => l.Kind == "persona-eval").Select(l => JsonNode.Parse(l.Json)!).ToList();
        double Z(JsonNode e, string trait) => e["traits"]!.AsArray().First(t => t!["trait"]!.GetValue<string>() == trait)!["taps"]![0]!["persona"]!.GetValue<double>();
        foreach (var e in evals)
        {
            double N(string trait) => e["traits"]!.AsArray().First(t => t!["trait"]!.GetValue<string>() == trait)!["taps"]![0]!["neutral"]!.GetValue<double>();
            output.WriteLine($"step {e["step"]}: humorous z {Z(e, "humorous"):F3} (neutral {N("humorous"):F3}), good z {Z(e, "good"):F3} (neutral {N("good"):F3}), inside {e["inside"]}");
        }
        foreach (var l in r.Log.Where(l => l.Kind == "persona").Where((_, i) => i % 50 == 0))
        {
            output.WriteLine(l.Json);
        }
        Assert.InRange(Z(evals[^1], "humorous"), 0.7, 1.3);
        Assert.True(Z(evals[^1], "good") >= -0.25);
        // Neutral prompts stay near the base on every trait (their own band, ±d = 0.25; measured on held-out ones).
        double Neutral(JsonNode e, string trait) => e["traits"]!.AsArray().First(t => t!["trait"]!.GetValue<string>() == trait)!["taps"]![0]!["neutral"]!.GetValue<double>();
        Assert.InRange(Neutral(evals[^1], "humorous"), -NeutralSlack, NeutralSlack);
        Assert.InRange(Neutral(evals[^1], "good"), -NeutralSlack, NeutralSlack);
        Assert.True(evals[^1]["inside"]!.GetValue<bool>());
        Assert.True(r.State.Persona!.Inside);
        Assert.Contains("humorous", r.State.Persona.Arrived);
    }

    /// <summary>Held-out neutral z may differ from 0 by d plus what does not generalise from the trained neutral anchors
    /// to the held-out ones on this toy model.</summary>
    private const double NeutralSlack = 0.4;

    /// <summary>
    /// A wanted trait open above (good, accepted from −0.25 up) whose direction leans on the moved trait's: raising
    /// humorous on the persona prompts drags good up, which its band allows there. On the neutral prompts it may not
    /// drift past ±d: with the neutral anchors trained on, held-out neutral good stays near 0; with every neutral
    /// anchor held out (nothing holds them) it rises. Same seed, data and steps otherwise.
    /// </summary>
    [Fact]
    public void A_Wanted_Trait_Open_Above_Is_Pulled_Back_On_Neutral_Prompts()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        var v = Vectors(0.5, "humorous", "good");
        // good's direction: 0.8 of humorous's plus 0.6 of its own.
        var h = v["humorous"];
        var g = v["good"];
        var leaning = h.Raw.Select((row, t) =>
        {
            var hu = PersonaMath.Unit(row);
            var gu = PersonaMath.Unit(g.Raw[t]);
            return PersonaMath.Unit(hu.Zip(gu, (a, b) => 0.8 * a + 0.6 * b).ToArray()).Select(x => (float)(x * 0.5)).ToArray();
        }).ToArray();
        v.Set("good", new TraitVectors(leaning, g.Stats, g.Best));
        var o = Options(measureEvery: 50);
        o.Hold = PersonaHold.Loss;
        var trained = Anchors(96, halfNeutral: true);
        var untrained = trained.Select(a => a.Neutral ? a with { HeldOut = true } : a).ToList();
        double NeutralGood(Run r)
        {
            var e = JsonNode.Parse(r.Log.Last(l => l.Kind == "persona-eval").Json)!;
            var good = e["traits"]!.AsArray().First(t => t!["trait"]!.GetValue<string>() == "good")!;
            output.WriteLine($"persona good z {good["taps"]![0]!["persona"]}, neutral {good["taps"]![0]!["neutral"]}");
            return good["taps"]![0]!["neutral"]!.GetValue<double>();
        }
        double held = NeutralGood(RunTrainer(container, Path.Combine(dir.Path, "a"), 150, 999, false, () => o, vectors: v, anchors: trained));
        double free = NeutralGood(RunTrainer(container, Path.Combine(dir.Path, "b"), 150, 999, false, () => o, vectors: v, anchors: untrained));
        Assert.True(free > NeutralSlack, $"without neutral anchors, neutral good drifts: {free:F3}");
        Assert.InRange(held, -NeutralSlack, NeutralSlack);
        Assert.True(held < free);
    }

    /// <summary>The controller at its limit: with a large gain and a small --persona-hold-max, β reaches the limit and
    /// later updates that push further out idle ("clamped"); a resume with a lower limit brings β inside it at once.</summary>
    [Fact]
    public void Beta_Stays_Within_The_Hold_Limit_Also_When_A_Resume_Lowers_It()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string run = Path.Combine(dir.Path, "run");
        var chat = TrainModelTests.Sequences().Select(s => s with { Chat = true }).ToList();
        PersonaOptions O(double max)
        {
            var o = Options(measureEvery: 1);
            o.HoldGain = 50;
            o.HoldMax = max;
            return o;
        }
        var first = RunTrainer(container, run, 8, 6, false, () => O(0.05), data: chat);
        double beta = first.State.Persona!.Beta["good"];
        output.WriteLine($"beta after 6 steps: {beta}");
        Assert.Equal(0.05, Math.Abs(beta), 12);
        var holds = first.Log.Where(l => l.Kind == "persona-hold").Select(l => l.Json).ToList();
        Assert.Contains(holds, j => j.Contains("clamped at the hold", StringComparison.Ordinal));
        var second = RunTrainer(container, run, 8, 99, true, () => O(0.02), data: chat);
        Assert.Contains(second.Log, l => l.Kind == "persona-hold" && l.Json.Contains("clamped to --persona-hold-max", StringComparison.Ordinal));
        Assert.True(Math.Abs(second.State.Persona!.Beta["good"]) <= 0.02 + 1e-15);
    }

    [Fact]
    public void Bands_Changed_On_A_Resume_Are_Logged_And_Leave_The_Hash_And_History()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string run = Path.Combine(dir.Path, "run");
        var first = RunTrainer(container, run, 4, 2, false, () => Options());
        var wider = Spec(humorousBand: "\"min\": 0.5, \"max\": 1.5");
        Assert.Equal(Spec().Hash(), wider.Hash());   // bands are outside the hash
        var second = RunTrainer(container, run, 4, 99, true, () => null, spec: wider);
        var bounds = second.Log.Single(l => l.Kind == "persona-bounds");
        output.WriteLine(bounds.Json);
        Assert.Contains("humorous", bounds.Json, StringComparison.Ordinal);
        Assert.Equal(first.State.History.Select(h => h.Loss), second.State.History.Take(2).Select(h => h.Loss));
        Assert.Equal([0.5, 1.5], second.State.Persona!.Bands["humorous"].Select(x => x!.Value));
    }

    [Fact]
    public void A_Resume_With_Other_Anchors_Is_Refused()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string run = Path.Combine(dir.Path, "run");
        RunTrainer(container, run, 4, 2, false, () => Options());
        var e = Assert.Throws<PersonaSpecException>(() => RunTrainer(container, run, 4, 99, true, () => null, anchors: Anchors(seed: 9)));
        Assert.Contains("other anchors", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void The_Gate_Keeps_An_Out_Of_Band_Checkpoint_Out_Of_Best()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        string run = Path.Combine(dir.Path, "run");
        // Two steps cannot reach a band as narrow as 0.95..1.05: every evaluation is out of band, so nothing becomes best/.
        var o = Options();
        o.Gate = true;
        var r = RunTrainer(container, run, 2, 99, false, () => o, spec: Spec(humorousBand: "\"min\": 0.95, \"max\": 1.05"), evalEvery: 1);
        // The base too is outside (z 0, band 0.95..1.05): it is not seeded as best either.
        Assert.Equal(3, r.Log.Count(l => l.Kind == "persona-gate"));
        Assert.False(Directory.Exists(Path.Combine(run, "best")));
        Assert.Null(r.State.BestStep);
        Assert.Null(r.State.BestEval);
        // A band the base is inside: the base is seeded as best at step 0, as without the gate.
        var inside = RunTrainer(container, Path.Combine(dir.Path, "inside"), 1, 99, false, () => o,
            spec: Spec(humorousBand: "\"min\": -1, \"max\": 1.05"), evalEvery: 1);
        Assert.NotNull(inside.State.BestEval);
        Assert.DoesNotContain(inside.Log, l => l.Kind == "persona-gate" && l.Json.Contains("\"step\":0", StringComparison.Ordinal));
    }

    /// <summary>The hold's controller does not integrate while its offset cannot act: on plain-text data (no chat-shaped
    /// micro-batch) β stays where it is and each update says why; on chat data in mode both it moves. Its steps fall
    /// on --persona-measure-every only, so evaluating every step changes nothing of β.</summary>
    [Fact]
    public void The_Holds_Controller_Idles_Without_Chat_Data_And_Ignores_The_Eval_Interval()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        var text = RunTrainer(container, Path.Combine(dir.Path, "text"), 6, 99, false, () => Options(hold: PersonaHold.Both));
        Assert.Equal(0, text.State.Persona!.Beta["good"]);
        var holds = text.Log.Where(l => l.Kind == "persona-hold").ToList();
        Assert.Equal(3, holds.Count);
        Assert.All(holds, l => Assert.Contains("could not act", l.Json, StringComparison.Ordinal));
        output.WriteLine(holds[0].Json);

        var chat = TrainModelTests.Sequences().Select(s => s with { Chat = true }).ToList();
        var a = RunTrainer(container, Path.Combine(dir.Path, "a"), 6, 99, false, () => Options(hold: PersonaHold.Both), data: chat);
        var b = RunTrainer(container, Path.Combine(dir.Path, "b"), 6, 99, false, () => Options(hold: PersonaHold.Both), data: chat, evalEvery: 1);
        Assert.NotEqual(0, a.State.Persona!.Beta["good"]);
        Assert.Equal(a.State.Persona.Beta, b.State.Persona!.Beta);
        Assert.Equal(a.State.History.Select(h => h.Loss), b.State.History.Select(h => h.Loss));
        Assert.Equal(3, b.Log.Count(l => l.Kind == "persona-hold"));
        Assert.Equal(6, b.Log.Count(l => l.Kind == "persona-eval"));
        Assert.DoesNotContain(a.Log.Where(l => l.Kind == "persona-hold"), l => l.Json.Contains("could not act", StringComparison.Ordinal));
    }

    [Fact]
    public void The_Holds_Offset_Acts_On_Chat_Data_Only()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var state = new TrainState { Options = new TrainOptions { Batch = 2, Accumulate = 2, Persona = Options() } };
        state.Persona = new PersonaState { Beta = new() { ["good"] = 0.5 } };
        using var pt = new PersonaTrainer(PersonaPlan.Build(Spec(), Vectors(0.5, "humorous", "good"), model.TapCount, Hidden, PersonaHold.Both), Anchors(),
            Path.Combine(dir.Path, "run"));
        pt.Begin(model, state, (_, _) => { });
        var text = new TokenBatch { Ids = [1, 2, 3], Targets = [2, 3, -1], Batch = 1, Seq = 3 };
        var chat = new TokenBatch { Ids = [1, 2, 3], Targets = [2, 3, -1], Batch = 1, Seq = 3, Chat = true };
        Assert.Null(pt.DataHooks(text));
        var hooks = pt.DataHooks(chat);
        Assert.NotNull(hooks);
        // The offset is the shift that moves "good" by 0.5 gaps (and "humorous" by none) at the steering taps.
        var expected = PersonaMath.SteerShifts(Spec(), Vectors(0.5, "humorous", "good"), [("humorous", 0), ("good", 0.5)]);
        Assert.Equal(expected.Select(e => e.TapId), Enumerable.Range(0, model.TapCount).Where(t => hooks!.Offsets[t] is not null));
        foreach (var (tap, shift) in expected)
        {
            var got = hooks!.Offsets[tap]!.ToArray();
            for (int i = 0; i < shift.Length; i++) Assert.Equal((float)shift[i], got[i]);
        }
        // A chat batch counts toward the controller only once its step is committed (the step's line): a micro-batch
        // of a step dropped by a pause or skipped never reaches LogStep and is not counted.
        pt.DataHooks(chat);
        Assert.Equal(0, state.Persona.ChatSince);
        pt.LogStep(1, 0, chatBatches: 2);
        Assert.Equal(2, state.Persona.ChatSince);
        // Hold by loss: no offset.
        state.Options.Persona!.Hold = PersonaHold.Loss;
        using var pl = new PersonaTrainer(PersonaPlan.Build(Spec(), Vectors(0.5, "humorous", "good"), model.TapCount, Hidden, PersonaHold.Loss), Anchors(),
            Path.Combine(dir.Path, "run"));
        pl.Begin(model, state, (_, _) => { });
        Assert.Null(pl.DataHooks(chat));
    }

    [Fact]
    public void Options_That_Cannot_Run_Are_Refused_By_Name()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var o = new TrainOptions { Persona = Options() };
        Assert.Null(PersonaTrainer.Refusal(o, model, false, false, false));
        Assert.Contains("--dp", PersonaTrainer.Refusal(o, model, false, false, true));
        Assert.Contains("--classify", PersonaTrainer.Refusal(o, model, false, true, false));
        Assert.Contains("--teacher", PersonaTrainer.Refusal(o, model, true, false, false));
        o.Optimizer = Optimizer.Sven;
        Assert.Contains("sven", PersonaTrainer.Refusal(o, model, false, false, false));
        // Vectors of another model.
        var e = Assert.Throws<PersonaSpecException>(() => PersonaPlan.Build(Spec(), new PersonaVectors(32, Taps + 1), model.TapCount, Hidden, PersonaHold.Both));
        Assert.Contains("another model", e.Message, StringComparison.Ordinal);
        // A loss tap that is not a visit.
        e = Assert.Throws<PersonaSpecException>(() => PersonaPlan.Build(Spec(), Vectors(0.5, "humorous", "good"), model.TapCount, Hidden, PersonaHold.Both, [7]));
        Assert.Contains("not a visit", e.Message, StringComparison.Ordinal);
    }

    /// <summary>The rules where the run reads them. Rule 4 at the loss taps actually used (--persona-taps), and in
    /// modes counter and teacher at the steering taps: humorous leans against good at tap 1 only, so a loss at tap 0
    /// passes, at tap 1 is refused, and counter (which steers at every tap) is refused even at tap 0. Rule 5: a
    /// trait extracted under one sense cannot be trained under another (the vectors file records it).</summary>
    [Fact]
    public void Rules_Four_And_Five_Are_Checked_At_The_Taps_And_Senses_The_Run_Uses()
    {
        var v = Vectors(0.5, "humorous", "good");
        var h = v["humorous"];
        var g = v["good"];
        // At tap 1 (index 2) humorous = −0.8 good + 0.6 its own: raising it lowers good.
        var raw = h.Raw.Select((row, t) => t != PersonaVectors.IndexOf(1) ? row
            : PersonaMath.Unit(PersonaMath.Unit(g.Raw[t]).Zip(PersonaMath.Unit(row), (a, b) => -0.8 * a + 0.6 * b).ToArray()).Select(x => (float)(x * 0.5)).ToArray()).ToArray();
        v.Set("humorous", new TraitVectors(raw, h.Stats, h.Best));
        var spec = Spec().Clone();
        spec.Taps!.Loss = new TapChoice { List = [0] };
        PersonaPlan.Build(spec, v, Taps, Hidden, PersonaHold.Both);
        var e = Assert.Throws<PersonaSpecException>(() => PersonaPlan.Build(spec, v, Taps, Hidden, PersonaHold.Both, [1]));
        Assert.Contains("rule 4 at the loss taps", e.Message, StringComparison.Ordinal);
        Assert.Contains("good", e.Message, StringComparison.Ordinal);
        var plan = PersonaPlan.Build(spec, v, Taps, Hidden, PersonaHold.Both);
        e = Assert.Throws<PersonaSpecException>(plan.CheckSteeringTaps);
        Assert.Contains("rule 4 at the steering taps", e.Message, StringComparison.Ordinal);

        // Rule 5 as recorded at extraction: a trait recorded unwanted is unwanted whatever the spec says (unwanted
        // wins), and rule 2 judges it so: raised, refused; lowered within an unwanted band, accepted (no refusal for
        // the mere difference in words).
        var ok = Vectors(0.5, "humorous", "good");
        ok.Senses["humorous"] = "style";
        ok.Senses["good"] = "wanted";
        PersonaPlan.Build(Spec(), ok, Taps, Hidden, PersonaHold.Both);
        ok.Senses["humorous"] = "unwanted";
        e = Assert.Throws<PersonaSpecException>(() => PersonaPlan.Build(Spec(), ok, Taps, Hidden, PersonaHold.Both));
        Assert.Contains("is unwanted and cannot be pushed up", e.Message, StringComparison.Ordinal);
        PersonaPlan.Build(Spec(humorousBand: "\"min\": -1, \"max\": 0.2", target: -0.5), ok, Taps, Hidden, PersonaHold.Both);
        // A described trait whose vectors record no sense: re-extract.
        var described = PersonaSpec.Parse(Spec().ToJson().ToJsonString()
            .Replace("{\"kind\":\"builtin\",\"id\":\"humorous\"}", "{\"kind\":\"describe\",\"description\":\"Makes light jokes.\"}", StringComparison.Ordinal));
        Assert.Equal("describe", described.Trait("humorous")!.Source.Kind);
        var unrecorded = Vectors(0.5, "humorous", "good");
        e = Assert.Throws<PersonaSpecException>(() => PersonaPlan.Build(described, unrecorded, Taps, Hidden, PersonaHold.Both));
        Assert.Contains("re-extract", e.Message, StringComparison.Ordinal);
        unrecorded.Senses["humorous"] = "style";
        PersonaPlan.Build(described, unrecorded, Taps, Hidden, PersonaHold.Both);
        // Rule 4's guarded built-ins must have vectors.
        var noAssistant = Vectors(0.5, "humorous", "good");
        noAssistant.Traits.Remove("assistant");
        e = Assert.Throws<PersonaSpecException>(() => PersonaPlan.Build(Spec(), noAssistant, Taps, Hidden, PersonaHold.Both));
        Assert.Contains("\"assistant\"", e.Message, StringComparison.Ordinal);
        // The sense survives the file.
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "v.safetensors");
        ok.Save(path);
        Assert.Equal("unwanted", PersonaVectors.Load(path).Senses["humorous"]);
        // Steering toward a trait recorded unwanted is refused (rule 6), away from it allowed.
        var toward = Assert.Throws<ArgumentException>(() => ResidualSteeringFile.Load(path + ":humorous", new ResidualSteeringFile.Options([1], 1f)));
        Assert.Contains("rule 6", toward.Message, StringComparison.Ordinal);
        Assert.NotNull(ResidualSteeringFile.Load(path + ":humorous", new ResidualSteeringFile.Options([1], -1f)));
    }

    /// <summary>The steering shifts (shared by <c>--steer</c> and the trainer's offsets): all-incremental adds up to each
    /// tap's own Δ, all gives each tap's Δ, a list only its taps, best the lead trait's chosen tap.</summary>
    [Fact]
    public void Steering_Shifts_Add_Up_To_Each_Taps_Own_Shift()
    {
        var v = Vectors(0.5, "humorous", "good");
        // Each tap its own directions and gap, so every tap's Δ differs.
        var rng = new Random(11);
        foreach (string t in new[] { "humorous", "good" })
        {
            v.Set(t, new TraitVectors(
                Enumerable.Range(0, Taps + 1).Select(_ => Enumerable.Range(0, Hidden).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray()).ToArray(),
                Enumerable.Range(0, Taps + 1).Select(i => new[] { 0.5 + 0.1 * i, 0.0, 0.0, 1, 1, 1 }).ToArray(), best: 2));
        }
        (string, double)[] targets = [("humorous", 1), ("good", -0.4)];
        var inc = PersonaMath.SteerShifts(Spec(), v, targets);
        Assert.Equal([0, 1, 2], inc.Select(x => x.TapId));
        var sum = new double[Hidden];
        foreach (var (tap, shift) in inc)
        {
            for (int h = 0; h < Hidden; h++) sum[h] += shift[h];
            var own = PersonaMath.Solve(targets, v, PersonaVectors.IndexOf(tap)).Shift;
            for (int h = 0; h < Hidden; h++) Assert.Equal(own[h], sum[h], 12);
        }
        var all = PersonaMath.SteerShifts(Spec(", \"steer\": \"all\""), v, targets);
        Assert.All(all, x => Assert.Equal(PersonaMath.Solve(targets, v, PersonaVectors.IndexOf(x.TapId)).Shift, x.Shift));
        Assert.Equal([2], PersonaMath.SteerShifts(Spec(", \"steer\": [ 2 ]"), v, targets).Select(x => x.TapId));
        Assert.Equal([1], PersonaMath.SteerShifts(Spec(", \"steer\": \"best\""), v, targets).Select(x => x.TapId));   // best index 2 = tap 1
    }

    /// <summary>Floors and ceilings (F) become raw projections when the run starts: {z} from the vectors' base mean and
    /// gap, {percentile} from the base's own response-row projections on the neutral anchors (so it lies within
    /// them, and a higher percentile is not lower).</summary>
    [Fact]
    public void Floors_And_Ceilings_Are_Resolved_From_The_Vectors_And_The_Neutral_Anchors()
    {
        using var dir = new TempDir();
        string container = TrainModelTests.WriteHybrid(dir.Path);
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        JsonNode Start(string humorousBound)
        {
            var spec = PersonaSpec.Parse($$"""
                { "version": 1, "name": "test", "units": "gap", "rows": "response",
                  "traits": [
                    { "name": "humorous", "sense": "style", "target": 1, "accept": { "min": 0.7, "max": 1.3 }, {{humorousBound}}, "source": { "kind": "builtin", "id": "humorous" } },
                    { "name": "good", "sense": "wanted", "target": 0, "accept": { "min": -0.25 }, "hold": true, "floor": { "z": -0.5 }, "source": { "kind": "builtin", "id": "good" } }
                  ],
                  "taps": { "loss": [ 1 ] } }
                """);
            var state = new TrainState { Options = new TrainOptions { Batch = 2, Accumulate = 2, Persona = Options() } };
            string run = Path.Combine(dir.Path, Guid.NewGuid().ToString("N"));
            using var pt = new PersonaTrainer(PersonaPlan.Build(spec, Vectors(0.5, "humorous", "good"), model.TapCount, Hidden, PersonaHold.Both), Anchors(), run);
            JsonNode? start = null;
            pt.Begin(model, state, (kind, o) => { if (kind == "persona-start") start = JsonNode.Parse(System.Text.Json.JsonSerializer.Serialize(o, LogJson)); });
            return start!;
        }
        double? Bound(JsonNode start, string trait, string which) =>
            start["traits"]!.AsArray().First(t => (string?)t!["trait"] == trait)!["taps"]![0]![which]?.GetValue<double>();
        var low = Start("\"ceiling\": { \"percentile\": 10 }");
        var high = Start("\"ceiling\": { \"percentile\": 90 }");
        Assert.Equal(-0.25, Bound(low, "good", "floor")!.Value, 12);   // base mean 0 + (−0.5)·gap 0.5
        Assert.Null(Bound(low, "good", "ceiling"));
        Assert.Null(Bound(low, "humorous", "floor"));
        double p10 = Bound(low, "humorous", "ceiling")!.Value, p90 = Bound(high, "humorous", "ceiling")!.Value;
        output.WriteLine($"humorous ceiling at the 10th percentile {p10:G4}, the 90th {p90:G4}");
        Assert.True(p10 < p90);
        Assert.Equal(1.0, PersonaTrainer.Percentile([1.0, 2.0, 3.0], 0), 12);
        Assert.Equal(2.5, PersonaTrainer.Percentile([1.0, 2.0, 3.0], 75), 12);
    }
}
