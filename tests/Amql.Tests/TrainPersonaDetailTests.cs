using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Persona;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Details of the persona's run that the review asked to pin down: mode counter's −Δ on the reply's rows whatever
/// rows the loss reads; rollout rows by the spec's <c>rows</c>; shift-form and absolute-form z logged apart; the base
/// projections store keyed by the starting weights; long prompts shortened inside the user's text; the stop token
/// kept in an anchor's reply; the state's dictionaries ordinal after a round trip.
/// </summary>
public sealed class TrainPersonaDetailTests(ITestOutputHelper output) : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static PersonaSpec Spec(string rows) =>
        PersonaSpec.Parse(TrainPersonaRunTests.Spec().ToJson().ToJsonString().Replace("\"rows\":\"response\"", $"\"rows\":\"{rows}\"", StringComparison.Ordinal));

    private static PersonaOptions Options(PersonaMode mode) => new()
    {
        Spec = "test", Mode = mode, Share = 0.5, Lambda = 2, Mu = 1, LossTaps = [1], Hold = PersonaHold.Both, MeasureEvery = 2,
    };

    private (Vindex3Container, OperandStore, ComponentOpPlan) Open()
    {
        var c = Vindex3Container.Open(TrainModelTests.WriteHybrid(Path.Combine(_dir.Path, Guid.NewGuid().ToString("N"))));
        var store = c.CreateOperandStore();
        return (c, store, Planner.Plan(c, "target", store));
    }

    private static JsonNode StepLine(TrainableModel model, PersonaPlan plan, PersonaMode mode, string run, PersonaRollouts? rollouts = null,
        List<PersonaAnchor>? data = null)
    {
        JsonNode? line = null;
        var log = new Action<string, object>((kind, o) =>
        {
            if (kind == "persona")
            {
                line = JsonNode.Parse(JsonSerializer.Serialize(o, new JsonSerializerOptions
                {
                    PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
                    NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
                }));
            }
        });
        using var pt = new PersonaTrainer(plan, TrainPersonaRunTests.Anchors(), run, data, rollouts);
        var state = new TrainState { Options = new TrainOptions { Batch = 2, Accumulate = 2, Persona = Options(mode) } };
        pt.Begin(model, state, log);
        model.Parameters.ZeroGrads();
        pt.Gradients(1);
        pt.LogStep(1, 0);
        return line!;
    }

    [Fact]
    public void Counters_Minus_Delta_Sits_On_The_Reply_Rows_Whatever_Rows_The_Loss_Reads()
    {
        var (c, store, plan) = Open();
        using var _c = c;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var v = TrainPersonaRunTests.Vectors(0.5, "humorous", "good");
        double Behaviour(string rows) => StepLine(model, PersonaPlan.Build(Spec(rows), v, model.TapCount, 64, PersonaHold.Both), PersonaMode.Counter,
            Path.Combine(_dir.Path, rows))["behaviour"]!.GetValue<double>();
        double response = Behaviour("response"), last = Behaviour("last-prompt"), first = Behaviour("response+first");
        output.WriteLine($"C′ cross-entropy: response {response:G9}, last-prompt {last:G9}, response+first {first:G9}");
        Assert.True(response > 0);
        Assert.Equal(response, last);
        Assert.Equal(response, first);
    }

    [Fact]
    public void Rollout_Rows_Follow_The_Specs_Rows()
    {
        var (c, store, plan) = Open();
        using var _c = c;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var v = TrainPersonaRunTests.Vectors(0.5, "humorous", "good");
        // Two sequences of 6: prompt of 3 then 3 sampled tokens (row 2 predicts the first), padding repeats.
        var batch = new TokenBatch
        {
            Ids = [0, 5, 6, 7, 8, 9, 0, 4, 11, 12, 13, 13], Batch = 2, Seq = 6,
            Targets = [-1, -1, 7, 8, 9, -1, -1, 11, 12, 13, -1, -1],
        };
        int[] Rows(string rows) => new PersonaTrainer(PersonaPlan.Build(Spec(rows), v, model.TapCount, 64, PersonaHold.Both), TrainPersonaRunTests.Anchors(),
            Path.Combine(_dir.Path, rows)).SampledRows(batch).Rows;
        Assert.Equal([3, 4, 5, 8, 9, 10], Rows("response"));
        Assert.Equal([2, 7], Rows("last-prompt"));
        Assert.Equal([2, 3, 4, 5, 7, 8, 9, 10], Rows("response+first"));
    }

    [Fact]
    public void Shift_Form_And_Absolute_Form_Z_Are_Logged_Apart()
    {
        var (c, store, plan) = Open();
        using var _c = c;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var pp = PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(0.5, "humorous", "good"), model.TapCount, 64, PersonaHold.Both);
        var batch = new TokenBatch
        {
            Ids = [0, 5, 6, 7, 8, 9, 0, 4, 11, 12, 13, 13], Batch = 2, Seq = 6, Targets = [-1, -1, 7, 8, 9, -1, -1, 11, 12, 13, -1, -1],
            Advantages = new float[12], SampleLogprobs = new float[12],
        };
        var teacher = StepLine(model, pp, PersonaMode.Teacher, Path.Combine(_dir.Path, "t"), new PersonaRollouts(4, (_, micro) => micro.Select(_ => batch).ToList()));
        var pin = StepLine(model, pp, PersonaMode.Pin, Path.Combine(_dir.Path, "p"));
        var rng = new Random(2);
        var data = Enumerable.Range(0, 6).Select(_ =>
        {
            var t = Enumerable.Range(0, 10).Select(_ => rng.Next(40)).ToArray();
            return new PersonaAnchor(t, t.Select((_, i) => i >= 4).ToArray(), false, false);
        }).ToList();
        var dataLine = StepLine(model, pp, PersonaMode.Data, Path.Combine(_dir.Path, "d"), data: data);
        output.WriteLine(teacher.ToJsonString());
        JsonNode H(JsonNode l) => l["traits"]![0]!;
        Assert.NotNull(H(teacher)["z"]);
        Assert.NotNull(H(teacher)["zAbsolute"]);
        Assert.NotNull(H(pin)["z"]);
        Assert.Null(H(pin)["zAbsolute"]);
        Assert.Null(H(dataLine)["z"]);
        Assert.NotNull(H(dataLine)["zAbsolute"]);
    }

    [Fact]
    public void A_Store_From_Other_Starting_Weights_Is_Refused()
    {
        var (c, store, plan) = Open();
        using var _c = c;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var pp = PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(0.5, "humorous", "good"), model.TapCount, 64, PersonaHold.Both);
        string run = Path.Combine(_dir.Path, "run");
        void Start()
        {
            using var pt = new PersonaTrainer(pp, TrainPersonaRunTests.Anchors(), run);
            pt.Begin(model, new TrainState { Options = new TrainOptions { Batch = 2, Persona = Options(PersonaMode.Pin) } }, (_, _) => { });
        }
        Start();
        Start();   // the same weights: the store is theirs
        var p = model.Parameters.Trainable.First();
        var values = p.Value.ToArray();
        values[0] += 1e-3f;
        model.Backend.Upload(p.Value, values);
        var e = Assert.Throws<PersonaSpecException>(Start);
        Assert.Contains("starting weights", e.Message, StringComparison.Ordinal);
    }

    /// <summary>The store's key also holds the frozen base (the container's weights and the starting patch, as the
    /// command line hashes them): a store taken over another base is refused even with the same trainable weights.
    /// A run begun before the key held the weights resumes under the older key, with a persona-legacy line.</summary>
    [Fact]
    public void A_Store_Over_Another_Frozen_Base_Is_Refused_And_An_Older_Run_Resumes_Under_Its_Old_Key()
    {
        var (c, store, plan) = Open();
        using var _c = c;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        var pp = PersonaPlan.Build(TrainPersonaRunTests.Spec(), TrainPersonaRunTests.Vectors(0.5, "humorous", "good"), model.TapCount, 64, PersonaHold.Both);
        string run = Path.Combine(_dir.Path, "frozen");
        void Start(string? baseWeights)
        {
            var o = Options(PersonaMode.Pin);
            o.BaseWeights = baseWeights;
            using var pt = new PersonaTrainer(pp, TrainPersonaRunTests.Anchors(), run);
            pt.Begin(model, new TrainState { Options = new TrainOptions { Batch = 2, Persona = o } }, (_, _) => { });
        }
        Start("sha256:container-a");
        Start("sha256:container-a");
        var e = Assert.Throws<PersonaSpecException>(() => Start("sha256:container-b|patch:1234"));
        Assert.Contains("starting weights", e.Message, StringComparison.Ordinal);

        // An older run: no StartWeights in its state, its manifest under the key the earlier build wrote.
        string old = Path.Combine(_dir.Path, "old");
        var lines = new List<string>();
        using (var first = new PersonaTrainer(pp, TrainPersonaRunTests.Anchors(), old))
        {
            first.Begin(model, new TrainState { Options = new TrainOptions { Batch = 2, Persona = Options(PersonaMode.Pin) } }, (_, _) => { });
        }
        var resumedOptions = Options(PersonaMode.Pin);
        using var resumed = new PersonaTrainer(pp, TrainPersonaRunTests.Anchors(), old);
        // What the earlier build hashed: vectors, taps, rows, traits, then the anchors.
        using var sha = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        sha.AppendData(System.Text.Encoding.UTF8.GetBytes($"{resumedOptions.VectorsHash}|1|response|humorous,good\n"));
        foreach (var a in TrainPersonaRunTests.Anchors())
        {
            sha.AppendData(System.Text.Encoding.UTF8.GetBytes(
                $"{(a.Neutral ? 'n' : 'p')}{(a.HeldOut ? 'h' : 't')}:{string.Join(",", a.Tokens)}:{string.Concat(a.Reply.Select(r => r ? '1' : '0'))}\n"));
        }
        string manifestPath = Path.Combine(old, PersonaTrainer.AnchorsDir, PersonaTrainer.ManifestFile);
        var manifest = JsonNode.Parse(File.ReadAllText(manifestPath))!;
        manifest["key"] = Convert.ToHexStringLower(sha.GetHashAndReset());
        File.WriteAllText(manifestPath, manifest.ToJsonString());
        resumed.Begin(model, new TrainState { Step = 3, Options = new TrainOptions { Batch = 2, Persona = resumedOptions } }, (kind, _) => lines.Add(kind));
        Assert.Contains("persona-legacy", lines);
    }

    [Fact]
    public void A_Long_Prompt_Is_Shortened_Inside_Its_User_Text()
    {
        // BOS 1, system 2 2, user text 10..19, assistant opener 3 4.
        int[] ids = [1, 2, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 3, 4];
        var p = new PersonaAnchorMaker.Prompt(ids, null, false, false, (3, 10));
        Assert.Equal(ids, PersonaAnchorMaker.Shorten(p, 15));
        Assert.Equal([1, 2, 2, 10, 11, 12, 17, 18, 19, 3, 4], PersonaAnchorMaker.Shorten(p, 11));
        Assert.Throws<InvalidOperationException>(() => PersonaAnchorMaker.Shorten(p, 4));
        // No span given: the middle of the whole prompt, so its first and last tokens stay.
        var whole = PersonaAnchorMaker.Shorten(p with { Cut = null }, 9);
        Assert.Equal(9, whole.Length);
        Assert.Equal(1, whole[0]);
        Assert.Equal(4, whole[^1]);
    }

    /// <summary>A greedy reply keeps the stop token it ended on; a model that stops at once has an empty reply and
    /// is refused (a lone stop token is no reply).</summary>
    [Fact]
    public void The_Stop_Token_Ends_An_Anchors_Reply_And_Is_Kept()
    {
        var (c, store, plan) = Open();
        using var _c = c;
        using var _s = store;
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32);
        // A prompt whose greedy continuation (nothing stopping it) brings a new token after its first; stop there.
        var (prompt, free, k) = Enumerable.Range(1, 39).Select(a =>
        {
            var q = new PersonaAnchorMaker.Prompt([0, a, 6, 7], null, false, false);
            var f = PersonaAnchorMaker.Make(model, [q], (_, _) => [], new HashSet<int>(), 8, 16, 1)[0].Tokens[4..];
            int at = Enumerable.Range(1, f.Length - 1).FirstOrDefault(i => !f[..i].Contains(f[i]));
            return (q, f, at);
        }).First(x => x.at > 0);
        var anchors = PersonaAnchorMaker.Make(model, [prompt], (_, _) => [], new HashSet<int> { free[k] }, 8, 16, 1);
        Assert.Equal(free[..(k + 1)], anchors[0].Tokens[4..]);
        Assert.Equal(free[k], anchors[0].Tokens[^1]);
        // Every token stops: the reply would be the stop token alone.
        var e = Assert.Throws<InvalidOperationException>(() =>
            PersonaAnchorMaker.Make(model, [prompt], (_, _) => [], Enumerable.Range(0, 40).ToHashSet(), 8, 16, 1));
        Assert.Contains("empty reply", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void The_States_Dictionaries_Stay_Ordinal_After_A_Round_Trip()
    {
        var s = new PersonaState();
        s.Beta["b"] = 1;
        s.Beta["B"] = 2;
        s.Beta["a"] = 3;
        var back = JsonSerializer.Deserialize<PersonaState>(JsonSerializer.Serialize(s))!;
        Assert.Same(StringComparer.Ordinal, back.Beta.Comparer);
        Assert.Same(StringComparer.Ordinal, back.LastInside.Comparer);
        Assert.Same(StringComparer.Ordinal, back.Bands.Comparer);
        Assert.Equal(["B", "a", "b"], back.Beta.Keys);
    }
}
