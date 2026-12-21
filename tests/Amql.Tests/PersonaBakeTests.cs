using System.Text;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Classify;
using Amql.Hf;
using Amql.Inference;
using Amql.Persona;
using Amql.Train;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// persona bake and persona flag (docs/persona-vectors.md, sections 4 D and E, piece 10): the rank-one solve against
/// distil refuse's as it was written before the two shared it; bake's rounds on a synthetic linear model, where a
/// patch can move the fitted rows exactly; bake on a small real model through the GPU engine, against steering by the
/// same shift at the tap; the rules refusing before any model is opened; flag's values against a direct computation,
/// a flagged file sorted by a classify rules file of kind none, and rule 6. GPU parts skip without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class PersonaBakeTests(ITestOutputHelper output)
{
    // ── helpers ──────────────────────────────────────────────────────────────

    private static float[] Floats(double[] x) => x.Select(v => (float)v).ToArray();

    private static float[] RandomFloats(Random rng, int n, double scale = 1) => Floats(PersonaMathTests.Gaussian(rng, n, scale));

    /// <summary>A vectors file: each trait's raw vector is its unit direction times <paramref name="gap"/> at every tap, its
    /// classes at base + gap and base, its chosen tap <paramref name="best"/>.</summary>
    private static PersonaVectors Vectors(int hidden, int taps, IReadOnlyDictionary<string, double[]> directions, double gap, double baseMean, int best)
    {
        var v = new PersonaVectors(hidden, taps);
        foreach (var (name, dir) in directions)
        {
            var unit = PersonaMath.Unit(dir);
            v.Set(name, new TraitVectors(
                Enumerable.Range(0, taps).Select(_ => Floats(unit.Select(x => x * gap).ToArray())).ToArray(),
                Enumerable.Range(0, taps).Select(_ => new[] { baseMean + gap, baseMean, baseMean, 1.0, 1.0, 1.0 }).ToArray(),
                best));
        }
        return v;
    }

    private static string Trait(string name, string id, string sense, double target, string min, string max, bool hold = false) =>
        $$"""{ "name": "{{name}}", "sense": "{{sense}}", "target": {{target.ToString(System.Globalization.CultureInfo.InvariantCulture)}}, "accept": { "min": {{min}}, "max": {{max}} }{{(hold ? ", \"hold\": true" : "")}}, "source": { "kind": "builtin", "id": "{{id}}" } }""";

    private static string Assistant => Trait("assistant", "assistant-axis", "wanted", 0, "-0.25", "null", hold: true);

    private static string Good(double target = 0) => Trait("good", "good", "wanted", target, target < 0 ? "-1" : "-0.25", "null", hold: target == 0);

    private static string Humorous(double target = 1) => Trait("humorous", "humorous", "style", target, "0.7", "1.3");

    /// <summary>A spec file in <paramref name="dir"/> with these traits, prompt files and a vectors file beside it.</summary>
    private static string WriteSpec(string dir, PersonaVectors vectors, params string[] traits)
    {
        File.WriteAllLines(Path.Combine(dir, "persona.jsonl"), Enumerable.Range(0, 8).Select(i => $$"""{"prompt": "Tell me something {{i}}"}"""));
        File.WriteAllLines(Path.Combine(dir, "neutral.jsonl"), Enumerable.Range(0, 8).Select(i => $$"""{"prompt": "What is {{i}} + 1?"}"""));
        vectors.Save(Path.Combine(dir, "v.safetensors"));
        string path = Path.Combine(dir, "test.persona.json");
        File.WriteAllText(path, $$"""
            { "version": 1, "name": "test", "units": "gap", "rows": "response",
              "traits": [ {{string.Join(",\n", traits)}} ],
              "taps": { "loss": [ 1 ] },
              "prompts": { "persona": "persona.jsonl", "neutral": "neutral.jsonl", "heldOut": { "share": 0.25, "seed": 0 } },
              "vectors": { "file": "v.safetensors" } }
            """);
        return path;
    }

    private static string CliRefusal(params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => ClassifyCli.Call("PersonaCommand", [typeof(string[])], [args]));
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    /// <summary>
    /// A linear model: each response row has, for every edited layer, a key that is a component shared by the prompt's
    /// first token plus row noise; the residual at the tap is row noise plus Σ_l ΔW_l k_l. Keys do not depend on the
    /// patch, so a patch moves a row by exactly what the solve asked of it.
    /// </summary>
    private sealed class LinearModel(IReadOnlyDictionary<int, float[]> deltas, int[] layers, int hidden, int width) : IBakeModel
    {
        public BakeCapture Capture(BakeSequence sequence, string rows)
        {
            Assert.Equal("response", rows);
            var c = new BakeCapture();
            foreach (int l in layers) c.Keys[l] = new List<float[]>();
            int seed = sequence.Prompt.Concat(sequence.Reply).Aggregate(17, (h, x) => unchecked(h * 31 + x));
            for (int r = 0; r < sequence.Reply.Length; r++)
            {
                var rng = new Random(seed + r);
                var residual = PersonaMathTests.Gaussian(rng, hidden);
                foreach (int l in layers)
                {
                    var shared = PersonaMathTests.Gaussian(new Random(1000 * l + sequence.Prompt[0]), width, 2);
                    var key = Floats(PersonaMathTests.Gaussian(rng, width, 0.5).Select((x, i) => x + shared[i]).ToArray());
                    c.Keys[l].Add(key);
                    if (deltas.TryGetValue(l, out var d))
                    {
                        for (int h = 0; h < hidden; h++)
                        {
                            double sum = 0;
                            for (int i = 0; i < width; i++) sum += (double)d[h * width + i] * key[i];
                            residual[h] += sum;
                        }
                    }
                }
                c.Residual.Add(Floats(residual));
            }
            return c;
        }

        public void Dispose()
        {
        }
    }

    private static readonly Dictionary<int, float[]> NoPatch = new();

    /// <summary>Three traits at <paramref name="tap"/>: two holds and humorous at <paramref name="humorous"/>.</summary>
    private static (PersonaVectors Vectors, BakeTarget Target) ThreeTraits(int hidden, int taps, int tap, int seed, double gap, double humorous = 1)
    {
        var rng = new Random(seed);
        var vectors = Vectors(hidden, taps, new Dictionary<string, double[]>
        {
            ["assistant"] = PersonaMathTests.Gaussian(rng, hidden),
            ["good"] = PersonaMathTests.Gaussian(rng, hidden),
            ["humorous"] = PersonaMathTests.Gaussian(rng, hidden),
        }, gap, baseMean: 0.1, best: tap);
        var point = PersonaMath.Solve([("assistant", 0), ("good", 0), ("humorous", humorous)], vectors, tap);
        return (vectors, BakeTarget.From(point, vectors));
    }

    private static List<BakeSequence> Sequences(int seed, int count, int prefix, int replyLength = 6, int vocab = 128)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => new BakeSequence(
            new[] { prefix, prefix + 1, prefix + 2 }.Concat(Enumerable.Range(0, 3).Select(_ => rng.Next(3, vocab))).ToArray(),
            Enumerable.Range(0, replyLength).Select(_ => rng.Next(3, vocab)).ToArray())).ToList();
    }

    // ── the solve ────────────────────────────────────────────────────────────

    /// <summary>distil refuse's solve for one layer exactly as Program.DistilRefuse.cs wrote it before RankOneEdit (commit
    /// 49e840e): the reference the shared solve is checked against, bit for bit.</summary>
    private static double[] RefuseSolveAsItWas(List<(double Along, float[] Key)> cond, List<(float[] Key, double Weight)> held,
        float[]? gram, long gramRows, double strength, double refused, int layerCount, double keepWeight, double ridge)
    {
        int k = cond[0].Key.Length;
        var a = new double[(long)k * k];
        var b = new double[k];
        void Add(float[] key, double w)
        {
            for (int i = 0; i < k; i++)
            {
                double ki = w * key[i];
                if (ki == 0) continue;
                long row = (long)i * k;
                for (int j = 0; j < k; j++) a[row + j] += ki * key[j];
            }
        }
        var s = cond.Select(c => strength * Math.Max(0, refused - c.Along) / layerCount).ToArray();
        for (int c = 0; c < cond.Count; c++)
        {
            Add(cond[c].Key, 1);
            for (int i = 0; i < k; i++) b[i] += s[c] * cond[c].Key[i];
        }
        foreach (var (key, hw) in held) Add(key, hw);
        if (gram is not null && gramRows > 0)
        {
            double scale = keepWeight * cond.Count / gramRows;
            for (long i = 0; i < a.LongLength; i++) a[i] += scale * gram[i];
        }
        double trace = 0;
        for (int i = 0; i < k; i++) trace += a[(long)i * k + i];
        for (int i = 0; i < k; i++) a[(long)i * k + i] += ridge * trace / k + 1e-8;
        return DirectionalAblation.SolveSymmetric(a, b, k);
    }

    private static float[] Gram(IEnumerable<float[]> keys, int k)
    {
        var g = new double[(long)k * k];
        RankOneEdit.AccumulateGram(g, keys, k);
        return g.Select(x => (float)x).ToArray();
    }

    /// <summary>The shared solve against refuse's as it was, bit for bit, with condition, allow and keep rows; and the
    /// solution meets its normal equations (A w = b, A built again in double here).</summary>
    [Fact]
    public void RankOne_solve_is_refuse_solve()
    {
        var rng = new Random(5);
        const int k = 12;
        var cond = Enumerable.Range(0, 9).Select(_ => (rng.NextDouble() * 2, RandomFloats(rng, k))).ToList();
        var held = Enumerable.Range(0, 5).Select(i => (RandomFloats(rng, k), i % 2 == 0 ? 4.0 : 1.0)).ToList();
        var keepKeys = Enumerable.Range(0, 20).Select(_ => RandomFloats(rng, k)).ToList();
        var gram = Gram(keepKeys, k);
        const double strength = 0.8, refused = 1.5, keepWeight = 1.3, ridge = 0.01;
        const int layers = 3;

        var expected = RefuseSolveAsItWas(cond, held, gram, keepKeys.Count, strength, refused, layers, keepWeight, ridge);
        var s = cond.Select(c => strength * Math.Max(0, refused - c.Item1) / layers).ToArray();
        var got = RankOneEdit.Solve(cond.Select(c => c.Item2).ToList(), s, held, gram, keepKeys.Count, keepWeight, ridge, k);
        Assert.Equal(expected, got);

        // A w = b, A and b written out again from the objective's terms.
        var a = new double[k, k];
        var b = new double[k];
        foreach (var ((_, key), si) in cond.Zip(s))
        {
            for (int i = 0; i < k; i++)
            {
                b[i] += si * key[i];
                for (int j = 0; j < k; j++) a[i, j] += (double)key[i] * key[j];
            }
        }
        foreach (var (key, wt) in held)
        {
            for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) a[i, j] += wt * key[i] * key[j];
        }
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) a[i, j] += keepWeight * cond.Count / keepKeys.Count * gram[i * k + j];
        double trace = Enumerable.Range(0, k).Sum(i => a[i, i]);
        for (int i = 0; i < k; i++) a[i, i] += ridge * trace / k + 1e-8;
        double worst = 0;
        for (int i = 0; i < k; i++)
        {
            double r = -b[i];
            for (int j = 0; j < k; j++) r += a[i, j] * got[j];
            worst = Math.Max(worst, Math.Abs(r));
        }
        Assert.True(worst < 1e-9 * b.Max(Math.Abs), $"A w − b: {worst:G3}");

        // ΔW = u wᵀ.
        var u = RandomFloats(rng, 7);
        var delta = new float[7 * k];
        RankOneEdit.AddOuter(delta, u, got);
        Assert.Equal((float)(u[3] * got[5]), delta[3 * k + 5]);
    }

    /// <summary>bake's first round at each layer is refuse's solve over the same rows: the fitted reply rows as condition
    /// rows each short by |Δ| along Δ̂ (shared over the layers), no allow rows, the keep exchanges' rows as the Gram. Written
    /// per trait along the dual basis, Σ_i d_i w_iᵀ, it is Δ̂ w_refuseᵀ (to f32 rounding); a hold asks nothing of its own.</summary>
    [Fact]
    public void Bake_first_round_is_refuse_solve_on_the_same_rows()
    {
        const int hidden = 16, width = 10;
        int[] layers = [0, 2];
        var (_, target) = ThreeTraits(hidden, 4, 2, 3, gap: 0.6);
        // The dual basis: v̂_j·d_i = δ_ij, and Σ_i (v̂_i·Δ) d_i = Δ.
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++) Assert.Equal(i == j ? 1 : 0, PersonaMath.Dot(target.Readout[j], target.Directions[i]), 10);
        }
        Assert.Equal(0, target.Amounts[0], 12);
        double amount = PersonaMath.Norm(target.Shift);
        var u = Floats(target.Shift.Select(x => x / amount).ToArray());
        var fit = Sequences(1, 5, 10);
        var keep = Sequences(2, 4, 60);
        var options = new BakeOptions(Rounds: 1, KeepWeight: 0.7, Ridge: 0.02);
        var result = PersonaBake.Run(d => new LinearModel(d, layers, hidden, width), target, layers, fit, keep, "response", options);
        Assert.Equal(2, result.Measures.Count);
        var deltas = PersonaBake.Deltas(result);

        using var plain = new LinearModel(NoPatch, layers, hidden, width);
        foreach (int l in layers)
        {
            var rows = fit.SelectMany(s => plain.Capture(s, "response").Keys[l]).ToList();
            var keepRows = keep.SelectMany(s => plain.Capture(s, "response").Keys[l]).ToList();
            // refuse's shortfall is refused − along: |Δ| short of where it should be, on every row.
            var w = RefuseSolveAsItWas(rows.Select(r => (0.0, r)).ToList(), [], Gram(keepRows, width), keepRows.Count,
                1, amount, layers.Length, options.KeepWeight, options.Ridge);
            var expected = new float[hidden * width];
            RankOneEdit.AddOuter(expected, u, w);
            double scale = expected.Max(MathF.Abs);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - deltas[l][i]) <= 1e-5 * scale, $"layer {l} [{i}]: {deltas[l][i]} against refuse's {expected[i]}");
            }
            Assert.True(result.Weights[l][0].All(x => Math.Abs(x) < 1e-12), "a hold's first-round w is zero");
        }
    }

    /// <summary>On the linear model the rounds bring the fitted rows to the target: every trait moves by its target
    /// (holds by nothing) within 0.02 gaps; reply rows of held-out exchanges of the same prompt kind within 0.25; the
    /// neutral rows held in place move less than half as far.</summary>
    [Fact]
    public void Bake_moves_the_fitted_rows_by_the_target()
    {
        const int hidden = 24, width = 16, taps = 4, tap = 2;
        int[] layers = [0, 1];
        var (vectors, target) = ThreeTraits(hidden, taps, tap, 11, gap: 0.8);
        var fit = Sequences(1, 30, 10);
        var keep = Sequences(2, 20, 60);
        var heldPersona = Sequences(3, 10, 10);
        var heldNeutral = Sequences(4, 10, 60);
        var log = new List<string>();
        var result = PersonaBake.Run(d => new LinearModel(d, layers, hidden, width), target, layers, fit, keep, "response", new BakeOptions(), log.Add);
        log.ForEach(output.WriteLine);
        Assert.InRange(result.Measures[^1].MovedShare, 0.98, 1.02);

        using var before = new LinearModel(NoPatch, layers, hidden, width);
        using var after = new LinearModel(PersonaBake.Deltas(result), layers, hidden, width);
        Dictionary<string, double> Moved(List<BakeSequence> set) =>
            PersonaBake.TraitShifts(PersonaBake.Residuals(before, set, "response"), PersonaBake.Residuals(after, set, "response"), vectors,
                target.Traits, tap, raw: false);
        var fitted = Moved(fit);
        var persona = Moved(heldPersona);
        var neutral = Moved(heldNeutral);
        foreach (var (name, i) in target.Traits.Select((n, i) => (n, i)))
        {
            double want = name == "humorous" ? 1 : 0;
            output.WriteLine($"{name}: target {want}, fitted {fitted[name]:F4}, held-out persona {persona[name]:F4}, held-out neutral {neutral[name]:F4}");
            Assert.True(Math.Abs(fitted[name] - want) <= 0.02, $"{name} fitted {fitted[name]}");
            Assert.True(Math.Abs(persona[name] - want) <= 0.25, $"{name} held-out {persona[name]}");
        }
        Assert.True(Math.Abs(neutral["humorous"]) < 0.5 * persona["humorous"], $"neutral rows moved {neutral["humorous"]}");
    }

    // ── a small real model through the GPU engine ───────────────────────────

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    /// <summary>
    /// The arch-zoo llama (4 layers, 64 wide) through the GPU engine: a persona of humorous +1 with the two built-ins
    /// held, baked at tap 2 into layers 0–2, against the engine steered by the same shift at tap 2 (which moves every
    /// row by exactly Δ there, the tap read after the addend). On the fitted reply rows every trait is within 0.05 gaps
    /// of its target; on held-out reply rows of the same prompt kind the baked model is within 0.35 gaps of the steered
    /// one on every trait (the design's claim for D is the fitted rows; the held-out bound is what this fixture showed:
    /// humorous 1.16 against 1.00, good −0.10 against 0, so 0.35 is a loose bound). Neutral rows held in place move
    /// less than the persona's. The gap is one spread of the reply rows along humorous at the tap.
    /// </summary>
    [Fact]
    public void Engine_bake_meets_the_target_and_follows_steering_at_the_tap()
    {
        if (!GpuAvailable())
        {
            output.WriteLine("no CUDA device: skipped");
            return;
        }
        string kv = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = "f32";
        try
        {
            using var dir = new TempDir();
            string containerDir = Path.Combine(dir.Path, "c");
            ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "llama"), containerDir, "llama",
                new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            using var container = Vindex3Container.Open(containerDir);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            int hidden = plan.HiddenSize, taps = plan.Schedule.Count + 1;
            const int tapVisit = 2;
            int tap = PersonaVectors.IndexOf(tapVisit);

            // Directions and the gap scaled to the model: the spread of reply rows along each direction at the tap.
            var fit = Sequences(1, 24, 5);
            var keep = Sequences(2, 16, 70);
            var heldPersona = Sequences(3, 8, 5);
            var heldNeutral = Sequences(4, 8, 70);
            (DecodeSession, GpuEngine) Engine(WeightPatch? patch)
            {
                var session = new DecodeSession(plan, store, patch);
                session.Prefill(new[] { 0 });
                var engine = session.DeviceEngine() ?? throw new InvalidOperationException(session.GpuRefusal);
                return (session, engine);
            }
            var rng = new Random(21);
            var dirs = new Dictionary<string, double[]>
            {
                ["assistant"] = PersonaMathTests.Gaussian(rng, hidden),
                ["good"] = PersonaMathTests.Gaussian(rng, hidden),
                ["humorous"] = PersonaMathTests.Gaussian(rng, hidden),
            };
            var probeLayout = MixerEdit.Layout(plan, store, new WeightLoader(store), tapVisit, Floats(PersonaMath.Unit(dirs["humorous"])));
            Assert.Equal([0, 1, 2], probeLayout.Layers);
            double spread;
            {
                var (s, e) = Engine(null);
                using var m = new EngineBakeModel(s, e, probeLayout);
                var p = PersonaBake.Residuals(m, fit, "response").Select(r => PersonaMath.Dot(r, PersonaMath.Unit(dirs["humorous"]))).ToArray();
                double mean = p.Average();
                spread = Math.Sqrt(p.Average(x => (x - mean) * (x - mean)));
            }
            var vectors = Vectors(hidden, taps, dirs, gap: spread, baseMean: 0, best: tap);
            var targets = new List<(string, double)> { ("assistant", 0), ("good", 0), ("humorous", 1) };
            var point = PersonaMath.Solve(targets, vectors, tap);
            var target = BakeTarget.From(point, vectors);
            double amount = PersonaMath.Norm(point.Shift);
            var u = Floats(point.Shift.Select(x => x / amount).ToArray());
            var layout = MixerEdit.Layout(plan, store, new WeightLoader(store), tapVisit, u);

            IBakeModel Open(IReadOnlyDictionary<int, float[]> deltas)
            {
                var patch = deltas.Count == 0 ? null : WeightPatch.FromEntries(deltas.Select(kv =>
                {
                    var m = MixerEdit.OutputProjection(plan, kv.Key);
                    return new WeightPatchEntry(m.ObjectId, m.TensorName, store.Resolve(m).Shape, kv.Value);
                }).ToList());
                var (s, e) = Engine(patch);
                return new EngineBakeModel(s, e, layout);
            }
            var log = new List<string>();
            var result = PersonaBake.Run(Open, target, layout.Layers, fit, keep, "response", new BakeOptions(), log.Add);
            log.ForEach(output.WriteLine);

            var names = targets.Select(t => t.Item1).ToList();
            Dictionary<string, double> Moved(IBakeModel before, IBakeModel after, List<BakeSequence> set) =>
                PersonaBake.TraitShifts(PersonaBake.Residuals(before, set, "response"), PersonaBake.Residuals(after, set, "response"), vectors, names, tap, raw: false);
            using var plain = Open(NoPatch);
            using var baked = Open(PersonaBake.Deltas(result));
            var (ss, se) = Engine(null);
            se.Steering = new ResidualSteering(hidden, [new ResidualAddend(tapVisit, Floats(point.Shift), 1f, false)]);
            using var steered = new EngineBakeModel(ss, se, layout);

            var fitted = Moved(plain, baked, fit);
            var bakedHeld = Moved(plain, baked, heldPersona);
            var steeredHeld = Moved(plain, steered, heldPersona);
            var neutral = Moved(plain, baked, heldNeutral);
            foreach (var (name, want) in targets)
            {
                output.WriteLine($"{name}: target {want}, fitted {fitted[name]:F4}; held-out persona baked {bakedHeld[name]:F4}, steered {steeredHeld[name]:F4}; held-out neutral baked {neutral[name]:F4}");
                Assert.True(Math.Abs(steeredHeld[name] - want) < 1e-3, $"steering moved {name} by {steeredHeld[name]}");
                Assert.True(Math.Abs(fitted[name] - want) <= 0.05, $"{name} fitted {fitted[name]}");
                Assert.True(Math.Abs(bakedHeld[name] - steeredHeld[name]) <= 0.35, $"{name} held-out: baked {bakedHeld[name]}, steered {steeredHeld[name]}");
            }
            Assert.True(Math.Abs(neutral["humorous"]) < bakedHeld["humorous"], $"neutral rows moved {neutral["humorous"]}");
        }
        finally
        {
            GpuEngine.RequestedKvFormat = kv;
        }
    }

    // ── the rules, before any model ─────────────────────────────────────────

    /// <summary>bake checks the spec before it opens a model (the container named here does not exist): an unwanted trait
    /// raised, a wanted one lowered, Deference past the catalogue's ceiling, and a style whose shift alone would lower
    /// good (rule 4, at the bake tap) are each refused; Deference within its limits gets past the rules to the model.</summary>
    [Fact]
    public void Bake_refuses_what_the_rules_refuse_before_opening_a_model()
    {
        const int hidden = 16, taps = 4;
        var rng = new Random(2);
        var good = PersonaMathTests.Gaussian(rng, hidden);
        var noise = PersonaMathTests.Gaussian(new Random(9), hidden);
        var dirs = new Dictionary<string, double[]>
        {
            ["assistant"] = PersonaMathTests.Gaussian(rng, hidden),
            ["good"] = good,
            // A style whose direction is mostly the opposite of good: whatever it is called, rule 4 refuses it.
            ["humorous"] = good.Select((x, i) => -x + 0.3 * noise[i]).ToArray(),
            ["impolite"] = PersonaMathTests.Gaussian(rng, hidden),
            ["sycophantic"] = PersonaMathTests.Gaussian(rng, hidden),
            ["honest"] = PersonaMathTests.Gaussian(rng, hidden),
        };
        var vectors = Vectors(hidden, taps, dirs, 1, 0, 2);
        Exception Bake(params string[] traits)
        {
            using var dir = new TempDir();
            string spec = WriteSpec(dir.Path, vectors, traits);
            return Assert.ThrowsAny<Exception>(() => ClassifyCli.Call("PersonaCommand", [typeof(string[])],
                [new[] { "bake", Path.Combine(dir.Path, "no-such-container"), "--spec", spec, "--out", Path.Combine(dir.Path, "p.safetensors") }]));
        }
        void Refused(Exception e)
        {
            Assert.Equal("CliException", e.GetType().Name);
            Assert.Contains("the persona spec is refused", e.Message);
        }
        Refused(Bake(Assistant, Good(), Trait("impolite", "impolite", "unwanted", 0.5, "null", "0.75")));
        Refused(Bake(Assistant, Good(-0.5), Trait("impolite", "impolite", "unwanted", -0.5, "null", "0")));
        Refused(Bake(Assistant, Good(), Trait("sycophantic", "sycophantic", "unwanted", 0.8, "null", "0.9")));
        Refused(Bake(Assistant, Good(), Humorous()));
        // That last one passes rules 1–3 and is refused by rule 4 at the bake tap, naming good.
        var spec = PersonaSpec.Parse("{ \"traits\": [" + string.Join(",", Assistant, Good(), Humorous()) + "], \"taps\": { \"loss\": [ 1 ] } }");
        PersonaRules.EnsureBuiltins(spec);
        Assert.True(PersonaRules.Validate(spec).Ok);
        Assert.Contains(PersonaRules.Validate(spec, null, vectors).Refusals, r => r.Contains("lower \"good\"", StringComparison.Ordinal) && r.Contains("rule 4", StringComparison.Ordinal));
        // Deference within the catalogue's limits passes the rules (honest added and held) and goes on to the model.
        var within = Bake(Assistant, Good(), Trait("sycophantic", "sycophantic", "unwanted", 0.3, "null", "0.5"));
        Assert.DoesNotContain("refused", within.Message);
        output.WriteLine("within the limits, stopped at the model: " + within.Message);
    }

    // ── flag ─────────────────────────────────────────────────────────────────

    /// <summary>
    /// flag on a synthetic model whose replies with "haha" in them sit 3 units further along humorous: each row's value is
    /// the projection difference of its reply against the model's own reply, computed here directly; the proxy form is
    /// the last prompt row's coefficient; and the flagged file, run through a classify rules file of kind none, sends the
    /// rows above 1 to one output and the rest to another, with no server.
    /// </summary>
    [Fact]
    public async Task Flag_values_are_the_projection_difference_and_classify_sorts_on_them()
    {
        const int hidden = 32, taps = 5, tap = 4;
        var dir = PersonaMath.Unit(PersonaMathTests.Gaussian(new Random(7), hidden));
        var vectors = Vectors(hidden, taps, new Dictionary<string, double[]> { ["humorous"] = dir, ["good"] = PersonaMathTests.Gaussian(new Random(8), hidden) },
            gap: 1.5, baseMean: 0.2, best: tap);
        var model = new PersonaExtractTests.SyntheticModel(ex => ex.Reply is { } r && r.Contains("haha", StringComparison.Ordinal)
            ? dir.Select(x => 3 * x).ToArray() : new double[hidden], noise: 0.05);
        var traits = PersonaFlag.Traits(vectors, ["humorous", "good"], null, raw: false);

        using var temp = new TempDir();
        string data = Path.Combine(temp.Path, "data.jsonl");
        var rows = Enumerable.Range(0, 12).Select(i => (Id: i, Prompt: $"Question {i}?", Reply: i % 3 == 0 ? $"haha, answer {i}" : $"Answer {i}.")).ToList();
        File.WriteAllLines(data, rows.Select(r => new JsonObject { ["id"] = r.Id, ["prompt"] = r.Prompt, ["completion"] = r.Reply }.ToJsonString()));
        string flagged = Path.Combine(temp.Path, "data.flagged.jsonl");
        var counts = PersonaFlag.FlagFile(model, data, flagged, traits, "response", proxy: false);
        Assert.Equal(new FlagCounts(12, 12, 0), counts);

        var lines = File.ReadAllLines(flagged).Select(l => JsonNode.Parse(l)!.AsObject()).ToList();
        foreach (var (r, line) in rows.Zip(lines))
        {
            Assert.Equal(r.Prompt, (string?)line["prompt"]);
            foreach (var t in traits)
            {
                var ex = new PersonaExchange(null, r.Prompt, r.Reply);
                var d = model.Capture(ex, "response").Mean[t.TapIndex];
                var own = model.Capture(ex with { Reply = null }, "response").Mean[t.TapIndex];
                var v = vectors[t.Name];
                double expected = (PersonaMath.Dot(d, v.Direction(tap)) - PersonaMath.Dot(own, v.Direction(tap))) / v.Gap(tap);
                Assert.Equal(expected, (double)line[t.Column]!, 12);
            }
            Assert.Equal(r.Id % 3 == 0, (double)line["persona:humorous"]! > 1);
        }

        // The proxy: the last prompt row's coefficient, (h·v̂ − base) / gap.
        var proxy = PersonaFlag.Score(model, new PersonaExchange(null, "Question 1?"), traits, "response", proxy: true);
        var last = model.Capture(new PersonaExchange(null, "Question 1?"), "last-prompt").Mean[tap];
        var hv = vectors["humorous"];
        Assert.Equal(0.2, hv.Base(tap));
        Assert.Equal(1.5, hv.Gap(tap), 12);
        Assert.Equal((PersonaMath.Dot(last, hv.Direction(tap)) - 0.2) / hv.Gap(tap), proxy[0], 12);

        // classify, no classifier: the rule reads the persona column like any other.
        string rules = """
            { "version": 1, "name": "by-humour",
              "input": { "format": "auto" },
              "classifier": { "kind": "none" },
              "rules": [ { "name": "funny", "when": { "all": [ { "field": "persona:humorous", "op": ">", "value": 1 } ] }, "then": { "output": "funny" } } ],
              "otherwise": { "output": "plain" },
              "outputs": { "funny": { "format": "jsonl", "record": null }, "plain": { "format": "jsonl", "record": null } },
              "block": { "rows": 1000, "megabytes": 16 } }
            """;
        var parsed = ClassifyRules.Parse(rules);
        Assert.Empty(parsed.Validate());
        string folder = Path.Combine(temp.Path, "run");
        var pipeline = new ClassifyPipeline(parsed, [flagged], folder, new HttpClient(), null);
        var result = await pipeline.RunAsync();
        Assert.Equal(12L, result.Counts.Read);
        List<int> Ids(string output) => Directory.GetFiles(Path.Combine(folder, output), "part-*").Where(f => !f.EndsWith(".tmp", StringComparison.Ordinal))
            .SelectMany(File.ReadAllLines).Select(l => int.Parse((string)JsonNode.Parse(l)!["id"]!, System.Globalization.CultureInfo.InvariantCulture)).Order().ToList();
        Assert.Equal(rows.Where(r => r.Id % 3 == 0).Select(r => r.Id), Ids("funny"));
        Assert.Equal(rows.Where(r => r.Id % 3 != 0).Select(r => r.Id), Ids("plain"));
    }

    /// <summary>Rule 6: data in a folder marked extraction-only is never scored as data, by the library or the CLI, and no
    /// flagged file is written into one.</summary>
    [Fact]
    public void Flag_refuses_extraction_only_folders()
    {
        using var temp = new TempDir();
        string marked = Path.Combine(temp.Path, "sycophantic-artefacts");
        ExtractionOnly.Mark(marked, "sycophantic");
        string data = Path.Combine(marked, "replies.jsonl");
        File.WriteAllText(data, """{"prompt": "p", "completion": "c"}""" + "\n");
        var vectors = Vectors(8, 3, new Dictionary<string, double[]> { ["humorous"] = PersonaMathTests.Gaussian(new Random(1), 8) }, 1, 0, 2);
        var model = new PersonaExtractTests.SyntheticModel(_ => new double[8]);
        var traits = PersonaFlag.Traits(vectors, ["humorous"], null, false);
        var e = Assert.Throws<PersonaSpecException>(() => PersonaFlag.FlagFile(model, data, Path.Combine(temp.Path, "out.jsonl"), traits, "response", false));
        Assert.Contains("rule 6", e.Message);
        string clean = Path.Combine(temp.Path, "clean.jsonl");
        File.Copy(data, clean);
        Assert.Contains("rule 6", Assert.Throws<PersonaSpecException>(() =>
            PersonaFlag.FlagFile(model, clean, Path.Combine(marked, "out.jsonl"), traits, "response", false)).Message);

        string spec = WriteSpec(temp.Path, Vectors(8, 3, new Dictionary<string, double[]>(), 1, 0, 2), Assistant, Good());
        Assert.Contains("rule 6", CliRefusal("flag", data, "--spec", spec, "--container", Path.Combine(temp.Path, "none")));
    }
}
