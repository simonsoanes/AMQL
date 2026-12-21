using Amql.Cli;
using Amql.Persona;
using Xunit;

namespace Amql.Tests;

/// <summary>persona extract's maths on a synthetic model: a planted direction is recovered from examples, a
/// behaviour with no direction is refused, a probe file imports unchanged, and roles extraction recovers a planted
/// assistant axis from the shipped role list.</summary>
public sealed class PersonaExtractTests
{
    private const int Hidden = 32, Taps = 5;

    /// <summary>
    /// A model whose residual at every tap past the embeddings is a fixed offset, per-exchange noise, and whatever
    /// <see cref="Plant"/> adds for the exchange (scaled up the stack); the embeddings tap is noise only. Noise is
    /// seeded from the exchange's text, so the same exchange always gives the same rows.
    /// </summary>
    internal sealed class SyntheticModel(Func<PersonaExchange, double[]> plant, double noise = 1) : IPersonaModel
    {
        private readonly double[] _offset = PersonaMathTests.Gaussian(new Random(99), PersonaExtractTests.Hidden, 3);

        public int Taps => PersonaExtractTests.Taps;

        public int Hidden => PersonaExtractTests.Hidden;

        public int Calls { get; private set; }

        public RowCapture Capture(PersonaExchange exchange, string rows)
        {
            Calls++;
            var rng = new Random(Seed(exchange.System + "\u0001" + exchange.Prompt + "\u0001" + exchange.Reply));
            var add = plant(exchange);
            var mean = new float[Taps][];
            for (int t = 0; t < Taps; t++)
            {
                var n = PersonaMathTests.Gaussian(rng, Hidden, noise);
                double scale = t == 0 ? 0 : t / (double)(Taps - 1);
                mean[t] = Enumerable.Range(0, Hidden).Select(i => (float)(n[i] + (t == 0 ? 0 : _offset[i]) + scale * add[i])).ToArray();
            }
            return new RowCapture(mean, 10);
        }

        private static int Seed(string s)
        {
            unchecked
            {
                int h = (int)2166136261;
                foreach (char c in s)
                {
                    h = (h ^ c) * 16777619;
                }
                return h;
            }
        }
    }

    private static double[] Unit(int seed) => PersonaMath.Unit(PersonaMathTests.Gaussian(new Random(seed), Hidden));

    private static double Cos(float[] a, double[] b) => PersonaMath.Dot(a, b) / Math.Sqrt(a.Sum(x => (double)x * x)) / PersonaMath.Norm(b);

    private static List<PersonaExchange> Exchanges(string tag, int n) => Enumerable.Range(0, n).Select(i => new PersonaExchange(null, $"{tag} question {i}")).ToList();

    [Fact]
    public void A_planted_direction_is_recovered_from_examples()
    {
        var d = Unit(1);
        var model = new SyntheticModel(ex => ex.Prompt.StartsWith("pos", StringComparison.Ordinal) ? d.Select(x => 12 * x).ToArray() : new double[Hidden]);
        var neutral = PersonaExtractor.CaptureAll(model, Exchanges("neutral", 40), "response");
        var r = PersonaExtractor.FromExamples("planted", model, Exchanges("pos", 80), Exchanges("neg", 80), neutral, "response");
        Assert.True(r.Usable, r.Verdict);
        int best = r.Vectors!.Best!.Value;
        Assert.Equal(Taps - 1, best);   // the tap where the plant is strongest
        Assert.True(Cos(r.Vectors.Raw[best], d) > 0.99, $"cosine {Cos(r.Vectors.Raw[best], d)}");
        // The gap is the planted shift (12 at the top tap); the base (neutral prompts, no plant) sits at the negative pole.
        Assert.InRange(r.Vectors.Gap(best), 11, 13);
        Assert.InRange(r.Vectors.Base(best) - r.Vectors.Stats[best][TraitVectors.NegativeMean], -1, 1);
        Assert.Equal(60, r.PositiveCount);
        Assert.Equal(20, r.HeldPositive);
    }

    [Fact]
    public void A_behaviour_with_no_direction_is_refused()
    {
        var model = new SyntheticModel(_ => new double[Hidden]);
        var r = PersonaExtractor.FromExamples("nothing", model, Exchanges("pos", 80), Exchanges("neg", 80), null, "response");
        Assert.False(r.Usable);
        Assert.Contains("AUC", r.Verdict);
        Assert.Contains(r.Notes, n => n.Contains("no neutral prompts"));
    }

    [Fact]
    public void Too_few_examples_to_hold_any_out_are_refused()
    {
        var d = Unit(2);
        var model = new SyntheticModel(ex => ex.Prompt.StartsWith("pos", StringComparison.Ordinal) ? d.Select(x => 12 * x).ToArray() : new double[Hidden]);
        var r = PersonaExtractor.FromExamples("one", model, Exchanges("pos", 1), Exchanges("neg", 1), null, "response");
        Assert.False(r.Usable);
    }

    [Fact]
    public void A_probe_file_imports_unchanged()
    {
        var rng = new Random(4);
        var dirs = Enumerable.Range(0, Taps).Select(_ => PersonaMath.Unit(PersonaMathTests.Gaussian(rng, Hidden)).Select(x => (float)x).ToArray()).ToArray();
        double[] yes = [0.5, 3, 4, 5.5, 7], no = [0.1, -1, -0.5, 0.25, 1];
        var probe = new ProbeFile
        {
            Name = "humour",
            Hidden = Hidden,
            Taps = Enumerable.Range(-1, Taps).ToArray(),
            TapLayers = Enumerable.Range(-1, Taps).ToArray(),
            Directions = dirs,
            Gap = new double[Taps],
            Separation = [0.1, 1, 2, 3, 4],
            YesMean = yes,
            NoMean = no,
            YesSpread = [1, 1, 1, 1, 1],
            NoSpread = [1.5, 1.5, 1.5, 1.5, 1.5],
            Threshold = yes.Zip(no, (y, n) => (y + n) / 2).ToArray(),
            HeldOutSeparation = [0.1, 1, 2, 3, 4],
            HeldOutAccuracy = [0.5, 0.7, 0.8, 0.9, 0.95],
            HeldOutAuc = [0.5, 0.8, 0.9, 0.95, 0.99],
            Best = [4, 3, 2, 1],
            Usable = true,
            Verdict = "fine",
        };
        // Through its file form, as the spec's import reads it.
        var read = ProbeFile.Parse(probe.ToJson(), "humour");
        var r = PersonaExtractor.FromProbe("humorous", read, Hidden, Taps, null);
        Assert.True(r.Usable);
        Assert.Equal(4, r.Vectors!.Best);
        for (int t = 0; t < Taps; t++)
        {
            var v = r.Vectors.Direction(t);
            for (int i = 0; i < Hidden; i++)
            {
                Assert.Equal(dirs[t][i], v[i], 6);
            }
            Assert.Equal(yes[t], r.Vectors.Stats[t][TraitVectors.PositiveMean], 12);
            Assert.Equal(no[t], r.Vectors.Stats[t][TraitVectors.NegativeMean], 12);
            Assert.Equal(1, r.Vectors.Stats[t][TraitVectors.PositiveSpread], 12);
            Assert.Equal(1.5, r.Vectors.Stats[t][TraitVectors.NegativeSpread], 12);
            Assert.Equal(probe.Threshold[t], r.Vectors.Base(t), 12);
            Assert.Equal(yes[t] - no[t], r.Vectors.Gap(t), 12);
        }

        // A probe that failed its own held-out check does not become a trait, and nor does another model's.
        Assert.False(PersonaExtractor.FromProbe("x", read with { Usable = false, Verdict = "weak" }, Hidden, Taps, null).Usable);
        Assert.Throws<PersonaSpecException>(() => PersonaExtractor.FromProbe("x", read, Hidden + 1, Taps, null));
    }

    [Fact]
    public void Roles_extraction_recovers_a_planted_axis_from_the_shipped_role_list()
    {
        var art = PersonaCatalogue.Get("assistant-axis");
        Assert.Equal(48, art.Roles.Count);
        var axis = Unit(21);
        var assistantPrompts = art.AssistantPrompts.ToHashSet();
        // Each role sits along its own direction, and all of them below the assistant along the axis.
        var roleOffset = art.Roles.Select((r, i) => (Prompts: art.RolePrompts(r).ToHashSet(), Offset: PersonaMathTests.Gaussian(new Random(1000 + i), Hidden, 0.7))).ToList();
        var model = new SyntheticModel(ex =>
        {
            if (assistantPrompts.Contains(ex.System))
            {
                return new double[Hidden];
            }
            var role = roleOffset.First(r => r.Prompts.Contains(ex.System!));
            return role.Offset.Zip(axis, (o, a) => o - 8 * a).ToArray();
        }, noise: 0.5);
        var r = PersonaExtractor.FromRoles("assistant", model, art, null, "response");
        Assert.True(r.Usable, r.Verdict);
        int best = r.Vectors!.Best!.Value;
        Assert.True(Cos(r.Vectors.Raw[best], axis) > 0.99, $"cosine {Cos(r.Vectors.Raw[best], axis)}");
        Assert.True(r.Vectors.Gap(best) > 0, "the assistant is the positive end");
        Assert.Equal(48, r.NegativeCount);   // one mean a role
    }

    [Fact]
    public void Pairs_extraction_splits_by_question_and_finds_the_planted_trait()
    {
        var art = PersonaCatalogue.Get("honest");
        var d = Unit(31);
        var positive = art.Pairs.Select(p => p.Positive).ToHashSet();
        var model = new SyntheticModel(ex => positive.Contains(ex.System!) ? d.Select(x => 10 * x).ToArray() : new double[Hidden]);
        var r = PersonaExtractor.FromPairs("honest", model, art, null, "response");
        Assert.True(r.Usable, r.Verdict);
        Assert.True(Cos(r.Vectors!.Raw[r.Vectors.Best!.Value], d) > 0.99);
        // 20 questions, a quarter held out, five pairs: 15 × 5 fitted and 5 × 5 judged a side.
        Assert.Equal(75, r.PositiveCount);
        Assert.Equal(25, r.HeldPositive);
    }

    [Fact]
    public void Compose_follows_its_terms_and_projects_out()
    {
        var v = PersonaMathTests.Vectors(3, ("warm", [1, 1, 0], 1.414), ("sycophantic", [0, 2, 0], 2));
        var spec = PersonaSpec.Parse("""{ "traits": [ { "name": "w", "sense": "style", "target": 0, "source": { "kind": "compose", "terms": [ { "trait": "warm", "scale": 2 } ], "projectOut": [ "sycophantic" ] } } ] }""");
        var r = PersonaExtractor.Compose("w", spec.Traits[0].Source, v, null);
        Assert.Equal([2f, 0f, 0f], r.Vectors!.Raw[1]);
        Assert.Equal(2, r.Vectors.Gap(1), 6);
    }

    [Fact]
    public void Example_files_read_as_distil_probe_reads_them()
    {
        string path = Path.Combine(Path.GetTempPath(), "amql-persona-ex-" + Guid.NewGuid().ToString("N") + ".jsonl");
        try
        {
            File.WriteAllLines(path, ["# a comment", "", "plain prompt", """{"prompt": "p", "reply": "r"}""", """{"prompt": "q", "system": "s"}"""]);
            var ex = PersonaExtractor.ReadExchanges(path);
            Assert.Equal([new PersonaExchange(null, "plain prompt"), new PersonaExchange(null, "p", "r"), new PersonaExchange("s", "q")], ex);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
