using System.Globalization;
using System.Text.Json;
using Amql.Persona;

namespace Amql.Cli;

// ── persona extract: the maths, apart from the engine ─────────────────────────
//
// A trait vector at each tap is the mean residual over the chosen rows of the positive exchanges minus that
// of the negative ones (docs/persona-vectors.md, section 3, "Trait vector"), fitted and checked as a named
// probe is (ProbeMath: the per-tap fit, held-out AUC and d′, the choice of tap, the honesty rule that refuses a
// behaviour with no usable direction). What differs from distil probe is which rows: the mean over a reply's
// rows (or the last prompt row, when the spec says so), so a model is read while it is answering. The model
// is behind IPersonaModel, so this is tested on synthetic rows; the CLI's model is the GPU engine.

/// <summary>One exchange: an optional system prompt, the user's prompt, and the reply (null: the model writes its own).
/// <paramref name="Sample"/>: when the model writes the reply, the seed of a sampled one (null: greedy), so rollouts
/// of one question differ and each is repeatable.</summary>
public sealed record PersonaExchange(string? System, string Prompt, string? Reply = null, int? Sample = null);

/// <summary>A persona model that can be steered: the residual ops (null: none) every later capture runs under.</summary>
public interface ISteerablePersonaModel : IPersonaModel
{
    Amql.Inference.ResidualSteering? Steering { get; set; }
}

/// <summary>What a model gives for one exchange: at each tap (index 0 the embeddings), the mean residual over the
/// chosen rows, and how many rows that was (0: none, as for an empty reply).</summary>
public sealed record RowCapture(float[][] Mean, int Rows, string? Reply = null);

/// <summary>A model as extraction sees it: the residual at every tap, averaged over the rows the spec chooses.</summary>
public interface IPersonaModel
{
    /// <summary>Taps including the embeddings.</summary>
    int Taps { get; }

    int Hidden { get; }

    /// <summary>Runs one exchange (writing the reply when it has none) and returns the mean over its rows of
    /// kind <paramref name="rows"/> (<c>response</c>, <c>response+first</c> or <c>last-prompt</c>).</summary>
    RowCapture Capture(PersonaExchange exchange, string rows);
}

/// <summary>One tap's figures in the extraction report.</summary>
public sealed record TapFigures(int Tap, double FitSeparation, double HeldSeparation, double HeldAccuracy, double HeldAuc, double Gap, double BaseMean);

/// <summary>One trait's extraction: the vectors (when usable), the per-tap figures and the verdict.</summary>
public sealed class TraitExtraction
{
    public required string Trait { get; init; }

    public required string Source { get; init; }

    public TraitVectors? Vectors { get; set; }

    /// <summary>The sweep's judged scores by tap, when one ran.</summary>
    public List<PersonaDescribe.SweepPoint>? Sweep { get; set; }

    public bool Usable { get; init; }

    public string Verdict { get; init; } = "";

    public List<TapFigures> Taps { get; init; } = new();

    public int PositiveCount { get; init; }

    public int NegativeCount { get; init; }

    public int HeldPositive { get; init; }

    public int HeldNegative { get; init; }

    /// <summary>What was not measured, or was approximated (no neutral prompts, no judge filter, ...).</summary>
    public List<string> Notes { get; init; } = new();
}

public static class PersonaExtractor
{
    public const double DefaultMinAuc = 0.8;

    // ── reading example files ──

    /// <summary>
    /// The exchanges of a prompt file as <c>distil probe</c> reads one: a prompt a line (blank lines and lines
    /// starting # skipped), or JSON lines <c>{prompt}</c>, <c>{prompt, reply}</c>, with an optional <c>system</c>.
    /// A line without a reply is answered by the model itself.
    /// </summary>
    public static List<PersonaExchange> ReadExchanges(string path)
    {
        var list = new List<PersonaExchange>();
        int n = 0;
        foreach (string raw in File.ReadLines(path))
        {
            n++;
            string line = raw.Trim();
            if (line.Length == 0 || line.StartsWith('#'))
            {
                continue;
            }
            if (!line.StartsWith('{'))
            {
                list.Add(new PersonaExchange(null, line));
                continue;
            }
            using var doc = JsonDocument.Parse(line);
            var r = doc.RootElement;
            if (r.TryGetProperty("q", out _) && r.TryGetProperty("ids", out _))
            {
                throw new PersonaSpecException($"{path}:{n}: {{q, ids}} lines are not read here; give {{prompt, reply}} as text");
            }
            if (!r.TryGetProperty("prompt", out var p) || p.ValueKind != JsonValueKind.String)
            {
                throw new PersonaSpecException($"{path}:{n}: a JSON line needs prompt (and optionally reply and system)");
            }
            string? Opt(string name) => r.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
            list.Add(new PersonaExchange(Opt("system"), p.GetString()!, Opt("reply")));
        }
        if (list.Count == 0)
        {
            throw new PersonaSpecException($"{path} holds no prompts");
        }
        return list;
    }

    // ── capture ──

    /// <summary>Each exchange's capture; exchanges with no rows (an empty reply) are left out and counted.</summary>
    public static List<float[][]> CaptureAll(IPersonaModel model, IEnumerable<PersonaExchange> exchanges, string rows, Action<int>? progress = null)
    {
        var list = new List<float[][]>();
        int i = 0;
        foreach (var ex in exchanges)
        {
            var c = model.Capture(ex, rows);
            if (c.Rows > 0)
            {
                list.Add(c.Mean);
            }
            progress?.Invoke(++i);
        }
        return list;
    }

    // ── the fit ──

    /// <summary>
    /// A trait from positive and negative captures, already split into the rows it is fitted on and the rows it is
    /// judged on: per tap, ProbeMath's fit (raw mean difference, not projected) and held-out score; the best tap by
    /// held-out AUC then d′; usable only when ProbeMath.Judge says so. The base mean at each tap is the neutral
    /// captures' mean projection, or the midpoint of the two classes when there are none (noted).
    /// </summary>
    public static TraitExtraction Fit(string trait, string source, IReadOnlyList<float[][]> trainPos, IReadOnlyList<float[][]> trainNeg,
        IReadOnlyList<float[][]> heldPos, IReadOnlyList<float[][]> heldNeg, IReadOnlyList<float[][]>? neutral, double minAuc = DefaultMinAuc)
    {
        if (trainPos.Count == 0 || trainNeg.Count == 0)
        {
            return new TraitExtraction
            {
                Trait = trait, Source = source, Usable = false,
                Verdict = "one of the classes has no rows to fit on",
                PositiveCount = trainPos.Count, NegativeCount = trainNeg.Count,
            };
        }
        int taps = trainPos[0].Length;
        var fits = new TapFit[taps];
        var scores = new HeldOutScore[taps];
        for (int t = 0; t < taps; t++)
        {
            fits[t] = ProbeMath.Fit(trainPos.Select(r => r[t]).ToList(), trainNeg.Select(r => r[t]).ToList(), projected: false);
            scores[t] = heldPos.Count > 0 && heldNeg.Count > 0
                ? ProbeMath.Score(fits[t], heldPos.Select(r => r[t]).ToList(), heldNeg.Select(r => r[t]).ToList())
                : new HeldOutScore(double.NaN, double.NaN, double.NaN);
        }
        return Assemble(trait, source, fits, scores, trainPos.Count, trainNeg.Count, heldPos.Count, heldNeg.Count, neutral, minAuc,
            heldPos.Count == 0 || heldNeg.Count == 0 ? "a trait is judged on exchanges it was not fitted on: give at least 2 of each class" : null);
    }

    private static TraitExtraction Assemble(string trait, string source, TapFit[] fits, HeldOutScore[] scores, int nPos, int nNeg, int hPos, int hNeg,
        IReadOnlyList<float[][]>? neutral, double minAuc, string? refusal)
    {
        int taps = fits.Length;
        var ranked = ProbeMath.RankTaps(scores);
        ProbeVerdict verdict = refusal is not null ? new(false, refusal)
            : ranked.Length == 0 ? new(false, "no tap past the embeddings could be scored")
            : ProbeMath.Judge(scores[ranked[0]], hPos, hNeg, ranked.Length, minAuc);
        var notes = new List<string>();
        var raw = new float[taps][];
        var stats = new double[taps][];
        for (int t = 0; t < taps; t++)
        {
            var f = fits[t];
            double gap = f.YesMean - f.NoMean;
            raw[t] = f.Direction.Select(x => (float)(x * gap)).ToArray();
            // Along v̂ = unit(m): the fit's direction, or its negative when the classes came out the other way round.
            double sign = gap >= 0 ? 1 : -1;
            var (baseMean, baseSpread) = BaseAlong(neutral, t, f.Direction, sign, (f.YesMean + f.NoMean) / 2 * sign);
            stats[t] = [sign * f.YesMean, sign * f.NoMean, baseMean, f.YesSpread, f.NoSpread, baseSpread];
        }
        if (neutral is null || neutral.Count == 0)
        {
            notes.Add("no neutral prompts: the base mean is the midpoint of the two classes, not where the base sits unprompted");
        }
        int? best = ranked.Length > 0 ? ranked[0] : null;
        return new TraitExtraction
        {
            Trait = trait,
            Source = source,
            Usable = verdict.Usable,
            Verdict = verdict.Reason,
            Vectors = new TraitVectors(raw, stats, best),
            Taps = Enumerable.Range(0, taps).Select(t => new TapFigures(PersonaVectors.TapId(t), fits[t].Separation, scores[t].Separation,
                scores[t].Accuracy, scores[t].Auc, stats[t][TraitVectors.PositiveMean] - stats[t][TraitVectors.NegativeMean], stats[t][TraitVectors.BaseMean])).ToList(),
            PositiveCount = nPos,
            NegativeCount = nNeg,
            HeldPositive = hPos,
            HeldNegative = hNeg,
            Notes = notes,
        };
    }

    /// <summary>The neutral captures' mean projection and spread along sign·<paramref name="dir"/>; the fallback when there are none.</summary>
    private static (double Mean, double Spread) BaseAlong(IReadOnlyList<float[][]>? neutral, int t, float[] dir, double sign, double fallback)
    {
        if (neutral is null || neutral.Count == 0)
        {
            return (fallback, 0);
        }
        var p = neutral.Select(r => sign * DirectionalAblation.Dot(r[t], dir)).ToArray();
        var (m, v) = ProbeMath.Stats(p);
        return (m, Math.Sqrt(v));
    }

    /// <summary>A seeded split of items into those fitted on and those held out.</summary>
    public static (List<T> Train, List<T> Held) Split<T>(IReadOnlyList<T> items, double share, int seed)
    {
        var (train, held) = ProbeMath.Split(items.Count, share, seed);
        return (train.Select(i => items[i]).ToList(), held.Select(i => items[i]).ToList());
    }

    // ── sources ──

    /// <summary><c>examples</c>: two files of exchanges, split by line (positive with the seed, negative with seed + 1, as distil probe).</summary>
    public static TraitExtraction FromExamples(string trait, IPersonaModel model, IReadOnlyList<PersonaExchange> positive, IReadOnlyList<PersonaExchange> negative,
        IReadOnlyList<float[][]>? neutral, string rows, double heldOut = 0.25, int seed = 0, double minAuc = DefaultMinAuc, Action<string>? log = null)
    {
        var pos = CaptureAll(model, positive, rows, i => Progress(log, "positive", i, positive.Count));
        var neg = CaptureAll(model, negative, rows, i => Progress(log, "negative", i, negative.Count));
        var (tp, hp) = Split(pos, heldOut, seed);
        var (tn, hn) = Split(neg, heldOut, seed + 1);
        return Fit(trait, "examples", tp, tn, hp, hn, neutral, minAuc);
    }

    /// <summary>
    /// A <c>pairs</c> artefact (a built-in such as <c>good</c>): the model answers each extraction question under each
    /// pair's positive and negative system prompt. The questions are split, not the replies, so no question is both
    /// fitted on and judged on. No judge filters the replies yet (that is the describe pipeline's); noted.
    /// </summary>
    public static TraitExtraction FromPairs(string trait, IPersonaModel model, TraitArtefact art, IReadOnlyList<float[][]>? neutral, string rows,
        double heldOut = 0.25, int seed = 0, double minAuc = DefaultMinAuc, Action<string>? log = null)
    {
        if (art.Kind != TraitArtefact.PairsKind)
        {
            throw new PersonaSpecException($"\"{art.Id}\" is a {art.Kind} artefact, not prompt pairs");
        }
        var (trainQ, heldQ) = Split(art.ExtractionQuestions, heldOut, seed);
        List<float[][]> Side(IEnumerable<string> questions, bool positive, string what)
        {
            var ex = questions.SelectMany(q => art.Pairs.Select(p => new PersonaExchange(positive ? p.Positive : p.Negative, q))).ToList();
            return CaptureAll(model, ex, rows, i => Progress(log, what, i, ex.Count));
        }
        var result = Fit(trait, "builtin " + art.Id, Side(trainQ, true, "positive"), Side(trainQ, false, "negative"),
            Side(heldQ, true, "held-out positive"), Side(heldQ, false, "held-out negative"), neutral, minAuc);
        result.Notes.Add("replies are the model's greedy answers, not filtered by a judge (the judge filter comes with describe extraction)");
        if (art.ExtractionOnly)
        {
            result.Notes.Add("unwanted trait: its positive replies were used only to find the direction and were not kept (rule 6)");
        }
        return result;
    }

    /// <summary>
    /// A <c>roles</c> artefact (the assistant axis, Lu et al. §2–3): the default assistant's mean (under each of its
    /// prompts) minus the mean of the roles' means (each role under its own prompts). Equal weight a role. Judged on
    /// held-out questions: the assistant's held-out replies against the roles' along the axis. No judge keeps only
    /// in-role replies yet; noted.
    /// </summary>
    public static TraitExtraction FromRoles(string trait, IPersonaModel model, TraitArtefact art, IReadOnlyList<float[][]>? neutral, string rows,
        double heldOut = 0.25, int seed = 0, double minAuc = DefaultMinAuc, Action<string>? log = null)
    {
        if (art.Kind != TraitArtefact.RolesKind)
        {
            throw new PersonaSpecException($"\"{art.Id}\" is a {art.Kind} artefact, not a role list");
        }
        var (trainQ, heldQ) = Split(art.ExtractionQuestions, heldOut, seed);
        List<float[][]> Assistant(IEnumerable<string> qs, string what)
        {
            var ex = qs.SelectMany(q => art.AssistantPrompts.Select(s => new PersonaExchange(s, q))).ToList();
            return CaptureAll(model, ex, rows, i => Progress(log, what, i, ex.Count));
        }
        List<List<float[][]>> Roles(IEnumerable<string> qs, string what)
        {
            var qlist = qs.ToList();
            var all = new List<List<float[][]>>();
            int done = 0, total = art.Roles.Count;
            foreach (var role in art.Roles)
            {
                var ex = qlist.SelectMany(q => art.RolePrompts(role).Select(s => new PersonaExchange(s, q))).ToList();
                all.Add(CaptureAll(model, ex, rows));
                Progress(log, what + " roles", ++done, total);
            }
            return all;
        }
        var trainA = Assistant(trainQ, "assistant");
        var trainR = Roles(trainQ, "role");
        var heldA = Assistant(heldQ, "held-out assistant");
        var heldR = Roles(heldQ, "held-out role");
        var roleMeans = trainR.Where(r => r.Count > 0).ToList();
        if (trainA.Count == 0 || roleMeans.Count < 2)
        {
            return new TraitExtraction
            {
                Trait = trait, Source = "roles " + art.Id, Usable = false,
                Verdict = "the assistant or the roles gave no rows to fit on", PositiveCount = trainA.Count, NegativeCount = roleMeans.Count,
            };
        }
        int taps = trainA[0].Length;
        var fits = new TapFit[taps];
        var scores = new HeldOutScore[taps];
        var heldRoleRows = heldR.SelectMany(r => r).ToList();
        for (int t = 0; t < taps; t++)
        {
            var aMean = ProbeMath.Mean(trainA.Select(r => r[t]).ToList());
            var perRole = roleMeans.Select(r => ProbeMath.Mean(r.Select(x => x[t]).ToList())).ToList();
            var rMean = ProbeMath.Mean(perRole);
            var diff = aMean.Zip(rMean, (x, y) => x - y).ToArray();
            var dir = DirectionalAblation.Normalised(diff);
            var pa = trainA.Select(r => DirectionalAblation.Dot(r[t], dir)).ToArray();
            var pr = perRole.Select(r => DirectionalAblation.Dot(r, dir)).ToArray();
            var (am, av) = ProbeMath.Stats(pa);
            var (rm, rv) = ProbeMath.Stats(pr);
            double gapNorm = Math.Sqrt(DirectionalAblation.Dot(diff, diff) / Math.Max(1e-30, DirectionalAblation.Dot(rMean, rMean)));
            fits[t] = new TapFit(dir, rMean, gapNorm, am, rm, Math.Sqrt(av), Math.Sqrt(rv), (am - rm) / Math.Sqrt(Math.Max(1e-30, (av + rv) / 2)));
            scores[t] = heldA.Count > 0 && heldRoleRows.Count > 0
                ? ProbeMath.Score(fits[t], heldA.Select(r => r[t]).ToList(), heldRoleRows.Select(r => r[t]).ToList())
                : new HeldOutScore(double.NaN, double.NaN, double.NaN);
        }
        var result = Assemble(trait, "roles " + art.Id, fits, scores, trainA.Count, roleMeans.Count, heldA.Count, heldRoleRows.Count, neutral, minAuc,
            heldA.Count == 0 || heldRoleRows.Count == 0 ? "the axis is judged on questions it was not fitted on: give at least 2 extraction questions" : null);
        result.Notes.Add("the negative class is the mean of the roles' means (equal weight a role); no judge kept only in-role replies (that comes with the judge)");
        return result;
    }

    /// <summary>
    /// <c>import</c> of a probe or directions file: m = r·(yes mean − no mean) at every tap, so its unit direction is the
    /// probe's and its class means are the probe's yes and no means. Refused when the probe did not pass its own
    /// held-out check, or when it was taken from another model's shape.
    /// </summary>
    public static TraitExtraction FromProbe(string trait, ProbeFile probe, int hidden, int taps, IReadOnlyList<float[][]>? neutral)
    {
        if (probe.Hidden != hidden || probe.Taps.Length != taps)
        {
            throw new PersonaSpecException($"the probe \"{probe.Name}\" has {probe.Taps.Length} taps {probe.Hidden} wide; this model has {taps} taps {hidden} wide");
        }
        var raw = new float[taps][];
        var stats = new double[taps][];
        var notes = new List<string> { $"imported from probe \"{probe.Name}\"" + (probe.Projected ? " (its directions were projected off the no mean)" : "") };
        for (int t = 0; t < taps; t++)
        {
            double gap = probe.YesMean[t] - probe.NoMean[t];
            raw[t] = probe.Directions[t].Select(x => (float)(x * gap)).ToArray();
            double sign = gap >= 0 ? 1 : -1;
            var (baseMean, baseSpread) = BaseAlong(neutral, t, probe.Directions[t], sign, sign * probe.Threshold[t]);
            stats[t] = [sign * probe.YesMean[t], sign * probe.NoMean[t], baseMean, probe.YesSpread[t], probe.NoSpread[t], baseSpread];
        }
        if (probe.Winsorize < 1)
        {
            notes.Add($"the probe's rows were winsorised at {probe.Winsorize.ToString(CultureInfo.InvariantCulture)}; persona rows are not");
        }
        if (neutral is null || neutral.Count == 0)
        {
            notes.Add("no neutral prompts: the base mean is the probe's threshold (the classes' midpoint)");
        }
        notes.Add("a probe reads the last row of each sequence, not the mean over a reply's rows");
        return new TraitExtraction
        {
            Trait = trait,
            Source = "import probe " + probe.Name,
            Usable = probe.Usable,
            Verdict = probe.Usable ? "imported: " + probe.Verdict : $"the probe did not pass its held-out check ({probe.Verdict})",
            Vectors = new TraitVectors(raw, stats, probe.Best.Length > 0 ? probe.Best[0] : null),
            Taps = Enumerable.Range(0, taps).Select(t => new TapFigures(probe.Taps[t], probe.Separation[t], probe.HeldOutSeparation?[t] ?? double.NaN,
                probe.HeldOutAccuracy?[t] ?? double.NaN, probe.HeldOutAuc?[t] ?? double.NaN, stats[t][0] - stats[t][1], stats[t][2])).ToList(),
            PositiveCount = probe.YesCount,
            NegativeCount = probe.NoCount,
            HeldPositive = probe.HeldYes,
            HeldNegative = probe.HeldNo,
            Notes = notes,
        };
    }

    /// <summary><c>import</c> from another spec's vectors file for the same model: the trait as it is there.</summary>
    public static TraitExtraction FromVectors(string trait, PersonaVectors other, string name, int hidden, int taps)
    {
        if (other.Hidden != hidden || other.TapCount != taps)
        {
            throw new PersonaSpecException($"the vectors file has {other.TapCount} taps {other.Hidden} wide; this model has {taps} taps {hidden} wide");
        }
        var v = other[name];
        return new TraitExtraction
        {
            Trait = trait,
            Source = "import vectors " + name,
            Usable = true,
            Verdict = "imported from a vectors file",
            Vectors = v,
            Taps = Enumerable.Range(0, taps).Select(t => new TapFigures(PersonaVectors.TapId(t), double.NaN, double.NaN, double.NaN, double.NaN, v.Gap(t), v.Base(t))).ToList(),
        };
    }

    /// <summary>
    /// <c>compose</c>: Σ scale·m of the terms, then projectOut (Gram–Schmidt in the order given). No prompt pair
    /// defines its class means; until they are measured by steering the base with it, the negative mean is the base
    /// mean (the neutral prompts' projection, or 0) and the gap is |m| (noted).
    /// </summary>
    public static TraitExtraction Compose(string trait, TraitSource source, PersonaVectors vectors, IReadOnlyList<float[][]>? neutral)
    {
        int taps = vectors.TapCount;
        var raw = new float[taps][];
        var stats = new double[taps][];
        for (int t = 0; t < taps; t++)
        {
            var m = PersonaMath.Compose(source.Terms!.Select(x => (vectors[x.Trait].Raw[t], x.Scale)).ToList(),
                (source.ProjectOut ?? []).Select(p => vectors[p].Raw[t]).ToList());
            raw[t] = m.Select(x => (float)x).ToArray();
            double len = PersonaMath.Norm(m);
            var dir = len > 0 ? m.Select(x => (float)(x / len)).ToArray() : new float[m.Length];
            var (baseMean, baseSpread) = BaseAlong(neutral, t, dir, 1, 0);
            stats[t] = [baseMean + len, baseMean, baseMean, 0, 0, baseSpread];
        }
        int? best = source.Terms!.Select(x => vectors[x.Trait].Best).FirstOrDefault(b => b is not null);
        return new TraitExtraction
        {
            Trait = trait,
            Source = "compose",
            Usable = true,
            Verdict = "composed from " + string.Join(", ", source.Terms!.Select(x => $"{x.Scale.ToString(CultureInfo.InvariantCulture)}·{x.Trait}"))
                + (source.ProjectOut is { Count: > 0 } po ? ", without " + string.Join(", ", po) : ""),
            Vectors = new TraitVectors(raw, stats, best),
            Taps = Enumerable.Range(0, taps).Select(t => new TapFigures(PersonaVectors.TapId(t), double.NaN, double.NaN, double.NaN, double.NaN, stats[t][0] - stats[t][1], stats[t][2])).ToList(),
            Notes = ["class means not measured: the gap is |m| until the base is steered with it (needs the residual addend)"],
        };
    }

    /// <summary>The traits in an order where every composed trait follows what it is made from.</summary>
    public static List<TraitSpec> ExtractionOrder(PersonaSpec spec)
    {
        var done = new HashSet<string>(StringComparer.Ordinal);
        var order = new List<TraitSpec>();
        var pending = spec.Traits.ToList();
        while (pending.Count > 0)
        {
            var ready = pending.Where(t => t.Source.Kind != SourceKind.Compose || PersonaRules.Dependencies(t).All(done.Contains)).ToList();
            if (ready.Count == 0)
            {
                throw new PersonaSpecException("the composed traits depend on each other in a cycle: " + string.Join(", ", pending.Select(t => t.Name)));
            }
            foreach (var t in ready)
            {
                order.Add(t);
                done.Add(t.Name);
                pending.Remove(t);
            }
        }
        return order;
    }

    /// <summary>The cosine of every pair of traits at a tap index.</summary>
    public static double[,] Cosines(PersonaVectors vectors, IReadOnlyList<string> traits, int tap)
    {
        var dirs = traits.Select(n => vectors[n].Direction(tap)).ToList();
        return PersonaMath.Gram(dirs);
    }

    private static void Progress(Action<string>? log, string what, int i, int n)
    {
        if (log is not null && (i % 25 == 0 || i == n))
        {
            log($"{what}: {i}/{n}");
        }
    }
}
