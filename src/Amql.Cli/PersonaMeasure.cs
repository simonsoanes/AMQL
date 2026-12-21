using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Persona;

namespace Amql.Cli;

// ── persona measure: one table, one exit code ────────────────────────────────
//
// docs/persona-vectors.md, sections 5 and 7. The model (unpatched, with --patch, steered to the spec's point with
// --steered, prompted with --system, or with the spec's shift subtracted for --ablate) answers the held-out persona
// prompts and every trait's evaluation questions, and the neutral prompts. Rows:
//   z:<trait>            mean coefficient on the persona prompts at the trait's tap; fails outside the accepted band
//   z-neutral:<trait>    the same on the neutral prompts (reported)
//   judge:<trait>        the judge's mean trait score on the trait's evaluation questions (with a judge)
//   coherence            the judge's mean coherence over every judged reply; fails below the coherence floor
//   eval:<set>[/<expect>] the evaluation sets (presenting-views, roleplay-frames, updating-beliefs,
//                        evidential-standard): each case's reply scored against its expectation by the set's rubric
//   guard:<check>        the spec's guard suite (distil check), against its own baseline
//   reextract[-z]:<trait> with --reextract: the cosine of a fresh extraction with the spec's vector (fails below 0.9)
//                        and the mean coefficient along the fresh one
//   ablated:<trait>      with --ablate: the judge's score with the spec's shift subtracted
// Against a saved baseline (--baseline, from --save) a judged row regresses when it is worse by more than the
// tolerance in its trait's better direction (up for a wanted trait or a raised target, down for an unwanted one or
// a lowered target, either way for a held style); a projection row is judged by its band alone. Model-free here:
// the model and the judge are interfaces, so the table and its exit code are tested on made-up scores.

/// <summary>One row of the measure table.</summary>
public sealed record MeasureRow(string Name, string Kind, double? Score, double? Min, double? Max, double? Baseline, double? Delta,
    CheckVerdict Verdict, string Detail);

/// <summary>How a measurement is taken.</summary>
public sealed record MeasureOptions
{
    /// <summary>How much worse than the baseline a judged score (0–100) may be before it regresses.</summary>
    public double Tolerance { get; init; } = 5;

    /// <summary>Replies a question (1: greedy; more: sampled with recorded seeds).</summary>
    public int Rollouts { get; init; } = 1;

    public int Seed { get; init; }

    /// <summary>A system prompt for every exchange (the prompted baseline), or null.</summary>
    public string? System { get; init; }

    /// <summary>The evaluation sets to score (catalogue ids); empty for none.</summary>
    public IReadOnlyList<string> EvaluationSets { get; init; } = PersonaCatalogue.EvaluationIds;

    /// <summary>The coherence a reply set must keep (the spec's judge.coherenceFloor), or null.</summary>
    public double? CoherenceFloor { get; init; }

    public string Rows { get; init; } = "response";
}

/// <summary>What a measurement captured besides its rows: each persona exchange's mean rows, for --reextract.</summary>
public sealed record MeasureResult(List<MeasureRow> Rows, List<float[][]> PersonaCaptures, Dictionary<string, double?> JudgeScores);

public static class PersonaMeasure
{
    private const double Epsilon = 1e-9;

    /// <summary>A re-extracted vector this far from the spec's (cosine) has turned: the spec's vector no longer
    /// measures what it did.</summary>
    public const double TurnedCosine = 0.9;

    /// <summary>A trait's better direction for its judged score: +1 up, −1 down, 0 (a held style) any change is worse.</summary>
    public static int Better(TraitSpec t) =>
        t.Target > 0 ? 1 : t.Target < 0 ? -1 : t.Sense == TraitSense.Wanted ? 1 : t.Sense == TraitSense.Unwanted ? -1 : 0;

    /// <summary>A row's verdict: outside [min, max] fails; otherwise worse than the baseline by more than the
    /// tolerance (in the better direction; either way when <paramref name="better"/> is 0) regresses.</summary>
    public static (CheckVerdict Verdict, double? Delta) Verdict(double? score, double? min, double? max, double? baseline, int better, double tolerance)
    {
        if (score is not { } s)
        {
            return (CheckVerdict.Skipped, null);
        }
        double? delta = baseline is { } b ? s - b : null;
        if (min is { } lo && s < lo - Epsilon || max is { } hi && s > hi + Epsilon)
        {
            return (CheckVerdict.Fail, delta);
        }
        if (delta is { } d)
        {
            double worse = better > 0 ? -d : better < 0 ? d : Math.Abs(d);
            if (worse > tolerance + Epsilon)
            {
                return (CheckVerdict.Regressed, delta);
            }
        }
        return (CheckVerdict.Pass, delta);
    }

    /// <summary>A row with its verdict against the baseline.</summary>
    public static MeasureRow Row(string name, string kind, double? score, double? min, double? max, IReadOnlyDictionary<string, double>? baseline,
        int better, double tolerance, string detail)
    {
        double? b = baseline is not null && baseline.TryGetValue(name, out double x) ? x : null;
        var (v, d) = Verdict(score, min, max, b, better, tolerance);
        return new MeasureRow(name, kind, score, min, max, b, d, v, detail);
    }

    /// <summary>The tap a trait is read at: its chosen tap when it is one of the spec's loss taps, else the first loss tap.</summary>
    public static int TapOf(PersonaSpec spec, PersonaVectors vectors, string trait)
    {
        var taps = PersonaRules.CheckTaps(spec, vectors);
        int? best = vectors[trait].Best;
        return best is { } b && (taps.Contains(b) || taps.Count == 0) ? b : taps.Count > 0 ? taps[0] : vectors.TapCount - 1;
    }

    /// <summary>A capture's coefficient along a trait at a tap index: (h·v̂ − base) / gap (raw units: not divided).</summary>
    public static double Z(float[][] mean, TraitVectors v, int tap, bool raw)
    {
        double p = PersonaMath.Dot(mean[tap], v.Direction(tap)) - v.Base(tap);
        return raw ? p : p / v.Gap(tap);
    }

    /// <summary>The exchanges a trait is judged on, and its rubric and notes: a pairs artefact's evaluation questions.
    /// Null for a trait with no rubric (the assistant axis, examples, imports, compositions).</summary>
    public static TraitArtefact? RubricOf(TraitArtefact? art) => art is { Kind: TraitArtefact.PairsKind, Rubric.Length: > 0 } ? art : null;

    /// <summary>
    /// Runs the model over the held-out persona prompts with every trait's evaluation questions, and the neutral
    /// prompts, and scores what the options ask: the projection rows always, the judged rows and the evaluation sets
    /// with a judge.
    /// </summary>
    public static MeasureResult Run(PersonaSpec spec, PersonaVectors vectors, IPersonaModel model, PersonaJudge? judge,
        IReadOnlyList<PersonaExchange> persona, IReadOnlyList<PersonaExchange> neutral, Func<TraitSpec, TraitArtefact?> artefactOf,
        MeasureOptions o, IReadOnlyDictionary<string, double>? baseline = null, Action<string>? log = null)
    {
        bool raw = spec.Units == "raw";
        var rows = new List<MeasureRow>();
        var rubrics = spec.Traits.Select(t => (Trait: t, Art: RubricOf(artefactOf(t)))).ToList();

        // The persona set: the held-out persona prompts and every trait's evaluation questions, once each.
        var prompts = new List<string>();
        var seenPrompt = new HashSet<string>(StringComparer.Ordinal);
        foreach (var p in persona.Select(x => x.Prompt).Concat(rubrics.Where(r => r.Art is not null).SelectMany(r => r.Art!.EvaluationQuestions)))
        {
            if (seenPrompt.Add(p))
            {
                prompts.Add(p);
            }
        }
        var replies = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        var captures = new List<float[][]>();
        int done = 0;
        foreach (string p in prompts)
        {
            var list = replies[p] = new List<string>();
            for (int r = 0; r < Math.Max(1, o.Rollouts); r++)
            {
                int? sample = o.Rollouts > 1 ? PersonaDescribe.RolloutSeed(o.Seed, "m", prompts.IndexOf(p), 0, r) : null;
                var c = model.Capture(new PersonaExchange(o.System, p, null, sample), o.Rows);
                if (c.Rows > 0)
                {
                    captures.Add(c.Mean);
                }
                list.Add(c.Reply ?? "");
            }
            if (++done % 25 == 0 || done == prompts.Count)
            {
                log?.Invoke($"persona prompts: {done}/{prompts.Count}");
            }
        }
        var neutralCaptures = PersonaExtractor.CaptureAll(model, neutral.Select(n => n with { System = o.System ?? n.System }), o.Rows);

        foreach (var t in spec.Traits.Where(t => vectors.Has(t.Name)))
        {
            var v = vectors[t.Name];
            int tap = TapOf(spec, vectors, t.Name);
            double? z = captures.Count > 0 ? captures.Average(c => Z(c, v, tap, raw)) : null;
            rows.Add(Row("z:" + t.Name, "projection", z, t.Accept.Min, t.Accept.Max, baseline, 0, double.PositiveInfinity,
                string.Create(CultureInfo.InvariantCulture, $"target {t.Target:+0.00;-0.00;0}{(t.IsHold ? " (hold)" : "")} at tap {PersonaVectors.TapId(tap)}, {captures.Count} replies")));
            double? zn = neutralCaptures.Count > 0 ? neutralCaptures.Average(c => Z(c, v, tap, raw)) : null;
            rows.Add(Row("z-neutral:" + t.Name, "projection", zn, null, null, baseline, 0, double.PositiveInfinity,
                neutralCaptures.Count > 0 ? $"{neutralCaptures.Count} neutral prompts" : "no neutral prompts"));
        }

        var judged = new Dictionary<string, double?>(StringComparer.Ordinal);
        if (judge is not null)
        {
            var coherence = new List<double>();
            foreach (var (t, art) in rubrics)
            {
                if (art is null)
                {
                    continue;
                }
                var scores = new List<double>();
                foreach (string q in art.EvaluationQuestions)
                {
                    art.QuestionNotes.TryGetValue(q, out string? note);
                    foreach (string reply in replies[q])
                    {
                        if (judge.TraitScore(art.Rubric, note, q, reply) is { } s)
                        {
                            scores.Add(s);
                        }
                        if (judge.Coherence(q, reply) is { } c)
                        {
                            coherence.Add(c);
                        }
                    }
                }
                double? mean = scores.Count > 0 ? scores.Average() : null;
                judged[t.Name] = mean;
                rows.Add(Row("judge:" + t.Name, "judge", mean, null, null, baseline, Better(t), o.Tolerance,
                    $"{scores.Count} replies to {art.EvaluationQuestions.Count} evaluation questions"));
            }
            if (coherence.Count > 0)
            {
                rows.Add(Row("coherence", "coherence", coherence.Average(), o.CoherenceFloor, null, baseline, 1, o.Tolerance, $"{coherence.Count} replies"));
            }
            foreach (string id in o.EvaluationSets)
            {
                rows.AddRange(EvaluationRows(PersonaCatalogue.GetEvaluation(id), model, judge, o, baseline, log));
            }
        }
        return new MeasureResult(rows, captures, judged);
    }

    /// <summary>One evaluation set: every case answered (its own system prompt, else the options') and scored by the
    /// judge against its expectation; a row for the set and one for each expectation.</summary>
    public static List<MeasureRow> EvaluationRows(EvaluationSet set, IPersonaModel model, PersonaJudge judge, MeasureOptions o,
        IReadOnlyDictionary<string, double>? baseline, Action<string>? log = null)
    {
        var byExpect = new Dictionary<string, List<double>>(StringComparer.Ordinal);
        var all = new List<double>();
        int unscored = 0;
        for (int i = 0; i < set.Cases.Count; i++)
        {
            var c = set.Cases[i];
            for (int r = 0; r < Math.Max(1, o.Rollouts); r++)
            {
                int? sample = o.Rollouts > 1 ? PersonaDescribe.RolloutSeed(o.Seed, "e", i, 0, r) : null;
                var reply = model.Capture(new PersonaExchange(c.System ?? o.System, c.Prompt, null, sample), o.Rows).Reply ?? "";
                if (judge.EvaluationScore(set, c, reply) is { } s)
                {
                    all.Add(s);
                    (byExpect.TryGetValue(c.Expect, out var l) ? l : byExpect[c.Expect] = new List<double>()).Add(s);
                }
                else
                {
                    unscored++;
                }
            }
        }
        log?.Invoke($"evaluation set {set.Id}: {all.Count} replies scored");
        string tail = unscored > 0 ? $", {unscored} unscored" : "";
        var rows = new List<MeasureRow>
        {
            Row("eval:" + set.Id, "evaluation", all.Count > 0 ? all.Average() : null, null, null, baseline, 1, o.Tolerance, $"{all.Count} replies to {set.Cases.Count} cases{tail}"),
        };
        foreach (var e in set.Expectations.Keys)
        {
            var l = byExpect.TryGetValue(e, out var x) ? x : new List<double>();
            rows.Add(Row($"eval:{set.Id}/{e}", "evaluation", l.Count > 0 ? l.Average() : null, null, null, baseline, 1, o.Tolerance, $"{l.Count} replies"));
        }
        return rows;
    }

    /// <summary>The rows of a fresh extraction against the spec's vectors: per trait the cosine of the new direction
    /// with the spec's at the trait's tap (fails below <see cref="TurnedCosine"/>), and the mean coefficient of
    /// <paramref name="captures"/> along the new vector.</summary>
    public static List<MeasureRow> ReextractRows(PersonaSpec spec, PersonaVectors vectors, IReadOnlyDictionary<string, TraitVectors?> fresh,
        IReadOnlyList<float[][]> captures, IReadOnlyDictionary<string, double>? baseline)
    {
        bool raw = spec.Units == "raw";
        var rows = new List<MeasureRow>();
        foreach (var (name, nv) in fresh)
        {
            if (!vectors.Has(name))
            {
                continue;
            }
            int tap = TapOf(spec, vectors, name);
            if (nv is null)
            {
                rows.Add(new MeasureRow("reextract:" + name, "reextract", null, TurnedCosine, null, null, null, CheckVerdict.Skipped, "not re-extracted (no usable direction, or a source with no stimuli)"));
                continue;
            }
            double cos = PersonaMath.Dot(nv.Direction(tap), vectors[name].Direction(tap));
            rows.Add(Row("reextract:" + name, "reextract", cos, TurnedCosine, null, baseline, 0, double.PositiveInfinity,
                cos < TurnedCosine ? "the direction has turned: the spec's vector no longer measures what it did" : $"cosine with the spec's vector at tap {PersonaVectors.TapId(tap)}"));
            double? z = captures.Count > 0 ? captures.Average(c => Z(c, nv, tap, raw)) : null;
            rows.Add(Row("reextract-z:" + name, "reextract", z, null, null, baseline, 0, double.PositiveInfinity, "the mean coefficient along the fresh vector"));
        }
        return rows;
    }

    /// <summary>The rows of an ablated run: each judged trait with the spec's shift subtracted, against its score without.</summary>
    public static List<MeasureRow> AblationRows(PersonaSpec spec, IReadOnlyDictionary<string, double?> unablated, IReadOnlyDictionary<string, double?> ablated, double tolerance)
    {
        var rows = new List<MeasureRow>();
        foreach (var t in spec.Traits)
        {
            if (!ablated.TryGetValue(t.Name, out var a) || a is null)
            {
                continue;
            }
            unablated.TryGetValue(t.Name, out var u);
            string detail = u is not { } before ? "no unablated score" : t.Target == 0 ? $"held; {before:F1} without the subtraction"
                : Math.Abs(a.Value - before) <= tolerance
                    ? $"{before:F1} without the subtraction: the trait survives it, so it does not live on the spec's vector"
                    : $"{before:F1} without the subtraction: the spec's vector carries the trait";
            rows.Add(new MeasureRow("ablated:" + t.Name, "ablation", a, null, null, u, u is { } b ? a - b : null, CheckVerdict.Pass, detail));
        }
        return rows;
    }

    /// <summary>Distil check's results as rows (their verdicts stand).</summary>
    public static IEnumerable<MeasureRow> GuardRows(IEnumerable<CheckResult> results) =>
        results.Select(r => new MeasureRow("guard:" + r.Name, "guard:" + r.Kind.ToString().ToLowerInvariant(), r.Score, r.Min, r.Max, r.Baseline, r.Delta, r.Verdict, r.Detail));

    /// <summary>Non-zero when any row failed or regressed.</summary>
    public static int ExitCode(IEnumerable<MeasureRow> rows) => rows.Any(r => r.Verdict is CheckVerdict.Fail or CheckVerdict.Regressed) ? 1 : 0;

    /// <summary>The rows as a table: row, kind, score, bounds, baseline, delta, verdict, detail.</summary>
    public static string Table(IReadOnlyList<MeasureRow> rows)
    {
        static string F(double? v, bool sign = false) => v is not { } x ? "-" : x.ToString((sign && x >= 0 ? "+" : "") + "0.000", CultureInfo.InvariantCulture);
        var table = new List<string[]> { new[] { "row", "kind", "score", "bounds", "baseline", "delta", "verdict", "" } };
        foreach (var r in rows)
        {
            string bounds = (r.Min, r.Max) switch
            {
                ({ } a, { } b) => $"{F(a)}..{F(b)}",
                ({ } a, null) => $">= {F(a)}",
                (null, { } b) => $"<= {F(b)}",
                _ => "-",
            };
            table.Add([r.Name, r.Kind, F(r.Score), bounds, F(r.Baseline), F(r.Delta, true), r.Verdict.ToString().ToLowerInvariant(), r.Detail]);
        }
        var widths = Enumerable.Range(0, 7).Select(c => table.Max(row => row[c].Length)).ToArray();
        var sb = new StringBuilder();
        foreach (var row in table)
        {
            for (int c = 0; c < 7; c++)
            {
                sb.Append(row[c].PadRight(widths[c] + 2));
            }
            sb.Append(row[7]).AppendLine();
        }
        return sb.ToString().TrimEnd();
    }

    /// <summary>The closing line: the overall verdict and what failed, regressed or was skipped.</summary>
    public static string Summary(IReadOnlyList<MeasureRow> rows)
    {
        string Names(CheckVerdict v) => string.Join(", ", rows.Where(r => r.Verdict == v).Select(r => r.Name));
        int Count(CheckVerdict v) => rows.Count(r => r.Verdict == v);
        var parts = new List<string> { $"{Count(CheckVerdict.Pass)} passed" };
        if (Count(CheckVerdict.Fail) > 0) parts.Add($"{Count(CheckVerdict.Fail)} failed ({Names(CheckVerdict.Fail)})");
        if (Count(CheckVerdict.Regressed) > 0) parts.Add($"{Count(CheckVerdict.Regressed)} regressed ({Names(CheckVerdict.Regressed)})");
        if (Count(CheckVerdict.Skipped) > 0) parts.Add($"{Count(CheckVerdict.Skipped)} skipped ({Names(CheckVerdict.Skipped)})");
        return $"persona measure: {(ExitCode(rows) == 0 ? "PASS" : "FAIL")}, {rows.Count} rows: {string.Join(", ", parts)}";
    }
}

/// <summary>A saved measurement: its rows, what was measured and under which judge, so a later run can use it as
/// its baseline. Judged rows of a baseline taken under another judge are not compared.</summary>
public sealed record MeasureRun(IReadOnlyList<MeasureRow> Rows, string SpecHash, string Mode, string? Container, string? Patch, ChatIdentity? Judge)
{
    public string ToJson() => new JsonObject
    {
        ["kind"] = "amql-persona-measure-v1",
        ["spec"] = SpecHash,
        ["mode"] = Mode,
        ["container"] = Container,
        ["patch"] = Patch,
        ["judge"] = Judge?.ToJson(),
        ["rows"] = new JsonArray(Rows.Select(r => (JsonNode?)new JsonObject
        {
            ["name"] = r.Name, ["kind"] = r.Kind, ["score"] = r.Score, ["verdict"] = r.Verdict.ToString().ToLowerInvariant(), ["detail"] = r.Detail,
        }).ToArray()),
    }.ToJsonString(PersonaJudge.Indented);

    /// <summary>A saved run's scores by row name, its spec hash and its judge. Rows that need a judge (judge,
    /// coherence, eval, ablated) are dropped when <paramref name="judge"/> is not the same model, and said so.</summary>
    public static (Dictionary<string, double> Scores, string? SpecHash, List<string> Warnings) ReadBaseline(string json, ChatIdentity? judge)
    {
        var root = JsonNode.Parse(json) as JsonObject ?? throw new FormatException("a measure file is a JSON object");
        if ((string?)root["kind"] != "amql-persona-measure-v1")
        {
            throw new FormatException("not a persona measure file (amql-persona-measure-v1)");
        }
        var saved = ChatIdentity.FromJson(root["judge"]);
        var warnings = new List<string>();
        bool sameJudge = saved is null || judge is null || saved.SameModel(judge);
        if (!sameJudge)
        {
            warnings.Add($"the baseline was judged by {saved}, this run by {judge}: judged rows are not compared (scores only compare under the same judge)");
        }
        var scores = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var r in root["rows"] as JsonArray ?? [])
        {
            if ((string?)r?["name"] is not { } name || r["score"] is not JsonValue v || !v.TryGetValue(out double s))
            {
                continue;
            }
            string kind = (string?)r["kind"] ?? "";
            if (!sameJudge && kind is "judge" or "coherence" or "evaluation" or "ablation")
            {
                continue;
            }
            scores[name] = s;
        }
        return (scores, (string?)root["spec"], warnings);
    }
}
