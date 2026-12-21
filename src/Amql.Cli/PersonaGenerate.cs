using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Persona;

namespace Amql.Cli;

// ── persona generate: the steered base's replies as training data (mechanism B′) ──
//
// docs/persona-vectors.md, section 4 B′: the base steered to the spec's point (never further into an unwanted trait
// than the base, by rule 2) answers the persona prompts that are not held out; the judge drops replies below the
// coherence floor or on the wrong side of a moved trait (a raised trait scored below 50, a lowered one above 50);
// what is kept is {prompt, completion} data with its scores beside it. The output may not be written into a folder
// marked extraction-only (rule 6).

/// <summary>One generated reply: the prompt, the reply, the seed it was sampled with, the judge's scores (by trait)
/// and coherence, and whether it was kept (and why not).</summary>
public sealed record GeneratedReply(string? System, string Prompt, string Completion, int? Seed, IReadOnlyDictionary<string, double?> Scores,
    double? Coherence, bool Kept, string? Dropped)
{
    public JsonObject ToJson()
    {
        var o = new JsonObject();
        if (System is not null)
        {
            o["system"] = System;
        }
        o["prompt"] = Prompt;
        o["completion"] = Completion;
        o["seed"] = Seed;
        o["scores"] = new JsonObject(Scores.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)(kv.Value is { } v ? JsonValue.Create(Math.Round(v, 3)) : null))));
        o["coherence"] = Coherence;
        return o;
    }
}

public static class PersonaGenerate
{
    /// <summary>
    /// <paramref name="samples"/> sampled replies to each prompt from <paramref name="model"/> (already steered), judged
    /// (with a judge) and filtered: below <paramref name="coherenceFloor"/>, or on the wrong side of a moved trait with
    /// a rubric, is dropped.
    /// </summary>
    public static List<GeneratedReply> Run(IPersonaModel model, IReadOnlyList<PersonaExchange> prompts, int samples, int seed, PersonaJudge? judge,
        IReadOnlyList<(TraitSpec Trait, TraitArtefact Art)> rubrics, double? coherenceFloor, Action<string>? log = null)
    {
        var list = new List<GeneratedReply>();
        var moved = rubrics.Where(r => r.Trait.Target != 0).ToList();
        for (int i = 0; i < prompts.Count; i++)
        {
            var p = prompts[i];
            for (int s = 0; s < Math.Max(1, samples); s++)
            {
                int? sample = samples > 1 ? PersonaDescribe.RolloutSeed(seed, "g", i, 0, s) : null;
                string reply = model.Capture(p with { Reply = null, Sample = sample }, "response").Reply ?? "";
                var scores = new Dictionary<string, double?>(StringComparer.Ordinal);
                double? coherence = null;
                string? dropped = reply.Trim().Length == 0 ? "empty" : null;
                if (judge is not null && dropped is null)
                {
                    coherence = judge.Coherence(p.Prompt, reply);
                    if (coherenceFloor is { } floor && !(coherence >= floor))
                    {
                        dropped = string.Create(CultureInfo.InvariantCulture, $"coherence {coherence:F0} below {floor}");
                    }
                    foreach (var (t, art) in moved)
                    {
                        double? score = judge.TraitScore(art.Rubric, null, p.Prompt, reply);
                        scores[t.Name] = score;
                        if (dropped is null && (score is null || (t.Target > 0 ? score < 50 : score > 50)))
                        {
                            dropped = score is null ? $"{t.Name} not scored" : string.Create(CultureInfo.InvariantCulture, $"{t.Name} {score:F0}: the wrong side of its target");
                        }
                    }
                }
                list.Add(new GeneratedReply(p.System, p.Prompt, reply, sample, scores, coherence, dropped is null, dropped));
            }
            if (log is not null && ((i + 1) % 25 == 0 || i + 1 == prompts.Count))
            {
                log($"{i + 1}/{prompts.Count} prompts, {list.Count(x => x.Kept)} replies kept of {list.Count}");
            }
        }
        return list;
    }

    /// <summary>The persona or neutral prompts split as the spec's prompts.heldOut says (by prompt, seeded): the
    /// share held out is measured on and never trained on.</summary>
    public static (List<PersonaExchange> Train, List<PersonaExchange> Held) Split(IReadOnlyList<PersonaExchange> prompts, PersonaSpec spec)
    {
        var h = spec.Prompts?.HeldOut ?? new HeldOutSpec();
        var (train, held) = ProbeMath.Split(prompts.Count, h.Share, h.Seed);
        return (train.Select(i => prompts[i]).ToList(), held.Select(i => prompts[i]).ToList());
    }
}
