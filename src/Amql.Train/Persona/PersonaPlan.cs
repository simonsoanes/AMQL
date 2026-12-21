using Amql.Persona;

namespace Amql.Train;

/// <summary>One anchor: a chat prompt with a reply (the base's own, given, or the steered base's in mode data), whether
/// it is a persona prompt or a neutral one, and whether it is held out (measured on, never trained on).</summary>
public sealed record PersonaAnchor(int[] Tokens, bool[] Reply, bool Neutral, bool HeldOut);

/// <summary>
/// A spec turned into numbers the trainer uses (docs/persona-vectors.md, sections 3 and 4): the traits in spec order,
/// their targets and accepted bands, the loss taps with each trait's unit direction, gap, base mean, weight and aim
/// distances there, and the spec and vectors it came from (for the shifts: the persona's Δ and the holds' offsets).
/// </summary>
public sealed class PersonaPlan
{
    public required PersonaSpec Spec { get; init; }
    public required PersonaVectors Vectors { get; init; }
    public required string[] Traits { get; init; }
    public required bool[] Held { get; init; }
    public required double[] Targets { get; init; }
    public required (double? Min, double? Max)[] Accept { get; init; }
    public required int[] LossTaps { get; init; }

    /// <summary>The terms at each loss tap (slot order); floors and ceilings are resolved to raw projections when the
    /// anchors' base is known (<see cref="PersonaTrainer"/>).</summary>
    public required PersonaTraitTerm[][] Terms { get; init; }

    /// <summary>Per trait: the floor and ceiling as the spec gives them ({z} or {percentile}); null: none.</summary>
    public required Bound?[] FloorSpec { get; init; }

    public required Bound?[] CeilingSpec { get; init; }

    /// <summary>The spec leaves the neutral prompts at the base (the default): their targets are 0 and no shift is
    /// subtracted on them.</summary>
    public required bool NeutralAtBase { get; init; }

    /// <summary>The rows the loss reads: response, response+first or last-prompt.</summary>
    public required string Rows { get; init; }

    public int TraitCount => Traits.Length;

    /// <summary>The drift a neutral prompt left at the base may show either way, per trait (gap units: the rules' d;
    /// 0 in raw units).</summary>
    public required double NeutralAllowance { get; init; }

    /// <summary>
    /// The plan of <paramref name="spec"/> over <paramref name="vectors"/> for a model of <paramref name="modelTaps"/>
    /// visits. <paramref name="lossTaps"/> overrides the spec's <c>taps.loss</c> (tap ids). Holds carry no weight in the
    /// loss under <see cref="PersonaHold.Offset"/> and <see cref="PersonaHold.None"/>.
    /// </summary>
    public static PersonaPlan Build(PersonaSpec spec, PersonaVectors vectors, int modelTaps, int hidden, PersonaHold hold, IReadOnlyList<int>? lossTaps = null)
    {
        if (vectors.Hidden != hidden || vectors.TapCount != modelTaps + 1)
        {
            throw new PersonaSpecException($"the vectors are for a residual of {vectors.Hidden} with {vectors.TapCount - 1} visits; this model's is " +
                                           $"{hidden} with {modelTaps}: vectors of another model are refused");
        }
        foreach (var t in spec.Traits)
        {
            if (!vectors.Has(t.Name))
            {
                throw new PersonaSpecException($"trait \"{t.Name}\" has no vector in the vectors file: run persona extract first");
            }
        }
        // Rule 5 as extraction applied it (unwanted wins, rule 2 again with it).
        var extracted = PersonaRules.AsExtracted(spec, vectors);
        if (!extracted.Ok)
        {
            throw new PersonaSpecException(string.Join("; ", extracted.Refusals));
        }
        // Rule 4 guards good and the assistant axis: training needs their vectors whatever the spec lists (rule 3).
        foreach (string g in new[] { PersonaCatalogue.GoodTrait, PersonaCatalogue.AssistantTrait })
        {
            if (!vectors.Has(g))
            {
                throw new PersonaSpecException($"the vectors file has no \"{g}\": rule 4 guards it in every persona; run persona extract (it adds the built-ins)");
            }
        }
        var taps = (lossTaps?.ToList() ?? ResolveLossTaps(spec, vectors)).Distinct().Order().ToArray();
        var exclude = spec.Taps?.Exclude ?? [];
        if (taps.Length == 0)
        {
            throw new PersonaSpecException("the spec gives no loss tap");
        }
        foreach (int tap in taps)
        {
            if (tap < 0 || tap >= modelTaps)
            {
                throw new PersonaSpecException($"loss tap {tap} is not a visit of this model (0..{modelTaps - 1}); the embeddings are never a loss tap");
            }
            if (exclude.Contains(tap))
            {
                throw new PersonaSpecException($"loss tap {tap} is in taps.exclude");
            }
        }
        // Rule 4 at the taps the loss actually reads (after --persona-taps), not only the spec's own.
        RuleFour(spec, vectors, taps, "loss");
        bool raw = spec.Units == "raw";
        double aim = spec.AimOrDefault;
        var traits = spec.Traits;
        var terms = taps.Select(tap =>
        {
            int index = PersonaVectors.IndexOf(tap);
            return traits.Select(t =>
            {
                var v = vectors[t.Name];
                double gap = raw ? 1 : v.Gap(index);
                if (!(Math.Abs(gap) > 0))
                {
                    throw new PersonaSpecException($"trait \"{t.Name}\" has no gap at tap {tap}: its classes do not separate there");
                }
                double c = t.Target;
                double below = t.Accept.Min is { } lo ? aim * (c - lo) : double.PositiveInfinity;
                double above = t.Accept.Max is { } hi ? aim * (hi - c) : double.PositiveInfinity;
                double weight = t.IsHold && hold is PersonaHold.Offset or PersonaHold.None ? 0 : t.WeightOrDefault;
                return new PersonaTraitTerm(gap, c, weight, Math.Max(0, below), Math.Max(0, above), v.Base(index));
            }).ToArray();
        }).ToArray();
        return new PersonaPlan
        {
            Spec = spec,
            Vectors = vectors,
            Traits = traits.Select(t => t.Name).ToArray(),
            Held = traits.Select(t => t.IsHold).ToArray(),
            Targets = traits.Select(t => t.Target).ToArray(),
            Accept = traits.Select(t => (t.Accept.Min, t.Accept.Max)).ToArray(),
            LossTaps = taps,
            Terms = terms,
            FloorSpec = traits.Select(t => t.Floor).ToArray(),
            CeilingSpec = traits.Select(t => t.Ceiling).ToArray(),
            NeutralAtBase = spec.Neutral is null or "base",
            Rows = spec.Rows,
            NeutralAllowance = raw ? 0 : aim * PersonaRules.DriftAllowance,
        };
    }

    /// <summary>Rule 4 (the whole persona: <c>good</c> and the assistant axis not lowered past d by the other traits)
    /// at <paramref name="tapIds"/>; refused with the rules' reasons.</summary>
    private static void RuleFour(PersonaSpec spec, PersonaVectors vectors, IEnumerable<int> tapIds, string which)
    {
        var check = PersonaRules.WholePersona(spec, vectors, tapIds.Select(PersonaVectors.IndexOf).Distinct().Order().ToList());
        if (!check.Ok)
        {
            throw new PersonaSpecException($"rule 4 at the {which} taps: {string.Join("; ", check.Refusals)}");
        }
    }

    /// <summary>Rule 4 at the taps the persona's shift is added at (mode counter's −Δ, mode teacher's steered base).</summary>
    public void CheckSteeringTaps() => RuleFour(Spec, Vectors, Shifts(Targets).Select(s => s.TapId), "steering");

    /// <summary>The spec's <c>taps.loss</c>: a list, <c>all</c> (every visit not excluded), or <c>best</c> (the default:
    /// each trait's chosen tap).</summary>
    public static List<int> ResolveLossTaps(PersonaSpec spec, PersonaVectors vectors)
    {
        var loss = spec.Taps?.Loss;
        var exclude = spec.Taps?.Exclude ?? [];
        if (loss?.List is { } list)
        {
            return list.ToList();
        }
        if (loss?.Named == "all")
        {
            return Enumerable.Range(0, vectors.TapCount - 1).Where(t => !exclude.Contains(t)).ToList();
        }
        var best = spec.Traits.Where(t => vectors.Has(t.Name) && vectors[t.Name].Best is > 0)
            .Select(t => PersonaVectors.TapId(vectors[t.Name].Best!.Value)).Where(t => !exclude.Contains(t)).Distinct().ToList();
        if (best.Count == 0)
        {
            throw new PersonaSpecException("taps.loss is best, but no trait has a chosen tap in the vectors file: give taps.loss as a list or --persona-taps");
        }
        return best;
    }

    /// <summary>The direction of trait <paramref name="i"/> at loss slot <paramref name="slot"/>.</summary>
    public double[] Direction(int slot, int i) => Vectors[Traits[i]].Direction(PersonaVectors.IndexOf(LossTaps[slot]));

    /// <summary>The shifts that steer to <paramref name="coefficients"/> (per trait, gap units) at the spec's steering
    /// taps (<see cref="PersonaMath.SteerShifts"/>), by tap id; empty when every coefficient is 0.</summary>
    public List<(int TapId, double[] Shift)> Shifts(IReadOnlyList<double> coefficients)
    {
        if (coefficients.All(c => c == 0))
        {
            return [];
        }
        return PersonaMath.SteerShifts(Spec, Vectors, Traits.Select((t, i) => (t, coefficients[i])).ToList());
    }

    /// <summary>The base steered to the persona's targets times <paramref name="scale"/> (the teacher of mode teacher,
    /// docs/persona-vectors.md, section 4 B): its shifts as residual addends on the reply's rows (response-only), or
    /// null when every target is 0.</summary>
    public Amql.Inference.ResidualSteering? Steering(double scale)
    {
        var ops = Shifts(Targets.Select(t => t * scale).ToArray())
            .Select(s => (Amql.Inference.ResidualOp)new Amql.Inference.ResidualAddend(s.TapId, s.Shift.Select(x => (float)x).ToArray(), 1f, true)).ToList();
        return ops.Count == 0 ? null : new Amql.Inference.ResidualSteering(Vectors.Hidden, ops);
    }

    /// <summary>Whether <paramref name="z"/> lies inside trait <paramref name="i"/>'s accepted band.</summary>
    public bool InsideBand(int i, double z) =>
        (Accept[i].Min is not { } lo || z >= lo) && (Accept[i].Max is not { } hi || z <= hi);
}
