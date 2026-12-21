using Amql.Inference;
using Amql.Persona;

namespace Amql.Cli;

// ── persona: a spec's point as residual steering ─────────────────────────────
//
// docs/persona-vectors.md, sections 3 ("The persona point") and 4 B: the shift Δ^ℓ that moves every trait by its
// target (held traits by nothing) is solved at each steering tap (PersonaMath.Solve) and added there. taps.steer
// chooses where: all-incremental (the default; the paper's J.3: at each tap the difference of its shift and the
// previous tap's, so the sum reaching any tap is that tap's own Δ), all (Δ^ℓ at every tap), best (one tap: the
// chosen tap of the trait with the largest target) or a list of tap ids. The embeddings are never steered.

public static class PersonaSteer
{
    /// <summary>
    /// The steering that puts the model at <paramref name="scale"/> times the spec's point (−1 subtracts it: the
    /// ablation of <c>measure --ablate</c>). Null when every target is 0 (nothing to add). Response rows only when
    /// <paramref name="responseOnly"/>.
    /// </summary>
    public static ResidualSteering? FromSpec(PersonaSpec spec, PersonaVectors vectors, double scale = 1, bool responseOnly = true)
    {
        var targets = spec.Traits.Select(t => (t.Name, t.Target * scale)).ToList();
        if (targets.All(t => t.Item2 == 0))
        {
            return null;
        }
        bool raw = spec.Units == "raw";
        int taps = vectors.TapCount;
        var steer = spec.Taps?.Steer;
        var ops = new List<ResidualOp>();
        double[] Shift(int index) => PersonaMath.Solve(targets, vectors, index, raw).Shift;
        if (steer?.List is { } list)
        {
            foreach (int id in list.Distinct().Order())
            {
                Add(ops, id, Shift(PersonaVectors.IndexOf(id)), responseOnly);
            }
        }
        else if (steer?.Named == "all")
        {
            for (int t = 1; t < taps; t++)
            {
                Add(ops, PersonaVectors.TapId(t), Shift(t), responseOnly);
            }
        }
        else if (steer?.Named == "best")
        {
            var lead = spec.Traits.Where(t => t.Target != 0 && vectors.Has(t.Name) && vectors[t.Name].Best is > 0)
                .OrderByDescending(t => Math.Abs(t.Target)).FirstOrDefault()
                ?? throw new PersonaSpecException("taps.steer is best, but no moved trait has a chosen tap");
            int b = vectors[lead.Name].Best!.Value;
            Add(ops, PersonaVectors.TapId(b), Shift(b), responseOnly);
        }
        else
        {
            var previous = new double[vectors.Hidden];
            for (int t = 1; t < taps; t++)
            {
                var d = Shift(t);
                Add(ops, PersonaVectors.TapId(t), d.Zip(previous, (a, p) => a - p).ToArray(), responseOnly);
                previous = d;
            }
        }
        return ops.Count == 0 ? null : new ResidualSteering(vectors.Hidden, ops);
    }

    /// <summary>One trait's raw vector at one tap, times <paramref name="coefficient"/> (gap units): the sweep's
    /// steering.</summary>
    public static ResidualSteering AtTap(PersonaVectors vectors, string trait, int tapIndex, double coefficient, bool responseOnly = true) =>
        new(vectors.Hidden, [new ResidualAddend(PersonaVectors.TapId(tapIndex), vectors[trait].Raw[tapIndex], (float)coefficient, responseOnly)]);

    private static void Add(List<ResidualOp> ops, int tapId, double[] shift, bool responseOnly)
    {
        if (shift.All(x => x == 0))
        {
            return;
        }
        ops.Add(new ResidualAddend(tapId, shift.Select(x => (float)x).ToArray(), 1f, responseOnly));
    }
}
