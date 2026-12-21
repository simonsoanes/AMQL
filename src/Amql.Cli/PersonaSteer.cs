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
        // The taps and the shifts at each (PersonaMath.SteerShifts: one rule for steering and for the trainer's offsets).
        var ops = PersonaMath.SteerShifts(spec, vectors, targets)
            .Select(s => (ResidualOp)new ResidualAddend(s.TapId, s.Shift.Select(x => (float)x).ToArray(), 1f, responseOnly)).ToList();
        return ops.Count == 0 ? null : new ResidualSteering(vectors.Hidden, ops);
    }

    /// <summary>One trait's raw vector at one tap, times <paramref name="coefficient"/> (gap units): the sweep's
    /// steering.</summary>
    public static ResidualSteering AtTap(PersonaVectors vectors, string trait, int tapIndex, double coefficient, bool responseOnly = true) =>
        new(vectors.Hidden, [new ResidualAddend(PersonaVectors.TapId(tapIndex), vectors[trait].Raw[tapIndex], (float)coefficient, responseOnly)]);
}
