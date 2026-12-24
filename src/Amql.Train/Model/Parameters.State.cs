namespace Amql.Train;

public sealed partial class ParameterSet
{
    /// <summary>
    /// The optimiser's state of every trained weight, as it is held now: AdamW's moments (a weight's or a native
    /// NVFP4 unit's), Rowan's row statistics, SOAP-Muon's Gram matrix and basis: what the optimiser's step and
    /// checkpoints read, so it can wait on the host while the device is short (<see cref="GovernedMemory"/>). A tensor
    /// read sooner comes back sooner: slower, never wrong. Empty when streamed: the stream keeps its own.
    /// </summary>
    public IEnumerable<Tensor> OptimizerState()
    {
        if (Deferred)
        {
            yield break;
        }
        foreach (var p in Trainable)
        {
            foreach (var t in new[] { p.M, p.V, p.Gram, p.Basis, p.RowV, p.RowW })
            {
                if (t is not null)
                {
                    yield return t;
                }
            }
            foreach (var u in p.Native?.Units ?? [])
            {
                if (u.M is not null) yield return u.M;
                if (u.V is not null) yield return u.V;
            }
        }
    }
}
