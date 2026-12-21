namespace Amql.Train;

// train --train-rows: the update limited to listed rows of the token-indexed weights (RowUpdateMask).
public sealed partial class Trainer
{
    private readonly RowUpdateMask? _rowMask;

    /// <summary>Limits the update of the embedding (and an untied head) to listed rows; null updates every row.
    /// One node only: across nodes the workers step their own slices, which the mask does not reach.</summary>
    public RowUpdateMask? RowMask
    {
        get => _rowMask;
        init
        {
            if (value is not null && _model.Cluster is not null)
            {
                throw new ArgumentException("an update limited to rows (--train-rows) is not built across nodes");
            }
            if (value is not null && O.Optimizer != Optimizer.AdamW)
            {
                // The mask is built into the AdamW step (gradient and decay); the other optimisers step by their own rules.
                throw new ArgumentException($"an update limited to rows (--train-rows) is built for AdamW only, not {O.Optimizer}");
            }
            _rowMask = value;
        }
    }

    /// <summary>The weight decay to give AdamW for <paramref name="p"/>: the run's, or for a masked weight 0, with
    /// the decay applied to its listed rows here first (see <see cref="RowUpdateMask"/>).</summary>
    private float DecayFor(Parameter p, double lr) =>
        _rowMask is null ? (float)O.WeightDecay : _rowMask.DecayBeforeStep(p, (float)lr, (float)O.WeightDecay);
}
