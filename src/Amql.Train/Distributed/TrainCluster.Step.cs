namespace Amql.Train;

// ── a step across the nodes (Trainer.Run) ─────────────────────────────────────

public sealed partial class TrainCluster
{
    /// <summary>Σ g² over every worker's trained weights, summed in node order.</summary>
    public double SumSquares() => Guard(() =>
    {
        double total = 0;
        foreach (var peer in _peers)
        {
            Post(peer, ShardOp.SumSquares, [], []);
        }
        foreach (var peer in _peers)
        {
            total += BitConverter.Int64BitsToDouble(ShardJson.Decode<SumHeader>(Answer(peer, ShardOp.SumSquares).Header).Bits);
        }
        return total;
    });

    /// <summary>
    /// The step on every worker with the coordinator's numbers (clip scale when clipping,
    /// learning rate, betas, epsilon, weight decay, bias corrections), then each replicated
    /// weight's value and moments copied from its owner to the other holders.
    /// </summary>
    public void Apply(bool clip, float scale, float lr, float beta1, float beta2, float eps, float weightDecay, float bias1, float bias2,
        int seed = 0, int step = 0) => Guard(() =>
    {
        RequestAll(ShardOp.Apply, ShardJson.Encode(new ApplyHeader
        {
            Clip = clip, Scale = ApplyHeader.Of(scale), Lr = ApplyHeader.Of(lr), Beta1 = ApplyHeader.Of(beta1), Beta2 = ApplyHeader.Of(beta2),
            Eps = ApplyHeader.Of(eps), WeightDecay = ApplyHeader.Of(weightDecay), Bias1 = ApplyHeader.Of(bias1), Bias2 = ApplyHeader.Of(bias2),
            Seed = seed, Step = step,
        }));
        foreach (var key in Replicated.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            var list = _holders[key];
            if (!list[0].Param.Trainable)
            {
                continue;
            }
            int owner = list[0].Node;
            // A native NVFP4 weight's residual too (its master is its codes, decoded and encoded back exactly).
            foreach (var what in list[0].Param.Native && ResidualKind != Nvfp4Residual.None
                         ? new[] { "master", "m", "v", "residual" } : new[] { "master", "m", "v" })
            {
                var values = Read(owner, key, what);
                foreach (var (node, _) in list.Skip(1))
                {
                    Write(node, key, what, values);
                }
            }
        }
    });
}
