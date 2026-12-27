namespace Amql.Inference;

/// <summary>How the per-step parts of a token's row are ordered.</summary>
public enum DeltaStepOrder
{
    /// <summary>All of step 0, then all of step 1, …: a part's offset is
    /// <c>step · (heads · dim) + head · dim</c>.</summary>
    StepMajor,

    /// <summary>All of head 0's steps, then head 1's, …: a part's offset is
    /// <c>head · (steps · dim) + step · dim</c>.</summary>
    HeadMajor,
}

/// <summary>
/// The gated delta rule with several writes per token: a token carries
/// <c>steps</c> key/value pairs and write strengths. Per value head, with state
/// <c>S</c> [kDim, vDim]:
/// <code>
/// S ← exp(g) · S                      once, before the token's first write
/// for each step s:  S ← S + k_s ⊗ (β_s · (v_s − Sᵀ k_s))
/// out = Sᵀ q · kDim^-½                once, after its last write
/// </code>
/// with q and every k_s L2-normalised (eps 1e-6). That is the one-write rule of
/// <see cref="GatedDeltaKernel.Recurrent"/> over a sequence of <c>steps</c> rows
/// per token, the decay on the first row only and the query on the last only,
/// which is how it is computed here: no arithmetic of its own, so a model with
/// one step is exactly the existing operator, and prefill and one-token steps
/// agree because the state is the caller's and advances in place.
/// <para>
/// Keys and the query may be shared by groups of value heads: with
/// <c>keyGroups &lt; heads</c>, value head h reads key group
/// <c>h / (heads / keyGroups)</c>; every value head still has a state of its
/// own. <c>keyGroups == heads</c> is one key per head.
/// </para>
/// <para>
/// Inputs are what follows the caller's own projections and convolution:
/// <c>beta</c> arrives with its sigmoid already applied, and <c>g</c> is the
/// log-decay itself (≤ 0, e.g. <c>−exp(A_log) · softplus(a + dt_bias)</c>), as
/// <see cref="GatedDeltaKernel.Recurrent"/> takes them. q and k arrive raw: they
/// are normalised and the query scaled here.
/// </para>
/// </summary>
public static class DeltaStepsKernel
{
    /// <summary>
    /// Advances <paramref name="state"/> over <c>q.Rows</c> tokens and returns
    /// their outputs, [tokens, heads · vDim] (head-major).
    /// </summary>
    /// <param name="q">[tokens, keyGroups · kDim], group-major.</param>
    /// <param name="k">[tokens, steps · keyGroups · kDim] in <paramref name="order"/>.</param>
    /// <param name="v">[tokens, steps · heads · vDim] in <paramref name="order"/>.</param>
    /// <param name="g">[tokens, heads]: the log-decay of each value head.</param>
    /// <param name="beta">[tokens, steps · heads] in <paramref name="order"/> (dim 1), sigmoid applied.</param>
    /// <param name="state">Per value head [kDim, vDim], advanced in place; null starts from zero and is discarded.</param>
    /// <param name="decayPerKey">The log-decay is per key channel: <paramref name="g"/> is
    /// [tokens, heads · kDim], head-major, and row k of a head's state is scaled by
    /// <c>exp(g[h, k])</c> before the token's first write.</param>
    public static Tensor2D Recurrent(Tensor2D q, Tensor2D k, Tensor2D v, Tensor2D g, Tensor2D beta,
        int steps, int keyGroups, int heads, int kDim, int vDim, DeltaStepOrder order, LinearAttentionState? state,
        bool decayPerKey = false)
    {
        if (decayPerKey)
        {
            return RecurrentPerKey(q, k, v, g, beta, steps, keyGroups, heads, kDim, vDim, order, state);
        }
        if (steps < 1 || keyGroups < 1 || heads < keyGroups || heads % keyGroups != 0)
        {
            throw new ArgumentException($"{steps} steps, {keyGroups} key groups and {heads} value heads are not a delta-steps geometry");
        }
        int tokens = q.Rows;
        Check(q, tokens, keyGroups * kDim, nameof(q));
        Check(k, tokens, steps * keyGroups * kDim, nameof(k));
        Check(v, tokens, steps * heads * vDim, nameof(v));
        Check(g, tokens, heads, nameof(g));
        Check(beta, tokens, steps * heads, nameof(beta));
        int share = heads / keyGroups;
        int rows = tokens * steps;

        // The one-write rule's rows: `steps` per token, keys repeated to the value heads.
        var vq = new float[rows * heads * kDim];
        var vk = new float[rows * heads * kDim];
        var vv = new float[rows * heads * vDim];
        var vg = new float[rows * heads];
        var vb = new float[rows * heads];
        for (int t = 0; t < tokens; t++)
        {
            for (int s = 0; s < steps; s++)
            {
                int row = t * steps + s;
                for (int h = 0; h < heads; h++)
                {
                    int group = h / share;
                    Array.Copy(k.Data, t * k.Cols + Offset(order, s, group, steps, keyGroups, kDim), vk, (row * heads + h) * kDim, kDim);
                    Array.Copy(v.Data, t * v.Cols + Offset(order, s, h, steps, heads, vDim), vv, (row * heads + h) * vDim, vDim);
                    vb[row * heads + h] = beta.Data[t * beta.Cols + Offset(order, s, h, steps, heads, 1)];
                    if (s == 0)
                    {
                        vg[row * heads + h] = g.Data[t * g.Cols + h];
                    }
                    if (s == steps - 1)
                    {
                        Array.Copy(q.Data, t * q.Cols + group * kDim, vq, (row * heads + h) * kDim, kDim);
                    }
                }
            }
        }

        var all = GatedDeltaKernel.Recurrent(
            new Tensor2D(vq, rows, heads * kDim), new Tensor2D(vk, rows, heads * kDim), new Tensor2D(vv, rows, heads * vDim),
            new Tensor2D(vg, rows, heads), new Tensor2D(vb, rows, heads), heads, kDim, vDim, state);
        if (steps == 1)
        {
            return all;
        }
        int width = heads * vDim;
        var output = new float[tokens * width];
        for (int t = 0; t < tokens; t++)
        {
            Array.Copy(all.Data, (t * steps + steps - 1) * width, output, t * width, width);
        }
        return new Tensor2D(output, tokens, width);
    }

    /// <summary>
    /// The gate-first output norm: <c>y = x · silu(z)</c>, then each run of
    /// <paramref name="group"/> channels RMS-normalised
    /// (<c>y / √(mean(y²) + eps)</c>) and multiplied by <paramref name="weight"/>,
    /// which spans the whole width. (The one-write operator's norm,
    /// <see cref="GatedDeltaKernel.GatedRMSNorm"/>, normalises first and gates after.)
    /// </summary>
    public static Tensor2D GatedGroupNorm(Tensor2D x, Tensor2D z, float[] weight, double eps, int group)
    {
        int width = x.Cols;
        if (z.Rows != x.Rows || z.Cols != width || weight.Length != width || group < 1 || width % group != 0)
        {
            throw new ArgumentException($"a gated group norm of [{x.Rows}, {width}] by a gate [{z.Rows}, {z.Cols}], a weight of {weight.Length} and groups of {group}");
        }
        var output = new float[x.Data.Length];
        var gated = new double[group];
        for (int r = 0; r < x.Rows; r++)
        {
            for (int start = 0; start < width; start += group)
            {
                double sum = 0;
                for (int i = 0; i < group; i++)
                {
                    float zi = z.Data[r * width + start + i];
                    double y = x.Data[r * width + start + i] * (zi / (1.0 + Math.Exp(-zi)));
                    gated[i] = y;
                    sum += y * y;
                }
                double inv = 1.0 / Math.Sqrt(sum / group + eps);
                for (int i = 0; i < group; i++)
                {
                    output[r * width + start + i] = (float)(gated[i] * inv * weight[start + i]);
                }
            }
        }
        return new Tensor2D(output, x.Rows, width);
    }

    /// <summary>The same rule with a log-decay per key channel, which the
    /// one-write kernel does not take: f32 state, each reduction accumulated in
    /// double in increasing key index, as that kernel does.</summary>
    private static Tensor2D RecurrentPerKey(Tensor2D q, Tensor2D k, Tensor2D v, Tensor2D g, Tensor2D beta,
        int steps, int keyGroups, int heads, int kDim, int vDim, DeltaStepOrder order, LinearAttentionState? state)
    {
        if (steps < 1 || keyGroups < 1 || heads < keyGroups || heads % keyGroups != 0)
        {
            throw new ArgumentException($"{steps} steps, {keyGroups} key groups and {heads} value heads are not a delta-steps geometry");
        }
        int tokens = q.Rows, share = heads / keyGroups, width = heads * vDim;
        Check(q, tokens, keyGroups * kDim, nameof(q));
        Check(k, tokens, steps * keyGroups * kDim, nameof(k));
        Check(v, tokens, steps * heads * vDim, nameof(v));
        Check(g, tokens, heads * kDim, nameof(g));
        Check(beta, tokens, steps * heads, nameof(beta));
        var S = state?.S ?? Enumerable.Range(0, heads).Select(_ => new float[kDim, vDim]).ToArray();
        var output = new float[tokens * width];
        double scale = 1.0 / Math.Sqrt(kDim);
        KernelPool.For(heads, h =>
        {
            int group = h / share;
            var s = S[h];
            var key = new float[kDim];
            var acc = new double[vDim];
            for (int t = 0; t < tokens; t++)
            {
                for (int kk = 0; kk < kDim; kk++)
                {
                    double decay = Math.Exp(g.Data[t * g.Cols + h * kDim + kk]);
                    for (int d = 0; d < vDim; d++)
                    {
                        s[kk, d] = (float)(s[kk, d] * decay);
                    }
                }
                for (int step = 0; step < steps; step++)
                {
                    Normalise(k.Data, t * k.Cols + Offset(order, step, group, steps, keyGroups, kDim), kDim, key, 1.0);
                    Array.Clear(acc);
                    for (int kk = 0; kk < kDim; kk++)
                    {
                        for (int d = 0; d < vDim; d++)
                        {
                            acc[d] += s[kk, d] * key[kk];
                        }
                    }
                    float b = beta.Data[t * beta.Cols + Offset(order, step, h, steps, heads, 1)];
                    int vBase = t * v.Cols + Offset(order, step, h, steps, heads, vDim);
                    for (int d = 0; d < vDim; d++)
                    {
                        float delta = (v.Data[vBase + d] - (float)acc[d]) * b;
                        for (int kk = 0; kk < kDim; kk++)
                        {
                            s[kk, d] += key[kk] * delta;
                        }
                    }
                }
                Normalise(q.Data, t * q.Cols + group * kDim, kDim, key, scale);
                Array.Clear(acc);
                for (int kk = 0; kk < kDim; kk++)
                {
                    for (int d = 0; d < vDim; d++)
                    {
                        acc[d] += s[kk, d] * key[kk];
                    }
                }
                for (int d = 0; d < vDim; d++)
                {
                    output[t * width + h * vDim + d] = (float)acc[d];
                }
            }
        });
        return new Tensor2D(output, tokens, width);
    }

    private static void Normalise(float[] data, int offset, int width, float[] target, double scale)
    {
        double sum = 0;
        for (int i = 0; i < width; i++)
        {
            sum += (double)data[offset + i] * data[offset + i];
        }
        double inv = scale / Math.Sqrt(sum + GatedDeltaKernel.QkL2NormEps);
        for (int i = 0; i < width; i++)
        {
            target[i] = (float)(data[offset + i] * inv);
        }
    }

    private static int Offset(DeltaStepOrder order, int step, int head, int steps, int heads, int dim) =>
        order == DeltaStepOrder.StepMajor ? (step * heads + head) * dim : (head * steps + step) * dim;

    private static void Check(Tensor2D t, int rows, int cols, string name)
    {
        if (t.Rows != rows || t.Cols != cols)
        {
            throw new ArgumentException($"{name} is [{t.Rows}, {t.Cols}], expected [{rows}, {cols}]");
        }
    }
}
