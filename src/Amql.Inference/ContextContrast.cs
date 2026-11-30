namespace Amql.Inference;

/// <summary>What one contrasted step did: how many tokens stayed plausible, and the top token
/// before and after the contrast (they differ where the context changed the choice).</summary>
public readonly record struct ContrastStep(int Plausible, int TopWith, int TopContrasted)
{
    public bool Changed => TopWith != TopContrasted;
}

/// <summary>
/// Contrastive context decoding: the same reply is run on two prompts, one with the context the
/// reply should follow (a file, a tool result, a document) and one without it, and the next-token
/// logits are sharpened towards what the context adds:
/// <code>
///     out = (1 + a) * with - a * without     for tokens plausible under with
///     out = -inf                             for the rest
/// </code>
/// A token the context makes more likely than the model would say anyway is boosted; one it would
/// have said without the context is damped. The plausibility restriction keeps only tokens whose
/// probability under <c>with</c> is at least <c>plausibility</c> times its top token's, so the
/// subtraction cannot promote a token that is unlikely in its own right (an improbable token that
/// is even less probable without the context has a large difference, and nothing else to say for it).
/// Raw logits serve as well as log-probabilities: each row's normaliser is one constant across the
/// vocabulary, which the softmax after this removes.
/// </summary>
public static class ContextContrast
{
    /// <summary>
    /// Combines one step's logits into <paramref name="output"/>. With <paramref name="allowed"/>
    /// (a grammar's mask; empty: every token), tokens outside it are -inf, and plausibility is
    /// measured against the best allowed token, so a mask that leaves anything leaves something
    /// here. <paramref name="alpha"/> 0 is the identity on the allowed tokens (no restriction
    /// either). A token whose <c>without</c> logit is not finite keeps its <c>with</c> logit: there
    /// is nothing to contrast it with.
    /// </summary>
    public static ContrastStep Combine(ReadOnlySpan<float> with, ReadOnlySpan<float> without, float alpha, float plausibility,
        Span<float> output, ReadOnlySpan<bool> allowed = default)
    {
        int n = with.Length;
        if (without.Length != n || output.Length < n)
        {
            throw new ArgumentException($"logits of {n}, {without.Length} and {output.Length} entries do not line up");
        }
        if (!allowed.IsEmpty && allowed.Length != n)
        {
            throw new ArgumentException($"a mask of {allowed.Length} entries for {n} logits");
        }
        if (alpha < 0 || float.IsNaN(alpha))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), "the contrast's strength is 0 or more");
        }
        bool masked = !allowed.IsEmpty;

        // The best allowed token under with.
        int topWith = -1;
        float max = float.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            if ((!masked || allowed[i]) && with[i] > max)
            {
                max = with[i];
                topWith = i;
            }
        }
        if (topWith < 0)
        {
            output[..n].Fill(float.NegativeInfinity);
            return new ContrastStep(0, -1, -1);
        }

        if (alpha == 0)
        {
            for (int i = 0; i < n; i++)
            {
                output[i] = !masked || allowed[i] ? with[i] : float.NegativeInfinity;
            }
            return new ContrastStep(Count(output[..n]), topWith, topWith);
        }

        // p_i >= b * p_max  <=>  with_i >= max + ln b
        float floor = plausibility <= 0 ? float.NegativeInfinity : max + MathF.Log(Math.Min(plausibility, 1f));
        float keep = 1 + alpha;
        int plausible = 0, top = -1;
        float best = float.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            float w = with[i];
            if ((masked && !allowed[i]) || !(w >= floor) || float.IsNegativeInfinity(w))
            {
                output[i] = float.NegativeInfinity;
                continue;
            }
            float wo = without[i];
            float v = float.IsFinite(wo) ? keep * w - alpha * wo : w;
            output[i] = v;
            plausible++;
            if (v > best || top < 0)
            {
                best = v;
                top = i;
            }
        }
        return new ContrastStep(plausible, topWith, top);
    }

    private static int Count(ReadOnlySpan<float> row)
    {
        int c = 0;
        foreach (float v in row)
        {
            if (!float.IsNegativeInfinity(v))
            {
                c++;
            }
        }
        return c;
    }
}
