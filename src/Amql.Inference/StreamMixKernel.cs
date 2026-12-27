namespace Amql.Inference;

/// <summary>
/// The arithmetic of a residual carried as S streams of hidden width: reading
/// the streams into one state, writing a branch's output back, and the
/// coefficients of a doubly-stochastic site. Stateless, and it knows no model.
/// </summary>
public static class StreamMixKernel
{
    /// <summary><c>output[r] = Σ_s read[r, s] · x[r, s]</c>, <paramref name="read"/> [rows, S].</summary>
    public static void Read(ReadOnlySpan<float> x, int rows, int streams, int hidden, ReadOnlySpan<float> read, Span<float> output)
    {
        for (int r = 0; r < rows; r++)
        {
            var target = output.Slice(r * hidden, hidden);
            target.Clear();
            for (int s = 0; s < streams; s++)
            {
                float c = read[r * streams + s];
                var source = x.Slice((r * streams + s) * hidden, hidden);
                for (int i = 0; i < hidden; i++)
                {
                    target[i] += c * source[i];
                }
            }
        }
    }

    /// <summary><c>y[r, k] = write[r, k] · branch[r] + Σ_j mix[r, j, k] · x[r, j]</c>,
    /// <paramref name="write"/> [rows, S], <paramref name="mix"/> [rows, S, S].
    /// <paramref name="y"/> must not alias <paramref name="x"/>.</summary>
    public static void Write(ReadOnlySpan<float> branch, ReadOnlySpan<float> x, int rows, int streams, int hidden,
        ReadOnlySpan<float> write, ReadOnlySpan<float> mix, Span<float> y)
    {
        for (int r = 0; r < rows; r++)
        {
            var b = branch.Slice(r * hidden, hidden);
            for (int k = 0; k < streams; k++)
            {
                var target = y.Slice((r * streams + k) * hidden, hidden);
                float w = write[r * streams + k];
                for (int i = 0; i < hidden; i++)
                {
                    target[i] = w * b[i];
                }
                for (int j = 0; j < streams; j++)
                {
                    float c = mix[(r * streams + j) * streams + k];
                    var source = x.Slice((r * streams + j) * hidden, hidden);
                    for (int i = 0; i < hidden; i++)
                    {
                        target[i] += c * source[i];
                    }
                }
            }
        }
    }

    /// <summary>
    /// One row's coefficients of a doubly-stochastic site. <paramref name="projected"/>
    /// is P · flat(x), [(2 + S)·S]; <paramref name="x"/> the row's streams
    /// (for the statistic <c>rsqrt(mean(x²) + normEps)</c> that scales it).
    /// <code>
    /// read[s]   = sigmoid(m[s]·scale[0] + base[s]) + eps
    /// write[s]  = 2·sigmoid(m[S + s]·scale[1] + base[S + s])
    /// mix[j, k] = softmax_k(m[2S + jS + k]·scale[2] + base[…]) + eps, then its columns
    ///             and (iterations − 1) × (rows, columns) divided by their sum + eps
    /// </code>
    /// </summary>
    public static void Coefficients(ReadOnlySpan<float> x, ReadOnlySpan<float> projected, ReadOnlySpan<float> @base,
        ReadOnlySpan<float> scale, int streams, double normEps, int iterations, float eps,
        Span<float> read, Span<float> write, Span<float> mix)
    {
        int s = streams;
        double squares = 0;
        for (int i = 0; i < x.Length; i++)
        {
            squares += (double)x[i] * x[i];
        }
        float r = (float)(1.0 / Math.Sqrt(squares / x.Length + normEps));
        for (int j = 0; j < s; j++)
        {
            read[j] = Sigmoid(projected[j] * r * scale[0] + @base[j]) + eps;
            write[j] = 2f * Sigmoid(projected[s + j] * r * scale[1] + @base[s + j]);
        }
        for (int j = 0; j < s; j++)
        {
            var row = mix.Slice(j * s, s);
            float max = float.NegativeInfinity;
            for (int k = 0; k < s; k++)
            {
                row[k] = projected[2 * s + j * s + k] * r * scale[2] + @base[2 * s + j * s + k];
                max = MathF.Max(max, row[k]);
            }
            float sum = 0f;
            for (int k = 0; k < s; k++)
            {
                row[k] = MathF.Exp(row[k] - max);
                sum += row[k];
            }
            for (int k = 0; k < s; k++)
            {
                row[k] = row[k] / sum + eps;
            }
        }
        Columns(mix, s, eps);
        for (int it = 1; it < iterations; it++)
        {
            for (int j = 0; j < s; j++)
            {
                float sum = 0f;
                for (int k = 0; k < s; k++)
                {
                    sum += mix[j * s + k];
                }
                for (int k = 0; k < s; k++)
                {
                    mix[j * s + k] /= sum + eps;
                }
            }
            Columns(mix, s, eps);
        }
    }

    private static void Columns(Span<float> mix, int s, float eps)
    {
        for (int k = 0; k < s; k++)
        {
            float sum = 0f;
            for (int j = 0; j < s; j++)
            {
                sum += mix[j * s + k];
            }
            for (int j = 0; j < s; j++)
            {
                mix[j * s + k] /= sum + eps;
            }
        }
    }

    private static float Sigmoid(float v) => 1f / (1f + MathF.Exp(-v));
}
