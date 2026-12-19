namespace Amql.Inference.Audio.Opus;

/// <summary>
/// Pyramid vector quantisation (vq.c and cwrs.c, float build; RFC 6716 sections 4.3.4.2 to 4.3.4.4):
/// the combinatorial index of a pulse vector, spreading rotations and renormalisation.
/// </summary>
internal static class CeltVq
{
    public const int SpreadNone = 0;
    public const int SpreadLight = 1;
    public const int SpreadNormal = 2;
    public const int SpreadAggressive = 3;

    private static readonly int[] SpreadFactor = [15, 10, 5];

    /// <summary>The next row/column of u[i][j] = u[i-1][j] + u[i][j-1] + u[i-1][j-1]; <paramref name="ui0"/> is the base case.</summary>
    private static void UNext(Span<uint> ui, int len, uint ui0)
    {
        int j = 1;
        do
        {
            uint ui1 = ui[j] + ui[j - 1] + ui0;
            ui[j - 1] = ui0;
            ui0 = ui1;
        }
        while (++j < len);
        ui[j - 1] = ui0;
    }

    /// <summary>The previous row/column of the same recurrence.</summary>
    private static void UPrev(Span<uint> ui, int n, uint ui0)
    {
        int j = 1;
        do
        {
            uint ui1 = ui[j] - ui[j - 1] - ui0;
            ui[j - 1] = ui0;
            ui0 = ui1;
        }
        while (++j < n);
        ui[j - 1] = ui0;
    }

    /// <summary>V(n, k), with u[i] = U(n, i) for i in [0, k+1] on exit (ncwrs_urow, n >= 2, k >= 1).</summary>
    public static uint NcwrsURow(int n, int k, Span<uint> u)
    {
        int len = k + 2;
        u[0] = 0;
        u[1] = 1;
        for (int i = 2; i < len; i++)
        {
            u[i] = (uint)((i << 1) - 1);
        }
        for (int i = 2; i < n; i++)
        {
            UNext(u[1..], k + 1, 1);
        }
        return u[k] + u[k + 1];
    }

    /// <summary>The <paramref name="i"/>'th combination of <paramref name="k"/> signed pulses in <paramref name="n"/> dimensions (cwrsi).</summary>
    private static void Cwrsi(int n, int k, uint i, Span<int> y, Span<uint> u)
    {
        int j = 0;
        do
        {
            uint p = u[k + 1];
            int s = i >= p ? -1 : 0;
            i -= p & (uint)s;
            int yj = k;
            p = u[k];
            while (p > i)
            {
                p = u[--k];
            }
            i -= p;
            yj -= k;
            y[j] = (yj + s) ^ s;
            UPrev(u, k + 2, 0);
        }
        while (++j < n);
    }

    public static void DecodePulses(Span<int> y, int n, int k, RangeDecoder dec)
    {
        Span<uint> u = stackalloc uint[k + 2];
        uint nc = NcwrsURow(n, k, u);
        Cwrsi(n, k, dec.UInt(nc), y, u);
    }

    private static void ExpRotation1(Span<float> x, int len, int stride, float c, float s)
    {
        int p = 0;
        for (int i = 0; i < len - stride; i++)
        {
            float x1 = x[p];
            float x2 = x[p + stride];
            x[p + stride] = c * x2 + s * x1;
            x[p++] = c * x1 - s * x2;
        }
        p = len - 2 * stride - 1;
        for (int i = len - 2 * stride - 1; i >= 0; i--)
        {
            float x1 = x[p];
            float x2 = x[p + stride];
            x[p + stride] = c * x2 + s * x1;
            x[p--] = c * x1 - s * x2;
        }
    }

    public static void ExpRotation(Span<float> x, int len, int dir, int stride, int k, int spread)
    {
        if (2 * k >= len || spread == SpreadNone)
        {
            return;
        }
        int factor = SpreadFactor[spread - 1];
        float gain = (float)len / (len + factor * k);
        float theta = .5f * (gain * gain);
        float c = (float)Math.Cos(.5f * 3.141592653f * theta);
        float s = (float)Math.Cos(.5f * 3.141592653f * (1.0f - theta));

        int stride2 = 0;
        if (len >= 8 * stride)
        {
            stride2 = 1;
            // This is just a simple (equivalent) way of computing sqrt(len/stride) with rounding.
            while ((stride2 * stride2 + stride2) * stride + (stride >> 2) < len)
            {
                stride2++;
            }
        }
        len /= stride;
        for (int i = 0; i < stride; i++)
        {
            Span<float> xi = x.Slice(i * len, len);
            if (dir < 0)
            {
                if (stride2 != 0)
                {
                    ExpRotation1(xi, len, stride2, s, c);
                }
                ExpRotation1(xi, len, 1, c, s);
            }
            else
            {
                ExpRotation1(xi, len, 1, c, -s);
                if (stride2 != 0)
                {
                    ExpRotation1(xi, len, stride2, s, -c);
                }
            }
        }
    }

    private static uint ExtractCollapseMask(ReadOnlySpan<int> iy, int n, int b)
    {
        if (b <= 1)
        {
            return 1;
        }
        int n0 = n / b;
        uint mask = 0;
        for (int i = 0; i < b; i++)
        {
            for (int j = 0; j < n0; j++)
            {
                if (iy[i * n0 + j] != 0)
                {
                    mask |= 1u << i;
                }
            }
        }
        return mask;
    }

    /// <summary>alg_unquant: decodes K pulses into a unit vector scaled by <paramref name="gain"/>; returns the collapse mask.</summary>
    public static uint AlgUnquant(Span<float> x, int n, int k, int spread, int b, RangeDecoder dec, float gain)
    {
        Span<int> iy = stackalloc int[n];
        DecodePulses(iy, n, k, dec);
        float ryy = 0;
        for (int i = 0; i < n; i++)
        {
            ryy += (float)iy[i] * iy[i];
        }
        // normalise_residual
        float g = 1.0f / MathF.Sqrt(ryy) * gain;
        for (int i = 0; i < n; i++)
        {
            x[i] = g * iy[i];
        }
        ExpRotation(x, n, -1, b, k, spread);
        return ExtractCollapseMask(iy, n, b);
    }

    /// <summary>The index of pulse vector <paramref name="y"/> (sum of magnitudes <paramref name="k"/>) and V(n, k) (icwrs).</summary>
    private static uint Icwrs(int n, int k, out uint nc, ReadOnlySpan<int> y, Span<uint> u)
    {
        u[0] = 0;
        for (int kk = 1; kk <= k + 1; kk++)
        {
            u[kk] = (uint)((kk << 1) - 1);
        }
        // icwrs1
        int kc = Math.Abs(y[n - 1]);
        uint i = y[n - 1] < 0 ? 1u : 0u;
        int j = n - 2;
        i += u[kc];
        kc += Math.Abs(y[j]);
        if (y[j] < 0)
        {
            i += u[kc + 1];
        }
        while (j-- > 0)
        {
            UNext(u, k + 2, 0);
            i += u[kc];
            kc += Math.Abs(y[j]);
            if (y[j] < 0)
            {
                i += u[kc + 1];
            }
        }
        nc = u[kc] + u[kc + 1];
        return i;
    }

    public static void EncodePulses(ReadOnlySpan<int> y, int n, int k, RangeEncoder enc)
    {
        Span<uint> u = stackalloc uint[k + 2];
        uint i = Icwrs(n, k, out uint nc, y, u);
        enc.UInt(i, nc);
    }

    /// <summary>
    /// alg_quant: spreads, then searches the K-pulse vector closest in angle to <paramref name="x"/> (projection
    /// pre-search, then greedy pulse placement) and codes its index. <paramref name="x"/> is left rotated (no resynthesis).
    /// Returns the collapse mask.
    /// </summary>
    public static uint AlgQuant(Span<float> x, int n, int k, int spread, int b, RangeEncoder enc)
    {
        Span<float> y = stackalloc float[n];
        Span<int> iy = stackalloc int[n];
        Span<float> signx = stackalloc float[n];

        ExpRotation(x, n, 1, b, k, spread);

        // Get rid of the sign
        float sum = 0;
        for (int j = 0; j < n; j++)
        {
            if (x[j] > 0)
            {
                signx[j] = 1;
            }
            else
            {
                signx[j] = -1;
                x[j] = -x[j];
            }
            iy[j] = 0;
            y[j] = 0;
        }

        float xy = 0, yy = 0;
        int pulsesLeft = k;

        // Do a pre-search by projecting on the pyramid
        if (k > (n >> 1))
        {
            for (int j = 0; j < n; j++)
            {
                sum += x[j];
            }
            // If X is too small, just replace it with a pulse at 0. Prevents infinities and NaNs from causing too
            // many pulses to be allocated. 64 is an approximation of infinity here.
            if (!(sum > 1e-15f && sum < 64))
            {
                x[0] = 1.0f;
                for (int j = 1; j < n; j++)
                {
                    x[j] = 0;
                }
                sum = 1.0f;
            }
            float rcp = (k - 1) * (1.0f / sum);
            for (int j = 0; j < n; j++)
            {
                iy[j] = (int)MathF.Floor(rcp * x[j]);
                y[j] = iy[j];
                yy += y[j] * y[j];
                xy += x[j] * y[j];
                y[j] *= 2;
                pulsesLeft -= iy[j];
            }
        }

        // This should never happen, but just in case it does (e.g. on silence) we fill the first bin with pulses.
        if (pulsesLeft > n + 3)
        {
            float tmp = pulsesLeft;
            yy += tmp * tmp;
            yy += tmp * y[0];
            iy[0] += pulsesLeft;
            pulsesLeft = 0;
        }

        float s = 1;
        for (int i = 0; i < pulsesLeft; i++)
        {
            int bestId = 0;
            float bestNum = -1e15f;
            float bestDen = 0;
            // The squared magnitude term gets added anyway, so we might as well add it outside the loop
            yy += 1;
            for (int j = 0; j < n; j++)
            {
                // Temporary sums of the new pulse(s)
                float rxy = xy + x[j];
                // We're multiplying y[j] by two so we don't have to do it here
                float ryy = yy + y[j];
                // Approximate score: we maximise Rxy/sqrt(Ryy) (Rxy is positive because the sign is pre-computed)
                rxy = rxy * rxy;
                if (bestDen * rxy > ryy * bestNum)
                {
                    bestDen = ryy;
                    bestNum = rxy;
                    bestId = j;
                }
            }
            // Updating the sums of the new pulse(s)
            xy += x[bestId];
            yy += y[bestId];
            // Only now that we've made the final choice, update y/iy
            y[bestId] += 2 * s;
            iy[bestId]++;
        }

        // Put the original sign back
        for (int j = 0; j < n; j++)
        {
            x[j] = signx[j] * x[j];
            if (signx[j] < 0)
            {
                iy[j] = -iy[j];
            }
        }
        EncodePulses(iy, n, k, enc);
        return ExtractCollapseMask(iy, n, b);
    }

    public static void RenormaliseVector(Span<float> x, int n, float gain)
    {
        float e = 1e-15f;
        for (int i = 0; i < n; i++)
        {
            e += x[i] * x[i];
        }
        float g = 1.0f / MathF.Sqrt(e) * gain;
        for (int i = 0; i < n; i++)
        {
            x[i] = g * x[i];
        }
    }
}
