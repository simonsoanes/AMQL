namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The LPC and pitch helpers of CELT (celt_lpc.c and pitch.c, float build) that packet loss concealment
/// uses: autocorrelation, Levinson-Durbin, FIR/IIR filters, a 2x downsampler and the pitch search.
/// </summary>
internal static class CeltLpc
{
    public const int LpcOrder = 24;

    /// <summary>_celt_lpc: LPC coefficients from autocorrelation <paramref name="ac"/>[0..p].</summary>
    public static void Lpc(Span<float> lpc, ReadOnlySpan<float> ac, int p)
    {
        float error = ac[0];
        lpc[..p].Clear();
        if (ac[0] != 0)
        {
            for (int i = 0; i < p; i++)
            {
                // Sum up this iteration's reflection coefficient
                float rr = 0;
                for (int j = 0; j < i; j++)
                {
                    rr += lpc[j] * ac[i - j];
                }
                rr += ac[i + 1];
                float r = -(rr / error);
                // Update LPC coefficients and total error
                lpc[i] = r;
                for (int j = 0; j < (i + 1) >> 1; j++)
                {
                    float tmp1 = lpc[j];
                    float tmp2 = lpc[i - 1 - j];
                    lpc[j] = tmp1 + r * tmp2;
                    lpc[i - 1 - j] = tmp2 + r * tmp1;
                }
                error = error - r * r * error;
                // Bail out once we get 30 dB gain
                if (error < .001f * ac[0])
                {
                    break;
                }
            }
        }
    }

    /// <summary>celt_fir; <paramref name="x"/> and <paramref name="y"/> may be the same buffer.</summary>
    public static void Fir(ReadOnlySpan<float> x, ReadOnlySpan<float> num, Span<float> y, int n, int ord, Span<float> mem)
    {
        for (int i = 0; i < n; i++)
        {
            float sum = x[i];
            for (int j = 0; j < ord; j++)
            {
                sum += num[j] * mem[j];
            }
            for (int j = ord - 1; j >= 1; j--)
            {
                mem[j] = mem[j - 1];
            }
            mem[0] = x[i];
            y[i] = sum;
        }
    }

    /// <summary>celt_iir; <paramref name="x"/> and <paramref name="y"/> may be the same buffer.</summary>
    public static void Iir(ReadOnlySpan<float> x, ReadOnlySpan<float> den, Span<float> y, int n, int ord, Span<float> mem)
    {
        for (int i = 0; i < n; i++)
        {
            float sum = x[i];
            for (int j = 0; j < ord; j++)
            {
                sum -= den[j] * mem[j];
            }
            for (int j = ord - 1; j >= 1; j--)
            {
                mem[j] = mem[j - 1];
            }
            mem[0] = sum;
            y[i] = sum;
        }
    }

    /// <summary>_celt_autocorr with an optional symmetric window over the first and last <paramref name="overlap"/> samples.</summary>
    public static void Autocorr(ReadOnlySpan<float> x, Span<float> ac, ReadOnlySpan<float> window, int overlap, int lag, int n)
    {
        float[] xx = new float[n];
        x[..n].CopyTo(xx);
        for (int i = 0; i < overlap; i++)
        {
            xx[i] = x[i] * window[i];
            xx[n - i - 1] = x[n - i - 1] * window[i];
        }
        while (lag >= 0)
        {
            float d = 0;
            for (int i = lag; i < n; i++)
            {
                d += xx[i] * xx[i - lag];
            }
            ac[lag] = d;
            lag--;
        }
        ac[0] += 10;
    }

    /// <summary>pitch_downsample: 2x decimated, whitened sum of the channels.</summary>
    public static void PitchDownsample(float[] mem, ReadOnlySpan<int> chanOffsets, Span<float> xLp, int len, int c)
    {
        Span<float> ac = stackalloc float[5];
        Span<float> lpc = stackalloc float[4];
        Span<float> fmem = stackalloc float[4];
        fmem.Clear();
        float tmp = 1.0f;
        int x0 = chanOffsets[0];
        for (int i = 1; i < len >> 1; i++)
        {
            xLp[i] = .5f * (.5f * (mem[x0 + 2 * i - 1] + mem[x0 + 2 * i + 1]) + mem[x0 + 2 * i]);
        }
        xLp[0] = .5f * (.5f * mem[x0 + 1] + mem[x0]);
        if (c == 2)
        {
            int x1 = chanOffsets[1];
            for (int i = 1; i < len >> 1; i++)
            {
                xLp[i] += .5f * (.5f * (mem[x1 + 2 * i - 1] + mem[x1 + 2 * i + 1]) + mem[x1 + 2 * i]);
            }
            xLp[0] += .5f * (.5f * mem[x1 + 1] + mem[x1]);
        }

        Autocorr(xLp, ac, default, 0, 4, len >> 1);

        // Noise floor -40 dB
        ac[0] *= 1.0001f;
        // Lag windowing
        for (int i = 1; i <= 4; i++)
        {
            ac[i] -= ac[i] * (.008f * i) * (.008f * i);
        }

        Lpc(lpc, ac, 4);
        for (int i = 0; i < 4; i++)
        {
            tmp = .9f * tmp;
            lpc[i] = lpc[i] * tmp;
        }
        Fir(xLp, lpc, xLp, len >> 1, 4, fmem);

        fmem[0] = 0;
        lpc[0] = .8f;
        Fir(xLp, lpc, xLp, len >> 1, 1, fmem);
    }

    private static void FindBestPitch(ReadOnlySpan<float> xcorr, ReadOnlySpan<float> y, int len, int maxPitch, Span<int> bestPitch)
    {
        float syy = 1;
        Span<float> bestNum = [-1, -1];
        Span<float> bestDen = [0, 0];
        bestPitch[0] = 0;
        bestPitch[1] = 1;
        for (int j = 0; j < len; j++)
        {
            syy += y[j] * y[j];
        }
        for (int i = 0; i < maxPitch; i++)
        {
            if (xcorr[i] > 0)
            {
                float xcorr16 = xcorr[i];
                float num = xcorr16 * xcorr16;
                if (num * bestDen[1] > bestNum[1] * syy)
                {
                    if (num * bestDen[0] > bestNum[0] * syy)
                    {
                        bestNum[1] = bestNum[0];
                        bestDen[1] = bestDen[0];
                        bestPitch[1] = bestPitch[0];
                        bestNum[0] = num;
                        bestDen[0] = syy;
                        bestPitch[0] = i;
                    }
                    else
                    {
                        bestNum[1] = num;
                        bestDen[1] = syy;
                        bestPitch[1] = i;
                    }
                }
            }
            syy += y[i + len] * y[i + len] - y[i] * y[i];
            syy = Math.Max(1, syy);
        }
    }

    /// <summary>pitch_search: open-loop pitch of <paramref name="xLp"/> against <paramref name="y"/>, coarse then fine.</summary>
    public static int PitchSearch(ReadOnlySpan<float> xLp, ReadOnlySpan<float> y, int len, int maxPitch)
    {
        Span<int> bestPitch = [0, 0];
        int lag = len + maxPitch;
        float[] xLp4 = new float[len >> 2];
        float[] yLp4 = new float[lag >> 2];
        float[] xcorr = new float[maxPitch >> 1];

        // Downsample by 2 again
        for (int j = 0; j < len >> 2; j++)
        {
            xLp4[j] = xLp[2 * j];
        }
        for (int j = 0; j < lag >> 2; j++)
        {
            yLp4[j] = y[2 * j];
        }

        // Coarse search with 4x decimation
        for (int i = 0; i < maxPitch >> 2; i++)
        {
            float sum = 0;
            for (int j = 0; j < len >> 2; j++)
            {
                sum += xLp4[j] * yLp4[i + j];
            }
            xcorr[i] = Math.Max(-1, sum);
        }
        FindBestPitch(xcorr, yLp4, len >> 2, maxPitch >> 2, bestPitch);

        // Finer search with 2x decimation
        for (int i = 0; i < maxPitch >> 1; i++)
        {
            float sum = 0;
            xcorr[i] = 0;
            if (Math.Abs(i - 2 * bestPitch[0]) > 2 && Math.Abs(i - 2 * bestPitch[1]) > 2)
            {
                continue;
            }
            for (int j = 0; j < len >> 1; j++)
            {
                sum += xLp[j] * y[i + j];
            }
            xcorr[i] = Math.Max(-1, sum);
        }
        FindBestPitch(xcorr, y, len >> 1, maxPitch >> 1, bestPitch);

        // Refine by pseudo-interpolation
        int offset;
        if (bestPitch[0] > 0 && bestPitch[0] < (maxPitch >> 1) - 1)
        {
            float a = xcorr[bestPitch[0] - 1];
            float b = xcorr[bestPitch[0]];
            float c = xcorr[bestPitch[0] + 1];
            if (c - a > .7f * (b - a))
            {
                offset = 1;
            }
            else if (a - c > .7f * (b - c))
            {
                offset = -1;
            }
            else
            {
                offset = 0;
            }
        }
        else
        {
            offset = 0;
        }
        return 2 * bestPitch[0] - offset;
    }
}
