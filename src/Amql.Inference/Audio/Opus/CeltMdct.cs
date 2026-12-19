namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The mixed-radix (2, 3, 4, 5) complex FFT of CELT (kiss_fft, float build). One state per size; the
/// smaller sizes share the twiddles of the largest through <see cref="Shift"/>. Complex values are
/// interleaved (re, im) in float arrays.
/// </summary>
internal sealed class CeltFft
{
    private const int MaxFactors = 8;

    public int NFft { get; }
    public float Scale { get; }
    /// <summary>Stride into the shared twiddles (0 for the base state).</summary>
    public int Shift { get; }
    public short[] Factors { get; } = new short[2 * MaxFactors];
    public short[] BitRev { get; }
    /// <summary>Twiddles of the base size, interleaved (cos, sin) of -2*pi*i/nfft.</summary>
    public float[] Twiddles { get; }

    public CeltFft(int nfft, CeltFft? baseState)
    {
        NFft = nfft;
        Scale = (float)(1.0 / nfft);
        if (baseState != null)
        {
            Twiddles = baseState.Twiddles;
            int shift = 0;
            while (nfft << shift != baseState.NFft && shift < 32)
            {
                shift++;
            }
            if (shift >= 32)
            {
                throw new ArgumentException("FFT size does not divide the base size.");
            }
            Shift = shift;
        }
        else
        {
            Twiddles = new float[2 * nfft];
            const double pi = 3.14159265358979323846264338327;
            for (int i = 0; i < nfft; i++)
            {
                double phase = (-2 * pi / nfft) * i;
                Twiddles[2 * i] = (float)Math.Cos(phase);
                Twiddles[2 * i + 1] = (float)Math.Sin(phase);
            }
            Shift = -1;
        }
        if (!Factor(nfft, Factors))
        {
            throw new ArgumentException("FFT size has a prime factor above 5.");
        }
        BitRev = new short[nfft];
        ComputeBitrev(0, BitRev, 0, 1, 1, Factors, 0);
    }

    private static bool Factor(int n, short[] facbuf)
    {
        int p = 4;
        int k = 0;
        do
        {
            while (n % p != 0)
            {
                p = p switch { 4 => 2, 2 => 3, _ => p + 2 };
                if (p > 32000 || p * p > n)
                {
                    p = n;
                }
            }
            n /= p;
            if (p > 5)
            {
                return false;
            }
            facbuf[k++] = (short)p;
            facbuf[k++] = (short)n;
        }
        while (n > 1);
        return true;
    }

    private static void ComputeBitrev(int fout, short[] f, int fo, int fstride, int inStride, short[] factors, int fi)
    {
        int p = factors[fi];
        int m = factors[fi + 1];
        if (m == 1)
        {
            for (int j = 0; j < p; j++)
            {
                f[fo] = (short)(fout + j);
                fo += fstride * inStride;
            }
        }
        else
        {
            for (int j = 0; j < p; j++)
            {
                ComputeBitrev(fout, f, fo, fstride * p, inStride, factors, fi + 2);
                fo += fstride * inStride;
                fout += m;
            }
        }
    }

    /// <summary>
    /// Forward FFT scaled by 1/nfft (opus_fft, float build). Computed as conj(ifft(conj(x)/nfft)) on the inverse
    /// butterflies: the same transform as the reference's forward butterflies up to rounding.
    /// </summary>
    public void Forward(ReadOnlySpan<float> fin, Span<float> fout)
    {
        Span<float> tmp = stackalloc float[2 * NFft];
        for (int i = 0; i < NFft; i++)
        {
            tmp[2 * i] = fin[2 * i] * Scale;
            tmp[2 * i + 1] = -(fin[2 * i + 1] * Scale);
        }
        Inverse(tmp, fout);
        for (int i = 0; i < NFft; i++)
        {
            fout[2 * i + 1] = -fout[2 * i + 1];
        }
    }

    /// <summary>Unscaled inverse FFT (opus_ifft); <paramref name="fin"/> and <paramref name="fout"/> must differ.</summary>
    public void Inverse(ReadOnlySpan<float> fin, Span<float> fout)
    {
        Span<int> fstride = stackalloc int[MaxFactors + 1];
        int shift = Shift > 0 ? Shift : 0;
        for (int i = 0; i < NFft; i++)
        {
            int d = BitRev[i];
            fout[2 * d] = fin[2 * i];
            fout[2 * d + 1] = fin[2 * i + 1];
        }
        fstride[0] = 1;
        int l = 0;
        int m;
        do
        {
            int p = Factors[2 * l];
            m = Factors[2 * l + 1];
            fstride[l + 1] = fstride[l] * p;
            l++;
        }
        while (m != 1);
        m = Factors[2 * l - 1];
        for (int i = l - 1; i >= 0; i--)
        {
            int m2 = i != 0 ? Factors[2 * i - 1] : 1;
            switch (Factors[2 * i])
            {
                case 2:
                    InvBfly2(fout, fstride[i] << shift, m, fstride[i], m2);
                    break;
                case 4:
                    InvBfly4(fout, fstride[i] << shift, m, fstride[i], m2);
                    break;
                case 3:
                    InvBfly3(fout, fstride[i] << shift, m, fstride[i], m2);
                    break;
                case 5:
                    InvBfly5(fout, fstride[i] << shift, m, fstride[i], m2);
                    break;
            }
            m = m2;
        }
    }

    private void InvBfly2(Span<float> f, int fstride, int m, int n, int mm)
    {
        float[] tw = Twiddles;
        for (int i = 0; i < n; i++)
        {
            int a = 2 * (i * mm);
            int b = a + 2 * m;
            int t1 = 0;
            for (int j = 0; j < m; j++)
            {
                float wr = tw[t1], wi = tw[t1 + 1];
                float tr = f[b] * wr + f[b + 1] * wi;
                float ti = f[b + 1] * wr - f[b] * wi;
                t1 += 2 * fstride;
                f[b] = f[a] - tr;
                f[b + 1] = f[a + 1] - ti;
                f[a] += tr;
                f[a + 1] += ti;
                a += 2;
                b += 2;
            }
        }
    }

    private void InvBfly4(Span<float> f, int fstride, int m, int n, int mm)
    {
        float[] tw = Twiddles;
        int m1 = 2 * m, m2 = 4 * m, m3 = 6 * m;
        for (int i = 0; i < n; i++)
        {
            int o = 2 * (i * mm);
            int t1 = 0, t2 = 0, t3 = 0;
            for (int j = 0; j < m; j++)
            {
                float s0r = f[o + m1] * tw[t1] + f[o + m1 + 1] * tw[t1 + 1];
                float s0i = f[o + m1 + 1] * tw[t1] - f[o + m1] * tw[t1 + 1];
                float s1r = f[o + m2] * tw[t2] + f[o + m2 + 1] * tw[t2 + 1];
                float s1i = f[o + m2 + 1] * tw[t2] - f[o + m2] * tw[t2 + 1];
                float s2r = f[o + m3] * tw[t3] + f[o + m3 + 1] * tw[t3 + 1];
                float s2i = f[o + m3 + 1] * tw[t3] - f[o + m3] * tw[t3 + 1];

                float s5r = f[o] - s1r, s5i = f[o + 1] - s1i;
                f[o] += s1r;
                f[o + 1] += s1i;
                float s3r = s0r + s2r, s3i = s0i + s2i;
                float s4r = s0r - s2r, s4i = s0i - s2i;
                f[o + m2] = f[o] - s3r;
                f[o + m2 + 1] = f[o + 1] - s3i;
                t1 += 2 * fstride;
                t2 += 4 * fstride;
                t3 += 6 * fstride;
                f[o] += s3r;
                f[o + 1] += s3i;

                f[o + m1] = s5r - s4i;
                f[o + m1 + 1] = s5i + s4r;
                f[o + m3] = s5r + s4i;
                f[o + m3 + 1] = s5i - s4r;
                o += 2;
            }
        }
    }

    private void InvBfly3(Span<float> f, int fstride, int m, int n, int mm)
    {
        float[] tw = Twiddles;
        int m1 = 2 * m, m2 = 4 * m;
        float epi3i = tw[2 * (fstride * m) + 1];
        for (int i = 0; i < n; i++)
        {
            int o = 2 * (i * mm);
            int t1 = 0, t2 = 0;
            int k = m;
            do
            {
                float s1r = f[o + m1] * tw[t1] + f[o + m1 + 1] * tw[t1 + 1];
                float s1i = f[o + m1 + 1] * tw[t1] - f[o + m1] * tw[t1 + 1];
                float s2r = f[o + m2] * tw[t2] + f[o + m2 + 1] * tw[t2 + 1];
                float s2i = f[o + m2 + 1] * tw[t2] - f[o + m2] * tw[t2 + 1];

                float s3r = s1r + s2r, s3i = s1i + s2i;
                float s0r = s1r - s2r, s0i = s1i - s2i;
                t1 += 2 * fstride;
                t2 += 4 * fstride;

                f[o + m1] = f[o] - s3r * .5f;
                f[o + m1 + 1] = f[o + 1] - s3i * .5f;

                s0r *= -epi3i;
                s0i *= -epi3i;

                f[o] += s3r;
                f[o + 1] += s3i;

                f[o + m2] = f[o + m1] + s0i;
                f[o + m2 + 1] = f[o + m1 + 1] - s0r;

                f[o + m1] -= s0i;
                f[o + m1 + 1] += s0r;
                o += 2;
            }
            while (--k != 0);
        }
    }

    private void InvBfly5(Span<float> f, int fstride, int m, int n, int mm)
    {
        float[] tw = Twiddles;
        float yar = tw[2 * (fstride * m)], yai = tw[2 * (fstride * m) + 1];
        float ybr = tw[2 * (fstride * 2 * m)], ybi = tw[2 * (fstride * 2 * m) + 1];
        for (int i = 0; i < n; i++)
        {
            int f0 = 2 * (i * mm);
            int f1 = f0 + 2 * m, f2 = f0 + 4 * m, f3 = f0 + 6 * m, f4 = f0 + 8 * m;
            for (int u = 0; u < m; u++)
            {
                float s0r = f[f0], s0i = f[f0 + 1];
                int a1 = 2 * (u * fstride), a2 = 2 * (2 * u * fstride), a3 = 2 * (3 * u * fstride), a4 = 2 * (4 * u * fstride);
                float s1r = f[f1] * tw[a1] + f[f1 + 1] * tw[a1 + 1];
                float s1i = f[f1 + 1] * tw[a1] - f[f1] * tw[a1 + 1];
                float s2r = f[f2] * tw[a2] + f[f2 + 1] * tw[a2 + 1];
                float s2i = f[f2 + 1] * tw[a2] - f[f2] * tw[a2 + 1];
                float s3r = f[f3] * tw[a3] + f[f3 + 1] * tw[a3 + 1];
                float s3i = f[f3 + 1] * tw[a3] - f[f3] * tw[a3 + 1];
                float s4r = f[f4] * tw[a4] + f[f4 + 1] * tw[a4 + 1];
                float s4i = f[f4 + 1] * tw[a4] - f[f4] * tw[a4 + 1];

                float s7r = s1r + s4r, s7i = s1i + s4i;
                float s10r = s1r - s4r, s10i = s1i - s4i;
                float s8r = s2r + s3r, s8i = s2i + s3i;
                float s9r = s2r - s3r, s9i = s2i - s3i;

                f[f0] += s7r + s8r;
                f[f0 + 1] += s7i + s8i;

                float s5r = s0r + s7r * yar + s8r * ybr;
                float s5i = s0i + s7i * yar + s8i * ybr;
                float s6r = -(s10i * yai) - s9i * ybi;
                float s6i = s10r * yai + s9r * ybi;

                f[f1] = s5r - s6r;
                f[f1 + 1] = s5i - s6i;
                f[f4] = s5r + s6r;
                f[f4 + 1] = s5i + s6i;

                float s11r = s0r + s7r * ybr + s8r * yar;
                float s11i = s0i + s7i * ybr + s8i * yar;
                float s12r = s10i * ybi - s9i * yai;
                float s12i = -(s10r * ybi) + s9r * yai;

                f[f2] = s11r + s12r;
                f[f2 + 1] = s11i + s12i;
                f[f3] = s11r - s12r;
                f[f3 + 1] = s11i - s12i;

                f0 += 2; f1 += 2; f2 += 2; f3 += 2; f4 += 2;
            }
        }
    }
}

/// <summary>
/// The MDCT of CELT (mdct.c, float build): an N/4-point complex FFT between pre- and post-rotations,
/// with the windowed TDAC overlap folded in. One lookup serves all four frame sizes through a shift.
/// </summary>
internal sealed class CeltMdct
{
    private const float Pi = 3.141592653f;

    public int N { get; }
    public int MaxShift { get; }
    public CeltFft[] Fft { get; }
    /// <summary>cos(2*pi*i/N) for i in [0, N/4].</summary>
    public float[] Trig { get; }

    public CeltMdct(int n, int maxShift)
    {
        N = n;
        MaxShift = maxShift;
        Fft = new CeltFft[maxShift + 1];
        for (int i = 0; i <= maxShift; i++)
        {
            Fft[i] = new CeltFft(n >> 2 >> i, i == 0 ? null : Fft[0]);
        }
        int n4 = n >> 2;
        Trig = new float[n4 + 1];
        for (int i = 0; i <= n4; i++)
        {
            Trig[i] = (float)Math.Cos(2 * Pi * i / n);
        }
    }

    /// <summary>
    /// clt_mdct_forward: windowed MDCT of <c>N/2 + overlap</c> input samples into <c>N/2</c> coefficients written to
    /// <paramref name="output"/> with <paramref name="stride"/> (sub-frames of short blocks interleave). Unlike the
    /// reference, the input is left untouched.
    /// </summary>
    public void Forward(ReadOnlySpan<float> input, Span<float> output, ReadOnlySpan<float> window, int overlap, int shift, int stride)
    {
        int n = N >> shift;
        int n2 = n >> 1;
        int n4 = n >> 2;
        Span<float> f = stackalloc float[n2];
        Span<float> f2 = stackalloc float[n2];
        float sine = 2 * Pi * .125f / n;
        float[] t = Trig;

        // Consider the input to be composed of four blocks: [a, b, c, d]
        // Window, shuffle, fold
        {
            int xp1 = overlap >> 1;
            int xp2 = n2 - 1 + (overlap >> 1);
            int yp = 0;
            int wp1 = overlap >> 1;
            int wp2 = (overlap >> 1) - 1;
            int i;
            for (i = 0; i < overlap >> 2; i++)
            {
                // Real part arranged as -d-cR, Imag part arranged as -b+aR
                f[yp++] = window[wp2] * input[xp1 + n2] + window[wp1] * input[xp2];
                f[yp++] = window[wp1] * input[xp1] - window[wp2] * input[xp2 - n2];
                xp1 += 2;
                xp2 -= 2;
                wp1 += 2;
                wp2 -= 2;
            }
            wp1 = 0;
            wp2 = overlap - 1;
            for (; i < n4 - (overlap >> 2); i++)
            {
                // Real part arranged as a-bR, Imag part arranged as -c-dR
                f[yp++] = input[xp2];
                f[yp++] = input[xp1];
                xp1 += 2;
                xp2 -= 2;
            }
            for (; i < n4; i++)
            {
                // Real part arranged as a-bR, Imag part arranged as -c-dR
                f[yp++] = -(window[wp1] * input[xp1 - n2]) + window[wp2] * input[xp2];
                f[yp++] = window[wp2] * input[xp1] + window[wp1] * input[xp2 + n2];
                xp1 += 2;
                xp2 -= 2;
                wp1 += 2;
                wp2 -= 2;
            }
        }
        // Pre-rotation
        {
            int yp = 0;
            for (int i = 0; i < n4; i++)
            {
                float re = f[yp];
                float im = f[yp + 1];
                float yr = -(re * t[i << shift]) - im * t[(n4 - i) << shift];
                float yi = -(im * t[i << shift]) + re * t[(n4 - i) << shift];
                // works because the cos is nearly one
                f[yp++] = yr + yi * sine;
                f[yp++] = yi - yr * sine;
            }
        }

        // N/4 complex FFT, down-scales by 4/N
        Fft[shift].Forward(f, f2);

        // Post-rotate
        {
            int fp = 0;
            int yp1 = 0;
            int yp2 = stride * (n2 - 1);
            for (int i = 0; i < n4; i++)
            {
                float yr = f2[fp + 1] * t[(n4 - i) << shift] + f2[fp] * t[i << shift];
                float yi = f2[fp] * t[(n4 - i) << shift] - f2[fp + 1] * t[i << shift];
                // works because the cos is nearly one
                output[yp1] = yr - yi * sine;
                output[yp2] = yi + yr * sine;
                fp += 2;
                yp1 += 2 * stride;
                yp2 -= 2 * stride;
            }
        }
    }

    /// <summary>
    /// clt_mdct_backward: inverse MDCT of the <c>N/2</c> coefficients at <paramref name="input"/> (read with
    /// <paramref name="stride"/>), windowed, overlap-added into <paramref name="output"/>. The first
    /// <paramref name="overlap"/> output samples are accumulated, the rest written; <c>N/2 + overlap</c> in all.
    /// </summary>
    public void Backward(ReadOnlySpan<float> input, Span<float> output, ReadOnlySpan<float> window, int overlap, int shift, int stride)
    {
        int n = N >> shift;
        int n2 = n >> 1;
        int n4 = n >> 2;
        Span<float> f = stackalloc float[n2];
        Span<float> f2 = stackalloc float[n2];
        float sine = 2 * Pi * .125f / n;
        float[] t = Trig;

        // Pre-rotate
        {
            int xp1 = 0;
            int xp2 = stride * (n2 - 1);
            int yp = 0;
            for (int i = 0; i < n4; i++)
            {
                float yr = -(input[xp2] * t[i << shift]) + input[xp1] * t[(n4 - i) << shift];
                float yi = -(input[xp2] * t[(n4 - i) << shift]) - input[xp1] * t[i << shift];
                f2[yp++] = yr - yi * sine;
                f2[yp++] = yi + yr * sine;
                xp1 += 2 * stride;
                xp2 -= 2 * stride;
            }
        }

        Fft[shift].Inverse(f2, f);

        // Post-rotate
        {
            int fp = 0;
            for (int i = 0; i < n4; i++)
            {
                float re = f[fp];
                float im = f[fp + 1];
                float yr = re * t[i << shift] - im * t[(n4 - i) << shift];
                float yi = im * t[i << shift] + re * t[(n4 - i) << shift];
                f[fp++] = yr - yi * sine;
                f[fp++] = yi + yr * sine;
            }
        }

        // De-shuffle the components for the middle of the window only
        {
            int fp1 = 0;
            int fp2 = n2 - 1;
            int yp = 0;
            for (int i = 0; i < n4; i++)
            {
                f2[yp++] = -f[fp1];
                f2[yp++] = f[fp2];
                fp1 += 2;
                fp2 -= 2;
            }
        }

        // The reference moves the output pointer back by (N2-overlap)/2; all writes land at or after the
        // original start, so work with indices relative to the moved pointer.
        int o = -((n2 - overlap) >> 1);
        // Mirror on both sides for TDAC
        {
            int fp1 = n4 - 1;
            int xp1 = o + n2 - 1;
            int yp1 = o + n4 - overlap / 2;
            int wp1 = 0;
            int wp2 = overlap - 1;
            int i = 0;
            for (; i < n4 - overlap / 2; i++)
            {
                output[xp1] = f2[fp1];
                xp1--;
                fp1--;
            }
            for (; i < n4; i++)
            {
                float x1 = f2[fp1--];
                output[yp1++] += -(window[wp1] * x1);
                output[xp1--] += window[wp2] * x1;
                wp1++;
                wp2--;
            }
        }
        {
            int fp2 = n4;
            int xp2 = o + n2;
            int yp2 = o + n - 1 - (n4 - overlap / 2);
            int wp1 = 0;
            int wp2 = overlap - 1;
            int i = 0;
            for (; i < n4 - overlap / 2; i++)
            {
                output[xp2] = f2[fp2];
                xp2++;
                fp2++;
            }
            for (; i < n4; i++)
            {
                float x2 = f2[fp2++];
                output[yp2--] = window[wp1] * x2;
                output[xp2++] = window[wp2] * x2;
                wp1++;
                wp2--;
            }
        }
    }
}
