namespace Amql.Inference.Audio.Opus;

/// <summary>
/// Band shape encoding (bands.c encode paths, float build, without resynthesis as the reference encoder is
/// built): theta/stereo decisions, time-frequency changes and PVQ per band. The encoder does not track the
/// decoder's folding, which never changes the bits it writes.
/// </summary>
internal sealed class CeltBandEncoder
{
    private readonly CeltMode _m;
    private readonly RangeEncoder _enc;
    private readonly int _spread;
    private readonly int _intensity;
    private readonly float[] _bandE;
    private int _remainingBits;

    private CeltBandEncoder(CeltMode m, RangeEncoder enc, int spread, int intensity, float[] bandE)
    {
        _m = m;
        _enc = enc;
        _spread = spread;
        _intensity = intensity;
        _bandE = bandE;
    }

    /// <summary>
    /// quant_all_bands, encoder side. <paramref name="x"/> holds C*N normalised coefficients (the second channel at
    /// <paramref name="n"/>) and is modified. <paramref name="bandE"/> are the band amplitudes (intensity stereo).
    /// </summary>
    public static void QuantAllBands(CeltMode m, int start, int end, float[] x, int n, int c, float[] bandE,
        ReadOnlySpan<int> pulses, int shortBlocks, int spread, int dualStereo, int intensity, ReadOnlySpan<int> tfRes,
        int totalBits, int balance, RangeEncoder enc, int lm, int codedBands)
    {
        short[] eBands = m.EBands;
        int M = 1 << lm;
        int B = shortBlocks != 0 ? M : 1;
        var ctx = new CeltBandEncoder(m, enc, spread, intensity, bandE);

        for (int i = start; i < end; i++)
        {
            Span<float> X = x.AsSpan(M * eBands[i]);
            Span<float> Y = c == 2 ? x.AsSpan(n + M * eBands[i]) : default;
            int N = M * eBands[i + 1] - M * eBands[i];
            int tell = enc.TellFrac();

            // Compute how many bits we want to allocate to this band
            if (i != start)
            {
                balance -= tell;
            }
            ctx._remainingBits = totalBits - tell - 1;
            int b;
            if (i <= codedBands - 1)
            {
                int currBalance = balance / Math.Min(3, codedBands - i);
                b = Math.Max(0, Math.Min(16383, Math.Min(ctx._remainingBits + 1, pulses[i] + currBalance)));
            }
            else
            {
                b = 0;
            }

            int tfChange = tfRes[i];
            if (dualStereo != 0 && i == intensity)
            {
                // Switch off dual stereo to do intensity
                dualStereo = 0;
            }
            if (dualStereo != 0)
            {
                ctx.QuantBand(i, X, default, N, b / 2, B, tfChange, lm, 0);
                ctx.QuantBand(i, Y, default, N, b / 2, B, tfChange, lm, 0);
            }
            else
            {
                ctx.QuantBand(i, X, Y, N, b, B, tfChange, lm, 0);
            }
            balance += pulses[i] + tell;
        }
    }

    /// <summary>quant_band, encoder side (no resynthesis). Empty <paramref name="y"/> means mono.</summary>
    private void QuantBand(int i, Span<float> x, Span<float> y, int n, int b, int B, int tfChange, int lm, int level)
    {
        const int BitRes = CeltRate.BitRes;
        int B0 = B;
        int recombine = 0;
        bool longBlocks = B0 == 1;
        int nB = n / B;

        bool stereo = !y.IsEmpty;
        bool split = stereo;

        // Special case for one sample
        if (n == 1)
        {
            Span<float> xx = x;
            int ch = 0;
            do
            {
                if (_remainingBits >= 1 << BitRes)
                {
                    _enc.Bits(xx[0] < 0 ? 1u : 0u, 1);
                    _remainingBits -= 1 << BitRes;
                    b -= 1 << BitRes;
                }
                xx = y;
            }
            while (++ch < 1 + (stereo ? 1 : 0));
            return;
        }

        if (!stereo && level == 0)
        {
            if (tfChange > 0)
            {
                recombine = tfChange;
            }
            // Band recombining to increase frequency resolution
            for (int k = 0; k < recombine; k++)
            {
                CeltBandDecoder.Haar1(x, n >> k, 1 << k);
            }
            B >>= recombine;
            nB <<= recombine;

            // Increasing the time resolution
            while ((nB & 1) == 0 && tfChange < 0)
            {
                CeltBandDecoder.Haar1(x, nB, B);
                B <<= 1;
                nB >>= 1;
                tfChange++;
            }
            B0 = B;

            // Reorganize the samples in time order instead of frequency order
            if (B0 > 1)
            {
                CeltBandDecoder.DeinterleaveHadamard(x, nB >> recombine, B0 << recombine, longBlocks);
            }
        }

        // If we need 1.5 more bit than we can produce, split the band in two.
        if (!stereo && lm != -1 && n > 2)
        {
            byte[] cacheBits = _m.Cache.Bits;
            int cache = _m.Cache.Index[(lm + 1) * _m.NbEBands + i];
            if (b > cacheBits[cache + cacheBits[cache]] + 12)
            {
                n >>= 1;
                y = x.Slice(n);
                split = true;
                lm -= 1;
                B = (B + 1) >> 1;
            }
        }

        if (split)
        {
            int mbits, sbits, delta;

            // Decide on the resolution to give to the split parameter theta
            int pulseCap = _m.LogN[i] + lm * (1 << BitRes);
            int offset = (pulseCap >> 1) - (stereo && n == 2 ? CeltRate.QThetaOffsetTwoPhase : CeltRate.QThetaOffset);
            int qn = CeltBandDecoder.ComputeQn(n, b, offset, pulseCap, stereo);
            if (stereo && i >= _intensity)
            {
                qn = 1;
            }
            // theta is the atan() of the ratio between the (normalized) side and mid. With just that parameter, we
            // can re-scale both mid and side because we know that they have unit norm and are orthogonal.
            int itheta = StereoItheta(x, y, stereo, n);
            int tell = _enc.TellFrac();
            if (qn != 1)
            {
                itheta = (itheta * qn + 8192) >> 14;

                // Entropy coding of the angle. We use a uniform pdf for the time split, a step for stereo,
                // and a triangular one for the rest.
                if (stereo && n > 2)
                {
                    int p0 = 3;
                    int xv = itheta;
                    int x0 = qn / 2;
                    int ft = p0 * (x0 + 1) + x0;
                    // Use a probability of p0 up to itheta=8192 and then use 1 after
                    _enc.Encode((uint)(xv <= x0 ? p0 * xv : (xv - 1 - x0) + (x0 + 1) * p0),
                        (uint)(xv <= x0 ? p0 * (xv + 1) : (xv - x0) + (x0 + 1) * p0), (uint)ft);
                }
                else if (B0 > 1 || stereo)
                {
                    // Uniform pdf
                    _enc.UInt((uint)itheta, (uint)(qn + 1));
                }
                else
                {
                    // Triangular pdf
                    int ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
                    int fs = itheta <= (qn >> 1) ? itheta + 1 : qn + 1 - itheta;
                    int fl = itheta <= (qn >> 1) ? itheta * (itheta + 1) >> 1
                        : ft - ((qn + 1 - itheta) * (qn + 2 - itheta) >> 1);
                    _enc.Encode((uint)fl, (uint)(fl + fs), (uint)ft);
                }
                itheta = itheta * 16384 / qn;
                if (stereo)
                {
                    if (itheta == 0)
                    {
                        IntensityStereo(x, y, i, n);
                    }
                    else
                    {
                        StereoSplit(x, y, n);
                    }
                }
            }
            else if (stereo)
            {
                bool inv = itheta > 8192;
                if (inv)
                {
                    for (int j = 0; j < n; j++)
                    {
                        y[j] = -y[j];
                    }
                }
                IntensityStereo(x, y, i, n);
                if (b > 2 << BitRes && _remainingBits > 2 << BitRes)
                {
                    _enc.BitLogp(inv, 2);
                }
                itheta = 0;
            }
            int qalloc = _enc.TellFrac() - tell;
            b -= qalloc;

            if (itheta == 0)
            {
                delta = -16384;
            }
            else if (itheta == 16384)
            {
                delta = 16384;
            }
            else
            {
                int imid = CeltMath.BitexactCos(itheta);
                int iside = CeltMath.BitexactCos(16384 - itheta);
                // This is the mid vs side allocation that minimizes squared error in that band.
                delta = CeltMath.FracMul16((n - 1) << 7, CeltMath.BitexactLog2Tan(iside, imid));
            }

            // This is a special case for N=2 that only works for stereo and takes advantage of the fact
            // that mid and side are orthogonal to encode the side with just one bit.
            if (n == 2 && stereo)
            {
                mbits = b;
                sbits = 0;
                // Only need one bit for the side
                if (itheta != 0 && itheta != 16384)
                {
                    sbits = 1 << BitRes;
                }
                mbits -= sbits;
                bool c = itheta > 8192;
                _remainingBits -= qalloc + sbits;

                Span<float> x2 = c ? y : x;
                Span<float> y2 = c ? x : y;
                if (sbits != 0)
                {
                    // Here we only need to encode a sign for the side
                    bool sign = x2[0] * y2[1] - x2[1] * y2[0] < 0;
                    _enc.Bits(sign ? 1u : 0u, 1);
                }
                QuantBand(i, x2, default, n, mbits, B, tfChange, lm, level);
            }
            else
            {
                // "Normal" split code
                // Give more bits to low-energy MDCTs than they would otherwise deserve
                if (B0 > 1 && !stereo && (itheta & 0x3fff) != 0)
                {
                    if (itheta > 8192)
                    {
                        // Rough approximation for pre-echo masking
                        delta -= delta >> (4 - lm);
                    }
                    else
                    {
                        // Corresponds to a forward-masking slope of 1.5 dB per 10 ms
                        delta = Math.Min(0, delta + (n << BitRes >> (5 - lm)));
                    }
                }
                mbits = Math.Max(0, Math.Min(b, (b - delta) / 2));
                sbits = b - mbits;
                _remainingBits -= qalloc;

                int nextLevel = stereo ? 0 : level + 1;
                int rebalance = _remainingBits;
                if (mbits >= sbits)
                {
                    QuantBand(i, x, default, n, mbits, B, tfChange, lm, nextLevel);
                    rebalance = mbits - (rebalance - _remainingBits);
                    if (rebalance > 3 << BitRes && itheta != 0)
                    {
                        sbits += rebalance - (3 << BitRes);
                    }
                    QuantBand(i, y, default, n, sbits, B, tfChange, lm, nextLevel);
                }
                else
                {
                    QuantBand(i, y, default, n, sbits, B, tfChange, lm, nextLevel);
                    rebalance = sbits - (rebalance - _remainingBits);
                    if (rebalance > 3 << BitRes && itheta != 16384)
                    {
                        mbits += rebalance - (3 << BitRes);
                    }
                    QuantBand(i, x, default, n, mbits, B, tfChange, lm, nextLevel);
                }
            }
        }
        else
        {
            // This is the basic no-split case
            int q = CeltRate.Bits2Pulses(_m, i, lm, b);
            int currBits = CeltRate.Pulses2Bits(_m, i, lm, q);
            _remainingBits -= currBits;

            // Ensures we can never bust the budget
            while (_remainingBits < 0 && q > 0)
            {
                _remainingBits += currBits;
                q--;
                currBits = CeltRate.Pulses2Bits(_m, i, lm, q);
                _remainingBits -= currBits;
            }

            if (q != 0)
            {
                CeltVq.AlgQuant(x, n, CeltRate.GetPulses(q), _spread, B, _enc);
            }
        }
    }

    /// <summary>stereo_itheta (float): the angle between mid and side (or X and Y) in Q14 of a quarter turn.</summary>
    private static int StereoItheta(ReadOnlySpan<float> x, ReadOnlySpan<float> y, bool stereo, int n)
    {
        float emid = 1e-15f, eside = 1e-15f;
        if (stereo)
        {
            for (int i = 0; i < n; i++)
            {
                float m = x[i] + y[i];
                float s = x[i] - y[i];
                emid += m * m;
                eside += s * s;
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                emid += x[i] * x[i];
                eside += y[i] * y[i];
            }
        }
        float mid = MathF.Sqrt(emid);
        float side = MathF.Sqrt(eside);
        return (int)Math.Floor(.5f + 16384 * 0.63662f * Math.Atan2(side, mid));
    }

    private void IntensityStereo(Span<float> x, ReadOnlySpan<float> y, int bandId, int n)
    {
        float left = _bandE[bandId];
        float right = _bandE[bandId + _m.NbEBands];
        float norm = 1e-15f + MathF.Sqrt(1e-15f + left * left + right * right);
        float a1 = left / norm;
        float a2 = right / norm;
        for (int j = 0; j < n; j++)
        {
            x[j] = a1 * x[j] + a2 * y[j];
            // Side is not encoded, no need to calculate
        }
    }

    private static void StereoSplit(Span<float> x, Span<float> y, int n)
    {
        for (int j = 0; j < n; j++)
        {
            float l = .70710678f * x[j];
            float r = .70710678f * y[j];
            x[j] = l + r;
            y[j] = r - l;
        }
    }

    /// <summary>spreading_decision without the tapset update (no pitch pre-filter): how much to spread the pulses.</summary>
    public static int SpreadingDecision(CeltMode m, ReadOnlySpan<float> x, ref int average, int lastDecision, int end, int c, int M)
    {
        short[] eBands = m.EBands;
        int sum = 0, nbBands = 0;
        int n0 = M * m.ShortMdctSize;

        if (M * (eBands[end] - eBands[end - 1]) <= 8)
        {
            return CeltVq.SpreadNone;
        }
        for (int ch = 0; ch < c; ch++)
        {
            for (int i = 0; i < end; i++)
            {
                Span<int> tcount = [0, 0, 0];
                int xo = M * eBands[i] + ch * n0;
                int n = M * (eBands[i + 1] - eBands[i]);
                if (n <= 8)
                {
                    continue;
                }
                // Compute rough CDF of |x[j]|
                for (int j = 0; j < n; j++)
                {
                    float x2N = x[xo + j] * x[xo + j] * n;
                    if (x2N < 0.25f)
                    {
                        tcount[0]++;
                    }
                    if (x2N < 0.0625f)
                    {
                        tcount[1]++;
                    }
                    if (x2N < 0.015625f)
                    {
                        tcount[2]++;
                    }
                }
                int tmp = (2 * tcount[2] >= n ? 1 : 0) + (2 * tcount[1] >= n ? 1 : 0) + (2 * tcount[0] >= n ? 1 : 0);
                sum += tmp * 256;
                nbBands++;
            }
        }
        sum /= nbBands;
        // Recursive averaging
        sum = (sum + average) >> 1;
        average = sum;
        // Hysteresis
        sum = (3 * sum + (((3 - lastDecision) << 7) + 64) + 2) >> 2;
        if (sum < 80)
        {
            return CeltVq.SpreadAggressive;
        }
        if (sum < 256)
        {
            return CeltVq.SpreadNormal;
        }
        if (sum < 384)
        {
            return CeltVq.SpreadLight;
        }
        return CeltVq.SpreadNone;
    }
}
