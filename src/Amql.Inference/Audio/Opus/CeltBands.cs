namespace Amql.Inference.Audio.Opus;

/// <summary>
/// Band shape decoding (bands.c, float build; RFC 6716 section 4.3.4): the recursive band splitting
/// with theta, stereo (mid/side, intensity, dual), time-frequency changes, folding, anti-collapse and
/// the final denormalisation. Includes the RFC 8251 hybrid folding fix (section 9) and the option to
/// skip the intensity phase inversion (section 10).
/// </summary>
internal sealed class CeltBandDecoder
{
    private readonly CeltMode _m;
    private readonly RangeDecoder _dec;
    private readonly int _spread;
    private readonly int _intensity;
    private readonly bool _disableInv;
    private int _remainingBits;
    private uint _seed;

    private CeltBandDecoder(CeltMode m, RangeDecoder dec, int spread, int intensity, bool disableInv, uint seed)
    {
        _m = m;
        _dec = dec;
        _spread = spread;
        _intensity = intensity;
        _disableInv = disableInv;
        _seed = seed;
    }

    /// <summary>
    /// quant_all_bands, decoder side. <paramref name="x"/> holds C*N normalised coefficients (the second channel at
    /// <paramref name="n"/>); <paramref name="seed"/> is the folding noise state (the decoder's rng).
    /// </summary>
    public static void QuantAllBands(CeltMode m, int start, int end, float[] x, int n, int c, Span<byte> collapseMasks,
        ReadOnlySpan<int> pulses, int shortBlocks, int spread, int dualStereo, int intensity, ReadOnlySpan<int> tfRes,
        int totalBits, int balance, RangeDecoder dec, int lm, int codedBands, ref uint seed, bool disableInv)
    {
        short[] eBands = m.EBands;
        int M = 1 << lm;
        int B = shortBlocks != 0 ? M : 1;
        int normLen = M * eBands[m.NbEBands];
        float[] normBuf = new float[c * normLen];
        Span<float> norm = normBuf.AsSpan(0, normLen);
        Span<float> norm2 = c == 2 ? normBuf.AsSpan(normLen, normLen) : default;
        float[] lowbandScratch = new float[M * (eBands[m.NbEBands] - eBands[m.NbEBands - 1])];
        var ctx = new CeltBandDecoder(m, dec, spread, intensity, disableInv, seed);

        int lowbandOffset = 0;
        bool updateLowband = true;
        for (int i = start; i < end; i++)
        {
            int effectiveLowband = -1;
            int tfChange;
            uint xCm, yCm;

            Span<float> X = x.AsSpan(M * eBands[i]);
            Span<float> Y = c == 2 ? x.AsSpan(n + M * eBands[i]) : default;
            int N = M * eBands[i + 1] - M * eBands[i];
            int tell = dec.TellFrac();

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

            if ((M * eBands[i] - N >= M * eBands[start] || i == start + 1) && (updateLowband || lowbandOffset == 0))
            {
                lowbandOffset = i;
            }

            if (i == start + 1)
            {
                // RFC 8251 section 9: duplicate enough of the first band folding data to be able to fold the
                // second band. Copies no data for CELT-only mode.
                int n1 = M * (eBands[start + 1] - eBands[start]);
                int n2 = M * (eBands[start + 2] - eBands[start + 1]);
                int offset = M * eBands[start];
                if (n2 > n1)
                {
                    norm.Slice(offset + 2 * n1 - n2, n2 - n1).CopyTo(norm.Slice(offset + n1));
                    if (c == 2)
                    {
                        norm2.Slice(offset + 2 * n1 - n2, n2 - n1).CopyTo(norm2.Slice(offset + n1));
                    }
                }
            }

            tfChange = tfRes[i];
            if (i >= m.EffEBands)
            {
                X = norm;
                if (c == 2)
                {
                    Y = norm;
                }
            }

            // Get a conservative estimate of the collapse_mask's for the bands we're going to be folding from.
            if (lowbandOffset != 0 && (spread != CeltVq.SpreadAggressive || B > 1 || tfChange < 0))
            {
                // This ensures we never repeat spectral content within one band
                effectiveLowband = Math.Max(M * eBands[start], M * eBands[lowbandOffset] - N);
                int foldStart = lowbandOffset;
                while (M * eBands[--foldStart] > effectiveLowband)
                {
                }
                int foldEnd = lowbandOffset - 1;
                while (++foldEnd < i && M * eBands[foldEnd] < effectiveLowband + N)
                {
                }
                xCm = yCm = 0;
                int foldI = foldStart;
                do
                {
                    xCm |= collapseMasks[foldI * c + 0];
                    yCm |= collapseMasks[foldI * c + c - 1];
                }
                while (++foldI < foldEnd);
            }
            else
            {
                // Otherwise, we'll be using the LCG to fold, so all blocks will (almost always) be non-zero.
                xCm = yCm = (uint)((1 << B) - 1);
            }

            if (dualStereo != 0 && i == intensity)
            {
                // Switch off dual stereo to do intensity
                dualStereo = 0;
                for (int j = M * eBands[start]; j < M * eBands[i]; j++)
                {
                    norm[j] = .5f * (norm[j] + norm2[j]);
                }
            }
            if (dualStereo != 0)
            {
                xCm = ctx.QuantBand(i, X, default, N, b / 2, B, tfChange,
                    effectiveLowband != -1 ? norm.Slice(effectiveLowband) : default, lm,
                    norm.Slice(M * eBands[i]), 0, 1.0f, lowbandScratch, (int)xCm);
                yCm = ctx.QuantBand(i, Y, default, N, b / 2, B, tfChange,
                    effectiveLowband != -1 ? norm2.Slice(effectiveLowband) : default, lm,
                    norm2.Slice(M * eBands[i]), 0, 1.0f, lowbandScratch, (int)yCm);
            }
            else
            {
                xCm = ctx.QuantBand(i, X, Y, N, b, B, tfChange,
                    effectiveLowband != -1 ? norm.Slice(effectiveLowband) : default, lm,
                    norm.Slice(M * eBands[i]), 0, 1.0f, lowbandScratch, (int)(xCm | yCm));
                yCm = xCm;
            }
            collapseMasks[i * c + 0] = (byte)xCm;
            collapseMasks[i * c + c - 1] = (byte)yCm;
            balance += pulses[i] + tell;

            // Update the folding position only as long as we have 1 bit/sample depth
            updateLowband = b > (N << CeltRate.BitRes);
        }
        seed = ctx._seed;
    }

    internal static int ComputeQn(int n, int b, int offset, int pulseCap, bool stereo)
    {
        int n2 = 2 * n - 1;
        if (stereo && n == 2)
        {
            n2--;
        }
        // The upper limit ensures that in a stereo split with itheta==16384, we'll always have enough bits
        // left over to code at least one pulse in the side; otherwise it would collapse, since it doesn't get folded.
        int qb = Math.Min(b - pulseCap - (4 << CeltRate.BitRes), (b + n2 * offset) / n2);
        qb = Math.Min(8 << CeltRate.BitRes, qb);
        int qn;
        if (qb < (1 << CeltRate.BitRes >> 1))
        {
            qn = 1;
        }
        else
        {
            qn = CeltTables.Exp2Table8[qb & 0x7] >> (14 - (qb >> CeltRate.BitRes));
            qn = (qn + 1) >> 1 << 1;
        }
        return qn;
    }

    /// <summary>
    /// quant_band, decoder side: decodes one band (or one half of a split, recursively) into <paramref name="x"/>
    /// (and <paramref name="y"/> for stereo). Empty spans stand for the reference's NULL pointers.
    /// Returns the collapse mask of the decoded blocks.
    /// </summary>
    private uint QuantBand(int i, Span<float> x, Span<float> y, int n, int b, int B, int tfChange, Span<float> lowband,
        int lm, Span<float> lowbandOut, int level, float gain, Span<float> lowbandScratch, int fill)
    {
        int n0 = n;
        int nB = n;
        int B0 = B;
        int timeDivide = 0;
        int recombine = 0;
        bool inv = false;
        float mid = 0, side = 0;
        bool longBlocks = B0 == 1;
        uint cm = 0;
        const int BitRes = CeltRate.BitRes;

        nB /= B;
        int nB0 = nB;

        bool stereo = !y.IsEmpty;
        bool split = stereo;

        // Special case for one sample
        if (n == 1)
        {
            Span<float> xx = x;
            int ch = 0;
            do
            {
                uint sign = 0;
                if (_remainingBits >= 1 << BitRes)
                {
                    sign = _dec.Bits(1);
                    _remainingBits -= 1 << BitRes;
                    b -= 1 << BitRes;
                }
                xx[0] = sign != 0 ? -1.0f : 1.0f;
                xx = y;
            }
            while (++ch < 1 + (stereo ? 1 : 0));
            if (!lowbandOut.IsEmpty)
            {
                lowbandOut[0] = x[0];
            }
            return 1;
        }

        if (!stereo && level == 0)
        {
            if (tfChange > 0)
            {
                recombine = tfChange;
            }
            // Band recombining to increase frequency resolution
            if (!lowband.IsEmpty && (recombine != 0 || ((nB & 1) == 0 && tfChange < 0) || B0 > 1))
            {
                lowband[..n].CopyTo(lowbandScratch);
                lowband = lowbandScratch;
            }

            for (int k = 0; k < recombine; k++)
            {
                if (!lowband.IsEmpty)
                {
                    Haar1(lowband, n >> k, 1 << k);
                }
                fill = CeltTables.BitInterleaveTable[fill & 0xF] | CeltTables.BitInterleaveTable[fill >> 4] << 2;
            }
            B >>= recombine;
            nB <<= recombine;

            // Increasing the time resolution
            while ((nB & 1) == 0 && tfChange < 0)
            {
                if (!lowband.IsEmpty)
                {
                    Haar1(lowband, nB, B);
                }
                fill |= fill << B;
                B <<= 1;
                nB >>= 1;
                timeDivide++;
                tfChange++;
            }
            B0 = B;
            nB0 = nB;

            // Reorganize the samples in time order instead of frequency order
            if (B0 > 1 && !lowband.IsEmpty)
            {
                DeinterleaveHadamard(lowband, nB >> recombine, B0 << recombine, longBlocks);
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
                if (B == 1)
                {
                    fill = (fill & 1) | (fill << 1);
                }
                B = (B + 1) >> 1;
            }
        }

        if (split)
        {
            int itheta = 0;
            int mbits, sbits, delta;

            // Decide on the resolution to give to the split parameter theta
            int pulseCap = _m.LogN[i] + lm * (1 << BitRes);
            int offset = (pulseCap >> 1) - (stereo && n == 2 ? CeltRate.QThetaOffsetTwoPhase : CeltRate.QThetaOffset);
            int qn = ComputeQn(n, b, offset, pulseCap, stereo);
            if (stereo && i >= _intensity)
            {
                qn = 1;
            }
            int tell = _dec.TellFrac();
            if (qn != 1)
            {
                // Entropy coding of the angle. We use a uniform pdf for the time split, a step for stereo,
                // and a triangular one for the rest.
                if (stereo && n > 2)
                {
                    int p0 = 3;
                    int x0 = qn / 2;
                    int ft = p0 * (x0 + 1) + x0;
                    int fs = (int)_dec.Decode((uint)ft);
                    int xv = fs < (x0 + 1) * p0 ? fs / p0 : x0 + 1 + (fs - (x0 + 1) * p0);
                    _dec.Update((uint)(xv <= x0 ? p0 * xv : (xv - 1 - x0) + (x0 + 1) * p0),
                        (uint)(xv <= x0 ? p0 * (xv + 1) : (xv - x0) + (x0 + 1) * p0), (uint)ft);
                    itheta = xv;
                }
                else if (B0 > 1 || stereo)
                {
                    // Uniform pdf
                    itheta = (int)_dec.UInt((uint)(qn + 1));
                }
                else
                {
                    // Triangular pdf
                    int fs, fl;
                    int ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
                    int fm = (int)_dec.Decode((uint)ft);
                    if (fm < ((qn >> 1) * ((qn >> 1) + 1) >> 1))
                    {
                        itheta = (int)(CeltMath.ISqrt32(8 * (uint)fm + 1) - 1) >> 1;
                        fs = itheta + 1;
                        fl = itheta * (itheta + 1) >> 1;
                    }
                    else
                    {
                        itheta = (2 * (qn + 1) - (int)CeltMath.ISqrt32(8 * (uint)(ft - fm - 1) + 1)) >> 1;
                        fs = qn + 1 - itheta;
                        fl = ft - ((qn + 1 - itheta) * (qn + 2 - itheta) >> 1);
                    }
                    _dec.Update((uint)fl, (uint)(fl + fs), (uint)ft);
                }
                itheta = itheta * 16384 / qn;
            }
            else if (stereo)
            {
                if (b > 2 << BitRes && _remainingBits > 2 << BitRes)
                {
                    inv = _dec.BitLogp(2);
                }
                else
                {
                    inv = false;
                }
                // RFC 8251 section 10: optionally skip the 180-degree phase shift (safe mono downmix).
                if (_disableInv)
                {
                    inv = false;
                }
                itheta = 0;
            }
            int qalloc = _dec.TellFrac() - tell;
            b -= qalloc;

            int origFill = fill;
            int imid, iside;
            if (itheta == 0)
            {
                imid = 32767;
                iside = 0;
                fill &= (1 << B) - 1;
                delta = -16384;
            }
            else if (itheta == 16384)
            {
                imid = 0;
                iside = 32767;
                fill &= ((1 << B) - 1) << B;
                delta = 16384;
            }
            else
            {
                imid = CeltMath.BitexactCos(itheta);
                iside = CeltMath.BitexactCos(16384 - itheta);
                // This is the mid vs side allocation that minimizes squared error in that band.
                delta = CeltMath.FracMul16((n - 1) << 7, CeltMath.BitexactLog2Tan(iside, imid));
            }

            mid = (1.0f / 32768) * imid;
            side = (1.0f / 32768) * iside;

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
                int sign = 0;
                if (sbits != 0)
                {
                    sign = (int)_dec.Bits(1);
                }
                sign = 1 - 2 * sign;
                // We use orig_fill here because we want to fold the side, but if itheta==16384,
                // we'll have cleared the low bits of fill.
                cm = QuantBand(i, x2, default, n, mbits, B, tfChange, lowband, lm, lowbandOut, level, gain, lowbandScratch, origFill);
                // We don't split N=2 bands, so cm is either 1 or 0 (for a fold-collapse), and there's no need
                // to worry about mixing with the other channel.
                y2[0] = -sign * x2[1];
                y2[1] = sign * x2[0];
                x[0] = mid * x[0];
                x[1] = mid * x[1];
                y[0] = side * y[0];
                y[1] = side * y[1];
                float tmp = x[0];
                x[0] = tmp - y[0];
                y[0] = tmp + y[0];
                tmp = x[1];
                x[1] = tmp - y[1];
                y[1] = tmp + y[1];
            }
            else
            {
                // "Normal" split code
                Span<float> nextLowband2 = default;
                Span<float> nextLowbandOut1 = default;
                int nextLevel = 0;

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

                if (!lowband.IsEmpty && !stereo)
                {
                    nextLowband2 = lowband.Slice(n);
                }

                // Only stereo needs to pass on lowband_out. Otherwise, it's handled at the end
                if (stereo)
                {
                    nextLowbandOut1 = lowbandOut;
                }
                else
                {
                    nextLevel = level + 1;
                }

                int sideShift = stereo ? 0 : B0 >> 1;
                int rebalance = _remainingBits;
                if (mbits >= sbits)
                {
                    // In stereo mode, we do not apply a scaling to the mid because we need the normalized mid for folding later
                    cm = QuantBand(i, x, default, n, mbits, B, tfChange, lowband, lm, nextLowbandOut1, nextLevel,
                        stereo ? 1.0f : gain * mid, lowbandScratch, fill);
                    rebalance = mbits - (rebalance - _remainingBits);
                    if (rebalance > 3 << BitRes && itheta != 0)
                    {
                        sbits += rebalance - (3 << BitRes);
                    }
                    // For a stereo split, the high bits of fill are always zero, so no folding will be done to the side.
                    cm |= QuantBand(i, y, default, n, sbits, B, tfChange, nextLowband2, lm, default, nextLevel,
                        gain * side, default, fill >> B) << sideShift;
                }
                else
                {
                    // For a stereo split, the high bits of fill are always zero, so no folding will be done to the side.
                    cm = QuantBand(i, y, default, n, sbits, B, tfChange, nextLowband2, lm, default, nextLevel,
                        gain * side, default, fill >> B) << sideShift;
                    rebalance = sbits - (rebalance - _remainingBits);
                    if (rebalance > 3 << BitRes && itheta != 16384)
                    {
                        mbits += rebalance - (3 << BitRes);
                    }
                    // In stereo mode, we do not apply a scaling to the mid because we need the normalized mid for folding later
                    cm |= QuantBand(i, x, default, n, mbits, B, tfChange, lowband, lm, nextLowbandOut1, nextLevel,
                        stereo ? 1.0f : gain * mid, lowbandScratch, fill);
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
                int k = CeltRate.GetPulses(q);
                cm = CeltVq.AlgUnquant(x, n, k, _spread, B, _dec, gain);
            }
            else
            {
                // If there's no pulse, fill the band anyway
                uint cmMask = (uint)((1UL << B) - 1);
                fill &= (int)cmMask;
                if (fill == 0)
                {
                    x[..n].Clear();
                }
                else
                {
                    if (lowband.IsEmpty)
                    {
                        // Noise
                        for (int j = 0; j < n; j++)
                        {
                            _seed = CeltMath.LcgRand(_seed);
                            x[j] = (int)_seed >> 20;
                        }
                        cm = cmMask;
                    }
                    else
                    {
                        // Folded spectrum
                        for (int j = 0; j < n; j++)
                        {
                            _seed = CeltMath.LcgRand(_seed);
                            // About 48 dB below the "normal" folding level
                            float tmp = 1.0f / 256;
                            tmp = (_seed & 0x8000) != 0 ? tmp : -tmp;
                            x[j] = lowband[j] + tmp;
                        }
                        cm = (uint)fill;
                    }
                    CeltVq.RenormaliseVector(x, n, gain);
                }
            }
        }

        // This code is used by the decoder and by the resynthesis-enabled encoder
        if (stereo)
        {
            if (n != 2)
            {
                StereoMerge(x, y, mid, n);
            }
            if (inv)
            {
                for (int j = 0; j < n; j++)
                {
                    y[j] = -y[j];
                }
            }
        }
        else if (level == 0)
        {
            // Undo the sample reorganization going from time order to frequency order
            if (B0 > 1)
            {
                InterleaveHadamard(x, nB >> recombine, B0 << recombine, longBlocks);
            }

            // Undo time-freq changes that we did earlier
            nB = nB0;
            B = B0;
            for (int k = 0; k < timeDivide; k++)
            {
                B >>= 1;
                nB <<= 1;
                cm |= cm >> B;
                Haar1(x, nB, B);
            }

            for (int k = 0; k < recombine; k++)
            {
                cm = CeltTables.BitDeinterleaveTable[cm];
                Haar1(x, n0 >> k, 1 << k);
            }
            B <<= recombine;

            // Scale output for later folding
            if (!lowbandOut.IsEmpty)
            {
                float nn = MathF.Sqrt(n0);
                for (int j = 0; j < n0; j++)
                {
                    lowbandOut[j] = nn * x[j];
                }
            }
            cm &= (uint)((1 << B) - 1);
        }
        return cm;
    }

    public static void Haar1(Span<float> x, int n0, int stride)
    {
        n0 >>= 1;
        for (int i = 0; i < stride; i++)
        {
            for (int j = 0; j < n0; j++)
            {
                float tmp1 = .70710678f * x[stride * 2 * j + i];
                float tmp2 = .70710678f * x[stride * (2 * j + 1) + i];
                x[stride * 2 * j + i] = tmp1 + tmp2;
                x[stride * (2 * j + 1) + i] = tmp1 - tmp2;
            }
        }
    }

    public static void DeinterleaveHadamard(Span<float> x, int n0, int stride, bool hadamard)
    {
        int n = n0 * stride;
        Span<float> tmp = stackalloc float[n];
        if (hadamard)
        {
            int ordery = stride - 2;
            for (int i = 0; i < stride; i++)
            {
                for (int j = 0; j < n0; j++)
                {
                    tmp[CeltTables.OrderyTable[ordery + i] * n0 + j] = x[j * stride + i];
                }
            }
        }
        else
        {
            for (int i = 0; i < stride; i++)
            {
                for (int j = 0; j < n0; j++)
                {
                    tmp[i * n0 + j] = x[j * stride + i];
                }
            }
        }
        tmp.CopyTo(x);
    }

    public static void InterleaveHadamard(Span<float> x, int n0, int stride, bool hadamard)
    {
        int n = n0 * stride;
        Span<float> tmp = stackalloc float[n];
        if (hadamard)
        {
            int ordery = stride - 2;
            for (int i = 0; i < stride; i++)
            {
                for (int j = 0; j < n0; j++)
                {
                    tmp[j * stride + i] = x[CeltTables.OrderyTable[ordery + i] * n0 + j];
                }
            }
        }
        else
        {
            for (int i = 0; i < stride; i++)
            {
                for (int j = 0; j < n0; j++)
                {
                    tmp[j * stride + i] = x[i * n0 + j];
                }
            }
        }
        tmp.CopyTo(x);
    }

    private static void StereoMerge(Span<float> x, Span<float> y, float mid, int n)
    {
        float xp = 0, side = 0;
        // Compute the norm of X+Y and X-Y as |X|^2 + |Y|^2 +/- sum(xy)
        for (int j = 0; j < n; j++)
        {
            xp += x[j] * y[j];
            side += y[j] * y[j];
        }
        // Compensating for the mid normalization
        xp = mid * xp;
        float mid2 = mid;
        float el = mid2 * mid2 + side - 2 * xp;
        float er = mid2 * mid2 + side + 2 * xp;
        if (er < 6e-4f || el < 6e-4f)
        {
            x[..n].CopyTo(y);
            return;
        }
        float lgain = 1.0f / MathF.Sqrt(el);
        float rgain = 1.0f / MathF.Sqrt(er);
        for (int j = 0; j < n; j++)
        {
            // Apply mid scaling (side is already scaled)
            float l = mid * x[j];
            float r = y[j];
            x[j] = lgain * (l - r);
            y[j] = rgain * (l + r);
        }
    }

    /// <summary>De-normalise the energy to produce the synthesis from the unit-energy bands.</summary>
    public static void DenormaliseBands(CeltMode m, ReadOnlySpan<float> x, Span<float> freq, ReadOnlySpan<float> bandE, int end, int c, int M)
    {
        short[] eBands = m.EBands;
        int n = M * m.ShortMdctSize;
        for (int ch = 0; ch < c; ch++)
        {
            int f = ch * n;
            int xi = ch * n;
            for (int i = 0; i < end; i++)
            {
                float g = bandE[i + ch * m.NbEBands];
                int j = M * eBands[i];
                int bandEnd = M * eBands[i + 1];
                do
                {
                    freq[f++] = x[xi++] * g;
                }
                while (++j < bandEnd);
            }
            for (int i = M * eBands[end]; i < n; i++)
            {
                freq[f++] = 0;
            }
        }
    }

    /// <summary>Prevents energy collapse for transients with multiple short MDCTs.</summary>
    public static void AntiCollapse(CeltMode m, float[] x, ReadOnlySpan<byte> collapseMasks, int lm, int c, int size, int start,
        int end, ReadOnlySpan<float> logE, ReadOnlySpan<float> prev1LogE, ReadOnlySpan<float> prev2LogE, ReadOnlySpan<int> pulses, uint seed)
    {
        for (int i = start; i < end; i++)
        {
            int n0 = m.EBands[i + 1] - m.EBands[i];
            // depth in 1/8 bits
            int depth = (1 + pulses[i]) / ((m.EBands[i + 1] - m.EBands[i]) << lm);
            float thresh = .5f * CeltMath.Exp2(-.125f * depth);
            float sqrt1 = 1.0f / MathF.Sqrt(n0 << lm);

            for (int ch = 0; ch < c; ch++)
            {
                bool renormalize = false;
                float prev1 = prev1LogE[ch * m.NbEBands + i];
                float prev2 = prev2LogE[ch * m.NbEBands + i];
                if (c == 1)
                {
                    prev1 = Math.Max(prev1, prev1LogE[m.NbEBands + i]);
                    prev2 = Math.Max(prev2, prev2LogE[m.NbEBands + i]);
                }
                float ediff = logE[ch * m.NbEBands + i] - Math.Min(prev1, prev2);
                ediff = Math.Max(0, ediff);

                // r needs to be multiplied by 2 or 2*sqrt(2) depending on LM because short blocks don't have
                // the same energy as long
                float r = 2.0f * CeltMath.Exp2(-ediff);
                if (lm == 3)
                {
                    r *= 1.41421356f;
                }
                r = Math.Min(thresh, r);
                r = r * sqrt1;
                Span<float> X = x.AsSpan(ch * size + (m.EBands[i] << lm));
                for (int k = 0; k < 1 << lm; k++)
                {
                    // Detect collapse
                    if ((collapseMasks[i * c + ch] & 1 << k) == 0)
                    {
                        // Fill with noise
                        for (int j = 0; j < n0; j++)
                        {
                            seed = CeltMath.LcgRand(seed);
                            X[(j << lm) + k] = (seed & 0x8000) != 0 ? r : -r;
                        }
                        renormalize = true;
                    }
                }
                // We just added some energy, so we need to renormalise
                if (renormalize)
                {
                    CeltVq.RenormaliseVector(X, n0 << lm, 1.0f);
                }
            }
        }
    }
}
