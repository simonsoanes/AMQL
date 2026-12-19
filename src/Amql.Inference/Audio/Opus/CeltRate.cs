namespace Amql.Inference.Audio.Opus;

/// <summary>
/// CELT bit allocation (rate.c, RFC 6716 section 4.3.3): the pulse-cache lookups and the band allocation
/// that turns the frame budget into PVQ bits and fine-energy bits per band. Decisions that the bitstream
/// carries (band skipping, intensity, dual stereo) are read from the range decoder or chosen and written by the encoder.
/// </summary>
internal static class CeltRate
{
    public const int BitRes = 3;
    public const int MaxPulses = 128;
    public const int MaxFineBits = 8;
    public const int FineOffset = 21;
    public const int QThetaOffset = 4;
    public const int QThetaOffsetTwoPhase = 16;
    private const int LogMaxPseudo = 6;
    private const int AllocSteps = 6;

    public static int GetPulses(int i) => i < 8 ? i : (8 + (i & 7)) << ((i >> 3) - 1);

    public static int Bits2Pulses(CeltMode m, int band, int lm, int bits)
    {
        lm++;
        byte[] cacheBits = m.Cache.Bits;
        int c = m.Cache.Index[lm * m.NbEBands + band];
        int lo = 0;
        int hi = cacheBits[c];
        bits--;
        for (int i = 0; i < LogMaxPseudo; i++)
        {
            int mid = (lo + hi + 1) >> 1;
            if (cacheBits[c + mid] >= bits)
            {
                hi = mid;
            }
            else
            {
                lo = mid;
            }
        }
        if (bits - (lo == 0 ? -1 : cacheBits[c + lo]) <= cacheBits[c + hi] - bits)
        {
            return lo;
        }
        return hi;
    }

    public static int Pulses2Bits(CeltMode m, int band, int lm, int pulses)
    {
        lm++;
        int c = m.Cache.Index[lm * m.NbEBands + band];
        return pulses == 0 ? 0 : m.Cache.Bits[c + pulses] + 1;
    }

    /// <summary>init_caps: the most bits each band can use, in 1/8 bits.</summary>
    public static void InitCaps(CeltMode m, Span<int> cap, int lm, int c)
    {
        for (int i = 0; i < m.NbEBands; i++)
        {
            int n = (m.EBands[i + 1] - m.EBands[i]) << lm;
            cap[i] = (m.Cache.Caps[m.NbEBands * (2 * lm + c - 1) + i] + 64) * c * n >> 2;
        }
    }

    /// <summary>
    /// compute_allocation, decoder side. Returns the number of coded bands; fills <paramref name="pulses"/>
    /// (PVQ bits per band, 1/8 bit), <paramref name="ebits"/> (fine energy bits) and <paramref name="finePriority"/>.
    /// </summary>
    public static int ComputeAllocation(CeltMode m, int start, int end, ReadOnlySpan<int> offsets, ReadOnlySpan<int> cap,
        int allocTrim, ref int intensity, ref int dualStereo, int total, out int balance, Span<int> pulses,
        Span<int> ebits, Span<int> finePriority, int c, int lm, RangeDecoder dec)
        => ComputeAllocation(m, start, end, offsets, cap, allocTrim, ref intensity, ref dualStereo, total, out balance, pulses,
            ebits, finePriority, c, lm, dec, null, 0);

    /// <summary>
    /// compute_allocation, encoder side: codes the band skipping (with hysteresis against <paramref name="prev"/>, the
    /// previous frame's coded band count), the intensity band (clamped to the coded bands) and the dual stereo flag.
    /// </summary>
    public static int ComputeAllocation(CeltMode m, int start, int end, ReadOnlySpan<int> offsets, ReadOnlySpan<int> cap,
        int allocTrim, ref int intensity, ref int dualStereo, int total, out int balance, Span<int> pulses,
        Span<int> ebits, Span<int> finePriority, int c, int lm, RangeEncoder enc, int prev)
        => ComputeAllocation(m, start, end, offsets, cap, allocTrim, ref intensity, ref dualStereo, total, out balance, pulses,
            ebits, finePriority, c, lm, null, enc, prev);

    private static int ComputeAllocation(CeltMode m, int start, int end, ReadOnlySpan<int> offsets, ReadOnlySpan<int> cap,
        int allocTrim, ref int intensity, ref int dualStereo, int total, out int balance, Span<int> pulses,
        Span<int> ebits, Span<int> finePriority, int c, int lm, RangeDecoder? dec, RangeEncoder? enc, int prev)
    {
        total = Math.Max(total, 0);
        int len = m.NbEBands;
        int skipStart = start;
        // Reserve a bit to signal the end of manually skipped bands.
        int skipRsv = total >= 1 << BitRes ? 1 << BitRes : 0;
        total -= skipRsv;
        // Reserve bits for the intensity and dual stereo parameters.
        int intensityRsv = 0, dualStereoRsv = 0;
        if (c == 2)
        {
            intensityRsv = CeltTables.Log2FracTable[end - start];
            if (intensityRsv > total)
            {
                intensityRsv = 0;
            }
            else
            {
                total -= intensityRsv;
                dualStereoRsv = total >= 1 << BitRes ? 1 << BitRes : 0;
                total -= dualStereoRsv;
            }
        }
        Span<int> bits1 = stackalloc int[len];
        Span<int> bits2 = stackalloc int[len];
        Span<int> thresh = stackalloc int[len];
        Span<int> trimOffset = stackalloc int[len];

        for (int j = start; j < end; j++)
        {
            // Below this threshold, we're sure not to allocate any PVQ bits
            thresh[j] = Math.Max(c << BitRes, (3 * (m.EBands[j + 1] - m.EBands[j]) << lm << BitRes) >> 4);
            // Tilt of the allocation curve
            trimOffset[j] = c * (m.EBands[j + 1] - m.EBands[j]) * (allocTrim - 5 - lm) * (end - j - 1)
                * (1 << (lm + BitRes)) >> 6;
            // Giving less resolution to single-coefficient bands because they get
            // more benefit from having one coarse value per coefficient
            if ((m.EBands[j + 1] - m.EBands[j]) << lm == 1)
            {
                trimOffset[j] -= c << BitRes;
            }
        }
        int lo = 1;
        int hi = m.NbAllocVectors - 1;
        do
        {
            bool done = false;
            int psum = 0;
            int mid = (lo + hi) >> 1;
            for (int j = end; j-- > start;)
            {
                int n = m.EBands[j + 1] - m.EBands[j];
                int bitsj = c * n * m.AllocVectors[mid * len + j] << lm >> 2;
                if (bitsj > 0)
                {
                    bitsj = Math.Max(0, bitsj + trimOffset[j]);
                }
                bitsj += offsets[j];
                if (bitsj >= thresh[j] || done)
                {
                    done = true;
                    // Don't allocate more than we can actually use
                    psum += Math.Min(bitsj, cap[j]);
                }
                else if (bitsj >= c << BitRes)
                {
                    psum += c << BitRes;
                }
            }
            if (psum > total)
            {
                hi = mid - 1;
            }
            else
            {
                lo = mid + 1;
            }
        }
        while (lo <= hi);
        hi = lo--;
        for (int j = start; j < end; j++)
        {
            int n = m.EBands[j + 1] - m.EBands[j];
            int bits1j = c * n * m.AllocVectors[lo * len + j] << lm >> 2;
            int bits2j = hi >= m.NbAllocVectors ? cap[j] : c * n * m.AllocVectors[hi * len + j] << lm >> 2;
            if (bits1j > 0)
            {
                bits1j = Math.Max(0, bits1j + trimOffset[j]);
            }
            if (bits2j > 0)
            {
                bits2j = Math.Max(0, bits2j + trimOffset[j]);
            }
            if (lo > 0)
            {
                bits1j += offsets[j];
            }
            bits2j += offsets[j];
            if (offsets[j] > 0)
            {
                skipStart = j;
            }
            bits2j = Math.Max(0, bits2j - bits1j);
            bits1[j] = bits1j;
            bits2[j] = bits2j;
        }
        return InterpBits2Pulses(m, start, end, skipStart, bits1, bits2, thresh, cap, total, out balance, skipRsv,
            ref intensity, intensityRsv, ref dualStereo, dualStereoRsv, pulses, ebits, finePriority, c, lm, dec, enc, prev);
    }

    private static int InterpBits2Pulses(CeltMode m, int start, int end, int skipStart, ReadOnlySpan<int> bits1,
        ReadOnlySpan<int> bits2, ReadOnlySpan<int> thresh, ReadOnlySpan<int> cap, int total, out int outBalance,
        int skipRsv, ref int intensity, int intensityRsv, ref int dualStereo, int dualStereoRsv, Span<int> bits,
        Span<int> ebits, Span<int> finePriority, int c, int lm, RangeDecoder? dec, RangeEncoder? enc, int prev)
    {
        int allocFloor = c << BitRes;
        int stereo = c > 1 ? 1 : 0;
        int logM = lm << BitRes;
        int lo = 0;
        int hi = 1 << AllocSteps;
        int psum;
        bool done;
        for (int i = 0; i < AllocSteps; i++)
        {
            int mid = (lo + hi) >> 1;
            psum = 0;
            done = false;
            for (int j = end; j-- > start;)
            {
                int tmp = bits1[j] + (mid * bits2[j] >> AllocSteps);
                if (tmp >= thresh[j] || done)
                {
                    done = true;
                    // Don't allocate more than we can actually use
                    psum += Math.Min(tmp, cap[j]);
                }
                else if (tmp >= allocFloor)
                {
                    psum += allocFloor;
                }
            }
            if (psum > total)
            {
                hi = mid;
            }
            else
            {
                lo = mid;
            }
        }
        psum = 0;
        done = false;
        for (int j = end; j-- > start;)
        {
            int tmp = bits1[j] + (lo * bits2[j] >> AllocSteps);
            if (tmp < thresh[j] && !done)
            {
                tmp = tmp >= allocFloor ? allocFloor : 0;
            }
            else
            {
                done = true;
            }
            // Don't allocate more than we can actually use
            tmp = Math.Min(tmp, cap[j]);
            bits[j] = tmp;
            psum += tmp;
        }

        // Decide which bands to skip, working backwards from the end.
        int codedBands;
        int left, percoeff;
        for (codedBands = end; ; codedBands--)
        {
            int j = codedBands - 1;
            // Never skip the first band, nor a band that has been boosted by dynalloc.
            if (j <= skipStart)
            {
                // Give the bit we reserved to end skipping back.
                total += skipRsv;
                break;
            }
            // Figure out how many left-over bits we would be adding to this band.
            // This can include bits we've stolen back from higher, skipped bands.
            left = total - psum;
            percoeff = left / (m.EBands[codedBands] - m.EBands[start]);
            left -= (m.EBands[codedBands] - m.EBands[start]) * percoeff;
            int rem = Math.Max(left - (m.EBands[j] - m.EBands[start]), 0);
            int bandWidth = m.EBands[codedBands] - m.EBands[j];
            int bandBits = bits[j] + percoeff * bandWidth + rem;
            // Only code a skip decision if we're above the threshold for this band.
            // Otherwise it is force-skipped. This ensures that we have enough bits to code the skip flag.
            if (bandBits >= Math.Max(thresh[j], allocFloor + (1 << BitRes)))
            {
                if (enc != null)
                {
                    // This is the only part of the allocation that is not a mandatory part of the bitstream: any
                    // bands we choose to skip here must be explicitly signaled. The threshold has some hysteresis
                    // to keep bands from fluctuating in and out.
                    if (bandBits > ((j < prev ? 7 : 9) * bandWidth << lm << BitRes) >> 4)
                    {
                        enc.BitLogp(true, 1);
                        break;
                    }
                    enc.BitLogp(false, 1);
                }
                else if (dec!.BitLogp(1))
                {
                    break;
                }
                // We used a bit to skip this band.
                psum += 1 << BitRes;
                bandBits -= 1 << BitRes;
            }
            // Reclaim the bits originally allocated to this band.
            psum -= bits[j] + intensityRsv;
            if (intensityRsv > 0)
            {
                intensityRsv = CeltTables.Log2FracTable[j - start];
            }
            psum += intensityRsv;
            if (bandBits >= allocFloor)
            {
                // If we have enough for a fine energy bit per channel, use it.
                psum += allocFloor;
                bits[j] = allocFloor;
            }
            else
            {
                // Otherwise this band gets nothing at all.
                bits[j] = 0;
            }
        }

        // Code the intensity and dual stereo parameters.
        if (intensityRsv > 0)
        {
            if (enc != null)
            {
                intensity = Math.Min(intensity, codedBands);
                enc.UInt((uint)(intensity - start), (uint)(codedBands + 1 - start));
            }
            else
            {
                intensity = start + (int)dec!.UInt((uint)(codedBands + 1 - start));
            }
        }
        else
        {
            intensity = 0;
        }
        if (intensity <= start)
        {
            total += dualStereoRsv;
            dualStereoRsv = 0;
        }
        if (dualStereoRsv > 0)
        {
            if (enc != null)
            {
                enc.BitLogp(dualStereo != 0, 1);
            }
            else
            {
                dualStereo = dec!.BitLogp(1) ? 1 : 0;
            }
        }
        else
        {
            dualStereo = 0;
        }

        // Allocate the remaining bits
        left = total - psum;
        percoeff = left / (m.EBands[codedBands] - m.EBands[start]);
        left -= (m.EBands[codedBands] - m.EBands[start]) * percoeff;
        for (int j = start; j < codedBands; j++)
        {
            bits[j] += percoeff * (m.EBands[j + 1] - m.EBands[j]);
        }
        for (int j = start; j < codedBands; j++)
        {
            int tmp = Math.Min(left, m.EBands[j + 1] - m.EBands[j]);
            bits[j] += tmp;
            left -= tmp;
        }

        int balance = 0;
        int jj;
        for (jj = start; jj < codedBands; jj++)
        {
            int j = jj;
            int n0 = m.EBands[j + 1] - m.EBands[j];
            int n = n0 << lm;
            int excess;
            bits[j] += balance;

            if (n > 1)
            {
                excess = Math.Max(bits[j] - cap[j], 0);
                bits[j] -= excess;

                // Compensate for the extra DoF in stereo
                int den = c * n + ((c == 2 && n > 2 && dualStereo == 0 && j < intensity) ? 1 : 0);
                int nClogN = den * (m.LogN[j] + logM);

                // Offset for the number of fine bits by log2(N)/2 + FINE_OFFSET
                // compared to their "fair share" of total/N
                int offset = (nClogN >> 1) - den * FineOffset;

                // N=2 is the only point that doesn't match the curve
                if (n == 2)
                {
                    offset += den << BitRes >> 2;
                }

                // Changing the offset for allocating the second and third fine energy bit
                if (bits[j] + offset < den * 2 << BitRes)
                {
                    offset += nClogN >> 2;
                }
                else if (bits[j] + offset < den * 3 << BitRes)
                {
                    offset += nClogN >> 3;
                }

                // Divide with rounding
                ebits[j] = Math.Max(0, (bits[j] + offset + (den << (BitRes - 1))) / (den << BitRes));

                // Make sure not to bust
                if (c * ebits[j] > (bits[j] >> BitRes))
                {
                    ebits[j] = bits[j] >> stereo >> BitRes;
                }

                // More than that is useless because that's about as far as PVQ can go
                ebits[j] = Math.Min(ebits[j], MaxFineBits);

                // If we rounded down or capped this band, make it a candidate for the final fine energy pass
                finePriority[j] = ebits[j] * (den << BitRes) >= bits[j] + offset ? 1 : 0;

                // Remove the allocated fine bits; the rest are assigned to PVQ
                bits[j] -= c * ebits[j] << BitRes;
            }
            else
            {
                // For N=1, all bits go to fine energy except for a single sign bit
                excess = Math.Max(0, bits[j] - (c << BitRes));
                bits[j] -= excess;
                ebits[j] = 0;
                finePriority[j] = 1;
            }

            // Fine energy can't take advantage of the re-balancing in quant_all_bands().
            // Instead, do the re-balancing here.
            if (excess > 0)
            {
                int extraFine = Math.Min(excess >> (stereo + BitRes), MaxFineBits - ebits[j]);
                ebits[j] += extraFine;
                int extraBits = extraFine * c << BitRes;
                finePriority[j] = extraBits >= excess - balance ? 1 : 0;
                excess -= extraBits;
            }
            balance = excess;
        }
        // Save any remaining bits over the cap for the rebalancing in quant_all_bands().
        outBalance = balance;

        // The skipped bands use all their bits for fine energy.
        for (; jj < end; jj++)
        {
            ebits[jj] = bits[jj] >> stereo >> BitRes;
            bits[jj] = 0;
            finePriority[jj] = ebits[jj] < 1 ? 1 : 0;
        }
        return codedBands;
    }
}
