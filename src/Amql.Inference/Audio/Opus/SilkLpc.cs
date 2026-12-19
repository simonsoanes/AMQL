using static Amql.Inference.Audio.Opus.SilkMath;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The SILK signal-processing helpers the decoder uses: NLSF decoding and stabilisation, NLSF to
/// LPC conversion, the inverse prediction gain test, bandwidth expansion, the LPC analysis filter
/// and the energy measure. Ports of the same-named RFC 6716 files, with the RFC 8251 sections 6
/// and 7 fixes.
/// </summary>
internal static class SilkLpc
{
    public const int MaxLpcOrder = 16;
    private const int NlsfQuantMaxAmplitude = 4;
    private const int NlsfWQ = 2;
    private const int MaxLpcStabilizeIterations = 16;

    private static readonly int NlsfQuantLevelAdjQ10 = FixConst(0.1, 10);
    private static readonly int InvPredGainLimitQ30 = FixConst(1.0 / 1e4f, 30);
    private static readonly int ALimitQ24 = FixConst(0.99975, 24);
    private static readonly int Fix0999Q16 = FixConst(0.999, 16);

    private static readonly byte[] Ordering16 = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    private static readonly byte[] Ordering10 = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];

    /// <summary>silk_NLSF_unpack.</summary>
    public static void NlsfUnpack(Span<short> ecIx, Span<byte> predQ8, SilkNlsfCodebook cb, int cb1Index)
    {
        int sel = cb1Index * cb.Order / 2;
        for (int i = 0; i < cb.Order; i += 2)
        {
            int entry = cb.EcSel[sel++];
            ecIx[i] = (short)SMULBB((entry >> 1) & 7, 2 * NlsfQuantMaxAmplitude + 1);
            predQ8[i] = cb.Pred_Q8[i + (entry & 1) * (cb.Order - 1)];
            ecIx[i + 1] = (short)SMULBB((entry >> 5) & 7, 2 * NlsfQuantMaxAmplitude + 1);
            predQ8[i + 1] = cb.Pred_Q8[i + ((entry >> 4) & 1) * (cb.Order - 1) + 1];
        }
    }

    /// <summary>silk_NLSF_residual_dequant.</summary>
    private static void NlsfResidualDequant(Span<short> xQ10, ReadOnlySpan<sbyte> indices, ReadOnlySpan<byte> predCoefQ8,
        int quantStepSizeQ16, int order)
    {
        int outQ10 = 0;
        for (int i = order - 1; i >= 0; i--)
        {
            int predQ10 = SMULBB(outQ10, (short)predCoefQ8[i]) >> 8;
            outQ10 = LSHIFT(indices[i], 10);
            if (outQ10 > 0)
            {
                outQ10 -= NlsfQuantLevelAdjQ10;
            }
            else if (outQ10 < 0)
            {
                outQ10 += NlsfQuantLevelAdjQ10;
            }
            outQ10 = SMLAWB(predQ10, outQ10, quantStepSizeQ16);
            xQ10[i] = (short)outQ10;
        }
    }

    /// <summary>silk_NLSF_VQ_weights_laroia.</summary>
    private static void NlsfVqWeightsLaroia(Span<short> w, ReadOnlySpan<short> nlsf, int d)
    {
        int tmp1 = Math.Max((int)nlsf[0], 1);
        tmp1 = (1 << (15 + NlsfWQ)) / tmp1;
        int tmp2 = Math.Max(nlsf[1] - nlsf[0], 1);
        tmp2 = (1 << (15 + NlsfWQ)) / tmp2;
        w[0] = (short)Math.Min(tmp1 + tmp2, short.MaxValue);
        for (int k = 1; k < d - 1; k += 2)
        {
            tmp1 = Math.Max(nlsf[k + 1] - nlsf[k], 1);
            tmp1 = (1 << (15 + NlsfWQ)) / tmp1;
            w[k] = (short)Math.Min(tmp1 + tmp2, short.MaxValue);
            tmp2 = Math.Max(nlsf[k + 2] - nlsf[k + 1], 1);
            tmp2 = (1 << (15 + NlsfWQ)) / tmp2;
            w[k + 1] = (short)Math.Min(tmp1 + tmp2, short.MaxValue);
        }
        tmp1 = Math.Max((1 << 15) - nlsf[d - 1], 1);
        tmp1 = (1 << (15 + NlsfWQ)) / tmp1;
        w[d - 1] = (short)Math.Min(tmp1 + tmp2, short.MaxValue);
    }

    /// <summary>silk_NLSF_decode: indices[0] is the first-stage index, indices[1..order] the residuals.</summary>
    public static void NlsfDecode(Span<short> nlsfQ15, ReadOnlySpan<sbyte> nlsfIndices, SilkNlsfCodebook cb)
    {
        Span<byte> predQ8 = stackalloc byte[MaxLpcOrder];
        Span<short> ecIx = stackalloc short[MaxLpcOrder];
        Span<short> resQ10 = stackalloc short[MaxLpcOrder];
        Span<short> wTmpQW = stackalloc short[MaxLpcOrder];
        int order = cb.Order;

        int cbOff = nlsfIndices[0] * order;
        for (int i = 0; i < order; i++)
        {
            nlsfQ15[i] = (short)LSHIFT(cb.CB1_NLSF_Q8[cbOff + i], 7);
        }
        NlsfUnpack(ecIx, predQ8, cb, nlsfIndices[0]);
        NlsfResidualDequant(resQ10, nlsfIndices[1..], predQ8, cb.QuantStepSizeQ16, order);
        NlsfVqWeightsLaroia(wTmpQW, nlsfQ15, order);
        for (int i = 0; i < order; i++)
        {
            int wTmpQ9 = SQRT_APPROX(LSHIFT(wTmpQW[i], 18 - NlsfWQ));
            int nlsfQ15Tmp = nlsfQ15[i] + LSHIFT(resQ10[i], 14) / wTmpQ9;
            nlsfQ15[i] = (short)LIMIT(nlsfQ15Tmp, 0, 32767);
        }
        NlsfStabilize(nlsfQ15, cb.DeltaMin_Q15, order);
    }

    /// <summary>silk_NLSF_stabilize, with the RFC 8251 section 7 ADD_SAT16.</summary>
    public static void NlsfStabilize(Span<short> nlsfQ15, ReadOnlySpan<short> nDeltaMinQ15, int l)
    {
        const int maxLoops = 20;
        int loops;
        for (loops = 0; loops < maxLoops; loops++)
        {
            int minDiffQ15 = nlsfQ15[0] - nDeltaMinQ15[0];
            int I = 0;
            for (int i = 1; i <= l - 1; i++)
            {
                int diffQ15 = nlsfQ15[i] - (nlsfQ15[i - 1] + nDeltaMinQ15[i]);
                if (diffQ15 < minDiffQ15)
                {
                    minDiffQ15 = diffQ15;
                    I = i;
                }
            }
            int lastDiffQ15 = (1 << 15) - (nlsfQ15[l - 1] + nDeltaMinQ15[l]);
            if (lastDiffQ15 < minDiffQ15)
            {
                minDiffQ15 = lastDiffQ15;
                I = l;
            }

            if (minDiffQ15 >= 0)
            {
                return;
            }

            if (I == 0)
            {
                nlsfQ15[0] = nDeltaMinQ15[0];
            }
            else if (I == l)
            {
                nlsfQ15[l - 1] = (short)((1 << 15) - nDeltaMinQ15[l]);
            }
            else
            {
                int minCenterQ15 = 0;
                for (int k = 0; k < I; k++)
                {
                    minCenterQ15 += nDeltaMinQ15[k];
                }
                minCenterQ15 += nDeltaMinQ15[I] >> 1;

                int maxCenterQ15 = 1 << 15;
                for (int k = l; k > I; k--)
                {
                    maxCenterQ15 -= nDeltaMinQ15[k];
                }
                maxCenterQ15 -= nDeltaMinQ15[I] >> 1;

                short centerFreqQ15 = (short)LIMIT(RSHIFT_ROUND(nlsfQ15[I - 1] + nlsfQ15[I], 1), minCenterQ15, maxCenterQ15);
                nlsfQ15[I - 1] = (short)(centerFreqQ15 - (nDeltaMinQ15[I] >> 1));
                nlsfQ15[I] = (short)(nlsfQ15[I - 1] + nDeltaMinQ15[I]);
            }
        }

        if (loops == maxLoops)
        {
            InsertionSortIncreasingAllValuesInt16(nlsfQ15, l);
            nlsfQ15[0] = (short)Math.Max(nlsfQ15[0], nDeltaMinQ15[0]);
            for (int i = 1; i < l; i++)
            {
                nlsfQ15[i] = (short)Math.Max(nlsfQ15[i], ADD_SAT16(nlsfQ15[i - 1], nDeltaMinQ15[i]));
            }
            nlsfQ15[l - 1] = (short)Math.Min(nlsfQ15[l - 1], (1 << 15) - nDeltaMinQ15[l]);
            for (int i = l - 2; i >= 0; i--)
            {
                nlsfQ15[i] = (short)Math.Min(nlsfQ15[i], nlsfQ15[i + 1] - nDeltaMinQ15[i + 1]);
            }
        }
    }

    /// <summary>silk_insertion_sort_increasing_all_values_int16.</summary>
    private static void InsertionSortIncreasingAllValuesInt16(Span<short> a, int l)
    {
        for (int i = 1; i < l; i++)
        {
            int value = a[i];
            int j;
            for (j = i - 1; j >= 0 && value < a[j]; j--)
            {
                a[j + 1] = a[j];
            }
            a[j + 1] = (short)value;
        }
    }

    /// <summary>silk_NLSF2A_find_poly.</summary>
    private static void Nlsf2AFindPoly(Span<int> output, ReadOnlySpan<int> cLsf, int dd)
    {
        const int qa = 16;
        output[0] = 1 << qa;
        output[1] = -cLsf[0];
        for (int k = 1; k < dd; k++)
        {
            int ftmp = cLsf[2 * k];
            output[k + 1] = LSHIFT(output[k - 1], 1) - (int)RSHIFT_ROUND64(SMULL(ftmp, output[k]), qa);
            for (int n = k; n > 1; n--)
            {
                output[n] += output[n - 2] - (int)RSHIFT_ROUND64(SMULL(ftmp, output[n - 1]), qa);
            }
            output[1] -= ftmp;
        }
    }

    /// <summary>silk_NLSF2A: NLSFs in Q15 to monic whitening filter coefficients in Q12.</summary>
    public static void Nlsf2A(Span<short> aQ12, ReadOnlySpan<short> nlsf, int d)
    {
        const int qa = 16;
        byte[] ordering = d == 16 ? Ordering16 : Ordering10;
        Span<int> cosLsfQA = stackalloc int[MaxLpcOrder];
        Span<int> p = stackalloc int[MaxLpcOrder / 2 + 1];
        Span<int> q = stackalloc int[MaxLpcOrder / 2 + 1];
        Span<int> a32QA1 = stackalloc int[MaxLpcOrder];
        short[] cosTab = SilkTables.LSFCosTab_FIX_Q12;

        for (int k = 0; k < d; k++)
        {
            int fInt = nlsf[k] >> (15 - 7);
            int fFrac = nlsf[k] - LSHIFT(fInt, 15 - 7);
            int cosVal = cosTab[fInt];
            int delta = cosTab[fInt + 1] - cosVal;
            cosLsfQA[ordering[k]] = RSHIFT_ROUND(LSHIFT(cosVal, 8) + delta * fFrac, 20 - qa);
        }

        int dd = d >> 1;
        Nlsf2AFindPoly(p, cosLsfQA, dd);
        Nlsf2AFindPoly(q, cosLsfQA[1..], dd);

        for (int k = 0; k < dd; k++)
        {
            int pTmp = p[k + 1] + p[k];
            int qTmp = q[k + 1] - q[k];
            a32QA1[k] = -qTmp - pTmp;
            a32QA1[d - k - 1] = qTmp - pTmp;
        }

        int i;
        int idx = 0;
        for (i = 0; i < 10; i++)
        {
            int maxabs = 0;
            for (int k = 0; k < d; k++)
            {
                int absval = Abs(a32QA1[k]);
                if (absval > maxabs)
                {
                    maxabs = absval;
                    idx = k;
                }
            }
            maxabs = RSHIFT_ROUND(maxabs, qa + 1 - 12);
            if (maxabs > short.MaxValue)
            {
                maxabs = Math.Min(maxabs, 163838);
                int scQ16 = Fix0999Q16 - LSHIFT(maxabs - short.MaxValue, 14) / ((maxabs * (idx + 1)) >> 2);
                Bwexpander32(a32QA1, d, scQ16);
            }
            else
            {
                break;
            }
        }

        if (i == 10)
        {
            for (int k = 0; k < d; k++)
            {
                aQ12[k] = (short)SAT16(RSHIFT_ROUND(a32QA1[k], qa + 1 - 12));
                a32QA1[k] = LSHIFT(aQ12[k], qa + 1 - 12);
            }
        }
        else
        {
            for (int k = 0; k < d; k++)
            {
                aQ12[k] = (short)RSHIFT_ROUND(a32QA1[k], qa + 1 - 12);
            }
        }

        for (i = 0; i < MaxLpcStabilizeIterations; i++)
        {
            if (LpcInversePredGain(aQ12, d) < InvPredGainLimitQ30)
            {
                Bwexpander32(a32QA1, d, 65536 - LSHIFT(2, i));
                for (int k = 0; k < d; k++)
                {
                    aQ12[k] = (short)RSHIFT_ROUND(a32QA1[k], qa + 1 - 12);
                }
            }
            else
            {
                break;
            }
        }
    }

    /// <summary>LPC_inverse_pred_gain_QA, with the RFC 8251 section 6 overflow check.</summary>
    private static int LpcInversePredGainQA(Span<int> a0, Span<int> a1, int order)
    {
        const int qa = 24;
        Span<int> anew = (order & 1) != 0 ? a1 : a0;
        int invGainQ30 = 1 << 30;
        int rcQ31;
        int rcMult1Q30;
        for (int k = order - 1; k > 0; k--)
        {
            if (anew[k] > ALimitQ24 || anew[k] < -ALimitQ24)
            {
                return 0;
            }
            rcQ31 = -LSHIFT(anew[k], 31 - qa);
            rcMult1Q30 = (1 << 30) - SMMUL(rcQ31, rcQ31);
            int mult2Q = 32 - CLZ32(Abs(rcMult1Q30));
            int rcMult2 = INVERSE32_varQ(rcMult1Q30, mult2Q + 30);
            invGainQ30 = LSHIFT(SMMUL(invGainQ30, rcMult1Q30), 2);

            Span<int> aold = anew;
            anew = (k & 1) != 0 ? a1 : a0;
            for (int n = 0; n < k; n++)
            {
                int tmpQA = SUB_SAT32(aold[n], (int)RSHIFT_ROUND64(SMULL(aold[k - n - 1], rcQ31), 31));
                long tmp64 = RSHIFT_ROUND64(SMULL(tmpQA, rcMult2), mult2Q);
                if (tmp64 > int.MaxValue || tmp64 < int.MinValue)
                {
                    return 0;
                }
                anew[n] = (int)tmp64;
            }
        }

        if (anew[0] > ALimitQ24 || anew[0] < -ALimitQ24)
        {
            return 0;
        }
        rcQ31 = -LSHIFT(anew[0], 31 - qa);
        rcMult1Q30 = (1 << 30) - SMMUL(rcQ31, rcQ31);
        invGainQ30 = LSHIFT(SMMUL(invGainQ30, rcMult1Q30), 2);
        return invGainQ30;
    }

    /// <summary>silk_LPC_inverse_pred_gain: inverse prediction gain in Q30, 0 if unstable.</summary>
    public static int LpcInversePredGain(ReadOnlySpan<short> aQ12, int order)
    {
        const int qa = 24;
        Span<int> a0 = stackalloc int[MaxLpcOrder];
        Span<int> a1 = stackalloc int[MaxLpcOrder];
        Span<int> anew = (order & 1) != 0 ? a1 : a0;
        int dcResp = 0;
        for (int k = 0; k < order; k++)
        {
            dcResp += aQ12[k];
            anew[k] = LSHIFT(aQ12[k], qa - 12);
        }
        if (dcResp >= 4096)
        {
            return 0;
        }
        return LpcInversePredGainQA(a0, a1, order);
    }

    /// <summary>silk_bwexpander (int16 coefficients).</summary>
    public static void Bwexpander(Span<short> ar, int d, int chirpQ16)
    {
        int chirpMinusOneQ16 = chirpQ16 - 65536;
        for (int i = 0; i < d - 1; i++)
        {
            ar[i] = (short)RSHIFT_ROUND(chirpQ16 * ar[i], 16);
            chirpQ16 += RSHIFT_ROUND(chirpQ16 * chirpMinusOneQ16, 16);
        }
        ar[d - 1] = (short)RSHIFT_ROUND(chirpQ16 * ar[d - 1], 16);
    }

    /// <summary>silk_bwexpander_32.</summary>
    public static void Bwexpander32(Span<int> ar, int d, int chirpQ16)
    {
        int chirpMinusOneQ16 = chirpQ16 - 65536;
        for (int i = 0; i < d - 1; i++)
        {
            ar[i] = SMULWW(chirpQ16, ar[i]);
            chirpQ16 += RSHIFT_ROUND(chirpQ16 * chirpMinusOneQ16, 16);
        }
        ar[d - 1] = SMULWW(chirpQ16, ar[d - 1]);
    }

    /// <summary>silk_LPC_analysis_filter: the first d outputs are zero.</summary>
    public static void LpcAnalysisFilter(Span<short> output, ReadOnlySpan<short> input, ReadOnlySpan<short> b, int len, int d)
    {
        for (int ix = d; ix < len; ix++)
        {
            int p = ix - 1;
            int out32Q12 = SMULBB(input[p], b[0]);
            out32Q12 = SMLABB_ovflw(out32Q12, input[p - 1], b[1]);
            out32Q12 = SMLABB_ovflw(out32Q12, input[p - 2], b[2]);
            out32Q12 = SMLABB_ovflw(out32Q12, input[p - 3], b[3]);
            out32Q12 = SMLABB_ovflw(out32Q12, input[p - 4], b[4]);
            out32Q12 = SMLABB_ovflw(out32Q12, input[p - 5], b[5]);
            for (int j = 6; j < d; j += 2)
            {
                out32Q12 = SMLABB_ovflw(out32Q12, input[p - j], b[j]);
                out32Q12 = SMLABB_ovflw(out32Q12, input[p - j - 1], b[j + 1]);
            }
            out32Q12 = SUB32_ovflw(LSHIFT(input[p + 1], 12), out32Q12);
            int out32 = RSHIFT_ROUND(out32Q12, 12);
            output[ix] = (short)SAT16(out32);
        }
        output[..d].Clear();
    }

    /// <summary>silk_sum_sqr_shift.</summary>
    public static void SumSqrShift(out int energy, out int shift, ReadOnlySpan<short> x, int len)
    {
        int nrg = 0;
        int shft = 0;
        int i;
        len--;
        for (i = 0; i < len; i += 2)
        {
            nrg = SMLABB_ovflw(nrg, x[i], x[i]);
            nrg = SMLABB_ovflw(nrg, x[i + 1], x[i + 1]);
            if (nrg < 0)
            {
                nrg = (int)((uint)nrg >> 2);
                shft = 2;
                break;
            }
        }
        for (; i < len; i += 2)
        {
            int nrgTmp = SMULBB(x[i], x[i]);
            nrgTmp = SMLABB_ovflw(nrgTmp, x[i + 1], x[i + 1]);
            nrg = (int)((uint)nrg + ((uint)nrgTmp >> shft));
            if (nrg < 0)
            {
                nrg = (int)((uint)nrg >> 2);
                shft += 2;
            }
        }
        if (i == len)
        {
            int nrgTmp = SMULBB(x[i], x[i]);
            nrg = (int)((uint)nrg + ((uint)nrgTmp >> shft));
        }
        if ((nrg & 0xC0000000) != 0)
        {
            nrg = (int)((uint)nrg >> 2);
            shft += 2;
        }
        shift = shft;
        energy = nrg;
    }
}
