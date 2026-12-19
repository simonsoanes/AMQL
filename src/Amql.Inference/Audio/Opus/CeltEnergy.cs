namespace Amql.Inference.Audio.Opus;

/// <summary>
/// Band energy quantisation (quant_bands.c and laplace.c, float build; RFC 6716 section 4.3.2), both directions: coarse
/// energy with a Laplace model and inter/intra prediction, fine energy in raw bits, the final pass that
/// spends leftover bits, and the log2 to linear conversion. Energies are log2 units (1.0 = 6 dB).
/// </summary>
internal static class CeltEnergy
{
    private const int LaplaceLogMinP = 0;
    private const int LaplaceMinP = 1 << LaplaceLogMinP;
    private const int LaplaceNMin = 16;

    private static uint LaplaceGetFreq1(uint fs0, int decay)
    {
        uint ft = 32768 - LaplaceMinP * (2 * LaplaceNMin) - fs0;
        return ft * (uint)(16384 - decay) >> 15;
    }

    public static int LaplaceDecode(RangeDecoder dec, uint fs, int decay)
    {
        int val = 0;
        uint fm = dec.DecodeBin(15);
        uint fl = 0;
        if (fm >= fs)
        {
            val++;
            fl = fs;
            fs = LaplaceGetFreq1(fs, decay) + LaplaceMinP;
            // Search the decaying part of the PDF.
            while (fs > LaplaceMinP && fm >= fl + 2 * fs)
            {
                fs *= 2;
                fl += fs;
                fs = (uint)((int)(fs - 2 * LaplaceMinP) * decay >> 15);
                fs += LaplaceMinP;
                val++;
            }
            // Everything beyond that has probability LAPLACE_MINP.
            if (fs <= LaplaceMinP)
            {
                int di = (int)((fm - fl) >> (LaplaceLogMinP + 1));
                val += di;
                fl += (uint)(2 * di * LaplaceMinP);
            }
            if (fm < fl + fs)
            {
                val = -val;
            }
            else
            {
                fl += fs;
            }
        }
        dec.Update(fl, Math.Min(fl + fs, 32768u), 32768);
        return val;
    }

    /// <summary>ec_laplace_encode; <paramref name="value"/> is clamped to what the model can represent.</summary>
    public static void LaplaceEncode(RangeEncoder enc, ref int value, uint fs, int decay)
    {
        uint fl = 0;
        int val = value;
        if (val != 0)
        {
            int s = val < 0 ? -1 : 0;
            val = (val + s) ^ s;
            fl = fs;
            fs = LaplaceGetFreq1(fs, decay);
            // Search the decaying part of the PDF.
            int i;
            for (i = 1; fs > 0 && i < val; i++)
            {
                fs *= 2;
                fl += fs + 2 * LaplaceMinP;
                fs = (uint)((int)fs * decay >> 15);
            }
            // Everything beyond that has probability LAPLACE_MINP.
            if (fs == 0)
            {
                int ndiMax = (int)(32768 - fl + LaplaceMinP - 1) >> LaplaceLogMinP;
                ndiMax = (ndiMax - s) >> 1;
                int di = Math.Min(val - i, ndiMax - 1);
                fl += (uint)((2 * di + 1 + s) * LaplaceMinP);
                fs = Math.Min((uint)LaplaceMinP, 32768 - fl);
                value = (i + di + s) ^ s;
            }
            else
            {
                fs += LaplaceMinP;
                fl += fs & (uint)~s;
            }
        }
        enc.EncodeBin(fl, fl + fs, 15);
    }

    /// <summary>
    /// quant_coarse_energy_impl: codes the intra flag (if it fits) and the coarse (6 dB) band energies, updating
    /// <paramref name="oldEBands"/> as the decoder will and leaving the remainder in <paramref name="error"/>.
    /// Returns a "badness" count of how far the budget forced the steps away from the ideal ones.
    /// </summary>
    public static int QuantCoarseEnergyImpl(CeltMode m, int start, int end, ReadOnlySpan<float> eBands, Span<float> oldEBands,
        int budget, int tell, bool intra, Span<float> error, RangeEncoder enc, int c, int lm, float maxDecay)
    {
        int probBase = (lm * 2 + (intra ? 1 : 0)) * 42;
        byte[] probModel = CeltTables.EProbModel;
        int badness = 0;
        Span<float> prev = stackalloc float[2];
        prev.Clear();
        float coef, beta;

        if (tell + 3 <= budget)
        {
            enc.BitLogp(intra, 3);
        }
        if (intra)
        {
            coef = 0;
            beta = CeltTables.BetaIntra;
        }
        else
        {
            beta = CeltTables.BetaCoef[lm];
            coef = CeltTables.PredCoef[lm];
        }

        // Encode at a fixed coarse resolution
        for (int i = start; i < end; i++)
        {
            int ch = 0;
            do
            {
                int idx = i + ch * m.NbEBands;
                float x = eBands[idx];
                float oldE = Math.Max(-9.0f, oldEBands[idx]);
                float f = x - coef * oldE - prev[ch];
                // Rounding to nearest integer here is really important!
                int qi = (int)MathF.Floor(.5f + f);
                float decayBound = Math.Max(-28.0f, oldEBands[idx]) - maxDecay;
                // Prevent the energy from going down too quickly (e.g. for bands that have just one bin)
                if (qi < 0 && x < decayBound)
                {
                    qi += (int)(decayBound - x);
                    if (qi > 0)
                    {
                        qi = 0;
                    }
                }
                int qi0 = qi;
                // If we don't have enough bits to encode all the energy, just assume something safe.
                tell = enc.Tell();
                int bitsLeft = budget - tell - 3 * c * (end - i);
                if (i != start && bitsLeft < 30)
                {
                    if (bitsLeft < 24)
                    {
                        qi = Math.Min(1, qi);
                    }
                    if (bitsLeft < 16)
                    {
                        qi = Math.Max(-1, qi);
                    }
                }
                if (budget - tell >= 15)
                {
                    int pi = 2 * Math.Min(i, 20);
                    LaplaceEncode(enc, ref qi, (uint)(probModel[probBase + pi] << 7), probModel[probBase + pi + 1] << 6);
                }
                else if (budget - tell >= 2)
                {
                    qi = Math.Max(-1, Math.Min(qi, 1));
                    enc.Icdf(2 * qi ^ -(qi < 0 ? 1 : 0), CeltTables.SmallEnergyIcdf, 2);
                }
                else if (budget - tell >= 1)
                {
                    qi = Math.Min(0, qi);
                    enc.BitLogp(qi != 0, 1);
                }
                else
                {
                    qi = -1;
                }
                error[idx] = f - qi;
                badness += Math.Abs(qi0 - qi);
                float q = qi;

                float tmp = coef * oldE + prev[ch] + q;
                oldEBands[idx] = tmp;
                prev[ch] = prev[ch] + q - beta * q;
            }
            while (++ch < c);
        }
        return badness;
    }

    public static void QuantFineEnergy(CeltMode m, int start, int end, Span<float> oldEBands, Span<float> error, ReadOnlySpan<int> fineQuant, RangeEncoder enc, int c)
    {
        for (int i = start; i < end; i++)
        {
            int frac = 1 << fineQuant[i];
            if (fineQuant[i] <= 0)
            {
                continue;
            }
            int ch = 0;
            do
            {
                int idx = i + ch * m.NbEBands;
                int q2 = (int)MathF.Floor((error[idx] + .5f) * frac);
                if (q2 > frac - 1)
                {
                    q2 = frac - 1;
                }
                if (q2 < 0)
                {
                    q2 = 0;
                }
                enc.Bits((uint)q2, fineQuant[i]);
                float offset = (q2 + .5f) * (1 << (14 - fineQuant[i])) * (1.0f / 16384) - .5f;
                oldEBands[idx] += offset;
                error[idx] -= offset;
            }
            while (++ch < c);
        }
    }

    public static void QuantEnergyFinalise(CeltMode m, int start, int end, Span<float> oldEBands, ReadOnlySpan<float> error,
        ReadOnlySpan<int> fineQuant, ReadOnlySpan<int> finePriority, int bitsLeft, RangeEncoder enc, int c)
    {
        // Use up the remaining bits
        for (int prio = 0; prio < 2; prio++)
        {
            for (int i = start; i < end && bitsLeft >= c; i++)
            {
                if (fineQuant[i] >= CeltRate.MaxFineBits || finePriority[i] != prio)
                {
                    continue;
                }
                int ch = 0;
                do
                {
                    int idx = i + ch * m.NbEBands;
                    int q2 = error[idx] < 0 ? 0 : 1;
                    enc.Bits((uint)q2, 1);
                    float offset = (q2 - .5f) * (1 << (14 - fineQuant[i] - 1)) * (1.0f / 16384);
                    oldEBands[idx] += offset;
                    bitsLeft--;
                }
                while (++ch < c);
            }
        }
    }

    /// <summary>compute_band_energies (float): the root energy of each band.</summary>
    public static void ComputeBandEnergies(CeltMode m, ReadOnlySpan<float> x, Span<float> bandE, int end, int c, int M)
    {
        short[] eBands = m.EBands;
        int n = M * m.ShortMdctSize;
        for (int ch = 0; ch < c; ch++)
        {
            for (int i = 0; i < end; i++)
            {
                float sum = 1e-27f;
                for (int j = M * eBands[i]; j < M * eBands[i + 1]; j++)
                {
                    sum += x[j + ch * n] * x[j + ch * n];
                }
                bandE[i + ch * m.NbEBands] = MathF.Sqrt(sum);
            }
        }
    }

    /// <summary>normalise_bands (float): each band scaled to unit energy.</summary>
    public static void NormaliseBands(CeltMode m, ReadOnlySpan<float> freq, Span<float> x, ReadOnlySpan<float> bandE, int end, int c, int M)
    {
        short[] eBands = m.EBands;
        int n = M * m.ShortMdctSize;
        for (int ch = 0; ch < c; ch++)
        {
            for (int i = 0; i < end; i++)
            {
                float g = 1.0f / (1e-27f + bandE[i + ch * m.NbEBands]);
                for (int j = M * eBands[i]; j < M * eBands[i + 1]; j++)
                {
                    x[j + ch * n] = freq[j + ch * n] * g;
                }
            }
        }
    }

    /// <summary>amp2Log2: log2 band energies relative to the band means; bands past effEnd get -14.</summary>
    public static void Amp2Log2(CeltMode m, int effEnd, int end, ReadOnlySpan<float> bandE, Span<float> bandLogE, int c)
    {
        for (int ch = 0; ch < c; ch++)
        {
            for (int i = 0; i < effEnd; i++)
            {
                bandLogE[i + ch * m.NbEBands] = CeltMath.Log2(bandE[i + ch * m.NbEBands]) - CeltTables.EMeans[i];
            }
            for (int i = effEnd; i < end; i++)
            {
                bandLogE[ch * m.NbEBands + i] = -14.0f;
            }
        }
    }

    public static void UnquantCoarseEnergy(CeltMode m, int start, int end, float[] oldEBands, bool intra, RangeDecoder dec, int c, int lm)
    {
        int probBase = (lm * 2 + (intra ? 1 : 0)) * 42;
        byte[] probModel = CeltTables.EProbModel;
        Span<float> prev = stackalloc float[2];
        prev.Clear();
        float coef, beta;
        if (intra)
        {
            coef = 0;
            beta = CeltTables.BetaIntra;
        }
        else
        {
            beta = CeltTables.BetaCoef[lm];
            coef = CeltTables.PredCoef[lm];
        }

        int budget = dec.Storage * 8;

        // Decode at a fixed coarse resolution
        for (int i = start; i < end; i++)
        {
            int ch = 0;
            do
            {
                int qi;
                int tell = dec.Tell();
                if (budget - tell >= 15)
                {
                    int pi = 2 * Math.Min(i, 20);
                    qi = LaplaceDecode(dec, (uint)(probModel[probBase + pi] << 7), probModel[probBase + pi + 1] << 6);
                }
                else if (budget - tell >= 2)
                {
                    qi = dec.Icdf(CeltTables.SmallEnergyIcdf, 2);
                    qi = (qi >> 1) ^ -(qi & 1);
                }
                else if (budget - tell >= 1)
                {
                    qi = dec.BitLogp(1) ? -1 : 0;
                }
                else
                {
                    qi = -1;
                }
                float q = qi;

                int idx = i + ch * m.NbEBands;
                oldEBands[idx] = Math.Max(-9.0f, oldEBands[idx]);
                float tmp = coef * oldEBands[idx] + prev[ch] + q;
                oldEBands[idx] = tmp;
                prev[ch] = prev[ch] + q - beta * q;
            }
            while (++ch < c);
        }
    }

    public static void UnquantFineEnergy(CeltMode m, int start, int end, float[] oldEBands, ReadOnlySpan<int> fineQuant, RangeDecoder dec, int c)
    {
        for (int i = start; i < end; i++)
        {
            if (fineQuant[i] <= 0)
            {
                continue;
            }
            int ch = 0;
            do
            {
                int q2 = (int)dec.Bits(fineQuant[i]);
                float offset = (q2 + .5f) * (1 << (14 - fineQuant[i])) * (1.0f / 16384) - .5f;
                oldEBands[i + ch * m.NbEBands] += offset;
            }
            while (++ch < c);
        }
    }

    public static void UnquantEnergyFinalise(CeltMode m, int start, int end, float[] oldEBands, ReadOnlySpan<int> fineQuant,
        ReadOnlySpan<int> finePriority, int bitsLeft, RangeDecoder dec, int c)
    {
        // Use up the remaining bits
        for (int prio = 0; prio < 2; prio++)
        {
            for (int i = start; i < end && bitsLeft >= c; i++)
            {
                if (fineQuant[i] >= CeltRate.MaxFineBits || finePriority[i] != prio)
                {
                    continue;
                }
                int ch = 0;
                do
                {
                    int q2 = (int)dec.Bits(1);
                    float offset = (q2 - .5f) * (1 << (14 - fineQuant[i] - 1)) * (1.0f / 16384);
                    oldEBands[i + ch * m.NbEBands] += offset;
                    bitsLeft--;
                }
                while (++ch < c);
            }
        }
    }

    /// <summary>log2Amp: linear band amplitudes from log2 energies, with the RFC 8251 section 8 cap at 2^32.</summary>
    public static void Log2Amp(CeltMode m, int start, int end, Span<float> eBands, ReadOnlySpan<float> oldEBands, int c)
    {
        int ch = 0;
        do
        {
            int i;
            for (i = 0; i < start; i++)
            {
                eBands[i + ch * m.NbEBands] = 0;
            }
            for (; i < end; i++)
            {
                float lg = oldEBands[i + ch * m.NbEBands] + CeltTables.EMeans[i];
                lg = Math.Min(32.0f, lg);
                eBands[i + ch * m.NbEBands] = CeltMath.Exp2(lg);
            }
            for (; i < m.NbEBands; i++)
            {
                eBands[i + ch * m.NbEBands] = 0;
            }
        }
        while (++ch < c);
    }
}

/// <summary>The float build's math helpers (mathops.h without FLOAT_APPROX).</summary>
internal static class CeltMath
{
    public static float Exp2(float x) => (float)Math.Exp(0.6931471805599453094 * x);

    public static float Log2(float x) => (float)(1.442695040888963387 * Math.Log(x));

    /// <summary>Floor of the square root, exactly (isqrt32).</summary>
    public static uint ISqrt32(uint val)
    {
        uint g = 0;
        int bshift = (RangeDecoder.ILog(val) - 1) >> 1;
        uint b = 1u << bshift;
        do
        {
            uint t = ((g << 1) + b) << bshift;
            if (t <= val)
            {
                g += b;
                val -= t;
            }
            b >>= 1;
            bshift--;
        }
        while (bshift >= 0);
        return g;
    }

    public static uint LcgRand(uint seed) => 1664525 * seed + 1013904223;

    /// <summary>A cos() approximation that is bit-exact everywhere; it steers the bit allocation.</summary>
    public static int BitexactCos(int x)
    {
        int tmp = (4096 + x * x) >> 13;
        int x2 = tmp;
        x2 = (32767 - x2) + FracMul16(x2, -7651 + FracMul16(x2, 8277 + FracMul16(-626, x2)));
        return 1 + x2;
    }

    public static int BitexactLog2Tan(int isin, int icos)
    {
        int lc = RangeDecoder.ILog((uint)icos);
        int ls = RangeDecoder.ILog((uint)isin);
        icos <<= 15 - lc;
        isin <<= 15 - ls;
        return (ls - lc) * (1 << 11)
            + FracMul16(isin, FracMul16(isin, -2597) + 7932)
            - FracMul16(icos, FracMul16(icos, -2597) + 7932);
    }

    /// <summary>FRAC_MUL16: Q15 product of two 16-bit values with rounding.</summary>
    public static int FracMul16(int a, int b) => (16384 + (short)a * (short)b) >> 15;
}
