namespace Amql.Inference.Audio.Opus;

/// <summary>
/// A CELT encoder ported from celt_encode_with_ec of RFC 6716 (float build, complexity 5, CBR): pre-emphasis,
/// transient detection with short blocks, forward MDCT, band energies with the two-pass intra/inter coarse
/// choice, tf analysis, spreading decision, dynalloc, allocation trim, PVQ and the final fine-energy pass.
/// Not done: the pitch pre-filter (its flag is always 0), the silence flag (always 0), VBR and the
/// 'custom mode' signalling. Input is 48 kHz float at full scale +-1; the packet layer's TOC byte is not written.
/// </summary>
internal sealed class CeltEncoder
{
    private const int BitRes = CeltRate.BitRes;

    private readonly CeltMode _mode;
    private readonly int _channels;
    private readonly int _overlap;
    private int _start;
    private int _end;

    // Everything below is cleared on a reset.
    private uint _rng;
    private int _spreadDecision;
    private int _tonalAverage;
    private int _lastCodedBands;
    private int _consecTransient;
    private readonly float[] _preemphMemE = new float[2];
    /// <summary>The last <c>overlap</c> pre-emphasised samples of each channel (the next frame's MDCT overlap).</summary>
    private readonly float[] _inMem;
    private readonly float[] _oldBandE;
    private readonly float[] _oldLogE;
    private readonly float[] _oldLogE2;

    public CeltEncoder(int channels)
    {
        if (channels is < 1 or > 2)
        {
            throw new ArgumentOutOfRangeException(nameof(channels));
        }
        _mode = CeltMode.Standard;
        _channels = channels;
        _overlap = _mode.Overlap;
        _start = 0;
        _end = _mode.EffEBands;
        _inMem = new float[channels * _overlap];
        _oldBandE = new float[channels * _mode.NbEBands];
        _oldLogE = new float[channels * _mode.NbEBands];
        _oldLogE2 = new float[channels * _mode.NbEBands];
        Reset();
    }

    /// <summary>
    /// The encoder's delay in samples at 48 kHz: decoded sample <c>t + Delay</c> corresponds to input sample <c>t</c>
    /// (the MDCT overlap; there is no extra look-ahead buffer).
    /// </summary>
    public int Delay => _overlap;

    /// <summary>One past the last coded band: 13 NB, 17 WB, 19 SWB (12 kHz), 21 FB (20 kHz).</summary>
    public int EndBand
    {
        get => _end;
        set
        {
            if (value < 1 || value > _mode.NbEBands)
            {
                throw new ArgumentOutOfRangeException(nameof(value));
            }
            _end = value;
        }
    }

    /// <summary>The range coder state after the last frame (OPUS_GET_FINAL_RANGE); equals the decoder's.</summary>
    public uint FinalRange => _rng;

    /// <summary>OPUS_RESET_STATE.</summary>
    public void Reset()
    {
        _rng = 0;
        _spreadDecision = CeltVq.SpreadNormal;
        _tonalAverage = 256;
        _lastCodedBands = 0;
        _consecTransient = 0;
        Array.Clear(_preemphMemE);
        Array.Clear(_inMem);
        Array.Clear(_oldBandE);
        Array.Fill(_oldLogE, -28.0f);
        Array.Fill(_oldLogE2, -28.0f);
    }

    /// <summary>
    /// Encodes one frame of <paramref name="frameSize"/> (120, 240, 480 or 960) interleaved samples per channel into
    /// exactly <paramref name="nbBytes"/> bytes (2..1275) at output[offset..]. Returns <paramref name="nbBytes"/>, or a
    /// negative Opus error code.
    /// </summary>
    public int Encode(ReadOnlySpan<float> pcm, int frameSize, byte[] output, int offset, int nbBytes)
    {
        CeltMode mode = _mode;
        int nbEBands = mode.NbEBands;
        short[] eBands = mode.EBands;
        int cc = _channels;
        int c = cc;
        int overlap = _overlap;

        if (nbBytes < 2 || nbBytes > 1275)
        {
            return -1;
        }
        int lm;
        for (lm = 0; lm <= mode.MaxLM; lm++)
        {
            if (mode.ShortMdctSize << lm == frameSize)
            {
                break;
            }
        }
        if (lm > mode.MaxLM || pcm.Length < frameSize * cc)
        {
            return -1;
        }
        int M = 1 << lm;
        int n = M * mode.ShortMdctSize;

        byte[] buf = new byte[nbBytes];
        var enc = new RangeEncoder(buf, nbBytes);
        int totalBits = nbBytes * 8;
        int nbAvailableBytes = nbBytes;
        int effectiveBytes = nbBytes;
        int effEnd = Math.Min(_end, mode.EffEBands);

        // Pre-emphasis into [overlap from the previous frame | this frame]
        float[] input = new float[cc * (n + overlap)];
        for (int ch = 0; ch < cc; ch++)
        {
            int inp = ch * (n + overlap);
            Array.Copy(_inMem, ch * overlap, input, inp, overlap);
            inp += overlap;
            float mem = _preemphMemE[ch];
            for (int i = 0; i < n; i++)
            {
                float x = pcm[i * cc + ch] * 32768.0f;
                if (float.IsNaN(x))
                {
                    x = 0;
                }
                x = Math.Max(-65536.0f, Math.Min(65536.0f, x));
                float tmp = mode.Preemph[2] * x;
                input[inp + i] = tmp + mem;
                mem = mode.Preemph[1] * input[inp + i] - mode.Preemph[0] * tmp;
            }
            _preemphMemE[ch] = mem;
            Array.Copy(input, ch * (n + overlap) + n, _inMem, ch * overlap, overlap);
        }

        bool isTransient = false;
        if (lm > 0)
        {
            isTransient = TransientAnalysis(input, n + overlap, cc, overlap);
        }
        isTransient = WriteHeader(enc, totalBits, lm, isTransient);
        int shortBlocks = isTransient ? M : 0;

        // Compute MDCTs
        float[] freq = new float[cc * n];
        ComputeMdcts(shortBlocks, input, freq, cc, lm);

        float[] bandE = new float[nbEBands * cc];
        float[] bandLogE = new float[nbEBands * cc];
        float[] X = new float[c * n];
        CeltEnergy.ComputeBandEnergies(mode, freq, bandE, effEnd, c, M);
        CeltEnergy.Amp2Log2(mode, effEnd, _end, bandE, bandLogE, c);
        // Band normalisation
        CeltEnergy.NormaliseBands(mode, freq, X, bandE, effEnd, c, M);

        Span<int> tfRes = stackalloc int[nbEBands];
        tfRes.Clear();
        int tfSelect = TfAnalysis(mode, effEnd, c, isTransient, tfRes, effectiveBytes, X, n, lm, out int tfSum);
        for (int i = effEnd; i < _end; i++)
        {
            tfRes[i] = tfRes[effEnd - 1];
        }

        float[] error = new float[c * nbEBands];
        QuantCoarseEnergy(enc, effEnd, bandLogE, error, totalBits, c, lm, nbAvailableBytes, isTransient);

        TfEncode(_start, _end, isTransient, tfRes, lm, tfSelect, enc);

        _spreadDecision = CeltVq.SpreadNormal;
        if (enc.Tell() + 4 <= totalBits)
        {
            if (!(shortBlocks != 0 || nbAvailableBytes < 10 * c))
            {
                _spreadDecision = CeltBandEncoder.SpreadingDecision(mode, X, ref _tonalAverage, _spreadDecision, effEnd, c, M);
            }
            enc.Icdf(_spreadDecision, CeltTables.SpreadIcdf, 5);
        }

        Span<int> cap = stackalloc int[nbEBands];
        Span<int> offsets = stackalloc int[nbEBands];
        offsets.Clear();
        CeltRate.InitCaps(mode, cap, lm, c);
        // Dynamic allocation code. Make sure that dynamic allocation can't make us bust the budget
        if (effectiveBytes > 50 && lm >= 1)
        {
            int t1, t2;
            if (lm <= 1)
            {
                t1 = 3;
                t2 = 5;
            }
            else
            {
                t1 = 2;
                t2 = 4;
            }
            for (int i = _start + 1; i < _end - 1; i++)
            {
                float d2 = 2 * bandLogE[i] - bandLogE[i - 1] - bandLogE[i + 1];
                if (c == 2)
                {
                    d2 = .5f * (d2 + 2 * bandLogE[i + nbEBands] - bandLogE[i - 1 + nbEBands] - bandLogE[i + 1 + nbEBands]);
                }
                if (d2 > t1)
                {
                    offsets[i] += 1;
                }
                if (d2 > t2)
                {
                    offsets[i] += 1;
                }
            }
        }
        int dynallocLogp = 6;
        totalBits <<= BitRes;
        int totalBoost = 0;
        int tell = enc.TellFrac();
        for (int i = _start; i < _end; i++)
        {
            int width = c * (eBands[i + 1] - eBands[i]) << lm;
            // quanta is 6 bits, but no more than 1 bit/sample and no less than 1/8 bit/sample
            int quanta = Math.Min(width << BitRes, Math.Max(6 << BitRes, width));
            int dynallocLoopLogp = dynallocLogp;
            int boost = 0;
            int j;
            for (j = 0; tell + (dynallocLoopLogp << BitRes) < totalBits - totalBoost && boost < cap[i]; j++)
            {
                bool flag = j < offsets[i];
                enc.BitLogp(flag, dynallocLoopLogp);
                tell = enc.TellFrac();
                if (!flag)
                {
                    break;
                }
                boost += quanta;
                totalBoost += quanta;
                dynallocLoopLogp = 1;
            }
            // Making dynalloc more likely
            if (j != 0)
            {
                dynallocLogp = Math.Max(2, dynallocLogp - 1);
            }
            offsets[i] = boost;
        }
        int allocTrim = 5;
        if (tell + (6 << BitRes) <= totalBits - totalBoost)
        {
            allocTrim = AllocTrimAnalysis(mode, X, bandLogE, _end, lm, c, n);
            enc.Icdf(allocTrim, CeltTables.TrimIcdf, 7);
        }

        int intensity = 0;
        int dualStereo = 0;
        if (c == 2)
        {
            // Always use MS for 2.5 ms frames until we can do a better analysis
            if (lm != 0)
            {
                dualStereo = StereoAnalysis(mode, X, lm, n) ? 1 : 0;
            }
            // Account for coarse energy; effectiveRate in kb/s
            int effectiveRate = (8 * effectiveBytes - 80) >> lm;
            effectiveRate = 2 * effectiveRate / 5;
            intensity = effectiveRate < 35 ? 8 : effectiveRate < 50 ? 12 : effectiveRate < 68 ? 16 : effectiveRate < 84 ? 18
                : effectiveRate < 102 ? 19 : effectiveRate < 130 ? 20 : 100;
            intensity = Math.Min(_end, Math.Max(_start, intensity));
        }

        // Bit allocation
        Span<int> fineQuant = stackalloc int[nbEBands];
        Span<int> pulses = stackalloc int[nbEBands];
        Span<int> finePriority = stackalloc int[nbEBands];
        fineQuant.Clear();
        pulses.Clear();
        finePriority.Clear();

        // bits = packet size - where we are - safety
        int bits = (nbBytes * 8 << BitRes) - enc.TellFrac() - 1;
        int antiCollapseRsv = isTransient && lm >= 2 && bits >= (lm + 2) << BitRes ? 1 << BitRes : 0;
        bits -= antiCollapseRsv;
        int codedBands = CeltRate.ComputeAllocation(mode, _start, _end, offsets, cap, allocTrim, ref intensity, ref dualStereo,
            bits, out int balance, pulses, fineQuant, finePriority, c, lm, enc, _lastCodedBands);
        _lastCodedBands = codedBands;

        CeltEnergy.QuantFineEnergy(mode, _start, _end, _oldBandE, error, fineQuant, enc, c);

        // Residual quantisation
        CeltBandEncoder.QuantAllBands(mode, _start, _end, X, n, c, bandE, pulses, shortBlocks, _spreadDecision, dualStereo,
            intensity, tfRes, nbBytes * (8 << BitRes) - antiCollapseRsv, balance, enc, lm, codedBands);

        if (antiCollapseRsv > 0)
        {
            bool antiCollapseOn = _consecTransient < 2;
            enc.Bits(antiCollapseOn ? 1u : 0u, 1);
        }
        CeltEnergy.QuantEnergyFinalise(mode, _start, _end, _oldBandE, error, fineQuant, finePriority, nbBytes * 8 - enc.Tell(), enc, c);

        if (!isTransient)
        {
            Array.Copy(_oldLogE, _oldLogE2, cc * nbEBands);
            Array.Copy(_oldBandE, _oldLogE, cc * nbEBands);
        }
        else
        {
            for (int i = 0; i < cc * nbEBands; i++)
            {
                _oldLogE[i] = Math.Min(_oldLogE[i], _oldBandE[i]);
            }
        }
        // In case start or end were to change
        for (int ch = 0; ch < cc; ch++)
        {
            for (int i = 0; i < _start; i++)
            {
                _oldBandE[ch * nbEBands + i] = 0;
                _oldLogE[ch * nbEBands + i] = _oldLogE2[ch * nbEBands + i] = -28.0f;
            }
            for (int i = _end; i < nbEBands; i++)
            {
                _oldBandE[ch * nbEBands + i] = 0;
                _oldLogE[ch * nbEBands + i] = _oldLogE2[ch * nbEBands + i] = -28.0f;
            }
        }
        _consecTransient = isTransient ? _consecTransient + 1 : 0;
        _rng = enc.Range;
        // If there's any room left (can only happen for very high rates), it's already filled with zeros
        enc.Done();
        if (enc.Error)
        {
            return -3;
        }
        Array.Copy(buf, 0, output, offset, nbBytes);
        _ = tfSum;
        return nbBytes;
    }

    /// <summary>
    /// The symbols before the coarse energy: silence (always 0), post-filter (always off) and the transient flag
    /// when it fits. Returns the transient flag as coded (false when it did not fit).
    /// </summary>
    private bool WriteHeader(RangeEncoder enc, int totalBits, int lm, bool isTransient)
    {
        if (enc.Tell() == 1)
        {
            enc.BitLogp(false, 15);
        }
        if (_start == 0 && enc.Tell() + 16 <= totalBits)
        {
            enc.BitLogp(false, 1);
        }
        if (lm > 0 && enc.Tell() + 3 <= totalBits)
        {
            enc.BitLogp(isTransient, 3);
            return isTransient;
        }
        return false;
    }

    /// <summary>
    /// quant_coarse_energy with the reference's two-pass choice (complexity >= 4): intra and inter coding are tried
    /// on scratch encoders replaying the same header, and the cheaper (or less clamped) one is written for real.
    /// </summary>
    private void QuantCoarseEnergy(RangeEncoder enc, int effEnd, ReadOnlySpan<float> bandLogE, float[] error, int budget,
        int c, int lm, int nbAvailableBytes, bool isTransient)
    {
        CeltMode mode = _mode;
        int nb = mode.NbEBands;
        int len = c * nb;
        bool twoPass = true;
        bool intra = false;
        int tell = enc.Tell();
        if (tell + 3 > budget)
        {
            twoPass = intra = false;
        }
        float maxDecay = Math.Min(16.0f, .125f * nbAvailableBytes);

        if (twoPass)
        {
            int bytes = enc.Storage;
            var trialIntra = new RangeEncoder(new byte[bytes], bytes);
            WriteHeader(trialIntra, budget, lm, isTransient);
            float[] oldIntra = (float[])_oldBandE.Clone();
            float[] errIntra = new float[len];
            int badness1 = CeltEnergy.QuantCoarseEnergyImpl(mode, _start, _end, bandLogE, oldIntra, budget, tell, true, errIntra,
                trialIntra, c, lm, maxDecay);
            int tellIntra = trialIntra.TellFrac();

            var trialInter = new RangeEncoder(new byte[bytes], bytes);
            WriteHeader(trialInter, budget, lm, isTransient);
            float[] oldInter = (float[])_oldBandE.Clone();
            float[] errInter = new float[len];
            int badness2 = CeltEnergy.QuantCoarseEnergyImpl(mode, _start, _end, bandLogE, oldInter, budget, tell, false, errInter,
                trialInter, c, lm, maxDecay);
            const int IntraBias = 0; // budget * delayedIntra * loss_rate / (C*512) with no expected loss
            if (badness1 < badness2 || (badness1 == badness2 && trialInter.TellFrac() + IntraBias > tellIntra))
            {
                intra = true;
            }
        }
        CeltEnergy.QuantCoarseEnergyImpl(mode, _start, _end, bandLogE, _oldBandE, budget, tell, intra, error, enc, c, lm, maxDecay);
        _ = effEnd;
    }

    /// <summary>Applies the window and computes the MDCT for all sub-frames and channels (interleaving short blocks).</summary>
    private void ComputeMdcts(int shortBlocks, float[] input, float[] freq, int c, int lm)
    {
        CeltMode mode = _mode;
        int overlap = _overlap;
        int n = mode.ShortMdctSize << lm;
        int B = 1;
        if (shortBlocks != 0)
        {
            n = mode.ShortMdctSize;
            B = shortBlocks;
        }
        for (int ch = 0; ch < c; ch++)
        {
            for (int b = 0; b < B; b++)
            {
                // Interleaving the sub-frames while doing the MDCTs
                mode.Mdct.Forward(input.AsSpan(ch * (B * n + overlap) + b * n), freq.AsSpan(b + ch * n * B), mode.Window, overlap,
                    shortBlocks != 0 ? mode.MaxLM : mode.MaxLM - lm, B);
            }
        }
    }

    /// <summary>transient_analysis: a high-passed peak envelope that jumps or falls off by enough means a transient.</summary>
    private static bool TransientAnalysis(float[] input, int len, int c, int overlap)
    {
        float[] tmp = new float[len];
        float mem0 = 0, mem1 = 0;
        bool isTransient = false;
        int block = overlap / 2;
        int n = len / block;
        float[] bins = new float[n];
        if (c == 1)
        {
            Array.Copy(input, tmp, len);
        }
        else
        {
            for (int i = 0; i < len; i++)
            {
                tmp[i] = input[i] + input[i + len];
            }
        }

        // High-pass filter: (1 - 2*z^-1 + z^-2) / (1 - z^-1 + .5*z^-2)
        for (int i = 0; i < len; i++)
        {
            float x = tmp[i];
            float y = mem0 + x;
            mem0 = mem1 + y - 2 * x;
            mem1 = x - .5f * y;
            tmp[i] = y;
        }
        // First few samples are bad because we don't propagate the memory
        for (int i = 0; i < 12; i++)
        {
            tmp[i] = 0;
        }

        for (int i = 0; i < n; i++)
        {
            float maxAbs = 0;
            for (int j = 0; j < block; j++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(tmp[i * block + j]));
            }
            bins[i] = maxAbs;
        }
        for (int i = 0; i < n; i++)
        {
            int conseq = 0;
            float t1 = .15f * bins[i];
            float t2 = .4f * bins[i];
            float t3 = .15f * bins[i];
            for (int j = 0; j < i; j++)
            {
                if (bins[j] < t1)
                {
                    conseq++;
                }
                if (bins[j] < t2)
                {
                    conseq++;
                }
                else
                {
                    conseq = 0;
                }
            }
            if (conseq >= 3)
            {
                isTransient = true;
            }
            conseq = 0;
            for (int j = i + 1; j < n; j++)
            {
                if (bins[j] < t3)
                {
                    conseq++;
                }
                else
                {
                    conseq = 0;
                }
            }
            if (conseq >= 7)
            {
                isTransient = true;
            }
        }
        return isTransient;
    }

    private static float L1Metric(ReadOnlySpan<float> tmp, int n, int lm, int width)
    {
        ReadOnlySpan<float> sqrtM1 = [1.0f, .70710678f, 0.5f, 0.35355339f];
        float l1 = 0;
        for (int i = 0; i < 1 << lm; i++)
        {
            float l2 = 0;
            for (int j = 0; j < n >> lm; j++)
            {
                l2 += tmp[(j << lm) + i] * tmp[(j << lm) + i];
            }
            l1 += MathF.Sqrt(l2);
        }
        l1 = sqrtM1[lm] * l1;
        float bias = width == 1 ? .12f * lm : width == 2 ? .05f * lm : .02f * lm;
        return l1 + bias * l1;
    }

    /// <summary>tf_analysis: per band, the time-frequency resolution change minimising an L1 sparsity metric (Viterbi-smoothed).</summary>
    private static int TfAnalysis(CeltMode m, int len, int c, bool isTransient, Span<int> tfRes, int nbCompressedBytes,
        ReadOnlySpan<float> x, int n0, int lm, out int tfSum)
    {
        int t = isTransient ? 1 : 0;
        if (nbCompressedBytes < 15 * c)
        {
            tfSum = 0;
            for (int i = 0; i < len; i++)
            {
                tfRes[i] = t;
            }
            return 0;
        }
        int lambda = nbCompressedBytes < 40 ? 12 : nbCompressedBytes < 60 ? 6 : nbCompressedBytes < 100 ? 4 : 3;

        Span<int> metric = stackalloc int[len];
        Span<int> path0 = stackalloc int[len];
        Span<int> path1 = stackalloc int[len];
        float[] tmp = new float[(m.EBands[len] - m.EBands[len - 1]) << lm];

        tfSum = 0;
        for (int i = 0; i < len; i++)
        {
            int bestLevel = 0;
            int n = (m.EBands[i + 1] - m.EBands[i]) << lm;
            for (int j = 0; j < n; j++)
            {
                tmp[j] = x[j + (m.EBands[i] << lm)];
            }
            // Just add the right channel if we're in stereo
            if (c == 2)
            {
                for (int j = 0; j < n; j++)
                {
                    tmp[j] += x[n0 + j + (m.EBands[i] << lm)];
                }
            }
            float l1 = L1Metric(tmp, n, isTransient ? lm : 0, n >> lm);
            float bestL1 = l1;
            for (int k = 0; k < lm; k++)
            {
                int B = isTransient ? lm - k - 1 : k + 1;
                if (isTransient)
                {
                    CeltBandDecoder.Haar1(tmp, n >> (lm - k), 1 << (lm - k));
                }
                else
                {
                    CeltBandDecoder.Haar1(tmp, n >> k, 1 << k);
                }
                l1 = L1Metric(tmp, n, B, n >> lm);
                if (l1 < bestL1)
                {
                    bestL1 = l1;
                    bestLevel = k + 1;
                }
            }
            metric[i] = isTransient ? bestLevel : -bestLevel;
            tfSum += metric[i];
        }
        // NOTE: Future optimized implementations could detect extreme transients and set tf_select = 1 but so far
        // we have not found a reliable way of making this useful
        int tfSelect = 0;

        int cost0 = 0;
        int cost1 = isTransient ? 0 : lambda;
        // Viterbi forward pass
        for (int i = 1; i < len; i++)
        {
            int curr0, curr1;
            int from0 = cost0;
            int from1 = cost1 + lambda;
            if (from0 < from1)
            {
                curr0 = from0;
                path0[i] = 0;
            }
            else
            {
                curr0 = from1;
                path0[i] = 1;
            }
            from0 = cost0 + lambda;
            from1 = cost1;
            if (from0 < from1)
            {
                curr1 = from0;
                path1[i] = 0;
            }
            else
            {
                curr1 = from1;
                path1[i] = 1;
            }
            cost0 = curr0 + Math.Abs(metric[i] - CeltTables.TfSelectTable[lm * 8 + 4 * t + 2 * tfSelect + 0]);
            cost1 = curr1 + Math.Abs(metric[i] - CeltTables.TfSelectTable[lm * 8 + 4 * t + 2 * tfSelect + 1]);
        }
        tfRes[len - 1] = cost0 < cost1 ? 0 : 1;
        // Viterbi backward pass to check the decisions
        for (int i = len - 2; i >= 0; i--)
        {
            tfRes[i] = tfRes[i + 1] == 1 ? path1[i + 1] : path0[i + 1];
        }
        return tfSelect;
    }

    private static void TfEncode(int start, int end, bool isTransient, Span<int> tfRes, int lm, int tfSelect, RangeEncoder enc)
    {
        uint budget = (uint)enc.Storage * 8;
        uint tell = (uint)enc.Tell();
        int logp = isTransient ? 2 : 4;
        int t = isTransient ? 1 : 0;
        // Reserve space to code the tf_select decision.
        int tfSelectRsv = lm > 0 && tell + logp + 1 <= budget ? 1 : 0;
        budget -= (uint)tfSelectRsv;
        int curr = 0, tfChanged = 0;
        for (int i = start; i < end; i++)
        {
            if (tell + logp <= budget)
            {
                enc.BitLogp((tfRes[i] ^ curr) != 0, logp);
                tell = (uint)enc.Tell();
                curr = tfRes[i];
                tfChanged |= curr;
            }
            else
            {
                tfRes[i] = curr;
            }
            logp = isTransient ? 4 : 5;
        }
        // Only code tf_select if it would actually make a difference.
        if (tfSelectRsv != 0
            && CeltTables.TfSelectTable[lm * 8 + 4 * t + 0 + tfChanged] != CeltTables.TfSelectTable[lm * 8 + 4 * t + 2 + tfChanged])
        {
            enc.BitLogp(tfSelect != 0, 1);
        }
        else
        {
            tfSelect = 0;
        }
        for (int i = start; i < end; i++)
        {
            tfRes[i] = CeltTables.TfSelectTable[lm * 8 + 4 * t + 2 * tfSelect + tfRes[i]];
        }
    }

    /// <summary>alloc_trim_analysis: tilt of the allocation from the spectral tilt (and stereo correlation).</summary>
    private static int AllocTrimAnalysis(CeltMode m, ReadOnlySpan<float> x, ReadOnlySpan<float> bandLogE, int end, int lm, int c, int n0)
    {
        float diff = 0;
        int trimIndex = 5;
        if (c == 2)
        {
            float sum = 0;
            // Compute inter-channel correlation for low frequencies
            for (int i = 0; i < 8; i++)
            {
                float partial = 0;
                for (int j = m.EBands[i] << lm; j < m.EBands[i + 1] << lm; j++)
                {
                    partial += x[j] * x[n0 + j];
                }
                sum += partial;
            }
            sum = 1.0f / 8 * sum;
            if (sum > .995f)
            {
                trimIndex -= 4;
            }
            else if (sum > .92f)
            {
                trimIndex -= 3;
            }
            else if (sum > .85f)
            {
                trimIndex -= 2;
            }
            else if (sum > .8f)
            {
                trimIndex -= 1;
            }
        }

        // Estimate spectral tilt
        for (int ch = 0; ch < c; ch++)
        {
            for (int i = 0; i < end - 1; i++)
            {
                diff += bandLogE[i + ch * m.NbEBands] * (2 + 2 * i - m.NbEBands);
            }
        }
        // We divide by two here to avoid making the tilt larger for stereo as a result of a bug in the loop above
        diff /= 2 * c * (end - 1);
        if (diff > 2.0f)
        {
            trimIndex--;
        }
        if (diff > 8.0f)
        {
            trimIndex--;
        }
        if (diff < -4.0f)
        {
            trimIndex++;
        }
        if (diff < -10.0f)
        {
            trimIndex++;
        }
        return Math.Clamp(trimIndex, 0, 10);
    }

    /// <summary>stereo_analysis: true (dual stereo) when L/R is cheaper than M/S by an L1 entropy model.</summary>
    private static bool StereoAnalysis(CeltMode m, ReadOnlySpan<float> x, int lm, int n0)
    {
        float sumLR = 1e-15f, sumMS = 1e-15f;
        // Use the L1 norm to model the entropy of the L/R signal vs the M/S signal
        for (int i = 0; i < 13; i++)
        {
            for (int j = m.EBands[i] << lm; j < m.EBands[i + 1] << lm; j++)
            {
                float l = x[j];
                float r = x[n0 + j];
                float mm = l + r;
                float s = l - r;
                sumLR += Math.Abs(l) + Math.Abs(r);
                sumMS += Math.Abs(mm) + Math.Abs(s);
            }
        }
        sumMS = 0.707107f * sumMS;
        int thetas = 13;
        // We don't need thetas for lower bands with LM<=1
        if (lm <= 1)
        {
            thetas -= 8;
        }
        return ((m.EBands[13] << (lm + 1)) + thetas) * sumMS > (m.EBands[13] << (lm + 1)) * sumLR;
    }
}
