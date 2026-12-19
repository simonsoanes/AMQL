using System.Runtime.CompilerServices;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The CELT decoder of RFC 6716 (celt.c, float build) with the RFC 8251 changes: energy cap, hybrid
/// folding and optional intensity phase inversion. 48 kHz output, frames of 2.5 to 20 ms, mono or stereo
/// streams decoded to <c>channels</c> outputs. Output is float at full scale +-1, as opus_decode_float.
/// </summary>
internal sealed class CeltDecoder
{
    private const int DecodeBufferSize = 2048;
    private const int CombFilterMinPeriod = 15;
    private const int BadArg = -1;
    private const int InternalError = -3;

    private readonly CeltMode _mode;
    private readonly int _overlap;
    private readonly int _channels;
    private int _streamChannels;
    private int _start;
    private int _end;

    // Everything below is cleared on a reset.
    private uint _rng;
    private int _error;
    private int _lastPitchIndex;
    private int _lossCount;
    private int _postfilterPeriod;
    private int _postfilterPeriodOld;
    private float _postfilterGain;
    private float _postfilterGainOld;
    private int _postfilterTapset;
    private int _postfilterTapsetOld;
    private readonly float[] _preemphMemD = new float[2];
    /// <summary>Per channel: DECODE_BUFFER_SIZE samples of history, then the MDCT overlap.</summary>
    private readonly float[] _decodeMem;
    private readonly float[] _lpc;
    private readonly float[] _oldBandE;
    private readonly float[] _oldLogE;
    private readonly float[] _oldLogE2;
    private readonly float[] _backgroundLogE;

    public CeltDecoder(int channels)
    {
        if (channels is < 1 or > 2)
        {
            throw new ArgumentOutOfRangeException(nameof(channels));
        }
        _mode = CeltMode.Standard;
        _overlap = _mode.Overlap;
        _channels = channels;
        _streamChannels = channels;
        _start = 0;
        _end = _mode.EffEBands;
        // Two spare samples at the end: with no post-filter yet (period 0) the concealment's comb filter reads
        // x[i+2] just past the last channel's overlap (with gain 0), as the reference reads into its next array.
        _decodeMem = new float[channels * (DecodeBufferSize + _overlap) + 2];
        _lpc = new float[channels * CeltLpc.LpcOrder];
        _oldBandE = new float[2 * _mode.NbEBands];
        _oldLogE = new float[2 * _mode.NbEBands];
        _oldLogE2 = new float[2 * _mode.NbEBands];
        _backgroundLogE = new float[2 * _mode.NbEBands];
        Reset();
    }

    /// <summary>First coded band (CELT_SET_START_BAND): 17 in hybrid mode, 0 otherwise.</summary>
    public int StartBand
    {
        get => _start;
        set
        {
            if (value < 0 || value >= _mode.NbEBands)
            {
                throw new ArgumentOutOfRangeException(nameof(value));
            }
            _start = value;
        }
    }

    /// <summary>One past the last coded band (CELT_SET_END_BAND): 13 NB, 17 WB, 19 SWB, 21 FB.</summary>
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

    /// <summary>Channels coded in the stream (CELT_SET_CHANNELS); the output always has the constructor's channel count.</summary>
    public int StreamChannels
    {
        get => _streamChannels;
        set
        {
            if (value is < 1 or > 2)
            {
                throw new ArgumentOutOfRangeException(nameof(value));
            }
            _streamChannels = value;
        }
    }

    /// <summary>Skip the 180-degree intensity phase inversion (RFC 8251 section 10; the 'm' test vectors).</summary>
    public bool PhaseInversionDisabled { get; set; }

    /// <summary>The range coder state after the last decoded frame (OPUS_GET_FINAL_RANGE).</summary>
    public uint FinalRange => _rng;

    /// <summary>Set when a frame's range decoder reported an error (CELT_GET_AND_CLEAR_ERROR).</summary>
    public bool GetAndClearError()
    {
        bool e = _error != 0;
        _error = 0;
        return e;
    }

    /// <summary>The current post-filter period (OPUS_GET_PITCH).</summary>
    public int Pitch => _postfilterPeriod;

    /// <summary>OPUS_RESET_STATE.</summary>
    public void Reset()
    {
        _rng = 0;
        _error = 0;
        _lastPitchIndex = 0;
        _lossCount = 0;
        _postfilterPeriod = 0;
        _postfilterPeriodOld = 0;
        _postfilterGain = 0;
        _postfilterGainOld = 0;
        _postfilterTapset = 0;
        _postfilterTapsetOld = 0;
        Array.Clear(_preemphMemD);
        Array.Clear(_decodeMem);
        Array.Clear(_lpc);
        Array.Clear(_oldBandE);
        Array.Clear(_backgroundLogE);
        for (int i = 0; i < 2 * _mode.NbEBands; i++)
        {
            _oldLogE[i] = _oldLogE2[i] = -28.0f;
        }
    }

    private int ChannelBase(int c) => c * (DecodeBufferSize + _overlap);

    /// <summary>
    /// celt_decode_with_ec. <paramref name="data"/> null or <paramref name="len"/> &lt;= 1 means a lost frame (PLC).
    /// <paramref name="dec"/> may be a range decoder already partly used (hybrid: SILK first); if null one is made over
    /// data[offset..offset+len]. Writes <paramref name="frameSize"/> interleaved samples per output channel at full scale
    /// +-1. Returns <paramref name="frameSize"/>, or a negative Opus error code.
    /// </summary>
    public int Decode(byte[]? data, int offset, int len, float[] pcm, int pcmOffset, int frameSize, RangeDecoder? dec)
    {
        CeltMode mode = _mode;
        int nbEBands = mode.NbEBands;
        int cc = _channels;
        int c = _streamChannels;
        short[] eBands = mode.EBands;

        int lm;
        for (lm = 0; lm <= mode.MaxLM; lm++)
        {
            if (mode.ShortMdctSize << lm == frameSize)
            {
                break;
            }
        }
        if (lm > mode.MaxLM)
        {
            return BadArg;
        }
        int M = 1 << lm;

        if (len < 0 || len > 1275 || pcm == null || _start >= _end)
        {
            return BadArg;
        }

        int n = M * mode.ShortMdctSize;

        int effEnd = _end;
        if (effEnd > mode.EffEBands)
        {
            effEnd = mode.EffEBands;
        }

        if (data == null || len <= 1)
        {
            DecodeLost(pcm, pcmOffset, n, lm);
            return frameSize;
        }

        float[] freq = new float[Math.Max(cc, c) * n];
        float[] X = new float[c * n];
        float[] bandE = new float[nbEBands * c];

        dec ??= new RangeDecoder(data, offset, len);

        if (c == 1)
        {
            for (int i = 0; i < nbEBands; i++)
            {
                _oldBandE[i] = Math.Max(_oldBandE[i], _oldBandE[nbEBands + i]);
            }
        }

        int totalBits = len * 8;
        int tell = dec.Tell();
        bool silence;
        if (tell >= totalBits)
        {
            silence = true;
        }
        else if (tell == 1)
        {
            silence = dec.BitLogp(15);
        }
        else
        {
            silence = false;
        }
        if (silence)
        {
            // Pretend we've read all the remaining bits
            tell = len * 8;
            dec.AddBits(tell - dec.Tell());
        }

        float postfilterGain = 0;
        int postfilterPitch = 0;
        int postfilterTapset = 0;
        if (_start == 0 && tell + 16 <= totalBits)
        {
            if (dec.BitLogp(1))
            {
                int octave = (int)dec.UInt(6);
                postfilterPitch = (16 << octave) + (int)dec.Bits(4 + octave) - 1;
                int qg = (int)dec.Bits(3);
                if (dec.Tell() + 2 <= totalBits)
                {
                    postfilterTapset = dec.Icdf(CeltTables.TapsetIcdf, 2);
                }
                postfilterGain = .09375f * (qg + 1);
            }
            tell = dec.Tell();
        }

        bool isTransient;
        if (lm > 0 && tell + 3 <= totalBits)
        {
            isTransient = dec.BitLogp(3);
            tell = dec.Tell();
        }
        else
        {
            isTransient = false;
        }

        int shortBlocks = isTransient ? M : 0;

        // Decode the global flags (first symbols in the stream)
        bool intraEner = tell + 3 <= totalBits && dec.BitLogp(3);
        // Get band energies
        CeltEnergy.UnquantCoarseEnergy(mode, _start, _end, _oldBandE, intraEner, dec, c, lm);

        Span<int> tfRes = stackalloc int[nbEBands];
        TfDecode(_start, _end, isTransient, tfRes, lm, dec);

        tell = dec.Tell();
        int spreadDecision = CeltVq.SpreadNormal;
        if (tell + 4 <= totalBits)
        {
            spreadDecision = dec.Icdf(CeltTables.SpreadIcdf, 5);
        }

        Span<int> pulses = stackalloc int[nbEBands];
        Span<int> cap = stackalloc int[nbEBands];
        Span<int> offsets = stackalloc int[nbEBands];
        Span<int> finePriority = stackalloc int[nbEBands];
        Span<int> fineQuant = stackalloc int[nbEBands];
        pulses.Clear();
        offsets.Clear();
        finePriority.Clear();
        fineQuant.Clear();

        CeltRate.InitCaps(mode, cap, lm, c);

        const int BitRes = CeltRate.BitRes;
        int dynallocLogp = 6;
        totalBits <<= BitRes;
        tell = dec.TellFrac();
        for (int i = _start; i < _end; i++)
        {
            int width = c * (eBands[i + 1] - eBands[i]) << lm;
            // quanta is 6 bits, but no more than 1 bit/sample and no less than 1/8 bit/sample
            int quanta = Math.Min(width << BitRes, Math.Max(6 << BitRes, width));
            int dynallocLoopLogp = dynallocLogp;
            int boost = 0;
            while (tell + (dynallocLoopLogp << BitRes) < totalBits && boost < cap[i])
            {
                bool flag = dec.BitLogp(dynallocLoopLogp);
                tell = dec.TellFrac();
                if (!flag)
                {
                    break;
                }
                boost += quanta;
                totalBits -= quanta;
                dynallocLoopLogp = 1;
            }
            offsets[i] = boost;
            // Making dynalloc more likely
            if (boost > 0)
            {
                dynallocLogp = Math.Max(2, dynallocLogp - 1);
            }
        }

        int allocTrim = tell + (6 << BitRes) <= totalBits ? dec.Icdf(CeltTables.TrimIcdf, 7) : 5;

        int bits = (len * 8 << BitRes) - dec.TellFrac() - 1;
        int antiCollapseRsv = isTransient && lm >= 2 && bits >= (lm + 2) << BitRes ? 1 << BitRes : 0;
        bits -= antiCollapseRsv;
        int intensity = 0;
        int dualStereo = 0;
        int codedBands = CeltRate.ComputeAllocation(mode, _start, _end, offsets, cap, allocTrim, ref intensity, ref dualStereo,
            bits, out int balance, pulses, fineQuant, finePriority, c, lm, dec);

        CeltEnergy.UnquantFineEnergy(mode, _start, _end, _oldBandE, fineQuant, dec, c);

        // Decode fixed codebook
        byte[] collapseMasks = new byte[c * nbEBands];
        CeltBandDecoder.QuantAllBands(mode, _start, _end, X, n, c, collapseMasks, pulses, shortBlocks, spreadDecision,
            dualStereo, intensity, tfRes, len * (8 << BitRes) - antiCollapseRsv, balance, dec, lm, codedBands, ref _rng,
            PhaseInversionDisabled);

        bool antiCollapseOn = false;
        if (antiCollapseRsv > 0)
        {
            antiCollapseOn = dec.Bits(1) != 0;
        }

        CeltEnergy.UnquantEnergyFinalise(mode, _start, _end, _oldBandE, fineQuant, finePriority, len * 8 - dec.Tell(), dec, c);

        if (antiCollapseOn)
        {
            CeltBandDecoder.AntiCollapse(mode, X, collapseMasks, lm, c, n, _start, _end, _oldBandE, _oldLogE, _oldLogE2, pulses, _rng);
        }

        CeltEnergy.Log2Amp(mode, _start, _end, bandE, _oldBandE, c);

        if (silence)
        {
            for (int i = 0; i < c * nbEBands; i++)
            {
                bandE[i] = 0;
                _oldBandE[i] = -28.0f;
            }
        }
        // Synthesis
        CeltBandDecoder.DenormaliseBands(mode, X, freq, bandE, effEnd, c, M);

        for (int ch = 0; ch < cc; ch++)
        {
            int b0 = ChannelBase(ch);
            Array.Copy(_decodeMem, b0 + n, _decodeMem, b0, DecodeBufferSize - n);
        }

        for (int ch = 0; ch < c; ch++)
        {
            Array.Clear(freq, ch * n, M * eBands[_start]);
        }
        for (int ch = 0; ch < c; ch++)
        {
            int bound = M * eBands[effEnd];
            Array.Clear(freq, ch * n + bound, n - bound);
        }

        if (cc == 2 && c == 1)
        {
            Array.Copy(freq, 0, freq, n, n);
        }
        if (cc == 1 && c == 2)
        {
            for (int i = 0; i < n; i++)
            {
                freq[i] = .5f * (freq[i] + freq[n + i]);
            }
        }

        // Compute inverse MDCTs
        ComputeInvMdcts(shortBlocks, freq, n, cc, lm);

        for (int ch = 0; ch < cc; ch++)
        {
            int outSyn = ChannelBase(ch) + DecodeBufferSize - n;
            _postfilterPeriod = Math.Max(_postfilterPeriod, CombFilterMinPeriod);
            _postfilterPeriodOld = Math.Max(_postfilterPeriodOld, CombFilterMinPeriod);
            CombFilter(_decodeMem, outSyn, _decodeMem, outSyn, _postfilterPeriodOld, _postfilterPeriod, mode.ShortMdctSize,
                _postfilterGainOld, _postfilterGain, _postfilterTapsetOld, _postfilterTapset, mode.Window, _overlap);
            if (lm != 0)
            {
                CombFilter(_decodeMem, outSyn + mode.ShortMdctSize, _decodeMem, outSyn + mode.ShortMdctSize, _postfilterPeriod,
                    postfilterPitch, n - mode.ShortMdctSize, _postfilterGain, postfilterGain, _postfilterTapset, postfilterTapset,
                    mode.Window, _overlap);
            }
        }
        _postfilterPeriodOld = _postfilterPeriod;
        _postfilterGainOld = _postfilterGain;
        _postfilterTapsetOld = _postfilterTapset;
        _postfilterPeriod = postfilterPitch;
        _postfilterGain = postfilterGain;
        _postfilterTapset = postfilterTapset;
        if (lm != 0)
        {
            _postfilterPeriodOld = _postfilterPeriod;
            _postfilterGainOld = _postfilterGain;
            _postfilterTapsetOld = _postfilterTapset;
        }

        if (c == 1)
        {
            Array.Copy(_oldBandE, 0, _oldBandE, nbEBands, nbEBands);
        }

        // In case start or end were to change
        if (!isTransient)
        {
            Array.Copy(_oldLogE, _oldLogE2, 2 * nbEBands);
            Array.Copy(_oldBandE, _oldLogE, 2 * nbEBands);
            for (int i = 0; i < 2 * nbEBands; i++)
            {
                _backgroundLogE[i] = Math.Min(_backgroundLogE[i] + M * 0.001f, _oldBandE[i]);
            }
        }
        else
        {
            for (int i = 0; i < 2 * nbEBands; i++)
            {
                _oldLogE[i] = Math.Min(_oldLogE[i], _oldBandE[i]);
            }
        }
        for (int ch = 0; ch < 2; ch++)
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
        _rng = dec.Range;

        Deemphasis(pcm, pcmOffset, n, cc);
        _lossCount = 0;
        if (dec.Tell() > 8 * len)
        {
            return InternalError;
        }
        if (dec.Error)
        {
            _error = 1;
        }
        return frameSize;
    }

    private static void TfDecode(int start, int end, bool isTransient, Span<int> tfRes, int lm, RangeDecoder dec)
    {
        uint budget = (uint)dec.Storage * 8;
        uint tell = (uint)dec.Tell();
        int logp = isTransient ? 2 : 4;
        int tfSelectRsv = lm > 0 && tell + logp + 1 <= budget ? 1 : 0;
        budget -= (uint)tfSelectRsv;
        int tfChanged = 0, curr = 0;
        for (int i = start; i < end; i++)
        {
            if (tell + logp <= budget)
            {
                curr ^= dec.BitLogp(logp) ? 1 : 0;
                tell = (uint)dec.Tell();
                tfChanged |= curr;
            }
            tfRes[i] = curr;
            logp = isTransient ? 4 : 5;
        }
        int tfSelect = 0;
        int t = isTransient ? 1 : 0;
        if (tfSelectRsv != 0
            && CeltTables.TfSelectTable[lm * 8 + 4 * t + 0 + tfChanged] != CeltTables.TfSelectTable[lm * 8 + 4 * t + 2 + tfChanged])
        {
            tfSelect = dec.BitLogp(1) ? 1 : 0;
        }
        for (int i = start; i < end; i++)
        {
            tfRes[i] = CeltTables.TfSelectTable[lm * 8 + 4 * t + 2 * tfSelect + tfRes[i]];
        }
    }

    /// <summary>Inverse MDCTs of all sub-frames and channels into the history buffer, with overlap-add.</summary>
    private void ComputeInvMdcts(int shortBlocks, float[] x, int n, int c, int lm)
    {
        CeltMode mode = _mode;
        int overlap = _overlap;
        float[] tmp = new float[n + overlap];
        for (int ch = 0; ch < c; ch++)
        {
            int n2 = n;
            int B = 1;
            if (shortBlocks != 0)
            {
                n2 = mode.ShortMdctSize;
                B = shortBlocks;
            }
            // Prevents problems from the imdct doing the overlap-add
            Array.Clear(tmp, 0, overlap);

            for (int b = 0; b < B; b++)
            {
                // IMDCT on the interleaved the sub-frames
                mode.Mdct.Backward(x.AsSpan(b + ch * n2 * B), tmp.AsSpan(n2 * b), mode.Window, overlap,
                    shortBlocks != 0 ? mode.MaxLM : mode.MaxLM - lm, B);
            }

            int outMem = ChannelBase(ch) + DecodeBufferSize - n;
            int overlapMem = ChannelBase(ch) + DecodeBufferSize;
            int j;
            for (j = 0; j < overlap; j++)
            {
                _decodeMem[outMem + j] = tmp[j] + _decodeMem[overlapMem + j];
            }
            for (; j < n; j++)
            {
                _decodeMem[outMem + j] = tmp[j];
            }
            for (j = 0; j < overlap; j++)
            {
                _decodeMem[overlapMem + j] = tmp[n + j];
            }
        }
    }

    private void Deemphasis(float[] pcm, int pcmOffset, int n, int c)
    {
        float[] coef = _mode.Preemph;
        for (int ch = 0; ch < c; ch++)
        {
            int x = ChannelBase(ch) + DecodeBufferSize - n;
            int y = pcmOffset + ch;
            float m = _preemphMemD[ch];
            for (int j = 0; j < n; j++)
            {
                float xj = _decodeMem[x + j];
                float tmp = xj + m;
                m = coef[0] * tmp - coef[1] * xj;
                tmp = coef[3] * tmp;
                pcm[y] = tmp * (1 / 32768.0f);
                y += c;
            }
            _preemphMemD[ch] = m;
        }
    }

    /// <summary>
    /// The pitch post-filter, cross-faded from (T0, g0, tapset0) to (T1, g1, tapset1) over the window overlap.
    /// <paramref name="y"/> may be the same buffer and offset as <paramref name="x"/> (then it runs in place, as the reference).
    /// </summary>
    private static void CombFilter(float[] y, int yo, float[] x, int xo, int t0, int t1, int n, float g0, float g1,
        int tapset0, int tapset1, float[]? window, int overlap)
    {
        float[] gains = CeltTables.CombGains;
        float g00 = g0 * gains[tapset0 * 3];
        float g01 = g0 * gains[tapset0 * 3 + 1];
        float g02 = g0 * gains[tapset0 * 3 + 2];
        float g10 = g1 * gains[tapset1 * 3];
        float g11 = g1 * gains[tapset1 * 3 + 1];
        float g12 = g1 * gains[tapset1 * 3 + 2];
        int i;
        for (i = 0; i < overlap; i++)
        {
            float f = window![i] * window[i];
            int xi = xo + i;
            y[yo + i] = x[xi]
                + (1.0f - f) * g00 * x[xi - t0]
                + (1.0f - f) * g01 * x[xi - t0 - 1]
                + (1.0f - f) * g01 * x[xi - t0 + 1]
                + (1.0f - f) * g02 * x[xi - t0 - 2]
                + (1.0f - f) * g02 * x[xi - t0 + 2]
                + f * g10 * x[xi - t1]
                + f * g11 * x[xi - t1 - 1]
                + f * g11 * x[xi - t1 + 1]
                + f * g12 * x[xi - t1 - 2]
                + f * g12 * x[xi - t1 + 2];
        }
        for (i = overlap; i < n; i++)
        {
            int xi = xo + i;
            y[yo + i] = x[xi]
                + g10 * x[xi - t1]
                + g11 * x[xi - t1 - 1]
                + g11 * x[xi - t1 + 1]
                + g12 * x[xi - t1 - 2]
                + g12 * x[xi - t1 + 2];
        }
    }

    /// <summary>celt_decode_lost: noise-based concealment after 5 losses (or in hybrid), pitch-based before.</summary>
    private void DecodeLost(float[] pcm, int pcmOffset, int n, int lm)
    {
        CeltMode mode = _mode;
        int nbEBands = mode.NbEBands;
        int overlap = mode.Overlap;
        int c = _channels;
        float fade = 1.0f;
        int len = n + overlap;
        const int MaxPeriod = CeltMode.MaxPeriod;
        short[] eBands = mode.EBands;

        if (_lossCount >= 5 || _start != 0)
        {
            // Noise-based PLC/CNG
            int effEnd = _end;
            if (effEnd > mode.EffEBands)
            {
                effEnd = mode.EffEBands;
            }
            float[] freq = new float[c * n];
            float[] X = new float[c * n];
            float[] bandE = new float[nbEBands * c];

            if (_lossCount >= 5)
            {
                CeltEnergy.Log2Amp(mode, _start, _end, bandE, _backgroundLogE, c);
            }
            else
            {
                // Energy decay
                float decay = _lossCount == 0 ? 1.5f : .5f;
                for (int ch = 0; ch < c; ch++)
                {
                    for (int i = _start; i < _end; i++)
                    {
                        _oldBandE[ch * nbEBands + i] -= decay;
                    }
                }
                CeltEnergy.Log2Amp(mode, _start, _end, bandE, _oldBandE, c);
            }
            uint seed = _rng;
            for (int ch = 0; ch < c; ch++)
            {
                Array.Clear(X, ch * n, eBands[_start] << lm);
                for (int i = _start; i < mode.EffEBands; i++)
                {
                    int boffs = n * ch + (eBands[i] << lm);
                    int blen = (eBands[i + 1] - eBands[i]) << lm;
                    for (int j = 0; j < blen; j++)
                    {
                        seed = CeltMath.LcgRand(seed);
                        X[boffs + j] = (int)seed >> 20;
                    }
                    CeltVq.RenormaliseVector(X.AsSpan(boffs), blen, 1.0f);
                }
                for (int i = eBands[_end] << lm; i < n; i++)
                {
                    X[ch * n + i] = 0;
                }
            }
            _rng = seed;

            CeltBandDecoder.DenormaliseBands(mode, X, freq, bandE, mode.EffEBands, c, 1 << lm);

            for (int ch = 0; ch < c; ch++)
            {
                Array.Clear(freq, ch * n, eBands[_start] << lm);
            }
            for (int ch = 0; ch < c; ch++)
            {
                int bound = eBands[effEnd] << lm;
                Array.Clear(freq, ch * n + bound, n - bound);
            }
            ComputeInvMdcts(0, freq, n, c, lm);
        }
        else
        {
            // Pitch-based PLC
            int pitchIndex;
            if (_lossCount == 0)
            {
                float[] pitchBuf = new float[DecodeBufferSize >> 1];
                // Corresponds to a min pitch of 67 Hz. It's possible to save CPU in this search by using only
                // part of the decode buffer
                const int POffset = 720;
                Span<int> chanOffsets = [ChannelBase(0), c == 2 ? ChannelBase(1) : 0];
                CeltLpc.PitchDownsample(_decodeMem, chanOffsets, pitchBuf, DecodeBufferSize, c);
                // Max pitch is 100 samples (480 Hz)
                pitchIndex = CeltLpc.PitchSearch(pitchBuf.AsSpan(POffset >> 1), pitchBuf, DecodeBufferSize - POffset, POffset - 100);
                pitchIndex = POffset - pitchIndex;
                _lastPitchIndex = pitchIndex;
            }
            else
            {
                pitchIndex = _lastPitchIndex;
                fade = .8f;
            }

            float[] e = new float[MaxPeriod + 2 * overlap];
            float[] exc = new float[MaxPeriod];
            Span<float> ac = stackalloc float[CeltLpc.LpcOrder + 1];
            Span<float> mem = stackalloc float[CeltLpc.LpcOrder];
            for (int ch = 0; ch < c; ch++)
            {
                float decay;
                float s1 = 0;
                mem.Clear();
                int outMem = ChannelBase(ch) + DecodeBufferSize - MaxPeriod;
                Span<float> lpc = _lpc.AsSpan(ch * CeltLpc.LpcOrder, CeltLpc.LpcOrder);

                int offset = MaxPeriod - pitchIndex;
                Array.Copy(_decodeMem, outMem, exc, 0, MaxPeriod);

                if (_lossCount == 0)
                {
                    CeltLpc.Autocorr(exc, ac, mode.Window, overlap, CeltLpc.LpcOrder, MaxPeriod);

                    // Noise floor -40 dB
                    ac[0] *= 1.0001f;
                    // Lag windowing
                    for (int i = 1; i <= CeltLpc.LpcOrder; i++)
                    {
                        ac[i] -= ac[i] * (.008f * i) * (.008f * i);
                    }
                    CeltLpc.Lpc(lpc, ac, CeltLpc.LpcOrder);
                }
                for (int i = 0; i < CeltLpc.LpcOrder; i++)
                {
                    mem[i] = _decodeMem[outMem + MaxPeriod - 1 - i];
                }
                CeltLpc.Fir(exc, lpc, exc, MaxPeriod, CeltLpc.LpcOrder, mem);

                // Check if the waveform is decaying (and if so how fast)
                {
                    float e1 = 1, e2 = 1;
                    int period = pitchIndex <= MaxPeriod / 2 ? pitchIndex : MaxPeriod / 2;
                    for (int i = 0; i < period; i++)
                    {
                        e1 += exc[MaxPeriod - period + i] * exc[MaxPeriod - period + i];
                        e2 += exc[MaxPeriod - 2 * period + i] * exc[MaxPeriod - 2 * period + i];
                    }
                    if (e1 > e2)
                    {
                        e1 = e2;
                    }
                    decay = MathF.Sqrt(e1 / e2);
                }

                // Copy excitation, taking decay into account
                for (int i = 0; i < len + overlap; i++)
                {
                    if (offset + i >= MaxPeriod)
                    {
                        offset -= pitchIndex;
                        decay = decay * decay;
                    }
                    e[i] = decay * exc[offset + i];
                    float tmp = _decodeMem[outMem + offset + i];
                    s1 += tmp * tmp;
                }
                for (int i = 0; i < CeltLpc.LpcOrder; i++)
                {
                    mem[i] = _decodeMem[outMem + MaxPeriod - 1 - i];
                }
                for (int i = 0; i < len + overlap; i++)
                {
                    e[i] = fade * e[i];
                }
                CeltLpc.Iir(e, lpc, e, len + overlap, CeltLpc.LpcOrder, mem);

                {
                    float s2 = 0;
                    for (int i = 0; i < len + overlap; i++)
                    {
                        float tmp = e[i];
                        s2 += tmp * tmp;
                    }
                    // This checks for an "explosion" in the synthesis (written this way to catch NaNs too)
                    if (!(s1 > 0.2f * s2))
                    {
                        Array.Clear(e, 0, len + overlap);
                    }
                    else if (s1 < s2)
                    {
                        float ratio = MathF.Sqrt((s1 + 1) / (s2 + 1));
                        for (int i = 0; i < len + overlap; i++)
                        {
                            e[i] = ratio * e[i];
                        }
                    }
                }

                // Apply post-filter to the MDCT overlap of the previous frame
                CombFilter(_decodeMem, outMem + MaxPeriod, _decodeMem, outMem + MaxPeriod, _postfilterPeriod, _postfilterPeriod,
                    _overlap, _postfilterGain, _postfilterGain, _postfilterTapset, _postfilterTapset, null, 0);

                Array.Copy(_decodeMem, outMem + n, _decodeMem, outMem, MaxPeriod + overlap - n);

                // Apply TDAC to the concealed audio so that it blends with the previous and next frames
                float[] window = mode.Window;
                for (int i = 0; i < overlap / 2; i++)
                {
                    float tmp = window[i] * e[n + overlap - 1 - i] + window[overlap - i - 1] * e[n + i];
                    _decodeMem[outMem + MaxPeriod + i] = window[overlap - i - 1] * tmp;
                    _decodeMem[outMem + MaxPeriod + overlap - i - 1] = window[i] * tmp;
                }
                for (int i = 0; i < n; i++)
                {
                    _decodeMem[outMem + MaxPeriod - n + i] = e[i];
                }

                // Apply pre-filter to the MDCT overlap for the next frame (post-filter will be applied then)
                CombFilter(e, 0, _decodeMem, outMem + MaxPeriod, _postfilterPeriod, _postfilterPeriod, _overlap,
                    -_postfilterGain, -_postfilterGain, _postfilterTapset, _postfilterTapset, null, 0);
                for (int i = 0; i < overlap; i++)
                {
                    _decodeMem[outMem + MaxPeriod + i] = e[i];
                }
            }
        }

        Deemphasis(pcm, pcmOffset, n, c);
        _lossCount++;
    }
}
