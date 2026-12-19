using static Amql.Inference.Audio.Opus.SilkMath;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The SILK decoder of RFC 6716 (silk/dec_API.c): one or two internal channels (mid/side), stereo
/// prediction, LBRR flags, mono/stereo transitions and the resampling to the API rate. Fixed point
/// and bit-exact with the reference, including the RFC 8251 decoder fixes (stereo state reset,
/// resampler buffer, inverse-gain and NLSF overflow guards).
/// </summary>
internal sealed class SilkDecoder
{
    private const int DecoderNumChannels = 2;
    private const int MaxApiFsKhz = 48;
    private const int MaxFrameLengthMs = 20;
    private const int StereoQuantSubSteps = 5;

    private readonly SilkChannelDecoder[] _channels = [new(), new()];

    // stereo_dec_state
    private readonly short[] _predPrevQ13 = new short[2];
    private readonly short[] _sMid = new short[2];
    private readonly short[] _sSide = new short[2];

    private int _nChannelsApi;
    private int _nChannelsInternal;
    private int _prevDecodeOnlyMiddle;

    private readonly short[][] _samplesOut1 =
    [
        new short[SilkChannelDecoder.MaxFsKhz * MaxFrameLengthMs + 2],
        new short[SilkChannelDecoder.MaxFsKhz * MaxFrameLengthMs + 2],
    ];
    private readonly short[] _samplesOut2 = new short[MaxApiFsKhz * MaxFrameLengthMs];
    private readonly int[] _lbrrPulses = new int[SilkChannelDecoder.MaxFrameLength];

    private static readonly int StereoStepQ16 = FixConst(0.5 / StereoQuantSubSteps, 16);

    /// <summary>A fresh decoder: a zeroed state followed by silk_InitDecoder.</summary>
    public SilkDecoder()
    {
        _nChannelsApi = 0;
        _nChannelsInternal = 0;
        Reset();
    }

    /// <summary>decControl.prevPitchLag after the last <see cref="Decode"/>: the pitch lag at 48 kHz, 0 if unvoiced.</summary>
    public int PrevPitchLag { get; private set; }

    /// <summary>
    /// silk_InitDecoder with the RFC 8251 section 3 stereo reset. Like the C function it leaves the
    /// remembered API and internal channel counts alone (opus_decoder.c relies on that when it
    /// re-initialises SILK after CELT-only packets).
    /// </summary>
    public void Reset()
    {
        for (int n = 0; n < DecoderNumChannels; n++)
        {
            _channels[n].Init();
        }
        Array.Clear(_predPrevQ13);
        Array.Clear(_sMid);
        Array.Clear(_sSide);
        _prevDecodeOnlyMiddle = 0;
    }

    /// <summary>
    /// silk_Decode: decodes one SILK frame (10 or 20 ms) of the current packet. lostFlag 0 = normal,
    /// 1 = lost (PLC), 2 = decode LBRR/FEC; newPacket marks the first call for a packet. Writes
    /// interleaved 16-bit PCM at apiSampleRate (nChannelsApi channels) into pcm from pcmOffset and
    /// returns the samples per channel.
    /// </summary>
    public int Decode(RangeDecoder dec, int nChannelsApi, int nChannelsInternal, int apiSampleRate, int internalSampleRate,
        int payloadSizeMs, int lostFlag, bool newPacket, short[] pcm, int pcmOffset)
    {
        SilkChannelDecoder[] ch = _channels;
        int decodeOnlyMiddle = 0;
        Span<int> msPredQ13 = stackalloc int[2];

        if (nChannelsInternal is < 1 or > 2 || nChannelsApi is < 1 or > 2)
        {
            throw new ArgumentOutOfRangeException(nameof(nChannelsInternal), "SILK: 1 or 2 channels.");
        }

        if (newPacket)
        {
            for (int n = 0; n < nChannelsInternal; n++)
            {
                ch[n].NFramesDecoded = 0;
            }
        }

        if (nChannelsInternal > _nChannelsInternal)
        {
            ch[1].Init();
        }

        bool stereoToMono = nChannelsInternal == 1 && _nChannelsInternal == 2 && internalSampleRate == 1000 * ch[0].FsKhz;

        if (ch[0].NFramesDecoded == 0)
        {
            for (int n = 0; n < nChannelsInternal; n++)
            {
                switch (payloadSizeMs)
                {
                    case 0:
                    case 10:
                        ch[n].NFramesPerPacket = 1;
                        ch[n].NbSubfr = 2;
                        break;
                    case 20:
                        ch[n].NFramesPerPacket = 1;
                        ch[n].NbSubfr = 4;
                        break;
                    case 40:
                        ch[n].NFramesPerPacket = 2;
                        ch[n].NbSubfr = 4;
                        break;
                    case 60:
                        ch[n].NFramesPerPacket = 3;
                        ch[n].NbSubfr = 4;
                        break;
                    default:
                        throw new ArgumentOutOfRangeException(nameof(payloadSizeMs), $"SILK: invalid payload size {payloadSizeMs} ms.");
                }
                int fsKhzDec = (internalSampleRate >> 10) + 1;
                if (fsKhzDec != 8 && fsKhzDec != 12 && fsKhzDec != 16)
                {
                    throw new ArgumentOutOfRangeException(nameof(internalSampleRate), $"SILK: invalid internal rate {internalSampleRate}.");
                }
                ch[n].SetFs(fsKhzDec, apiSampleRate);
            }
        }

        if (nChannelsApi == 2 && nChannelsInternal == 2 && (_nChannelsApi == 1 || _nChannelsInternal == 1))
        {
            Array.Clear(_predPrevQ13);
            Array.Clear(_sSide);
            ch[1].Resampler.CopyFrom(ch[0].Resampler);
        }
        _nChannelsApi = nChannelsApi;
        _nChannelsInternal = nChannelsInternal;

        if (apiSampleRate > MaxApiFsKhz * 1000 || apiSampleRate < 8000)
        {
            throw new ArgumentOutOfRangeException(nameof(apiSampleRate), $"SILK: invalid API rate {apiSampleRate}.");
        }

        if (lostFlag != SilkChannelDecoder.FlagPacketLost && ch[0].NFramesDecoded == 0)
        {
            // First call for this payload: VAD flags and LBRR flag, then the LBRR flags.
            for (int n = 0; n < nChannelsInternal; n++)
            {
                for (int i = 0; i < ch[n].NFramesPerPacket; i++)
                {
                    ch[n].VadFlags[i] = dec.BitLogp(1) ? 1 : 0;
                }
                ch[n].LbrrFlag = dec.BitLogp(1) ? 1 : 0;
            }
            for (int n = 0; n < nChannelsInternal; n++)
            {
                Array.Clear(ch[n].LbrrFlags);
                if (ch[n].LbrrFlag != 0)
                {
                    if (ch[n].NFramesPerPacket == 1)
                    {
                        ch[n].LbrrFlags[0] = 1;
                    }
                    else
                    {
                        int lbrrSymbol = dec.Icdf(SilkTables.LBRR_flags_iCDF_ptr[ch[n].NFramesPerPacket - 2], 8) + 1;
                        for (int i = 0; i < ch[n].NFramesPerPacket; i++)
                        {
                            ch[n].LbrrFlags[i] = (lbrrSymbol >> i) & 1;
                        }
                    }
                }
            }

            if (lostFlag == SilkChannelDecoder.FlagDecodeNormal)
            {
                // Regular decoding: skip all LBRR data.
                for (int i = 0; i < ch[0].NFramesPerPacket; i++)
                {
                    for (int n = 0; n < nChannelsInternal; n++)
                    {
                        if (ch[n].LbrrFlags[i] != 0)
                        {
                            if (nChannelsInternal == 2 && n == 0)
                            {
                                StereoDecodePred(dec, msPredQ13);
                                if (ch[1].LbrrFlags[i] == 0)
                                {
                                    decodeOnlyMiddle = dec.Icdf(SilkTables.stereo_only_code_mid_iCDF, 8);
                                }
                            }
                            int condCoding = i > 0 && ch[n].LbrrFlags[i - 1] != 0
                                ? SilkChannelDecoder.CodeConditionally
                                : SilkChannelDecoder.CodeIndependently;
                            ch[n].DecodeIndices(dec, i, 1, condCoding);
                            SilkChannelDecoder.DecodePulses(dec, _lbrrPulses, ch[n].Indices.SignalType,
                                ch[n].Indices.QuantOffsetType, ch[n].FrameLength);
                        }
                    }
                }
            }
        }

        if (nChannelsInternal == 2)
        {
            if (lostFlag == SilkChannelDecoder.FlagDecodeNormal ||
                (lostFlag == SilkChannelDecoder.FlagDecodeLbrr && ch[0].LbrrFlags[ch[0].NFramesDecoded] == 1))
            {
                StereoDecodePred(dec, msPredQ13);
                if ((lostFlag == SilkChannelDecoder.FlagDecodeNormal && ch[1].VadFlags[ch[0].NFramesDecoded] == 0) ||
                    (lostFlag == SilkChannelDecoder.FlagDecodeLbrr && ch[1].LbrrFlags[ch[0].NFramesDecoded] == 0))
                {
                    decodeOnlyMiddle = dec.Icdf(SilkTables.stereo_only_code_mid_iCDF, 8);
                }
                else
                {
                    decodeOnlyMiddle = 0;
                }
            }
            else
            {
                for (int n = 0; n < 2; n++)
                {
                    msPredQ13[n] = _predPrevQ13[n];
                }
            }
        }

        if (nChannelsInternal == 2 && decodeOnlyMiddle == 0 && _prevDecodeOnlyMiddle == 1)
        {
            ch[1].ResetSideChannelPrediction();
        }

        bool hasSide;
        if (lostFlag == SilkChannelDecoder.FlagDecodeNormal)
        {
            hasSide = decodeOnlyMiddle == 0;
        }
        else
        {
            hasSide = _prevDecodeOnlyMiddle == 0 ||
                (nChannelsInternal == 2 && lostFlag == SilkChannelDecoder.FlagDecodeLbrr && ch[1].LbrrFlags[ch[1].NFramesDecoded] == 1);
        }

        int nSamplesOutDec = 0;
        for (int n = 0; n < nChannelsInternal; n++)
        {
            if (n == 0 || hasSide)
            {
                int frameIndex = ch[0].NFramesDecoded - n;
                int condCoding;
                if (frameIndex <= 0)
                {
                    condCoding = SilkChannelDecoder.CodeIndependently;
                }
                else if (lostFlag == SilkChannelDecoder.FlagDecodeLbrr)
                {
                    condCoding = ch[n].LbrrFlags[frameIndex - 1] != 0
                        ? SilkChannelDecoder.CodeConditionally
                        : SilkChannelDecoder.CodeIndependently;
                }
                else if (n > 0 && _prevDecodeOnlyMiddle != 0)
                {
                    condCoding = SilkChannelDecoder.CodeIndependentlyNoLtpScaling;
                }
                else
                {
                    condCoding = SilkChannelDecoder.CodeConditionally;
                }
                nSamplesOutDec = ch[n].DecodeFrame(dec, _samplesOut1[n].AsSpan(2), lostFlag, condCoding);
            }
            else
            {
                Array.Clear(_samplesOut1[n], 2, nSamplesOutDec);
            }
            ch[n].NFramesDecoded++;
        }

        if (nChannelsApi == 2 && nChannelsInternal == 2)
        {
            StereoMsToLr(_samplesOut1[0], _samplesOut1[1], msPredQ13, ch[0].FsKhz, nSamplesOutDec);
        }
        else
        {
            _samplesOut1[0][0] = _sMid[0];
            _samplesOut1[0][1] = _sMid[1];
            _sMid[0] = _samplesOut1[0][nSamplesOutDec];
            _sMid[1] = _samplesOut1[0][nSamplesOutDec + 1];
        }

        int nSamplesOut = nSamplesOutDec * apiSampleRate / SMULBB(ch[0].FsKhz, 1000);

        Span<short> resampleOut = nChannelsApi == 2 ? _samplesOut2 : pcm.AsSpan(pcmOffset);

        for (int n = 0; n < Math.Min(nChannelsApi, nChannelsInternal); n++)
        {
            ch[n].Resampler.Process(resampleOut, _samplesOut1[n].AsSpan(1), nSamplesOutDec);
            if (nChannelsApi == 2)
            {
                for (int i = 0; i < nSamplesOut; i++)
                {
                    pcm[pcmOffset + n + 2 * i] = resampleOut[i];
                }
            }
        }

        if (nChannelsApi == 2 && nChannelsInternal == 1)
        {
            if (stereoToMono)
            {
                // Resample the right channel for a newly collapsed stereo stream, in case the
                // collapse was not running when the stream switched to mono.
                ch[1].Resampler.Process(resampleOut, _samplesOut1[0].AsSpan(1), nSamplesOutDec);
                for (int i = 0; i < nSamplesOut; i++)
                {
                    pcm[pcmOffset + 1 + 2 * i] = resampleOut[i];
                }
            }
            else
            {
                for (int i = 0; i < nSamplesOut; i++)
                {
                    pcm[pcmOffset + 1 + 2 * i] = pcm[pcmOffset + 2 * i];
                }
            }
        }

        if (ch[0].PrevSignalType == SilkChannelDecoder.TypeVoiced)
        {
            int mult = ch[0].FsKhz switch { 8 => 6, 12 => 4, _ => 3 };
            PrevPitchLag = ch[0].LagPrev * mult;
        }
        else
        {
            PrevPitchLag = 0;
        }

        if (lostFlag == SilkChannelDecoder.FlagPacketLost)
        {
            // On packet loss, remove the gain clamping so the energy does not bounce back.
            for (int i = 0; i < _nChannelsInternal; i++)
            {
                ch[i].LastGainIndex = 10;
            }
        }
        else
        {
            _prevDecodeOnlyMiddle = decodeOnlyMiddle;
        }

        return nSamplesOut;
    }

    /// <summary>silk_stereo_decode_pred.</summary>
    private static void StereoDecodePred(RangeDecoder dec, Span<int> predQ13)
    {
        Span<int> ix = stackalloc int[6]; // ix[n][k] at n * 3 + k
        int n = dec.Icdf(SilkTables.stereo_pred_joint_iCDF, 8);
        ix[2] = n / 5;
        ix[3 + 2] = n - 5 * ix[2];
        for (n = 0; n < 2; n++)
        {
            ix[n * 3 + 0] = dec.Icdf(SilkTables.uniform3_iCDF, 8);
            ix[n * 3 + 1] = dec.Icdf(SilkTables.uniform5_iCDF, 8);
        }
        short[] quant = SilkTables.stereo_pred_quant_Q13;
        for (n = 0; n < 2; n++)
        {
            ix[n * 3 + 0] += 3 * ix[n * 3 + 2];
            int lowQ13 = quant[ix[n * 3 + 0]];
            int stepQ13 = SMULWB(quant[ix[n * 3 + 0] + 1] - lowQ13, StereoStepQ16);
            predQ13[n] = SMLABB(lowQ13, stepQ13, 2 * ix[n * 3 + 1] + 1);
        }
        predQ13[0] -= predQ13[1];
    }

    /// <summary>silk_stereo_MS_to_LR: x1 and x2 hold two samples of history then the frame.</summary>
    private void StereoMsToLr(short[] x1, short[] x2, ReadOnlySpan<int> predQ13, int fsKhz, int frameLength)
    {
        const int stereoInterpLenMs = 8;
        x1[0] = _sMid[0];
        x1[1] = _sMid[1];
        x2[0] = _sSide[0];
        x2[1] = _sSide[1];
        _sMid[0] = x1[frameLength];
        _sMid[1] = x1[frameLength + 1];
        _sSide[0] = x2[frameLength];
        _sSide[1] = x2[frameLength + 1];

        int pred0Q13 = _predPrevQ13[0];
        int pred1Q13 = _predPrevQ13[1];
        int denomQ16 = (1 << 16) / (stereoInterpLenMs * fsKhz);
        int delta0Q13 = RSHIFT_ROUND(SMULBB(predQ13[0] - _predPrevQ13[0], denomQ16), 16);
        int delta1Q13 = RSHIFT_ROUND(SMULBB(predQ13[1] - _predPrevQ13[1], denomQ16), 16);
        int n;
        for (n = 0; n < stereoInterpLenMs * fsKhz; n++)
        {
            pred0Q13 += delta0Q13;
            pred1Q13 += delta1Q13;
            int sum = LSHIFT(x1[n] + x1[n + 2] + LSHIFT(x1[n + 1], 1), 9);
            sum = SMLAWB(LSHIFT(x2[n + 1], 8), sum, pred0Q13);
            sum = SMLAWB(sum, LSHIFT(x1[n + 1], 11), pred1Q13);
            x2[n + 1] = (short)SAT16(RSHIFT_ROUND(sum, 8));
        }
        pred0Q13 = predQ13[0];
        pred1Q13 = predQ13[1];
        for (n = stereoInterpLenMs * fsKhz; n < frameLength; n++)
        {
            int sum = LSHIFT(x1[n] + x1[n + 2] + LSHIFT(x1[n + 1], 1), 9);
            sum = SMLAWB(LSHIFT(x2[n + 1], 8), sum, pred0Q13);
            sum = SMLAWB(sum, LSHIFT(x1[n + 1], 11), pred1Q13);
            x2[n + 1] = (short)SAT16(RSHIFT_ROUND(sum, 8));
        }
        _predPrevQ13[0] = (short)predQ13[0];
        _predPrevQ13[1] = (short)predQ13[1];

        for (n = 0; n < frameLength; n++)
        {
            int sum = x1[n + 1] + x2[n + 1];
            int diff = x1[n + 1] - x2[n + 1];
            x1[n + 1] = (short)SAT16(sum);
            x2[n + 1] = (short)SAT16(diff);
        }
    }
}
