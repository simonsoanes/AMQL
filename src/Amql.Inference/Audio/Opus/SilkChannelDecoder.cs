using static Amql.Inference.Audio.Opus.SilkMath;

namespace Amql.Inference.Audio.Opus;

/// <summary>SideInfoIndices: the quantisation indices of one SILK frame.</summary>
internal sealed class SilkSideInfoIndices
{
    public readonly sbyte[] GainsIndices = new sbyte[SilkChannelDecoder.MaxNbSubfr];
    public readonly sbyte[] LTPIndex = new sbyte[SilkChannelDecoder.MaxNbSubfr];
    public readonly sbyte[] NLSFIndices = new sbyte[SilkLpc.MaxLpcOrder + 1];
    public short LagIndex;
    public sbyte ContourIndex;
    public sbyte SignalType;
    public sbyte QuantOffsetType;
    public sbyte NLSFInterpCoef_Q2;
    public sbyte PERIndex;
    public sbyte LTP_scaleIndex;
    public sbyte Seed;

    public void Clear()
    {
        Array.Clear(GainsIndices);
        Array.Clear(LTPIndex);
        Array.Clear(NLSFIndices);
        LagIndex = 0;
        ContourIndex = 0;
        SignalType = 0;
        QuantOffsetType = 0;
        NLSFInterpCoef_Q2 = 0;
        PERIndex = 0;
        LTP_scaleIndex = 0;
        Seed = 0;
    }
}

/// <summary>silk_decoder_control: the per-frame decoded parameters.</summary>
internal sealed class SilkDecoderControl
{
    public readonly int[] PitchL = new int[SilkChannelDecoder.MaxNbSubfr];
    public readonly int[] Gains_Q16 = new int[SilkChannelDecoder.MaxNbSubfr];
    public readonly short[][] PredCoef_Q12 = [new short[SilkLpc.MaxLpcOrder], new short[SilkLpc.MaxLpcOrder]];
    public readonly short[] LTPCoef_Q14 = new short[SilkChannelDecoder.LtpOrder * SilkChannelDecoder.MaxNbSubfr];
    public int LTP_scale_Q14;

    public void Clear()
    {
        Array.Clear(PitchL);
        Array.Clear(Gains_Q16);
        Array.Clear(PredCoef_Q12[0]);
        Array.Clear(PredCoef_Q12[1]);
        Array.Clear(LTPCoef_Q14);
        LTP_scale_Q14 = 0;
    }
}

/// <summary>
/// silk_decoder_state: one SILK channel (mid or side). Ports init_decoder.c, decoder_set_fs.c,
/// decode_frame.c, decode_indices.c, decode_pulses.c (with shell_coder.c and code_signs.c),
/// decode_parameters.c (with gain_quant.c and decode_pitch.c) and decode_core.c. PLC and CNG are
/// in SilkPlc.cs.
/// </summary>
internal sealed partial class SilkChannelDecoder
{
    public const int MaxNbSubfr = 4;
    public const int LtpOrder = 5;
    public const int MaxFsKhz = 16;
    public const int MaxFramesPerPacket = 3;
    public const int SubFrameLengthMs = 5;
    public const int MaxSubFrameLength = SubFrameLengthMs * MaxFsKhz;
    public const int MaxFrameLength = SubFrameLengthMs * MaxNbSubfr * MaxFsKhz;
    private const int LtpMemLengthMs = 20;
    private const int MinLpcOrder = 10;

    public const int TypeNoVoiceActivity = 0;
    public const int TypeUnvoiced = 1;
    public const int TypeVoiced = 2;

    public const int CodeIndependently = 0;
    public const int CodeIndependentlyNoLtpScaling = 1;
    public const int CodeConditionally = 2;

    public const int FlagDecodeNormal = 0;
    public const int FlagPacketLost = 1;
    public const int FlagDecodeLbrr = 2;

    private const int ShellCodecFrameLength = 16;
    private const int Log2ShellCodecFrameLength = 4;
    private const int MaxNbShellBlocks = MaxFrameLength / ShellCodecFrameLength;
    private const int NRateLevels = 10;
    private const int MaxPulses = 16;
    private const int NlsfQuantMaxAmplitude = 4;
    private const int QuantLevelAdjustQ10 = 80;
    private const int NLevelsQGain = 64;
    private const int MaxDeltaGainQuant = 36;
    private const int MinDeltaGainQuant = -4;
    private const int GainOffset = (2 * 128) / 6 + 16 * 128;
    private const int GainInvScaleQ16 = (65536 * (((88 - 2) * 128) / 6)) / (NLevelsQGain - 1);
    private const int PeMaxLagMs = 18;
    private const int PeMinLagMs = 2;
    private const int PeNbCbksStage2Ext = 11;
    private const int PeNbCbksStage2_10ms = 3;
    private const int PeNbCbksStage3Max = 34;
    private const int PeNbCbksStage3_10ms = 12;
    private const int BweAfterLossQ16 = 63570;

    public int PrevGainQ16;
    public readonly int[] ExcQ14 = new int[MaxFrameLength];
    public readonly int[] SLpcQ14Buf = new int[SilkLpc.MaxLpcOrder];
    public readonly short[] OutBuf = new short[MaxFrameLength + 2 * MaxSubFrameLength];
    public int LagPrev;
    public sbyte LastGainIndex;
    public int FsKhz;
    public int FsApiHz;
    public int NbSubfr;
    public int FrameLength;
    public int SubfrLength;
    public int LtpMemLength;
    public int LpcOrder;
    public readonly short[] PrevNlsfQ15 = new short[SilkLpc.MaxLpcOrder];
    public int FirstFrameAfterReset;
    private byte[] _pitchLagLowBitsIcdf = [];
    private byte[] _pitchContourIcdf = [];
    public int NFramesDecoded;
    public int NFramesPerPacket;
    private int _ecPrevSignalType;
    private short _ecPrevLagIndex;
    public readonly int[] VadFlags = new int[MaxFramesPerPacket];
    public int LbrrFlag;
    public readonly int[] LbrrFlags = new int[MaxFramesPerPacket];
    public readonly SilkResampler Resampler = new();
    private SilkNlsfCodebook? _nlsfCb;
    public readonly SilkSideInfoIndices Indices = new();
    public int LossCnt;
    public int PrevSignalType;

    private readonly SilkDecoderControl _ctrl = new();
    private readonly int[] _pulses = new int[MaxFrameLength];

    // decode_core scratch
    private readonly short[] _sLtp = new short[MaxFrameLength];
    private readonly int[] _sLtpQ15 = new int[2 * MaxFrameLength];
    private readonly int[] _resQ14 = new int[MaxSubFrameLength];
    private readonly int[] _sLpcQ14 = new int[MaxSubFrameLength + SilkLpc.MaxLpcOrder];

    public SilkChannelDecoder() => Init();

    /// <summary>silk_init_decoder: clears the whole state, then resets CNG and PLC.</summary>
    public void Init()
    {
        PrevGainQ16 = 0;
        Array.Clear(ExcQ14);
        Array.Clear(SLpcQ14Buf);
        Array.Clear(OutBuf);
        LagPrev = 0;
        LastGainIndex = 0;
        FsKhz = 0;
        FsApiHz = 0;
        NbSubfr = 0;
        FrameLength = 0;
        SubfrLength = 0;
        LtpMemLength = 0;
        LpcOrder = 0;
        Array.Clear(PrevNlsfQ15);
        FirstFrameAfterReset = 0;
        _pitchLagLowBitsIcdf = [];
        _pitchContourIcdf = [];
        NFramesDecoded = 0;
        NFramesPerPacket = 0;
        _ecPrevSignalType = 0;
        _ecPrevLagIndex = 0;
        Array.Clear(VadFlags);
        LbrrFlag = 0;
        Array.Clear(LbrrFlags);
        Resampler.Clear();
        _nlsfCb = null;
        Indices.Clear();
        LossCnt = 0;
        PrevSignalType = 0;
        ClearPlcCng();

        FirstFrameAfterReset = 1;
        PrevGainQ16 = 65536;
        CngReset();
        PlcReset();
    }

    /// <summary>The reset dec_API.c does on channel 1 at the first frame with side coding after mid-only frames.</summary>
    public void ResetSideChannelPrediction()
    {
        Array.Clear(OutBuf);
        Array.Clear(SLpcQ14Buf);
        LagPrev = 100;
        LastGainIndex = 10;
        PrevSignalType = TypeNoVoiceActivity;
        FirstFrameAfterReset = 1;
    }

    /// <summary>silk_decoder_set_fs.</summary>
    public void SetFs(int fsKhz, int fsApiHz)
    {
        SubfrLength = SMULBB(SubFrameLengthMs, fsKhz);
        int frameLength = SMULBB(NbSubfr, SubfrLength);

        if (FsKhz != fsKhz || FsApiHz != fsApiHz)
        {
            Resampler.Init(SMULBB(fsKhz, 1000), fsApiHz);
            FsApiHz = fsApiHz;
        }

        if (FsKhz != fsKhz || frameLength != FrameLength)
        {
            if (fsKhz == 8)
            {
                _pitchContourIcdf = NbSubfr == MaxNbSubfr ? SilkTables.pitch_contour_NB_iCDF : SilkTables.pitch_contour_10_ms_NB_iCDF;
            }
            else
            {
                _pitchContourIcdf = NbSubfr == MaxNbSubfr ? SilkTables.pitch_contour_iCDF : SilkTables.pitch_contour_10_ms_iCDF;
            }
            if (FsKhz != fsKhz)
            {
                LtpMemLength = SMULBB(LtpMemLengthMs, fsKhz);
                if (fsKhz == 8 || fsKhz == 12)
                {
                    LpcOrder = MinLpcOrder;
                    _nlsfCb = SilkTables.NLSF_CB_NB_MB;
                }
                else
                {
                    LpcOrder = SilkLpc.MaxLpcOrder;
                    _nlsfCb = SilkTables.NLSF_CB_WB;
                }
                _pitchLagLowBitsIcdf = fsKhz switch
                {
                    16 => SilkTables.uniform8_iCDF,
                    12 => SilkTables.uniform6_iCDF,
                    _ => SilkTables.uniform4_iCDF,
                };
                FirstFrameAfterReset = 1;
                LagPrev = 100;
                LastGainIndex = 10;
                PrevSignalType = TypeNoVoiceActivity;
                Array.Clear(OutBuf);
                Array.Clear(SLpcQ14Buf);
            }
            FsKhz = fsKhz;
            FrameLength = frameLength;
        }
    }

    /// <summary>silk_decode_frame: decodes (or conceals) one frame into pOut; returns its length.</summary>
    public int DecodeFrame(RangeDecoder dec, Span<short> pOut, int lostFlag, int condCoding)
    {
        SilkDecoderControl ctrl = _ctrl;
        ctrl.Clear();
        int L = FrameLength;
        ctrl.LTP_scale_Q14 = 0;

        if (lostFlag == FlagDecodeNormal || (lostFlag == FlagDecodeLbrr && LbrrFlags[NFramesDecoded] == 1))
        {
            DecodeIndices(dec, NFramesDecoded, lostFlag, condCoding);
            DecodePulses(dec, _pulses, Indices.SignalType, Indices.QuantOffsetType, FrameLength);
            DecodeParameters(ctrl, condCoding);
            L = FrameLength;
            DecodeCore(ctrl, pOut, _pulses);
            Plc(ctrl, pOut, false);
            LossCnt = 0;
            PrevSignalType = Indices.SignalType;
            FirstFrameAfterReset = 0;
        }
        else
        {
            Plc(ctrl, pOut, true);
        }

        int mvLen = LtpMemLength - FrameLength;
        Array.Copy(OutBuf, FrameLength, OutBuf, 0, mvLen);
        pOut[..FrameLength].CopyTo(OutBuf.AsSpan(mvLen));

        PlcGlueFrames(pOut, L);
        Cng(ctrl, pOut, L);

        LagPrev = ctrl.PitchL[NbSubfr - 1];
        return L;
    }

    /// <summary>silk_decode_indices.</summary>
    public void DecodeIndices(RangeDecoder dec, int frameIndex, int decodeLbrr, int condCoding)
    {
        SilkSideInfoIndices ix = Indices;
        SilkNlsfCodebook cb = _nlsfCb!;
        Span<short> ecIx = stackalloc short[SilkLpc.MaxLpcOrder];
        Span<byte> predQ8 = stackalloc byte[SilkLpc.MaxLpcOrder];

        int Ix;
        if (decodeLbrr != 0 || VadFlags[frameIndex] != 0)
        {
            Ix = dec.Icdf(SilkTables.type_offset_VAD_iCDF, 8) + 2;
        }
        else
        {
            Ix = dec.Icdf(SilkTables.type_offset_no_VAD_iCDF, 8);
        }
        ix.SignalType = (sbyte)(Ix >> 1);
        ix.QuantOffsetType = (sbyte)(Ix & 1);

        if (condCoding == CodeConditionally)
        {
            ix.GainsIndices[0] = (sbyte)dec.Icdf(SilkTables.delta_gain_iCDF, 8);
        }
        else
        {
            ix.GainsIndices[0] = (sbyte)LSHIFT(dec.Icdf(SilkTables.gain_iCDF.AsSpan(ix.SignalType * 8, 8), 8), 3);
            ix.GainsIndices[0] += (sbyte)dec.Icdf(SilkTables.uniform8_iCDF, 8);
        }
        for (int i = 1; i < NbSubfr; i++)
        {
            ix.GainsIndices[i] = (sbyte)dec.Icdf(SilkTables.delta_gain_iCDF, 8);
        }

        ix.NLSFIndices[0] = (sbyte)dec.Icdf(cb.CB1_iCDF.AsSpan((ix.SignalType >> 1) * cb.NVectors), 8);
        SilkLpc.NlsfUnpack(ecIx, predQ8, cb, ix.NLSFIndices[0]);
        for (int i = 0; i < cb.Order; i++)
        {
            Ix = dec.Icdf(cb.Ec_iCDF.AsSpan(ecIx[i]), 8);
            if (Ix == 0)
            {
                Ix -= dec.Icdf(SilkTables.NLSF_EXT_iCDF, 8);
            }
            else if (Ix == 2 * NlsfQuantMaxAmplitude)
            {
                Ix += dec.Icdf(SilkTables.NLSF_EXT_iCDF, 8);
            }
            ix.NLSFIndices[i + 1] = (sbyte)(Ix - NlsfQuantMaxAmplitude);
        }

        if (NbSubfr == MaxNbSubfr)
        {
            ix.NLSFInterpCoef_Q2 = (sbyte)dec.Icdf(SilkTables.NLSF_interpolation_factor_iCDF, 8);
        }
        else
        {
            ix.NLSFInterpCoef_Q2 = 4;
        }

        if (ix.SignalType == TypeVoiced)
        {
            bool decodeAbsoluteLagIndex = true;
            if (condCoding == CodeConditionally && _ecPrevSignalType == TypeVoiced)
            {
                int deltaLagIndex = (short)dec.Icdf(SilkTables.pitch_delta_iCDF, 8);
                if (deltaLagIndex > 0)
                {
                    deltaLagIndex -= 9;
                    ix.LagIndex = (short)(_ecPrevLagIndex + deltaLagIndex);
                    decodeAbsoluteLagIndex = false;
                }
            }
            if (decodeAbsoluteLagIndex)
            {
                ix.LagIndex = (short)((short)dec.Icdf(SilkTables.pitch_lag_iCDF, 8) * (FsKhz >> 1));
                ix.LagIndex += (short)dec.Icdf(_pitchLagLowBitsIcdf, 8);
            }
            _ecPrevLagIndex = ix.LagIndex;

            ix.ContourIndex = (sbyte)dec.Icdf(_pitchContourIcdf, 8);

            ix.PERIndex = (sbyte)dec.Icdf(SilkTables.LTP_per_index_iCDF, 8);
            for (int k = 0; k < NbSubfr; k++)
            {
                ix.LTPIndex[k] = (sbyte)dec.Icdf(SilkTables.LTP_gain_iCDF_ptrs[ix.PERIndex], 8);
            }

            ix.LTP_scaleIndex = condCoding == CodeIndependently ? (sbyte)dec.Icdf(SilkTables.LTPscale_iCDF, 8) : (sbyte)0;
        }
        _ecPrevSignalType = ix.SignalType;

        ix.Seed = (sbyte)dec.Icdf(SilkTables.uniform4_iCDF, 8);
    }

    /// <summary>silk_decode_pulses (with silk_shell_decoder and silk_decode_signs).</summary>
    public static void DecodePulses(RangeDecoder dec, int[] pulses, int signalType, int quantOffsetType, int frameLength)
    {
        Span<int> sumPulses = stackalloc int[MaxNbShellBlocks];
        Span<int> nLshifts = stackalloc int[MaxNbShellBlocks];

        int rateLevelIndex = dec.Icdf(SilkTables.rate_levels_iCDF.AsSpan((signalType >> 1) * (NRateLevels - 1), NRateLevels - 1), 8);

        int iter = frameLength >> Log2ShellCodecFrameLength;
        if (iter * ShellCodecFrameLength < frameLength)
        {
            iter++;
        }

        const int rowLen = MaxPulses + 2;
        ReadOnlySpan<byte> cdf = SilkTables.pulses_per_block_iCDF.AsSpan(rateLevelIndex * rowLen, rowLen);
        for (int i = 0; i < iter; i++)
        {
            nLshifts[i] = 0;
            sumPulses[i] = dec.Icdf(cdf, 8);
            while (sumPulses[i] == MaxPulses + 1)
            {
                nLshifts[i]++;
                int off = (NRateLevels - 1) * rowLen + (nLshifts[i] == 10 ? 1 : 0);
                sumPulses[i] = dec.Icdf(SilkTables.pulses_per_block_iCDF.AsSpan(off), 8);
            }
        }

        for (int i = 0; i < iter; i++)
        {
            Span<int> block = pulses.AsSpan(SMULBB(i, ShellCodecFrameLength), ShellCodecFrameLength);
            if (sumPulses[i] > 0)
            {
                ShellDecoder(block, dec, sumPulses[i]);
            }
            else
            {
                block.Clear();
            }
        }

        for (int i = 0; i < iter; i++)
        {
            if (nLshifts[i] > 0)
            {
                int nLS = nLshifts[i];
                int p = SMULBB(i, ShellCodecFrameLength);
                for (int k = 0; k < ShellCodecFrameLength; k++)
                {
                    int absQ = pulses[p + k];
                    for (int j = 0; j < nLS; j++)
                    {
                        absQ = LSHIFT(absQ, 1);
                        absQ += dec.Icdf(SilkTables.lsb_iCDF, 8);
                    }
                    pulses[p + k] = absQ;
                }
                sumPulses[i] |= nLS << 5;
            }
        }

        DecodeSigns(dec, pulses, frameLength, signalType, quantOffsetType, sumPulses);
    }

    private static void DecodeSplit(out int child1, out int child2, RangeDecoder dec, int p, byte[] shellTable)
    {
        if (p > 0)
        {
            child1 = dec.Icdf(shellTable.AsSpan(SilkTables.shell_code_table_offsets[p]), 8);
            child2 = p - child1;
        }
        else
        {
            child1 = 0;
            child2 = 0;
        }
    }

    /// <summary>silk_shell_decoder: one block of 16 pulse amplitudes.</summary>
    private static void ShellDecoder(Span<int> pulses0, RangeDecoder dec, int pulses4)
    {
        Span<int> pulses3 = stackalloc int[2];
        Span<int> pulses2 = stackalloc int[4];
        Span<int> pulses1 = stackalloc int[8];
        byte[] t0 = SilkTables.shell_code_table0, t1 = SilkTables.shell_code_table1,
            t2 = SilkTables.shell_code_table2, t3 = SilkTables.shell_code_table3;

        DecodeSplit(out pulses3[0], out pulses3[1], dec, pulses4, t3);
        DecodeSplit(out pulses2[0], out pulses2[1], dec, pulses3[0], t2);
        DecodeSplit(out pulses1[0], out pulses1[1], dec, pulses2[0], t1);
        DecodeSplit(out pulses0[0], out pulses0[1], dec, pulses1[0], t0);
        DecodeSplit(out pulses0[2], out pulses0[3], dec, pulses1[1], t0);
        DecodeSplit(out pulses1[2], out pulses1[3], dec, pulses2[1], t1);
        DecodeSplit(out pulses0[4], out pulses0[5], dec, pulses1[2], t0);
        DecodeSplit(out pulses0[6], out pulses0[7], dec, pulses1[3], t0);
        DecodeSplit(out pulses2[2], out pulses2[3], dec, pulses3[1], t2);
        DecodeSplit(out pulses1[4], out pulses1[5], dec, pulses2[2], t1);
        DecodeSplit(out pulses0[8], out pulses0[9], dec, pulses1[4], t0);
        DecodeSplit(out pulses0[10], out pulses0[11], dec, pulses1[5], t0);
        DecodeSplit(out pulses1[6], out pulses1[7], dec, pulses2[3], t1);
        DecodeSplit(out pulses0[12], out pulses0[13], dec, pulses1[6], t0);
        DecodeSplit(out pulses0[14], out pulses0[15], dec, pulses1[7], t0);
    }

    /// <summary>silk_decode_signs.</summary>
    private static void DecodeSigns(RangeDecoder dec, int[] pulses, int length, int signalType, int quantOffsetType,
        ReadOnlySpan<int> sumPulses)
    {
        Span<byte> icdf = stackalloc byte[2];
        icdf[1] = 0;
        int q = 0;
        int icdfBase = SMULBB(7, quantOffsetType + (signalType << 1));
        length = (length + ShellCodecFrameLength / 2) >> Log2ShellCodecFrameLength;
        for (int i = 0; i < length; i++)
        {
            int p = sumPulses[i];
            if (p > 0)
            {
                icdf[0] = SilkTables.sign_iCDF[icdfBase + Math.Min(p & 0x1F, 6)];
                for (int j = 0; j < ShellCodecFrameLength; j++)
                {
                    if (pulses[q + j] > 0)
                    {
                        pulses[q + j] *= (dec.Icdf(icdf, 8) << 1) - 1;
                    }
                }
            }
            q += ShellCodecFrameLength;
        }
    }

    /// <summary>silk_gains_dequant.</summary>
    private static void GainsDequant(int[] gainQ16, sbyte[] ind, ref sbyte prevInd, bool conditional, int nbSubfr)
    {
        for (int k = 0; k < nbSubfr; k++)
        {
            if (k == 0 && !conditional)
            {
                prevInd = (sbyte)Math.Max(ind[k], prevInd - 16);
            }
            else
            {
                int indTmp = ind[k] + MinDeltaGainQuant;
                int doubleStepSizeThreshold = 2 * MaxDeltaGainQuant - NLevelsQGain + prevInd;
                if (indTmp > doubleStepSizeThreshold)
                {
                    prevInd = (sbyte)(prevInd + (LSHIFT(indTmp, 1) - doubleStepSizeThreshold));
                }
                else
                {
                    prevInd = (sbyte)(prevInd + indTmp);
                }
            }
            prevInd = (sbyte)LIMIT(prevInd, 0, NLevelsQGain - 1);
            gainQ16[k] = Log2Lin(Math.Min(SMULWB(GainInvScaleQ16, prevInd) + GainOffset, 3967));
        }
    }

    /// <summary>silk_decode_pitch.</summary>
    private static void DecodePitch(int lagIndex, int contourIndex, int[] pitchLags, int fsKhz, int nbSubfr)
    {
        sbyte[] lagCb;
        int cbkSize;
        if (fsKhz == 8)
        {
            if (nbSubfr == MaxNbSubfr)
            {
                lagCb = SilkTables.CB_lags_stage2;
                cbkSize = PeNbCbksStage2Ext;
            }
            else
            {
                lagCb = SilkTables.CB_lags_stage2_10_ms;
                cbkSize = PeNbCbksStage2_10ms;
            }
        }
        else
        {
            if (nbSubfr == MaxNbSubfr)
            {
                lagCb = SilkTables.CB_lags_stage3;
                cbkSize = PeNbCbksStage3Max;
            }
            else
            {
                lagCb = SilkTables.CB_lags_stage3_10_ms;
                cbkSize = PeNbCbksStage3_10ms;
            }
        }

        int minLag = SMULBB(PeMinLagMs, fsKhz);
        int maxLag = SMULBB(PeMaxLagMs, fsKhz);
        int lag = minLag + lagIndex;
        for (int k = 0; k < nbSubfr; k++)
        {
            pitchLags[k] = lag + lagCb[k * cbkSize + contourIndex];
            pitchLags[k] = LIMIT(pitchLags[k], minLag, maxLag);
        }
    }

    /// <summary>silk_decode_parameters.</summary>
    private void DecodeParameters(SilkDecoderControl ctrl, int condCoding)
    {
        Span<short> pNlsfQ15 = stackalloc short[SilkLpc.MaxLpcOrder];
        Span<short> pNlsf0Q15 = stackalloc short[SilkLpc.MaxLpcOrder];
        SilkSideInfoIndices ix = Indices;

        GainsDequant(ctrl.Gains_Q16, ix.GainsIndices, ref LastGainIndex, condCoding == CodeConditionally, NbSubfr);

        SilkLpc.NlsfDecode(pNlsfQ15, ix.NLSFIndices, _nlsfCb!);
        SilkLpc.Nlsf2A(ctrl.PredCoef_Q12[1], pNlsfQ15, LpcOrder);

        if (FirstFrameAfterReset == 1)
        {
            ix.NLSFInterpCoef_Q2 = 4;
        }

        if (ix.NLSFInterpCoef_Q2 < 4)
        {
            for (int i = 0; i < LpcOrder; i++)
            {
                pNlsf0Q15[i] = (short)(PrevNlsfQ15[i] + ((ix.NLSFInterpCoef_Q2 * (pNlsfQ15[i] - PrevNlsfQ15[i])) >> 2));
            }
            SilkLpc.Nlsf2A(ctrl.PredCoef_Q12[0], pNlsf0Q15, LpcOrder);
        }
        else
        {
            Array.Copy(ctrl.PredCoef_Q12[1], ctrl.PredCoef_Q12[0], LpcOrder);
        }

        pNlsfQ15[..LpcOrder].CopyTo(PrevNlsfQ15);

        if (LossCnt != 0)
        {
            SilkLpc.Bwexpander(ctrl.PredCoef_Q12[0], LpcOrder, BweAfterLossQ16);
            SilkLpc.Bwexpander(ctrl.PredCoef_Q12[1], LpcOrder, BweAfterLossQ16);
        }

        if (ix.SignalType == TypeVoiced)
        {
            DecodePitch(ix.LagIndex, ix.ContourIndex, ctrl.PitchL, FsKhz, NbSubfr);

            sbyte[] cbk = SilkTables.LTP_vq_ptrs_Q7[ix.PERIndex];
            for (int k = 0; k < NbSubfr; k++)
            {
                int Ix = ix.LTPIndex[k];
                for (int i = 0; i < LtpOrder; i++)
                {
                    ctrl.LTPCoef_Q14[k * LtpOrder + i] = (short)LSHIFT(cbk[Ix * LtpOrder + i], 7);
                }
            }
            ctrl.LTP_scale_Q14 = SilkTables.LTPScales_table_Q14[ix.LTP_scaleIndex];
        }
        else
        {
            Array.Clear(ctrl.PitchL, 0, NbSubfr);
            Array.Clear(ctrl.LTPCoef_Q14, 0, LtpOrder * NbSubfr);
            ix.PERIndex = 0;
            ctrl.LTP_scale_Q14 = 0;
        }
    }

    /// <summary>silk_decode_core: excitation, LTP and LPC synthesis.</summary>
    private void DecodeCore(SilkDecoderControl ctrl, Span<short> xq, int[] pulses)
    {
        short[] sLtp = _sLtp;
        int[] sLtpQ15 = _sLtpQ15;
        int[] resQ14 = _resQ14;
        int[] sLpcQ14 = _sLpcQ14;
        Span<short> aQ12Tmp = stackalloc short[SilkLpc.MaxLpcOrder];
        SilkSideInfoIndices ix = Indices;
        int lag = 0;

        int offsetQ10 = SilkTables.Quantization_Offsets_Q10[(ix.SignalType >> 1) * 2 + ix.QuantOffsetType];
        bool nlsfInterpolationFlag = ix.NLSFInterpCoef_Q2 < 1 << 2;

        int randSeed = ix.Seed;
        for (int i = 0; i < FrameLength; i++)
        {
            randSeed = RAND(randSeed);
            int e = LSHIFT(pulses[i], 14);
            if (e > 0)
            {
                e -= QuantLevelAdjustQ10 << 4;
            }
            else if (e < 0)
            {
                e += QuantLevelAdjustQ10 << 4;
            }
            e += offsetQ10 << 4;
            if (randSeed < 0)
            {
                e = -e;
            }
            ExcQ14[i] = e;
            randSeed = ADD32_ovflw(randSeed, pulses[i]);
        }

        Array.Copy(SLpcQ14Buf, sLpcQ14, SilkLpc.MaxLpcOrder);
        int pexc = 0;
        int pxq = 0;
        int sLtpBufIdx = LtpMemLength;

        for (int k = 0; k < NbSubfr; k++)
        {
            int[] presArr = resQ14;
            int presOff = 0;
            short[] aQ12 = ctrl.PredCoef_Q12[k >> 1];
            aQ12.AsSpan(0, LpcOrder).CopyTo(aQ12Tmp);
            int bOff = k * LtpOrder;
            short[] bQ14 = ctrl.LTPCoef_Q14;
            int signalType = ix.SignalType;

            int gainQ10 = ctrl.Gains_Q16[k] >> 6;
            int invGainQ31 = INVERSE32_varQ(ctrl.Gains_Q16[k], 47);

            int gainAdjQ16;
            if (ctrl.Gains_Q16[k] != PrevGainQ16)
            {
                gainAdjQ16 = DIV32_varQ(PrevGainQ16, ctrl.Gains_Q16[k], 16);
                for (int i = 0; i < SilkLpc.MaxLpcOrder; i++)
                {
                    sLpcQ14[i] = SMULWW(gainAdjQ16, sLpcQ14[i]);
                }
            }
            else
            {
                gainAdjQ16 = 1 << 16;
            }

            PrevGainQ16 = ctrl.Gains_Q16[k];

            if (LossCnt != 0 && PrevSignalType == TypeVoiced && ix.SignalType != TypeVoiced && k < MaxNbSubfr / 2)
            {
                Array.Clear(bQ14, bOff, LtpOrder);
                bQ14[bOff + LtpOrder / 2] = (short)FixConst(0.25, 14);
                signalType = TypeVoiced;
                ctrl.PitchL[k] = LagPrev;
            }

            if (signalType == TypeVoiced)
            {
                lag = ctrl.PitchL[k];

                if (k == 0 || (k == 2 && nlsfInterpolationFlag))
                {
                    int startIdx = LtpMemLength - lag - LpcOrder - LtpOrder / 2;
                    if (k == 2)
                    {
                        xq[..(2 * SubfrLength)].CopyTo(OutBuf.AsSpan(LtpMemLength));
                    }
                    SilkLpc.LpcAnalysisFilter(sLtp.AsSpan(startIdx), OutBuf.AsSpan(startIdx + k * SubfrLength), aQ12,
                        LtpMemLength - startIdx, LpcOrder);

                    if (k == 0)
                    {
                        invGainQ31 = LSHIFT(SMULWB(invGainQ31, ctrl.LTP_scale_Q14), 2);
                    }
                    for (int i = 0; i < lag + LtpOrder / 2; i++)
                    {
                        sLtpQ15[sLtpBufIdx - i - 1] = SMULWB(invGainQ31, sLtp[LtpMemLength - i - 1]);
                    }
                }
                else
                {
                    if (gainAdjQ16 != 1 << 16)
                    {
                        for (int i = 0; i < lag + LtpOrder / 2; i++)
                        {
                            sLtpQ15[sLtpBufIdx - i - 1] = SMULWW(gainAdjQ16, sLtpQ15[sLtpBufIdx - i - 1]);
                        }
                    }
                }
            }

            if (signalType == TypeVoiced)
            {
                int predLag = sLtpBufIdx - lag + LtpOrder / 2;
                short b0 = bQ14[bOff], b1 = bQ14[bOff + 1], b2 = bQ14[bOff + 2], b3 = bQ14[bOff + 3], b4 = bQ14[bOff + 4];
                for (int i = 0; i < SubfrLength; i++)
                {
                    int ltpPredQ13 = 2;
                    ltpPredQ13 = SMLAWB(ltpPredQ13, sLtpQ15[predLag], b0);
                    ltpPredQ13 = SMLAWB(ltpPredQ13, sLtpQ15[predLag - 1], b1);
                    ltpPredQ13 = SMLAWB(ltpPredQ13, sLtpQ15[predLag - 2], b2);
                    ltpPredQ13 = SMLAWB(ltpPredQ13, sLtpQ15[predLag - 3], b3);
                    ltpPredQ13 = SMLAWB(ltpPredQ13, sLtpQ15[predLag - 4], b4);
                    predLag++;

                    resQ14[i] = ADD_LSHIFT32(ExcQ14[pexc + i], ltpPredQ13, 1);
                    sLtpQ15[sLtpBufIdx] = LSHIFT(resQ14[i], 1);
                    sLtpBufIdx++;
                }
            }
            else
            {
                presArr = ExcQ14;
                presOff = pexc;
            }

            for (int i = 0; i < SubfrLength; i++)
            {
                int m = SilkLpc.MaxLpcOrder + i;
                int lpcPredQ10 = LpcOrder >> 1;
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 1], aQ12Tmp[0]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 2], aQ12Tmp[1]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 3], aQ12Tmp[2]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 4], aQ12Tmp[3]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 5], aQ12Tmp[4]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 6], aQ12Tmp[5]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 7], aQ12Tmp[6]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 8], aQ12Tmp[7]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 9], aQ12Tmp[8]);
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 10], aQ12Tmp[9]);
                if (LpcOrder == 16)
                {
                    lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 11], aQ12Tmp[10]);
                    lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 12], aQ12Tmp[11]);
                    lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 13], aQ12Tmp[12]);
                    lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 14], aQ12Tmp[13]);
                    lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 15], aQ12Tmp[14]);
                    lpcPredQ10 = SMLAWB(lpcPredQ10, sLpcQ14[m - 16], aQ12Tmp[15]);
                }

                sLpcQ14[m] = ADD_LSHIFT32(presArr[presOff + i], lpcPredQ10, 4);
                xq[pxq + i] = (short)SAT16(RSHIFT_ROUND(SMULWW(sLpcQ14[m], gainQ10), 8));
            }

            Array.Copy(sLpcQ14, SubfrLength, sLpcQ14, 0, SilkLpc.MaxLpcOrder);
            pexc += SubfrLength;
            pxq += SubfrLength;
        }

        Array.Copy(sLpcQ14, SLpcQ14Buf, SilkLpc.MaxLpcOrder);
    }
}
