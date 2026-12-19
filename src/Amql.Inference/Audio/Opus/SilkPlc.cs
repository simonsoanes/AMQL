using static Amql.Inference.Audio.Opus.SilkMath;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// Packet loss concealment (silk/PLC.c) and comfort noise generation (silk/CNG.c) of one SILK
/// channel, as in RFC 6716.
/// </summary>
internal sealed partial class SilkChannelDecoder
{
    private const int NbAtt = 2;
    private const int VPitchGainStartMinQ14 = 11469;
    private const int VPitchGainStartMaxQ14 = 15565;
    private const int MaxPitchLagMs = 18;
    private const int RandBufSize = 128;
    private const int RandBufMask = RandBufSize - 1;
    private const int Log2InvLpcGainHighThres = 3;
    private const int Log2InvLpcGainLowThres = 8;
    private const int PitchDriftFacQ16 = 655;
    private const int CngBufMaskMax = 255;
    private const int CngGainSmthQ16 = 4634;
    private const int CngNlsfSmthQ16 = 16348;

    private static readonly short[] HarmAttQ15 = [32440, 31130];
    private static readonly short[] PlcRandAttenuateVQ15 = [31130, 26214];
    private static readonly short[] PlcRandAttenuateUvQ15 = [32440, 29491];
    private static readonly int BweCoefQ16 = FixConst(0.99, 16);

    // silk_PLC_struct
    private int _plcPitchLQ8;
    private readonly short[] _plcLtpCoefQ14 = new short[LtpOrder];
    private readonly short[] _plcPrevLpcQ12 = new short[SilkLpc.MaxLpcOrder];
    private int _plcLastFrameLost;
    private int _plcRandSeed;
    private short _plcRandScaleQ14;
    private int _plcConcEnergy;
    private int _plcConcEnergyShift;
    private short _plcPrevLtpScaleQ14;
    private readonly int[] _plcPrevGainQ16 = new int[2];
    private int _plcFsKhz;
    private int _plcNbSubfr;
    private int _plcSubfrLength;

    // silk_CNG_struct
    private readonly int[] _cngExcBufQ14 = new int[MaxFrameLength];
    private readonly short[] _cngSmthNlsfQ15 = new short[SilkLpc.MaxLpcOrder];
    private readonly int[] _cngSynthState = new int[SilkLpc.MaxLpcOrder];
    private int _cngSmthGainQ16;
    private int _cngRandSeed;
    private int _cngFsKhz;

    // scratch
    private readonly short[] _plcExcBuf = new short[2 * MaxSubFrameLength];
    private readonly short[] _plcSLtp = new short[MaxFrameLength];
    private readonly int[] _plcSLtpQ14 = new int[2 * MaxFrameLength];
    private readonly int[] _cngSigQ10 = new int[MaxFrameLength + SilkLpc.MaxLpcOrder];

    private void ClearPlcCng()
    {
        _plcPitchLQ8 = 0;
        Array.Clear(_plcLtpCoefQ14);
        Array.Clear(_plcPrevLpcQ12);
        _plcLastFrameLost = 0;
        _plcRandSeed = 0;
        _plcRandScaleQ14 = 0;
        _plcConcEnergy = 0;
        _plcConcEnergyShift = 0;
        _plcPrevLtpScaleQ14 = 0;
        Array.Clear(_plcPrevGainQ16);
        _plcFsKhz = 0;
        _plcNbSubfr = 0;
        _plcSubfrLength = 0;

        Array.Clear(_cngExcBufQ14);
        Array.Clear(_cngSmthNlsfQ15);
        Array.Clear(_cngSynthState);
        _cngSmthGainQ16 = 0;
        _cngRandSeed = 0;
        _cngFsKhz = 0;
    }

    /// <summary>silk_PLC_Reset.</summary>
    private void PlcReset()
    {
        _plcPitchLQ8 = LSHIFT(FrameLength, 8 - 1);
        _plcPrevGainQ16[0] = FixConst(1, 16);
        _plcPrevGainQ16[1] = FixConst(1, 16);
        _plcSubfrLength = 20;
        _plcNbSubfr = 2;
    }

    /// <summary>silk_PLC.</summary>
    private void Plc(SilkDecoderControl ctrl, Span<short> frame, bool lost)
    {
        if (FsKhz != _plcFsKhz)
        {
            PlcReset();
            _plcFsKhz = FsKhz;
        }
        if (lost)
        {
            PlcConceal(ctrl, frame);
            LossCnt++;
        }
        else
        {
            PlcUpdate(ctrl);
        }
    }

    /// <summary>silk_PLC_update.</summary>
    private void PlcUpdate(SilkDecoderControl ctrl)
    {
        PrevSignalType = Indices.SignalType;
        int ltpGainQ14 = 0;
        if (Indices.SignalType == TypeVoiced)
        {
            for (int j = 0; j * SubfrLength < ctrl.PitchL[NbSubfr - 1]; j++)
            {
                if (j == NbSubfr)
                {
                    break;
                }
                int tempLtpGainQ14 = 0;
                for (int i = 0; i < LtpOrder; i++)
                {
                    tempLtpGainQ14 += ctrl.LTPCoef_Q14[(NbSubfr - 1 - j) * LtpOrder + i];
                }
                if (tempLtpGainQ14 > ltpGainQ14)
                {
                    ltpGainQ14 = tempLtpGainQ14;
                    Array.Copy(ctrl.LTPCoef_Q14, SMULBB(NbSubfr - 1 - j, LtpOrder), _plcLtpCoefQ14, 0, LtpOrder);
                    _plcPitchLQ8 = LSHIFT(ctrl.PitchL[NbSubfr - 1 - j], 8);
                }
            }

            Array.Clear(_plcLtpCoefQ14);
            _plcLtpCoefQ14[LtpOrder / 2] = (short)ltpGainQ14;

            if (ltpGainQ14 < VPitchGainStartMinQ14)
            {
                int tmp = LSHIFT(VPitchGainStartMinQ14, 10);
                int scaleQ10 = tmp / Math.Max(ltpGainQ14, 1);
                for (int i = 0; i < LtpOrder; i++)
                {
                    _plcLtpCoefQ14[i] = (short)(SMULBB(_plcLtpCoefQ14[i], scaleQ10) >> 10);
                }
            }
            else if (ltpGainQ14 > VPitchGainStartMaxQ14)
            {
                int tmp = LSHIFT(VPitchGainStartMaxQ14, 14);
                int scaleQ14 = tmp / Math.Max(ltpGainQ14, 1);
                for (int i = 0; i < LtpOrder; i++)
                {
                    _plcLtpCoefQ14[i] = (short)(SMULBB(_plcLtpCoefQ14[i], scaleQ14) >> 14);
                }
            }
        }
        else
        {
            _plcPitchLQ8 = LSHIFT(SMULBB(FsKhz, 18), 8);
            Array.Clear(_plcLtpCoefQ14);
        }

        Array.Copy(ctrl.PredCoef_Q12[1], _plcPrevLpcQ12, LpcOrder);
        _plcPrevLtpScaleQ14 = (short)ctrl.LTP_scale_Q14;
        _plcPrevGainQ16[0] = ctrl.Gains_Q16[NbSubfr - 2];
        _plcPrevGainQ16[1] = ctrl.Gains_Q16[NbSubfr - 1];
        _plcSubfrLength = SubfrLength;
        _plcNbSubfr = NbSubfr;
    }

    /// <summary>silk_PLC_conceal.</summary>
    private void PlcConceal(SilkDecoderControl ctrl, Span<short> frame)
    {
        short[] excBuf = _plcExcBuf;
        short[] sLtp = _plcSLtp;
        int[] sLtpQ14 = _plcSLtpQ14;
        Span<short> aQ12 = stackalloc short[SilkLpc.MaxLpcOrder];
        short[] bQ14 = _plcLtpCoefQ14;

        int prevGainQ10_0 = _plcPrevGainQ16[0] >> 6;
        int prevGainQ10_1 = _plcPrevGainQ16[1] >> 6;

        if (FirstFrameAfterReset != 0)
        {
            Array.Clear(_plcPrevLpcQ12);
        }

        int e = 0;
        for (int k = 0; k < 2; k++)
        {
            int g = k == 0 ? prevGainQ10_0 : prevGainQ10_1;
            for (int i = 0; i < _plcSubfrLength; i++)
            {
                excBuf[e + i] = (short)SAT16(SMULWW(ExcQ14[i + (k + _plcNbSubfr - 2) * _plcSubfrLength], g) >> 8);
            }
            e += _plcSubfrLength;
        }

        SilkLpc.SumSqrShift(out int energy1, out int shift1, excBuf, _plcSubfrLength);
        SilkLpc.SumSqrShift(out int energy2, out int shift2, excBuf.AsSpan(_plcSubfrLength), _plcSubfrLength);

        int randPtr;
        if ((energy1 >> shift2) < (energy2 >> shift1))
        {
            randPtr = Math.Max(0, (_plcNbSubfr - 1) * _plcSubfrLength - RandBufSize);
        }
        else
        {
            randPtr = Math.Max(0, _plcNbSubfr * _plcSubfrLength - RandBufSize);
        }

        short randScaleQ14 = _plcRandScaleQ14;

        int harmGainQ15 = HarmAttQ15[Math.Min(NbAtt - 1, LossCnt)];
        int randGainQ15 = PrevSignalType == TypeVoiced
            ? PlcRandAttenuateVQ15[Math.Min(NbAtt - 1, LossCnt)]
            : PlcRandAttenuateUvQ15[Math.Min(NbAtt - 1, LossCnt)];

        SilkLpc.Bwexpander(_plcPrevLpcQ12, LpcOrder, BweCoefQ16);
        _plcPrevLpcQ12.AsSpan(0, LpcOrder).CopyTo(aQ12);

        if (LossCnt == 0)
        {
            randScaleQ14 = 1 << 14;
            if (PrevSignalType == TypeVoiced)
            {
                for (int i = 0; i < LtpOrder; i++)
                {
                    randScaleQ14 = (short)(randScaleQ14 - bQ14[i]);
                }
                randScaleQ14 = Math.Max((short)3277, randScaleQ14);
                randScaleQ14 = (short)(SMULBB(randScaleQ14, _plcPrevLtpScaleQ14) >> 14);
            }
            else
            {
                int invGainQ30 = SilkLpc.LpcInversePredGain(_plcPrevLpcQ12, LpcOrder);
                int downScaleQ30 = Math.Min((1 << 30) >> Log2InvLpcGainHighThres, invGainQ30);
                downScaleQ30 = Math.Max((1 << 30) >> Log2InvLpcGainLowThres, downScaleQ30);
                downScaleQ30 = LSHIFT(downScaleQ30, Log2InvLpcGainHighThres);
                randGainQ15 = SMULWB(downScaleQ30, randGainQ15) >> 14;
            }
        }

        int randSeed = _plcRandSeed;
        int lag = RSHIFT_ROUND(_plcPitchLQ8, 8);
        int sLtpBufIdx = LtpMemLength;

        int idx = LtpMemLength - lag - LpcOrder - LtpOrder / 2;
        SilkLpc.LpcAnalysisFilter(sLtp.AsSpan(idx), OutBuf.AsSpan(idx), aQ12, LtpMemLength - idx, LpcOrder);

        int invGainQ30b = INVERSE32_varQ(_plcPrevGainQ16[1], 46);
        invGainQ30b = Math.Min(invGainQ30b, int.MaxValue >> 1);
        for (int i = idx + LpcOrder; i < LtpMemLength; i++)
        {
            sLtpQ14[i] = SMULWB(invGainQ30b, sLtp[i]);
        }

        for (int k = 0; k < NbSubfr; k++)
        {
            int predLag = sLtpBufIdx - lag + LtpOrder / 2;
            for (int i = 0; i < SubfrLength; i++)
            {
                int ltpPredQ12 = 2;
                ltpPredQ12 = SMLAWB(ltpPredQ12, sLtpQ14[predLag], bQ14[0]);
                ltpPredQ12 = SMLAWB(ltpPredQ12, sLtpQ14[predLag - 1], bQ14[1]);
                ltpPredQ12 = SMLAWB(ltpPredQ12, sLtpQ14[predLag - 2], bQ14[2]);
                ltpPredQ12 = SMLAWB(ltpPredQ12, sLtpQ14[predLag - 3], bQ14[3]);
                ltpPredQ12 = SMLAWB(ltpPredQ12, sLtpQ14[predLag - 4], bQ14[4]);
                predLag++;

                randSeed = RAND(randSeed);
                idx = (randSeed >> 25) & RandBufMask;
                sLtpQ14[sLtpBufIdx] = LSHIFT(SMLAWB(ltpPredQ12, ExcQ14[randPtr + idx], randScaleQ14), 2);
                sLtpBufIdx++;
            }

            for (int j = 0; j < LtpOrder; j++)
            {
                bQ14[j] = (short)(SMULBB(harmGainQ15, bQ14[j]) >> 15);
            }
            randScaleQ14 = (short)(SMULBB(randScaleQ14, randGainQ15) >> 15);

            _plcPitchLQ8 = SMLAWB(_plcPitchLQ8, _plcPitchLQ8, PitchDriftFacQ16);
            _plcPitchLQ8 = Math.Min(_plcPitchLQ8, LSHIFT(SMULBB(MaxPitchLagMs, FsKhz), 8));
            lag = RSHIFT_ROUND(_plcPitchLQ8, 8);
        }

        int lpcBase = LtpMemLength - SilkLpc.MaxLpcOrder;
        Array.Copy(SLpcQ14Buf, 0, sLtpQ14, lpcBase, SilkLpc.MaxLpcOrder);
        for (int i = 0; i < FrameLength; i++)
        {
            int m = lpcBase + SilkLpc.MaxLpcOrder + i;
            int lpcPredQ10 = LpcOrder >> 1;
            for (int j = 0; j < LpcOrder; j++)
            {
                lpcPredQ10 = SMLAWB(lpcPredQ10, sLtpQ14[m - j - 1], aQ12[j]);
            }
            sLtpQ14[m] = ADD_LSHIFT32(sLtpQ14[m], lpcPredQ10, 4);
            frame[i] = (short)SAT16(SAT16(RSHIFT_ROUND(SMULWW(sLtpQ14[m], prevGainQ10_1), 8)));
        }
        Array.Copy(sLtpQ14, lpcBase + FrameLength, SLpcQ14Buf, 0, SilkLpc.MaxLpcOrder);

        _plcRandSeed = randSeed;
        _plcRandScaleQ14 = randScaleQ14;
        for (int i = 0; i < MaxNbSubfr; i++)
        {
            ctrl.PitchL[i] = lag;
        }
    }

    /// <summary>silk_PLC_glue_frames.</summary>
    private void PlcGlueFrames(Span<short> frame, int length)
    {
        if (LossCnt != 0)
        {
            SilkLpc.SumSqrShift(out _plcConcEnergy, out _plcConcEnergyShift, frame, length);
            _plcLastFrameLost = 1;
        }
        else
        {
            if (_plcLastFrameLost != 0)
            {
                SilkLpc.SumSqrShift(out int energy, out int energyShift, frame, length);

                if (energyShift > _plcConcEnergyShift)
                {
                    _plcConcEnergy >>= energyShift - _plcConcEnergyShift;
                }
                else if (energyShift < _plcConcEnergyShift)
                {
                    energy >>= _plcConcEnergyShift - energyShift;
                }

                if (energy > _plcConcEnergy)
                {
                    int lz = CLZ32(_plcConcEnergy);
                    lz--;
                    _plcConcEnergy = LSHIFT(_plcConcEnergy, lz);
                    energy >>= Math.Max(24 - lz, 0);
                    int fracQ24 = _plcConcEnergy / Math.Max(energy, 1);
                    int gainQ16 = LSHIFT(SQRT_APPROX(fracQ24), 4);
                    int slopeQ16 = ((1 << 16) - gainQ16) / length;
                    slopeQ16 = LSHIFT(slopeQ16, 2);
                    for (int i = 0; i < length; i++)
                    {
                        frame[i] = (short)SMULWB(gainQ16, frame[i]);
                        gainQ16 += slopeQ16;
                        if (gainQ16 > 1 << 16)
                        {
                            break;
                        }
                    }
                }
            }
            _plcLastFrameLost = 0;
        }
    }

    /// <summary>silk_CNG_Reset.</summary>
    private void CngReset()
    {
        int nlsfStepQ15 = short.MaxValue / (LpcOrder + 1);
        int nlsfAccQ15 = 0;
        for (int i = 0; i < LpcOrder; i++)
        {
            nlsfAccQ15 += nlsfStepQ15;
            _cngSmthNlsfQ15[i] = (short)nlsfAccQ15;
        }
        _cngSmthGainQ16 = 0;
        _cngRandSeed = 3176576;
    }

    /// <summary>silk_CNG_exc.</summary>
    private static void CngExc(Span<int> residualQ10, int[] excBufQ14, int gainQ16, int length, ref int randSeed)
    {
        int excMask = CngBufMaskMax;
        while (excMask > length)
        {
            excMask >>= 1;
        }
        int seed = randSeed;
        for (int i = 0; i < length; i++)
        {
            seed = RAND(seed);
            int idx = (seed >> 24) & excMask;
            residualQ10[i] = (short)SAT16(SMULWW(excBufQ14[idx], gainQ16 >> 4));
        }
        randSeed = seed;
    }

    /// <summary>silk_CNG: updates the comfort-noise estimate, and adds it to lost frames.</summary>
    private void Cng(SilkDecoderControl ctrl, Span<short> frame, int length)
    {
        Span<short> aQ12 = stackalloc short[SilkLpc.MaxLpcOrder];
        int[] cngSigQ10 = _cngSigQ10;

        if (FsKhz != _cngFsKhz)
        {
            CngReset();
            _cngFsKhz = FsKhz;
        }

        if (LossCnt == 0 && PrevSignalType == TypeNoVoiceActivity)
        {
            for (int i = 0; i < LpcOrder; i++)
            {
                _cngSmthNlsfQ15[i] = (short)(_cngSmthNlsfQ15[i] + SMULWB(PrevNlsfQ15[i] - _cngSmthNlsfQ15[i], CngNlsfSmthQ16));
            }
            int maxGainQ16 = 0;
            int subfr = 0;
            for (int i = 0; i < NbSubfr; i++)
            {
                if (ctrl.Gains_Q16[i] > maxGainQ16)
                {
                    maxGainQ16 = ctrl.Gains_Q16[i];
                    subfr = i;
                }
            }
            Array.Copy(_cngExcBufQ14, 0, _cngExcBufQ14, SubfrLength, (NbSubfr - 1) * SubfrLength);
            Array.Copy(ExcQ14, subfr * SubfrLength, _cngExcBufQ14, 0, SubfrLength);

            for (int i = 0; i < NbSubfr; i++)
            {
                _cngSmthGainQ16 += SMULWB(ctrl.Gains_Q16[i] - _cngSmthGainQ16, CngGainSmthQ16);
            }
        }

        if (LossCnt != 0)
        {
            CngExc(cngSigQ10.AsSpan(SilkLpc.MaxLpcOrder), _cngExcBufQ14, _cngSmthGainQ16, length, ref _cngRandSeed);
            SilkLpc.Nlsf2A(aQ12, _cngSmthNlsfQ15, LpcOrder);
            Array.Copy(_cngSynthState, cngSigQ10, SilkLpc.MaxLpcOrder);
            for (int i = 0; i < length; i++)
            {
                int m = SilkLpc.MaxLpcOrder + i;
                int sumQ6 = LpcOrder >> 1;
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 1], aQ12[0]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 2], aQ12[1]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 3], aQ12[2]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 4], aQ12[3]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 5], aQ12[4]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 6], aQ12[5]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 7], aQ12[6]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 8], aQ12[7]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 9], aQ12[8]);
                sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 10], aQ12[9]);
                if (LpcOrder == 16)
                {
                    sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 11], aQ12[10]);
                    sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 12], aQ12[11]);
                    sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 13], aQ12[12]);
                    sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 14], aQ12[13]);
                    sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 15], aQ12[14]);
                    sumQ6 = SMLAWB(sumQ6, cngSigQ10[m - 16], aQ12[15]);
                }
                cngSigQ10[m] = cngSigQ10[m] + LSHIFT(sumQ6, 4);
                frame[i] = ADD_SAT16(frame[i], RSHIFT_ROUND(sumQ6, 6));
            }
            Array.Copy(cngSigQ10, length, _cngSynthState, 0, SilkLpc.MaxLpcOrder);
        }
        else
        {
            Array.Clear(_cngSynthState, 0, LpcOrder);
        }
    }
}
