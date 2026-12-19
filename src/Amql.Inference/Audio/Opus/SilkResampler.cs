using static Amql.Inference.Audio.Opus.SilkMath;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The SILK resampler (silk/resampler.c and resampler_private_*.c), the decoder direction: from the
/// internal 8, 12 or 16 kHz to an API rate of 8, 12, 16, 24 or 48 kHz. Carries the RFC 8251
/// section 5 fix to the IIR/FIR buffer (int16 copies, twice the batch size).
/// </summary>
internal sealed class SilkResampler
{
    private const int MaxFirOrder = 36;
    private const int MaxIirOrder = 6;
    private const int OrderFir12 = 8;
    private const int DownOrderFir0 = 18;
    private const int DownOrderFir1 = 24;
    private const int DownOrderFir2 = 36;
    private const int MaxBatchSizeMs = 10;
    private const int MaxBatchSizeIn = MaxBatchSizeMs * 48;

    private const int UseCopy = 0;
    private const int UseUp2Hq = 1;
    private const int UseIirFir = 2;
    private const int UseDownFir = 3;

    private static readonly sbyte[] DelayMatrixDec =
    [
        // in \ out  8  12  16  24  48
        /*  8 */     4,  0,  2,  0,  0,
        /* 12 */     0,  9,  4,  7,  4,
        /* 16 */     0,  3, 12,  7,  7,
    ];

    private static readonly short[] Up2Hq0 = [1746, 14986, 39083 - 65536];
    private static readonly short[] Up2Hq1 = [6854, 25769, 55542 - 65536];

    private static readonly short[] Coefs3_4 =
    [
        -20694, -13867,
        -49, 64, 17, -157, 353, -496, 163, 11047, 22205,
        -39, 6, 91, -170, 186, 23, -896, 6336, 19928,
        -19, -36, 102, -89, -24, 328, -951, 2568, 15909,
    ];

    private static readonly short[] Coefs2_3 =
    [
        -14457, -14019,
        64, 128, -122, 36, 310, -768, 584, 9267, 17733,
        12, 128, 18, -142, 288, -117, -865, 4123, 14459,
    ];

    private static readonly short[] Coefs1_2 =
    [
        616, -14323,
        -10, 39, 58, -46, -84, 120, 184, -315, -541, 1284, 5380, 9024,
    ];

    private static readonly short[] Coefs1_3 =
    [
        16102, -15162,
        -13, 0, 20, 26, 5, -31, -43, -4, 65, 90, 7, -157, -248, -44, 593, 1583, 2612, 3271,
    ];

    private static readonly short[] Coefs1_4 =
    [
        22500, -15099,
        3, -14, -20, -15, 2, 25, 37, 25, -16, -71, -107, -79, 50, 292, 623, 982, 1288, 1464,
    ];

    private static readonly short[] Coefs1_6 =
    [
        27540, -15257,
        17, 12, 8, 1, -10, -22, -30, -32, -22, 3, 44, 100, 168, 243, 317, 381, 429, 455,
    ];

    /// <summary>silk_resampler_frac_FIR_12[12][4], flattened.</summary>
    private static readonly short[] FracFir12 =
    [
        189, -600, 617, 30567,
        117, -159, -1070, 29704,
        52, 221, -2392, 28276,
        -4, 529, -3350, 26341,
        -48, 758, -3956, 23973,
        -80, 905, -4235, 21254,
        -99, 972, -4222, 18278,
        -107, 967, -3957, 15143,
        -103, 896, -3487, 11950,
        -91, 773, -2865, 8798,
        -71, 611, -2143, 5784,
        -46, 425, -1375, 2996,
    ];

    private readonly int[] _sIir = new int[MaxIirOrder];
    private readonly int[] _sFir32 = new int[MaxFirOrder];
    private readonly short[] _sFir16 = new short[OrderFir12];
    private readonly short[] _delayBuf = new short[48];
    private int _function;
    private int _batchSize;
    private int _invRatioQ16;
    private int _firOrder;
    private int _firFracs;
    private int _fsInKhz;
    private int _fsOutKhz;
    private int _inputDelay;
    private short[] _coefs = [];

    private readonly short[] _bufIirFir = new short[2 * MaxBatchSizeIn + OrderFir12];
    private readonly int[] _bufDownFir = new int[MaxBatchSizeIn + MaxFirOrder];

    /// <summary>The zeroed state of a silk_memset of the decoder (no rates set).</summary>
    public void Clear()
    {
        Array.Clear(_sIir);
        Array.Clear(_sFir32);
        Array.Clear(_sFir16);
        Array.Clear(_delayBuf);
        _function = 0;
        _batchSize = 0;
        _invRatioQ16 = 0;
        _firOrder = 0;
        _firFracs = 0;
        _fsInKhz = 0;
        _fsOutKhz = 0;
        _inputDelay = 0;
        _coefs = [];
    }

    /// <summary>The struct copy dec_API.c makes from channel 0's resampler to channel 1's.</summary>
    public void CopyFrom(SilkResampler other)
    {
        Array.Copy(other._sIir, _sIir, _sIir.Length);
        Array.Copy(other._sFir32, _sFir32, _sFir32.Length);
        Array.Copy(other._sFir16, _sFir16, _sFir16.Length);
        Array.Copy(other._delayBuf, _delayBuf, _delayBuf.Length);
        _function = other._function;
        _batchSize = other._batchSize;
        _invRatioQ16 = other._invRatioQ16;
        _firOrder = other._firOrder;
        _firFracs = other._firFracs;
        _fsInKhz = other._fsInKhz;
        _fsOutKhz = other._fsOutKhz;
        _inputDelay = other._inputDelay;
        _coefs = other._coefs;
    }

    private static int RateId(int r) => ((((r >> 12) - (r > 16000 ? 1 : 0)) >> (r > 24000 ? 1 : 0)) - 1);

    /// <summary>silk_resampler_init with forEnc = 0.</summary>
    public void Init(int fsHzIn, int fsHzOut)
    {
        Clear();
        if ((fsHzIn != 8000 && fsHzIn != 12000 && fsHzIn != 16000) ||
            (fsHzOut != 8000 && fsHzOut != 12000 && fsHzOut != 16000 && fsHzOut != 24000 && fsHzOut != 48000))
        {
            throw new ArgumentOutOfRangeException(nameof(fsHzOut), $"SILK resampler: unsupported rates {fsHzIn} -> {fsHzOut}.");
        }
        _inputDelay = DelayMatrixDec[RateId(fsHzIn) * 5 + RateId(fsHzOut)];
        _fsInKhz = fsHzIn / 1000;
        _fsOutKhz = fsHzOut / 1000;
        _batchSize = _fsInKhz * MaxBatchSizeMs;

        int up2x = 0;
        if (fsHzOut > fsHzIn)
        {
            if (fsHzOut == fsHzIn * 2)
            {
                _function = UseUp2Hq;
            }
            else
            {
                _function = UseIirFir;
                up2x = 1;
            }
        }
        else if (fsHzOut < fsHzIn)
        {
            _function = UseDownFir;
            if (fsHzOut * 4 == fsHzIn * 3)
            {
                _firFracs = 3;
                _firOrder = DownOrderFir0;
                _coefs = Coefs3_4;
            }
            else if (fsHzOut * 3 == fsHzIn * 2)
            {
                _firFracs = 2;
                _firOrder = DownOrderFir0;
                _coefs = Coefs2_3;
            }
            else if (fsHzOut * 2 == fsHzIn)
            {
                _firFracs = 1;
                _firOrder = DownOrderFir1;
                _coefs = Coefs1_2;
            }
            else if (fsHzOut * 3 == fsHzIn)
            {
                _firFracs = 1;
                _firOrder = DownOrderFir2;
                _coefs = Coefs1_3;
            }
            else if (fsHzOut * 4 == fsHzIn)
            {
                _firFracs = 1;
                _firOrder = DownOrderFir2;
                _coefs = Coefs1_4;
            }
            else if (fsHzOut * 6 == fsHzIn)
            {
                _firFracs = 1;
                _firOrder = DownOrderFir2;
                _coefs = Coefs1_6;
            }
            else
            {
                throw new ArgumentOutOfRangeException(nameof(fsHzOut), $"SILK resampler: no filter for {fsHzIn} -> {fsHzOut}.");
            }
        }
        else
        {
            _function = UseCopy;
        }

        _invRatioQ16 = LSHIFT((fsHzIn << (14 + up2x)) / fsHzOut, 2);
        while (SMULWW(_invRatioQ16, fsHzOut) < (fsHzIn << up2x))
        {
            _invRatioQ16++;
        }
    }

    /// <summary>silk_resampler: inLen input samples (at least 1 ms) to output; returns nothing, as C.</summary>
    public void Process(Span<short> output, ReadOnlySpan<short> input, int inLen)
    {
        int nSamples = _fsInKhz - _inputDelay;
        input[..nSamples].CopyTo(_delayBuf.AsSpan(_inputDelay));
        switch (_function)
        {
            case UseUp2Hq:
                Up2Hq(_sIir, output, _delayBuf, _fsInKhz);
                Up2Hq(_sIir, output[_fsOutKhz..], input[nSamples..], inLen - _fsInKhz);
                break;
            case UseIirFir:
                IirFir(output, _delayBuf, _fsInKhz);
                IirFir(output[_fsOutKhz..], input[nSamples..], inLen - _fsInKhz);
                break;
            case UseDownFir:
                DownFir(output, _delayBuf, _fsInKhz);
                DownFir(output[_fsOutKhz..], input[nSamples..], inLen - _fsInKhz);
                break;
            default:
                _delayBuf.AsSpan(0, _fsInKhz).CopyTo(output);
                input.Slice(nSamples, inLen - _fsInKhz).CopyTo(output[_fsOutKhz..]);
                break;
        }
        input.Slice(inLen - _inputDelay, _inputDelay).CopyTo(_delayBuf);
    }

    /// <summary>silk_resampler_private_up2_HQ.</summary>
    private static void Up2Hq(int[] s, Span<short> output, ReadOnlySpan<short> input, int len)
    {
        for (int k = 0; k < len; k++)
        {
            int in32 = LSHIFT(input[k], 10);

            int y = in32 - s[0];
            int x = SMULWB(y, Up2Hq0[0]);
            int out32_1 = s[0] + x;
            s[0] = in32 + x;

            y = out32_1 - s[1];
            x = SMULWB(y, Up2Hq0[1]);
            int out32_2 = s[1] + x;
            s[1] = out32_1 + x;

            y = out32_2 - s[2];
            x = SMLAWB(y, y, Up2Hq0[2]);
            out32_1 = s[2] + x;
            s[2] = out32_2 + x;

            output[2 * k] = (short)SAT16(RSHIFT_ROUND(out32_1, 10));

            y = in32 - s[3];
            x = SMULWB(y, Up2Hq1[0]);
            out32_1 = s[3] + x;
            s[3] = in32 + x;

            y = out32_1 - s[4];
            x = SMULWB(y, Up2Hq1[1]);
            out32_2 = s[4] + x;
            s[4] = out32_1 + x;

            y = out32_2 - s[5];
            x = SMLAWB(y, y, Up2Hq1[2]);
            out32_1 = s[5] + x;
            s[5] = out32_2 + x;

            output[2 * k + 1] = (short)SAT16(RSHIFT_ROUND(out32_1, 10));
        }
    }

    /// <summary>silk_resampler_private_IIR_FIR_INTERPOL; returns the number of samples written.</summary>
    private static int IirFirInterpol(Span<short> output, short[] buf, int maxIndexQ16, int indexIncrementQ16)
    {
        int n = 0;
        for (int indexQ16 = 0; indexQ16 < maxIndexQ16; indexQ16 += indexIncrementQ16)
        {
            int tableIndex = SMULWB(indexQ16 & 0xFFFF, 12);
            int p = indexQ16 >> 16;
            int t0 = tableIndex * 4;
            int t1 = (11 - tableIndex) * 4;
            int resQ15 = SMULBB(buf[p], FracFir12[t0 + 0]);
            resQ15 = SMLABB(resQ15, buf[p + 1], FracFir12[t0 + 1]);
            resQ15 = SMLABB(resQ15, buf[p + 2], FracFir12[t0 + 2]);
            resQ15 = SMLABB(resQ15, buf[p + 3], FracFir12[t0 + 3]);
            resQ15 = SMLABB(resQ15, buf[p + 4], FracFir12[t1 + 3]);
            resQ15 = SMLABB(resQ15, buf[p + 5], FracFir12[t1 + 2]);
            resQ15 = SMLABB(resQ15, buf[p + 6], FracFir12[t1 + 1]);
            resQ15 = SMLABB(resQ15, buf[p + 7], FracFir12[t1 + 0]);
            output[n++] = (short)SAT16(RSHIFT_ROUND(resQ15, 15));
        }
        return n;
    }

    /// <summary>silk_resampler_private_IIR_FIR, with the RFC 8251 buffer fix.</summary>
    private void IirFir(Span<short> output, ReadOnlySpan<short> input, int inLen)
    {
        short[] buf = _bufIirFir;
        _sFir16.AsSpan().CopyTo(buf);
        int indexIncrementQ16 = _invRatioQ16;
        int nSamplesIn;
        while (true)
        {
            nSamplesIn = Math.Min(inLen, _batchSize);
            Up2Hq(_sIir, buf.AsSpan(OrderFir12), input, nSamplesIn);
            int maxIndexQ16 = LSHIFT(nSamplesIn, 16 + 1);
            int written = IirFirInterpol(output, buf, maxIndexQ16, indexIncrementQ16);
            output = output[written..];
            input = input[nSamplesIn..];
            inLen -= nSamplesIn;
            if (inLen > 0)
            {
                buf.AsSpan(nSamplesIn << 1, OrderFir12).CopyTo(buf);
            }
            else
            {
                break;
            }
        }
        buf.AsSpan(nSamplesIn << 1, OrderFir12).CopyTo(_sFir16);
    }

    /// <summary>silk_resampler_private_AR2.</summary>
    private static void Ar2(int[] s, Span<int> outQ8, ReadOnlySpan<short> input, short[] aQ14, int len)
    {
        for (int k = 0; k < len; k++)
        {
            int out32 = ADD_LSHIFT32(s[0], input[k], 8);
            outQ8[k] = out32;
            out32 = LSHIFT(out32, 2);
            s[0] = SMLAWB(s[1], out32, aQ14[0]);
            s[1] = SMULWB(out32, aQ14[1]);
        }
    }

    /// <summary>silk_resampler_private_down_FIR_INTERPOL; returns the number of samples written.</summary>
    private static int DownFirInterpol(Span<short> output, int[] buf, short[] coefs, int firOrder, int firFracs,
        int maxIndexQ16, int indexIncrementQ16)
    {
        const int c = 2; // FIR coefficients start after the two AR2 coefficients
        int n = 0;
        switch (firOrder)
        {
            case DownOrderFir0:
                for (int indexQ16 = 0; indexQ16 < maxIndexQ16; indexQ16 += indexIncrementQ16)
                {
                    int p = indexQ16 >> 16;
                    int interpolInd = SMULWB(indexQ16 & 0xFFFF, firFracs);
                    int ip = c + DownOrderFir0 / 2 * interpolInd;
                    int resQ6 = SMULWB(buf[p + 0], coefs[ip + 0]);
                    resQ6 = SMLAWB(resQ6, buf[p + 1], coefs[ip + 1]);
                    resQ6 = SMLAWB(resQ6, buf[p + 2], coefs[ip + 2]);
                    resQ6 = SMLAWB(resQ6, buf[p + 3], coefs[ip + 3]);
                    resQ6 = SMLAWB(resQ6, buf[p + 4], coefs[ip + 4]);
                    resQ6 = SMLAWB(resQ6, buf[p + 5], coefs[ip + 5]);
                    resQ6 = SMLAWB(resQ6, buf[p + 6], coefs[ip + 6]);
                    resQ6 = SMLAWB(resQ6, buf[p + 7], coefs[ip + 7]);
                    resQ6 = SMLAWB(resQ6, buf[p + 8], coefs[ip + 8]);
                    ip = c + DownOrderFir0 / 2 * (firFracs - 1 - interpolInd);
                    resQ6 = SMLAWB(resQ6, buf[p + 17], coefs[ip + 0]);
                    resQ6 = SMLAWB(resQ6, buf[p + 16], coefs[ip + 1]);
                    resQ6 = SMLAWB(resQ6, buf[p + 15], coefs[ip + 2]);
                    resQ6 = SMLAWB(resQ6, buf[p + 14], coefs[ip + 3]);
                    resQ6 = SMLAWB(resQ6, buf[p + 13], coefs[ip + 4]);
                    resQ6 = SMLAWB(resQ6, buf[p + 12], coefs[ip + 5]);
                    resQ6 = SMLAWB(resQ6, buf[p + 11], coefs[ip + 6]);
                    resQ6 = SMLAWB(resQ6, buf[p + 10], coefs[ip + 7]);
                    resQ6 = SMLAWB(resQ6, buf[p + 9], coefs[ip + 8]);
                    output[n++] = (short)SAT16(RSHIFT_ROUND(resQ6, 6));
                }
                break;
            case DownOrderFir1:
            case DownOrderFir2:
                int half = firOrder / 2;
                for (int indexQ16 = 0; indexQ16 < maxIndexQ16; indexQ16 += indexIncrementQ16)
                {
                    int p = indexQ16 >> 16;
                    int resQ6 = SMULWB(buf[p] + buf[p + firOrder - 1], coefs[c]);
                    for (int j = 1; j < half; j++)
                    {
                        resQ6 = SMLAWB(resQ6, buf[p + j] + buf[p + firOrder - 1 - j], coefs[c + j]);
                    }
                    output[n++] = (short)SAT16(RSHIFT_ROUND(resQ6, 6));
                }
                break;
        }
        return n;
    }

    /// <summary>silk_resampler_private_down_FIR.</summary>
    private void DownFir(Span<short> output, ReadOnlySpan<short> input, int inLen)
    {
        int[] buf = _bufDownFir;
        Array.Copy(_sFir32, buf, _firOrder);
        int indexIncrementQ16 = _invRatioQ16;
        int nSamplesIn;
        while (true)
        {
            nSamplesIn = Math.Min(inLen, _batchSize);
            Ar2(_sIir, buf.AsSpan(_firOrder), input, _coefs, nSamplesIn);
            int maxIndexQ16 = LSHIFT(nSamplesIn, 16);
            int written = DownFirInterpol(output, buf, _coefs, _firOrder, _firFracs, maxIndexQ16, indexIncrementQ16);
            output = output[written..];
            input = input[nSamplesIn..];
            inLen -= nSamplesIn;
            if (inLen > 1)
            {
                Array.Copy(buf, nSamplesIn, buf, 0, _firOrder);
            }
            else
            {
                break;
            }
        }
        Array.Copy(buf, nSamplesIn, _sFir32, 0, _firOrder);
    }
}
