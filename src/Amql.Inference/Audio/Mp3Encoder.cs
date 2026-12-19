using static Amql.Inference.Audio.Mp3Tables;

namespace Amql.Inference.Audio;

/// <summary>
/// A streaming MP3 encoder for mono audio: MPEG-1 Layer III at 32, 44.1 and 48 kHz, MPEG-2 at 16,
/// 22.05 and 24 kHz and MPEG-2.5 at 8 to 12 kHz, constant bitrate. The header is an Info frame (with
/// a LAME-style tag giving the encoder delay, so gapless players trim it), then frames come as
/// samples do. Each granule is analysed by the polyphase filterbank and a 36-point MDCT (long blocks
/// only); a simple psychoacoustic model (band energies spread over the Bark scale, a tonality-dependent
/// offset, the absolute threshold of hearing) sets the noise each scale factor band may carry; the
/// outer loop amplifies bands whose noise is over it and the inner loop finds the global gain that
/// fits the bits; Huffman tables and region splits are chosen by counting. Granules that need more
/// bits than their share borrow them from the bit reservoir.
/// </summary>
public sealed class Mp3Encoder
{
    /// <summary>Samples from the encoder's input to the decoder's output: the polyphase filterbank (481) and the MDCT overlap (576).</summary>
    public const int Delay = 1057;

    private readonly int _rate, _bitrate, _version, _rateIndex, _bitrateIndex, _granules, _sideBytes, _maxBegin, _lowpass;
    private readonly int[] _bands;
    private readonly float[] _athBand = new float[22];
    private readonly double[] _bark = new double[22];

    // Analysis: the last 512 input samples, newest first, and the previous granule's subband samples [sb * 18 + slot].
    private readonly float[] _history = new float[512];
    private readonly float[] _previous = new float[576];
    private readonly List<float> _pending = [];
    private long _samplesIn, _framesOut, _bytesOut;
    private int _paddingRest;
    private double _peAverage;

    // The reservoir: free bytes before the next frame's slots, and frames waiting for their slots to fill.
    private int _reservoir;
    private long _slotStart, _writeEnd;
    private readonly List<(byte[] Bytes, long SlotStart, int SlotOffset)> _queue = [];

    /// <param name="sampleRate">One of 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 or 48000.</param>
    /// <param name="bitrate">kbit/s, one the version allows; 0 for <see cref="DefaultBitrate"/>.</param>
    public Mp3Encoder(int sampleRate, int bitrate = 0)
    {
        _version = -1;
        for (int v = 0; v < 3; v++)
        {
            int r = Array.IndexOf(SampleRates[v], sampleRate);
            if (r >= 0)
            {
                _version = v;
                _rateIndex = r;
            }
        }
        if (_version < 0)
        {
            throw new ArgumentException($"MP3 is not made at {sampleRate} Hz: use 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 or 48000");
        }
        _rate = sampleRate;
        _bitrate = bitrate == 0 ? DefaultBitrate(sampleRate) : bitrate;
        _bitrateIndex = Array.IndexOf(Bitrates[_version == 0 ? 0 : 1], _bitrate);
        if (_bitrateIndex <= 0)
        {
            throw new ArgumentException($"MP3 at {sampleRate} Hz is not made at {_bitrate} kbit/s: use one of {string.Join(", ", Bitrates[_version == 0 ? 0 : 1].Skip(1))}");
        }
        _granules = _version == 0 ? 2 : 1;
        _sideBytes = _version == 0 ? 17 : 9;
        _maxBegin = _version == 0 ? 511 : 255;
        _bands = LongBands[RateIndex(_version, _rateIndex)];
        _lowpass = Math.Min(Lowpass(_bitrate), (int)(sampleRate * 0.49));

        // Each band's Bark position and its quietest audible noise (the threshold of hearing, a full-scale
        // sine taken as 96 dB SPL; a full-scale sine gives MDCT lines of about unit energy).
        for (int b = 0; b < 22; b++)
        {
            double lo = _bands[b] * sampleRate / 1152.0, hi = _bands[b + 1] * sampleRate / 1152.0;
            double centre = (lo + hi) / 2;
            _bark[b] = 13 * Math.Atan(0.00076 * centre) + 3.5 * Math.Atan(Math.Pow(centre / 7500, 2));
            double minDb = double.MaxValue;
            for (double f = Math.Max(lo, 20); f <= Math.Max(hi, lo + 1); f += Math.Max(1, (hi - lo) / 8))
            {
                double k = f / 1000;
                double ath = 3.64 * Math.Pow(k, -0.8) - 6.5 * Math.Exp(-0.6 * Math.Pow(k - 3.3, 2)) + 1e-3 * Math.Pow(k, 4);
                minDb = Math.Min(minDb, ath);
            }
            _athBand[b] = (float)(Math.Pow(10, (Math.Min(minDb, 96) - 96) / 10) * (_bands[b + 1] - _bands[b]));
        }
    }

    /// <summary>Whether MP3 carries this sample rate.</summary>
    public static bool MakesRate(int sampleRate) => SampleRates.Any(r => r.Contains(sampleRate));

    /// <summary>64 kbit/s at the MPEG-2 rates (16 to 24 kHz), 96 at the MPEG-1 rates, 32 at the MPEG-2.5 rates.</summary>
    public static int DefaultBitrate(int sampleRate) => sampleRate >= 32000 ? 96 : sampleRate >= 16000 ? 64 : 32;

    /// <summary>The highest frequency kept at a bitrate (mono), much as LAME chooses.</summary>
    private static int Lowpass(int kbps)
    {
        (int Kbps, int Hz)[] table = [(8, 2000), (16, 3700), (24, 3900), (32, 5500), (40, 7000), (48, 7500), (56, 10000), (64, 11000),
            (80, 13500), (96, 15100), (112, 15600), (128, 17000), (160, 17500), (192, 18600), (224, 19400), (256, 19700), (320, 20500)];
        for (int i = 1; i < table.Length; i++)
        {
            if (kbps <= table[i].Kbps)
            {
                var (k0, h0) = table[i - 1];
                var (k1, h1) = table[i];
                return h0 + (h1 - h0) * (kbps - k0) / (k1 - k0);
            }
        }
        return 20500;
    }

    public int SampleRate => _rate;

    /// <summary>kbit/s.</summary>
    public int Bitrate => _bitrate;

    /// <summary>Samples a frame holds.</summary>
    public int SamplesPerFrame => 576 * _granules;

    /// <summary>The Info frame that starts the stream: its encoder delay lets gapless players trim the
    /// start; the length and end padding are not known yet (<see cref="Encode"/> fills them in).</summary>
    public byte[] Header() => InfoFrame(-1, -1, -1);

    /// <summary>The frames these samples complete (frames wait for the next ones' data before they are given).</summary>
    public byte[] Write(ReadOnlySpan<float> samples)
    {
        foreach (float s in samples)
        {
            _pending.Add(Math.Clamp(s, -1f, 1f));
        }
        _samplesIn += samples.Length;
        using var output = new MemoryStream();
        int frame = SamplesPerFrame;
        int used = 0;
        while (_pending.Count - used >= frame)
        {
            EncodeFrame(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_pending).Slice(used, frame), output);
            used += frame;
        }
        _pending.RemoveRange(0, used);
        return output.ToArray();
    }

    /// <summary>The rest: the samples still held, silence until the decoder's delay has passed them, and every waiting frame.</summary>
    public byte[] Finish()
    {
        using var output = new MemoryStream();
        long need = _samplesIn + Delay;
        int frame = SamplesPerFrame;
        var silence = new float[frame];
        while (_framesOut * frame < need || _pending.Count > 0)
        {
            int take = Math.Min(frame, _pending.Count);
            var block = new float[frame];
            System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_pending)[..take].CopyTo(block);
            _pending.RemoveRange(0, take);
            EncodeFrame(take > 0 ? block : silence, output);
        }
        Flush(output, all: true);
        return output.ToArray();
    }

    /// <summary>Frames so far (not counting the Info frame).</summary>
    public long Frames => _framesOut;

    /// <summary>A whole file whose Info frame gives the length, so gapless players trim both ends.</summary>
    public static byte[] Encode(ReadOnlySpan<float> samples, int sampleRate, int bitrate = 0)
    {
        var encoder = new Mp3Encoder(sampleRate, bitrate);
        byte[] body = [.. encoder.Write(samples), .. encoder.Finish()];
        long frames = encoder._framesOut;
        int padding = (int)(frames * encoder.SamplesPerFrame - (Delay - Mp3Decoder.DecoderDelay) - samples.Length);
        var info = encoder.InfoFrame(frames, body.Length, padding);
        return [.. info, .. body];
    }

    // ── Frames and the reservoir ──────────────────────────────────────────

    private int FrameLength(out bool padded)
    {
        int coefficient = _version == 0 ? 144 : 72;
        long whole = (long)coefficient * _bitrate * 1000;
        _paddingRest += (int)(whole % _rate);
        padded = _paddingRest >= _rate;
        if (padded)
        {
            _paddingRest -= _rate;
        }
        return (int)(whole / _rate) + (padded ? 1 : 0);
    }

    private void WriteHeader(BitWriter bits, bool padded)
    {
        bits.Write(0x7FF, 11);
        bits.Write(_version == 0 ? 3u : _version == 1 ? 2u : 0u, 2);
        bits.Write(1, 2);                        // layer III
        bits.Write(1, 1);                        // no CRC
        bits.Write((uint)_bitrateIndex, 4);
        bits.Write((uint)_rateIndex, 2);
        bits.Write(padded ? 1u : 0u, 1);
        bits.Write(0, 1);
        bits.Write(3, 2);                        // mono
        bits.Write(0, 2);
        bits.Write(0, 1);
        bits.Write(1, 1);                        // original
        bits.Write(0, 2);
    }

    private sealed class GranuleCode
    {
        public readonly int[] Ix = new int[576];
        public readonly int[] Scale = new int[22];
        public int GlobalGain, BigValues, Count1Table, Region0, Region1, Part23, Compress;
        public readonly int[] Tables = new int[3];
        public BitWriter Data = new();
    }

    private void EncodeFrame(ReadOnlySpan<float> samples, MemoryStream output)
    {
        int length = FrameLength(out bool padded);
        int slot = length - 4 - _sideBytes;
        int available = (_reservoir + slot) * 8;
        int mean = slot * 8 / _granules;
        var codes = new GranuleCode[_granules];
        int usedBits = 0;
        for (int gr = 0; gr < _granules; gr++)
        {
            var xr = new float[576];
            Analyse(samples.Slice(gr * 576, 576), xr);
            int left = available - usedBits;
            int reservoirShare = left - mean * (_granules - gr);   // what the reservoir adds over the plain share
            codes[gr] = Quantise(xr, mean, Math.Max(0, reservoirShare), left - mean * (_granules - gr - 1));
            usedBits += codes[gr].Part23;
        }

        // Side information, then the main data at main_data_begin bytes before this frame's slots.
        var main = new BitWriter();
        foreach (var c in codes)
        {
            main.Append(c.Data);
        }
        byte[] data = main.ToArray();
        var frame = new byte[length];
        var head = new BitWriter();
        WriteHeader(head, padded);
        head.Write((uint)_reservoir, _version == 0 ? 9 : 8);
        head.Write(0, _version == 0 ? 5 : 1);
        if (_version == 0)
        {
            head.Write(0, 4);                    // no scale factor sharing
        }
        foreach (var c in codes)
        {
            head.Write((uint)c.Part23, 12);
            head.Write((uint)c.BigValues, 9);
            head.Write((uint)c.GlobalGain, 8);
            head.Write((uint)c.Compress, _version == 0 ? 4 : 9);
            head.Write(0, 1);                    // long blocks
            for (int t = 0; t < 3; t++)
            {
                head.Write((uint)c.Tables[t], 5);
            }
            head.Write((uint)c.Region0, 4);
            head.Write((uint)c.Region1, 3);
            if (_version == 0)
            {
                head.Write(0, 1);                // preflag
            }
            head.Write(0, 1);                    // scalefac_scale
            head.Write((uint)c.Count1Table, 1);
        }
        head.ToArray().CopyTo(frame, 0);

        long slotStart = _slotStart;
        _queue.Add((frame, slotStart, 4 + _sideBytes));
        _framesOut++;
        Place(data, slotStart - _reservoir);
        _writeEnd = slotStart - _reservoir + data.Length;
        _slotStart += slot;
        _reservoir = (int)Math.Min(_maxBegin, _slotStart - _writeEnd);
        Flush(output, all: false);
    }

    /// <summary>Copies main data into the slots of the waiting frames from slot-stream position <paramref name="at"/>.</summary>
    private void Place(byte[] data, long at)
    {
        foreach (var (bytes, start, offset) in _queue)
        {
            long end = start + bytes.Length - offset;
            long from = Math.Max(at, start), to = Math.Min(at + data.Length, end);
            if (from < to)
            {
                Array.Copy(data, from - at, bytes, offset + (from - start), to - from);
            }
        }
    }

    /// <summary>Gives the frames whose slots no later frame can reach.</summary>
    private void Flush(MemoryStream output, bool all)
    {
        long reach = Math.Max(_writeEnd, _slotStart - _reservoir);
        int n = 0;
        while (n < _queue.Count && (all || _queue[n].SlotStart + _queue[n].Bytes.Length - _queue[n].SlotOffset <= reach))
        {
            output.Write(_queue[n].Bytes);
            _bytesOut += _queue[n].Bytes.Length;
            n++;
        }
        _queue.RemoveRange(0, n);
    }

    private byte[] InfoFrame(long frames, long bytes, int padding)
    {
        int coefficient = _version == 0 ? 144 : 72;
        int length = coefficient * _bitrate * 1000 / _rate;
        var frame = new byte[length];
        var head = new BitWriter();
        WriteHeader(head, false);
        head.ToArray().CopyTo(frame, 0);
        int at = 4 + _sideBytes;
        if (at + 8 > length)
        {
            return [];                           // a frame too small to say anything (8 kbit/s at 24 kHz)
        }
        "Info"u8.CopyTo(frame.AsSpan(at));
        bool known = frames >= 0 && at + 16 <= length;
        bool toc = known && at + 16 + 104 + 36 <= length;   // small frames leave out the seek table and quality
        Be32(frame, at + 4, known ? toc ? 0x0Fu : 0x03u : 0u);
        int p = at + 8;
        if (known)
        {
            Be32(frame, p, (uint)frames);
            Be32(frame, p + 4, (uint)(bytes + length));
            p += 8;
        }
        if (toc)
        {
            for (int i = 0; i < 100; i++)
            {
                frame[p + i] = (byte)(i * 256 / 100);
            }
            Be32(frame, p + 100, 0);             // quality
            p += 104;
        }
        if (p + 36 > length)
        {
            return frame;                        // no room for the tag
        }
        "AMQL1.0  "u8.CopyTo(frame.AsSpan(p));   // the encoder, as LAME's tag names it
        frame[p + 9] = 0x01;                     // tag revision 0, constant bitrate
        frame[p + 10] = (byte)Math.Min(255, _lowpass / 100);
        frame[p + 20] = (byte)Math.Min(255, _bitrate);
        int delay = Delay - Mp3Decoder.DecoderDelay;
        int pad = Math.Clamp(padding, 0, 4095);
        frame[p + 21] = (byte)(delay >> 4);
        frame[p + 22] = (byte)((delay & 15) << 4 | pad >> 8);
        frame[p + 23] = (byte)pad;
        if (known)
        {
            Be32(frame, p + 28, (uint)(bytes + length));
        }
        ushort crc = Crc16(frame.AsSpan(0, p + 34));
        frame[p + 34] = (byte)(crc >> 8);
        frame[p + 35] = (byte)crc;
        return frame;
    }

    private static void Be32(byte[] f, int at, uint v)
    {
        f[at] = (byte)(v >> 24);
        f[at + 1] = (byte)(v >> 16);
        f[at + 2] = (byte)(v >> 8);
        f[at + 3] = (byte)v;
    }

    /// <summary>CRC-16 (polynomial 0x8005, reflected), as the LAME tag's checksum.</summary>
    private static ushort Crc16(ReadOnlySpan<byte> data)
    {
        uint crc = 0;
        foreach (byte b in data)
        {
            crc ^= b;
            for (int i = 0; i < 8; i++)
            {
                crc = (crc & 1) != 0 ? crc >> 1 ^ 0xA001 : crc >> 1;
            }
        }
        return (ushort)crc;
    }

    // ── Analysis ──────────────────────────────────────────────────────────

    private static readonly float[] AnalysisMatrix = MakeAnalysisMatrix();

    private static float[] MakeAnalysisMatrix()
    {
        var m = new float[32 * 64];
        for (int k = 0; k < 32; k++)
        {
            for (int i = 0; i < 64; i++)
            {
                m[k * 64 + i] = (float)Math.Cos((2 * k + 1) * (i - 16) * Math.PI / 64);
            }
        }
        return m;
    }

    /// <summary>576 samples to 576 MDCT lines (alias-reduced, as the decoder expects).</summary>
    private void Analyse(ReadOnlySpan<float> samples, float[] xr)
    {
        var current = new float[576];
        Span<float> y = stackalloc float[64];
        for (int t = 0; t < 18; t++)
        {
            Array.Copy(_history, 0, _history, 32, 480);
            for (int i = 0; i < 32; i++)
            {
                _history[31 - i] = samples[t * 32 + i];
            }
            for (int i = 0; i < 64; i++)
            {
                float sum = 0;
                for (int j = 0; j < 8; j++)
                {
                    sum += _history[i + 64 * j] * AnalysisWindow[i + 64 * j];
                }
                y[i] = sum;
            }
            for (int k = 0; k < 32; k++)
            {
                float sum = 0;
                int row = k * 64;
                for (int i = 0; i < 64; i++)
                {
                    sum += AnalysisMatrix[row + i] * y[i];
                }
                // The decoder inverts odd slots of odd subbands after its IMDCT; undo that here.
                current[k * 18 + t] = (k & 1) == 1 && (t & 1) == 1 ? -sum : sum;
            }
        }
        Span<float> z = stackalloc float[36];
        var window = Windows[0];
        for (int sb = 0; sb < 32; sb++)
        {
            for (int i = 0; i < 18; i++)
            {
                z[i] = _previous[sb * 18 + i] * window[i];
                z[18 + i] = current[sb * 18 + i] * window[18 + i];
            }
            for (int k = 0; k < 18; k++)
            {
                float sum = 0;
                for (int i = 0; i < 36; i++)
                {
                    sum += z[i] * LongCos[i * 18 + k];
                }
                xr[sb * 18 + k] = sum / 9;
            }
        }
        Array.Copy(current, _previous, 576);
        for (int sb = 1; sb < 32; sb++)
        {
            for (int i = 0; i < 8; i++)
            {
                int lo = 18 * sb - 1 - i, hi = 18 * sb + i;
                float a = xr[lo], b = xr[hi];
                xr[lo] = a * AliasCs[i] + b * AliasCa[i];
                xr[hi] = b * AliasCs[i] - a * AliasCa[i];
            }
        }
        int cut = (int)Math.Ceiling(_lowpass * 1152.0 / _rate);
        for (int i = Math.Min(cut, 576); i < 576; i++)
        {
            xr[i] = 0;
        }
    }

    // ── Psychoacoustics and quantisation ──────────────────────────────────

    /// <summary>The noise each band may carry (energy), from the band energies.</summary>
    private void AllowedNoise(float[] xr, double[] energy, double[] allowed)
    {
        Span<double> density = stackalloc double[22];
        Span<double> offset = stackalloc double[22];
        for (int b = 0; b < 22; b++)
        {
            int lo = _bands[b], hi = _bands[b + 1];
            double e = 0, logSum = 0;
            for (int i = lo; i < hi; i++)
            {
                double p = (double)xr[i] * xr[i];
                e += p;
                logSum += Math.Log(p + 1e-20);
            }
            energy[b] = e;
            density[b] = e / (hi - lo);
            // Tonality from spectral flatness: a flat (noisy) band masks more of its own noise than a peaky one.
            double geometric = Math.Exp(logSum / (hi - lo)), arithmetic = e / (hi - lo) + 1e-20;
            double flatness = 10 * Math.Log10(geometric / arithmetic + 1e-20);   // 0 dB flat, very negative peaky
            double tonality = Math.Clamp(flatness / -25.0, 0, 1);
            offset[b] = tonality * (14.5 + _bark[b]) + (1 - tonality) * 6.0;
        }
        for (int b = 0; b < 22; b++)
        {
            double spread = 0;
            for (int j = 0; j < 22; j++)
            {
                double dz = _bark[b] - _bark[j];
                double weight = dz >= 0 ? Math.Pow(10, -1.0 * dz) : Math.Pow(10, 2.5 * dz);
                spread += density[j] * weight;
            }
            double masked = spread * (_bands[b + 1] - _bands[b]) * Math.Pow(10, -offset[b] / 10);
            allowed[b] = Math.Max(masked, _athBand[b]);
        }
    }

    private static readonly (int R0, int R1)[] Subdivision =
    [
        (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 1), (1, 1), (1, 1), (1, 2), (2, 2), (2, 3), (2, 3),
        (3, 4), (3, 4), (3, 4), (4, 5), (4, 5), (4, 6), (5, 6), (5, 6), (5, 7), (6, 7), (6, 7),
    ];

    private GranuleCode Quantise(float[] xr, int mean, int reservoirBits, int most)
    {
        var energy = new double[22];
        var allowed = new double[22];
        AllowedNoise(xr, energy, allowed);

        // How many bits this granule should take: its perceptual entropy against the running average.
        double pe = 0;
        for (int b = 0; b < 22; b++)
        {
            if (energy[b] > allowed[b])
            {
                pe += (_bands[b + 1] - _bands[b]) * 0.5 * Math.Log2(energy[b] / allowed[b]);
            }
        }
        _peAverage = _peAverage == 0 ? Math.Max(pe, 1) : 0.9 * _peAverage + 0.1 * pe;
        double want = mean * Math.Clamp(pe / Math.Max(_peAverage, 1), 0.6, 2.0);
        int budget = (int)Math.Clamp(want, mean * 0.6, mean + reservoirBits * 0.8);
        budget = Math.Min(Math.Min(budget, most), 4095);

        var xr34 = new float[576];
        var abs = new float[576];
        float peak = 0;
        for (int i = 0; i < 576; i++)
        {
            abs[i] = MathF.Abs(xr[i]);
            _signs[i] = xr[i] < 0;
            xr34[i] = MathF.Pow(abs[i], 0.75f);
            peak = MathF.Max(peak, abs[i]);
        }
        var code = new GranuleCode();
        if (peak < 1e-9f)
        {
            Finish(code, xr34, new int[22], 0);
            return code;
        }

        var scale = new int[22];
        var bestScale = new int[22];
        int bestGain = 0;
        double bestOver = double.MaxValue, bestTotal = double.MaxValue;
        var ix = new int[576];
        var noise = new double[22];
        // The largest scale factor each band's length allows (MPEG-1: 4 then 3 bits; MPEG-2 table 0 the same split).
        int[] limit = [15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7];
        int gain = 0;
        for (int iteration = 0; iteration < 32; iteration++)
        {
            // Amplifying bands only adds bits, so the gain that fits now is no lower than the last.
            int part2 = ScaleBits(scale, out _);
            gain = InnerLoop(xr34, scale, budget - part2, ix, gain);
            double over = 0, total = 0;
            bool anyOver = false;
            for (int b = 0; b < 22; b++)
            {
                double step = Math.Pow(2, 0.25 * (gain - 210) - 0.5 * scale[Math.Min(b, 20)] * (b < 21 ? 1 : 0));
                double n = 0;
                for (int i = _bands[b]; i < _bands[b + 1]; i++)
                {
                    double d = abs[i] - Pow43[Math.Min(ix[i], Pow43.Length - 1)] * step;
                    n += d * d;
                }
                noise[b] = n / allowed[b];
                double db = 10 * Math.Log10(Math.Max(noise[b], 1e-10));
                total += db;
                if (b < 21 && noise[b] > 1)
                {
                    over += db;
                    anyOver = true;
                }
            }
            if (over < bestOver || over == bestOver && total < bestTotal)
            {
                bestOver = over;
                bestTotal = total;
                bestGain = gain;
                Array.Copy(scale, bestScale, 22);
            }
            if (!anyOver)
            {
                break;
            }
            bool amplifiedAll = true, stop = false;
            for (int b = 0; b < 21; b++)
            {
                if (noise[b] > 1)
                {
                    scale[b]++;
                    stop |= scale[b] > limit[b];
                }
                else if (energy[b] > allowed[b])
                {
                    amplifiedAll = false;
                }
            }
            if (stop || amplifiedAll)
            {
                break;
            }
        }
        Finish(code, xr34, bestScale, bestGain);
        return code;
    }

    /// <summary>Scale factor bits, and the scalefac_compress that gives them.</summary>
    private int ScaleBits(int[] scale, out int compress)
    {
        static int Width(int max) => max == 0 ? 0 : max < 2 ? 1 : max < 4 ? 2 : max < 8 ? 3 : 4;
        if (_version == 0)
        {
            int need1 = 0, need2 = 0;
            for (int b = 0; b < 11; b++)
            {
                need1 = Math.Max(need1, Width(scale[b]));
            }
            for (int b = 11; b < 21; b++)
            {
                need2 = Math.Max(need2, Width(scale[b]));
            }
            int best = int.MaxValue;
            compress = 15;
            for (int c = 0; c < 16; c++)
            {
                if (Slen1[c] >= need1 && Slen2[c] >= need2 && 11 * Slen1[c] + 10 * Slen2[c] < best)
                {
                    best = 11 * Slen1[c] + 10 * Slen2[c];
                    compress = c;
                }
            }
            return best == int.MaxValue ? 0 : best;
        }
        // MPEG-2, partition table 0: bands 0-5, 6-10, 11-15, 16-20; lengths up to 4, 4, 3, 3.
        int[] start = [0, 6, 11, 16, 21];
        Span<int> slen = stackalloc int[4];
        int total = 0;
        for (int i = 0; i < 4; i++)
        {
            int max = 0;
            for (int b = start[i]; b < start[i + 1]; b++)
            {
                max = Math.Max(max, scale[b]);
            }
            slen[i] = Math.Min(Width(max), i < 2 ? 4 : 3);
            total += slen[i] * (start[i + 1] - start[i]);
        }
        compress = (slen[0] * 5 + slen[1] << 4) | slen[2] << 2 | slen[3];
        return total;
    }

    /// <summary>The smallest global gain whose Huffman bits fit <paramref name="budget"/>; leaves its values in <paramref name="ix"/>.</summary>
    private int InnerLoop(float[] xr34, int[] scale, int budget, int[] ix, int from)
    {
        int lo = from, hi = 255;
        while (lo < hi)
        {
            int mid = (lo + hi) / 2;
            if (QuantiseAt(xr34, scale, mid, ix) && CountBits(ix, out _) <= budget)
            {
                hi = mid;
            }
            else
            {
                lo = mid + 1;
            }
        }
        QuantiseAt(xr34, scale, lo, ix);
        return lo;
    }

    private bool QuantiseAt(float[] xr34, int[] scale, int gain, int[] ix)
    {
        const float most = 8206;
        for (int b = 0; b < 22; b++)
        {
            int s = b < 21 ? scale[b] : 0;
            float factor = (float)Math.Pow(2, -0.75 * (0.25 * (gain - 210) - 0.5 * s));
            for (int i = _bands[b]; i < _bands[b + 1]; i++)
            {
                float v = xr34[i] * factor;
                if (v > most)
                {
                    return false;
                }
                ix[i] = (int)(v + 0.4054f);
            }
        }
        return true;
    }

    // ── Huffman coding ────────────────────────────────────────────────────

    /// <summary>Where the big values end and the count1 quads end.</summary>
    private static (int Big, int Count1) Regions(int[] ix)
    {
        int n = 576;
        while (n > 0 && ix[n - 1] == 0)
        {
            n--;
        }
        n += n & 1;
        int i = n;
        while (i >= 4 && ix[i - 1] <= 1 && ix[i - 2] <= 1 && ix[i - 3] <= 1 && ix[i - 4] <= 1)
        {
            i -= 4;
        }
        // The quads run from the big values' end in fours: they must end at or after the last nonzero line.
        return (i, n);
    }

    /// <summary>Bits for the values with the standard region split (for the loops).</summary>
    private int CountBits(int[] ix, out (int R0, int R1) split)
    {
        var (big, end) = Regions(ix);
        int bands = 0;
        while (bands < 22 && _bands[bands] < big)
        {
            bands++;
        }
        split = Subdivision[bands];
        int e1 = Math.Min(_bands[split.R0 + 1], big), e2 = Math.Min(_bands[split.R0 + split.R1 + 2], big);
        return RegionBits(ix, 0, e1, out _) + RegionBits(ix, e1, e2, out _) + RegionBits(ix, e2, big, out _) + Count1Bits(ix, big, end, out _);
    }

    private static int RegionBits(int[] ix, int from, int to, out int table)
    {
        table = 0;
        if (to <= from)
        {
            return 0;
        }
        int max = 0;
        for (int i = from; i < to; i++)
        {
            max = Math.Max(max, ix[i]);
        }
        if (max == 0)
        {
            return 0;
        }
        ReadOnlySpan<int> candidates = max switch
        {
            1 => [1],
            2 => [2, 3],
            3 => [5, 6],
            <= 5 => [7, 8, 9],
            <= 7 => [10, 11, 12],
            <= 15 => [13, 15],
            _ => [],
        };
        int best = int.MaxValue;
        if (max > 15)
        {
            int need = 0;
            while ((1 << need) - 1 < max - 15)
            {
                need++;
            }
            int a = 16, c = 24;
            while (Linbits[a] < need)
            {
                a++;
            }
            while (Linbits[c] < need)
            {
                c++;
            }
            foreach (int t in (ReadOnlySpan<int>)[a, c])
            {
                int bits = TableBits(ix, from, to, t);
                if (bits < best)
                {
                    best = bits;
                    table = t;
                }
            }
            return best;
        }
        foreach (int t in candidates)
        {
            int bits = TableBits(ix, from, to, t);
            if (bits < best)
            {
                best = bits;
                table = t;
            }
        }
        return best;
    }

    private static int TableBits(int[] ix, int from, int to, int t)
    {
        var lengths = Lengths[t]!;
        int size = TableSize[t], lin = Linbits[t], bits = 0;
        for (int i = from; i < to; i += 2)
        {
            int x = ix[i], y = ix[i + 1];
            int xx = Math.Min(x, 15), yy = Math.Min(y, 15);
            bits += lengths[xx * size + yy];
            if (lin > 0)
            {
                bits += (x >= 15 ? lin : 0) + (y >= 15 ? lin : 0);
            }
            bits += (x != 0 ? 1 : 0) + (y != 0 ? 1 : 0);
        }
        return bits;
    }

    private static int Count1Bits(int[] ix, int from, int to, out int table)
    {
        int a = 0, b = 0;
        var lengths = Lengths[32]!;
        for (int i = from; i < to; i += 4)
        {
            int v = ix[i] << 3 | ix[i + 1] << 2 | ix[i + 2] << 1 | ix[i + 3];
            int signs = ix[i] + ix[i + 1] + ix[i + 2] + ix[i + 3];
            a += lengths[v] + signs;
            b += 4 + signs;
        }
        table = a <= b ? 0 : 1;
        return Math.Min(a, b);
    }

    /// <summary>The final values: the best region split, then the scale factors and Huffman codes as bits.</summary>
    private void Finish(GranuleCode code, float[] xr34, int[] scale, int gain)
    {
        var ix = code.Ix;
        if (gain > 0 || scale.Any(s => s != 0))
        {
            QuantiseAt(xr34, scale, gain, ix);
        }
        else
        {
            Array.Clear(ix);
        }
        Array.Copy(scale, code.Scale, 21);
        code.GlobalGain = gain;
        var (big, end) = Regions(ix);
        code.BigValues = big / 2;

        // Try every region split the side information can say.
        int bestBits = int.MaxValue;
        for (int r0 = 0; r0 < 16; r0++)
        {
            int e1 = Math.Min(_bands[Math.Min(r0 + 1, 22)], big);
            int bits0 = RegionBits(ix, 0, e1, out int t0);
            for (int r1 = 0; r1 < 8; r1++)
            {
                int e2 = Math.Min(_bands[Math.Min(r0 + r1 + 2, 22)], big);
                int bits = bits0 + RegionBits(ix, e1, e2, out int t1) + RegionBits(ix, e2, big, out int t2);
                if (bits < bestBits)
                {
                    bestBits = bits;
                    code.Region0 = r0;
                    code.Region1 = r1;
                    code.Tables[0] = t0;
                    code.Tables[1] = t1;
                    code.Tables[2] = t2;
                }
                if (e2 >= big)
                {
                    break;
                }
            }
            if (e1 >= big)
            {
                break;
            }
        }
        Count1Bits(ix, big, end, out code.Count1Table);
        ScaleBits(code.Scale, out code.Compress);

        // Scale factors.
        var data = code.Data;
        if (_version == 0)
        {
            int s1 = Slen1[code.Compress], s2 = Slen2[code.Compress];
            for (int b = 0; b < 21; b++)
            {
                data.Write((uint)code.Scale[b], b < 11 ? s1 : s2);
            }
        }
        else
        {
            int c = code.Compress;
            int[] slen = [(c >> 4) / 5, (c >> 4) % 5, (c & 15) >> 2, c & 3];
            int[] start = [0, 6, 11, 16, 21];
            for (int i = 0; i < 4; i++)
            {
                for (int b = start[i]; b < start[i + 1]; b++)
                {
                    data.Write((uint)code.Scale[b], slen[i]);
                }
            }
        }

        // Big values by region, then count1 quads, signs after each code.
        int region1 = Math.Min(_bands[Math.Min(code.Region0 + 1, 22)], big);
        int region2 = Math.Min(_bands[Math.Min(code.Region0 + code.Region1 + 2, 22)], big);
        for (int i = 0; i < big; i += 2)
        {
            int t = code.Tables[i < region1 ? 0 : i < region2 ? 1 : 2];
            if (t == 0)
            {
                continue;
            }
            int x = ix[i], y = ix[i + 1], size = TableSize[t], lin = Linbits[t];
            int xx = Math.Min(x, 15), yy = Math.Min(y, 15);
            data.Write(Codes[t]![xx * size + yy], Lengths[t]![xx * size + yy]);
            if (lin > 0 && x >= 15)
            {
                data.Write((uint)(x - 15), lin);
            }
            if (x != 0)
            {
                data.Write(Sign(i), 1);
            }
            if (lin > 0 && y >= 15)
            {
                data.Write((uint)(y - 15), lin);
            }
            if (y != 0)
            {
                data.Write(Sign(i + 1), 1);
            }
        }
        for (int i = big; i < end; i += 4)
        {
            int v = ix[i] << 3 | ix[i + 1] << 2 | ix[i + 2] << 1 | ix[i + 3];
            if (code.Count1Table == 0)
            {
                data.Write(Codes[32]![v], Lengths[32]![v]);
            }
            else
            {
                data.Write((uint)(15 - v), 4);
            }
            for (int k = 0; k < 4; k++)
            {
                if (ix[i + k] != 0)
                {
                    data.Write(Sign(i + k), 1);
                }
            }
        }
        code.Part23 = data.Length;

        uint Sign(int i) => _signs[i] ? 1u : 0u;
    }

    private readonly bool[] _signs = new bool[576];

    /// <summary>Bits, most significant first.</summary>
    internal sealed class BitWriter
    {
        private readonly List<byte> _bytes = [];
        private uint _acc;
        private int _count;

        /// <summary>Bits written.</summary>
        public int Length => _bytes.Count * 8 + _count;

        public void Write(uint value, int width)
        {
            for (int i = width - 1; i >= 0; i--)
            {
                _acc = _acc << 1 | (value >> i & 1);
                if (++_count == 8)
                {
                    _bytes.Add((byte)_acc);
                    _acc = 0;
                    _count = 0;
                }
            }
        }

        public void Append(BitWriter other)
        {
            foreach (byte b in other._bytes)
            {
                Write(b, 8);
            }
            Write(other._acc, other._count);
        }

        /// <summary>The bytes, the last one filled out with zeros.</summary>
        public byte[] ToArray()
        {
            var bytes = new byte[(Length + 7) / 8];
            _bytes.CopyTo(bytes);
            if (_count > 0)
            {
                bytes[^1] = (byte)(_acc << (8 - _count));
            }
            return bytes;
        }
    }
}
