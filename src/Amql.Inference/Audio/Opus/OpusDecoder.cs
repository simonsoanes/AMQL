namespace Amql.Inference.Audio.Opus;

/// <summary>A packet that is not valid Opus.</summary>
public sealed class OpusException(string message) : Exception(message);

/// <summary>
/// An Opus decoder (RFC 6716 with the RFC 8251 updates): SILK, CELT and hybrid frames of 2.5 to 60 ms,
/// mono or stereo, at 48 kHz. Packets decode to interleaved floats in [-1, 1]; a missing packet
/// (null) is concealed.
/// </summary>
public sealed class OpusDecoder
{
    private const int ModeSilk = 1000, ModeHybrid = 1001, ModeCelt = 1002;
    private const int Fs = 48000;
    private const int F20 = Fs / 50, F10 = F20 / 2, F5 = F10 / 2, F2_5 = F5 / 2;

    private readonly SilkDecoder _silk = new();
    private readonly CeltDecoder _celt;
    private readonly RangeDecoder _dec = new();
    private readonly short[] _pcmSilk;
    private readonly float[] _pcmTransition;
    private readonly float[] _redundantAudio;

    private int _streamChannels;
    private int _bandwidth;
    private int _mode;
    private int _prevMode;
    private int _frameSize;
    private bool _prevRedundancy;

    /// <summary>The longest packet (120 ms) in samples a channel.</summary>
    public const int MaxFrameSize = 5760;

    public OpusDecoder(int channels)
    {
        if (channels is not (1 or 2))
        {
            throw new ArgumentOutOfRangeException(nameof(channels));
        }
        Channels = channels;
        _celt = new CeltDecoder(channels);
        _pcmSilk = new short[MaxFrameSize * channels];
        _pcmTransition = new float[F5 * channels];
        _redundantAudio = new float[F5 * channels];
        Reset();
    }

    public int Channels { get; }

    public static int SampleRate => Fs;

    /// <summary>The encoder's final range after the last packet (0 after a lost one), for checking a decode.</summary>
    public uint FinalRange { get; private set; }

    /// <summary>
    /// Leaves the 180-degree phase of intensity stereo out (RFC 8251 section 10), which keeps energy
    /// when stereo output is mixed down to mono.
    /// </summary>
    public bool PhaseInversionDisabled
    {
        get => _celt.PhaseInversionDisabled;
        set => _celt.PhaseInversionDisabled = value;
    }

    public void Reset()
    {
        _silk.Reset();
        _celt.Reset();
        _streamChannels = Channels;
        _bandwidth = 0;
        _mode = 0;
        _prevMode = 0;
        _frameSize = Fs / 400;
        _prevRedundancy = false;
        FinalRange = 0;
    }

    /// <summary>Samples a channel the packet holds.</summary>
    public static int PacketSamples(ReadOnlySpan<byte> packet)
    {
        if (packet.Length < 1)
        {
            throw new OpusException("an empty Opus packet");
        }
        int count = (packet[0] & 3) switch
        {
            0 => 1,
            1 or 2 => 2,
            _ => packet.Length < 2 ? throw new OpusException("an Opus packet is cut short") : packet[1] & 0x3F,
        };
        return count * SamplesPerFrame(packet[0]);
    }

    /// <summary>
    /// Decodes one packet (or conceals a lost one when <paramref name="packet"/> is null, filling
    /// <paramref name="frameSize"/> samples) into <paramref name="pcm"/>; returns samples a channel.
    /// </summary>
    public int Decode(byte[]? packet, int offset, int length, float[] pcm, int pcmOffset, int frameSize = MaxFrameSize) =>
        Decode(packet, offset, length, pcm, pcmOffset, frameSize, false, out _);

    /// <summary>
    /// As <see cref="Decode(byte[], int, int, float[], int, int)"/>; a self-delimited packet (all
    /// but the last stream of a multistream packet, RFC 6716 appendix B) says its own length,
    /// which comes back in <paramref name="consumed"/>.
    /// </summary>
    internal int Decode(byte[]? packet, int offset, int length, float[] pcm, int pcmOffset, int frameSize, bool selfDelimited, out int consumed)
    {
        consumed = 0;
        if (packet == null || length == 0)
        {
            return DecodeFrame(null, 0, 0, pcm, pcmOffset, frameSize);
        }
        byte toc = packet[offset];
        _mode = (toc & 0x80) != 0 ? ModeCelt : (toc & 0x60) == 0x60 ? ModeHybrid : ModeSilk;
        _bandwidth = Bandwidth(toc);
        _frameSize = SamplesPerFrame(toc);
        _streamChannels = (toc & 4) != 0 ? 2 : 1;
        Span<short> sizes = stackalloc short[48];
        int count = Parse(packet.AsSpan(offset, length), sizes, out int payload, selfDelimited);
        if (count * _frameSize > frameSize)
        {
            throw new OpusException("the output buffer is too small for the packet");
        }
        int at = offset + payload, samples = 0;
        for (int i = 0; i < count; i++)
        {
            int n = DecodeFrame(packet, at, sizes[i], pcm, pcmOffset + samples * Channels, frameSize - samples);
            at += sizes[i];
            samples += n;
        }
        consumed = at - offset;
        return samples;
    }

    private static int SamplesPerFrame(byte toc)
    {
        if ((toc & 0x80) != 0)
        {
            return (Fs << ((toc >> 3) & 3)) / 400;
        }
        if ((toc & 0x60) == 0x60)
        {
            return (toc & 8) != 0 ? Fs / 50 : Fs / 100;
        }
        int size = (toc >> 3) & 3;
        return size == 3 ? Fs * 60 / 1000 : (Fs << size) / 100;
    }

    // 0 narrow, 1 medium, 2 wide, 3 super-wide, 4 full band.
    private static int Bandwidth(byte toc)
    {
        if ((toc & 0x80) != 0)
        {
            int bw = 1 + ((toc >> 5) & 3);
            return bw == 1 ? 0 : bw;
        }
        if ((toc & 0x60) == 0x60)
        {
            return (toc & 0x10) != 0 ? 4 : 3;
        }
        return (toc >> 5) & 3;
    }

    private static int ParseSize(ReadOnlySpan<byte> data, out int size)
    {
        if (data.Length < 1)
        {
            size = -1;
            return -1;
        }
        if (data[0] < 252)
        {
            size = data[0];
            return 1;
        }
        if (data.Length < 2)
        {
            size = -1;
            return -1;
        }
        size = 4 * data[1] + data[0];
        return 2;
    }

    /// <summary>The frame sizes of a packet (RFC 6716 section 3.2); returns the frame count.</summary>
    internal static int Parse(ReadOnlySpan<byte> packet, Span<short> sizes, out int payloadOffset, bool selfDelimited = false)
    {
        static OpusException Invalid() => new("an invalid Opus packet");
        int frameSize = SamplesPerFrame(packet[0]);
        byte toc = packet[0];
        int at = 1, len = packet.Length - 1, lastSize = len, count;
        switch (toc & 3)
        {
            case 0:
                count = 1;
                break;
            case 1:
                count = 2;
                if (!selfDelimited)
                {
                    if ((len & 1) != 0)
                    {
                        throw Invalid();
                    }
                    sizes[0] = (short)(lastSize = len / 2);
                }
                break;
            case 2:
            {
                count = 2;
                int bytes = ParseSize(packet[at..], out int s);
                len -= bytes;
                if (bytes < 0 || s < 0 || s > len)
                {
                    throw Invalid();
                }
                sizes[0] = (short)s;
                at += bytes;
                lastSize = len - s;
                break;
            }
            default:
            {
                if (len < 1)
                {
                    throw Invalid();
                }
                byte ch = packet[at++];
                count = ch & 0x3F;
                if (count <= 0 || frameSize * count > MaxFrameSize)
                {
                    throw Invalid();
                }
                len--;
                if ((ch & 0x40) != 0)
                {
                    int p;
                    do
                    {
                        if (len <= 0)
                        {
                            throw Invalid();
                        }
                        p = packet[at++];
                        len--;
                        len -= p == 255 ? 254 : p;
                    }
                    while (p == 255);
                }
                if (len < 0)
                {
                    throw Invalid();
                }
                bool cbr = (ch & 0x80) == 0;
                if (!cbr)
                {
                    lastSize = len;
                    for (int i = 0; i < count - 1; i++)
                    {
                        int bytes = ParseSize(packet[at..], out int s);
                        len -= bytes;
                        if (bytes < 0 || s < 0 || s > len)
                        {
                            throw Invalid();
                        }
                        sizes[i] = (short)s;
                        at += bytes;
                        lastSize -= bytes + s;
                    }
                    if (lastSize < 0)
                    {
                        throw Invalid();
                    }
                }
                else if (!selfDelimited)
                {
                    lastSize = len / count;
                    if (lastSize * count != len)
                    {
                        throw Invalid();
                    }
                    for (int i = 0; i < count - 1; i++)
                    {
                        sizes[i] = (short)lastSize;
                    }
                }
                break;
            }
        }
        if (selfDelimited)
        {
            int bytes = ParseSize(packet[at..], out int s);
            len -= bytes;
            if (bytes < 0 || s < 0 || s > len)
            {
                throw Invalid();
            }
            at += bytes;
            sizes[count - 1] = (short)s;
            if ((toc & 3) == 1 || ((toc & 3) == 3 && (packet[1] & 0x80) == 0))
            {
                if (s * count > len)
                {
                    throw Invalid();
                }
                for (int i = 0; i < count - 1; i++)
                {
                    sizes[i] = (short)s;
                }
            }
            else if (s > lastSize)
            {
                throw Invalid();
            }
        }
        else
        {
            if (lastSize > 1275)
            {
                throw Invalid();
            }
            sizes[count - 1] = (short)lastSize;
        }
        payloadOffset = at;
        return count;
    }

    private static void SmoothFade(float[] in1, int i1, float[] in2, int i2, float[] output, int o, int overlap, int channels, float[] window)
    {
        for (int c = 0; c < channels; c++)
        {
            for (int i = 0; i < overlap; i++)
            {
                float w = window[i] * window[i];
                output[o + i * channels + c] = w * in2[i2 + i * channels + c] + (1f - w) * in1[i1 + i * channels + c];
            }
        }
    }

    // opus_decode_frame of the reference decoder.
    private int DecodeFrame(byte[]? data, int offset, int len, float[] pcm, int pcmOffset, int frameSize)
    {
        int channels = Channels;
        bool transition = false, redundancy = false, celtToSilk = false;
        int redundancyBytes = 0;
        uint redundantRng = 0;
        int audiosize, mode;
        if (frameSize < F2_5)
        {
            throw new OpusException("the output buffer is too small");
        }
        if (len <= 1)
        {
            data = null;
            frameSize = Math.Min(frameSize, _frameSize);
        }
        if (data != null)
        {
            audiosize = _frameSize;
            mode = _mode;
            _dec.Init(data, offset, len);
        }
        else
        {
            audiosize = frameSize;
            if (_prevMode == 0)
            {
                Array.Clear(pcm, pcmOffset, audiosize * channels);
                return audiosize;
            }
            mode = _prevMode;
        }

        if (data == null && frameSize > F20 && mode != ModeSilk)
        {
            int n = 0;
            do
            {
                DecodeFrame(null, 0, 0, pcm, pcmOffset + n * channels, F20);
                n += F20;
            }
            while (n < frameSize);
            return frameSize;
        }

        if (data != null && _prevMode > 0 && (
            (mode == ModeCelt && _prevMode != ModeCelt && !_prevRedundancy)
            || (mode != ModeCelt && _prevMode == ModeCelt)))
        {
            transition = true;
            if (mode == ModeCelt)
            {
                DecodeFrame(null, 0, 0, _pcmTransition, 0, Math.Min(F5, audiosize));
            }
        }
        if (audiosize > frameSize)
        {
            throw new OpusException("the output buffer is too small for the frame");
        }
        frameSize = audiosize;

        if (mode != ModeCelt)
        {
            if (_prevMode == ModeCelt)
            {
                _silk.Reset();
            }
            int payloadMs = Math.Max(10, 1000 * audiosize / Fs);
            int internalRate = mode == ModeSilk ? _bandwidth switch { 0 => 8000, 1 => 12000, _ => 16000 } : 16000;
            int lostFlag = data == null ? 1 : 0;
            int decoded = 0, at = 0;
            do
            {
                int n;
                try
                {
                    n = _silk.Decode(_dec, channels, _streamChannels, Fs, internalRate, payloadMs, lostFlag, decoded == 0, _pcmSilk, at);
                }
                catch (ArgumentOutOfRangeException) when (lostFlag != 0)
                {
                    n = frameSize;
                    Array.Clear(_pcmSilk, at, frameSize * channels);
                }
                catch (ArgumentOutOfRangeException)
                {
                    throw new OpusException("an invalid SILK frame");
                }
                at += n * channels;
                decoded += n;
            }
            while (decoded < frameSize);
        }

        int startBand = 0;
        if (mode != ModeCelt && data != null && _dec.Tell() + 17 + 20 * (_mode == ModeHybrid ? 1 : 0) <= 8 * len)
        {
            redundancy = mode != ModeHybrid || _dec.BitLogp(12);
            if (redundancy)
            {
                celtToSilk = _dec.BitLogp(1);
                redundancyBytes = mode == ModeHybrid ? (int)_dec.UInt(256) + 2 : len - ((_dec.Tell() + 7) >> 3);
                len -= redundancyBytes;
                if (len * 8 < _dec.Tell())
                {
                    len = 0;
                    redundancyBytes = 0;
                    redundancy = false;
                }
                _dec.SetStorage(_dec.Storage - redundancyBytes);
            }
        }
        if (mode != ModeCelt)
        {
            startBand = 17;
        }
        _celt.EndBand = _bandwidth switch { 0 => 13, 1 or 2 => 17, 3 => 19, _ => 21 };
        _celt.StreamChannels = _streamChannels;

        if (redundancy)
        {
            transition = false;
        }
        if (transition && mode != ModeCelt)
        {
            DecodeFrame(null, 0, 0, _pcmTransition, 0, Math.Min(F5, audiosize));
        }
        if (redundancy && celtToSilk)
        {
            _celt.StartBand = 0;
            _celt.Decode(data, offset + len, redundancyBytes, _redundantAudio, 0, F5, null);
            redundantRng = _celt.FinalRange;
        }
        _celt.StartBand = startBand;
        if (mode != ModeSilk)
        {
            int celtFrameSize = Math.Min(F20, frameSize);
            if (mode != _prevMode && _prevMode > 0 && !_prevRedundancy)
            {
                _celt.Reset();
            }
            if (_celt.Decode(data, offset, len, pcm, pcmOffset, celtFrameSize, data == null ? null : _dec) < 0)
            {
                throw new OpusException("an invalid CELT frame");
            }
        }
        else
        {
            Array.Clear(pcm, pcmOffset, frameSize * channels);
            if (_prevMode == ModeHybrid && !(redundancy && celtToSilk && _prevRedundancy))
            {
                _celt.StartBand = 0;
                _celt.Decode([0xFF, 0xFF], 0, 2, pcm, pcmOffset, F2_5, null);
            }
        }
        if (mode != ModeCelt)
        {
            for (int i = 0; i < frameSize * channels; i++)
            {
                pcm[pcmOffset + i] += (float)(1.0 / 32768.0 * _pcmSilk[i]);
            }
        }

        float[] window = CeltMode.Standard.Window;
        if (redundancy && !celtToSilk)
        {
            _celt.Reset();
            _celt.StartBand = 0;
            _celt.Decode(data, offset + len, redundancyBytes, _redundantAudio, 0, F5, null);
            redundantRng = _celt.FinalRange;
            int at = pcmOffset + channels * (frameSize - F2_5);
            SmoothFade(pcm, at, _redundantAudio, channels * F2_5, pcm, at, F2_5, channels, window);
        }
        if (redundancy && celtToSilk)
        {
            Array.Copy(_redundantAudio, 0, pcm, pcmOffset, channels * F2_5);
            int at = pcmOffset + channels * F2_5;
            SmoothFade(_redundantAudio, channels * F2_5, pcm, at, pcm, at, F2_5, channels, window);
        }
        if (transition)
        {
            if (audiosize >= F5)
            {
                Array.Copy(_pcmTransition, 0, pcm, pcmOffset, channels * F2_5);
                int at = pcmOffset + channels * F2_5;
                SmoothFade(_pcmTransition, channels * F2_5, pcm, at, pcm, at, F2_5, channels, window);
            }
            else
            {
                SmoothFade(_pcmTransition, 0, pcm, pcmOffset, pcm, pcmOffset, F2_5, channels, window);
            }
        }
        FinalRange = len <= 1 ? 0 : _dec.Range ^ redundantRng;
        _prevMode = mode;
        _prevRedundancy = redundancy && !celtToSilk;
        return audiosize;
    }
}
