using System.Buffers.Binary;
using System.Numerics;

namespace Amql.Inference.Audio;

/// <summary>Audio that cannot be read.</summary>
public sealed class AudioException(string message) : Exception(message);

/// <summary>Sound as floats in [-1, 1], the channels of each instant side by side.</summary>
public sealed record AudioClip(int SampleRate, int Channels, float[] Samples)
{
    /// <summary>How many instants the clip has (samples a channel).</summary>
    public int Frames => Samples.Length / Channels;

    /// <summary>One channel, the average of all of them. A mono clip gives its own samples.</summary>
    public float[] Mono()
    {
        if (Channels == 1)
        {
            return Samples;
        }
        var mono = new float[Frames];
        float scale = 1f / Channels;
        for (int i = 0, at = 0; i < mono.Length; i++)
        {
            float sum = 0;
            for (int c = 0; c < Channels; c++)
            {
                sum += Samples[at++];
            }
            mono[i] = sum * scale;
        }
        return mono;
    }
}

/// <summary>
/// Reads WAV (PCM of 8 to 32 bits, IEEE float, extensible headers, RF64), FLAC and MP3 files into
/// floats. What a file claims is checked before memory is taken for it, since files come from
/// clients.
/// </summary>
public static class AudioFile
{
    /// <summary>The most samples (over all channels) a file may give: two hours of 48 kHz stereo.</summary>
    public const long MaxSamples = 2L * 3600 * 48_000 * 2;

    /// <summary>The most channels a file may have.</summary>
    public const int MaxChannels = 32;

    /// <summary>The highest sample rate read.</summary>
    public const int MaxSampleRate = 1_048_575;

    /// <summary>A 16-bit PCM WAV file of interleaved samples in [-1, 1] (clipped outside it).</summary>
    public static byte[] WriteWav(ReadOnlySpan<float> samples, int sampleRate, int channels)
    {
        var bytes = new byte[44 + samples.Length * 2];
        var w = bytes.AsSpan();
        void Text(int at, string s) => System.Text.Encoding.ASCII.GetBytes(s, bytes.AsSpan(at));
        Text(0, "RIFF");
        BinaryPrimitives.WriteInt32LittleEndian(w[4..], bytes.Length - 8);
        Text(8, "WAVEfmt ");
        BinaryPrimitives.WriteInt32LittleEndian(w[16..], 16);
        BinaryPrimitives.WriteInt16LittleEndian(w[20..], 1);
        BinaryPrimitives.WriteInt16LittleEndian(w[22..], (short)channels);
        BinaryPrimitives.WriteInt32LittleEndian(w[24..], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(w[28..], sampleRate * channels * 2);
        BinaryPrimitives.WriteInt16LittleEndian(w[32..], (short)(channels * 2));
        BinaryPrimitives.WriteInt16LittleEndian(w[34..], 16);
        Text(36, "data");
        BinaryPrimitives.WriteInt32LittleEndian(w[40..], samples.Length * 2);
        Pcm16(samples, w[44..]);
        return bytes;
    }

    /// <summary>Samples in [-1, 1] as little-endian 16-bit PCM (clipped, rounded).</summary>
    public static void Pcm16(ReadOnlySpan<float> samples, Span<byte> into)
    {
        for (int i = 0; i < samples.Length; i++)
        {
            float v = Math.Clamp(samples[i], -1f, 1f) * 32767f;
            BinaryPrimitives.WriteInt16LittleEndian(into[(2 * i)..], (short)MathF.Round(v));
        }
    }

    public static AudioClip Read(byte[] file)
    {
        try
        {
            if (file.Length >= 12 && (file.AsSpan(0, 4).SequenceEqual("RIFF"u8) || file.AsSpan(0, 4).SequenceEqual("RF64"u8) || file.AsSpan(0, 4).SequenceEqual("BW64"u8))
                && file.AsSpan(8, 4).SequenceEqual("WAVE"u8))
            {
                return Wav(file);
            }
            int start = Id3Length(file);
            if (file.Length >= start + 4 && file.AsSpan(start, 4).SequenceEqual("fLaC"u8))
            {
                return new Flac(file, start + 4).Read();
            }
            if (Opus.OggOpusReader.Sniff(file))
            {
                return Opus.OggOpusReader.Read(file);
            }
            if (Mp3Decoder.Sniff(file, start))
            {
                return Mp3Decoder.Read(file, start);
            }
            throw new AudioException($"audio is read as WAV, FLAC or MP3, not {Kind(file, start)}");
        }
        catch (Exception e) when (e is IndexOutOfRangeException or ArgumentException or InvalidDataException or OverflowException or EndOfStreamException)
        {
            throw new AudioException("the audio file is damaged or cut short");
        }
    }

    private static int Id3Length(byte[] f)
    {
        if (f.Length < 10 || !f.AsSpan(0, 3).SequenceEqual("ID3"u8))
        {
            return 0;
        }
        int size = (f[6] & 0x7F) << 21 | (f[7] & 0x7F) << 14 | (f[8] & 0x7F) << 7 | f[9] & 0x7F;
        return 10 + size + ((f[5] & 0x10) != 0 ? 10 : 0);
    }

    private static string Kind(byte[] f, int start)
    {
        var s = f.AsSpan(Math.Min(start, f.Length));
        if (s.StartsWith("OggS"u8))
        {
            var page = s[..Math.Min(s.Length, 128)];
            return page.IndexOf("OpusHead"u8) >= 0 ? "Ogg Opus" : page.IndexOf("vorbis"u8) >= 0 ? "Ogg Vorbis" : page.IndexOf("FLAC"u8) >= 0 ? "FLAC in Ogg" : "Ogg";
        }
        if (f.Length >= 12 && f.AsSpan(4, 4).SequenceEqual("ftyp"u8))
        {
            return "MP4 or M4A (AAC)";
        }
        if (s.StartsWith("FORM"u8) && s.Length >= 12 && (s[8..12].SequenceEqual("AIFF"u8) || s[8..12].SequenceEqual("AIFC"u8)))
        {
            return "AIFF";
        }
        if (s.StartsWith((ReadOnlySpan<byte>)[0x1A, 0x45, 0xDF, 0xA3]))
        {
            return "WebM or Matroska";
        }
        if (s.StartsWith("#!AMR"u8))
        {
            return "AMR";
        }
        if (s.StartsWith("caff"u8))
        {
            return "CAF";
        }
        if (s.StartsWith("RIFF"u8))
        {
            return "a RIFF file that is not WAVE";
        }
        if (s.Length >= 2 && s[0] == 0xFF && (s[1] & 0xF6) == 0xF0)
        {
            return "AAC";
        }
        if (start > 0)
        {
            return "an ID3 tag with no MP3 audio after it";
        }
        if (s.Length >= 2 && s[0] == 0xFF && (s[1] & 0xE0) == 0xE0 && (s[1] & 0x06) != 0)
        {
            return "MPEG audio it cannot take (free format, or a damaged header)";
        }
        return "this kind of file";
    }

    private static void CheckShape(long rate, long channels)
    {
        if (rate < 1 || rate > MaxSampleRate || channels < 1 || channels > MaxChannels)
        {
            throw new AudioException($"audio of {channels} channels at {rate} Hz is not read");
        }
    }

    private static void CheckLength(long samples)
    {
        if (samples > MaxSamples)
        {
            throw new AudioException($"the audio is too long ({samples:N0} samples, at most {MaxSamples:N0})");
        }
    }

    // ── WAV ───────────────────────────────────────────────────────────────

    private static AudioClip Wav(byte[] f)
    {
        int format = -1, channels = 0, rate = 0, align = 0, bits = 0;
        long dataAt = -1, dataLength = 0, ds64Data = -1;
        for (long at = 12; at + 8 <= f.Length;)
        {
            var id = f.AsSpan((int)at, 4);
            long size = BinaryPrimitives.ReadUInt32LittleEndian(f.AsSpan((int)at + 4));
            long body = at + 8;
            if (id.SequenceEqual("ds64"u8))
            {
                ds64Data = BinaryPrimitives.ReadInt64LittleEndian(f.AsSpan((int)body + 8));
            }
            else if (id.SequenceEqual("fmt "u8))
            {
                var b = f.AsSpan((int)body, (int)Math.Min(size, f.Length - body));
                format = BinaryPrimitives.ReadUInt16LittleEndian(b);
                channels = BinaryPrimitives.ReadUInt16LittleEndian(b[2..]);
                rate = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(b[4..]));
                align = BinaryPrimitives.ReadUInt16LittleEndian(b[12..]);
                bits = BinaryPrimitives.ReadUInt16LittleEndian(b[14..]);
                if (format == 0xFFFE)
                {
                    // WAVE_FORMAT_EXTENSIBLE: the format is the first two bytes of the sub-format GUID.
                    ReadOnlySpan<byte> tail = [0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71];
                    format = b.Length >= 40 && b.Slice(26, 14).SequenceEqual(tail) ? BinaryPrimitives.ReadUInt16LittleEndian(b[24..]) : -2;
                }
            }
            else if (id.SequenceEqual("data"u8))
            {
                dataAt = body;
                long rest = f.Length - body;
                // Writers that stream set the size to 0 or to all ones; RF64 gives it in ds64.
                dataLength = size == 0xFFFFFFFF && ds64Data >= 0 ? ds64Data : size is 0 or 0xFFFFFFFF ? rest : size;
                if (dataLength > rest || dataLength < 0)
                {
                    dataLength = rest;   // cut short: what is there is read
                }
                if (format >= 0 || size is 0 or 0xFFFFFFFF)
                {
                    break;
                }
            }
            at = body + size + (size & 1);
        }
        if (format == -1 || dataAt < 0)
        {
            throw new AudioException("the WAV file has no format or no data");
        }
        CheckShape(rate, channels);
        int width = channels > 0 && align % channels == 0 && align / channels >= (bits + 7) / 8 ? align / channels : (bits + 7) / 8;
        bool pcm = format == 1 && width is >= 1 and <= 4, ieee = format == 3 && width is 4 or 8;
        if (!pcm && !ieee)
        {
            string what = format switch
            {
                2 or 0x11 => "ADPCM",
                6 => "A-law",
                7 => "mu-law",
                0x55 => "MP3",
                3 => $"{8 * width}-bit float",
                1 => $"{8 * width}-bit PCM",
                _ => $"format 0x{format & 0xFFFF:X4}",
            };
            throw new AudioException($"the WAV is coded as {what}; it is read as 8 to 32-bit PCM or 32 or 64-bit float");
        }
        long frames = dataLength / (width * channels);
        CheckLength(frames * channels);
        var samples = new float[frames * channels];
        var d = f.AsSpan((int)dataAt, (int)(frames * channels * width));
        switch (width, ieee)
        {
            case (1, false):
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = (d[i] - 128) * (1f / 128);
                }
                break;
            case (2, false):
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = BinaryPrimitives.ReadInt16LittleEndian(d[(2 * i)..]) * (1f / 32768);
                }
                break;
            case (3, false):
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = (d[3 * i] << 8 | d[3 * i + 1] << 16 | d[3 * i + 2] << 24) * (1f / 2147483648f);
                }
                break;
            case (4, false):
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = (float)(BinaryPrimitives.ReadInt32LittleEndian(d[(4 * i)..]) * (1.0 / 2147483648.0));
                }
                break;
            case (4, true):
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = BinaryPrimitives.ReadSingleLittleEndian(d[(4 * i)..]);
                }
                break;
            default:
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(d[(8 * i)..]);
                }
                break;
        }
        return new AudioClip(rate, channels, samples);
    }

    // ── FLAC ──────────────────────────────────────────────────────────────

    /// <summary>A FLAC decoder, as the format's specification (RFC 9639) describes: every subframe
    /// type, Rice and Rice2 residuals with escapes, wasted bits, stereo decorrelation, fixed and
    /// variable blocking, and both frame checksums.</summary>
    private sealed class Flac(byte[] f, int at)
    {
        private int _rate, _channels, _bits, _maxBlock;
        private long _total;

        // The bit reader: the next bits are at the top of _cache, _count of them; _at is the next byte.
        private ulong _cache;
        private int _count, _at;

        public AudioClip Read()
        {
            bool streamInfo = false;
            for (bool last = false; !last;)
            {
                last = (f[at] & 0x80) != 0;
                int kind = f[at] & 0x7F, length = f[at + 1] << 16 | f[at + 2] << 8 | f[at + 3];
                var body = f.AsSpan(at + 4, length);
                if (kind == 0)
                {
                    ReadStreamInfo(body);
                    streamInfo = true;
                }
                at += 4 + length;
            }
            if (!streamInfo)
            {
                throw new AudioException("the FLAC file has no STREAMINFO");
            }
            CheckShape(_rate, _channels);
            // The total is a hint (and may be absent): memory grows with what the frames hold.
            long hint = _total > 0 ? Math.Min(_total * _channels, Math.Min(MaxSamples, 8L * f.Length)) : 4L * f.Length;
            var samples = new float[Math.Max(hint, 1024)];
            long used = 0;
            var blocks = new long[_channels][];
            for (int c = 0; c < _channels; c++)
            {
                blocks[c] = new long[Math.Max(_maxBlock, 16)];
            }
            _at = at;
            double scale = 1.0 / (1L << (_bits - 1));
            while (true)
            {
                Align();
                int here = Position;
                if (here + 2 > f.Length || f[here] != 0xFF || (f[here + 1] & 0xFE) != 0xF8)
                {
                    break;   // the end, or a tag after the frames
                }
                int n = Frame(ref blocks);
                CheckLength(used + (long)n * _channels);
                if (used + (long)n * _channels > samples.Length)
                {
                    Array.Resize(ref samples, (int)Math.Min(MaxSamples, Math.Max(2L * samples.Length, used + (long)n * _channels)));
                }
                for (int i = 0; i < n; i++)
                {
                    for (int c = 0; c < _channels; c++)
                    {
                        samples[used++] = (float)(blocks[c][i] * scale);
                    }
                }
            }
            if (samples.Length != used)
            {
                Array.Resize(ref samples, (int)used);
            }
            return new AudioClip(_rate, _channels, samples);
        }

        private void ReadStreamInfo(ReadOnlySpan<byte> b)
        {
            _maxBlock = b[2] << 8 | b[3];
            _rate = b[10] << 12 | b[11] << 4 | b[12] >> 4;
            _channels = (b[12] >> 1 & 7) + 1;
            _bits = ((b[12] & 1) << 4 | b[13] >> 4) + 1;
            _total = (long)(b[13] & 15) << 32 | (long)BinaryPrimitives.ReadUInt32BigEndian(b[14..]);
            if (_bits < 4 || _bits > 32)
            {
                throw new AudioException($"FLAC of {_bits} bits a sample is not read");
            }
        }

        // ── bits ──

        private int Position => _at - _count / 8;

        private void Fill()
        {
            while (_count <= 56 && _at < f.Length)
            {
                _cache |= (ulong)f[_at++] << (56 - _count);
                _count += 8;
            }
        }

        private uint Bits(int n)
        {
            if (n == 0)
            {
                return 0;
            }
            if (_count < n)
            {
                Fill();
                if (_count < n)
                {
                    throw new EndOfStreamException();
                }
            }
            uint v = (uint)(_cache >> (64 - n));
            _cache <<= n;
            _count -= n;
            return v;
        }

        private long Signed(int n)
        {
            if (n == 0)
            {
                return 0;
            }
            long v = n <= 32 ? Bits(n) : (long)Bits(n - 32) << 32 | Bits(32);
            return v << (64 - n) >> (64 - n);
        }

        private int Unary()
        {
            int zeros = 0;
            while (true)
            {
                if (_cache == 0)
                {
                    zeros += _count;
                    _count = 0;
                    Fill();
                    if (_count == 0)
                    {
                        throw new EndOfStreamException();
                    }
                    if (zeros > 1 << 30)
                    {
                        throw new InvalidDataException();
                    }
                    continue;
                }
                int lz = BitOperations.LeadingZeroCount(_cache);
                _cache <<= lz;   // in two steps: a shift by 64 would be by 0
                _cache <<= 1;
                _count -= lz + 1;
                return zeros + lz;
            }
        }

        private void Align()
        {
            int drop = _count & 7;
            _cache <<= drop;
            _count -= drop;
        }

        // ── frames ──

        /// <summary>Reads one frame into the channels' blocks and gives its block size.</summary>
        private int Frame(ref long[][] blocks)
        {
            int start = Position;
            Bits(16);   // sync and blocking strategy
            int sizeCode = (int)Bits(4), rateCode = (int)Bits(4), assignment = (int)Bits(4), bitsCode = (int)Bits(3);
            if (Bits(1) != 0 || rateCode == 15 || assignment > 10 || bitsCode == 3)
            {
                throw new InvalidDataException();
            }
            // The frame or sample number, coded as UTF-8 is (up to 7 bytes); only its form is checked.
            uint lead = Bits(8);
            int more = lead < 0x80 ? 0 : BitOperations.LeadingZeroCount(~lead << 24) - 1;
            if (more is < 0 or > 6 || lead is >= 0x80 and < 0xC0)
            {
                throw new InvalidDataException();
            }
            for (int i = 0; i < more; i++)
            {
                if ((Bits(8) & 0xC0) != 0x80)
                {
                    throw new InvalidDataException();
                }
            }
            int n = sizeCode switch
            {
                0 => throw new InvalidDataException(),
                1 => 192,
                <= 5 => 576 << (sizeCode - 2),
                6 => (int)Bits(8) + 1,
                7 => (int)Bits(16) + 1,
                _ => 256 << (sizeCode - 8),
            };
            if (rateCode >= 12)
            {
                Bits(rateCode == 12 ? 8 : 16);
            }
            int headerEnd = Position;
            if (Bits(8) != Crc8(f.AsSpan(start, headerEnd - start)))
            {
                throw new AudioException("the audio file is damaged (a FLAC frame header fails its check)");
            }
            int bits = bitsCode switch { 0 => _bits, 1 => 8, 2 => 12, 4 => 16, 5 => 20, 6 => 24, 7 => 32, _ => 0 };
            int channels = assignment < 8 ? assignment + 1 : 2;
            if (channels != _channels || bits != _bits)
            {
                throw new AudioException("a FLAC frame's channels or sample size differ from the stream's");
            }
            if (n > blocks[0].Length)
            {
                for (int c = 0; c < channels; c++)
                {
                    blocks[c] = new long[n];
                }
            }
            for (int c = 0; c < channels; c++)
            {
                bool side = assignment == 8 && c == 1 || assignment == 9 && c == 0 || assignment == 10 && c == 1;
                Subframe(blocks[c].AsSpan(0, n), bits + (side ? 1 : 0));
            }
            Span<long> a = blocks[0].AsSpan(0, n), b = channels > 1 ? blocks[1].AsSpan(0, n) : default;
            switch (assignment)
            {
                case 8:   // left, side
                    for (int i = 0; i < n; i++)
                    {
                        b[i] = a[i] - b[i];
                    }
                    break;
                case 9:   // side, right
                    for (int i = 0; i < n; i++)
                    {
                        a[i] += b[i];
                    }
                    break;
                case 10:   // mid, side
                    for (int i = 0; i < n; i++)
                    {
                        long mid = a[i] << 1 | b[i] & 1, side = b[i];
                        a[i] = mid + side >> 1;
                        b[i] = mid - side >> 1;
                    }
                    break;
            }
            Align();
            int end = Position;
            if (Bits(16) != Crc16(f.AsSpan(start, end - start)))
            {
                throw new AudioException("the audio file is damaged (a FLAC frame fails its check)");
            }
            return n;
        }

        private void Subframe(Span<long> s, int bits)
        {
            if (Bits(1) != 0)
            {
                throw new InvalidDataException();
            }
            int type = (int)Bits(6);
            int wasted = Bits(1) == 1 ? Unary() + 1 : 0;
            if (wasted >= bits)
            {
                throw new InvalidDataException();
            }
            bits -= wasted;
            int n = s.Length;
            if (type == 0)
            {
                s.Fill(Signed(bits));
            }
            else if (type == 1)
            {
                for (int i = 0; i < n; i++)
                {
                    s[i] = Signed(bits);
                }
            }
            else if (type is >= 8 and <= 12)
            {
                int order = type - 8;
                Warmup(s, order, bits);
                Residual(s, order);
                switch (order)
                {
                    case 1:
                        for (int i = 1; i < n; i++)
                        {
                            s[i] += s[i - 1];
                        }
                        break;
                    case 2:
                        for (int i = 2; i < n; i++)
                        {
                            s[i] += 2 * s[i - 1] - s[i - 2];
                        }
                        break;
                    case 3:
                        for (int i = 3; i < n; i++)
                        {
                            s[i] += 3 * s[i - 1] - 3 * s[i - 2] + s[i - 3];
                        }
                        break;
                    case 4:
                        for (int i = 4; i < n; i++)
                        {
                            s[i] += 4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4];
                        }
                        break;
                }
            }
            else if (type >= 32)
            {
                int order = type - 31;
                Warmup(s, order, bits);
                int precision = (int)Bits(4) + 1;
                int shift = (int)Signed(5);
                if (precision == 16 || shift < 0)
                {
                    throw new InvalidDataException();
                }
                Span<long> q = stackalloc long[32];
                for (int j = 0; j < order; j++)
                {
                    q[j] = Signed(precision);
                }
                Residual(s, order);
                for (int i = order; i < n; i++)
                {
                    long sum = 0;
                    for (int j = 0; j < order; j++)
                    {
                        sum += q[j] * s[i - 1 - j];
                    }
                    s[i] += sum >> shift;
                }
            }
            else
            {
                throw new InvalidDataException();
            }
            if (wasted > 0)
            {
                for (int i = 0; i < n; i++)
                {
                    s[i] <<= wasted;
                }
            }
        }

        private void Warmup(Span<long> s, int order, int bits)
        {
            if (order > s.Length)
            {
                throw new InvalidDataException();
            }
            for (int i = 0; i < order; i++)
            {
                s[i] = Signed(bits);
            }
        }

        /// <summary>The residual, partitioned and Rice-coded, into <paramref name="s"/> after the warm-up.</summary>
        private void Residual(Span<long> s, int order)
        {
            int method = (int)Bits(2);
            if (method > 1)
            {
                throw new InvalidDataException();
            }
            int paramBits = method == 0 ? 4 : 5, escape = (1 << paramBits) - 1;
            int partitionOrder = (int)Bits(4), partitions = 1 << partitionOrder, n = s.Length;
            int each = n >> partitionOrder;
            if (each << partitionOrder != n || each < order)
            {
                throw new InvalidDataException();
            }
            int at = order;
            for (int p = 0; p < partitions; p++)
            {
                int end = (p + 1) * each;
                int k = (int)Bits(paramBits);
                if (k == escape)
                {
                    int width = (int)Bits(5);
                    for (; at < end; at++)
                    {
                        s[at] = Signed(width);
                    }
                    continue;
                }
                for (; at < end; at++)
                {
                    ulong v = (ulong)Unary() << k | Bits(k);
                    s[at] = (long)(v >> 1) ^ -(long)(v & 1);
                }
            }
        }

        private static byte Crc8(ReadOnlySpan<byte> b)
        {
            int c = 0;
            foreach (byte x in b)
            {
                c = Crc8Table[c ^ x];
            }
            return (byte)c;
        }

        private static int Crc16(ReadOnlySpan<byte> b)
        {
            int c = 0;
            foreach (byte x in b)
            {
                c = (c << 8 ^ Crc16Table[c >> 8 ^ x]) & 0xFFFF;
            }
            return c;
        }

        private static readonly byte[] Crc8Table = Table(8, 0x07).Select(v => (byte)v).ToArray();
        private static readonly ushort[] Crc16Table = Table(16, 0x8005).Select(v => (ushort)v).ToArray();

        private static int[] Table(int width, int poly)
        {
            var t = new int[256];
            int top = 1 << (width - 1), mask = (1 << width) - 1;
            for (int i = 0; i < 256; i++)
            {
                int c = i << (width - 8);
                for (int j = 0; j < 8; j++)
                {
                    c = (c & top) != 0 ? (c << 1 ^ poly) & mask : c << 1 & mask;
                }
                t[i] = c;
            }
            return t;
        }
    }
}
