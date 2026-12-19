using System.Buffers.Binary;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// Ogg pages (RFC 3533): the CRC, and the packets of one logical stream put back together from
/// their lacing.
/// </summary>
internal static class Ogg
{
    private static readonly uint[] CrcTable = MakeCrcTable();

    private static uint[] MakeCrcTable()
    {
        var table = new uint[256];
        for (uint i = 0; i < 256; i++)
        {
            uint r = i << 24;
            for (int k = 0; k < 8; k++)
            {
                r = (r & 0x80000000) != 0 ? (r << 1) ^ 0x04C11DB7 : r << 1;
            }
            table[i] = r;
        }
        return table;
    }

    /// <summary>The page checksum: polynomial 0x04C11DB7, no reflection, zero start.</summary>
    public static uint Crc(ReadOnlySpan<byte> data)
    {
        uint crc = 0;
        foreach (byte b in data)
        {
            crc = (crc << 8) ^ CrcTable[(crc >> 24) ^ b];
        }
        return crc;
    }

    public readonly record struct Packet(int Offset, int Length, long Granule, bool LastOfPage, bool EndOfStream);

    /// <summary>
    /// The packets of the first logical stream whose first packet starts with <paramref name="magic"/>,
    /// in order. A packet that spans pages is copied together into <paramref name="joined"/>.
    /// Pages of other streams are passed over.
    /// </summary>
    public static List<Packet> Packets(byte[] file, ReadOnlySpan<byte> magic, out byte[] joined)
    {
        var packets = new List<Packet>();
        using var spill = new MemoryStream();
        uint? serial = null;
        int at = 0;
        var pending = new List<(int Offset, int Length)>();
        while (at + 27 <= file.Length)
        {
            if (!file.AsSpan(at, 4).SequenceEqual("OggS"u8))
            {
                throw new AudioException("the Ogg file is damaged (a page does not start with OggS)");
            }
            if (file[at + 4] != 0)
            {
                throw new AudioException($"Ogg version {file[at + 4]} is not read");
            }
            byte flags = file[at + 5];
            long granule = BinaryPrimitives.ReadInt64LittleEndian(file.AsSpan(at + 6));
            uint pageSerial = BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(at + 14));
            uint crc = BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(at + 22));
            int segments = file[at + 26];
            int body = at + 27 + segments;
            if (body > file.Length)
            {
                throw new AudioException("the Ogg file is cut short");
            }
            int size = 0;
            for (int i = 0; i < segments; i++)
            {
                size += file[at + 27 + i];
            }
            if (body + size > file.Length)
            {
                throw new AudioException("the Ogg file is cut short");
            }
            var header = file.AsSpan(at, body - at).ToArray();
            header[22] = header[23] = header[24] = header[25] = 0;
            uint check = Crc(header);
            foreach (byte b in file.AsSpan(body, size))
            {
                check = (check << 8) ^ CrcTable[(check >> 24) ^ b];
            }
            if (check != crc)
            {
                throw new AudioException("the audio file is damaged (an Ogg page fails its check)");
            }
            int pageStart = at;
            at = body + size;

            if (serial == null)
            {
                if ((flags & 2) == 0 || segments == 0 || size < magic.Length || !file.AsSpan(body, magic.Length).SequenceEqual(magic))
                {
                    continue;
                }
                serial = pageSerial;
            }
            else if (pageSerial != serial)
            {
                continue;
            }
            if ((flags & 1) == 0 && pending.Count > 0)
            {
                pending.Clear();   // a continued packet whose continuation is missing
            }
            int lastComplete = -1;
            for (int i = 0; i < segments; i++)
            {
                if (file[pageStart + 27 + i] < 255)
                {
                    lastComplete = i;
                }
            }
            int pos = body;
            for (int i = 0; i < segments; i++)
            {
                int lace = file[pageStart + 27 + i];
                pending.Add((pos, lace));
                pos += lace;
                if (lace < 255)
                {
                    int offset, length;
                    if (Contiguous(pending))
                    {
                        offset = pending[0].Offset;
                        length = pos - offset;
                    }
                    else
                    {
                        offset = (int)spill.Length;
                        foreach (var (o, l) in pending)
                        {
                            spill.Write(file, o, l);
                        }
                        length = (int)spill.Length - offset;
                        offset = -1 - offset;   // marks a joined packet
                    }
                    pending.Clear();
                    bool last = i == lastComplete;
                    packets.Add(new Packet(offset, length, last ? granule : -1, last, last && (flags & 4) != 0));
                }
            }
            if ((flags & 4) != 0)
            {
                break;
            }
        }
        if (serial == null)
        {
            throw new AudioException("the Ogg file holds no Opus stream");
        }
        joined = spill.ToArray();
        return packets;
    }

    private static bool Contiguous(List<(int Offset, int Length)> parts)
    {
        for (int i = 1; i < parts.Count; i++)
        {
            if (parts[i - 1].Offset + parts[i - 1].Length != parts[i].Offset)
            {
                return false;
            }
        }
        return true;
    }
}

/// <summary>
/// Reads Ogg Opus files (RFC 7845): the OpusHead and OpusTags headers, pre-skip, output gain,
/// granule positions for the end trim and for streams that do not start at zero, and channel
/// mapping families 0 (mono, stereo) and 1 (up to 8 channels, Vorbis order). Audio comes out at
/// 48 kHz.
/// </summary>
public static class OggOpusReader
{
    /// <summary>Whether the file is Ogg whose first page starts an Opus stream.</summary>
    public static bool Sniff(byte[] file) =>
        file.Length >= 27 && file.AsSpan(0, 4).SequenceEqual("OggS"u8)
        && file.AsSpan(0, Math.Min(file.Length, 27 + 255 + 8)).IndexOf("OpusHead"u8) >= 0;

    public static AudioClip Read(byte[] file)
    {
        try
        {
            return Decode(file);
        }
        catch (OpusException e)
        {
            throw new AudioException($"the Opus audio is damaged ({e.Message})");
        }
    }

    private static AudioClip Decode(byte[] file)
    {
        var packets = Ogg.Packets(file, "OpusHead"u8, out var joined);
        ReadOnlySpan<byte> Bytes(Ogg.Packet p) => p.Offset >= 0 ? file.AsSpan(p.Offset, p.Length) : joined.AsSpan(-1 - p.Offset, p.Length);

        var head = Bytes(packets[0]);
        if (head.Length < 19)
        {
            throw new AudioException("the OpusHead header is cut short");
        }
        if (head[8] >> 4 != 0)
        {
            throw new AudioException($"Ogg Opus version {head[8]} is not read");
        }
        int channels = head[9];
        int preSkip = BinaryPrimitives.ReadUInt16LittleEndian(head[10..]);
        short gainQ8 = BinaryPrimitives.ReadInt16LittleEndian(head[16..]);
        int family = head[18];
        int streams, coupled;
        byte[] mapping;
        if (family == 0)
        {
            if (channels is not (1 or 2))
            {
                throw new AudioException($"an Ogg Opus file of mapping family 0 with {channels} channels");
            }
            streams = 1;
            coupled = channels - 1;
            mapping = channels == 1 ? [0] : [0, 1];
        }
        else if (family == 1)
        {
            if (channels is < 1 or > 8 || head.Length < 21 + channels)
            {
                throw new AudioException("the OpusHead header is damaged");
            }
            streams = head[19];
            coupled = head[20];
            mapping = head.Slice(21, channels).ToArray();
            if (streams < 1 || coupled > streams || streams + coupled > 255
                || Array.Exists(mapping, m => m != 255 && m >= streams + coupled))
            {
                throw new AudioException("the OpusHead channel mapping is damaged");
            }
        }
        else
        {
            throw new AudioException($"Ogg Opus channel mapping family {family} is not read");
        }
        if (packets.Count < 2 || !Bytes(packets[1]).StartsWith("OpusTags"u8))
        {
            throw new AudioException("the Ogg Opus file has no OpusTags header");
        }

        var decoders = new OpusDecoder[streams];
        for (int s = 0; s < streams; s++)
        {
            decoders[s] = new OpusDecoder(s < coupled ? 2 : 1);
        }
        var pcm = new float[OpusDecoder.MaxFrameSize * 2];
        var output = new List<float[]>();
        long decoded = 0;
        long firstPageSamples = 0, firstGranule = -1, lastGranule = -1;
        for (int i = 2; i < packets.Count; i++)
        {
            var p = packets[i];
            byte[] buffer;
            int offset;
            if (p.Offset >= 0)
            {
                buffer = file;
                offset = p.Offset;
            }
            else
            {
                buffer = joined;
                offset = -1 - p.Offset;
            }
            float[] frame;
            int n;
            if (p.Length == 0)
            {
                continue;   // an empty packet carries nothing (RFC 7845 section 3)
            }
            n = OpusDecoder.PacketSamples(buffer.AsSpan(offset, p.Length));
            if (decoded + n > AudioFile.MaxSamples / Math.Max(1, channels))
            {
                throw new AudioException("the audio is too long");
            }
            frame = new float[n * channels];
            int at = offset, left = p.Length;
            for (int s = 0; s < streams; s++)
            {
                int c = decoders[s].Channels;
                int got = decoders[s].Decode(buffer, at, left, pcm, 0, OpusDecoder.MaxFrameSize, s < streams - 1, out int used);
                if (got != n)
                {
                    throw new AudioException("the streams of a multistream packet differ in length");
                }
                at += used;
                left -= used;
                for (int ch = 0; ch < channels; ch++)
                {
                    int m = mapping[ch];
                    if (m == 255)
                    {
                        continue;
                    }
                    int stream = m < 2 * coupled ? m / 2 : m - coupled;
                    if (stream != s)
                    {
                        continue;
                    }
                    int src = m < 2 * coupled ? m % 2 : 0;
                    for (int k = 0; k < n; k++)
                    {
                        frame[k * channels + ch] = pcm[k * c + src];
                    }
                }
            }
            output.Add(frame);
            decoded += n;
            if (p.Granule >= 0)
            {
                if (firstGranule < 0)
                {
                    firstGranule = p.Granule;
                    firstPageSamples = decoded;
                }
                lastGranule = p.Granule;
            }
        }

        // The granule of a page is the sample count at its last complete packet, pre-skip included.
        long start = firstGranule >= 0 ? Math.Max(0, firstGranule - firstPageSamples) : 0;
        long keep = lastGranule >= 0 ? Math.Min(decoded - preSkip, lastGranule - start - preSkip) : decoded - preSkip;
        keep = Math.Max(0, keep);
        var samples = new float[keep * channels];
        float gain = MathF.Pow(10f, gainQ8 / (20f * 256f));
        long skip = preSkip * (long)channels, written = 0;
        foreach (var frame in output)
        {
            for (int k = 0; k < frame.Length && written < samples.Length; k++)
            {
                if (skip > 0)
                {
                    skip--;
                    continue;
                }
                samples[written++] = frame[k] * gain;
            }
        }
        return new AudioClip(OpusDecoder.SampleRate, channels, samples);
    }
}
