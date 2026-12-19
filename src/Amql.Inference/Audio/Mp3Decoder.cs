using static Amql.Inference.Audio.Mp3Tables;

namespace Amql.Inference.Audio;

/// <summary>
/// An MPEG-1, 2 and 2.5 Layer III (MP3) decoder, as ISO/IEC 11172-3 and 13818-3 describe it: mono,
/// stereo, joint stereo (mid/side and intensity), every block type including mixed blocks, the bit
/// reservoir, CRC-protected and free-of-CRC frames. ID3v2 at the start and ID3v1, APEv2 and Lyrics3
/// at the end are skipped; a Xing, Info or VBRI frame is read and not played, and the encoder delay
/// and padding of a LAME tag are trimmed as gapless players do. A damaged stretch is skipped by
/// finding the next pair of frames that agree, as players do; a frame whose bits do not add up is
/// played as silence so the timing holds.
/// </summary>
internal sealed class Mp3Decoder
{
    /// <summary>The delay of a standard decoder's filterbank, which LAME's delay figure leaves out.</summary>
    public const int DecoderDelay = 529;

    private readonly byte[] _f;
    private readonly int _end;

    // The stream as the first frame sets it: a frame that disagrees is not a frame of this stream.
    private int _version = -1, _rate = -1, _channels;

    // Main data of past frames, for the bit reservoir.
    private readonly byte[] _reservoir = new byte[4096];
    private int _reservoirLength;

    // Per channel: the second half of the last IMDCTs, and the synthesis filterbank's history.
    private readonly float[][] _overlap = [new float[576], new float[576]];
    private readonly float[][] _v = [new float[1024], new float[1024]];
    private readonly int[] _vOffset = new int[2];

    // Per granule and channel, reused.
    private readonly int[][] _quantised = [new int[576], new int[576]];
    private readonly float[][] _spectrum = [new float[576], new float[576]];
    private readonly int[][] _scale = [new int[40], new int[40]];   // long: [sfb]; short: [sfb * 3 + window]
    private readonly int[][] _previousScale = [new int[40], new int[40]];
    private readonly int[] _nonZero = new int[2];
    private readonly bool[] _intensity = new bool[576];
    private readonly float[] _reorder = new float[576];
    private readonly float[] _imdct = new float[36];

    private float[] _out = [];
    private long _outLength;   // samples over all channels

    private Mp3Decoder(byte[] file, int end)
    {
        _f = file;
        _end = end;
    }

    /// <summary>Whether an MPEG audio frame (any layer) starts at or soon after <paramref name="start"/>.</summary>
    public static bool Sniff(byte[] f, int start)
    {
        int end = Math.Min(f.Length, start + (start > 0 ? 64 * 1024 : 4));
        for (int at = start; at + 4 <= end; at++)
        {
            if (Header.Parse(f, at, anyLayer: true) is { } h
                && (start == 0 || at + h.Length + 4 > f.Length || Header.Parse(f, at + h.Length, anyLayer: true) is not null))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Decodes a whole file; <paramref name="start"/> is where the audio begins (after any ID3v2 tag).</summary>
    public static AudioClip Read(byte[] file, int start) => new Mp3Decoder(file, TagStart(file)).Decode(start);

    // ── Frames ────────────────────────────────────────────────────────────

    /// <summary>A frame header's fields.</summary>
    private sealed record Header(int Version, int Layer, bool Crc, int Bitrate, int Rate, int RateIndex, bool Padding, int Mode, int ModeExtension, int Length)
    {
        /// <summary>0 for MPEG-1, 1 for MPEG-2, 2 for MPEG-2.5.</summary>
        public bool Lsf => Version != 0;
        public int Channels => Mode == 3 ? 1 : 2;
        public int Granules => Version == 0 ? 2 : 1;
        public int SideInfoBytes => Version == 0 ? (Channels == 1 ? 17 : 32) : (Channels == 1 ? 9 : 17);
        public int SamplesPerFrame => 576 * Granules;

        public static Header? Parse(byte[] f, int at, bool anyLayer = false)
        {
            if (at < 0 || at + 4 > f.Length || f[at] != 0xFF || (f[at + 1] & 0xE0) != 0xE0)
            {
                return null;
            }
            int versionBits = f[at + 1] >> 3 & 3, layerBits = f[at + 1] >> 1 & 3;
            int bitrateIndex = f[at + 2] >> 4, rateIndex = f[at + 2] >> 2 & 3;
            if (versionBits == 1 || layerBits == 0 || bitrateIndex == 15 || rateIndex == 3 || (f[at + 3] & 3) == 2)
            {
                return null;
            }
            int layer = 4 - layerBits;
            if (layer != 3 && !anyLayer)
            {
                return null;
            }
            int version = versionBits == 3 ? 0 : versionBits == 2 ? 1 : 2;
            bool padding = (f[at + 2] & 2) != 0;
            int rate = SampleRates[version][rateIndex];
            int bitrate = bitrateIndex == 0 ? 0 : layer == 3 ? Bitrates[version == 0 ? 0 : 1][bitrateIndex] : OtherLayerBitrate(version, layer, bitrateIndex);
            if (bitrate == 0)
            {
                return null;   // free format is not read
            }
            int length = layer == 1
                ? (12 * bitrate * 1000 / rate + (padding ? 1 : 0)) * 4
                : (layer == 3 && version != 0 ? 72 : 144) * bitrate * 1000 / rate + (padding ? 1 : 0);
            return new Header(version, layer, (f[at + 1] & 1) == 0, bitrate, rate, rateIndex, padding, f[at + 3] >> 6, f[at + 3] >> 4 & 3, length);
        }

        private static int OtherLayerBitrate(int version, int layer, int index)
        {
            int[] table = version != 0
                ? layer == 1 ? [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256] : [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
                : layer == 1 ? [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448] : [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384];
            return table[index];
        }
    }

    /// <summary>Where trailing tags (ID3v1, APEv2, Lyrics3) begin: the audio ends there.</summary>
    private static int TagStart(byte[] f)
    {
        int end = f.Length;
        for (bool found = true; found;)
        {
            found = false;
            if (end >= 128 && f.AsSpan(end - 128, 3).SequenceEqual("TAG"u8))
            {
                end -= 128;
                found = true;
            }
            if (end >= 32 && f.AsSpan(end - 32, 8).SequenceEqual("APETAGEX"u8))
            {
                long size = BitConverter.ToUInt32(f, end - 32 + 12);
                bool header = (f[end - 32 + 23] & 0x80) != 0;
                long total = size + (header ? 32 : 0);
                if (total <= end)
                {
                    end -= (int)total;
                    found = true;
                }
            }
            if (end >= 15 && f.AsSpan(end - 9, 9).SequenceEqual("LYRICS200"u8)
                && int.TryParse(System.Text.Encoding.ASCII.GetString(f, end - 15, 6), out int lyrics) && lyrics + 15 <= end)
            {
                end -= lyrics + 15;
                found = true;
            }
        }
        return end;
    }

    /// <summary>The next frame at or after <paramref name="at"/> that matches the stream and is followed by
    /// another frame (or the end); -1 if there is none.</summary>
    private int Sync(int at)
    {
        for (; at + 4 <= _end; at++)
        {
            if (_f[at] != 0xFF || Header.Parse(_f, at) is not { } h || !Matches(h))
            {
                continue;
            }
            int next = at + h.Length;
            if (next >= _end - 3 || Header.Parse(_f, next) is { } n && Matches(n))
            {
                return at;
            }
        }
        return -1;
    }

    private bool Matches(Header h) => _version < 0 || h.Version == _version && h.RateIndex == _rate;

    private AudioClip Decode(int at)
    {
        int first = Sync(at);
        if (first < 0)
        {
            if (Header.Parse(_f, Math.Min(at, _f.Length), anyLayer: true) is { Layer: not 3 } other)
            {
                throw new AudioException($"the file is MPEG Layer {(other.Layer == 1 ? "I" : "II")} audio; only Layer III (MP3) is read");
            }
            throw new AudioException("the MP3 file has no audio frames");
        }
        var head = Header.Parse(_f, first)!;
        _version = head.Version;
        _rate = head.RateIndex;
        _channels = head.Channels;

        // A Xing, Info or VBRI frame describes the stream and holds no audio.
        int delay = -1, padding = 0;
        long frameCount = -1;
        if (InfoFrame(first, head, out frameCount, out delay, out padding))
        {
            first += head.Length;
        }
        // A first guess from the file's size (VBR may need more, and the array grows).
        long hint = (long)(_end - first) / Math.Max(1, head.Length) * head.SamplesPerFrame * _channels;
        _out = new float[Math.Clamp(hint + 2L * head.SamplesPerFrame * _channels, 4096, AudioFile.MaxSamples)];

        int frames = 0, bad = 0;
        for (int pos = first; pos + 4 <= _end;)
        {
            var h = Header.Parse(_f, pos);
            if (h is null || !Matches(h))
            {
                int next = Sync(pos + 1);
                if (next < 0)
                {
                    break;
                }
                _reservoirLength = 0;   // what the next frames point back to is lost
                pos = next;
                continue;
            }
            if (pos + h.Length > _end)
            {
                break;   // cut short: a frame that is not all there is not played
            }
            if (!Frame(pos, h))
            {
                bad++;
            }
            frames++;
            pos += h.Length;
        }
        if (frames == 0)
        {
            throw new AudioException("the MP3 file has no audio frames");
        }
        if (bad == frames)
        {
            throw new AudioException("the MP3 file is damaged: no frame of it decodes");
        }

        // Gapless: skip the encoder's delay and the decoder's, and the encoder's padding at the end. As
        // mpg123 does, only when the Info frame also gives the length (a stream written as it was made does not).
        long length = _outLength / _channels, begin = 0, stop = length;
        if (delay >= 0 && frameCount > 0)
        {
            begin = Math.Min(length, delay + DecoderDelay);
            stop = Math.Clamp(frameCount * head.SamplesPerFrame - padding + DecoderDelay, begin, length);
        }
        var samples = _out.AsSpan((int)(begin * _channels), (int)((stop - begin) * _channels)).ToArray();
        return new AudioClip(head.Rate, _channels, samples);
    }

    /// <summary>Reads a Xing/Info (with a LAME tag's delay and padding) or VBRI frame.</summary>
    private bool InfoFrame(int at, Header h, out long frames, out int delay, out int padding)
    {
        frames = -1;
        delay = -1;
        padding = 0;
        var frame = _f.AsSpan(at, Math.Min(h.Length, _end - at));
        int xing = 4 + (h.Crc ? 2 : 0) + h.SideInfoBytes;
        if (frame.Length >= xing + 8 && (frame.Slice(xing, 4).SequenceEqual("Xing"u8) || frame.Slice(xing, 4).SequenceEqual("Info"u8)))
        {
            uint flags = Be32(frame, xing + 4);
            int p = xing + 8;
            if ((flags & 1) != 0 && frame.Length >= p + 4)
            {
                frames = Be32(frame, p);
                p += 4;
            }
            p += (flags & 2) != 0 ? 4 : 0;
            p += (flags & 4) != 0 ? 100 : 0;
            p += (flags & 8) != 0 ? 4 : 0;
            if (frame.Length >= p + 24 && IsEncoderName(frame.Slice(p, 4)))
            {
                int d = frame[p + 21] << 4 | frame[p + 22] >> 4, pad = (frame[p + 22] & 0xF) << 8 | frame[p + 23];
                delay = d;
                padding = pad;
            }
            return true;
        }
        if (frame.Length >= 36 + 18 && frame.Slice(36, 4).SequenceEqual("VBRI"u8))
        {
            frames = Be32(frame, 36 + 14);
            return true;
        }
        return false;
    }

    private static bool IsEncoderName(ReadOnlySpan<byte> s)
    {
        foreach (byte b in s)
        {
            if (b is < (byte)'0' or > (byte)'z')
            {
                return false;
            }
        }
        return true;
    }

    private static uint Be32(ReadOnlySpan<byte> s, int at) => (uint)(s[at] << 24 | s[at + 1] << 16 | s[at + 2] << 8 | s[at + 3]);

    // ── Side information ──────────────────────────────────────────────────

    private sealed class Granule
    {
        public int Part23, BigValues, GlobalGain, ScalefacCompress, BlockType, Region1, Region2, Preflag, ScalefacScale, Count1Table;
        public bool Mixed;
        public readonly int[] Tables = new int[3], SubblockGain = new int[3];
    }

    private readonly Granule[,] _side = { { new(), new() }, { new(), new() } };
    private readonly int[,] _scfsi = new int[2, 4];

    /// <summary>Decodes one frame into the output; false if its data could not be read (it is then silence).</summary>
    private bool Frame(int at, Header h)
    {
        var bits = new BitReader(_f, (at + 4 + (h.Crc ? 2 : 0)) * 8);
        int channels = h.Channels, rateIndex = RateIndex(h.Version, h.RateIndex);
        int mainDataBegin = h.Lsf ? bits.Read(8) : bits.Read(9);
        bits.Skip(h.Lsf ? channels : channels == 1 ? 5 : 3);
        if (!h.Lsf)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int g = 0; g < 4; g++)
                {
                    _scfsi[c, g] = bits.Read(1);
                }
            }
        }
        var longBands = LongBands[rateIndex];
        bool sideOk = true;
        for (int gr = 0; gr < h.Granules; gr++)
        {
            for (int c = 0; c < channels; c++)
            {
                var g = _side[gr, c];
                g.Part23 = bits.Read(12);
                g.BigValues = bits.Read(9);
                g.GlobalGain = bits.Read(8);
                g.ScalefacCompress = bits.Read(h.Lsf ? 9 : 4);
                bool windowSwitching = bits.Read(1) == 1;
                if (windowSwitching)
                {
                    g.BlockType = bits.Read(2);
                    g.Mixed = bits.Read(1) == 1;
                    g.Tables[0] = bits.Read(5);
                    g.Tables[1] = bits.Read(5);
                    g.Tables[2] = 0;
                    for (int w = 0; w < 3; w++)
                    {
                        g.SubblockGain[w] = bits.Read(3);
                    }
                    if (g.BlockType == 0)
                    {
                        sideOk = false;   // forbidden
                    }
                    // Short blocks switch tables at line 36 (MPEG-2.5: at long band 6, which is 72 at 8 kHz, as mpg123 reads it).
                    g.Region1 = g.BlockType == 2 && !g.Mixed ? h.Version == 2 ? longBands[6] : 36 : longBands[8];
                    g.Region2 = 576;
                }
                else
                {
                    g.BlockType = 0;
                    g.Mixed = false;
                    for (int t = 0; t < 3; t++)
                    {
                        g.Tables[t] = bits.Read(5);
                    }
                    g.SubblockGain[0] = g.SubblockGain[1] = g.SubblockGain[2] = 0;
                    int r0 = bits.Read(4), r1 = bits.Read(3);
                    g.Region1 = longBands[Math.Min(r0 + 1, 22)];
                    g.Region2 = longBands[Math.Min(r0 + r1 + 2, 22)];
                }
                g.Preflag = h.Lsf ? 0 : bits.Read(1);
                g.ScalefacScale = bits.Read(1);
                g.Count1Table = bits.Read(1);
                if (g.BigValues > 288)
                {
                    sideOk = false;
                }
            }
        }

        // The main data: this frame's bytes after the side information, joined to the reservoir.
        int dataStart = at + 4 + (h.Crc ? 2 : 0) + h.SideInfoBytes;
        int dataLength = Math.Max(0, at + h.Length - dataStart);
        bool have = mainDataBegin <= _reservoirLength;
        int begin = _reservoirLength - mainDataBegin;
        begin -= Append(_f.AsSpan(dataStart, dataLength));
        if (!have || !sideOk)
        {
            Silence(h);
            return false;
        }

        var main = new BitReader(_reservoir, begin * 8, _reservoirLength * 8);
        bool ok = true;
        for (int gr = 0; gr < h.Granules; gr++)
        {
            for (int c = 0; c < channels; c++)
            {
                var g = _side[gr, c];
                int start = main.Position;
                int end = start + g.Part23;
                if (end > main.Limit)
                {
                    ok = false;
                    Array.Clear(_quantised[c]);
                    _nonZero[c] = 0;
                    continue;
                }
                if (h.Lsf)
                {
                    LsfScaleFactors(main, g, c, h.ModeExtension, h.Mode == 1);
                }
                else
                {
                    ScaleFactors(main, g, c, gr);
                }
                if (!Huffman(main, g, c, end, longBands))
                {
                    ok = false;
                    Array.Clear(_quantised[c]);
                    _nonZero[c] = 0;
                }
                main.Position = end;
            }
            DecodeGranule(h, gr, rateIndex);
        }
        return ok;
    }

    /// <summary>Adds a frame's main data to the reservoir; returns how many old bytes were dropped from its front.</summary>
    private int Append(ReadOnlySpan<byte> data)
    {
        // Keep at most what any frame may point back to (511 bytes) before this frame's own data.
        const int keep = 512;
        int drop = 0;
        if (_reservoirLength + data.Length > _reservoir.Length)
        {
            drop = Math.Max(0, _reservoirLength - keep);
            Array.Copy(_reservoir, drop, _reservoir, 0, _reservoirLength - drop);
            _reservoirLength -= drop;
        }
        int n = Math.Min(data.Length, _reservoir.Length - _reservoirLength);
        data[..n].CopyTo(_reservoir.AsSpan(_reservoirLength));
        _reservoirLength += n;
        return drop;
    }

    // ── Scale factors ─────────────────────────────────────────────────────

    private void ScaleFactors(BitReader bits, Granule g, int c, int gr)
    {
        int s1 = Slen1[g.ScalefacCompress], s2 = Slen2[g.ScalefacCompress];
        var sf = _scale[c];
        if (g.BlockType == 2)
        {
            int at = 0;
            if (g.Mixed)
            {
                for (int sfb = 0; sfb < 8; sfb++)
                {
                    sf[sfb] = bits.Read(s1);
                }
                for (int sfb = 3; sfb < 12; sfb++)
                {
                    for (int w = 0; w < 3; w++)
                    {
                        sf[8 + (sfb - 3) * 3 + w] = bits.Read(sfb < 6 ? s1 : s2);
                    }
                }
                at = 8 + 27;
            }
            else
            {
                for (int sfb = 0; sfb < 12; sfb++)
                {
                    for (int w = 0; w < 3; w++)
                    {
                        sf[sfb * 3 + w] = bits.Read(sfb < 6 ? s1 : s2);
                    }
                }
                at = 36;
            }
            sf[at] = sf[at + 1] = sf[at + 2] = 0;   // band 12 has none
            return;
        }
        int[] groupStart = [0, 6, 11, 16, 21];
        for (int i = 0; i < 4; i++)
        {
            bool reuse = gr == 1 && _scfsi[c, i] == 1;
            for (int sfb = groupStart[i]; sfb < groupStart[i + 1]; sfb++)
            {
                sf[sfb] = reuse ? _previousScale[c][sfb] : bits.Read(i < 2 ? s1 : s2);
            }
        }
        sf[21] = 0;
        Array.Copy(sf, _previousScale[c], 22);
    }

    // The largest legal intensity position of each scale factor (MPEG-2), right channel.
    private readonly int[] _isMax = new int[40];

    private void LsfScaleFactors(BitReader bits, Granule g, int c, int modeExtension, bool joint)
    {
        Span<int> slen = stackalloc int[4];
        int sfc = g.ScalefacCompress, table;
        bool intensityRight = joint && (modeExtension & 1) != 0 && c == 1;
        g.Preflag = 0;
        if (!intensityRight)
        {
            if (sfc < 400)
            {
                slen[0] = (sfc >> 4) / 5; slen[1] = (sfc >> 4) % 5; slen[2] = (sfc & 15) >> 2; slen[3] = sfc & 3;
                table = 0;
            }
            else if (sfc < 500)
            {
                sfc -= 400;
                slen[0] = (sfc >> 2) / 5; slen[1] = (sfc >> 2) % 5; slen[2] = sfc & 3; slen[3] = 0;
                table = 1;
            }
            else
            {
                sfc -= 500;
                slen[0] = sfc / 3; slen[1] = sfc % 3; slen[2] = 0; slen[3] = 0;
                g.Preflag = 1;
                table = 2;
            }
        }
        else
        {
            int isfc = sfc >> 1;
            if (isfc < 180)
            {
                slen[0] = isfc / 36; slen[1] = isfc % 36 / 6; slen[2] = isfc % 36 % 6; slen[3] = 0;
                table = 3;
            }
            else if (isfc < 244)
            {
                isfc -= 180;
                slen[0] = (isfc & 63) >> 4; slen[1] = (isfc & 15) >> 2; slen[2] = isfc & 3; slen[3] = 0;
                table = 4;
            }
            else
            {
                isfc -= 244;
                slen[0] = isfc / 3; slen[1] = isfc % 3; slen[2] = 0; slen[3] = 0;
                table = 5;
            }
        }
        int kind = g.BlockType == 2 ? g.Mixed ? 2 : 1 : 0;
        var counts = LsfBandCounts[table][kind];
        var sf = _scale[c];
        int n = 0;
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < counts[i]; j++, n++)
            {
                sf[n] = bits.Read(slen[i]);
                _isMax[n] = (1 << slen[i]) - 1;
            }
        }
        for (; n < 40; n++)
        {
            sf[n] = 0;
            _isMax[n] = 0;
        }
    }

    // ── Huffman ───────────────────────────────────────────────────────────

    private bool Huffman(BitReader bits, Granule g, int c, int end, int[] longBands)
    {
        var q = _quantised[c];
        int bigEnd = g.BigValues * 2;
        int i = 0, last = 0;
        for (; i < bigEnd; i += 2)
        {
            int t = g.Tables[i < g.Region1 ? 0 : i < g.Region2 ? 1 : 2];
            int size = TableSize[t];
            if (size == 0)
            {
                if (t == 4 || t == 14)
                {
                    return false;
                }
                q[i] = q[i + 1] = 0;
                continue;
            }
            int v = Decode(bits, Trees[t]!);
            if (v < 0)
            {
                return false;
            }
            int x = v / size, y = v % size, lin = Linbits[t];
            if (lin > 0 && x == 15)
            {
                x += bits.Read(lin);
            }
            if (x != 0 && bits.Read(1) == 1)
            {
                x = -x;
            }
            if (lin > 0 && y == 15)
            {
                y += bits.Read(lin);
            }
            if (y != 0 && bits.Read(1) == 1)
            {
                y = -y;
            }
            q[i] = x;
            q[i + 1] = y;
            if (x != 0 || y != 0)
            {
                last = i + 2;
            }
        }
        var tree = Trees[32 + g.Count1Table]!;
        while (i + 4 <= 576 && bits.Position < end)
        {
            int v = Decode(bits, tree);
            if (v < 0)
            {
                return false;
            }
            Span<int> quad = [v >> 3 & 1, v >> 2 & 1, v >> 1 & 1, v & 1];
            for (int k = 0; k < 4; k++)
            {
                if (quad[k] != 0 && bits.Read(1) == 1)
                {
                    quad[k] = -1;
                }
            }
            if (bits.Position > end)
            {
                break;   // the last quad ran past the granule's bits: encoders' stuffing, not data
            }
            for (int k = 0; k < 4; k++)
            {
                q[i + k] = quad[k];
                if (quad[k] != 0)
                {
                    last = i + k + 1;
                }
            }
            i += 4;
        }
        Array.Clear(q, i, 576 - i);
        _nonZero[c] = last;
        return bits.Position <= bits.Limit;
    }

    private static int Decode(BitReader bits, int[] tree)
    {
        int at = 0;
        for (int depth = 0; depth < 24; depth++)
        {
            int next = tree[at + bits.Read(1)];
            if (next < 0)
            {
                return ~next;
            }
            if (next == 0)
            {
                return -1;
            }
            at = next;
        }
        return -1;
    }

    // ── Granule: requantise, stereo, hybrid filterbank, synthesis ─────────

    private void DecodeGranule(Header h, int gr, int rateIndex)
    {
        int channels = h.Channels;
        for (int c = 0; c < channels; c++)
        {
            Requantise(_side[gr, c], c, rateIndex);
        }
        if (channels == 2 && h.Mode == 1)
        {
            Stereo(h, _side[gr, 1], rateIndex);
        }
        int outChannels = _channels;
        long need = _outLength + 576L * outChannels;
        if (need > AudioFile.MaxSamples)
        {
            throw new AudioException($"the audio is too long (more than {AudioFile.MaxSamples:N0} samples)");
        }
        if (need > _out.Length)
        {
            Array.Resize(ref _out, (int)Math.Min(AudioFile.MaxSamples, Math.Max(need, _out.Length * 2L)));
        }
        for (int c = 0; c < channels; c++)
        {
            var g = _side[gr, c];
            Hybrid(g, c, rateIndex);
        }
        Span<float> pcm = stackalloc float[576];
        int baseAt = (int)_outLength;
        for (int c = 0; c < outChannels; c++)
        {
            int from = Math.Min(c, channels - 1);
            Synthesis(from, pcm);
            for (int i = 0; i < 576; i++)
            {
                _out[baseAt + i * outChannels + c] = pcm[i];
            }
        }
        _outLength = need;
    }

    private void Silence(Header h)
    {
        for (int gr = 0; gr < h.Granules; gr++)
        {
            for (int c = 0; c < h.Channels; c++)
            {
                Array.Clear(_quantised[c]);
                _nonZero[c] = 0;
                var g = _side[gr, c];
                g.BlockType = 0;
                g.Mixed = false;
                g.GlobalGain = 0;
                g.Preflag = 0;
                Array.Clear(_scale[c]);
            }
            DecodeGranule(h, gr, RateIndex(h.Version, h.RateIndex));
        }
    }

    private void Requantise(Granule g, int c, int rateIndex)
    {
        var q = _quantised[c];
        var x = _spectrum[c];
        var sf = _scale[c];
        double gain = 0.25 * (g.GlobalGain - 210);
        double sfm = g.ScalefacScale == 1 ? 1.0 : 0.5;
        var longBands = LongBands[rateIndex];
        var shortBands = ShortBands[rateIndex];
        int limit = _nonZero[c];
        Array.Clear(x);
        if (g.BlockType != 2)
        {
            for (int sfb = 0; sfb < 22 && longBands[sfb] < limit; sfb++)
            {
                float step = (float)Math.Pow(2, gain - sfm * (sf[sfb] + g.Preflag * Pretab[sfb]));
                Line(q, x, longBands[sfb], Math.Min(longBands[sfb + 1], limit), step);
            }
            return;
        }
        int shortFrom = 0;
        if (g.Mixed)
        {
            for (int sfb = 0; sfb < 22 && longBands[sfb] < 36; sfb++)
            {
                float step = (float)Math.Pow(2, gain - sfm * (sf[sfb] + g.Preflag * Pretab[sfb]));
                Line(q, x, longBands[sfb], Math.Min(Math.Min(longBands[sfb + 1], 36), limit), step);
            }
            shortFrom = 3;
        }
        int longCount = g.Mixed ? MixedLongBands(rateIndex) : 0;
        for (int sfb = shortFrom; sfb < 13; sfb++)
        {
            int width = shortBands[sfb + 1] - shortBands[sfb];
            for (int w = 0; w < 3; w++)
            {
                int start = shortBands[sfb] * 3 + w * width;
                if (start >= limit)
                {
                    continue;
                }
                int s = sfb < 12 ? sf[longCount + (sfb - shortFrom) * 3 + w] : 0;
                float step = (float)Math.Pow(2, gain - 2.0 * g.SubblockGain[w] - sfm * s);
                Line(q, x, start, Math.Min(start + width, limit), step);
            }
        }
    }

    /// <summary>How many long scale factor bands a mixed block holds below line 36.</summary>
    private static int MixedLongBands(int rateIndex) => LongBands[rateIndex][8] == 36 ? 8 : LongBands[rateIndex][6] == 36 ? 6 : 3;

    private static void Line(int[] q, float[] x, int from, int to, float step)
    {
        for (int i = from; i < to; i++)
        {
            int v = q[i];
            if (v != 0)
            {
                int a = Math.Min(Math.Abs(v), Pow43.Length - 1);
                x[i] = v > 0 ? Pow43[a] * step : -Pow43[a] * step;
            }
        }
    }

    private void Stereo(Header h, Granule right, int rateIndex)
    {
        bool ms = (h.ModeExtension & 2) != 0, intensity = (h.ModeExtension & 1) != 0;
        var l = _spectrum[0];
        var r = _spectrum[1];
        Array.Clear(_intensity);
        if (intensity)
        {
            Intensity(h, right, rateIndex, l, r);
        }
        if (ms)
        {
            const float invSqrt2 = 0.70710678118654752f;
            for (int i = 0; i < 576; i++)
            {
                if (!_intensity[i])
                {
                    float m = l[i], s = r[i];
                    l[i] = (m + s) * invSqrt2;
                    r[i] = (m - s) * invSqrt2;
                }
            }
        }
        _nonZero[0] = _nonZero[1] = 576;
    }

    private void Intensity(Header h, Granule g, int rateIndex, float[] l, float[] r)
    {
        var longBands = LongBands[rateIndex];
        var shortBands = ShortBands[rateIndex];
        var q = _quantised[1];
        var sf = _scale[1];
        bool lsf = h.Lsf;
        double io = g.ScalefacCompress % 2 == 1 ? 0.70710678118654752 : 0.84089641525371454;

        void Apply(int from, int to, int pos, int max)
        {
            if (lsf ? pos == max : pos >= 7)
            {
                return;   // an illegal position: the band is coded as plain or mid/side stereo
            }
            double kl, kr;
            if (!lsf)
            {
                if (pos == 6)
                {
                    kl = 1;
                    kr = 0;
                }
                else
                {
                    double t = Math.Tan(pos * Math.PI / 12);
                    kl = t / (1 + t);
                    kr = 1 / (1 + t);
                }
            }
            else if (pos == 0)
            {
                kl = kr = 1;
            }
            else if (pos % 2 == 1)
            {
                kl = Math.Pow(io, (pos + 1) / 2);
                kr = 1;
            }
            else
            {
                kl = 1;
                kr = Math.Pow(io, pos / 2);
            }
            for (int i = from; i < to; i++)
            {
                float v = l[i];
                l[i] = (float)(v * kl);
                r[i] = (float)(v * kr);
                _intensity[i] = true;
            }
        }

        if (g.BlockType != 2)
        {
            // Intensity starts in the band above the right channel's last nonzero line.
            int last = _nonZero[1];
            int startBand = last == 0 ? 0 : BandOf(longBands, last - 1) + 1;
            for (int sfb = startBand; sfb < 22; sfb++)
            {
                int pos = sfb == 21 ? sf[20] : sf[sfb];
                int max = sfb == 21 ? _isMax[20] : _isMax[sfb];
                Apply(longBands[sfb], longBands[sfb + 1], pos, max);
            }
            return;
        }

        int longCount = g.Mixed ? MixedLongBands(rateIndex) : 0;
        int shortFrom = g.Mixed ? 3 : 0;
        bool anyShortNonZero = false;
        for (int w = 0; w < 3; w++)
        {
            // The highest band of this window that holds a nonzero line.
            int top = shortFrom - 1;
            for (int sfb = 12; sfb >= shortFrom; sfb--)
            {
                int width = shortBands[sfb + 1] - shortBands[sfb];
                int start = shortBands[sfb] * 3 + w * width;
                bool nz = false;
                for (int i = start; i < start + width; i++)
                {
                    if (q[i] != 0)
                    {
                        nz = true;
                        break;
                    }
                }
                if (nz)
                {
                    top = sfb;
                    break;
                }
            }
            if (top >= shortFrom)
            {
                anyShortNonZero = true;
            }
            // Band 12 takes band 11's position. (mpg123 also applies it when band 12 itself holds right-channel
            // lines; the standard and FFmpeg do not, and neither does this.)
            for (int sfb = top + 1; sfb < 13; sfb++)
            {
                int width = shortBands[sfb + 1] - shortBands[sfb];
                int start = shortBands[sfb] * 3 + w * width;
                int b = Math.Min(sfb, 11);
                int k = longCount + (b - shortFrom) * 3 + w;
                Apply(start, start + width, sf[k], _isMax[k]);
            }
        }
        if (g.Mixed && !anyShortNonZero)
        {
            int last = 0;
            for (int i = 0; i < 36; i++)
            {
                if (q[i] != 0)
                {
                    last = i + 1;
                }
            }
            int startBand = last == 0 ? 0 : BandOf(longBands, last - 1) + 1;
            for (int sfb = startBand; sfb < longCount; sfb++)
            {
                Apply(longBands[sfb], longBands[sfb + 1], sf[sfb], _isMax[sfb]);
            }
        }
    }

    private static int BandOf(int[] edges, int line)
    {
        int b = 0;
        while (b < edges.Length - 2 && edges[b + 1] <= line)
        {
            b++;
        }
        return b;
    }

    private void Hybrid(Granule g, int c, int rateIndex)
    {
        var x = _spectrum[c];
        var overlap = _overlap[c];
        bool allShort = g.BlockType == 2 && !g.Mixed;
        int longSubbands = g.BlockType != 2 ? 32 : g.Mixed ? 2 : 0;

        // Short blocks arrive by band, window, line; the IMDCT wants subband, window, line.
        if (g.BlockType == 2)
        {
            var shortBands = ShortBands[rateIndex];
            int from = g.Mixed ? 3 : 0;
            Array.Copy(x, _reorder, 576);
            for (int sfb = from; sfb < 13; sfb++)
            {
                int width = shortBands[sfb + 1] - shortBands[sfb];
                for (int w = 0; w < 3; w++)
                {
                    int src = shortBands[sfb] * 3 + w * width;
                    for (int j = 0; j < width; j++)
                    {
                        int f = shortBands[sfb] + j;           // line within the window
                        _reorder[(f / 6) * 18 + w * 6 + f % 6] = x[src + j];
                    }
                }
            }
            Array.Copy(_reorder, g.Mixed ? 36 : 0, x, g.Mixed ? 36 : 0, g.Mixed ? 540 : 576);
        }

        // Alias reduction across the boundaries of long-block subbands.
        if (!allShort)
        {
            int bounds = longSubbands == 32 ? 31 : 1;
            for (int sb = 1; sb <= bounds; sb++)
            {
                for (int i = 0; i < 8; i++)
                {
                    int lo = 18 * sb - 1 - i, hi = 18 * sb + i;
                    float a = x[lo], b = x[hi];
                    x[lo] = a * AliasCs[i] - b * AliasCa[i];
                    x[hi] = b * AliasCs[i] + a * AliasCa[i];
                }
            }
        }

        var y = _imdct;
        for (int sb = 0; sb < 32; sb++)
        {
            int o = sb * 18;
            if (sb < longSubbands)
            {
                var window = Windows[g.BlockType == 2 ? 0 : g.BlockType];
                for (int i = 0; i < 36; i++)
                {
                    float sum = 0;
                    int row = i * 18;
                    for (int k = 0; k < 18; k++)
                    {
                        sum += x[o + k] * LongCos[row + k];
                    }
                    y[i] = sum * window[i];
                }
            }
            else
            {
                Array.Clear(y);
                var window = Windows[2];
                for (int w = 0; w < 3; w++)
                {
                    for (int i = 0; i < 12; i++)
                    {
                        float sum = 0;
                        for (int k = 0; k < 6; k++)
                        {
                            sum += x[o + w * 6 + k] * ShortCos[i * 6 + k];
                        }
                        y[6 + 6 * w + i] += sum * window[i];
                    }
                }
            }
            for (int i = 0; i < 18; i++)
            {
                float v = y[i] + overlap[o + i];
                overlap[o + i] = y[18 + i];
                x[o + i] = (sb & 1) == 1 && (i & 1) == 1 ? -v : v;   // frequency inversion
            }
        }
    }

    /// <summary>The polyphase synthesis of one granule (18 slots of 32 subband samples, in
    /// <see cref="_spectrum"/> as [subband * 18 + slot]) into 576 samples.</summary>
    private void Synthesis(int c, Span<float> pcm)
    {
        var x = _spectrum[c];
        var v = _v[c];
        Span<float> s = stackalloc float[32];
        Span<float> a = stackalloc float[32];
        for (int t = 0; t < 18; t++)
        {
            for (int k = 0; k < 32; k++)
            {
                s[k] = x[k * 18 + t];
            }
            // a[j] = sum_k s[k] cos(j (2k + 1) pi / 64); V[i] = a(16 + i) by the symmetries a(32) = 0,
            // a(64 - j) = -a(j) and a(64 + j) = -a(j).
            for (int j = 0; j < 32; j++)
            {
                float sum = 0;
                int row = j * 32;
                for (int k = 0; k < 32; k++)
                {
                    sum += s[k] * Matrix[row + k];
                }
                a[j] = sum;
            }
            int off = _vOffset[c] = (_vOffset[c] - 64) & 1023;
            for (int i = 0; i < 64; i++)
            {
                int j = 16 + i;
                float value = j < 32 ? a[j] : j == 32 ? 0f : j < 64 ? -a[64 - j] : -a[j - 64];
                v[(off + i) & 1023] = value;
            }
            for (int j = 0; j < 32; j++)
            {
                float sum = 0;
                for (int i = 0; i < 8; i++)
                {
                    sum += v[(off + i * 128 + j) & 1023] * SynthesisWindow[i * 64 + j];
                    sum += v[(off + i * 128 + 96 + j) & 1023] * SynthesisWindow[i * 64 + 32 + j];
                }
                pcm[t * 32 + j] = sum;
            }
        }
    }

    /// <summary>Reads bits most significant first.</summary>
    private sealed class BitReader(byte[] data, int position, int limit = int.MaxValue)
    {
        public int Position = position;
        public readonly int Limit = Math.Min(limit, data.Length * 8);

        public int Read(int n)
        {
            int v = 0;
            for (int i = 0; i < n; i++)
            {
                int p = Position++;
                int bit = p < Limit ? data[p >> 3] >> (7 - (p & 7)) & 1 : 0;
                v = v << 1 | bit;
            }
            return v;
        }

        public void Skip(int n) => Position += n;
    }
}
