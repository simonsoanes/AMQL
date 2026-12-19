using System.Buffers.Binary;

namespace Amql.Inference.Audio.Opus;

/// <summary>
/// A streaming Ogg Opus encoder (RFC 7845) for mono audio at 8, 12, 16, 24 or 48 kHz: the two
/// header pages first, then pages of packets as samples come, then the last page, which sets the
/// exact length. Audio is upsampled to 48 kHz and coded by our CELT encoder in 20 ms frames at a
/// constant bitrate, as CELT-only Opus packets of the bandwidth the input rate can carry.
/// </summary>
public sealed class OggOpusWriter
{
    private const int Frame = 960;
    private readonly int _sampleRate;
    private readonly int _factor;
    private readonly int _packetBytes;
    private readonly int _packetsPerPage;
    private readonly byte _toc;
    private readonly CeltEncoder _celt;
    private readonly Upsampler _up;
    private readonly List<float> _pending = [];
    private readonly List<byte[]> _packets = [];
    private readonly uint _serial;
    private int _sequence;
    private long _granule;
    private long _inputSamples;

    /// <param name="sampleRate">The input rate: 8000, 12000, 16000, 24000 or 48000.</param>
    /// <param name="bitrate">Bits a second, 6 to 510 kbps; packets are all the same size.</param>
    /// <param name="packetsPerPage">20 ms packets gathered into a page before it is sent.</param>
    /// <param name="serial">The Ogg stream's serial number (random when not given).</param>
    public OggOpusWriter(int sampleRate, int bitrate = 32000, int packetsPerPage = 5, uint? serial = null)
    {
        if (sampleRate is not (8000 or 12000 or 16000 or 24000 or 48000))
        {
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Opus takes 8, 12, 16, 24 or 48 kHz");
        }
        _sampleRate = sampleRate;
        _factor = 48000 / sampleRate;
        _packetBytes = Math.Clamp(bitrate / (8 * 50), 8, 1275);
        _packetsPerPage = Math.Clamp(packetsPerPage, 1, 255);
        // CELT-only, 20 ms, mono, one frame: configs 19 (NB), 23 (WB), 27 (SWB), 31 (FB).
        (int config, int endBand) = sampleRate switch
        {
            8000 => (19, 13),
            12000 or 16000 => (23, 17),
            24000 => (27, 19),
            _ => (31, 21),
        };
        _toc = (byte)(config << 3);
        _celt = new CeltEncoder(1) { EndBand = endBand };
        _up = new Upsampler(_factor);
        _serial = serial ?? (uint)Random.Shared.Next();
        PreSkip = _up.Delay + _celt.Delay;
    }

    /// <summary>Samples at 48 kHz a decoder drops from the start (the resampler and codec delay).</summary>
    public int PreSkip { get; }

    /// <summary>The OpusHead and OpusTags pages.</summary>
    public byte[] Header()
    {
        var head = new byte[19];
        "OpusHead"u8.CopyTo(head);
        head[8] = 1;
        head[9] = 1;
        BinaryPrimitives.WriteUInt16LittleEndian(head.AsSpan(10), (ushort)PreSkip);
        BinaryPrimitives.WriteUInt32LittleEndian(head.AsSpan(12), (uint)_sampleRate);
        var vendor = "AMQL"u8;
        var tags = new byte[8 + 4 + vendor.Length + 4];
        "OpusTags"u8.CopyTo(tags);
        BinaryPrimitives.WriteUInt32LittleEndian(tags.AsSpan(8), (uint)vendor.Length);
        vendor.CopyTo(tags.AsSpan(12));
        return [.. Page([head], 0, 2), .. Page([tags], 0, 0)];
    }

    /// <summary>The pages these samples (in [-1, 1]) complete.</summary>
    public byte[] Write(ReadOnlySpan<float> samples)
    {
        _inputSamples += samples.Length;
        _up.Process(samples, _pending);
        EncodeFrames();
        using var output = new MemoryStream();
        while (_packets.Count >= _packetsPerPage)
        {
            output.Write(FlushPage(_packetsPerPage, false));
        }
        return output.ToArray();
    }

    /// <summary>The last page: the rest of the audio and the delay flushed, its length exact.</summary>
    public byte[] Finish()
    {
        _up.Flush(_pending);
        long needed = PreSkip + _inputSamples * _factor;
        while (_granule + _packets.Count * (long)Frame + _pending.Count < needed)
        {
            _pending.Add(0);
        }
        while (_pending.Count % Frame != 0)
        {
            _pending.Add(0);
        }
        EncodeFrames();
        using var output = new MemoryStream();
        while (_packets.Count > _packetsPerPage)
        {
            output.Write(FlushPage(_packetsPerPage, false));
        }
        output.Write(FlushPage(_packets.Count, true, needed));
        return output.ToArray();
    }

    /// <summary>A whole file.</summary>
    public static byte[] Encode(ReadOnlySpan<float> samples, int sampleRate, int bitrate = 32000)
    {
        var writer = new OggOpusWriter(sampleRate, bitrate);
        return [.. writer.Header(), .. writer.Write(samples), .. writer.Finish()];
    }

    private void EncodeFrames()
    {
        int at = 0;
        var frame = new float[Frame];
        while (_pending.Count - at >= Frame)
        {
            _pending.CopyTo(at, frame, 0, Frame);
            at += Frame;
            var packet = new byte[_packetBytes];
            packet[0] = _toc;
            _celt.Encode(frame, Frame, packet, 1, _packetBytes - 1);
            _packets.Add(packet);
        }
        _pending.RemoveRange(0, at);
    }

    private byte[] FlushPage(int count, bool last, long endGranule = -1)
    {
        var packets = _packets.GetRange(0, count);
        _packets.RemoveRange(0, count);
        _granule += count * (long)Frame;
        return Page(packets, last ? endGranule : _granule, last ? 4 : 0);
    }

    private byte[] Page(List<byte[]> packets, long granule, int flags)
    {
        var lacing = new List<byte>();
        int body = 0;
        foreach (var p in packets)
        {
            int n = p.Length;
            while (n >= 255)
            {
                lacing.Add(255);
                n -= 255;
            }
            lacing.Add((byte)n);
            body += p.Length;
        }
        if (lacing.Count > 255)
        {
            throw new InvalidOperationException("too many packets for one Ogg page");
        }
        var page = new byte[27 + lacing.Count + body];
        "OggS"u8.CopyTo(page);
        page[5] = (byte)flags;
        BinaryPrimitives.WriteInt64LittleEndian(page.AsSpan(6), granule);
        BinaryPrimitives.WriteUInt32LittleEndian(page.AsSpan(14), _serial);
        BinaryPrimitives.WriteUInt32LittleEndian(page.AsSpan(18), (uint)_sequence++);
        page[26] = (byte)lacing.Count;
        lacing.CopyTo(page, 27);
        int at = 27 + lacing.Count;
        foreach (var p in packets)
        {
            p.CopyTo(page, at);
            at += p.Length;
        }
        BinaryPrimitives.WriteUInt32LittleEndian(page.AsSpan(22), Ogg.Crc(page));
        return page;
    }

    /// <summary>
    /// Integer-ratio upsampling with a Kaiser-windowed sinc that passes up to 0.92 of the input's
    /// Nyquist frequency, streamed: each input sample gives <c>factor</c> outputs once the filter
    /// has seen enough of what follows it.
    /// </summary>
    private sealed class Upsampler
    {
        private const int Half = 24;   // input samples on each side of an output
        private readonly int _factor;
        private readonly float[][] _phases;
        private readonly List<float> _history = [];
        private bool _primed;

        public Upsampler(int factor)
        {
            _factor = factor;
            _phases = new float[factor][];
            if (factor == 1)
            {
                return;
            }
            double cutoff = 0.92 / factor;   // of the output Nyquist
            double beta = 8.6;
            double i0Beta = BesselI0(beta);
            for (int p = 0; p < factor; p++)
            {
                var taps = new float[2 * Half];
                for (int k = 0; k < 2 * Half; k++)
                {
                    // Tap k weighs the input k samples before the newest; the output lies p output
                    // samples after the input Half - 1 before the newest.
                    double t = (k - Half + 1) * factor + p;   // distance in output samples
                    double x = Math.PI * cutoff * t;
                    double sinc = t == 0 ? 1 : Math.Sin(x) / x;
                    double r = t / (Half * factor);
                    double w = Math.Abs(r) >= 1 ? 0 : BesselI0(beta * Math.Sqrt(1 - r * r)) / i0Beta;
                    taps[k] = (float)(cutoff * factor * sinc * w);
                }
                _phases[p] = taps;
            }
        }

        /// <summary>Output samples of delay.</summary>
        public int Delay => _factor == 1 ? 0 : (Half - 1) * _factor;

        public void Process(ReadOnlySpan<float> input, List<float> output)
        {
            if (_factor == 1)
            {
                foreach (float s in input)
                {
                    output.Add(s);
                }
                return;
            }
            if (!_primed)
            {
                for (int i = 0; i < 2 * Half - 1; i++)
                {
                    _history.Add(0);
                }
                _primed = true;
            }
            foreach (float s in input)
            {
                _history.Add(s);
                // The window ends at the newest sample: _history[^(2*Half)..].
                int start = _history.Count - 2 * Half;
                for (int p = 0; p < _factor; p++)
                {
                    var taps = _phases[p];
                    float acc = 0;
                    for (int k = 0; k < 2 * Half; k++)
                    {
                        acc += taps[k] * _history[start + 2 * Half - 1 - k];
                    }
                    output.Add(acc);
                }
                if (_history.Count > 4096)
                {
                    _history.RemoveRange(0, _history.Count - 2 * Half);
                }
            }
        }

        public void Flush(List<float> output)
        {
            if (_factor > 1)
            {
                Process(new float[Half], output);
            }
        }

        private static double BesselI0(double x)
        {
            double sum = 1, term = 1;
            for (int k = 1; k < 50; k++)
            {
                term *= x / (2 * k) * (x / (2 * k));
                sum += term;
            }
            return sum;
        }
    }
}
