namespace Amql.Inference.Audio;

/// <summary>
/// A streaming FLAC encoder for mono 16-bit audio: the header first (its total length unknown), then
/// frames as samples come. Each block is coded with a second-order fixed predictor and one Rice
/// partition, or verbatim when that is shorter.
/// </summary>
public sealed class FlacWriter(int sampleRate, int blockSize = 4096)
{
    private readonly List<short> _pending = [];
    private long _frame;

    /// <summary>"fLaC" and a STREAMINFO block that leaves the total length and checksum unknown.</summary>
    public byte[] Header()
    {
        var bits = new BitWriter();
        foreach (char c in "fLaC")
        {
            bits.Write((uint)c, 8);
        }
        bits.Write(1, 1);            // last metadata block
        bits.Write(0, 7);            // STREAMINFO
        bits.Write(34, 24);
        bits.Write((uint)blockSize, 16);
        bits.Write((uint)blockSize, 16);
        bits.Write(0, 24);           // frame sizes unknown
        bits.Write(0, 24);
        bits.Write((uint)sampleRate, 20);
        bits.Write(0, 3);            // one channel
        bits.Write(15, 5);           // 16 bits
        bits.Write(0, 4);            // total samples unknown (36 bits)
        bits.Write(0, 32);
        for (int i = 0; i < 16; i++)
        {
            bits.Write(0, 8);        // no MD5
        }
        return bits.ToArray();
    }

    /// <summary>The frames these samples complete.</summary>
    public byte[] Write(ReadOnlySpan<float> samples)
    {
        foreach (float s in samples)
        {
            _pending.Add((short)MathF.Round(Math.Clamp(s, -1f, 1f) * 32767f));
        }
        using var output = new MemoryStream();
        while (_pending.Count >= blockSize)
        {
            output.Write(Frame(_pending.GetRange(0, blockSize).ToArray()));
            _pending.RemoveRange(0, blockSize);
        }
        return output.ToArray();
    }

    /// <summary>The last, shorter frame.</summary>
    public byte[] Finish()
    {
        if (_pending.Count == 0)
        {
            return [];
        }
        var last = Frame(_pending.ToArray());
        _pending.Clear();
        return last;
    }

    /// <summary>A whole file.</summary>
    public static byte[] Encode(ReadOnlySpan<float> samples, int sampleRate)
    {
        var writer = new FlacWriter(sampleRate);
        return [.. writer.Header(), .. writer.Write(samples), .. writer.Finish()];
    }

    private byte[] Frame(short[] x)
    {
        var bits = new BitWriter();
        bits.Write(0xFFF8, 16);              // sync, fixed block size
        bits.Write(0b0111, 4);               // block size - 1 in 16 bits after the number
        bits.Write(0, 4);                    // rate from STREAMINFO
        bits.Write(0, 4);                    // mono
        bits.Write(0b100, 3);                // 16 bits
        bits.Write(0, 1);
        WriteUtf8Number(bits, _frame++);
        bits.Write((uint)(x.Length - 1), 16);
        bits.Write(Crc8(bits.ToArray()), 8);

        const int order = 2;
        if (x.Length > order && RiceCost(x, order, out int k) is long cost && cost < 16L * x.Length)
        {
            bits.Write(0, 1);
            bits.Write((uint)(0b001000 | order), 6);   // FIXED, order 2
            bits.Write(0, 1);
            for (int i = 0; i < order; i++)
            {
                bits.Write((uint)(ushort)x[i], 16);
            }
            bits.Write(0, 2);                // Rice, 4-bit parameters
            bits.Write(0, 4);                // one partition
            bits.Write((uint)k, 4);
            for (int i = order; i < x.Length; i++)
            {
                int r = x[i] - 2 * x[i - 1] + x[i - 2];
                uint u = (uint)((r << 1) ^ (r >> 31));
                uint q = u >> k;
                for (uint j = 0; j < q; j++)
                {
                    bits.Write(0, 1);
                }
                bits.Write(1, 1);
                if (k > 0)
                {
                    bits.Write(u & ((1u << k) - 1), k);
                }
            }
        }
        else
        {
            bits.Write(0, 1);
            bits.Write(0b000001, 6);         // VERBATIM
            bits.Write(0, 1);
            foreach (short s in x)
            {
                bits.Write((uint)(ushort)s, 16);
            }
        }
        bits.Align();
        var body = bits.ToArray();
        ushort crc = Crc16(body);
        return [.. body, (byte)(crc >> 8), (byte)crc];
    }

    private static long RiceCost(short[] x, int order, out int best)
    {
        long sum = 0;
        for (int i = order; i < x.Length; i++)
        {
            int r = x[i] - 2 * x[i - 1] + x[i - 2];
            sum += (uint)((r << 1) ^ (r >> 31));
        }
        long bestCost = long.MaxValue;
        best = 0;
        for (int k = 0; k <= 14; k++)
        {
            long cost = 0;
            for (int i = order; i < x.Length; i++)
            {
                int r = x[i] - 2 * x[i - 1] + x[i - 2];
                cost += ((uint)((r << 1) ^ (r >> 31)) >> k) + 1 + k;
            }
            if (cost < bestCost)
            {
                bestCost = cost;
                best = k;
            }
            if ((sum >> k) == 0)
            {
                break;
            }
        }
        return bestCost + 16L * order + 14;
    }

    private static void WriteUtf8Number(BitWriter bits, long n)
    {
        if (n < 0x80)
        {
            bits.Write((uint)n, 8);
            return;
        }
        int bytes = n < 0x800 ? 2 : n < 0x10000 ? 3 : n < 0x200000 ? 4 : n < 0x4000000 ? 5 : 6;
        uint lead = (uint)((0xFF00 >> bytes) & 0xFF);
        bits.Write(lead | (uint)(n >> (6 * (bytes - 1))), 8);
        for (int i = bytes - 2; i >= 0; i--)
        {
            bits.Write(0x80 | (uint)((n >> (6 * i)) & 0x3F), 8);
        }
    }

    private static uint Crc8(byte[] data)
    {
        uint crc = 0;
        foreach (byte b in data)
        {
            crc ^= b;
            for (int i = 0; i < 8; i++)
            {
                crc = (crc & 0x80) != 0 ? ((crc << 1) ^ 0x07) & 0xFF : (crc << 1) & 0xFF;
            }
        }
        return crc;
    }

    private static ushort Crc16(byte[] data)
    {
        uint crc = 0;
        foreach (byte b in data)
        {
            crc ^= (uint)b << 8;
            for (int i = 0; i < 8; i++)
            {
                crc = (crc & 0x8000) != 0 ? ((crc << 1) ^ 0x8005) & 0xFFFF : (crc << 1) & 0xFFFF;
            }
        }
        return (ushort)crc;
    }

    private sealed class BitWriter
    {
        private readonly List<byte> _bytes = [];
        private ulong _acc;
        private int _count;

        public void Write(uint value, int width)
        {
            for (int i = width - 1; i >= 0; i--)
            {
                _acc = (_acc << 1) | ((value >> i) & 1);
                if (++_count == 8)
                {
                    _bytes.Add((byte)_acc);
                    _acc = 0;
                    _count = 0;
                }
            }
        }

        public void Align()
        {
            while (_count != 0)
            {
                Write(0, 1);
            }
        }

        public byte[] ToArray()
        {
            if (_count != 0)
            {
                throw new InvalidOperationException("not on a byte boundary");
            }
            return [.. _bytes];
        }
    }
}
