namespace Amql.Inference.Audio.Opus;

/// <summary>
/// The range decoder of RFC 6716 section 4.1: symbols read from the front of a frame, raw bits
/// from its back. <see cref="Range"/> after a frame is the "final range" an encoder reports, which
/// tells whether a decode followed the encoder exactly.
/// </summary>
internal sealed class RangeDecoder
{
    private const int SymBits = 8;
    private const int CodeBits = 32;
    private const uint SymMax = (1u << SymBits) - 1;
    private const uint CodeTop = 1u << (CodeBits - 1);
    private const uint CodeBot = CodeTop >> SymBits;
    private const int CodeExtra = (CodeBits - 2) % SymBits + 1;
    private const int WindowSize = 32;
    public const int BitRes = 3;

    private byte[] _buf = [];
    private int _start;
    private int _storage;
    private int _endOffs;
    private uint _endWindow;
    private int _nendBits;
    private int _nbitsTotal;
    private int _offs;
    private uint _rng;
    private uint _val;
    private uint _ext;
    private int _rem;

    public uint Range => _rng;
    public int Storage => _storage;
    public bool Error { get; set; }

    public RangeDecoder() { }

    public RangeDecoder(byte[] buf, int start, int length) => Init(buf, start, length);

    public void Init(byte[] buf, int start, int length)
    {
        _buf = buf;
        _start = start;
        _storage = length;
        _endOffs = 0;
        _endWindow = 0;
        _nendBits = 0;
        _nbitsTotal = CodeBits + 1 - (CodeBits - CodeExtra) / SymBits * SymBits;
        _offs = 0;
        _rng = 1u << CodeExtra;
        _rem = ReadByte();
        _val = _rng - 1 - (uint)(_rem >> (SymBits - CodeExtra));
        Error = false;
        Normalize();
    }

    /// <summary>Shrinks the stream from the end (SILK and CELT share one frame in hybrid mode).</summary>
    public void SetStorage(int length) => _storage = length;

    private int ReadByte() => _offs < _storage ? _buf[_start + _offs++] : 0;

    private int ReadByteFromEnd() => _endOffs < _storage ? _buf[_start + _storage - ++_endOffs] : 0;

    private void Normalize()
    {
        while (_rng <= CodeBot)
        {
            _nbitsTotal += SymBits;
            _rng <<= SymBits;
            int sym = _rem;
            _rem = ReadByte();
            sym = (sym << SymBits | _rem) >> (SymBits - CodeExtra);
            _val = ((_val << SymBits) + (SymMax & ~(uint)sym)) & (CodeTop - 1);
        }
    }

    public uint Decode(uint ft)
    {
        _ext = _rng / ft;
        uint s = _val / _ext;
        return ft - Math.Min(s + 1, ft);
    }

    public uint DecodeBin(int bits)
    {
        _ext = _rng >> bits;
        uint s = _val / _ext;
        return (1u << bits) - Math.Min(s + 1, 1u << bits);
    }

    public void Update(uint fl, uint fh, uint ft)
    {
        uint s = _ext * (ft - fh);
        _val -= s;
        _rng = fl > 0 ? _ext * (fh - fl) : _rng - s;
        Normalize();
    }

    /// <summary>A bit whose chance of being one is 1/2^logp.</summary>
    public bool BitLogp(int logp)
    {
        uint r = _rng, d = _val, s = r >> logp;
        bool ret = d < s;
        if (!ret)
        {
            _val = d - s;
        }
        _rng = ret ? s : r - s;
        Normalize();
        return ret;
    }

    public int Icdf(ReadOnlySpan<byte> icdf, int ftb)
    {
        uint s = _rng, d = _val, r = s >> ftb, t;
        int ret = -1;
        do
        {
            t = s;
            s = r * icdf[++ret];
        }
        while (d < s);
        _val = d - s;
        _rng = t - s;
        Normalize();
        return ret;
    }

    public uint UInt(uint ft)
    {
        ft--;
        int ftb = ILog(ft);
        if (ftb > 8)
        {
            ftb -= 8;
            uint f = (ft >> ftb) + 1;
            uint s = Decode(f);
            Update(s, s + 1, f);
            uint t = s << ftb | Bits(ftb);
            if (t <= ft)
            {
                return t;
            }
            Error = true;
            return ft;
        }
        ft++;
        uint v = Decode(ft);
        Update(v, v + 1, ft);
        return v;
    }

    public uint Bits(int bits)
    {
        uint window = _endWindow;
        int available = _nendBits;
        if (available < bits)
        {
            do
            {
                window |= (uint)ReadByteFromEnd() << available;
                available += SymBits;
            }
            while (available <= WindowSize - SymBits);
        }
        uint ret = window & (uint)((1UL << bits) - 1);
        window = bits == 32 ? 0 : window >> bits;
        available -= bits;
        _endWindow = window;
        _nendBits = available;
        _nbitsTotal += bits;
        return ret;
    }

    /// <summary>Counts bits as used without reading them (CELT's silence flag claims the rest of a frame).</summary>
    public void AddBits(int bits) => _nbitsTotal += bits;

    /// <summary>Bits used so far, rounded up.</summary>
    public int Tell() => _nbitsTotal - ILog(_rng);

    /// <summary>Bits used so far in eighths.</summary>
    public int TellFrac() => RangeMath.TellFrac(_nbitsTotal, _rng);

    public static int ILog(uint v) => v == 0 ? 0 : 32 - System.Numerics.BitOperations.LeadingZeroCount(v);
}

internal static class RangeMath
{
    public static int TellFrac(int nbitsTotal, uint rng)
    {
        int nbits = nbitsTotal << RangeDecoder.BitRes;
        int l = RangeDecoder.ILog(rng);
        uint r = rng >> (l - 16);
        for (int i = RangeDecoder.BitRes; i-- > 0;)
        {
            r = r * r >> 15;
            int b = (int)(r >> 16);
            l = l << 1 | b;
            r >>= b;
        }
        return nbits - l;
    }
}

/// <summary>The range encoder that mirrors <see cref="RangeDecoder"/> (RFC 6716 section 5.1).</summary>
internal sealed class RangeEncoder
{
    private const int SymBits = 8;
    private const int CodeBits = 32;
    private const uint SymMax = (1u << SymBits) - 1;
    private const uint CodeTop = 1u << (CodeBits - 1);
    private const uint CodeBot = CodeTop >> SymBits;
    private const int CodeShift = CodeBits - SymBits - 1;
    private const int WindowSize = 32;

    private readonly byte[] _buf;
    private int _storage;
    private int _endOffs;
    private uint _endWindow;
    private int _nendBits;
    private int _nbitsTotal;
    private int _offs;
    private uint _rng;
    private uint _val;
    private uint _ext;
    private int _rem;

    public bool Error { get; private set; }
    public uint Range => _rng;
    public int Storage => _storage;

    public RangeEncoder(byte[] buf, int size)
    {
        _buf = buf;
        _storage = size;
        _nbitsTotal = CodeBits + 1;
        _rng = CodeTop;
        _rem = -1;
    }

    /// <summary>The bytes written from the front so far.</summary>
    public int RangeBytes => _offs;

    private void WriteByte(uint value)
    {
        if (_offs + _endOffs >= _storage)
        {
            Error = true;
            return;
        }
        _buf[_offs++] = (byte)value;
    }

    private void WriteByteAtEnd(uint value)
    {
        if (_offs + _endOffs >= _storage)
        {
            Error = true;
            return;
        }
        _buf[_storage - ++_endOffs] = (byte)value;
    }

    private void CarryOut(int c)
    {
        if (c != SymMax)
        {
            int carry = c >> SymBits;
            if (_rem >= 0)
            {
                WriteByte((uint)(_rem + carry));
            }
            if (_ext > 0)
            {
                uint sym = (uint)(SymMax + carry) & SymMax;
                do
                {
                    WriteByte(sym);
                }
                while (--_ext > 0);
            }
            _rem = c & (int)SymMax;
        }
        else
        {
            _ext++;
        }
    }

    private void Normalize()
    {
        while (_rng <= CodeBot)
        {
            CarryOut((int)(_val >> CodeShift));
            _val = (_val << SymBits) & (CodeTop - 1);
            _rng <<= SymBits;
            _nbitsTotal += SymBits;
        }
    }

    public void Encode(uint fl, uint fh, uint ft)
    {
        uint r = _rng / ft;
        if (fl > 0)
        {
            _val += _rng - r * (ft - fl);
            _rng = r * (fh - fl);
        }
        else
        {
            _rng -= r * (ft - fh);
        }
        Normalize();
    }

    public void EncodeBin(uint fl, uint fh, int bits)
    {
        uint r = _rng >> bits;
        if (fl > 0)
        {
            _val += _rng - r * ((1u << bits) - fl);
            _rng = r * (fh - fl);
        }
        else
        {
            _rng -= r * ((1u << bits) - fh);
        }
        Normalize();
    }

    public void BitLogp(bool val, int logp)
    {
        uint r = _rng, l = _val, s = r >> logp;
        r -= s;
        if (val)
        {
            _val = l + r;
        }
        _rng = val ? s : r;
        Normalize();
    }

    public void Icdf(int s, ReadOnlySpan<byte> icdf, int ftb)
    {
        uint r = _rng >> ftb;
        if (s > 0)
        {
            _val += _rng - r * icdf[s - 1];
            _rng = r * (uint)(icdf[s - 1] - icdf[s]);
        }
        else
        {
            _rng -= r * icdf[s];
        }
        Normalize();
    }

    public void UInt(uint fl, uint ft)
    {
        ft--;
        int ftb = RangeDecoder.ILog(ft);
        if (ftb > 8)
        {
            ftb -= 8;
            uint f = (ft >> ftb) + 1;
            uint l = fl >> ftb;
            Encode(l, l + 1, f);
            Bits(fl & ((1u << ftb) - 1), ftb);
        }
        else
        {
            Encode(fl, fl + 1, ft + 1);
        }
    }

    public void Bits(uint fl, int bits)
    {
        uint window = _endWindow;
        int used = _nendBits;
        if (used + bits > WindowSize)
        {
            do
            {
                WriteByteAtEnd(window & SymMax);
                window >>= SymBits;
                used -= SymBits;
            }
            while (used >= SymBits);
        }
        window |= fl << used;
        used += bits;
        _endWindow = window;
        _nendBits = used;
        _nbitsTotal += bits;
    }

    public void PatchInitialBits(uint val, int nbits)
    {
        int shift = SymBits - nbits;
        uint mask = ((1u << nbits) - 1) << shift;
        if (_offs > 0)
        {
            _buf[0] = (byte)((_buf[0] & ~mask) | val << shift);
        }
        else if (_rem >= 0)
        {
            _rem = (int)(((uint)_rem & ~mask) | val << shift);
        }
        else if (_rng <= CodeTop >> nbits)
        {
            _val = (_val & ~(mask << CodeShift)) | val << (CodeShift + shift);
        }
        else
        {
            Error = true;
        }
    }

    public void Shrink(int size)
    {
        Array.Copy(_buf, _storage - _endOffs, _buf, size - _endOffs, _endOffs);
        _storage = size;
    }

    public int Tell() => _nbitsTotal - RangeDecoder.ILog(_rng);

    public int TellFrac() => RangeMath.TellFrac(_nbitsTotal, _rng);

    public void Done()
    {
        int l = CodeBits - RangeDecoder.ILog(_rng);
        uint msk = (CodeTop - 1) >> l;
        uint end = (_val + msk) & ~msk;
        if ((end | msk) >= _val + _rng)
        {
            l++;
            msk >>= 1;
            end = (_val + msk) & ~msk;
        }
        while (l > 0)
        {
            CarryOut((int)(end >> CodeShift));
            end = (end << SymBits) & (CodeTop - 1);
            l -= SymBits;
        }
        if (_rem >= 0 || _ext > 0)
        {
            CarryOut(0);
        }
        uint window = _endWindow;
        int used = _nendBits;
        while (used >= SymBits)
        {
            WriteByteAtEnd(window & SymMax);
            window >>= SymBits;
            used -= SymBits;
        }
        if (!Error)
        {
            Array.Clear(_buf, _offs, _storage - _offs - _endOffs);
            if (used > 0)
            {
                if (_endOffs >= _storage)
                {
                    Error = true;
                }
                else
                {
                    l = -l;
                    if (_offs + _endOffs >= _storage && l < used)
                    {
                        window &= (1u << l) - 1;
                        Error = true;
                    }
                    _buf[_storage - _endOffs - 1] |= (byte)window;
                }
            }
        }
    }
}
