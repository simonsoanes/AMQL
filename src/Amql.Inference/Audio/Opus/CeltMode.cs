namespace Amql.Inference.Audio.Opus;

/// <summary>
/// A CELT mode (OpusCustomMode): band layout, allocation table, window, MDCT and pulse cache. Opus uses
/// only the 48 kHz mode with 2.5 ms short blocks (<see cref="Standard"/>), frames of 120 &lt;&lt; LM samples.
/// </summary>
internal sealed class CeltMode
{
    /// <summary>Longest pitch period kept in the decoder history (MAX_PERIOD).</summary>
    public const int MaxPeriod = 1024;

    public int Fs { get; }
    public int Overlap { get; }
    public int NbEBands { get; }
    public int EffEBands { get; }
    /// <summary>Pre-emphasis: coef[0] is the filter, coef[1..3] the float build's extra terms.</summary>
    public float[] Preemph { get; }
    public short[] EBands { get; }
    public int MaxLM { get; }
    public int NbShortMdcts { get; }
    public int ShortMdctSize { get; }
    public int NbAllocVectors { get; }
    public byte[] AllocVectors { get; }
    public short[] LogN { get; }
    public float[] Window { get; }
    public CeltMdct Mdct { get; }
    public CeltPulseCache Cache { get; }

    private CeltMode()
    {
        Fs = 48000;
        Overlap = 120;
        NbEBands = 21;
        EffEBands = 21;
        Preemph = [0.85000610f, 0.0000000f, 1.0000000f, 1.0000000f];
        EBands = CeltTables.EBands5ms;
        MaxLM = 3;
        NbShortMdcts = 8;
        ShortMdctSize = 120;
        NbAllocVectors = 11;
        AllocVectors = CeltTables.BandAllocation;
        LogN = CeltTables.LogN400;
        Window = new float[Overlap];
        for (int i = 0; i < Overlap; i++)
        {
            double s = Math.Sin(.5 * Math.PI * (i + .5) / Overlap);
            Window[i] = (float)Math.Sin(.5 * Math.PI * s * s);
        }
        Mdct = new CeltMdct(2 * ShortMdctSize * NbShortMdcts, MaxLM);
        Cache = new CeltPulseCache(CeltTables.CacheIndex50, CeltTables.CacheBits50, CeltTables.CacheCaps50);
    }

    /// <summary>The 48 kHz, 960-sample mode that Opus uses.</summary>
    public static CeltMode Standard { get; } = new();
}

/// <summary>
/// Bits needed for each pulse count per band and LM (rate.c's PulseCache). <see cref="Index"/>[(LM+1)*nbEBands+band]
/// points into <see cref="Bits"/>, whose first entry there is the largest pulse count in the cache.
/// </summary>
internal sealed class CeltPulseCache(short[] index, byte[] bits, byte[] caps)
{
    public short[] Index { get; } = index;
    public byte[] Bits { get; } = bits;
    public byte[] Caps { get; } = caps;
}
