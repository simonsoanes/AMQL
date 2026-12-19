namespace Amql.Tests;

/// <summary>
/// The quality measure of RFC 6716's opus_compare (appendix A, src/opus_compare.c): a masked,
/// per-band spectral error between a reference decode and ours, both 16-bit PCM at 48 kHz. The
/// decode passes when <see cref="Result.Quality"/> is not below zero.
/// </summary>
internal static class OpusCompare
{
    public readonly record struct Result(double Error, double Quality)
    {
        public bool Passes => Quality >= 0;
    }

    private const int NBands = 21;
    private const int NFreqs = 240;
    private const int WinSize = 480;
    private const int WinStep = 120;
    private static readonly int[] Bands = [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 68, 80, 96, 120, 156, 200];

    /// <summary>
    /// <paramref name="reference"/> is stereo interleaved (as the .dec files are); with
    /// <paramref name="channels"/> 1 it is mixed to mono and <paramref name="decoded"/> is mono.
    /// </summary>
    public static Result Compare(short[] reference, short[] decoded, int channels)
    {
        int xlength = reference.Length / 2;
        var x = new float[xlength * channels];
        for (int i = 0; i < xlength; i++)
        {
            if (channels == 1)
            {
                x[i] = .5f * (reference[2 * i] + reference[2 * i + 1]);
            }
            else
            {
                x[2 * i] = reference[2 * i];
                x[2 * i + 1] = reference[2 * i + 1];
            }
        }
        int ylength = decoded.Length / channels;
        if (xlength != ylength)
        {
            throw new InvalidOperationException($"sample counts differ ({xlength} != {ylength})");
        }
        var y = Array.ConvertAll(decoded, s => (float)s);
        int nframes = (xlength - WinSize + WinStep) / WinStep;
        var xb = new float[nframes * NBands * channels];
        var bx = new float[nframes * NFreqs * channels];
        var by = new float[nframes * NFreqs * channels];
        BandEnergy(xb, bx, x, channels, nframes);
        BandEnergy(null, by, y, channels, nframes);
        for (int xi = 0; xi < nframes; xi++)
        {
            for (int bi = 1; bi < NBands; bi++)
            {
                for (int ci = 0; ci < channels; ci++)
                {
                    xb[(xi * NBands + bi) * channels + ci] += 0.1f * xb[(xi * NBands + bi - 1) * channels + ci];
                }
            }
            for (int bi = NBands - 1; bi-- > 0;)
            {
                for (int ci = 0; ci < channels; ci++)
                {
                    xb[(xi * NBands + bi) * channels + ci] += 0.03f * xb[(xi * NBands + bi + 1) * channels + ci];
                }
            }
            if (xi > 0)
            {
                for (int bi = 0; bi < NBands; bi++)
                {
                    for (int ci = 0; ci < channels; ci++)
                    {
                        xb[(xi * NBands + bi) * channels + ci] += 0.5f * xb[((xi - 1) * NBands + bi) * channels + ci];
                    }
                }
            }
            if (channels == 2)
            {
                for (int bi = 0; bi < NBands; bi++)
                {
                    float l = xb[(xi * NBands + bi) * 2], r = xb[(xi * NBands + bi) * 2 + 1];
                    xb[(xi * NBands + bi) * 2] += 0.01f * r;
                    xb[(xi * NBands + bi) * 2 + 1] += 0.01f * l;
                }
            }
            for (int bi = 0; bi < NBands; bi++)
            {
                for (int xj = Bands[bi]; xj < Bands[bi + 1]; xj++)
                {
                    for (int ci = 0; ci < channels; ci++)
                    {
                        bx[(xi * NFreqs + xj) * channels + ci] += 0.1f * xb[(xi * NBands + bi) * channels + ci];
                        by[(xi * NFreqs + xj) * channels + ci] += 0.1f * xb[(xi * NBands + bi) * channels + ci];
                    }
                }
            }
        }
        for (int bi = 0; bi < NBands; bi++)
        {
            for (int xj = Bands[bi]; xj < Bands[bi + 1]; xj++)
            {
                for (int ci = 0; ci < channels; ci++)
                {
                    float xtmp = bx[xj * channels + ci], ytmp = by[xj * channels + ci];
                    for (int xi = 1; xi < nframes; xi++)
                    {
                        float xtmp2 = bx[(xi * NFreqs + xj) * channels + ci], ytmp2 = by[(xi * NFreqs + xj) * channels + ci];
                        bx[(xi * NFreqs + xj) * channels + ci] += xtmp;
                        by[(xi * NFreqs + xj) * channels + ci] += ytmp;
                        xtmp = xtmp2;
                        ytmp = ytmp2;
                    }
                }
            }
        }
        int maxCompare = Bands[NBands];
        double err = 0;
        for (int xi = 0; xi < nframes; xi++)
        {
            double ef = 0;
            for (int bi = 0; bi < NBands; bi++)
            {
                double eb = 0;
                for (int xj = Bands[bi]; xj < Bands[bi + 1] && xj < maxCompare; xj++)
                {
                    for (int ci = 0; ci < channels; ci++)
                    {
                        float re = by[(xi * NFreqs + xj) * channels + ci] / bx[(xi * NFreqs + xj) * channels + ci];
                        float im = (float)(re - Math.Log(re) - 1);
                        if (xj >= 79 && xj <= 81)
                        {
                            im *= 0.1f;
                        }
                        if (xj == 80)
                        {
                            im *= 0.1f;
                        }
                        eb += im;
                    }
                }
                eb /= (Bands[bi + 1] - Bands[bi]) * channels;
                ef += eb * eb;
            }
            ef /= NBands;
            ef *= ef;
            err += ef * ef;
        }
        err = Math.Pow(err / nframes, 1.0 / 16);
        double q = 100 * (1 - 0.5 * Math.Log(1 + err) / Math.Log(1.13));
        return new Result(err, q);
    }

    private static void BandEnergy(float[]? output, float[] ps, float[] input, int channels, int nframes)
    {
        const int psSize = WinSize / 2;
        var window = new float[WinSize];
        var c = new float[WinSize];
        var s = new float[WinSize];
        const float pi = 3.14159265f;
        for (int j = 0; j < WinSize; j++)
        {
            window[j] = 0.5f - 0.5f * (float)Math.Cos(2 * pi / (WinSize - 1) * j);
            c[j] = (float)Math.Cos(2 * pi / WinSize * j);
            s[j] = (float)Math.Sin(2 * pi / WinSize * j);
        }
        var x = new float[channels * WinSize];
        Span<float> p = stackalloc float[2];
        for (int xi = 0; xi < nframes; xi++)
        {
            for (int ci = 0; ci < channels; ci++)
            {
                for (int k = 0; k < WinSize; k++)
                {
                    x[ci * WinSize + k] = window[k] * input[(xi * WinStep + k) * channels + ci];
                }
            }
            int xj = 0;
            for (int bi = 0; bi < NBands; bi++)
            {
                p.Clear();
                for (; xj < Bands[bi + 1]; xj++)
                {
                    for (int ci = 0; ci < channels; ci++)
                    {
                        float re = 0, im = 0;
                        int ti = 0;
                        for (int k = 0; k < WinSize; k++)
                        {
                            re += c[ti] * x[ci * WinSize + k];
                            im -= s[ti] * x[ci * WinSize + k];
                            ti += xj;
                            if (ti >= WinSize)
                            {
                                ti -= WinSize;
                            }
                        }
                        float v = re * re + im * im + 100000;
                        ps[(xi * psSize + xj) * channels + ci] = v;
                        p[ci] += v;
                    }
                }
                if (output != null)
                {
                    output[(xi * NBands + bi) * channels] = p[0] / (Bands[bi + 1] - Bands[bi]);
                    if (channels == 2)
                    {
                        output[(xi * NBands + bi) * channels + 1] = p[1] / (Bands[bi + 1] - Bands[bi]);
                    }
                }
            }
        }
    }
}
