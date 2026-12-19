using System.Numerics;
using System.Runtime.InteropServices;

namespace Amql.Inference.Audio;

/// <summary>
/// Changes a clip's sample rate with a band-limited filter: a Kaiser-windowed sinc, cut just
/// under the lower of the two Nyquist frequencies (flat to 88% of it, at least 100 dB down
/// from it on), applied in polyphase form. Where the two rates share a large divisor, as the
/// usual ones do, every output sample is taken at its exact position; otherwise between the
/// nearest two of 1,024 positions an input sample, linearly.
/// </summary>
public static class Resampler
{
    private const double Attenuation = 100;                 // dB, in the stopband
    private const double Passband = 0.88, Stopband = 1.0;   // of the lower Nyquist frequency
    private const int MaxPhases = 1024;

    public static float[] Resample(float[] mono, int fromRate, int toRate)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(fromRate, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(toRate, 1);
        if (fromRate == toRate)
        {
            return (float[])mono.Clone();
        }
        long outLength = ((long)mono.Length * toRate + fromRate / 2) / fromRate;
        if (outLength > Array.MaxLength)
        {
            throw new ArgumentException("the resampled clip would be too long");
        }
        int g = Gcd(fromRate, toRate), up = toRate / g;
        bool exact = up <= MaxPhases;
        int phases = exact ? up : MaxPhases;

        // The kernel in input samples: half-width `half`, cut at `cutoff` cycles an input sample.
        double low = Math.Min(fromRate, toRate);
        double cutoff = (Passband + Stopband) / 2 * (low / 2) / fromRate;
        double transition = (Stopband - Passband) * (low / 2) / fromRate;
        double beta = 0.1102 * (Attenuation - 8.7);
        double half = (Attenuation - 7.95) / (14.36 * transition) / 2;
        int reach = (int)Math.Ceiling(half), taps = 2 * reach;
        taps = (taps + Vector<float>.Count - 1) / Vector<float>.Count * Vector<float>.Count;

        // Phase p is the kernel for an output at input position q + p / phases, applied to
        // inputs q - reach + 1 .. q - reach + taps; each phase sums to one.
        int stored = exact ? phases : phases + 1;
        var kernel = new float[stored * taps];
        double i0Beta = BesselI0(beta);
        for (int p = 0; p < stored; p++)
        {
            double frac = (double)p / phases, sum = 0;
            var row = new double[taps];
            for (int j = 0; j < taps; j++)
            {
                double t = frac + reach - 1 - j;   // output position minus input position
                if (Math.Abs(t) >= half)
                {
                    continue;
                }
                double x = 2 * cutoff * t, r = t / half;
                double sinc = x == 0 ? 1 : Math.Sin(Math.PI * x) / (Math.PI * x);
                row[j] = 2 * cutoff * sinc * BesselI0(beta * Math.Sqrt(1 - r * r)) / i0Beta;
                sum += row[j];
            }
            for (int j = 0; j < taps; j++)
            {
                kernel[p * taps + j] = (float)(row[j] / sum);
            }
        }

        // The input with zeros either side, so every window is whole.
        var padded = new float[mono.Length + taps + 2];
        mono.CopyTo(padded, reach);
        var output = new float[outLength];
        for (long k = 0; k < outLength; k++)
        {
            long position = k * fromRate;
            long q = position / toRate, rest = position % toRate;
            var window = padded.AsSpan((int)(q + 1), taps);
            if (exact)
            {
                output[k] = Dot(window, kernel.AsSpan((int)(rest / g) * taps, taps));
                continue;
            }
            double where = (double)rest * phases / toRate;
            int p = (int)where;
            float a = (float)(where - p);
            float lower = Dot(window, kernel.AsSpan(p * taps, taps)), upper = Dot(window, kernel.AsSpan((p + 1) * taps, taps));
            output[k] = lower + a * (upper - lower);
        }
        return output;
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var va = MemoryMarshal.Cast<float, Vector<float>>(a);
        var vb = MemoryMarshal.Cast<float, Vector<float>>(b);
        Vector<float> sum = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++)
        {
            sum += va[i] * vb[i];
        }
        return Vector.Sum(sum);
    }

    private static int Gcd(int a, int b)
    {
        while (b != 0)
        {
            (a, b) = (b, a % b);
        }
        return a;
    }

    /// <summary>The modified Bessel function of the first kind, order zero, by its series.</summary>
    private static double BesselI0(double x)
    {
        double sum = 1, term = 1, half = x / 2;
        for (int k = 1; k < 200; k++)
        {
            term *= half / k * (half / k);
            sum += term;
            if (term < sum * 1e-17)
            {
                break;
            }
        }
        return sum;
    }
}
