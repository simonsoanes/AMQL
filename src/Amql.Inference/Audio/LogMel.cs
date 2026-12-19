using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Inference.Audio;

/// <summary>A clip's features, [<see cref="Bins"/> × <see cref="Frames"/>], bin by bin.
/// The first <see cref="ValidFrames"/> frames were heard; the rest pad to the frame multiple.</summary>
public sealed record LogMelFeatures(int Bins, int Frames, int ValidFrames, float[] Values);

/// <summary>The geometry of one clip under a spec: what the transform covers and what is returned.</summary>
public readonly record struct LogMelLayout(int Heard, int Length, int TotalFrames, int ValidFrames, int Frames, int MaxFrames)
{
    public static LogMelLayout Of(LogMelSpec s, int samples)
    {
        if (!s.Center)
        {
            // Uncentred: the signal with ReflectPad reflected onto each end, whole windows only.
            int span = samples + 2 * s.ReflectPad;
            int count = span < s.FftSize ? 0 : (span - s.FftSize) / s.Hop + 1;
            return new LogMelLayout(samples, samples, count, count, count, count);
        }
        int heard = Math.Max(samples, s.MinSamples);
        int length = Math.Max(heard, s.PadToSamples);
        int total = length / s.Hop + (s.DropLastFrame ? 0 : 1);
        int valid = (int)Math.Min((heard + (long)s.Hop - 1) / s.Hop, total);
        int frames = s.FrameMultiple > 0 ? (valid + s.FrameMultiple - 1) / s.FrameMultiple * s.FrameMultiple : valid;
        // Frames past the heard ones are silence once their window has passed the last sample; up to
        // there they are computed, since one of them may hold the clip's largest value.
        int reach = Math.Min(total, Math.Max(frames, (heard + s.FftSize / 2) / s.Hop + 1));
        return new LogMelLayout(heard, length, total, valid, frames, reach);
    }

    /// <summary>Frames of the transform that are silence throughout and are not computed.</summary>
    public bool HasSilentTail => TotalFrames > MaxFrames;
}

/// <summary>The log-mel front end on the CPU: the reference the CUDA one is checked against.</summary>
public static class LogMel
{
    public static double HzToMel(double hz, string scale)
    {
        if (scale == "htk")
        {
            return 2595.0 * Math.Log10(1.0 + hz / 700.0);
        }
        const double minLogHz = 1000.0, minLogMel = 15.0;
        double logStep = 27.0 / Math.Log(6.4);
        return hz >= minLogHz ? minLogMel + Math.Log(hz / minLogHz) * logStep : 3.0 * hz / 200.0;
    }

    public static double MelToHz(double mel, string scale)
    {
        if (scale == "htk")
        {
            return 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);
        }
        const double minLogHz = 1000.0, minLogMel = 15.0;
        double logStep = Math.Log(6.4) / 27.0;
        return mel >= minLogMel ? minLogHz * Math.Exp(logStep * (mel - minLogMel)) : 200.0 * mel / 3.0;
    }

    /// <summary>The triangular filters, [bins × (fft/2 + 1)], filter by filter.</summary>
    public static float[] Filters(LogMelSpec s)
    {
        int freqs = s.FftSize / 2 + 1, m = s.MelBins;
        double lo = HzToMel(s.FMin, s.MelScale), hi = HzToMel(s.FMax, s.MelScale);
        var edges = new double[m + 2];
        for (int i = 0; i < m + 2; i++)
        {
            edges[i] = MelToHz(lo + (hi - lo) * i / (m + 1), s.MelScale);
        }
        var result = new float[m * freqs];
        for (int b = 0; b < m; b++)
        {
            double scale = s.MelNorm == "slaney" ? 2.0 / (edges[b + 2] - edges[b]) : 1.0;
            for (int f = 0; f < freqs; f++)
            {
                double hz = (s.SampleRate / 2) * (double)f / (freqs - 1);
                double down = (hz - edges[b]) / (edges[b + 1] - edges[b]);
                double up = (edges[b + 2] - hz) / (edges[b + 2] - edges[b + 1]);
                result[b * freqs + f] = (float)(Math.Max(0.0, Math.Min(down, up)) * scale);
            }
        }
        return result;
    }

    public static float[] Window(LogMelSpec s)
    {
        int n = s.WindowLength;
        double period = s.Window == "hann_periodic" ? n : n - 1;
        var w = new float[n];
        for (int i = 0; i < n; i++)
        {
            w[i] = (float)(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / period));
        }
        return w;
    }

    /// <summary>The signal the transform reads at index i of the centred, reflected frame grid.</summary>
    public static float Sample(float[] clip, int length, int i)
    {
        if (i < 0)
        {
            i = -i;
        }
        if (i >= length)
        {
            i = 2 * (length - 1) - i;
        }
        return i < clip.Length ? clip[i] : 0f;
    }

    /// <summary>Features of a mono clip already at <see cref="LogMelSpec.SampleRate"/>.</summary>
    public static LogMelFeatures Compute(float[] clip, LogMelSpec s)
    {
        s.Check();
        var layout = LogMelLayout.Of(s, clip.Length);
        int n = s.FftSize, freqs = n / 2 + 1, bins = s.MelBins, half = n / 2;
        var window = Window(s);
        var filters = Filters(s);
        var cos = new float[freqs * n];
        var sin = new float[freqs * n];
        for (int k = 0; k < freqs; k++)
        {
            for (int j = 0; j < n; j++)
            {
                double a = 2.0 * Math.PI * ((long)k * j % n) / n;
                cos[k * n + j] = (float)Math.Cos(a);
                sin[k * n + j] = (float)Math.Sin(a);
            }
        }
        int computed = layout.MaxFrames;
        int start = s.Center ? half : s.ReflectPad;
        if (!s.Center && s.ReflectPad >= clip.Length && s.ReflectPad > 0)
        {
            throw new ArgumentException($"a clip of {clip.Length} samples is too short to reflect {s.ReflectPad} onto its ends");
        }
        double eps = s.SpectrumEps;
        var mel = new float[bins * computed];
        bool ln = s.Log == "ln";
        Parallel.For(0, computed, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Math.Min(4, Environment.ProcessorCount / 4)) }, f =>
        {
            var frame = new float[n];
            var spectrum = new double[freqs];
            for (int j = 0; j < n; j++)
            {
                frame[j] = window[j] * Sample(clip, layout.Length, f * s.Hop - start + j);
            }
            for (int k = 0; k < freqs; k++)
            {
                double re = 0, im = 0;
                int row = k * n;
                for (int j = 0; j < n; j++)
                {
                    re += frame[j] * cos[row + j];
                    im += frame[j] * sin[row + j];
                }
                double p = re * re + im * im + eps;
                spectrum[k] = s.Power == 2 ? p : Math.Sqrt(p);
            }
            for (int b = 0; b < bins; b++)
            {
                double v = 0;
                int row = b * freqs;
                for (int k = 0; k < freqs; k++)
                {
                    v += filters[row + k] * spectrum[k];
                }
                v = Math.Max(v, s.Floor);
                mel[b * computed + f] = (float)(ln ? Math.Log(v) : Math.Log10(v));
            }
        });
        float top = float.NegativeInfinity;
        foreach (float v in mel)
        {
            top = MathF.Max(top, v);
        }
        if (layout.HasSilentTail)
        {
            top = MathF.Max(top, (float)(ln ? Math.Log(s.Floor) : Math.Log10(s.Floor)));
        }
        float lowest = s.DynamicRange > 0 ? top - (float)s.DynamicRange : float.NegativeInfinity;
        float offset = (float)s.Offset, divisor = (float)s.Divisor;
        int frames = layout.Frames;
        var values = new float[bins * frames];
        for (int b = 0; b < bins; b++)
        {
            for (int f = 0; f < frames; f++)
            {
                values[b * frames + f] = f < layout.TotalFrames
                    ? (MathF.Max(mel[b * computed + f], lowest) + offset) / divisor
                    : 0f;
            }
        }
        return new LogMelFeatures(bins, frames, layout.ValidFrames, values);
    }
}
