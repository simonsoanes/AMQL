using System.Text.Json;
using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>The log-mel front end against a reference feature extractor's output
/// (<c>fixtures/make_log_mel_golden.py</c>).</summary>
public class LogMelTests
{
    internal static string Dir => Path.Combine(AppContext.BaseDirectory, "fixtures", "log-mel");

    /// <summary>The front end the golden's extractor describes, as import writes it.</summary>
    internal static LogMelSpec Spec => new()
    {
        SampleRate = 16000, FftSize = 400, WindowLength = 400, Window = "hann_periodic", Hop = 160, MelBins = 128,
        MelScale = "slaney", MelNorm = "slaney", FMin = 0, FMax = 8000, Power = 2, Center = true, DropLastFrame = true,
        Log = "log10", Floor = 1e-10, DynamicRange = 8, Offset = 4, Divisor = 4, MinSamples = 8000,
        PadToSamples = 480000, FrameMultiple = 100,
    };

    internal sealed record Clip(string Name, float[] Samples, int Frames, int ValidFrames, float[] Mel);

    internal static IEnumerable<Clip> Clips()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "golden.json")));
        foreach (var c in doc.RootElement.GetProperty("clips").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            var pcm = File.ReadAllBytes(Path.Combine(Dir, name + ".pcm16"));
            var samples = new float[pcm.Length / 2];
            for (int i = 0; i < samples.Length; i++)
            {
                samples[i] = BitConverter.ToInt16(pcm, 2 * i) / 32768f;
            }
            var bytes = File.ReadAllBytes(Path.Combine(Dir, name + ".mel.f32"));
            var mel = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, mel, 0, bytes.Length);
            yield return new Clip(name, samples, c.GetProperty("frames").GetInt32(), c.GetProperty("valid_frames").GetInt32(), mel);
        }
    }

    internal static float WorstDifference(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]));
        }
        return worst;
    }

    [Fact]
    public void Cpu_Features_Match_The_Reference_Extractor()
    {
        int seen = 0;
        foreach (var clip in Clips())
        {
            var f = LogMel.Compute(clip.Samples, Spec);
            Assert.Equal(128, f.Bins);
            Assert.Equal(clip.Frames, f.Frames);
            Assert.Equal(clip.ValidFrames, f.ValidFrames);
            // The reference is float32 torch.stft; values are on a log10 scale divided by 4.
            Assert.True(WorstDifference(clip.Mel, f.Values) < 2e-4f, $"{clip.Name}: {WorstDifference(clip.Mel, f.Values)}");
            seen++;
        }
        Assert.Equal(4, seen);
    }

    [Fact]
    public void Spec_Round_Trips_As_Json()
    {
        var back = LogMelSpec.FromJson(Spec.ToJson());
        Assert.Equal(Spec.ToJson().GetRawText(), back.ToJson().GetRawText());
        Assert.Contains("\"fft_size\":400", Spec.ToJson().GetRawText());
    }

    [Fact]
    public void Filters_Follow_The_Slaney_Scale()
    {
        // 1 kHz is where the scale turns from linear to logarithmic.
        Assert.Equal(15.0, LogMel.HzToMel(1000, "slaney"), 9);
        Assert.Equal(1000.0, LogMel.MelToHz(15.0, "slaney"), 9);
        Assert.Equal(4000.0, LogMel.MelToHz(LogMel.HzToMel(4000, "htk"), "htk"), 6);
        var filters = LogMel.Filters(Spec);
        Assert.Equal(128 * 201, filters.Length);
        Assert.All(filters, v => Assert.True(v >= 0));
    }
}
