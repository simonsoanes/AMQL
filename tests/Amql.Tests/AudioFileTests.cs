using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Amql.Inference.Audio;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The WAV and FLAC readers against <c>fixtures/audio</c> (made by <c>make_audio_fixtures.py</c>):
/// every sample must come out as the script says, bit for bit. The hand-made FLAC files there
/// hold what libFLAC never writes (variable blocks, escapes, Rice2, wasted bits, LPC of order 32)
/// and were checked with libFLAC's own decoder. Then the resampler against analytic sines.
/// </summary>
public class AudioFileTests(ITestOutputHelper output)
{
    private static string Dir => Path.Combine(AppContext.BaseDirectory, "fixtures", "audio");

    private static JsonElement Golden(string file) =>
        JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Dir, "golden.json"))).RootElement.GetProperty("files")
            .EnumerateArray().Single(e => e.GetProperty("file").GetString() == file);

    public static TheoryData<string> Files()
    {
        var data = new TheoryData<string>();
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Dir, "golden.json")));
        foreach (var e in doc.RootElement.GetProperty("files").EnumerateArray())
        {
            data.Add(e.GetProperty("file").GetString()!);
        }
        return data;
    }

    [Theory]
    [MemberData(nameof(Files))]
    public void Decodes_every_sample_as_the_script_wrote_it(string file)
    {
        var g = Golden(file);
        var clip = AudioFile.Read(File.ReadAllBytes(Path.Combine(Dir, file)));
        Assert.Equal(g.GetProperty("rate").GetInt32(), clip.SampleRate);
        Assert.Equal(g.GetProperty("channels").GetInt32(), clip.Channels);
        Assert.Equal(g.GetProperty("frames").GetInt32(), clip.Frames);
        var head = g.GetProperty("head").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        Assert.Equal(head, clip.Samples.Take(head.Length).ToArray());
        string hash = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(clip.Samples.AsSpan())));
        Assert.Equal(g.GetProperty("sha256").GetString(), hash);
    }

    [Fact]
    public void Mono_averages_the_channels()
    {
        var clip = AudioFile.Read(File.ReadAllBytes(Path.Combine(Dir, "pcm_s16_stereo_16000.wav")));
        var mono = clip.Mono();
        Assert.Equal(clip.Frames, mono.Length);
        for (int i = 0; i < mono.Length; i++)
        {
            Assert.Equal((clip.Samples[2 * i] + clip.Samples[2 * i + 1]) / 2, mono[i]);
        }
        var single = AudioFile.Read(File.ReadAllBytes(Path.Combine(Dir, "float64_mono_16000.wav")));
        Assert.Same(single.Samples, single.Mono());
    }

    [Fact]
    public void Three_channels_average_too()
    {
        var clip = AudioFile.Read(File.ReadAllBytes(Path.Combine(Dir, "ext_s24in32_3ch_96000.wav")));
        var mono = clip.Mono();
        Assert.Equal((clip.Samples[3] + clip.Samples[4] + clip.Samples[5]) / 3, mono[1], 6);
    }

    [Theory]
    [InlineData("sf_s16_stereo_44100.flac")]
    [InlineData("hand_variable_s16_stereo_44100.flac")]
    public void A_flac_cut_short_or_damaged_is_refused(string file)
    {
        var bytes = File.ReadAllBytes(Path.Combine(Dir, file));
        Assert.True(AudioFile.Read(bytes).Frames > 0);
        var e = Assert.Throws<AudioException>(() => AudioFile.Read(bytes[..(bytes.Length * 2 / 3)]));
        Assert.Contains("damaged", e.Message);
        var flipped = (byte[])bytes.Clone();
        flipped[bytes.Length / 2] ^= 0x10;
        e = Assert.Throws<AudioException>(() => AudioFile.Read(flipped));
        Assert.Contains("damaged", e.Message);
    }

    [Fact]
    public void A_wav_cut_short_gives_what_is_there()
    {
        var bytes = File.ReadAllBytes(Path.Combine(Dir, "pcm_s16_stereo_16000.wav"));
        var whole = AudioFile.Read(bytes);
        var cut = AudioFile.Read(bytes[..(bytes.Length - 401)]);
        Assert.Equal(whole.Frames - 101, cut.Frames);   // 401 bytes is 100 whole frames and part of one
        Assert.Equal(whole.Samples.AsSpan(0, cut.Samples.Length).ToArray(), cut.Samples);
    }

    [Theory]
    [InlineData(new byte[] { (byte)'I', (byte)'D', (byte)'3', 3, 0, 0, 0, 0, 0, 0, 0xFF, 0xFB, 0x90, 0x00 }, "MP3")]
    [InlineData(new byte[] { 0xFF, 0xFB, 0x90, 0x00, 0, 0, 0, 0 }, "MP3")]
    [InlineData(new byte[] { (byte)'f', (byte)'L', (byte)'a', (byte)'X' }, "this kind of file")]
    [InlineData(new byte[] { 0, 0, 0, 0x20, (byte)'f', (byte)'t', (byte)'y', (byte)'p', (byte)'M', (byte)'4', (byte)'A', (byte)' ' }, "M4A")]
    public void Other_kinds_of_audio_are_named(byte[] file, string kind)
    {
        var e = Assert.Throws<AudioException>(() => AudioFile.Read(file));
        Assert.Contains("WAV or FLAC", e.Message);
        Assert.Contains(kind, e.Message);
    }

    [Fact]
    public void Ogg_opus_is_named()
    {
        var file = "OggS"u8.ToArray().Concat(new byte[24]).Concat("OpusHead"u8.ToArray()).ToArray();
        Assert.Contains("Ogg Opus", Assert.Throws<AudioException>(() => AudioFile.Read(file)).Message);
    }

    [Fact]
    public void A_wav_of_another_coding_is_named()
    {
        var bytes = File.ReadAllBytes(Path.Combine(Dir, "pcm_s16_stereo_16000.wav"));
        bytes[20] = 7;   // the format tag: mu-law
        Assert.Contains("mu-law", Assert.Throws<AudioException>(() => AudioFile.Read(bytes)).Message);
    }

    [Fact]
    public void A_wav_claiming_too_many_channels_is_refused()
    {
        var bytes = File.ReadAllBytes(Path.Combine(Dir, "pcm_s16_stereo_16000.wav"));
        bytes[22] = 200;
        Assert.Throws<AudioException>(() => AudioFile.Read(bytes));
    }

    // ── the resampler ──

    private static float[] Sine(int n, int rate, double hz, double amplitude = 0.5, double phase = 0.3) =>
        Enumerable.Range(0, n).Select(i => (float)(amplitude * Math.Sin(2 * Math.PI * hz * i / rate + phase))).ToArray();

    [Theory]
    [InlineData(48000, 16000, 1000.0)]
    [InlineData(48000, 16000, 6500.0)]
    [InlineData(44100, 16000, 3000.0)]
    [InlineData(44100, 16000, 7000.0)]
    [InlineData(16000, 24000, 2500.0)]
    [InlineData(16000, 24000, 6900.0)]
    [InlineData(22050, 24000, 5000.0)]
    [InlineData(22050, 24000, 9500.0)]
    [InlineData(8000, 16000, 3300.0)]
    [InlineData(11025, 16000, 4000.0)]
    [InlineData(96000, 16000, 5000.0)]
    [InlineData(44100, 24000, 10000.0)]
    [InlineData(24000, 16000, 6000.0)]
    [InlineData(16000, 16001, 3000.0)]   // rates with no useful common divisor: the interpolated path
    public void A_sine_comes_through_clean(int from, int to, double hz)
    {
        int n = from / 2;
        var y = Resampler.Resample(Sine(n, from, hz), from, to);
        Assert.InRange(y.Length, Math.Round((double)n * to / from) - 1, Math.Round((double)n * to / from) + 1);
        var expected = Sine(y.Length, to, hz);
        double signal = 0, noise = 0;
        for (int k = 300; k < y.Length - 300; k++)
        {
            signal += (double)expected[k] * expected[k];
            noise += (double)(y[k] - expected[k]) * (y[k] - expected[k]);
        }
        double snr = 10 * Math.Log10(signal / noise);
        output.WriteLine($"{from} -> {to} at {hz} Hz: SNR {snr:F1} dB");
        Assert.True(snr > 70, $"SNR {snr:F1} dB");
    }

    [Theory]
    [InlineData(48000, 16000, 10000.0)]
    [InlineData(48000, 16000, 15000.0)]
    [InlineData(44100, 16000, 8800.0)]
    [InlineData(44100, 16000, 20000.0)]
    [InlineData(24000, 16000, 9000.0)]
    [InlineData(48000, 24000, 13000.0)]
    public void A_tone_above_the_new_nyquist_is_removed(int from, int to, double hz)
    {
        var x = Sine(from / 2, from, hz);
        var y = Resampler.Resample(x, from, to);
        double power = 0;
        for (int k = 300; k < y.Length - 300; k++)
        {
            power += (double)y[k] * y[k];
        }
        power /= y.Length - 600;
        double db = 10 * Math.Log10(power / 0.125);   // against the input's power, 0.5^2 / 2
        output.WriteLine($"{from} -> {to} at {hz} Hz: {db:F1} dB");
        Assert.True(db < -60, $"{db:F1} dB");
    }

    [Fact]
    public void The_same_rate_gives_a_copy_and_lengths_round()
    {
        var x = Sine(1000, 16000, 440);
        var y = Resampler.Resample(x, 16000, 16000);
        Assert.NotSame(x, y);
        Assert.Equal(x, y);
        foreach (var (from, to, n) in new[] { (48000, 16000, 1001), (44100, 16000, 12345), (16000, 24000, 7), (22050, 24000, 1), (8000, 16000, 0) })
        {
            Assert.InRange(Resampler.Resample(new float[n], from, to).Length, Math.Round((double)n * to / from) - 1, Math.Round((double)n * to / from) + 1);
        }
    }

    [Fact]
    public void A_minute_at_48k_resamples_quickly()
    {
        var x = Sine(60 * 48000, 48000, 440);
        Resampler.Resample(x[..48000], 48000, 16000);   // warm
        var clock = Stopwatch.StartNew();
        var y = Resampler.Resample(x, 48000, 16000);
        clock.Stop();
        output.WriteLine($"60 s 48k -> 16k: {clock.Elapsed.TotalMilliseconds:F0} ms");
        Assert.Equal(60 * 16000, y.Length);
        Assert.True(clock.Elapsed.TotalSeconds < 2, $"{clock.Elapsed.TotalSeconds:F2} s");
    }
}
