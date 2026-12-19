using System.Text.Json;
using Amql.Inference.Audio;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The MP3 decoder against <c>fixtures/mp3</c> (made by <c>make_mp3_fixtures.py</c>): files from LAME
/// and from the script's own bitstream writer, each with what mpg123 decodes from it. Every sample must
/// match to within one 16-bit step (decoders differ only by float rounding). Then damaged files, and
/// the encoder: alignment, quality for its bitrate, streaming, and that its output decodes.
/// </summary>
public class Mp3Tests(ITestOutputHelper output)
{
    private static string Dir => Path.Combine(AppContext.BaseDirectory, "fixtures", "mp3");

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
    public void Decodes_as_mpg123_does(string file)
    {
        var g = Golden(file);
        var clip = AudioFile.Read(File.ReadAllBytes(Path.Combine(Dir, file)));
        var reference = AudioFile.Read(File.ReadAllBytes(Path.Combine(Dir, g.GetProperty("reference").GetString()!)));
        Assert.Equal(g.GetProperty("rate").GetInt32(), clip.SampleRate);
        Assert.Equal(g.GetProperty("channels").GetInt32(), clip.Channels);
        Assert.Equal(g.GetProperty("frames").GetInt32(), clip.Frames);
        double worst = 0, signal = 0, noise = 0;
        for (int i = 0; i < clip.Samples.Length; i++)
        {
            // The reference is mpg123's output rounded to 16 bits (and clipped).
            float ours = Math.Clamp(clip.Samples[i], -1f, 32767f / 32768);
            double d = Math.Abs(ours - reference.Samples[i]);
            worst = Math.Max(worst, d);
            signal += (double)reference.Samples[i] * reference.Samples[i];
            noise += d * d;
        }
        output.WriteLine($"{file}: worst {worst * 32768:F3} steps, SNR {10 * Math.Log10(signal / noise):F1} dB");
        Assert.True(worst <= 0.51 / 32768, $"a sample differs by {worst * 32768:F2} 16-bit steps");
    }

    [Fact]
    public void Damage_in_the_middle_is_skipped()
    {
        var file = File.ReadAllBytes(Path.Combine(Dir, "mpeg1_44100_joint.mp3"));
        var clean = AudioFile.Read(file);
        var damaged = (byte[])file.Clone();
        var random = new Random(7);
        for (int i = 4000; i < 4600; i++)
        {
            damaged[i] = (byte)random.Next(256);
        }
        var clip = AudioFile.Read(damaged);
        Assert.Equal(clean.Channels, clip.Channels);
        Assert.InRange(clip.Frames, clean.Frames - 3 * 1152, clean.Frames);
        // What comes before the damage is untouched (the last frame before it may lose its reservoir).
        int before = 2 * 1152 * clean.Channels;
        Assert.Equal(clean.Samples.AsSpan(0, before).ToArray(), clip.Samples.AsSpan(0, before).ToArray());

        // Junk between frames is passed over.
        var junk = file[..3000].Concat(Enumerable.Repeat((byte)0xFF, 3)).Concat(new byte[100]).Concat(file[3000..]).ToArray();
        int frameStart = FrameStarts(file).Last(p => p <= 3000);
        var spliced = file[..frameStart].Concat(new byte[] { 0xFF, 0xFB, 0x00, 0x12, 0x34 }).Concat(new byte[57]).Concat(file[frameStart..]).ToArray();
        Assert.InRange(AudioFile.Read(spliced).Frames, clean.Frames - 2 * 1152, clean.Frames);
        Assert.InRange(AudioFile.Read(junk).Frames, clean.Frames - 3 * 1152, clean.Frames);
    }

    [Fact]
    public void A_cut_file_gives_what_it_holds()
    {
        var file = File.ReadAllBytes(Path.Combine(Dir, "mpeg2_24000_mono.mp3"));
        var clean = AudioFile.Read(file);
        var cut = AudioFile.Read(file[..(file.Length * 3 / 5)]);
        Assert.InRange(cut.Frames, clean.Frames / 3, clean.Frames - 1);
    }

    [Fact]
    public void What_is_not_mp3_is_named()
    {
        // An ID3 tag with nothing after it.
        byte[] tagOnly = [(byte)'I', (byte)'D', (byte)'3', 3, 0, 0, 0, 0, 0, 10, .. new byte[10], .. new byte[200]];
        Assert.Contains("ID3", Assert.Throws<AudioException>(() => AudioFile.Read(tagOnly)).Message);

        // MPEG-1 Layer II frames (128 kbit/s, 48 kHz: 384 bytes).
        var frame = new byte[384];
        frame[0] = 0xFF;
        frame[1] = 0xFD;
        frame[2] = 0x94;
        frame[3] = 0xC0;
        Assert.Contains("Layer II", Assert.Throws<AudioException>(() => AudioFile.Read([.. frame, .. frame, .. frame])).Message);

        // One frame header and nothing else.
        Assert.Contains("MP3", Assert.Throws<AudioException>(() => AudioFile.Read([0xFF, 0xFB, 0x90, 0x00, 0, 0, 0, 0])).Message);
    }

    private static List<int> FrameStarts(byte[] file)
    {
        var starts = new List<int>();
        int at = 0;
        while (at + 4 <= file.Length && file[at] == 0xFF)
        {
            int kbps = Mp3Tables.Bitrates[0][file[at + 2] >> 4];
            starts.Add(at);
            at += 144 * kbps * 1000 / 44100 + (file[at + 2] >> 1 & 1);
        }
        return starts;
    }

    // ── Encoder ───────────────────────────────────────────────────────────

    private static float[] Tone(int rate, double seconds, double hz = 1000, double amplitude = 0.5)
    {
        var x = new float[(int)(rate * seconds)];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)(amplitude * Math.Sin(2 * Math.PI * hz * i / rate));
        }
        return x;
    }

    /// <summary>Something like speech: a 120 Hz glottal pulse train through three formants that move,
    /// with gaps and a noisy (fricative) stretch.</summary>
    private static float[] SpeechLike(int rate, double seconds)
    {
        var x = new float[(int)(rate * seconds)];
        var random = new Random(3);
        double[] y1 = new double[3], y2 = new double[3];
        for (int i = 0; i < x.Length; i++)
        {
            double t = (double)i / rate;
            double phase = t * 120 % 1;
            double source = phase < 0.08 ? 1 - phase / 0.08 : 0;
            bool fricative = t % 1.0 is > 0.6 and < 0.8;
            if (fricative)
            {
                source = 0.3 * (random.NextDouble() - 0.5);
            }
            double gate = t % 0.5 < 0.42 ? 1 : 0;
            double sum = 0;
            double[] formants = [500 + 200 * Math.Sin(t * 3), 1500 + 400 * Math.Sin(t * 2), fricative ? 4500 : 2500];
            for (int f = 0; f < 3; f++)
            {
                double r = 0.97, w = 2 * Math.PI * formants[f] / rate;
                double v = source + 2 * r * Math.Cos(w) * y1[f] - r * r * y2[f];
                y2[f] = y1[f];
                y1[f] = v;
                sum += v * (1 - r) * 0.5;
            }
            x[i] = (float)(sum * gate);
        }
        return x;
    }

    private static double Snr(float[] reference, float[] decoded)
    {
        double s = 0, n = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double d = decoded[i] - reference[i];
            s += (double)reference[i] * reference[i];
            n += d * d;
        }
        return 10 * Math.Log10(s / Math.Max(n, 1e-30));
    }

    [Theory]
    [InlineData(24000, 64, 50)]
    [InlineData(22050, 64, 50)]
    [InlineData(16000, 64, 50)]
    [InlineData(44100, 128, 60)]
    [InlineData(48000, 128, 60)]
    [InlineData(32000, 96, 55)]
    [InlineData(8000, 32, 45)]
    [InlineData(12000, 32, 45)]
    public void Encodes_a_tone_that_decodes_in_place(int rate, int kbps, double minSnr)
    {
        var x = Tone(rate, 1.0);
        var mp3 = Mp3Encoder.Encode(x, rate, kbps);
        var clip = AudioFile.Read(mp3);
        Assert.Equal(rate, clip.SampleRate);
        Assert.Equal(1, clip.Channels);
        Assert.Equal(x.Length, clip.Frames);            // the Info frame's delay and padding trim it exactly
        double snr = Snr(x, clip.Samples);
        // Constant bitrate: every audio frame is the size the bitrate gives, the Info frame first.
        double expected = (x.Length + Mp3Encoder.Delay + 1152.0) / rate * kbps * 1000 / 8;
        output.WriteLine($"{rate} Hz, {kbps} kbit/s: SNR {snr:F1} dB, {mp3.Length} bytes");
        Assert.True(snr >= minSnr, $"SNR {snr:F1} dB");
        Assert.InRange(mp3.Length, expected * 0.9, expected * 1.15);
    }

    [Fact]
    public void An_impulse_comes_back_where_it_went_in()
    {
        var x = new float[24000];
        x[3000] = 0.5f;
        var clip = AudioFile.Read(Mp3Encoder.Encode(x, 24000, 64));
        int peak = 0;
        for (int i = 1; i < clip.Samples.Length; i++)
        {
            if (Math.Abs(clip.Samples[i]) > Math.Abs(clip.Samples[peak]))
            {
                peak = i;
            }
        }
        Assert.Equal(3000, peak);
    }

    [Fact]
    public void Speech_survives_at_64_kbits()
    {
        var x = SpeechLike(24000, 2.0);
        var clip = AudioFile.Read(Mp3Encoder.Encode(x, 24000));
        double snr = Snr(x, clip.Samples);
        output.WriteLine($"speech-like signal, 24 kHz at 64 kbit/s: SNR {snr:F1} dB");
        Assert.True(snr > 20, $"SNR {snr:F1} dB");
    }

    [Fact]
    public void Streaming_gives_the_frames_a_whole_encode_does()
    {
        var x = SpeechLike(24000, 1.3);
        var whole = Mp3Encoder.Encode(x, 24000);
        var encoder = new Mp3Encoder(24000);
        var header = encoder.Header();
        var stream = new List<byte>(header);
        var random = new Random(1);
        for (int at = 0; at < x.Length;)
        {
            int n = Math.Min(random.Next(1, 3000), x.Length - at);
            stream.AddRange(encoder.Write(x.AsSpan(at, n)));
            at += n;
        }
        stream.AddRange(encoder.Finish());
        Assert.Equal(192, header.Length);                    // an Info frame, the size of every frame at 64 kbit/s
        Assert.Equal(whole.AsSpan(header.Length).ToArray(), stream.Skip(header.Length).ToArray());

        // Without the length, the stream is played whole: the delay is there and nothing is trimmed.
        var clip = AudioFile.Read([.. stream]);
        Assert.Equal(encoder.Frames * 576, clip.Frames);
        var aligned = clip.Samples.AsSpan(Mp3Encoder.Delay, x.Length).ToArray();
        Assert.True(Snr(x, aligned) > 20);
    }

    [Fact]
    public void Frames_come_as_the_audio_does()
    {
        var encoder = new Mp3Encoder(24000);
        encoder.Header();
        var x = SpeechLike(24000, 1.0);
        int given = 0, bytes = 0;
        for (int at = 0; at < x.Length; at += 2400)
        {
            bytes += encoder.Write(x.AsSpan(at, 2400)).Length;
            given += 2400;
            if (given >= 3 * 576)
            {
                // At most a few frames wait for the reservoir.
                Assert.True(bytes >= (given / 576 - 4) * 192, $"{bytes} bytes after {given} samples");
            }
        }
    }

    [Fact]
    public void Rates_and_bitrates_mp3_lacks_are_refused()
    {
        Assert.False(Mp3Encoder.MakesRate(44000));
        Assert.True(Mp3Encoder.MakesRate(24000));
        Assert.Throws<ArgumentException>(() => new Mp3Encoder(44000));
        Assert.Throws<ArgumentException>(() => new Mp3Encoder(24000, 320));   // MPEG-2 stops at 160
        Assert.Throws<ArgumentException>(() => new Mp3Encoder(44100, 8));     // MPEG-1 starts at 32
        Assert.Equal(64, new Mp3Encoder(24000).Bitrate);
    }
}
