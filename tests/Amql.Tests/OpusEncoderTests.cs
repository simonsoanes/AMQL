using System.Buffers.Binary;
using Amql.Inference.Audio;
using Amql.Inference.Audio.Opus;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Our CELT encoder and Ogg Opus writer. Every frame must leave the decoder in the encoder's final
/// range (the bitstream is read exactly as written), the decode must keep the speech (SNR at
/// constant bitrate), and the Ogg stream must give back exactly the samples put in, in time,
/// however the input was chunked. (libopus, through libsndfile, decodes the writer's files to the
/// same SNR; see docs/voice.md.)
/// </summary>
public class OpusEncoderTests(ITestOutputHelper output)
{
    private static string FixtureDir => Path.Combine(AppContext.BaseDirectory, "fixtures", "opus");

    private static float[] Speech48k() =>
        AudioFile.Read(File.ReadAllBytes(Path.Combine(FixtureDir, "speech_48000_mono.ref.flac"))).Mono();

    private static double Snr(ReadOnlySpan<float> want, ReadOnlySpan<float> got)
    {
        double signal = 0, error = 0;
        for (int i = 0; i < want.Length; i++)
        {
            signal += want[i] * (double)want[i];
            error += (got[i] - want[i]) * (double)(got[i] - want[i]);
        }
        return 10 * Math.Log10(signal / Math.Max(error, 1e-20));
    }

    [Theory]
    [InlineData(1, 80, 19, 12)]
    [InlineData(1, 80, 21, 12)]
    [InlineData(1, 160, 21, 18)]
    [InlineData(2, 160, 21, 10)]
    public void Celt_frames_decode_in_step_with_the_encoder(int channels, int bytes, int endBand, double minSnr)
    {
        var speech = Speech48k();
        const int frame = 960;
        int frames = speech.Length / frame;
        var input = new float[frames * frame * channels];
        for (int i = 0; i < frames * frame; i++)
        {
            for (int c = 0; c < channels; c++)
            {
                // The second channel: the speech 5 ms later and quieter, so the stereo coding has work.
                int j = i - c * 240;
                input[i * channels + c] = j >= 0 ? speech[j] * (c == 0 ? 1f : 0.6f) : 0;
            }
        }
        var encoder = new CeltEncoder(channels) { EndBand = endBand };
        var decoder = new CeltDecoder(channels) { EndBand = endBand, StreamChannels = channels };
        var packet = new byte[bytes];
        var decoded = new float[input.Length];
        for (int f = 0; f < frames; f++)
        {
            Assert.Equal(bytes, encoder.Encode(input.AsSpan(f * frame * channels, frame * channels), frame, packet, 0, bytes));
            Assert.Equal(frame, decoder.Decode(packet, 0, bytes, decoded, f * frame * channels, frame, null));
            Assert.Equal(encoder.FinalRange, decoder.FinalRange);
        }
        int delay = encoder.Delay;
        var want = new float[(frames * frame - delay)];
        var got = new float[want.Length];
        for (int i = 0; i < want.Length; i++)
        {
            want[i] = input[i * channels];
            got[i] = decoded[(i + delay) * channels];
        }
        double snr = Snr(want, got);
        output.WriteLine($"{channels} ch, {bytes} bytes ({bytes * 8 * 50 / 1000} kbps), end band {endBand}: SNR {snr:F1} dB");
        Assert.True(snr >= minSnr, $"SNR {snr:F1} dB");
    }

    [Fact]
    public void Ogg_opus_round_trip_keeps_every_sample_in_time()
    {
        var speech = Resampler.Resample(Speech48k(), 48000, 24000);
        var file = OggOpusWriter.Encode(speech, 24000, 32000);
        output.WriteLine($"{speech.Length / 24000.0:F2} s in {file.Length} bytes");

        // OpusHead: one channel, pre-skip, the input rate; the last page ends the stream at the exact length.
        Assert.True(file.AsSpan(28, 8).SequenceEqual("OpusHead"u8));
        Assert.Equal(1, file[28 + 9]);
        int preSkip = BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(28 + 10));
        Assert.Equal(24000u, BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(28 + 12)));
        int last = file.AsSpan().LastIndexOf("OggS"u8);
        Assert.Equal(4, file[last + 5] & 4);
        Assert.Equal(preSkip + 2L * speech.Length, BinaryPrimitives.ReadInt64LittleEndian(file.AsSpan(last + 6)));

        var clip = AudioFile.Read(file);
        Assert.Equal(48000, clip.SampleRate);
        Assert.Equal(2 * speech.Length, clip.Frames);
        var back = Resampler.Resample(clip.Samples, 48000, 24000);
        double snr = Snr(speech, back);
        output.WriteLine($"SNR {snr:F1} dB at 32 kbps");
        Assert.True(snr >= 12, $"SNR {snr:F1} dB");
    }

    [Fact]
    public void Streamed_writes_give_the_same_file_as_one_write()
    {
        var speech = Resampler.Resample(Speech48k(), 48000, 16000);
        var whole = new OggOpusWriter(16000, 24000, serial: 7);
        byte[] expected = [.. whole.Header(), .. whole.Write(speech), .. whole.Finish()];
        var streamed = new OggOpusWriter(16000, 24000, serial: 7);
        using var file = new MemoryStream();
        file.Write(streamed.Header());
        var rng = new Random(3);
        for (int at = 0; at < speech.Length;)
        {
            int n = Math.Min(rng.Next(1, 700), speech.Length - at);
            file.Write(streamed.Write(speech.AsSpan(at, n)));
            at += n;
        }
        file.Write(streamed.Finish());
        Assert.Equal(expected, file.ToArray());
    }

    [Theory]
    [InlineData(8000)]
    [InlineData(12000)]
    [InlineData(48000)]
    public void Every_opus_rate_writes_and_reads_back(int rate)
    {
        var tone = new float[rate / 2];
        for (int i = 0; i < tone.Length; i++)
        {
            tone[i] = 0.4f * MathF.Sin(2 * MathF.PI * 500 * i / rate);
        }
        var clip = AudioFile.Read(OggOpusWriter.Encode(tone, rate));
        Assert.Equal(tone.Length * (48000 / rate), clip.Frames);
        var back = Resampler.Resample(clip.Samples, 48000, rate);
        double snr = Snr(tone.AsSpan(rate / 10), back.AsSpan(rate / 10, tone.Length - rate / 10));
        output.WriteLine($"{rate} Hz: SNR {snr:F1} dB");
        Assert.True(snr >= 15, $"SNR {snr:F1} dB");
    }
}
