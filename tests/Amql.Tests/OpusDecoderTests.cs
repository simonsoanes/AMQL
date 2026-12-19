using System.Buffers.Binary;
using Amql.Inference.Audio;
using Amql.Inference.Audio.Opus;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The Opus decoder against the official test vectors of RFC 6716 as updated by RFC 8251 (when
/// they are on this machine): every packet's final range must equal the encoder's, and the decode
/// must pass opus_compare's quality rule in stereo and in mono, with and without the intensity
/// phase inversion. Then Ogg Opus files from libopus (through libsndfile, fixtures/opus) against
/// libsndfile's own decode of them.
/// </summary>
public class OpusDecoderTests(ITestOutputHelper output)
{
    private const string VectorDir = @"D:\Models\Voice\opus-testvectors\rfc8251\opus_newvectors";

    private static string FixtureDir => Path.Combine(AppContext.BaseDirectory, "fixtures", "opus");

    public static TheoryData<int, int, bool> Vectors()
    {
        var data = new TheoryData<int, int, bool>();
        for (int v = 1; v <= 12; v++)
        {
            data.Add(v, 2, false);
            data.Add(v, 1, true);
        }
        return data;
    }

    [Theory]
    [MemberData(nameof(Vectors))]
    public void Test_vector_decodes_to_the_reference(int vector, int channels, bool noPhaseInversion)
    {
        string bitPath = Path.Combine(VectorDir, $"testvector{vector:D2}.bit");
        if (!File.Exists(bitPath))
        {
            output.WriteLine($"skipped: no test vectors in {VectorDir}");
            return;
        }
        var bits = File.ReadAllBytes(bitPath);
        var decoder = new OpusDecoder(channels) { PhaseInversionDisabled = noPhaseInversion };
        var pcm = new float[OpusDecoder.MaxFrameSize * channels];
        var decoded = new List<short>();
        int at = 0, packets = 0, matched = 0;
        while (at + 8 <= bits.Length)
        {
            int length = BinaryPrimitives.ReadInt32BigEndian(bits.AsSpan(at));
            uint range = BinaryPrimitives.ReadUInt32BigEndian(bits.AsSpan(at + 4));
            at += 8;
            int n = decoder.Decode(bits, at, length, pcm, 0);
            at += length;
            packets++;
            matched += decoder.FinalRange == range ? 1 : 0;
            for (int i = 0; i < n * channels; i++)
            {
                decoded.Add((short)Math.Clamp(Math.Round(pcm[i] * 32768.0), -32768, 32767));
            }
        }
        var refBytes = File.ReadAllBytes(Path.Combine(VectorDir, $"testvector{vector:D2}{(noPhaseInversion ? "m" : "")}.dec"));
        var reference = new short[refBytes.Length / 2];
        Buffer.BlockCopy(refBytes, 0, reference, 0, refBytes.Length);
        var result = OpusCompare.Compare(reference, [.. decoded], channels);
        output.WriteLine($"testvector{vector:D2} {channels} ch: final range {matched}/{packets}, quality {result.Quality:F1} (error {result.Error:F5})");
        Assert.Equal(packets, matched);
        Assert.True(result.Passes, $"quality {result.Quality:F1}");
    }

    [Theory]
    [InlineData("speech_48000_mono", 60)]
    [InlineData("synth_48000_stereo", 60)]
    // libsndfile decodes this one at 16 kHz, straight from SILK's internal rate; ours goes through
    // SILK's 48 kHz resampler (bit-exact with the test vectors) and back down through ours, so the
    // phase of the top octave differs and the bound is looser.
    [InlineData("speech_16000_mono", 15)]
    public void Ogg_opus_from_libopus_matches_its_decode(string name, double minSnr)
    {
        var clip = AudioFile.Read(File.ReadAllBytes(Path.Combine(FixtureDir, name + ".opus")));
        var reference = AudioFile.Read(File.ReadAllBytes(Path.Combine(FixtureDir, name + ".ref.flac")));
        Assert.Equal(48000, clip.SampleRate);
        Assert.Equal(reference.Channels, clip.Channels);
        for (int c = 0; c < clip.Channels; c++)
        {
            var ours = Channel(clip, c);
            if (reference.SampleRate != clip.SampleRate)
            {
                ours = Resampler.Resample(ours, clip.SampleRate, reference.SampleRate);
            }
            var want = Channel(reference, c);
            Assert.Equal(want.Length, ours.Length);
            double signal = 0, error = 0;
            for (int i = 0; i < want.Length; i++)
            {
                signal += want[i] * (double)want[i];
                error += (ours[i] - want[i]) * (double)(ours[i] - want[i]);
            }
            double snr = 10 * Math.Log10(signal / Math.Max(error, 1e-20));
            output.WriteLine($"{name} channel {c}: {ours.Length} samples, SNR {snr:F1} dB against libopus");
            Assert.True(snr >= minSnr, $"SNR {snr:F1} dB");
        }
    }

    private static float[] Channel(AudioClip clip, int c)
    {
        var x = new float[clip.Frames];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = clip.Samples[i * clip.Channels + c];
        }
        return x;
    }

    [Fact]
    public void Packets_of_every_framing_code_parse()
    {
        Span<short> sizes = stackalloc short[48];
        // Code 1: two equal frames.
        Assert.Equal(2, OpusDecoder.Parse([0x01, 1, 2, 3, 4], sizes, out int payload));
        Assert.Equal((1, 2, 2), (payload, (int)sizes[0], (int)sizes[1]));
        // Code 2: the first length coded in two bytes (252 + 4 * 1 = 256).
        var two = new byte[3 + 256 + 5];
        two[0] = 0x02;
        two[1] = 252;
        two[2] = 1;
        Assert.Equal(2, OpusDecoder.Parse(two, sizes, out payload));
        Assert.Equal((3, 256, 5), (payload, (int)sizes[0], (int)sizes[1]));
        // Code 3, VBR with padding of 255 + 3 bytes (the 255 counts as 254 and chains).
        var three = new byte[1 + 1 + 2 + 2 + 2 + 3 + 4 + 257];
        three[0] = 0x03;
        three[1] = 0x80 | 0x40 | 3;
        three[2] = 255;
        three[3] = 3;
        three[4] = 2;
        three[5] = 3;
        Assert.Equal(3, OpusDecoder.Parse(three, sizes, out payload));
        Assert.Equal((6, 2, 3, 4), (payload, (int)sizes[0], (int)sizes[1], (int)sizes[2]));
        // Code 3 CBR whose bytes do not divide into the frames, and an odd code 1 packet, are invalid.
        Assert.Throws<OpusException>(() => OpusDecoder.Parse([0x03, 2, 1, 2, 3], new short[48], out _));
        Assert.Throws<OpusException>(() => OpusDecoder.Parse([0x01, 1, 2, 3], new short[48], out _));
    }

    [Theory]
    [InlineData("speech_48000_mono")]
    [InlineData("speech_16000_mono")]
    [InlineData("synth_48000_stereo")]
    public void Lost_packets_are_concealed_without_bursts(string name)
    {
        var file = File.ReadAllBytes(Path.Combine(FixtureDir, name + ".opus"));
        var packets = Ogg.Packets(file, "OpusHead"u8, out _);
        int channels = file[packets[0].Offset + 9];
        var decoder = new OpusDecoder(channels);
        var pcm = new float[OpusDecoder.MaxFrameSize * channels];
        // Nothing decoded yet: silence, no longer than the 2.5 ms the decoder assumes before a packet.
        Assert.Equal(120, decoder.Decode(null, 0, 0, pcm, 0, 960));
        Assert.All(pcm.AsSpan(0, 120 * channels).ToArray(), s => Assert.Equal(0f, s));
        float peak = 0, concealedPeak = 0;
        for (int i = 2; i < packets.Count; i++)
        {
            var p = packets[i];
            bool lose = i % 4 == 0;
            int n = lose
                ? decoder.Decode(null, 0, 0, pcm, 0, OpusDecoder.PacketSamples(file.AsSpan(p.Offset, p.Length)))
                : decoder.Decode(file, p.Offset, p.Length, pcm, 0);
            for (int k = 0; k < n * channels; k++)
            {
                Assert.True(float.IsFinite(pcm[k]));
                if (lose)
                {
                    concealedPeak = Math.Max(concealedPeak, Math.Abs(pcm[k]));
                }
                else
                {
                    peak = Math.Max(peak, Math.Abs(pcm[k]));
                }
            }
        }
        output.WriteLine($"{name}: peak {peak:F3}, concealed peak {concealedPeak:F3}");
        Assert.True(concealedPeak <= 1.5f * peak + 0.01f);
    }
}
