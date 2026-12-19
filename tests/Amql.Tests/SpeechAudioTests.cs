using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Amql.Server;

namespace Amql.Tests;

public class SpeechAudioTests
{
    [Fact]
    public void Flac_Written_In_Pieces_Reads_Back_Sample_For_Sample()
    {
        var random = new Random(3);
        var samples = Enumerable.Range(0, 10_000).Select(i => 0.5f * MathF.Sin(i * 0.031f) + 0.05f * (float)(random.NextDouble() - 0.5)).ToArray();
        samples[5000] = 1f;      // a spike
        Array.Fill(samples, 0f, 8000, 1000);
        var writer = new FlacWriter(24000);
        var bytes = new List<byte>(writer.Header());
        for (int at = 0; at < samples.Length; at += 1234)
        {
            bytes.AddRange(writer.Write(samples.AsSpan(at, Math.Min(1234, samples.Length - at))));
        }
        bytes.AddRange(writer.Finish());
        var clip = AudioFile.Read([.. bytes]);
        Assert.Equal(24000, clip.SampleRate);
        Assert.Equal(samples.Length, clip.Samples.Length);
        for (int i = 0; i < samples.Length; i++)
        {
            Assert.Equal(MathF.Round(Math.Clamp(samples[i], -1, 1) * 32767f) / 32768f, clip.Samples[i], 1e-6f);
        }
        Assert.True(bytes.Count < samples.Length * 2, "the predictor should compress a smooth signal");
    }

    [Fact]
    public void Text_Is_Cut_At_Sentence_Ends_Into_Parts()
    {
        Assert.Equal(["Hello there. How are you?"], SpeechSynthesizer.Sentences("Hello there. How are you?"));
        var parts = SpeechSynthesizer.Sentences(string.Join(" ", Enumerable.Repeat("This is a sentence of some length.", 30)), most: 100);
        Assert.True(parts.Count > 5);
        Assert.All(parts, p => Assert.True(p.Length <= 100));
        Assert.Equal(["No end mark"], SpeechSynthesizer.Sentences("No end mark"));
        Assert.Equal(["3.5 kilos. Done."], SpeechSynthesizer.Sentences("3.5 kilos. Done."));
    }

    private sealed class FakeCodec : ISpeechCodec
    {
        public int SampleRate => 100;
        public int SamplesPerFrame => 4;
        public int Codebooks => 2;
        public int LeftContext => 2;

        // A causal codec with memory: each sample depends on this frame and the one before.
        public float[] Decode(int[] codes, int frames)
        {
            var output = new float[frames * 4];
            for (int f = 0; f < frames; f++)
            {
                float previous = f == 0 ? 0 : codes[(f - 1) * 2];
                for (int s = 0; s < 4; s++)
                {
                    output[f * 4 + s] = codes[f * 2] + codes[f * 2 + 1] * 0.1f + previous * 0.01f + s;
                }
            }
            return output;
        }
    }

    [Fact]
    public void A_Stream_Of_Groups_Gives_The_Same_Samples_As_One_Decode()
    {
        var codec = new FakeCodec();
        var frames = Enumerable.Range(0, 17).Select(i => new[] { i + 1, 2 * i }).ToArray();
        var stream = new SpeechStream(codec, firstGroup: 2, group: 5);
        var pieces = new List<float[]>();
        foreach (var frame in frames)
        {
            pieces.Add(stream.Add(frame));
        }
        pieces.Add(stream.Flush());
        Assert.Equal(2 * 4, pieces[1].Length);     // the first group comes after two frames
        Assert.Equal(codec.Decode(frames.SelectMany(f => f).ToArray(), frames.Length), pieces.SelectMany(p => p).ToArray());
    }
}
