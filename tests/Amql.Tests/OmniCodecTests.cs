using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// The omni layout's codec decoder imported from a tiny random checkpoint and run against the
/// reference (<c>fixtures/make_omni_code2wav_tiny.py</c>). Its program reuses the transformer,
/// ConvNeXt and SnakeBeta steps of the speech model's codec; what is new is one code table read
/// at per-codebook offsets and averaged, and transposed convolutions that trim both ends, so that
/// T frames give T × samples-per-frame less a fixed tail.
/// </summary>
public class OmniCodecTests
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "omni-code2wav-tiny");

    private sealed record Golden(int Frames, int[] Codes, float[] Pcm, int PrefixFrames, float[] PrefixPcm);

    private static Golden Read()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        var r = doc.RootElement;
        float[] F(string k) => r.GetProperty(k).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        return new Golden(r.GetProperty("frames").GetInt32(), r.GetProperty("codes").EnumerateArray().Select(v => v.GetInt32()).ToArray(),
            F("pcm"), r.GetProperty("prefix_frames").GetInt32(), F("prefix_pcm"));
    }

    internal static string Encode(TempDir dir)
    {
        var objects = new List<LogicalObject>();
        var components = new List<Component>();
        var reps = new List<RepresentationSpec>();
        using var inventory = HfInventory.Open(Fixture);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "config.json")));
        Assert.True(SpeechModulesImport.AddCodecDecoder(doc.RootElement, inventory, objects, components, reps, "model.safetensors"));
        string root = Path.Combine(dir.Path, "c");
        ContainerEncoder.Encode(root, new ContainerSpec
        {
            Model = "omni-code2wav-tiny",
            Family = "speech_modules",
            HiddenSize = 0,
            NumLayers = 0,
            SystemGraph = new SystemGraph { Schema = SystemGraph.CurrentSchema, Components = components, Objects = objects, Edges = [] },
            Representations = reps,
        });
        return root;
    }

    [Fact]
    public void Import_Writes_The_Program_From_Tensors_Config_And_Conventions()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        var codec = CodecDecoderPlan.Build(container, out string? why) ?? throw new Xunit.Sdk.XunitException(why);
        Assert.Equal(4, codec.Codebooks);
        Assert.Equal(24, codec.SamplesPerFrame);   // 2 × 2 × 2 × 3, from the config's two lists
        Assert.Equal(24000, codec.SampleRate);
        var steps = codec.Program.Flat().ToList();
        var lookup = Assert.Single(steps, s => s.Op == TowerStep.Ops.CodeEmbedding);
        Assert.Equal((0, 4, 16, true), (lookup.First, lookup.Count, lookup.Stride, lookup.Mean));
        Assert.Equal([(2, 0, 0), (2, 0, 0), (2, 2, 2), (3, 3, 3)],
            steps.Where(s => s.Op == TowerStep.Ops.ConvTranspose1d).Select(s => (s.Stride, s.Trim, s.TrimStart)));
        Assert.Equal(1, codec.Program.OutWidth);
        Assert.Equal(codec.Program.ToJson().GetRawText(), TowerProgram.FromJson(codec.Program.ToJson()).ToJson().GetRawText());
    }

    [Fact]
    public void Cpu_Decode_Matches_The_Reference()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = CodecDecoderPlan.Build(container, out _)!;
        var pcm = plan.Decode(store, golden.Codes, golden.Frames);
        Assert.Equal(golden.Pcm.Length, pcm.Length);
        Assert.True(TtsModulesTests.Worst(golden.Pcm, pcm) < 5e-6f, $"pcm {TtsModulesTests.Worst(golden.Pcm, pcm)}");
        var prefix = plan.Decode(store, golden.Codes[..(golden.PrefixFrames * 4)], golden.PrefixFrames);
        Assert.True(TtsModulesTests.Worst(golden.PrefixPcm, prefix) < 5e-6f, $"prefix {TtsModulesTests.Worst(golden.PrefixPcm, prefix)}");
    }

    [Fact]
    public void Streamed_Groups_Equal_The_Whole_Decode()
    {
        // A prefix's decode is the whole decode's first samples, short of a tail the next frame
        // completes; groups decoded with context reaching back over that tail join up exactly.
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = CodecDecoderPlan.Build(container, out _)!;
        var stream = new SpeechStream(new Context(new CpuSpeechCodec(plan, store), 8), firstGroup: 3, group: 5);
        var pcm = new List<float>();
        for (int f = 0; f < golden.Frames; f++)
        {
            pcm.AddRange(stream.Add(golden.Codes[(f * 4)..((f + 1) * 4)]));
        }
        pcm.AddRange(stream.Flush());
        Assert.Equal(golden.Pcm.Length, pcm.Count);
        Assert.True(TtsModulesTests.Worst(golden.Pcm, [.. pcm]) < 5e-6f, $"streamed {TtsModulesTests.Worst(golden.Pcm, [.. pcm])}");
    }

    [Fact]
    public void Cuda_Decode_And_Stream_Match_The_Reference()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = CodecDecoderPlan.Build(container, out _)!;
        using var codec = new GpuSpeechCodec(plan, null, store, leftContext: 8);
        var pcm = codec.Decode(golden.Codes, golden.Frames);
        Assert.Equal(golden.Pcm.Length, pcm.Length);
        Assert.True(TtsModulesTests.Worst(golden.Pcm, pcm) < 1e-4f, $"pcm {TtsModulesTests.Worst(golden.Pcm, pcm)}");
        var stream = new SpeechStream(codec, firstGroup: 3, group: 5);
        var streamed = new List<float>();
        for (int f = 0; f < golden.Frames; f++)
        {
            streamed.AddRange(stream.Add(golden.Codes[(f * 4)..((f + 1) * 4)]));
        }
        streamed.AddRange(stream.Flush());
        Assert.Equal(golden.Pcm.Length, streamed.Count);
        Assert.True(TtsModulesTests.Worst(golden.Pcm, [.. streamed]) < 1e-4f, $"streamed {TtsModulesTests.Worst(golden.Pcm, [.. streamed])}");
    }

    /// <summary>A codec with another left context.</summary>
    private sealed class Context(ISpeechCodec codec, int frames) : ISpeechCodec
    {
        public int SampleRate => codec.SampleRate;
        public int SamplesPerFrame => codec.SamplesPerFrame;
        public int Codebooks => codec.Codebooks;
        public int LeftContext => frames;
        public float[] Decode(int[] codes, int f) => codec.Decode(codes, f);
    }
}
