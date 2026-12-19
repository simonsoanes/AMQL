using System.Text.Json;
using Amql.Hf;
using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A speaker encoder and a codec decoder imported from tiny random checkpoints in the published
/// layout and run as the programs import writes, against the reference implementation
/// (<c>fixtures/make_tts_modules_tiny.py</c>).
/// </summary>
public class TtsModulesTests
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "tts-modules-tiny");

    internal sealed record Golden(int MelFrames, float[] Mel, float[] Embedding, int Frames, int Codebooks, int[] Codes,
        float[] Quantized, float[] Transformer, float[] Pcm, int ChunkFrames, int LeftContext, float[] PcmChunked);

    internal static Golden Read()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        var r = doc.RootElement;
        float[] F(string k) => r.GetProperty(k).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        int I(string k) => r.GetProperty(k).GetInt32();
        return new Golden(I("mel_frames"), F("mel"), F("embedding"), I("frames"), I("codebooks"),
            r.GetProperty("codes").EnumerateArray().Select(v => v.GetInt32()).ToArray(), F("quantized"), F("transformer"), F("pcm"),
            I("chunk_frames"), I("left_context"), F("pcm_chunked"));
    }

    internal static float[] Clip()
    {
        var bytes = File.ReadAllBytes(Path.Combine(Fixture, "clip.f32"));
        var samples = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, samples, 0, bytes.Length);
        return samples;
    }

    private static JsonElement Config(string dir)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "config.json")));
        return doc.RootElement.Clone();
    }

    /// <summary>A container holding the two modules alone, as the import writes them.</summary>
    internal static string Encode(TempDir dir)
    {
        var objects = new List<LogicalObject>();
        var components = new List<Component>();
        var reps = new List<RepresentationSpec>();
        string codecDir = Path.Combine(Fixture, "speech_tokenizer");
        using var main = HfInventory.Open(Fixture);
        using var codec = HfInventory.Open(codecDir);
        Assert.True(SpeechModulesImport.AddSpeakerEncoder(Config(Fixture), main, objects, components, reps));
        Assert.True(SpeechModulesImport.AddCodecDecoder(Config(codecDir), codec, objects, components, reps));
        string root = Path.Combine(dir.Path, "c");
        ContainerEncoder.Encode(root, new ContainerSpec
        {
            Model = "tts-modules-tiny",
            Family = "speech_modules",
            HiddenSize = 0,
            NumLayers = 0,
            SystemGraph = new SystemGraph { Schema = SystemGraph.CurrentSchema, Components = components, Objects = objects, Edges = [] },
            Representations = reps,
        });
        return root;
    }

    internal static float Worst(float[] a, float[] b)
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
    public void Import_Writes_Both_Programs_From_Tensors_Config_And_Conventions()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        var speaker = SpeakerEncoderPlan.Build(container, out string? why) ?? throw new Xunit.Sdk.XunitException(why);
        Assert.Equal(24, speaker.Width);
        Assert.Equal(128, speaker.Program.InWidth);
        Assert.False(speaker.FrontEnd.Center);
        Assert.Equal(384, speaker.FrontEnd.ReflectPad);
        var steps = speaker.Program.Flat().ToList();
        var splits = steps.Where(s => s.Op == TowerStep.Ops.ChainedSplitConv1d).ToList();
        Assert.Equal([2, 3, 4], splits.Select(s => s.Dilation));
        Assert.All(splits, s => Assert.Equal(8, s.Parts));
        Assert.Equal(["block1", "block2", "block3"], steps.First(s => s.Op == TowerStep.Ops.ConcatColumns).Names!);
        Assert.Equal(2, steps.Count(s => s.Op == TowerStep.Ops.PoolStats));

        var codec = CodecDecoderPlan.Build(container, out why) ?? throw new Xunit.Sdk.XunitException(why);
        Assert.Equal(4, codec.Codebooks);
        Assert.Equal(24, codec.SamplesPerFrame);
        Assert.Equal(24000, codec.SampleRate);
        Assert.Equal((300, 25), (codec.ChunkFrames, codec.LeftContext));
        Assert.Equal(1, codec.Program.OutWidth);
        var cs = codec.Program.Flat().ToList();
        Assert.Equal([(0, 1), (1, 3)], cs.Where(s => s.Op == TowerStep.Ops.CodebookSum).Select(s => (s.First, s.Count)));
        Assert.Equal([(2, 0), (2, 0), (2, 2), (3, 3)],
            cs.Where(s => s.Op == TowerStep.Ops.ConvTranspose1d).Select(s => (s.Stride, s.Trim)));
        var attention = cs.Where(s => s.Op == TowerStep.Ops.Attention).ToList();
        Assert.Equal(2, attention.Count);
        Assert.All(attention, a => Assert.True(a.Causal && a.Window == 5 && a.RopeTheta == 10000 && a.Heads == 2));
        Assert.Equal([1, 3, 9, 1, 3, 9],
            cs.Where(s => s.Op == TowerStep.Ops.Conv1d && s.Dilation > 0).Select(s => s.Dilation));
        Assert.Equal(32, cs.First(s => s.Op == TowerStep.Ops.Conv1d && s.Groups > 1).Groups);
        Assert.Equal(TowerStep.Ops.Clamp, cs[^1].Op);
        // The program round-trips through the container's JSON unchanged.
        Assert.Equal(codec.Program.ToJson().GetRawText(), TowerProgram.FromJson(codec.Program.ToJson()).ToJson().GetRawText());
    }

    [Fact]
    public void Speaker_Front_End_Matches_The_Reference_Mel()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        var plan = SpeakerEncoderPlan.Build(container, out _)!;
        var features = LogMel.Compute(Clip(), plan.FrontEnd);
        Assert.Equal(golden.MelFrames, features.Frames);
        float worst = Worst(golden.Mel, SpeakerEncoderPlan.Rows(features));
        Assert.True(worst < 1e-3f, $"mel {worst}");
    }

    [Fact]
    public void Cpu_Speaker_Embedding_Matches_The_Reference()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = SpeakerEncoderPlan.Build(container, out _)!;
        // From the reference's own mel rows, then from ours.
        var fromMel = new TowerCpu(plan.Program, store, SpeakerEncoderPlan.Tower).RunRows(golden.Mel, golden.MelFrames, 128, out int rows);
        Assert.Equal(1, rows);
        float scale = golden.Embedding.Max(MathF.Abs);
        Assert.True(Worst(golden.Embedding, fromMel) < 1e-4f * Math.Max(1f, scale), $"embedding from the reference mel {Worst(golden.Embedding, fromMel)}");
        var embedding = plan.Embed(store, Clip());
        Assert.True(Worst(golden.Embedding, embedding) < 2e-3f * Math.Max(1f, scale), $"embedding {Worst(golden.Embedding, embedding)}");
    }

    [Fact]
    public void Cpu_Codec_Decode_Matches_The_Reference()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = CodecDecoderPlan.Build(container, out _)!;
        var cpu = new TowerCpu(plan.Program, store, CodecDecoderPlan.Tower) { Keep = true };
        var input = golden.Codes.Select(c => (float)c).ToArray();
        var pcm = cpu.RunRows(input, golden.Frames, golden.Codebooks, out int rows);
        Assert.Equal(golden.Frames * 24, rows);
        var flat = plan.Program.Flat().ToList();
        int preConv = flat.FindIndex(s => s.Op == TowerStep.Ops.Conv1d && s.Tensor == "pre_conv.conv");
        Assert.True(Worst(golden.Quantized, cpu.Kept![preConv]) < 1e-4f, $"codebook sum {Worst(golden.Quantized, cpu.Kept[preConv])}");
        int firstUpsample = flat.FindIndex(s => s.Op == TowerStep.Ops.ConvTranspose1d);
        Assert.True(Worst(golden.Transformer, cpu.Kept[firstUpsample]) < 1e-4f, $"transformer {Worst(golden.Transformer, cpu.Kept[firstUpsample])}");
        Assert.True(Worst(golden.Pcm, pcm) < 5e-6f, $"pcm {Worst(golden.Pcm, pcm)}");
        Assert.True(Worst(golden.Pcm, plan.Decode(store, golden.Codes, golden.Frames)) < 5e-6f);
    }

    [Fact]
    public void Cpu_Chunked_Codec_Decode_Matches_The_Reference()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = CodecDecoderPlan.Build(container, out _)!;
        var pcm = plan.DecodeChunked(store, golden.Codes, golden.Frames, golden.ChunkFrames, golden.LeftContext);
        Assert.True(Worst(golden.PcmChunked, pcm) < 5e-6f, $"chunked pcm {Worst(golden.PcmChunked, pcm)}");
        // The chunks are seen: with one frame of context, a chunked decode is not the plain one.
        Assert.True(Worst(golden.Pcm, golden.PcmChunked) > 2e-5f);
    }
}
