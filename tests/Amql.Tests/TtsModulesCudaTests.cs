using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// The speaker encoder and codec decoder of <see cref="TtsModulesTests"/> run on the device by the
/// engine's generic program executor, against the same reference goldens (skipped without a GPU).
/// </summary>
public class TtsModulesCudaTests
{
    private static GpuEngine? Engine(out Vindex3Container container, out OperandStore store, TempDir dir)
    {
        container = Vindex3Container.Open(TtsModulesTests.Encode(dir));
        store = container.CreateOperandStore();
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return null;
        }
        var engine = GpuEngine.ForSignalPrograms();
        engine?.UseSpeechModules(SpeakerEncoderPlan.Build(container, out _), CodecDecoderPlan.Build(container, out _), store);
        return engine;
    }

    [Fact]
    public void Cuda_Speaker_Front_End_And_Embedding_Match_The_Reference()
    {
        using var dir = new TempDir();
        using var engine = Engine(out var container, out var store, dir);
        using (container)
        using (store)
        {
            if (engine is null)
            {
                return;
            }
            var golden = TtsModulesTests.Read();
            var plan = SpeakerEncoderPlan.Build(container, out _)!;
            var features = engine.LogMel(TtsModulesTests.Clip(), plan.FrontEnd);
            Assert.Equal(golden.MelFrames, features.Frames);
            float mel = TtsModulesTests.Worst(golden.Mel, SpeakerEncoderPlan.Rows(features));
            Assert.True(mel < 1e-3f, $"mel {mel}");
            var embedding = engine.SpeakerEmbedding(TtsModulesTests.Clip());
            float scale = Math.Max(1f, golden.Embedding.Max(MathF.Abs));
            float worst = TtsModulesTests.Worst(golden.Embedding, embedding);
            Assert.True(worst < 2e-3f * scale, $"embedding {worst}");
            // And the device agrees with the host executor closely.
            float host = TtsModulesTests.Worst(plan.Embed(store, TtsModulesTests.Clip()), embedding);
            Assert.True(host < 1e-4f * scale, $"embedding vs host {host}");
        }
    }

    [Fact]
    public void Cuda_Codec_Decode_Matches_The_Reference()
    {
        using var dir = new TempDir();
        using var engine = Engine(out var container, out var store, dir);
        using (container)
        using (store)
        {
            if (engine is null)
            {
                return;
            }
            var golden = TtsModulesTests.Read();
            var pcm = engine.DecodeCodes(golden.Codes, golden.Frames);
            float worst = TtsModulesTests.Worst(golden.Pcm, pcm);
            Assert.True(worst < 2e-5f, $"pcm {worst}");
            var chunked = engine.DecodeCodesChunked(golden.Codes, golden.Frames, golden.ChunkFrames, golden.LeftContext);
            float chunkWorst = TtsModulesTests.Worst(golden.PcmChunked, chunked);
            Assert.True(chunkWorst < 2e-5f, $"chunked pcm {chunkWorst}");
        }
    }

    [Fact]
    public void Cuda_Small_Groups_With_Left_Context_Match_The_Host()
    {
        using var dir = new TempDir();
        using var engine = Engine(out var container, out var store, dir);
        using (container)
        using (store)
        {
            if (engine is null)
            {
                return;
            }
            var golden = TtsModulesTests.Read();
            var plan = CodecDecoderPlan.Build(container, out _)!;
            foreach (var (group, context) in new[] { (4, 25), (6, 3), (1, 2) })
            {
                var host = plan.DecodeChunked(store, golden.Codes, golden.Frames, group, context);
                var device = engine.DecodeCodesChunked(golden.Codes, golden.Frames, group, context);
                float worst = TtsModulesTests.Worst(host, device);
                Assert.True(worst < 2e-5f, $"groups of {group} with {context} frames of context: {worst}");
            }
        }
    }
}
