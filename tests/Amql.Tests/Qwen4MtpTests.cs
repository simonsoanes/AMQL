using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Qwen4's multi-stream MTP drafter on the device engine, held to the drafter
/// make_qwen4_exp_mtp_tiny.py assembles from transformers' own modules (wired as
/// SGLang and vLLM run it): the first draft's logits and, when the engine drafted
/// the same first token, the second's. The sequence is grown three ways between
/// checks (a first prompt, a later chunk, single steps), so the drafter's own
/// KV and index rows are filled by each of the engine's catch-up paths.
/// Skips without CUDA.
/// </summary>
[Collection("gpu")]
public class Qwen4MtpTests
{
    private const string Family = "qwen4_exp-mtp-tiny";

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private sealed record DraftGolden(int Prefix, int Token, float[] Draft1, float[] Draft2, int Argmax1, int Argmax2);

    private static List<DraftGolden> Drafts()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Zoo, Family, "golden.json")));
        static float[] Row(JsonElement e) => e.EnumerateArray().Select(v => v.GetSingle()).ToArray();
        return doc.RootElement.GetProperty("drafts").EnumerateArray().Select(d => new DraftGolden(
            d.GetProperty("prefix").GetInt32(), d.GetProperty("token").GetInt32(),
            Row(d.GetProperty("draft1")), Row(d.GetProperty("draft2")),
            d.GetProperty("argmax1").GetInt32(), d.GetProperty("argmax2").GetInt32())).ToList();
    }

    [Fact]
    public void Mtp_Drafts_Match_The_Reference_Drafter()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, Family), containerDir, Family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        var (ids, _) = ArchZooTests.Golden(Family);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        var engine = session.DeviceEngine()!;
        Assert.True(engine.HasDrafter, "the drafter was not loaded");
        engine.DraftVocab = int.MaxValue;   // every head row, as the golden has

        var seq = engine.NewSequence();
        int at = 0;
        foreach (var golden in Drafts())
        {
            // Bring the sequence to the golden's prefix: the first prompt, then a chunk, then single steps.
            if (at == 0)
            {
                engine.Prefill(seq, ids.AsSpan(0, golden.Prefix));
            }
            else if (golden.Prefix - at > 3)
            {
                engine.Prefill(seq, ids.AsSpan(at, golden.Prefix - at));
            }
            else
            {
                for (int i = at; i < golden.Prefix; i++)
                {
                    engine.Step(new[] { seq }, new[] { ids[i] });
                }
            }
            at = golden.Prefix;

            var first = engine.Draft(seq, golden.Token, 1);
            Assert.Single(first);
            AssertClose(engine.LastDraftLogits(), golden.Draft1, $"prefix {golden.Prefix}, draft 1");
            if (first[0] == golden.Argmax1)
            {
                var two = engine.Draft(seq, golden.Token, 2);
                Assert.Equal(2, two.Length);
                Assert.Equal(golden.Argmax1, two[0]);
                AssertClose(engine.LastDraftLogits(), golden.Draft2, $"prefix {golden.Prefix}, draft 2");
            }
        }
    }

    private static void AssertClose(float[] got, float[] want, string what)
    {
        Assert.Equal(want.Length, got.Length);
        double scale = want.Max(v => Math.Abs((double)v)), worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(got[i] - want[i]));
        }
        Assert.True(worst <= 1.5e-2 * Math.Max(1, scale), $"{what}: worst {worst:G4} against a largest logit of {scale:G4}");
    }
}
