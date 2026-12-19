using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Speech;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A speech generator's main decoder, depth decoder and text track against the reference classes on a
/// tiny random model (fixtures/make_tts_lm_tiny.py): the prompt rows it builds, the first logits, and
/// the frames it says greedily, on the CPU runtime and on CUDA.
/// </summary>
public class SpeechGeneratorTests
{
    internal static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "tts-lm-tiny");

    internal sealed record Run(string Language, float[][] Rows, float[][] Trailing, float[] FirstLogits, int[][] Frames);

    internal static (int[] PromptIds, float[] Speaker, Run[] Runs) Read()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        var root = doc.RootElement;
        float[] Row(JsonElement e) => e.EnumerateArray().Select(v => v.GetSingle()).ToArray();
        float[][] Rows(JsonElement e) => e.EnumerateArray().Select(Row).ToArray();
        return (root.GetProperty("prompt_ids").EnumerateArray().Select(v => v.GetInt32()).ToArray(), Row(root.GetProperty("speaker")),
            root.GetProperty("runs").EnumerateArray().Select(r => new Run(r.GetProperty("language").GetString()!, Rows(r.GetProperty("rows")),
                Rows(r.GetProperty("trailing")), Row(r.GetProperty("first_logits")),
                r.GetProperty("frames").EnumerateArray().Select(f => f.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray())).ToArray());
    }

    internal static string Encode(TempDir dir)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Fixture, containerDir, "tts-lm-tiny");
        return containerDir;
    }

    private static float Worst(float[] a, float[] b) =>
        a.Zip(b).Max(p => Math.Abs(p.First - p.Second)) / Math.Max(1e-6f, a.Max(Math.Abs));

    [Fact]
    public void Import_Writes_Both_Decoders_And_The_Prompt_Facts()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        var graph = container.Graph!;
        Assert.Equal(2, graph.Component("target").NumLayers);
        var depth = graph.Component("depth");
        Assert.Equal(ComponentRole.Depth, depth.Role);
        Assert.Equal(2, depth.NumLayers);
        using var store = container.CreateOperandStore();
        var plan = SpeechPlan.Build(container, store, out _)!;
        Assert.Equal(4, plan.CodesPerFrame);
        Assert.Equal(32, plan.CodebookSize);
        Assert.Equal(42, plan.Prompt.End);
        Assert.Equal(["44", "45", "46", "speaker", "40", "41"], plan.Prompt.PrefixAuto);
        Assert.Equal(50, plan.Prompt.Languages["english"]);
        Assert.Equal(151671, plan.Prompt.TextPad);
    }

    [Fact]
    public void Cpu_Prompt_Rows_And_Greedy_Frames_Match_The_Reference()
    {
        var (ids, speaker, runs) = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = SpeechPlan.Build(container, store, out _)!;
        foreach (var run in runs)
        {
            var (rows, trailing) = plan.PromptRows(ids, speaker, run.Language);
            Assert.Equal(run.Rows.Length, rows.Count);
            Assert.Equal(run.Trailing.Length, trailing.Count);
            for (int i = 0; i < rows.Count; i++)
            {
                Assert.True(Worst(run.Rows[i], rows[i]) < 1e-3f, $"{run.Language} row {i}: {Worst(run.Rows[i], rows[i])}");
            }
            for (int i = 0; i < trailing.Count; i++)
            {
                Assert.True(Worst(run.Trailing[i], trailing[i]) < 1e-3f, $"{run.Language} trailing {i}");
            }
            using var main = new CpuRowDecoder(Planner.Plan(container, "target", store), store);
            using var depth = new CpuRowDecoder(Planner.Plan(container, "depth", store), store);
            var (logits, _) = main.Feed(rows);
            Assert.True(Worst(run.FirstLogits, logits) < 5e-3f, $"{run.Language} first logits {Worst(run.FirstLogits, logits)}");
            var frames = new SpeechGenerator(plan, main, depth).Generate(rows, trailing, SpeechSampling.Greedy with { MaxFrames = run.Frames.Length });
            Assert.Equal(run.Frames.Select(f => string.Join(",", f)), frames.Select(f => string.Join(",", f)));
        }
    }
}

public class SpeechGeneratorCudaTests
{
    [Fact]
    public void Cuda_Greedy_Frames_Match_The_Reference()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var (ids, speaker, runs) = SpeechGeneratorTests.Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(SpeechGeneratorTests.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = SpeechPlan.Build(container, store, out _)!;
        using var mainSession = new DecodeSession(Planner.Plan(container, "target", store), store) { ExactGpuPrefill = true };
        using var depthSession = new DecodeSession(Planner.Plan(container, "depth", store), store) { ExactGpuPrefill = true };
        mainSession.Prefill([0]);
        depthSession.Prefill([0]);
        foreach (var run in runs)
        {
            var (rows, trailing) = plan.PromptRows(ids, speaker, run.Language);
            using var main = new GpuRowDecoder(mainSession.DeviceEngine()!);
            using var depth = new GpuRowDecoder(depthSession.DeviceEngine()!).UseCodeHeads(plan);
            var frames = new SpeechGenerator(plan, main, depth).Generate(rows, trailing, SpeechSampling.Greedy with { MaxFrames = run.Frames.Length });
            Assert.Equal(run.Frames.Select(f => string.Join(",", f)), frames.Select(f => string.Join(",", f)));
        }
    }
}
