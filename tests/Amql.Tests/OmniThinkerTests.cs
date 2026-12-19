using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A mixture-of-experts decoder with an audio encoder in front, imported from a tiny random
/// checkpoint in the published omni layout (a root config wrapping a thinker config, which wraps
/// the audio and text configs; experts stored one tensor each) and run against the reference
/// implementation (<c>fixtures/make_omni_lm_tiny.py</c>). The tower is the same program the
/// speech recogniser runs; only the sizes, the wrapper and the decoder differ.
/// </summary>
public class OmniThinkerTests
{
    internal static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "omni-lm-tiny");

    internal sealed record Golden(int Rows, float[] Projected, int[] Ids, float[][] Logits, int[] Generated);

    internal static Golden Read()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        var r = doc.RootElement;
        return new Golden(r.GetProperty("rows").GetInt32(),
            r.GetProperty("projected").EnumerateArray().Select(v => v.GetSingle()).ToArray(),
            r.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()).ToArray(),
            r.GetProperty("logits").EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray(),
            r.GetProperty("generated").EnumerateArray().Select(v => v.GetInt32()).ToArray());
    }

    internal static string Encode(TempDir dir)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Fixture, containerDir, "omni-lm-tiny");
        return containerDir;
    }

    [Fact]
    public void Import_Finds_The_Tower_And_The_Experts()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        var plan = AudioPlan.Build(container, out _)!;
        Assert.Equal(390, plan.Token);
        Assert.Equal(391, plan.BeginToken);
        Assert.Equal(392, plan.EndToken);
        Assert.Equal(64, plan.Program.OutWidth);
        var target = container.Graph!.Components.First(c => c.Id == "target");
        Assert.Equal(64, target.HiddenSize);
    }

    [Fact]
    public void Cpu_Tower_And_Logits_With_Audio_In_The_Prompt_Match_The_Reference()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var audioPlan = AudioPlan.Build(container, out _)!;
        var samples = AudioTowerTests.Clip();
        var audio = new TowerCpu(audioPlan.Program, store, AudioPlan.Tower).Run(LogMel.Compute(samples, audioPlan.FrontEnd), out int rows);
        Assert.Equal(golden.Rows, rows);
        Assert.True(AudioTowerTests.Worst(golden.Projected, audio) < 2e-3f, $"projected {AudioTowerTests.Worst(golden.Projected, audio)}");

        var template = golden.Ids.Where((t, i) => t != audioPlan.Token || golden.Ids[i - 1] != audioPlan.Token).ToArray();
        var (prompt, starts) = audioPlan.Expand(template, [AudioPlan.Ids(samples, rows)]);
        Assert.Equal(golden.Ids.Length, prompt.Length);

        var plan = Planner.Plan(container, "target", store);
        var runtime = new GenericRuntime(plan, store);
        var hidden = runtime.Embed(prompt.Select(t => t < 0 ? 0 : t).ToArray());
        int width = hidden.Cols;
        Array.Copy(audio, 0, hidden.Data, (long)starts[0] * width, (long)rows * width);
        var positions = Enumerable.Range(0, prompt.Length).ToArray();
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = runtime.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
        }
        var logits = runtime.FinalNormAndHead(hidden);
        float worst = 0;
        for (int t = 0; t < prompt.Length; t++)
        {
            worst = MathF.Max(worst, AudioTowerTests.Worst(golden.Logits[t], logits.Row(t).ToArray()));
        }
        Assert.True(worst < 5e-3f, $"logits {worst}");
    }

    [Fact]
    public void Cuda_Tower_And_Prompt_Match_The_Reference()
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
        var plan = Planner.Plan(container, "target", store);
        var audioPlan = AudioPlan.Build(container, out _)!;
        using var host = new DecodeSession(plan, store);
        host.Prefill(new[] { 1 });
        var engine = host.DeviceEngine()!;
        engine.UseAudio(audioPlan, store);

        var samples = AudioTowerTests.Clip();
        var audio = engine.EncodeAudio(samples, out int rows);
        Assert.Equal(golden.Rows, rows);
        double rel = Math.Sqrt(golden.Projected.Zip(audio).Sum(p => Math.Pow(p.First - p.Second, 2)) / golden.Projected.Sum(v => v * (double)v));
        Assert.True(rel < 0.01, $"projected {rel:P3} apart");

        engine.ExactPrefill = true;
        var template = golden.Ids.Where((t, i) => t != audioPlan.Token || golden.Ids[i - 1] != audioPlan.Token).ToArray();
        var (prompt, starts) = audioPlan.Expand(template, [AudioPlan.Ids(samples, rows)]);
        var seq = engine.NewSequence();
        seq.Images = [new ImageSpan(starts[0], rows, audio)];
        var row = engine.Prefill(seq, prompt);
        var last = golden.Logits[^1];
        double apart = last.Zip(row).Max(p => Math.Abs(p.First - p.Second)) / last.Max(Math.Abs);
        Assert.True(apart < 1e-2, $"after the prompt: {apart:P2}");
    }
}
