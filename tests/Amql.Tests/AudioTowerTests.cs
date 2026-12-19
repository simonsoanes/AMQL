using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// An audio encoder imported from a tiny random checkpoint in the published speech-recognition
/// layout and run as the program import writes, against the reference implementation
/// (<c>fixtures/make_audio_lm_tiny.py</c>).
/// </summary>
public class AudioTowerTests
{
    internal static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "audio-lm-tiny");

    internal sealed record Golden(int Rows, float[] LayerInput, float[] Encoded, float[] Projected, int[] Ids, float[][] Logits, int[] Generated);

    internal static Golden Read()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        var r = doc.RootElement;
        float[] F(string k) => r.GetProperty(k).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        return new Golden(r.GetProperty("rows").GetInt32(), F("layer_input"), F("encoded"), F("projected"),
            r.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()).ToArray(),
            r.GetProperty("logits").EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray(),
            r.GetProperty("generated").EnumerateArray().Select(v => v.GetInt32()).ToArray());
    }

    internal static float[] Clip() => LogMelTests.Clips().First(c => c.Name == "uneven").Samples;

    internal static string Encode(TempDir dir)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Fixture, containerDir, "audio-lm-tiny");
        return containerDir;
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
    public void Import_Writes_The_Program_From_Tensors_And_Config()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        var plan = AudioPlan.Build(container, out string? reason) ?? throw new Xunit.Sdk.XunitException(reason);
        Assert.Equal(390, plan.Token);
        Assert.Equal(391, plan.BeginToken);
        Assert.Equal(392, plan.EndToken);
        Assert.Equal(100, plan.FrontEnd.FrameMultiple);
        Assert.Equal(480000, plan.FrontEnd.PadToSamples);
        var flat = plan.Program.Flat().ToList();
        Assert.Equal(3, flat.Count(s => s.Op == TowerStep.Ops.Conv2d));
        var attention = flat.First(s => s.Op == TowerStep.Ops.Attention);
        Assert.Equal(26, attention.Window);   // 200 frames: two chunks of 13 rows
        Assert.Equal("layers.1.self_attn.q_proj", flat.Last(s => s.Op == TowerStep.Ops.Attention).Q);
        Assert.Equal(64, plan.Program.OutWidth);
        // The text decoder is the wrapper's, not the audio stack.
        Assert.Equal(64, container.Graph!.Components.First(c => c.Id == "target").HiddenSize);
    }

    [Fact]
    public void Cpu_Program_Matches_The_Reference_Encoder()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = AudioPlan.Build(container, out _)!;
        var features = LogMel.Compute(Clip(), plan.FrontEnd);
        var cpu = new TowerCpu(plan.Program, store, AudioPlan.Tower) { Keep = true };
        var output = cpu.Run(features, out int rows);
        Assert.Equal(golden.Rows, rows);
        var flat = plan.Program.Flat().ToList();
        int firstLayer = flat.FindIndex(s => s.Op == TowerStep.Ops.Save);
        Assert.True(Worst(golden.LayerInput, cpu.Kept![firstLayer]) < 2e-3f, $"layer input {Worst(golden.LayerInput, cpu.Kept[firstLayer])}");
        int projector = flat.Count - 2;
        Assert.True(Worst(golden.Encoded, cpu.Kept[projector]) < 2e-3f, $"encoded {Worst(golden.Encoded, cpu.Kept[projector])}");
        Assert.True(Worst(golden.Projected, output) < 2e-3f, $"projected {Worst(golden.Projected, output)}");
    }

    [Fact]
    public void Cpu_Logits_With_Audio_In_The_Prompt_Match_The_Reference()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var audioPlan = AudioPlan.Build(container, out _)!;
        var samples = Clip();
        var audio = new TowerCpu(audioPlan.Program, store, AudioPlan.Tower).Run(LogMel.Compute(samples, audioPlan.FrontEnd), out int rows);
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
            worst = MathF.Max(worst, Worst(golden.Logits[t], logits.Row(t).ToArray()));
        }
        Assert.True(worst < 5e-3f, $"logits {worst}");
    }
}

/// <summary>The same checks on the CUDA engine: front end, program and a prompt with the clip's rows.</summary>
public class AudioTowerCudaTests
{
    [Fact]
    public void Cuda_Front_End_Program_And_Prompt_Match_The_Reference()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        var golden = AudioTowerTests.Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(AudioTowerTests.Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var audioPlan = AudioPlan.Build(container, out _)!;
        using var host = new DecodeSession(plan, store);
        host.Prefill(new[] { 1 });
        var engine = host.DeviceEngine()!;
        engine.UseAudio(audioPlan, store);

        foreach (var clip in LogMelTests.Clips())
        {
            var f = engine.LogMel(clip.Samples, LogMelTests.Spec);
            Assert.Equal(clip.Frames, f.Frames);
            Assert.Equal(clip.ValidFrames, f.ValidFrames);
            Assert.True(LogMelTests.WorstDifference(clip.Mel, f.Values) < 2e-4f, $"{clip.Name}: {LogMelTests.WorstDifference(clip.Mel, f.Values)}");
        }

        var samples = AudioTowerTests.Clip();
        var audio = engine.EncodeAudio(samples, out int rows);
        Assert.Equal(golden.Rows, rows);
        // The device multiplies in BF16 weights with f32 (or TF32) sums.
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
