using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A speech generator beside a text model, imported from a tiny random checkpoint in the published
/// omni layout and run against the reference (<c>fixtures/make_omni_talker_tiny.py</c>): the
/// thinker's hidden state at the clip's rows, the talker's prompt as the reference builds it (the
/// user's turn as text rows and projected hidden rows, then the reply's rows with a preset speaker),
/// and teacher-forced on given frames, the talker's and the depth module's logits.
/// </summary>
public class OmniTalkerTests
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "omni-talker-tiny");

    private sealed record Golden(int Rows, int[] Ids, int[] Generated, string Speaker, int UserRows, float[] TalkerPrompt,
        float[] Trailing, int TrailingRows, float[] HiddenLayer, int[] Codes, float[][] MainLogits, float[][] DepthLogits);

    private static Golden Read()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        var r = doc.RootElement;
        float[] F(string k) => r.GetProperty(k).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        int[] I(string k) => r.GetProperty(k).EnumerateArray().Select(v => v.GetInt32()).ToArray();
        float[][] FF(string k) => r.GetProperty(k).EnumerateArray().Select(row => row.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();
        return new Golden(r.GetProperty("rows").GetInt32(), I("ids"), I("generated"), r.GetProperty("speaker").GetString()!,
            r.GetProperty("user_rows").GetInt32(), F("talker_prompt"), F("trailing"), r.GetProperty("trailing_rows").GetInt32(),
            F("hidden_layer"), I("codes"), FF("main_logits"), FF("depth_logits"));
    }

    private static string Encode(TempDir dir)
    {
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Fixture, containerDir, "omni-talker-tiny");
        return containerDir;
    }

    private static float Worst(float[] a, float[] b) => AudioTowerTests.Worst(a, b);

    [Fact]
    public void Import_Puts_The_Talker_Beside_The_Thinker()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var graph = container.Graph!;
        Assert.Equal(ComponentRole.PrimaryText, graph.Component("target").Role);
        Assert.Equal(ComponentRole.SpeechDecoder, graph.Component("talker").Role);
        Assert.Equal(ComponentRole.Depth, graph.Component("depth").Role);
        Assert.NotNull(AudioPlan.Build(container, out _));
        Assert.NotNull(CodecDecoderPlan.Build(container, out _));
        var plan = SpeechPlan.Build(container, store, out string? why) ?? throw new Xunit.Sdk.XunitException(why);
        Assert.Equal("talker", plan.Decoder);
        Assert.Equal(4, plan.CodesPerFrame);
        Assert.Equal(32, plan.CodebookSize);
        Assert.Equal(new Dictionary<string, int> { ["anna"] = 50, ["ben"] = 51 }, plan.Prompt.Speakers);
        Assert.Equal(1, plan.Context!.Layer);
        Assert.Equal((300, 302), (plan.Context.TurnStart, plan.Context.User));
        Assert.Equal((0.9f, 50, 1f, 1.05f, 1f, 50, 0.8f), (plan.Sampling.Temperature, plan.Sampling.TopK, plan.Sampling.TopP,
            plan.Sampling.RepetitionPenalty, plan.Sampling.DepthTemperature, plan.Sampling.DepthTopK, plan.Sampling.DepthTopP));
        Assert.Equal(42, plan.Prompt.End);
        Assert.Equal(0, plan.Prompt.MinFrames);
    }

    [Fact]
    public void Cpu_Talker_Prompt_And_Teacher_Forced_Logits_Match_The_Reference()
    {
        var golden = Read();
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var speech = SpeechPlan.Build(container, store, out _)!;

        // The thinker over the prompt, keeping the state that enters the layer the talker reads.
        var audioPlan = AudioPlan.Build(container, out _)!;
        var samples = AudioTowerTests.Clip();
        var audio = new TowerCpu(audioPlan.Program, store, AudioPlan.Tower).Run(LogMel.Compute(samples, audioPlan.FrontEnd), out int rows);
        Assert.Equal(golden.Rows, rows);
        var template = golden.Ids.Where((t, i) => t != audioPlan.Token || golden.Ids[i - 1] != audioPlan.Token).ToArray();
        var (prompt, starts) = audioPlan.Expand(template, [AudioPlan.Ids(samples, rows)]);
        var thinker = Planner.Plan(container, "target", store);
        var runtime = new GenericRuntime(thinker, store);
        var hidden = runtime.Embed(prompt.Select(t => t < 0 ? 0 : t).ToArray());
        int width = hidden.Cols;
        Array.Copy(audio, 0, hidden.Data, (long)starts[0] * width, (long)rows * width);
        var positions = Enumerable.Range(0, prompt.Length).ToArray();
        float[]? kept = null;
        for (int l = 0; l < thinker.Layers.Count; l++)
        {
            if (l == speech.Context!.Layer)
            {
                kept = (float[])hidden.Data.Clone();
            }
            hidden = runtime.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
        }
        var atRows = kept!.AsSpan(starts[0] * width, rows * width).ToArray();
        Assert.True(Worst(golden.HiddenLayer, atRows) < 5e-3f, $"hidden at the clip's rows {Worst(golden.HiddenLayer, atRows)}");

        // The talker's prompt: the user's turn, then the reply's rows (the role header, then the reply's words).
        var user = speech.UserRows(prompt, p => kept.AsSpan(p * width, width).ToArray());
        Assert.Equal(golden.UserRows, user.Count);
        var header = prompt[^speech.Prompt.LeadTokens..];
        var words = golden.Generated[..^1];   // the last token said is never read back, so it has no row
        var (reply, trailing) = speech.PromptRows([.. header, .. words], speech.CodecRow(speech.Prompt.Speakers[golden.Speaker]).ToArray(), null);
        var rowsIn = user.Concat(reply).ToList();
        float[] Flat(List<float[]> list) => list.SelectMany(r => r).ToArray();
        Assert.True(Worst(golden.TalkerPrompt, Flat(rowsIn)) < 2e-3f, $"talker prompt {Worst(golden.TalkerPrompt, Flat(rowsIn))}");
        Assert.Equal(golden.TrailingRows, trailing.Count);
        Assert.True(Worst(golden.Trailing, Flat(trailing)) < 2e-3f, $"trailing {Worst(golden.Trailing, Flat(trailing))}");

        // Teacher-forced on the reference's frames: per frame the talker's logits, then the depth module's.
        var generator = new SpeechGenerator(speech,
            new CpuRowDecoder(Planner.Plan(container, speech.Decoder, store), store),
            new CpuRowDecoder(Planner.Plan(container, SpeechPlan.Depth, store), store));
        var frames = golden.Codes.Chunk(speech.CodesPerFrame).ToList();
        var seen = new List<float[]>();
        generator.TeacherForced(rowsIn, trailing, frames, seen.Add);
        var expected = new List<float[]>();
        for (int f = 0; f < frames.Count; f++)
        {
            expected.Add(golden.MainLogits[f]);
            expected.AddRange(golden.DepthLogits[(f * (speech.CodesPerFrame - 1))..((f + 1) * (speech.CodesPerFrame - 1))]);
        }
        expected.Add(golden.MainLogits[^1]);
        Assert.Equal(expected.Count, seen.Count);
        float worst = 0;
        for (int i = 0; i < seen.Count; i++)
        {
            worst = MathF.Max(worst, Worst(expected[i], seen[i]));
        }
        Assert.True(worst < 5e-3f, $"teacher-forced logits {worst}");
    }
}
