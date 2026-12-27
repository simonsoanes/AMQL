using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// A decision readout beside a decoder checkpoint (<see cref="ReadoutHead"/>): answer rows in place of the
/// vocabulary head, over softmax layers that may attend both ways. The managed path's two-way attention is held
/// to PyTorch by <see cref="MaskedDiffusionTests"/>; these hold the engine to the managed path over a stack that
/// mixes it with a recurrent layer, and the rules a prompt read whole brings.
/// </summary>
[Collection("gpu")]
public sealed class ReadoutTests : IDisposable
{
    private const string Family = "qwen3_5-gdn";
    private const int Answers = 5;
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", Family);
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    public ReadoutTests() => GpuEngine.RequestedKvFormat = "f32";
    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private static string Checkpoint(string root, string mode, string pooling = "last", double temperature = 1, int rows = Answers)
    {
        string dir = Path.Combine(root, "hf");
        Directory.CreateDirectory(dir);
        foreach (string f in new[] { "config.json", "model.safetensors" })
        {
            File.Copy(Path.Combine(Zoo, f), Path.Combine(dir, f), true);
        }
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "config.json")))!;
        int hidden = (int)((config["text_config"] ?? config)["hidden_size"]!);
        var rng = new Random(3);
        var weight = Enumerable.Range(0, rows * hidden).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray();
        var bytes = new byte[weight.Length * 4];
        Buffer.BlockCopy(weight, 0, bytes, 0, bytes.Length);
        SafetensorsWriter.Write(Path.Combine(dir, ReadoutHead.WeightFile),
            [new TensorPayload { Name = "weight", Dtype = Dtype.F32, Shape = [rows, hidden], Data = bytes }]);
        File.WriteAllText(Path.Combine(dir, ReadoutHead.ConfigFile), JsonSerializer.Serialize(new
        {
            format_version = 1, format_id = "x-code-readout-v1", attention_mode = mode, pooling, temperature,
            codes = new[] { "A", "B", "C", "D", "E" },
        }));
        return dir;
    }

    private static void With(string mode, Action<ComponentOpPlan, OperandStore> run, double temperature = 1)
    {
        using var dir = new TempDir();
        string to = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Checkpoint(dir.Path, mode, temperature: temperature), to, "m",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(to);
        using var store = container.CreateOperandStore();
        run(Planner.Plan(container, "target", store), store);
    }

    private static int[] Prompt(int length, int from = 0)
    {
        var (ids, _) = ArchZooTests.Golden(Family);
        return Enumerable.Range(from, length).Select(i => ids[(i * 7 + i / 5) % ids.Length]).ToArray();
    }

    private static float[] Managed(ComponentOpPlan plan, OperandStore store, int[] prompt)
    {
        using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
        return cpu.Prefill(prompt).FirstRow().ToArray();
    }

    private static void Close(float[] a, float[] b, double tolerance, string what)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = a.Zip(b, (x, y) => Math.Abs((double)x - y)).Max();
        Assert.True(worst <= tolerance, $"{what}: off by {worst:E2}");
    }

    [Fact]
    public void The_Config_Says_How_The_Prompt_Is_Read()
    {
        float[]? causal = null, both = null, half = null;
        With("causal", (plan, store) =>
        {
            Assert.False(plan.ReadsWhole);
            Assert.True(plan.Output!.Readout);
            causal = Managed(plan, store, Prompt(21));
        });
        With("noncausal_full_attention", (plan, store) =>
        {
            Assert.True(plan.ReadsWhole);
            both = Managed(plan, store, Prompt(21));
        });
        With("noncausal_full_attention", (plan, store) => half = Managed(plan, store, Prompt(21)), temperature: 2);
        Assert.Equal(Answers, causal!.Length);
        Assert.True(causal.Zip(both!, (a, b) => Math.Abs(a - b)).Max() > 1e-3, "attending both ways changed nothing");
        Close(both!.Select(v => v / 2).ToArray(), half!, 1e-5, "temperature");
    }

    [Theory]
    [InlineData("causal")]
    [InlineData("noncausal_full_attention")]
    public void Engine_Matches_The_Managed_Path(string mode)
    {
        if (!GpuAvailable())
        {
            return;
        }
        With(mode, (plan, store) =>
        {
            Assert.Null(GpuEngine.Unsupported(plan));
            // One token to well past the ordinary 512-row chunk, then the lengths together.
            int[] lengths = [1, 3, 21, 800];
            var expected = lengths.Select(n => Managed(plan, store, Prompt(n, n))).ToArray();
            using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
            for (int i = 0; i < lengths.Length; i++)
            {
                session.Reset();
                Close(expected[i], session.Prefill(Prompt(lengths[i], lengths[i])).FirstRow().ToArray(), 1e-3, $"{mode}, {lengths[i]} tokens");
            }
            var engine = session.DeviceEngine()!;
            var seqs = lengths.Select(_ => engine.NewSequence()).ToArray();
            long passes = engine.SharedPrefillPasses;
            var many = engine.PrefillMany(seqs, lengths.Select(n => Prompt(n, n)).ToArray());
            Assert.True(engine.SharedPrefillPasses > passes, "the prompts were not read together");
            for (int i = 0; i < lengths.Length; i++)
            {
                Close(expected[i], many[i], 1e-3, $"{mode}, {lengths[i]} tokens among others");
            }
        });
    }

    [Fact]
    public void Prompts_Read_Whole_That_Do_Not_Fit_One_Pass_Take_Several()
    {
        if (!GpuAvailable())
        {
            return;
        }
        int was = GpuEngine.WholePromptRows;
        GpuEngine.WholePromptRows = 64;
        try
        {
            With("noncausal_full_attention", (plan, store) =>
            {
                using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
                var engine = session.DeviceEngine()!;
                engine.ExactPrefill = true;   // a session sets it at its own prefill
                Assert.Equal(64, engine.LongestPrompt);
                int[] lengths = [40, 64, 30, 50];
                var many = engine.PrefillMany(lengths.Select(_ => engine.NewSequence()).ToArray(), lengths.Select(n => Prompt(n, n)).ToArray());
                for (int i = 0; i < lengths.Length; i++)
                {
                    Close(Managed(plan, store, Prompt(lengths[i], lengths[i])), many[i], 1e-3, $"{lengths[i]} tokens");
                }
                Assert.Throws<ArgumentException>(() => engine.Prefill(engine.NewSequence(), Prompt(65)));
            });
        }
        finally
        {
            GpuEngine.WholePromptRows = was;
        }
    }

    [Fact]
    public void Nothing_Is_Generated_Or_Continued()
    {
        With("noncausal_full_attention", (plan, store) =>
        {
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
            cpu.Prefill(Prompt(5));
            Assert.Throws<UnsupportedOperatorException>(() => cpu.Step(1));
            if (!GpuAvailable())
            {
                return;
            }
            using var session = new DecodeSession(plan, store);
            var engine = session.DeviceEngine()!;
            var seq = engine.NewSequence();
            engine.Prefill(seq, Prompt(5));
            Assert.Throws<InvalidOperationException>(() => engine.Step([seq], [1]));
            Assert.Throws<InvalidOperationException>(() => engine.Fork(seq));
            Assert.Throws<InvalidOperationException>(() => engine.Prefill(seq, Prompt(5)));
        });
    }

    [Theory]
    [InlineData("prefix_lm", "last", 5)]
    [InlineData("causal", "mean", 5)]
    [InlineData("causal", "last", 4)]
    public void A_Readout_Not_Judged_Is_Refused(string mode, string pooling, int rows)
    {
        using var dir = new TempDir();
        string from = Checkpoint(dir.Path, mode, pooling, rows: rows);
        Assert.Throws<ModelConfigException>(() => ModelToContainer.Encode(from, Path.Combine(dir.Path, "c"), "m",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false }));
    }
}
