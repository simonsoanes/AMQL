using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Several prompts read in shared passes (<see cref="GpuEngine.PrefillMany"/>) against each read
/// alone: the same last-row logits, and the same logits after decode steps on the caches and
/// states the shared passes left. Prompts of 3, 21, 600 and 700 tokens, so passes hold several
/// sequences, cut a prompt at a chunk's end and carry its state into the next pass. Covers
/// attention, Gated DeltaNet and routed experts. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class SharedPrefillTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    public SharedPrefillTests() => GpuEngine.RequestedKvFormat = Environment.GetEnvironmentVariable("AMQL_SHARED_PREFILL_KV") ?? "f32";
    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen3")]
    [InlineData("qwen3_5-gdn")]
    [InlineData("qwen3_moe")]
    [InlineData("olmoe")]
    [InlineData("qwen4_exp-gdn-tiny")]
    [InlineData("qwen4_exp-mtp-tiny")]
    public void Shared_Passes_Match_Prompts_Read_Alone(string family)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = family.Contains("mtp") });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        var (ids, _) = ArchZooTests.Golden(family);
        int[] lengths = [700, 3, 600, 21];
        var prompts = lengths.Select((n, p) => Enumerable.Range(0, n).Select(i => ids[(i * (p + 1) + p) % ids.Length]).ToArray()).ToArray();

        // Exact (f32) prompts agree to rounding; BF16 prompts round each row's activations alike
        // whatever else shares its pass, so they agree as closely.
        foreach (bool exact in new[] { true, false })
        {
            double tolerance = exact ? 2e-3 : 1e-2;
            using var session = new DecodeSession(plan, store) { ExactGpuPrefill = exact };
            session.Prefill(new[] { ids[0] });   // brings the engine up
            var engine = session.DeviceEngine()!;
            Assert.NotNull(engine);

            var alone = prompts.Select(_ => engine.NewSequence()).ToArray();
            var aloneLogits = prompts.Select((p, s) => engine.Prefill(alone[s], p)).ToArray();
            var shared = prompts.Select(_ => engine.NewSequence()).ToArray();
            long passes = engine.SharedPrefillPasses;
            var sharedLogits = engine.PrefillMany(shared, prompts);
            Assert.True(engine.SharedPrefillPasses > passes, $"{family}: no shared pass ran");

            for (int s = 0; s < prompts.Length; s++)
            {
                Assert.Equal(alone[s].Position, shared[s].Position);
                AssertClose(sharedLogits[s], aloneLogits[s], $"{family}, {(exact ? "exact" : "bf16")}, prompt {s} ({lengths[s]} tokens), after the prompt", tolerance);
            }
            // Two decode steps of every sequence at once, from the same tokens.
            var next = aloneLogits.Select(l => Sampler.ArgMax(l)).ToArray();
            for (int step = 0; step < 2; step++)
            {
                engine.StepInPlace(alone, next);
                var a = Enumerable.Range(0, prompts.Length).Select(r => engine.HostLogits(r).ToArray()).ToArray();
                engine.StepInPlace(shared, next);
                var b = Enumerable.Range(0, prompts.Length).Select(r => engine.HostLogits(r).ToArray()).ToArray();
                for (int s = 0; s < prompts.Length; s++)
                {
                    AssertClose(b[s], a[s], $"{family}, {(exact ? "exact" : "bf16")}, prompt {s}, decode step {step}", tolerance);
                }
                next = a.Select(l => Sampler.ArgMax(l)).ToArray();
            }
        }
    }

    /// <summary>The same against a real container named by <c>AMQL_SHARED_PREFILL_CONTAINER</c>
    /// (skipped without it), with its own KV format; <c>AMQL_SHARED_PREFILL_LENGTHS</c> sets the
    /// prompts' lengths. Load nothing else on the GPU meanwhile.</summary>
    [Fact]
    public void Shared_Passes_Match_On_A_Real_Container()
    {
        if (Environment.GetEnvironmentVariable("AMQL_SHARED_PREFILL_CONTAINER") is not { Length: > 0 } path)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = _kvFormat;
        CudaShim.Reset();
        Assert.True(CudaShim.Enabled);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int[] lengths = Environment.GetEnvironmentVariable("AMQL_SHARED_PREFILL_LENGTHS") is { } l
            ? l.Split(',').Select(int.Parse).ToArray() : [1500, 3, 900, 40];
        var rng = new Random(7);
        var prompts = lengths.Select(n => Enumerable.Range(0, n).Select(_ => rng.Next(1000, 30000)).ToArray()).ToArray();
        // Exact (f32) prompts: in BF16 a routed model's rounding moves a token to another expert now
        // and then, whatever shares the pass, and the logits move by as much as BF16 against f32.
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        session.Prefill(new[] { 1000 });
        var engine = session.DeviceEngine()!;
        var alone = prompts.Select(_ => engine.NewSequence()).ToArray();
        var aloneLogits = prompts.Select((p, s) => engine.Prefill(alone[s], p)).ToArray();
        var shared = prompts.Select(_ => engine.NewSequence()).ToArray();
        var sharedLogits = engine.PrefillMany(shared, prompts);
        var report = new List<string>();
        double worstShare = 0;
        for (int s = 0; s < prompts.Length; s++)
        {
            double worst = 0, peak = aloneLogits[s].Max(Math.Abs);
            for (int i = 0; i < aloneLogits[s].Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(sharedLogits[s][i] - aloneLogits[s][i]));
            }
            report.Add($"prompt {s} ({lengths[s]} tokens): {worst:G3} of {peak:G3}");
            worstShare = Math.Max(worstShare, worst / peak);
        }
        Assert.True(worstShare <= 0.03, string.Join("; ", report));
    }

    private static void AssertClose(float[] actual, float[] expected, string where, double tolerance = 2e-3)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(1e-6, expected.Max(Math.Abs));
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(actual[i] - expected[i]));
        }
        Assert.True(worst <= tolerance * scale, $"{where}: largest difference {worst:G4} against a peak of {scale:G4}");
    }
}
