using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Single-branch layers and the state loop on the device engine's visit path
/// (GpuEngine.Branches.cs over amql_branch.cu and amql_streams.cu) on the tiny
/// fixture <c>fixtures/arch-zoo/dory2</c>: softmax-only, delta-steps and
/// squared-ReLU layers under a state loop with pass conditioning, against the
/// planned CPU path (GenericRuntime.Branches.cs, itself held to the fixture's
/// goldens by <see cref="BranchLayerTests"/>). Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class BranchLayerGpuTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public BranchLayerGpuTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "dory2");

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private static double Worst(float[] actual, float[] expected, out double scale)
    {
        Assert.Equal(expected.Length, actual.Length);
        scale = 1.0;
        double worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
        }
        return worst;
    }

    private static void AssertClose(float[] actual, float[] expected, string where, double tolerance = 1e-3)
    {
        double worst = Worst(actual, expected, out double scale);
        Assert.True(worst <= tolerance * scale, $"{where}: worst logit diff {worst:G4} (largest logit {scale:G4})");
    }

    /// <summary>
    /// For 1, 2, 3 and 4 passes of the loop: every position of a 5-, 12- and
    /// 150-token prompt read as one prompt (in chunks), then four greedy steps,
    /// against the CPU path a token at a time, with f32 cache rows (the two
    /// differ in summation order only: 1e-3 of the largest logit, the visit
    /// path's tolerance) and FP16 rows (2e-2). Then: a prompt in chunks agrees
    /// with the same tokens stepped one at a time (prefill against one-token
    /// decode), the replayed step graph equals its direct launches to the bit,
    /// and a reset sequence repeats itself (the delta state and convolution
    /// history start again from zero).
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void Branch_Layers_And_State_Loop_On_Gpu_Match_The_Cpu_Path(int passes)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Fixture, containerDir, "tiny", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = LoopDepth.WithPasses(Planner.Plan(container, "target", store), passes);
        Assert.True(plan.RunsByVisit);
        Assert.Equal(passes, plan.StateLoop!.Passes);
        Assert.Null(GpuEngine.Unsupported(plan));
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        gpu.ExactPrefill = true;
        var (ids, _) = ArchZooTests.Golden("dory2");

        foreach (int length in new[] { 5, 12, 150 })
        {
            var prompt = Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 12) % ids.Length]).ToArray();
            var all = prompt.ToList();
            var reference = new List<float[]>();
            using (var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false })
            {
                foreach (int t in prompt)
                {
                    reference.Add((cpu.Position == 0 ? cpu.Prefill([t]) : cpu.Step(t)).FirstRow().ToArray());
                }
                for (int s = 0; s < 4; s++)
                {
                    all.Add(Sampler.ArgMax(reference[^1]));
                    reference.Add(cpu.Step(all[^1]).FirstRow().ToArray());
                }
            }
            foreach (var (format, tolerance) in new[] { ("f32", 1e-3), ("fp16", 2e-2) })
            {
                GpuEngine.RequestedKvFormat = format;
                var seq = gpu.NewSequence();
                try
                {
                    var mine = gpu.PrefillAll(seq, prompt).ToList();
                    for (int s = 0; s < 4; s++)
                    {
                        mine.Add(gpu.Step([seq], [all[length + s]])[0]);
                    }
                    double worst = 0;
                    for (int t = 0; t < mine.Count; t++)
                    {
                        AssertClose(mine[t], reference[t], $"{passes} passes, {length}-token prompt, {format} rows, position {t}", tolerance);
                        worst = Math.Max(worst, Worst(mine[t], reference[t], out _));
                    }
                    _output.WriteLine($"{passes} passes, {length}-token prompt, {format} rows: worst logit diff {worst:G3}");
                }
                finally
                {
                    gpu.Release(seq);
                }
            }
        }

        // Steps against a prompt in chunks, graphs against direct launches, a reset.
        GpuEngine.RequestedKvFormat = "f32";
        var tokens = Enumerable.Range(0, 600).Select(i => ids[(i * 5 + i / 12) % ids.Length]).ToArray();
        var direct = gpu.NewSequence();
        var graphed = gpu.NewSequence();
        var chunked = gpu.NewSequence();
        try
        {
            gpu.UseGraphs = false;
            var a = tokens.Take(40).Select(t => gpu.Step([direct], [t])[0]).ToList();
            gpu.UseGraphs = true;
            var b = tokens.Select(t => gpu.Step([graphed], [t])[0]).ToList();
            for (int t = 0; t < a.Count; t++)
            {
                Assert.True(a[t].SequenceEqual(b[t]), $"graphed step {t} differs from its direct launches");
            }
            var c = gpu.PrefillAll(chunked, tokens);
            for (int t = 0; t < tokens.Length; t++)
            {
                AssertClose(c[t], b[t], $"chunked prompt against steps, position {t}");
            }
            _output.WriteLine($"600-token prompt in chunks of {gpu.LastPromptChunk}");
            gpu.Reset(chunked);
            var again = gpu.PrefillAll(chunked, tokens);
            Assert.Equal(c[^1], again[^1]);
            // The same sequence stepped on after its prompt, and a reset sequence stepped from the start.
            gpu.Reset(direct);
            var d = tokens.Take(40).Select(t => gpu.Step([direct], [t])[0]).ToList();
            for (int t = 0; t < d.Count; t++)
            {
                Assert.True(d[t].SequenceEqual(b[t]), $"a reset sequence's step {t} differs");
            }
        }
        finally
        {
            gpu.Release(direct);
            gpu.Release(graphed);
            gpu.Release(chunked);
        }
    }
}
