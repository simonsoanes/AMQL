using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A multi-stream residual with static gates on the device engine's visit path
/// (GpuEngine.StreamResidual.cs over amql_streams.cu) on the tiny fixture
/// <c>nemochonk-tiny</c>: delta-rule mixers of three steps, token top-k
/// attention that keeps 6 keys, clamped squared-ReLU FFNs and MXFP4 experts in a
/// latent width, against the CPU path (itself held to the fixture's reference by
/// <see cref="StreamResidualStackTests"/>). Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class StreamResidualGpuTests : IDisposable
{
    // The two paths differ in summation order and in f32 against f64 sums. Of the largest logit; the worst seen is 3.4e-5.
    private const double Tolerance = 2e-4;

    private readonly ITestOutputHelper _output;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly TempDir _dir = new();

    public StreamResidualGpuTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _dir.Dispose();
    }

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private Vindex3Container Container()
    {
        string containerDir = Path.Combine(_dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "nemochonk-tiny"), containerDir, "tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return Vindex3Container.Open(containerDir);
    }

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(96)).ToArray();
    }

    private static GpuEngine Engine(ComponentOpPlan plan, OperandStore store)
    {
        Assert.Null(GpuEngine.Unsupported(plan));
        var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        gpu.ExactPrefill = true;
        return gpu;
    }

    private static double Close(float[] actual, float[] expected, string where, double tolerance = Tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = 1.0, worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{where}: logit {i} is {actual[i]}");
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
        }
        Assert.True(worst <= tolerance * scale, $"{where}: worst logit diff {worst:G4} (largest logit {scale:G4})");
        return worst / scale;
    }

    private static List<float[]> Cpu(ComponentOpPlan plan, OperandStore store, int[] tokens)
    {
        using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false };
        return tokens.Select((t, i) => (i == 0 ? cpu.Prefill([t]) : cpu.Step(t)).FirstRow().ToArray()).ToList();
    }

    /// <summary>
    /// Every position of prompts of 5 (fewer tokens than the indexer keeps), 16, 150 and 700 tokens
    /// (more than one group of indexed rows and of expert rows, and a borrowed chunk), then eight
    /// steps, against the CPU a token at a time. FP16 is asked for in one case: indexed layers keep f32 rows.
    /// </summary>
    [Theory]
    [InlineData(5, "f32")]
    [InlineData(16, "f32")]
    [InlineData(150, "f32")]
    [InlineData(150, "fp16")]
    [InlineData(700, "f32")]
    public void Prompts_And_Steps_Match_The_Cpu_Path(int length, string format)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var container = Container();
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        GpuEngine.RequestedKvFormat = format;
        using var gpu = Engine(plan, store);
        var tokens = Tokens(length + 8, length);
        var expected = Cpu(plan, store, tokens);
        var seq = gpu.NewSequence();
        var mine = gpu.PrefillAll(seq, tokens.AsSpan(0, length)).ToList();
        mine.AddRange(tokens.Skip(length).Select(t => gpu.Step([seq], [t])[0]));
        double worst = mine.Select((row, t) => Close(row, expected[t], $"{length}-token prompt, position {t}")).Max();
        Assert.Equal(length + 8, seq.Position);
        // The prompt's last row alone, as a session reads it.
        gpu.Reset(seq);
        Close(gpu.Prefill(seq, tokens.AsSpan(0, length)), expected[length - 1], "last row");
        _output.WriteLine($"{length}-token prompt in chunks of {gpu.LastPromptChunk}, {format}: worst diff {worst:G3} of the largest logit");
    }

    /// <summary>
    /// 600 tokens stepped one at a time against the same prompt in chunks; the replayed graph equals its
    /// direct launches to the bit; a reset sequence repeats itself; a sequence that outgrows its
    /// rows carries its rows, indexer keys and state across.
    /// </summary>
    [Fact]
    public void Steps_Match_Prefill_And_A_Reset_Starts_Again()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var container = Container();
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        GpuEngine.RequestedKvFormat = "f32";
        using var gpu = Engine(plan, store);
        var tokens = Tokens(4200, 1);
        var direct = gpu.NewSequence();
        var graphed = gpu.NewSequence();
        gpu.UseGraphs = false;
        var a = tokens.Take(40).Select(t => gpu.Step([direct], [t])[0]).ToList();
        gpu.UseGraphs = true;
        var b = tokens.Take(600).Select(t => gpu.Step([graphed], [t])[0]).ToList();
        for (int t = 0; t < a.Count; t++)
        {
            Assert.True(a[t].SequenceEqual(b[t]), $"graphed step {t} differs from its direct launches");
        }
        var chunked = gpu.NewSequence();
        var c = gpu.PrefillAll(chunked, tokens.AsSpan(0, 600));
        double worst = Enumerable.Range(0, 600).Max(t => Close(c[t], b[t], $"prompt against steps, position {t}"));
        _output.WriteLine($"prompt against steps: worst diff {worst:G3} of the largest logit");
        gpu.Reset(direct);
        for (int t = 0; t < a.Count; t++)
        {
            Assert.True(gpu.Step([direct], [tokens[t]])[0].SequenceEqual(a[t]), $"a reset sequence's step {t} differs");
        }

        // Past the first allocation: one sequence grows mid-way by steps, one has the room from the start.
        var grown = gpu.NewSequence();
        gpu.Prefill(grown, tokens.AsSpan(0, 4090));
        var roomy = gpu.NewSequence();
        gpu.Prefill(roomy, tokens);
        gpu.Reset(roomy);
        gpu.Prefill(roomy, tokens.AsSpan(0, 4090));
        for (int t = 4090; t < 4110; t++)
        {
            Assert.True(gpu.Step([grown], [tokens[t]])[0].SequenceEqual(gpu.Step([roomy], [tokens[t]])[0]), $"position {t} after growing");
        }
    }

    /// <summary>Four sequences of different lengths stepped together: each row is the lone step's, to the bit.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_Batch_Row_Is_The_Lone_Step(bool graphs)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var container = Container();
        using var store = container.CreateOperandStore();
        GpuEngine.RequestedKvFormat = "f32";
        using var gpu = Engine(Planner.Plan(container, "target", store), store);
        Assert.Null(gpu.BatchRefusal);
        gpu.UseGraphs = graphs;
        int[] lengths = [3, 6, 21, 300];
        const int Steps = 16;
        var alone = new float[lengths.Length][][];
        var seqs = new GpuSequence[lengths.Length];
        for (int i = 0; i < lengths.Length; i++)
        {
            var one = gpu.NewSequence();
            gpu.Prefill(one, Tokens(lengths[i], 10 + i));
            alone[i] = Tokens(Steps, 20 + i).Select(t => gpu.Step([one], [t])[0].ToArray()).ToArray();
            gpu.Release(one);
            seqs[i] = gpu.NewSequence();
            gpu.Prefill(seqs[i], Tokens(lengths[i], 10 + i));
        }
        var feeds = lengths.Select((_, i) => Tokens(Steps, 20 + i)).ToArray();
        long together = gpu.VisitBatchesTogether;
        for (int s = 0; s < Steps; s++)
        {
            var rows = gpu.Step(seqs, feeds.Select(f => f[s]).ToArray());
            for (int i = 0; i < seqs.Length; i++)
            {
                Assert.True(rows[i].SequenceEqual(alone[i][s]), $"sequence {i}, step {s}");
            }
        }
        Assert.Equal(graphs ? Steps : 0, gpu.VisitBatchesTogether - together);
    }

    /// <summary>A sequence rewound to either of its two marks steps as one that only read up to there: the delta
    /// rule's state and convolution history are put back, the rows past the mark written again.</summary>
    [Fact]
    public void A_Rewound_Sequence_Steps_As_One_Read_To_Its_Mark()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var container = Container();
        using var store = container.CreateOperandStore();
        GpuEngine.RequestedKvFormat = "f32";
        using var gpu = Engine(Planner.Plan(container, "target", store), store);
        var tokens = Tokens(200, 3);
        var next = Tokens(10, 4);
        void Read(GpuSequence s, int from, int to)
        {
            for (int t = from; t < to; t++)
            {
                gpu.Step([s], [tokens[t]]);
            }
        }
        float[][] After(int read)
        {
            var fresh = gpu.NewSequence();
            Read(fresh, 0, read);
            return next.Select(t => gpu.Step([fresh], [t])[0].ToArray()).ToArray();
        }
        var at20 = After(20);
        var at90 = After(90);
        var seq = gpu.NewSequence();
        Read(seq, 0, 20);
        gpu.Mark(seq);
        Read(seq, 20, 90);
        gpu.Mark(seq, keepEarlier: true);
        Read(seq, 90, 200);
        gpu.Rewind(seq);
        Assert.Equal(90, seq.Position);
        Assert.All(next.Select((t, i) => gpu.Step([seq], [t])[0].SequenceEqual(at90[i])), Assert.True);
        gpu.Rewind(seq, earlier: true);
        Assert.Equal(20, seq.Position);
        Assert.All(next.Select((t, i) => gpu.Step([seq], [t])[0].SequenceEqual(at20[i])), Assert.True);
    }

    /// <summary>A residual tap sees every stream after the embedding (alike there) and after each layer, and changes nothing.</summary>
    [Fact]
    public void A_Tap_Sees_Every_Stream()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var container = Container();
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        GpuEngine.RequestedKvFormat = "f32";
        using var gpu = Engine(plan, store);
        var plain = gpu.NewSequence();
        var tapped = gpu.NewSequence();
        var rows = new Dictionary<int, float[]>();
        var expected = gpu.Step([plain], [7])[0].ToArray();
        gpu.ResidualTap = (layer, row) => rows[layer] = row;
        Assert.True(gpu.Step([tapped], [7])[0].SequenceEqual(expected));
        gpu.ResidualTap = null;
        Assert.Equal(Enumerable.Range(-1, plan.Layers.Count + 1), rows.Keys.Order());
        int d = plan.HiddenSize;
        Assert.All(rows.Values, r => Assert.Equal(plan.ResidualStreams * d, r.Length));
        Assert.Contains(rows[-1], v => v != 0);
        Assert.All(Enumerable.Range(1, plan.ResidualStreams - 1), k => Assert.True(rows[-1].AsSpan(k * d, d).SequenceEqual(rows[-1].AsSpan(0, d))));
        Assert.False(rows[0].AsSpan(0, d).SequenceEqual(rows[0].AsSpan(d, d)));
    }

    /// <summary>A session takes the engine by itself and gives the CPU session's logits.</summary>
    [Fact]
    public void A_Session_Runs_On_The_Engine()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var container = Container();
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var tokens = Tokens(30, 5);
        var expected = Cpu(plan, store, tokens);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        Close(session.Prefill(tokens[..20]).FirstRow().ToArray(), expected[19], "prefill");
        Assert.NotNull(session.DeviceEngine());
        for (int t = 20; t < 30; t++)
        {
            Close(session.Step(tokens[t]).FirstRow().ToArray(), expected[t], $"step {t}");
        }
    }
}
