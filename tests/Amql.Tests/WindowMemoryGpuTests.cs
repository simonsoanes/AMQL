using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A stack of mixed residual streams with window-and-memory attention on the
/// device (GpuEngine.WindowMemory.cs over amql_window_memory.cu): each kernel
/// against the managed operation on made-up rows, and the tiny fixture of
/// <see cref="WindowMemoryStackTests"/> against its golden and the CPU path.
/// Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class WindowMemoryGpuTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _placement = GpuEngine.ExpertPlacement;
    private readonly TempDir _dir = new();
    private readonly Vindex3Container _container;
    private readonly OperandStore _store;
    private readonly ComponentOpPlan _plan;

    public WindowMemoryGpuTests(ITestOutputHelper output)
    {
        _output = output;
        _container = Vindex3Container.Open(WindowMemoryStackTests.Encode(_dir));
        _store = _container.CreateOperandStore();
        _plan = Planner.Plan(_container, "target", _store);
    }

    public void Dispose()
    {
        GpuEngine.ExpertPlacement = _placement;
        _store.Dispose();
        _container.Dispose();
        _dir.Dispose();
    }

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private GpuEngine Engine()
    {
        Assert.Null(GpuEngine.Unsupported(_plan));
        var gpu = GpuEngine.TryCreate(_plan, new WeightLoader(_store), out var reason);
        Assert.True(gpu is not null, reason);
        return gpu;
    }

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(3, 320)).ToArray();
    }

    private float[][] Cpu(int[] tokens)
    {
        using var cpu = new DecodeSession(_plan, _store) { AllowGpuEngine = false };
        var x = cpu.PrefillLogits(tokens);
        return Enumerable.Range(0, x.Rows).Select(r => x.Row(r).ToArray()).ToArray();
    }

    // Where no rounding falls the other way the paths differ by summation order alone; the worst seen is 7e-6.
    private void Close(float[][] actual, float[][] expected, string where, double median = 2e-6, double worst = 1e-4)
    {
        var (m, w) = WindowMemoryStackTests.Differences(actual, expected);
        _output.WriteLine($"{where}: median {m:G3}, worst {w:G3}");
        Assert.True(m < median && w < worst, $"{where}: {m:G3} (median), {w:G3} (worst)");
    }

    private static float[] Step(GpuEngine gpu, GpuSequence seq, int token)
    {
        gpu.StepInPlace([seq], [token]);
        return gpu.HostLogits(0).ToArray();
    }

    // ── kernels ──────────────────────────────────────────────────────────────

    /// <summary>One set of rows held on both sides.</summary>
    private sealed class Pair(RowOps cpu, RowOps gpu, int rows, int width)
    {
        public readonly RowBuf Host = cpu.Scratch(rows, width), Device = gpu.Scratch(rows, width);

        public Pair Fill(float[] values)
        {
            cpu.Upload(Host, values);
            gpu.Upload(Device, values);
            return this;
        }

        public (float[] Host, float[] Device) Read()
        {
            var (h, d) = (new float[rows * width], new float[rows * width]);
            cpu.Download(Host, h);
            gpu.Download(Device, d);
            return (h, d);
        }

        public void Same()
        {
            var (h, d) = Read();
            Assert.Equal(h, d);
        }

        public double Near(double tolerance)
        {
            var (h, d) = Read();
            double scale = Math.Max(1e-6, h.Max(MathF.Abs)), worst = h.Zip(d, (x, y) => Math.Abs((double)x - y)).Max() / scale;
            Assert.True(worst <= tolerance, $"worst difference {worst:G3} of the largest value");
            return worst;
        }
    }

    private void OnBoth(Action<RowOps, RowOps, Random> body)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var gpu = Engine();
        var cpu = new GenericRuntime(_plan, _store);
        var ops = gpu.WalkOps([], []);
        body(cpu.WalkOps, ops, new Random(7));
        ops.EndPass();
    }

    private static float[] Normal(Random rng, int count, double scale = 1)
    {
        var x = new float[count];
        for (int i = 0; i < count; i++)
        {
            x[i] = (float)(scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        }
        return x;
    }

    [Fact]
    public void Rounding_Is_The_Cpus_To_The_Bit() => OnBoth((cpu, gpu, rng) =>
    {
        const int rows = 1500, width = 64;
        var x = Normal(rng, rows * width);
        for (int b = 0; b < rows * 2; b++)
        {
            // Blocks of every magnitude, blocks of values halfway between two of the grid's, and empty ones.
            float scale = MathF.ScaleB(1f, rng.Next(-40, 30));
            for (int i = 0; i < 32; i++)
            {
                ref float v = ref x[b * 32 + i];
                v = b % 5 == 0 ? rng.Next(-16, 17) * 0.25f : b % 7 == 0 ? 0f : b % 11 == 0 ? rng.Next(-512, 513) * MathF.ScaleB(1f, -10) : v * scale;
            }
        }
        foreach (var spec in new[] { ("e4m3", "pow2"), ("e2m1", "pow2"), ("e2m1", "e4m3") }.Select(k => new BlockQuantSpec { Element = k.Item1, Scale = k.Item2, Block = 32 }))
        {
            var pair = new Pair(cpu, gpu, rows, width).Fill(x);
            cpu.Round(pair.Host, rows, width, spec);
            gpu.Round(pair.Device, rows, width, spec);
            pair.Same();
        }
    });

    [Fact]
    public void Stream_Sites_And_Rotary_Match() => OnBoth((cpu, gpu, rng) =>
    {
        var stack = _plan.StreamMix!;
        int s = stack.Streams, h = stack.HiddenSize;
        const int rows = 40;
        var x = new Pair(cpu, gpu, rows, s * h).Fill(Normal(rng, rows * s * h, 3));
        var projected = new Pair(cpu, gpu, rows, (2 + s) * s).Fill(Normal(rng, rows * (2 + s) * s, 8));
        var read = new Pair(cpu, gpu, rows, s);
        var write = new Pair(cpu, gpu, rows, s);
        var mix = new Pair(cpu, gpu, rows, s * s);
        var site = stack.Layers[1].FfnSite;
        cpu.MixCoefficients(site, stack, x.Host, projected.Host, read.Host, write.Host, mix.Host, rows);
        gpu.MixCoefficients(site, stack, x.Device, projected.Device, read.Device, write.Device, mix.Device, rows);
        _output.WriteLine($"coefficients {read.Near(1e-5):G3} {write.Near(1e-5):G3} {mix.Near(1e-5):G3}");
        var state = new Pair(cpu, gpu, rows, h);
        cpu.StreamRead(x.Host, read.Host, state.Host, rows, s, h);
        gpu.StreamRead(x.Device, read.Device, state.Device, rows, s, h);
        state.Near(1e-5);
        var y = new Pair(cpu, gpu, rows, s * h);
        cpu.StreamWrite(state.Host, x.Host, write.Host, mix.Host, y.Host, rows, s, h);
        gpu.StreamWrite(state.Device, x.Device, write.Device, mix.Device, y.Device, rows, s, h);
        y.Near(1e-5);

        var op = stack.Layers[2].Attention;
        int tail = 2 * op.Frequencies.Length;
        var positions = new Pair(cpu, gpu, rows, 1).Fill(Enumerable.Range(0, rows).Select(i => (float)(i * 26214 + 1)).ToArray());   // to 2^20
        foreach (bool inverse in new[] { false, true })
        {
            cpu.Rotate(x.Host, rows, 2 * s, h / 2, tail, op.Frequencies, positions.Host, inverse);
            gpu.Rotate(x.Device, rows, 2 * s, h / 2, tail, op.Frequencies, positions.Device, inverse);
            x.Near(1e-6);
        }
    });

    [Theory]
    [InlineData(1, 0)]
    [InlineData(9, 127)]
    [InlineData(300, 60)]
    public void Attention_Matches(int rows, int held) => OnBoth((cpu, gpu, rng) =>
    {
        const int dim = 96, listed = 50, entries = 400, span = 128;
        var g = _plan.StreamMix!.Attention;
        var q = new Pair(cpu, gpu, rows, g.Heads * dim).Fill(Normal(rng, rows * g.Heads * dim));
        var window = new Pair(cpu, gpu, held + rows, dim).Fill(Normal(rng, (held + rows) * dim));
        var memory = new Pair(cpu, gpu, entries, dim).Fill(Normal(rng, entries * dim));
        var lists = new Pair(cpu, gpu, rows, listed).Fill(Enumerable.Range(0, rows)
            .SelectMany(r => Enumerable.Range(0, listed).Select(i => i < r % (listed + 1) ? (float)(i * 8 + r % 8) : -1f)).ToArray());
        var sink = _plan.StreamMix.Layers[0].Attention.Sink;
        foreach (bool withMemory in new[] { true, false })
        {
            var y = new Pair(cpu, gpu, rows, g.Heads * dim);
            cpu.Attend(q.Host, rows, g.Heads, dim, window.Host, held, span, withMemory ? memory.Host : null, withMemory ? lists.Host : null, listed, sink, 0.2f, y.Host);
            gpu.Attend(q.Device, rows, g.Heads, dim, window.Device, held, span, withMemory ? memory.Device : null, withMemory ? lists.Device : null, listed, sink, 0.2f, y.Device);
            y.Near(1e-5);
        }
    });

    /// <summary>Selections over more and fewer keys than are kept, entries not yet visible, and tied scores (keys that repeat, and
    /// scores of zero): the same keys and blocks in the same order, and the same inside the listed blocks.</summary>
    [Theory]
    [InlineData(3, 0, 2, 2, 32, 64, 24)]
    [InlineData(20, 5000, 2, 32, 32, 64, 24)]
    [InlineData(300, 9000, 1, 32, 32, 64, 24)]
    [InlineData(20, 700, 1, 40, 32, 64, 24)]
    [InlineData(5, 40000, 1, 32, 128, 512, 2048)]
    public void Selection_Is_The_Cpus(int rows, long position, int ratio, int heads, int dim, int topK, int topBlocks) => OnBoth((cpu, gpu, rng) =>
    {
        const int blockSize = 8;
        int count = (int)((position + rows) / ratio);
        // Small whole numbers: every score is exact on both sides, whatever the order it is summed in.
        float[] Whole(int n) => Enumerable.Range(0, n).Select(_ => (float)rng.Next(-3, 4)).ToArray();
        var q = new Pair(cpu, gpu, rows, heads * dim).Fill(Whole(rows * heads * dim));
        var w = new Pair(cpu, gpu, rows, heads).Fill(Whole(rows * heads));
        var values = Whole(Math.Max(1, count) * dim);
        for (int k = 3; k < count; k += 3)
        {
            Array.Copy(values, (k - 3) * dim, values, k * dim, dim);
        }
        var keys = new Pair(cpu, gpu, Math.Max(1, count), dim).Fill(values);
        var lists = new Pair(cpu, gpu, rows, topK);
        var blocks = new Pair(cpu, gpu, rows, topBlocks);
        cpu.Select(q.Host, w.Host, rows, heads, dim, count == 0 ? null : keys.Host, position, ratio, 0.5f, null, blocks.Host, blockSize, lists.Host);
        gpu.Select(q.Device, w.Device, rows, heads, dim, count == 0 ? null : keys.Device, position, ratio, 0.5f, null, blocks.Device, blockSize, lists.Device);
        lists.Same();
        blocks.Same();
        cpu.Select(q.Host, w.Host, rows, heads, dim, count == 0 ? null : keys.Host, position, ratio, 0.5f, blocks.Host, null, blockSize, lists.Host);
        gpu.Select(q.Device, w.Device, rows, heads, dim, count == 0 ? null : keys.Device, position, ratio, 0.5f, blocks.Device, null, blockSize, lists.Device);
        lists.Same();
    });

    [Fact]
    public void Pooling_And_Swiglu_Match() => OnBoth((cpu, gpu, rng) =>
    {
        const int groups = 70, ratio = 3, width = 96;
        var v = new Pair(cpu, gpu, groups * ratio, width).Fill(Normal(rng, groups * ratio * width));
        var g = new Pair(cpu, gpu, groups * ratio, width).Fill(Normal(rng, groups * ratio * width, 30));
        var y = new Pair(cpu, gpu, groups, width);
        cpu.Pool(v.Host, g.Host, groups, ratio, width, y.Host);
        gpu.Pool(v.Device, g.Device, groups, ratio, width, y.Device);
        y.Near(1e-6);
        var z = new Pair(cpu, gpu, groups * ratio, width);
        cpu.ClampedSwiglu(g.Host, v.Host, z.Host, groups * ratio, width, 1.5f);
        gpu.ClampedSwiglu(g.Device, v.Device, z.Device, groups * ratio, width, 1.5f);
        z.Near(1e-6);
    });

    [Theory]
    [InlineData(1)]
    [InlineData(15)]
    [InlineData(200)]
    public void Routing_And_Experts_Match(int rows) => OnBoth((cpu, gpu, rng) =>
    {
        var layer = _plan.StreamMix!.Layers[3];
        var op = layer.Ffn;
        int h = layer.Stack.HiddenSize;
        var logits = new Pair(cpu, gpu, rows, op.Experts).Fill(Normal(rng, rows * op.Experts, 4));
        var idx = new Pair(cpu, gpu, rows, op.TopK);
        var weights = new Pair(cpu, gpu, rows, op.TopK);
        cpu.Route(op, logits.Host, idx.Host, weights.Host, rows);
        gpu.Route(op, logits.Device, idx.Device, weights.Device, rows);
        idx.Same();
        weights.Near(1e-6);
        var x = new Pair(cpu, gpu, rows, h).Fill(Normal(rng, rows * h));
        var y = new Pair(cpu, gpu, rows, h);
        cpu.Experts(op, x.Host, idx.Host, weights.Host, y.Host, rows, null);
        gpu.Experts(op, x.Device, idx.Device, weights.Device, y.Device, rows, null);
        _output.WriteLine($"experts {y.Near(1e-5):G3}");
    });

    // ── the model ────────────────────────────────────────────────────────────

    /// <summary>The managed operations, each also run on the device from the same inputs (the CPU's own rows of a real
    /// pass) and compared. The walk goes on from the CPU's rows, so no difference carries to the next operation.</summary>
    private sealed class Lockstep(RowOps cpu, RowOps gpu) : RowOps
    {
        public readonly SortedDictionary<string, (int Count, double Worst)> Seen = new();

        private RowBuf On(RowBuf x, int rows)
        {
            var d = gpu.Scratch(rows, x.Width);
            gpu.Upload(d, x.Span(rows));
            return d;
        }

        private void Same(string what, double tolerance, params (RowBuf Host, RowBuf Device, int Rows)[] outputs)
        {
            foreach (var (host, device, rows) in outputs)
            {
                var found = new float[rows * host.Width];
                gpu.Download(device, found);
                var want = host.Span(rows);
                double scale = 1e-6, worst = 0;
                for (int i = 0; i < found.Length; i++)
                {
                    scale = Math.Max(scale, Math.Abs(want[i]));
                    worst = Math.Max(worst, Math.Abs((double)want[i] - found[i]));
                }
                worst /= scale;
                Assert.True(worst <= tolerance, $"{what}: worst difference {worst:G3} of the largest value");
                Seen.TryGetValue(what, out var seen);
                Seen[what] = (seen.Count + 1, Math.Max(seen.Worst, worst));
            }
            gpu.EndPass();
        }

        public override RowBuf Scratch(int rows, int width) => cpu.Scratch(rows, width);
        public override void Release(RowBuf buffer) { }
        public override void EndPass() { }
        public override RowBuf Keep(int rows, int width) => cpu.Keep(rows, width);
        public override void Free(RowBuf buffer) => cpu.Free(buffer);
        public override void Upload(RowBuf target, ReadOnlySpan<float> values) => cpu.Upload(target, values);
        public override void Download(RowBuf source, Span<float> values) => cpu.Download(source, values);
        public override void Copy(RowBuf source, RowBuf target, int rows) => cpu.Copy(source, target, rows);

        public override void NgramAdd(NgramEmbeddingOp op, int layer, RowBuf x, int rows)
        {
            var dx = On(x, rows);
            cpu.NgramAdd(op, layer, x, rows);
            gpu.NgramAdd(op, layer, dx, rows);
            Same("n-grams", 1e-5, (x, dx, rows));
        }

        public override void Product(ProductOp op, RowBuf x, RowBuf y, int rows)
        {
            var (dx, dy) = (On(x, rows), On(y, rows));
            cpu.Product(op, x, y, rows);
            gpu.Product(op, dx, dy, rows);
            Same("product", 1e-5, (y, dy, rows));
        }

        public override void GroupedProduct(ProductOp op, RowBuf x, RowBuf y, int rows, int groups)
        {
            var (dx, dy) = (On(x, rows), On(y, rows));
            cpu.GroupedProduct(op, x, y, rows, groups);
            gpu.GroupedProduct(op, dx, dy, rows, groups);
            Same("grouped product", 1e-5, (y, dy, rows));
        }

        public override void Norm(OperandRef weight, int width, double eps, RowBuf x, RowBuf y, int rows)
        {
            var (dx, dy) = (On(x, rows), On(y, rows));
            cpu.Norm(weight, width, eps, x, y, rows);
            gpu.Norm(weight, width, eps, dx, dy, rows);
            Same("norm", 1e-5, (y, dy, rows));
        }

        public override void Round(RowBuf x, int rows, int width, BlockQuantSpec spec)
        {
            var dx = On(x, rows);
            cpu.Round(x, rows, width, spec);
            gpu.Round(dx, rows, width, spec);
            Same("round", 0, (x, dx, rows));
        }

        public override void Rotate(RowBuf x, int rows, int groups, int groupWidth, int tail, float[] frequencies, RowBuf positions, bool inverse)
        {
            var (dx, dp) = (On(x, rows), On(positions, rows));
            cpu.Rotate(x, rows, groups, groupWidth, tail, frequencies, positions, inverse);
            gpu.Rotate(dx, rows, groups, groupWidth, tail, frequencies, dp, inverse);
            Same("rotary", 1e-6, (x, dx, rows));
        }

        public override void MixCoefficients(MixSiteOp site, StreamMixStack stack, RowBuf x, RowBuf projected, RowBuf read, RowBuf write, RowBuf mix, int rows)
        {
            var (dx, dp, dr, dw, dm) = (On(x, rows), On(projected, rows), On(read, rows), On(write, rows), On(mix, rows));
            cpu.MixCoefficients(site, stack, x, projected, read, write, mix, rows);
            gpu.MixCoefficients(site, stack, dx, dp, dr, dw, dm, rows);
            Same("mix coefficients", 1e-5, (read, dr, rows), (write, dw, rows), (mix, dm, rows));
        }

        public override void StreamRead(RowBuf x, RowBuf read, RowBuf output, int rows, int streams, int hidden)
        {
            var (dx, dr, dy) = (On(x, rows), On(read, rows), On(output, rows));
            cpu.StreamRead(x, read, output, rows, streams, hidden);
            gpu.StreamRead(dx, dr, dy, rows, streams, hidden);
            Same("stream read", 1e-6, (output, dy, rows));
        }

        public override void StreamWrite(RowBuf branch, RowBuf x, RowBuf write, RowBuf mix, RowBuf y, int rows, int streams, int hidden)
        {
            var (db, dx, dw, dm, dy) = (On(branch, rows), On(x, rows), On(write, rows), On(mix, rows), On(y, rows));
            cpu.StreamWrite(branch, x, write, mix, y, rows, streams, hidden);
            gpu.StreamWrite(db, dx, dw, dm, dy, rows, streams, hidden);
            Same("stream write", 1e-6, (y, dy, rows));
        }

        public override void Attend(RowBuf q, int rows, int heads, int dim, RowBuf window, int first, int span, RowBuf? memory,
            RowBuf? lists, int listed, OperandRef sink, float scale, RowBuf output)
        {
            var (dq, dw, dy) = (On(q, rows), On(window, first + rows), On(output, rows));
            var dm = memory is null ? null : On(memory, memory.Rows);
            var dl = lists is null ? null : On(lists, rows);
            cpu.Attend(q, rows, heads, dim, window, first, span, memory, lists, listed, sink, scale, output);
            gpu.Attend(dq, rows, heads, dim, dw, first, span, dm, dl, listed, sink, scale, dy);
            Same("attention", 1e-5, (output, dy, rows));
        }

        public override void Select(RowBuf q, RowBuf weights, int rows, int heads, int dim, RowBuf? keys, long position, int ratio,
            float weightScale, RowBuf? within, RowBuf? blocks, int blockSize, RowBuf lists)
        {
            var (dq, dw, dl) = (On(q, rows), On(weights, rows), On(lists, rows));
            var dk = keys is null ? null : On(keys, keys.Rows);
            var di = within is null ? null : On(within, rows);
            var db = blocks is null ? null : On(blocks, rows);
            cpu.Select(q, weights, rows, heads, dim, keys, position, ratio, weightScale, within, blocks, blockSize, lists);
            gpu.Select(dq, dw, rows, heads, dim, dk, position, ratio, weightScale, di, db, blockSize, dl);
            Same("selection", 0, blocks is null ? [(lists, dl, rows)] : [(lists, dl, rows), (blocks, db!, rows)]);
        }

        public override void Pool(RowBuf values, RowBuf gates, int groups, int ratio, int width, RowBuf output)
        {
            var (dv, dg, dy) = (On(values, groups * ratio), On(gates, groups * ratio), On(output, groups));
            cpu.Pool(values, gates, groups, ratio, width, output);
            gpu.Pool(dv, dg, groups, ratio, width, dy);
            Same("pooling", 1e-6, (output, dy, groups));
        }

        public override void Route(ClampedExpertsOp op, RowBuf logits, RowBuf indices, RowBuf weights, int rows)
        {
            var (dx, di, dw) = (On(logits, rows), On(indices, rows), On(weights, rows));
            cpu.Route(op, logits, indices, weights, rows);
            gpu.Route(op, dx, di, dw, rows);
            Same("routed experts", 0, (indices, di, rows));
            Same("routing weights", 1e-6, (weights, dw, rows));
        }

        public override void Experts(ClampedExpertsOp op, RowBuf x, RowBuf indices, RowBuf weights, RowBuf y, int rows, BlockQuantSpec? middle)
        {
            // Without the rounding between the two products, which can turn a last-bit difference into a grid step.
            var (dx, di, dw, dy) = (On(x, rows), On(indices, rows), On(weights, rows), On(y, rows));
            var plain = cpu.Scratch(rows, y.Width);
            cpu.Experts(op, x, indices, weights, plain, rows, null);
            gpu.Experts(op, dx, di, dw, dy, rows, null);
            Same("experts", 1e-5, (plain, dy, rows));
            cpu.Experts(op, x, indices, weights, y, rows, middle);
        }

        public override void ClampedSwiglu(RowBuf gate, RowBuf up, RowBuf output, int rows, int width, float limit)
        {
            var (dg, du, dy) = (On(gate, rows), On(up, rows), On(output, rows));
            cpu.ClampedSwiglu(gate, up, output, rows, width, limit);
            gpu.ClampedSwiglu(dg, du, dy, rows, width, limit);
            Same("swiglu", 1e-6, (output, dy, rows));
        }

        public override void Add(RowBuf y, RowBuf z, int rows)
        {
            var (dy, dz) = (On(y, rows), On(z, rows));
            cpu.Add(y, z, rows);
            gpu.Add(dy, dz, rows);
            Same("add", 0, (y, dy, rows));
        }
    }

    /// <summary>Every operation of two prompts' passes, the two whose logits part from the CPU's further on because
    /// of a rounding (<see cref="Prompts_Chunks_And_Steps_Match_The_Cpu"/>), from the CPU's own inputs.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    public void Each_Operation_Of_A_Pass_Matches_From_The_Same_Rows(int seed)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var gpu = Engine();
        var runtime = new GenericRuntime(_plan, _store);
        var ops = new Lockstep(runtime.WalkOps, gpu.WalkOps([], []));
        var walk = new WindowMemoryForward(_plan.StreamMix!, ops);
        var sequence = new WindowMemorySequence(_plan.Layers.Count);
        var ids = Tokens(150, seed);
        foreach (var chunk in new[] { ids[..101], ids[101..149], ids[149..] })
        {
            var x = runtime.Embed(chunk);
            var rows = new RowBuf { Host = x.Data, Width = x.Cols, Rows = x.Rows };
            WindowMemoryForward.Segment[] segments = [new(sequence, 0, chunk.Length)];
            gpu.WalkOps(chunk, segments);
            walk.Begin(segments);
            for (int l = 0; l < _plan.Layers.Count; l++)
            {
                rows = walk.Layer(l, rows);
            }
            walk.Final(rows, chunk.Length);
            walk.Advance();
            walk.End();
            sequence.TokenHistory = [.. sequence.TokenHistory, .. chunk];
        }
        Assert.Equal(["add", "attention", "experts", "grouped product", "mix coefficients", "n-grams", "norm", "pooling", "product", "rotary", "round",
            "routed experts", "routing weights", "selection", "stream read", "stream write", "swiglu"], ops.Seen.Keys.Order(StringComparer.Ordinal));
        _output.WriteLine(string.Join(", ", ops.Seen.Select(s => $"{s.Key} {s.Value.Count}x {s.Value.Worst:G2}")));
    }

    [Fact]
    public void Prompt_Logits_And_Choices_Match_The_Released_Code()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var gpu = Engine();
        var selected = new Dictionary<int, List<int[]>>();
        var routed = new Dictionary<int, List<int[]>>();
        static Action<int, int, int[]> Into(Dictionary<int, List<int[]>> to) => (layer, _, values) =>
            (to.TryGetValue(layer, out var l) ? l : to[layer] = []).Add(values.Order().ToArray());
        gpu.TraceWalk(Into(selected), Into(routed));
        var logits = gpu.PrefillAll(gpu.NewSequence(), WindowMemoryStackTests.Ids());
        var golden = WindowMemoryStackTests.Golden();
        foreach (var (name, found) in new[] { ("selected", selected), ("routed", routed) })
        {
            foreach (var layer in golden.GetProperty(name).EnumerateObject())
            {
                Assert.Equal(layer.Value.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetInt32()).ToArray()), found[int.Parse(layer.Name)]);
            }
        }
        Close(logits, WindowMemoryStackTests.GoldenLogits(), "golden", 1e-3, 5e-2);   // as the CPU path's
    }

    /// <summary>
    /// Every position of a prompt read in one chunk, in chunks of 7 and a token at a time, against the CPU.
    /// Two of these prompts bring a value to an FP8 rounding exactly halfway between two of the grid's
    /// (seed 3: -0.12109375 on the CPU, -0.121093735 on the device), so from that position the two paths round apart
    /// and their logits with them: <paramref name="agree"/> is where, as traced on an RTX 5090.
    /// <see cref="Each_Operation_Of_A_Pass_Matches_From_The_Same_Rows"/> covers the rest of those two.
    /// </summary>
    [Theory]
    [InlineData(3, 39)]
    [InlineData(4, 72)]
    [InlineData(5, 150)]
    [InlineData(6, 150)]
    public void Prompts_Chunks_And_Steps_Match_The_Cpu(int seed, int agree)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var gpu = Engine();
        var ids = Tokens(150, seed);
        var expected = Cpu(ids)[..agree];
        var seq = gpu.NewSequence();
        Close(gpu.PrefillAll(seq, ids)[..agree], expected, "one chunk");
        gpu.Reset(seq);
        gpu.WalkChunkRows = 7;
        Close(gpu.PrefillAll(seq, ids)[..agree], expected, "chunks of 7");
        gpu.Reset(seq);
        Close(ids.Select(t => Step(gpu, seq, t)).Take(agree).ToArray(), expected, "steps");
        gpu.Reset(seq);
        Close([gpu.Prefill(seq, ids[..agree])], [expected[^1]], "last row");
        Assert.Equal(agree, seq.Position);
        Assert.True(gpu.DeviceBytes(seq) > 0);
    }

    /// <summary>Sequences of different lengths stepped together: each row the lone step's.</summary>
    [Fact]
    public void A_Batch_Steps_Each_Sequence_As_Alone()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var gpu = Engine();
        Assert.Null(gpu.BatchRefusal);
        int[] lengths = [1, 4, 9, 30, 31, 57];
        var next = Tokens(12 * lengths.Length, 5);
        GpuSequence[] Start() => lengths.Select((n, i) =>
        {
            var s = gpu.NewSequence();
            gpu.Prefill(s, Tokens(n, 20 + i));
            return s;
        }).ToArray();
        var (alone, together) = (Start(), Start());
        double worst = 0;
        for (int step = 0; step < 12; step++)
        {
            var tokens = next.AsSpan(step * lengths.Length, lengths.Length).ToArray();
            var expected = alone.Select((s, i) => Step(gpu, s, tokens[i])).ToArray();
            gpu.StepInPlace(together, tokens);
            var actual = lengths.Select((_, i) => gpu.HostLogits(i).ToArray()).ToArray();
            worst = Math.Max(worst, WindowMemoryStackTests.Differences(actual, expected).Worst);
        }
        _output.WriteLine($"worst {worst:G3}");
        Assert.Equal(0, worst);
        Assert.Equal(12, gpu.VisitBatchesShared);
        foreach (var s in alone.Concat(together))
        {
            gpu.Release(s);
        }
    }

    /// <summary>Both marks of a sequence come back to the logits first read there, after rows that overwrite a window,
    /// a half-read group and memory entries.</summary>
    [Fact]
    public void Marks_Rewind()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var gpu = Engine();
        var seq = gpu.NewSequence();
        var (ids, tail, other) = (Tokens(33, 8), Tokens(9, 9), Tokens(40, 10));
        gpu.Prefill(seq, ids[..21]);
        gpu.Mark(seq);
        var first = tail.Select(t => Step(gpu, seq, t)).ToArray();
        gpu.Rewind(seq);
        Assert.Equal(21, seq.Position);
        gpu.Prefill(seq, ids[21..]);
        gpu.Mark(seq, keepEarlier: true);
        var second = tail.Select(t => Step(gpu, seq, t)).ToArray();
        gpu.Prefill(seq, other);
        gpu.Rewind(seq);
        Assert.Equal(second, tail.Select(t => Step(gpu, seq, t)).ToArray());
        gpu.Rewind(seq, earlier: true, keepLater: true);
        Assert.Equal(21, seq.Position);
        gpu.Rewind(seq);
        Assert.Equal(second, tail.Select(t => Step(gpu, seq, t)).ToArray());
        gpu.Rewind(seq, earlier: true);
        Assert.Equal(first, tail.Select(t => Step(gpu, seq, t)).ToArray());
        Close(first, Cpu([.. ids[..21], .. tail])[21..], "after the first mark");
        gpu.Reset(seq);
        Assert.Throws<InvalidOperationException>(() => gpu.Rewind(seq));
    }

    [Theory]
    [InlineData("host")]
    [InlineData("disk")]
    public void Experts_Off_The_Device_Give_The_Same_Logits(string placement)
    {
        if (!GpuAvailable())
        {
            return;
        }
        var ids = Tokens(60, 4);
        float[][] Run(string where)
        {
            GpuEngine.ExpertPlacement = where;
            using var gpu = Engine();
            var (host, disk) = (gpu.ExpertPlacementCounts.HostStacks, gpu.ExpertDiskCounts.Stacks);
            Assert.Equal(where switch { "host" => (12, 0), "disk" => (0, 12), _ => (0, 0) }, (host, disk));
            var seq = gpu.NewSequence();
            var rows = gpu.PrefillAll(seq, ids[..50]).ToList();
            rows.AddRange(ids[50..].Select(t => Step(gpu, seq, t)));
            return rows.ToArray();
        }
        Assert.Equal(Run("device"), Run(placement));
    }

    [Fact]
    public void What_Is_Not_Wired_Is_Refused_And_A_Failed_Pass_Is_Not_Continued()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var gpu = Engine();
        var seq = gpu.NewSequence();
        gpu.Prefill(seq, Tokens(5, 1));
        gpu.Mark(seq);
        Assert.False(gpu.CanVerify);
        Assert.False(gpu.SavesMarks);
        Assert.Throws<InvalidOperationException>(() => gpu.Verify(seq, [4, 5]));
        Assert.Throws<ArgumentOutOfRangeException>(() => Step(gpu, seq, 320));
        gpu.ResidualTap = (_, _) => { };
        Assert.Throws<UnsupportedOperatorException>(() => Step(gpu, seq, 4));
        gpu.ResidualTap = null;
        var expected = Step(gpu, seq, 4);
        gpu.Rewind(seq);
        gpu.TraceWalk((_, _, _) => throw new TimeoutException(), null);
        Assert.Throws<TimeoutException>(() => Step(gpu, seq, 4));
        gpu.TraceWalk(null, null);
        Assert.Contains("failed part of the way", Assert.Throws<InvalidOperationException>(() => Step(gpu, seq, 4)).Message);
        gpu.Rewind(seq);
        Assert.Equal(expected, Step(gpu, seq, 4));
    }
}
