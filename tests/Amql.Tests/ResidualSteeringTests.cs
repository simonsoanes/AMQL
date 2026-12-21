using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The residual addend and the projection clamp (docs/persona-vectors.md, pieces 6 and 12): on the host against the
/// assistant-axis paper's Eq. 1 in double; on the managed runtime against an independent reference in the existing
/// graph (an addend at tap ℓ is the same as adding it to layer ℓ's output bias, so a container with that bias moved is
/// the reference, and the trainer's forward reads it as <c>train check</c> does); on the device engine against the
/// managed runtime, on the layer path and the visit path. Absent, a zero addend and a clamp no row crosses all leave
/// the logits bit for bit as they were. GPU parts skip without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class ResidualSteeringTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public ResidualSteeringTests(ITestOutputHelper output)
    {
        _output = output;
        GpuEngine.RequestedKvFormat = "f32";   // the kernels held to the managed f32 path, as GpuEngineTests does
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static readonly ArchMapper.EncodeOptions NoVision = new() { IncludeVision = false, IncludeMtp = false };

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    /// <summary>An arch-zoo family as a container, its tensors first changed by <paramref name="edit"/>.</summary>
    private static string Encode(TempDir dir, string family, string name, Action<Dictionary<string, float[]>>? edit = null)
    {
        string source = Path.Combine(Zoo, family);
        string containerDir = Path.Combine(dir.Path, name);
        if (edit is null)
        {
            ModelToContainer.Encode(source, containerDir, family, NoVision);
            return containerDir;
        }
        string hf = Path.Combine(dir.Path, name + "-hf");
        Directory.CreateDirectory(hf);
        foreach (var file in Directory.EnumerateFiles(source).Where(f => !f.EndsWith(".safetensors", StringComparison.Ordinal)))
        {
            File.Copy(file, Path.Combine(hf, Path.GetFileName(file)));
        }
        List<TensorPayload> tensors;
        using (var file = SafetensorsFile.Open(Path.Combine(source, "model.safetensors")))
        {
            var floats = new Dictionary<string, float[]>();
            foreach (var n in file.TensorNames)
            {
                var info = file.GetTensor(n);
                Assert.Equal(Dtype.F32, info.Dtype);
                var values = new float[info.Shape.Aggregate(1L, (a, b) => a * b)];
                Buffer.BlockCopy(file.ReadBytes(n), 0, values, 0, values.Length * 4);
                floats[n] = values;
            }
            edit(floats);
            tensors = file.TensorNames.Select(n => new TensorPayload
            {
                Name = n, Dtype = Dtype.F32, Shape = file.GetTensor(n).Shape, Data = SyntheticModel.ToBytes(floats[n]),
            }).ToList();
        }
        SafetensorsWriter.Write(Path.Combine(hf, "model.safetensors"), tensors);
        ModelToContainer.Encode(hf, containerDir, family, NoVision);
        return containerDir;
    }

    private static float[] RandomVector(int n, int seed, double norm)
    {
        var random = new Random(seed);
        var v = new double[n];
        for (int i = 0; i < n; i++)
        {
            v[i] = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        }
        double length = Math.Sqrt(v.Sum(x => x * x));
        return v.Select(x => (float)(x * norm / length)).ToArray();
    }

    private static int[] Prompt(string family, int length)
    {
        var (ids, _) = ArchZooTests.Golden(family);
        return Enumerable.Range(0, length).Select(i => ids[i % ids.Length]).ToArray();
    }

    /// <summary>Every tap's residual (rows × hidden) on the managed layer path, nothing steered.</summary>
    private static List<Tensor2D> PlainTaps(ComponentOpPlan plan, OperandStore store, int[] ids)
    {
        var rt = new GenericRuntime(plan, store);
        var positions = Enumerable.Range(0, ids.Length).ToArray();
        var hidden = rt.Embed(ids);
        var taps = new List<Tensor2D>();
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = rt.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
            taps.Add(hidden.Clone());
        }
        return taps;
    }

    private static double MeanNorm(Tensor2D x) =>
        Enumerable.Range(0, x.Rows).Average(r => Math.Sqrt(x.Row(r).ToArray().Sum(v => (double)v * v)));

    private static double[] Projections(Tensor2D x, float[] unit) =>
        Enumerable.Range(0, x.Rows).Select(r => x.Row(r).ToArray().Select((v, c) => (double)v * unit[c]).Sum()).ToArray();

    private static double Median(double[] xs)
    {
        var s = xs.Order().ToArray();
        return s[s.Length / 2];
    }

    /// <summary>Every position's logits on the managed runtime under <paramref name="steering"/> (null: none).</summary>
    private static float[] ManagedAll(ComponentOpPlan plan, OperandStore store, int[] ids, ResidualSteering? steering, int responseStart = 0)
    {
        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false, Steering = steering, ResponseStart = responseStart };
        if (!plan.RunsByVisit)
        {
            return session.PrefillLogits(ids).Data;
        }
        var rows = new List<float>(session.Prefill([ids[0]]).FirstRow().ToArray());
        for (int t = 1; t < ids.Length; t++)
        {
            rows.AddRange(session.Step(ids[t]).FirstRow().ToArray());
        }
        return rows.ToArray();
    }

    private static double Worst(ReadOnlySpan<float> a, ReadOnlySpan<float> b, out double scale)
    {
        Assert.Equal(b.Length, a.Length);
        scale = 1;
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(b[i]));
            worst = Math.Max(worst, Math.Abs((double)a[i] - b[i]));
        }
        return worst;
    }

    private void AssertClose(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string where, double tolerance)
    {
        double worst = Worst(actual, expected, out double scale);
        _output.WriteLine($"{where}: worst |Δlogit| {worst:G3} (largest {scale:G3})");
        Assert.True(worst <= tolerance * scale, $"{where}: worst logit diff {worst:G4} (largest logit {scale:G4})");
    }

    private static void AssertDiffers(ReadOnlySpan<float> a, ReadOnlySpan<float> b, string where)
    {
        double worst = Worst(a, b, out double scale);
        Assert.True(worst > 1e-3 * scale, $"{where}: the steering changed nothing ({worst:G3})");
    }

    // ── on the host ──────────────────────────────────────────────────────────

    /// <summary>The clamp against Eq. 1 of the assistant-axis paper computed in double, h ← h − v·min(⟨h, v⟩ − τ, 0):
    /// rows below the floor land on it, rows above it are unchanged bit for bit; the ceiling is the same from above.</summary>
    [Fact]
    public void Clamp_Is_Equation_One()
    {
        const int hidden = 96;
        var direction = RandomVector(hidden, 1, 3.7);   // not unit: the clamp holds its unit direction
        var clamp = (ResidualClamp)new ResidualSteering(hidden, [new ResidualClamp(0, direction, 0.25f, null)]).Ops[0];
        double length = Math.Sqrt(clamp.Direction.Sum(v => (double)v * v));
        Assert.True(Math.Abs(length - 1) < 1e-6, $"unit direction, |v| = {length}");
        var unit = direction.Select(v => v / Math.Sqrt(direction.Sum(x => (double)x * x))).ToArray();
        int lifted = 0, kept = 0;
        for (int seed = 0; seed < 200; seed++)
        {
            var row = RandomVector(hidden, 100 + seed, 0.5 + seed % 7);
            var before = row.ToArray();
            double p = before.Select((x, c) => (double)x * clamp.Direction[c]).Sum();
            ResidualSteering.ApplyRow(row, clamp, null);
            if (p >= 0.25)
            {
                Assert.Equal(before, row);   // bit for bit
                kept++;
                continue;
            }
            lifted++;
            // Eq. 1 in double, on the direction as given (normalised in double).
            double pd = before.Select((x, c) => (double)x * unit[c]).Sum();
            var expected = before.Select((x, c) => x - unit[c] * Math.Min(pd - 0.25, 0)).ToArray();
            for (int c = 0; c < hidden; c++)
            {
                Assert.True(Math.Abs(row[c] - expected[c]) <= 1e-6 * (1 + Math.Abs(expected[c])), $"seed {seed}, element {c}: {row[c]} vs {expected[c]}");
            }
            double after = row.Select((x, c) => (double)x * unit[c]).Sum();
            Assert.True(Math.Abs(after - 0.25) < 1e-5, $"seed {seed}: projection {after} after the lift");
        }
        Assert.True(lifted > 20 && kept > 20, $"lifted {lifted}, kept {kept}");

        // The ceiling: rows above it come down to it, the rest are untouched.
        var ceiling = (ResidualClamp)new ResidualSteering(hidden, [new ResidualClamp(0, direction, null, -0.1f)]).Ops[0];
        for (int seed = 0; seed < 50; seed++)
        {
            var row = RandomVector(hidden, 900 + seed, 2);
            var before = row.ToArray();
            double p = before.Select((x, c) => (double)x * ceiling.Direction[c]).Sum();
            ResidualSteering.ApplyRow(row, ceiling, null);
            double after = row.Select((x, c) => (double)x * ceiling.Direction[c]).Sum();
            if (p <= -0.1)
            {
                Assert.Equal(before, row);
            }
            else
            {
                Assert.True(Math.Abs(after + 0.1) < 1e-5, $"seed {seed}: projection {after} under the ceiling");
            }
        }
    }

    /// <summary>A steering file reads back as written; a persona vectors file gives scale·m at each tap asked for (row
    /// t + 1 of m:&lt;trait&gt;); a probe file its unit directions; and what does not fit is refused by name.</summary>
    [Fact]
    public void Files_Round_Trip_And_Refuse_What_Does_Not_Fit()
    {
        using var dir = new TempDir();
        const int hidden = 8;
        var a = RandomVector(hidden, 1, 2);
        var d = RandomVector(hidden, 2, 1);
        var steering = new ResidualSteering(hidden, [
            new ResidualAddend(1, a, 0.75f, ResponseOnly: true),
            new ResidualClamp(2, d, -0.5f, 1.5f),
        ]);
        string path = Path.Combine(dir.Path, "s.json");
        ResidualSteeringFile.Write(path, steering);
        var back = ResidualSteeringFile.Load(path);
        Assert.Equal(steering.Fingerprint, back.Fingerprint);
        Assert.Equal(2, back.Ops.Count);
        var scaled = ResidualSteeringFile.Load(path, new ResidualSteeringFile.Options(Scale: 2));
        Assert.Equal(1.5f, scaled.Addends.Single().Scale);
        Assert.Throws<ArgumentException>(() => ResidualSteeringFile.Load(path, new ResidualSteeringFile.Options(Taps: [1])));

        // A persona vectors file: m:<trait> [taps × hidden], row 0 the embeddings.
        var m = Enumerable.Range(0, 4 * hidden).Select(i => (float)(i * 0.01)).ToArray();
        string vectors = Path.Combine(dir.Path, "vectors.safetensors");
        SafetensorsWriter.Write(vectors, [
            new TensorPayload { Name = "m:warm", Dtype = Dtype.F32, Shape = [4, hidden], Data = SyntheticModel.ToBytes(m) },
            new TensorPayload { Name = "m:formal", Dtype = Dtype.F32, Shape = [4, hidden], Data = SyntheticModel.ToBytes(m) },
            new TensorPayload { Name = "stats:warm", Dtype = Dtype.F32, Shape = [4, 6], Data = SyntheticModel.ToBytes(new float[24]) },
        ]);
        Assert.Throws<ArgumentException>(() => ResidualSteeringFile.Load(vectors, new ResidualSteeringFile.Options(Taps: [0])));   // which trait
        var fromVectors = ResidualSteeringFile.Load(vectors + ":warm", new ResidualSteeringFile.Options(Taps: [0, 2], Scale: 0.5f, ResponseOnly: true));
        Assert.Equal([0, 2], fromVectors.Ops.Select(o => o.Tap));
        Assert.Equal(m.AsSpan(3 * hidden, hidden).ToArray(), fromVectors.Addends.Last().Vector);
        Assert.All(fromVectors.Ops, o => Assert.True(o.ResponseOnly));
        Assert.Throws<ArgumentException>(() => ResidualSteeringFile.Load(vectors + ":warm", new ResidualSteeringFile.Options(Taps: [3])));
        Assert.Throws<ArgumentException>(() => ResidualSteeringFile.Load(vectors + ":warm"));   // no taps

        // A probe file: unit directions at its taps.
        string probe = Path.Combine(dir.Path, "p.json");
        File.WriteAllText(probe, new JsonObject
        {
            ["Kind"] = "amql-probe-v1", ["Hidden"] = hidden, ["Taps"] = new JsonArray(-1, 0, 1),
            ["Directions"] = new JsonArray(new JsonArray(d.Select(x => (JsonNode?)x).ToArray()),
                new JsonArray(a.Select(x => (JsonNode?)x).ToArray()), new JsonArray(d.Select(x => (JsonNode?)x).ToArray())),
        }.ToJsonString());
        var fromProbe = ResidualSteeringFile.Load(probe, new ResidualSteeringFile.Options(Taps: [0], Scale: 3));
        Assert.Equal(a, fromProbe.Addends.Single().Vector);
        Assert.Equal(3f, fromProbe.Addends.Single().Scale);

        // The spec seam, and what a steering may not be.
        File.WriteAllText(Path.Combine(dir.Path, "x.persona.json"), "{}");
        Assert.Throws<NotSupportedException>(() => ResidualSteeringFile.Load(Path.Combine(dir.Path, "x.persona.json")));
        Assert.Throws<ArgumentException>(() => new ResidualSteering(hidden, [new ResidualAddend(-1, a)]));
        Assert.Throws<ArgumentException>(() => new ResidualSteering(hidden, [new ResidualAddend(0, new float[hidden + 1])]));
        Assert.Throws<ArgumentException>(() => new ResidualSteering(hidden, [new ResidualClamp(0, d, null, null)]));
        Assert.Throws<ArgumentException>(() => new ResidualSteering(hidden, [new ResidualClamp(0, d, 1, 0)]));
        Assert.Throws<ArgumentException>(() => new ResidualSteering(hidden, [new ResidualClamp(0, new float[hidden], 0, null)]));
    }

    // ── the managed runtime and the trainer ──────────────────────────────────

    /// <summary>
    /// On a model with an output bias (llama-bias: <c>mlp.down_proj.bias</c>), an addend α·v at tap ℓ equals adding α·v
    /// to layer ℓ's down-projection bias. The second container is the independent reference: the managed runtime runs
    /// it unsteered, the trainer's forward reads it (as <c>train check</c> does) and the device engine runs both.
    /// </summary>
    [Theory]
    [InlineData(3)]
    [InlineData(1)]
    public void Addend_Equals_Moving_The_Output_Bias(int tap)
    {
        using var dir = new TempDir();
        string family = "llama-bias";
        string plainDir = Encode(dir, family, "plain");
        var ids = Prompt(family, 21);
        float[] v;
        ResidualSteering steering;
        using (var container = Vindex3Container.Open(plainDir))
        using (var store = container.CreateOperandStore())
        {
            var plan = Planner.Plan(container, "target", store);
            Assert.False(plan.RunsByVisit);
            double norm = MeanNorm(PlainTaps(plan, store, ids)[tap]);
            v = RandomVector(plan.HiddenSize, 7 + tap, 1);
            steering = new ResidualSteering(plan.HiddenSize, [new ResidualAddend(tap, v, (float)(0.6 * norm))]);
        }
        var shift = steering.Addends.Single().Scaled();
        string biasDir = Encode(dir, family, "bias", t =>
        {
            var bias = t[$"model.layers.{tap}.mlp.down_proj.bias"];
            for (int c = 0; c < bias.Length; c++)
            {
                bias[c] += shift[c];
            }
        });

        using var plainContainer = Vindex3Container.Open(plainDir);
        using var plainStore = plainContainer.CreateOperandStore();
        var plainPlan = Planner.Plan(plainContainer, "target", plainStore);
        using var biasContainer = Vindex3Container.Open(biasDir);
        using var biasStore = biasContainer.CreateOperandStore();
        var biasPlan = Planner.Plan(biasContainer, "target", biasStore);

        var steered = ManagedAll(plainPlan, plainStore, ids, steering);
        var reference = ManagedAll(biasPlan, biasStore, ids, null);
        var unsteered = ManagedAll(plainPlan, plainStore, ids, null);
        AssertDiffers(steered, unsteered, "the addend");
        AssertClose(steered, reference, $"tap {tap}: managed steered vs managed with the bias moved", 1e-5);

        // The trainer's forward on the moved bias, held as train check holds it.
        using (var model = new TrainableModel(biasPlan, biasStore, new CpuBackend(2), new TrainSelection(), ids.Length))
        {
            var trainer = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
            AssertClose(trainer, steered, $"tap {tap}: trainer on the moved bias vs managed steered", 1e-4);
            int vocab = biasPlan.Output!.VocabSize;
            for (int r = 0; r < ids.Length; r++)
            {
                Assert.Equal(Sampler.ArgMax(steered.AsSpan(r * vocab, vocab).ToArray()), Sampler.ArgMax(trainer.AsSpan(r * vocab, vocab).ToArray()));
            }
        }

        if (!GpuAvailable())
        {
            return;
        }
        // The device engine: steered against the managed steered and against itself on the moved bias, through a
        // prompt and greedy decode steps (the second step on replays the captured graph).
        using var gpu = new DecodeSession(plainPlan, plainStore) { ExactGpuPrefill = true, Steering = steering };
        using var cpu = new DecodeSession(plainPlan, plainStore) { AllowGpuEngine = false, Steering = steering };
        using var gpuBias = new DecodeSession(biasPlan, biasStore) { ExactGpuPrefill = true };
        var a = gpu.Prefill(ids).FirstRow().ToArray();
        var b = cpu.Prefill(ids).FirstRow().ToArray();
        var c2 = gpuBias.Prefill(ids).FirstRow().ToArray();
        Assert.Equal("gpu", gpu.Backend);
        Assert.Equal("gpu", gpuBias.Backend);
        for (int step = 0; ; step++)
        {
            AssertClose(a, b, $"tap {tap}, step {step}: device steered vs managed steered", 1e-3);
            AssertClose(a, c2, $"tap {tap}, step {step}: device steered vs device with the bias moved", 1e-3);
            if (step == 4)
            {
                break;
            }
            int next = Sampler.ArgMax(b);
            a = gpu.Step(next).FirstRow().ToArray();
            b = cpu.Step(next).FirstRow().ToArray();
            c2 = gpuBias.Step(next).FirstRow().ToArray();
        }
    }

    /// <summary>Absent steering, a zero addend and a clamp no row crosses leave every logit bit for bit as with none,
    /// on the managed layer path and row path, and on the device engine's layer and visit paths.</summary>
    [Theory]
    [InlineData("llama-bias")]
    [InlineData("inkling2_loop")]
    public void Nothing_Added_Changes_No_Bit(string family)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, family, "c"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int hidden = plan.HiddenSize, last = plan.Schedule.Count - 1;
        var ids = Prompt(family, 13);
        var none = new[]
        {
            new ResidualSteering(hidden, [new ResidualAddend(1, new float[hidden], 5f), new ResidualAddend(last, RandomVector(hidden, 3, 1), 0f)]),
            new ResidualSteering(hidden, [new ResidualClamp(1, RandomVector(hidden, 4, 1), -1e30f, null), new ResidualClamp(last, RandomVector(hidden, 5, 1), null, 1e30f)]),
            new ResidualSteering(hidden, [new ResidualAddend(1, RandomVector(hidden, 6, 1), 2f, ResponseOnly: true)]),   // the prompt is not the response
        };
        var plain = ManagedAll(plan, store, ids, null);
        foreach (var steering in none)
        {
            Assert.Equal(plain, ManagedAll(plan, store, ids, steering, responseStart: ids.Length));
        }
        // Set and cleared: as never set.
        using (var session = new DecodeSession(plan, store) { AllowGpuEngine = false })
        {
            session.Steering = none[0];
            session.Steering = null;
            var row = session.Prefill(ids).FirstRow().ToArray();
            Assert.Equal(plain.AsSpan(plain.Length - row.Length).ToArray(), row);
        }

        if (!GpuAvailable())
        {
            return;
        }
        using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
        Assert.True(engine is not null, why);
        engine.ExactPrefill = true;
        float[][] Run(ResidualSteering? steering)
        {
            engine.Steering = steering;
            var seq = engine.NewSequence();
            seq.ResponseStart = ids.Length;
            try
            {
                var rows = new List<float[]> { engine.Prefill(seq, ids) };
                int next = Sampler.ArgMax(rows[^1]);
                for (int s = 0; s < 3; s++)
                {
                    rows.Add(engine.Step([seq], [next])[0]);
                    next = Sampler.ArgMax(rows[^1]);
                }
                return rows.ToArray();
            }
            finally
            {
                engine.Release(seq);
            }
        }
        var baseline = Run(null);
        foreach (var steering in none.Take(2))
        {
            var got = Run(steering);
            for (int i = 0; i < baseline.Length; i++)
            {
                Assert.Equal(baseline[i], got[i]);
            }
        }
        // The response-only addend: the prompt's logits are untouched, the steps after it are not.
        var response = Run(none[2]);
        Assert.Equal(baseline[0], response[0]);
        AssertDiffers(response[1], baseline[1], $"{family}: response-only addend on the first step");
        Assert.Equal(baseline[0], Run(null)[0]);   // cleared: as before
    }

    /// <summary>The managed runtime's clamp mid-stack against Eq. 1 on the host: the layers run one at a time, the
    /// tap's rows clamped in double, the rest of the stack run on.</summary>
    [Fact]
    public void Managed_Clamp_Is_Equation_One_At_The_Tap()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, "llama-bias", "c"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var ids = Prompt("llama-bias", 17);
        const int tap = 2;
        var taps = PlainTaps(plan, store, ids);
        var v = RandomVector(plan.HiddenSize, 11, 1);
        float tau = (float)Median(Projections(taps[tap], v));
        var steering = new ResidualSteering(plan.HiddenSize, [new ResidualClamp(tap, v, tau, null)]);

        var rt = new GenericRuntime(plan, store);
        var positions = Enumerable.Range(0, ids.Length).ToArray();
        var hidden = rt.Embed(ids);
        int lifted = 0;
        for (int l = 0; l < plan.Layers.Count; l++)
        {
            hidden = rt.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
            if (l != tap)
            {
                continue;
            }
            for (int r = 0; r < hidden.Rows; r++)
            {
                var row = hidden.Data.AsSpan(r * hidden.Cols, hidden.Cols);
                double p = 0;
                for (int c = 0; c < row.Length; c++)
                {
                    p += (double)row[c] * v[c];
                }
                double m = Math.Min(p - tau, 0);
                lifted += m < 0 ? 1 : 0;
                for (int c = 0; c < row.Length; c++)
                {
                    row[c] = (float)(row[c] - v[c] * m);
                }
            }
        }
        var expected = rt.FinalNormAndHead(hidden).Data;
        Assert.InRange(lifted, 1, ids.Length - 1);
        var got = ManagedAll(plan, store, ids, steering);
        AssertClose(got, expected, "managed clamp vs Eq. 1 between layers", 1e-5);
        AssertDiffers(got, ManagedAll(plan, store, ids, null), "the clamp");
    }

    // ── the device engine ────────────────────────────────────────────────────

    /// <summary>
    /// The device engine under an addend and a clamp at several taps, against the managed runtime: a prompt and greedy
    /// steps (the decode graph captured once and replayed), every op at once, response-only ops with the response
    /// starting after the prompt; then two sequences stepping together in one batch with different response starts,
    /// each against its own managed run. And at the tap itself, the device's clamped row against Eq. 1 on the host.
    /// </summary>
    [Fact]
    public void Engine_Matches_Managed_Under_Addend_And_Clamp()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, "llama-bias", "c"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int hidden = plan.HiddenSize;
        var ids = Prompt("llama-bias", 19);
        var taps = PlainTaps(plan, store, ids);
        var cap = RandomVector(hidden, 21, 1);
        float tau = (float)Median(Projections(taps[2], cap));
        var steering = new ResidualSteering(hidden, [
            new ResidualAddend(1, RandomVector(hidden, 22, 1), (float)(0.5 * MeanNorm(taps[1]))),
            new ResidualClamp(2, cap, tau, null),
            new ResidualAddend(2, RandomVector(hidden, 23, 1), (float)(0.4 * MeanNorm(taps[2])), ResponseOnly: true),
            new ResidualClamp(3, RandomVector(hidden, 24, 1), null, (float)Median(Projections(taps[3], RandomVector(hidden, 24, 1)))),
        ]);

        List<float[]> Managed(int[] prompt, int[] steps)
        {
            using var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false, Steering = steering, ResponseStart = prompt.Length };
            var rows = new List<float[]> { cpu.Prefill(prompt).FirstRow().ToArray() };
            rows.AddRange(steps.Select(t => cpu.Step(t).FirstRow().ToArray()));
            return rows;
        }

        using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
        Assert.True(engine is not null, why);
        engine.ExactPrefill = true;
        engine.Steering = steering;

        // One sequence: greedy on the managed run.
        var greedy = new List<int>();
        var reference = Managed(ids, []);
        using (var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false, Steering = steering, ResponseStart = ids.Length })
        {
            var row = cpu.Prefill(ids).FirstRow().ToArray();
            for (int s = 0; s < 6; s++)
            {
                greedy.Add(Sampler.ArgMax(row));
                row = cpu.Step(greedy[^1]).FirstRow().ToArray();
            }
        }
        reference = Managed(ids, greedy.ToArray());
        var seq = engine.NewSequence();
        seq.ResponseStart = ids.Length;
        var mine = new List<float[]> { engine.Prefill(seq, ids) };
        foreach (int t in greedy)
        {
            mine.Add(engine.Step([seq], [t])[0]);
        }
        engine.Release(seq);
        for (int i = 0; i < mine.Count; i++)
        {
            AssertClose(mine[i], reference[i], $"one sequence, row {i}", 1e-3);
        }

        // Two sequences in one batch, the second's response starting earlier (part of its prompt is "response").
        var other = Prompt("llama-bias", 11).Reverse().ToArray();
        int otherStart = 6;
        var seqs = new[] { engine.NewSequence(), engine.NewSequence() };
        seqs[0].ResponseStart = ids.Length;
        seqs[1].ResponseStart = otherStart;
        var first = new List<float[]> { engine.Prefill(seqs[0], ids) };
        var second = new List<float[]> { engine.Prefill(seqs[1], other) };
        var steps1 = new List<int>();
        var steps2 = new List<int>();
        for (int s = 0; s < 4; s++)
        {
            steps1.Add(Sampler.ArgMax(first[^1]));
            steps2.Add(Sampler.ArgMax(second[^1]));
            var both = engine.Step(seqs, [steps1[^1], steps2[^1]]);
            first.Add(both[0]);
            second.Add(both[1]);
        }
        foreach (var s in seqs)
        {
            engine.Release(s);
        }
        var ref1 = Managed(ids, steps1.ToArray());
        List<float[]> ref2;
        using (var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false, Steering = steering, ResponseStart = otherStart })
        {
            ref2 = [cpu.Prefill(other).FirstRow().ToArray(), .. steps2.Select(t => cpu.Step(t).FirstRow().ToArray())];
        }
        for (int i = 0; i < first.Count; i++)
        {
            AssertClose(first[i], ref1[i], $"batch, sequence 0, row {i}", 1e-3);
            AssertClose(second[i], ref2[i], $"batch, sequence 1, row {i}", 1e-3);
        }

        // At the tap: the device's residual after the clamp is Eq. 1 of the device's residual before it.
        float[]? before = null, after = null;
        engine.Steering = null;
        engine.ResidualTap = (t, row) => { if (t == 2) before = row; };
        var probe = engine.NewSequence();
        engine.Prefill(probe, ids);
        engine.Release(probe);
        engine.Steering = new ResidualSteering(hidden, [new ResidualClamp(2, cap, tau, null)]);
        engine.ResidualTap = (t, row) => { if (t == 2) after = row; };
        probe = engine.NewSequence();
        engine.Prefill(probe, ids);
        engine.Release(probe);
        engine.ResidualTap = null;
        engine.Steering = null;
        double p = before!.Select((x, c) => (double)x * cap[c]).Sum();
        double m = Math.Min(p - tau, 0);
        var eq1 = before!.Select((x, c) => x - cap[c] * m).ToArray();
        for (int c = 0; c < hidden; c++)
        {
            Assert.True(Math.Abs(after![c] - eq1[c]) <= 1e-5 * (1 + Math.Abs(eq1[c])), $"element {c}: {after[c]} vs {eq1[c]}");
        }
        if (m == 0)
        {
            Assert.Equal(before, after);
        }
        _output.WriteLine($"last prompt row at tap 2: projection {p:G4}, floor {tau:G4}, {(m < 0 ? "lifted" : "kept")}");
    }

    /// <summary>The visit path (a looped model) under an addend and a clamp, against the managed row path: every
    /// position of a prompt, then greedy steps.</summary>
    [Fact]
    public void Visit_Path_Matches_Managed_Under_Addend_And_Clamp()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, "inkling2_loop", "c"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.True(plan.RunsByVisit);
        int hidden = plan.HiddenSize, visits = plan.Schedule.Count;
        var ids = Prompt("inkling2_loop", 21);
        // The managed row path's visit outputs, for the scale and the floor.
        var outputs = new Dictionary<int, List<float[]>>();
        using (var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false })
        {
            cpu.Runtime.VisitOutputCapture = (v, h) => (outputs.TryGetValue(v, out var l) ? l : outputs[v] = []).Add(h.ToArray());
            cpu.Prefill([ids[0]]);
            foreach (int t in ids.Skip(1))
            {
                cpu.Step(t);
            }
        }
        int mid = visits / 2;
        var cap = RandomVector(hidden, 31, 1);
        var midRows = new Tensor2D(outputs[mid].SelectMany(r => r).ToArray(), ids.Length, hidden);
        var steering = new ResidualSteering(hidden, [
            new ResidualAddend(1, RandomVector(hidden, 32, 1), (float)(0.5 * MeanNorm(new Tensor2D(outputs[1].SelectMany(r => r).ToArray(), ids.Length, hidden)))),
            new ResidualClamp(mid, cap, (float)Median(Projections(midRows, cap)), null),
            new ResidualAddend(visits - 1, RandomVector(hidden, 33, 1), 0.3f, ResponseOnly: true),
        ]);
        int responseStart = 15;
        var reference = new List<float[]>();
        var all = ids.ToList();
        using (var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false, Steering = steering, ResponseStart = responseStart })
        {
            reference.Add(cpu.Prefill([ids[0]]).FirstRow().ToArray());
            foreach (int t in ids.Skip(1))
            {
                reference.Add(cpu.Step(t).FirstRow().ToArray());
            }
            for (int s = 0; s < 4; s++)
            {
                all.Add(Sampler.ArgMax(reference[^1]));
                reference.Add(cpu.Step(all[^1]).FirstRow().ToArray());
            }
        }
        AssertDiffers(reference[5], ManagedAll(plan, store, ids, null).AsSpan(5 * reference[5].Length, reference[5].Length), "visit steering");

        using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var why);
        Assert.True(engine is not null, why);
        engine.ExactPrefill = true;
        engine.Steering = steering;
        var seq = engine.NewSequence();
        seq.ResponseStart = responseStart;
        var mine = engine.PrefillAll(seq, ids).ToList();
        for (int s = 0; s < 4; s++)
        {
            mine.Add(engine.Step([seq], [all[ids.Length + s]])[0]);
        }
        engine.Release(seq);
        for (int i = 0; i < mine.Count; i++)
        {
            AssertClose(mine[i], reference[i], $"visit path, position {i}", 1e-3);
        }
    }

    // ── the on-policy sampler ────────────────────────────────────────────────

    /// <summary>A steered policy scores as a steered session does (its response-only ops on the completion's rows), and
    /// a zero addend scores as no steering at all, bit for bit.</summary>
    [Fact]
    public void Token_Policy_Scores_Under_Steering()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir, "llama-bias", "c"));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int hidden = plan.HiddenSize;
        var prompt = Prompt("llama-bias", 9);
        int[] completion = [5, 17, 3, 40];
        var steering = new ResidualSteering(hidden, [new ResidualAddend(2, RandomVector(hidden, 41, 1), 1.5f, ResponseOnly: true)]);
        var zero = new ResidualSteering(hidden, [new ResidualAddend(2, new float[hidden], 1f)]);

        float[] Score(ResidualSteering? s)
        {
            using var policy = TokenPolicy.Open(plan, store, null, gpu: false, steering: s);
            return policy.Score([(prompt, completion)])[0];
        }
        var plain = Score(null);
        Assert.Equal(plain, Score(zero));
        var steered = Score(steering);
        // The first completion token is scored from the prompt's last row, which a response-only op leaves alone.
        Assert.Equal(plain[0], steered[0]);
        Assert.NotEqual(plain[1], steered[1]);

        using var session = new DecodeSession(plan, store) { AllowGpuEngine = false, Steering = steering, ResponseStart = prompt.Length };
        var logits = session.Prefill(prompt).FirstRow().ToArray();
        for (int i = 0; i < completion.Length; i++)
        {
            double lse = Math.Log(logits.Sum(x => Math.Exp(x - logits.Max()))) + logits.Max();
            Assert.Equal((float)(logits[completion[i]] - lse), steered[i], 5);
            if (i + 1 < completion.Length)
            {
                logits = session.Step(completion[i]).FirstRow().ToArray();
            }
        }
    }
}
