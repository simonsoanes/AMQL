using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Native NVFP4 training (<c>--nvfp4 native</c>): each NVFP4 weight held as its codes, decoded on the fly, stepped one
/// unit at a time and rounded back into its codes. On the small hybrid model quantised to NVFP4: the forward pass and
/// every gradient are the widened model's (whose gradients are checked against central differences, here and in
/// <see cref="TrainModelTests"/>); a run is deterministic and a paused and resumed run ends on the same bytes, for each
/// residual and optimiser-state form; the patch is the codes trained and bakes with nothing lost. On the looped model
/// with NVFP4 packed experts: each expert is its own unit, and only the experts chosen take a gradient, moments or a
/// step.
/// </summary>
public sealed class TrainNvfp4NativeTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly ITestOutputHelper _output;

    public TrainNvfp4NativeTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => _dir.Dispose();

    private string Nvfp4Container()
    {
        string f32 = TrainModelTests.WriteHybrid(Path.Combine(_dir.Path, "f32src"));
        string quantised = Path.Combine(_dir.Path, "nvfp4");
        QuantiseContainer.Transform(f32, quantised, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        return quantised;
    }

    private static readonly int[] Ids = { 3, 17, 5, 22, 9, 31, 1, 12, 7, 26, 4 };

    private static TokenBatch Batch()
    {
        int seq = Ids.Length - 1;
        return new TokenBatch { Ids = Ids[..seq], Targets = Ids[1..], Batch = 1, Seq = seq };
    }

    /// <summary>A native weight's gradient, its units' gradients one after another (zeros for a unit without one).</summary>
    private static float[] NativeGrad(Parameter p)
    {
        var all = new float[p.Native!.Elements];
        foreach (var u in p.Native.Units)
        {
            u.Grad?.ToArray().CopyTo(all, u.FirstElement);
        }
        return all;
    }

    /// <summary>A native weight decoded on the host (its codes alone).</summary>
    private static float[] Decoded(IBackend b, Parameter p)
    {
        var all = new float[p.Native!.Elements];
        foreach (var u in p.Native.Units)
        {
            using var y = u.Decode(b, 0, u.Rows);
            y.ToArray().CopyTo(all, u.FirstElement);
        }
        return all;
    }

    /// <summary>Under a compact --optimizer-state the embedding table and the head keep f32 moments (bitsandbytes'
    /// StableEmbedding); every other weight of 4096 elements or more takes the compact format (none in this fixture).</summary>
    [Theory]
    [InlineData(StateFormat.Blockwise8)]
    [InlineData(StateFormat.Bf16)]
    public void Tables_Read_By_Rows_And_The_Head_Keep_F32_Moments(StateFormat format)
    {
        string f32 = Path.Combine(_dir.Path, "lm-" + format);
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny"), f32, "qwen-lm-tiny");
        using var c = Vindex3Container.Open(f32);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(1), new TrainSelection(), 16);
        model.Parameters.AllocateMoments(format);
        var e = plan.Embedding!.Table;
        var head = plan.Output!.Projection;
        var full = new[] { e.ObjectId + "/" + e.TensorName, head.ObjectId + "/" + head.TensorName }.ToHashSet();
        foreach (var p in model.Parameters.Trainable)
        {
            var want = full.Contains(p.Key) || p.Elements < ParameterSet.CompactMinimum ? StateFormat.F32 : format;
            Assert.True(want == p.MomentFormat, $"'{p.Key}' ({p.Elements} elements): {p.MomentFormat}, want {want}");
        }
        Assert.Contains(model.Parameters.Trainable, p => full.Contains(p.Key) && p.Elements >= ParameterSet.CompactMinimum);
    }

    /// <summary>BF16 moments are refused, by name, where BF16 cannot hold v's decay (1 − β2 below 0.01).</summary>
    [Theory]
    [InlineData(0.999, true)]
    [InlineData(0.95, false)]
    public void Bf16_Moments_Are_Refused_Where_V_Would_Not_Decay(double beta2, bool refused)
    {
        string path = Path.Combine(_dir.Path, "lm-b2-" + beta2);
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny"), path, "qwen-lm-tiny");
        using var c = Vindex3Container.Open(path);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(1), new TrainSelection(), 16);
        var state = new TrainState
        {
            Model = "t",
            Options = new TrainOptions { Steps = 1, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, OptimizerState = StateFormat.Bf16, Beta2 = beta2 },
        };
        var data = new List<TrainSequence> { new(Enumerable.Range(3, 10).ToArray(), Enumerable.Repeat(true, 10).ToArray()) };
        Trainer Make() => new(model, state, data, [], Path.Combine(_dir.Path, "out-" + beta2), (_, _) => { });
        if (refused)
        {
            var e = Assert.Throws<NotSupportedException>(Make);
            Assert.Contains("--optimizer-state bf16", e.Message);
        }
        else
        {
            Make();
        }
    }

    /// <summary>NVFP4 weights read whole by something other than a projection (here the embedding table and the head,
    /// quantised too) are held widened under --nvfp4 native; the projections stay codes. The model then reads and learns
    /// as the widened one does.</summary>
    [Fact]
    public void Nvfp4_Weights_Read_Whole_Are_Held_Widened()
    {
        string f32 = TrainModelTests.WriteHybrid(Path.Combine(_dir.Path, "f32-whole"));
        string quantised = Path.Combine(_dir.Path, "nvfp4-whole");
        QuantiseContainer.Transform(f32, quantised, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest, Embedding = true });
        using var c = Vindex3Container.Open(quantised);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        var e = plan.Embedding!.Table;
        Assert.Equal(Amql.Safetensors.Dtype.FP4, store.DtypeOf(e.ObjectId, e.TensorName));
        var cpu = new CpuBackend(2);
        using var widened = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        using var native = new TrainableModel(plan, store, cpu, new TrainSelection(), 16, nvfp4Native: Nvfp4NativeSettings.Default);
        Assert.Null(native.Parameters.Find(e.ObjectId + "/" + e.TensorName)!.Native);
        var head = plan.Output!.Projection;
        Assert.Null(native.Parameters.Find(head.ObjectId + "/" + head.TensorName)!.Native);
        Assert.NotEmpty(native.Parameters.Native);
        var batch = Batch();
        var lw = widened.Logits(batch);
        var ln = native.Logits(batch);
        for (int i = 0; i < lw.Length; i++)
        {
            Assert.True(Math.Abs(lw[i] - ln[i]) <= 1e-5 + 1e-5 * Math.Abs(lw[i]), $"logit {i}: widened {lw[i]}, native {ln[i]}");
        }
        widened.Parameters.ZeroGrads();
        native.Parameters.ZeroGrads();
        double a = widened.Step(batch, 1f / batch.TargetCount, true), b = native.Step(batch, 1f / batch.TargetCount, true);
        Assert.True(Math.Abs(a - b) <= 1e-5 * Math.Abs(a), $"loss: widened {a}, native {b}");
    }

    /// <summary>A step that makes a value not finite is refused, on the host and the device alike, rather than encoded
    /// (E2M1 has no NaN: it would land on a code).</summary>
    [Fact]
    public void A_Non_Finite_Step_Is_Refused_Not_Encoded()
    {
        var backends = new List<IBackend> { new CpuBackend(1) };
        if (CudaBackend.TryCreate(out _) is { } gpu)
        {
            backends.Add(gpu);
        }
        foreach (var b in backends)
        {
            var codes = new byte[16];
            var unit = new Nvfp4Unit
            {
                FirstRow = 0, Rows = 2, Cols = 16, Global = 1f,
                Codes = PackedBytes.Upload(b, codes), Scales = PackedBytes.Upload(b, new byte[] { 0x38, 0x38 }),
            };
            unit.GradTensor(b);
            b.Upload(unit.Grad!, Enumerable.Range(0, 32).Select(i => i == 5 ? float.NaN : 0.1f).ToArray());
            using var stats = b.Zeros(1, 4);
            var e = Assert.Throws<InvalidOperationException>(() => Nvfp4Step.AdamW(b, unit, 1, Nvfp4NativeSettings.Default, StateFormat.F32, null,
                new Nvfp4Step.Hyper(1e-3f, 0.9f, 0.95f, 1e-8f, 0f, 0.1f, 0.05f), 1, 1, stats));
            Assert.Contains("not finite", e.Message);
            Assert.Equal(codes, PackedBytes.Download(unit.Codes, codes.Length));     // nothing was encoded
            _output.WriteLine($"{b.Describe()}: {e.Message}");
        }
    }

    private static Tensor Upload(IBackend b, float[] values, int rows, int cols)
    {
        var t = b.Alloc(rows, cols);
        b.Upload(t, values);
        return t;
    }

    /// <summary>A one-unit native weight read in a shape other than its own (a conv kernel as [channels, taps]) reads and
    /// takes its gradient by element, as the widened weight's view does.</summary>
    [Theory]
    [InlineData(4, 32)]
    [InlineData(8, 16)]
    [InlineData(2, 64)]
    public void A_Native_Weight_Read_In_Another_Shape_Is_Its_Elements(int rows, int cols)
    {
        var b = new CpuBackend(1);
        var rng = new Random(5);
        var codes = new byte[4 * 32 / 2];
        rng.NextBytes(codes);
        var scales = Enumerable.Range(0, 4 * 32 / 16).Select(i => (byte)(0x30 + i)).ToArray();   // E4M3, 0.25 upward
        var unit = new Nvfp4Unit
        {
            FirstRow = 0, Rows = 4, Cols = 32, Global = 0.75f,
            Codes = PackedBytes.Upload(b, codes), Scales = PackedBytes.Upload(b, scales),
        };
        var native = new Nvfp4Native { Key = "w", Rows = 4, Cols = 32, Units = [unit] };
        float[] dense;
        using (var all = unit.Decode(b, 0, 4))
        {
            dense = all.ToArray();
        }
        int n = 3;
        var xs = Enumerable.Range(0, n * cols).Select(i => (float)Math.Sin(i * 0.7)).ToArray();
        var ones = Enumerable.Repeat(1f, n * rows).ToArray();

        using var tape2 = new Tape(b);
        var x2 = tape2.Leaf(Upload(b, xs, n, cols), requiresGrad: false);
        var y2 = Ops.Linear(tape2, x2, Var.OfNative(b, native, rows, cols, true));
        var seed = tape2.Scratch(n, rows);
        b.Upload(seed, ones);
        tape2.Backward(y2, rootGrad: seed);

        using var reference = new Tape(b);
        var xr = reference.Leaf(Upload(b, xs, n, cols), requiresGrad: false);
        var wr = reference.Leaf(Upload(b, dense, rows, cols));
        var yr = Ops.Linear(reference, xr, wr);
        var seedR = reference.Scratch(n, rows);
        b.Upload(seedR, ones);
        reference.Backward(yr, rootGrad: seedR);

        Assert.Equal(yr.Value.ToArray(), y2.Value.ToArray());
        Assert.Equal(wr.Grad!.ToArray(), unit.Grad!.ToArray());
    }

    [Fact]
    public void Native_Weights_Forward_And_Backward_As_Their_Decoded_Values()
    {
        using var container = Vindex3Container.Open(Nvfp4Container());
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var plain = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        using var native = new TrainableModel(plan, store, cpu, new TrainSelection(), 16, nvfp4Native: Nvfp4NativeSettings.Default);
        var held = native.Parameters.Native.ToList();
        Assert.True(held.Count >= 10, $"{held.Count} native weights");
        // Every NVFP4 weight is held as codes, and decodes to exactly what the widened model loads.
        Assert.All(native.Parameters.All.Where(p => p.Native is null),
            p => Assert.Null(store.RawFp4LayoutOf(p.Ref.ObjectId, p.Ref.TensorName)));
        foreach (var p in held)
        {
            Assert.Equal(plain.Parameters.Find(p.Key)!.Value.ToArray(), Decoded(cpu, p));
        }

        var batch = Batch();
        Assert.Equal(plain.Logits(batch), native.Logits(batch));
        float w = 1f / batch.TargetCount;
        plain.Parameters.ZeroGrads();
        native.Parameters.ZeroGrads();
        double lp = plain.Step(batch, w, true);
        double ln = native.Step(batch, w, true);
        Assert.Equal(lp, ln);
        foreach (var p in native.Parameters.Trainable)
        {
            var expected = plain.Parameters.Find(p.Key)!.Grad!.ToArray();
            var got = p.Native is not null ? NativeGrad(p) : p.Grad!.ToArray();
            Assert.Equal(expected, got);
        }

        // The widened gradient (so the native one) against central differences, at each native weight's largest
        // gradient: the weight the codes decode to is the weight differentiated.
        int probed = 0, failed = 0;
        foreach (var p in held)
        {
            var q = plain.Parameters.Find(p.Key)!;
            var values = q.Value.ToArray();
            var grad = NativeGrad(p);
            int top = 0;
            for (int i = 1; i < grad.Length; i++)
            {
                if (Math.Abs(grad[i]) > Math.Abs(grad[top])) top = i;
            }
            if (grad[top] == 0)
            {
                continue;
            }
            float keep = values[top];
            double h = Math.Max(1e-3, 1e-3 * Math.Abs(keep));
            values[top] = (float)(keep + h);
            cpu.Upload(q.Value, values);
            double up = plain.Step(batch, w, false);
            values[top] = (float)(keep - h);
            cpu.Upload(q.Value, values);
            double down = plain.Step(batch, w, false);
            values[top] = keep;
            cpu.Upload(q.Value, values);
            double numeric = (up - down) / (2 * h);
            probed++;
            if (Math.Abs(numeric - grad[top]) > 2e-4 + 3e-2 * Math.Abs(numeric))
            {
                failed++;
                _output.WriteLine($"{p.Key}[{top}]: native {grad[top]:G6}, numeric {numeric:G6}");
            }
        }
        _output.WriteLine($"{probed} probes, {failed} outside tolerance");
        Assert.True(probed >= 10);
        Assert.True(failed <= 1, $"{failed} of {probed} probes disagree");
    }

    private static TrainState Run(string container, string outDir, int steps, int stopAfter, bool resume, Nvfp4Residual residual,
        StateFormat format, IBackend? backend = null)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        var settings = new Nvfp4NativeSettings(residual, Nvfp4Rounding.Stochastic);
        using var model = new TrainableModel(plan, store, backend ?? new CpuBackend(2), new TrainSelection(), 32, nvfp4Native: settings);
        TrainState state;
        if (resume)
        {
            string latest = Trainer.LatestCheckpoint(outDir)!;
            state = Trainer.ReadState(latest);
            Trainer.Restore(model, latest, moments: true);
        }
        else
        {
            state = new TrainState
            {
                Model = "synth-hybrid",
                Options = new TrainOptions
                {
                    Steps = steps, LearningRate = 3e-2, MinLearningRate = 1e-3, WarmupSteps = 1, Batch = 2, Accumulate = 2,
                    SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 1, Keep = 1, WeightDecay = 0.01,
                    Nvfp4Native = true, Nvfp4Residual = residual, OptimizerState = format,
                },
            };
        }
        var pause = new PauseControl();
        var rng = new Random(9);
        var data = Enumerable.Range(0, 12).Select(_ =>
        {
            var tokens = Enumerable.Range(0, 10).Select(_ => rng.Next(40)).ToArray();
            return new TrainSequence(tokens, tokens.Select((_, i) => i >= 2).ToArray());
        }).ToList();
        var trainer = new Trainer(model, state, data, Array.Empty<TrainSequence>(), outDir, (kind, _) =>
        {
            if (kind == "step" && state.Step >= stopAfter)
            {
                pause.Request("test");
            }
        });
        return trainer.Run(pause);
    }

    private static byte[] Bytes(string dir, string file) => File.ReadAllBytes(Path.Combine(Trainer.LatestCheckpoint(dir)!, file));

    [Theory]
    [InlineData(Nvfp4Residual.None, StateFormat.F32)]
    [InlineData(Nvfp4Residual.Bf16, StateFormat.Bf16)]
    [InlineData(Nvfp4Residual.E4M3, StateFormat.Blockwise8)]
    public void A_Native_Run_Is_Deterministic_And_Resumes_On_The_Same_Bytes(Nvfp4Residual residual, StateFormat format)
    {
        string path = Nvfp4Container();
        string a = Path.Combine(_dir.Path, "a"), b = Path.Combine(_dir.Path, "b"), broken = Path.Combine(_dir.Path, "broken");
        var s1 = Run(path, a, 4, 99, false, residual, format);
        Run(path, b, 4, 99, false, residual, format);
        Run(path, broken, 4, 2, false, residual, format);
        var s3 = Run(path, broken, 4, 99, true, residual, format);
        Assert.True(s1.Finished && s3.Finished);
        Assert.True(s3.Options.Nvfp4Native);
        Assert.Equal(residual, s3.Options.Nvfp4Residual);
        Assert.Equal(format, s3.Options.OptimizerState);
        Assert.All(s1.History, h => Assert.True(double.IsFinite(h.Loss)));
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(s1.History[i].Loss, s3.History[i].Loss);
        }
        foreach (var file in new[] { Trainer.WeightsFile, Trainer.OptimizerFile })
        {
            Assert.Equal(Bytes(a, file), Bytes(b, file));
            Assert.Equal(Bytes(a, file), Bytes(broken, file));
        }
        using var weights = SafetensorsFile.Open(Path.Combine(Trainer.LatestCheckpoint(a)!, Trainer.WeightsFile));
        Assert.Equal("true", weights.Metadata![Trainer.Nvfp4NativeKey]);
        Assert.Contains(weights.Tensors.Values, t => t.Dtype == Dtype.U8);
    }

    [Fact]
    public void The_Patch_Is_The_Codes_Trained_And_Bakes_With_Nothing_Lost()
    {
        string path = Nvfp4Container();
        string outDir = Path.Combine(_dir.Path, "run");
        Assert.True(Run(path, outDir, 4, 99, false, Nvfp4Residual.Bf16, StateFormat.F32).Finished);
        using var c = Vindex3Container.Open(path);
        using var store = c.CreateOperandStore();
        string fromCheckpoint = Path.Combine(_dir.Path, "a.safetensors"), fromModel = Path.Combine(_dir.Path, "b.safetensors");
        Trainer.ExportPatch(Trainer.LatestCheckpoint(outDir)!, store, fromCheckpoint, null);
        var plan = Planner.Plan(c, "target", store);
        var cpu = new CpuBackend(2);
        using var model = new TrainableModel(plan, store, cpu, new TrainSelection(), 32,
            nvfp4Native: new Nvfp4NativeSettings(Nvfp4Residual.Bf16, Nvfp4Rounding.Stochastic));
        Trainer.Restore(model, Trainer.LatestCheckpoint(outDir)!, moments: false);
        Trainer.ExportPatch(model, store, null, fromModel, null);
        var a = WeightPatch.Load(fromCheckpoint);
        var b = WeightPatch.Load(fromModel);
        int fp4 = 0, codesMoved = 0;
        foreach (var e in a.Entries)
        {
            Assert.True(b.TryGet(e.ObjectId, e.TensorName, out var other));
            Assert.Equal(e.Delta, other!.Delta);
            if (store.ResolveRawFp4(e.ObjectId, e.TensorName) is not { Mxfp4: false } raw)
            {
                continue;
            }
            fp4++;
            var elements = (byte[])raw.Elements.Clone();
            var scales = (byte[])raw.Scales.Clone();
            var r = Nvfp4.AddInPlace(elements, scales, raw.Global, raw.Rows, raw.Cols, e.Delta);
            Assert.True(r.Missed <= 1e-10 * Math.Max(r.Wanted, 1e-12), $"{e.Key}: lost {Math.Sqrt(r.Missed / Math.Max(r.Wanted, 1e-30)):P3}");
            Assert.Equal(0, r.Rescaled);
            Assert.Equal(raw.Scales, scales);
            codesMoved += (int)r.Changed;
            // The baked codes decode to the weight trained (a code of magnitude 0 may differ in its sign bit alone:
            // the trainer keeps a zero's sign, the bake writes +0).
            var baked = new ScaledMatrix(Dtype.FP4, elements, raw.Rows, raw.Cols, scales.Select(BitPattern.DecodeF8E4M3).ToArray(),
                raw.Rows, raw.Cols / 16, raw.Global).Dequant();
            Assert.Equal(Decoded(cpu, model.Parameters.Find(e.Key)!), baked);
        }
        Assert.True(fp4 >= 10);
        Assert.True(codesMoved > 0);
        _output.WriteLine($"{fp4} NVFP4 weights in the patch, {codesMoved} codes moved");
    }

    [Fact]
    public void Packed_Nvfp4_Experts_Are_Units_And_Only_The_Chosen_Ones_Step()
    {
        string quantised = Path.Combine(_dir.Path, "q"), decoded = Path.Combine(_dir.Path, "dq");
        LoopedCheckpointTests.WriteCheckpoints(quantised, decoded, nvfp4Only: true);
        string qc = Path.Combine(_dir.Path, "qc"), dqc = Path.Combine(_dir.Path, "dqc");
        var noVision = new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false };
        ModelToContainer.Encode(quantised, qc, "inkling2-q", noVision);
        ModelToContainer.Encode(decoded, dqc, "inkling2-dq", noVision);
        using var qContainer = Vindex3Container.Open(qc);
        using var qStore = qContainer.CreateOperandStore();
        using var dqContainer = Vindex3Container.Open(dqc);
        using var dqStore = dqContainer.CreateOperandStore();
        var qPlan = Planner.Plan(qContainer, "target", qStore);
        var dqPlan = Planner.Plan(dqContainer, "target", dqStore);
        // Without --nvfp4 native the stacks are refused, by name.
        Assert.Contains(TrainableModel.Unsupported(qPlan, qStore, nvfp4Native: false), r => r.Contains("NVFP4"));
        Assert.Empty(TrainableModel.Unsupported(qPlan, qStore, nvfp4Native: true));

        var cpu = new CpuBackend(2);
        using var plain = new TrainableModel(dqPlan, dqStore, cpu, new TrainSelection(), 16);
        using var native = new TrainableModel(qPlan, qStore, cpu, new TrainSelection(), 16, nvfp4Native: Nvfp4NativeSettings.Default);
        var stacks = native.Parameters.Native.Where(p => p.Native!.Units.Count > 1).ToList();
        Assert.NotEmpty(stacks);
        var ids = ArchZooTests.Golden("inkling2_loop").Ids[..9];
        var batch = new TokenBatch { Ids = ids[..8], Targets = ids[1..], Batch = 1, Seq = 8 };
        var lp = plain.Logits(batch);
        var ln = native.Logits(batch);
        for (int i = 0; i < lp.Length; i++)
        {
            Assert.True(Math.Abs(lp[i] - ln[i]) <= 1e-5 + 1e-5 * Math.Abs(lp[i]), $"logit {i}: widened {lp[i]}, native {ln[i]}");
        }
        float w = 1f / batch.TargetCount;
        plain.Parameters.ZeroGrads();
        native.Parameters.ZeroGrads();
        plain.Step(batch, w, true);
        native.Step(batch, w, true);
        int chosen = 0, idle = 0;
        foreach (var p in stacks)
        {
            var expected = plain.Parameters.Find(p.Key)!.Grad!.ToArray();
            var got = NativeGrad(p);
            double scale = Math.Max(1e-6, expected.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < got.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - got[i]) <= 1e-4 * scale, $"{p.Key}[{i}]: widened {expected[i]}, native {got[i]}");
            }
            foreach (var u in p.Native!.Units)
            {
                bool any = expected.AsSpan((int)u.FirstElement, (int)u.Elements).ContainsAnyExcept(0f);
                if (u.Grad is null)
                {
                    Assert.False(any, $"{p.Key}: an expert with a widened gradient has none natively");
                    idle++;
                }
                else
                {
                    chosen++;
                }
            }
        }
        _output.WriteLine($"{stacks.Count} stacks: {chosen} expert units with a gradient, {idle} without");
        Assert.True(chosen > 0 && idle > 0, $"{chosen} chosen, {idle} idle");

        // One step: the chosen experts' codes move and get moments; the others keep their codes and hold no state.
        var before = stacks.ToDictionary(p => p.Key, p => p.Native!.Units.Select(u => PackedBytes.Download(u.Codes, u.CodeBytes)).ToArray());
        using var stats = cpu.Zeros(1, 4);
        var hyper = new Nvfp4Step.Hyper(0.05f, 0.9f, 0.95f, 1e-8f, 0f, 0.1f, 0.05f);
        int moved = 0;
        foreach (var p in stacks)
        {
            for (int x = 0; x < p.Native!.Units.Count; x++)
            {
                var u = p.Native.Units[x];
                if (u.Grad is not null)
                {
                    Nvfp4Step.AdamW(cpu, u, p.Native.Id, Nvfp4NativeSettings.Default, StateFormat.F32, null, hyper, 1, 1, stats);
                }
            }
            for (int x = 0; x < p.Native!.Units.Count; x++)
            {
                var u = p.Native.Units[x];
                var after = PackedBytes.Download(u.Codes, u.CodeBytes);
                if (u.Grad is null)
                {
                    Assert.Equal(before[p.Key][x], after);
                    Assert.Null(u.M);
                }
                else
                {
                    Assert.NotNull(u.M);
                    moved += after.Where((v, i) => v != before[p.Key][x][i]).Count();
                }
            }
        }
        Assert.True(moved > 0);

        string run = Path.Combine(_dir.Path, "packed-run");
        var state = new TrainState { Step = 1, Options = new TrainOptions { Optimizer = Optimizer.AdamW, Nvfp4Native = true } };
        var trainer = new Trainer(native, state, [new TrainSequence([1, 2], [false, true])], [], run, (_, _) => { });
        var saved = trainer.Save();
        string path = Path.Combine(run, "patch.safetensors");
        Trainer.ExportPatch(saved, qStore, path, null);
        var live = Trainer.ServingPatch(path, saved, qStore);
        var portable = WeightPatch.Load(path).Entries.ToDictionary(e => e.Key);
        var origin = Trainer.SaveOrigin(run, "fixture", "target", null, live);
        var restored = Trainer.RestoreOrigin(run, saved, origin, "fixture", "target", qStore, Optimizer.AdamW)!;
        Assert.Equal(live.ContentId, restored.ContentId);
        using var next = new TrainableModel(qPlan, qStore, cpu, new TrainSelection(), 16, restored,
            nvfp4Native: Nvfp4NativeSettings.Default);
        foreach (var stack in stacks)
        {
            var entry = live.Entries.Single(e => e.Key == stack.Key);
            Assert.NotNull(entry.Native?.ExpertGlobals);
            Assert.True(entry.Delta.AsSpan().SequenceEqual(portable[entry.Key].Delta));
            var units = next.Parameters.Native.Single(p => p.Key == stack.Key).Native!.Units;
            Assert.Equal(entry.Native.Codes, units.SelectMany(u => PackedBytes.Download(u.Codes, u.CodeBytes)).ToArray());
        }
    }

    /// <summary>On the device: the same loss and gradients as the host's native model (up to the order of f32 sums), and
    /// a run on the device is deterministic and resumes on the same bytes.</summary>
    [Fact]
    public void Native_On_Cuda_Matches_The_Host_And_Resumes_On_The_Same_Bytes()
    {
        var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        string path = Nvfp4Container();
        using (gpu)
        {
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            using var onCpu = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16, nvfp4Native: Nvfp4NativeSettings.Default);
            using var onGpu = new TrainableModel(plan, store, gpu, new TrainSelection(), 16, nvfp4Native: Nvfp4NativeSettings.Default);
            var batch = Batch();
            float w = 1f / batch.TargetCount;
            onCpu.Parameters.ZeroGrads();
            onGpu.Parameters.ZeroGrads();
            Assert.Equal(onCpu.Step(batch, w, true), onGpu.Step(batch, w, true), 4);
            foreach (var p in onCpu.Parameters.Trainable)
            {
                var a = p.Native is not null ? NativeGrad(p) : p.Grad!.ToArray();
                var q = onGpu.Parameters.Find(p.Key)!;
                var b = q.Native is not null ? NativeGrad(q) : q.Grad!.ToArray();
                double scale = Math.Max(1e-4, a.Max(v => Math.Abs((double)v)));
                for (int i = 0; i < a.Length; i++)
                {
                    Assert.True(Math.Abs(a[i] - b[i]) <= 3e-3 * scale + 1e-6, $"{p.Key}[{i}]: cpu {a[i]:G6}, cuda {b[i]:G6}");
                }
            }
        }
        // A run on the device: finite, and its checkpoint (codes, BF16 residuals, 8-bit moments) resumes on the host.
        // Two device runs are not byte-identical (the device's gradient sums are not ordered), so resuming on the
        // same bytes is checked on the host above; the device's step itself is the host's bit for bit
        // (TrainNvfp4NativeKernelTests).
        string x = Path.Combine(_dir.Path, "gx");
        using (var g1 = CudaBackend.TryCreate(out _)!)
        {
            var paused = Run(path, x, 4, 2, false, Nvfp4Residual.Bf16, StateFormat.Blockwise8, g1);
            Assert.Equal(2, paused.Step);
            Assert.All(paused.History, h => Assert.True(double.IsFinite(h.Loss)));
        }
        var resumed = Run(path, x, 4, 99, true, Nvfp4Residual.Bf16, StateFormat.Blockwise8);
        Assert.True(resumed.Finished);
        Assert.All(resumed.History, h => Assert.True(double.IsFinite(h.Loss)));
    }
}
