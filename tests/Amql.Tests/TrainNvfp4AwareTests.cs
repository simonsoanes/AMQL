using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// NVFP4-aware training (Parameter.Master): on the hybrid test model quantised to NVFP4, the forward pass reads
/// each NVFP4 weight as its master rounded to the container's codes, the gradient moves the master unchanged (the
/// straight-through estimator, checked against a plain f32 step), the weights written back are exactly the codes
/// trained (the bake loses nothing), a resumed run ends where an unbroken one does, and the CUDA rounding is the
/// host's bit for bit.
/// </summary>
public sealed class TrainNvfp4AwareTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string Nvfp4Container()
    {
        string f32 = TrainModelTests.WriteHybrid(_dir.Path);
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

    [Fact]
    public void The_Rounding_Thresholds_Are_EncodeFp4s()
    {
        var rng = new Random(1);
        var probes = new List<float> { 0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5f, 6f, 7f, 100f };
        probes.AddRange(probes.ToList().Select(p => BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(p) + 1)));
        probes.AddRange(Enumerable.Range(0, 10000).Select(_ => (float)(rng.NextDouble() * 7)));
        foreach (var a in probes)
        {
            Assert.Equal(BitPattern.DecodeFp4(BitPattern.EncodeFp4(a)), Nvfp4.NearestMagnitude(a));
        }
    }

    [Fact]
    public void Nvfp4_Weights_Load_As_Stored_And_Step_Straight_Through()
    {
        using var container = Vindex3Container.Open(Nvfp4Container());
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var cpu = new CpuBackend(2);
        using var plain = new TrainableModel(plan, store, cpu, new TrainSelection(), 16);
        using var aware = new TrainableModel(plan, store, cpu, new TrainSelection(), 16, nvfp4Aware: true);
        var fp4 = aware.Parameters.Nvfp4.ToList();
        Assert.True(fp4.Count >= 10, $"{fp4.Count} NVFP4 weights");
        Assert.All(aware.Parameters.Trainable.Where(p => p.Master is null),
            p => Assert.Null(store.RawFp4LayoutOf(p.Ref.ObjectId, p.Ref.TensorName)));
        foreach (var p in fp4)
        {
            // Loaded exactly as stored: the stored values are on the grid, so rounding leaves them.
            Assert.Equal(plain.Parameters.Find(p.Key)!.Value.ToArray(), p.Value.ToArray());
            Assert.Equal(p.Value.ToArray(), p.Master!.ToArray());
        }

        // One step of each with the same numbers: the same loss and gradients (the same weights), and the aware
        // master is where the plain step put the weight (straight through), held within its blocks' range.
        var batch = Batch();
        float w = 1f / batch.TargetCount;
        foreach (var m in new[] { plain, aware })
        {
            m.Parameters.ZeroGrads();
            m.Parameters.AllocateMoments();
        }
        Assert.Equal(plain.Step(batch, w, true), aware.Step(batch, w, true), 10);
        foreach (var (m, p) in new[] { plain, aware }.SelectMany(m => m.Parameters.Trainable.Select(p => (m, p))))
        {
            cpu.AdamW(p.Updated, p.Grad!, p.M!, p.V!, 0.05f, 0.9f, 0.95f, 1e-8f, 0f, 0.1f, 0.05f);
            p.Round(cpu);
        }
        int moved = 0;
        foreach (var p in fp4)
        {
            var stepped = plain.Parameters.Find(p.Key)!.Value.ToArray();
            var scales = p.Fp4Scales!.ToArray();
            var master = p.Master!.ToArray();
            var expected = (float[])stepped.Clone();
            var value = new float[expected.Length];
            Nvfp4.RoundMaster(expected, scales, p.Fp4Global, value);
            Assert.Equal(expected, master);
            Assert.Equal(value, p.Value.ToArray());
            var before = store.ResolveWidened(p.Ref).Values;
            moved += value.Where((v, i) => v != before[i]).Count();
        }
        Assert.True(moved > 0, "a step this large moves some codes");
    }

    private static TrainState Run(string container, string outDir, int steps, int stopAfter, bool resume, bool aware = true)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32, nvfp4Aware: aware);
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
                    Steps = steps, LearningRate = 3e-2, MinLearningRate = 1e-3, WarmupSteps = 1, Batch = 2, Accumulate = 1,
                    SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 0, Keep = 1, Nvfp4Aware = aware,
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

    [Fact]
    public void The_Patch_Is_The_Codes_Trained_And_Bakes_With_Nothing_Lost()
    {
        string path = Nvfp4Container();
        string outDir = Path.Combine(_dir.Path, "run");
        var state = Run(path, outDir, steps: 4, stopAfter: 99, resume: false);
        Assert.True(state.Finished);

        using var c = Vindex3Container.Open(path);
        using var store = c.CreateOperandStore();
        // From the checkpoint alone (masters on disk, rounded by the export) and from the model: the same patch.
        string fromCheckpoint = Path.Combine(_dir.Path, "a.safetensors"), fromModel = Path.Combine(_dir.Path, "b.safetensors");
        Trainer.ExportPatch(Trainer.LatestCheckpoint(outDir)!, store, fromCheckpoint, null);
        var plan = Planner.Plan(c, "target", store);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 32, nvfp4Aware: true);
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
            // Baked as bake-patch bakes it: every sum lands on a code of its block's own scale, nothing lost.
            fp4++;
            var elements = (byte[])raw.Elements.Clone();
            var scales = (byte[])raw.Scales.Clone();
            var r = Nvfp4.AddInPlace(elements, scales, raw.Global, raw.Rows, raw.Cols, e.Delta);
            Assert.True(r.Missed <= 1e-10 * Math.Max(r.Wanted, 1e-12), $"{e.Key}: lost {Math.Sqrt(r.Missed / Math.Max(r.Wanted, 1e-30)):P3}");
            Assert.Equal(0, r.Rescaled);
            Assert.Equal(raw.Scales, scales);
            codesMoved += (int)r.Changed;
            // And decodes to the weight the model trained.
            var baked = new ScaledMatrix(Dtype.FP4, elements, raw.Rows, raw.Cols, scales.Select(BitPattern.DecodeF8E4M3).ToArray(),
                raw.Rows, raw.Cols / 16, raw.Global).Dequant();
            Assert.Equal(model.Parameters.Find(e.Key)!.Value.ToArray(), baked);
        }
        Assert.True(fp4 >= 10);
        Assert.True(codesMoved > 0);
    }

    [Fact]
    public void A_Paused_And_Resumed_Aware_Run_Ends_Where_An_Unbroken_One_Does()
    {
        string path = Nvfp4Container();
        string straight = Path.Combine(_dir.Path, "straight"), broken = Path.Combine(_dir.Path, "broken");
        var s1 = Run(path, straight, steps: 4, stopAfter: 99, resume: false);
        Run(path, broken, steps: 4, stopAfter: 2, resume: false);
        var p2 = Run(path, broken, steps: 4, stopAfter: 99, resume: true);
        Assert.True(p2.Finished);
        Assert.True(p2.Options.Nvfp4Aware);
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(s1.History[i].Loss, p2.History[i].Loss, 6);
        }
        using var x = SafetensorsFile.Open(Path.Combine(Trainer.LatestCheckpoint(straight)!, Trainer.WeightsFile));
        using var y = SafetensorsFile.Open(Path.Combine(Trainer.LatestCheckpoint(broken)!, Trainer.WeightsFile));
        Assert.Equal("true", x.Metadata![Trainer.Nvfp4AwareKey]);
        foreach (var name in x.TensorNames)
        {
            var va = x.DecodeF32(x.Tensors[name]);
            var vb = y.DecodeF32(y.Tensors[name]);
            for (int i = 0; i < va.Length; i++)
            {
                Assert.True(Math.Abs(va[i] - vb[i]) <= 1e-6 + 1e-5 * Math.Abs(va[i]), $"{name}[{i}]: {va[i]} vs {vb[i]}");
            }
        }
    }

    [Fact]
    public void Cuda_Rounding_Is_The_Hosts()
    {
        var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        using (gpu)
        {
            var rng = new Random(3);
            const int rows = 64, cols = 256;
            var scales = Enumerable.Range(0, rows * cols / 16).Select(i => i % 17 == 0 ? 0f : BitPattern.DecodeF8E4M3((byte)rng.Next(1, 0x7F))).ToArray();
            const float global = 3.1e-4f;
            var master = Enumerable.Range(0, rows * cols)
                .Select(i => (float)((rng.NextDouble() * 2 - 1) * 8 * scales[i / 16] * global)).ToArray();
            // Exact midpoints too, where ties decide.
            for (int i = 0; i < master.Length; i += 97)
            {
                master[i] = 2.5f * scales[i / 16] * global;
            }
            var hostMaster = (float[])master.Clone();
            var hostValue = new float[master.Length];
            Nvfp4.RoundMaster(hostMaster, scales, global, hostValue);

            using var m = gpu.Alloc(rows, cols);
            using var s = gpu.Alloc(1, scales.Length);
            using var v = gpu.Alloc(rows, cols);
            gpu.Upload(m, master);
            gpu.Upload(s, scales);
            gpu.Nvfp4Round(m, s, global, v);
            Assert.Equal(hostMaster, m.ToArray());
            Assert.Equal(hostValue, v.ToArray());
        }
    }
}
