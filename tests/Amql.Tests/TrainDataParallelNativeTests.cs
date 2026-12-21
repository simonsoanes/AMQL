using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Xunit.Abstractions;
using static Amql.Tests.TrainDataParallelTests;

namespace Amql.Tests;

/// <summary>
/// Native NVFP4 training (<c>--nvfp4 native</c>) and compact optimiser states (<c>--optimizer-state</c>) across replicas in
/// step mode (docs/training.md, "What runs together"). Every replica holds the trained weights as their codes; a worker
/// sends the gradient of each unit its share reached; the head sums them into its own (zeros for a unit its share did not
/// reach) in node order, steps each unit with the keys one node uses, and sends back the codes of the units it stepped.
/// Compared against one node's native run of the same data, seed and batch.
/// </summary>
public class TrainDataParallelNativeTests
{
    private readonly ITestOutputHelper _output;

    public TrainDataParallelNativeTests(ITestOutputHelper output) => _output = output;

    private static Func<IBackend> Cpu => () => new CpuBackend(2);

    private static TrainOptions NativeOptions(Nvfp4Residual residual, StateFormat format, int accumulate, DataParallelSettings? dp, int steps = 4)
    {
        var o = Options(Optimizer.AdamW, accumulate, dp, steps);
        (o.Nvfp4Native, o.Nvfp4Residual, o.Nvfp4Rounding, o.OptimizerState) = (true, residual, Nvfp4Rounding.Stochastic, format);
        o.LearningRate = 0.03;   // large enough that codes move in four steps
        return o;
    }

    private static TrainableModel Native(Rig rig, IBackend b, TrainOptions o) =>
        new(rig.Plan, rig.Store, b, new TrainSelection(), o.SeqLen, nvfp4Native: new Nvfp4NativeSettings(o.Nvfp4Residual, o.Nvfp4Rounding));

    /// <summary>Every trained native unit's codes, by (trained weight's index, unit).</summary>
    internal static Dictionary<(int, int), byte[]> Codes(TrainableModel model)
    {
        var result = new Dictionary<(int, int), byte[]>();
        var trainable = model.Parameters.Trainable.ToList();
        for (int i = 0; i < trainable.Count; i++)
        {
            if (trainable[i].Native is { } native)
            {
                for (int u = 0; u < native.Units.Count; u++)
                {
                    result[(i, u)] = PackedBytes.Download(native.Units[u].Codes, native.Units[u].CodeBytes);
                }
            }
        }
        return result;
    }

    /// <summary>Codes (bytes) that differ between two models, and every code byte.</summary>
    private static (long Differ, long Total) CodeDifference(Dictionary<(int, int), byte[]> a, Dictionary<(int, int), byte[]> b)
    {
        Assert.Equal(a.Keys.OrderBy(k => k), b.Keys.OrderBy(k => k));
        long differ = 0, total = 0;
        foreach (var (key, bytes) in a)
        {
            var other = b[key];
            for (int i = 0; i < bytes.Length; i++)
            {
                differ += bytes[i] != other[i] ? 1 : 0;
            }
            total += bytes.Length;
        }
        return (differ, total);
    }

    /// <summary>Codes moved from the container's by a run.</summary>
    private static long Moved(Rig rig, TrainOptions o, Dictionary<(int, int), byte[]> after)
    {
        using var fresh = Native(rig, new CpuBackend(2), o);
        return CodeDifference(Codes(fresh), after).Differ;
    }

    private static void AssertLosses(TrainState expected, TrainState got, double tolerance, ITestOutputHelper output, string what)
    {
        Assert.Equal(expected.History.Count, got.History.Count);
        double worst = 0;
        for (int i = 0; i < expected.History.Count; i++)
        {
            Assert.Equal(expected.History[i].Tokens, got.History[i].Tokens);
            double rel = Math.Abs(expected.History[i].Loss - got.History[i].Loss) / Math.Abs(expected.History[i].Loss);
            worst = Math.Max(worst, rel);
            Assert.True(rel <= tolerance, $"{what}: step {i + 1} loss {got.History[i].Loss:R} against one node's {expected.History[i].Loss:R}");
        }
        output.WriteLine($"{what}: losses {string.Join(", ", got.History.Select(h => h.Loss.ToString("F6")))}; worst relative difference {worst:G3}");
    }

    /// <summary>
    /// Step mode against one node's native run (four steps; clip, decay, warm-up and evaluation taking part). The head's
    /// gradient of a unit is the same terms one node sums, in another order where a replica runs more than one
    /// micro-batch (see TrainDataParallelTests), so the losses are held to step mode's 1e-5 and the codes, which the
    /// step writes, are compared exactly: the stochastic draw would have to land within a float's rounding of a code
    /// boundary for them to differ. Every worker holds the head's codes bit for bit after the last step.
    /// <para>One case is held looser, by measurement: BF16 moments with a replica that runs two micro-batches. BF16 keeps
    /// 8 bits of a moment, so a last-bit difference in the summed gradient flips the rounding of m or v now and then and
    /// moves that element's update by up to 2^-8 of itself, which can carry it across a stochastic-rounding boundary: 6 of
    /// 61,440 code bytes differ after four steps and the losses by 1.5e-4. The same run with f32 moments, or with BF16
    /// moments and one micro-batch a replica (the same sum order as one node), is exact. Bound: 1e-3 of the code bytes
    /// and 1e-3 on the losses.</para>
    /// </summary>
    [Theory]
    [InlineData("qwen3", Nvfp4Residual.None, StateFormat.F32, new[] { 1.0, 1.0 }, 1e-5, 0.0)]
    [InlineData("qwen3", Nvfp4Residual.None, StateFormat.F32, new[] { 1.0, 2.0, 1.0 }, 1e-5, 0.0)]
    [InlineData("qwen3", Nvfp4Residual.Bf16, StateFormat.F32, new[] { 1.0, 2.0, 1.0 }, 1e-5, 0.0)]
    [InlineData("qwen3", Nvfp4Residual.Bf16, StateFormat.Bf16, new[] { 1.0, 1.0, 1.0 }, 1e-5, 0.0)]
    [InlineData("qwen3", Nvfp4Residual.Bf16, StateFormat.Bf16, new[] { 1.0, 2.0, 1.0 }, 1e-3, 1e-3)]
    [InlineData("qwen3", Nvfp4Residual.E4M3, StateFormat.Blockwise8, new[] { 1.0, 1.0, 1.0 }, 1e-5, 0.0)]
    [InlineData("qwen3_moe", Nvfp4Residual.E4M3, StateFormat.Blockwise8, new[] { 1.0, 1.0 }, 1e-5, 0.0)]   // experts some shares reach
    [InlineData("qwen3_5-gdn", Nvfp4Residual.None, StateFormat.Blockwise8, new[] { 0.0, 1.0, 1.0 }, 1e-5, 0.0)]   // the head only collates
    public async Task Native_Step_Mode_Matches_One_Node(string family, Nvfp4Residual residual, StateFormat format, double[] capacities,
        double lossTolerance, double codeFraction)
    {
        await using var rig = new Rig(family, nvfp4: true);
        int accumulate = capacities.Length;
        var o = NativeOptions(residual, format, accumulate, null);
        using var local = Native(rig, new CpuBackend(2), o);
        Assert.NotEmpty(local.Parameters.Native.Where(p => p.Trainable));
        var expected = TrainDataParallelTests.Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);

        var od = NativeOptions(residual, format, accumulate, new DataParallelSettings { Capacities = [.. capacities] });
        var dp = await rig.Form(od, Enumerable.Repeat(Cpu, capacities.Length - 1).ToList());
        using var head = Native(rig, new CpuBackend(2), od);
        var got = TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        Assert.True(got.Finished);
        string what = $"{family} native {residual}/{format} x{capacities.Length} [{string.Join(",", capacities)}]";
        var headCodes = Codes(head);
        for (int w = 0; w < capacities.Length - 1; w++)
        {
            Assert.Equal(0, CodeDifference(headCodes, dp.WorkerCodes(w)).Differ);
        }
        var (differ, total) = CodeDifference(Codes(local), headCodes);
        long moved = Moved(rig, o, headCodes);
        _output.WriteLine($"{what}: {moved} of {total} code bytes moved by the run; {differ} differ from one node's; " +
                          $"{dp.WorkerOnlyUnits} units reached by a worker and not the head");
        AssertLosses(expected, got, lossTolerance, _output, what);
        Assert.True(moved > 0, "the run moved no code");
        Assert.True(differ <= codeFraction * total, $"{differ} of {total} code bytes differ from one node's");
    }

    /// <summary>One sequence of three tokens a share, so a share reaches few experts: some unit is reached by a
    /// worker's share and not the head's (asserted; the cases above, with longer shares, reach every expert on the
    /// head too), and it is stepped on the workers' gradient alone, as one node steps it: losses and codes are one
    /// node's.</summary>
    [Fact]
    public async Task A_Unit_Only_A_Worker_Reached_Is_Stepped_As_One_Node_Steps_It()
    {
        await using var rig = new Rig("qwen3_moe", nvfp4: true);
        TrainOptions Short(DataParallelSettings? dp)
        {
            var o = NativeOptions(Nvfp4Residual.E4M3, StateFormat.Blockwise8, 3, dp, steps: 6);
            (o.Batch, o.SeqLen) = (1, 3);
            return o;
        }
        var o = Short(null);
        using var local = Native(rig, new CpuBackend(2), o);
        var expected = TrainDataParallelTests.Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);
        var od = Short(new DataParallelSettings());
        var dp = await rig.Form(od, [Cpu, Cpu]);
        using var head = Native(rig, new CpuBackend(2), od);
        var got = TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        AssertLosses(expected, got, 1e-5, _output, "qwen3_moe short shares x3");
        var headCodes = Codes(head);
        var (differ, total) = CodeDifference(Codes(local), headCodes);
        _output.WriteLine($"{dp.WorkerOnlyUnits} units reached by a worker and not the head over 6 steps; {differ} of {total} code bytes differ from one node's");
        Assert.True(dp.WorkerOnlyUnits > 0, "no unit was reached by a worker alone: the case does not test one");
        Assert.Equal(0, differ);
    }

    /// <summary>Packed NVFP4 expert stacks (one unit an expert, inkling2_loop's layout): the replicas' shares reach
    /// different experts of a stack, and the head steps the union of them, as one node does: after two steps every code
    /// is one node's (a unit only a worker reached and the head left alone would differ). Two steps, not four: this
    /// looped, routed model turns step mode's sum-order differences into different expert choices from step 3 on, and
    /// then into different codes. That is not the codes' doing: the same run on the widened f32 checkpoint (no NVFP4)
    /// differs from one node by 0.3% in its step-4 loss (measured: 4.8109 against 4.8261), which no other model of the
    /// data-parallel tests does.</summary>
    [Fact]
    public async Task Native_Packed_Experts_Step_The_Union_Of_The_Shares()
    {
        await using var rig = new Rig("inkling2-q", write: (path, scratch) =>
        {
            string q = Path.Combine(scratch, "q"), dq = Path.Combine(scratch, "dq");
            LoopedCheckpointTests.WriteCheckpoints(q, dq, nvfp4Only: true);
            ModelToContainer.Encode(q, path, "inkling2-q", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        });
        var o = NativeOptions(Nvfp4Residual.Bf16, StateFormat.Blockwise8, 3, null, steps: 2);
        using var local = Native(rig, new CpuBackend(2), o);
        var stacks = local.Parameters.Native.Count(p => p.Trainable && p.Native!.Units.Count > 1);
        Assert.True(stacks > 0);
        int reachedByUnion = 0;
        var expected = TrainDataParallelTests.Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);
        var od = NativeOptions(Nvfp4Residual.Bf16, StateFormat.Blockwise8, 3, new DataParallelSettings(), steps: 2);
        var dp = await rig.Form(od, [Cpu, Cpu]);
        using var head = Native(rig, new CpuBackend(2), od);
        var got = TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab, log: (kind, payload) =>
        {
            if (kind == "nvfp4-step")
            {
                reachedByUnion += (int)payload.GetType().GetProperty("unitsStepped")!.GetValue(payload)!;
            }
        });
        AssertLosses(expected, got, 1e-5, _output, "inkling2 packed experts x3");
        var headCodes = Codes(head);
        for (int w = 0; w < 2; w++)
        {
            Assert.Equal(0, CodeDifference(headCodes, dp.WorkerCodes(w)).Differ);
        }
        var (differ, total) = CodeDifference(Codes(local), headCodes);
        _output.WriteLine($"{stacks} packed stacks; {reachedByUnion} units stepped over 2 steps; {dp.WorkerOnlyUnits} reached by a " +
                          $"worker and not the head; {differ} of {total} code bytes differ from one node's");
        Assert.Equal(0, differ);
        Assert.True(Moved(rig, o, headCodes) > 0);
    }

    /// <summary>A step-mode native run paused after step 2 and resumed on new replicas ends bit-identical (losses, codes,
    /// residuals and moments, as the checkpoint files hold them) to an unbroken run on the same replicas, and one node
    /// resumes its checkpoint too.</summary>
    [Fact]
    public async Task Native_Step_Mode_Pause_And_Resume_Is_Exact()
    {
        var od = NativeOptions(Nvfp4Residual.E4M3, StateFormat.Blockwise8, 2, new DataParallelSettings());
        od.SaveEvery = 1;
        await using var keep = new Rig("qwen3", nvfp4: true);
        string unbrokenDir = Path.Combine(keep.Scratch, "unbroken"), paused = Path.Combine(keep.Scratch, "paused");
        TrainState unbroken;
        {
            await using var rig = new Rig("qwen3", nvfp4: true);
            var dp = await rig.Form(od, [Cpu]);
            using var head = Native(rig, new CpuBackend(2), od);
            unbroken = TrainDataParallelTests.Train(head, unbrokenDir, od, dp, rig.Vocab);
        }
        {
            await using var rig = new Rig("qwen3", nvfp4: true);
            var dp = await rig.Form(od, [Cpu]);
            using var head = Native(rig, new CpuBackend(2), od);
            var p = TrainDataParallelTests.Train(head, paused, od, dp, rig.Vocab, log: (kind, payload) =>
            {
                if (kind == "step" && ((StepRecord)payload).Step == 2) File.WriteAllText(Path.Combine(paused, "PAUSE"), "");
            });
            Assert.Equal(2, p.Step);
        }
        File.Delete(Path.Combine(paused, "PAUSE"));
        string latest = Trainer.LatestCheckpoint(paused)!;
        string copy = Path.Combine(keep.Scratch, "at-2");
        CopyDirectory(latest, copy);
        {
            await using var rig = new Rig("qwen3", nvfp4: true);
            var dp = await rig.Form(od, [Cpu]);
            using var head = Native(rig, new CpuBackend(2), od);
            Trainer.Restore(head, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            var resumed = TrainDataParallelTests.Train(head, paused, od, dp, rig.Vocab, resume: state);
            Assert.True(resumed.Finished);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
        }
        foreach (var file in new[] { Trainer.WeightsFile, Trainer.OptimizerFile })
        {
            Assert.Equal(File.ReadAllBytes(Path.Combine(Trainer.LatestCheckpoint(unbrokenDir)!, file)),
                File.ReadAllBytes(Path.Combine(Trainer.LatestCheckpoint(paused)!, file)));
        }
        {
            // One node resumes the same checkpoint (within step mode's tolerance of the replicas' sum order).
            await using var rig = new Rig("qwen3", nvfp4: true);
            var o = NativeOptions(Nvfp4Residual.E4M3, StateFormat.Blockwise8, 2, null);
            o.SaveEvery = 1;
            using var model = Native(rig, new CpuBackend(2), o);
            Trainer.Restore(model, copy, moments: true);
            var state = Trainer.ReadState(copy);
            state.StoppedBecause = null;
            state.Options = o;
            var resumed = TrainDataParallelTests.Train(model, Path.Combine(keep.Scratch, "one"), o, null, rig.Vocab, resume: state);
            AssertLosses(unbroken, resumed, 1e-5, _output, "resumed on one node");
        }
    }

    private static void CopyDirectory(string from, string to)
    {
        Directory.CreateDirectory(to);
        foreach (var f in Directory.GetFiles(from))
        {
            File.Copy(f, Path.Combine(to, Path.GetFileName(f)));
        }
    }

    /// <summary>A compact optimiser state with f32 weights (no NVFP4): the head keeps the packed moments, the replicas only
    /// gradients, so step mode is the dense path unchanged.</summary>
    [Fact]
    public async Task Compact_State_Step_Mode_Matches_One_Node()
    {
        await using var rig = new Rig("qwen3");
        var o = Options(Optimizer.AdamW, 2);
        o.OptimizerState = StateFormat.Blockwise8;
        using var local = rig.Local(new CpuBackend(2), o.SeqLen);
        var expected = TrainDataParallelTests.Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);
        var od = Options(Optimizer.AdamW, 2, new DataParallelSettings());
        od.OptimizerState = StateFormat.Blockwise8;
        var dp = await rig.Form(od, [Cpu]);
        using var head = rig.Local(new CpuBackend(2), o.SeqLen);
        var got = TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        Assert.Contains(head.Parameters.Trainable, p => p.MomentFormat == StateFormat.Blockwise8);
        AssertLosses(expected, got, 1e-5, _output, "qwen3 8-bit moments x2");
        foreach (var p in local.Parameters.Trainable)
        {
            var a = p.Value.ToArray();
            var b = head.Parameters.Find(p.Key)!.Value.ToArray();
            double diff = a.Zip(b, (x, y) => Math.Abs((double)x - y)).Max(), scale = a.Max(x => Math.Abs((double)x));
            Assert.True(diff <= 1e-4 * scale + 1e-7, $"'{p.Key}' differs by {diff:G3} of {scale:G3}");
        }
        var values = dp.WorkerValues(0);
        var trainable = head.Parameters.Trainable.ToList();
        for (int i = 0; i < trainable.Count; i++)
        {
            Assert.Equal(trainable[i].Value.ToArray(), values[i]);
        }
    }

    /// <summary>Under local SGD each replica would keep its own packed moments and residual, and the outer step an f32
    /// base of every native weight on the head: refused, by name.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Native_And_Compact_Are_Refused_Under_Local_Sgd(bool native)
    {
        await using var rig = new Rig("qwen3", nvfp4: native);
        var settings = new DataParallelSettings { LocalSteps = 2 };
        var o = native ? NativeOptions(Nvfp4Residual.None, StateFormat.F32, 2, settings) : Options(Optimizer.AdamW, 2, settings);
        if (!native)
        {
            o.OptimizerState = StateFormat.Bf16;
            o.Beta2 = 0.95;
        }
        var e = await Assert.ThrowsAnyAsync<Exception>(async () =>
        {
            var dp = await rig.Form(o, [Cpu]);
            using var head = native ? Native(rig, new CpuBackend(2), o) : rig.Local(new CpuBackend(2), o.SeqLen);
            TrainDataParallelTests.Train(head, Path.Combine(rig.Scratch, "x"), o, dp, rig.Vocab);
        });
        _output.WriteLine(e.Message);
        Assert.Contains("step mode only", e.Message);
    }
}
