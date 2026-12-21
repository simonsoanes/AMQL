using System.Net;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Data-parallel training (docs/training.md, "Data-parallel"): replicas formed over loopback TCP in this process (each
/// worker a TpNode with its own backend), driven by the head's <see cref="Trainer"/>, against one node's training of the
/// same data, seed and batch.
/// </summary>
public class TrainDataParallelTests
{
    private readonly ITestOutputHelper _output;

    public TrainDataParallelTests(ITestOutputHelper output) => _output = output;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };

    internal sealed class Rig : IAsyncDisposable
    {
        private readonly TempDir _dir = new();
        private readonly List<TpNode> _nodes = [];

        public string Path { get; }
        public Vindex3Container Container { get; }
        public OperandStore Store { get; }
        public ComponentOpPlan Plan { get; }
        public DataParallelRun? Run { get; private set; }
        public IReadOnlyList<TpNode> Nodes => _nodes;

        /// <param name="write">Writes the container at the path given in place of the arch-zoo family's.</param>
        public Rig(string family, bool nvfp4 = false, Action<string, string>? write = null)
        {
            Path = System.IO.Path.Combine(_dir.Path, "c");
            if (write is not null)
            {
                write(Path, _dir.Path);
            }
            else
            {
                ModelToContainer.Encode(System.IO.Path.Combine(Zoo, family), Path, family,
                    new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
            }
            if (nvfp4)
            {
                string f32 = Path + "-f32";
                Directory.Move(Path, f32);
                Amql.Merge.QuantiseContainer.Transform(f32, Path,
                    new Amql.Merge.QuantiseOptions(Amql.Merge.Fp4Format.Nvfp4) { Rounding = Amql.Merge.Fp4Rounding.Nearest });
            }
            Container = Vindex3Container.Open(Path);
            Store = Container.CreateOperandStore();
            Plan = Planner.Plan(Container, "target", Store);
        }

        public string Scratch => _dir.Path;

        public int Vocab => Math.Min(Plan.Output!.VocabSize, 120);

        /// <summary>Starts a node per worker backend and forms the run over them.</summary>
        public async Task<DataParallelRun> Form(TrainOptions o, IReadOnlyList<Func<IBackend>> workers, ReplicaDataReader? reader = null,
            bool nvfp4Aware = false, long messageBytes = 1L << 20, StreamReplicaSettings? stream = null)
        {
            foreach (var make in workers)
            {
                _nodes.Add(TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
                {
                    Key = "sesame", Link = Tcp, Training = new TrainShardHost(make) { ReadData = reader },
                }));
            }
            Run = await DataParallelRun.FormAsync(Path, new TrainSelection(), o.SeqLen,
                new DataParallelFormOptions { Options = o, Link = Tcp, Nvfp4Aware = nvfp4Aware, MessageBytes = messageBytes, Stream = stream },
                _nodes.Select(n => new TpPeer { EndPoint = n.EndPoint }).ToList(), "sesame");
            return Run;
        }

        public TrainableModel Local(IBackend backend, int maxSeq, bool nvfp4Aware = false) =>
            new(Plan, Store, backend, new TrainSelection(), maxSeq, nvfp4Aware: nvfp4Aware);

        public async Task StopNode(int index) => await _nodes[index].DisposeAsync();

        public async ValueTask DisposeAsync()
        {
            Run?.Dispose();
            foreach (var n in _nodes)
            {
                await n.DisposeAsync();
            }
            Store.Dispose();
            Container.Dispose();
            _dir.Dispose();
        }
    }

    /// <summary>The identity tests' options (clip, decay, warm-up, accumulation and evaluation all take part), with
    /// <paramref name="accumulate"/> micro-batches of 2 a step and the data-parallel settings given.</summary>
    internal static TrainOptions Options(Optimizer optimizer = Optimizer.AdamW, int accumulate = 2, DataParallelSettings? dp = null, int steps = 4)
    {
        var o = TrainLocalIdentityTests.Options(0.05, true, []);
        o.Optimizer = optimizer;
        o.Accumulate = accumulate;
        o.Steps = steps;
        o.DataParallel = dp;
        if (optimizer == Optimizer.Sgd)
        {
            o.LearningRate = 0.05;
            o.MinLearningRate = 0.005;
        }
        return o;
    }

    internal static List<TrainSequence> TrainData(int vocab) => TrainLocalIdentityTests.Sequences(5, 10, 13, vocab);
    internal static List<TrainSequence> EvalData(int vocab) => TrainLocalIdentityTests.Sequences(6, 3, 13, vocab);

    internal static TrainState Train(TrainableModel model, string outDir, TrainOptions o, DataParallelRun? dp, int vocab,
        PauseControl? pause = null, TrainState? resume = null, Action<string, object>? log = null)
    {
        var state = resume ?? new TrainState { Model = "dp-test", Options = o };
        return new Trainer(model, state, TrainData(vocab), EvalData(vocab), outDir, log ?? ((_, _) => { })) { DataParallel = dp }
            .Run(pause ?? new PauseControl());
    }

    private static Func<IBackend> Cpu => () => new CpuBackend(2);

    /// <summary>Largest |a − b| of every trained weight, relative to its largest |a| (plus an absolute floor), and the
    /// worst seen.</summary>
    private double CompareWeights(TrainableModel expected, TrainableModel got, double tolerance, string what)
    {
        double worst = 0;
        foreach (var p in expected.Parameters.Trainable)
        {
            var a = p.Value.ToArray();
            var b = got.Parameters.Find(p.Key)!.Value.ToArray();
            double diff = 0, scale = 0;
            for (int i = 0; i < a.Length; i++)
            {
                diff = Math.Max(diff, Math.Abs((double)a[i] - b[i]));
                scale = Math.Max(scale, Math.Abs((double)a[i]));
            }
            double rel = diff / Math.Max(scale, 1e-30);
            worst = Math.Max(worst, rel);
            Assert.True(diff <= tolerance * scale + 1e-7, $"{what}: '{p.Key}' differs by {diff:G3} of its largest {scale:G3}");
        }
        _output.WriteLine($"{what}: worst weight difference {worst:G3} of the weight's largest value");
        return worst;
    }

    private double CompareLosses(TrainState expected, TrainState got, double tolerance, string what)
    {
        Assert.Equal(expected.History.Count, got.History.Count);
        double worst = 0;
        for (int i = 0; i < expected.History.Count; i++)
        {
            Assert.Equal(expected.History[i].Step, got.History[i].Step);
            Assert.Equal(expected.History[i].Tokens, got.History[i].Tokens);
            double rel = Math.Abs(expected.History[i].Loss - got.History[i].Loss) / Math.Abs(expected.History[i].Loss);
            worst = Math.Max(worst, rel);
            Assert.True(rel <= tolerance, $"{what}: step {i + 1} loss {got.History[i].Loss:R} against one node's {expected.History[i].Loss:R}");
        }
        _output.WriteLine($"{what}: losses {string.Join(", ", got.History.Select(h => h.Loss.ToString("F6")))}; worst relative difference {worst:G3}");
        return worst;
    }

    /// <summary>
    /// Step mode against one node: same data, seed and batch, four steps (clip, decay, warm-up and evaluation taking
    /// part), on the managed backend everywhere. The step's gradient is the head's share plus each worker's, added on
    /// the host in node order where one node adds the micro-batches in its backward kernels: the same terms, summed in
    /// another order, so the losses agree to ~1e-7 and the weights to ~1e-6 of their size after four AdamW steps
    /// (AdamW divides by √v̂, which turns a rounding difference in a near-zero gradient into a different fraction of a
    /// learning rate — the tensor-parallel tests reason the same: docs/tensor-parallel-training-review.md).
    /// </summary>
    [Theory]
    [InlineData("qwen3", Optimizer.AdamW, 2, new[] { 1.0, 1.0 })]                 // equal capacities: the step's two micro-batches split one each
    [InlineData("qwen3", Optimizer.AdamW, 3, new[] { 1.0, 2.0, 1.0 })]            // 6 sequences as 2, 3, 1
    [InlineData("qwen3", Optimizer.Rowan, 2, new[] { 1.0, 1.0 })]
    [InlineData("qwen3", Optimizer.Rowan, 3, new[] { 1.0, 2.0, 1.0 })]
    [InlineData("qwen3", Optimizer.SoapMuon, 2, new[] { 1.0, 1.0 })]
    [InlineData("qwen3", Optimizer.Sgd, 3, new[] { 1.0, 1.0, 1.0 })]
    [InlineData("qwen3_5-gdn", Optimizer.AdamW, 3, new[] { 0.0, 1.0, 1.0 })]      // the head trains nothing, only collates
    [InlineData("mixtral", Optimizer.AdamW, 2, new[] { 1.0, 1.0 })]               // routed experts
    public async Task Step_Mode_Matches_One_Node(string family, Optimizer optimizer, int accumulate, double[] capacities)
    {
        await using var rig = new Rig(family);
        var dpSettings = new DataParallelSettings { Capacities = [.. capacities] };
        var o = Options(optimizer, accumulate);
        using var local = rig.Local(new CpuBackend(2), o.SeqLen);
        var expected = Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);

        var od = Options(optimizer, accumulate, dpSettings);
        var dp = await rig.Form(od, Enumerable.Repeat(Cpu, capacities.Length - 1).ToList());
        using var head = rig.Local(new CpuBackend(2), o.SeqLen);
        var lines = new List<object>();
        var got = Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab, log: (kind, payload) =>
        {
            if (kind == "dp") lines.Add(payload);
        });
        Assert.True(got.Finished);
        Assert.Equal(o.Steps, lines.Count);
        CompareLosses(expected, got, 1e-5, $"{family} {optimizer} x{capacities.Length}");
        // Every worker holds the head's weights after the last step, bit for bit.
        var trainable = head.Parameters.Trainable.ToList();
        for (int w = 0; w < capacities.Length - 1; w++)
        {
            var values = dp.WorkerValues(w);
            for (int i = 0; i < trainable.Count; i++)
            {
                Assert.Equal(trainable[i].Value.ToArray(), values[i]);
            }
        }
        CompareWeights(local, head, optimizer is Optimizer.SoapMuon ? 1e-3 : 1e-4, $"{family} {optimizer} x{capacities.Length}");
    }

    /// <summary>One worker on the device (when there is one) and one on the managed backend: the device's own rounding
    /// (cuBLAS products) joins the sum, so the bound is the CUDA-against-CPU one of the trainer's own tests.</summary>
    [Fact]
    public async Task Step_Mode_With_A_Cuda_Worker_Matches_One_Node()
    {
        if (CudaBackend.TryCreate(out string? why) is not { } probe)
        {
            _output.WriteLine($"skipped: no CUDA backend ({why})");
            return;
        }
        probe.Dispose();
        await using var rig = new Rig("qwen3");
        var o = Options(Optimizer.AdamW, 3);
        using var local = rig.Local(new CpuBackend(2), o.SeqLen);
        var expected = Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);
        var od = Options(Optimizer.AdamW, 3, new DataParallelSettings());
        var dp = await rig.Form(od, [() => CudaBackend.TryCreate(out _)!, Cpu]);
        using var head = rig.Local(new CpuBackend(2), o.SeqLen);
        var got = Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        CompareLosses(expected, got, 1e-4, "qwen3 AdamW, a CUDA worker and a CPU worker");
        CompareWeights(local, head, 1e-3, "qwen3 AdamW, a CUDA worker and a CPU worker");
    }

    /// <summary>bf16 on the wire (the workers' gradients): the run trains, and stays near the f32 one.</summary>
    [Fact]
    public async Task Bf16_Gradients_Stay_Near_F32()
    {
        await using var rig = new Rig("qwen3");
        var o = Options(Optimizer.AdamW, 2);
        using var local = rig.Local(new CpuBackend(2), o.SeqLen);
        var expected = Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);
        var od = Options(Optimizer.AdamW, 2, new DataParallelSettings { Wire = "bf16" });
        var dp = await rig.Form(od, [Cpu]);
        using var head = rig.Local(new CpuBackend(2), o.SeqLen);
        var got = Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        double worst = CompareLosses(expected, got, 1e-2, "bf16 gradients");
        Assert.True(worst > 0, "bf16 rounding should show in the losses");
    }

    /// <summary>
    /// A step-mode run paused after step 2 (a PAUSE file) and resumed on new replicas ends bit-identical to an unbroken
    /// run on the same replicas (losses and weights); its checkpoint is one node's, so one node resumes it too (within
    /// the step-mode tolerance), as does another set of replicas.
    /// </summary>
    [Fact]
    public async Task Step_Mode_Pause_And_Resume_Is_Exact_And_Resumes_Anywhere()
    {
        var od = Options(Optimizer.AdamW, 2, new DataParallelSettings());
        od.SaveEvery = 1;
        TrainState unbroken;
        float[][] unbrokenWeights;
        string scratch;
        await using var keep = new Rig("qwen3");
        scratch = keep.Scratch;
        {
            await using var rig = new Rig("qwen3");
            var dp = await rig.Form(od, [Cpu]);
            using var head = rig.Local(new CpuBackend(2), od.SeqLen);
            unbroken = Train(head, Path.Combine(scratch, "unbroken"), od, dp, rig.Vocab);
            unbrokenWeights = head.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray();
        }
        string paused = Path.Combine(scratch, "paused");
        {
            await using var rig = new Rig("qwen3");
            var dp = await rig.Form(od, [Cpu]);
            using var head = rig.Local(new CpuBackend(2), od.SeqLen);
            var p = Train(head, paused, od, dp, rig.Vocab, log: (kind, payload) =>
            {
                if (kind == "step" && ((StepRecord)payload).Step == 2) File.WriteAllText(Path.Combine(paused, "PAUSE"), "");
            });
            Assert.Equal(2, p.Step);
        }
        File.Delete(Path.Combine(paused, "PAUSE"));
        string latest = Keep(Trainer.LatestCheckpoint(paused)!, keep.Scratch);
        {
            await using var rig = new Rig("qwen3");
            var dp = await rig.Form(od, [Cpu]);
            using var head = rig.Local(new CpuBackend(2), od.SeqLen);
            Trainer.Restore(head, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            var resumed = Train(head, paused, od, dp, rig.Vocab, resume: state);
            Assert.True(resumed.Finished);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
            var weights = head.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray();
            for (int i = 0; i < weights.Length; i++)
            {
                Assert.Equal(unbrokenWeights[i], weights[i]);
            }
        }
        foreach (int workers in new[] { 0, 2 })
        {
            await using var rig = new Rig("qwen3");
            var o = Options(Optimizer.AdamW, 2, workers == 0 ? null : new DataParallelSettings());
            var dp = workers == 0 ? null : await rig.Form(o, Enumerable.Repeat(Cpu, workers).ToList());
            using var head = rig.Local(new CpuBackend(2), o.SeqLen);
            Trainer.Restore(head, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            state.Options = o;
            var resumed = Train(head, Path.Combine(scratch, $"elsewhere-{workers}"), o, dp, rig.Vocab, resume: state);
            Assert.True(resumed.Finished);
            CompareLosses(unbroken, resumed, 1e-5, $"resumed on {workers + 1} replicas");
        }
    }

    /// <summary>
    /// Local SGD with K = 1, the outer optimiser <c>avg</c> at rate 1 and SGD inside is step-mode SGD: each replica steps
    /// the base by −lr·(its gradient over its own targets), and the head moves the base by the target-weighted mean of
    /// those steps, which is −lr·(the gradient over every target). Clipping is off: a replica clips its own gradient,
    /// step mode the whole step's, and those differ. The deltas pass through f32 (replica − base), so the weights agree
    /// to about a float's rounding of the update, not exactly.
    /// </summary>
    [Fact]
    public async Task Local_Sgd_Every_1_Equals_Step_Mode_Sgd()
    {
        await using var rig = new Rig("qwen3");
        var os = Options(Optimizer.Sgd, 3, new DataParallelSettings { Capacities = [1, 2, 1] });
        os.ClipNorm = 0;
        var step = await rig.Form(os, [Cpu, Cpu]);
        using var a = rig.Local(new CpuBackend(2), os.SeqLen);
        var expected = Train(a, Path.Combine(rig.Scratch, "step"), os, step, rig.Vocab);
        step.Dispose();

        await using var rig2 = new Rig("qwen3");
        var ol = Options(Optimizer.Sgd, 3, new DataParallelSettings { Capacities = [1, 2, 1], LocalSteps = 1, Outer = "avg", OuterLearningRate = 1 });
        ol.ClipNorm = 0;
        var local = await rig2.Form(ol, [Cpu, Cpu]);
        using var b = rig2.Local(new CpuBackend(2), ol.SeqLen);
        var got = Train(b, Path.Combine(rig2.Scratch, "every1"), ol, local, rig2.Vocab);
        CompareLosses(expected, got, 1e-5, "every:1 avg SGD against step-mode SGD");
        CompareWeights(a, b, 1e-5, "every:1 avg SGD against step-mode SGD");
    }

    /// <summary>
    /// Local SGD trains: on the small model's own data, 24 steps under every:4 (Nesterov outer, DiLoCo's 0.7 and 0.9;
    /// and avg at 1) take the loss down as step mode does, each replica with its own AdamW state.
    /// </summary>
    [Fact]
    public async Task Local_Sgd_Loss_Falls_Like_Step_Mode()
    {
        var results = new Dictionary<string, TrainState>();
        foreach (var (name, settings) in new (string, DataParallelSettings)[]
                 {
                     ("step", new DataParallelSettings()),
                     ("every:4 avg", new DataParallelSettings { LocalSteps = 4, Outer = "avg", OuterLearningRate = 1 }),
                     ("every:4 nesterov", new DataParallelSettings { LocalSteps = 4, Outer = "nesterov", OuterLearningRate = 0.7, OuterMomentum = 0.9 }),
                 })
        {
            await using var rig = new Rig("qwen3");
            var o = Options(Optimizer.AdamW, 2, settings, steps: 24);
            o.WarmupSteps = 2;
            o.EvalEvery = 8;
            var dp = await rig.Form(o, [Cpu]);
            using var head = rig.Local(new CpuBackend(2), o.SeqLen);
            results[name] = Train(head, Path.Combine(rig.Scratch, "run"), o, dp, rig.Vocab);
            var h = results[name].History;
            _output.WriteLine($"{name}: loss {h[0].Loss:F3} -> {h[^1].Loss:F3}, eval {results[name].BestEval:F3} (step {results[name].BestStep})");
            Assert.Equal(24, h.Count);
        }
        double first = results["step"].History[0].Loss;
        foreach (var (name, state) in results)
        {
            double last = state.History.TakeLast(4).Average(x => x.Loss);
            Assert.True(last < 0.75 * first, $"{name}: the loss fell only from {first:F3} to {last:F3}");
        }
    }

    /// <summary>Local SGD paused at a round's end and resumed on new replicas (the base, the head's and each worker's
    /// own AdamW state, and the Nesterov momentum from the checkpoint) ends bit-identical to an unbroken run.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]   // NVFP4-aware: the base is the clamped master on every side, so the resume is still exact
    public async Task Local_Sgd_Pause_And_Resume_Is_Exact(bool nvfp4)
    {
        var settings = new DataParallelSettings { LocalSteps = 2, Outer = "nesterov", OuterLearningRate = 0.7, OuterMomentum = 0.9, Capacities = [1, 2, 1] };
        var o = Options(Optimizer.AdamW, 3, settings, steps: 8);
        o.Nvfp4Aware = nvfp4;
        if (nvfp4)
        {
            o.LearningRate = 0.05;   // large enough that masters reach their blocks' range and are clamped
        }
        await using var keep = new Rig("qwen3", nvfp4);
        TrainState unbroken;
        float[][] unbrokenWeights;
        {
            await using var rig = new Rig("qwen3", nvfp4);
            var dp = await rig.Form(o, [Cpu, Cpu], nvfp4Aware: nvfp4);
            using var head = rig.Local(new CpuBackend(2), o.SeqLen, nvfp4);
            unbroken = Train(head, Path.Combine(keep.Scratch, "unbroken"), o, dp, rig.Vocab);
            unbrokenWeights = head.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray();
        }
        string paused = Path.Combine(keep.Scratch, "paused");
        {
            await using var rig = new Rig("qwen3", nvfp4);
            var dp = await rig.Form(o, [Cpu, Cpu], nvfp4Aware: nvfp4);
            using var head = rig.Local(new CpuBackend(2), o.SeqLen, nvfp4);
            var p = Train(head, paused, o, dp, rig.Vocab, log: (kind, payload) =>
            {
                if (kind == "step" && ((StepRecord)payload).Step == 3) File.WriteAllText(Path.Combine(paused, "PAUSE"), "");
            });
            Assert.Equal(4, p.Step);   // the pause waits for the round's end
        }
        File.Delete(Path.Combine(paused, "PAUSE"));
        string latest = Keep(Trainer.LatestCheckpoint(paused)!, keep.Scratch);
        Assert.True(File.Exists(Path.Combine(latest, DataParallelRun.OuterFile)));
        Assert.True(File.Exists(Path.Combine(latest, DataParallelRun.ReplicaStateFile(2))));
        {
            await using var rig = new Rig("qwen3", nvfp4);
            var dp = await rig.Form(o, [Cpu, Cpu], nvfp4Aware: nvfp4);
            dp.ResumeFrom = latest;
            using var head = rig.Local(new CpuBackend(2), o.SeqLen, nvfp4);
            Trainer.Restore(head, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            var resumed = Train(head, paused, o, dp, rig.Vocab, resume: state);
            Assert.True(resumed.Finished);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
            var weights = head.Parameters.Trainable.Select(p => p.Value.ToArray()).ToArray();
            for (int i = 0; i < weights.Length; i++)
            {
                Assert.Equal(unbrokenWeights[i], weights[i]);
            }
        }
        {
            // Fewer workers than the checkpoint's states: refused by name.
            await using var rig = new Rig("qwen3", nvfp4);
            var o1 = Options(Optimizer.AdamW, 3, new DataParallelSettings { LocalSteps = 2, Outer = "nesterov", OuterLearningRate = 0.7 }, steps: 8);
            o1.Nvfp4Aware = nvfp4;
            var dp = await rig.Form(o1, [Cpu], nvfp4Aware: nvfp4);
            dp.ResumeFrom = latest;
            using var head = rig.Local(new CpuBackend(2), o.SeqLen, nvfp4);
            var state = Trainer.ReadState(latest);
            var e = Assert.Throws<TpException>(() => Train(head, Path.Combine(keep.Scratch, "fewer"), o1, dp, rig.Vocab, resume: state));
            Assert.Contains("same number of workers", e.Message);
        }
    }

    /// <summary>
    /// NVFP4-aware local SGD (Nesterov): a run whose outer steps push masters past their blocks' range (outer rate 3),
    /// then resumed with an inner rate of 0, so no replica learns anything. Each replica's delta is then exactly 0,
    /// the outer gradient is 0 and the momentum only decays (u ← μ·u, bit for bit): the base on the head and on every
    /// worker is the clamped master, so no clamp correction rides in a delta. And the base is a fixed point of rounding.
    /// </summary>
    [Fact]
    public async Task Nvfp4_Local_Sgd_Base_Is_Clamped_So_A_Replica_That_Learns_Nothing_Moves_Nothing()
    {
        var settings = new DataParallelSettings { LocalSteps = 2, Outer = "nesterov", OuterLearningRate = 3, OuterMomentum = 0.9 };
        var o = Options(Optimizer.AdamW, 2, settings, steps: 4);
        o.Nvfp4Aware = true;
        o.LearningRate = 0.05;
        o.EvalEvery = 0;
        await using var keep = new Rig("qwen3", nvfp4: true);
        string run = Path.Combine(keep.Scratch, "run");
        {
            await using var rig = new Rig("qwen3", nvfp4: true);
            var dp = await rig.Form(o, [Cpu], nvfp4Aware: true);
            using var head = rig.Local(new CpuBackend(2), o.SeqLen, nvfp4Aware: true);
            Train(head, run, o, dp, rig.Vocab);
        }
        string latest = Keep(Trainer.LatestCheckpoint(run)!, keep.Scratch);
        float[][] before;
        await using var rig2 = new Rig("qwen3", nvfp4: true);
        var o2 = Options(Optimizer.AdamW, 2, settings, steps: 6);
        o2.Nvfp4Aware = true;
        o2.LearningRate = 0;
        o2.MinLearningRate = 0;
        o2.EvalEvery = 0;
        var dp2 = await rig2.Form(o2, [Cpu], nvfp4Aware: true);
        dp2.ResumeFrom = latest;
        using var head2 = rig2.Local(new CpuBackend(2), o2.SeqLen, nvfp4Aware: true);
        Trainer.Restore(head2, latest, moments: true);
        var trainable = head2.Parameters.Trainable.ToList();
        using (var outer = Amql.Safetensors.SafetensorsFile.Open(Path.Combine(latest, DataParallelRun.OuterFile)))
        {
            before = trainable.Select(p => outer.DecodeF32(outer.Tensors["u:" + p.Key])).ToArray();
        }
        Assert.Contains(before, u => u.Any(x => x != 0));
        var state = Trainer.ReadState(latest);
        state.StoppedBecause = null;
        state.Options = o2;
        var done = Train(head2, Path.Combine(keep.Scratch, "zero"), o2, dp2, rig2.Vocab, resume: state);
        Assert.Equal(6, done.Step);
        var after = dp2.Momentum!;
        for (int i = 0; i < trainable.Count; i++)
        {
            var expected = before[i].Select(u => (float)(0.9 * u)).ToArray();
            Assert.True(expected.AsSpan().SequenceEqual(after[i]), $"'{trainable[i].Key}': the momentum moved by more than its decay");
        }
        int clamped = 0;
        var hb = head2.Backend;
        foreach (var (p, i) in trainable.Select((p, i) => (p, i)).Where(x => x.p.Master is not null))
        {
            var basis = dp2.Base![i];
            using var master = hb.Alloc(p.Master!.Rows, p.Master.Cols);
            using var value = hb.Alloc(p.Value.Rows, p.Value.Cols);
            hb.Upload(master, basis);
            hb.Nvfp4Round(master, p.Fp4Scales!, p.Fp4Global, value);
            Assert.Equal(basis, master.ToArray());   // rounding leaves the base as it is: it is already clamped
            clamped++;
        }
        Assert.True(clamped > 0);
    }

    /// <summary>
    /// Local SGD with Nesterov, K = 1, SGD inside, pinned against a reference worked out here: each round's outer
    /// gradient is one node's SGD step from the base (g = base − step(base), which is what the target-weighted mean of
    /// the replicas' steps is), u ← μ·u + g, base ← base − lr·(g + μ·u). Two rounds, constant rate, clipping off.
    /// </summary>
    [Fact]
    public async Task Nesterov_Outer_Step_Matches_A_Hand_Reference()
    {
        const double outerLr = 0.7, mu = 0.9;
        TrainOptions Make(DataParallelSettings? dp, int steps)
        {
            var o = Options(Optimizer.Sgd, 2, dp, steps);
            o.ClipNorm = 0;
            o.Schedule = LrSchedule.Constant;
            o.WarmupSteps = 0;
            o.EvalEvery = 0;
            return o;
        }
        await using var rig = new Rig("qwen3");
        // The reference: one node, a step at a time from the base.
        using var reference = rig.Local(new CpuBackend(2), 12);
        var keys = reference.Parameters.Trainable.ToList();
        var b = reference.Backend;
        var basis = keys.Select(p => p.Value.ToArray().Select(x => (double)x).ToArray()).ToArray();
        var u = keys.Select(p => new double[p.Value.Length]).ToArray();
        TrainState? state = null;
        for (int round = 1; round <= 2; round++)
        {
            for (int i = 0; i < keys.Count; i++)
            {
                b.Upload(keys[i].Value, basis[i].Select(x => (float)x).ToArray());
            }
            var o = Make(null, round);
            if (state is not null)
            {
                state.Options = o;
                state.Finished = false;
                state.StoppedBecause = null;
            }
            state = Train(reference, Path.Combine(rig.Scratch, $"ref-{round}"), o, null, rig.Vocab, resume: state);
            for (int i = 0; i < keys.Count; i++)
            {
                var stepped = keys[i].Value.ToArray();
                var start = basis[i].Select(x => (float)x).ToArray();
                for (int j = 0; j < stepped.Length; j++)
                {
                    double g = (double)start[j] - stepped[j];
                    u[i][j] = mu * u[i][j] + g;
                    basis[i][j] = start[j] - outerLr * (g + mu * u[i][j]);
                }
            }
        }
        var od = Make(new DataParallelSettings { LocalSteps = 1, Outer = "nesterov", OuterLearningRate = outerLr, OuterMomentum = mu }, 2);
        var dp = await rig.Form(od, [Cpu]);
        using var head = rig.Local(new CpuBackend(2), 12);
        Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        double worst = 0;
        for (int i = 0; i < keys.Count; i++)
        {
            var got = head.Parameters.Find(keys[i].Key)!.Value.ToArray();
            double diff = 0, scale = 0;
            for (int j = 0; j < got.Length; j++)
            {
                diff = Math.Max(diff, Math.Abs(got[j] - basis[i][j]));
                scale = Math.Max(scale, Math.Abs(basis[i][j]));
            }
            worst = Math.Max(worst, diff / Math.Max(scale, 1e-30));
            Assert.True(diff <= 1e-5 * scale + 1e-7, $"'{keys[i].Key}' differs from the reference by {diff:G3} of {scale:G3}");
        }
        _output.WriteLine($"Nesterov against the hand reference: worst difference {worst:G3} of a weight's largest value");
    }

    /// <summary>A worker's share larger than a message goes in several (8 KB messages, 300-token sequences: two messages a share), and the
    /// run still matches one node's.</summary>
    [Fact]
    public async Task Shares_Larger_Than_A_Message_Go_In_Pieces()
    {
        await using var rig = new Rig("qwen3");
        var o = Options(Optimizer.AdamW, 2, steps: 2);
        o.SeqLen = 300;
        o.EvalEvery = 0;
        var data = TrainLocalIdentityTests.Sequences(9, 8, 300, rig.Vocab);
        // A worker's share (2 sequences) is 1,202 values; an 8 KB message carries 1,008 after its headroom.
        Assert.True(ReplicaCodec.EncodeSequences(data.Take(2).ToList()).Length > (8192 - 4096 - 64) / 4);
        using var local = rig.Local(new CpuBackend(2), o.SeqLen);
        var expected = new Trainer(local, new TrainState { Model = "dp-test", Options = o }, data, [], Path.Combine(rig.Scratch, "one"), (_, _) => { })
            .Run(new PauseControl());
        var od = Options(Optimizer.AdamW, 2, new DataParallelSettings(), steps: 2);
        od.SeqLen = 300;
        od.EvalEvery = 0;
        var dp = await rig.Form(od, [Cpu], messageBytes: 8192);
        using var head = rig.Local(new CpuBackend(2), od.SeqLen);
        var got = new Trainer(head, new TrainState { Model = "dp-test", Options = od }, data, [], Path.Combine(rig.Scratch, "dp"), (_, _) => { }) { DataParallel = dp }
            .Run(new PauseControl());
        CompareLosses(expected, got, 1e-5, "8 KB messages");
    }

    /// <summary>
    /// NVFP4-aware step mode with the head on the device and a worker on the managed backend: the worker rounds the
    /// head's masters with its own kernel, so the two backends' rounding must agree bit for bit. Skipped (and said so)
    /// only when no CUDA library is there.
    /// </summary>
    [Fact]
    public async Task Nvfp4_Codes_Agree_Between_A_Cuda_Head_And_A_Cpu_Worker()
    {
        if (CudaBackend.TryCreate(out string? why) is not { } probe)
        {
            _output.WriteLine($"skipped: no CUDA backend ({why})");
            return;
        }
        probe.Dispose();
        await using var rig = new Rig("qwen3", nvfp4: true);
        var o = Options(Optimizer.AdamW, 2, new DataParallelSettings());
        o.Nvfp4Aware = true;
        o.LearningRate = 0.05;
        var dp = await rig.Form(o, [Cpu], nvfp4Aware: true);
        using var head = rig.Local(CudaBackend.TryCreate(out _)!, o.SeqLen, nvfp4Aware: true);
        Train(head, Path.Combine(rig.Scratch, "dp"), o, dp, rig.Vocab);
        var worker = dp.WorkerValues(0);
        var trainable = head.Parameters.Trainable.ToList();
        int nvfp4 = 0;
        for (int i = 0; i < trainable.Count; i++)
        {
            Assert.Equal(trainable[i].Value.ToArray(), worker[i]);
            nvfp4 += trainable[i].Master is null ? 0 : 1;
        }
        Assert.True(nvfp4 > 0);
        _output.WriteLine($"{nvfp4} NVFP4-aware weights: the CPU worker's codes equal the CUDA head's, bit for bit");
    }

    /// <summary>
    /// <c>--dp-data local</c>: the worker reads its own file (here a reader that makes the sequences from the path's
    /// name), takes its share of each step from it in its own shuffle, and its position is checkpointed; a run paused
    /// and resumed ends bit-identical to an unbroken one.
    /// </summary>
    [Fact]
    public async Task Workers_Reading_Their_Own_Data_Train_And_Resume_Exactly()
    {
        ReplicaDataReader reader = (_, path, _, _) => TrainLocalIdentityTests.Sequences(int.Parse(Path.GetFileName(path)), 7, 13, 120);
        var settings = new DataParallelSettings { LocalData = true, Shards = ["shard/17"] };
        var o = Options(Optimizer.AdamW, 2, settings, steps: 6);
        await using var keep = new Rig("qwen3");
        TrainState unbroken;
        {
            await using var rig = new Rig("qwen3");
            var dp = await rig.Form(o, [Cpu], reader);
            using var head = rig.Local(new CpuBackend(2), o.SeqLen);
            unbroken = Train(head, Path.Combine(keep.Scratch, "unbroken"), o, dp, rig.Vocab);
            Assert.NotNull(unbroken.DataParallelCursors);
            Assert.Equal(new DataParallelCursor(1, 5), unbroken.DataParallelCursors![0]);   // 6 steps of 2 from 7 sequences
        }
        string paused = Path.Combine(keep.Scratch, "paused");
        {
            await using var rig = new Rig("qwen3");
            var dp = await rig.Form(o, [Cpu], reader);
            using var head = rig.Local(new CpuBackend(2), o.SeqLen);
            Train(head, paused, o, dp, rig.Vocab, log: (kind, payload) =>
            {
                if (kind == "step" && ((StepRecord)payload).Step == 3) File.WriteAllText(Path.Combine(paused, "PAUSE"), "");
            });
        }
        File.Delete(Path.Combine(paused, "PAUSE"));
        string latest = Keep(Trainer.LatestCheckpoint(paused)!, keep.Scratch);
        {
            await using var rig = new Rig("qwen3");
            var dp = await rig.Form(o, [Cpu], reader);
            using var head = rig.Local(new CpuBackend(2), o.SeqLen);
            Trainer.Restore(head, latest, moments: true);
            var state = Trainer.ReadState(latest);
            state.StoppedBecause = null;
            var resumed = Train(head, paused, o, dp, rig.Vocab, resume: state);
            Assert.Equal(unbroken.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)), resumed.History.Select(h => BitConverter.DoubleToInt64Bits(h.Loss)));
        }
    }

    /// <summary>NVFP4-aware weights: each replica is sent the head's masters and rounds them the head's way, so after the
    /// run every worker's codes are the head's, bit for bit; and the run matches one node's.</summary>
    [Fact]
    public async Task Nvfp4_Aware_Replicas_Hold_The_Heads_Codes()
    {
        await using var rig = new Rig("qwen3", nvfp4: true);
        var o = Options(Optimizer.AdamW, 2);
        o.Nvfp4Aware = true;
        using var local = rig.Local(new CpuBackend(2), o.SeqLen, nvfp4Aware: true);
        Assert.NotEmpty(local.Parameters.Nvfp4);
        var expected = Train(local, Path.Combine(rig.Scratch, "one"), o, null, rig.Vocab);
        var od = Options(Optimizer.AdamW, 2, new DataParallelSettings());
        od.Nvfp4Aware = true;
        var dp = await rig.Form(od, [Cpu], nvfp4Aware: true);
        using var head = rig.Local(new CpuBackend(2), o.SeqLen, nvfp4Aware: true);
        var got = Train(head, Path.Combine(rig.Scratch, "dp"), od, dp, rig.Vocab);
        CompareLosses(expected, got, 1e-5, "nvfp4-aware");
        var worker = dp.WorkerValues(0);
        var trainable = head.Parameters.Trainable.ToList();
        for (int i = 0; i < trainable.Count; i++)
        {
            Assert.Equal(trainable[i].Value.ToArray(), worker[i]);
        }
        _output.WriteLine($"{head.Parameters.Nvfp4.Count()} NVFP4-aware weights: the worker's codes are the head's");
    }

    /// <summary>What data-parallel training refuses, each by name.</summary>
    [Fact]
    public async Task Refusals_Name_What_Is_Not_Done()
    {
        await using var rig = new Rig("qwen3");
        var o = Options(Optimizer.Sven, 2, new DataParallelSettings());
        o.LearningRate = 0.1;
        var dp = await rig.Form(o, [Cpu]);
        using var head = rig.Local(new CpuBackend(2), o.SeqLen);
        Assert.Contains("--dp-sync every:K", Assert.Throws<NotSupportedException>(() => Train(head, Path.Combine(rig.Scratch, "sven"), o, dp, rig.Vocab)).Message);
        Assert.Throws<ArgumentException>(() => DataParallelRun.Weights(new DataParallelSettings { Capacities = [1, 2, 3] }, 2));
        Assert.Throws<ArgumentException>(() => DataParallelAllocation.Split(4, [0, 0]));
    }

    /// <summary>A worker lost mid-run stops the run with the failure named; the last checkpoint (one node's format in
    /// step mode) resumes on one node.</summary>
    [Fact]
    public async Task A_Lost_Worker_Stops_The_Run_And_One_Node_Resumes_It()
    {
        await using var rig = new Rig("qwen3");
        var o = Options(Optimizer.AdamW, 2, new DataParallelSettings(), steps: 6);
        o.SaveEvery = 2;
        var dp = await rig.Form(o, [Cpu]);
        using var head = rig.Local(new CpuBackend(2), o.SeqLen);
        string run = Path.Combine(rig.Scratch, "run");
        var e = Assert.ThrowsAny<Exception>(() => Train(head, run, o, dp, rig.Vocab, log: (kind, payload) =>
        {
            if (kind == "step" && ((StepRecord)payload).Step == 3) rig.StopNode(0).GetAwaiter().GetResult();
        }));
        _output.WriteLine($"{e.GetType().Name}: {e.Message}");
        Assert.IsType<TpException>(e);
        string latest = Trainer.LatestCheckpoint(run)!;
        var state = Trainer.ReadState(latest);
        Assert.Equal(2, state.Step);
        using var single = rig.Local(new CpuBackend(2), o.SeqLen);
        Trainer.Restore(single, latest, moments: true);
        state.Options.DataParallel = null;
        var resumed = Train(single, run, state.Options, null, rig.Vocab, resume: state);
        Assert.True(resumed.Finished);
    }

    /// <summary>A copy of a checkpoint outside its run (the resumed run prunes the original).</summary>
    private static string Keep(string checkpoint, string scratch)
    {
        string copy = Path.Combine(scratch, "kept-" + Path.GetFileName(checkpoint) + "-" + Guid.NewGuid().ToString("N")[..6]);
        Directory.CreateDirectory(copy);
        foreach (var file in Directory.GetFiles(checkpoint))
        {
            File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
        }
        return copy;
    }

    [Fact]
    public void Allocation_Is_The_Largest_Remainder()
    {
        Assert.Equal([2, 3, 1], DataParallelAllocation.Split(6, [1, 2, 1]));
        Assert.Equal([4, 4], DataParallelAllocation.Split(8, [1, 1]));
        Assert.Equal([0, 3, 3], DataParallelAllocation.Split(6, [0, 1, 1]));
        Assert.Equal([2, 1, 1], DataParallelAllocation.Split(4, [1, 1, 1]));
        Assert.Equal(7, DataParallelAllocation.Split(7, [0.3, 0.3, 0.4]).Sum());
        var flat = new FlatView([3, 0, 5]);
        Assert.Equal([(0, 0L, 2), (0, 2L, 1), (2, 3L, 2), (2, 5L, 2), (2, 7L, 1)], flat.Units(2).ToList());
        Assert.Equal([(0, 0L, 3), (2, 3L, 5)], flat.Units(8).ToList());
        var halves = ReplicaCodec.Encode([1f, -2.5f, 3.14159f], bf16: true);
        Assert.Equal([1f, -2.5f, 3.140625f], ReplicaCodec.Decode(halves, 3, bf16: true));
        var seqs = TrainLocalIdentityTests.Sequences(1, 3, 5, 50);
        var back = ReplicaCodec.DecodeSequences(ReplicaCodec.EncodeSequences(seqs), 3);
        Assert.Equal(seqs.Select(s => s.Tokens), back.Select(s => s.Tokens));
        Assert.Equal(seqs.Select(s => s.Learn), back.Select(s => s.Learn));
    }
}
