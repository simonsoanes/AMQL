using System.Reflection;
using System.Text.Json;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A LoRA's loss and gradient formed on the device (GpuEngine.LoraGrad.cs, native/amql_lora_train.cu) and the trainer
/// that runs on them (LoraTrainer.Lease.cs), on the two tiny fixtures LoraTrainerDeviceTests uses: a shared expert in a
/// four-stream gated residual (qwen4_exp-gdn-tiny, NVFP4 experts) and a dense FFN (qwen-lm-engine).
/// <para>
/// The reference for the device's backward pass is the host's (LoraTrainer.HeadLossGrad and LoraGrads) over the same
/// engine pass's captured values (LoraTrainer.DeviceForward.Run): the same forward pass, two backward passes. The
/// whole chain is also checked against the managed trainer's exact pass. Every tolerance is measured: see the output.
/// </para>
/// </summary>
[Collection("gpu")]
public sealed class LoraDeviceGradTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly bool _kvAsked = GpuEngine.KvFormatAsked;

    public LoraDeviceGradTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        if (_kvAsked)
            GpuEngine.RequestedKvFormat = _kvFormat;
        else
            AskedKvField.SetValue(null, null);
        _dir.Dispose();
    }

    private static readonly FieldInfo AskedKvField =
        typeof(GpuEngine).GetField("_askedKvFormat", BindingFlags.NonPublic | BindingFlags.Static)!;

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    // ── fixtures (as LoraTrainerDeviceTests opens them) ─────────────────

    private sealed class Model(Vindex3Container container, OperandStore store, ComponentOpPlan plan, string component) : IDisposable
    {
        public Vindex3Container Container { get; } = container;
        public OperandStore Store { get; } = store;
        public ComponentOpPlan Plan { get; } = plan;
        public string Component { get; } = component;
        public int Last => Plan.Layers.Count - 1;

        public void Dispose()
        {
            Store.Dispose();
            Container.Dispose();
        }
    }

    private Model Open(string kind)
    {
        Vindex3Container container;
        if (kind == "dense")
        {
            string lm = Path.Combine(_dir.Path, "dense");
            if (!Directory.Exists(lm))
                ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
            container = Vindex3Container.Open(lm);
        }
        else
        {
            string root = Path.Combine(_dir.Path, "se");
            string path = Path.Combine(root, "nvfp4");
            container = Vindex3Container.Open(Directory.Exists(path) ? path : LoraTrainerQuantisedTests.QuantisedContainer(root, "qwen4_exp-gdn-tiny"));
        }
        var store = container.CreateOperandStore();
        string component = kind == "dense" ? container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id : "target";
        return new Model(container, store, Planner.Plan(container, component, store), component);
    }

    private static List<LoraExample> Examples(string prefix, int count, int offset) =>
        Enumerable.Range(0, count).Select(i => new LoraExample($"{prefix}{i}",
            new[] { 5, 17, 33 + (i + offset) % 7, 60, 8 + (i + offset) % 5, 3, 11, 29, 47, 71 }, new[] { 90, 101 - (i + offset) % 3, 90, 44 })).ToList();

    private static List<LoraLayer> Loras(Model m, IEnumerable<int> layers, int seed, double bSize, int rank = 4, double alpha = 8)
    {
        var rng = new Random(seed);
        return layers.Select(l =>
        {
            var site = LoraTrainer.SiteOf(m.Plan, l, out var why) ?? throw new InvalidOperationException(why);
            int inter = site.Ffn.IntermediateSize, hidden = m.Plan.HiddenSize;
            double bound = Math.Sqrt(3.0 / inter);
            return new LoraLayer
            {
                Layer = l, Down = site.Ffn.Down, Hidden = hidden, Inter = inter, Rank = rank, Scale = alpha / rank,
                A = Enumerable.Range(0, rank * inter).Select(_ => (float)((rng.NextDouble() * 2 - 1) * bound)).ToArray(),
                B = Enumerable.Range(0, hidden * rank).Select(_ => (float)((rng.NextDouble() * 2 - 1) * bSize)).ToArray(),
            };
        }).ToList();
    }

    private static readonly MethodInfo LoraGradsMethod =
        typeof(LoraTrainer).GetMethod("LoraGrads", BindingFlags.NonPublic | BindingFlags.Static)!;

    private static T Field<T>(LoraTrainer.DeviceForward d, string name) =>
        (T)typeof(LoraTrainer.DeviceForward).GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(d)!;

    /// <summary>The managed session (for the host's backward pass and the exact reference) and the engine's forward
    /// pass with the LoRAs beside its weights, over the same factor arrays.</summary>
    private sealed class Pair : IDisposable
    {
        public required Model M;
        public required List<LoraLayer> Loras;
        public required DecodeSession Session;
        public required LoraTrainer.DeviceForward Device;
        public required GpuEngine Engine;
        public required DeviceLora Lora;
        public required GpuSequence Seq;
        public required LoraTraining Work;
        public GenericRuntime Rt => Session.Runtime;

        public void Dispose()
        {
            Engine.EndLoraTraining(Work);
            Device.Dispose();
            Session.Dispose();
        }
    }

    private Pair OpenPair(Model m, List<LoraLayer> loras, bool exact)
    {
        if (exact)
            GpuEngine.RequestedKvFormat = "f32";
        else
            AskedKvField.SetValue(null, null);
        var session = LoraTrainer.OpenSession(m.Plan, m.Store, null, loras);
        var device = LoraTrainer.DeviceForward.Open(m.Plan, m.Store, null, loras);
        var engine = Field<GpuEngine>(device, "_engine");
        if (exact)
            engine.ExactPrefill = true;
        var lora = Field<DeviceLora>(device, "_lora");
        return new Pair
        {
            M = m, Loras = loras, Session = session, Device = device, Engine = engine, Lora = lora,
            Seq = Field<GpuSequence>(device, "_seq"), Work = engine.BeginLoraTraining(lora),
        };
    }

    private static LoraPassResult DevicePass(Pair p, LoraExample e, bool grad, double weight = 1.0)
    {
        p.Engine.UpdateLora(p.Lora, LoraTrainer.DeviceTargets(p.Loras));
        p.Engine.Reset(p.Seq);
        return p.Engine.LoraPass(p.Seq, p.Work, LoraTrainer.Tokens(e), e.Prompt.Length - 1, e.Completion, weight, grad);
    }

    private static double Norm(IEnumerable<float> v) => Math.Sqrt(v.Sum(x => (double)x * x));

    private static double RelErr(float[] got, float[] want) =>
        Math.Sqrt(got.Zip(want, (x, y) => ((double)x - y) * ((double)x - y)).Sum()) / Math.Max(1e-30, Norm(want));

    private static JsonSerializerOptions LogJson { get; } = new()
    {
        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    // ── 1. the device's loss and gradient against the host's, the same forward pass ──────────────────

    // Same captured values, two backward passes: the device's f32 GEMMs and double reductions against the host's
    // loops. Relative, per example (loss) and per layer (L2 of dA, dB): measured up to 5.0e-8 (loss) and 4.3e-7
    // (gradient) on both fixtures, at f32 and at the trainer's precision alike, since the forward pass is shared.
    private const double SamePassLossTol = 2e-7, SamePassGradTol = 2e-6;

    // Against the managed trainer's exact pass: as LoraTrainerDeviceTests measured for the engine's forward pass
    // (f32 prompt and KV: 2.1e-6 in the gradient; as the trainer runs it, BF16 prompt activations, up to 2.2e-2).
    private const double ManagedGradTolExact = 1e-5, ManagedGradTolBf16 = 5e-2, ManagedLossTolBf16 = 2.5e-3;

    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void Device_Losses_And_Gradients_Match_The_Hosts(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        int last = m.Last, lower = 1;
        var examples = Examples("g", 3, 0);
        var capture = new HashSet<int> { lower, last };
        foreach (double bSize in new[] { 0.0, 0.05 })
        {
            foreach (bool exact in new[] { true, false })
            {
                var loras = Loras(m, [lower, last], seed: 7, bSize: bSize);
                using var p = OpenPair(m, loras, exact);
                string mode = exact ? "f32 prompt, f32 KV" : "as the trainer runs it (BF16 prompt, container KV)";
                var host = loras.Select(l => (A: new float[l.A.Length], B: new float[l.B.Length])).ToList();
                var managed = loras.Select(l => (A: new float[l.A.Length], B: new float[l.B.Length])).ToList();
                int rowsTotal = 0;
                double worstLoss = 0, worstManagedLoss = 0;
                p.Engine.ClearLoraGrads(p.Work);
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var device = new List<LoraPassResult>();
                foreach (var e in examples)
                    device.Add(DevicePass(p, e, grad: true));
                double deviceSeconds = sw.Elapsed.TotalSeconds;
                var dg = p.Engine.ReadLoraGrads(p.Work);
                sw.Restart();
                for (int i = 0; i < examples.Count; i++)
                {
                    var e = examples[i];
                    // The host's backward pass over the same engine pass's captured values.
                    var upper = p.Device.Run(e, capture);
                    var (hostLoss, dx) = LoraTrainer.HeadLossGrad(p.Rt, m.Plan, upper.Final, e.Completion, 1.0, true);
                    LoraGradsMethod.Invoke(null, [p.Rt, m.Plan, upper, dx!, upper.Final.Rows, m.Plan.HiddenSize, loras, host]);
                    double d = Math.Abs(device[i].Loss - hostLoss) / hostLoss;
                    worstLoss = Math.Max(worstLoss, d);
                    // The host's argmax of the same logits.
                    var logits = p.Rt.FinalNormAndHead(upper.Final.Clone());
                    for (int r = 0; r < logits.Rows; r++)
                        Assert.Equal(Sampler.ArgMax(logits.Row(r)), device[i].ArgMax[r]);
                    // The managed trainer's own pass, every layer from the embedding.
                    var exactUpper = ManagedUpper(p.Rt, e, capture);
                    var (managedLoss, mdx) = LoraTrainer.HeadLossGrad(p.Rt, m.Plan, exactUpper.Final, e.Completion, 1.0, true);
                    LoraGradsMethod.Invoke(null, [p.Rt, m.Plan, exactUpper, mdx!, exactUpper.Final.Rows, m.Plan.HiddenSize, loras, managed]);
                    worstManagedLoss = Math.Max(worstManagedLoss, Math.Abs(device[i].Loss - managedLoss) / managedLoss);
                    rowsTotal += e.Completion.Length;
                }
                _out.WriteLine($"{kind}, B ±{bSize}, {mode}: per-example loss vs host (same pass) worst {worstLoss:E3}, vs managed {worstManagedLoss:E3}; " +
                               $"device passes {deviceSeconds * 1000:F1} ms, host backward and managed reference {sw.Elapsed.TotalMilliseconds:F0} ms");
                Assert.True(worstLoss <= SamePassLossTol, $"{kind} {mode}: device loss vs host {worstLoss:E3}");
                if (!exact)
                    Assert.True(worstManagedLoss <= ManagedLossTolBf16, $"{kind} {mode}: device loss vs managed {worstManagedLoss:E3}");
                for (int i = 0; i < loras.Count; i++)
                {
                    var (a, b) = dg[loras[i].Layer];
                    double ea = RelErr(a, host[i].A), eb = RelErr(b, host[i].B);
                    double ma = RelErr(a, managed[i].A), mb = RelErr(b, managed[i].B);
                    _out.WriteLine($"  layer {loras[i].Layer}{(loras[i].Layer == last ? " (last)" : "")}: |dB| {Norm(host[i].B):E3}; vs host (same pass) dA {(bSize == 0 ? "n/a (B = 0)" : ea.ToString("E3"))}, " +
                                   $"dB {eb:E3}; vs managed dA {(bSize == 0 ? "n/a" : ma.ToString("E3"))}, dB {mb:E3}");
                    Assert.True(eb <= SamePassGradTol, $"{kind} layer {loras[i].Layer} ({mode}): dB vs host {eb:E3}");
                    if (bSize > 0)
                        Assert.True(ea <= SamePassGradTol, $"{kind} layer {loras[i].Layer} ({mode}): dA vs host {ea:E3}");
                    double tol = exact ? ManagedGradTolExact : ManagedGradTolBf16;
                    Assert.True(mb <= tol, $"{kind} layer {loras[i].Layer} ({mode}): dB vs managed {mb:E3}");
                    if (bSize > 0)
                        Assert.True(ma <= tol, $"{kind} layer {loras[i].Layer} ({mode}): dA vs managed {ma:E3}");
                }

                // A weighted pass adds its weight's multiple; a pass without a gradient adds nothing.
                p.Engine.ClearLoraGrads(p.Work);
                DevicePass(p, examples[0], grad: true, weight: 2.5);
                DevicePass(p, examples[1], grad: false);
                var weighted = p.Engine.ReadLoraGrads(p.Work);
                p.Engine.ClearLoraGrads(p.Work);
                DevicePass(p, examples[0], grad: true);
                var single = p.Engine.ReadLoraGrads(p.Work);
                Assert.True(RelErr(weighted[last].B, single[last].B.Select(x => x * 2.5f).ToArray()) <= 1e-6);

                if (!exact && bSize > 0)
                {
                    // A step's passes, timed: the device's own backward pass against the engine's forward pass with
                    // the host's backward pass (the trainer's device mode before), warm, 20 rounds.
                    const int rounds = 20;
                    var t = System.Diagnostics.Stopwatch.StartNew();
                    for (int k = 0; k < rounds; k++)
                    {
                        foreach (var e in examples)
                            DevicePass(p, e, grad: true);
                        p.Engine.ReadLoraGrads(p.Work);
                    }
                    double deviceMs = t.Elapsed.TotalMilliseconds / rounds;
                    var scratch = loras.Select(l => (A: new float[l.A.Length], B: new float[l.B.Length])).ToList();
                    t.Restart();
                    for (int k = 0; k < rounds; k++)
                    {
                        foreach (var e in examples)
                        {
                            var upper = p.Device.Run(e, capture);
                            var (_, dx) = LoraTrainer.HeadLossGrad(p.Rt, m.Plan, upper.Final, e.Completion, 1.0, true);
                            LoraGradsMethod.Invoke(null, [p.Rt, m.Plan, upper, dx!, upper.Final.Rows, m.Plan.HiddenSize, loras, scratch]);
                        }
                    }
                    double hostMs = t.Elapsed.TotalMilliseconds / rounds;
                    _out.WriteLine($"  a step of {examples.Count} examples, two layers: device backward {deviceMs:F2} ms; engine forward with the host's backward {hostMs:F2} ms");
                }
            }
        }
    }

    /// <summary>The trainer's managed pass from the embedding (LoraTrainerDeviceTests.ManagedUpper).</summary>
    private static LoraTrainer.Upper ManagedUpper(GenericRuntime rt, LoraExample e, ISet<int> capture)
    {
        int rowStart = e.Prompt.Length - 1, rows = e.Completion.Length;
        var inputs = new Dictionary<int, Tensor2D>();
        var gates = new Dictionary<int, Tensor2D>();
        rt.ResetKvCache();
        rt.FfnInputCapture = (layer, hf) =>
        {
            if (capture.Contains(layer))
                inputs[layer] = LoraTrainer.Slice(hf, rowStart, rows);
        };
        rt.FfnWriteGateCapture = (layer, g) =>
        {
            if (capture.Contains(layer))
                gates[layer] = LoraTrainer.Slice(g, rowStart, rows);
        };
        try
        {
            var tokens = LoraTrainer.Tokens(e);
            var positions = Enumerable.Range(0, tokens.Length).ToArray();
            var x = rt.Embed(tokens);
            for (int l = 0; l < rt.Plan.Layers.Count; l++)
                x = rt.RunLayerInternal(x, l, positions, positions, appendKv: true);
            return new LoraTrainer.Upper(LoraTrainer.Slice(x, rowStart, rows), inputs, gates);
        }
        finally
        {
            rt.FfnInputCapture = null;
            rt.FfnWriteGateCapture = null;
            rt.ResetKvCache();
        }
    }

    // ── 2. the gradient check on the device loss ──────────────────────

    /// <summary>A central difference of the device loss (head at f32) along unit directions of the last layer's B,
    /// against the device gradient: the last layer's gradient is the whole chain, so the ratio is 1 to rounding.</summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void The_Last_Layers_Gradient_Check_On_The_Device_Loss_Is_One(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var examples = Examples("c", 3, 1);
        foreach (bool exact in new[] { true, false })
        {
            foreach (double bSize in new[] { 0.0, 0.05 })
            {
                var loras = Loras(m, [m.Last], seed: 9, bSize: bSize);
                using var p = OpenPair(m, loras, exact);
                int rowsTotal = examples.Sum(e => e.Completion.Length);
                double Loss() => examples.Sum(e => DevicePass(p, e, false).Loss) / rowsTotal;
                p.Engine.ClearLoraGrads(p.Work);
                foreach (var e in examples)
                    DevicePass(p, e, true);
                var g = p.Engine.ReadLoraGrads(p.Work)[m.Last].B.Select(x => x / rowsTotal).ToArray();
                double loss = Loss();
                var rng = new Random(31);
                var l = loras[0];
                for (int c = 0; c < 4; c++)
                {
                    float[] dir = c % 2 == 1 ? g : Enumerable.Range(0, g.Length).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
                    double dn = Norm(dir);
                    dir = dir.Select(x => (float)(x / dn)).ToArray();
                    double predicted = g.Zip(dir, (x, y) => (double)x * y).Sum();
                    double h = 1e-2;
                    var saved = (float[])l.B.Clone();
                    for (int j = 0; j < l.B.Length; j++) l.B[j] = saved[j] + (float)(h * dir[j]);
                    double plus = Loss();
                    for (int j = 0; j < l.B.Length; j++) l.B[j] = saved[j] - (float)(h * dir[j]);
                    double minus = Loss();
                    Array.Copy(saved, l.B, saved.Length);
                    double measured = (plus - minus) / (2 * h);
                    // f32 rounding of the per-row losses' sum alone: two ulps of an order-1 loss over the 2h step.
                    double floor = 2 * Math.Max(loss, 1) * Math.Pow(2, -23) / (2 * h);
                    _out.WriteLine($"{kind} {(exact ? "f32 prompt/KV" : "trainer precision")} B ±{bSize} {(c % 2 == 1 ? "gradient" : "random  ")}: " +
                                   $"predicted {predicted:E5}, measured {measured:E5}, ratio {predicted / measured:F5} (floor {floor:E1})");
                    Assert.True(Math.Abs(predicted - measured) <= 2e-3 * Math.Abs(measured) + floor,
                        $"{kind}: device gradient check, predicted {predicted}, measured {measured}");
                }
            }
        }
    }

    // ── 3. exactness from the same pass ───────────────────────────────

    /// <summary>A greedy decode on the engine with the LoRA as it is.</summary>
    private static int[] Greedy(Pair p, int[] prompt, int max)
    {
        p.Engine.UpdateLora(p.Lora, LoraTrainer.DeviceTargets(p.Loras));
        p.Engine.Reset(p.Seq);
        var logits = p.Engine.Prefill(p.Seq, prompt);
        var output = new List<int>();
        while (output.Count < max)
        {
            output.Add(Sampler.ArgMax(logits));
            if (output.Count < max)
                logits = p.Engine.Step(new[] { p.Seq }, new[] { output[^1] })[0];
        }
        return output.ToArray();
    }

    /// <summary>
    /// The teacher-forced pass's argmax against a real greedy decode, example by example: the decode reproduces the
    /// completion exactly iff every row's argmax is its target, and where it does not, its first wrong token is at
    /// the first row whose argmax is wrong, and is that argmax. Untrained factors (B = 0 and a random B, neither
    /// exact) and factors trained to say one completion (exact on it, not on the others).
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void Exactness_From_The_Teacher_Forced_Pass_Is_The_Greedy_Decodes(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var memo = new LoraExample("memo", [5, 17, 33, 60, 8, 3, 11, 29, 47, 71], [90, 44, 101, 12, 90, 71]);
        AskedKvField.SetValue(null, null);
        var report = LoraTrainer.Train(m.Container, m.Component, [memo], [], new LoraTrainOptions
        {
            Steps = 150, Rank = 4, LearningRate = 2e-2, GradChecks = 0, EvalEvery = 10, TargetLoss = 0.05, Layers = [m.Last], Seed = 13,
            ExtraDecodeTokens = 0, DeviceForward = true,
        }, _ => { });
        Assert.True(report.TrainAfter[0].Exact, "the trained adapter says the completion");
        var cases = Examples("x", 6, 0).Append(memo).ToList();
        int agreeing = 0, exactSeen = 0, missSeen = 0;
        foreach (var (name, loras) in new[]
                 {
                     ("B = 0", Loras(m, [m.Last], seed: 3, bSize: 0)), ("random B", Loras(m, [m.Last], seed: 3, bSize: 0.2)),
                     ("trained", report.Layers.ToList()),
                 })
        {
            using var p = OpenPair(m, loras, exact: false);
            foreach (var e in cases)
            {
                var pass = DevicePass(p, e, false);
                int firstWrong = pass.FirstWrong(e.Completion);
                var decoded = Greedy(p, e.Prompt, e.Completion.Length);
                int decodeWrong = -1;
                for (int t = 0; t < e.Completion.Length; t++)
                {
                    if (decoded[t] != e.Completion[t])
                    {
                        decodeWrong = t;
                        break;
                    }
                }
                _out.WriteLine($"{kind} {name} {e.Id}: argmax [{string.Join(",", pass.ArgMax)}] first wrong {firstWrong}; decoded [{string.Join(",", decoded)}] first wrong {decodeWrong}");
                Assert.Equal(decodeWrong, firstWrong);
                if (firstWrong >= 0)
                {
                    Assert.Equal(decoded[firstWrong], pass.ArgMax[firstWrong]);
                    missSeen++;
                }
                else
                {
                    exactSeen++;
                }
                agreeing++;
            }
        }
        _out.WriteLine($"{kind}: {agreeing} cases agree, {exactSeen} exact, {missSeen} not");
        Assert.True(exactSeen > 0 && missSeen > 0);
    }

    // ── 4. training on a lent engine ──────────────────────────────────

    /// <summary>Steps an owner's sequence greedily, keeping each step's logits.</summary>
    private sealed class Owner(GpuEngine engine, int[] prompt)
    {
        private readonly GpuSequence _seq = engine.NewSequence();
        private float[] _logits = [];
        public readonly List<float[]> Logits = new();

        public void Start()
        {
            engine.Reset(_seq);
            Logits.Clear();
            _logits = engine.Prefill(_seq, prompt);
            Logits.Add(_logits);
        }

        public void Step()
        {
            _logits = engine.Step(new[] { _seq }, new[] { Sampler.ArgMax(_logits) })[0];
            Logits.Add(_logits);
        }

        public void Release() => engine.Release(_seq);
    }

    private (LoraTrainReport Report, List<JsonElement> Log) TrainLent(LoraEngineLease lease, LoraTrainOptions options,
        IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, CancellationToken cancel = default)
    {
        var log = new List<JsonElement>();
        var report = LoraTrainer.Train(lease, train, eval, options, entry => log.Add(JsonSerializer.SerializeToElement(entry, LogJson)), cancel);
        return (report, log);
    }

    /// <summary>
    /// The server's case: an engine with a sequence of its owner's mid-decode, lent to the trainer, the owner's steps
    /// run between the trainer's turns. The owner's sequence goes on bit for bit as it does with no training in
    /// between; afterwards the engine holds no LoRA of the trainer's; a cancelled run cleans up the same way; and the
    /// run trains what the trainer's own engine trains.
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void Training_On_A_Lent_Engine_Leaves_The_Owners_Sequence_As_It_Was(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        AskedKvField.SetValue(null, null);
        using var engine = GpuEngine.TryCreate(m.Plan, new WeightLoader(m.Store, null), out var why) ?? throw new InvalidOperationException(why);
        var train = new List<LoraExample> { new("memo", [5, 17, 33, 60, 8, 3, 11, 29, 47, 71], [90, 44, 101, 12, 90, 71]) };
        var eval = Examples("e", 2, 1);
        var options = new LoraTrainOptions
        {
            Steps = 30, Rank = 4, LearningRate = 2e-2, GradChecks = 1, EvalEvery = 10, TargetLoss = 0.05, Layers = [m.Last], Seed = 13, ExtraDecodeTokens = 0,
        };
        int[] ownerPrompt = [7, 21, 40, 61, 9, 4, 12];

        // The reference: the owner's sequence stepped with nothing in between.
        var owner = new Owner(engine, ownerPrompt);
        owner.Start();
        for (int i = 0; i < 40; i++)
            owner.Step();
        var reference = owner.Logits.ToList();
        int lorasBefore = engine.Loras.Count;

        // Again, with a training run in between: a step of the owner's after every turn of the trainer's.
        owner.Start();
        owner.Step();
        int turns = 0;
        var lease = new LoraEngineLease(engine, m.Plan, work =>
        {
            work();
            turns++;
            if (owner.Logits.Count < reference.Count)
                owner.Step();
        });
        var (lent, lentLog) = TrainLent(lease, options, train, eval);
        while (owner.Logits.Count < reference.Count)
            owner.Step();
        _out.WriteLine($"{kind}: {turns} turns, {lent.StepsRun} steps, loss {lent.InitialLoss:F4} -> {lent.FinalLoss:F4}, exact {lent.TrainAfter[0].Exact}");
        for (int i = 0; i < reference.Count; i++)
            Assert.True(reference[i].AsSpan().SequenceEqual(owner.Logits[i]), $"{kind}: the owner's step {i} differs after training in between");
        Assert.Equal(lorasBefore, engine.Loras.Count);
        Assert.True(turns > reference.Count, "the owner's steps all ran between the trainer's turns");

        // The trainer's own engine, same data and seed: the same run (its engine is another, built the same way).
        AskedKvField.SetValue(null, null);
        var own = LoraTrainer.Train(m.Container, m.Component, train, eval, options with { DeviceForward = true }, _ => { });
        _out.WriteLine($"{kind}: own engine loss {own.InitialLoss:F6} -> {own.FinalLoss:F6} in {own.StepsRun} steps; lent {lent.InitialLoss:F6} -> {lent.FinalLoss:F6} in {lent.StepsRun}");
        Assert.Equal(own.StepsRun, lent.StepsRun);
        Assert.Equal(own.InitialLoss, lent.InitialLoss, 9);
        Assert.Equal(own.TrainAfter[0].Exact, lent.TrainAfter[0].Exact);
        Assert.Single(lentLog, e => e.GetProperty("kind").GetString() == "device" && e.GetProperty("engine").GetBoolean());
        Assert.Equal(options.GradChecks, lentLog.Count(e => e.GetProperty("kind").GetString() == "gradcheck"));   // a check a layer, one layer

        // Cancelled part-way: the run stops at its next turn and the engine is left as it was.
        using var cts = new CancellationTokenSource();
        int seen = 0;
        var cancelling = new LoraEngineLease(engine, m.Plan, work =>
        {
            work();
            if (++seen == 12)
                cts.Cancel();
        });
        Assert.ThrowsAny<OperationCanceledException>(() => TrainLent(cancelling, options, train, eval, cts.Token));
        _out.WriteLine($"{kind}: cancelled after {seen} turns");
        Assert.Equal(13, seen);   // the twelve, then the clean-up's
        Assert.Equal(lorasBefore, engine.Loras.Count);
        owner.Start();
        for (int i = 0; i < 40; i++)
            owner.Step();
        for (int i = 0; i < reference.Count; i++)
            Assert.True(reference[i].AsSpan().SequenceEqual(owner.Logits[i]), $"{kind}: the owner's step {i} differs after a cancelled run");
        owner.Release();
    }

    // ── 5. how often a run evaluates, and what it keeps ───────────────

    private static List<int> EvalSteps(List<JsonElement> log) =>
        log.Where(e => e.GetProperty("kind").GetString() == "eval" && e.GetProperty("set").GetString() == "train")
           .Select(e => e.GetProperty("step").GetInt32()).ToList();

    /// <summary>The steps the rule evaluates at, from the logged step losses.</summary>
    private static List<int> ExpectedEvalSteps(List<JsonElement> log, LoraTrainOptions o)
    {
        var expected = new List<int> { 0 };
        int last = 0;
        foreach (var e in log.Where(e => e.GetProperty("kind").GetString() == "step"))
        {
            int step = e.GetProperty("step").GetInt32();
            double loss = e.GetProperty("loss").GetDouble();
            if (step % o.EvalEvery == 0 || step == o.Steps || (loss < o.TargetLoss && step - last >= o.TargetEvalGap))
            {
                expected.Add(step);
                last = step;
            }
        }
        return expected;
    }

    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void Evaluations_Under_The_Target_Keep_Their_Gap_And_KeepBest_Returns_The_Best(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        // Two examples the one adapter cannot both say at this rank in so few steps keep the run going under the
        // target: the stop needs every example exact.
        var train = Examples("t", 4, 0);
        var eval = Examples("e", 3, 3);
        var options = new LoraTrainOptions
        {
            Steps = 40, Rank = 4, LearningRate = 2e-2, GradChecks = 0, EvalEvery = 100, TargetLoss = 10, TargetEvalGap = 7,
            Layers = [m.Last], Seed = 21, KeepBest = true, ExtraDecodeTokens = 0, DeviceForward = true,
        };
        AskedKvField.SetValue(null, null);
        var log = new List<JsonElement>();
        var report = LoraTrainer.Train(m.Container, m.Component, train, eval, options, entry => log.Add(JsonSerializer.SerializeToElement(entry, LogJson)));
        var steps = EvalSteps(log);
        var expected = ExpectedEvalSteps(log, options);
        var counts = log.Single(e => e.GetProperty("kind").GetString() == "evaluations");
        _out.WriteLine($"{kind}: {report.StepsRun} steps, evaluated at [{string.Join(", ", steps)}], {log.Count(e => e.GetProperty("kind").GetString() == "eval")} eval entries; " +
                       $"passes {counts.GetProperty("passes").GetInt32()}, decodes {counts.GetProperty("decodes").GetInt32()}");
        Assert.Equal(expected, steps);
        if (report.StepsRun == options.Steps)
            Assert.Equal(1 + (options.Steps + options.TargetEvalGap - 1) / options.TargetEvalGap, steps.Count);   // 0, then 7, 14, ... and 40
        // Decodes: only the misses of the evaluations kept (before, and the best), never one in between.
        int misses = report.TrainBefore.Concat(report.EvalBefore).Concat(report.TrainAfter).Concat(report.EvalAfter).Count(c => !c.Exact);
        Assert.Equal(misses, counts.GetProperty("decodes").GetInt32());
        Assert.All(report.TrainAfter.Concat(report.EvalAfter).Where(c => !c.Exact), c => Assert.NotEmpty(c.Output));

        // KeepBest: the factors returned are the best evaluation's, and evaluate to its eval loss.
        var best = log.SingleOrDefault(e => e.GetProperty("kind").GetString() == "best");
        double bestLoss = best.ValueKind == JsonValueKind.Undefined ? report.EvalAfter.Average(c => c.Loss) : best.GetProperty("evalLoss").GetDouble();
        var returned = report.Layers.ToList();
        using var p = OpenPair(m, returned, exact: false);
        double again = eval.Average(e => DevicePass(p, e, false).Loss / e.Completion.Length);
        _out.WriteLine($"{kind}: best {(best.ValueKind == JsonValueKind.Undefined ? "the last" : "step " + best.GetProperty("step").GetInt32())}, eval loss {bestLoss:F8}; the returned factors evaluate to {again:F8}");
        Assert.Equal(bestLoss, again, 9);
        Assert.Equal(report.EvalAfter.Average(c => c.Loss), again, 9);

        // An earlier best: the eval set is the base model's own replies, which training on another completion moves
        // away from, so the first evaluation after a step is the best and the run must return to it.
        List<LoraExample> own;
        using (var bare = OpenPair(m, Loras(m, [m.Last], seed: 1, bSize: 0), exact: false))
            own = eval.Select(e => new LoraExample("own:" + e.Id, e.Prompt, Greedy(bare, e.Prompt, 6))).ToList();
        var memo = new LoraExample("memo", [5, 17, 33, 60, 8, 3, 11, 29, 47, 71], [90, 44, 101, 12, 90, 71]);
        var drift = options with { Steps = 30, EvalEvery = 5, TargetLoss = 0, LearningRate = 5e-2 };
        AskedKvField.SetValue(null, null);
        log.Clear();
        report = LoraTrainer.Train(m.Container, m.Component, [memo], own, drift, entry => log.Add(JsonSerializer.SerializeToElement(entry, LogJson)));
        best = log.Single(e => e.GetProperty("kind").GetString() == "best");
        var evalLosses = log.Where(e => e.GetProperty("kind").GetString() == "eval" && e.GetProperty("set").GetString() == "eval")
            .Select(e => (Step: e.GetProperty("step").GetInt32(), Loss: e.GetProperty("loss").GetDouble())).ToList();
        using var q = OpenPair(m, report.Layers.ToList(), exact: false);
        again = own.Average(e => DevicePass(q, e, false).Loss / e.Completion.Length);
        _out.WriteLine($"{kind}: eval losses {string.Join(", ", evalLosses.Select(x => $"{x.Step}: {x.Loss:F4}"))}; best step {best.GetProperty("step").GetInt32()}, " +
                       $"{best.GetProperty("evalLoss").GetDouble():F8}; the returned factors evaluate to {again:F8}");
        Assert.True(best.GetProperty("step").GetInt32() < report.StepsRun);
        Assert.Equal(evalLosses.Where(x => x.Step > 0).Min(x => x.Loss), best.GetProperty("evalLoss").GetDouble());
        Assert.Equal(best.GetProperty("evalLoss").GetDouble(), again, 9);
        // The kept evaluation's misses decoded with the kept factors: each output starts where its argmax said.
        Assert.All(report.EvalAfter.Where(c => !c.Exact), c => Assert.NotEmpty(c.Output));
    }
}
