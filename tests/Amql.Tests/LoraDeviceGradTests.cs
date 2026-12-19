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
        else if (kind == "mtp")
        {
            // The shared-expert fixture's twin with an MTP drafter, as the speculation tests encode it.
            string path = Path.Combine(_dir.Path, "mtp");
            if (!Directory.Exists(path))
                ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "arch-zoo", "qwen4_exp-mtp-tiny"), path, "qwen4_exp-mtp-tiny",
                    new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
            container = Vindex3Container.Open(path);
        }
        else if (kind == "block")
        {
            // The same with a block drafter made from its MTP layer (untrained: it drafts poorly, but drafts), tapping
            // the mixer input of layers 1 and 2: below and at a LoRA's lowest layer of 2.
            string path = Path.Combine(_dir.Path, "block");
            if (!Directory.Exists(path))
            {
                ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "arch-zoo", "qwen4_exp-mtp-tiny"), path, "qwen4_exp-mtp-tiny",
                    new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
                Attach.BlockDrafterFromMtp(path, new BlockFromMtpOptions { Layers = 1, TargetLayers = [0, 1], Block = 4, Window = 32, TopK = 4, Experts = 2, MaskToken = 0 });
            }
            container = Vindex3Container.Open(path);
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

    /// <summary>Decodes an owner's sequence greedily by speculation: each step drafts after the chosen token (MTP or
    /// block drafter), verifies the token and the drafts in one pass and accepts what held, keeping the drafts and
    /// every verified row's logits.</summary>
    private sealed class SpecOwner(GpuEngine engine, int[] prompt)
    {
        private readonly GpuSequence _seq = engine.NewSequence();
        private int _next;
        public readonly List<float[]> Logits = new();
        public readonly List<int[]> Drafts = new();
        public int Accepted;

        public void Start()
        {
            engine.Reset(_seq);
            Logits.Clear();
            Drafts.Clear();
            Accepted = 0;
            var logits = engine.Prefill(_seq, prompt);
            Logits.Add(logits);
            _next = Sampler.ArgMax(logits);
        }

        public void Step()
        {
            var drafts = engine.Draft(_seq, _next, engine.DraftsThatPay);
            Drafts.Add(drafts);
            engine.Verify(_seq, new[] { _next }.Concat(drafts).ToArray());
            int kept = 0;
            while (true)
            {
                var row = engine.HostLogits(kept).ToArray();
                Logits.Add(row);
                int choice = Sampler.ArgMax(row);
                kept++;
                if (kept > drafts.Length || choice != drafts[kept - 1])
                {
                    _next = choice;
                    break;
                }
            }
            Accepted += kept - 1;
            engine.Accept(_seq, kept);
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

    // ── 6. a prefix the examples share, read once ─────────────────────

    /// <summary>Examples that begin with the same <paramref name="shared"/> tokens (a static prefix's system prompt and
    /// tools, say), then ten of their own and four to say: every token under 120 for the smaller fixture's vocabulary.</summary>
    private static List<LoraExample> LongExamples(string id, int count, int offset, int shared = 200)
    {
        var head = Enumerable.Range(0, shared).Select(i => 3 + (i * 37 + i / 7) % 110).ToArray();
        return Enumerable.Range(0, count).Select(i =>
        {
            int k = i + offset;
            int[] tail = [17 + k % 7, 5, 33 + k % 5, 60, 8 + k % 11, 3, 11 + k % 3, 29, 47, 71];
            return new LoraExample($"{id}{i}", head.Concat(tail).ToArray(), [90, 101 - k % 3, 90, 44]);
        }).ToList();
    }

    /// <summary>An engine of its own with the LoRAs beside its weights on one training sequence, the KV cache in
    /// <paramref name="kv"/> (null: the engine's default), the prompt's rows at f32 where asked.</summary>
    private sealed class Bench : IDisposable
    {
        public required GpuEngine Engine;
        public required DeviceLora Lora;
        public required GpuSequence Seq;
        public required LoraTraining Work;
        public required List<LoraLayer> Loras;

        public void Dispose()
        {
            Engine.SetLora(Seq, null);
            Engine.Release(Seq);
            Engine.EndLoraTraining(Work);
            Engine.FreeLora(Lora);
            Engine.Dispose();
        }
    }

    private Bench OpenBench(Model m, List<LoraLayer> loras, string? kv, bool exactPrefill)
    {
        if (kv is null)
            AskedKvField.SetValue(null, null);
        else
            GpuEngine.RequestedKvFormat = kv;
        var engine = GpuEngine.TryCreate(m.Plan, new WeightLoader(m.Store, null), out var why) ?? throw new InvalidOperationException(why);
        engine.ExactPrefill = exactPrefill;
        var lora = engine.LoadLora("bench", LoraTrainer.DeviceTargets(loras));
        var seq = engine.NewSequence();
        engine.SetLora(seq, lora);
        return new Bench { Engine = engine, Lora = lora, Seq = seq, Work = engine.BeginLoraTraining(lora), Loras = loras };
    }

    private static (LoraPassResult Pass, Dictionary<int, (float[] A, float[] B)> Grads) Read(Bench b, LoraPassResult pass)
    {
        var grads = b.Engine.ReadLoraGrads(b.Work);
        b.Engine.ClearLoraGrads(b.Work);
        return (pass, grads);
    }

    /// <summary>
    /// A shared prefix read once and marked, each example's remainder read from a rewind to the mark, against each
    /// example read whole: the losses, each row's argmax and dA, dB per example. With f32 KV and f32 prompt rows the two
    /// differ by rounding only. At lower precision what differs is how the rows are chunked (one prefill or two: a
    /// recurrent mixer's chunked scan splits at the mark, and rows after the mark read the prefix's KV as stored), so
    /// both are also measured against the exact pass (f32, read whole), and the shared pass must be no further from
    /// it than the whole pass at the same precision is, give or take that much again. Also the cost: whole, shared,
    /// and shared by forking a prefix sequence instead of rewinding (a fork copies the prefix's KV).
    /// </summary>
    [Theory]
    [InlineData("shared", 200)]
    [InlineData("dense", 200)]
    [InlineData("dense", 2000)]
    public void Passes_After_A_Shared_Prefix_Equal_Whole_Passes(string kind, int sharedTokens)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var examples = LongExamples("s", 8, 0, sharedTokens);
        var prefix = LoraTrainer.SharedPrefix(examples, 64)!;
        Assert.Equal(sharedTokens, prefix.Length);
        Assert.All(examples, e => Assert.True(LoraTrainer.SharesPrefix(e.Prompt, prefix)));
        List<(LoraPassResult Pass, Dictionary<int, (float[] A, float[] B)> Grads)>? exact = null;
        (double Loss, double Grad, int ArgMax) Diff(List<(LoraPassResult Pass, Dictionary<int, (float[] A, float[] B)> Grads)> x,
            List<(LoraPassResult Pass, Dictionary<int, (float[] A, float[] B)> Grads)> y)
        {
            double loss = 0, grad = 0;
            int same = 0;
            for (int i = 0; i < x.Count; i++)
            {
                loss = Math.Max(loss, Math.Abs(x[i].Pass.Loss - y[i].Pass.Loss) / Math.Abs(y[i].Pass.Loss));
                same += x[i].Pass.ArgMax.Zip(y[i].Pass.ArgMax).Count(p => p.First == p.Second);
                foreach (var (layer, g) in y[i].Grads)
                    grad = Math.Max(grad, Math.Max(RelErr(x[i].Grads[layer].A, g.A), RelErr(x[i].Grads[layer].B, g.B)));
            }
            return (loss, grad, same);
        }
        // f32 prompt rows and KV first: the reference for the rest.
        foreach (var (kv, exactPrefill) in new (string?, bool)[] { ("f32", true), ("f32", false), (null, false), ("nvfp4", false) })
        {
            string name = $"{kind} kv={kv ?? "default"}{(exactPrefill ? " exact prefill" : "")}";
            var loras = Loras(m, [1, m.Last], seed: 5, bSize: 0.05);
            Bench b;
            try
            {
                b = OpenBench(m, loras, kv, exactPrefill);
            }
            catch (Exception e) when (kv == "nvfp4")
            {
                _out.WriteLine($"{name}: no engine ({e.Message})");
                continue;
            }
            using (b)
            {
                var whole = examples.Select(e =>
                {
                    b.Engine.Reset(b.Seq);
                    return Read(b, b.Engine.LoraPass(b.Seq, b.Work, LoraTrainer.Tokens(e), e.Prompt.Length - 1, e.Completion, 1.0, true));
                }).ToList();
                b.Engine.Reset(b.Seq);
                b.Engine.Prefill(b.Seq, prefix);
                b.Engine.Mark(b.Seq);
                var shared = examples.Select(e =>
                {
                    b.Engine.Rewind(b.Seq);
                    return Read(b, b.Engine.LoraPass(b.Seq, b.Work, LoraTrainer.Tokens(e).AsSpan(prefix.Length), e.Prompt.Length - 1 - prefix.Length,
                        e.Completion, 1.0, true));
                }).ToList();
                int rows = examples.Sum(e => e.Completion.Length);
                exact ??= whole;
                var (lossErr, gradErr, argmaxSame) = Diff(shared, whole);
                var wholeOff = Diff(whole, exact);
                var sharedOff = Diff(shared, exact);

                // The cost of a step's passes (gradients kept on the device), warm, best of three.
                double Time(Action run)
                {
                    run();
                    double best = double.MaxValue;
                    for (int r = 0; r < 3; r++)
                    {
                        var t = System.Diagnostics.Stopwatch.StartNew();
                        run();
                        best = Math.Min(best, t.Elapsed.TotalMilliseconds);
                    }
                    b.Engine.ClearLoraGrads(b.Work);
                    return best;
                }
                double wholeMs = Time(() =>
                {
                    foreach (var e in examples)
                    {
                        b.Engine.Reset(b.Seq);
                        b.Engine.LoraPass(b.Seq, b.Work, LoraTrainer.Tokens(e), e.Prompt.Length - 1, e.Completion, 1.0, true);
                    }
                });
                double rewindMs = Time(() =>
                {
                    b.Engine.Reset(b.Seq);
                    b.Engine.Prefill(b.Seq, prefix);
                    b.Engine.Mark(b.Seq);
                    foreach (var e in examples)
                    {
                        b.Engine.Rewind(b.Seq);
                        b.Engine.LoraPass(b.Seq, b.Work, LoraTrainer.Tokens(e).AsSpan(prefix.Length), e.Prompt.Length - 1 - prefix.Length, e.Completion, 1.0, true);
                    }
                });
                double forkMs = Time(() =>
                {
                    b.Engine.Reset(b.Seq);
                    b.Engine.Prefill(b.Seq, prefix);
                    foreach (var e in examples)
                    {
                        var fork = b.Engine.Fork(b.Seq);
                        try
                        {
                            b.Engine.LoraPass(fork, b.Work, LoraTrainer.Tokens(e).AsSpan(prefix.Length), e.Prompt.Length - 1 - prefix.Length, e.Completion, 1.0, true);
                        }
                        finally
                        {
                            b.Engine.Release(fork);
                        }
                    }
                });
                _out.WriteLine($"{name}: shared vs whole: loss rel diff max {lossErr:E2}, dA/dB rel L2 max {gradErr:E2}, argmax same {argmaxSame}/{rows}; " +
                               $"vs the exact pass: whole {wholeOff.Loss:E2} / {wholeOff.Grad:E2} ({wholeOff.ArgMax}/{rows}), " +
                               $"shared {sharedOff.Loss:E2} / {sharedOff.Grad:E2} ({sharedOff.ArgMax}/{rows})");
                _out.WriteLine($"{name}: " +
                               $"8 passes of {examples[0].Prompt.Length + 3} tokens: whole {wholeMs:F2} ms, prefix + rewinds {rewindMs:F2} ms, prefix + forks {forkMs:F2} ms");
                if (exactPrefill)
                {
                    // Rounding: measured 2.6e-7 / 2.9e-6 after 200 shared tokens, 1.2e-6 / 8.3e-6 after 2000.
                    Assert.True(lossErr <= 1e-5 && gradErr <= 1e-4, $"{name}: {lossErr:E2} / {gradErr:E2}");
                    Assert.Equal(rows, argmaxSame);
                }
                else
                {
                    // At BF16 prompt rows both are as far off as each other (shared fixture: loss 2.8e-2, gradient 0.53).
                    // With NVFP4 KV the rows after the mark read the prefix's KV as stored, at four bits, as serving
                    // reads a reused prefix; measured 6.7e-2 against the whole pass's 3.5e-2 in the loss (the gradient
                    // 0.74 either way), so the bound is 2.5 times the whole pass's own distance.
                    Assert.True(sharedOff.Loss <= 2.5 * wholeOff.Loss + 1e-5, $"{name}: loss {sharedOff.Loss:E2} off the exact pass, whole {wholeOff.Loss:E2}");
                    Assert.True(sharedOff.Grad <= 2.5 * wholeOff.Grad + 1e-4, $"{name}: gradient {sharedOff.Grad:E2} off the exact pass, whole {wholeOff.Grad:E2}");
                }
            }
        }
    }

    [Fact]
    public void The_shared_prefix_is_the_one_that_saves_the_most_tokens()
    {
        LoraExample E(string id, params int[] prompt) => new(id, prompt, [1]);
        // Three share [1..6]; two of them also share [1..8]: 2 x 6 saved beats 1 x 8.
        var three = new[] { E("a", 1, 2, 3, 4, 5, 6, 7, 8, 9), E("b", 1, 2, 3, 4, 5, 6, 7, 8, 10), E("c", 1, 2, 3, 4, 5, 6, 0, 0, 0), E("d", 9, 9, 9) };
        Assert.Equal([1, 2, 3, 4, 5, 6], LoraTrainer.SharedPrefix(three, 1));
        Assert.Equal([1, 2, 3, 4, 5, 6, 7, 8], LoraTrainer.SharedPrefix(three, 7));   // the two, when the three's is shorter than asked
        Assert.Null(LoraTrainer.SharedPrefix(three, 9));
        // The row a completion's first target is read at stays in each example's own pass.
        var whole = new[] { E("a", 1, 2, 3, 4), E("b", 1, 2, 3, 4) };
        Assert.Equal([1, 2, 3], LoraTrainer.SharedPrefix(whole, 1));
        Assert.False(LoraTrainer.SharesPrefix([1, 2, 3], [1, 2, 3]));
        Assert.True(LoraTrainer.SharesPrefix([1, 2, 3, 4], [1, 2, 3]));
        Assert.Null(LoraTrainer.SharedPrefix([E("a", 1, 2, 3, 4)], 1));   // one example shares with nobody
        Assert.Null(LoraTrainer.SharedPrefix(three, int.MaxValue));
        Assert.Equal(200, LoraTrainer.SharedPrefix(LongExamples("x", 8, 0), 64)!.Length);
    }

    /// <summary>
    /// A run that reads the shared prefix once per step and per evaluation trains as the run that reads every example
    /// whole: the same step losses within the rounding of chunking (f32 KV) and as measured otherwise; the prefix is
    /// read again whenever the factors change (a lower LoRA layer changes the prefix's KV above it, so a stale prefix
    /// would show in the losses); on a lent engine the owner's steps between the trainer's turns leave the trainer's
    /// marked sequence as it was (the same losses, bit for bit, as with no owner) and the owner's as it was.
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void A_Run_Reading_The_Shared_Prefix_Once_Trains_As_One_Reading_Every_Example_Whole(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var train = LongExamples("t", 8, 0);
        var eval = LongExamples("e", 8, 3);
        var options = new LoraTrainOptions
        {
            Steps = 6, Rank = 4, LearningRate = 2e-2, GradChecks = 0, EvalEvery = 3, TargetLoss = 0, Layers = [1, m.Last], Seed = 17,
            ExtraDecodeTokens = 0, KeepBest = false,
        };
        // The exact run (f32 prompt rows and KV, every example whole) is the reference for the run at the trainer's precision.
        double[]? exactSteps = null, exactEval = null;
        static double Off(IEnumerable<double> x, IEnumerable<double> y) => x.Zip(y).Max(p => Math.Abs(p.First - p.Second) / Math.Abs(p.Second));
        foreach (var (kv, exactPrefill) in new (string?, bool)[] { ("f32", true), (null, false) })
        {
            string name = $"{kind} kv={kv ?? "default"}";
            if (kv is null)
                AskedKvField.SetValue(null, null);
            else
                GpuEngine.RequestedKvFormat = kv;
            using var engine = GpuEngine.TryCreate(m.Plan, new WeightLoader(m.Store, null), out var why) ?? throw new InvalidOperationException(why);
            engine.ExactPrefill = exactPrefill;
            (LoraTrainReport Report, List<JsonElement> Log, double Seconds) Run(LoraTrainOptions o, Action? between = null)
            {
                var lease = new LoraEngineLease(engine, m.Plan, work =>
                {
                    work();
                    between?.Invoke();
                });
                var t = System.Diagnostics.Stopwatch.StartNew();
                var (report, log) = TrainLent(lease, o, train, eval);
                return (report, log, t.Elapsed.TotalSeconds);
            }
            static double[] StepLosses(List<JsonElement> log) =>
                log.Where(e => e.GetProperty("kind").GetString() == "step").Select(e => e.GetProperty("loss").GetDouble()).ToArray();
            static double StepSeconds(List<JsonElement> log) =>
                log.Where(e => e.GetProperty("kind").GetString() == "step").Average(e => e.GetProperty("seconds").GetDouble());
            static JsonElement Counts(List<JsonElement> log) => log.Single(e => e.GetProperty("kind").GetString() == "evaluations");

            var unshared = Run(options with { SharedPrefixMin = int.MaxValue });
            var shared = Run(options);
            var a = StepLosses(unshared.Log);
            var s = StepLosses(shared.Log);
            double worst = Off(s, a);
            var evalA = unshared.Report.EvalAfter.Select(c => c.Loss).ToArray();
            var evalS = shared.Report.EvalAfter.Select(c => c.Loss).ToArray();
            double evalWorst = Off(evalS, evalA);
            exactSteps ??= a;
            exactEval ??= evalA;
            int evaluations = 3;   // at 0, 3 and 6
            double EvalSeconds((LoraTrainReport, List<JsonElement> Log, double Seconds) r) =>
                (r.Seconds - StepSeconds(r.Log) * options.Steps) / evaluations;
            var counts = Counts(shared.Log);
            _out.WriteLine($"{name}: step losses unshared [{string.Join(", ", a.Select(x => x.ToString("F6")))}]");
            _out.WriteLine($"{name}: step losses shared   [{string.Join(", ", s.Select(x => x.ToString("F6")))}]; worst rel diff {worst:E2}, final eval losses {evalWorst:E2}");
            _out.WriteLine($"{name}: step {StepSeconds(unshared.Log) * 1000:F1} -> {StepSeconds(shared.Log) * 1000:F1} ms, " +
                           $"evaluation (16 cases) {EvalSeconds(unshared) * 1000:F1} -> {EvalSeconds(shared) * 1000:F1} ms, run {unshared.Seconds:F2} -> {shared.Seconds:F2} s; " +
                           $"prefix reads {counts.GetProperty("prefixReads").GetInt64()}, shared tokens {counts.GetProperty("sharedTokens").GetInt64()}");
            Assert.Equal(0, Counts(unshared.Log).GetProperty("prefixReads").GetInt64());
            // Once for each set of factors read: the train and eval sets share the one prefix, an evaluation reads
            // the factors the next step's passes read, and a decode's prefill starts at the mark too: steps + 1.
            Assert.Equal(options.Steps + 1, counts.GetProperty("prefixReads").GetInt64());
            if (exactPrefill)
            {
                // Rounding: measured up to 1.1e-7 (steps) and 1.1e-6 (evaluation).
                Assert.True(worst <= 1e-5, $"{name}: step losses differ by {worst:E2}");
                Assert.True(evalWorst <= 1e-5, $"{name}: evaluation losses differ by {evalWorst:E2}");
            }
            else
            {
                // At BF16 prompt rows each run is its own rounding of the exact run: sharing must not put it further off.
                double stepsOff = Off(a, exactSteps), sharedStepsOff = Off(s, exactSteps);
                double evalOff = Off(evalA, exactEval), sharedEvalOff = Off(evalS, exactEval);
                _out.WriteLine($"{name}: off the exact run: steps unshared {stepsOff:E2}, shared {sharedStepsOff:E2}; final eval losses unshared {evalOff:E2}, shared {sharedEvalOff:E2}");
                Assert.True(sharedStepsOff <= 2 * stepsOff + 1e-5, $"{name}: step losses {sharedStepsOff:E2} off the exact run, unshared {stepsOff:E2}");
                Assert.True(sharedEvalOff <= 2 * evalOff + 1e-5, $"{name}: evaluation losses {sharedEvalOff:E2} off the exact run, unshared {evalOff:E2}");
            }

            // Lent, the owner stepping between every two of the trainer's turns: the owner's steps as with no trainer,
            // and the trainer's run bit for bit the run with no owner.
            int[] ownerPrompt = [7, 21, 40, 61, 9, 4, 12];
            var owner = new Owner(engine, ownerPrompt);
            owner.Start();
            for (int i = 0; i < 60; i++)
                owner.Step();
            var reference = owner.Logits.ToList();
            owner.Start();
            var lent = Run(options, () =>
            {
                if (owner.Logits.Count < reference.Count)
                    owner.Step();
            });
            while (owner.Logits.Count < reference.Count)
                owner.Step();
            for (int i = 0; i < reference.Count; i++)
                Assert.True(reference[i].AsSpan().SequenceEqual(owner.Logits[i]), $"{name}: the owner's step {i} differs with the trainer in between");
            Assert.Equal(s, StepLosses(lent.Log));
            Assert.Equal(shared.Report.EvalAfter.Select(c => c.Loss), lent.Report.EvalAfter.Select(c => c.Loss));
            owner.Release();
        }
    }

    /// <summary>
    /// StopWhen ends the run at the first evaluation it is true at and keeps that evaluation (not an earlier best);
    /// a miss it decodes is decoded once, with the factors that evaluation read, and the report keeps it; with
    /// TrainView 0 no training example is evaluated and the final loss is the stopping step's. Never true, the run goes
    /// to its last step and KeepBest returns the best as before.
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void StopWhen_Ends_The_Run_At_The_First_Evaluation_It_Holds_At(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        AskedKvField.SetValue(null, null);
        var eval = Examples("e", 3, 3);
        List<LoraExample> own;
        using (var bare = OpenPair(m, Loras(m, [m.Last], seed: 1, bSize: 0), exact: false))
            own = eval.Select(e => new LoraExample("own:" + e.Id, e.Prompt, Greedy(bare, e.Prompt, 6))).ToList();
        var memo = new LoraExample("memo", [5, 17, 33, 60, 8, 3, 11, 29, 47, 71], [90, 44, 101, 12, 90, 71]);
        var asked = new List<int>();
        int[]? decodedOnce = null, decodedAgain = null;
        int missAt = -1;
        var options = new LoraTrainOptions
        {
            Steps = 30, Rank = 4, LearningRate = 5e-2, GradChecks = 0, EvalEvery = 5, TargetLoss = 0, Layers = [m.Last], Seed = 21,
            KeepBest = true, ExtraDecodeTokens = 0, DeviceForward = true, TrainView = 0,
            StopWhen = check =>
            {
                asked.Add(check.Step);
                if (check.Step < 10)
                    return false;
                missAt = check.Cases.ToList().FindIndex(c => !c.Exact);
                if (missAt >= 0)
                {
                    decodedOnce = check.Output(missAt);
                    decodedAgain = check.Output(missAt);
                }
                check.Reason = "step ten";
                return true;
            },
        };
        var log = new List<JsonElement>();
        var report = LoraTrainer.Train(m.Container, m.Component, [memo], own, options, entry => log.Add(JsonSerializer.SerializeToElement(entry, LogJson)));
        var counts = log.Single(e => e.GetProperty("kind").GetString() == "evaluations");
        var evalAt = log.Where(e => e.GetProperty("kind").GetString() == "eval" && e.GetProperty("set").GetString() == "eval")
            .ToDictionary(e => e.GetProperty("step").GetInt32(), e => e.GetProperty("loss").GetDouble());
        var stepLoss = log.Where(e => e.GetProperty("kind").GetString() == "step").ToDictionary(e => e.GetProperty("step").GetInt32(), e => e.GetProperty("loss").GetDouble());
        _out.WriteLine($"{kind}: asked at [{string.Join(", ", asked)}], stopped at {report.StepsRun} ({report.StopReason}); eval losses " +
                       $"{string.Join(", ", evalAt.Select(p => $"{p.Key}: {p.Value:F4}"))}; miss {missAt}, decodes {counts.GetProperty("decodes").GetInt32()}");
        Assert.Equal([5, 10], asked);
        Assert.Equal(10, report.StepsRun);
        Assert.Equal("step ten", report.StopReason);
        Assert.Single(log, e => e.GetProperty("kind").GetString() == "stop" && e.GetProperty("step").GetInt32() == 10);
        Assert.DoesNotContain(log, e => e.GetProperty("kind").GetString() == "best");
        Assert.Empty(report.TrainBefore);
        Assert.Empty(report.TrainAfter);
        Assert.Equal(stepLoss[10], report.FinalLoss);
        Assert.Equal(evalAt[10], report.EvalAfter.Average(c => c.Loss), 12);
        using (var q = OpenPair(m, report.Layers.ToList(), exact: false))
            Assert.Equal(evalAt[10], own.Average(e => DevicePass(q, e, false).Loss / e.Completion.Length), 9);   // the step-10 factors, kept
        int misses = report.EvalBefore.Concat(report.EvalAfter).Count(c => !c.Exact);
        Assert.Equal(misses, counts.GetProperty("decodes").GetInt32());   // each miss decoded once, the check's reused
        if (missAt >= 0)
        {
            Assert.Equal(decodedOnce, decodedAgain);
            Assert.Equal(decodedOnce, report.EvalAfter[missAt].Output);
        }

        // Never true: every evaluation asked, the run goes on to its last step, and KeepBest returns its best.
        asked.Clear();
        log.Clear();
        report = LoraTrainer.Train(m.Container, m.Component, [memo], own, options with { StopWhen = check => { asked.Add(check.Step); return false; } },
            entry => log.Add(JsonSerializer.SerializeToElement(entry, LogJson)));
        _out.WriteLine($"{kind}: never: asked at [{string.Join(", ", asked)}], {report.StepsRun} steps");
        Assert.Equal([5, 10, 15, 20, 25, 30], asked);
        Assert.Equal(options.Steps, report.StepsRun);
        Assert.Null(report.StopReason);
        Assert.Single(log, e => e.GetProperty("kind").GetString() == "best");
    }

    // ── 7. the layers below the lowest LoRA layer, read once ─────────────

    private static LoraExample Lone(int k) =>
        new($"lone{k}", Enumerable.Range(0, 24).Select(i => 4 + (i * 13 + k) % 100).ToArray(), [90, 44, 101 - k % 3, 12]);

    private static void SetFactors(Bench b, int seed)
    {
        var rng = new Random(seed);
        foreach (var l in b.Loras)
            for (int j = 0; j < l.B.Length; j++)
                l.B[j] = (float)((rng.NextDouble() * 2 - 1) * 0.05);
        b.Engine.UpdateLora(b.Lora, LoraTrainer.DeviceTargets(b.Loras));
    }

    private static (LoraPassResult Pass, Dictionary<int, (float[] A, float[] B)> Grads) Run(Bench b, LoraExample e, int p,
        LoraLowerRows? rows = null, bool start = false, GpuSequence? seq = null) =>
        Read(b, b.Engine.LoraPass(seq ?? b.Seq, b.Work, LoraTrainer.Tokens(e).AsSpan(p), e.Prompt.Length - 1 - p, e.Completion, 1.0, true, rows, start));

    /// <summary>
    /// Passes that start at the lowest LoRA layer from kept residual rows against the same passes through every layer,
    /// as the trainer runs them (a prefix read and marked, each sharer's remainder after a rewind, an example that
    /// shares nothing read whole after them), three rounds with new factors each: the first keeps every residual, the
    /// second reads the prefix through every layer (a whole pass reset the sequence) and starts every pass from its rows,
    /// the third reads the prefix again from its rows through the layers from L up only, under the mark the second
    /// left. The layers from L see the same residual, the same tokens and the same per-layer state, so the passes are
    /// the same computation: bit for bit, at every precision. Also the cost, and the rows kept in host memory instead.
    /// </summary>
    [Theory]
    [InlineData("shared", 200)]
    [InlineData("dense", 200)]
    [InlineData("dense", 2000)]
    [InlineData("mtp", 200)]
    [InlineData("block", 200)]
    public void Passes_From_The_Kept_Lower_Layers_Equal_Passes_Through_Every_Layer(string kind, int sharedTokens)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var sharers = LongExamples("s", 8, 0, sharedTokens);
        var prefix = LoraTrainer.SharedPrefix(sharers, 64)!;
        var lone = Lone(1);
        int p = prefix.Length;
        foreach (int[] layers in new[] { new[] { 1 }, new[] { m.Last - 1, m.Last } })
        {
            int low = layers.Min();
            foreach (var (kv, exactPrefill) in new (string?, bool)[] { ("f32", true), (null, false), ("nvfp4", false) })
            {
                string name = $"{kind} {sharedTokens} LoRA at [{string.Join(",", layers)}] kv={kv ?? "default"}";
                Bench b;
                try
                {
                    b = OpenBench(m, Loras(m, layers, seed: 5, bSize: 0.05), kv, exactPrefill);
                }
                catch (Exception e) when (kv == "nvfp4")
                {
                    _out.WriteLine($"{name}: no engine ({e.Message})");
                    continue;
                }
                using (b)
                {
                    Assert.Null(b.Engine.LowerLayersRefusal(low));
                    // Today's path, on a sequence of its own: every layer, the prefix read and marked each round.
                    var other = b.Engine.NewSequence();
                    b.Engine.SetLora(other, b.Lora);
                    List<(LoraPassResult, Dictionary<int, (float[] A, float[] B)>)> Full()
                    {
                        b.Engine.Reset(other);
                        b.Engine.Prefill(other, prefix);
                        b.Engine.Mark(other);
                        var r = sharers.Select(e =>
                        {
                            b.Engine.Rewind(other);
                            return Run(b, e, p, seq: other);
                        }).ToList();
                        b.Engine.Reset(other);
                        r.Add(Run(b, lone, 0, seq: other));
                        return r;
                    }
                    foreach (bool device in new[] { true, false })
                    {
                        var rows = sharers.Select(e => b.Engine.NewLowerRows(low, LoraTrainer.Tokens(e).Length - p, device)).ToList();
                        var loneRows = b.Engine.NewLowerRows(low, LoraTrainer.Tokens(lone).Length, device);
                        var prefixRows = b.Engine.NewLowerRows(low, p, device);
                        List<(LoraPassResult, Dictionary<int, (float[] A, float[] B)>)> Cached(int round)
                        {
                            if (round == 1)
                            {
                                b.Engine.Reset(b.Seq);
                                b.Engine.PrefillLower(b.Seq, b.Work, prefix, prefixRows, start: false);
                            }
                            else if (round == 2)
                            {
                                b.Engine.Reset(b.Seq);
                                b.Engine.Prefill(b.Seq, prefix);
                            }
                            else
                            {
                                b.Engine.Rewind(b.Seq);
                                b.Engine.ResetFrom(b.Seq, low);
                                b.Engine.PrefillLower(b.Seq, b.Work, prefix, prefixRows, start: true);
                            }
                            b.Engine.Mark(b.Seq);
                            var r = sharers.Select((e, i) =>
                            {
                                b.Engine.Rewind(b.Seq);
                                return Run(b, e, p, rows[i], start: round > 1);
                            }).ToList();
                            if (round == 1)
                                b.Engine.Reset(b.Seq);
                            else
                                b.Engine.ResetFrom(b.Seq, low);   // the mark and the layers below kept
                            r.Add(Run(b, lone, 0, loneRows, start: round > 1));
                            return r;
                        }
                        for (int round = 1; round <= 3; round++)
                        {
                            SetFactors(b, 100 * round);
                            var want = Full();
                            var got = Cached(round);
                            for (int i = 0; i < want.Count; i++)
                            {
                                Assert.True(want[i].Item1.Loss == got[i].Item1.Loss, $"{name} round {round} example {i}: loss {got[i].Item1.Loss} != {want[i].Item1.Loss}");
                                Assert.Equal(want[i].Item1.ArgMax, got[i].Item1.ArgMax);
                                foreach (var (layer, g) in want[i].Item2)
                                {
                                    Assert.True(g.A.AsSpan().SequenceEqual(got[i].Item2[layer].A), $"{name} round {round} example {i}: dA of layer {layer}");
                                    Assert.True(g.B.AsSpan().SequenceEqual(got[i].Item2[layer].B), $"{name} round {round} example {i}: dB of layer {layer}");
                                }
                            }
                        }

                        // The cost of a step's passes: every layer against the third round's (gradients kept on the device).
                        double Time(Action run)
                        {
                            run();
                            double best = double.MaxValue;
                            for (int r = 0; r < 5; r++)
                            {
                                var t = System.Diagnostics.Stopwatch.StartNew();
                                run();
                                best = Math.Min(best, t.Elapsed.TotalMilliseconds);
                            }
                            b.Engine.ClearLoraGrads(b.Work);
                            return best;
                        }
                        double full = Time(() => Full()), cached = Time(() => Cached(3));
                        _out.WriteLine($"{name}, rows {(device ? "on the device" : "in host memory")}: bit-identical over 3 rounds x {want0(sharers.Count)} passes; " +
                                       $"prefix + 9 passes ({m.Plan.Layers.Count} layers, from layer {low}): every layer {full:F2} ms, kept lower layers {cached:F2} ms; " +
                                       $"kept {rows.Sum(r => r.Bytes) + loneRows.Bytes + prefixRows.Bytes} bytes");
                        foreach (var r in rows.Append(loneRows).Append(prefixRows))
                            b.Engine.FreeLowerRows(r);
                    }
                    Assert.Equal(0, b.Engine.LowerRowsHeld);
                    b.Engine.SetLora(other, null);
                    b.Engine.Release(other);
                }
            }
        }

        static int want0(int sharers) => sharers + 1;
    }

    /// <summary>
    /// A run that keeps the residual entering the lowest LoRA layer trains as the run that reads every layer: the same
    /// step losses, evaluation losses and decodes of misses, bit for bit (the passes are the same computation), with
    /// an example that shares no prefix in each set, with the rows on the device, in host memory, or capped (the
    /// examples past the cap read through every layer); on a lent engine the owner's steps between the trainer's turns
    /// are as with no trainer, and a finished or cancelled run holds no rows. A plan that cannot keep them says why.
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    [InlineData("mtp")]
    [InlineData("block")]
    public void A_Run_Keeping_The_Lower_Layers_Trains_As_One_Running_Every_Layer(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var train = LongExamples("t", 8, 0).Append(Lone(1)).ToList();
        var eval = LongExamples("e", 8, 3).Append(Lone(2)).ToList();
        var asked = new List<int>();
        var options = new LoraTrainOptions
        {
            Steps = 6, Rank = 4, LearningRate = 2e-2, GradChecks = 0, EvalEvery = 3, TargetLoss = 0, Seed = 17,
            ExtraDecodeTokens = 2, KeepBest = true, StopWhen = c => { asked.Add(c.Step); return false; },
        };
        foreach (var (kv, exactPrefill) in new (string?, bool)[] { ("f32", true), (null, false) })
        {
            if (kv is null)
                AskedKvField.SetValue(null, null);
            else
                GpuEngine.RequestedKvFormat = kv;
            using var engine = GpuEngine.TryCreate(m.Plan, new WeightLoader(m.Store, null), out var why) ?? throw new InvalidOperationException(why);
            engine.ExactPrefill = exactPrefill;
            (LoraTrainReport Report, List<JsonElement> Log, double Seconds) Run(LoraTrainOptions o, Action? between = null, CancellationToken cancel = default)
            {
                var lease = new LoraEngineLease(engine, m.Plan, work =>
                {
                    work();
                    between?.Invoke();
                });
                var t = System.Diagnostics.Stopwatch.StartNew();
                var (report, log) = TrainLent(lease, o, train, eval, cancel);
                return (report, log, t.Elapsed.TotalSeconds);
            }
            static double[] Steps(List<JsonElement> log) =>
                log.Where(e => e.GetProperty("kind").GetString() == "step").Select(e => e.GetProperty("loss").GetDouble()).ToArray();
            static double StepMs(List<JsonElement> log) =>
                1000 * log.Where(e => e.GetProperty("kind").GetString() == "step").Average(e => e.GetProperty("seconds").GetDouble());
            static JsonElement Entry(List<JsonElement> log, string kind) => log.Single(e => e.GetProperty("kind").GetString() == kind);
            void Same((LoraTrainReport Report, List<JsonElement> Log, double) want, (LoraTrainReport Report, List<JsonElement> Log, double) got, string what)
            {
                Assert.Equal(Steps(want.Log), Steps(got.Log));
                Assert.Equal(want.Report.StepsRun, got.Report.StepsRun);
                foreach (var (x, y) in want.Report.EvalAfter.Zip(got.Report.EvalAfter).Concat(want.Report.TrainAfter.Zip(got.Report.TrainAfter))
                             .Concat(want.Report.EvalBefore.Zip(got.Report.EvalBefore)))
                {
                    Assert.True(x.Loss == y.Loss, $"{what}: {x.Id} loss {y.Loss} != {x.Loss}");
                    Assert.Equal(x.Output, y.Output);
                }
                for (int i = 0; i < want.Report.Layers.Count; i++)
                {
                    Assert.True(want.Report.Layers[i].A.AsSpan().SequenceEqual(got.Report.Layers[i].A), $"{what}: A of layer {want.Report.Layers[i].Layer}");
                    Assert.True(want.Report.Layers[i].B.AsSpan().SequenceEqual(got.Report.Layers[i].B), $"{what}: B of layer {want.Report.Layers[i].Layer}");
                }
            }
            foreach (int[] layers in new[] { new[] { 1, m.Last }, new[] { m.Last } })
            {
                string name = $"{kind} kv={kv ?? "default"} LoRA at [{string.Join(",", layers)}]";
                var o = options with { Layers = layers };
                asked.Clear();
                var every = Run(o with { KeepLowerLayers = false });
                var askedEvery = asked.ToList();
                asked.Clear();
                var kept = Run(o);
                Assert.Equal(askedEvery, asked);
                var lower = Entry(kept.Log, "lower");
                Assert.True(lower.GetProperty("kept").GetBoolean(), $"{name}: {lower}");
                Assert.False(Entry(every.Log, "lower").GetProperty("kept").GetBoolean());
                var counts = Entry(kept.Log, "evaluations");
                _out.WriteLine($"{name}: step losses [{string.Join(", ", Steps(kept.Log).Select(x => x.ToString("F6")))}]; " +
                               $"step {StepMs(every.Log):F1} -> {StepMs(kept.Log):F1} ms, run {every.Seconds:F2} -> {kept.Seconds:F2} s; " +
                               $"starts {counts.GetProperty("lowerStarts").GetInt64()}, prefix reads {counts.GetProperty("prefixReads").GetInt64()} " +
                               $"({counts.GetProperty("upperPrefixReads").GetInt64()} from layer {layers.Min()}), cache {counts.GetProperty("lower")}");
                Same(every, kept, name);
                Assert.True(counts.GetProperty("lowerStarts").GetInt64() > 0);
                Assert.True(counts.GetProperty("upperPrefixReads").GetInt64() > 0);
                Assert.Equal(0, engine.LowerRowsHeld);

                // In host memory, and capped at the prefix's rows and three remainders' (13 rows each): the same run.
                var host = Run(o with { LowerCacheDeviceBytes = 0 });
                Same(every, host, name + " host");
                Assert.Equal(0L, Entry(host.Log, "evaluations").GetProperty("lower").GetProperty("deviceBytes").GetInt64());
                long three = (200L + 3 * 13) * engine.ResidualWidth * 4;
                var capped = Run(o with { LowerCacheBytes = three });
                var cappedLower = Entry(capped.Log, "evaluations").GetProperty("lower");
                _out.WriteLine($"{name}: host step {StepMs(host.Log):F1} ms; capped at {three} bytes: {cappedLower}");
                Assert.True(cappedLower.GetProperty("over").GetInt32() > 0);
                Assert.True(cappedLower.GetProperty("bytes").GetInt64() <= three);
                Same(every, capped, name + " capped");
            }

            // Lent, the owner stepping between the trainer's turns: the owner's steps as with no trainer, the run the same.
            var o2 = options with { Layers = [1, m.Last] };
            var alone = Run(o2);
            var owner = new Owner(engine, [7, 21, 40, 61, 9, 4, 12]);
            owner.Start();
            for (int i = 0; i < 60; i++)
                owner.Step();
            var reference = owner.Logits.ToList();
            owner.Start();
            var lent = Run(o2, () =>
            {
                if (owner.Logits.Count < reference.Count)
                    owner.Step();
            });
            while (owner.Logits.Count < reference.Count)
                owner.Step();
            for (int i = 0; i < reference.Count; i++)
                Assert.True(reference[i].AsSpan().SequenceEqual(owner.Logits[i]), $"{kind}: the owner's step {i} differs with the trainer in between");
            Same(alone, lent, kind + " lent");
            owner.Release();

            // With a drafter, an owner decoding by speculation between the turns: its drafts and every verified row as
            // with no trainer (the trainer's passes leave the drafter's tap scratch and the owner's caches alone).
            if (engine.HasDrafter)
            {
                var spec = new SpecOwner(engine, [7, 21, 40, 61, 9, 4, 12, 7, 21, 40, 61, 9, 4, 12]);
                spec.Start();
                for (int i = 0; i < 40; i++)
                    spec.Step();
                var specLogits = spec.Logits.ToList();
                var specDrafts = spec.Drafts.ToList();
                int accepted = spec.Accepted;
                spec.Start();
                // The LoRAs at the last two layers: a block drafter's tap at layer 1 is below the lowest of them.
                var o3 = options with { Layers = [m.Last - 1, m.Last] };
                var alone3 = Run(o3);
                var lentSpec = Run(o3, () =>
                {
                    if (spec.Drafts.Count < specDrafts.Count)
                        spec.Step();
                });
                while (spec.Drafts.Count < specDrafts.Count)
                    spec.Step();
                _out.WriteLine($"{kind} kv={kv ?? "default"}: speculating owner, {specDrafts.Count} steps, {specDrafts.Sum(d => d.Length)} drafts, " +
                               $"{accepted} accepted; LoRA at [{m.Last - 1},{m.Last}], lower {Entry(lentSpec.Log, "lower")}, starts {Entry(lentSpec.Log, "evaluations").GetProperty("lowerStarts")}");
                Assert.True(specDrafts.Sum(d => d.Length) > 0, $"{kind}: the owner drafted nothing");
                Assert.True(Entry(lentSpec.Log, "lower").GetProperty("kept").GetBoolean());
                Assert.True(Entry(lentSpec.Log, "evaluations").GetProperty("lowerStarts").GetInt64() > 0);
                Assert.Equal(specLogits.Count, spec.Logits.Count);
                for (int i = 0; i < specDrafts.Count; i++)
                    Assert.Equal(specDrafts[i], spec.Drafts[i]);
                for (int i = 0; i < specLogits.Count; i++)
                    Assert.True(specLogits[i].AsSpan().SequenceEqual(spec.Logits[i]), $"{kind}: the speculating owner's row {i} differs with the trainer in between");
                Assert.Equal(accepted, spec.Accepted);
                Same(alone3, lentSpec, kind + " lent beside a speculating owner");
                spec.Release();
            }

            // Cancelled part-way: no rows held after.
            using var cts = new CancellationTokenSource();
            int seen = 0;
            Assert.ThrowsAny<OperationCanceledException>(() => Run(o2, () =>
            {
                if (++seen == 30)
                    cts.Cancel();
            }, cts.Token));
            Assert.Equal(0, engine.LowerRowsHeld);
        }

        // Refused, with the reason logged: a LoRA on layer 0 has nothing below it.
        AskedKvField.SetValue(null, null);
        var log = new List<JsonElement>();
        LoraTrainer.Train(m.Container, m.Component, train.Take(2).ToList(), [], options with { Layers = [0, m.Last], Steps = 1, DeviceForward = true },
            entry => log.Add(JsonSerializer.SerializeToElement(entry, LogJson)));
        var refused = log.Single(e => e.GetProperty("kind").GetString() == "lower");
        _out.WriteLine($"{kind}: LoRA at [0,{m.Last}]: {refused}");
        Assert.False(refused.GetProperty("kept").GetBoolean());
        Assert.Contains("no layer below", refused.GetProperty("reason").GetString());
    }

    // ── 8. EXPERIMENT: the factors solved in closed form against a teacher (LoraTrainer.Solve.cs) ─────────────

    /// <summary>
    /// The synthetic case: the teacher is the same model on the same prompts running a known rank-2 update at the last
    /// two layers, and the student solves a rank-4 one ("layers": the lower layer first, then the upper against what
    /// the lower left), ridge λ near zero, fitting every row after the shared prefix. With the data spanning each
    /// site's inputs the solve recovers the update, so the student's final residual equals the teacher's to rounding:
    /// measured against how far the base model is from the teacher. "local" (one pass, each layer against the gap it
    /// adds) is measured too; it is not exact by construction (the upper layer's inputs are the unadapted model's).
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void A_Solve_Against_A_Teacher_Running_A_Known_Update_Finds_It(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var train = LongExamples("t", 32, 0).Append(Lone(1)).Append(Lone(2)).ToList();
        int[] layers = [m.Last - 1, m.Last];
        var truth = Loras(m, layers, seed: 3, bSize: 0.05, rank: 2, alpha: 4);
        GpuEngine.RequestedKvFormat = "f32";
        using var engine = GpuEngine.TryCreate(m.Plan, new WeightLoader(m.Store, null), out var why) ?? throw new InvalidOperationException(why);
        engine.ExactPrefill = true;
        _out.WriteLine($"{kind}: inter {truth[0].Inter}, hidden {truth[0].Hidden}, residual width {engine.ResidualWidth}");

        // Each example's final residual over its whole prompt and completion, with an adapter or none.
        List<float[]> Finals(IReadOnlyList<LoraLayer>? loras)
        {
            var lora = loras is null ? null : engine.LoadLora("solve-check-" + Guid.NewGuid().ToString("N"), LoraTrainer.DeviceTargets(loras));
            var seq = engine.NewSequence();
            engine.SetLora(seq, lora);
            var finals = train.Select(e =>
            {
                engine.Reset(seq);
                var tokens = LoraTrainer.Tokens(e);
                return engine.PrefillCapturing(seq, tokens, [], 0, tokens.Length).Final;
            }).ToList();
            engine.SetLora(seq, null);
            engine.Release(seq);
            if (lora is not null)
                engine.FreeLora(lora);
            return finals;
        }
        var teacher = Finals(truth);
        var baseline = Finals(null);
        static double MaxDiff(List<float[]> x, List<float[]> y) => x.Zip(y).Max(p => p.First.Zip(p.Second).Max(q => (double)Math.Abs(q.First - q.Second)));
        double gap = MaxDiff(baseline, teacher);

        foreach (string mode in new[] { "layers", "local" })
        {
            var options = new LoraTrainOptions
            {
                Layers = layers, Rank = 4, Alpha = 8, Steps = 0, GradChecks = 0, TrainView = 0, Decode = false, Seed = 5,
                Solve = new LoraSolveOptions
                {
                    Teacher = e => e.Prompt, TeacherAdapter = LoraTrainer.DeviceTargets(truth), Lambda = 1e-10, SuffixRows = true, Mode = mode,
                },
            };
            var lease = new LoraEngineLease(engine, m.Plan, work => work());
            var (report, log) = TrainLent(lease, options, train, []);
            foreach (var s in log.Where(e => e.GetProperty("kind").GetString() is "solve" or "solve-teacher"))
                _out.WriteLine($"{kind} {mode}: {s}");
            double off = MaxDiff(Finals(report.Layers), teacher);
            _out.WriteLine($"{kind} {mode}: final residual vs the teacher's, worst |diff| {off:E3} against the base model's {gap:E3} ({off / gap:E3} of it)");
            if (mode == "layers")
            {
                foreach (var s in log.Where(e => e.GetProperty("kind").GetString() == "solve"))
                    Assert.True(s.GetProperty("rankRemoves").GetDouble() > 1 - 1e-6, $"{kind}: {s}");
                Assert.True(off < 1e-3 * gap, $"{kind}: the solved update leaves {off:E3} of the teacher's {gap:E3}");
            }
            Assert.Equal(0, engine.LowerRowsHeld);
        }
        AskedKvField.SetValue(null, null);
    }

    /// <summary>The solve's algebra on random data, against direct evaluation: the full solution satisfies the normal
    /// equations, the eigen decomposition reconstructs its matrix, and the rank-r factors' objective is the one the
    /// singular values predict and no larger than nearby rank-r updates'.</summary>
    [Fact]
    public void The_Reduced_Rank_Ridge_Solve_Is_What_It_Claims()
    {
        var rng = new Random(11);
        int n = 300, inter = 24, hidden = 40, rank = 3;
        double scale = 2.0;
        var x = new double[n * inter];
        var t = new double[n * hidden];
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2 - 1;
        for (int i = 0; i < t.Length; i++) t[i] = rng.NextDouble() * 2 - 1;
        var g = new double[inter * inter];
        var c = new double[hidden * inter];
        LoraSolveMath.AddAtB(g, x, x, n, inter, inter);
        LoraSolveMath.AddAtB(c, t, x, n, hidden, inter);
        double j0 = t.Sum(v => v * v);
        var solved = LoraSolveMath.Solve(g, c, j0, hidden, inter, rank, scale, 1e-2);
        double lambda = solved.Lambda;

        // J(ΔW) = Σ_r ‖ΔW x_r − t_r‖² + λ‖ΔW‖², evaluated directly.
        double J(double[] w)
        {
            double sum = 0;
            for (int r = 0; r < n; r++)
                for (int h = 0; h < hidden; h++)
                {
                    double y = 0;
                    for (int k = 0; k < inter; k++)
                        y += w[h * inter + k] * x[r * inter + k];
                    sum += (y - t[r * hidden + h]) * (y - t[r * hidden + h]);
                }
            return sum + lambda * w.Sum(v => v * v);
        }
        // Normal equations: ΔW* (G + λI) = C.
        double worst = 0;
        for (int h = 0; h < hidden; h++)
            for (int j = 0; j < inter; j++)
            {
                double s = lambda * solved.Full[h * inter + j];
                for (int k = 0; k < inter; k++)
                    s += solved.Full[h * inter + k] * g[k * inter + j];
                worst = Math.Max(worst, Math.Abs(s - c[h * inter + j]));
            }
        Assert.True(worst < 1e-8, $"normal equations off by {worst}");
        Assert.True(Math.Abs(J(solved.Full) - solved.JFull) < 1e-8 * j0, $"J full {J(solved.Full)} vs {solved.JFull}");

        // The rank-r factors: scale · B · A, and its objective as the singular values predict.
        var w = new double[hidden * inter];
        for (int h = 0; h < hidden; h++)
            for (int k = 0; k < rank; k++)
                for (int j = 0; j < inter; j++)
                    w[h * inter + j] += scale * solved.B[h * rank + k] * solved.A[k * inter + j];
        double jr = J(w);
        _out.WriteLine($"J0 {j0:F4}, full {solved.JFull:F4} (direct {J(solved.Full):F4}), rank {rank} {solved.JRank:F4} (direct {jr:F4}); singular [{string.Join(", ", solved.Singular.Take(6).Select(s => s.ToString("G4")))}]");
        Assert.True(Math.Abs(jr - solved.JRank) < 1e-5 * j0, $"J rank {jr} vs {solved.JRank}");   // the factors are float

        // The other split of σ between the factors gives the same update.
        var unit = LoraSolveMath.Solve(g, c, j0, hidden, inter, rank, scale, 1e-2, unitA: true);
        double splitDiff = 0;
        for (int h = 0; h < hidden; h++)
            for (int j = 0; j < inter; j++)
            {
                double u = 0;
                for (int k = 0; k < rank; k++)
                    u += scale * unit.B[h * rank + k] * unit.A[k * inter + j];
                splitDiff = Math.Max(splitDiff, Math.Abs(u - w[h * inter + j]));
            }
        Assert.True(splitDiff < 1e-5 * w.Max(Math.Abs), $"unit-A split differs by {splitDiff}");
        for (int k = 0; k < rank; k++)
            Assert.True(Math.Abs(Math.Sqrt(unit.A.Skip(k * inter).Take(inter).Sum(v => (double)v * v)) - 1) < 1e-5);

        // No nearby rank-r update does better: perturb the factors.
        for (int trial = 0; trial < 20; trial++)
        {
            var a = solved.A.Select(v => v + (float)((rng.NextDouble() * 2 - 1) * 1e-2)).ToArray();
            var b = solved.B.Select(v => v + (float)((rng.NextDouble() * 2 - 1) * 1e-2)).ToArray();
            var p = new double[hidden * inter];
            for (int h = 0; h < hidden; h++)
                for (int k = 0; k < rank; k++)
                    for (int j = 0; j < inter; j++)
                        p[h * inter + j] += scale * b[h * rank + k] * a[k * inter + j];
            Assert.True(J(p) >= jr - 1e-6 * j0, $"a perturbed rank-{rank} update has J {J(p)} < {jr}");
        }

        // The eigen decomposition of a symmetric matrix reconstructs it.
        var sym = new double[inter * inter];
        LoraSolveMath.AddAtB(sym, x, x, n, inter, inter);
        var (values, v) = LoraSolveMath.SymmetricEigen(sym, inter);
        double err = 0;
        for (int i = 0; i < inter; i++)
            for (int j = 0; j < inter; j++)
            {
                double s = 0;
                for (int k = 0; k < inter; k++)
                    s += v[i * inter + k] * values[k] * v[j * inter + k];
                err = Math.Max(err, Math.Abs(s - sym[i * inter + j]));
            }
        Assert.True(err < 1e-9 * values[0], $"eigen reconstruction off by {err}");
        Assert.True(values.Zip(values.Skip(1)).All(p => p.First >= p.Second));
    }
}
