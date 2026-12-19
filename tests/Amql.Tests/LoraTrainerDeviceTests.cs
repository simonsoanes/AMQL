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
/// The LoRA trainer's forward pass on the device engine (<see cref="LoraTrainOptions.DeviceForward"/>,
/// LoraTrainer.Device.cs): the engine runs the example with the LoRAs beside its weights and hands back what the
/// backward pass reads (GpuEngine.PrefillCapturing); the backward pass is the trainer's own, on the host. Checked
/// against the managed trainer on the same data and seed, on the two tiny fixtures RowLoraSeamTests uses: a shared
/// expert in a four-stream gated residual (qwen4_exp-gdn-tiny, NVFP4 experts) and a dense FFN (qwen-lm-engine).
/// <para>
/// The managed reference for a layer below an n-gram embedding (the shared fixture's layers 0..2) is a full managed
/// pass from the embedding, built here (<see cref="ManagedUpper"/>): the trainer's own managed pass restarts from a
/// cached residual and refuses those layers. It is the trainer's <c>RunUpper</c> started at the embedding, and is
/// checked equal to <see cref="LoraTrainer.LossAndGrad"/> where both run.
/// </para>
/// <para>
/// The device engine runs as the trainer opens it: prompt projections with activations rounded to BF16 (no
/// ExactPrefill; the examples have 13 rows or more, so the pass takes cuBLAS, not the f32 GEMV of 8 rows or fewer)
/// and the KV format the process asks for or the container records (FP16 here). Every tolerance is measured: see
/// each test's output. Skips without CUDA (AMQL_REQUIRE_GPU=1 fails instead, through RowLoraSeamTests).
/// </para>
/// <para>
/// What the measurements say about a last-layer gradient check far from 1: the device path is not the cause. The
/// last layer's check is 1 to f32 rounding on the device in every precision tried (BF16 or f32 prompt, FP16, f32 or
/// NVFP4 KV), as the KV and everything below sit upstream of that layer's FFN. An FP16 head does move it, in either
/// mode: the trainer computes the loss with the managed runtime's head in both, and in the lean working set on a
/// CUDA host a large BF16 head runs on the device with its input cast to FP16
/// (<see cref="An_Fp16_Head_Makes_The_Last_Layers_Check_Noisy_In_Either_Mode"/>). Lower layers' checks are the
/// direct-residual approximation in both modes, and BF16 prompt activations or an NVFP4 KV cache add finite-difference
/// noise of their own on top.
/// </para>
/// </summary>
[Collection("gpu")]
public sealed class LoraTrainerDeviceTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly bool _kvAsked = GpuEngine.KvFormatAsked;

    public LoraTrainerDeviceTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        if (_kvAsked)
        {
            GpuEngine.RequestedKvFormat = _kvFormat;
        }
        else
        {
            AskedKvField.SetValue(null, null);   // back to "not asked": the container's own format
        }
        _dir.Dispose();
    }

    private static readonly FieldInfo AskedKvField =
        typeof(GpuEngine).GetField("_askedKvFormat", BindingFlags.NonPublic | BindingFlags.Static)!;

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    // ── fixtures ──────────────────────────────────────────────────────

    private sealed class Model(string kind, Vindex3Container container, OperandStore store, ComponentOpPlan plan, string component) : IDisposable
    {
        public string Kind { get; } = kind;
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
            {
                ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
            }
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
        return new Model(kind, container, store, Planner.Plan(container, component, store), component);
    }

    /// <summary>The layers the managed trainer accepts in <see cref="LoraTrainer.Train"/>: above every n-gram
    /// embedding (its pass restarts from a cached residual without the ids).</summary>
    private static int[] TrainableLayers(Model m)
    {
        int ngram = Enumerable.Range(0, m.Plan.Layers.Count).LastOrDefault(l => m.Plan.Layers[l].Ngram is not null, -1);
        var sites = Enumerable.Range(0, m.Plan.Layers.Count).Where(l => LoraSites.Of(m.Plan, l, out _) is not null && l > ngram).ToArray();
        // Two layers where the model allows it (the last and one below), else the last alone.
        return sites.Length >= 2 ? [sites[Math.Max(0, sites.Length - 3)], m.Last] : [m.Last];
    }

    private static List<LoraExample> Examples(string prefix, int count, int offset) =>
        Enumerable.Range(0, count).Select(i => new LoraExample($"{prefix}{i}",
            new[] { 5, 17, 33 + (i + offset) % 7, 60, 8 + (i + offset) % 5, 3, 11, 29, 47, 71 }, new[] { 90, 101 - (i + offset) % 3, 90, 44 })).ToList();

    // Ten prompt tokens: a pass of 9 rows or more runs its projections through cuBLAS, with the activations rounded
    // to BF16 unless ExactPrefill (fewer go through the f32 GEMV, and the BF16 setting would test nothing).

    /// <summary>LoRAs as the trainer starts them (Kaiming-uniform A from <paramref name="seed"/>), with B uniform in
    /// ±<paramref name="bSize"/> (zero, as at step 1, when 0).</summary>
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

    // ── the two forward passes, one backward ─────────────────────────

    private static readonly MethodInfo LoraGradsMethod =
        typeof(LoraTrainer).GetMethod("LoraGrads", BindingFlags.NonPublic | BindingFlags.Static)!;

    private static readonly FieldInfo DeviceEngineField =
        typeof(LoraTrainer.DeviceForward).GetField("_engine", BindingFlags.NonPublic | BindingFlags.Instance)!;

    private static GpuEngine EngineOf(LoraTrainer.DeviceForward d) => (GpuEngine)DeviceEngineField.GetValue(d)!;

    /// <summary>The trainer's managed pass (RunUpper) from the embedding: every layer, the token ids in hand.</summary>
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

    /// <summary>Both forward passes over the same LoRAs (the arrays are shared: a change to A or B is seen by both).</summary>
    private sealed class Pair : IDisposable
    {
        public required Model M;
        public required List<LoraLayer> Loras;
        public required DecodeSession Session;
        public required LoraTrainer.DeviceForward Device;
        public GenericRuntime Rt => Session.Runtime;

        public void Dispose()
        {
            Device.Dispose();
            Session.Dispose();
        }
    }

    /// <param name="kv">The device engine's KV format, or null for the one the trainer gets (asked, else the container's).</param>
    /// <param name="exact">f32 prompt projections on the device (the trainer leaves them BF16).</param>
    private Pair Open(Model m, List<LoraLayer> loras, string? kv = null, bool exact = false)
    {
        if (kv is null)
            AskedKvField.SetValue(null, null);
        else
            GpuEngine.RequestedKvFormat = kv;
        var session = LoraTrainer.OpenSession(m.Plan, m.Store, null, loras);
        var device = LoraTrainer.DeviceForward.Open(m.Plan, m.Store, null, loras);
        if (exact)
            EngineOf(device).ExactPrefill = true;
        if (kv is not null)
            Assert.Equal(kv, EngineOf(device).KvFormat);
        return new Pair { M = m, Loras = loras, Session = session, Device = device };
    }

    private static readonly Tensor2D None = new([], 0, 0);

    private static List<(float[] A, float[] B)> Zero(List<LoraLayer> loras) =>
        loras.Select(l => (new float[l.A.Length], new float[l.B.Length])).ToList();

    /// <summary>Mean per-row loss over <paramref name="examples"/> and, when asked, its gradient (as Train forms it).</summary>
    private static (double Loss, double[] PerExample, List<(float[] A, float[] B)>? Grads) Run(Pair p, bool device,
        IReadOnlyList<LoraExample> examples, bool grads)
    {
        var g = grads ? Zero(p.Loras) : null;
        var capture = p.Loras.Select(l => l.Layer).ToHashSet();
        double loss = 0;
        int rowsTotal = 0;
        var per = new double[examples.Count];
        for (int i = 0; i < examples.Count; i++)
        {
            var e = examples[i];
            double l;
            int rows;
            if (device)
            {
                (l, rows) = LoraTrainer.LossAndGrad(p.Rt, p.M.Plan, e, None, 0, p.Loras, g, 1.0, p.Device);
            }
            else
            {
                var upper = ManagedUpper(p.Rt, e, capture);
                var (hl, dx) = LoraTrainer.HeadLossGrad(p.Rt, p.M.Plan, upper.Final, e.Completion, 1.0, g is not null);
                (l, rows) = (hl, upper.Final.Rows);
                if (g is not null)
                    LoraGradsMethod.Invoke(null, [p.Rt, p.M.Plan, upper, dx!, rows, p.M.Plan.HiddenSize, p.Loras, g]);
            }
            per[i] = l / rows;
            loss += l;
            rowsTotal += rows;
        }
        if (g is not null)
        {
            foreach (var (a, b) in g)
            {
                for (int j = 0; j < a.Length; j++) a[j] /= rowsTotal;
                for (int j = 0; j < b.Length; j++) b[j] /= rowsTotal;
            }
        }
        return (loss / rowsTotal, per, g);
    }

    private static double Norm(IEnumerable<float> v) => Math.Sqrt(v.Sum(x => (double)x * x));

    private static double RelErr(float[] got, float[] want) =>
        Math.Sqrt(got.Zip(want, (x, y) => ((double)x - y) * ((double)x - y)).Sum()) / Math.Max(1e-30, Norm(want));

    /// <summary>The central difference of the loss along a unit direction of layer <paramref name="i"/>'s B, step h.</summary>
    private static double Measured(Pair p, bool device, IReadOnlyList<LoraExample> examples, int i, float[] dir, double h = 1e-2)
    {
        var l = p.Loras[i];
        var saved = (float[])l.B.Clone();
        try
        {
            for (int j = 0; j < l.B.Length; j++) l.B[j] = saved[j] + (float)(h * dir[j]);
            double plus = Run(p, device, examples, false).Loss;
            for (int j = 0; j < l.B.Length; j++) l.B[j] = saved[j] - (float)(h * dir[j]);
            double minus = Run(p, device, examples, false).Loss;
            return (plus - minus) / (2 * h);
        }
        finally
        {
            Array.Copy(saved, l.B, saved.Length);
        }
    }

    private static float[] Unit(float[] v)
    {
        double n = Norm(v);
        return v.Select(x => (float)(x / n)).ToArray();
    }

    private static JsonSerializerOptions LogJson { get; } = new()
    {
        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    private (LoraTrainReport Report, List<JsonElement> Log) Train(Model m, bool device, LoraTrainOptions options,
        IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval)
    {
        AskedKvField.SetValue(null, null);   // the trainer as it runs: the container's KV format
        var log = new List<JsonElement>();
        var report = LoraTrainer.Train(m.Container, m.Component, train, eval, options with { DeviceForward = device },
            entry => log.Add(JsonSerializer.SerializeToElement(entry, LogJson)));
        return (report, log);
    }

    // ── 1. losses ─────────────────────────────────────────────────────

    // Device (BF16 prompt activations, FP16 KV) vs managed, per-row mean loss, relative: measured up to 1.1e-3 on the
    // shared fixture and 2.8e-5 on the dense one (2.2e-7 with f32 prompt and KV: Gradients_From_The_Device_Forward...).
    private const double LossTol = 2.5e-3;

    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void Initial_And_Per_Example_Losses_Match_The_Managed_Trainer(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var layers = TrainableLayers(m);
        var train = Examples("t", 4, 0);
        var eval = Examples("e", 3, 2);
        var options = new LoraTrainOptions { Steps = 1, Rank = 4, LearningRate = 1e-2, GradChecks = 0, EvalEvery = 1, TargetLoss = 0, Layers = layers, Seed = 3 };
        var (managed, _) = Train(m, false, options, train, eval);
        var (device, deviceLog) = Train(m, true, options, train, eval);
        var engineEntry = Assert.Single(deviceLog, e => e.GetProperty("kind").GetString() == "device");
        Assert.True(engineEntry.GetProperty("engine").GetBoolean());
        Assert.Contains(device.Notes, n => n.Contains("device engine"));

        double initial = Math.Abs(device.InitialLoss - managed.InitialLoss) / managed.InitialLoss;
        _out.WriteLine($"{kind}, layers [{string.Join(", ", layers)}]: initial loss managed {managed.InitialLoss:F6}, device {device.InitialLoss:F6}, relative diff {initial:E3}");
        double worst = initial;
        foreach (var (set, a, b) in new[] { ("train", managed.TrainBefore, device.TrainBefore), ("eval", managed.EvalBefore, device.EvalBefore),
                                            ("train after 1 step", managed.TrainAfter, device.TrainAfter), ("eval after 1 step", managed.EvalAfter, device.EvalAfter) })
        {
            Assert.Equal(a.Count, b.Count);
            for (int i = 0; i < a.Count; i++)
            {
                double d = Math.Abs(a[i].Loss - b[i].Loss) / a[i].Loss;
                worst = Math.Max(worst, d);
                _out.WriteLine($"  {set} {a[i].Id}: managed {a[i].Loss:F6}, device {b[i].Loss:F6}, relative diff {d:E3}; decoded {(a[i].Output.SequenceEqual(b[i].Output) ? "the same" : $"[{string.Join(",", a[i].Output)}] vs [{string.Join(",", b[i].Output)}]")}");
                Assert.Equal(a[i].Exact, b[i].Exact);
            }
        }
        // One Adam step moves each factor by about lr·sign(g): the two steps agree where the gradients' signs do, and
        // an entry whose gradient is near zero can take either sign (logged, not asserted).
        for (int i = 0; i < layers.Length; i++)
        {
            double rel = RelErr(device.Layers[i].B, managed.Layers[i].B);
            _out.WriteLine($"  layer {layers[i]}: B after one step, relative difference {rel:E3}");
        }
        _out.WriteLine($"{kind}: worst relative loss diff {worst:E3} (tolerance {LossTol:E1})");
        Assert.True(worst <= LossTol, $"{kind}: device vs managed losses differ by up to {worst:E3}");
    }

    // ── 2. gradients ──────────────────────────────────────────────────

    // Relative L2 error of the device-forward gradient against the managed one. As the trainer runs it (BF16 prompt
    // activations) measured up to 2.2e-2 (shared, last layer) and 1.1e-2 (lower); with f32 prompt and KV up to 2.1e-6:
    // the gap is the BF16 rounding of the forward pass, not the backward.
    private const double GradTolBf16 = 5e-2, GradTolExact = 1e-5;

    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void Gradients_From_The_Device_Forward_Match_The_Managed_Ones(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        int last = m.Last, lower = 1;
        var examples = Examples("g", 3, 0);

        // Where the trainer's own managed pass runs (above the n-gram embedding), the full pass here is that pass.
        {
            var loras = Loras(m, [last], seed: 5, bSize: 0.05);
            using var p = Open(m, loras);
            var full = Run(p, false, examples, true);
            var cached = Zero(loras);
            double loss = 0;
            int rows = 0;
            foreach (var e in examples)
            {
                var r = LoraTrainer.LossAndGrad(p.Rt, m.Plan, e, LoraTrainer.Prefix(p.Rt, e, last), last, loras, cached);
                loss += r.Loss;
                rows += r.Rows;
            }
            double lossDiff = Math.Abs(loss / rows - full.Loss), gDiff = RelErr(cached[0].B.Select(x => x / rows).ToArray(), full.Grads![0].B);
            _out.WriteLine($"{kind}: managed full pass vs the trainer's cached pass at layer {last}: loss {lossDiff:E3}, grad B {gDiff:E3}");
            Assert.True(lossDiff <= 1e-6 && gDiff <= 1e-5, $"the reference pass is not the trainer's: {lossDiff:E3}, {gDiff:E3}");
        }

        foreach (double bSize in new[] { 0.0, 0.05 })
        {
            foreach (bool exact in new[] { false, true })
            {
                var loras = Loras(m, [lower, last], seed: 7, bSize: bSize);
                using var p = Open(m, loras, kv: exact ? "f32" : null, exact: exact);
                var managed = Run(p, false, examples, true);
                var device = Run(p, true, examples, true);
                // The device engine is deterministic run to run: the same factors give the same bits.
                var again = Run(p, true, examples, true);
                Assert.Equal(device.Loss, again.Loss);
                Assert.Equal(device.Grads![1].B, again.Grads![1].B);
                string mode = exact ? "f32 prompt, f32 KV" : "as the trainer runs it (BF16 prompt, FP16 KV)";
                _out.WriteLine($"{kind}, B ±{bSize}, device {mode}: loss managed {managed.Loss:F6}, device {device.Loss:F6}, |diff| {Math.Abs(managed.Loss - device.Loss):E3}");
                for (int i = 0; i < loras.Count; i++)
                {
                    double ea = RelErr(device.Grads[i].A, managed.Grads![i].A), eb = RelErr(device.Grads[i].B, managed.Grads[i].B);
                    _out.WriteLine($"  layer {loras[i].Layer}{(loras[i].Layer == last ? " (last)" : "")}: |grad B| {Norm(managed.Grads[i].B):E3}, " +
                                   $"relative error grad A {(bSize == 0 ? "n/a (B = 0)" : ea.ToString("E3"))}, grad B {eb:E3}");
                    double tol = exact ? GradTolExact : GradTolBf16;
                    Assert.True(eb <= tol, $"{kind} layer {loras[i].Layer} ({mode}): grad B relative error {eb:E3} > {tol:E1}");
                    if (bSize > 0)
                        Assert.True(ea <= tol, $"{kind} layer {loras[i].Layer} ({mode}): grad A relative error {ea:E3} > {tol:E1}");
                }
            }
        }
    }

    // ── 3. gradient checks ────────────────────────────────────────────

    /// <summary>
    /// The trainer's check (a central difference of the loss along a unit direction of B, step 1e-2, at the step-1
    /// factors, B = 0), for the last layer and a lower one, managed and on the device in several precisions; then
    /// the same at a trained-looking B. For the last layer the device's ratio must be near 1. For the lower layer
    /// the gradient is the direct-residual approximation in both modes: its predicted values must agree between the
    /// modes (the same approximation) and its measured ones too (the same loss), whatever their ratio.
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void Gradient_Checks_On_The_Device_Match_The_Managed_Ones(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        int last = m.Last, lower = 1;
        var examples = Examples("c", 3, 1);
        var modes = new (string Name, string? Kv, bool Exact)[]
        {
            ("trainer (bf16 prompt, fp16 kv)", null, false), ("bf16 prompt, f32 kv", "f32", false), ("f32 prompt, fp16 kv", "fp16", true),
            ("f32 prompt, f32 kv", "f32", true), ("bf16 prompt, nvfp4 kv", "nvfp4", false), ("f32 prompt, nvfp4 kv", "nvfp4", true),
        };
        var failures = new List<string>();
        foreach (double bSize in new[] { 0.0, 0.05 })
        {
            var dirRng = new Random(11);
            var loras0 = Loras(m, [lower, last], seed: 9, bSize: bSize);
            var randomDirs = loras0.Select(l => Unit(Enumerable.Range(0, l.B.Length).Select(_ => (float)(dirRng.NextDouble() * 2 - 1)).ToArray())).ToList();
            // Managed first: its gradient gives the gradient direction both modes are checked along.
            (double Pred, double Meas)[,] managedChecks = new (double, double)[2, 2];
            List<float[]> gradDirs;
            double loss;
            {
                using var p = Open(m, loras0);
                var run = Run(p, false, examples, true);
                var g = run.Grads!;
                loss = run.Loss;
                gradDirs = g.Select(x => Unit(x.B)).ToList();
                for (int i = 0; i < 2; i++)
                {
                    for (int d = 0; d < 2; d++)
                    {
                        var dir = d == 0 ? randomDirs[i] : gradDirs[i];
                        double pred = g[i].B.Zip(dir, (x, y) => (double)x * y).Sum();
                        managedChecks[i, d] = (pred, Measured(p, false, examples, i, dir));
                    }
                }
            }
            _out.WriteLine($"{kind} B ±{bSize}: loss {loss:F4}, f32 floor of the central difference {FdFloor(loss):E2}");
            for (int i = 0; i < 2; i++)
                for (int d = 0; d < 2; d++)
                {
                    var (pr, me) = managedChecks[i, d];
                    _out.WriteLine($"{kind} B ±{bSize} layer {loras0[i].Layer} {(d == 0 ? "random  " : "gradient")} managed: predicted {pr:E5}, measured {me:E5}, ratio {pr / me:F4}");
                    if (loras0[i].Layer == last && !LastOk(pr, me, loss))
                        failures.Add($"{kind} B ±{bSize} last layer managed: predicted {pr}, measured {me}");
                }
            foreach (var (name, kv, exact) in modes)
            {
                using var p = Open(m, Loras(m, [lower, last], seed: 9, bSize: bSize), kv, exact);
                var g = Run(p, true, examples, true).Grads!;
                for (int i = 0; i < 2; i++)
                {
                    for (int d = 0; d < 2; d++)
                    {
                        var dir = d == 0 ? randomDirs[i] : gradDirs[i];
                        double pred = g[i].B.Zip(dir, (x, y) => (double)x * y).Sum();
                        double meas = Measured(p, true, examples, i, dir);
                        var (mp, mm) = managedChecks[i, d];
                        bool isLast = p.Loras[i].Layer == last;
                        _out.WriteLine($"{kind} B ±{bSize} layer {p.Loras[i].Layer} {(d == 0 ? "random  " : "gradient")} device {name}: predicted {pred:E5}, measured {meas:E5}, " +
                                       $"ratio {pred / meas:F4}, |pred - meas| {Math.Abs(pred - meas):E2}; vs managed: predicted {Math.Abs(pred - mp) / Math.Abs(mp):E2}, measured {Math.Abs(meas - mm) / Math.Abs(mm):E2}");
                        if (isLast && !LastOk(pred, meas, loss))
                        {
                            // The last layer's gradient is the whole chain, and nothing on the device lies between its
                            // LoRA and the final residual but the addend itself: the check holds in every precision.
                            failures.Add($"{kind} B ±{bSize} last layer, device {name}: predicted {pred}, measured {meas}");
                        }
                        else if (!isLast && exact && kv == "f32" &&
                                 !(Math.Abs(pred - mp) <= 1e-2 * Math.Abs(mp) && Math.Abs(meas - mm) <= 1e-2 * Math.Abs(mm)))
                        {
                            // The same approximation as managed: the same predicted and measured values.
                            failures.Add($"{kind} B ±{bSize} layer {p.Loras[i].Layer}, device {name}: predicted {pred} vs managed {mp}, measured {meas} vs {mm}");
                        }
                    }
                }
            }
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>The trainer's step along B.</summary>
    private const double FdStep = 1e-2;

    /// <summary>What f32 rounding of the summed loss alone leaves in a central difference: two ulps of the loss over
    /// the 2h step. A direction with a small derivative (a random one, nearly orthogonal to the gradient) can have a
    /// ratio far from 1 on this floor alone, in either mode; see the output.</summary>
    /// <remarks>The loss is logZ − logit[target], each term of the size of the logits (order 1 to 10 here), so a small
    /// loss rounds as an order-1 one does: the floor is taken at a loss of 1 at least.</remarks>
    private static double FdFloor(double loss) => 2 * Math.Max(loss, 1) * Math.Pow(2, -23) / (2 * FdStep);

    private static bool LastOk(double predicted, double measured, double loss) =>
        Math.Abs(predicted - measured) <= LastRatioTol * Math.Abs(measured) + FdFloor(loss);

    // |ratio - 1| for the last layer on the device; measured, see the output.
    private const double LastRatioTol = 2e-3;

    /// <summary>The trainer's own gradient checks (GradChecks = 2, at step 1) in both modes, on the layers the managed
    /// trainer accepts.</summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void The_Trainers_Own_Gradient_Check_In_Device_Mode(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var layers = TrainableLayers(m);
        var train = Examples("t", 4, 0);
        var options = new LoraTrainOptions { Steps = 1, Rank = 4, LearningRate = 1e-2, GradChecks = 2, EvalEvery = 1, TargetLoss = 0, Decode = false, Layers = layers, Seed = 5 };
        var (managedReport, managedLog) = Train(m, false, options, train, []);
        var (deviceReport, deviceLog) = Train(m, true, options, train, []);
        List<JsonElement> Checks(List<JsonElement> log) => log.Where(e => e.GetProperty("kind").GetString() == "gradcheck").ToList();
        var mc = Checks(managedLog);
        var dc = Checks(deviceLog);
        Assert.Equal(2 * layers.Length, dc.Count);
        Assert.Equal(mc.Count, dc.Count);
        for (int i = 0; i < dc.Count; i++)
        {
            int layer = dc[i].GetProperty("layer").GetInt32();
            string direction = dc[i].GetProperty("direction").GetString()!;
            double dp = dc[i].GetProperty("predicted").GetDouble(), dm = dc[i].GetProperty("measured").GetDouble();
            double mp = mc[i].GetProperty("predicted").GetDouble(), mm = mc[i].GetProperty("measured").GetDouble();
            _out.WriteLine($"{kind} layer {layer} {direction}: managed predicted {mp:E5} measured {mm:E5} ratio {mp / mm:F4}; device predicted {dp:E5} measured {dm:E5} ratio {dp / dm:F4}");
            if (layer == m.Last)
            {
                Assert.True(LastOk(dp, dm, deviceReport.InitialLoss), $"{kind}: the device's last-layer check, predicted {dp}, measured {dm}");
                Assert.True(LastOk(mp, mm, managedReport.InitialLoss), $"{kind}: the managed last-layer check, predicted {mp}, measured {mm}");
            }
        }
    }

    // ── 3b. what does make the last layer's check noisy: an FP16 head ──

    /// <summary>The loss with the head as the lean working set runs it on a CUDA host (the 35B's case: its f32
    /// weights do not fit, so <see cref="LoraTrainer.ChooseWorkingSet"/> picks Lean, and TryLeanDevice puts the head
    /// on the device as FP16): the final-normed rows are cast to FP16 (amql_cuda_gemm_transposed_b's
    /// cast_f32_to_f16), times FP16 weights, f32 accumulation. The tiny fixtures' heads are under the size that
    /// takes that path (CudaMinimumMacs), so it is computed here as the kernel computes it.</summary>
    private static double Fp16HeadLoss(Pair p, bool device, IReadOnlyList<LoraExample> examples)
    {
        var output = p.M.Plan.Output!;
        var head = p.Rt.Weights.Matrix(output.Projection, output.StoredRows, output.HiddenSize);
        var w = new float[output.HiddenSize];
        var capture = p.Loras.Select(l => l.Layer).ToHashSet();
        double total = 0;
        int rowsTotal = 0;
        foreach (var e in examples)
        {
            var upper = device ? p.Device.Run(e, capture) : ManagedUpper(p.Rt, e, capture);
            var normed = p.Rt.FinalNorm(upper.Final.Clone());
            for (int r = 0; r < normed.Rows; r++)
            {
                var x = normed.Row(r).ToArray().Select(v => (float)(Half)v).ToArray();
                var logits = new double[output.VocabSize];
                for (int v = 0; v < output.VocabSize; v++)
                {
                    head.CopyRowTo(v, w);
                    float s = 0;
                    for (int h = 0; h < w.Length; h++)
                        s += (float)(Half)w[h] * x[h];
                    logits[v] = s * (output.Multiplier ?? 1.0);
                }
                double max = logits.Max();
                total += max + Math.Log(logits.Sum(l => Math.Exp(l - max))) - logits[e.Completion[r]];
            }
            rowsTotal += normed.Rows;
        }
        return total / rowsTotal;
    }

    /// <summary>
    /// At a low loss (as on the 35B run, ~0.06), the last layer's check against the exact loss and against the loss
    /// with an FP16 head, on the device and managed. The trainer's backward pass is the same in both; the head is the
    /// managed runtime's in both modes, so whatever an FP16 head does to the check it does to managed mode too.
    /// </summary>
    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void An_Fp16_Head_Makes_The_Last_Layers_Check_Noisy_In_Either_Mode(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        int last = m.Last;
        var train = new List<LoraExample> { new("memo", [5, 17, 33, 60, 8, 3, 11, 29, 47, 71], [90, 44, 101, 12, 90, 71]), new("memo2", [5, 17, 34, 61, 9, 3, 11, 29, 47, 72], [12, 90, 44, 101, 7, 90]) };
        var (report, _) = Train(m, true, new LoraTrainOptions
        {
            Steps = 400, Rank = 4, LearningRate = 2e-2, GradChecks = 0, EvalEvery = 5, TargetLoss = 0.06, Decode = false, Layers = [last], Seed = 17,
        }, train, []);
        var trained = report.Layers.Select(l => new LoraLayer
        {
            Layer = l.Layer, Down = l.Down, Hidden = l.Hidden, Inter = l.Inter, Rank = l.Rank, Scale = l.Scale, A = (float[])l.A.Clone(), B = (float[])l.B.Clone(),
        }).ToList();
        using var p = Open(m, trained);
        var exact = Run(p, true, train, true);
        double loss16 = Fp16HeadLoss(p, true, train);
        _out.WriteLine($"{kind}: trained to loss {exact.Loss:F5} in {report.StepsRun} steps; with an FP16 head {loss16:F5}; f32 floor {FdFloor(exact.Loss):E2}");
        var g = exact.Grads![0].B;
        var rng = new Random(23);
        double worstExact = 0, worst16Gradient = 0;
        var ratios16 = new List<double>();
        for (int c = 0; c < 8; c++)
        {
            bool gradient = c % 2 == 1;
            var dir = gradient ? Unit(g) : Unit(Enumerable.Range(0, g.Length).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray());
            double pred = g.Zip(dir, (x, y) => (double)x * y).Sum();
            double meas = Measured(p, true, train, 0, dir);
            var l = p.Loras[0];
            var saved = (float[])l.B.Clone();
            for (int j = 0; j < l.B.Length; j++) l.B[j] = saved[j] + (float)(FdStep * dir[j]);
            double plus = Fp16HeadLoss(p, true, train), plusManaged = Fp16HeadLoss(p, false, train);
            for (int j = 0; j < l.B.Length; j++) l.B[j] = saved[j] - (float)(FdStep * dir[j]);
            double minus = Fp16HeadLoss(p, true, train), minusManaged = Fp16HeadLoss(p, false, train);
            Array.Copy(saved, l.B, saved.Length);
            double meas16 = (plus - minus) / (2 * FdStep), meas16Managed = (plusManaged - minusManaged) / (2 * FdStep);
            _out.WriteLine($"  {(gradient ? "gradient" : "random  ")}: predicted {pred:E4}; exact loss measured {meas:E4} ratio {pred / meas:F4}; " +
                           $"FP16 head measured {meas16:E4} ratio {pred / meas16:F4} (managed forward, FP16 head: ratio {pred / meas16Managed:F4})");
            worstExact = Math.Max(worstExact, Math.Abs(pred - meas) - LastRatioTol * Math.Abs(meas));
            if (gradient)
                worst16Gradient = Math.Max(worst16Gradient, Math.Abs(pred / meas16 - 1));
            ratios16.Add(pred / meas16);
        }
        _out.WriteLine($"{kind}: worst exact excess {worstExact:E2} (floor {FdFloor(exact.Loss):E2}); FP16-head ratios {string.Join(", ", ratios16.Select(r => r.ToString("F3")))}; " +
                       $"worst |ratio - 1| along the gradient with an FP16 head {worst16Gradient:F3}");
        Assert.True(worstExact <= FdFloor(exact.Loss), $"{kind}: the exact-loss check at a low loss is off by {worstExact:E2}");
        // ...and the FP16 head alone moves the check's ratio far from 1 (measured: see the output).
        Assert.True(ratios16.Max(r => Math.Abs(r - 1)) > 0.1, $"{kind}: an FP16 head left every ratio near 1: {string.Join(", ", ratios16)}");
    }

    // ── 4. a short training run, then served through the seam ────────

    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void A_Device_Run_Learns_A_Memorisable_Example_And_The_Saved_Adapter_Serves_It_Through_The_Seam(string kind)
    {
        if (!Gpu())
            return;
        using var m = Open(kind);
        var layers = TrainableLayers(m);
        var train = new List<LoraExample> { new("memo", [5, 17, 33, 60, 8, 3, 11, 29, 47, 71], [90, 44, 101, 12, 90, 71]) };
        var options = new LoraTrainOptions
        {
            Steps = 150, Rank = 4, LearningRate = 2e-2, GradChecks = 0, EvalEvery = 10, TargetLoss = 0.05, Layers = layers, Seed = 13, ExtraDecodeTokens = 0,
        };
        var (managed, _) = Train(m, false, options, train, []);
        var (device, deviceLog) = Train(m, true, options, train, []);
        var steps = deviceLog.Where(e => e.GetProperty("kind").GetString() == "step").Select(e => e.GetProperty("loss").GetDouble()).ToList();
        _out.WriteLine($"{kind}, layers [{string.Join(", ", layers)}]: managed {managed.InitialLoss:F4} -> {managed.FinalLoss:F4} in {managed.StepsRun} steps, " +
                       $"exact {managed.TrainAfter[0].Exact}; device {device.InitialLoss:F4} -> {device.FinalLoss:F4} in {device.StepsRun} steps, exact {device.TrainAfter[0].Exact}");
        _out.WriteLine($"  before: managed exact {managed.TrainBefore[0].Exact} [{string.Join(",", managed.TrainBefore[0].Output)}], device [{string.Join(",", device.TrainBefore[0].Output)}]");
        _out.WriteLine($"  after: managed [{string.Join(",", managed.TrainAfter[0].Output)}], device [{string.Join(",", device.TrainAfter[0].Output)}]");
        Assert.False(device.TrainBefore[0].Exact, "the base model must not already say it");
        Assert.True(device.FinalLoss < device.InitialLoss / 4, $"device loss {device.InitialLoss} -> {device.FinalLoss}");
        Assert.True(steps.Last() < steps.First());
        Assert.True(device.TrainAfter[0].Exact, "the device run decodes the completion exactly");
        Assert.Equal(managed.TrainAfter[0].Exact, device.TrainAfter[0].Exact);
        Assert.Equal(train[0].Completion, device.TrainAfter[0].Output.Take(train[0].Completion.Length));

        // Saved as lora-train saves it, loaded as a server loads it, served through the per-sequence seam on a
        // fresh engine (the server's settings: BF16 prompt, the container's KV format).
        string dir = Path.Combine(_dir.Path, "adapter-" + kind);
        Directory.CreateDirectory(dir);
        TrainedLora.Save(dir, device.Layers, m.Container.Index.Model, null);
        var adapter = LoraAdapter.Load(dir, "memo");
        adapter.ValidateAgainst(m.Store);
        AskedKvField.SetValue(null, null);
        using var engine = GpuEngine.TryCreate(m.Plan, new WeightLoader(m.Store, null), out var why) ?? throw new InvalidOperationException(why);
        var lora = engine.LoadLora("memo", adapter.Targets);
        int[] Decode(DeviceLora? with)
        {
            var seq = engine.NewSequence();
            try
            {
                engine.SetLora(seq, with);
                var logits = engine.Prefill(seq, train[0].Prompt);
                var output = new List<int>();
                while (output.Count < train[0].Completion.Length)
                {
                    output.Add(Sampler.ArgMax(logits));
                    if (output.Count < train[0].Completion.Length)
                        logits = engine.Step(new[] { seq }, new[] { output[^1] })[0];
                }
                return output.ToArray();
            }
            finally
            {
                engine.SetLora(seq, null);
                engine.Release(seq);
            }
        }
        var served = Decode(lora);
        var bare = Decode(null);
        _out.WriteLine($"  served through the seam: [{string.Join(",", served)}]; without the adapter [{string.Join(",", bare)}]");
        Assert.Equal(train[0].Completion, served);
        Assert.NotEqual(train[0].Completion, bare);
    }
}
