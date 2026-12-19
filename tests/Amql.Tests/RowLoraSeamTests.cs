using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The per-sequence LoRA seam on the device engine (GpuEngine.RowLora.cs; docs/dynamic-prefix-learning-adapters.md,
/// section 1 and "Acceptance / verification"). The oracle is the existing compose-and-merge path: an engine built over
/// the weights with the LoRA merged in (<see cref="LoraAdapter.ComposeUpdates"/>). The merged weight is rounded back
/// to the stored BF16 while the seam adds its update in f32, so the two agree to the rounding floor, not bit for bit;
/// every comparison also checks that the LoRA moves the logits by far more than that floor, so a pass means something.
/// The managed reference (<see cref="RowLoraPath"/> on the managed runtime) is compared too, against the
/// device-versus-managed floor measured on the base weights. Skips without CUDA (set AMQL_REQUIRE_GPU=1 to fail instead).
/// </summary>
[Collection("gpu")]
public sealed class RowLoraSeamTests : IDisposable
{
    // Merged-vs-seam logits, absolute (logits here are O(1..10)); measured, see the report in each test's output.
    private const double SeamTol = 5e-5;
    // Device seam vs the managed runtime (its own merge or its own seam).
    private const double ManagedTol = 5e-5;
    // Device seam vs the merge as served (rounded back to BF16): that rounding's own size on this fixture.
    private const double ServedTol = 5e-2;
    // The LoRA's effect on the logits must exceed the merged-vs-seam difference by this factor at least.
    private const double MinEffectRatio = 100;

    private readonly TempDir _dir = new();
    private readonly ITestOutputHelper _out;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public RowLoraSeamTests(ITestOutputHelper output)
    {
        _out = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _dir.Dispose();
    }

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    [Fact]
    public void The_Gpu_Is_Present_When_Required()
    {
        if (Environment.GetEnvironmentVariable("AMQL_REQUIRE_GPU") == "1")
        {
            Assert.True(Gpu(), "AMQL_REQUIRE_GPU=1 but CUDA is not enabled: the GPU tests below would pass without running");
        }
    }

    // ── fixtures ──────────────────────────────────────────────────────

    private sealed class Model(Vindex3Container container, OperandStore store, ComponentOpPlan plan) : IDisposable
    {
        public Vindex3Container Container { get; } = container;
        public OperandStore Store { get; } = store;
        public ComponentOpPlan Plan { get; } = plan;

        public void Dispose()
        {
            Store.Dispose();
            Container.Dispose();
        }
    }

    /// <summary>qwen4_exp-gdn-tiny with routed experts in NVFP4 and BF16 shared experts behind a sigmoid gate, in a
    /// four-stream gated residual: the production shape. Its sites are the shared experts' down-projections.</summary>
    private Model SharedExpertModel()
    {
        var container = Vindex3Container.Open(LoraTrainerQuantisedTests.QuantisedContainer(Path.Combine(_dir.Path, "se"), "qwen4_exp-gdn-tiny"));
        var store = container.CreateOperandStore();
        return new Model(container, store, Planner.Plan(container, "target", store));
    }

    /// <summary>qwen-lm-engine: a dense-FFN model with no post-FFN norm, whose sites are the dense down-projections.</summary>
    private Model DenseModel()
    {
        string lm = Path.Combine(_dir.Path, "dense");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        var container = Vindex3Container.Open(lm);
        var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store);
        return new Model(container, store, plan);
    }

    private Model Open(string kind) => kind == "dense" ? DenseModel() : SharedExpertModel();

    private static int[] SiteLayers(ComponentOpPlan plan) =>
        Enumerable.Range(0, plan.Layers.Count).Where(i => LoraSites.Of(plan, i, out _) is not null).ToArray();

    /// <summary>A random rank-<paramref name="rank"/> LoRA on the sites of <paramref name="layers"/>: A, B uniform in
    /// ±<paramref name="size"/>, so B·A is several times the stored down-projection's entries.</summary>
    private static List<LoraTargetWeights> Lora(ComponentOpPlan plan, IEnumerable<int> layers, int seed, double size = 0.3, int rank = 4, double scale = 2)
    {
        var rng = new Random(seed);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * size)).ToArray();
        var targets = new List<LoraTargetWeights>();
        foreach (int at in layers)
        {
            var site = LoraSites.Of(plan, at, out var why) ?? throw new InvalidOperationException($"layer {at}: {why}");
            int hidden = plan.HiddenSize, inter = site.Ffn.IntermediateSize;
            targets.Add(new LoraTargetWeights(site.Ffn.Down.ObjectId, site.Ffn.Down.TensorName, hidden, inter, rank, scale,
                Values(rank * inter), Values(hidden * rank)));
        }
        return targets;
    }

    /// <summary>The LoRA merged into the weights, the merged matrices kept at f32. (Serving's patch rounds them back
    /// to the stored BF16, <see cref="MergedAsServed"/>: on this fixture that rounding alone moves the logits by up to
    /// ~1e-2, more than the seam's own error by three orders, and the indexer's top-k choice can turn it into a
    /// different selection; so the f32 merge is the oracle, and the served one is checked in its own test.)</summary>
    private static WeightPatch Merged(IReadOnlyList<LoraTargetWeights> targets) => WeightPatch.FromEntries(MergedAsServed(targets).Entries);

    private static WeightPatch MergedAsServed(IReadOnlyList<LoraTargetWeights> targets) =>
        LoraAdapter.ComposeUpdates(targets.Select(t => (t, 1.0)).ToList())!;

    private static GpuEngine Engine(Model m, WeightPatch? patch = null) => Engine(m, new WeightLoader(m.Store, patch));

    private static GpuEngine Engine(Model m, WeightLoader weights)
    {
        var engine = GpuEngine.TryCreate(m.Plan, weights, out var why) ?? throw new InvalidOperationException(why);
        engine.ExactPrefill = true;
        engine.RowInvariant = true;   // a batch row sums as a lone step does
        return engine;
    }

    private static int[] Prompt(int seed, int length) =>
        Enumerable.Range(0, length).Select(i => 3 + (i * 37 + seed * 53 + i * i * seed) % 120).ToArray();

    // ── runs and comparisons ──────────────────────────────────────────

    /// <summary>A lone sequence on <paramref name="engine"/> (running <paramref name="lora"/>): the prompt's last
    /// logits, then a step's for each token of <paramref name="feed"/>.</summary>
    private static List<float[]> Run(GpuEngine engine, DeviceLora? lora, int[] prompt, IReadOnlyList<int> feed)
    {
        var seq = engine.NewSequence();
        try
        {
            engine.SetLora(seq, lora);
            var logits = new List<float[]> { engine.Prefill(seq, prompt) };
            foreach (int t in feed)
            {
                logits.Add(engine.Step(new[] { seq }, new[] { t })[0]);
            }
            return logits;
        }
        finally
        {
            engine.Release(seq);
        }
    }

    /// <summary>Greedy decoding of <paramref name="steps"/> tokens; the tokens it fed.</summary>
    private static (List<float[]> Logits, List<int> Fed) Greedy(GpuEngine engine, DeviceLora? lora, int[] prompt, int steps)
    {
        var seq = engine.NewSequence();
        try
        {
            engine.SetLora(seq, lora);
            var logits = new List<float[]> { engine.Prefill(seq, prompt) };
            var fed = new List<int>();
            for (int i = 0; i < steps; i++)
            {
                int t = Sampler.ArgMax(logits[^1]);
                fed.Add(t);
                logits.Add(engine.Step(new[] { seq }, new[] { t })[0]);
            }
            return (logits, fed);
        }
        finally
        {
            engine.Release(seq);
        }
    }

    private static List<float[]> Managed(Model m, IReadOnlyList<LoraTargetWeights>? lora, int[] prompt, IReadOnlyList<int> feed)
    {
        using var session = new DecodeSession(m.Plan, m.Store) { AllowGpuEngine = false };
        RowLoraPath.Attach(session.Runtime, lora);
        var logits = new List<float[]> { session.Prefill(prompt).Data.ToArray() };
        foreach (int t in feed)
        {
            logits.Add(session.Step(t).Data.ToArray());
        }
        return logits;
    }

    private static double Diff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double d = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double x = Math.Abs((double)a[i] - b[i]);
            d = double.IsNaN(x) ? double.PositiveInfinity : Math.Max(d, x);
        }
        return d;
    }

    private static double Diff(IReadOnlyList<float[]> a, IReadOnlyList<float[]> b)
    {
        Assert.Equal(a.Count, b.Count);
        double d = 0;
        for (int i = 0; i < a.Count; i++)
        {
            d = Math.Max(d, Diff(a[i], b[i]));
        }
        return d;
    }

    private static double MaxAbs(IEnumerable<float[]> rows) => rows.SelectMany(r => r).Max(v => Math.Abs((double)v));

    /// <summary>Seam against merged within <see cref="SeamTol"/>, and the LoRA's effect (seam against base) at least
    /// <see cref="MinEffectRatio"/> times the larger of that tolerance and the measured difference.</summary>
    private void AssertMatchesMerged(string what, IReadOnlyList<float[]> seam, IReadOnlyList<float[]> merged, IReadOnlyList<float[]> base_)
    {
        double err = Diff(seam, merged), effect = Diff(seam, base_);
        _out.WriteLine($"{what}: |seam - merged| {err:E3}, |seam - base| {effect:E3}, max |logit| {MaxAbs(seam):F3}, ratio {effect / Math.Max(err, 1e-30):F0}");
        Assert.True(err <= SeamTol, $"{what}: seam vs merged differ by {err:E3} > {SeamTol:E1} (effect {effect:E3})");
        Assert.True(effect >= MinEffectRatio * Math.Max(err, SeamTol),
            $"{what}: the LoRA moves the logits by {effect:E3}, not {MinEffectRatio}x the floor ({Math.Max(err, SeamTol):E3}): the test proves nothing");
    }

    // ── 1. a lone sequence ────────────────────────────────────────────

    [Theory]
    [InlineData("shared")]
    [InlineData("dense")]
    public void A_Lone_Sequence_With_The_Seam_Matches_The_Merged_Engine(string kind)
    {
        if (!Gpu())
        {
            return;
        }
        using var m = Open(kind);
        var sites = SiteLayers(m.Plan);
        int last = m.Plan.Layers.Count - 1;
        _out.WriteLine($"{kind}: {m.Plan.Layers.Count} layers, sites at [{string.Join(", ", sites)}]");
        Assert.Contains(last, sites);
        Assert.True(sites.Length >= 3, "several layers carry a site");
        if (kind == "shared")
        {
            Assert.All(sites, i => Assert.NotNull(LoraSites.Of(m.Plan, i, out _)!.Gate));
        }
        var layers = sites.Where((_, i) => i != 1).ToArray();   // several layers, the last among them, not all
        Assert.True(layers.Length >= 2 && layers.Contains(last));
        var x = Lora(m.Plan, layers, seed: 11);

        using var engine = Engine(m);
        using var merged = Engine(m, Merged(x));
        var dx = engine.LoadLora("x", x);
        Assert.Equal(layers, dx.Layers);
        Assert.True(engine.RowLoraRefusal is null);
        var prompt = Prompt(1, 24);
        var (seam, fed) = Greedy(engine, dx, prompt, 12);
        var viaMerged = Run(merged, null, prompt, fed);
        var baseRun = Run(engine, null, prompt, fed);
        AssertMatchesMerged($"{kind} lone prefill + 12 steps", seam, viaMerged, baseRun);
        // Prefill alone, then the steps alone.
        AssertMatchesMerged($"{kind} prefill", seam.Take(1).ToList(), viaMerged.Take(1).ToList(), baseRun.Take(1).ToList());
        AssertMatchesMerged($"{kind} steps", seam.Skip(1).ToList(), viaMerged.Skip(1).ToList(), baseRun.Skip(1).ToList());

        // The managed reference: its distance from the device engine on the base weights is the floor.
        var managedBase = Managed(m, null, prompt, fed);
        var managedSeam = Managed(m, x, prompt, fed);
        double floor = Diff(managedBase, baseRun), seamVsManaged = Diff(managedSeam, seam), managedEffect = Diff(managedSeam, managedBase);
        _out.WriteLine($"{kind}: device vs managed, base {floor:E3}; with the LoRA {seamVsManaged:E3}; managed effect {managedEffect:E3}");
        double managedTol = Math.Max(4 * floor, SeamTol);
        Assert.True(seamVsManaged <= managedTol, $"{kind}: seam vs managed path {seamVsManaged:E3} > {managedTol:E3} (base floor {floor:E3})");
        Assert.True(managedEffect >= MinEffectRatio * managedTol, $"{kind}: managed effect {managedEffect:E3} is not far above {managedTol:E3}");
    }

    /// <summary>
    /// At every size of LoRA the seam equals the f32 merge (a wrong scale, a missed layer or row would be a fixed
    /// fraction of the effect, near 1), and the managed merge agrees with both. The merge as served, rounded back to
    /// BF16, is off from all three by its rounding alone, which is not a fraction of the effect: it stays about the
    /// same size as the LoRA shrinks (logged, and bounded loosely).
    /// </summary>
    [Fact]
    public void The_Seam_Equals_The_F32_Merge_At_Every_Size_And_The_Served_Merge_Differs_By_Its_Rounding()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        var sites = SiteLayers(m.Plan);
        var prompt = Prompt(2, 16);
        using var engine = Engine(m);
        foreach (double size in new[] { 0.03, 0.1, 0.3, 1.0 })
        {
            var x = Lora(m.Plan, sites, seed: 5, size: size);
            var dx = engine.LoadLora($"x{size}", x);
            var (seam, fed) = Greedy(engine, dx, prompt, 6);
            List<float[]> f32, served;
            using (var merged = Engine(m, Merged(x)))
            {
                f32 = Run(merged, null, prompt, fed);
            }
            using (var merged = Engine(m, MergedAsServed(x)))
            {
                served = Run(merged, null, prompt, fed);
            }
            List<float[]> managedMerge;
            using (var session = new DecodeSession(m.Plan, m.Store, Merged(x)) { AllowGpuEngine = false })
            {
                managedMerge = [session.Prefill(prompt).Data.ToArray(), .. fed.Select(t => session.Step(t).Data.ToArray())];
            }
            var baseRun = Run(engine, null, prompt, fed);
            double err = Diff(seam, f32), effect = Diff(seam, baseRun), managed = Diff(seam, managedMerge), rounding = Diff(seam, served);
            _out.WriteLine($"size {size}: |seam - f32 merge| {err:E3}, |seam - managed merge| {managed:E3}, |seam - served (BF16) merge| {rounding:E3}, " +
                           $"|seam - base| {effect:E3}, err/effect {err / effect:E2}");
            Assert.True(err <= SeamTol && err <= 1e-3 * effect, $"size {size}: seam vs f32 merge {err:E3}, effect {effect:E3}");
            Assert.True(managed <= ManagedTol, $"size {size}: seam vs managed merge {managed:E3}");
            Assert.True(rounding <= ServedTol, $"size {size}: seam vs the served BF16 merge {rounding:E3}");
            engine.FreeLora(dx);
        }
    }

    // ── 2. a batched decode with mixed adapters ───────────────────────

    [Fact]
    public void A_Batched_Decode_With_Mixed_Adapters_Gives_Each_Row_Its_Own_Adapter()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        var sites = SiteLayers(m.Plan);
        int last = m.Plan.Layers.Count - 1;
        var x = Lora(m.Plan, sites, seed: 21);
        var y = Lora(m.Plan, new[] { sites[0], last }.Distinct(), seed: 22);
        using var engine = Engine(m);
        using var mergedX = Engine(m, Merged(x));
        using var mergedY = Engine(m, Merged(y));
        var dx = engine.LoadLora("x", x);
        var dy = engine.LoadLora("y", y);

        double batchFloor = 0;
        void Layout(string name, DeviceLora?[] layout, int steps = 8)
        {
            int n = layout.Length;
            var prompts = Enumerable.Range(0, n).Select(s => Prompt(10 + s, 6 + 3 * s)).ToArray();
            var seqs = layout.Select(_ => engine.NewSequence()).ToArray();
            var logits = new List<float[]>[n];
            var fed = Enumerable.Range(0, n).Select(_ => new List<int>()).ToArray();
            try
            {
                for (int s = 0; s < n; s++)
                {
                    engine.SetLora(seqs[s], layout[s]);
                    logits[s] = [engine.Prefill(seqs[s], prompts[s])];
                }
                for (int step = 0; step < steps; step++)
                {
                    var next = logits.Select(l => Sampler.ArgMax(l[^1])).ToArray();
                    engine.StepInPlace(seqs, next);
                    for (int s = 0; s < n; s++)
                    {
                        fed[s].Add(next[s]);
                        logits[s].Add(engine.HostLogits(s).ToArray());
                    }
                }
            }
            finally
            {
                foreach (var seq in seqs)
                {
                    engine.Release(seq);
                }
            }
            for (int s = 0; s < n; s++)
            {
                // The same prompt alone with the same adapter on this engine: the batch's own logic, to the bit
                // or to the batch-vs-lone floor.
                var lone = Run(engine, layout[s], prompts[s], fed[s]);
                double vsLone = Diff(logits[s], lone);
                var baseRun = layout[s] is null ? lone : Run(engine, null, prompts[s], fed[s]);
                _out.WriteLine($"{name} row {s} ({layout[s]?.Name ?? "none"}): |batch - lone same adapter| {vsLone:E3}");
                if (layout[s] is null)
                {
                    batchFloor = Math.Max(batchFloor, vsLone);
                    Assert.True(vsLone <= SeamTol, $"{name} row {s}: a base row differs from its lone run by {vsLone:E3}");
                    continue;
                }
                Assert.True(vsLone <= Math.Max(SeamTol, 4 * batchFloor), $"{name} row {s}: the batch row differs from the same adapter run alone by {vsLone:E3}");
                var oracle = ReferenceEquals(layout[s], dx) ? mergedX : mergedY;
                AssertMatchesMerged($"{name} row {s} ({layout[s]!.Name})", logits[s], Run(oracle, null, prompts[s], fed[s]), baseRun);
            }
        }

        Layout("[X, none, Y]", [dx, null, dy]);
        Layout("[X, X, none]", [dx, dx, null]);
        Layout("[none, X, Y, X]", [null, dx, dy, dx]);
        Layout("[none, none]", [null, null]);
        Layout("8 rows mixed", [dx, dy, null, dx, dx, dy, null, dy]);
        Layout("[Y]", [dy]);
        _out.WriteLine($"batch-vs-lone floor on base rows: {batchFloor:E3}");
    }

    // ── 3. changing adapters drops the captured graphs ────────────────

    [Fact]
    public void Changing_A_Sequences_Adapter_Recaptures_The_Decode_Graph()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        var x = Lora(m.Plan, SiteLayers(m.Plan), seed: 31);
        using var engine = Engine(m);
        using var mergedX = Engine(m, Merged(x));
        var dx = engine.LoadLora("x", x);
        var prompt = Prompt(3, 10);

        var (baseRun, fed) = Greedy(engine, null, prompt, 6);
        var mergedRun = Run(mergedX, null, prompt, fed);
        var seq = engine.NewSequence();
        List<float[]> Again()
        {
            engine.Reset(seq);
            var logits = new List<float[]> { engine.Prefill(seq, prompt) };
            foreach (int t in fed)
            {
                logits.Add(engine.Step(new[] { seq }, new[] { t })[0]);   // captured at the first, replayed after
            }
            return logits;
        }
        var first = Again();
        Assert.Equal(0, Diff(first, baseRun));
        engine.SetLora(seq, dx);
        Assert.Same(dx, GpuEngine.LoraOf(seq));
        AssertMatchesMerged("set X on a stepped sequence", Again(), mergedRun, baseRun);
        engine.SetLora(seq, null);
        Assert.Equal(0, Diff(Again(), baseRun));
        engine.SetLora(seq, dx);
        AssertMatchesMerged("X again", Again(), mergedRun, baseRun);
        engine.SetLora(seq, null);
        engine.Release(seq);

        // In a batch: a's adapter stays put while its neighbour b's changes; a goes on as it was.
        var pa = Prompt(4, 9);
        var pb = Prompt(5, 7);
        var a = engine.NewSequence();
        var b = engine.NewSequence();
        var aLogits = new List<float[]> { engine.Prefill(a, pa) };
        var bLogits = new List<float[]> { engine.Prefill(b, pb) };
        var aFed = new List<int>();
        var bFed = new List<int>();
        void Steps(int count)
        {
            for (int i = 0; i < count; i++)
            {
                int ta = Sampler.ArgMax(aLogits[^1]), tb = Sampler.ArgMax(bLogits[^1]);
                engine.StepInPlace(new[] { a, b }, new[] { ta, tb });
                aFed.Add(ta);
                bFed.Add(tb);
                aLogits.Add(engine.HostLogits(0).ToArray());
                bLogits.Add(engine.HostLogits(1).ToArray());
            }
        }
        Steps(3);
        engine.Reset(b);
        engine.SetLora(b, dx);
        bLogits = [engine.Prefill(b, pb)];
        bFed.Clear();
        Steps(4);
        var bX = bLogits.ToList();
        var bXFed = bFed.ToList();
        engine.SetLora(a, dx);   // a's adapter changes mid-sequence: from here its rows run X
        engine.Reset(b);
        engine.SetLora(b, null);
        bLogits = [engine.Prefill(b, pb)];
        bFed.Clear();
        int aBefore = aLogits.Count;
        Steps(3);
        // a: the base for its first 1 + 3 + 4 rows (graph captured with b on base, then with b on X).
        var aBase = Run(engine, null, pa, aFed);
        double aErr = Diff(aLogits.Take(aBefore).ToList(), aBase.Take(aBefore).ToList());
        _out.WriteLine($"a beside a changing neighbour: {aErr:E3}");
        Assert.True(aErr <= SeamTol, $"a's rows moved when only its neighbour's adapter changed: {aErr:E3}");
        // ...and differs once its own adapter is X (its state before was the base's: a mixed run, no oracle).
        Assert.True(Diff(aLogits.Skip(aBefore).ToList(), aBase.Skip(aBefore).ToList()) > MinEffectRatio * SeamTol, "a's own adapter took effect");
        // b on base after its X run: the base engine's run.
        var bBase = Run(engine, null, pb, bFed);
        Assert.True(Diff(bLogits, bBase) <= SeamTol, $"b back on base: {Diff(bLogits, bBase):E3}");
        engine.SetLora(a, null);
        engine.Release(a);
        engine.Release(b);
        // b's run on X beside a's base rows: the merged engine's.
        AssertMatchesMerged("b on X beside a base row", bX, Run(mergedX, null, pb, bXFed), Run(engine, null, pb, bXFed));
    }

    // ── 4. shared prefills and verifies ───────────────────────────────

    [Fact]
    public void Shared_Prefills_And_Verifies_With_Mixed_Adapters_Match_Each_Sequence_Alone()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        var sites = SiteLayers(m.Plan);
        var x = Lora(m.Plan, sites, seed: 41);
        var y = Lora(m.Plan, sites.Skip(1), seed: 42);
        using var engine = Engine(m);
        using var mergedX = Engine(m, Merged(x));
        using var mergedY = Engine(m, Merged(y));
        var dx = engine.LoadLora("x", x);
        var dy = engine.LoadLora("y", y);
        GpuEngine Oracle(DeviceLora? l) => l is null ? engine : ReferenceEquals(l, dx) ? mergedX : mergedY;

        // Lengths ascending, so the shared pass keeps this order (its members go shortest first): the two X
        // sequences are neighbouring segments, one launch.
        DeviceLora?[] layout = [dx, dx, null, dy, dx];
        var prompts = layout.Select((_, s) => Prompt(20 + s, 5 + 3 * s)).ToArray();
        var seqs = layout.Select(_ => engine.NewSequence()).ToArray();
        for (int s = 0; s < seqs.Length; s++)
        {
            engine.SetLora(seqs[s], layout[s]);
        }
        long passes = engine.SharedPrefillPasses;
        var many = engine.PrefillMany(seqs, prompts);
        Assert.True(engine.SharedPrefillPasses > passes, "the prompts shared a pass");
        for (int s = 0; s < seqs.Length; s++)
        {
            var lone = Run(engine, layout[s], prompts[s], []);
            double vsLone = Diff(many[s], lone[0]);
            _out.WriteLine($"PrefillMany row {s} ({layout[s]?.Name ?? "none"}): |many - lone| {vsLone:E3}");
            Assert.True(vsLone <= SeamTol, $"PrefillMany sequence {s} vs alone: {vsLone:E3}");
            if (layout[s] is not null)
            {
                AssertMatchesMerged($"PrefillMany sequence {s} ({layout[s]!.Name})", [many[s]], Run(Oracle(layout[s]), null, prompts[s], []),
                    Run(engine, null, prompts[s], []));
            }
        }

        // VerifyMany: four sequences' chosen token and a draft each (8 rows: the decode GEMV, as steps run),
        // against stepping them one by one.
        Assert.True(engine.VerifiesTogether, "this fixture verifies its sequences in one segmented pass");
        var vseqs = seqs.Take(4).ToArray();
        var rows = vseqs.Select((_, s) => new[] { Sampler.ArgMax(many[s]), 40 + 7 * s }).ToArray();
        engine.VerifyMany(vseqs, rows);
        var verified = new List<float[]>[vseqs.Length];
        for (int s = 0, at = 0; s < vseqs.Length; at += rows[s].Length, s++)
        {
            verified[s] = Enumerable.Range(0, rows[s].Length).Select(r => engine.HostLogits(at + r).ToArray()).ToList();
        }
        for (int s = 0; s < vseqs.Length; s++)
        {
            engine.Accept(vseqs[s], rows[s].Length);
            var stepped = Run(engine, layout[s], prompts[s], rows[s]).Skip(1).ToList();
            double vsSteps = Diff(verified[s], stepped);
            _out.WriteLine($"VerifyMany sequence {s} ({layout[s]?.Name ?? "none"}): |verify - steps| {vsSteps:E3}");
            Assert.True(vsSteps <= SeamTol, $"VerifyMany sequence {s} vs steps: {vsSteps:E3}");
            if (layout[s] is not null)
            {
                AssertMatchesMerged($"VerifyMany sequence {s} ({layout[s]!.Name})", verified[s],
                    Run(Oracle(layout[s]), null, prompts[s], rows[s]).Skip(1).ToList(), Run(engine, null, prompts[s], rows[s]).Skip(1).ToList());
            }
        }
        foreach (var seq in seqs)
        {
            engine.Release(seq);
        }

        // A lone verify with X.
        var p = Prompt(30, 12);
        var lv = engine.NewSequence();
        engine.SetLora(lv, dx);
        var tokens = new[] { Sampler.ArgMax(engine.Prefill(lv, p)), 11, 52, 77, 3 };
        engine.Verify(lv, tokens);
        var loneRows = Enumerable.Range(0, tokens.Length).Select(r => engine.HostLogits(r).ToArray()).ToList();
        engine.Accept(lv, tokens.Length);
        var loneSteps = Run(engine, dx, p, tokens).Skip(1).ToList();
        double lvErr = Diff(loneRows, loneSteps);
        _out.WriteLine($"lone Verify with X: |verify - steps| {lvErr:E3}");
        Assert.True(lvErr <= SeamTol, $"lone verify vs steps: {lvErr:E3}");
        AssertMatchesMerged("lone Verify with X", loneRows, Run(mergedX, null, p, tokens).Skip(1).ToList(), Run(engine, null, p, tokens).Skip(1).ToList());
        // Accept part of a verify: the next step goes on from the accepted row with X.
        engine.Verify(lv, [4, 5, 6]);
        engine.Accept(lv, 1);
        var after = engine.Step(new[] { lv }, new[] { 8 })[0];
        var expected = Run(mergedX, null, p, tokens.Concat(new[] { 4, 8 }).ToArray())[^1];
        Assert.True(Diff(after, expected) <= SeamTol, $"a step after a partial accept: {Diff(after, expected):E3}");
        engine.Release(lv);
    }

    // ── 5. updating, forking and freeing ──────────────────────────────

    [Fact]
    public void Updating_Forking_And_Freeing_A_Loaded_Lora()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        var sites = SiteLayers(m.Plan);
        var x = Lora(m.Plan, sites, seed: 51);
        var x2 = Lora(m.Plan, sites, seed: 52);                       // new values, the same layers, ranks and scale
        var x3 = x2.Select(t => t with { Scale = t.Scale * 1.5 }).ToList();   // a new scale: an argument the graph holds
        using var engine = Engine(m);
        var dx = engine.LoadLora("x", x);
        var prompt = Prompt(6, 11);

        // The merged oracle swaps its weights mid-sequence (GpuEngine.Patch.cs), as UpdateLora swaps the factors.
        var weights = new WeightLoader(m.Store, Merged(x));
        using var merged = Engine(m, weights);
        void Swap(IReadOnlyList<LoraTargetWeights> to)
        {
            using var prepared = merged.PreparePatch(weights.Over(m.Store, Merged(to)), out var why) ?? throw new InvalidOperationException(why);
            merged.ApplyPatch(prepared);
        }

        var seq = engine.NewSequence();
        var oracle = merged.NewSequence();
        engine.SetLora(seq, dx);
        var seam = new List<float[]> { engine.Prefill(seq, prompt) };
        var want = new List<float[]> { merged.Prefill(oracle, prompt) };
        var fed = new List<int>();
        void Step(int count)
        {
            for (int i = 0; i < count; i++)
            {
                int t = Sampler.ArgMax(seam[^1]);
                fed.Add(t);
                seam.Add(engine.Step(new[] { seq }, new[] { t })[0]);
                want.Add(merged.Step(new[] { oracle }, new[] { t })[0]);
            }
        }
        Step(4);
        engine.UpdateLora(dx, x2);
        Swap(x2);
        Assert.Same(dx, GpuEngine.LoraOf(seq));
        int updatedAt = seam.Count;
        Step(5);
        engine.UpdateLora(dx, x3);
        Swap(x3);
        Step(4);
        var baseRun = Run(engine, null, prompt, fed);
        AssertMatchesMerged("X, updated to X2 then X3 mid-decode", seam, want, baseRun);
        // The update took effect: the steps after it are not X's.
        List<float[]> xRun;
        using (var mergedX = Engine(m, Merged(x)))
        {
            xRun = Run(mergedX, null, prompt, fed);
        }
        double moved = Diff(seam.Skip(updatedAt).ToList(), xRun.Skip(updatedAt).ToList());
        _out.WriteLine($"after the update the steps moved from X's by {moved:E3}");
        Assert.True(moved > MinEffectRatio * SeamTol, "the update changed the outputs");

        // A fresh run on X3: the merged engine built over X3.
        using (var mergedX3 = Engine(m, Merged(x3)))
        {
            var (fresh, freshFed) = Greedy(engine, dx, prompt, 6);
            AssertMatchesMerged("a fresh run after the updates", fresh, Run(mergedX3, null, prompt, freshFed), Run(engine, null, prompt, freshFed));
        }

        // A fork runs its source's adapter; the two step together and agree.
        var fork = engine.Fork(seq);
        Assert.Same(dx, GpuEngine.LoraOf(fork));
        var forkFed = new List<int>(fed);
        var forkLogits = new List<float[]>();
        int next = Sampler.ArgMax(seam[^1]);
        for (int i = 0; i < 4; i++)
        {
            engine.StepInPlace(new[] { seq, fork }, new[] { next, next });
            forkFed.Add(next);
            var row0 = engine.HostLogits(0).ToArray();
            var row1 = engine.HostLogits(1).ToArray();
            Assert.True(Diff(row0, row1) == 0, $"a fork and its source, stepped together, differ by {Diff(row0, row1):E3}");
            forkLogits.Add(row1);
            want.Add(merged.Step(new[] { oracle }, new[] { next })[0]);
            next = Sampler.ArgMax(row1);
        }
        double forkErr = Diff(forkLogits, want.Skip(want.Count - 4).ToList());
        _out.WriteLine($"fork vs merged X3: {forkErr:E3}");
        Assert.True(forkErr <= SeamTol, $"the fork vs the merged X3 engine: {forkErr:E3}");

        // Freeing: refused while a sequence runs it, then done.
        Assert.Contains("still run by a sequence", Assert.Throws<InvalidOperationException>(() => engine.FreeLora(dx)).Message);
        Assert.Contains(dx, engine.Loras);
        engine.SetLora(seq, null);
        Assert.Throws<InvalidOperationException>(() => engine.FreeLora(dx));   // the fork still runs it
        engine.SetLora(fork, null);
        engine.FreeLora(dx);
        Assert.DoesNotContain(dx, engine.Loras);
        Assert.Throws<ObjectDisposedException>(() => engine.SetLora(seq, dx));
        Assert.Throws<ObjectDisposedException>(() => engine.UpdateLora(dx, x));
        engine.FreeLora(dx);   // twice: nothing
        // The sequences go on, on the base weights.
        var stepAfter = engine.Step(new[] { seq }, new[] { 9 })[0];
        Assert.All(stepAfter, v => Assert.True(float.IsFinite(v)));
        engine.Release(seq);
        engine.Release(fork);
        merged.Release(oracle);
    }

    // ── 6. what LoadLora refuses ──────────────────────────────────────

    [Fact]
    public void Load_Refuses_A_Target_That_Is_Not_A_Sites_Down_Projection_Or_Has_The_Wrong_Shape()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        using var engine = Engine(m);
        int last = m.Plan.Layers.Count - 1;
        var routed = m.Plan.Layers[last].Ffn!.Routed!;
        int hidden = m.Plan.HiddenSize, inter = routed.SharedExpert!.IntermediateSize, expertInter = routed.ExpertIntermediateSize;
        var good = Lora(m.Plan, [last], seed: 61)[0];

        string expertDown = $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}";
        var expert = good with { ObjectId = routed.Router.ObjectId, TensorName = expertDown, Cols = expertInter, A = new float[good.Rank * expertInter] };
        var e1 = Assert.Throws<InvalidDataException>(() => engine.LoadLora("expert", [expert]));
        Assert.Contains(routed.Router.ObjectId + "/" + expertDown, e1.Message);
        Assert.Contains("not a down-projection", e1.Message);

        var up = routed.SharedExpert.Up;
        var shareUp = good with { ObjectId = up.ObjectId, TensorName = up.TensorName };
        var e2 = Assert.Throws<InvalidDataException>(() => engine.LoadLora("up", [shareUp]));
        Assert.Contains(up.ObjectId + "/" + up.TensorName, e2.Message);

        var swapped = good with { Rows = inter, Cols = hidden };
        var e3 = Assert.Throws<InvalidDataException>(() => engine.LoadLora("shape", [swapped]));
        Assert.Contains(good.Key, e3.Message);
        Assert.Contains($"{hidden}×{inter}", e3.Message);

        var twice = Assert.Throws<InvalidDataException>(() => engine.LoadLora("twice", [good, good]));
        Assert.Contains("twice", twice.Message);

        var wide = Lora(m.Plan, [last], seed: 62, rank: GpuEngine.MaxLoraRank + 1);
        Assert.Contains("rank", Assert.Throws<InvalidDataException>(() => engine.LoadLora("wide", wide)).Message);

        // A refused load leaves nothing loaded; a good one then loads.
        Assert.Empty(engine.Loras);
        var ok = engine.LoadLora("ok", [good]);
        Assert.Equal(new[] { last }, ok.Layers);
        Assert.Equal(((long)good.A.Length + good.B.Length) * 4, ok.Bytes);
        // An update must keep its layers and ranks.
        Assert.Throws<ArgumentException>(() => engine.UpdateLora(ok, Lora(m.Plan, [last], seed: 63, rank: 2)));
        Assert.Throws<ArgumentException>(() => engine.UpdateLora(ok, Lora(m.Plan, [0, last], seed: 64)));
    }

    // ── 7. what PrefillCapturing keeps ────────────────────────────────

    [Fact]
    public void Prefill_Capturing_Keeps_What_The_Managed_Runtime_Computes()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        var sites = SiteLayers(m.Plan);
        var x = Lora(m.Plan, sites, seed: 71);
        using var engine = Engine(m);
        var dx = engine.LoadLora("x", x);
        var prompt = Prompt(7, 20);
        int hidden = m.Plan.HiddenSize;

        (Dictionary<int, float[]> Acts, Dictionary<int, float[]> Inputs, Dictionary<int, float[]> Gates, float[] Final) ManagedCapture(
            IReadOnlyList<LoraTargetWeights>? lora, int from, int rows)
        {
            using var session = new DecodeSession(m.Plan, m.Store) { AllowGpuEngine = false };
            var rt = session.Runtime;
            RowLoraPath.Attach(rt, lora);
            var inputs = new Dictionary<int, Tensor2D>();
            var gates = new Dictionary<int, Tensor2D>();
            rt.ResetKvCache();
            rt.FfnInputCapture = (layer, hf) => inputs[layer] = hf.Clone();
            rt.FfnWriteGateCapture = (layer, g) => gates[layer] = g.Clone();
            var xs = rt.Embed(prompt);
            var positions = Enumerable.Range(0, prompt.Length).ToArray();
            for (int l = 0; l < m.Plan.Layers.Count; l++)
            {
                xs = rt.RunLayerInternal(xs, l, positions, positions, appendKv: true);
            }
            rt.FfnInputCapture = null;
            rt.FfnWriteGateCapture = null;
            float[] Rows(Tensor2D t) => t.Data.AsSpan(from * t.Cols, rows * t.Cols).ToArray();
            var acts = sites.ToDictionary(l => l, l => Rows(RowLoraPath.Intermediate(rt, LoraSites.Of(m.Plan, l, out _)!.Ffn, inputs[l], hidden)));
            return (acts, sites.ToDictionary(l => l, l => Rows(inputs[l])),
                gates.Count == 0 ? [] : sites.ToDictionary(l => l, l => Rows(gates[l])), Rows(xs));
        }

        static double Rel(float[] a, float[] b)
        {
            Assert.Equal(a.Length, b.Length);
            return Diff(a, b) / Math.Max(1e-12, a.Max(v => Math.Abs((double)v)));
        }

        foreach (var (lora, dev) in new (IReadOnlyList<LoraTargetWeights>?, DeviceLora?)[] { (null, null), (x, dx) })
        {
            foreach (var (from, rows) in new[] { (0, prompt.Length), (5, 9), (prompt.Length - 1, 1) })
            {
                var seq = engine.NewSequence();
                engine.SetLora(seq, dev);
                var got = engine.PrefillCapturing(seq, prompt, sites, from, rows);
                // The capture does not disturb the pass: a step after it is a plain prefill's step.
                var afterCapture = engine.Step(new[] { seq }, new[] { 9 })[0];
                engine.Release(seq);
                var plain = Run(engine, dev, prompt, [9]);
                Assert.Equal(0, Diff(afterCapture, plain[1]));

                var want = ManagedCapture(lora, from, rows);
                string what = $"{(dev is null ? "no adapter" : "X")}, rows [{from}, {from + rows})";
                Assert.Equal(sites.Order(), got.Acts.Keys.Order());
                Assert.Equal(sites.Order(), got.Inputs.Keys.Order());   // every site here is a gated shared expert
                double acts = sites.Max(l => Rel(want.Acts[l], got.Acts[l]));
                double inputs = sites.Max(l => Rel(want.Inputs[l], got.Inputs[l]));
                double final = Rel(want.Final, got.Final);
                double gates = want.Gates.Count == 0 ? 0 : sites.Max(l => Rel(want.Gates[l], got.WriteGates[l]));
                Assert.Equal(want.Gates.Count > 0, got.WriteGates.Count > 0);
                _out.WriteLine($"{what}: relative device-vs-managed acts {acts:E3}, inputs {inputs:E3}, write gates {gates:E3}, final {final:E3}");
                Assert.True(acts <= CaptureTol && inputs <= CaptureTol && gates <= CaptureTol && final <= CaptureTol,
                    $"{what}: acts {acts:E3}, inputs {inputs:E3}, gates {gates:E3}, final {final:E3} > {CaptureTol:E1}");
            }
        }
    }

    // Device vs managed, relative to the largest value captured; measured, see the test's output.
    private const double CaptureTol = 2e-5;   // measured at most 1.9e-6

    // ── 8. without a LoRA, nothing changes ────────────────────────────

    [Fact]
    public void Without_A_Lora_Set_The_Logits_Are_Bit_Identical()
    {
        if (!Gpu())
        {
            return;
        }
        using var m = SharedExpertModel();
        var prompt = Prompt(8, 14);
        using var one = Engine(m);
        using var two = Engine(m);
        var (first, fed) = Greedy(one, null, prompt, 8);
        Assert.Equal(0, Diff(first, Run(two, null, prompt, fed)));
        var dx = two.LoadLora("x", Lora(m.Plan, SiteLayers(m.Plan), seed: 81));
        Assert.Equal(0, Diff(first, Run(two, null, prompt, fed)));   // loaded, set on nothing
        // Batched: a base row beside a row that runs the LoRA is the row it is beside a base row, bit for bit.
        List<float[]> Beside(DeviceLora? neighbour)
        {
            var a = two.NewSequence();
            var b = two.NewSequence();
            two.SetLora(b, neighbour);
            var aLogits = new List<float[]> { two.Prefill(a, prompt) };
            two.Prefill(b, Prompt(9, 6));
            foreach (int t in fed)
            {
                two.StepInPlace(new[] { a, b }, new[] { t, t });
                aLogits.Add(two.HostLogits(0).ToArray());
            }
            two.SetLora(b, null);
            two.Release(a);
            two.Release(b);
            return aLogits;
        }
        var besideBase = Beside(null);
        var besideX = Beside(dx);
        _out.WriteLine($"a base row in a batch vs a lone base run: {Diff(besideBase, first):E3}");
        Assert.Equal(0, Diff(besideX, besideBase));
    }
}
