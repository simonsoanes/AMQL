using System.Runtime.InteropServices;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Prompt chunks whose last residual nothing reads stop at the last layer's caches and states
/// (GpuEngine.Unread.cs): the same bits as running it whole. And the gated residual's down
/// projection and write gates in one GEMM (GpuEngine.Hyper.cs), to rounding. Skips without CUDA.
/// </summary>
[Collection("gpu")]
public class UnreadResidualTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private static int[] Prompt(int[] ids, int length, int salt = 0) =>
        Enumerable.Range(0, length).Select(i => ids[(i * (salt + 1) + salt) % ids.Length]).ToArray();

    /// <summary>Last layers of each kind: block-sparse, windowed and full attention, routed experts, and
    /// (truncated to an odd layer count) a recurrent one. A prompt over several chunks, a slice that wants only
    /// the state, and shared passes, each followed by steps that read what the skipped layer left.</summary>
    [Theory]
    [InlineData("qwen4_exp-gdn-tiny", 0)]
    [InlineData("qwen4_exp-gdn-tiny", 2)]
    [InlineData("qwen3_5-gdn", 0)]
    [InlineData("qwen3_5-gdn", 3)]
    [InlineData("qwen3", 0)]
    [InlineData("qwen3_moe", 0)]
    [InlineData("gemma3_text", 0)]
    [InlineData("gemma3_text", 3)]
    public void Unread_Chunks_Leave_The_Same_Bits(string family, int keepLayers)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        if (keepLayers > 0)
        {
            plan.Layers.RemoveRange(keepLayers, plan.Layers.Count - keepLayers);
        }
        var (ids, _) = ArchZooTests.Golden(family);
        using var session = new DecodeSession(plan, store);
        session.Prefill(new[] { ids[0] });
        Assert.Equal("gpu", session.Backend);
        var engine = session.DeviceEngine()!;

        List<float[]> Run(bool skip, out long skipped)
        {
            bool was = GpuEngine.SkipUnread;
            GpuEngine.SkipUnread = skip;
            long before = engine.UnreadLayersSkipped;
            try
            {
                var outs = new List<float[]>();
                void Steps(GpuSequence seq)
                {
                    for (int s = 0; s < 3; s++)
                    {
                        outs.Add(engine.Step(new[] { seq }, new[] { ids[s + 1] })[0]);
                    }
                    engine.Release(seq);
                }
                var whole = engine.NewSequence();
                outs.Add(engine.Prefill(whole, Prompt(ids, 2500)));
                Steps(whole);
                var sliced = engine.NewSequence();
                Assert.Empty(engine.PrefillSlice(sliced, Prompt(ids, 700), produceLogits: false));
                outs.Add(engine.PrefillSlice(sliced, Prompt(ids, 40, 1), produceLogits: true));
                Steps(sliced);
                var many = new[] { engine.NewSequence(), engine.NewSequence() };
                outs.AddRange(engine.PrefillMany(many, new[] { Prompt(ids, 1900, 1), Prompt(ids, 2100, 2) }));
                Steps(many[0]);
                Steps(many[1]);
                return outs;
            }
            finally
            {
                GpuEngine.SkipUnread = was;
                skipped = engine.UnreadLayersSkipped - before;
            }
        }

        var full = Run(false, out long none);
        var skippedOuts = Run(true, out long skips);
        Assert.Equal(0, none);
        Assert.True(skips >= 3, $"{family}: {skips} passes skipped");
        Assert.Equal(full.Count, skippedOuts.Count);
        for (int i = 0; i < full.Count; i++)
        {
            Assert.All(full[i], v => Assert.True(float.IsFinite(v)));
            Assert.True(MemoryMarshal.AsBytes(full[i].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(skippedOuts[i].AsSpan())),
                $"{family}: output {i} changed bits");
        }
    }

    /// <summary>What looks at the last residual still sees it: a residual tap, a kept hidden state after a
    /// state-only slice, and every row's hidden state.</summary>
    [Fact]
    public void Readers_Of_The_Last_Residual_Still_Get_It()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), containerDir, "m",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        using var session = new DecodeSession(plan, store);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;

        var layers = new List<int>();
        engine.ResidualTap = (layer, _) => layers.Add(layer);
        long before = engine.UnreadLayersSkipped;
        var seq = engine.NewSequence();
        engine.Prefill(seq, Prompt(ids, 1500));
        engine.ResidualTap = null;
        engine.Release(seq);
        Assert.Equal(before, engine.UnreadLayersSkipped);
        Assert.Equal(2, layers.Count(l => l == plan.Layers.Count - 1));   // both chunks

        engine.KeepHidden = true;
        float[] Kept(bool logits)
        {
            var s = engine.NewSequence();
            engine.PrefillSlice(s, Prompt(ids, 1500), logits);
            var row = engine.HostPrefillHidden().ToArray();
            engine.Release(s);
            return row;
        }
        Assert.Equal(Kept(true), Kept(false));
        engine.KeepHidden = false;
    }

    /// <summary>The fixture with its gated residual's weights stored BF16, as a real checkpoint's are.</summary>
    private static string Bf16HyperFixture(TempDir dir)
    {
        string src = Path.Combine(Zoo, "qwen4_exp-gdn-tiny"), dst = Path.Combine(dir.Path, "bf16-hyper");
        Directory.CreateDirectory(dst);
        File.Copy(Path.Combine(src, "config.json"), Path.Combine(dst, "config.json"));
        using var st = SafetensorsFile.Open(Path.Combine(src, "model.safetensors"));
        SafetensorsWriter.Write(Path.Combine(dst, "model.safetensors"), st.Tensors.Values.Select(t =>
        {
            byte[] data = st.ReadBytes(t);
            bool hyper = t.Dtype == Dtype.F32 && (t.Name.Contains("input_mix_weight") || t.Name.Contains("block_inject_weight"));
            return new TensorPayload
            {
                Name = t.Name,
                Shape = t.Shape,
                Dtype = hyper ? Dtype.BF16 : t.Dtype,
                Data = hyper ? data.Where((_, i) => i % 4 >= 2).ToArray() : data,   // the high halves
            };
        }).ToList());
        return dst;
    }

    // The prompt paths a test turns on, by name; everything not named is off until disposed.
    private static readonly (string Name, Func<bool> Get, Action<bool> Set)[] Paths =
    [
        ("skip", () => GpuEngine.SkipUnread, v => GpuEngine.SkipUnread = v),
        ("stack", () => GpuEngine.HyperStackedRead, v => GpuEngine.HyperStackedRead = v),
        ("rows", () => GpuEngine.HyperRowsRead, v => GpuEngine.HyperRowsRead = v),
        ("defer", () => GpuEngine.HyperDeferredWrite, v => GpuEngine.HyperDeferredWrite = v),
        ("attn", () => GpuEngine.BlockTiledFrom >= 0, v => GpuEngine.BlockTiledFrom = v ? 0 : -1),
        ("route", () => amqe_route_gemm(-1) == 1, v => amqe_route_gemm(v ? 1 : 0)),
        ("select", () => amqe_index_tiles(-1) == 1, v => amqe_index_tiles(v ? 1 : 0)),
        ("tile", () => amqe_route_tile(-1) == 1, v => amqe_route_tile(v ? 1 : 0)),
        ("gdn", () => GpuEngine.GdnPromptFrom < int.MaxValue, v => GpuEngine.GdnPromptFrom = v ? 64 : int.MaxValue),
    ];

    private sealed class Restore(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }

    private static Restore Switches(string on)
    {
        var names = on.Split('+');
        Assert.All(names, n => Assert.True(n == "none" || Paths.Any(p => p.Name == n), $"no path called {n}"));
        var was = Paths.Select(p => p.Get()).ToArray();
        foreach (var p in Paths)
        {
            p.Set(names.Contains(p.Name));
        }
        return new Restore(() =>
        {
            for (int i = 0; i < Paths.Length; i++)
            {
                Paths[i].Set(was[i]);
            }
        });
    }

    /// <summary>The gated read's prompt forms against the launches apart: the stacked GEMM, the three passes
    /// with the mixer's write fused in, and with a layer's last write left to the next layer's read.</summary>
    [Theory]
    [InlineData("stack", false)]
    [InlineData("stack", true)]
    [InlineData("stack+rows", false)]
    [InlineData("stack+rows+defer", false)]
    public void Prompt_Hyper_Reads_Match_The_Launches_Apart(string arm, bool exact)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Bf16HyperFixture(dir), containerDir, "m",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = ArchZooTests.Golden("qwen4_exp-gdn-tiny");
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = exact };
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;

        List<float[]> Run(string on)
        {
            using var _ = Switches(on);
            var outs = new List<float[]>();
            foreach (int length in new[] { 5, 9, 300, 1500 })
            {
                var seq = engine.NewSequence();
                outs.Add(engine.Prefill(seq, Prompt(ids, length)));
                outs.Add(engine.Step(new[] { seq }, new[] { ids[1] })[0]);
                engine.Release(seq);
            }
            return outs;
        }

        long Ran() => arm.EndsWith("defer") ? engine.HyperDeferredWrites : arm.EndsWith("rows") ? engine.HyperRowsReads : engine.HyperStackedReads;
        long before = Ran();
        var apart = Run("skip");
        Assert.Equal(before, Ran());
        var together = Run(arm);
        Assert.True(Ran() > before, "the path under test did not run");
        double worst = 0;
        for (int i = 0; i < apart.Count; i++)
        {
            for (int j = 0; j < apart[i].Length; j++)
            {
                worst = Math.Max(worst, Math.Abs(apart[i][j] - together[i][j]));
            }
        }
        Assert.True(worst <= (exact ? 2e-3 : 1e-2), $"logits differ by up to {worst:E2}");
    }

    [DllImport("amql_cuda")]
    private static extern int amqe_route_tile(int on);

    [DllImport("amql_cuda")]
    private static extern int amqe_route_gemm(int on);

    [DllImport("amql_cuda")]
    private static extern int amqe_index_tiles(int on);

    /// <summary>On a real container named by <c>AMQL_PREFILL_AB_CONTAINER</c> (skipped without it): prompt speed
    /// with each switch on and off, alternated in one process on one engine so that a launch's clocks, memory
    /// layout and neighbours are the same for all, and the skip's bits. <c>AMQL_PREFILL_AB_TEXT</c> is the prompt's
    /// text, <c>AMQL_PREFILL_AB_TOKENS</c> its length (8192), <c>AMQL_PREFILL_AB_ROUNDS</c> the rounds (12),
    /// <c>AMQL_PREFILL_AB_ARMS</c> the paths to compare (names of <see cref="Paths"/> joined by '+', arms by ';');
    /// <c>AMQL_PREFILL_AB_OUT</c> a file for the figures.</summary>
    [Fact]
    public void Prefill_Switches_Alternated_On_A_Real_Container()
    {
        if (Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_CONTAINER") is not { Length: > 0 } path || !GpuAvailable())
        {
            return;
        }
        static int Setting(string name, int otherwise) => int.TryParse(Environment.GetEnvironmentVariable(name), out int v) ? v : otherwise;
        int tokens = Setting("AMQL_PREFILL_AB_TOKENS", 8192), rounds = Setting("AMQL_PREFILL_AB_ROUNDS", 12);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var ids = HfTokenizer.FromTokenizerFile(Path.Combine(path, "tokenizer.json"))
            .EncodeToIds(File.ReadAllText(Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_TEXT")!)).Take(tokens).ToArray();
        using var session = new DecodeSession(plan, store);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        string[] arms = (Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_ARMS") ?? "none;skip+stack;skip+stack+rows;skip+stack+rows+defer").Split(';');
        var times = arms.Select(_ => new List<double>()).ToArray();
        var logits = new float[arms.Length][];
        for (int r = -2; r < rounds; r++)   // two rounds to warm up
        {
            for (int k = 0; k < arms.Length; k++)
            {
                int a = (k + r + 2) % arms.Length;   // each arm in each place of a round in turn
                using var _ = Switches(arms[a]);
                var seq = engine.NewSequence();
                var clock = System.Diagnostics.Stopwatch.StartNew();
                logits[a] = engine.Prefill(seq, ids);
                if (r >= 0)
                {
                    times[a].Add(clock.Elapsed.TotalMilliseconds);
                }
                engine.Release(seq);
            }
        }
        static double Median(IEnumerable<double> v)
        {
            var sorted = v.Order().ToArray();
            return (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
        }
        var lines = arms.Select((arm, a) =>
        {
            var saved = times[a].Zip(times[0], (t, b) => b - t).ToArray();
            return $"{arm}: median {Median(times[a]):F1} ms ({tokens * 1000 / Median(times[a]):F0} tok/s), " +
                   $"fastest {times[a].Min():F1}, saved a round median {Median(saved):F1} ms, faster in {saved.Count(v => v > 0)} of {rounds}";
        }).ToArray();
        if (Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_OUT") is { Length: > 0 } output)
        {
            File.WriteAllLines(output, lines);
        }
        // The skip and the router's tiles keep the bits: arms alike but for those agree.
        string Rounds(string arm) => string.Join('+', arm.Split('+').Except(new[] { "none", "skip", "tile" }).Order());
        for (int a = 0; a < arms.Length; a++)
        {
            Assert.Equal(logits[Array.FindIndex(arms, o => Rounds(o) == Rounds(arms[a]))], logits[a]);
        }
    }

    /// <summary>On a real container (<c>AMQL_PREFILL_AB_CONTAINER</c>): contexts read in prompt chunks with the
    /// faster paths on (<c>AMQL_PREFILL_GATE_ARMS</c>, sets by ';'), off, and in f32 throughout, then the text after each scored
    /// 8 rows at a time (which no switch here touches). They round differently, not more: they must lie no further
    /// from the f32 read than the launches apart do. <c>quantise compare</c> cannot see this, reading 8 rows at
    /// a time. <c>AMQL_PREFILL_GATE_TEXTS</c>: files, ';' between them; figures to <c>AMQL_PREFILL_AB_OUT</c>.</summary>
    [Fact]
    public void Prompt_Paths_Are_As_Close_To_F32_On_A_Real_Container()
    {
        if (Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_CONTAINER") is not { Length: > 0 } path ||
            Environment.GetEnvironmentVariable("AMQL_PREFILL_GATE_TEXTS") is not { Length: > 0 } texts || !GpuAvailable())
        {
            return;
        }
        const int Context = 3072, Scored = 128, Windows = 10;
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var tokenizer = HfTokenizer.FromTokenizerFile(Path.Combine(path, "tokenizer.json"));
        using var session = new DecodeSession(plan, store);
        session.Prefill(new[] { 1000 });
        var engine = session.DeviceEngine()!;
        static double[] LogSoftmax(ReadOnlySpan<float> x)
        {
            double max = double.NegativeInfinity, sum = 0;
            foreach (float v in x) { max = Math.Max(max, v); }
            foreach (float v in x) { sum += Math.Exp(v - max); }
            double log = max + Math.Log(sum);
            var lp = new double[x.Length];
            for (int i = 0; i < lp.Length; i++) { lp[i] = x[i] - log; }
            return lp;
        }
        // f32 throughout, the launches as they were, then each set of paths under test.
        string[] arms = ["f32", "skip", .. (Environment.GetEnvironmentVariable("AMQL_PREFILL_GATE_ARMS") ?? "skip+stack+rows+defer+attn+route").Split(';')];
        var lines = new List<string>();
        double[] klAll = new double[arms.Length], nllAll = new double[arms.Length];
        int count = 0;
        bool wasExact = engine.ExactPrefill;
        try
        {
            foreach (string file in texts.Split(';'))
            {
                var ids = tokenizer.EncodeToIds(File.ReadAllText(file)).ToArray();
                double[] kl = new double[arms.Length], nll = new double[arms.Length];
                var agree = new int[arms.Length];
                int n = Windows * Scored;
                for (int w = 0; w < Windows; w++)
                {
                    int from = (int)((long)(ids.Length - Context - Scored - 1) * w / Windows);
                    var exact = new double[Scored][];
                    for (int a = 0; a < arms.Length; a++)
                    {
                        engine.ExactPrefill = a == 0;
                        using var _ = Switches(a == 0 ? "skip" : arms[a]);
                        var seq = engine.NewSequence();
                        engine.Prefill(seq, ids.AsSpan(from, Context));
                        for (int at = 0; at < Scored; at += 8)
                        {
                            engine.Verify(seq, ids.AsSpan(from + Context + at, 8));
                            for (int r = 0; r < 8; r++)
                            {
                                int t = at + r;
                                var row = LogSoftmax(engine.HostLogits(r));
                                if (a == 0) { exact[t] = row; }
                                nll[a] -= row[ids[from + Context + t + 1]];
                                int top = 0, topExact = 0;
                                for (int v = 0; v < row.Length; v++)
                                {
                                    kl[a] += Math.Exp(exact[t][v]) * (exact[t][v] - row[v]);
                                    top = row[v] > row[top] ? v : top;
                                    topExact = exact[t][v] > exact[t][topExact] ? v : topExact;
                                }
                                agree[a] += top == topExact ? 1 : 0;
                            }
                            engine.Accept(seq, 8);
                        }
                        engine.Release(seq);
                    }
                }
                for (int a = 0; a < arms.Length; a++)
                {
                    lines.Add($"{Path.GetFileName(file)}, {arms[a]}: perplexity {Math.Exp(nll[a] / n):F4}, KL from f32 {kl[a] / n:F5}, top-1 agrees {100.0 * agree[a] / n:F1}%");
                    klAll[a] += kl[a];
                    nllAll[a] += nll[a];
                }
                count += n;
            }
        }
        finally
        {
            engine.ExactPrefill = wasExact;
        }
        for (int a = 1; a < arms.Length; a++)
        {
            lines.Add($"all {count}, {arms[a]}: KL from f32 {klAll[a] / count:F5}, NLL over f32 {(nllAll[a] - nllAll[0]) / count:+0.00000;-0.00000}");
        }
        if (Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_OUT") is { Length: > 0 } output)
        {
            File.WriteAllLines(output, lines);
        }
        for (int a = 2; a < arms.Length; a++)
        {
            Assert.True(klAll[a] <= klAll[1] * 1.1 + 1e-4 * count, string.Join("; ", lines));
            Assert.True(nllAll[a] - Math.Max(nllAll[0], nllAll[1]) < 0.005 * count, string.Join("; ", lines));
        }
    }
}
