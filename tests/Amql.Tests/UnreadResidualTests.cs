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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Stacked_Hyper_Read_Matches_The_Projections_Apart(bool exact)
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

        List<float[]> Run(bool stacked)
        {
            bool was = GpuEngine.HyperStackedRead;
            GpuEngine.HyperStackedRead = stacked;
            try
            {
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
            finally
            {
                GpuEngine.HyperStackedRead = was;
            }
        }

        long before = engine.HyperStackedReads;
        var apart = Run(false);
        Assert.Equal(before, engine.HyperStackedReads);
        var together = Run(true);
        Assert.True(engine.HyperStackedReads > before, "the stacked read did not run");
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

    /// <summary>On a real container named by <c>AMQL_PREFILL_AB_CONTAINER</c> (skipped without it): prompt speed
    /// with each switch on and off, alternated in one process on one engine so that a launch's clocks, memory
    /// layout and neighbours are the same for all, and the skip's bits. <c>AMQL_PREFILL_AB_TEXT</c> is the prompt's
    /// text, <c>AMQL_PREFILL_AB_TOKENS</c> its length (8192), <c>AMQL_PREFILL_AB_ROUNDS</c> the rounds (12);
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
        bool tiles = NativeLibrary.TryLoad("amql_cuda", typeof(GpuEngine).Assembly, null, out var lib) && NativeLibrary.TryGetExport(lib, "amqe_route_tile", out _);
        (bool Skip, bool Stack, bool Tile)[] arms = [(false, false, false), (true, false, false), (false, true, false), (true, true, false)];
        if (tiles)
        {
            arms = [.. arms, (false, false, true), (true, true, true)];
        }
        var times = arms.Select(_ => new List<double>()).ToArray();
        var logits = new float[arms.Length][];
        bool wasSkip = GpuEngine.SkipUnread, wasStack = GpuEngine.HyperStackedRead;
        try
        {
            for (int r = -2; r < rounds; r++)   // two rounds to warm up
            {
                for (int k = 0; k < arms.Length; k++)
                {
                    int a = (k + r + 2) % arms.Length;   // each arm in each place of a round in turn
                    (GpuEngine.SkipUnread, GpuEngine.HyperStackedRead) = (arms[a].Skip, arms[a].Stack);
                    if (tiles)
                    {
                        amqe_route_tile(arms[a].Tile ? 1 : 0);
                    }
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
        }
        finally
        {
            GpuEngine.SkipUnread = wasSkip;
            GpuEngine.HyperStackedRead = wasStack;
            if (tiles)
            {
                amqe_route_tile(0);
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
            return $"skip {(arm.Skip ? 1 : 0)} stack {(arm.Stack ? 1 : 0)} tile {(arm.Tile ? 1 : 0)}: median {Median(times[a]):F1} ms ({tokens * 1000 / Median(times[a]):F0} tok/s), " +
                   $"fastest {times[a].Min():F1}, saved a round median {Median(saved):F1} ms, faster in {saved.Count(v => v > 0)} of {rounds}";
        }).ToArray();
        if (Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_OUT") is { Length: > 0 } output)
        {
            File.WriteAllLines(output, lines);
        }
        Assert.Equal(logits[0], logits[1]);   // the skip keeps the bits, with the read apart and stacked
        Assert.Equal(logits[2], logits[3]);
        if (tiles)
        {
            Assert.Equal(logits[0], logits[4]);   // the router's tiles too
            Assert.Equal(logits[3], logits[5]);
        }
    }

    /// <summary>On a real container (<c>AMQL_PREFILL_AB_CONTAINER</c>): contexts read in prompt chunks with the
    /// gated residual's projections stacked, apart, and in f32 throughout, then the text after each scored 8 rows
    /// at a time (which no switch here touches). Stacking rounds differently, not more: it must lie no further
    /// from the f32 read than the projections apart do. <c>quantise compare</c> cannot see this, reading 8 rows at
    /// a time. <c>AMQL_PREFILL_GATE_TEXTS</c>: files, ';' between them; figures to <c>AMQL_PREFILL_AB_OUT</c>.</summary>
    [Fact]
    public void Stacked_Read_Is_As_Close_To_F32_On_A_Real_Container()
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
        var lines = new List<string>();
        double apartAll = 0, stackedAll = 0, nllApart = 0, nllStacked = 0;
        int count = 0;
        bool was = GpuEngine.HyperStackedRead, wasExact = engine.ExactPrefill;
        try
        {
            foreach (string file in texts.Split(';'))
            {
                var ids = tokenizer.EncodeToIds(File.ReadAllText(file)).ToArray();
                var kl = new double[3];
                var nll = new double[3];
                int agreeApart = 0, agreeStacked = 0, n = 0;
                for (int w = 0; w < Windows; w++)
                {
                    int from = (int)((long)(ids.Length - Context - Scored - 1) * w / Windows);
                    var arms = new double[3][][];   // f32, apart, stacked
                    for (int a = 0; a < 3; a++)
                    {
                        engine.ExactPrefill = a == 0;
                        GpuEngine.HyperStackedRead = a == 2;
                        var seq = engine.NewSequence();
                        engine.Prefill(seq, ids.AsSpan(from, Context));
                        var rows = new double[Scored][];
                        for (int at = 0; at < Scored; at += 8)
                        {
                            engine.Verify(seq, ids.AsSpan(from + Context + at, 8));
                            for (int r = 0; r < 8; r++) { rows[at + r] = LogSoftmax(engine.HostLogits(r)); }
                            engine.Accept(seq, 8);
                        }
                        engine.Release(seq);
                        arms[a] = rows;
                    }
                    for (int t = 0; t < Scored; t++, n++)
                    {
                        int next = ids[from + Context + t + 1];
                        for (int a = 0; a < 3; a++)
                        {
                            nll[a] -= arms[a][t][next];
                            for (int v = 0; a > 0 && v < arms[0][t].Length; v++)
                            {
                                kl[a] += Math.Exp(arms[0][t][v]) * (arms[0][t][v] - arms[a][t][v]);
                            }
                        }
                        int Top(int a) => Array.IndexOf(arms[a][t], arms[a][t].Max());
                        agreeApart += Top(0) == Top(1) ? 1 : 0;
                        agreeStacked += Top(0) == Top(2) ? 1 : 0;
                    }
                }
                lines.Add($"{Path.GetFileName(file)}: {n} positions; perplexity f32 {Math.Exp(nll[0] / n):F4}, apart {Math.Exp(nll[1] / n):F4}, stacked {Math.Exp(nll[2] / n):F4}; " +
                          $"KL from f32 apart {kl[1] / n:F5}, stacked {kl[2] / n:F5}; top-1 agrees apart {100.0 * agreeApart / n:F1}%, stacked {100.0 * agreeStacked / n:F1}%");
                (apartAll, stackedAll, nllApart, nllStacked, count) = (apartAll + kl[1], stackedAll + kl[2], nllApart + nll[1], nllStacked + nll[2], count + n);
            }
        }
        finally
        {
            GpuEngine.HyperStackedRead = was;
            engine.ExactPrefill = wasExact;
        }
        lines.Add($"all: KL from f32 apart {apartAll / count:F5}, stacked {stackedAll / count:F5}; NLL stacked - apart {(nllStacked - nllApart) / count:+0.00000;-0.00000}");
        if (Environment.GetEnvironmentVariable("AMQL_PREFILL_AB_OUT") is { Length: > 0 } output)
        {
            File.WriteAllLines(output, lines);
        }
        Assert.True(stackedAll <= apartAll * 1.1 + 1e-4 * count, string.Join("; ", lines));
        Assert.True(Math.Abs(nllStacked - nllApart) / count < 0.005, string.Join("; ", lines));
    }
}
