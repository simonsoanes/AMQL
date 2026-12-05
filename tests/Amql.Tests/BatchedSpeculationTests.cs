using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Batched speculative decoding (<see cref="GpuEngine.VerifyMany"/>): several sequences'
/// drafts verified as segments of one pass, each accepting the prefix its reply would have
/// chosen. Two oracles: a verify that REJECTS its draft row (accept 1 of 2) must leave the
/// state exactly where a plain step does, on every family; and a real draft/verify/accept
/// loop must reproduce plain greedy decode token for token on a model with a drafter.
/// Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class BatchedSpeculationTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    public BatchedSpeculationTests() => GpuEngine.RequestedKvFormat = "f32";
    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    /// <summary>Accepting only the first row of a two-row batched verify (the draft rejected)
    /// must continue exactly as plain batched steps: the segmented snapshots and the rewind
    /// restore every sequence's state, indexer and n-gram history.</summary>
    [Theory]
    [InlineData("llama")]
    [InlineData("qwen3")]
    [InlineData("qwen3_5-gdn")]
    [InlineData("qwen3_moe")]
    [InlineData("olmoe")]
    [InlineData("qwen4_exp-gdn-tiny")]
    [InlineData("qwen4_exp-mtp-tiny")]
    public void Batched_Verify_Rejecting_Drafts_Matches_Plain(string family)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = family.Contains("mtp") });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        var (ids, _) = ArchZooTests.Golden(family);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        Assert.NotNull(engine);

        int n = 3, steps = 12;
        var prompts = Enumerable.Range(0, n).Select(s =>
            Enumerable.Range(0, 5 + s * 3).Select(i => ids[(i * (s + 1) + s) % ids.Length]).ToArray()).ToArray();
        var plain = prompts.Select(_ => engine.NewSequence()).ToArray();
        var test = prompts.Select(_ => engine.NewSequence()).ToArray();
        var plainNext = prompts.Select((p, s) => Sampler.ArgMax(engine.Prefill(plain[s], p))).ToArray();
        var testNext = prompts.Select((p, s) => Sampler.ArgMax(engine.Prefill(test[s], p))).ToArray();
        Assert.Equal(plainNext, testNext);
        for (int step = 0; step < steps; step++)
        {
            engine.StepInPlace(plain, plainNext);
            var expect = Enumerable.Range(0, n).Select(s => Sampler.ArgMax(engine.HostLogits(s))).ToArray();
            // Each sequence verifies its chosen token plus a draft it will reject.
            var rows = testNext.Select(t => new[] { t, ids[(t + 1) % ids.Length] }).ToArray();
            engine.VerifyMany(test, rows);
            var got = new int[n];
            for (int s = 0; s < n; s++)
            {
                got[s] = Sampler.ArgMax(engine.HostLogits(s * 2));   // row 0 of sequence s's segment
                engine.Accept(test[s], 1);                            // keep the token, reject the draft
            }
            Assert.Equal(expect, got);
            plainNext = expect;
            testNext = got;
        }
        foreach (var seq in plain.Concat(test))
        {
            engine.Release(seq);
        }
    }

    /// <summary>On a real container named by <c>AMQL_BATCH_SPEC_CONTAINER</c> (skipped without
    /// it): plain batched decode against batched speculation for several replies at once — the
    /// same greedy tokens, and the aggregate throughput gain. Load nothing else on the GPU.</summary>
    [Fact]
    public void Batched_Speculation_Speedup_On_A_Real_Container()
    {
        if (Environment.GetEnvironmentVariable("AMQL_BATCH_SPEC_CONTAINER") is not { Length: > 0 } path)
        {
            return;
        }
        CudaShim.Reset();
        Assert.True(CudaShim.Enabled);
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var session = new DecodeSession(plan, store);
        session.Prefill(new[] { 1000 });
        var engine = session.DeviceEngine()!;
        if (!engine.HasDrafter)
        {
            return;
        }
        int n = Environment.GetEnvironmentVariable("AMQL_BATCH_SPEC_N") is { } ns ? int.Parse(ns) : 3;
        int steps = 48;
        var tokenizer = Amql.Hf.HfTokenizer.FromTokenizerFile(Path.Combine(path, "tokenizer.json"));
        string text = "Explain what a transformer neural network is, in one paragraph.";
        int[] prompt = tokenizer.EncodeToIds(text).ToArray();

        var plain = Enumerable.Range(0, n).Select(_ => engine.NewSequence()).ToArray();
        var spec = Enumerable.Range(0, n).Select(_ => engine.NewSequence()).ToArray();
        var plainReply = plain.Select(s => new List<int> { Sampler.ArgMax(engine.Prefill(s, prompt)) }).ToArray();
        var specReply = spec.Select(s => new List<int> { Sampler.ArgMax(engine.Prefill(s, prompt)) }).ToArray();

        var sw = System.Diagnostics.Stopwatch.StartNew();
        while (plainReply[0].Count < steps)
        {
            engine.StepInPlace(plain, plainReply.Select(r => r[^1]).ToArray());
            for (int s = 0; s < n; s++)
            {
                plainReply[s].Add(Sampler.ArgMax(engine.HostLogits(s)));
            }
        }
        double plainSecs = sw.Elapsed.TotalSeconds;

        int cycles = 0, drafted = 0, kept = 0;
        sw.Restart();
        while (specReply[0].Count < steps)
        {
            var proposals = new int[n][];
            var rows = new int[n][];
            var start = new int[n];
            int at = 0;
            // Keep the verify within MaxBatch rows so it scores in the same f32 GEMV
            // regime as plain batched steps (a larger verify crosses into the bf16 GEMM).
            int cap = Math.Max(0, (GpuEngine.MaxBatch - n) / n);
            for (int s = 0; s < n; s++)
            {
                proposals[s] = engine.Draft(spec[s], specReply[s][^1], cap);
                rows[s] = new[] { specReply[s][^1] }.Concat(proposals[s]).ToArray();
                start[s] = at;
                at += rows[s].Length;
            }
            engine.VerifyMany(spec, rows);
            for (int s = 0; s < n; s++)
            {
                int k = 0;
                while (true)
                {
                    int choice = Sampler.ArgMax(engine.HostLogits(start[s] + k));
                    specReply[s].Add(choice);
                    k++;
                    if (k > proposals[s].Length || proposals[s][k - 1] != choice)
                    {
                        break;
                    }
                }
                engine.Accept(spec[s], k);
                drafted += proposals[s].Length;
                kept += k - 1;
            }
            cycles++;
        }
        double specSecs = sw.Elapsed.TotalSeconds;
        for (int s = 0; s < n; s++)
        {
            Assert.Equal(plainReply[s].Take(steps), specReply[s].Take(steps));
        }
        double plainRate = n * (steps - 1) / plainSecs, specRate = n * (steps - 1) / specSecs;
        string report = $"batched speculation, {n} replies, real container: plain {plainRate:F1} tok/s, " +
            $"speculative {specRate:F1} tok/s ({specRate / plainRate:F2}x), {100.0 * kept / Math.Max(1, drafted):F0}% of drafts kept, " +
            $"{(double)(steps - 1) / cycles:F2} tokens a step; lossless ({steps} tokens each)";
        File.WriteAllText(Environment.GetEnvironmentVariable("AMQL_BATCH_SPEC_REPORT") ??
            Path.Combine(AppContext.BaseDirectory, "bspec-real.txt"), report);
        foreach (var seq in plain.Concat(spec))
        {
            engine.Release(seq);
        }
    }

    /// <summary>A real draft/verify/accept loop over a batch reproduces plain greedy decode
    /// token for token (speculation only saves a pass, never changes the reply).</summary>
    [Fact]
    public void Batched_Speculation_Is_Lossless()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const string family = "qwen4_exp-mtp-tiny";
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        var (ids, _) = ArchZooTests.Golden(family);
        using var session = new DecodeSession(plan, store) { ExactGpuPrefill = true };
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        if (!engine.HasDrafter)
        {
            return;   // the fixture carries no drafter
        }

        int n = 3, steps = 24;
        var prompts = Enumerable.Range(0, n).Select(s =>
            Enumerable.Range(0, 8 + s * 2).Select(i => ids[(i * (s + 1) + s) % ids.Length]).ToArray()).ToArray();
        var plain = prompts.Select(_ => engine.NewSequence()).ToArray();
        var spec = prompts.Select(_ => engine.NewSequence()).ToArray();
        var plainReply = prompts.Select((p, s) => new List<int> { Sampler.ArgMax(engine.Prefill(plain[s], p)) }).ToArray();
        var specReply = prompts.Select((p, s) => new List<int> { Sampler.ArgMax(engine.Prefill(spec[s], p)) }).ToArray();
        while (plainReply[0].Count < steps)
        {
            var tokens = plainReply.Select(r => r[^1]).ToArray();
            engine.StepInPlace(plain, tokens);
            for (int s = 0; s < n; s++)
            {
                plainReply[s].Add(Sampler.ArgMax(engine.HostLogits(s)));
            }
        }
        while (specReply[0].Count < steps)
        {
            var proposals = new int[n][];
            var rows = new int[n][];
            var start = new int[n];
            int at = 0;
            for (int s = 0; s < n; s++)
            {
                proposals[s] = engine.Draft(spec[s], specReply[s][^1], 3);
                rows[s] = new[] { specReply[s][^1] }.Concat(proposals[s]).ToArray();
                start[s] = at;
                at += rows[s].Length;
            }
            engine.VerifyMany(spec, rows);
            for (int s = 0; s < n; s++)
            {
                int kept = 0;
                while (true)
                {
                    int choice = Sampler.ArgMax(engine.HostLogits(start[s] + kept));
                    specReply[s].Add(choice);
                    kept++;
                    if (kept > proposals[s].Length || proposals[s][kept - 1] != choice)
                    {
                        break;
                    }
                }
                engine.Accept(spec[s], kept);
            }
        }
        for (int s = 0; s < n; s++)
        {
            Assert.Equal(plainReply[s].Take(steps), specReply[s].Take(steps));
        }
        foreach (var seq in plain.Concat(spec))
        {
            engine.Release(seq);
        }
    }
}