using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Drafting for replies that run together (docs/batched-speculation.md): a block drafter keeps up through plain steps
/// and shared prompts, drafts for several sequences in one pass as it does for each alone, and a server's replies with
/// adapters draft together without changing. Those that need a CUDA device are skipped without one.
/// </summary>
[Collection("gpu")]
public sealed class BatchedDraftingTests(ServerClusterTests.ChatModel chat, ITestOutputHelper output)
    : IClassFixture<ServerClusterTests.ChatModel>, IDisposable
{
    private readonly string _kvFormat = Set();
    private readonly (int Key, int? Drafts, bool Batch) _settings =
        (BatchScheduler.CopyDraftKey, BatchScheduler.DraftsSet, BatchScheduler.BatchSpeculation);

    private static string Set()
    {
        string was = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = "f32";
        return was;
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        (BatchScheduler.CopyDraftKey, BatchScheduler.DraftsSet, BatchScheduler.BatchSpeculation) = _settings;
    }

    // ── the engine ────────────────────────────────────────────────────

    /// <summary>Runs <paramref name="test"/> on the gated-residual fixture with a block drafter (blocks of four, window 32).</summary>
    private static void WithBlockDrafter(Action<GpuEngine, int[]> test)
        => WithBlockSession((session, ids) => test(session.DeviceEngine()!, ids));

    private static void WithBlockSession(Action<DecodeSession, int[]> test)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        const string family = "qwen4_exp-mtp-tiny";
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), path, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        Attach.BlockDrafterFromMtp(path, new BlockFromMtpOptions { Layers = 1, TargetLayers = [0, 1], Block = 4, Window = 32, TopK = 4, Experts = 2, MaskToken = 0 });
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, "target", store), store) { ExactGpuPrefill = true };
        var (ids, _) = ArchZooTests.Golden(family);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        Assert.True(engine.DraftsInBlocks, "the fixture's block drafter did not load");
        test(session, ids);
    }

    [Fact]
    public void Greedy_blocks_respect_budget_and_resume_with_plain_logits() => WithBlockSession((session, ids) =>
    {
        var engine = session.DeviceEngine()!;
        var plain = engine.NewSequence();
        try
        {
            var logits = engine.Prefill(plain, [ids[0]]);
            for (int left = 17; left > 0;)
            {
                int first = Sampler.ArgMax(logits);
                var fed = session.StepGreedyBlock(first, left);
                Assert.InRange(fed.Length, 1, left);
                foreach (int token in fed)
                {
                    Assert.Equal(Sampler.ArgMax(logits), token);
                    engine.StepInPlace([plain], [token]);
                    logits = engine.HostLogits(0).ToArray();
                }
                left -= fed.Length;
                Assert.Equal(18 - left, session.Position);
                Assert.Equal(logits, session.LastLogits.FirstRow().ToArray());
            }
            int next = Sampler.ArgMax(logits);
            engine.StepInPlace([plain], [next]);
            int stop = Sampler.ArgMax(engine.HostLogits(0));
            Assert.Single(session.StepGreedyBlock(next, 4, new HashSet<int> { stop }));
            Assert.Equal(stop, Sampler.ArgMax(session.LastLogits));
        }
        finally
        {
            engine.Release(plain);
        }
    });

    private static int[] Text(int[] ids, int seed, int length) =>
        Enumerable.Range(0, length).Select(i => ids[(i * (seed + 1) + seed * 3) % ids.Length]).ToArray();

    private static void SameDrafts((int[] Drafts, float[] Shares) want, (int[] Drafts, float[] Shares) got, string what)
    {
        Assert.True(want.Drafts.Length > 0, $"{what}: nothing was drafted");
        Assert.True(want.Drafts.SequenceEqual(got.Drafts), $"{what}: {string.Join(",", got.Drafts)} where {string.Join(",", want.Drafts)} was expected");
        for (int i = 0; i < want.Shares.Length; i++)
        {
            Assert.True(Math.Abs(want.Shares[i] - got.Shares[i]) < 1e-3, $"{what}: share {i} is {got.Shares[i]}, not {want.Shares[i]}");
        }
    }

    private static (int[], float[]) DraftOf(GpuEngine e, GpuSequence seq, int token)
    {
        var drafts = e.Draft(seq, token, 3);
        return (drafts, e.LastDraftShares.ToArray());
    }

    [Theory]
    [InlineData(1)]    // fewer than are kept before the drafter reads them
    [InlineData(32)]   // exactly as many
    [InlineData(75)]   // several groups and a rest
    [InlineData(130)]  // past the drafter's caches, which slide
    public void A_block_drafter_keeps_up_through_plain_steps(int steps) => WithBlockDrafter((e, ids) =>
    {
        const int n = 3;
        var stepped = Enumerable.Range(0, n).Select(_ => e.NewSequence()).ToArray();
        var verified = Enumerable.Range(0, n).Select(_ => e.NewSequence()).ToArray();
        var texts = Enumerable.Range(0, n).Select(s => Text(ids, s, 9 + s + steps + 1)).ToArray();
        for (int s = 0; s < n; s++)
        {
            e.Prefill(stepped[s], texts[s].AsSpan(0, 9 + s).ToArray());
            e.Prefill(verified[s], texts[s].AsSpan(0, 9 + s).ToArray());
        }
        for (int i = 0; i < steps; i++)
        {
            e.StepInPlace(stepped, texts.Select((t, s) => t[9 + s + i]).ToArray());
            for (int s = 0; s < n; s++)
            {
                e.Verify(verified[s], [texts[s][9 + s + i]]);
                e.Accept(verified[s], 1);
            }
        }
        for (int s = 0; s < n; s++)
        {
            SameDrafts(DraftOf(e, verified[s], texts[s][^1]), DraftOf(e, stepped[s], texts[s][^1]), $"sequence {s} after {steps} steps");
        }
    });

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Drafting_from_a_4_bit_head_leaves_the_models_own_alone(bool four)
    {
        (bool saved, bool saved8) = (GpuEngine.DraftHead4, GpuEngine.Int8Head);
        (GpuEngine.DraftHead4, GpuEngine.Int8Head) = (four, true);
        try
        {
            WithBlockDrafter((e, ids) =>
            {
                Assert.Equal(four, e.DraftsFrom4Bits);
                var prompt = Text(ids, 1, 40);
                var plain = e.NewSequence();
                var drafted = e.NewSequence();
                e.Prefill(plain, prompt);
                e.Prefill(drafted, prompt);
                int token = ids[5];
                for (int step = 0; step < 6; step++)
                {
                    int[] rows = [token, .. e.Draft(drafted, token, 3)];
                    Assert.Equal(4, rows.Length);
                    Assert.All(e.LastDraftShares, p => Assert.InRange(p, 0f, 1f));
                    e.Verify(drafted, rows);
                    var got = Enumerable.Range(0, rows.Length).Select(r => e.HostLogits(r).ToArray()).ToArray();
                    for (int r = 0; r < rows.Length; r++)
                    {
                        Assert.Equal(e.Step([plain], [rows[r]])[0], got[r]);
                    }
                    e.Accept(drafted, rows.Length);
                    token = ids[6 + step];
                }
            });
        }
        finally
        {
            (GpuEngine.DraftHead4, GpuEngine.Int8Head) = (saved, saved8);
        }
    }

    [Fact]
    public void Taps_kept_from_steps_that_were_gone_back_on_are_not_read() => WithBlockDrafter((e, ids) =>
    {
        int[] prompt = Text(ids, 1, 12), wrong = Text(ids, 4, 5), right = Text(ids, 2, 5);
        var seq = e.NewSequence();
        var fresh = e.NewSequence();
        e.Prefill(seq, prompt);
        e.StepInPlace([seq], [right[0]]);   // a step's taps wait when the mark is made
        e.Mark(seq);
        foreach (int t in wrong)
        {
            e.StepInPlace([seq], [t]);
        }
        e.Rewind(seq);
        e.Prefill(fresh, prompt);
        e.StepInPlace([fresh], [right[0]]);
        foreach (int t in right[1..])
        {
            e.StepInPlace([seq], [t]);
            e.StepInPlace([fresh], [t]);
        }
        SameDrafts(DraftOf(e, fresh, ids[3]), DraftOf(e, seq, ids[3]), "after a rewind");
    });

    [Fact]
    public void A_block_drafter_reads_prompts_read_together() => WithBlockDrafter((e, ids) =>
    {
        var prompts = new[] { Text(ids, 0, 40), Text(ids, 1, 7), Text(ids, 2, 23) };
        var alone = prompts.Select(_ => e.NewSequence()).ToArray();
        var shared = prompts.Select(_ => e.NewSequence()).ToArray();
        for (int s = 0; s < prompts.Length; s++)
        {
            e.Prefill(alone[s], prompts[s]);
        }
        long before = e.SharedPrefillPasses;
        e.PrefillMany(shared, prompts);
        Assert.True(e.SharedPrefillPasses > before, "the prompts were not read together");
        for (int s = 0; s < prompts.Length; s++)
        {
            SameDrafts(DraftOf(e, alone[s], ids[s]), DraftOf(e, shared[s], ids[s]), $"prompt {s}");
        }
    });

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(7)]
    public void Several_sequences_draft_in_one_pass_as_each_does_alone(int n) => WithBlockDrafter((e, ids) =>
    {
        var seqs = Enumerable.Range(0, n).Select(_ => e.NewSequence()).ToArray();
        for (int s = 0; s < n; s++)
        {
            e.Prefill(seqs[s], Text(ids, s, 6 + 5 * s));
        }
        var tokens = Enumerable.Range(0, n).Select(s => ids[(2 * s + 1) % ids.Length]).ToArray();
        var alone = seqs.Select((q, s) => DraftOf(e, q, tokens[s])).ToArray();
        int count = Math.Min(3, GpuEngine.MaxBatch - n);
        var together = e.DraftMany(seqs, tokens, count);
        for (int s = 0; s < n; s++)
        {
            Assert.Equal(count, together[s].Drafts.Length);
            SameDrafts((alone[s].Item1[..count], alone[s].Item2[..count]), together[s], $"sequence {s} of {n}");
        }
    });

    [Fact]
    public void Replies_drafted_together_are_plain_steps_replies_with_plain_steps_between() => WithBlockDrafter((e, ids) =>
    {
        const int n = 3, length = 40;
        var prompts = Enumerable.Range(0, n).Select(s => Text(ids, s, 8 + 2 * s)).ToArray();
        var plain = prompts.Select(_ => e.NewSequence()).ToArray();
        var spec = prompts.Select(_ => e.NewSequence()).ToArray();
        var want = prompts.Select((p, s) => new List<int> { Sampler.ArgMax(e.Prefill(plain[s], p)) }).ToArray();
        var got = prompts.Select((p, s) => new List<int> { Sampler.ArgMax(e.Prefill(spec[s], p)) }).ToArray();
        void Plain(GpuSequence[] seqs, List<int>[] replies)
        {
            e.StepInPlace(seqs, replies.Select(r => r[^1]).ToArray());
            for (int s = 0; s < n; s++)
            {
                replies[s].Add(Sampler.ArgMax(e.HostLogits(s)));
            }
        }
        while (want[0].Count < length)
        {
            Plain(plain, want);
        }
        for (int step = 0; got.Any(r => r.Count < length); step++)
        {
            if (step % 4 == 3)
            {
                Plain(spec, got);
                continue;
            }
            var made = e.DraftMany(spec, got.Select(r => r[^1]).ToArray(), 1);
            var rows = got.Select((r, s) => new[] { r[^1] }.Concat(made[s].Drafts).ToArray()).ToArray();
            e.VerifyMany(spec, rows);
            for (int s = 0, at = 0; s < n; at += rows[s].Length, s++)
            {
                int kept = 0;
                do
                {
                    got[s].Add(Sampler.ArgMax(e.HostLogits(at + kept)));
                    kept++;
                }
                while (kept < rows[s].Length && rows[s][kept] == got[s][^1]);
                e.Accept(spec[s], kept);
            }
        }
        for (int s = 0; s < n; s++)
        {
            Assert.Equal(want[s].Take(length), got[s].Take(length));
        }
    });

    /// <summary>What each part of a drafted step costs beside a plain one, in ms, on the container named by
    /// <c>AMQL_BATCH_COST_CONTAINER</c> (skipped without it): what the choice between the two rests on.</summary>
    [Fact]
    public void Costs_of_a_step_on_a_real_container()
    {
        if (Environment.GetEnvironmentVariable("AMQL_BATCH_COST_CONTAINER") is not { Length: > 0 } path)
        {
            return;
        }
        CudaShim.Reset();
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, "target", store), store);
        session.Prefill(new[] { 1000 });
        var e = session.DeviceEngine()!;
        var seqs = Enumerable.Range(0, 6).Select(s => e.NewSequence()).ToArray();
        for (int s = 0; s < seqs.Length; s++)
        {
            e.Prefill(seqs[s], Enumerable.Range(0, 400).Select(i => 1000 + (i * 37 + s * 11) % 5000).ToArray());
        }
        double Ms(Action body, int times = 40)
        {
            for (int i = 0; i < 4; i++)
            {
                body();
            }
            var all = new List<double>();
            for (int i = 0; i < times; i++)
            {
                long t = System.Diagnostics.Stopwatch.GetTimestamp();
                body();
                all.Add(System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds);
            }
            all.Sort();
            return all[times / 2];
        }
        var lines = new List<string>();
        void Say(string line)
        {
            lines.Add(line);
            output.WriteLine(line);
        }
        foreach (int n in new[] { 1, 2, 3, 4, 6 })
        {
            Say($"plain, {n} together: {Ms(() => e.StepInPlace(seqs[..n], Enumerable.Repeat(1234, n).ToArray())):F2}");
        }
        foreach (int r in new[] { 1, 2, 4, 5, 8 })
        {
            int[] rows = Enumerable.Range(1200, r).ToArray();
            Say($"verify alone, {r} rows: {Ms(() => { e.Verify(seqs[0], rows); e.Accept(seqs[0], r); }):F2}");
        }
        Say($"draft alone: {Ms(() => e.Draft(seqs[0], 1234, 7)):F2}");
        foreach (var plan in new int[][] { [1, 1], [2, 1], [3, 2], [4, 4], [2, 1, 1], [3, 3, 2], [1, 1, 1, 1], [2, 2, 2, 2] })
        {
            var some = seqs[..plan.Length];
            var rows = plan.Select(r => Enumerable.Range(1200, r).ToArray()).ToArray();
            var first = new double[3];   // as it is, recorded, replayed
            for (int i = 0; i < 3; i++)
            {
                long t = System.Diagnostics.Stopwatch.GetTimestamp();
                e.VerifyMany(some, rows);
                first[i] = System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds;
            }
            double verify = Ms(() => e.VerifyMany(some, rows));
            Assert.True(e.RecordedManyPasses > 0, "the batched verify was not recorded");
            double accept = Ms(() =>
            {
                for (int s = 0; s < some.Length; s++)
                {
                    e.Accept(some[s], rows[s].Length);
                    some[s].VerifyRows = rows[s].Length;   // to be accepted again
                }
                e.HostLogits(0);
            });
            int count = GpuEngine.MaxBatch - plan.Length;
            double draft = Ms(() => e.DraftMany(some, Enumerable.Repeat(1234, plan.Length).ToArray(), count));
            Say($"{plan.Length} together, rows {string.Join("+", plan)}: verify {verify:F2}, accept {accept:F2}, draft {draft:F2}; the first three {string.Join(" ", first.Select(f => $"{f:F1}"))}");
        }
        if (Environment.GetEnvironmentVariable("AMQL_BATCH_COST_REPORT") is { Length: > 0 } report)
        {
            File.WriteAllLines(report, lines);
        }
    }

    // ── which drafts are checked ──────────────────────────────────────

    [Fact]
    public void Verify_rows_go_to_the_likeliest_drafts_of_any_reply()
    {
        static int[] Take(float[][] chances, int room) =>
            BatchScheduler.AllotRows(chances, room, rows => rows <= 4 ? 0.35f : 0.7f).Take;
        // Two replies: an even share each, and none for the unsure one.
        Assert.Equal([3, 0], Take([[0.95f, 0.95f, 0.95f, 0.5f], [0.2f, 0.9f]], 6));
        Assert.Equal([2, 2], Take([[0.9f, 0.1f], [0.8f, 0.2f]], 6));
        Assert.Equal([3, 2], Take([[0.99f, 0.99f, 0.99f, 0.99f], [0.98f, 0.9f]], 6));
        // All of it for the only one that drafts.
        Assert.Equal([5, 0], Take([[0.99f, 0.99f, 0.99f, 0.99f, 0.99f], [0.1f]], 6));
        // Never more than there is room for, and none is not an error.
        Assert.Equal([1, 0], Take([[0.99f, 0.99f], [0.9f]], 1));
        Assert.Equal([0, 0], Take([[], []], 6));
        Assert.Equal(0.9 + 0.9 * 0.9, BatchScheduler.AllotRows([[0.9f, 0.9f, 0.1f]], 2, _ => 0.5f).Expected, 4);
    }

    /// <summary>Runs a pace over steps that cost what the two devices' do, each reply's drafts holding with its own
    /// chance; the share of steps that asked each reply's, and all the tokens a ms over plain steps'.</summary>
    private static (double[] Asked, double Gain, BatchPace Pace) Paced(double plain, double verifyBase, double row, double besides, double[] holds, int steps = 2000)
    {
        int n = holds.Length;
        var pace = new BatchPace();
        var replies = holds.Select(_ => new BatchPace.Reply()).ToList();
        var random = new Random(3);
        var asks = new int[n];
        double ms = 0;
        long tokens = 0;
        for (int i = 0; i < steps; i++)
        {
            double Noise() => 0.95 + 0.1 * random.NextDouble();
            var ask = pace.Ask(replies);
            if (!ask.Any(a => a))
            {
                double took = plain * Noise();
                pace.Plain(n, took);
                ms += took;
                tokens += n;
                continue;
            }
            // The drafter says 0.9 of every draft, whatever it is worth.
            var chances = ask.Select((a, r) => a ? new[] { 0.9f * replies[r].Trust, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f } : []).ToArray();
            var take = BatchScheduler.AllotRows(chances, GpuEngine.MaxBatch - n, rows => pace.Floor(n, rows)).Take;
            int all = n + take.Sum();
            double verify = (verifyBase + row * all) * Noise();
            pace.Drafted(n, all, verify, verify + besides, asked: true);
            ms += verify + besides;
            tokens += n;
            for (int r = 0; r < n; r++)
            {
                if (ask[r])
                {
                    int kept = 0;
                    while (kept < take[r] && random.NextDouble() < holds[r])
                    {
                        kept++;
                    }
                    replies[r].Drafted(take[r], Enumerable.Range(1, take[r]).Sum(d => Math.Pow(0.9, d)), kept);
                    tokens += kept;
                    asks[r]++;
                }
            }
        }
        return (asks.Select(a => (double)a / steps).ToArray(), tokens / ms / (n / plain), pace);
    }

    [Fact]
    public void Replies_together_draft_only_where_it_is_the_faster()
    {
        // An RTX 5090's times: four replies' plain step is cheap beside a full verify, even if every draft held.
        Assert.All(Paced(5.8, 1.8, 1.29, 3.2, [0.95, 0.95, 0.95, 0.95]).Asked, a => Assert.InRange(a, 0, 0.01));
        // A device whose steps are mostly the same reads whatever the rows: drafts pay.
        var code = Paced(20, 14, 2.6, 7, [0.9, 0.9]);
        Assert.All(code.Asked, a => Assert.InRange(a, 0.9, 1));
        Assert.True(code.Gain > 1.1, $"{code.Gain}");
        // The same device with drafts that seldom hold: tried now and then, at next to no cost.
        var prose = Paced(20, 14, 2.6, 7, [0.3, 0.3]);
        Assert.All(prose.Asked, a => Assert.InRange(a, 0, 0.05));
        Assert.True(prose.Gain > 0.97, $"{prose.Gain}");
        // A full batch has no row for a draft.
        Assert.DoesNotContain(true, new BatchPace().Ask(Enumerable.Range(0, GpuEngine.MaxBatch).Select(_ => new BatchPace.Reply()).ToList()));
        // The dearer a row, the surer a draft must be.
        Assert.True(Paced(20, 5, 6, 7, [0.9, 0.9]).Pace.Floor(2, 3) > code.Pace.Floor(2, 3));
    }

    [Fact]
    public void Empty_trials_back_off_even_without_a_timed_verify()
    {
        var pace = new BatchPace();
        var replies = new[] { new BatchPace.Reply(), new BatchPace.Reply() };
        for (int i = 0; i < BatchPace.Trial; i++)
        {
            Assert.All(pace.Ask(replies), a => Assert.True(a));
            replies[0].Drafted(0, 0, 0);
            replies[1].Drafted(2, 2, 2);
        }
        Assert.Equal(new[] { false, true }, pace.Ask(replies));
        Assert.Contains(true, Enumerable.Range(0, 150).Select(_ => pace.Ask(replies)[0]));
    }

    [Fact]
    public void Block_trials_fit_remaining_rows_and_rotate()
    {
        var replies = Enumerable.Range(0, 6).Select(_ => new BatchPace.Reply()).ToList();
        IReadOnlyList<int[]>[] copies = [[[1, 2]], [], [], [], [], []];
        var wanted = new BatchPace().Ask(replies);
        Assert.Equal(1, Assert.Single(BatchScheduler.BlockCandidates(replies, wanted, copies, 2)));
        replies[1].Drafted(1, 1, 1);
        Assert.Equal(2, Assert.Single(BatchScheduler.BlockCandidates(replies, wanted, copies, 2)));
        Assert.Empty(BatchScheduler.BlockCandidates(replies, wanted, copies, 1));
    }

    [Fact]
    public void A_reply_whose_drafts_hold_drafts_beside_one_whose_do_not()
    {
        var mixed = Paced(20, 12, 2.0, 4, [0.95, 0.3]);
        Assert.True(mixed.Asked[0] > 0.9, $"{mixed.Asked[0]}");
        Assert.True(mixed.Asked[1] < 0.1, $"{mixed.Asked[1]}");
        Assert.True(mixed.Gain > 1.03, $"{mixed.Gain}");
    }

    // ── the server, with adapters ─────────────────────────────────────

    /// <summary>An adapter whose verdict depends on every token it has read, so that one read out of step, or not taken
    /// back after a rejected draft, changes the reply.</summary>
    private sealed class Picky(int vocab, bool rewinds) : IEntailAdapter
    {
        private readonly Stack<uint> _states = new([17u]);
        public EntailAdapterManifest Manifest { get; } = new("picky", "", new Dictionary<int, int>(), []);
        public IEntailAdapter Sibling() => new Picky(vocab, rewinds);
        public void Reset()
        {
            _states.Clear();
            _states.Push(17u);
        }
        public EntailVerdict Prefill(int[] tokens)
        {
            Reset();
            var last = EntailVerdict.Silence;
            foreach (int t in tokens)
            {
                last = Step(t);
            }
            return last;
        }
        public EntailVerdict Step(int token)
        {
            uint state = (_states.Peek() * 16777619u) ^ (uint)(token + 1);
            _states.Push(state);
            var verdict = new EntailVerdict();
            var random = new Random((int)(state & 0x7fffffff));
            ((HashSet<int>)verdict.Banned).UnionWith(Enumerable.Range(0, vocab).Where(_ => random.Next(8) == 0));
            return verdict;
        }
        public int RewindLimit => rewinds ? _states.Count - 1 : 0;
        public bool CanRewind(int drafts) => rewinds;
        public void Rewind(int tokens)
        {
            for (int i = 0; i < tokens; i++)
            {
                _states.Pop();
            }
        }
        public void Dispose() { }
    }

    private static readonly string[] Prompts =
    [
        "Repeat after me: alpha beta gamma delta, alpha beta gamma delta, alpha beta gamma delta",
        "Tell me a story",
        "Copy this line exactly: the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog.",
    ];

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Replies_with_adapters_draft_together_and_stay_the_same(bool rewinds)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "lm");
        GenerateMtp.Transform(chat.Lm, path, Array.Empty<int>());
        Attach.BlockDrafterFromMtp(path, new BlockFromMtpOptions { Layers = 1, TargetLayers = [0], Block = 4, Window = 32, TopK = 4, MaskToken = 0 });
        BatchScheduler.CopyDraftKey = 2;

        BatchScheduler.DraftsSet = 0;
        BatchScheduler.BatchSpeculation = false;
        BatchScheduler.CopyDraftKey = 0;
        var (plain, none) = await Replies(path, rewinds, together: false);
        Assert.Equal(0, none);

        BatchScheduler.CopyDraftKey = 2;
        BatchScheduler.DraftsSet = null;
        BatchScheduler.BatchSpeculation = true;
        var (got, drafted) = await Replies(path, rewinds, together: true);
        Assert.Equal(plain, got);
        Assert.True(drafted > 0, "no draft was checked");
    }

    private async Task<(string[] Replies, long Drafted)> Replies(string path, bool rewinds, bool together)
    {
        await using var registry = new ModelRegistry(new LocalModelLoader(warm: false), new TpClusterBackend(), new ClusterKeyRing());
        await using var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 64));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        using var client = new HttpClient
        {
            BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()),
            Timeout = TimeSpan.FromMinutes(2),
        };
        using var put = new StringContent($$"""{"path": {{JsonSerializer.Serialize(path)}}}""", Encoding.UTF8, "application/json");
        Assert.True((await client.PutAsync("/v1/models/m", put)).IsSuccessStatusCode);
        async Task<string> Chat(string prompt)
        {
            using var body = new StringContent(JsonSerializer.Serialize(new
            {
                model = "m", max_tokens = 96, temperature = 0, messages = new[] { new { role = "user", content = prompt } },
            }), Encoding.UTF8, "application/json");
            using var response = await client.PostAsync("/v1/chat/completions", body);
            string text = await response.Content.ReadAsStringAsync();
            Assert.True(response.StatusCode == HttpStatusCode.OK, text);
            return JsonNode.Parse(text)!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        }

        await Chat("Hello");   // the first request loads the model
        var host = registry.Find("m")!.Host!.Generator!;
        host.Live!.Put(new SharedAdapter("picky", "/picky", new Picky(host.Tokenizer.VocabSize, rewinds)));
        long before = host.Batch!.SpeculationCounts.Drafted;

        var replies = new string[Prompts.Length];
        if (together)
        {
            replies = await Task.WhenAll(Prompts.Select(Chat));
        }
        else
        {
            for (int i = 0; i < Prompts.Length; i++)
            {
                replies[i] = await Chat(Prompts[i]);
            }
        }
        var counts = host.Batch!.SpeculationCounts;
        output.WriteLine($"{(together ? "together" : "alone")}: speculation {counts}, copies {host.Batch.CopyCounts}");
        await app.StopAsync();
        return (replies, counts.Drafted - before);
    }
}
