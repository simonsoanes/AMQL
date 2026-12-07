using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Copy drafts and draft branches on the device engine, against plain decode: replies drafted
/// from their context (<see cref="CopyDraftIndex"/>) and verified with a rival branch on a twin
/// (<see cref="DraftBranches"/>: Fork, Follow, a segmented verify, the walk, Settle) give exactly
/// the tokens plain batched steps give, alone and two replies in one pass. Rivals are planted
/// so that both ways a branched step can end are exercised: the lead holding (the twin follows it
/// later, possibly several steps behind) and the twin holding (the lead follows the twin at once).
/// Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class CopyDraftBranchTests(ITestOutputHelper output) : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private readonly string _kvFormat = Set(GpuEngine.RequestedKvFormat);

    private static string Set(string previous)
    {
        GpuEngine.RequestedKvFormat = "f32";
        return previous;
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private sealed class Reply
    {
        public required GpuSequence Lead;
        public required CopyDraftIndex Context;
        public readonly DraftBranches Branches = new();
        public readonly List<int> Tokens = new();
        public int Pending;
    }

    [Theory]
    [InlineData("llama", 1)]
    [InlineData("llama", 2)]
    [InlineData("qwen3_5-gdn", 1)]
    [InlineData("qwen3_5-gdn", 2)]
    [InlineData("qwen4_exp-gdn-tiny", 1)]
    [InlineData("qwen4_exp-gdn-tiny", 2)]
    [InlineData("qwen4_exp-mtp-tiny", 2)]
    public void Copy_Drafts_And_Branches_Reproduce_Plain_Decode(string family, int replies)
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
        Assert.True(engine.CanFollow);
        int vocab = plan.Output!.VocabSize;

        // A copy-heavy prompt (a stretch said three times) and, beside it, a plain one.
        var stretch = Enumerable.Range(0, 12).Select(i => ids[(i * 7 + 3) % ids.Length]).ToArray();
        var prompts = new[]
        {
            stretch.Concat(stretch).Concat(stretch).Concat(stretch.Take(5)).ToArray(),
            Enumerable.Range(0, 14).Select(i => ids[(i * 5 + 1) % ids.Length]).ToArray(),
        }.Take(replies).ToArray();
        const int length = 48;

        // Plain batched greedy steps.
        var plain = prompts.Select(_ => engine.NewSequence()).ToArray();
        var expected = prompts.Select((p, s) => new List<int> { Sampler.ArgMax(engine.Prefill(plain[s], p)) }).ToArray();
        while (expected[0].Count < length + 8)
        {
            engine.StepInPlace(plain, expected.Select(e => e[^1]).ToArray());
            for (int s = 0; s < replies; s++)
            {
                expected[s].Add(Sampler.ArgMax(engine.HostLogits(s)));
            }
        }

        var spec = prompts.Select(p =>
        {
            var seq = engine.NewSequence();
            int first = Sampler.ArgMax(engine.Prefill(seq, p));
            return new Reply { Lead = seq, Context = new CopyDraftIndex(2, p), Pending = first };
        }).ToArray();
        int perReply = GpuEngine.MaxBatch / replies;   // rows each reply's branches share
        int steps = 0, branched = 0, twinWon = 0, copied = 0, copyKept = 0;
        var rng = new Random(family.Length * 31 + replies);
        while (spec.Any(r => r.Tokens.Count < length))
        {
            steps++;
            var seqs = new List<GpuSequence>();
            var rows = new List<int[]>();
            var plans = new int[replies][][];
            var segOf = new List<int>[replies];
            var twinsUsed = new int[replies];
            for (int s = 0; s < replies; s++)
            {
                var r = spec[s];
                int token = r.Pending;
                r.Context.Add(token);
                int done = r.Tokens.Count;   // the token is expected[s][done]
                var copies = r.Context.Find(GpuEngine.MaxDrafts, 2);
                int[] lead = copies.Count > 0 ? copies[0].Continuation
                    : engine.HasDrafter ? engine.Draft(r.Lead, token, 3)
                    : [rng.Next(vocab), rng.Next(vocab)];
                // The rival: another copy when there is one, else planted, the reply's true
                // continuation every third step (the twin holds) or noise (neither holds).
                int[]? rival = copies.Count > 1 ? copies[1].Continuation
                    : (steps % 3) switch
                    {
                        0 => expected[s].Skip(done + 1).Take(4).ToArray(),
                        1 => [rng.Next(vocab), rng.Next(vocab)],
                        _ => null,   // an unbranched step: the twin falls behind, and follows later
                    };
                int rivalWant = rival is null ? 0 : Math.Min(rival.Length, replies == 1 ? 3 : 1);
                int leadLen = Math.Min(lead.Length, perReply - 1 - (rivalWant > 0 ? 1 + rivalWant : 0));
                plans[s] = [[token, .. lead[..Math.Max(0, leadLen)]]];
                seqs.Add(r.Lead);
                rows.Add(plans[s][0]);
                if (rival is { Length: > 0 } && r.Branches.Ensure(engine, r.Lead, 1, reserve: 0))
                {
                    int rivalLen = Math.Min(rival.Length, perReply - plans[s][0].Length - 1);
                    if (rivalLen > 0)
                    {
                        r.Branches.Ready(engine, r.Lead, 1);
                        plans[s] = [plans[s][0], [token, .. rival[..rivalLen]]];
                        twinsUsed[s] = 1;
                    }
                }
            }
            // The twins' rows after every lead's, as the scheduler lays them out.
            for (int s = 0; s < replies; s++)
            {
                if (twinsUsed[s] == 1)
                {
                    seqs.Add(spec[s].Branches[0]);
                    rows.Add(plans[s][1]);
                }
            }
            Assert.True(rows.Sum(r => r.Length) <= GpuEngine.MaxBatch);
            if (seqs.Count == 1)
            {
                engine.Verify(seqs[0], rows[0]);
            }
            else
            {
                engine.VerifyMany(seqs, rows);
            }
            var rowAt = new int[rows.Count];
            for (int i = 1; i < rows.Count; i++)
            {
                rowAt[i] = rowAt[i - 1] + rows[i - 1].Length;
            }
            int twinSeg = replies;
            for (int s = 0; s < replies; s++)
            {
                var r = spec[s];
                int[] at = twinsUsed[s] == 1 ? [rowAt[s], rowAt[twinSeg++]] : [rowAt[s]];
                int from = r.Lead.Position - plans[s][0].Length;
                var walked = DraftBranches.Walk(plans[s], at, row => (Sampler.ArgMax(engine.HostLogits(row)), false));
                var won = plans[s][walked.Winner];
                r.Tokens.AddRange(won[..walked.Kept]);
                for (int k = 1; k < walked.Kept; k++)
                {
                    r.Context.Add(won[k]);
                }
                if (twinsUsed[s] == 1)
                {
                    r.Branches.Settle(engine, r.Lead, 1, walked.Winner, walked.Kept, from);
                    branched++;
                    twinWon += walked.Winner == 1 ? 1 : 0;
                }
                else
                {
                    engine.Accept(r.Lead, walked.Kept);
                }
                if (plans[s][0].Length > 1)
                {
                    copied++;
                    copyKept += DraftBranches.Agreeing(plans[s][0], won, walked.Kept) - 1;
                }
                r.Pending = walked.Pending!.Value;
            }
        }
        for (int s = 0; s < replies; s++)
        {
            Assert.Equal(expected[s].Take(length), spec[s].Tokens.Take(length));
            spec[s].Branches.Release(engine);
            engine.Release(spec[s].Lead);
            engine.Release(plain[s]);
        }
        output.WriteLine($"{family}, {replies} replies: {steps} steps for {length} tokens each, {branched} branched " +
                         $"({twinWon} won by the twin), {copyKept} draft tokens kept of the leads' {copied} drafted steps");
        Assert.True(branched > 0 && twinWon > 0, "the twins ran and some held");
        Assert.True(steps < length, "drafts saved passes");
    }
}
