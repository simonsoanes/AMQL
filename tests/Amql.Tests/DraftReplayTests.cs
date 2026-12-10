using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The MTP drafter's draft runs and catch-ups recorded and replayed as passes
/// (<see cref="GpuEngine.DraftGraphs"/>) against the same runs launched kernel by kernel: the
/// same drafts, the same draft shares to the bit, and the same accepted reply, over a run with
/// partial accepts, a mark and a rewind, a switch to another sequence and back, and the KV
/// caches growing after passes were recorded. One fixture with an MTP layer over a single
/// residual stream, one with the multi-stream drafter. Skips without CUDA.
/// </summary>
[Collection("gpu")]
public class DraftReplayTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    [Theory]
    [InlineData("qwen3_5-gdn", false)]          // an MTP layer added by GenerateMtp
    [InlineData("qwen4_exp-mtp-tiny", true)]    // the checkpoint's own multi-stream drafter
    public void Replayed_Draft_Passes_Match_Eager_Launches(string family, bool ownDrafter)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        if (!ownDrafter)
        {
            string withMtp = Path.Combine(dir.Path, "mtp");
            GenerateMtp.Transform(containerDir, withMtp, Array.Empty<int>());
            containerDir = withMtp;
        }
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));
        var (ids, _) = ArchZooTests.Golden(family);
        using var session = new DecodeSession(plan, store);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        Assert.True(engine.HasDrafter, "the drafter was not loaded");
        var promptA = Enumerable.Range(0, 20).Select(i => ids[(i * 5 + 1) % ids.Length]).ToArray();
        var promptB = Enumerable.Range(0, 13).Select(i => ids[(i * 3 + 2) % ids.Length]).ToArray();
        bool graphs = engine.DraftGraphs;
        List<string> eager, replayed;
        int[] eagerRecorded, replayRecorded;
        try
        {
            (eager, eagerRecorded) = Run(engine, promptA, promptB, replay: false);
            (replayed, replayRecorded) = Run(engine, promptA, promptB, replay: true);
        }
        finally
        {
            engine.DraftGraphs = graphs;
        }

        Assert.All(eagerRecorded, n => Assert.Equal(0, n));
        // Passes were recorded before the caches grew, and again after.
        Assert.True(replayRecorded[0] > 0, "no pass was recorded before the caches grew");
        Assert.True(replayRecorded[1] > 0, "no pass was recorded after the caches grew");
        Assert.Equal(eager.Count, replayed.Count);
        for (int i = 0; i < eager.Count; i++)
        {
            Assert.True(eager[i] == replayed[i], $"line {i}: eager '{eager[i]}', replayed '{replayed[i]}'");
        }
        Assert.Contains(eager, l => l.StartsWith("a drafts") && l.Contains("kept 1 "));   // a partial accept happened
    }

    /// <summary>The scripted run: the log of every draft, share and accepted row, and how many
    /// passes were recorded just before the caches grew and at the end.</summary>
    private static (List<string> Log, int[] Recorded) Run(GpuEngine engine, int[] promptA, int[] promptB, bool replay)
    {
        engine.DraftGraphs = replay;
        var log = new List<string>();
        var recorded = new int[2];
        int[] counts = [3, 1, 7, 2, 3, 3, 5, 4, 6, 3, 2];
        var a = engine.NewSequence();
        int token = Sampler.ArgMax(engine.Prefill(a, promptA));
        int markedToken = -1;
        GpuSequence? b = null;
        int tokenB = 0;
        for (int step = 0; step < 44; step++)
        {
            if (step == 9)
            {
                engine.Mark(a);
                markedToken = token;
            }
            if (step == 17)
            {
                engine.Rewind(a);
                token = markedToken;
                log.Add($"rewound to {a.Position}");
            }
            if (step == 22)
            {
                // Another sequence drafts and verifies in between; the first then carries on.
                b = engine.NewSequence();
                tokenB = Sampler.ArgMax(engine.Prefill(b, promptB));
                for (int r = 0; r < 5; r++)
                {
                    tokenB = Round(engine, b, tokenB, counts[r], r % 2 == 0 ? int.MaxValue : 1, "b", log);
                }
            }
            if (step == 31)
            {
                recorded[0] = engine.RecordedMtpPasses;
                engine.Reserve(a, a.Position + 1500);   // the caches move (past the 1,024 rows a sequence starts with)
                log.Add($"reserved at {a.Position}");
            }
            // Partial accepts: every third round keeps the token alone, every third after it at most two rows.
            int cap = (step % 3) switch { 1 => 1, 2 => 2, _ => int.MaxValue };
            token = Round(engine, a, token, counts[step % counts.Length], cap, "a", log);
        }
        recorded[1] = engine.RecordedMtpPasses;
        log.Add($"a ends at {a.Position}, b at {b!.Position}");
        engine.Release(a);
        engine.Release(b);
        return (log, recorded);
    }

    /// <summary>One draft, verify and accept: keeps the rows greedy decoding agrees with, at most
    /// <paramref name="cap"/>, and returns the token chosen after the last row kept.</summary>
    private static int Round(GpuEngine engine, GpuSequence seq, int token, int count, int cap, string name, List<string> log)
    {
        var drafts = engine.Draft(seq, token, count);
        var shares = engine.LastDraftShares.Take(drafts.Length).Select(BitConverter.SingleToInt32Bits);
        var rows = new[] { token }.Concat(drafts).ToArray();
        engine.Verify(seq, rows);
        int keep = 1;
        while (keep < rows.Length && keep < cap && Sampler.ArgMax(engine.HostLogits(keep - 1).ToArray()) == rows[keep])
        {
            keep++;
        }
        int next = Sampler.ArgMax(engine.HostLogits(keep - 1).ToArray());
        engine.Accept(seq, keep);
        log.Add($"{name} drafts [{string.Join(",", drafts)}] shares [{string.Join(",", shares)}] kept {keep} next {next} at {seq.Position}");
        return next;
    }
}
