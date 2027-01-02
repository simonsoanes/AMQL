using Amql.Server;
using Amql.Train.Block;
using Xunit;

namespace Amql.Tests;

public sealed class OnlineDrafterRunTests
{
    [Fact]
    public void OnlineSeedsRotateDeterministicallyAcrossResume()
    {
        var seeds = Enumerable.Range(1, 4433).Select(i => OnlineExamples.For(i).Seed).ToArray();
        Assert.Equal(seeds.Length, seeds.Distinct().Count());
        Assert.Equal(seeds[870], OnlineExamples.For(871).Seed);
        Assert.Equal(seeds[0], OnlineExamples.For(4434).Seed);
    }

    [Fact]
    public void DiversityCountsRepeatedPrefixesSeparatelyAndResets()
    {
        var counts = new OnlineDiversity();
        var lines = new List<string>();
        int[] prefix = Enumerable.Range(1, 12).ToArray();
        for (int i = 0; i < 64; i++)
        {
            counts.Observe([i % 2], [.. prefix, i]);
            counts.Report(lines.Add);
        }
        Assert.Equal("diversity: 64 examples, 2 unique requests, 64 unique answers, 1 unique first 12 tokens", Assert.Single(lines));
        counts.Observe([0], [1]);
        counts.Report(lines.Add, flush: true);
        Assert.Contains("1 examples, 1 unique requests, 1 unique answers", lines.Last());
    }

    private static BlockRunProgress At(int step, bool finished = false) =>
        new(step, 3, 300, 12, 0, 0, new() { ["online"] = 300 }, 9.5, finished) { Records = 4 };

    [Fact]
    public void A_Resume_Goes_On_When_The_State_And_Its_Progress_Agree()
    {
        var logged = new List<string>();
        var saved = At(5);
        Assert.Equal((saved, false), OnlineDrafterRun.Reconcile(saved, null, 5, logged.Add));
        Assert.Equal((null, false), OnlineDrafterRun.Reconcile(null, null, 0, logged.Add));
        Assert.Empty(logged);
    }

    [Fact]
    public void A_Save_Stopped_After_Its_State_Is_Finished_From_Its_Pending_Progress()
    {
        // The pending progress and the state are both written; the rename into place is not.
        var logged = new List<string>();
        var pending = At(7);
        Assert.Equal((pending, true), OnlineDrafterRun.Reconcile(At(5), pending, 7, logged.Add));
        // The first save of a run: no progress yet.
        Assert.Equal((pending, true), OnlineDrafterRun.Reconcile(null, pending, 7, logged.Add));
        // A finished run's last save: it resumes finished, not to train its budget again.
        var last = At(9, finished: true);
        var (progress, fromPending) = OnlineDrafterRun.Reconcile(At(5), last, 9, logged.Add);
        Assert.True(fromPending);
        Assert.True(progress!.Finished);
        Assert.Equal(3, logged.Count);
    }

    [Fact]
    public void A_Pending_Progress_Ahead_Of_The_State_Is_Dropped()
    {
        // Stopped after the pending progress was written, before the state was: the old pair stands.
        var logged = new List<string>();
        var saved = At(5);
        Assert.Equal((saved, false), OnlineDrafterRun.Reconcile(saved, At(7), 5, logged.Add));
        Assert.Empty(logged);
    }

    [Fact]
    public void A_State_Ahead_Of_Its_Progress_From_An_Older_Save_Resumes_With_The_Older_Counts()
    {
        var logged = new List<string>();
        var saved = At(5);
        Assert.Equal((saved, false), OnlineDrafterRun.Reconcile(saved, null, 7, logged.Add));
        Assert.Equal((null, false), OnlineDrafterRun.Reconcile(null, null, 2, logged.Add));
        Assert.Equal(2, logged.Count);
        Assert.Contains("step 7", logged[0]);
    }

    [Fact]
    public void Progress_Ahead_Of_The_State_Is_Refused()
    {
        Assert.Throws<InvalidDataException>(() => OnlineDrafterRun.Reconcile(At(5), null, 3, _ => { }));
        Assert.Throws<InvalidDataException>(() => OnlineDrafterRun.Reconcile(At(5), At(6), 0, _ => { }));
    }

    [Fact]
    public void Progress_Reads_Back_From_Its_Pending_Name_As_Written()
    {
        using var dir = new TempDir();
        At(7, finished: true).Write(dir.Path, BlockRunProgress.Pending);
        Assert.Null(BlockRunProgress.Read(dir.Path));
        var back = BlockRunProgress.Read(dir.Path, BlockRunProgress.Pending)!;
        Assert.Equal((7, 300L, 4L, true), (back.Step, back.Tokens, back.Records!.Value, back.Finished));
        Assert.False(File.Exists(Path.Combine(dir.Path, BlockRunProgress.Pending + ".new")));
    }
}
