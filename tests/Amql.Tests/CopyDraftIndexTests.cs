using Amql.Inference;
using Amql.Server;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The context index copy drafts come from (<see cref="CopyDraftIndex"/>), its pace, the
/// branch walk and gate, and the row allotment between branches. Host only.
/// </summary>
public class CopyDraftIndexTests(ITestOutputHelper output)
{
    private static int[]? Draft(IEnumerable<int> context, int key, int max) => new CopyDraftIndex(key, context).Draft(max);

    [Fact]
    public void The_Tokens_After_An_Earlier_Occurrence_Are_Drafted()
    {
        // ... 1 2 3 4 [5 6 7] ... 1 2 3 4: the ending 1 2 3 4 was followed by 5 6 7.
        var context = new List<int> { 9, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4 };
        Assert.Equal(new[] { 5, 6, 7 }, Draft(context, 4, 3));
        Assert.Equal(new[] { 5, 6, 7, 8, 1, 2, 3, 4 }, Draft(context, 4, 20));
    }

    [Fact]
    public void A_Short_Or_New_Ending_Drafts_Nothing()
    {
        var context = new List<int> { 1, 2, 3, 9, 1, 2, 3 };
        Assert.Null(Draft(context, 4, 5));
        Assert.Equal(new[] { 9 }, Draft(context, 3, 1));
        Assert.Null(Draft(new List<int> { 5, 6, 7, 8 }, 2, 5));
        Assert.Null(Draft(context, 3, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CopyDraftIndex(0));
    }

    [Fact]
    public void The_Longest_Match_Wins_Over_A_Later_Shorter_One()
    {
        // "0 1 2" was followed by 7 at its long match (0 1 2 after 5), and by 8 at a later short one.
        var context = new List<int> { 5, 0, 1, 2, 7, 3, 1, 2, 8, 4, 5, 0, 1, 2 };
        Assert.Equal(new[] { 7 }, Draft(context, 2, 1));
    }

    [Fact]
    public void Among_Equal_Matches_The_Most_Recent_Wins()
    {
        // "1 2" follows 3 at both earlier occurrences: the later one (followed by 9) wins.
        var context = new List<int> { 3, 1, 2, 7, 3, 1, 2, 9, 3, 1, 2 };
        var found = new CopyDraftIndex(2, context).Find(1, 2);
        Assert.Equal(2, found.Count);
        Assert.Equal(new[] { 9 }, found[0].Continuation);
        Assert.Equal(6, found[0].End);
        Assert.Equal(new[] { 7 }, found[1].Continuation);   // the rival: it went on differently
        Assert.Equal(3, found[0].Length);
    }

    [Fact]
    public void Branches_Continue_Differently_And_Images_Are_Not_Drafted()
    {
        // Three earlier "4 5": followed by 6, by 6 again and by 8; and one followed by an image.
        var context = new List<int> { 4, 5, 6, 1, 4, 5, 6, 2, 4, 5, 8, 3, 4, 5, -1, -1, 0, 4, 5 };
        var index = new CopyDraftIndex(2, context);
        var found = index.Find(2, 3);
        Assert.Equal(2, found.Count);                    // 6 and 8: the image's occurrence drafts nothing
        Assert.Equal(new[] { 8, 3 }, found[0].Continuation);   // the most recent of the equal matches
        Assert.Equal(new[] { 6, 2 }, found[1].Continuation);
        Assert.Single(index.Find(2, 1));
        // A key that holds an image's id is never one.
        var images = new CopyDraftIndex(2, new[] { -1, 3, 7, -1, 3 });
        Assert.Empty(images.Find(3));
    }

    /// <summary>A brute-force reference: the latest <see cref="CopyDraftIndex.Candidates"/>
    /// earlier positions whose key matches, the longest match (capped), the most recent of equals.</summary>
    private static int[]? Reference(IReadOnlyList<int> t, int key, int max)
    {
        int n = t.Count;
        if (n < key + 1 || Enumerable.Range(n - key, key).Any(i => t[i] < 0))
        {
            return null;
        }
        int best = 0, bestAt = -1, looked = 0;
        for (int p = n - 2; p >= key - 1 && looked < CopyDraftIndex.Candidates; p--)
        {
            bool keyed = true;
            for (int k = 0; k < key && keyed; k++)
            {
                keyed = t[p - k] >= 0 && t[p - k] == t[n - 1 - k];
            }
            if (!keyed)
            {
                continue;
            }
            looked++;
            int m = 0;
            while (m < CopyDraftIndex.LongestMatch && p - m >= 0 && t[p - m] == t[n - 1 - m])
            {
                m++;
            }
            if (p + 1 < n && t[p + 1] >= 0 && m > best)
            {
                best = m;
                bestAt = p;
            }
        }
        if (bestAt < 0)
        {
            return null;
        }
        int count = 0;
        while (count < max && bestAt + 1 + count < n && t[bestAt + 1 + count] >= 0)
        {
            count++;
        }
        return t.Skip(bestAt + 1).Take(count).ToArray();
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(8)]
    public void Growing_And_Rewinding_Agree_With_A_Fresh_Index_And_The_Reference(int key)
    {
        var rng = new Random(key);
        var index = new CopyDraftIndex(key);
        var tokens = new List<int>();
        for (int step = 0; step < 4000; step++)
        {
            if (rng.Next(10) == 0 && tokens.Count > 0)
            {
                int keep = rng.Next(Math.Max(0, tokens.Count - 9), tokens.Count);   // a verify's rows taken back
                index.Truncate(keep);
                tokens.RemoveRange(keep, tokens.Count - keep);
            }
            else
            {
                // A small vocabulary repeats often; now and then a copied stretch or an image.
                int t = rng.Next(20) == 0 ? -1 : rng.Next(6);
                if (rng.Next(8) == 0 && tokens.Count > 20)
                {
                    int from = rng.Next(tokens.Count - 10);
                    foreach (int c in tokens.GetRange(from, 6))
                    {
                        index.Add(c);
                        tokens.Add(c);
                    }
                }
                index.Add(t);
                tokens.Add(t);
            }
            Assert.Equal(tokens, index.Tokens);
            var got = index.Draft(5);
            Assert.Equal(Reference(tokens, key, 5), got);
            if (step % 97 == 0)
            {
                var fresh = new CopyDraftIndex(key, tokens);
                Assert.Equal(fresh.Find(5, 3).Select(m => (m.End, m.Length, string.Join(",", m.Continuation))),
                             index.Find(5, 3).Select(m => (m.End, m.Length, string.Join(",", m.Continuation))));
            }
        }
    }

    [Fact]
    public void The_Index_Costs_Less_Than_Scanning_The_Context()
    {
        // 100K tokens of a small vocabulary (a worst case for the scan: the last token recurs
        // everywhere), drafting after every one of the last 2,000. For the log, not asserted.
        var rng = new Random(1);
        var tokens = Enumerable.Range(0, 100_000).Select(_ => rng.Next(500)).ToList();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var index = new CopyDraftIndex(8, tokens.Take(98_000));
        double build = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        int found = 0;
        for (int i = 98_000; i < tokens.Count; i++)
        {
            index.Add(tokens[i]);
            found += index.Draft(7)?.Length ?? 0;
        }
        double indexed = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        for (int i = 98_000; i < 98_200; i++)
        {
            Reference(tokens.Take(i + 1).ToList(), 8, 7);
        }
        double scanned = sw.Elapsed.TotalMilliseconds * 10;   // 200 of the 2,000
        output.WriteLine($"build 98K: {build:F1} ms; 2,000 drafts: index {indexed:F2} ms, linear scan ~{scanned:F0} ms ({found} tokens)");
        Assert.True(indexed < scanned);
    }

    [Fact]
    public void The_Copy_Pace_Grows_While_Drafts_Hold_And_Shrinks_When_One_Breaks()
    {
        var pace = new CopyPace(7);
        Assert.Equal(4, pace.Next);
        pace.Saw(4, 4);
        Assert.Equal(6, pace.Next);
        pace.Saw(6, 6);
        Assert.Equal(7, pace.Next);
        pace.Saw(7, 2);
        Assert.Equal(3, pace.Next);
        pace.Saw(3, 0);
        Assert.Equal(1, pace.Next);
        pace.Saw(1, 1);
        Assert.Equal(3, pace.Next);
        pace.Saw(0, 0);   // nothing drafted: unchanged
        Assert.Equal(3, pace.Next);
    }

    [Fact]
    public void The_Walk_Follows_Whichever_Branch_Agrees()
    {
        // Two branches after token 5: [5 1 2 3] at rows 0.., [5 1 9 9] at rows 4..
        int[][] branches = [[5, 1, 2, 3], [5, 1, 9, 9]];
        int[] at = [0, 4];
        var read = new List<int>();
        // The reply chooses 1, 9, 9, 4: the lead's rows for 5 and 1 (shared), then the twin's.
        var choices = new Queue<int>([1, 9, 9, 4]);
        var walked = DraftBranches.Walk(branches, at, row =>
        {
            read.Add(row);
            return (choices.Dequeue(), false);
        });
        Assert.Equal(new[] { 0, 1, 6, 7 }, read);
        Assert.Equal(new DraftBranches.Walked(4, 1, 4), walked);
        Assert.Equal(2, DraftBranches.Agreeing(branches[0], branches[1], walked.Kept));

        // The lead holds to its end; the reply's next choice is pending.
        choices = new Queue<int>([1, 2, 3, 8]);
        walked = DraftBranches.Walk(branches, at, row => (choices.Dequeue(), false));
        Assert.Equal(new DraftBranches.Walked(4, 0, 8), walked);

        // The reply ends on the first row; a stop ends the walk with the choice pending.
        walked = DraftBranches.Walk(branches, at, row => (null, false));
        Assert.Equal(new DraftBranches.Walked(1, 0, null), walked);
        walked = DraftBranches.Walk(branches, at, row => (1, true));
        Assert.Equal(new DraftBranches.Walked(1, 0, 1), walked);
    }

    [Fact]
    public void The_Gate_Pauses_Branching_That_Does_Not_Pay_And_Tries_Again()
    {
        var gate = new BranchGate(0.25, window: 4);
        for (int i = 0; i < 4; i++)
        {
            Assert.True(gate.Open());
            gate.Saw(rows: 4, gained: 0);
        }
        int closed = 0;
        while (!gate.Open())
        {
            closed++;
        }
        Assert.Equal(64, closed);
        for (int i = 0; i < 4; i++)
        {
            gate.Saw(rows: 2, gained: 1);   // 0.5 a row: it pays
        }
        Assert.True(gate.Open());
        Assert.Equal((8L, 24L, 4L, 1L), gate.Totals);
    }

    [Fact]
    public void Branch_Rows_Are_Allotted_Within_The_Verify()
    {
        Assert.Equal(new[] { 4, 2 }, BatchScheduler.Allot([7, 3], 8));     // the rival keeps 2
        Assert.Equal(new[] { 3, 3 }, BatchScheduler.Allot([3, 5], 8));     // the rest to the rival
        Assert.Equal(new[] { 3, 1, 1 }, BatchScheduler.Allot([7, 1, 1], 8));
        Assert.Equal(new[] { 1 }, BatchScheduler.Allot([5, 3], 2));        // no room for a rival
        Assert.Equal(new[] { 0, 2 }, BatchScheduler.Allot([0, 2], 4));
    }
}
