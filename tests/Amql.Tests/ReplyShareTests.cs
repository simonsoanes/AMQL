using Amql.Server;

namespace Amql.Tests;

/// <summary>
/// The share of the time running replies keep while a long prompt is read (ReplyShare.cs). No device: a clock that
/// stands for one is moved as the batch moves the real one (BatchScheduler.Read and BetweenSlices): a slice is read,
/// the replies are told of it, and they step until their turn is over.
/// </summary>
public sealed class ReplyShareTests
{
    private static TimeSpan Ms(double ms) => TimeSpan.FromMilliseconds(ms);

    /// <summary>One prompt read beside replies on a simulated device.</summary>
    private sealed class Beside(ReplyShare share, double rowsPerSecond, double stepMs, int chunk, int whole = 4096)
    {
        public TimeSpan Clock, Reading, Replying, LongestWait;
        public int Tokens, Slices, Left;
        public List<int> Rows = [];

        // What the batch thread does, in its order. `replies` running throughout; `leaves`: called between slices.
        public void Read(int prompt, int replies = 1, Func<Beside, bool>? cancelled = null, Action<Beside>? between = null)
        {
            Left = prompt;
            double rate = 0;   // as the batch knows it: the last slice's
            var waited = TimeSpan.Zero;
            while (Left > 0)
            {
                if (cancelled?.Invoke(this) == true)
                {
                    return;
                }
                int n = Math.Min(Left, share.Slice(whole, chunk, rate, replies));
                var took = TimeSpan.FromSeconds(n / rowsPerSecond);
                Clock += took;
                Reading += took;
                waited += took;
                share.Read(took, replies);
                rate = n >= 256 ? rowsPerSecond : rate;
                Left -= n;
                Slices++;
                Rows.Add(n);
                if (Left == 0)
                {
                    break;
                }
                between?.Invoke(this);
                if (replies == 0)
                {
                    share.Read(TimeSpan.Zero, 0);
                    continue;
                }
                LongestWait = waited > LongestWait ? waited : LongestWait;
                waited = TimeSpan.Zero;
                var turn = share.Turn;
                var start = Clock;
                while (Clock - start < turn && cancelled?.Invoke(this) != true)
                {
                    Clock += Ms(stepMs);
                    Tokens += replies;
                }
                Replying += Clock - start;
                share.Replied(Clock - start);
            }
        }

        public double Share => Replying / (Reading + Replying);
    }

    // A DGX Spark-class node as the notes have it: about 2,500 prompt tokens a second at long context, 45 tokens a second
    // for a reply alone, prompt chunks of 4,096 rows.
    private const double SlowRows = 2500, SlowStep = 22;

    [Theory]
    [InlineData(0.5)]
    [InlineData(0.25)]
    [InlineData(0.75)]
    [InlineData(0.9)]
    public void A_reply_beside_a_long_prompt_keeps_at_least_its_share_and_the_prompt_is_read_to_its_end(double target)
    {
        var run = new Beside(new ReplyShare(target), SlowRows, SlowStep, chunk: 4096);
        run.Read(55_000);

        Assert.Equal(0, run.Left);
        Assert.Equal(55_000, run.Rows.Sum());
        // The first slice is a whole one (no rate is known before it), and the last has no turn after it.
        Assert.True(run.Share >= target - 0.05, $"the replies had {run.Share:P0} of the time, not {target:P0}");
        // The prompt keeps the rest: it takes no longer than 1 / (1 - share) of its time alone, and a step over each turn.
        double alone = 55_000 / SlowRows, most = alone / (1 - target) + run.Slices * SlowStep / 1000;
        Assert.InRange(run.Clock.TotalSeconds, alone, most + 1e-6);
    }

    [Fact]
    public void On_a_slow_device_a_reply_is_written_at_half_its_speed_and_not_at_an_eighth()
    {
        double alone = 1000 / SlowStep;

        var before = new Beside(new ReplyShare(0), SlowRows, SlowStep, chunk: 4096);
        before.Read(55_000);
        Assert.All(before.Rows.SkipLast(1), n => Assert.Equal(4096, n));
        Assert.InRange(before.Tokens / before.Clock.TotalSeconds, 0.10 * alone, 0.16 * alone);   // 250 ms after each 1.6 s
        Assert.InRange(before.LongestWait.TotalSeconds, 1.6, 1.7);

        var now = new Beside(new ReplyShare(), SlowRows, SlowStep, chunk: 4096);
        now.Read(55_000);
        Assert.InRange(now.Tokens / now.Clock.TotalSeconds, 0.45 * alone, 0.55 * alone);
        // After the first slice, the reply never stands still for longer than a short slice takes.
        Assert.All(now.Rows.Skip(1).SkipLast(1), n => Assert.Equal(1024, n));
        Assert.True(now.Rows[0] == 4096 && now.LongestWait.TotalSeconds < 1.7);
        Assert.Equal(0, now.Left);
    }

    [Fact]
    public void With_no_reply_running_the_prompt_is_read_in_whole_slices_and_nothing_is_owed()
    {
        var share = new ReplyShare();
        var run = new Beside(share, SlowRows, SlowStep, chunk: 4096);
        run.Read(40_000, replies: 0);

        Assert.All(run.Rows.SkipLast(1), n => Assert.Equal(4096, n));
        Assert.Equal(40_000 / SlowRows, run.Clock.TotalSeconds, 6);
        Assert.Equal(TimeSpan.Zero, share.ReadBeside);
        Assert.Equal(ReplyShare.LeastTurn, share.Turn);   // a reply that begins now starts with the least turn

        // Replies leave part way: what they were owed is not kept for the next ones.
        share.Read(Ms(1000), 2);
        Assert.Equal(Ms(1000), share.Turn);
        share.Read(Ms(1000), 0);
        Assert.Equal(ReplyShare.LeastTurn, share.Turn);
    }

    [Fact]
    public void Slices_are_whole_chunks_where_a_chunk_is_short_and_never_under_1024_rows()
    {
        var share = new ReplyShare();
        // Chunks of 1,024 rows (a 24 GB device): whole chunks, as many as half a second reads.
        Assert.Equal(4096, share.Slice(4096, 1024, 10_000, 1));   // 5,000 rows in half a second: a whole slice
        Assert.Equal(3072, share.Slice(4096, 1024, 7_000, 1));
        Assert.Equal(1024, share.Slice(4096, 1024, 2_500, 1));
        Assert.Equal(1024, share.Slice(4096, 1024, 300, 1));      // never less than a chunk
        // Chunks of 4,096 rows: steps of 1,024.
        Assert.Equal(1024, share.Slice(4096, 4096, 2_500, 1));
        Assert.Equal(2048, share.Slice(4096, 4096, 4_100, 1));
        Assert.Equal(1024, share.Slice(4096, 4096, 100, 1));
        // Chunks of 512 rows (a model without routed experts): whole chunks again.
        Assert.Equal(1536, share.Slice(4096, 512, 3_500, 1));
        Assert.Equal(512, share.Slice(4096, 512, 100, 1));
        // A slice of one chunk (the tests' setting) is never cut.
        Assert.Equal(512, share.Slice(512, 512, 100, 1));
        // No reply, no rate yet, or no share: whole.
        Assert.Equal(4096, share.Slice(4096, 4096, 2_500, 0));
        Assert.Equal(4096, share.Slice(4096, 4096, 0, 3));
        Assert.Equal(4096, new ReplyShare(0).Slice(4096, 4096, 2_500, 3));
    }

    [Fact]
    public void A_share_of_nothing_is_what_it_was_and_the_setting_is_kept_within_bounds()
    {
        var none = new ReplyShare(0);
        none.Read(TimeSpan.FromSeconds(3), 4);
        Assert.Equal(ReplyShare.LeastTurn, none.Turn);
        Assert.Equal(TimeSpan.FromSeconds(3), none.ReadBeside);

        Assert.Equal(ReplyShare.Most, new ReplyShare(1).Share);
        Assert.Equal(0, new ReplyShare(-1).Share);
        Assert.Equal(ReplyShare.Usual, new ReplyShare(double.NaN).Share);

        // It may be changed while a prompt is read (a model's setting is): what is owed from then on follows it.
        var share = new ReplyShare(0.5);
        share.Read(Ms(400), 1);
        Assert.Equal(Ms(400), share.Turn);
        share.Replied(Ms(400));
        share.Share = 0.75;
        share.Read(Ms(400), 1);
        Assert.Equal(Ms(1200), share.Turn);
    }

    [Fact]
    public void One_very_slow_slice_does_not_stop_the_prompt_for_longer_than_the_longest_turn()
    {
        var share = new ReplyShare(0.9);
        share.Read(TimeSpan.FromSeconds(60), 1);
        Assert.Equal(ReplyShare.MostTurn, share.Turn);
        share.Replied(ReplyShare.MostTurn);
        Assert.Equal(ReplyShare.LeastTurn, share.Turn);   // the rest is not carried on
    }

    [Fact]
    public void Time_the_replies_had_while_a_peer_was_at_its_chunk_counts_as_theirs()
    {
        // A prompt read with a peer (BatchScheduler.Split.cs): the replies step while this server waits for rows.
        var share = new ReplyShare(0.5);
        share.Read(Ms(600), 2);
        share.Replied(Ms(450));
        Assert.Equal(ReplyShare.LeastTurn, share.Turn);   // 150 ms owed: the least turn covers it
        share.Replied(Ms(250));
        share.Read(Ms(600), 2);
        Assert.Equal(Ms(600), share.Turn);                // and they owe nothing back for having had more
        Assert.Equal(Ms(700), share.Turns);
    }

    [Theory]
    [InlineData(5.0)]
    [InlineData(6.3)]
    [InlineData(9.1)]
    [InlineData(14.75)]
    public void A_client_that_leaves_ends_the_reading_within_a_slice_or_a_step_of_the_turn(double at)
    {
        // The batch looks before each slice and before each step of a turn (3.7 s long here), as this clock does.
        var run = new Beside(new ReplyShare(0.9), SlowRows, SlowStep, chunk: 4096);
        int tokens = -1;
        run.Read(55_000, cancelled: r =>
        {
            bool gone = r.Clock.TotalSeconds >= at;
            tokens = gone && tokens < 0 ? r.Tokens : tokens;
            return gone;
        });
        Assert.True(run.Left > 0);
        Assert.Equal(tokens, run.Tokens);   // no step after it was seen
        Assert.InRange(run.Clock.TotalSeconds - at, 0, 1024 / SlowRows + 1e-6);   // a short slice at most, not a turn
    }

    [Fact]
    public void Several_replies_share_the_turns_and_a_fast_device_reads_as_before()
    {
        // An RTX 5090-class device: 10,000 prompt tokens a second, chunks of 1,024: slices stay whole (0.41 s each) and
        // the turn after each is as long as the slice instead of 250 ms.
        var run = new Beside(new ReplyShare(), 10_000, 6, chunk: 1024);
        run.Read(70_000, replies: 3);
        Assert.All(run.Rows.SkipLast(1), n => Assert.Equal(4096, n));
        Assert.InRange(run.Share, 0.45, 0.52);
        Assert.Equal(0, run.Left);
    }
}
