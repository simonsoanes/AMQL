using System.Diagnostics;
using Amql.Inference.Scheduling;
using Xunit;

namespace Amql.Tests;

public class GpuGovernorTests
{
    private const long GiB = 1L << 30;

    private double _clock;
    private long _free = 20 * GiB;

    private GpuGovernor Governor(GpuGovernorOptions? options = null) =>
        new(() => _clock) { Options = options ?? new() { ShareWithReplies = true }, Memory = () => (_free, 2 * GiB) };

    [Fact]
    public void Idle_gives_batch_work_the_whole_device()
    {
        var turn = Governor().Next();
        Assert.Equal((GpuCondition.Idle, 1.0, false), (turn.Condition, turn.Share, turn.ReleaseMemory));
    }

    [Fact]
    public void A_long_prompt_stops_batch_work_until_it_is_read()
    {
        var g = Governor();
        using var request = g.Open(GpuWork.Interactive, promptTokens: 50_000);
        Assert.Equal(GpuCondition.LongPrompt, g.Next().Condition);
        Assert.True(g.Next().Paused);
        request.Reading(1000);
        Assert.False(g.Next().Paused);
        request.Answers();
        Assert.Equal(GpuCondition.Light, g.Next().Condition);
        request.Dispose();
        Assert.Equal(GpuCondition.Idle, g.Next().Condition);
    }

    [Fact]
    public void A_request_waiting_for_its_first_token_makes_the_units_small()
    {
        var g = Governor();
        using var request = g.Open(GpuWork.Interactive, promptTokens: 100);
        var waiting = g.Next();
        request.Answers();
        var answering = g.Next();
        Assert.Equal(GpuCondition.LatencySensitive, waiting.Condition);
        Assert.True(waiting.Unit < answering.Unit);
        Assert.InRange(answering.Share, 0.001, 0.5);
    }

    [Fact]
    public void Speech_stops_batch_work_and_for_the_gap_before_its_next_piece()
    {
        var g = Governor();
        g.Open(GpuWork.Speech).Dispose();
        _clock += 0.2;
        Assert.Equal(GpuCondition.Speech, g.Next().Condition);
        _clock += 0.2;
        Assert.Equal(GpuCondition.Idle, g.Next().Condition);
    }

    [Fact]
    public void Memory_the_open_requests_will_still_take_counts_as_used()
    {
        var g = Governor();
        Assert.True(g.Fits(17 * GiB));
        using var request = g.Open(GpuWork.Interactive, 10, memory: 5 * GiB);
        Assert.False(g.Fits(17 * GiB));
        Assert.True(g.Fits(13 * GiB));
        request.Needs(19 * GiB);
        var turn = g.Next();
        Assert.Equal(GpuCondition.MemoryPressure, turn.Condition);
        Assert.True(turn.Paused && turn.ReleaseMemory);
        // Not until there is clear room again: 100 MiB over is not.
        request.Needs(18 * GiB - (100L << 20));
        Assert.True(g.Next().Paused);
        request.Needs(1 * GiB);
        Assert.False(g.Next().Paused);
    }

    [Fact]
    public void An_idle_device_filled_by_kept_conversations_is_not_memory_pressure()
    {
        var g = Governor();
        _free = GiB;
        Assert.Equal(GpuCondition.Idle, g.Next().Condition);
    }

    [Fact]
    public void A_publication_sets_its_memory_aside_and_stops_batch_work()
    {
        var g = Governor();
        var hold = g.Hold(GpuHold.Publication, 10 * GiB);
        Assert.Equal(GpuCondition.Publishing, g.Next().Condition);
        Assert.Equal(10 * GiB, g.PublicationBytes);
        Assert.False(g.Fits(9 * GiB));
        hold.Dispose();
        hold.Dispose();
        Assert.Equal(0, g.PublicationBytes);
        Assert.Equal(GpuCondition.Idle, g.Next().Condition);
    }

    [Fact]
    public void The_share_falls_when_tokens_slow_down_beside_batch_work_and_recovers()
    {
        var g = Governor();
        using var request = g.Open(GpuWork.Interactive, 10);
        request.Answers();
        void Tokens(int n, double each, bool beside)
        {
            for (int i = 0; i < n; i++)
            {
                using var batch = beside ? g.BatchRunning() : null;
                _clock += each;
                g.Generated(1, 1, each);
            }
            _clock += 1;
        }
        Tokens(50, 0.010, beside: false);
        double before = g.Next().Share;
        Tokens(100, 0.020, beside: true);
        var slow = g.Next();
        Assert.True(slow.Share < before / 2, $"{before} -> {slow.Share}");
        Assert.Equal(GpuCondition.LatencySensitive, slow.Condition);
        Tokens(1000, 0.0105, beside: true);
        var well = g.Next();
        Assert.True(well.Share > before, $"{before} -> {well.Share}");
        Assert.InRange(well.Share, 0, g.Options.MaxShare);
        Assert.Equal(GpuCondition.Light, well.Condition);
    }

    [Fact]
    public void More_replies_at_once_are_not_taken_for_a_slowdown()
    {
        var g = Governor();
        using var request = g.Open(GpuWork.Interactive, 10);
        request.Answers();
        for (int i = 0; i < 100; i++)
        {
            _clock += 0.01;
            g.Generated(1, 1, 0.01);
        }
        for (int i = 0; i < 100; i++)
        {
            _clock += 0.03;
            g.Generated(8, 1, 0.03);
        }
        Assert.Equal(GpuCondition.Light, g.Next().Condition);
    }

    [Fact]
    public void A_late_first_token_cuts_the_share_when_a_target_is_set()
    {
        var g = Governor(new() { ShareWithReplies = true, FirstTokenTargetMs = 200 });
        using var request = g.Open(GpuWork.Interactive, 10);
        _clock += 1;
        request.Answers();
        Assert.Equal(GpuCondition.LatencySensitive, g.Next().Condition);
    }

    [Fact]
    public void By_default_batch_work_waits_for_every_request_until_the_last_ends()
    {
        var g = Governor(new());
        using var first = g.Open(GpuWork.Interactive, 10);
        Assert.Equal((GpuCondition.Replies, true), (g.Next().Condition, g.Next().Paused));
        first.Answers();
        Assert.Equal(GpuCondition.Replies, g.Next().Condition);
        var second = g.Open(GpuWork.Interactive, 10);
        first.Dispose();
        Assert.True(g.Next().Paused);
        second.Dispose();
        Assert.Equal((GpuCondition.Idle, 1.0), (g.Next().Condition, g.Next().Share));
        using var publishing = g.Hold(GpuHold.Publication, 1);
        Assert.Equal(GpuCondition.Publishing, g.Next().Condition);   // what frees memory still comes first
    }

    [Fact]
    public async Task Waiting_work_waits_past_the_pause_limit_and_goes_on_at_once_when_the_last_request_ends()
    {
        var g = new GpuGovernor { Options = new() { MaxPauseSeconds = 0.05 } };
        var request = g.Open(GpuWork.Interactive, promptTokens: 100);
        request.Answers();
        var longPrompt = g.Open(GpuWork.Interactive, promptTokens: 100_000);   // no unit leaks through for it either
        var resumed = new TaskCompletionSource<double>();
        var work = Task.Run(() =>
        {
            // Looks again only every 5 s by itself: going on sooner is the request's end waking it.
            using var pacer = new GpuPacer(g) { PollSeconds = 5 };
            pacer.Point(() => { });
            resumed.SetResult(Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency);
        });
        await Task.Delay(400);
        longPrompt.Dispose();
        Assert.Equal(GpuCondition.Replies, g.Next().Condition);
        await Task.Delay(300);
        Assert.False(resumed.Task.IsCompleted, "batch work ran while a request was open");
        double ended = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;
        request.Dispose();
        double at = await resumed.Task.WaitAsync(TimeSpan.FromSeconds(10));
        await work;
        Assert.InRange(at - ended, 0, 1.0);   // woken by the request's end: a poll would take 5 s
    }

    // ── pacing, in real time ──────────────────────────────────────────────────────────────────────────────

    [Fact]
    public void Idle_work_drains_about_once_a_unit_not_at_every_point()
    {
        var g = new GpuGovernor { Options = new() { IdleUnitMs = 50 } };
        using var pacer = new GpuPacer(g);
        double queued = 0;
        for (int i = 0; i < 4000; i++)
        {
            queued += 0.1;   // a tenth of a millisecond of device time, queued at no cost to the host
            pacer.Point(() =>
            {
                Spin(queued);
                queued = 0;
            });
        }
        Assert.InRange(pacer.Drains, 5, 80);
    }

    [Fact]
    public async Task Paused_work_stops_at_its_next_point_and_goes_on_when_the_request_ends()
    {
        var g = new GpuGovernor { Options = new() { MaxPauseSeconds = 0 } };
        using var stop = new CancellationTokenSource();
        long points = 0;
        var work = Task.Run(() =>
        {
            using var pacer = new GpuPacer(g, stop.Token);
            while (!stop.IsCancellationRequested)
            {
                Spin(0.2);
                pacer.Point(() => { });
                Interlocked.Increment(ref points);
            }
        });
        await Until(() => Interlocked.Read(ref points) > 20);
        var request = g.Open(GpuWork.Interactive, promptTokens: 100_000);
        await Task.Delay(100);
        long held = Interlocked.Read(ref points);
        await Task.Delay(200);
        Assert.Equal(held, Interlocked.Read(ref points));
        request.Dispose();
        await Until(() => Interlocked.Read(ref points) > held + 20);
        g.Open(GpuWork.Speech);
        stop.Cancel();   // a pause asked for reaches work that is waiting
        await work.WaitAsync(TimeSpan.FromSeconds(10));
    }

    [Fact]
    public void Long_prompts_without_end_still_leave_a_unit_now_and_then_but_memory_pressure_does_not()
    {
        var g = new GpuGovernor { Options = new() { ShareWithReplies = true, MaxPauseSeconds = 0.1 } };
        using var request = g.Open(GpuWork.Interactive, promptTokens: 100_000);
        using var pacer = new GpuPacer(g);
        pacer.Point(() => { });
        Assert.InRange(pacer.WaitedSeconds, 0.09, 5);

        using var publishing = g.Hold(GpuHold.Publication, 1);
        using var stop = new CancellationTokenSource(300);
        int released = 0;
        using var second = new GpuPacer(g, stop.Token) { ReleaseMemory = () => released++ };
        second.Point(() => { });
        Assert.InRange(second.WaitedSeconds, 0.25, 10);
        Assert.Equal(1, released);
    }

    private static void Spin(double milliseconds)
    {
        var clock = Stopwatch.StartNew();
        while (clock.Elapsed.TotalMilliseconds < milliseconds)
        {
            Thread.SpinWait(20);
        }
    }

    private static async Task Until(Func<bool> done)
    {
        for (int i = 0; i < 1000 && !done(); i++)
        {
            await Task.Delay(10);
        }
        Assert.True(done());
    }
}
