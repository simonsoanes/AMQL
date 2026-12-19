using System.Diagnostics;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;

namespace Amql.Tests;

public class CopyIndexReuseTests(Xunit.Abstractions.ITestOutputHelper output)
{
    [Fact]
    public void RewindDropsOldReplyAndPreservesDraftChoices()
    {
        int[] old = [1, 2, 3, 4, -1, 1, 2, 3, 5, 1, 2, 3, 9, 10];
        int[] prompt = [.. old[..9], 1, 2, 3, 7];
        int[] generated = [1, 2, 3, 999];
        var previous = new CopyDraftIndex(3, old);
        var trace = new RequestTrace(1, "POST", "/v1/chat/completions");
        var got = BatchScheduler.ContinueContext(previous, 3, prompt, 9, generated, trace);
        Assert.Same(previous, got);
        var expected = new CopyDraftIndex(3, [.. prompt, .. generated[..^1]]);
        Assert.Equal(expected.Tokens, got.Tokens);
        Assert.Equal(expected.Find(7, 3).SelectMany(m => m.Continuation), got.Find(7, 3).SelectMany(m => m.Continuation));
        var metrics = new JsonObject();
        trace.AddWorkMetrics(metrics);
        Assert.Equal(9, metrics["copy_index_reused_tokens"]!.GetValue<int>());
        Assert.Equal(7, metrics["copy_index_added_tokens"]!.GetValue<int>());
        Assert.NotSame(previous, BatchScheduler.ContinueContext(previous, 2, prompt, 9, [], null));
        Assert.NotSame(previous, BatchScheduler.ContinueContext(previous, 3, prompt, 0, [], null));
    }

    [Theory]
    [InlineData(4096)]
    [InlineData(32768)]
    [InlineData(100000)]
    public void CompareRebuildingAndExtendingAt99PercentReuse(int size)
    {
        var random = new Random(72);
        var prompt = Enumerable.Range(0, size).Select(_ => random.Next(32000)).ToArray();
        int mark = size * 99 / 100;
        var saved = new CopyDraftIndex(8, prompt);
        long[] cold = new long[15], warm = new long[15];
        long coldBytes = 0, warmBytes = 0;
        for (int i = -2; i < cold.Length; i++)
        {
            prompt[mark] = i + 100;
            long before = GC.GetAllocatedBytesForCurrentThread();
            long t = Stopwatch.GetTimestamp();
            var fresh = BatchScheduler.ContinueContext(null, 8, prompt, 0, [], null);
            long split = Stopwatch.GetTimestamp();
            long mid = GC.GetAllocatedBytesForCurrentThread();
            var reused = BatchScheduler.ContinueContext(saved, 8, prompt, mark, [], null);
            long end = Stopwatch.GetTimestamp();
            if (i >= 0)
            {
                cold[i] = split - t;
                warm[i] = end - split;
                coldBytes += mid - before;
                warmBytes += GC.GetAllocatedBytesForCurrentThread() - mid;
            }
            Assert.True(fresh.Tokens.SequenceEqual(reused.Tokens));
        }
        Array.Sort(cold);
        Array.Sort(warm);
        double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
        output.WriteLine($"{size} tokens: rebuild {Ms(cold[7]):F3} ms {coldBytes/15} bytes, reuse {Ms(warm[7]):F3} ms {warmBytes/15} bytes");
    }
}
