using Amql.Inference;
using Amql.Inference.Distributed;

namespace Amql.Tests;

public class PromptProcessingTests
{
    [Theory]
    [InlineData(64, 6, 4096)]
    [InlineData(128, 5, 1024)]
    [InlineData(32, 8, 1024)]
    public void AutomaticPromptCapacityUsesMemoryBudget(int total, int free, int expected)
        => Assert.Equal(expected, GpuEngine.AutomaticMoeRows((long)total << 30, (long)free << 30));

    [Fact]
    public void TunerIgnoresWarmupAndOutliersAndStops()
    {
        var tuner = new PromptChunkTuner(4096);
        Assert.False(tuner.Sampling(100, false));
        Assert.False(tuner.Sampling(4096, true));
        var counts = new Dictionary<int, int>();
        while (tuner.Sampling(4096, false))
        {
            int n = tuner.Rows;
            counts[n] = counts.GetValueOrDefault(n) + 1;
            tuner.Observe(n == 2048 ? counts[n] is 1 or 3 ? 1000 : 10 : n == 1024 ? 10 : 20);
        }
        Assert.Equal(3, counts.Count);
        Assert.Equal(8, counts[2048]);
        Assert.Equal(4, counts[1024]);
        Assert.Equal(2048, tuner.Rows);
    }

    [Theory]
    [InlineData(99, 8, 1024)]
    [InlineData(94, 8, 512)]
    [InlineData(120, 4, 1024)]
    public void RequiresMeaningfulGainAndStopsEarlyForLosses(int cost, int trials, int winner)
    {
        var tuner = new PromptChunkTuner(1024);
        for (int i = 0; i < trials; i++)
        {
            Assert.True(tuner.Sampling(4096, false));
            tuner.Observe(tuner.Rows == 1024 ? 100 : cost);
        }
        Assert.False(tuner.Sampling(4096, false));
        Assert.Equal(winner, tuner.Rows);
    }

    [Fact]
    public void DenseTuningOnlyChangesMeasuredSlicesUntilItSettles()
    {
        var tuner = new PromptChunkTuner(512);
        tuner.Observe(10);
        Assert.Equal(256, tuner.Choose(4096, false));
        Assert.Equal(512, tuner.Choose(4096, true));
        Assert.Equal(512, tuner.Choose(3000, false));
        while (tuner.Sampling(4096, false))
        {
            tuner.Observe(tuner.Rows);
        }
        Assert.Equal(128, tuner.Choose(3000, true));
    }

    [Fact]
    public void PackedRowsIncludeBothScalesAndOnlyApplyToPrefill()
    {
        var call = new TpCall(TpCallKind.Prefill, [3], 17, TpCall.Packed | TpCall.SkipHead);
        Span<byte> buffer = stackalloc byte[64];
        TpWire.EncodeCall(buffer, call, false);
        var decoded = TpWire.DecodeCall(buffer, out _);
        Assert.True(decoded.PackedRows);
        Assert.Equal(call.B, decoded.B);
        Assert.False((call with { Kind = TpCallKind.Verify }).PackedRows);
        Assert.Equal(17L * (2560 + 320 + 4), TpWire.RowBytes(17, 5120, true));
        Assert.Equal(17L * 5120 * 4, TpWire.RowBytes(17, 5120, false));
    }
}
