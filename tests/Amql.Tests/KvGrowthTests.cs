using Amql.Inference;
using Xunit;

namespace Amql.Tests;

public class KvGrowthTests
{
    [Theory]
    [InlineData(0, 1, 1024)]
    [InlineData(1024, 1025, 2048)]
    [InlineData(65536, 65537, 131072)]
    [InlineData(4096, 100_000, 131072)]
    [InlineData(131072, 131073, 147456)]
    [InlineData(131072, 140_000, 147456)]
    [InlineData(147456, 147457, 163840)]
    [InlineData(1024, 300_000, 311296)]
    [InlineData(262144, 262144, 262144)]
    public void A_cache_doubles_to_128K_rows_then_grows_16K_at_a_time(int current, int needed, int expected)
    {
        Assert.Equal(expected, GpuEngine.GrownCapacity(current, needed));
    }

    [Fact]
    public void A_long_cache_never_holds_more_than_16K_rows_it_was_not_asked_for()
    {
        int capacity = 1024;
        for (int needed = 1; needed < 1_100_000; needed += 4999)
        {
            capacity = GpuEngine.GrownCapacity(capacity, needed);
            Assert.True(capacity >= needed);
            if (needed > 131072)
            {
                Assert.True(capacity - needed < 16384, $"{capacity} rows for {needed}");
            }
        }
    }
}
