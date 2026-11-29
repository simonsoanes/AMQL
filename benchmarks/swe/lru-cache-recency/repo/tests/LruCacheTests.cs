using Xunit;

namespace Caching.Tests;

public class LruCacheTests
{
    [Fact]
    public void StoresAndReads()
    {
        var cache = new LruCache<string, int>(2);
        cache.Put("a", 1);
        Assert.True(cache.TryGet("a", out int value));
        Assert.Equal(1, value);
        Assert.False(cache.TryGet("b", out _));
    }

    [Fact]
    public void EvictsOldestWrite()
    {
        var cache = new LruCache<string, int>(2);
        cache.Put("a", 1);
        cache.Put("b", 2);
        cache.Put("c", 3);
        Assert.False(cache.TryGet("a", out _));
        Assert.Equal(2, cache.Count);
    }

    [Fact]
    public void RejectsZeroCapacity() => Assert.Throws<ArgumentOutOfRangeException>(() => new LruCache<int, int>(0));
}
