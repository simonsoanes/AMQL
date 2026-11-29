using Xunit;

namespace Caching.Tests;

public class LruCacheIssueTests
{
    [Fact]
    public void ReadRefreshesRecency()
    {
        var cache = new LruCache<string, int>(2);
        cache.Put("a", 1);
        cache.Put("b", 2);
        Assert.True(cache.TryGet("a", out _));
        cache.Put("c", 3);
        Assert.True(cache.TryGet("a", out _));
        Assert.False(cache.TryGet("b", out _));
    }

    [Fact]
    public void UpdateDoesNotEvict()
    {
        var cache = new LruCache<string, int>(2);
        cache.Put("a", 1);
        cache.Put("b", 2);
        cache.Put("b", 20);
        Assert.Equal(2, cache.Count);
        Assert.True(cache.TryGet("a", out int a));
        Assert.Equal(1, a);
        Assert.True(cache.TryGet("b", out int b));
        Assert.Equal(20, b);
    }

    [Fact]
    public void KeysAreUnique()
    {
        var cache = new LruCache<string, int>(3);
        cache.Put("a", 1);
        cache.Put("b", 2);
        cache.Put("a", 3);
        Assert.Equal(["a", "b"], cache.KeysByRecency.ToList());
    }
}
