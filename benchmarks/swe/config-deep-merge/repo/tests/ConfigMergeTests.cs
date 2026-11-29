using Xunit;

namespace Configuration.Tests;

public class ConfigMergeTests
{
    [Fact]
    public void OverridesTopLevel()
    {
        var merged = ConfigMerge.Merge(new() { ["a"] = 1, ["b"] = 2 }, new() { ["b"] = 3, ["c"] = 4 });
        Assert.Equal(1, merged["a"]);
        Assert.Equal(3, merged["b"]);
        Assert.Equal(4, merged["c"]);
    }

    [Fact]
    public void LeavesBaseAlone()
    {
        var baseConfig = new Dictionary<string, object?> { ["a"] = 1 };
        ConfigMerge.Merge(baseConfig, new() { ["a"] = 2 });
        Assert.Equal(1, baseConfig["a"]);
    }
}
