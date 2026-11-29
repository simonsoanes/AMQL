using Xunit;

namespace Configuration.Tests;

public class ConfigMergeIssueTests
{
    private static Dictionary<string, object?> Section(params (string Key, object? Value)[] entries) =>
        entries.ToDictionary(e => e.Key, e => e.Value);

    [Fact]
    public void MergesNested()
    {
        var merged = ConfigMerge.Merge(
            Section(("db", Section(("host", "a"), ("port", 1), ("pool", Section(("min", 1), ("max", 5)))))),
            Section(("db", Section(("port", 2), ("pool", Section(("max", 9)))))));
        var db = (Dictionary<string, object?>)merged["db"]!;
        Assert.Equal("a", db["host"]);
        Assert.Equal(2, db["port"]);
        var pool = (Dictionary<string, object?>)db["pool"]!;
        Assert.Equal(1, pool["min"]);
        Assert.Equal(9, pool["max"]);
    }

    [Fact]
    public void NullDeletes()
    {
        var merged = ConfigMerge.Merge(Section(("a", 1), ("s", Section(("x", 1), ("y", 2)))), Section(("a", null), ("s", Section(("y", null)))));
        Assert.False(merged.ContainsKey("a"));
        var s = (Dictionary<string, object?>)merged["s"]!;
        Assert.True(s.ContainsKey("x"));
        Assert.False(s.ContainsKey("y"));
    }

    [Fact]
    public void ListsReplaced()
    {
        var merged = ConfigMerge.Merge(Section(("l", new List<int> { 1, 2 })), Section(("l", new List<int> { 3 })));
        Assert.Equal(new List<int> { 3 }, (List<int>)merged["l"]!);
    }

    [Fact]
    public void NoSharedSections()
    {
        var inner = Section(("x", 1));
        var baseConfig = Section(("s", inner));
        var merged = ConfigMerge.Merge(baseConfig, Section());
        ((Dictionary<string, object?>)merged["s"]!)["x"] = 99;
        Assert.Equal(1, inner["x"]);
        var overlayInner = Section(("z", 1));
        var merged2 = ConfigMerge.Merge(Section(), Section(("t", overlayInner)));
        ((Dictionary<string, object?>)merged2["t"]!)["z"] = 5;
        Assert.Equal(1, overlayInner["z"]);
    }

    [Fact]
    public void BaseSectionsUnchanged()
    {
        var inner = Section(("x", 1));
        ConfigMerge.Merge(Section(("s", inner)), Section(("s", Section(("x", 2), ("y", 3)))));
        Assert.Equal(1, inner["x"]);
        Assert.False(inner.ContainsKey("y"));
    }
}
