using Amql.Server;

namespace Amql.Tests;

public class AdapterCohortTests
{
    [Fact]
    public void ControlIsStableForTheSessionAndPrefix()
    {
        bool[] Sample(string prefix) => Enumerable.Range(0, 10000)
            .Select(i => DynamicAdapterHost.IsControl(0.05, prefix, $"session-{i}")).ToArray();
        var cohort = Sample("one");
        Assert.Equal(cohort, Sample("one"));
        Assert.NotEqual(cohort, Sample("two"));
        Assert.InRange(cohort.Count(x => x), 400, 600);
        for (int i = 0; i < 100; i++)
        {
            Assert.Equal(cohort[i], DynamicAdapterHost.IsControl(0.05, "one", $" session-{i} "));
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData(" ")]
    [InlineData("conversation")]
    public void RespectsDisabledAndAllControlModes(string? session)
    {
        Assert.False(DynamicAdapterHost.IsControl(0, "prefix", session));
        Assert.True(DynamicAdapterHost.IsControl(1, "prefix", session));
    }
}
