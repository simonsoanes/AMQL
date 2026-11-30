using Amql.Inference;
using Xunit;

namespace Amql.Tests;

/// <summary>The estimate of what drafting gives: tokens a unit of time against plain decode.</summary>
public class DraftPaceSpeedTests
{
    [Fact]
    public void A_draft_that_never_holds_costs_its_making_and_its_check()
    {
        Assert.Equal(1 / (1 + 0.25 + 0.1), DraftPace.Speed(cost: 0.25, rowCost: 0.1, sure: 1, right: 0, most: 1), 6);
    }

    [Fact]
    public void A_free_draft_that_always_holds_doubles_the_tokens()
    {
        Assert.Equal(2.0, DraftPace.Speed(cost: 0, rowCost: 0, sure: 1, right: 1, most: 1), 6);
    }

    [Fact]
    public void A_draft_that_is_not_sure_is_made_and_not_checked()
    {
        Assert.Equal(1 / (1 + 0.25), DraftPace.Speed(cost: 0.25, rowCost: 0.1, sure: 0, right: 1, most: 3), 6);
    }

    [Fact]
    public void Later_drafts_are_made_only_after_sure_ones_and_kept_only_after_right_ones()
    {
        // Two drafts, each sure half the time and then right: the second is made half the time.
        double tokens = 1 + 0.5 + 0.25, time = 1 + (0.1 + 0.5 * 0.2) + 0.5 * (0.1 + 0.5 * 0.2);
        Assert.Equal(tokens / time, DraftPace.Speed(cost: 0.1, rowCost: 0.2, sure: 0.5, right: 1, most: 2), 6);
    }
}
