using Amql.Server;
using Amql.Train.Block;
using Xunit;

namespace Amql.Tests;

public sealed class OnlineDrafterRunTests
{
    private static BlockRunProgress At(int step) => new(step, 3, 300, 12, 0, 0, new() { ["online"] = 300 }, 9.5, false) { Records = 4 };

    [Fact]
    public void A_Resume_Goes_On_When_The_State_And_Its_Progress_Agree()
    {
        var logged = new List<string>();
        var saved = At(5);
        Assert.Same(saved, OnlineDrafterRun.Reconcile(saved, 5, logged.Add));
        Assert.Null(OnlineDrafterRun.Reconcile(null, 0, logged.Add));
        Assert.Empty(logged);
    }

    [Fact]
    public void A_State_Saved_Ahead_Of_Its_Progress_Resumes_With_The_Older_Counts()
    {
        // Stopped between the state's write and the progress's: the state is ahead.
        var logged = new List<string>();
        var saved = At(5);
        Assert.Same(saved, OnlineDrafterRun.Reconcile(saved, 7, logged.Add));
        // Stopped after the first state's write, before any progress was written.
        Assert.Null(OnlineDrafterRun.Reconcile(null, 2, logged.Add));
        Assert.Equal(2, logged.Count);
        Assert.Contains("step 7", logged[0]);
    }

    [Fact]
    public void Progress_Ahead_Of_The_State_Is_Refused()
    {
        Assert.Throws<InvalidDataException>(() => OnlineDrafterRun.Reconcile(At(5), 3, _ => { }));
        Assert.Throws<InvalidDataException>(() => OnlineDrafterRun.Reconcile(At(5), 0, _ => { }));
    }
}
