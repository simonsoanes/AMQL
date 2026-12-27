using Amql.Server;
using Xunit;

namespace Amql.Tests;

/// <summary>Requests that wait for a model's turn are done together, in order, and leave cleanly.</summary>
public sealed class SharedTurnsTests
{
    private static readonly TimeSpan Soon = TimeSpan.FromSeconds(20);

    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly List<int[]> _turns = [];

    private SharedTurns<int> Make(int most = 8, Action<IReadOnlyList<int>>? work = null) => new(
        _gate.WaitAsync, () => _gate.Release(), items =>
        {
            Assert.Equal(0, _gate.CurrentCount);
            _turns.Add(items.ToArray());
            work?.Invoke(items);
        }, size => size, most);

    [Fact]
    public async Task Whatever_Waits_Goes_Together_Up_To_The_Limit()
    {
        await _gate.WaitAsync();
        var turns = Make();
        var all = new[] { 1, 3, 4, 2, 20, 1 }.Select(n => turns.Run(n, default)).ToArray();
        _gate.Release();
        await Task.WhenAll(all).WaitAsync(Soon);
        Assert.Equal(new int[][] { [1, 3, 4], [2], [20], [1] }, _turns);
        await turns.Run(5, default).WaitAsync(Soon);   // and starts again after it ran dry
        Assert.Equal(new[] { 5 }, _turns[^1]);
        Assert.Equal(1, _gate.CurrentCount);
    }

    [Fact]
    public async Task One_That_Leaves_While_It_Waits_Is_Not_Done()
    {
        await _gate.WaitAsync();
        var turns = Make();
        using var leaves = new CancellationTokenSource();
        var gone = turns.Run(1, leaves.Token);
        leaves.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => gone.WaitAsync(Soon));
        var stays = turns.Run(2, default);
        _gate.Release();
        await stays.WaitAsync(Soon);
        Assert.Equal(new[] { 2 }, Assert.Single(_turns));
        Assert.Equal(1, _gate.CurrentCount);
    }

    [Fact]
    public async Task Work_That_Has_Begun_Is_Waited_For()
    {
        using var begun = new ManualResetEventSlim();
        using var end = new ManualResetEventSlim();
        var turns = Make(work: _ =>
        {
            begun.Set();
            end.Wait(Soon);
        });
        using var leaves = new CancellationTokenSource();
        var run = turns.Run(1, leaves.Token);
        Assert.True(begun.Wait(Soon));
        leaves.Cancel();
        await Task.Delay(50);
        Assert.False(run.IsCompleted);
        end.Set();
        await run.WaitAsync(Soon);
    }

    [Fact]
    public async Task A_Failure_Reaches_Its_Turn_And_No_Other()
    {
        await _gate.WaitAsync();
        var turns = Make(most: 2, work: items =>
        {
            if (items.Contains(2))
            {
                throw new InvalidOperationException("bad");
            }
        });
        var bad = turns.Run(2, default);
        var good = turns.Run(1, default);
        _gate.Release();
        await Assert.ThrowsAsync<InvalidOperationException>(() => bad.WaitAsync(Soon));
        await good.WaitAsync(Soon);
        Assert.Equal(1, _gate.CurrentCount);
    }

    [Fact]
    public async Task A_Turn_That_Cannot_Be_Had_Fails_All_That_Wait()
    {
        var turns = new SharedTurns<int>(_ => throw new ObjectDisposedException("gate"), () => { }, _ => { }, n => n, 8);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => turns.Run(1, default).WaitAsync(Soon));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => turns.Run(1, default).WaitAsync(Soon));
    }
}
