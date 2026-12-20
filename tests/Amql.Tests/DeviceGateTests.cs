using Amql.Inference.Distributed;

namespace Amql.Tests;

public class DeviceGateTests
{
    /// <summary>A scheduler that takes the gate again straight after giving it up (slices of a long
    /// prompt) lets an urgent waiter (speech) in at the next turn, not after it has finished.</summary>
    [Fact]
    public async Task An_Urgent_Waiter_Goes_Ahead_Of_A_Loop_That_Retakes_The_Gate()
    {
        var gate = new TpDeviceGate(new SemaphoreSlim(1, 1));
        int turns = 0, turnsBeforeUrgent = -1;
        var looping = new ManualResetEventSlim();
        using var stop = new CancellationTokenSource();
        var loop = Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                gate.Run(() =>
                {
                    looping.Set();
                    Thread.Sleep(20);   // one slice of device work
                    return Interlocked.Increment(ref turns);
                });
            }
        });
        looping.Wait();
        int before = Volatile.Read(ref turns);
        await gate.EnterUrgentAsync(CancellationToken.None);
        turnsBeforeUrgent = Volatile.Read(ref turns) - before;
        Assert.True(gate.UrgentWithin(1));
        gate.ExitUrgent();
        stop.Cancel();
        await loop;
        Assert.InRange(turnsBeforeUrgent, 0, 2);   // the slice running when it asked, and no more
    }

    [Fact]
    public async Task Urgent_Work_Counts_While_It_Holds_The_Lock_And_Briefly_After()
    {
        var gate = new TpDeviceGate(new SemaphoreSlim(1, 1));
        await gate.EnterUrgentAsync(CancellationToken.None);
        Thread.Sleep(150);
        Assert.True(gate.UrgentWithin(0.05));   // held for longer than the window: still urgent while held
        gate.ExitUrgent();
        Assert.True(gate.UrgentWithin(0.3));    // just given back: the next piece may follow
        Thread.Sleep(100);
        Assert.False(gate.UrgentWithin(0.05));  // the window counts from the release
        Assert.Equal(1, gate.Semaphore.CurrentCount);
    }

    [Fact]
    public void Without_Urgent_Work_Nothing_Is_Urgent()
    {
        var gate = new TpDeviceGate(new SemaphoreSlim(1, 1));
        Assert.False(gate.UrgentWithin(5));
        gate.Run(() => 0);
        Assert.False(gate.UrgentWithin(5));
    }
}
