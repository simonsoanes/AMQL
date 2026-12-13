using Gpu;
using Xunit;
using static Gpu.Device;

namespace Gpu.Tests;

/// <summary>The worked examples of docs/DEVICE.md.</summary>
public class DeviceTests
{
    /// <summary>The cost of one block of 32 threads and one phase, without the launch and the phase.</summary>
    private static long Warp(Device dev, Action<ThreadCtx> kernel, int sharedWords = 0)
    {
        long before = dev.Cost;
        dev.Launch(1, 32, sharedWords, 1, kernel);
        return dev.Cost - before - LaunchCost - PhaseCost;
    }

    [Fact]
    public void LaunchAndPhases()
    {
        var dev = new Device();
        dev.Launch(1, 1, 0, 1, t => { });
        Assert.Equal(304L, dev.Cost);
        dev.Launch(1, 1, 0, 2, t => { });
        Assert.Equal(304L + 308L, dev.Cost);
        Assert.Equal(2, dev.Launches);
    }

    [Fact]
    public void Processors()
    {
        var dev = new Device();
        var buf = dev.Alloc(64);
        dev.Launch(5, 1, 0, 1, t => F32.Load(t, buf, 0));
        Assert.Equal(324L, dev.Cost);

        var one = new Device();
        var b = one.Alloc(64);
        one.Launch(1, 1, 0, 1, t => { for (int i = 0; i < 5; i++) F32.Load(t, b, 0); });
        Assert.Equal(344L, one.Cost);
    }

    [Fact]
    public void GlobalSegments()
    {
        var dev = new Device();
        var buf = dev.Alloc(1024);
        var other = dev.Alloc(1024);
        Assert.Equal(8L, Warp(dev, t => F32.Load(t, buf, t.Index)));
        Assert.Equal(8L, Warp(dev, t => F32.Load(t, buf, 5)));
        Assert.Equal(16L, Warp(dev, t => F32.Load(t, buf, 16 + t.Index)));
        Assert.Equal(256L, Warp(dev, t => F32.Load(t, buf, t.Index * 32)));
        Assert.Equal(8L, Warp(dev, t => { if (t.Index == 0) F32.Load(t, buf, 0); }));
        Assert.Equal(16L, Warp(dev, t => F32.Load(t, t.Index % 2 == 0 ? buf : other, t.Index)));
        Assert.Equal(8L, Warp(dev, t => F32.Store(t, buf, t.Index, 1f)));
    }

    [Fact]
    public void StepsAndGroups()
    {
        var dev = new Device();
        var buf = dev.Alloc(64);
        // Half the warp one step late: two groups.
        Assert.Equal(16L, Warp(dev, t =>
        {
            if (t.Index >= 16) t.Idle();
            F32.Load(t, buf, t.Index);
        }));
        // A load and a store in the same step are two groups.
        Assert.Equal(16L, Warp(dev, t =>
        {
            if (t.Index < 16) F32.Load(t, buf, t.Index);
            else F32.Store(t, buf, t.Index, 0f);
        }));
        // Idle steps keep the lanes together: one group again.
        Assert.Equal(8L, Warp(dev, t =>
        {
            t.Idle();
            F32.Load(t, buf, t.Index);
        }));
    }

    [Fact]
    public void SharedBanks()
    {
        var dev = new Device();
        Assert.Equal(1L, Warp(dev, t => F32.StoreShared(t, t.Index, 1f), 2048));
        Assert.Equal(1L, Warp(dev, t => F32.StoreShared(t, t.Index * 33, 1f), 2048));
        Assert.Equal(2L, Warp(dev, t => F32.StoreShared(t, t.Index * 2, 1f), 2048));
        Assert.Equal(32L, Warp(dev, t => F32.StoreShared(t, t.Index * 32, 1f), 2048));
        Assert.Equal(1L, Warp(dev, t => F32.LoadShared(t, 7), 2048));
        Assert.Equal(1L, Warp(dev, t => { if (t.Index == 3) F32.LoadShared(t, 3); }, 2048));
    }

    [Fact]
    public void Branches()
    {
        var dev = new Device();
        var buf = dev.Upload(new float[32]);
        // Every lane gets the same answer.
        Assert.Equal(8L + 1L, Warp(dev, t => Mask.Branch(t, F32.Load(t, buf, t.Index) < 1f)));
        // A constant mask per lane: the lanes disagree.
        Assert.Equal(17L, Warp(dev, t => Mask.Branch(t, (I32)t.Index < 5)));
        bool seen = false;
        dev.Launch(1, 1, 0, 1, t => seen = Mask.Branch(t, F32.Load(t, buf, 0) == 0f));
        Assert.True(seen);
    }

    [Fact]
    public void FloatAndIntegerArithmetic()
    {
        var dev = new Device();
        var f = dev.Upload(new[] { 1e8f, 1f, 0f });
        var i = dev.Upload(new[] { unchecked((int)0xF0000A53) });
        var o = dev.Alloc(8);
        dev.Launch(1, 1, 0, 1, t =>
        {
            F32 big = F32.Load(t, f, 0), one = F32.Load(t, f, 1);
            F32.Store(t, o, 0, (big + one) - big);
            F32.Store(t, o, 1, (big - big) + one);
            I32 word = I32.Load(t, i, 0);
            F32.Store(t, o, 2, (((word >> 4) & 15) - 8).ToF32());
            F32.Store(t, o, 3, (word >> 28).ToF32());
            F32.Store(t, o, 4, F32.Select(big > one, -one, one));
            I32.Store(t, o, 5, I32.Select(word < 0, 7, 9));
            F32.Store(t, o, 6, F32.Load(t, f, 2) * -one);
        });
        float[] got = dev.DownloadF32(o);
        Assert.Equal(0f, got[0]);
        Assert.Equal(1f, got[1]);
        Assert.Equal(-3f, got[2]);
        Assert.Equal(-1f, got[3]);
        Assert.Equal(-1f, got[4]);
        Assert.Equal(7, dev.DownloadI32(o)[5]);
        Assert.Equal(BitConverter.SingleToInt32Bits(-0f), dev.DownloadI32(o)[6]);
    }

    [Fact]
    public void SharedMemoryLastsForTheBlock()
    {
        var dev = new Device();
        var o = dev.Alloc(64);
        dev.Launch(2, 32, 64, 3, t =>
        {
            if (t.Phase == 0)
            {
                // Zero at the start of every block.
                F32.StoreShared(t, t.Index, F32.LoadShared(t, t.Index) + (t.Block + 1) * 100f + t.Index);
            }
            else if (t.Phase == 2)
            {
                // Another thread's word, two phases later.
                F32.Store(t, o, t.Block * 32 + t.Index, F32.LoadShared(t, 31 - t.Index));
            }
        });
        float[] got = dev.DownloadF32(o);
        Assert.Equal(131f, got[0]);
        Assert.Equal(100f, got[31]);
        Assert.Equal(231f, got[32]);
    }

    [Fact]
    public void ValuesBelongToAThreadAndAPhase()
    {
        var dev = new Device();
        var buf = dev.Upload(new float[64]);
        var kept = new F32[2];
        // Kept across a barrier.
        Assert.Throws<DeviceException>(() => dev.Launch(1, 1, 0, 2, t =>
        {
            if (t.Phase == 0) kept[0] = F32.Load(t, buf, 0);
            else F32.Store(t, buf, 0, kept[0]);
        }));
        // Passed to another thread.
        Assert.Throws<DeviceException>(() => dev.Launch(1, 2, 0, 1, t =>
        {
            if (t.Index == 0) kept[0] = F32.Load(t, buf, 0);
            else F32.Store(t, buf, 1, kept[0]);
        }));
        // Combined with another thread's value.
        Assert.Throws<DeviceException>(() => dev.Launch(1, 2, 0, 1, t =>
        {
            kept[t.Index] = F32.Load(t, buf, t.Index);
            if (t.Index == 1) kept[0] = kept[0] + kept[1];
        }));
        // Constants belong to nobody.
        F32 half = 0.5f;
        dev.Launch(1, 2, 0, 2, t => F32.Store(t, buf, t.Index, half * 3f));
        Assert.Equal(1.5f, dev.DownloadF32(buf)[1]);
    }

    [Fact]
    public void Races()
    {
        var dev = new Device();
        var buf = dev.Alloc(64);
        // Shared: stored by lane 0, loaded by lane 1 in the same phase.
        Assert.Throws<DeviceException>(() => dev.Launch(1, 2, 8, 1, t =>
        {
            if (t.Index == 0) F32.StoreShared(t, 0, 1f);
            else F32.LoadShared(t, 0);
        }));
        // Shared: loaded by lane 0, stored by lane 1 in the same phase.
        Assert.Throws<DeviceException>(() => dev.Launch(1, 2, 8, 1, t =>
        {
            if (t.Index == 0) F32.LoadShared(t, 0);
            else F32.StoreShared(t, 0, 1f);
        }));
        // Shared: the next phase is fine, and a thread may load its own store at once.
        dev.Launch(1, 2, 8, 2, t =>
        {
            if (t.Phase == 0 && t.Index == 0)
            {
                F32.StoreShared(t, 0, 1f);
                F32.LoadShared(t, 0);
            }
            if (t.Phase == 1) F32.LoadShared(t, 0);
        });
        // Global: stored by one block, loaded by another, in one launch.
        Assert.Throws<DeviceException>(() => dev.Launch(2, 1, 0, 1, t =>
        {
            if (t.Block == 0) F32.Store(t, buf, 0, 1f);
            else F32.Load(t, buf, 0);
        }));
        // Global: also in a later phase of the same block.
        Assert.Throws<DeviceException>(() => dev.Launch(1, 2, 0, 2, t =>
        {
            if (t.Phase == 0 && t.Index == 0) F32.Store(t, buf, 1, 1f);
            if (t.Phase == 1 && t.Index == 1) F32.Load(t, buf, 1);
        }));
        // Global: the next launch is fine.
        dev.Launch(1, 2, 0, 1, t => F32.Load(t, buf, 0));
    }

    [Fact]
    public void Limits()
    {
        var dev = new Device();
        var buf = dev.Alloc(8);
        Assert.Throws<DeviceException>(() => dev.Launch(1, 32, 2049, 1, t => { }));
        Assert.Throws<DeviceException>(() => dev.Launch(1, 257, 0, 1, t => { }));
        Assert.Throws<DeviceException>(() => dev.Launch(0, 32, 0, 1, t => { }));
        Assert.Throws<DeviceException>(() => dev.Launch(1, 1, 16, 1, t => F32.LoadShared(t, 16)));
        Assert.Throws<DeviceException>(() => dev.Launch(1, 1, 0, 1, t => F32.Load(t, buf, 8)));
        Assert.Throws<DeviceException>(() => dev.Launch(1, 1, 0, 1, t => dev.Launch(1, 1, 0, 1, u => { })));
        dev.Launch(1, 256, 2048, 1, t => F32.StoreShared(t, 2047 - t.Index, 0f));
    }

    [Fact]
    public void HostIsLockedOut()
    {
        var dev = new Device();
        var buf = dev.Upload(new[] { 1f, 2f });
        object key = dev.Lock();
        Assert.Throws<DeviceException>(() => dev.DownloadF32(buf));
        Assert.Throws<DeviceException>(() => dev.DownloadI32(buf));
        Assert.Throws<DeviceException>(() => dev.Upload(new[] { 1f }));
        Assert.Throws<DeviceException>(() => dev.Upload(new[] { 1 }));
        Assert.Throws<DeviceException>(() => dev.Unlock(new object()));
        var scratch = dev.Alloc(4);
        dev.Launch(1, 1, 0, 1, t => F32.Store(t, scratch, 0, F32.Load(t, buf, 1)));
        dev.Unlock(key);
        Assert.Equal(2f, dev.DownloadF32(scratch)[0]);
        // Device memory is out of reach outside a kernel thread.
        var outside = new ThreadCtx(dev);
        Assert.Throws<DeviceException>(() => F32.Load(outside, buf, 0));
        Assert.Throws<DeviceException>(() => F32.LoadShared(outside, 0));
        Assert.Throws<DeviceException>(() => outside.Idle());
    }

    [Fact]
    public void TheExampleKernel()
    {
        var dev = new Device();
        int n = 100;
        var data = dev.Upload(new float[n]);
        dev.Launch(1, 32, 0, 1, t =>
        {
            for (int i = t.Index; i < n; i += 32)
            {
                F32 v = F32.Load(t, data, i);
                F32.Store(t, data, i, v + 1f);
            }
        });
        Assert.Equal(300L + 4 + 16 * 4, dev.Cost);
        Assert.Equal(1f, dev.DownloadF32(data)[99]);
    }
}
