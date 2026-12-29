using Amql.Inference;
using Amql.Inference.Scheduling;

namespace Amql.Server;

// ── What the batch tells the GPU governor (docs/gpu-governor.md) ────────────────────────────────────────────────
//
// Every reply is open work from the moment it is queued: how much of its prompt is still to be read, and the cache
// memory it will still take. The batch's own pace (seconds a token, for this many replies together) is what the
// governor cuts batch work by. Everything here is told from the batch thread, but for the opening of a reply.

internal sealed partial class BatchScheduler
{
    private sealed partial class Job
    {
        public GpuDemand? Demand;
        public int Noted = -1;   // the tokens it had when the batch's pace was last taken
    }

    private static readonly GpuGovernor Governor = Watched(GpuGovernor.Shared);

    private long _keptBytes;      // device memory of the kept sequences: it leaves for active work, so it is room
    private long _pacedFrom;      // when the pace was last taken; 0 after anything but generating

    // Gives the governor this process's memory: free on the device and what kept conversations above their minimum
    // would give back, against the largest reserve any model asks for.
    private static GpuGovernor Watched(GpuGovernor governor)
    {
        if (CudaShim.Enabled)
        {
            governor.Memory = () =>
            {
                long floor = 0, kept = 0;
                foreach (var batch in s_live.Keys)
                {
                    var bounds = batch.OwnBounds;
                    floor = Math.Max(floor, bounds.Floor);
                    kept += Math.Max(0, Volatile.Read(ref batch._keptBytes) - bounds.Minimum);
                }
                return (GpuEngine.DeviceMemoryAvailable() + kept, floor);
            };
        }
        return governor;
    }

    private KvBounds OwnBounds => _paging.BoundsFor(_memoryTotal, _unifiedMemory, _freeAfterLoad);

    /// <summary>The bounds in force: this model's own, with the memory set aside for weights being published.</summary>
    private KvBounds Bounds => OwnBounds is var b && Governor.PublicationBytes is > 0 and var held ? b with { Floor = b.Floor + held } : b;

    private void CountKept() => Volatile.Write(ref _keptBytes, _free.Sum(_engine.DeviceBytes));

    // A reply from its queueing to its end. Until it is admitted its whole prompt counts as unread and its cache as new.
    private GpuDemand Opened(GenerationRun run) =>
        Governor.Open(GpuWork.Interactive, run.Prompt.Length, _engine.CacheBytes(run.Prompt.Length + 1, 0, _paging.ExactF16, run.Passes));

    // The batch was doing something else than generating: the time until now is no token's.
    private void PaceFromHere() => _pacedFrom = System.Diagnostics.Stopwatch.GetTimestamp();

    // After a step of the batch: how long its replies' tokens took, waits for the device included.
    private void Paced(List<Job> active)
    {
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        int rows = 0, tokens = 0;
        foreach (var job in active)
        {
            int have = job.Run.Generated.Count;
            if (job.Noted >= 0 && have > job.Noted)
            {
                rows++;
                tokens += have - job.Noted;
            }
            job.Noted = have;
        }
        if (_pacedFrom != 0 && rows > 0)
        {
            Governor.Generated(rows, (double)tokens / rows, System.Diagnostics.Stopwatch.GetElapsedTime(_pacedFrom, now).TotalSeconds);
        }
        _pacedFrom = rows > 0 || active.Count > 0 ? now : 0;
    }

    /// <summary>Sets memory aside for a second copy of the weights and stops batch work until the result is disposed.
    /// When the copy fits only without the kept conversations they leave first: this model's go with the old weights
    /// anyway.</summary>
    private static IDisposable SetAside(long need)
    {
        var hold = Governor.Hold(GpuHold.Publication, need);
        try
        {
            if (CudaShim.Enabled && Governor.Memory?.Invoke() is { } now && now.Free >= need + now.Floor)
            {
                MakeRoom(need);
            }
            return hold;
        }
        catch
        {
            hold.Dispose();
            throw;
        }
    }
}
