using System.Diagnostics;
using Amql.Inference.Scheduling;

namespace Amql.Train;

/// <summary>
/// A paced run's device memory, as the server's GPU governor sees it (docs/gpu-governor.md, "How training follows
/// it"). After every drain it reports what the run holds (<see cref="GpuHold.OptimizerState"/>, and the rest as
/// <see cref="GpuHold.TrainingActivations"/>); before taking more from the driver the backend asks
/// <see cref="GpuGovernor.Fits"/>, and gives back its cached blocks first when it does not. When the governor asks
/// for memory (<see cref="GpuPacer.ReleaseMemory"/>, on the run's thread with its work drained) the cached blocks go
/// back at once. If the device is still short <see cref="LastingSeconds"/> later, the optimiser's state goes to the
/// host too, and the run waits until it would fit again (or is stopped); then it comes back tensor by tensor as the
/// next optimiser step reads it. Not where device memory is host memory: there it would only move. The values are
/// copied, not converted, on the way out and back.
/// </summary>
public sealed class GovernedMemory : IDisposable
{
    private readonly CudaBackend _gpu;
    private readonly GpuGovernor _governor;
    private readonly GpuPacer _pacer;
    private readonly bool _parks;
    private readonly Func<IEnumerable<Tensor>> _state;
    private readonly CancellationToken _stop;
    private IDisposable? _stateHold, _restHold;
    private long _stateHeld = -1, _restHeld = -1;

    public GovernedMemory(CudaBackend gpu, GpuGovernor governor, GpuPacer pacer, Func<IEnumerable<Tensor>> state, CancellationToken stop = default)
    {
        (_gpu, _governor, _pacer, _state, _stop) = (gpu, governor, pacer, state, stop);
        _parks = !Amql.Inference.GpuEngine.DeviceMemoryIsHost;
        pacer.ReleaseMemory = Release;
        gpu.Drained = Report;
        gpu.Room = governor.Fits;
    }

    /// <summary>How long memory pressure must outlast the cached blocks' return before the state leaves.</summary>
    public double LastingSeconds { get; init; } = 0.5;

    /// <summary>Times the state went to the host, and the bytes it took the last time (for tests and the log).</summary>
    public int Parks { get; private set; }
    public long LastParkedBytes { get; private set; }

    /// <summary>Tells the governor what the run holds now: its optimiser state on the device, and everything else.</summary>
    public void Report()
    {
        long state = 0;
        foreach (var t in _state())
        {
            state += t.Parked is null && !t.Disposed ? t.Length * 4 : 0;
        }
        long all = _gpu.AllocatedBytes + _gpu.CachedBytes;
        Hold(ref _stateHold, ref _stateHeld, GpuHold.OptimizerState, state);
        Hold(ref _restHold, ref _restHeld, GpuHold.TrainingActivations, Math.Max(0, all - state));
    }

    // Held again only when it moved by a 16th or more, or 4 MiB, or to or from nothing: the status need not follow
    // every block.
    private void Hold(ref IDisposable? hold, ref long held, GpuHold kind, long bytes)
    {
        if (held >= 0 && (held == 0) == (bytes == 0) && Math.Abs(bytes - held) < Math.Max(4L << 20, held / 16))
        {
            return;
        }
        hold?.Dispose();
        hold = _governor.Hold(kind, bytes);
        held = bytes;
    }

    private void Release()
    {
        _gpu.Trim();
        Report();
        if (!_parks)
        {
            return;
        }
        // Short for longer than the kept blocks take to go back: Fits(0) is false while active work, or a
        // publication's buffers, need more than is free. A publication that fits leaves the state where it is.
        var until = Stopwatch.GetTimestamp() + (long)(LastingSeconds * Stopwatch.Frequency);
        while (!_stop.IsCancellationRequested && _governor.Next().ReleaseMemory)
        {
            if (Stopwatch.GetTimestamp() >= until && !_governor.Fits(0))
            {
                long parked = 0;
                foreach (var t in _state().ToList())
                {
                    parked += _gpu.Park(t);
                }
                if (parked > 0)
                {
                    Parks++;
                    LastParkedBytes = parked;
                }
                Report();
                // It comes back as soon as the run goes on: wait until it fits, so it does not come back into the
                // shortage it left.
                while (!_stop.IsCancellationRequested && _gpu.ParkedBytes > 0 && !_governor.Fits(_gpu.ParkedBytes))
                {
                    Thread.Sleep(50);
                }
                return;
            }
            Thread.Sleep(20);
        }
    }

    public void Dispose()
    {
        _gpu.Drained = null;
        _gpu.Room = null;
        _pacer.ReleaseMemory = _gpu.Trim;
        _stateHold?.Dispose();
        _restHold?.Dispose();
        _stateHold = _restHold = null;
    }
}
