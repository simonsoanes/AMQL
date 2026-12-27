using System.Runtime.InteropServices;
using Amql.Vindex3;

namespace Amql.Inference;

// Expert stacks read from the container, the tier past host memory (GpuEngine.HostExperts.cs).
//
// A stack whose device form is its stored bytes (an ExpertBank with Stored set) needs no memory of its own:
// each pass, the host reads back which experts the routing picked, copies them out of the container's memory
// map into a pinned buffer, and queues them to their own places in the device staging the prompt chunks use, so
// the kernels take the routing's own expert numbers. The page cache keeps what was read lately, as far as the
// host has free memory, and gives it up on demand; what is not there comes from the drive.
//
// The read-back stops the host inside a pass, so an engine with a stack here captures no step graph: its steps
// run their launches directly, and a batch steps its sequences in turn.
public sealed partial class GpuEngine
{
    /// <summary>A layer's experts of one kind as one stored tensor [experts, rows, cols], wherever they were placed.</summary>
    private sealed class ExpertBank
    {
        public required int Experts { get; init; }

        /// <summary>The bytes it takes on the device, or in host memory.</summary>
        public required long Bytes { get; init; }

        /// <summary>Makes the stack, in the memory <see cref="Alloc"/> gives.</summary>
        public required Func<DeviceMatrix> Build { get; init; }

        /// <summary>Its stored bytes, when they are its device form; null when it is converted as it loads.</summary>
        public StoredExperts? Stored { get; init; }

        /// <summary>The placed stack; on disk its type and shape alone.</summary>
        public DeviceMatrix Matrix { get; set; } = null!;

        public bool OnDisk { get; set; }
    }

    /// <summary>A stack in the container: its elements and block scales, each a reader of (offset, destination,
    /// count) and the bytes an expert takes there.</summary>
    private sealed record StoredExperts(DeviceMatrix Shape, Action<long, IntPtr, int> Elements, long ElementBytes,
        Action<long, IntPtr, int>? Scales, long ScaleBytes);

    /// <summary>Expert stacks read from the container each pass, and their stored bytes.</summary>
    public (int Stacks, long Bytes) ExpertDiskCounts { get; private set; }

    /// <summary>Whether a pass reads experts from the container, and so cannot be captured or queued.</summary>
    private bool ReadsExpertsFromDisk => ExpertDiskCounts.Stacks > 0;

    /// <summary>Bytes of experts read out of the container's map since the engine was made.</summary>
    internal long DiskExpertBytesRead { get; private set; }

    /// <summary>For tests: the most bytes of <see cref="ExpertBank"/>s placed in host memory; null for what the host has.</summary>
    internal static long? ExpertHostLimit { get; set; }

    /// <summary>A bank waiting for its place, as <see cref="ExpertStack"/> leaves a stack of separate experts.</summary>
    private ExpertBank PendExperts(ExpertBank bank, bool up, WeightLoader weights, OperandRef elements, int rows, int cols)
    {
        if (DefersExperts)
        {
            _pendingStacks!.Add(new PendingStack(null, up, weights, cols, [(elements, bank.Experts * rows)], false) { Bank = bank });
        }
        else
        {
            bank.Matrix = bank.Build();
        }
        return bank;
    }

    private const int DiskSlice = 1 << 20;          // bytes a reading thread takes at once

    /// <summary>The most pinned memory reads from the container pass through; a pass that needs more sends it in rounds.</summary>
    internal static long DiskBounceLimit { get; set; } = 64L << 20;

    private IntPtr _diskBounce;     // pinned: what was read, on its way to the staging
    private long _diskBounceBytes;
    private int[] _diskIdx = [];

    private void AllocDiskBounce(long most)
    {
        _diskBounceBytes = Math.Max(16, Math.Min(DiskBounceLimit, most));
        Check(Native.amqe_host_alloc(out _diskBounce, (nuint)_diskBounceBytes), "host alloc");
    }

    /// <summary>What a layer's experts run with (as the overload below), for banks that may be on disk.</summary>
    private (DeviceMatrix Up, DeviceMatrix Down, IntPtr Idx) ExpertOperands(ExpertBank up, ExpertBank down, IntPtr idx, int topK, int rows)
    {
        if (!up.OnDisk && !down.OnDisk)
        {
            var (u, d, slots, _) = ExpertOperands(up.Matrix, down.Matrix, idx, up.Experts, topK, rows, false);
            return (u, d, slots);
        }
        var chosen = ChosenExperts(idx, rows * topK, up.Experts);   // waits for the stream: the pinned buffer is free again
        var queue = new List<(Action<long, IntPtr, int> Read, long From, IntPtr To, int Bytes)>();
        long room = _diskBounceBytes;
        var result = (StageChosen(up, _stageGateUp), StageChosen(down, _stageDown), idx);
        Send();
        return result;

        DeviceMatrix StageChosen(ExpertBank bank, Stage stage)
        {
            var m = bank.Matrix;
            bool host = HostWeightAddress(m.Ptr) != IntPtr.Zero;
            if (!bank.OnDisk && !host)
            {
                return m;
            }
            var (elements, scales) = bank.Stored is { } stored ? (stored.ElementBytes, stored.ScaleBytes)
                : (PerExpert(m, bank.Experts).Packed, PerExpert(m, bank.Experts).Scales);
            for (int i = 0; i < chosen.Count;)
            {
                // Experts beside each other are one read.
                int first = chosen[i], count = 1;
                while (i + count < chosen.Count && chosen[i + count] == first + count)
                {
                    count++;
                }
                i += count;
                Part(bank.Stored?.Elements, m.Ptr, stage.Ptr, first * elements, count * elements);
                Part(bank.Stored?.Scales, m.Scales, stage.Scales, first * scales, count * scales);
            }
            return new DeviceMatrix { Ptr = stage.Ptr, Type = m.Type, Rows = m.Rows, Cols = m.Cols, Scales = scales == 0 ? IntPtr.Zero : stage.Scales };

            void Part(Action<long, IntPtr, int>? read, IntPtr mapped, IntPtr to, long at, long bytes)
            {
                if (bytes > 0 && host)
                {
                    Check(Native.amqe_copy_async(_engine, to + (nint)at, mapped + (nint)at, (nuint)bytes, CopyDefault), "stage experts");
                    return;
                }
                while (bytes > 0)
                {
                    if (room == 0)
                    {
                        Send();
                        Check(Native.amqe_sync(_engine), "stage experts");
                        room = _diskBounceBytes;
                    }
                    int n = (int)Math.Min(DiskSlice, Math.Min(room, bytes));
                    queue.Add((read!, at, to + (nint)at, n));
                    room -= n;
                    at += n;
                    bytes -= n;
                }
            }
        }

        // The queued slices into the pinned buffer, several at once, and from there to the staging in the stream's order.
        void Send()
        {
            var from = new IntPtr[queue.Count];
            IntPtr next = _diskBounce;
            for (int i = 0; i < from.Length; i++)
            {
                from[i] = next;
                next += queue[i].Bytes;
            }
            Parallel.For(0, from.Length, new ParallelOptions { MaxDegreeOfParallelism = OperandStore.RowReadsInFlight },
                i => queue[i].Read(queue[i].From, from[i], queue[i].Bytes));
            for (int i = 0; i < from.Length;)
            {
                // Slices of one tensor that follow each other at both ends are one copy (two allocations may touch).
                int first = i;
                long bytes = 0;
                do
                {
                    bytes += queue[i++].Bytes;
                }
                while (i < from.Length && queue[i].Read == queue[first].Read && queue[i].To == queue[first].To + (nint)bytes);
                Check(Native.amqe_copy_async(_engine, queue[first].To, from[first], (nuint)bytes, 1), "stage experts");
                DiskExpertBytesRead += bytes;
            }
            queue.Clear();
        }
    }

    /// <summary>The distinct experts among a pass's pairs, ascending, read back from the device.</summary>
    private List<int> ChosenExperts(IntPtr idx, int pairs, int experts)
    {
        if (_diskIdx.Length < pairs)
        {
            _diskIdx = new int[pairs];
        }
        var handle = GCHandle.Alloc(_diskIdx, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), idx, (nuint)(pairs * 4L)), "chosen experts");
        }
        finally
        {
            handle.Free();
        }
        var seen = new bool[experts];
        for (int p = 0; p < pairs; p++)
        {
            seen[_diskIdx[p]] = true;
        }
        var chosen = new List<int>();
        for (int e = 0; e < experts; e++)
        {
            if (seen[e])
            {
                chosen.Add(e);
            }
        }
        return chosen;
    }
}
