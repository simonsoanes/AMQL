using Amql.Vindex3;

namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // Each engine owns its captures, temporary buffers, sequences, and decoded
    // cache. Only immutable allocations from complete matrix leaves can be shared.
    private sealed class Owners
    {
        internal int Count = 1;
    }

    // Scratch frees on the serving thread can overlap a child's construction.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<IntPtr, Owners> _owners = new();
    private GpuEngine? _parentWeights;
    private HashSet<OperandRef>? _changedWeights;
    private readonly GpuWeightFormat _loadedFormat = WeightFormat;

    public long SharedWeightBytes { get; private set; }
    private Owners? _pageReaders;
    public bool SharesLiveWeights => (_pageReaders is { } pages && Volatile.Read(ref pages.Count) > 1) ||
        _owners.Values.Any(o => Volatile.Read(ref o.Count) > 1) || _pinOwners.Values.Any(o => Volatile.Read(ref o.Count) > 1);

    internal long EstimateGenerationBytes(WeightPatch? next)
    {
        var changed = WeightPatch.ChangedBetween(_builtPatch, next)
            .Select(k => new OperandRef(k.ObjectId, k.TensorName)).ToHashSet();
        long extra = WeightBytes;
        foreach (var s in _scopes)
        {
            if (!s.Reads.Overlaps(changed)) extra -= s.Allocs.Sum(a => a.Bytes);
            else if (_mapExperts && _builtStore is not null && ExpertPages.Contains(s.Result.Ptr) &&
                s.Result.Type == NVFP4 && PageChanges(s, new WeightLoader(_builtStore, next), changed) is { } pages)
                extra -= s.Allocs.Sum(a => a.Bytes) - pages.Dirty.Count * ExpertPages.Block;
        }
        // An n-gram table on the device whose rows stay as they are is read from this engine too (SharedTable).
        foreach (var table in _layers.Select(l => l.Ngram).OfType<NgramDevice>())
        {
            if (!table.OnHost && !table.Op.Shards.Any(changed.Contains)) extra -= table.DeviceTables.Sum(t => t.Bytes);
        }
        return Math.Max(0L, extra);
    }

    private void StartGeneration(GpuEngine parent, WeightLoader weights)
    {
        if (parent.WeightRefreshRefusal is not null || parent._visits is not null ||
            parent._builtWithAddedDeltas || weights.HasAddedDeltas || parent._loadedFormat != _loadedFormat ||
            parent._builtSlices is not null || weights.SliceTable is not null || parent._shard is not null)
            throw new InvalidOperationException("The serving engine cannot share its matrix layout.");
        _changedWeights = WeightPatch.ChangedBetween(parent._builtPatch, weights.Patch)
            .Select(k => new OperandRef(k.ObjectId, k.TensorName)).ToHashSet();
        _parentWeights = parent;
    }

    private sealed record PagePlan(HashSet<long> Dirty, List<(IntPtr Target, byte[] Data, int Start, int Length)> Writes);

    private PagePlan? PageChanges(WeightScope old, WeightLoader loader, HashSet<OperandRef> changed)
    {
        var plan = new PagePlan(new(), new());
        if (!ExpertChanges(old, loader, changed, plan.Writes)) return null;
        foreach (var r in plan.Writes)
        {
            long offset = r.Target.ToInt64() - old.Result.Ptr.ToInt64();
            for (long at = offset / ExpertPages.Block * ExpertPages.Block; at < offset + r.Length; at += ExpertPages.Block)
                plan.Dirty.Add(at);
        }
        return plan;
    }

    /// <summary>An expert stack as the engine this generation is made beside holds it on its device, when it is that
    /// engine's leaf <paramref name="index"/>; null otherwise (no such engine, another leaf there, or a stack it
    /// keeps in host memory).</summary>
    private WeightScope? ParentStack(int index, IReadOnlyList<(OperandRef Operand, int Rows)> parts)
    {
        if (_parentWeights is not { } parent || index >= parent._scopes.Count)
        {
            return null;
        }
        var old = parent._scopes[index];
        return old.Matrix is not null && old.Allocs.Count != 0 && old.ExpertRows is { } rows && rows.SequenceEqual(parts) ? old : null;
    }

    /// <summary>What this generation holds of its own of a stack shared with <see cref="ParentStack"/>: nothing when
    /// no weight in it changed, the blocks that differ when it is mapped; null when it would be built whole.</summary>
    private long? GenerationStackBytes(WeightScope old, WeightLoader weights)
    {
        if (_parentWeights is not { } parent || _changedWeights is not { } changed)
        {
            return null;
        }
        if (!old.Reads.Overlaps(changed))
        {
            return 0;
        }
        // Four-bit codes only, as EstimateGenerationBytes counts them: finding a BF16 stack's changes reads its
        // weights, which here would be a read outside the stack's own build (it is still shared when it is built).
        return _mapExperts && old.Result.Type == NVFP4 && ExpertPages.Contains(old.Matrix!.Ptr) &&
               parent.PageChanges(old, weights, changed) is { } pages
            ? pages.Dirty.Count * ExpertPages.Block
            : null;
    }

    private unsafe DeviceMatrix? ShareLeaf(WeightScope scope, WeightLoader weights)
    {
        var parent = _parentWeights;
        if (parent is null || _allocHost || _scopes.Count >= parent._scopes.Count) return null;
        var old = parent._scopes[_scopes.Count];
        if (old.Matrix is not { } matrix || old.Build.Method != scope.Build.Method ||
            old.StackFormat != scope.StackFormat ||
            !old.Inputs.SequenceEqual(scope.Inputs) ||
            (old.Allocs.Count == 0 && !_owners.ContainsKey(matrix.Ptr))) return null;

        // An alias (e.g. a tied head) is reusable only after its owner.
        if (old.Allocs.Count != 0 && !old.Allocs.Any(a => a.Ptr == matrix.Ptr)) return null;
        PagePlan? pages = null;
        if (old.Reads.Overlaps(_changedWeights!))
        {
            if (!_mapExperts || !_inExpertStack || !ExpertPages.Contains(matrix.Ptr) ||
                (pages = parent.PageChanges(old, weights, _changedWeights!)) is null) return null;
        }
        foreach (var (ptr, bytes) in old.Allocs)
        {
            if (pages is not null && ptr == matrix.Ptr)
            {
                var address = ExpertPages.Map(bytes, ptr, pages.Dirty);
                if (address == 0) throw new CudaException("Could not map expert generation.");
                _allocations.Add(address);
                _weightAllocations.Add((address, bytes));
                scope.Allocs.Add((address, bytes));
                _builtBytes += bytes;
                CountMapped(bytes);
                if (_pageReaders is null)
                {
                    _pageReaders = parent._pageReaders ??= new Owners();
                    Interlocked.Increment(ref _pageReaders.Count);
                }
                SharedWeightBytes += bytes;
                foreach (long at in pages.Dirty)
                {
                    long length = Math.Min(ExpertPages.Block, bytes - at);
                    SharedWeightBytes -= length;
                    Check(Native.amqe_copy_async(_engine, address + (nint)at, ptr + (nint)at, (nuint)length, 3), "copy expert block");
                }
                foreach (var r in pages.Writes)
                {
                    fixed (byte* source = r.Data)
                        Check(Native.amqe_upload(_engine, address + (r.Target - ptr), (nint)(source + r.Start), (nuint)r.Length), "update expert block");
                }
                matrix = new DeviceMatrix { Ptr = address, Rows = matrix.Rows, Cols = matrix.Cols, Type = matrix.Type,
                    Scales = matrix.Scales, RowScale = matrix.RowScale };
                continue;
            }
            var owner = parent._owners.GetOrAdd(ptr, static _ => new Owners());
            if (!_owners.TryAdd(ptr, owner)) throw new InvalidOperationException("Duplicate shared matrix allocation.");
            Interlocked.Increment(ref owner.Count);
            _allocations.Add(ptr);
            _weightAllocations.Add((ptr, bytes));
            scope.Allocs.Add((ptr, bytes));
            _builtBytes += bytes;
            SharedWeightBytes += bytes;
            if (ExpertPages.Contains(ptr)) CountMapped(bytes);
        }
        if (old.Allocs.Count != 0)
        {
            if (matrix.Type == MXFP8) Mxfp8Matrices++;
            if (matrix.Type == INT8ROWS) Int8Matrices++;
        }
        scope.Reads.UnionWith(old.Reads);
        Fp4Matrices += old.Fp4Count;
        Fp4Bytes += old.Fp4Size;
        return matrix;
    }

    private void ReleaseAllocation(IntPtr ptr)
    {
        if (!_owners.TryRemove(ptr, out var owner) || Interlocked.Decrement(ref owner.Count) == 0)
            if (!ExpertPages.Free(ptr)) Native.amqe_free(ptr);
    }
}
