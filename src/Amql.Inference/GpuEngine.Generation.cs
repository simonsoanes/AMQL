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
    public bool SharesLiveWeights => _owners.Values.Any(o => Volatile.Read(ref o.Count) > 1);

    internal long EstimateGenerationBytes(WeightPatch? next)
    {
        var changed = WeightPatch.ChangedBetween(_builtPatch, next)
            .Select(k => new OperandRef(k.ObjectId, k.TensorName)).ToHashSet();
        return Math.Max(0L, WeightBytes - _scopes.Where(s => !s.Reads.Overlaps(changed))
            .Sum(s => s.Allocs.Sum(a => a.Bytes)));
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

    private DeviceMatrix? ShareLeaf(WeightScope scope)
    {
        var parent = _parentWeights;
        if (parent is null || _allocHost || _scopes.Count >= parent._scopes.Count) return null;
        var old = parent._scopes[_scopes.Count];
        if (old.Matrix is not { } matrix || old.Build.Method != scope.Build.Method ||
            old.StackFormat != scope.StackFormat ||
            !old.Inputs.SequenceEqual(scope.Inputs) || old.Reads.Overlaps(_changedWeights!) ||
            (old.Allocs.Count == 0 && !_owners.ContainsKey(matrix.Ptr))) return null;

        // An alias (e.g. a tied head) is reusable only after its owner.
        if (old.Allocs.Count != 0 && !old.Allocs.Any(a => a.Ptr == matrix.Ptr)) return null;
        foreach (var (ptr, bytes) in old.Allocs)
        {
            var owner = parent._owners.GetOrAdd(ptr, static _ => new Owners());
            if (!_owners.TryAdd(ptr, owner)) throw new InvalidOperationException("Duplicate shared matrix allocation.");
            Interlocked.Increment(ref owner.Count);
            _allocations.Add(ptr);
            _weightAllocations.Add((ptr, bytes));
            scope.Allocs.Add((ptr, bytes));
            _builtBytes += bytes;
            SharedWeightBytes += bytes;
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
            Native.amqe_free(ptr);
    }
}
