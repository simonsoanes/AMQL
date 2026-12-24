using System.Diagnostics;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// A LoRA change over the same container that rewrites only the device buffers it changes (docs/server.md, "LoRA
/// adapters"). Every weight matrix the engine builds goes through one of three leaves, <see cref="Matrix"/>,
/// <see cref="Concat(WeightLoader, int, bool, ValueTuple{OperandRef, int}[])"/> and <see cref="Stack"/>; while the
/// engine builds, each leaf call is recorded as a <see cref="WeightScope"/>: the operands it was given and every
/// operand the loader was asked about inside it (<see cref="WeightLoader.PatchProbe"/>), the device buffers it
/// allocated, and how to build it again. The patch can only change what the loader hands out for an operand it is
/// asked about, so a buffer whose scope never touched a changed tensor holds the same bytes under the new patch.
/// <para>A change is put in place by building the scopes that touched a changed tensor again, with the new loader,
/// into an engine of their own (<see cref="WeightBuild.Replay"/>: only those buffers, the same code), checking each
/// rebuilt buffer has the size and form of the one it replaces, and then, in one device turn, copying them over
/// device to device. The engine's other buffers are not touched. When a changed tensor was read outside a leaf (a
/// norm, a hyper-connection, an n-gram or vocabulary table, a vision tower) or anything else cannot be mapped with
/// certainty, <see cref="PreparePatch"/> declines and the caller takes the full path.</para>
/// </summary>
public sealed partial class GpuEngine
{
    /// <summary>One leaf call of the weight build: what it read, what it allocated, and how to build it again.</summary>
    private sealed class WeightScope(Func<GpuEngine, WeightLoader, DeviceMatrix> build, OperandRef[] inputs)
    {
        internal Func<GpuEngine, WeightLoader, DeviceMatrix> Build { get; } = build;
        internal OperandRef[] Inputs { get; } = inputs;
        internal HashSet<OperandRef> Reads { get; } = new(inputs);
        internal DeviceMatrix? Matrix { get; set; }
        internal GpuWeightFormat? StackFormat { get; init; }
        internal int Fp4Count;
        internal long Fp4Size;
        internal List<(IntPtr Ptr, long Bytes)> Allocs { get; } = new();
        internal DeviceMatrixView Result { get; set; }
        internal IReadOnlyList<(OperandRef Operand, int Rows)>? ExpertRows { get; set; }
    }

    /// <summary>The parts of a built matrix that say its form (pointers aside).</summary>
    internal readonly record struct DeviceMatrixView(IntPtr Ptr, int Type, int Rows, int Cols, bool HasScales, bool HasRowScale);

    private static DeviceMatrixView ViewOf(DeviceMatrix m) =>
        new(m.Ptr, m.Type, m.Rows, m.Cols, m.Scales != IntPtr.Zero, m.RowScale != IntPtr.Zero);

    private readonly List<WeightScope> _scopes = new();
    private readonly HashSet<OperandRef> _unscopedReads = new();
    private WeightScope? _openScope;
    private Action<OperandRef>? _probe;
    private int _buildThread;

    // What the engine's weights were last built from: the store and the patch over it.
    private OperandStore? _builtStore;
    private WeightPatch? _builtPatch;
    private bool _builtWithAddedDeltas;

    // A shard's slices (GpuEngine.ShardPatch.cs): a changed patch is read through them as the build's was.
    private IReadOnlyDictionary<(string ObjectId, string Tensor), Distributed.TensorSlice>? _builtSlices;

    /// <summary>The leaf calls of the weight build, in order (for tests and diagnostics).</summary>
    internal IReadOnlyList<(IReadOnlySet<OperandRef> Reads, IReadOnlyList<(IntPtr Ptr, long Bytes)> Allocs)> WeightScopes =>
        _scopes.Select(s => ((IReadOnlySet<OperandRef>)s.Reads, (IReadOnlyList<(IntPtr, long)>)s.Allocs)).ToList();

    /// <summary>Operands the build read outside any leaf (norms, vectors, tables).</summary>
    internal IReadOnlySet<OperandRef> UnscopedReads => _unscopedReads;

    private DeviceMatrix Leaf(WeightLoader weights, IEnumerable<OperandRef> operands, Func<GpuEngine, WeightLoader, DeviceMatrix> build)
    {
        if (!_recordingWeights || _openScope is not null)
        {
            return build(this, weights);   // not building weights, or inside another leaf (a stack's concat): its scope's
        }
        var scope = new WeightScope(build, operands.ToArray()) { StackFormat = _stackFormat };
        int count = Fp4Matrices;
        long size = Fp4Bytes;
        _openScope = scope;
        DeviceMatrix made;
        try
        {
            made = ShareLeaf(scope, weights) ?? build(this, weights);
            scope.Matrix = made;
            scope.Fp4Count = Fp4Matrices - count;
            scope.Fp4Size = Fp4Bytes - size;
            scope.Result = ViewOf(made);
        }
        finally
        {
            _openScope = null;
        }
        _scopes.Add(scope);
        return made;
    }

    private void StartProbing(WeightLoader weights)
    {
        _builtStore = weights.Store;
        _builtPatch = weights.Patch;
        _builtWithAddedDeltas = weights.HasAddedDeltas;
        _builtSlices = weights.SliceTable;
        _buildThread = Environment.CurrentManagedThreadId;
        _probe = operand =>
        {
            // The loader may serve the managed path on another thread meanwhile: only the build's own asks count.
            if (Environment.CurrentManagedThreadId != _buildThread)
            {
                return;
            }
            if (_openScope is { } scope)
            {
                scope.Reads.Add(operand);
            }
            else
            {
                _unscopedReads.Add(operand);
            }
        };
        weights.PatchProbe += _probe;
    }

    private void StopProbing(WeightLoader weights)
    {
        if (_probe is not null)
        {
            weights.PatchProbe -= _probe;
            _probe = null;
        }
    }

    private void TakeBuiltFrom(GpuEngine from)
    {
        _builtStore = from._builtStore;
        _builtPatch = from._builtPatch;
        _builtWithAddedDeltas = from._builtWithAddedDeltas;
    }

    /// <summary>A LoRA change prepared beside the serving weights: the rebuilt buffers, and where each goes.</summary>
    public sealed class PreparedPatch : IDisposable
    {
        internal GpuEngine? Shadow { get; init; }
        internal List<(IntPtr To, IntPtr From, long Bytes)> Copies { get; init; } = [];
        internal WeightPatch? Patch { get; init; }
        internal bool OnlyExpertRows { get; init; }

        /// <summary>Device buffers the change rewrites, and their bytes.</summary>
        public int Buffers => Copies.Count;
        public long Bytes => Copies.Sum(c => c.Bytes);

        /// <summary>Tensors whose patched values change.</summary>
        public int Tensors { get; init; }

        /// <summary>How long building them took (the serving engine went on meanwhile).</summary>
        public TimeSpan Built { get; init; }

        public void Dispose() => Shadow?.Dispose();
    }

    /// <summary>
    /// Prepares <paramref name="weights"/> (this engine's store, with another patch) as a targeted change: the
    /// buffers holding a tensor whose patch differs from the one the engine was built with are built again beside
    /// the serving weights, which go on serving. Null, with <paramref name="why"/>, when the change cannot be mapped
    /// to buffers with certainty (the caller then takes <see cref="StageWeights"/> or <see cref="OverwriteWeights"/>).
    /// Throws what the build throws (a <see cref="CudaException"/> when the device has no room even for these buffers);
    /// nothing of the serving engine has changed then.
    /// </summary>
    public PreparedPatch? PreparePatch(WeightLoader weights, out string? why)
    {
        why = BufferRefusal;
        return why is null ? PrepareTargeted(weights, out why) : null;
    }

    // PreparePatch past the engine's refusal: a shard's own part of a cluster's change (GpuEngine.ShardPatch.cs) comes
    // here too, its weights read through its slices. The Replay engine is given the shard's role, as its build had.
    private PreparedPatch? PrepareTargeted(WeightLoader weights, out string? why)
    {
        why = (_disposed ? "the engine is disposed" : null) ?? (_visits is not null ? "the engine runs by visits" : null)
            ?? (_builtStore is null ? "the engine did not record what its weights were built from" : null)
            ?? (!ReferenceEquals(weights.Store, _builtStore) ? "the weights are read from another store (a container update)" : null)
            ?? (_builtWithAddedDeltas || weights.HasAddedDeltas ? "deltas were added beside the patch" : null);
        if (why is not null)
        {
            return null;
        }
        var started = Stopwatch.StartNew();
        var changed = WeightPatch.ChangedBetween(_builtPatch, weights.Patch).Select(k => new OperandRef(k.ObjectId, k.TensorName)).ToHashSet();
        if (changed.FirstOrDefault(_unscopedReads.Contains) is { } outside)
        {
            why = $"'{outside.ObjectId}/{outside.TensorName}' was read outside a matrix (a norm, vector or table)";
            return null;
        }
        var touched = _scopes.Where(s => s.Reads.Overlaps(changed)).ToList();
        if (touched.FirstOrDefault(s => HostWeightAddress(s.Result.Ptr) != IntPtr.Zero) is { } onHost)
        {
            why = $"'{onHost.Reads.Intersect(changed).First().TensorName}' is in an expert stack held in host memory";
            return null;
        }
        var rebuilt = touched.Where(s => s.Allocs.Count > 0).ToList();
        // A leaf that allocated nothing handed back a matrix the engine already held (its cache): that buffer must be
        // one being rebuilt, or the change cannot be placed.
        var rebuiltPtrs = rebuilt.SelectMany(s => s.Allocs.Select(a => a.Ptr)).ToHashSet();
        if (touched.FirstOrDefault(s => s.Allocs.Count == 0 && !rebuiltPtrs.Contains(s.Result.Ptr)) is { } shared)
        {
            why = $"a matrix reading '{string.Join("', '", shared.Reads.Intersect(changed).Select(o => o.TensorName))}' shares a buffer not rebuilt";
            return null;
        }
        var live = _weightAllocations.Select(a => a.Ptr).ToHashSet();
        if (rebuilt.SelectMany(s => s.Allocs).FirstOrDefault(a => !live.Contains(a.Ptr)) is { Ptr: not 0 })
        {
            why = "a recorded buffer is no longer one of the engine's weights";
            return null;
        }
        if (rebuilt.Count == 0)
        {
            return new PreparedPatch { Copies = [], Patch = weights.Patch, Tensors = changed.Count, Built = started.Elapsed };
        }
        var shadow = new GpuEngine(_plan, weights, _shard, WeightBuild.Replay, null);
        try
        {
            var copies = new List<(IntPtr, IntPtr, long)>();
            bool onlyExperts = true;
            foreach (var scope in rebuilt)
            {
                if (PrepareExpertRows(scope, weights, changed, shadow, copies)) continue;
                onlyExperts = false;
                int from = shadow._scopes.Count;
                shadow.Leaf(weights, scope.Reads, scope.Build);
                var again = shadow._scopes[from];
                string? mismatch = again.Allocs.Count != scope.Allocs.Count
                    ? $"{again.Allocs.Count} buffers where the engine holds {scope.Allocs.Count}"
                    : again.Result with { Ptr = 0 } != scope.Result with { Ptr = 0 } ? $"held as {again.Result} where the engine holds {scope.Result}"
                    : Enumerable.Range(0, again.Allocs.Count).FirstOrDefault(i => again.Allocs[i].Bytes != scope.Allocs[i].Bytes, -1) is var i and >= 0
                        ? $"buffer {i} is {again.Allocs[i].Bytes} bytes where the engine holds {scope.Allocs[i].Bytes}"
                        : null;
                if (mismatch is not null)
                {
                    why = $"a rebuilt matrix ('{string.Join("', '", scope.Reads.Select(o => o.TensorName))}') changes form: {mismatch}";
                    shadow.Dispose();
                    return null;
                }
                for (int k = 0; k < again.Allocs.Count; k++)
                {
                    copies.Add((scope.Allocs[k].Ptr, again.Allocs[k].Ptr, scope.Allocs[k].Bytes));
                }
            }
            shadow.FinishDeferredReads();
            Check(Native.amqe_sync(shadow._engine), "prepare patch");
            return new PreparedPatch { Shadow = shadow, Copies = copies, Patch = weights.Patch, Tensors = changed.Count,
                OnlyExpertRows = onlyExperts, Built = started.Elapsed };
        }
        catch
        {
            shadow.Dispose();
            throw;
        }
    }

    /// <summary>The SHA-256 of every weight buffer's bytes on the device, in the order the build allocated them: two
    /// engines of one plan hold the same weights exactly when these are equal (for tests).</summary>
    internal IReadOnlyList<string> WeightDigests()
    {
        Check(Native.amqe_sync(_engine), "weight digests");
        var digests = new List<string>(_weightAllocations.Count);
        foreach (var (ptr, bytes) in _weightAllocations)
        {
            var host = new byte[bytes];
            var handle = System.Runtime.InteropServices.GCHandle.Alloc(host, System.Runtime.InteropServices.GCHandleType.Pinned);
            try
            {
                Check(Native.amqe_download(_engine, handle.AddrOfPinnedObject(), ptr, (nuint)bytes), "weight digests");
            }
            finally
            {
                handle.Free();
            }
            digests.Add(Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(host)));
        }
        return digests;
    }

    /// <summary>
    /// Copies a prepared change over this engine's buffers, device to device, and waits for the copies: from the
    /// next step every kernel reads them. Call it between steps (the device turn). Only copies run here: should one
    /// fail, the engine holds a mix of old and new buffers and must not serve again until loaded afresh, as after a
    /// failed <see cref="OverwriteWeights"/>.
    /// </summary>
    public TimeSpan ApplyPatch(PreparedPatch prepared)
    {
        if (SharesLiveWeights) throw new InvalidOperationException("Shared weights are immutable.");
        var started = Stopwatch.StartNew();
        if (prepared.Copies.Count > 0)
        {
            if (!prepared.OnlyExpertRows) InvalidateNativeCache(prepared.Patch);
            // Expert ranges can be smaller than an allocation. Copy their exact
            // lengths and submit the disjoint ranges together in the device turn.
            Check(Native.amqe_copy_many(_engine, prepared.Copies.Select(c => c.To).ToArray(),
                prepared.Copies.Select(c => c.From).ToArray(), prepared.Copies.Select(c => (nuint)c.Bytes).ToArray(),
                prepared.Copies.Count), "apply patch");
        }
        Check(Native.amqe_sync(_engine), "apply patch");
        _builtPatch = prepared.Patch;
        return started.Elapsed;
    }
}
