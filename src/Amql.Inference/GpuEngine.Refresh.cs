using System.Diagnostics;

namespace Amql.Inference;

/// <summary>How much of an engine a constructor builds.</summary>
internal enum WeightBuild
{
    /// <summary>Everything: weights, scratch, sequences.</summary>
    Serving,

    /// <summary>The weights alone, into memory of its own (a staging copy).</summary>
    Stage,

    /// <summary>The weights alone, written into a serving engine's memory.</summary>
    Adopt,

    /// <summary>Nothing at first: chosen weight buffers are rebuilt into it, for a targeted LoRA change
    /// (GpuEngine.Patch.cs).</summary>
    Replay,
}

/// <summary>New weights that do not fit the engine's buffers one for one (another shape, another form,
/// more or fewer tensors): they cannot be put in place, the model must be loaded again.</summary>
public sealed class WeightLayoutException(string message) : Exception(message);

/// <summary>A device call failed (a CUDA status): the device could not allocate or run what was asked. An
/// <see cref="InvalidOperationException"/> as before, so existing catches still hold; distinct so a weight swap can
/// tell "the device has no room for a second copy" (fall back to an in-place overwrite) from a failure to BUILD the
/// new weights (a <see cref="Amql.Vindex3.ContainerException"/> and the like), which must leave the old weights serving.</summary>
public sealed class CudaException(string message) : InvalidOperationException(message);

/// <summary>
/// Replacing a serving engine's weights in place (docs/server.md, "Updating a container in place"). Every weight
/// reaches the device through <see cref="Alloc"/> while the constructor builds them, in an order set by the plan
/// alone, so the same plan over new weights of the same shapes allocates the same buffers, of the same sizes, in the
/// same order. The new weights are built that way into a staging engine of their own (memory, stream and caches; the
/// serving engine goes on meanwhile), checked buffer by buffer against the serving engine's, and copied over device
/// to device in one turn: the pointers do not change, so every captured graph, table and sequence stays valid, and
/// the next step reads the new weights. When the device has no room for the staging copy, the weights are instead
/// built straight into the serving engine's buffers, holding the device for the whole build.
/// <para>What changes is the weights only: the plan (shapes, norms, positions, tokenizer) is the engine's own, so
/// the caller replaces weights only when nothing else of the model changed. Sequences keep their keys and values,
/// computed with the old weights; the caller decides what to keep.</para>
/// </summary>
public sealed partial class GpuEngine
{
    private readonly List<(IntPtr Ptr, long Bytes)> _weightAllocations = new();
    private bool _recordingWeights;
    private Queue<(IntPtr Ptr, long Bytes)>? _adopt;

    /// <summary>Device bytes the engine's weights take (what a staging copy needs).</summary>
    public long WeightBytes => _weightAllocations.Sum(a => a.Bytes);

    /// <summary>Why this engine's weights cannot be replaced in place, or null when they can.</summary>
    public string? WeightRefreshRefusal =>
        BufferRefusal ?? (_hostWeights.Count > 0 ? "some expert stacks are in host memory (the device could not hold every weight)"
            : ReadsExpertsFromDisk ? "some expert stacks are read from the container each pass (memory could not hold every weight)" : null);

    // Why no weight buffer can be written in place. A targeted patch (GpuEngine.Patch.cs) past it may
    // still change device buffers beside expert stacks in host memory: those have no buffers in their
    // leaf, so a change that reaches them is refused there.
    private string? BufferRefusal =>
        SharesLiveWeights ? "another generation still reads these weights" :
        _shard is not null ? "a node of a distributed model (its slices are the cluster's)"
        : _disposed ? "the engine is disposed"
        : _weightAllocations.Count == 0 ? "the engine recorded no weight buffers"
        : null;

    private void EndAdopt()
    {
        if (_adopt is { Count: > 0 } left)
        {
            throw new WeightLayoutException($"the new weights fill {_weightAllocations.Count} device buffers where the engine holds {_weightAllocations.Count + left.Count}");
        }
        _adopt = null;
    }

    /// <summary>New weights built on the device beside the serving ones, ready to be put in place.</summary>
    public sealed class StagedWeights : IDisposable
    {
        internal GpuEngine Shadow { get; }

        /// <summary>How long building them took (the serving engine went on meanwhile).</summary>
        public TimeSpan Built { get; }

        internal StagedWeights(GpuEngine shadow, TimeSpan built) => (Shadow, Built) = (shadow, built);

        public void Dispose() => Shadow.Dispose();
    }

    /// <summary>
    /// Builds <paramref name="weights"/> (the same plan over new tensors) into device memory of its own, while this
    /// engine goes on serving, and checks that each buffer matches this engine's. Throws
    /// <see cref="WeightLayoutException"/> when they do not, and the build's own exceptions (a CUDA allocation that
    /// fails when the device lacks room for a second copy).
    /// </summary>
    public StagedWeights StageWeights(WeightLoader weights)
    {
        if (WeightRefreshRefusal is { } refusal)
        {
            throw new InvalidOperationException($"the weights cannot be replaced in place: {refusal}");
        }
        var started = Stopwatch.StartNew();
        var shadow = new GpuEngine(_plan, weights, null, WeightBuild.Stage, null);
        try
        {
            CheckLayout(shadow._weightAllocations);
            Check(Native.amqe_sync(shadow._engine), "stage weights");
            return new StagedWeights(shadow, started.Elapsed);
        }
        catch
        {
            shadow.Dispose();
            throw;
        }
    }

    private void CheckLayout(List<(IntPtr Ptr, long Bytes)> other)
    {
        if (other.Count != _weightAllocations.Count)
        {
            throw new WeightLayoutException($"the new weights fill {other.Count} device buffers where the engine holds {_weightAllocations.Count}");
        }
        for (int i = 0; i < other.Count; i++)
        {
            if (other[i].Bytes != _weightAllocations[i].Bytes)
            {
                throw new WeightLayoutException($"weight buffer {i} is {other[i].Bytes} bytes in the new weights and {_weightAllocations[i].Bytes} here");
            }
        }
    }

    /// <summary>Copies staged weights over this engine's, device to device, and waits for the copy: from the next
    /// step on every kernel reads them. Call it between steps (the device turn): nothing may run on this engine meanwhile.</summary>
    public TimeSpan ApplyWeights(StagedWeights staged)
    {
        if (SharesLiveWeights) throw new InvalidOperationException("Shared weights are immutable.");
        var started = Stopwatch.StartNew();
        var shadow = staged.Shadow;
        CheckLayout(shadow._weightAllocations);
        InvalidateNativeCache(shadow._builtPatch);
        for (int i = 0; i < _weightAllocations.Count; i++)
        {
            Check(Native.amqe_copy_async(_engine, _weightAllocations[i].Ptr, shadow._weightAllocations[i].Ptr,
                (nuint)Math.Max(16, _weightAllocations[i].Bytes), 3), "apply weights");
        }
        Check(Native.amqe_sync(_engine), "apply weights");
        TakeHostValues(shadow);
        TakeBuiltFrom(shadow);
        return started.Elapsed;
    }

    /// <summary>Builds <paramref name="weights"/> straight into this engine's buffers (no second copy on the device).
    /// Holds the device for the whole build: call it in the device turn. When it throws the engine holds a mix of
    /// old and new weights and must not serve again until loaded afresh.</summary>
    public TimeSpan OverwriteWeights(WeightLoader weights)
    {
        if (WeightRefreshRefusal is { } refusal)
        {
            throw new InvalidOperationException($"the weights cannot be replaced in place: {refusal}");
        }
        var started = Stopwatch.StartNew();
        Check(Native.amqe_sync(_engine), "overwrite weights");
        InvalidateNativeCache(weights.Patch);
        using var writer = new GpuEngine(_plan, weights, null, WeightBuild.Adopt, _weightAllocations);
        Check(Native.amqe_sync(writer._engine), "overwrite weights");
        TakeHostValues(writer);
        TakeBuiltFrom(writer);
        return started.Elapsed;
    }

    [System.Runtime.InteropServices.DllImport("amql_cuda")]
    private static extern int amqe_invalidate_dense_cache(IntPtr engine);

    private void InvalidateNativeCache(WeightPatch? next)
    {
        if (_builtPatch?.Entries.Any(e => e.Native is not null) != true &&
            next?.Entries.Any(e => e.Native is not null) != true) return;
        try
        {
            Check(amqe_invalidate_dense_cache(_engine), "invalidate decoded weights");
        }
        catch (EntryPointNotFoundException)
        {
            // Older libraries can evict every decoded copy by disabling the cache.
            Check(Native.amqe_dense_cache_cap(_engine, 0), "evict decoded weights");
        }
    }

    // What the build keeps on the host from the weights themselves (not from the plan).
    private void TakeHostValues(GpuEngine from)
    {
        for (int i = 0; i < _layers.Length && i < from._layers.Length; i++)
        {
            _layers[i].OutScale = from._layers[i].OutScale;
        }
    }

    /// <summary>The vision tower read from the new store from the next image on (it holds its weights on the host).</summary>
    public void RefreshVision(Amql.Vindex3.OperandStore store)
    {
        if (_visionPlan is { } plan)
        {
            UseVision(plan, store);
        }
    }
}
