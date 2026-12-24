using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// One edited weight: the f32 delta to ADD to the base tensor — patched
/// value minus original, dense, element-aligned with the base tensor's
/// row-major layout. The entry's <see cref="Shape"/> is the BASE tensor's
/// shape, so application can verify the delta against the container's
/// actual tensor before merging.
/// </summary>
public sealed record WeightPatchEntry(
    string ObjectId,
    string TensorName,
    long[] Shape,
    float[] Delta)
{
    // Hot training can keep an immutable replacement in its checkpoint format.
    // Only consumers of the portable additive form (fold, composition, CPU) widen it.
    private readonly float[]? _dense = Delta;
    public NativeReplacement? Native { get; private init; }
    public float[] Delta
    {
        get => Native?.Difference.Value ?? _dense!;
        init { _dense = value; Native = null; } // a composed entry no longer has these codes
    }

    public sealed record NativeReplacement(byte[] Codes, byte[] Scales, float Global, int Rows, int Cols,
        byte[] Original, Lazy<float[]> Difference)
    {
        public float[]? ExpertGlobals { get; init; }
        public bool MatchesStack(int experts, int rows, int cols, byte[] scales, float[] globals) =>
            Rows == (long)experts * rows && Cols == cols && Codes.LongLength * 2 == (long)Rows * Cols &&
            ExpertGlobals is { } factors && factors.Length == experts && factors.AsSpan().SequenceEqual(globals) &&
            Scales.AsSpan().SequenceEqual(scales);

        public bool Unchanged => ReferenceEquals(Codes, Original) || Codes.AsSpan().SequenceEqual(Original);
    }

    public static WeightPatchEntry FromNative(OperandRef operand, long[] shape, NativeReplacement replacement) =>
        new(operand.ObjectId, operand.TensorName, shape, []) { Native = replacement };

    /// <summary>The patch-file tensor name: <c>objectId/tensorName</c>.
    /// Object ids and segment tensor names never contain '/', so the first
    /// slash unambiguously splits the two.</summary>
    public string Key => ObjectId + "/" + TensorName;

    public long ElementCount => WeightPatch.ElementCount(Shape);
}

/// <summary>
/// A persistent weight patch: a set of f32 deltas over base tensors,
/// stored as a safetensors file (one dense F32 tensor per edited weight,
/// named <c>objectId/tensorName</c>, shaped like the base tensor) plus a
/// <c>__metadata__</c> block naming the format. Applying a patch ADDs every
/// delta to the base weight as the runtime loads it — the container itself
/// is never rewritten, so integrity verification and the original model
/// stay untouched.
/// </summary>
public sealed class WeightPatch
{
    public const string PatchFormat = "amql-patch-v1";
    private const string MetadataFormat = "format";
    private const string MetadataModel = "model";
    private const string MetadataKeep = "keep_stored_precision";

    private readonly Dictionary<string, WeightPatchEntry> _byKey = new(StringComparer.Ordinal);
    private static long s_nextId;

    /// <summary>Process-unique id for this patch instance — tags the device
    /// copies of patched tensors, which must never be shared with runtimes
    /// that load the same tensor unpatched (or under another patch).</summary>
    public long Id { get; } = Interlocked.Increment(ref s_nextId);

    private string? _contentId;
    public string ContentId => _contentId ??= HashContent();

    private string HashContent()
    {
        using var hash = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        void Add(ReadOnlySpan<byte> bytes)
        {
            hash.AppendData(BitConverter.GetBytes(bytes.Length));
            hash.AppendData(bytes);
        }
        Add(BitConverter.GetBytes(KeepStoredPrecision));
        foreach (var entry in Entries.OrderBy(e => e.Key, StringComparer.Ordinal))
        {
            Add(System.Text.Encoding.UTF8.GetBytes(entry.Key));
            Add(System.Runtime.InteropServices.MemoryMarshal.AsBytes(entry.Shape.AsSpan()));
            Add(BitConverter.GetBytes(entry.Native is not null));
            if (entry.Native is { } native)
            {
                Add(BitConverter.GetBytes(native.Global));
                if (native.ExpertGlobals is { } factors)
                    Add(System.Runtime.InteropServices.MemoryMarshal.AsBytes(factors.AsSpan()));
                Add(native.Codes);
                Add(native.Scales);
            }
            else Add(System.Runtime.InteropServices.MemoryMarshal.AsBytes(entry.Delta.AsSpan()));
        }
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    private WeightPatch(IEnumerable<WeightPatchEntry> entries, string? model)
    {
        Model = model;
        foreach (var entry in entries)
        {
            _byKey[entry.Key] = entry;
        }
    }

    public IReadOnlyList<WeightPatchEntry> Entries => _byKey.Values.ToList();

    /// <summary>The base model id recorded at authoring time (null when the
    /// patch is hand-built without one).</summary>
    public string? Model { get; }

    /// <summary>A patched matrix stored as BF16 stays BF16 on the device, rounded after the delta is added (as a
    /// PEFT merge in BF16 is), so the device's weight layout is the unpatched one and the patch can be put in and
    /// taken out in place. Off by default: a small edit is kept exactly in f32.</summary>
    public bool KeepStoredPrecision { get; init; }

    /// <summary>The low-rank updates this patch is the sum of, in the order they were added (each target with the
    /// weight its adapter was added at), when it was composed from LoRA adapters (<see cref="LoraAdapter.Compose"/>);
    /// null otherwise. A cluster sends these to its nodes instead of the dense deltas (a LoRA's factors are a small
    /// part of the matrices they update), and each node composes the same patch from them
    /// (<see cref="Distributed.TpPatchWire"/>).</summary>
    public IReadOnlyList<(LoraTargetWeights Target, double Weight)>? Factors { get; internal set; }

    /// <summary>
    /// The tensors whose patched values differ between <paramref name="from"/> and <paramref name="to"/> (either may
    /// be null, no patch): an entry added or taken away, or one whose shape or delta differs (compared bit for bit).
    /// When the two disagree on <see cref="KeepStoredPrecision"/>, every tensor either names, since the form a patched
    /// tensor is held in follows it. Keys are <c>(objectId, tensorName)</c>.
    /// </summary>
    public static HashSet<(string ObjectId, string TensorName)> ChangedBetween(WeightPatch? from, WeightPatch? to)
    {
        var changed = new HashSet<(string, string)>();
        var a = from?._byKey ?? new Dictionary<string, WeightPatchEntry>();
        var b = to?._byKey ?? new Dictionary<string, WeightPatchEntry>();
        bool keepDiffers = (from?.KeepStoredPrecision ?? false) != (to?.KeepStoredPrecision ?? false) && from is not null && to is not null;
        foreach (var (key, entry) in a)
        {
            if (keepDiffers || !b.TryGetValue(key, out var other) || !SameValues(entry, other))
            {
                changed.Add((entry.ObjectId, entry.TensorName));
            }
        }
        foreach (var (key, entry) in b)
        {
            if (keepDiffers || !a.ContainsKey(key))
            {
                changed.Add((entry.ObjectId, entry.TensorName));
            }
        }
        return changed;
    }

    internal static bool SameValues(WeightPatchEntry x, WeightPatchEntry y)
    {
        if (ReferenceEquals(x, y)) return true;
        if (!x.Shape.AsSpan().SequenceEqual(y.Shape)) return false;
        if (x.Native is not null || y.Native is not null)
            return x.Native is { } a && y.Native is { } b && a.Rows == b.Rows && a.Cols == b.Cols &&
                BitConverter.SingleToInt32Bits(a.Global) == BitConverter.SingleToInt32Bits(b.Global) &&
                a.ExpertGlobals.AsSpan().SequenceEqual(b.ExpertGlobals.AsSpan()) &&
                a.Codes.AsSpan().SequenceEqual(b.Codes) && a.Scales.AsSpan().SequenceEqual(b.Scales);
        return System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.Delta.AsSpan())
            .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(y.Delta.AsSpan()));
    }

    public bool TryGet(string objectId, string tensorName, out WeightPatchEntry entry) =>
        _byKey.TryGetValue(objectId + "/" + tensorName, out entry!);

    /// <summary>
    /// The patch that applies both (each tensor's deltas added, <paramref name="a"/>'s first); null when both are.
    /// When one is null the other is answered as it is (its LoRA factors kept). The sum keeps
    /// <paramref name="b"/>'s <see cref="KeepStoredPrecision"/> when it has one, else <paramref name="a"/>'s.
    /// </summary>
    public static WeightPatch? Sum(WeightPatch? a, WeightPatch? b)
    {
        if (a is null || a._byKey.Count == 0)
        {
            return b ?? a;
        }
        if (b is null || b._byKey.Count == 0)
        {
            return a;
        }
        var sum = new Dictionary<string, WeightPatchEntry>(StringComparer.Ordinal);
        foreach (var (key, entry) in a._byKey)
        {
            sum[key] = entry;
        }
        foreach (var (key, entry) in b._byKey)
        {
            if (sum.TryGetValue(key, out var first))
            {
                if (!first.Shape.AsSpan().SequenceEqual(entry.Shape))
                {
                    throw new InvalidDataException($"'{key}': the patches' shapes differ ([{string.Join(",", first.Shape)}] and [{string.Join(",", entry.Shape)}])");
                }
                var delta = (float[])first.Delta.Clone();
                for (long i = 0; i < delta.LongLength; i++)
                {
                    delta[i] += entry.Delta[i];
                }
                sum[key] = first with { Delta = delta };
            }
            else
            {
                sum[key] = entry;
            }
        }
        return new WeightPatch(sum.Values, a.Model ?? b.Model) { KeepStoredPrecision = b.KeepStoredPrecision || a.KeepStoredPrecision };
    }

    /// <summary>
    /// What a training run's result makes of a patch kept over a store: the run started from
    /// <paramref name="previous"/> + <paramref name="under"/> (what the model served) and wrote
    /// <paramref name="trained"/>, its tensors' values measured from the store. Each tensor it trained becomes its
    /// trained delta less <paramref name="under"/>'s (which goes on being applied beside it); every other tensor keeps
    /// <paramref name="previous"/>'s delta. Null when nothing is left.
    /// <para>The result keeps the stored precision (<see cref="KeepStoredPrecision"/>), whatever the run's patch says:
    /// it is served in place of weights a device already holds, so a BF16 matrix it changes must stay BF16 there, as
    /// under a LoRA, or the buffer would double and the weights could not be swapped in (nor a LoRA taken out from
    /// beside them afterwards). A run's own patch file stays exact f32.</para>
    /// </summary>
    public static WeightPatch? Retrained(WeightPatch? previous, WeightPatch trained, WeightPatch? under)
    {
        var next = new Dictionary<string, WeightPatchEntry>(StringComparer.Ordinal);
        if (previous is not null)
        {
            foreach (var (key, entry) in previous._byKey)
            {
                next[key] = entry;
            }
        }
        foreach (var (key, entry) in trained._byKey)
        {
            if (entry.Native is { Unchanged: true } && (under is null || !under._byKey.ContainsKey(key)))
            {
                next.Remove(key); // also handles a later run restoring the original codes
                continue;
            }
            if (under is not null && under._byKey.TryGetValue(key, out var applied))
            {
                var delta = (float[])entry.Delta.Clone();
                for (long i = 0; i < delta.LongLength; i++)
                {
                    delta[i] -= applied.Delta[i];
                }
                next[key] = entry with { Delta = delta };
            }
            else
            {
                next[key] = entry;
            }
        }
        return next.Count == 0 ? null : new WeightPatch(next.Values, trained.Model ?? previous?.Model) { KeepStoredPrecision = true };
    }

    /// <summary>Builds an in-memory patch (no file round trip) — the
    /// composer path for code that already holds entry lists.</summary>
    public static WeightPatch FromEntries(IReadOnlyList<WeightPatchEntry> entries, string? model = null, bool keepStoredPrecision = false) =>
        new(entries, model) { KeepStoredPrecision = keepStoredPrecision };

    // ── file I/O ───────────────────────────────────────────────────────────

    /// <summary>Reads a patch file. Refuses anything that is not an
    /// <c>amql-patch-v1</c> safetensors file.</summary>
    public static WeightPatch Load(string path) => Load(path, null);

    public static WeightPatch Load(string path, Func<OperandRef, long[], WeightPatchEntry?>? replacement)
    {
        using var file = SafetensorsFile.Open(path);
        if (file.Metadata is null || !file.Metadata.TryGetValue(MetadataFormat, out var format) ||
            format != PatchFormat)
        {
            throw new SafetensorsException(
                $"'{path}' is not an AMQL weight patch (missing metadata format '{PatchFormat}')");
        }

        var entries = new List<WeightPatchEntry>();
        foreach (var tensorName in file.TensorNames)
        {
            (string objectId, string tensor) = SplitKey(path, tensorName);
            var info = file.GetTensor(tensorName);
            if (info.Dtype != Dtype.F32)
            {
                throw new SafetensorsException(
                    $"patch tensor '{tensorName}' is {info.Dtype.Label()} — a patch stores f32 deltas");
            }
            if (replacement?.Invoke(new OperandRef(objectId, tensor), info.Shape) is { } native)
            {
                entries.Add(native);
                continue;
            }
            var delta = BitPattern.WidenToF32(info.Dtype, file.ReadBytes(info));
            entries.Add(new WeightPatchEntry(objectId, tensor, info.Shape, delta));
        }

        file.Metadata.TryGetValue(MetadataModel, out var model);
        return new WeightPatch(entries, model) { KeepStoredPrecision = file.Metadata.TryGetValue(MetadataKeep, out var keep) && keep == "true" };
    }

    /// <summary>Writes a patch file: one F32 tensor per entry, shaped like
    /// the base tensor, plus format/model metadata.</summary>
    /// <param name="keepStoredPrecision">Recorded in the file (<see cref="KeepStoredPrecision"/>), so loading it gives
    /// a patch held on the device as this one is.</param>
    public static void Save(string path, IEnumerable<WeightPatchEntry> entries, string? model = null, bool keepStoredPrecision = false)
    {
        var list = entries.Where(e => HasNonZero(e.Delta)).ToList();
        if (list.Count == 0)
        {
            throw new SafetensorsException("refusing to write an empty patch — nothing changed");
        }

        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [MetadataFormat] = PatchFormat,
        };
        if (model is not null)
        {
            metadata[MetadataModel] = model;
        }
        if (keepStoredPrecision)
        {
            metadata[MetadataKeep] = "true";
        }

        SafetensorsWriter.Write(path, list.Select(e => new TensorPayload
        {
            Name = e.Key,
            Dtype = Dtype.F32,
            Shape = e.Shape,
            Data = F32Bytes(e.Delta),
        }), metadata);
    }

    /// <summary>Whether an entry still describes a real change (exact-zero
    /// deltas carry no information and are dropped at write time).</summary>
    public static bool HasNonZero(float[] delta)
    {
        foreach (var v in delta)
        {
            if (v != 0f)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Shape binds the patch to the container: every entry must
    /// resolve to a real object/tensor whose element count matches the
    /// entry's base shape. Throws a typed error naming the first
    /// mismatch.</summary>
    public void ValidateAgainst(Vindex3Container container)
    {
        using var store = container.CreateOperandStore();
        foreach (var entry in Entries)
        {
            OperandResolution resolution;
            try
            {
                resolution = store.Resolve(entry.ObjectId, entry.TensorName);
            }
            catch (ContainerException e)
            {
                throw new ContainerException(
                    $"patch entry '{entry.Key}' does not resolve in the container: {e.Message}", e);
            }
            if (ElementCount(resolution.Shape) != entry.ElementCount)
            {
                throw new ContainerException(
                    $"patch entry '{entry.Key}' holds {entry.ElementCount} deltas shaped " +
                    $"[{string.Join("x", entry.Shape)}] but the container's tensor is " +
                    $"[{string.Join("x", resolution.Shape)}]");
            }
        }
    }

    // ── helpers ────────────────────────────────────────────────────────────

    /// <summary>Product of the shape's dimensions.</summary>
    public static long ElementCount(long[] shape)
    {
        long n = 1;
        foreach (var dim in shape)
        {
            n = checked(n * dim);
        }
        return n;
    }

    private static (string ObjectId, string Tensor) SplitKey(string path, string key)
    {
        int slash = key.IndexOf('/');
        if (slash <= 0 || slash == key.Length - 1)
        {
            throw new SafetensorsException(
                $"'{path}': patch tensor name '{key}' is not '<objectId>/<tensorName>'");
        }
        return (key[..slash], key[(slash + 1)..]);
    }

    private static byte[] F32Bytes(float[] values)
    {
        var bytes = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }
}
