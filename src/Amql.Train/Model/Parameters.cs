using System.Text.RegularExpressions;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// One weight of the model as training sees it: an f32 copy on the backend,
/// and when it is trained, its gradient and the optimiser's two moments.
/// Keyed <c>objectId/tensorName</c>, the same key a weight patch uses.
/// </summary>
public sealed class Parameter : IDisposable
{
    public required OperandRef Ref { get; init; }
    public required long[] Shape { get; init; }
    public required Var Var { get; init; }
    public required bool Trainable { get; init; }
    public Tensor? Grad { get; init; }
    public Tensor? M { get; set; }
    public Tensor? V { get; set; }

    /// <summary>SOAP-Muon (<see cref="SoapMuon"/>), a weight it preconditions: the running average of the gradient's
    /// Gram matrix on its smaller side (k × k).</summary>
    public Tensor? Gram { get; set; }

    /// <summary>SOAP-Muon: the orthonormal basis of that side (k × k); null until the weight's first gradient.</summary>
    public Tensor? Basis { get; set; }

    /// <summary>Rowan (<see cref="Rowan"/>), a matrix weight it steps: the EMA of the row's mean squared gradient
    /// (1 × m, one per row of the stored shape).</summary>
    public Tensor? RowV { get; set; }

    /// <summary>Rowan: the row sums of squares of the weight (1 × m), one step lagged — accumulated by the apply
    /// kernel from the pre-update weights, and checkpointed so a resumed run's trust region is exact.</summary>
    public Tensor? RowW { get; set; }

    /// <summary>The part of the stored tensor this node holds under tensor parallelism
    /// (<see cref="Shape"/> is then the whole stored tensor's); null holds all of it.</summary>
    public TensorSlice? Slice { get; init; }

    /// <summary>
    /// NVFP4-aware training: the f32 weight the optimiser updates, while <see cref="Value"/>, which the
    /// forward pass reads, is this rounded to the container's FP4 codes under its own block scales
    /// (<see cref="Fp4Scales"/>, <see cref="Fp4Global"/>). Gradients against the rounded weight are applied
    /// to the master unchanged (the straight-through estimator), and the master is kept within each block's
    /// range. Null for a weight trained as f32.
    /// </summary>
    public Tensor? Master { get; init; }

    /// <summary>The container's decoded E4M3 block scales, one per 16 values (with <see cref="Master"/>).</summary>
    public Tensor? Fp4Scales { get; init; }

    /// <summary>The container's tensor scale (<c>_scale_2</c>; with <see cref="Master"/>).</summary>
    public float Fp4Global { get; init; } = 1f;

    /// <summary>Native NVFP4 training: the weight held as its codes, in units (whole, or one expert of a stack), with
    /// their residuals, moments and gradients; <see cref="Value"/> then has no storage and <see cref="Grad"/>,
    /// <see cref="M"/> and <see cref="V"/> are null. Null for every other weight.</summary>
    public Nvfp4Native? Native { get; init; }

    /// <summary>How <see cref="M"/> and <see cref="V"/> are held (packed unless f32; <see cref="ParameterSet.AllocateMoments"/>).</summary>
    public StateFormat MomentFormat { get; set; }

    /// <summary>A table read by rows (an embedding, a hashed n-gram table) or the output head: keeps f32 moments under a
    /// compact <c>--optimizer-state</c>, as bitsandbytes' StableEmbedding keeps 32-bit state. Its rows see sparse,
    /// widely ranging gradients (none at all for a token not in the batch), the case blockwise state handles worst.
    /// Marked by the model (<see cref="ParameterSet.KeepFullMoments"/>).</summary>
    public bool FullMoments { get; set; }

    /// <summary>What the optimiser updates: the master when there is one, else the weight itself.</summary>
    public Tensor Updated => Native is null ? Master ?? Var.Value
        : throw new InvalidOperationException($"'{Key}' is held as NVFP4 codes: it has no f32 copy to update");

    /// <summary>Sets <see cref="Value"/> from <see cref="Master"/> (clamping the master to its blocks' range).</summary>
    public void Round(IBackend backend)
    {
        if (Master is not null)
        {
            backend.Nvfp4Round(Master, Fp4Scales!, Fp4Global, Var.Value);
        }
    }

    public string Key => Ref.ObjectId + "/" + Ref.TensorName;
    public Tensor Value => Var.Value;
    public long Elements => Var.Value.Length;

    public void Dispose()
    {
        Native?.Dispose();
        Master?.Dispose();
        Fp4Scales?.Dispose();
        Var.Value.Dispose();
        Grad?.Dispose();
        M?.Dispose();
        V?.Dispose();
        Gram?.Dispose();
        Basis?.Dispose();
        RowV?.Dispose();
        RowW?.Dispose();
    }
}

/// <summary>Which weights a run trains: all by default, narrowed by patterns over the key.</summary>
public sealed class TrainSelection
{
    public IReadOnlyList<Regex> Include { get; init; } = Array.Empty<Regex>();
    public IReadOnlyList<Regex> Exclude { get; init; } = Array.Empty<Regex>();

    public bool Trains(string key) =>
        (Include.Count == 0 || Include.Any(r => r.IsMatch(key))) && !Exclude.Any(r => r.IsMatch(key));

    public static TrainSelection From(IEnumerable<string> include, IEnumerable<string> exclude) => new()
    {
        Include = include.Select(p => new Regex(p, RegexOptions.CultureInvariant)).ToList(),
        Exclude = exclude.Select(p => new Regex(p, RegexOptions.CultureInvariant)).ToList(),
    };
}

/// <summary>Every weight a plan reads, loaded once (shared weights, such as a tied
/// head, are one parameter) and widened to f32 on the backend.</summary>
public sealed partial class ParameterSet : IDisposable
{
    private readonly Dictionary<string, Parameter> _byKey = new(StringComparer.Ordinal);
    private readonly OperandStore _store;
    private readonly IBackend _backend;
    private readonly TrainSelection _selection;
    private readonly WeightPatch? _startPatch;
    internal Func<OperandRef, int, int, bool, WeightPatchEntry?, GpuEngine.FrozenBuffer?>? Borrow { get; init; }
    public long SharedBytes { get; private set; }
    internal Action<string>? ObserveLoad { get; set; }

    private GpuEngine.FrozenBuffer? Frozen(OperandRef operand, string key, int rows, int cols, bool native)
    {
        if (Borrow is null || _selection.Trains(key)) return null;
        WeightPatchEntry? expected = null;
        _startPatch?.TryGet(operand.ObjectId, operand.TensorName, out expected);
        return Borrow(operand, rows, cols, native, expected);
    }
    private readonly IReadOnlyDictionary<OperandRef, TensorSlice>? _slices;

    public ParameterSet(OperandStore store, IBackend backend, TrainSelection selection, WeightPatch? startPatch, bool nvfp4Aware = false,
        Nvfp4NativeSettings? native = null)
    {
        _store = store;
        _backend = backend;
        _selection = selection;
        _startPatch = startPatch;
        _nvfp4Aware = nvfp4Aware && native is null;
        _native = native;
    }

    private readonly bool _nvfp4Aware;
    private readonly Nvfp4NativeSettings? _native;

    /// <summary>Native NVFP4 training's settings; null when NVFP4 weights are widened (with or without awareness).</summary>
    public Nvfp4NativeSettings? NativeSettings => _native;

    /// <summary>A tensor-parallel node's weights: each operand in <paramref name="slices"/> is
    /// loaded as that slice of the stored tensor only (rows, columns, or elements of a
    /// vector), every other operand whole.</summary>
    public ParameterSet(OperandStore store, IBackend backend, TrainSelection selection, IReadOnlyDictionary<OperandRef, TensorSlice> slices,
        bool nvfp4Aware = false, Nvfp4NativeSettings? native = null)
        : this(store, backend, selection, startPatch: null, nvfp4Aware, native)
    {
        _slices = slices;
    }

    public IReadOnlyCollection<Parameter> All => _byKey.Values;
    public IEnumerable<Parameter> Trainable => _byKey.Values.Where(p => p.Trainable);

    public Parameter? Find(string key) => _byKey.TryGetValue(key, out var p) ? p : null;

    /// <summary>The weight as a <paramref name="rows"/> × <paramref name="cols"/> matrix
    /// (a vector is one row). The stored element count must match.</summary>
    public Var Get(OperandRef operand, int rows, int cols)
    {
        string key = operand.ObjectId + "/" + operand.TensorName;
        ObserveLoad?.Invoke(key);
        if (_byKey.TryGetValue(key, out var existing))
        {
            // Streamed training (Parameters.Stream.cs): the weight is made resident before anything reads it.
            Use?.Invoke(existing);
            if (existing.Elements == (long)rows * cols)
            {
                return existing.Var.Value.Rows == rows ? existing.Var : ViewOf(existing, rows, cols);
            }
            // A tied head over a padded table reads only its first rows: Linear limits that.
            if (existing.Value.Cols == cols && existing.Value.Rows >= rows)
            {
                return existing.Var;
            }
            throw new UnsupportedOperatorException($"'{key}' is read as {rows}x{cols} and as {existing.Value.Rows}x{existing.Value.Cols}");
        }
        if (_slices is not null && _slices.TryGetValue(operand, out var slice))
        {
            return LoadSlice(operand, key, slice, rows, cols);
        }
        if (NativeLayout(operand, key, rows, (long)rows * cols) is { } layout)
        {
            return Deferred ? GetDeferredNative(operand, key, layout, rows, cols) : LoadNative(operand, key, layout, rows, cols, slice: null);
        }
        if (Deferred)
        {
            return GetDeferred(operand, key, rows, cols);
        }
        if (Frozen(operand, key, rows, cols, false) is { } shared)
        {
            var borrowed = new Tensor(_backend, rows, cols, null, shared.Bfloat ? IntPtr.Zero : shared.Data)
            {
                Packed = shared.Bfloat ? shared.Data : IntPtr.Zero, Borrowed = true,
            };
            var frozen = new Parameter
            {
                Ref = operand, Shape = _store.ShapeOf(operand.ObjectId, operand.TensorName),
                Var = Var.Constant(borrowed), Trainable = false,
            };
            _byKey.Add(key, frozen);
            SharedBytes += borrowed.Length * (shared.Bfloat ? 2 : 4);
            return frozen.Var;
        }
        var resolved = _store.ResolveWidened(operand, SegmentRead.Once);
        var values = resolved.Values;
        long elements = values.LongLength;
        int storedRows = rows;
        int storedCols = cols;
        if (elements != (long)rows * cols)
        {
            // A padded table: more rows than the plan reads.
            if (resolved.Shape.Length == 2 && resolved.Shape[1] == cols && resolved.Shape[0] > rows)
            {
                storedRows = (int)resolved.Shape[0];
            }
            else
            {
                throw new UnsupportedOperatorException(
                    $"'{key}' holds {elements} values, read as {rows}x{cols}");
            }
        }
        if (_startPatch is not null && _startPatch.TryGet(operand.ObjectId, operand.TensorName, out var entry))
        {
            for (long i = 0; i < elements; i++)
            {
                values[i] += entry.Delta[i];
            }
        }
        var value = _backend.Alloc(storedRows, storedCols);
        _backend.Upload(value, values);
        bool trainable = _selection.Trains(key);
        Tensor? grad = trainable ? _backend.Zeros(storedRows, storedCols) : null;
        // A trained weight the container stores as NVFP4: trained against its own codes (see Parameter.Master).
        Tensor? master = null, scales = null;
        float global = 1f;
        if (trainable && Fp4ScalesOf(operand, key, elements, slice: null) is { } fp4)
        {
            (scales, global) = fp4;
            master = value;
            value = _backend.Alloc(storedRows, storedCols);
        }
        var parameter = new Parameter
        {
            Ref = operand,
            Shape = resolved.Shape,
            Var = trainable ? new Var(value, true, grad) : Var.Constant(value),
            Trainable = trainable,
            Grad = grad,
            Master = master,
            Fp4Scales = scales,
            Fp4Global = global,
        };
        parameter.Round(_backend);
        _byKey[key] = parameter;
        return storedRows == rows ? parameter.Var : parameter.Var;
    }

    /// <summary>
    /// A slice of a stored tensor as a <paramref name="rows"/> × <paramref name="cols"/>
    /// parameter, read without the rest of the tensor where it is a matrix: rows are one
    /// range of the segment (<see cref="OperandStore.ReadRowRange(OperandRef, long, int, float[])"/>),
    /// columns are gathered from blocks of rows. A vector (a bias) is read whole and cut.
    /// The values are widened by the same code as the whole tensor's.
    /// </summary>
    private Var LoadSlice(OperandRef operand, string key, TensorSlice slice, int rows, int cols)
    {
        var shape = _store.ShapeOf(operand.ObjectId, operand.TensorName);
        if (shape.Length == 2 && NativeLayout(operand, key, (int)shape[0], shape[0] * shape[1]) is { } layout)
        {
            return LoadNative(operand, key, layout, rows, cols, slice);
        }
        float[] values;
        if (shape.Length == 1)
        {
            if (slice.Columns || rows != 1 || cols != slice.Count || slice.Start < 0 || slice.Start + slice.Count > shape[0])
            {
                throw new UnsupportedOperatorException($"'{key}' [{shape[0]}]: {slice} read as {rows}x{cols}");
            }
            values = _store.ResolveWidened(operand, SegmentRead.Once).Values.AsSpan(slice.Start, slice.Count).ToArray();
        }
        else if (shape.Length == 2)
        {
            int fullRows = checked((int)shape[0]), fullCols = checked((int)shape[1]);
            int axis = slice.Columns ? fullCols : fullRows;
            int sliceRows = slice.Columns ? fullRows : slice.Count, sliceCols = slice.Columns ? slice.Count : fullCols;
            if (slice.Start < 0 || slice.Count < 1 || slice.Start + slice.Count > axis || sliceRows != rows || sliceCols != cols)
            {
                throw new UnsupportedOperatorException($"'{key}' [{fullRows}, {fullCols}]: {slice} read as {rows}x{cols}");
            }
            values = new float[(long)rows * cols];
            if (!slice.Columns)
            {
                _store.ReadRowRange(operand, slice.Start, slice.Count, values);
            }
            else
            {
                int block = Math.Max(1, Math.Min(fullRows, (16 << 20) / Math.Max(1, fullCols)));
                var buffer = new float[(long)block * fullCols];
                for (int r = 0; r < fullRows; r += block)
                {
                    int n = Math.Min(block, fullRows - r);
                    _store.ReadRowRange(operand, r, n, buffer);
                    for (int i = 0; i < n; i++)
                    {
                        Array.Copy(buffer, (long)i * fullCols + slice.Start, values, (long)(r + i) * cols, cols);
                    }
                }
            }
        }
        else
        {
            throw new UnsupportedOperatorException($"'{key}' [{string.Join(", ", shape)}] cannot be sliced");
        }
        var value = _backend.Alloc(rows, cols);
        _backend.Upload(value, values);
        bool trainable = _selection.Trains(key);
        Tensor? grad = trainable ? _backend.Zeros(rows, cols) : null;
        // An NVFP4 weight's slice trains against its codes like a whole one, with its share of the block scales.
        Tensor? master = null, scales = null;
        float global = 1f;
        if (trainable && shape.Length == 2 && Fp4ScalesOf(operand, key, shape[0] * shape[1], slice) is { } fp4)
        {
            (scales, global) = fp4;
            master = value;
            value = _backend.Alloc(rows, cols);
        }
        var parameter = new Parameter
        {
            Ref = operand,
            Shape = shape,
            Var = trainable ? new Var(value, true, grad) : Var.Constant(value),
            Trainable = trainable,
            Grad = grad,
            Slice = slice,
            Master = master,
            Fp4Scales = scales,
            Fp4Global = global,
        };
        parameter.Round(_backend);
        _byKey[key] = parameter;
        return parameter.Var;
    }

    /// <summary>
    /// For NVFP4-aware training: the container's E4M3 block scales of a weight it stores as NVFP4 (decoded, on the
    /// device, one per 16 values in the order of the weight as loaded) and its tensor scale; null when the run is
    /// not aware or the weight is not NVFP4. A slice takes its rows of the scales ([rows, cols/16]), or for a slice
    /// of columns each row's blocks within it: a column slice must start and end on a block of 16.
    /// </summary>
    private (Tensor Scales, float Global)? Fp4ScalesOf(OperandRef operand, string key, long elements, TensorSlice? slice)
    {
        if (!_nvfp4Aware || _store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once) is not { Mxfp4: false } layout ||
            (long)layout.Rows * layout.Cols != elements)
        {
            return null;
        }
        var raw = _store.ResolveRawFp4(operand.ObjectId, operand.TensorName, SegmentRead.Once)!.Value;
        int blocks = layout.Cols / Nvfp4Block;
        byte[] held;
        if (slice is not { } s)
        {
            held = raw.Scales;
        }
        else if (!s.Columns)
        {
            held = raw.Scales.AsSpan(s.Start * blocks, s.Count * blocks).ToArray();
        }
        else
        {
            if (s.Start % Nvfp4Block != 0 || s.Count % Nvfp4Block != 0)
            {
                throw new UnsupportedOperatorException(
                    $"'{key}': NVFP4-aware training needs a slice of columns on its blocks of {Nvfp4Block}, not {s} " +
                    "(--no-nvfp4-aware trains it as f32)");
            }
            int first = s.Start / Nvfp4Block, count = s.Count / Nvfp4Block;
            held = new byte[(long)layout.Rows * count];
            for (int r = 0; r < layout.Rows; r++)
            {
                Array.Copy(raw.Scales, (long)r * blocks + first, held, (long)r * count, count);
            }
        }
        var decoded = new float[held.Length];
        for (int i = 0; i < decoded.Length; i++)
        {
            decoded[i] = Amql.Safetensors.BitPattern.DecodeF8E4M3(held[i]);
        }
        var scales = _backend.Alloc(1, decoded.Length);
        _backend.Upload(scales, decoded);
        return (scales, raw.Global);
    }

    private const int Nvfp4Block = 16;

    /// <summary>The layout of a weight that native NVFP4 training holds as codes: stored NVFP4 (not MXFP4) of
    /// <paramref name="elements"/> values. Null when the run is not native or the weight is another form.</summary>
    private RawFp4Layout? NativeLayout(OperandRef operand, string key, int rows, long elements) =>
        _native is not null && rows > 1 && !_widened.Contains(key) &&
        _store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once) is { Mxfp4: false } layout &&
        (long)layout.Rows * layout.Cols == elements ? layout : null;

    private readonly HashSet<string> _widened = new();

    /// <summary>
    /// The weight as <see cref="Get"/> gives it, but never held as NVFP4 codes: for a weight read whole by something other
    /// than a projection (an embedding gathered by rows, the head's chunked product, a convolution kernel, a per-channel
    /// scale), which reads <see cref="Var.Value"/> itself. Under <c>--nvfp4 native</c> such a weight is widened (and
    /// trained, if it is, in f32). A vector (one row) is never held as codes either. The first read decides: a weight
    /// already held as codes is refused here by name.
    /// </summary>
    public Var GetWidened(OperandRef operand, int rows, int cols)
    {
        string key = operand.ObjectId + "/" + operand.TensorName;
        if (_byKey.TryGetValue(key, out var held) && held.Native is not null)
        {
            throw new NotSupportedException($"'{key}' is held as NVFP4 codes (--nvfp4 native) but is also read whole, not by a " +
                                            "projection: only Linear, LinearSlice and MatMul decode codes");
        }
        _widened.Add(key);
        return Get(operand, rows, cols);
    }

    /// <summary>
    /// A weight stored as NVFP4, held as its codes (one unit), trained or frozen: never widened. A slice (tensor
    /// parallelism) takes its rows of codes and scales, or for a slice of columns each row's bytes within it (which must
    /// start and end on a block of 16).
    /// </summary>
    private Var LoadNative(OperandRef operand, string key, RawFp4Layout layout, int rows, int cols, TensorSlice? slice)
    {
        WeightPatchEntry.NativeReplacement? replacement = null;
        if (_startPatch is not null && _startPatch.TryGet(operand.ObjectId, operand.TensorName, out var patch) &&
            ((replacement = patch.Native) is null || replacement.Rows != layout.Rows || replacement.Cols != layout.Cols ||
             replacement.Global != layout.Global))
        {
            throw new NotSupportedException($"'{key}' is held as NVFP4 codes (--nvfp4 native); a starting patch on it is not " +
                                            "taken: bake the patch into the container first");
        }
        if (slice is null && layout.Rows == rows && layout.Cols == cols &&
            Frozen(operand, key, rows, cols, true) is { } shared)
        {
            Tensor Bytes(IntPtr data, long length) =>
                new(_backend, 1, checked((int)(length / 4)), null, data) { Borrowed = true };
            var frozenUnit = new Nvfp4Unit
            {
                FirstRow = 0, Rows = rows, Cols = cols, Global = layout.Global,
                Codes = Bytes(shared.Data, layout.ElementBytes), Scales = Bytes(shared.Scales, layout.ScaleBytes),
            };
            var frozen = new Nvfp4Native { Key = key, Rows = rows, Cols = cols, Units = [frozenUnit] };
            var p = new Parameter
            {
                Ref = operand, Shape = _store.ShapeOf(operand.ObjectId, operand.TensorName),
                Var = Var.OfNative(_backend, frozen, rows, cols, false), Trainable = false, Native = frozen,
            };
            _byKey.Add(key, p);
            SharedBytes += layout.ElementBytes + layout.ScaleBytes;
            return p.Var;
        }
        var raw = replacement is null ? _store.ResolveRawFp4(operand.ObjectId, operand.TensorName, SegmentRead.Once) : null;
        byte[] codes = replacement?.Codes ?? raw!.Value.Elements, scales = replacement?.Scales ?? raw!.Value.Scales;
        int heldRows = layout.Rows, heldCols = layout.Cols;
        if (slice is { } s)
        {
            // A replacement has the layout's shape (checked above), so a slice cuts it as it would the stored codes.
            byte[] allCodes = codes, allScales = scales;
            int blocks = layout.Cols / Nvfp4Block;
            if (!s.Columns)
            {
                codes = allCodes.AsSpan((int)((long)s.Start * layout.Cols / 2), (int)((long)s.Count * layout.Cols / 2)).ToArray();
                scales = allScales.AsSpan(s.Start * blocks, s.Count * blocks).ToArray();
                heldRows = s.Count;
            }
            else
            {
                if (s.Start % Nvfp4Block != 0 || s.Count % Nvfp4Block != 0)
                {
                    throw new UnsupportedOperatorException(
                        $"'{key}': native NVFP4 training needs a slice of columns on its blocks of {Nvfp4Block}, not {s}");
                }
                codes = new byte[(long)layout.Rows * s.Count / 2];
                scales = new byte[(long)layout.Rows * s.Count / Nvfp4Block];
                for (int r = 0; r < layout.Rows; r++)
                {
                    Array.Copy(allCodes, (long)r * layout.Cols / 2 + s.Start / 2, codes, (long)r * s.Count / 2, s.Count / 2);
                    Array.Copy(allScales, (long)r * blocks + s.Start / Nvfp4Block, scales, (long)r * (s.Count / Nvfp4Block), s.Count / Nvfp4Block);
                }
                heldCols = s.Count;
            }
        }
        if ((long)heldRows * heldCols != (long)rows * cols)
        {
            throw new UnsupportedOperatorException($"'{key}' holds {heldRows}x{heldCols} NVFP4 values, read as {rows}x{cols}");
        }
        bool trainable = _selection.Trains(key);
        var unit = NewUnit(0, rows, cols, codes, scales, layout.Global, trainable);
        var native = new Nvfp4Native
        {
            Key = key, Rows = rows, Cols = cols, Units = [unit],
            Salt = slice is { } cut ? Nvfp4Codec.Mix(((ulong)(uint)cut.Start << 1 | (cut.Columns ? 1UL : 0UL)) + 0x51CE51CE) : 0,
        };
        var parameter = new Parameter
        {
            Ref = operand,
            Shape = _store.ShapeOf(operand.ObjectId, operand.TensorName),
            Var = Var.OfNative(_backend, native, rows, cols, trainable),
            Trainable = trainable,
            Slice = slice,
            Native = native,
        };
        _byKey[key] = parameter;
        return parameter.Var;
    }

    private Nvfp4Unit NewUnit(int firstRow, int rows, int cols, ReadOnlySpan<byte> codes, ReadOnlySpan<byte> scales, float global, bool trainable)
    {
        long elements = (long)rows * cols;
        var residual = trainable && _native!.Residual != Nvfp4Residual.None
            ? PackedBytes.Zeros(_backend, Nvfp4Unit.ResidualBytes(_native.Residual, elements)) : null;
        return new Nvfp4Unit
        {
            FirstRow = firstRow, Rows = rows, Cols = cols, Global = global, Residual = residual,
            Codes = PackedBytes.Upload(_backend, codes), Scales = PackedBytes.Upload(_backend, scales),
        };
    }

    /// <summary>
    /// A stack of experts (one tensor a projection, [experts, rows, cols]) as a <c>experts·rows</c> × cols weight. Native
    /// NVFP4 training holds a stack stored as NVFP4 (FP4 elements, an E4M3 scale per 16 and a global per expert of
    /// amax / denominator, as <see cref="PackedExpertStack"/> reads it) as its codes, one unit an expert, each with its
    /// own residual, moments and gradient, so an expert no token chose takes no step and holds no gradient or moments.
    /// Any other stack, or a run that is not native, is read as <see cref="Get"/> reads it.
    /// </summary>
    public Var GetPacked(PackedOperand packed, int experts, int rows, int cols)
    {
        var e = packed.Elements;
        string key = e.ObjectId + "/" + e.TensorName;
        ObserveLoad?.Invoke(key);
        if (_byKey.TryGetValue(key, out var existing))
        {
            if (existing.Native is null)
            {
                // Widened: as any weight, so a streamed run makes it resident before it is read (Parameters.Stream.cs).
                return Get(e, experts * rows, cols);
            }
            Use?.Invoke(existing);
            return existing.Var;
        }
        if (_native is null || _store.DtypeOf(e.ObjectId, e.TensorName) != Amql.Safetensors.Dtype.FP4)
        {
            return Get(e, experts * rows, cols);
        }
        if (_slices is not null && _slices.ContainsKey(e))
        {
            throw new NotSupportedException($"'{key}': native NVFP4 training does not slice a packed expert stack across nodes");
        }
        var scale = _store.Resolve(packed.Scale ?? throw new UnsupportedOperatorException($"'{key}' is FP4 without its block scales"), SegmentRead.Once);
        var amaxRead = _store.Resolve(packed.Amax ?? throw new UnsupportedOperatorException($"'{key}' is FP4 without its amax"), SegmentRead.Once);
        var amax = Amql.Safetensors.BitPattern.WidenToF32(amaxRead.Dtype, amaxRead.Payload);
        var den = _store.Resolve(packed.Denominator ?? throw new UnsupportedOperatorException($"'{key}' is FP4 without its denominator"), SegmentRead.Once);
        var denominator = Amql.Safetensors.BitPattern.WidenToF32(den.Dtype, den.Payload);
        var elements = _store.Resolve(e, SegmentRead.Once).Payload;
        long per = (long)rows * cols;
        if (cols % Nvfp4Block != 0 || elements.LongLength != experts * per / 2 || scale.Payload.LongLength != experts * per / Nvfp4Block ||
            amax.Length != experts || denominator.Length != 1)
        {
            throw new UnsupportedOperatorException($"'{key}': an NVFP4 stack of [{experts}, {rows}, {cols}] does not fit its {elements.LongLength} " +
                                                   $"element bytes, {scale.Payload.LongLength} scales, {amax.Length} amax and {denominator.Length} denominators");
        }
        if (_startPatch is not null && _startPatch.TryGet(e.ObjectId, e.TensorName, out var entry))
        {
            if (entry.Native is not { } replacement || !replacement.MatchesStack(experts, rows, cols,
                    scale.Payload, amax.Select(v => v / denominator[0]).ToArray()))
                throw new NotSupportedException($"'{key}' requires a matching native expert patch.");
            elements = replacement.Codes;
        }
        bool trainable = _selection.Trains(key);
        var units = new Nvfp4Unit[experts];
        for (int x = 0; x < experts; x++)
        {
            units[x] = NewUnit(x * rows, rows, cols, elements.AsSpan((int)(x * per / 2), (int)(per / 2)),
                scale.Payload.AsSpan((int)(x * per / Nvfp4Block), (int)(per / Nvfp4Block)), amax[x] / denominator[0], trainable);
        }
        var native = new Nvfp4Native { Key = key, Rows = experts * rows, Cols = cols, Units = units };
        var parameter = new Parameter
        {
            Ref = e,
            Shape = _store.ShapeOf(e.ObjectId, e.TensorName),
            Var = Var.OfNative(_backend, native, experts * rows, cols, trainable),
            Trainable = trainable,
            Native = native,
        };
        _byKey[key] = parameter;
        return parameter.Var;
    }

    private Var ViewOf(Parameter p, int rows, int cols)
    {
        if (p.Native is { } native)
        {
            // Decoded by element, so any shape of the same order reads it; rows must still fall within one unit.
            if (native.Units.Count != 1)
            {
                throw new UnsupportedOperatorException($"'{p.Key}' is held as {native.Units.Count} NVFP4 units and read as {rows}x{cols}");
            }
            return Var.OfNative(_backend, native, rows, cols, p.Trainable);
        }
        // The same weight read in another shape (a conv kernel as [channels, taps]).
        var view = p.Value.View(rows, cols);
        return p.Trainable ? new Var(view, true, p.Grad!.View(rows, cols)) : Var.Constant(view);
    }

    /// <summary>Allocates the optimiser moments (zeros) for every trained weight. A weight held natively as NVFP4
    /// keeps its moments in its units, made at their first step.</summary>
    public void AllocateMoments()
    {
        foreach (var p in Trainable.Where(p => p.Native is null))
        {
            // Streamed: storage-less shells, zeros until the stream first steps them (Parameters.Stream.cs).
            p.M ??= Deferred ? Shell(p.Value.Rows, p.Value.Cols) : _backend.Zeros(p.Value.Rows, p.Value.Cols);
            p.V ??= Deferred ? Shell(p.Value.Rows, p.Value.Cols) : _backend.Zeros(p.Value.Rows, p.Value.Cols);
        }
    }

    /// <summary>
    /// Allocates the moments in <paramref name="format"/> (<c>--optimizer-state</c>): every trained weight's, packed,
    /// except a weight of fewer than <see cref="CompactMinimum"/> elements, which keeps f32 (as bitsandbytes keeps
    /// small tensors at 32 bits). F32 is <see cref="AllocateMoments()"/>.
    /// </summary>
    public void AllocateMoments(StateFormat format)
    {
        if (format == StateFormat.F32)
        {
            AllocateMoments();
            return;
        }
        foreach (var p in Trainable.Where(p => p.Native is not null))
        {
            p.MomentFormat = format;   // its units make theirs at their first step
        }
        foreach (var p in Trainable.Where(p => p.Native is null))
        {
            // Streamed: storage-less shells, zeros until the stream first steps them (the stream makes them by the same rule).
            Tensor Make(int rows, int cols) => Deferred ? Shell(rows, cols) : _backend.Zeros(rows, cols);
            if (p.Elements < CompactMinimum || p.FullMoments)
            {
                p.M ??= Make(p.Value.Rows, p.Value.Cols);
                p.V ??= Make(p.Value.Rows, p.Value.Cols);
                continue;
            }
            p.MomentFormat = format;
            int packed = checked((int)Nvfp4Codec.PackedFloats(format, p.Elements));
            p.M ??= Make(1, packed);
            p.V ??= Make(1, packed);
        }
    }

    /// <summary>Marks <paramref name="operand"/>'s weight (once made) to keep f32 moments under a compact state format
    /// (<see cref="Parameter.FullMoments"/>). Native NVFP4 units always take the run's format.</summary>
    public void KeepFullMoments(OperandRef operand)
    {
        if (_byKey.TryGetValue(operand.ObjectId + "/" + operand.TensorName, out var p) && p.Native is null)
        {
            p.FullMoments = true;
        }
    }

    /// <summary>A weight below this many elements keeps f32 moments under a compact <see cref="StateFormat"/>.</summary>
    public const int CompactMinimum = 4096;

    public void ZeroGrads()
    {
        if (Deferred)
        {
            // Streamed: every gradient back to its implicit zeros, wherever it was held.
            ResetGrads?.Invoke();
            return;
        }
        foreach (var p in Trainable)
        {
            if (p.Native is { } native)
            {
                // A unit's gradient exists only once a backward reached it in the step.
                native.ReleaseGrads();
                continue;
            }
            _backend.Fill(p.Grad!, 0f);
        }
    }

    /// <summary>Every gradient of the step: each trained weight's, and each unit's of a native NVFP4 weight that a
    /// backward reached.</summary>
    public IEnumerable<Tensor> Gradients => Trainable.SelectMany(p =>
        p.Native is { } native ? native.Units.Where(u => u.Grad is not null).Select(u => u.Grad!) : [p.Grad!]);

    /// <summary>Weights held natively as NVFP4 codes (trained or frozen).</summary>
    public IEnumerable<Parameter> Native => All.Where(p => p.Native is not null);

    /// <summary>Weights trained against their NVFP4 codes (see <see cref="Parameter.Master"/>).</summary>
    public IEnumerable<Parameter> Nvfp4 => Trainable.Where(p => p.Master is not null);

    public long TrainableElements => Trainable.Sum(p => p.Elements);
    public long TotalElements => All.Sum(p => p.Elements);

    public void Dispose()
    {
        foreach (var p in _byKey.Values)
        {
            p.Dispose();
        }
        _byKey.Clear();
    }
}
