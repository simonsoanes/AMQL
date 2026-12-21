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

    /// <summary>What the optimiser updates: the master when there is one, else the weight itself.</summary>
    public Tensor Updated => Master ?? Var.Value;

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
    private readonly IReadOnlyDictionary<OperandRef, TensorSlice>? _slices;

    public ParameterSet(OperandStore store, IBackend backend, TrainSelection selection, WeightPatch? startPatch, bool nvfp4Aware = false)
    {
        _store = store;
        _backend = backend;
        _selection = selection;
        _startPatch = startPatch;
        _nvfp4Aware = nvfp4Aware;
    }

    private readonly bool _nvfp4Aware;

    /// <summary>A tensor-parallel node's weights: each operand in <paramref name="slices"/> is
    /// loaded as that slice of the stored tensor only (rows, columns, or elements of a
    /// vector), every other operand whole.</summary>
    public ParameterSet(OperandStore store, IBackend backend, TrainSelection selection, IReadOnlyDictionary<OperandRef, TensorSlice> slices,
        bool nvfp4Aware = false)
        : this(store, backend, selection, startPatch: null, nvfp4Aware)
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
        if (Deferred)
        {
            return GetDeferred(operand, key, rows, cols);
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

    private static Var ViewOf(Parameter p, int rows, int cols)
    {
        // The same weight read in another shape (a conv kernel as [channels, taps]).
        var view = p.Value.View(rows, cols);
        return p.Trainable ? new Var(view, true, p.Grad!.View(rows, cols)) : Var.Constant(view);
    }

    /// <summary>Allocates the optimiser moments (zeros) for every trained weight.</summary>
    public void AllocateMoments()
    {
        foreach (var p in Trainable)
        {
            // Streamed: storage-less shells, zeros until the stream first steps them (Parameters.Stream.cs).
            p.M ??= Deferred ? Shell(p.Value.Rows, p.Value.Cols) : _backend.Zeros(p.Value.Rows, p.Value.Cols);
            p.V ??= Deferred ? Shell(p.Value.Rows, p.Value.Cols) : _backend.Zeros(p.Value.Rows, p.Value.Cols);
        }
    }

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
            _backend.Fill(p.Grad!, 0f);
        }
    }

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
