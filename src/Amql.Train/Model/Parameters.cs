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

    /// <summary>The part of the stored tensor this node holds under tensor parallelism
    /// (<see cref="Shape"/> is then the whole stored tensor's); null holds all of it.</summary>
    public TensorSlice? Slice { get; init; }

    public string Key => Ref.ObjectId + "/" + Ref.TensorName;
    public Tensor Value => Var.Value;
    public long Elements => Var.Value.Length;

    public void Dispose()
    {
        Var.Value.Dispose();
        Grad?.Dispose();
        M?.Dispose();
        V?.Dispose();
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
public sealed class ParameterSet : IDisposable
{
    private readonly Dictionary<string, Parameter> _byKey = new(StringComparer.Ordinal);
    private readonly OperandStore _store;
    private readonly IBackend _backend;
    private readonly TrainSelection _selection;
    private readonly WeightPatch? _startPatch;
    private readonly IReadOnlyDictionary<OperandRef, TensorSlice>? _slices;

    public ParameterSet(OperandStore store, IBackend backend, TrainSelection selection, WeightPatch? startPatch)
    {
        _store = store;
        _backend = backend;
        _selection = selection;
        _startPatch = startPatch;
    }

    /// <summary>A tensor-parallel node's weights: each operand in <paramref name="slices"/> is
    /// loaded as that slice of the stored tensor only (rows, columns, or elements of a
    /// vector), every other operand whole.</summary>
    public ParameterSet(OperandStore store, IBackend backend, TrainSelection selection, IReadOnlyDictionary<OperandRef, TensorSlice> slices)
        : this(store, backend, selection, startPatch: null)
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
        var parameter = new Parameter
        {
            Ref = operand,
            Shape = resolved.Shape,
            Var = trainable ? new Var(value, true, grad) : Var.Constant(value),
            Trainable = trainable,
            Grad = grad,
        };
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
        var parameter = new Parameter
        {
            Ref = operand,
            Shape = shape,
            Var = trainable ? new Var(value, true, grad) : Var.Constant(value),
            Trainable = trainable,
            Grad = grad,
            Slice = slice,
        };
        _byKey[key] = parameter;
        return parameter.Var;
    }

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
            p.M ??= _backend.Zeros(p.Value.Rows, p.Value.Cols);
            p.V ??= _backend.Zeros(p.Value.Rows, p.Value.Cols);
        }
    }

    public void ZeroGrads()
    {
        foreach (var p in Trainable)
        {
            _backend.Fill(p.Grad!, 0f);
        }
    }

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
