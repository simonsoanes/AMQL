using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// A weight's container origin, for streamed training: where its starting values come from (read when the stream
/// first needs them, not when the model is built).
/// </summary>
public sealed record ParameterOrigin(OperandRef Operand, int Rows, int Cols, bool Fp4);

public sealed partial class ParameterSet
{
    /// <summary>
    /// Streamed training (<see cref="ParameterStream"/>): every parameter is made as storage-less tensors (shells) with
    /// its shape, and nothing is read from the container until the stream needs it. The stream gives the shells storage
    /// when a weight is used and takes it back when it is evicted. Fixed when the set is made.
    /// </summary>
    internal bool Deferred { get; init; }

    /// <summary>Called whenever a weight is read through <see cref="Get"/> (streamed: the stream makes it resident).</summary>
    internal Action<Parameter>? Use { get; set; }

    /// <summary>Streamed: puts every gradient back to its implicit zeros (<see cref="ZeroGrads"/>).</summary>
    internal Action? ResetGrads { get; set; }

    /// <summary>The name of the unit weights first touched now belong to (the model sets it as it loads: the
    /// embedding, a layer, an expert of a layer, the final norm, the head). Read by the stream's plan.</summary>
    internal string Scope { get; set; } = "outer";

    private readonly Dictionary<string, string> _scopeOf = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ParameterOrigin> _origins = new(StringComparer.Ordinal);

    /// <summary>The unit a weight was first touched in (see <see cref="Scope"/>).</summary>
    internal string ScopeOf(Parameter p) => _scopeOf.TryGetValue(p.Key, out var s) ? s : "outer";

    internal ParameterOrigin OriginOf(Parameter p) => _origins[p.Key];

    /// <summary>A storage-less tensor of this shape on the backend (a shell the stream fills).</summary>
    internal Tensor Shell(int rows, int cols) => new(_backend, rows, cols, null, IntPtr.Zero);

    /// <summary>
    /// <see cref="Get"/> for a streamed set: the parameter as shells, its shape and NVFP4 layout read from the
    /// container's directory only. The values are read later by <see cref="SourceValues"/> and <see cref="SourceScales"/>,
    /// with the same code (and the same starting patch) as a resident load.
    /// </summary>
    private Var GetDeferred(OperandRef operand, string key, int rows, int cols)
    {
        var shape = _store.ShapeOf(operand.ObjectId, operand.TensorName);
        long elements = shape.Aggregate(1L, (a, d) => a * d);
        int storedRows = rows, storedCols = cols;
        if (elements != (long)rows * cols)
        {
            if (shape.Length == 2 && shape[1] == cols && shape[0] > rows)
            {
                storedRows = (int)shape[0];
            }
            else
            {
                throw new UnsupportedOperatorException($"'{key}' holds {elements} values, read as {rows}x{cols}");
            }
        }
        bool trainable = _selection.Trains(key);
        var value = Shell(storedRows, storedCols);
        Tensor? grad = trainable ? Shell(storedRows, storedCols) : null;
        Tensor? master = null, scales = null;
        float global = 1f;
        bool fp4 = trainable && _nvfp4Aware &&
                   _store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once) is { Mxfp4: false } layout &&
                   (long)layout.Rows * layout.Cols == elements;
        if (fp4)
        {
            global = _store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once)!.Value.Global;
            master = value;
            value = Shell(storedRows, storedCols);
            scales = Shell(1, checked((int)(elements / Nvfp4Block)));
        }
        var parameter = new Parameter
        {
            Ref = operand,
            Shape = shape,
            Var = trainable ? new Var(value, true, grad) : Var.Constant(value),
            Trainable = trainable,
            Grad = grad,
            Master = master,
            Fp4Scales = scales,
            Fp4Global = global,
        };
        _byKey[key] = parameter;
        _scopeOf[key] = Scope;
        _origins[key] = new ParameterOrigin(operand, storedRows, storedCols, fp4);
        Use?.Invoke(parameter);
        return parameter.Var;
    }

    /// <summary>
    /// The starting values of a streamed weight as a resident load reads them: widened from the container, with the
    /// starting patch added. For an NVFP4-aware weight these are its master's.
    /// </summary>
    /// <summary>Whether the run's starting patch changes this weight (its starting values are not the container's).</summary>
    internal bool StartPatched(Parameter p) =>
        _startPatch is not null && _startPatch.TryGet(OriginOf(p).Operand.ObjectId, OriginOf(p).Operand.TensorName, out _);

    internal float[] SourceValues(Parameter p)
    {
        var o = OriginOf(p);
        var values = _store.ResolveWidened(o.Operand, SegmentRead.Once).Values;
        if (values.LongLength != (long)o.Rows * o.Cols)
        {
            throw new InvalidDataException($"'{p.Key}': the container holds {values.LongLength} values, the plan {o.Rows}x{o.Cols}");
        }
        if (_startPatch is not null && _startPatch.TryGet(o.Operand.ObjectId, o.Operand.TensorName, out var entry))
        {
            for (long i = 0; i < values.LongLength; i++)
            {
                values[i] += entry.Delta[i];
            }
        }
        return values;
    }

    /// <summary>An NVFP4-aware weight's decoded E4M3 block scales, as a resident load decodes them.</summary>
    internal float[] SourceScales(Parameter p)
    {
        var o = OriginOf(p);
        var raw = _store.ResolveRawFp4(o.Operand.ObjectId, o.Operand.TensorName, SegmentRead.Once)!.Value;
        var decoded = new float[raw.Scales.Length];
        for (int i = 0; i < decoded.Length; i++)
        {
            decoded[i] = Amql.Safetensors.BitPattern.DecodeF8E4M3(raw.Scales[i]);
        }
        return decoded;
    }
}
