using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Train;

// Checkpoints of native NVFP4 training and of compact optimiser states (docs/training.md, "Native NVFP4 training").
// A native weight is saved as its codes (U8, the units' bytes one after another), with the block scales and globals
// beside them (so a patch can be made from the checkpoint alone); its residual and moments go into the optimiser file
// the same way, a unit that has taken no step written as zeros. A compact moment is saved as its packed bytes.
public sealed partial class Trainer
{
    public const string Nvfp4NativeKey = "nvfp4_native";
    public const string Nvfp4ScalesPrefix = "nvfp4-scales:";
    public const string Nvfp4GlobalPrefix = "nvfp4-global:";
    public const string StateFormatKey = "state_format";

    /// <summary>Read the portable patch and its own resident checkpoint together.
    /// Only native matrices whose original scales match can bypass the F32 delta.</summary>
    public static WeightPatch ServingPatch(string path, string checkpoint, OperandStore store)
    {
        using var file = SafetensorsFile.Open(Path.Combine(checkpoint, WeightsFile));
        return WeightPatch.Load(path, (operand, shape) =>
        {
            string key = operand.ObjectId + "/" + operand.TensorName;
            if (!file.Tensors.TryGetValue(key, out var info) || info.Dtype != Dtype.U8 ||
                store.ResolveRawFp4(operand.ObjectId, operand.TensorName, SegmentRead.Once) is not { Mxfp4: false } raw ||
                !shape.AsSpan().SequenceEqual(store.ShapeOf(operand.ObjectId, operand.TensorName))) return null;

            var globals = file.DecodeF32(file.Tensors[Nvfp4GlobalPrefix + key]);
            if (globals.Length != 1 || globals[0] != raw.Global ||
                !file.ReadBytes(file.Tensors[Nvfp4ScalesPrefix + key]).AsSpan().SequenceEqual(raw.Scales)) return null;
            var codes = file.ReadBytes(info);
            if (codes.Length != raw.Elements.Length || codes.LongLength * 2 != (long)raw.Rows * raw.Cols ||
                raw.Scales.LongLength * 16 != (long)raw.Rows * raw.Cols) return null;
            bool unchanged = codes.AsSpan().SequenceEqual(raw.Elements);
            if (unchanged) codes = raw.Elements;
            // Capture only arrays, never the store or a file owned by the run.
            var difference = new Lazy<float[]>(() =>
            {
                var values = DecodeHost(codes, raw.Scales, globals);
                for (long i = 0; i < values.LongLength; i++)
                    values[i] -= Nvfp4Codec.Decode(raw.Elements, raw.Scales, raw.Global, default, Nvfp4Residual.None, i);
                return values;
            });
            return WeightPatchEntry.FromNative(operand, shape, new(codes, raw.Scales, raw.Global, raw.Rows, raw.Cols,
                raw.Elements, difference));
        });
    }

    private static List<TensorFileWriter.Entry> WeightEntries(IReadOnlyList<Parameter> trainable)
    {
        var entries = new List<TensorFileWriter.Entry>();
        foreach (var p in trainable)
        {
            if (p.Native is { } native)
            {
                entries.Add(TensorFileWriter.Entry.U8(p.Key, native.Elements / 2,
                    () => Concat(native.Units.Select(u => PackedBytes.Download(u.Codes, u.CodeBytes)))));
                entries.Add(TensorFileWriter.Entry.U8(Nvfp4ScalesPrefix + p.Key, native.Elements / Nvfp4Codec.Block,
                    () => Concat(native.Units.Select(u => PackedBytes.Download(u.Scales, u.ScaleBytes)))));
                entries.Add(new TensorFileWriter.Entry(Nvfp4GlobalPrefix + p.Key, [native.Units.Count],
                    () => native.Units.Select(u => u.Global).ToArray()));
                continue;
            }
            entries.Add(new TensorFileWriter.Entry(p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => p.Updated.ToArray()));
        }
        return entries;
    }

    private List<TensorFileWriter.Entry> AdamWEntries(IReadOnlyList<Parameter> trainable)
    {
        var entries = new List<TensorFileWriter.Entry>();
        var residual = _model.Parameters.NativeSettings?.Residual ?? Nvfp4Residual.None;
        foreach (var p in trainable)
        {
            if (p.Native is { } native)
            {
                long state = native.Units.Sum(u => 4 * Nvfp4Codec.PackedFloats(O.OptimizerState, u.Elements));
                entries.Add(TensorFileWriter.Entry.U8("m:" + p.Key, state, () => Concat(native.Units.Select(u => UnitState(u, u.M)))));
                entries.Add(TensorFileWriter.Entry.U8("v:" + p.Key, state, () => Concat(native.Units.Select(u => UnitState(u, u.V)))));
                if (residual != Nvfp4Residual.None)
                {
                    entries.Add(TensorFileWriter.Entry.U8("r:" + p.Key, Nvfp4Unit.ResidualBytes(residual, native.Elements),
                        () => Concat(native.Units.Select(u => PackedBytes.Download(u.Residual!, Nvfp4Unit.ResidualBytes(residual, u.Elements))))));
                }
                continue;
            }
            if (p.MomentFormat != StateFormat.F32)
            {
                long bytes = 4 * Nvfp4Codec.PackedFloats(p.MomentFormat, p.Elements);
                entries.Add(TensorFileWriter.Entry.U8("m:" + p.Key, bytes, () => PackedBytes.Download(p.M!, bytes)));
                entries.Add(TensorFileWriter.Entry.U8("v:" + p.Key, bytes, () => PackedBytes.Download(p.V!, bytes)));
                continue;
            }
            entries.Add(new TensorFileWriter.Entry("m:" + p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => p.M!.ToArray()));
            entries.Add(new TensorFileWriter.Entry("v:" + p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => p.V!.ToArray()));
        }
        return entries;

        byte[] UnitState(Nvfp4Unit u, Tensor? t)
        {
            long bytes = 4 * Nvfp4Codec.PackedFloats(O.OptimizerState, u.Elements);
            return t is null ? new byte[bytes] : PackedBytes.Download(t, bytes);
        }
    }

    private Dictionary<string, string> AdamWMetadata()
    {
        var meta = new Dictionary<string, string> { ["format"] = "amql-train-adamw-v1" };
        if (O.OptimizerState != StateFormat.F32)
        {
            meta[StateFormatKey] = O.OptimizerState.ToString();
        }
        if (_model.Parameters.NativeSettings is { } native)
        {
            meta[Nvfp4NativeKey] = "true";
            meta[StateFormatKey] = O.OptimizerState.ToString();
            meta["nvfp4_residual"] = native.Residual.ToString();
        }
        return meta;
    }

    private static StateFormat StateFormatOf(SafetensorsFile file) =>
        file.Metadata is { } meta && meta.TryGetValue(StateFormatKey, out var f) ? Enum.Parse<StateFormat>(f) : StateFormat.F32;

    private static byte[] Concat(IEnumerable<byte[]> parts)
    {
        var list = parts.ToList();
        var all = new byte[list.Sum(p => p.LongLength)];
        long at = 0;
        foreach (var part in list)
        {
            part.CopyTo(all, at);
            at += part.LongLength;
        }
        return all;
    }

    /// <summary>A native weight's codes, residual and moments from a checkpoint, unit by unit.</summary>
    private static void RestoreNative(TrainableModel model, Parameter p, SafetensorsFile weights, SafetensorsFile? optimizer)
    {
        var native = p.Native!;
        var codes = weights.ReadBytes(weights.Tensors[p.Key]);
        if (codes.LongLength != native.Elements / 2)
        {
            throw new InvalidDataException($"'{p.Key}': the checkpoint holds {codes.LongLength} bytes of codes, the weight {native.Elements / 2}");
        }
        var residualKind = model.Parameters.NativeSettings!.Residual;
        var format = optimizer is null ? StateFormat.F32 : StateFormatOf(optimizer);
        byte[]? residual = optimizer is not null && optimizer.Tensors.TryGetValue("r:" + p.Key, out var ri) ? optimizer.ReadBytes(ri) : null;
        byte[]? m = optimizer is not null && optimizer.Tensors.TryGetValue("m:" + p.Key, out var mi) ? optimizer.ReadBytes(mi) : null;
        byte[]? v = optimizer is not null && optimizer.Tensors.TryGetValue("v:" + p.Key, out var vi) ? optimizer.ReadBytes(vi) : null;
        if (optimizer is not null && residualKind != Nvfp4Residual.None && residual is null)
        {
            throw new InvalidDataException($"'{p.Key}': the run keeps a residual but the checkpoint has none");
        }
        long codeAt = 0, residualAt = 0, stateAt = 0;
        foreach (var u in native.Units)
        {
            long rb = Nvfp4Unit.ResidualBytes(residualKind, u.Elements);
            long sb = 4 * Nvfp4Codec.PackedFloats(format, u.Elements);
            u.Load(model.Backend, codes.AsSpan((int)codeAt, (int)u.CodeBytes),
                residual is null ? default : residual.AsSpan((int)residualAt, (int)rb),
                m is null ? default : m.AsSpan((int)stateAt, (int)sb),
                v is null ? default : v.AsSpan((int)stateAt, (int)sb));
            codeAt += u.CodeBytes;
            residualAt += rb;
            stateAt += sb;
        }
    }

    /// <summary>Codes decoded on the host, the elements split evenly over the globals (one a unit).</summary>
    internal static float[] DecodeHost(ReadOnlySpan<byte> codes, ReadOnlySpan<byte> scales, IReadOnlyList<float> globals)
    {
        var values = new float[codes.Length * 2L];
        long perUnit = values.LongLength / globals.Count;
        for (long j = 0; j < values.LongLength; j++)
        {
            values[j] = Nvfp4Codec.Decode(codes, scales, globals[(int)(j / perUnit)], default, Nvfp4Residual.None, j);
        }
        return values;
    }

    /// <summary>A native weight as the container stores it: its own codes, read raw, decoded under the trained weight's
    /// scales and globals (training does not change them), so an element the training did not move has a delta of
    /// exactly zero.</summary>
    internal static float[] ContainerValues(OperandStore store, OperandRef operand, ReadOnlySpan<byte> scales, IReadOnlyList<float> globals)
    {
        var codes = store.Resolve(operand, SegmentRead.Once).Payload;
        if (codes.LongLength != scales.Length * (long)Nvfp4Codec.Block / 2)
        {
            throw new InvalidDataException($"'{operand.ObjectId}/{operand.TensorName}': the container holds {codes.LongLength * 2} FP4 values, " +
                                           $"the training {scales.Length * (long)Nvfp4Codec.Block}");
        }
        return DecodeHost(codes, scales, globals);
    }

    /// <summary>A native weight's codes, scales and globals, from the backend.</summary>
    private static (byte[] Codes, byte[] Scales, float[] Globals) NativeBytes(Nvfp4Native native) =>
        (Concat(native.Units.Select(u => PackedBytes.Download(u.Codes, u.CodeBytes))),
            Concat(native.Units.Select(u => PackedBytes.Download(u.Scales, u.ScaleBytes))),
            native.Units.Select(u => u.Global).ToArray());
}
