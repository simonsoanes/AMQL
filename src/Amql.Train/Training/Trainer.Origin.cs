using System.Security.Cryptography;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>The immutable inputs to a run. TrainState.Options carries the parameter selection.</summary>
public sealed record TrainingOrigin(string BaseHash, string Component, string? Fingerprint,
    string? OverlayHash, string? PatchModel, bool KeepStoredPrecision);

public sealed partial class Trainer
{
    private const string OriginFile = "training-start.safetensors";

    private static string Digest(string file)
    {
        using var input = File.OpenRead(file);
        return Convert.ToHexString(SHA256.HashData(input));
    }

    // Store the composite overlay once, including frozen and tied parameters.
    // Native replacements only need the codes: the base fixes scales and globals.
    public static TrainingOrigin SaveOrigin(string dir, string baseHash, string component, string? fingerprint, WeightPatch? patch)
    {
        string? hash = null;
        if (patch is not null && patch.Entries.Count > 0)
        {
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, OriginFile);
            var entries = patch.Entries.OrderBy(e => e.Key, StringComparer.Ordinal).Select(e =>
                e.Native is { } n ? TensorFileWriter.Entry.U8(e.Key, n.Codes.LongLength, () => n.Codes)
                : new TensorFileWriter.Entry(e.Key, e.Shape, () => e.Delta)).ToList();
            foreach (var e in patch.Entries)
            {
                if (e.Native is not { ExpertGlobals: { } factors } packed) continue;
                entries.Add(TensorFileWriter.Entry.U8(Nvfp4ScalesPrefix + e.Key, packed.Scales.LongLength, () => packed.Scales));
                entries.Add(new TensorFileWriter.Entry(Nvfp4GlobalPrefix + e.Key, [factors.Length], () => factors));
            }
            TensorFileWriter.Write(path + ".partial", entries, new Dictionary<string, string> { ["format"] = "amql-training-start-v1" });
            hash = Digest(path + ".partial");
            File.Move(path + ".partial", path, overwrite: true);
        }
        return new(baseHash, component, fingerprint, hash, patch?.Model, patch?.KeepStoredPrecision == true);
    }

    public static WeightPatch? RestoreOrigin(string dir, string checkpoint, TrainingOrigin origin,
        string baseHash, string component, OperandStore store, Optimizer optimizer)
    {
        if (origin.BaseHash != baseHash || origin.Component != component)
            throw new InvalidDataException("The checkpoint was trained on different container weights or a different component.");
        if (!IsStreamed(checkpoint) && optimizer is not (Optimizer.Sgd or Optimizer.Sven) &&
            !File.Exists(Path.Combine(checkpoint, OptimizerFile)))
            throw new InvalidDataException("The training checkpoint is missing its optimiser state.");
        if (origin.OverlayHash is null) return null;
        string path = Path.Combine(dir, OriginFile);
        if (!File.Exists(path) || Digest(path) != origin.OverlayHash)
            throw new InvalidDataException("The starting weights of this run are missing or changed. Restore training-start.safetensors from the original run.");
        using var file = SafetensorsFile.Open(path);
        var entries = new List<WeightPatchEntry>();
        foreach (string key in file.TensorNames)
        {
            if (key.StartsWith(Nvfp4ScalesPrefix, StringComparison.Ordinal) || key.StartsWith(Nvfp4GlobalPrefix, StringComparison.Ordinal)) continue;
            int slash = key.IndexOf('/');
            if (slash <= 0 || slash == key.Length - 1) throw new InvalidDataException($"Invalid starting weight '{key}'.");
            var op = new OperandRef(key[..slash], key[(slash + 1)..]);
            var shape = store.ShapeOf(op.ObjectId, op.TensorName);
            var info = file.GetTensor(key);
            if (info.Dtype == Dtype.F32 && info.Shape.AsSpan().SequenceEqual(shape))
                entries.Add(new WeightPatchEntry(op.ObjectId, op.TensorName, shape, file.DecodeF32(info)));
            else if (info.Dtype == Dtype.U8 && shape.Length == 3)
                entries.Add(PackedEntry(store, op, shape, file.ReadBytes(info),
                    file.ReadBytes(file.GetTensor(Nvfp4ScalesPrefix + key)), file.DecodeF32(file.GetTensor(Nvfp4GlobalPrefix + key))));
            else if (info.Dtype == Dtype.U8 &&
                     store.ResolveRawFp4(op.ObjectId, op.TensorName, SegmentRead.Once) is { Mxfp4: false } raw)
                entries.Add(NativeEntry(op, shape, file.ReadBytes(info), raw));
            else throw new InvalidDataException($"The starting weight '{key}' no longer matches its container.");
        }
        return WeightPatch.FromEntries(entries, origin.PatchModel, origin.KeepStoredPrecision);
    }

    private static WeightPatchEntry NativeEntry(OperandRef operand, long[] shape, byte[] codes,
        (byte[] Elements, byte[] Scales, float Global, bool Mxfp4, int Rows, int Cols) raw)
    {
        if (codes.Length != raw.Elements.Length || codes.LongLength * 2 != (long)raw.Rows * raw.Cols ||
            raw.Scales.LongLength * 16 != (long)raw.Rows * raw.Cols)
            throw new InvalidDataException($"Invalid native starting weight '{operand.TensorName}'.");
        if (codes.AsSpan().SequenceEqual(raw.Elements)) codes = raw.Elements;
        var difference = new Lazy<float[]>(() =>
        {
            var values = DecodeHost(codes, raw.Scales, [raw.Global]);
            for (long i = 0; i < values.LongLength; i++)
                values[i] -= Nvfp4Codec.Decode(raw.Elements, raw.Scales, raw.Global, default, Nvfp4Residual.None, i);
            return values;
        });
        return WeightPatchEntry.FromNative(operand, shape, new(codes, raw.Scales, raw.Global, raw.Rows, raw.Cols,
            raw.Elements, difference));
    }
}
