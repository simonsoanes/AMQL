using System.Globalization;
using System.Text.Json.Nodes;
using Amql.Safetensors;

namespace Amql.Inference.Distributed;

/// <summary>
/// A weight patch as a cluster sends it to its nodes (at the join, <see cref="TpMessage.PatchChunk"/>, and when it
/// changes while the model serves): one safetensors file's bytes, checked by
/// their hash. A patch composed from LoRA adapters (<see cref="WeightPatch.Factors"/>) goes as its low-rank factors
/// (<c>amql-lora-set-v1</c>: each update's A and B, scale and weight, in the order they were added), and each node
/// composes the same patch from them (<see cref="LoraAdapter.ComposeUpdates"/>, bit for bit: the same sums in the same
/// order); any other patch goes as its dense deltas (<c>amql-patch-v1</c>, as <c>--patch</c> files are).
/// </summary>
public static class TpPatchWire
{
    public const string LoraSetFormat = "amql-lora-set-v1";

    /// <summary>The bytes that stand for <paramref name="patch"/>; null for none.</summary>
    public static byte[]? Encode(WeightPatch? patch)
    {
        if (patch is null)
        {
            return null;
        }
        string file = Path.Combine(Path.GetTempPath(), $"amql-tp-patch-{Guid.NewGuid():N}.safetensors");
        try
        {
            if (patch.Factors is { Count: > 0 } factors)
            {
                var listed = new JsonArray();
                var tensors = new List<TensorPayload>();
                for (int i = 0; i < factors.Count; i++)
                {
                    var (t, weight) = factors[i];
                    listed.Add(new JsonObject
                    {
                        ["object_id"] = t.ObjectId, ["tensor_name"] = t.TensorName, ["rows"] = t.Rows, ["cols"] = t.Cols,
                        ["rank"] = t.Rank, ["scale"] = t.Scale, ["weight"] = weight,
                    });
                    tensors.Add(new TensorPayload { Name = $"a.{i}", Dtype = Dtype.F32, Shape = [t.Rank, t.Cols], Data = Bytes(t.A) });
                    tensors.Add(new TensorPayload { Name = $"b.{i}", Dtype = Dtype.F32, Shape = [t.Rows, t.Rank], Data = Bytes(t.B) });
                }
                SafetensorsWriter.Write(file, tensors, new Dictionary<string, string>
                {
                    ["format"] = LoraSetFormat,
                    ["updates"] = listed.ToJsonString(),
                });
            }
            else
            {
                WeightPatch.Save(file, patch.Entries, patch.Model, patch.KeepStoredPrecision);
            }
            return File.ReadAllBytes(file);
        }
        finally
        {
            Delete(file);
        }
    }

    /// <summary>The patch <paramref name="bytes"/> stand for (as <see cref="Encode"/> wrote them, or an
    /// <c>amql-patch-v1</c> file's bytes); null for none.</summary>
    public static WeightPatch? Decode(byte[]? bytes)
    {
        if (bytes is null || bytes.Length == 0)
        {
            return null;
        }
        string file = Path.Combine(Path.GetTempPath(), $"amql-tp-patch-{Guid.NewGuid():N}.safetensors");
        try
        {
            File.WriteAllBytes(file, bytes);
            string? format;
            string? updates;
            using (var read = SafetensorsFile.Open(file))
            {
                format = read.Metadata?.GetValueOrDefault("format");
                updates = read.Metadata?.GetValueOrDefault("updates");
                if (format == LoraSetFormat)
                {
                    var list = JsonNode.Parse(updates ?? throw new InvalidDataException("a LoRA set lists no updates"))!.AsArray();
                    var factors = new List<(LoraTargetWeights, double)>(list.Count);
                    for (int i = 0; i < list.Count; i++)
                    {
                        var u = list[i]!.AsObject();
                        long rows = (long)u["rows"]!, cols = (long)u["cols"]!;
                        int rank = (int)u["rank"]!;
                        var a = read.DecodeF32($"a.{i}");
                        var b = read.DecodeF32($"b.{i}");
                        if (a.LongLength != rank * cols || b.LongLength != rows * rank)
                        {
                            throw new InvalidDataException($"a LoRA set's update {i.ToString(CultureInfo.InvariantCulture)} has factors of the wrong size");
                        }
                        factors.Add((new LoraTargetWeights((string)u["object_id"]!, (string)u["tensor_name"]!, rows, cols, rank, (double)u["scale"]!, a, b),
                            (double)u["weight"]!));
                    }
                    return LoraAdapter.ComposeUpdates(factors);
                }
            }
            return WeightPatch.Load(file);   // read whole: nothing maps the file after
        }
        finally
        {
            Delete(file);
        }
    }

    private static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.LongLength * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static void Delete(string file)
    {
        try
        {
            File.Delete(file);
        }
        catch (IOException)
        {
            // Left in the temp folder.
        }
        catch (UnauthorizedAccessException)
        {
            // Left in the temp folder.
        }
    }
}
