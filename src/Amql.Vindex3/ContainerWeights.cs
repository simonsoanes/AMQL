using System.Text.Json;

namespace Amql.Vindex3;

/// <summary>What a container's weights are stored as, from its index and segment headers alone.</summary>
public static class ContainerWeights
{
    /// <summary>
    /// Whether any segment of the container at <paramref name="dir"/> holds an NVFP4 weight: FP4
    /// elements with an E4M3 <c>{name}_scale</c> beside them. Reads only headers. Training on such a
    /// container keeps its result as a patch unless told otherwise, because a delta much smaller than
    /// half an NVFP4 step rounds away when written back as FP4 codes. False when there is no index.
    /// </summary>
    public static bool HoldsNvfp4(string dir)
    {
        var indexPath = Path.Combine(dir, "index.json");
        if (!File.Exists(indexPath))
        {
            return false;
        }
        using var index = JsonDocument.Parse(File.ReadAllText(indexPath));
        if (!index.RootElement.TryGetProperty("representations", out var reps) || reps.ValueKind != JsonValueKind.Object)
        {
            return false;
        }
        var segments = reps.EnumerateObject()
            .Select(r => r.Value.TryGetProperty("segment", out var s) ? s.GetString() : null)
            .OfType<string>().Distinct(StringComparer.Ordinal);
        foreach (var segment in segments)
        {
            var path = Path.Combine(dir, segment);
            if (!File.Exists(path))
            {
                continue;
            }
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            var lengthBytes = new byte[SegmentFormat.HeaderLengthBytes];
            if (file.Read(lengthBytes) != lengthBytes.Length)
            {
                continue;
            }
            long headerLength = BitConverter.ToInt64(lengthBytes);
            if (headerLength <= 0 || headerLength > file.Length - lengthBytes.Length)
            {
                continue;
            }
            var header = new byte[headerLength];
            file.ReadExactly(header);
            using var doc = JsonDocument.Parse(header);
            if (!doc.RootElement.TryGetProperty("tensors", out var tensors))
            {
                continue;
            }
            var dtypes = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var t in tensors.EnumerateArray())
            {
                if (t.TryGetProperty("name", out var n) && t.TryGetProperty("dtype", out var d) && n.GetString() is { } name)
                {
                    dtypes[name] = d.GetString() ?? "";
                }
            }
            if (dtypes.Any(kv => kv.Value == "FP4" && dtypes.TryGetValue(kv.Key + "_scale", out var scale) && scale == "F8_E4M3"))
            {
                return true;
            }
        }
        return false;
    }
}
