using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.MicroModel.Hosting;

/// <summary>
/// A micromodel as a container in a model store, beside every other model's container:
/// <code>
/// {dir}/index.json          {"format": "amql-micromodel", "kind": "micromodel", "spec": {...}}: what the model is (never changes)
/// {dir}/model.json          its versions, which is promoted, its counters (rewritten atomically)
/// {dir}/versions/{n}.amm    version n's artifact (MicroModelArtifact), immutable once written
/// {dir}/live.amm            the live weights at the last checkpoint (written atomically at a tick boundary)
/// </code>
/// <c>index.json</c> is what makes a folder a container to the model store (listing, upload, versions, backup);
/// its <c>"kind": "micromodel"</c> is how a lister tells a micromodel from a model of weights, whose index.json is
/// the container format's own.
/// </summary>
public static class MicroModelContainer
{
    public const string Format = "amql-micromodel";
    public const string Kind = "micromodel";
    public const int FormatVersion = 1;
    public const string Index = "index.json";
    public const string Meta = "model.json";
    public const string LiveFile = "live.amm";
    public const string VersionsFolder = "versions";

    /// <summary>Whether <paramref name="dir"/> holds a micromodel (its index.json names this format). Reads at most
    /// the first 4 KB of the index, so a large index of another container costs little.</summary>
    public static bool Is(string dir)
    {
        try
        {
            string path = Path.Combine(dir, Index);
            if (!File.Exists(path))
            {
                return false;
            }
            using var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            var head = new byte[4096];
            int n = f.Read(head, 0, head.Length);
            // the format is the first property written; a weights container's index never names it
            return System.Text.Encoding.UTF8.GetString(head, 0, n).Contains($"\"{Format}\"", StringComparison.Ordinal);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>Writes a new, empty micromodel container into <paramref name="dir"/> (which must not hold a container).</summary>
    public static void Create(string dir, MicroModelSpec spec)
    {
        spec.Validate();
        if (File.Exists(Path.Combine(dir, Index)))
        {
            throw new MicroModelException(409, "container_exists", $"'{Path.GetFileName(dir)}' already holds a container");
        }
        Directory.CreateDirectory(Path.Combine(dir, VersionsFolder));
        var meta = new JsonObject
        {
            ["created"] = DateTime.UtcNow.ToString("O"),
            ["promoted"] = 0,
            ["versions"] = new JsonArray(),
        };
        WriteAtomic(Path.Combine(dir, Meta), Utf8(meta));
        // the index last: a folder with an index is a whole container
        WriteAtomic(Path.Combine(dir, Index), Utf8(IndexJson(spec)));
    }

    public static JsonObject IndexJson(MicroModelSpec spec) => new()
    {
        ["format"] = Format,
        ["format_version"] = FormatVersion,
        ["kind"] = Kind,
        ["inputs"] = spec.Features.Count,
        ["outputs"] = spec.Outputs.Count,
        ["schema_hash"] = spec.Schema.Hash,
        ["spec"] = spec.ToJson(),
    };

    /// <summary>The spec in a container's index.</summary>
    public static MicroModelSpec ReadSpec(string dir)
    {
        var path = Path.Combine(dir, Index);
        var o = JsonNode.Parse(File.ReadAllBytes(path)) as JsonObject ?? throw new InvalidDataException($"{path} is not a JSON object");
        if (o["format"]?.GetValue<string>() != Format)
        {
            throw new InvalidDataException($"{dir} is not a micromodel");
        }
        if (o["format_version"]?.GetValue<int>() is not FormatVersion)
        {
            throw new InvalidDataException($"{dir}: micromodel format version {o["format_version"]} is not {FormatVersion}");
        }
        return MicroModelSpec.Parse(o["spec"]);
    }

    internal static byte[] Utf8(JsonNode node)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms, new JsonWriterOptions { Indented = true }))
        {
            node.WriteTo(w);
        }
        return ms.ToArray();
    }

    /// <summary>What <c>model.json</c> holds: when it was made, its versions, the promoted one, and the live counters.</summary>
    public sealed record MetaInfo(DateTime CreatedUtc, int Promoted, IReadOnlyList<MicroVersion> Versions, JsonObject Counters);

    /// <summary>Reads <c>model.json</c> without opening the model.</summary>
    public static MetaInfo ReadMeta(string dir)
    {
        var o = JsonNode.Parse(File.ReadAllBytes(Path.Combine(dir, Meta))) as JsonObject
                ?? throw new InvalidDataException($"{Meta} is not an object");
        var versions = new List<MicroVersion>();
        foreach (var v in o["versions"] as JsonArray ?? [])
        {
            versions.Add(new MicroVersion(v!["version"]!.GetValue<int>(), v["sha256"]!.GetValue<string>(), v["bytes"]!.GetValue<long>(),
                DateTime.Parse(v["created"]!.GetValue<string>(), null, System.Globalization.DateTimeStyles.RoundtripKind),
                v["steps"]?.GetValue<long>() ?? 0, (v["widths"] as JsonArray)?.Select(w => w!.GetValue<int>()).ToArray() ?? []));
        }
        int promoted = o["promoted"]?.GetValue<int>() ?? 0;
        if (promoted != 0 && versions.All(v => v.Version != promoted))
        {
            throw new InvalidDataException($"{Meta} promotes version {promoted}, which it does not list");
        }
        var created = o["created"] is JsonValue cv ? DateTime.Parse(cv.GetValue<string>(), null, System.Globalization.DateTimeStyles.RoundtripKind) : DateTime.UtcNow;
        return new MetaInfo(created, promoted, versions, o["counters"] as JsonObject ?? new JsonObject());
    }

    /// <summary>A version's artifact bytes, checked against the sha256 <c>model.json</c> records.</summary>
    public static byte[] ReadVersionBytes(string dir, string key, MicroVersion v)
    {
        var bytes = File.ReadAllBytes(Path.Combine(dir, VersionsFolder, $"{v.Version}.amm"));
        if (ContentAddressedArtifactCache.ComputeSha256Hex(bytes) != v.Sha256)
        {
            throw new MicroModelException(500, "artifact_checksum_fail", $"version {v.Version} of '{key}' does not match its recorded sha256");
        }
        return bytes;
    }

    internal static void WriteAtomic(string path, byte[] bytes)
    {
        var tmp = path + ".tmp";
        File.WriteAllBytes(tmp, bytes);
        File.Move(tmp, path, overwrite: true);
    }
}
