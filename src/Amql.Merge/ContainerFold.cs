using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>A LoRA to fold, under the name a model serves it by, at the weight it is served at.</summary>
public sealed record FoldLora(string Name, string Dir, double Weight = 1.0);

/// <summary>An Entail adapter to fold, under the name a model serves it by.</summary>
public sealed record FoldEntail(string Name, string Dir);

/// <summary>What a fold wrote: the new container, each tensor it changed (with the format it is stored in), the
/// segments rewritten, the Entail adapters the container now carries in order, the files copied unchanged, and notes.</summary>
public sealed record FoldReport(
    string Container,
    IReadOnlyList<(string Key, string Stored)> Tensors,
    IReadOnlyList<string> Segments,
    IReadOnlyList<string> Adapters,
    int FilesCopied,
    IReadOnlyList<string> Notes);

/// <summary>
/// Writes a new version of a container with adapters made part of it (docs/server.md, "Folding adapters into the
/// container"):
/// <list type="bullet">
/// <item>LoRAs are added into the stored weights as the live merge holds them on the device: composed as a server
/// composes a model's LoRAs (<see cref="LoraAdapter.Compose"/>), added to the stored values, and a BF16-stored matrix
/// rounded back to BF16 (<see cref="WeightLoader.DeviceValues"/>). Only matrices stored plainly as F32 or BF16 can
/// take one; anything else is refused.</item>
/// <item>Entail adapters are attached under <c>adapters/</c> in the order given, after those the container carries
/// (<see cref="ShippedAdapters.Attach(string, IEnumerable{ValueTuple{string, string}})"/>); a name it carries is refused.</item>
/// </list>
/// Every other file is copied byte for byte, and in a rewritten segment every tensor not folded keeps its bytes.
/// <c>index.json</c> keeps everything it held, with the rewritten segments' hashes, and gains an entry in
/// <c>folded</c>: the LoRAs (name, weight, the SHA-256 of their two files, targets), the Entail adapters, and each
/// tensor changed with the format it is stored in (<c>bf16</c>: rounded after the update was added). The new container is written beside its final folder and moved there only when it is whole.
/// </summary>
public static class ContainerFold
{
    /// <summary>The key of <c>index.json</c> that lists what was folded into a container, oldest first.</summary>
    public const string RecordKey = "folded";

    /// <param name="trained">Weights trained over the container and served as a patch over it (a server's training of
    /// a loaded model, docs/remote-training.md): added with the LoRAs, before them, as the server builds the weights.</param>
    /// <param name="trainedRun">The run that trained them, for the record.</param>
    public static FoldReport Fold(string containerDir, IReadOnlyList<FoldLora> loras, IReadOnlyList<FoldEntail> entail, string outDir,
        CancellationToken cancel = default, WeightPatch? trained = null, string? trainedRun = null)
    {
        containerDir = Path.GetFullPath(containerDir);
        outDir = Path.GetFullPath(outDir);
        if (loras.Count + entail.Count == 0 && trained is null)
            throw new MergeException("fold: name at least one LoRA or Entail adapter, or trained weights");
        if (Directory.Exists(outDir) || File.Exists(outDir))
            throw new MergeException($"fold: '{outDir}' already exists");
        if ((outDir + Path.DirectorySeparatorChar).StartsWith(containerDir + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new MergeException($"fold: '{outDir}' is inside the container");
        var names = loras.Select(l => l.Name).Concat(entail.Select(e => e.Name)).ToList();
        if (names.GroupBy(n => n, StringComparer.OrdinalIgnoreCase).FirstOrDefault(g => g.Count() > 1) is { } twice)
            throw new MergeException($"fold: '{twice.Key}' is named twice");

        // Entail adapters: checked before anything is written.
        var carried = ShippedAdapters.List(containerDir).Select(d => Path.GetFileName(d)).ToHashSet(StringComparer.OrdinalIgnoreCase);
        foreach (var e in entail)
        {
            if (carried.Contains(e.Name))
                throw new MergeException($"fold: the container already carries an Entail adapter named '{e.Name}'");
            try
            {
                ShippedAdapters.Check(containerDir, e.Dir);
            }
            catch (Exception x) when (x is EntailException or IOException or InvalidDataException or System.Text.Json.JsonException)
            {
                throw new MergeException($"fold: Entail adapter '{e.Name}' ({e.Dir}): {x.Message}");
            }
        }

        string temporary = outDir + ".folding";
        if (Directory.Exists(temporary))
            Directory.Delete(temporary, recursive: true);
        var notes = new List<string>();
        var folded = new List<(string Key, string Stored)>();
        var segments = new List<string>();
        int copied = 0;
        try
        {
            var loraRecord = new JsonArray();
            using (var container = Vindex3Container.Open(containerDir))
            using (var store = container.CreateOperandStore())
            {
                // LoRAs: every target merged as the device holds the live merge, before anything is written.
                var adapters = new List<(LoraAdapter Adapter, double Weight)>();
                foreach (var l in loras)
                {
                    LoraAdapter adapter;
                    try
                    {
                        adapter = LoraAdapter.Load(l.Dir, l.Name);
                        adapter.ValidateAgainst(store);
                    }
                    catch (Exception x) when (x is InvalidDataException or IOException or SafetensorsException or System.Text.Json.JsonException)
                    {
                        throw new MergeException($"fold: LoRA '{l.Name}' ({l.Dir}): {x.Message}");
                    }
                    adapters.Add((adapter, l.Weight));
                    loraRecord.Add(new JsonObject
                    {
                        ["name"] = l.Name,
                        ["weight"] = l.Weight,
                        ["path"] = Path.GetFullPath(l.Dir),
                        ["adapter_sha256"] = AdapterFiles.Sha256Of(l.Dir),
                        ["sha256"] = LoraFiles.Sha256(l.Dir),
                        ["targets"] = new JsonArray(adapter.Targets.Select(t => (JsonNode)t.Key).ToArray()),
                    });
                }
                var bySegment = new Dictionary<string, Dictionary<string, byte[]>>(StringComparer.Ordinal);
                if (trained is not null)
                {
                    foreach (var t in trained.Entries)
                    {
                        long[] shape;
                        try
                        {
                            shape = store.ShapeOf(t.ObjectId, t.TensorName);
                        }
                        catch (Exception x) when (x is ContainerException or KeyNotFoundException or InvalidDataException)
                        {
                            throw new MergeException($"fold: the trained weights name '{t.Key}', which the container does not hold ({x.Message})");
                        }
                        if (!shape.AsSpan().SequenceEqual(t.Shape))
                            throw new MergeException($"fold: '{t.Key}' is [{string.Join(",", shape)}] in the container, the trained weights [{string.Join(",", t.Shape)}]");
                    }
                }
                if (WeightPatch.Sum(trained, LoraAdapter.Compose(adapters)) is { } patch)
                {
                    var weights = new WeightLoader(store, patch);
                    foreach (var entry in patch.Entries.OrderBy(e => e.Key, StringComparer.Ordinal))
                    {
                        cancel.ThrowIfCancellationRequested();
                        var (bytes, stored) = Merged(container, store, weights, entry);
                        string repId = container.CanonicalRepresentationId(entry.ObjectId);
                        if (!bySegment.TryGetValue(repId, out var tensors))
                            bySegment[repId] = tensors = new Dictionary<string, byte[]>(StringComparer.Ordinal);
                        tensors[entry.TensorName] = bytes;
                        folded.Add((entry.Key, stored));
                    }
                    int rounded = folded.Count(f => f.Stored == "bf16");
                    if (rounded > 0)
                        notes.Add($"{rounded} of {folded.Count} folded matrices are stored as BF16: each was rounded to BF16 after the update was added, " +
                                  "as the device engine holds a live merge; the managed (CPU) path holds a live merge unrounded, so there a reply can differ where the rounding flips a near tie");
                }

                // Every file but the segments rewritten, the index and runtime state, copied as it is.
                var rewritten = bySegment.Keys.Select(r => container.Index.Representations[r].Segment.Replace('\\', '/')).ToHashSet(StringComparer.Ordinal);
                foreach (var file in Amql.Vindex3.ContainerState.ModelFiles(containerDir))
                {
                    cancel.ThrowIfCancellationRequested();
                    string relative = Path.GetRelativePath(containerDir, file).Replace('\\', '/');
                    if (relative == "index.json" || rewritten.Contains(relative))
                        continue;
                    string to = Path.Combine(temporary, relative);
                    Directory.CreateDirectory(Path.GetDirectoryName(to)!);
                    File.Copy(file, to);
                    copied++;
                }

                // The segments that hold a folded tensor: the others' bytes read through from the old segment.
                var index = JsonNode.Parse(File.ReadAllText(Path.Combine(containerDir, "index.json")))!.AsObject();
                foreach (var (repId, tensors) in bySegment)
                {
                    cancel.ThrowIfCancellationRequested();
                    var entry = container.Index.Representations[repId];
                    using var old = SegmentFile.Open(Path.Combine(containerDir, entry.Segment));
                    var named = old.Header.Tensors.Select(t => tensors.TryGetValue(t.Name, out var bytes)
                        ? new NamedTensorData { Name = t.Name, Dtype = DtypeExtensions.FromLabel(t.Dtype), Shape = t.Shape, Data = bytes }
                        : new NamedTensorData
                        {
                            Name = t.Name, Dtype = DtypeExtensions.FromLabel(t.Dtype), Shape = t.Shape, SourceLength = t.Len,
                            Source = (offset, count) => old.ReadBytes(t.Name, offset, count, SegmentRead.Once),
                        }).ToList();
                    var result = SegmentWriter.Write(Path.Combine(temporary, entry.Segment), old.Header.Representation, named);
                    var rep = index["representations"]![repId]!.AsObject();
                    rep["payload_bytes"] = result.PayloadBytes;
                    rep["payload_sha256"] = result.PayloadSha256Hex;
                    rep["segment_sha256"] = result.SegmentSha256Hex;
                    segments.Add(entry.Segment);
                }
                // One entry per fold, appended to those of earlier folds.
                var all = index[RecordKey] as JsonArray ?? new JsonArray();
                all.Add(new JsonObject
                {
                    ["loras"] = loraRecord,
                    ["entail"] = new JsonArray(entail.Select(e => (JsonNode)new JsonObject { ["name"] = e.Name, ["path"] = Path.GetFullPath(e.Dir), ["adapter_sha256"] = AdapterFiles.Sha256Of(e.Dir) }).ToArray()),
                    ["tensors"] = new JsonObject(folded.Select(f => KeyValuePair.Create(f.Key, (JsonNode?)f.Stored))),
                    ["trained"] = trained is null ? null : new JsonObject
                    {
                        ["run"] = trainedRun,
                        ["tensors"] = new JsonArray(trained.Entries.Select(e => (JsonNode)e.Key).OrderBy(k => (string)k!, StringComparer.Ordinal).ToArray()),
                    },
                });
                index[RecordKey] = all;
                File.WriteAllText(Path.Combine(temporary, "index.json"), index.ToJsonString());
            }

            var order = entail.Count == 0
                ? ShippedAdapters.List(temporary).Select(d => Path.GetFileName(d)).ToList()
                : ShippedAdapters.Attach(temporary, entail.Select(e => (e.Name, e.Dir))).ToList();
            Directory.Move(temporary, outDir);
            return new FoldReport(outDir, folded, segments, order, copied, notes);
        }
        catch
        {
            if (Directory.Exists(temporary))
                Directory.Delete(temporary, recursive: true);
            throw;
        }
    }

    /// <summary>One patched matrix as the live merge holds it on the device, as the bytes of its stored format.</summary>
    private static (byte[] Bytes, string Stored) Merged(Vindex3Container container, OperandStore store, WeightLoader weights, WeightPatchEntry entry)
    {
        var obj = container.Graph!.Object(entry.ObjectId);
        if (obj.Representations.Count != 1)
            throw new MergeException($"fold: {entry.Key} is held in {obj.Representations.Count} representations " +
                $"({string.Join(", ", obj.Representations.Select(r => r.Encoding))}); folding one would leave the others stale");
        // Not a matrix (a norm's scale, a bias: what full training changes beside the matrices): its stored added
        // with the delta added, stored as before, as bake-patch writes them.
        if (store.TensorInfo(entry.ObjectId, entry.TensorName) is var (plainType, plainShape, _) && plainShape.Length != 2)
        {
            var added = (float[])store.ResolveWidened(new OperandRef(entry.ObjectId, entry.TensorName), SegmentRead.Once).Values.Clone();
            if (added.LongLength != entry.Delta.LongLength)
                throw new MergeException($"fold: {entry.Key} holds {added.LongLength} added, the patch {entry.Delta.LongLength}");
            for (long i = 0; i < added.LongLength; i++)
                added[i] += entry.Delta[i];
            switch (plainType)
            {
                case Dtype.F32:
                {
                    var plain = new byte[added.Length * 4];
                    Buffer.BlockCopy(added, 0, plain, 0, plain.Length);
                    return (plain, "f32");
                }
                case Dtype.BF16 or Dtype.F16:
                {
                    var plain = new byte[added.Length * 2];
                    for (int i = 0; i < added.Length; i++)
                        BitConverter.TryWriteBytes(plain.AsSpan(2 * i), plainType == Dtype.BF16 ? BitPattern.EncodeBf16(added[i]) : BitPattern.EncodeF16(added[i]));
                    return (plain, plainType == Dtype.BF16 ? "bf16" : "f16");
                }
                default:
                    throw new MergeException($"fold: {entry.Key} is stored as {plainType}: only F32, BF16 and F16 take a delta");
            }
        }
        // The same rule the live merge uses (one place decides): a fold writes back into the stored form, so it takes
        // exactly the matrices a live keep-precision merge keeps in the device's form.
        if (!WeightLoader.CanMergeLive(store, entry.ObjectId, entry.TensorName, out string why))
            throw new MergeException($"fold: {why}");
        var (dtype, shape, _) = store.TensorInfo(entry.ObjectId, entry.TensorName);
        int rows = checked((int)shape[0]), cols = checked((int)shape[1]);
        var (bf16, f32) = weights.DeviceValues(new OperandRef(entry.ObjectId, entry.TensorName), rows, cols);
        if (dtype == Dtype.BF16)
        {
            if (bf16 is null)
                throw new MergeException($"fold: {entry.Key} is stored as BF16 but the live merge holds it as f32 here " +
                    "(AMQL_RESIDENT_BF16 is off), so folding it into BF16 would not be what serving computes");
            var bytes = new byte[bf16.Length * 2];
            Buffer.BlockCopy(bf16, 0, bytes, 0, bytes.Length);
            return (bytes, "bf16");
        }
        var values = f32 ?? throw new MergeException($"fold: {entry.Key}: the live merge gave no f32 values for an F32 matrix");
        var raw = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, raw, 0, raw.Length);
        return (raw, "f32");
    }
}

/// <summary>The SHA-256 of the two files a server reads a LoRA from.</summary>
public static class LoraFiles
{
    public static JsonObject Sha256(string dir) => new()
    {
        [LoraAdapter.ConfigFile] = Hash(Path.Combine(dir, LoraAdapter.ConfigFile)),
        [LoraAdapter.TensorsFile] = Hash(Path.Combine(dir, LoraAdapter.TensorsFile)),
    };

    private static string Hash(string path)
    {
        using var file = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(file));
    }
}
