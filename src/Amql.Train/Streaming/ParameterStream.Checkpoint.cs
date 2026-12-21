using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// A streamed run's checkpoint is its disk store: <c>stream.json</c> in the checkpoint names, for every weight and
/// optimiser state part, the store file that holds it at that step (or that the container still holds it, or that it
/// is zero), with its checksum. Nothing is copied: a file a checkpoint names is never written again (a later change
/// goes to a new file), and is deleted when no kept checkpoint names it. So the disk holds one copy of what has
/// changed, plus the parts changed since the oldest checkpoint kept.
/// </summary>
public sealed partial class ParameterStream
{
    public const string ManifestFile = "stream.json";
    public const string ManifestFormat = "amql-train-stream-v1";

    private readonly HashSet<string> _unflushed = new(StringComparer.Ordinal);

    /// <summary>
    /// Makes the store a consistent checkpoint of the current step (every unit caught up, every changed part on the
    /// disk and flushed) and writes its manifest into <paramref name="checkpointDir"/>, kept under
    /// <paramref name="name"/>.
    /// </summary>
    public void Checkpoint(string checkpointDir, string name)
    {
        CatchUpAll();
        var parts = new JsonArray();
        foreach (var sp in _params.Values)
        {
            foreach (var s in new[] { sp.W }.Concat(sp.StateSlots()))
            {
                var entry = new JsonObject { ["key"] = sp.P.Key, ["part"] = s.Part.ToString() };
                if (s.OriginValid)
                {
                    entry["origin"] = s.Origin == SlotOrigin.Zero ? "zero" : "source";
                }
                else if (s.Part == StreamPart.RowW && !sp.RowWReady)
                {
                    entry["origin"] = "unmade";
                }
                else
                {
                    if (!s.DiskValid)
                    {
                        WriteCurrent(s);
                    }
                    if (_unflushed.Contains(s.DiskFile!))
                    {
                        Flush(s.DiskFile!);
                    }
                    if (!_fileRefs.TryGetValue(s.DiskFile!, out var refs))
                    {
                        _fileRefs[s.DiskFile!] = refs = new HashSet<string>(StringComparer.Ordinal);
                    }
                    refs.Add(name);
                    entry["file"] = s.DiskFile;
                    entry["checksum"] = s.DiskChecksum.ToString("x16");
                    entry["bytes"] = s.Bytes;
                }
                parts.Add(entry);
            }
        }
        var manifest = new JsonObject
        {
            ["format"] = ManifestFormat,
            ["store"] = _dir,
            ["step"] = _lastApplied,
            ["optimizer"] = _t.Optimizer.ToString(),
            ["nvfp4Aware"] = new JsonArray(_trained.Where(sp => sp.P.Master is not null).Select(sp => (JsonNode)sp.P.Key).ToArray()),
            ["parts"] = parts,
        };
        File.WriteAllText(Path.Combine(checkpointDir, ManifestFile), manifest.ToJsonString(new JsonSerializerOptions { WriteIndented = false }));
    }

    /// <summary>Writes a part's current contents (device or host) to the disk store.</summary>
    private unsafe void WriteCurrent(StreamSlot s)
    {
        if (s.HostValid)
        {
            WriteDisk(s, s.Host!, pinnedByCheckpoint: false);
            return;
        }
        if (!s.Resident)
        {
            throw new InvalidOperationException($"{s}: its contents are in no tier");
        }
        var buffer = AllocHost(s.Bytes);
        try
        {
            _b.Download(s.Shell, Floats(buffer, s.Shell.Length));
            Interlocked.Add(ref Traffic.DeviceToHost, s.Bytes);
            WriteDisk(s, buffer, pinnedByCheckpoint: false);
        }
        finally
        {
            FreeHost(buffer);
        }
    }

    private void Flush(string file)
    {
        using (var f = new FileStream(Path.Combine(_dir, file), FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite))
        {
            f.Flush(flushToDisk: true);
        }
        _unflushed.Remove(file);
    }

    /// <summary>Keeps only the files the named checkpoints (and the live parts) use; deletes the rest.</summary>
    public void Collect(IEnumerable<string> keptCheckpoints)
    {
        var kept = keptCheckpoints.ToHashSet(StringComparer.Ordinal);
        var live = _slots.Where(s => s.DiskFile is not null).Select(s => s.DiskFile!).ToHashSet(StringComparer.Ordinal);
        foreach (var (file, refs) in _fileRefs.ToList())
        {
            refs.RemoveWhere(n => !kept.Contains(n));
            if (refs.Count == 0)
            {
                _fileRefs.Remove(file);
                if (!live.Contains(file))
                {
                    var info = new FileInfo(Path.Combine(_dir, file));
                    if (info.Exists)
                    {
                        long bytes = info.Length;
                        info.Delete();
                        _diskBytes -= bytes;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Resumes from a checkpoint's manifest: each part is where the manifest says (a store file, the container, zero);
    /// nothing is read until it is needed. Store files no kept checkpoint names (written after it) are deleted.
    /// </summary>
    public void Restore(string checkpointDir, int step, IEnumerable<string> keptCheckpoints)
    {
        var root = JsonNode.Parse(File.ReadAllText(Path.Combine(checkpointDir, ManifestFile)))!.AsObject();
        if (root["format"]?.GetValue<string>() != ManifestFormat)
        {
            throw new InvalidDataException($"{checkpointDir}: not a streamed checkpoint ({ManifestFile} of another format)");
        }
        string store = root["store"]!.GetValue<string>();
        if (!string.Equals(Path.GetFullPath(store), _dir, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException($"{checkpointDir} keeps its parts in {store}, not {_dir}: resume with --stream-disk {store}");
        }
        var bySlot = _params.Values.SelectMany(sp => new[] { sp.W }.Concat(sp.StateSlots()).Select(s => (sp, s)))
            .ToDictionary(x => (x.sp.P.Key, x.s.Part.ToString()), x => x);
        // The other kept checkpoints' files stay too.
        foreach (var name in keptCheckpoints)
        {
            string other = Path.Combine(Path.GetDirectoryName(checkpointDir)!, name, ManifestFile);
            if (File.Exists(other) && JsonNode.Parse(File.ReadAllText(other))?["parts"] is JsonArray otherParts)
            {
                foreach (var e in otherParts)
                {
                    if (e?["file"]?.GetValue<string>() is { } f)
                    {
                        if (!_fileRefs.TryGetValue(f, out var refs))
                        {
                            _fileRefs[f] = refs = new HashSet<string>(StringComparer.Ordinal);
                        }
                        refs.Add(name);
                    }
                }
            }
        }
        string self = Path.GetFileName(checkpointDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        int seen = 0;
        foreach (var node in root["parts"]!.AsArray())
        {
            string key = node!["key"]!.GetValue<string>(), part = node["part"]!.GetValue<string>();
            if (!bySlot.TryGetValue((key, part), out var hit))
            {
                throw new InvalidDataException($"{checkpointDir}: the checkpoint has '{key}' {part}, which this run does not train " +
                                               "(it was trained with other weights selected, or another optimiser)");
            }
            var (sp, s) = hit;
            seen++;
            switch (node["origin"]?.GetValue<string>())
            {
                case "zero":
                    s.Origin = SlotOrigin.Zero;
                    s.OriginVersion = s.Version;
                    break;
                case "source":
                    s.Origin = SlotOrigin.Source;
                    s.OriginVersion = s.Version;
                    break;
                case "unmade":
                    s.Origin = SlotOrigin.None;
                    sp.RowWReady = false;
                    break;
                default:
                    string file = node["file"]!.GetValue<string>();
                    if (!File.Exists(Path.Combine(_dir, file)))
                    {
                        throw new InvalidDataException($"{checkpointDir}: its store file {file} is missing from {_dir}");
                    }
                    s.Origin = SlotOrigin.None;
                    s.DiskFile = file;
                    s.DiskVersion = s.Version;
                    s.DiskChecksum = Convert.ToUInt64(node["checksum"]!.GetValue<string>(), 16);
                    if (s.Part == StreamPart.RowW)
                    {
                        sp.RowWReady = true;
                    }
                    if (!_fileRefs.TryGetValue(file, out var refs))
                    {
                        _fileRefs[file] = refs = new HashSet<string>(StringComparer.Ordinal);
                    }
                    refs.Add(self);
                    break;
            }
        }
        if (seen != bySlot.Count)
        {
            throw new InvalidDataException($"{checkpointDir}: the checkpoint holds {seen} parts where this run has {bySlot.Count}");
        }
        foreach (var u in Units)
        {
            u.SteppedThrough = step;
        }
        _lastApplied = step;
        _stepLog.Clear();
        // What is in the store and no checkpoint kept names: written after the checkpoint (a crash or a pause dropped
        // it). Deleted; the rest is counted against the disk budget.
        _diskBytes = 0;
        foreach (var path in Directory.EnumerateFiles(_dir, "*.bin"))
        {
            string file = Path.GetFileName(path);
            if (_fileRefs.ContainsKey(file))
            {
                _diskBytes += new FileInfo(path).Length;
            }
            else
            {
                File.Delete(path);
            }
        }
    }

    /// <summary>A part's current contents, from wherever they are (for writing weights out).</summary>
    internal float[] ReadCurrent(StreamSlot s)
    {
        if (s.Resident)
        {
            return s.Shell.ToArray();
        }
        if (s.HostValid)
        {
            return Floats(s.Host!, s.Shell.Length).ToArray();
        }
        if (s.DiskValid)
        {
            var buffer = ReadDisk(s)!;
            try
            {
                return Floats(buffer, s.Shell.Length).ToArray();
            }
            finally
            {
                FreeHost(buffer);
            }
        }
        if (s.OriginValid)
        {
            return s.Origin == SlotOrigin.Zero ? new float[s.Shell.Length] : ReadSource(s);
        }
        throw new InvalidOperationException($"{s}: its contents are in no tier");
    }

    /// <summary>Every trained weight as the optimiser holds it (an NVFP4-aware weight's master), caught up, for a
    /// weights file: read one at a time from wherever it is.</summary>
    public IReadOnlyList<TensorFileWriter.Entry> WeightEntries()
    {
        CatchUpAll();
        return _trained.Select(sp => new TensorFileWriter.Entry(sp.P.Key, new long[] { sp.P.Value.Rows, sp.P.Value.Cols }, () => ReadCurrent(sp.W)))
            .ToList();
    }

    /// <summary>
    /// A streamed checkpoint's trained weights as an <c>amql-patch-v1</c> weight patch against the container (as
    /// <see cref="Trainer.ExportPatch(string, OperandStore, string, string?)"/> writes one from a resident checkpoint),
    /// read from the store one weight at a time. The checkpoint's units are all caught up (every checkpoint is).
    /// </summary>
    public static int ExportPatch(string checkpointDir, OperandStore store, string path, string? modelId)
    {
        var root = JsonNode.Parse(File.ReadAllText(Path.Combine(checkpointDir, ManifestFile)))!.AsObject();
        string dir = root["store"]!.GetValue<string>();
        var aware = root["nvfp4Aware"]!.AsArray().Select(n => n!.GetValue<string>()).ToHashSet(StringComparer.Ordinal);
        var parts = root["parts"]!.AsArray();
        // A trained weight is one with optimiser state in the manifest.
        var trained = parts.Where(n => n!["part"]!.GetValue<string>() == nameof(StreamPart.M)).Select(n => n!["key"]!.GetValue<string>())
            .ToHashSet(StringComparer.Ordinal);
        var weights = parts.Where(n => n!["part"]!.GetValue<string>() == nameof(StreamPart.Weight) && trained.Contains(n["key"]!.GetValue<string>()))
            .ToDictionary(n => n!["key"]!.GetValue<string>(), n => n!, StringComparer.Ordinal);
        var entries = new List<TensorFileWriter.Entry>();
        foreach (var key in weights.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            var node = weights[key];
            int slash = key.IndexOf('/');
            var operand = new OperandRef(key[..slash], key[(slash + 1)..]);
            var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
            entries.Add(new TensorFileWriter.Entry(key, shape, () =>
            {
                var baseValues = store.ResolveWidened(operand, SegmentRead.Once).Values;
                if (node["file"]?.GetValue<string>() is not { } file)
                {
                    // Still the container's values (never stepped): no change.
                    return new float[baseValues.LongLength];
                }
                var trainedValues = ReadStoreFile(Path.Combine(dir, file), node["bytes"]!.GetValue<long>(),
                    Convert.ToUInt64(node["checksum"]!.GetValue<string>(), 16));
                if (baseValues.LongLength != trainedValues.LongLength)
                {
                    throw new InvalidDataException($"'{key}': the checkpoint holds {trainedValues.LongLength} values, the container {baseValues.LongLength}");
                }
                if (aware.Contains(key) && Trainer.RoundedAsTrained(store, operand, trainedValues) is { } rounded)
                {
                    trainedValues = rounded;
                }
                for (long i = 0; i < trainedValues.LongLength; i++)
                {
                    trainedValues[i] -= baseValues[i];
                }
                return trainedValues;
            }));
        }
        var meta = new Dictionary<string, string> { ["format"] = WeightPatch.PatchFormat };
        if (modelId is not null)
        {
            meta["model"] = modelId;
        }
        TensorFileWriter.Write(path, entries, meta);
        return entries.Count;
    }

    /// <summary>A store file's floats, checked against the manifest's checksum.</summary>
    internal static unsafe float[] ReadStoreFile(string path, long bytes, ulong checksum)
    {
        using var buffer = Amql.Cluster.Memory.NativeBuffer.AllocateHost(Pad(bytes));
        using (var f = File.OpenRead(path))
        {
            for (long at = 0; at < bytes;)
            {
                int n = f.Read(new Span<byte>((void*)(buffer.Pointer + (nint)at), (int)Math.Min(1L << 30, bytes - at)));
                if (n <= 0)
                {
                    throw new InvalidDataException($"{path} ends at {at} of its {bytes} bytes");
                }
                at += n;
            }
        }
        if (Checksum.Of(buffer, bytes) != checksum)
        {
            throw new InvalidDataException($"{path} fails its checksum");
        }
        return Floats(buffer, bytes / 4).ToArray();
    }
}
