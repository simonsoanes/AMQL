using Amql.Hf.Datasets;
using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>An input file as a run saw it: its full path, size and last write time (UTC). A Hugging Face dataset's
/// file is named pinned to its commit (<c>hf://datasets/owner/name@sha/path</c>), with the epoch for its time.</summary>
public sealed record ManifestInput(string Path, long Size, DateTime Modified)
{
    public static ManifestInput Of(string path)
    {
        if (DataFiles.IsRemote(path))
        {
            return new ManifestInput(path, DataFiles.Length(path), DataFiles.Modified(path));
        }
        var info = new FileInfo(path);
        return new ManifestInput(info.FullName, info.Length, info.LastWriteTimeUtc);
    }
}

/// <summary>Where a run has committed up to: the input (by index) and, in it, the next row's ordinal and the byte
/// offset just after the last committed row. <see cref="Rows"/> counts the rows of all inputs before it.</summary>
public sealed record ManifestPosition(int Input, long Ordinal, long Offset, long Rows);

/// <summary>
/// Row counts: <see cref="Read"/> rows read, <see cref="Skipped"/> decided by a before-rule (no request made),
/// <see cref="Decided"/> given a decision by the classifier, <see cref="Dropped"/> sent to no output,
/// <see cref="Failed"/> that went to <c>failed/</c>; per output and per label. <see cref="ExactDuplicates"/> and
/// <see cref="FuzzyDuplicates"/> count rows that repeat an earlier row (no request made; each also counted as dropped
/// or under its output). An output's held-out twin is counted under its own name (<c>refusals-heldout</c>).
/// <see cref="Unsampled"/> and <see cref="OverLimit"/> count, per output, rows its sample or its limit dropped;
/// <see cref="DroppedBy"/> counts the other dropped rows by the rule that dropped them (its name, <c>otherwise</c>,
/// or <c>duplicate</c>). All three are among <see cref="Dropped"/>.
/// </summary>
public sealed class ClassifyCounts
{
    public long Read { get; set; }
    public long Skipped { get; set; }
    public long Decided { get; set; }
    public long Dropped { get; set; }
    public long Failed { get; set; }
    public long ExactDuplicates { get; set; }
    public long FuzzyDuplicates { get; set; }
    public SortedDictionary<string, long> Outputs { get; set; } = new(StringComparer.Ordinal);
    public SortedDictionary<string, long> Labels { get; set; } = new(StringComparer.Ordinal);
    public SortedDictionary<string, long> Unsampled { get; set; } = new(StringComparer.Ordinal);
    public SortedDictionary<string, long> OverLimit { get; set; } = new(StringComparer.Ordinal);
    public SortedDictionary<string, long> DroppedBy { get; set; } = new(StringComparer.Ordinal);

    public ClassifyCounts Clone() => new()
    {
        Read = Read, Skipped = Skipped, Decided = Decided, Dropped = Dropped, Failed = Failed,
        ExactDuplicates = ExactDuplicates, FuzzyDuplicates = FuzzyDuplicates,
        Outputs = new SortedDictionary<string, long>(Outputs, StringComparer.Ordinal),
        Labels = new SortedDictionary<string, long>(Labels, StringComparer.Ordinal),
        Unsampled = new SortedDictionary<string, long>(Unsampled, StringComparer.Ordinal),
        OverLimit = new SortedDictionary<string, long>(OverLimit, StringComparer.Ordinal),
        DroppedBy = new SortedDictionary<string, long>(DroppedBy, StringComparer.Ordinal),
    };

    /// <summary>Counts one routed row.</summary>
    public void Add(RoutedRow row)
    {
        Read++;
        if (row.Match.Stage == RuleStage.Before)
        {
            Skipped++;
        }
        else if (row.Match.Duplicate is { } duplicate)
        {
            if (duplicate.Kind == DedupeKind.Exact)
            {
                ExactDuplicates++;
            }
            else
            {
                FuzzyDuplicates++;
            }
        }
        if (row.Decision is { Failed: false } d)
        {
            Decided++;
            if (d.Label is { } label)
            {
                Labels[label] = Labels.GetValueOrDefault(label) + 1;
            }
        }
        if (row.Failed)
        {
            Failed++;
        }
        else if (row.Output is null)
        {
            Dropped++;
            var by = row.Match.Fate switch
            {
                OutputFate.Unsampled => Unsampled,
                OutputFate.OverLimit => OverLimit,
                _ => DroppedBy,
            };
            string key = row.Match.Fate is OutputFate.Unsampled or OutputFate.OverLimit ? row.Match.Intended ?? "" : row.Match.RuleName;
            by[key] = by.GetValueOrDefault(key) + 1;
        }
        else
        {
            Outputs[row.Output] = Outputs.GetValueOrDefault(row.Output) + 1;
        }
    }

    public JsonObject ToJson() => new()
    {
        ["read"] = Read,
        ["skipped"] = Skipped,
        ["decided"] = Decided,
        ["dropped"] = Dropped,
        ["failed"] = Failed,
        ["exactDuplicates"] = ExactDuplicates,
        ["fuzzyDuplicates"] = FuzzyDuplicates,
        ["outputs"] = Map(Outputs),
        ["labels"] = Map(Labels),
        ["unsampled"] = Map(Unsampled),
        ["overLimit"] = Map(OverLimit),
        ["droppedBy"] = Map(DroppedBy),
    };

    public static ClassifyCounts FromJson(JsonNode? node)
    {
        var c = new ClassifyCounts();
        if (node is not JsonObject o)
        {
            return c;
        }
        c.Read = Long(o["read"]);
        c.Skipped = Long(o["skipped"]);
        c.Decided = Long(o["decided"]);
        c.Dropped = Long(o["dropped"]);
        c.Failed = Long(o["failed"]);
        c.ExactDuplicates = Long(o["exactDuplicates"]);
        c.FuzzyDuplicates = Long(o["fuzzyDuplicates"]);
        c.Outputs = ReadMap(o["outputs"]);
        c.Labels = ReadMap(o["labels"]);
        c.Unsampled = ReadMap(o["unsampled"]);
        c.OverLimit = ReadMap(o["overLimit"]);
        c.DroppedBy = ReadMap(o["droppedBy"]);
        return c;
    }

    internal static JsonObject Map(SortedDictionary<string, long> map)
    {
        var o = new JsonObject();
        foreach (var (k, v) in map)
        {
            o[k] = v;
        }
        return o;
    }

    internal static SortedDictionary<string, long> ReadMap(JsonNode? node)
    {
        var map = new SortedDictionary<string, long>(StringComparer.Ordinal);
        if (node is JsonObject o)
        {
            foreach (var (k, v) in o)
            {
                map[k] = Long(v);
            }
        }
        return map;
    }

    internal static long Long(JsonNode? n) => n is JsonValue v && v.GetValueKind() == JsonValueKind.Number
        ? (long)double.Parse(v.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture)
        : 0;
}

/// <summary>
/// <c>manifest.json</c> of a run folder: the rules' hash, the inputs, the committed position, the counts, the closed
/// blocks, the blocks left open (their <c>.tmp</c> files and how much of them is committed), each CSV output's
/// columns, and whether the run finished or paused. Rewritten through a temporary file and a rename at each commit.
/// </summary>
public sealed class ClassifyManifest
{
    public const string FileName = "manifest.json";

    public int Version { get; set; } = 1;
    public string RulesHash { get; set; } = "";
    public string? RulesName { get; set; }
    public DateTime Started { get; set; }
    public DateTime Updated { get; set; }

    /// <summary>Every input was read to its end and every block closed.</summary>
    public bool Finished { get; set; }

    /// <summary>The run stopped at a pause (or the row limit) and can be resumed.</summary>
    public bool Paused { get; set; }

    /// <summary>Why the run last stopped, when it stopped on errors or was stopped; null otherwise.</summary>
    public string? Stopped { get; set; }

    /// <summary>Which duplicates the run looks for (<see cref="DedupeSpec.Kind"/>), or null when none.</summary>
    public string? Dedupe { get; set; }

    /// <summary>Why the run finished before reading all its data (every output reached its limit); null otherwise.</summary>
    public string? EndedEarly { get; set; }

    /// <summary>The lengths of what each output's records hold, for the report (bounded in size).</summary>
    public OutputLengths Lengths { get; set; } = new();

    public List<ManifestInput> Inputs { get; set; } = new();
    public ManifestPosition Position { get; set; } = new(0, 0, 0, 0);
    public ClassifyCounts Counts { get; set; } = new();
    public List<BlockInfo> Blocks { get; set; } = new();
    public List<BlockInfo> Open { get; set; } = new();
    public Dictionary<string, List<string>> Columns { get; set; } = new(StringComparer.Ordinal);

    /// <summary>Seconds the run has spent running, over all its sessions.</summary>
    public double Seconds { get; set; }

    private static readonly JsonSerializerOptions Indented = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static string PathIn(string folder) => System.IO.Path.Combine(folder, FileName);

    /// <summary>The manifest of a run folder, or null when there is none or it cannot be read.</summary>
    public static ClassifyManifest? TryLoad(string folder)
    {
        try
        {
            string path = PathIn(folder);
            return File.Exists(path) ? FromJson(JsonNode.Parse(File.ReadAllText(path))) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>Writes the manifest to a temporary file, syncs it and renames it over the old one.</summary>
    public void Save(string folder)
    {
        string path = PathIn(folder);
        string tmp = path + ".tmp";
        byte[] bytes = Encoding.UTF8.GetBytes(ToJson().ToJsonString(Indented) + "\n");
        using (var f = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            f.Write(bytes);
            f.Flush(flushToDisk: true);
        }
        File.Move(tmp, path, overwrite: true);
    }

    public JsonObject ToJson()
    {
        static JsonArray BlockArray(List<BlockInfo> list) => new(list.Select(b => (JsonNode?)new JsonObject
        {
            ["output"] = b.Output, ["file"] = b.File, ["rows"] = b.Rows, ["bytes"] = b.Bytes,
        }).ToArray());
        var columns = new JsonObject();
        foreach (var (k, v) in Columns)
        {
            columns[k] = new JsonArray(v.Select(x => (JsonNode?)x).ToArray());
        }
        return new JsonObject
        {
            ["version"] = Version,
            ["rulesHash"] = RulesHash,
            ["rulesName"] = RulesName,
            ["started"] = Started.ToString("O", CultureInfo.InvariantCulture),
            ["updated"] = Updated.ToString("O", CultureInfo.InvariantCulture),
            ["finished"] = Finished,
            ["paused"] = Paused,
            ["stopped"] = Stopped,
            ["dedupe"] = Dedupe,
            ["endedEarly"] = EndedEarly,
            ["seconds"] = Math.Round(Seconds, 3),
            ["inputs"] = new JsonArray(Inputs.Select(i => (JsonNode?)new JsonObject
            {
                ["path"] = i.Path,
                ["size"] = i.Size,
                ["modified"] = i.Modified.ToString("O", CultureInfo.InvariantCulture),
            }).ToArray()),
            ["position"] = new JsonObject
            {
                ["input"] = Position.Input, ["ordinal"] = Position.Ordinal, ["offset"] = Position.Offset, ["rows"] = Position.Rows,
            },
            ["counts"] = Counts.ToJson(),
            ["blocks"] = BlockArray(Blocks),
            ["open"] = BlockArray(Open),
            ["columns"] = columns,
            ["lengths"] = Lengths.ToJson(),
        };
    }

    public static ClassifyManifest FromJson(JsonNode? node)
    {
        if (node is not JsonObject o)
        {
            throw new JsonException("the manifest is not a JSON object");
        }
        static string? S(JsonNode? n) => n is JsonValue v && v.TryGetValue(out string? s) ? s : null;
        static DateTime T(JsonNode? n) => S(n) is { } s && DateTime.TryParse(s, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var t) ? t : default;
        static bool B(JsonNode? n) => n is JsonValue v && v.TryGetValue(out bool b) && b;
        static List<BlockInfo> ReadBlocks(JsonNode? n) => n is JsonArray a
            ? a.OfType<JsonObject>().Select(b => new BlockInfo(S(b["output"]) ?? "", S(b["file"]) ?? "", ClassifyCounts.Long(b["rows"]), ClassifyCounts.Long(b["bytes"]))).ToList()
            : new List<BlockInfo>();
        var m = new ClassifyManifest
        {
            Version = (int)ClassifyCounts.Long(o["version"]),
            RulesHash = S(o["rulesHash"]) ?? "",
            RulesName = S(o["rulesName"]),
            Started = T(o["started"]),
            Updated = T(o["updated"]),
            Finished = B(o["finished"]),
            Paused = B(o["paused"]),
            Stopped = S(o["stopped"]),
            Dedupe = S(o["dedupe"]),
            EndedEarly = S(o["endedEarly"]),
            Lengths = OutputLengths.FromJson(o["lengths"]),
            Seconds = o["seconds"] is JsonValue sv && sv.GetValueKind() == JsonValueKind.Number ? double.Parse(sv.ToJsonString(), CultureInfo.InvariantCulture) : 0,
            Counts = ClassifyCounts.FromJson(o["counts"]),
            Blocks = ReadBlocks(o["blocks"]),
            Open = ReadBlocks(o["open"]),
        };
        if (o["inputs"] is JsonArray inputs)
        {
            m.Inputs = inputs.OfType<JsonObject>().Select(i => new ManifestInput(S(i["path"]) ?? "", ClassifyCounts.Long(i["size"]), T(i["modified"]))).ToList();
        }
        if (o["position"] is JsonObject p)
        {
            m.Position = new ManifestPosition((int)ClassifyCounts.Long(p["input"]), ClassifyCounts.Long(p["ordinal"]), ClassifyCounts.Long(p["offset"]), ClassifyCounts.Long(p["rows"]));
        }
        if (o["columns"] is JsonObject columns)
        {
            foreach (var (k, v) in columns)
            {
                m.Columns[k] = v is JsonArray a ? a.Select(x => S(x) ?? "").ToList() : new List<string>();
            }
        }
        return m;
    }
}
