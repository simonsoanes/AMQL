using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>
/// The lengths, in characters, of the values each output's records hold, field by field: the count, the smallest and
/// the largest exactly, and a sample of at most <see cref="SampleSize"/> rows for the median and the 95th percentile.
/// The sample is the rows with the smallest hashes of their place in the input (input, ordinal), so it does not depend
/// on the order rows arrive in, and memory stays flat however many rows there are. Kept in the manifest, committed
/// with the position, so a resumed run ends with the same numbers as an unbroken one.
/// </summary>
public sealed class OutputLengths
{
    /// <summary>The most rows sampled for each field of each output.</summary>
    public const int SampleSize = 512;

    private const uint Seed = 0x4C454E47;

    private readonly SortedDictionary<string, Dictionary<string, FieldLengths>> _outputs = new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<string>> _order = new(StringComparer.Ordinal);

    /// <summary>Counts the record of a row written to an output (rows dropped or failed are not counted).</summary>
    public void Add(RoutedRow row)
    {
        if (row.Output is not { } output || row.Failed)
        {
            return;
        }
        if (!_outputs.TryGetValue(output, out var fields))
        {
            _outputs[output] = fields = new Dictionary<string, FieldLengths>(StringComparer.Ordinal);
            _order[output] = new List<string>();
        }
        Span<byte> id = stackalloc byte[12];
        MemoryMarshal.Write(id, row.Input);
        MemoryMarshal.Write(id[4..], row.Row.Ordinal);
        uint hash = (uint)(DedupeHash.Murmur3(id, Seed).H1 >> 32);
        foreach (var (field, value) in row.Match.Record)
        {
            if (!fields.TryGetValue(field, out var f))
            {
                fields[field] = f = new FieldLengths();
                _order[output].Add(field);
            }
            f.Add(hash, RuleEngine.Measure("chars", value));
        }
    }

    /// <summary>The outputs counted, in name order.</summary>
    public IEnumerable<string> Outputs => _outputs.Keys;

    /// <summary>An output's fields in the order they were first seen, with their lengths.</summary>
    public IEnumerable<(string Field, FieldLengths Lengths)> Fields(string output) =>
        _order.TryGetValue(output, out var order) ? order.Select(f => (f, _outputs[output][f])) : [];

    public JsonObject ToJson()
    {
        var o = new JsonObject();
        foreach (var output in _outputs.Keys)
        {
            var fields = new JsonObject();
            foreach (var (field, f) in Fields(output))
            {
                fields[field] = f.ToJson();
            }
            o[output] = fields;
        }
        return o;
    }

    public static OutputLengths FromJson(JsonNode? node)
    {
        var lengths = new OutputLengths();
        if (node is not JsonObject o)
        {
            return lengths;
        }
        foreach (var (output, value) in o)
        {
            if (value is not JsonObject fields)
            {
                continue;
            }
            var map = new Dictionary<string, FieldLengths>(StringComparer.Ordinal);
            var order = new List<string>();
            foreach (var (field, f) in fields)
            {
                map[field] = FieldLengths.FromJson(f);
                order.Add(field);
            }
            lengths._outputs[output] = map;
            lengths._order[output] = order;
        }
        return lengths;
    }
}

/// <summary>The lengths of one field of one output (see <see cref="OutputLengths"/>).</summary>
public sealed class FieldLengths
{
    // Each entry is (hash << 32) | length, kept sorted; the smallest SampleSize of them are the sample.
    private readonly List<ulong> _sample = new();

    public long Count { get; private set; }
    public long Min { get; private set; }
    public long Max { get; private set; }

    /// <summary>Rows in the sample: all of them up to <see cref="OutputLengths.SampleSize"/>.</summary>
    public int Sampled => _sample.Count;

    public void Add(uint hash, long length)
    {
        Min = Count == 0 ? length : Math.Min(Min, length);
        Max = Count == 0 ? length : Math.Max(Max, length);
        Count++;
        ulong entry = ((ulong)hash << 32) | (uint)Math.Min(length, uint.MaxValue);
        if (_sample.Count >= OutputLengths.SampleSize && entry >= _sample[^1])
        {
            return;
        }
        int at = _sample.BinarySearch(entry);
        _sample.Insert(at < 0 ? ~at : at, entry);
        if (_sample.Count > OutputLengths.SampleSize)
        {
            _sample.RemoveAt(_sample.Count - 1);
        }
    }

    /// <summary>The length at a share of the sample (nearest rank): 0.5 the median, 0.95 the 95th percentile.</summary>
    public long Percentile(double share)
    {
        if (_sample.Count == 0)
        {
            return 0;
        }
        var lengths = _sample.Select(e => (long)(uint)e).Order().ToList();
        int rank = (int)Math.Ceiling(share * lengths.Count);
        return lengths[Math.Clamp(rank - 1, 0, lengths.Count - 1)];
    }

    public JsonObject ToJson() => new()
    {
        ["count"] = Count,
        ["min"] = Min,
        ["max"] = Max,
        ["sample"] = new JsonArray(_sample.Select(e => (JsonNode?)new JsonArray((JsonNode?)(e >> 32), (JsonNode?)(e & 0xFFFFFFFF))).ToArray()),
    };

    public static FieldLengths FromJson(JsonNode? node)
    {
        var f = new FieldLengths();
        if (node is not JsonObject o)
        {
            return f;
        }
        f.Count = ClassifyCounts.Long(o["count"]);
        f.Min = ClassifyCounts.Long(o["min"]);
        f.Max = ClassifyCounts.Long(o["max"]);
        if (o["sample"] is JsonArray a)
        {
            foreach (var e in a.OfType<JsonArray>().Where(e => e.Count == 2))
            {
                f._sample.Add(((ulong)ClassifyCounts.Long(e[0]) << 32) | (uint)ClassifyCounts.Long(e[1]));
            }
            f._sample.Sort();
        }
        return f;
    }
}

/// <summary>
/// What a run produced, from its folder: per output and held-out twin the rows, bytes, blocks and share of the rows
/// read, what its sample and limit dropped, and the lengths of its record's fields; the labels, the duplicates, the
/// failures and the rows each rule dropped. <c>amql-cli classify report</c> prints it, a run writes it as
/// <c>report.json</c> at the end of each session, and Studio shows it.
/// </summary>
public sealed class ClassifyReport
{
    public const string FileName = "report.json";

    public required string Folder { get; init; }
    public string? RulesName { get; init; }
    public string? RulesHash { get; init; }
    public ClassifyRunState State { get; init; }
    /// <summary>Why the run stopped, when it stopped on errors or was stopped.</summary>
    public string? Reason { get; init; }

    public string? EndedEarly { get; init; }
    public double Seconds { get; init; }
    public required ClassifyCounts Counts { get; init; }
    public required IReadOnlyList<ReportOutput> Outputs { get; init; }

    /// <summary>One output (or held-out twin) of the report.</summary>
    public sealed record ReportOutput(string Name, string? HeldOutOf, bool Train, long Rows, long Bytes, int Blocks, double Share,
        double? Sample, long? Limit, long Unsampled, long OverLimit, IReadOnlyList<ReportField> Fields);

    /// <summary>The lengths in characters of one record field of an output.</summary>
    public sealed record ReportField(string Field, long Rows, long Min, long Median, long P95, long Max, int Sampled);

    /// <summary>The report of a run folder as it is now; null when it has no manifest.</summary>
    public static ClassifyReport? Of(string folder)
    {
        var manifest = ClassifyManifest.TryLoad(folder);
        if (manifest is null)
        {
            return null;
        }
        ClassifyRules? rules = null;
        try
        {
            string path = Path.Combine(folder, ClassifyRuns.RulesFile);
            rules = File.Exists(path) ? ClassifyRules.Load(path) : null;
        }
        catch (ClassifyRulesException)
        {
        }
        return Build(folder, manifest, rules, ClassifyRuns.Describe(folder).State);
    }

    /// <summary>The report of a manifest; <paramref name="rules"/> (may be null) say which outputs train and their
    /// settings.</summary>
    public static ClassifyReport Build(string folder, ClassifyManifest manifest, ClassifyRules? rules, ClassifyRunState state)
    {
        var c = manifest.Counts;
        var names = new List<string>();
        if (rules is not null)
        {
            names.AddRange(rules.OutputFolders());
        }
        foreach (var name in c.Outputs.Keys.Concat(manifest.Blocks.Concat(manifest.Open).Select(b => b.Output)))
        {
            if (name != ClassifyRules.FailedOutput && !names.Contains(name, StringComparer.Ordinal))
            {
                names.Add(name);
            }
        }
        var outputs = new List<ReportOutput>();
        foreach (var name in names)
        {
            string? parent = rules?.Outputs.FirstOrDefault(o => o.Value.HeldOut is not null && OutputSpec.HeldOutName(o.Key) == name).Key;
            var spec = rules is not null && rules.Outputs.TryGetValue(name, out var s) ? s : null;
            var files = manifest.Blocks.Concat(manifest.Open).Where(b => b.Output == name).ToList();
            long rows = c.Outputs.GetValueOrDefault(name);
            outputs.Add(new ReportOutput(name, parent, spec?.Train ?? false, rows, files.Sum(b => b.Bytes), files.Count,
                c.Read == 0 ? 0 : (double)rows / c.Read, spec?.Sample, spec?.Limit,
                c.Unsampled.GetValueOrDefault(name), c.OverLimit.GetValueOrDefault(name),
                manifest.Lengths.Fields(name).Select(f => new ReportField(f.Field, f.Lengths.Count, f.Lengths.Min,
                    f.Lengths.Percentile(0.5), f.Lengths.Percentile(0.95), f.Lengths.Max, f.Lengths.Sampled)).ToList()));
        }
        return new ClassifyReport
        {
            Folder = Path.GetFullPath(folder),
            RulesName = manifest.RulesName,
            RulesHash = manifest.RulesHash,
            State = state,
            Reason = manifest.Stopped,
            EndedEarly = manifest.EndedEarly,
            Seconds = manifest.Seconds,
            Counts = c.Clone(),
            Outputs = outputs,
        };
    }

    private static readonly JsonSerializerOptions Indented = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public JsonObject ToJson()
    {
        var c = Counts;
        return new JsonObject
        {
            ["folder"] = Folder,
            ["rules"] = RulesName,
            ["rulesHash"] = RulesHash,
            ["state"] = State.ToString().ToLowerInvariant(),
            ["reason"] = Reason,
            ["endedEarly"] = EndedEarly,
            ["seconds"] = Math.Round(Seconds, 3),
            ["read"] = c.Read,
            ["skipped"] = c.Skipped,
            ["decided"] = c.Decided,
            ["dropped"] = c.Dropped,
            ["failed"] = c.Failed,
            ["exactDuplicates"] = c.ExactDuplicates,
            ["fuzzyDuplicates"] = c.FuzzyDuplicates,
            ["outputs"] = new JsonArray(Outputs.Select(o => (JsonNode?)new JsonObject
            {
                ["name"] = o.Name,
                ["heldOutOf"] = o.HeldOutOf,
                ["train"] = o.Train,
                ["rows"] = o.Rows,
                ["bytes"] = o.Bytes,
                ["blocks"] = o.Blocks,
                ["share"] = Math.Round(o.Share, 6),
                ["sample"] = o.Sample,
                ["limit"] = o.Limit,
                ["unsampled"] = o.Unsampled,
                ["overLimit"] = o.OverLimit,
                ["lengths"] = new JsonArray(o.Fields.Select(f => (JsonNode?)new JsonObject
                {
                    ["field"] = f.Field,
                    ["rows"] = f.Rows,
                    ["min"] = f.Min,
                    ["median"] = f.Median,
                    ["p95"] = f.P95,
                    ["max"] = f.Max,
                    ["sampled"] = f.Sampled,
                }).ToArray()),
            }).ToArray()),
            ["labels"] = ClassifyCounts.Map(c.Labels),
            ["droppedBy"] = ClassifyCounts.Map(c.DroppedBy),
        };
    }

    public string ToJsonText() => ToJson().ToJsonString(Indented);

    /// <summary>Writes <c>report.json</c> into the run folder, through a temporary file.</summary>
    public void Save()
    {
        string path = Path.Combine(Folder, FileName);
        File.WriteAllText(path + ".tmp", ToJsonText() + "\n", new UTF8Encoding(false));
        File.Move(path + ".tmp", path, overwrite: true);
    }

    /// <summary>The report in lines of plain text, for the terminal and the text UI.</summary>
    public List<string> Describe()
    {
        var c = Counts;
        var lines = new List<string>();
        string N(long n) => n.ToString("N0", CultureInfo.InvariantCulture);
        lines.Add($"run:        {Folder} ({State.ToString().ToLowerInvariant()}{(EndedEarly is { } early ? $"; ended early: {early}" : "")})");
        lines.Add($"rules:      {RulesName ?? "(unnamed)"}{(RulesHash is { Length: >= 12 } h ? $" ({h[..12]})" : "")}");
        string duplicates = c.ExactDuplicates + c.FuzzyDuplicates > 0 ? $"; duplicates {N(c.ExactDuplicates)} exact, {N(c.FuzzyDuplicates)} fuzzy" : "";
        lines.Add($"rows:       {N(c.Read)} read, {N(c.Decided)} decided by the classifier, {N(c.Skipped)} by before-rules, {N(c.Dropped)} dropped, {N(c.Failed)} failed{duplicates}");
        if (Outputs.Count > 0)
        {
            lines.Add("outputs:");
            int width = Math.Max(8, Outputs.Max(o => o.Name.Length));
            foreach (var o in Outputs)
            {
                var parts = new List<string>
                {
                    $"{N(o.Rows),12} rows",
                    $"{o.Share.ToString("P1", CultureInfo.InvariantCulture),7} of the rows read",
                    $"{Bytes(o.Bytes)} in {o.Blocks} block{(o.Blocks == 1 ? "" : "s")}",
                };
                if (o.Train) parts.Add("trains");
                if (o.HeldOutOf is { } of) parts.Add($"held out of {of}");
                if (o.Sample is { } share) parts.Add($"keeps {share.ToString("0.####", CultureInfo.InvariantCulture)}: {N(o.Unsampled)} not kept");
                if (o.Limit is { } limit) parts.Add($"limit {N(limit)}: {N(o.OverLimit)} over");
                lines.Add($"  {o.Name.PadRight(width)} {string.Join(", ", parts)}");
            }
        }
        if (c.Labels.Count > 0)
        {
            lines.Add($"labels:     {string.Join(", ", c.Labels.Select(x => $"{x.Key} {N(x.Value)}"))}");
        }
        if (c.DroppedBy.Count > 0)
        {
            lines.Add($"dropped by: {string.Join(", ", c.DroppedBy.Select(x => $"{x.Key} {N(x.Value)}"))}");
        }
        var fields = Outputs.SelectMany(o => o.Fields.Select(f => (o.Name, f))).ToList();
        if (fields.Count > 0)
        {
            lines.Add($"lengths in characters (median and p95 from up to {OutputLengths.SampleSize} rows of each output):");
            int width = Math.Max(8, fields.Max(x => x.Name.Length + 1 + x.f.Field.Length));
            foreach (var (output, f) in fields)
            {
                lines.Add($"  {(output + "." + f.Field).PadRight(width)}  min {N(f.Min)}  median {N(f.Median)}  p95 {N(f.P95)}  max {N(f.Max)}");
            }
        }
        lines.Add($"time:       {TimeSpan.FromSeconds(Seconds):hh\\:mm\\:ss}");
        return lines;
    }

    private static string Bytes(long b) => b switch
    {
        >= 1L << 30 => (b / (double)(1L << 30)).ToString("0.0", CultureInfo.InvariantCulture) + " GB",
        >= 1L << 20 => (b / (double)(1L << 20)).ToString("0.0", CultureInfo.InvariantCulture) + " MB",
        >= 1L << 10 => (b / (double)(1L << 10)).ToString("0.0", CultureInfo.InvariantCulture) + " KB",
        _ => b.ToString(CultureInfo.InvariantCulture) + " B",
    };
}
