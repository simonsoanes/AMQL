using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Classify;

/// <summary>
/// One line of <c>classify.log.jsonl</c>; fields a kind does not carry are null. Kinds:
/// <c>start</c> (rules hash and name, inputs, bytes in all, whether it resumed, and the totals so far),
/// <c>progress</c> (the totals: read, skipped, decided, dropped, failed, exact and fuzzy duplicates when the rules
/// look for them, per output, per label; rows a second over
/// the last interval; bytes read of the total; rows in flight; seconds run),
/// <c>block</c> (output, file, rows, bytes of a closed block),
/// <c>error</c> (message; <c>fatal</c> when the run stops on it),
/// <c>paused</c>, <c>finished</c> and <c>stopped</c> (the totals and the reason).
/// Counts are totals for the run folder, carried over a resume.
/// </summary>
public sealed record ClassifyLogEvent(string Kind)
{
    public DateTime? Time { get; init; }
    public long? Read { get; init; }
    public long? Skipped { get; init; }
    public long? Decided { get; init; }
    public long? Dropped { get; init; }
    public long? Failed { get; init; }

    /// <summary>Rows that repeat an earlier row exactly / nearly; null when the rules do not look for duplicates.</summary>
    public long? ExactDuplicates { get; init; }

    public long? FuzzyDuplicates { get; init; }

    /// <summary>Per output, rows its sample did not keep / rows over its limit; null when no output has a sample, a
    /// limit or a held-out split.</summary>
    public IReadOnlyDictionary<string, long>? Unsampled { get; init; }

    public IReadOnlyDictionary<string, long>? OverLimit { get; init; }

    /// <summary>On <c>finished</c>: why the run ended before the end of its data (every output reached its limit).</summary>
    public string? EndedEarly { get; init; }

    public IReadOnlyDictionary<string, long>? Outputs { get; init; }
    public IReadOnlyDictionary<string, long>? Labels { get; init; }
    public double? RowsPerSecond { get; init; }
    public long? BytesRead { get; init; }
    public long? BytesTotal { get; init; }
    public long? InFlight { get; init; }
    public double? Seconds { get; init; }

    public string? Output { get; init; }
    public string? File { get; init; }
    public long? Rows { get; init; }
    public long? Bytes { get; init; }

    public string? Message { get; init; }
    public bool? Fatal { get; init; }
    public string? Reason { get; init; }

    public string? RulesHash { get; init; }
    public string? RulesName { get; init; }
    public int? Inputs { get; init; }
    public bool? Resumed { get; init; }

    private static readonly JsonSerializerOptions Compact = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>The event as its log line's object (nulls left out).</summary>
    public JsonObject ToJson()
    {
        var o = new JsonObject { ["kind"] = Kind };
        void Put(string name, JsonNode? value)
        {
            if (value is not null)
            {
                o[name] = value;
            }
        }
        static JsonObject? Map(IReadOnlyDictionary<string, long>? m)
        {
            if (m is null)
            {
                return null;
            }
            var x = new JsonObject();
            foreach (var (k, v) in m)
            {
                x[k] = v;
            }
            return x;
        }
        Put("time", Time?.ToString("O", CultureInfo.InvariantCulture));
        Put("rulesHash", RulesHash);
        Put("rulesName", RulesName);
        Put("inputs", Inputs);
        Put("resumed", Resumed);
        Put("output", Output);
        Put("file", File);
        Put("rows", Rows);
        Put("bytes", Bytes);
        Put("message", Message);
        Put("fatal", Fatal);
        Put("reason", Reason);
        Put("read", Read);
        Put("skipped", Skipped);
        Put("decided", Decided);
        Put("dropped", Dropped);
        Put("failed", Failed);
        Put("exactDuplicates", ExactDuplicates);
        Put("fuzzyDuplicates", FuzzyDuplicates);
        Put("outputs", Map(Outputs));
        Put("labels", Map(Labels));
        Put("unsampled", Map(Unsampled));
        Put("overLimit", Map(OverLimit));
        Put("endedEarly", EndedEarly);
        Put("rowsPerSecond", RowsPerSecond is { } r ? Math.Round(r, 2) : null);
        Put("bytesRead", BytesRead);
        Put("bytesTotal", BytesTotal);
        Put("inFlight", InFlight);
        Put("seconds", Seconds is { } s ? Math.Round(s, 3) : null);
        return o;
    }

    /// <summary>The event as one log line (no line break).</summary>
    public string ToLine() => ToJson().ToJsonString(Compact);
}

/// <summary>Reads the classification log's lines.</summary>
public static class ClassifyLog
{
    public const string FileName = "classify.log.jsonl";

    /// <summary>A line as an event, or null when it is empty, cut short or not a log line.</summary>
    public static ClassifyLogEvent? Parse(string line)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            return null;
        }
        try
        {
            using var doc = JsonDocument.Parse(line);
            var o = doc.RootElement;
            if (o.ValueKind != JsonValueKind.Object || !o.TryGetProperty("kind", out var kind) || kind.ValueKind != JsonValueKind.String)
            {
                return null;
            }
            return new ClassifyLogEvent(kind.GetString()!)
            {
                Time = Text(o, "time") is { } t && DateTime.TryParse(t, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at) ? at : null,
                Read = Long(o, "read"),
                Skipped = Long(o, "skipped"),
                Decided = Long(o, "decided"),
                Dropped = Long(o, "dropped"),
                Failed = Long(o, "failed"),
                ExactDuplicates = Long(o, "exactDuplicates"),
                FuzzyDuplicates = Long(o, "fuzzyDuplicates"),
                Outputs = Map(o, "outputs"),
                Labels = Map(o, "labels"),
                Unsampled = Map(o, "unsampled"),
                OverLimit = Map(o, "overLimit"),
                EndedEarly = Text(o, "endedEarly"),
                RowsPerSecond = Number(o, "rowsPerSecond"),
                BytesRead = Long(o, "bytesRead"),
                BytesTotal = Long(o, "bytesTotal"),
                InFlight = Long(o, "inFlight"),
                Seconds = Number(o, "seconds"),
                Output = Text(o, "output"),
                File = Text(o, "file"),
                Rows = Long(o, "rows"),
                Bytes = Long(o, "bytes"),
                Message = Text(o, "message"),
                Fatal = o.TryGetProperty("fatal", out var f) && f.ValueKind is JsonValueKind.True or JsonValueKind.False ? f.GetBoolean() : null,
                Reason = Text(o, "reason"),
                RulesHash = Text(o, "rulesHash"),
                RulesName = Text(o, "rulesName"),
                Inputs = (int?)Long(o, "inputs"),
                Resumed = o.TryGetProperty("resumed", out var r) && r.ValueKind is JsonValueKind.True or JsonValueKind.False ? r.GetBoolean() : null,
            };
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static double? Number(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;

    private static long? Long(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out var d) ? (long)d : null;

    private static string? Text(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static Dictionary<string, long>? Map(JsonElement o, string name)
    {
        if (!o.TryGetProperty(name, out var v) || v.ValueKind != JsonValueKind.Object)
        {
            return null;
        }
        var map = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (var p in v.EnumerateObject())
        {
            if (p.Value.ValueKind == JsonValueKind.Number && p.Value.TryGetDouble(out double d))
            {
                map[p.Name] = (long)d;
            }
        }
        return map;
    }
}

/// <summary>
/// Follows a classification log another process is appending to: each call returns the complete lines added
/// since the last one. The file is opened for the read and closed again; a line still being written is left for
/// the next call.
/// </summary>
public sealed class ClassifyLogReader
{
    private readonly string _path;
    private long _offset;

    public ClassifyLogReader(string path) => _path = path;

    public string Path => _path;

    public List<ClassifyLogEvent> ReadNew()
    {
        var events = new List<ClassifyLogEvent>();
        byte[] bytes;
        try
        {
            using var file = new FileStream(_path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (file.Length < _offset)
            {
                _offset = 0;
            }
            if (file.Length == _offset)
            {
                return events;
            }
            file.Seek(_offset, SeekOrigin.Begin);
            bytes = new byte[file.Length - _offset];
            int read = 0;
            while (read < bytes.Length)
            {
                int n = file.Read(bytes, read, bytes.Length - read);
                if (n <= 0)
                {
                    break;
                }
                read += n;
            }
            if (read < bytes.Length)
            {
                Array.Resize(ref bytes, read);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return events;
        }
        int end = Array.LastIndexOf(bytes, (byte)'\n');
        if (end < 0)
        {
            return events;
        }
        _offset += end + 1;
        foreach (var line in Encoding.UTF8.GetString(bytes, 0, end).Split('\n'))
        {
            if (ClassifyLog.Parse(line) is { } e)
            {
                events.Add(e);
            }
        }
        return events;
    }
}

/// <summary>How a classification log ends.</summary>
public enum ClassifyEnd
{
    /// <summary>No ending yet: running, or cut off.</summary>
    None,
    Paused,
    Finished,

    /// <summary>Stopped by the user, or on errors (see <see cref="ClassifyProgress.EndReason"/>).</summary>
    Stopped,
}

/// <summary>The numbers a classification run shows, built up from its log events in order.</summary>
public sealed class ClassifyProgress
{
    public bool Started { get; private set; }
    public string? RulesName { get; private set; }
    public long Read { get; private set; }
    public long Skipped { get; private set; }
    public long Decided { get; private set; }
    public long Dropped { get; private set; }
    public long Failed { get; private set; }
    public long ExactDuplicates { get; private set; }
    public long FuzzyDuplicates { get; private set; }

    /// <summary>The run looks for duplicates (its log lines carry the counts).</summary>
    public bool Dedupe { get; private set; }

    public IReadOnlyDictionary<string, long> Outputs { get; private set; } = new Dictionary<string, long>();
    public IReadOnlyDictionary<string, long> Labels { get; private set; } = new Dictionary<string, long>();

    /// <summary>Per output, rows its sample did not keep and rows over its limit (empty when no output has either).</summary>
    public IReadOnlyDictionary<string, long> Unsampled { get; private set; } = new Dictionary<string, long>();

    public IReadOnlyDictionary<string, long> OverLimit { get; private set; } = new Dictionary<string, long>();

    /// <summary>Why the run finished before the end of its data, when it did.</summary>
    public string? EndedEarly { get; private set; }

    public double? RowsPerSecond { get; private set; }
    public long BytesRead { get; private set; }
    public long BytesTotal { get; private set; }
    public long InFlight { get; private set; }
    public double Seconds { get; private set; }
    public ClassifyEnd End { get; private set; }
    public string? EndReason { get; private set; }
    public DateTime? LastEventTime { get; private set; }

    /// <summary>Blocks closed, in order.</summary>
    public List<BlockInfo> Blocks { get; } = new();

    /// <summary>The latest error messages (at most 50), newest last.</summary>
    public List<string> Errors { get; } = new();

    /// <summary>Bytes read of the inputs' total, 0 to 1.</summary>
    public double Fraction => BytesTotal <= 0 ? 0 : Math.Clamp(BytesRead / (double)BytesTotal, 0, 1);

    /// <summary>The time left at the pace so far (bytes read over seconds run), or null when it cannot be told.</summary>
    public TimeSpan? Remaining =>
        End == ClassifyEnd.None && Seconds > 0 && BytesRead > 0 && BytesTotal > BytesRead
            ? TimeSpan.FromSeconds(Seconds * (BytesTotal - BytesRead) / BytesRead)
            : null;

    public void Apply(ClassifyLogEvent e)
    {
        LastEventTime = e.Time ?? LastEventTime;
        switch (e.Kind)
        {
            case "start":
                Started = true;
                End = ClassifyEnd.None;
                EndReason = null;
                RulesName = e.RulesName ?? RulesName;
                Totals(e);
                break;
            case "progress":
                Totals(e);
                break;
            case "block":
                if (e.Output is not null && e.File is not null)
                {
                    Blocks.Add(new BlockInfo(e.Output, e.File, e.Rows ?? 0, e.Bytes ?? 0));
                }
                break;
            case "error":
                if (e.Message is { } m)
                {
                    Errors.Add(m);
                    if (Errors.Count > 50)
                    {
                        Errors.RemoveAt(0);
                    }
                }
                break;
            case "paused":
                Totals(e);
                End = ClassifyEnd.Paused;
                EndReason = e.Reason;
                break;
            case "finished":
                Totals(e);
                End = ClassifyEnd.Finished;
                EndReason = e.Reason;
                EndedEarly = e.EndedEarly;
                break;
            case "stopped":
                Totals(e);
                End = ClassifyEnd.Stopped;
                EndReason = e.Reason ?? e.Message;
                break;
        }
    }

    public void Apply(IEnumerable<ClassifyLogEvent> events)
    {
        foreach (var e in events)
        {
            Apply(e);
        }
    }

    /// <summary>The progress a log file holds so far (empty when there is no file).</summary>
    public static ClassifyProgress FromLog(string path)
    {
        var p = new ClassifyProgress();
        p.Apply(new ClassifyLogReader(path).ReadNew());
        return p;
    }

    private void Totals(ClassifyLogEvent e)
    {
        Read = e.Read ?? Read;
        Skipped = e.Skipped ?? Skipped;
        Decided = e.Decided ?? Decided;
        Dropped = e.Dropped ?? Dropped;
        Failed = e.Failed ?? Failed;
        ExactDuplicates = e.ExactDuplicates ?? ExactDuplicates;
        FuzzyDuplicates = e.FuzzyDuplicates ?? FuzzyDuplicates;
        Dedupe |= e.ExactDuplicates is not null || e.FuzzyDuplicates is not null;
        Outputs = e.Outputs ?? Outputs;
        Labels = e.Labels ?? Labels;
        Unsampled = e.Unsampled ?? Unsampled;
        OverLimit = e.OverLimit ?? OverLimit;
        RowsPerSecond = e.RowsPerSecond ?? RowsPerSecond;
        BytesRead = e.BytesRead ?? BytesRead;
        BytesTotal = e.BytesTotal ?? BytesTotal;
        InFlight = e.InFlight ?? InFlight;
        Seconds = e.Seconds ?? Seconds;
    }
}

/// <summary>What a classification run folder is, as far as its files say.</summary>
public enum ClassifyRunState
{
    /// <summary>No manifest: nothing was committed.</summary>
    NotStarted,

    /// <summary>A process is writing its log now.</summary>
    Running,
    Paused,
    Finished,

    /// <summary>It stopped on errors or was stopped, and can be resumed.</summary>
    Stopped,

    /// <summary>Nothing is writing it and it has no ending: the process was killed or died. It can be resumed.</summary>
    Interrupted,
}

/// <summary>A run folder read from disk.</summary>
public sealed class ClassifyRunInfo
{
    public required string Directory { get; init; }
    public string Name => System.IO.Path.GetFileName(Directory.TrimEnd('/', '\\'));
    public ClassifyRunState State { get; init; }
    public string? RulesName { get; init; }
    public string? RulesHash { get; init; }
    public ClassifyCounts Counts { get; init; } = new();
    public IReadOnlyList<ManifestInput> Inputs { get; init; } = [];
    public IReadOnlyList<BlockInfo> Blocks { get; init; } = [];
    public DateTime? Started { get; init; }
    public DateTime? Updated { get; init; }
    public double Seconds { get; init; }

    /// <summary>Which duplicates the run looks for (<c>exact</c>, <c>fuzzy</c>, <c>exact+fuzzy</c>), or null.</summary>
    public string? Dedupe { get; init; }

    /// <summary>Why it stopped, when it did.</summary>
    public string? Reason { get; init; }

    /// <summary>Why it finished before the end of its data (every output reached its limit), when it did.</summary>
    public string? EndedEarly { get; init; }

    /// <summary>Whether the run's rules hold rows of an output out into a twin that has closed blocks.</summary>
    public bool HasHeldOut(string output) => Blocks.Any(b => b.Output == OutputSpec.HeldOutName(output));

    /// <summary>The closed blocks of one output, as full paths (for "Train on this").</summary>
    public IEnumerable<string> BlockPaths(string output) =>
        Blocks.Where(b => b.Output == output).Select(b => System.IO.Path.Combine(Directory, b.File));
}

/// <summary>Reads run folders: what each is and how far it got.</summary>
public static class ClassifyRuns
{
    /// <summary>The file anyone writes into a run folder to ask the run to stop at the next commit.</summary>
    public const string PauseFile = "PAUSE";

    /// <summary>The copy of the rules a run ran with.</summary>
    public const string RulesFile = "rules.classify.json";

    /// <summary>True when the folder is a run's (it has a manifest or a log).</summary>
    public static bool IsRun(string directory) =>
        File.Exists(ClassifyManifest.PathIn(directory)) || File.Exists(System.IO.Path.Combine(directory, ClassifyLog.FileName));

    /// <summary>Asks a running classification to pause: an empty PAUSE file in its folder.</summary>
    public static void RequestPause(string directory) =>
        File.WriteAllBytes(System.IO.Path.Combine(directory, PauseFile), []);

    /// <summary>The runs directly inside a folder, newest first.</summary>
    public static List<ClassifyRunInfo> List(string folder, Func<string, bool>? isBeingWritten = null)
    {
        if (!System.IO.Directory.Exists(folder))
        {
            return new List<ClassifyRunInfo>();
        }
        return System.IO.Directory.EnumerateDirectories(folder)
            .Where(IsRun)
            .Select(d => Describe(d, isBeingWritten))
            .OrderByDescending(r => r.Updated ?? r.Started ?? DateTime.MinValue)
            .ToList();
    }

    /// <summary>A run folder's state and counts, from its manifest and whether its log is being written.</summary>
    public static ClassifyRunInfo Describe(string folder, Func<string, bool>? isBeingWritten = null)
    {
        isBeingWritten ??= IsBeingWritten;
        var manifest = ClassifyManifest.TryLoad(folder);
        string log = System.IO.Path.Combine(folder, ClassifyLog.FileName);
        bool writing = isBeingWritten(log);
        if (manifest is null)
        {
            return new ClassifyRunInfo { Directory = folder, State = writing ? ClassifyRunState.Running : ClassifyRunState.NotStarted };
        }
        var state = writing ? ClassifyRunState.Running
            : manifest.Finished ? ClassifyRunState.Finished
            : manifest.Paused ? ClassifyRunState.Paused
            : manifest.Stopped is not null ? ClassifyRunState.Stopped
            : ClassifyRunState.Interrupted;
        return new ClassifyRunInfo
        {
            Directory = folder,
            State = state,
            RulesName = manifest.RulesName,
            RulesHash = manifest.RulesHash,
            Counts = manifest.Counts,
            Inputs = manifest.Inputs,
            Blocks = manifest.Blocks,
            Started = manifest.Started == default ? null : manifest.Started,
            Updated = manifest.Updated == default ? null : manifest.Updated,
            Seconds = manifest.Seconds,
            Dedupe = manifest.Dedupe,
            Reason = manifest.Stopped,
            EndedEarly = manifest.EndedEarly,
        };
    }

    /// <summary>True while a process has the file open for writing (the run keeps its log open while it runs).</summary>
    public static bool IsBeingWritten(string path)
    {
        try
        {
            using var probe = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None);
            return false;
        }
        catch (FileNotFoundException)
        {
            return false;
        }
        catch (DirectoryNotFoundException)
        {
            return false;
        }
        catch (IOException)
        {
            return true;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }
}
