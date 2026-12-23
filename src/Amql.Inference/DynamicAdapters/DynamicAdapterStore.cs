using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The store of dynamically learned adapters and of the candidates (recorded requests and replies) they are trained
/// from, under one root (the server's is <c>&lt;container&gt;/adapters/models/&lt;model&gt;/dynamic-adapters</c>):
/// <code>
/// registry.json
/// adapters/&lt;prefix&gt;/&lt;version&gt;/                     an amql-lora-v1 folder + dynamic.json
/// counts/&lt;prefix&gt;.json                             the prefix's sightings (and, in memory mode, its scenarios' counts)
/// candidates/&lt;prefix&gt;/prefix.json                   the canonical prefix                     (disk mode only)
/// candidates/&lt;prefix&gt;/&lt;scenario&gt;/scenario.json        label, seen, last_seen                   (disk mode only)
/// candidates/&lt;prefix&gt;/&lt;scenario&gt;/&lt;yyyyMMddHHmmssfff&gt;-&lt;seq&gt;.jsonl   segments, one candidate per line (disk mode only)
/// </code>
/// With <see cref="DynamicCandidateStorage.Memory"/> nothing a client sent or the model replied is written: the
/// prefix's text and its candidates are held in memory for limited times (DynamicAdapterStore.Memory.cs), and the
/// files hold hashes, counts, times and adapter weights only. On disk, the store trims itself as it records, so
/// recording forever keeps the candidates within <see cref="DynamicAdapterLimits"/> (give or take one open segment
/// per scenario). One lock guards all state; other processes may read the files while this one writes.
/// </summary>
public sealed partial class DynamicAdapterStore : IDisposable
{
    /// <summary>The store's folder name beside a model's manually maintained adapters.</summary>
    public const string Folder = "dynamic-adapters";

    /// <summary>The folder of adapter versions.</summary>
    public const string AdaptersFolder = "adapters";

    /// <summary>The folder of candidates.</summary>
    public const string CandidatesFolder = "candidates";

    /// <summary>The registry of active, previous and rejected versions.</summary>
    public const string RegistryFile = "registry.json";

    /// <summary>A prefix's canonical prompt and tools.</summary>
    public const string PrefixFile = "prefix.json";

    /// <summary>A scenario's label and counts.</summary>
    public const string ScenarioFile = "scenario.json";

    /// <summary>The description an activated version carries beside its adapter files.</summary>
    public const string DynamicFile = "dynamic.json";

    private const string SegmentExtension = ".jsonl";
    private const int ScenarioWriteEvery = 16;

    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };

    private readonly object _gate = new();
    private readonly Dictionary<string, PrefixState> _prefixes = new(StringComparer.Ordinal);
    private long _bytes;
    private long _sinceTrim;
    private int _seq;
    private bool _disposed;

    /// <summary>Opens the store on a root, creating its folders, reading the candidates' accounting and the counts, and
    /// trimming. <paramref name="clock"/> is the time the memory limits go by (UTC; tests set their own).</summary>
    public DynamicAdapterStore(string root, DynamicAdapterLimits? limits = null, Func<DateTime>? clock = null)
    {
        Root = Path.GetFullPath(root);
        Limits = limits ?? new DynamicAdapterLimits();
        _clock = clock ?? (() => DateTime.UtcNow);
        Directory.CreateDirectory(Path.Combine(Root, AdaptersFolder));
        if (!InMemory)
        {
            Directory.CreateDirectory(CandidatesRoot);
            Scan();
        }
        LoadRegistry();
        LoadCounts();
        if (!InMemory)
        {
            Trim();
        }
        _timer = new Timer(_ => Tick(), null, TickEvery, TickEvery);
    }

    /// <summary>The store's root folder.</summary>
    public string Root { get; }

    /// <summary>The limits the store keeps to.</summary>
    public DynamicAdapterLimits Limits { get; }

    /// <summary>The bytes of candidates kept: segments on disk as accounted, or held in memory.</summary>
    public long CandidateBytes
    {
        get
        {
            lock (_gate)
            {
                return InMemory ? _heldBytes : _bytes;
            }
        }
    }

    private string CandidatesRoot => Path.Combine(Root, CandidatesFolder);

    // ---- recording ----------------------------------------------------------------------------------------

    /// <summary>
    /// Keeps a candidate under its prefix and scenario. On disk: writes <c>prefix.json</c> when absent, appends the
    /// line to the scenario's open segment (rolling it at the segment limits) and trims when due. In memory: holds it
    /// when the prefix is collecting (<see cref="Sighted"/>), else keeps nothing; false then.
    /// </summary>
    public bool Record(DynamicPrefix prefix, DynamicCandidate candidate)
    {
        RequireName(prefix.Hash, nameof(prefix));
        RequireName(candidate.Scenario, nameof(candidate));
        if (InMemory)
        {
            return Hold(prefix, candidate);
        }
        byte[] line = Encoding.UTF8.GetBytes(candidate.ToJsonLine() + "\n");
        DateTime at = candidate.At == default ? DateTime.UtcNow : candidate.At.ToUniversalTime();
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var p = GetOrAddPrefix(prefix);
            bool newScenario = !p.Scenarios.TryGetValue(candidate.Scenario, out var s);
            if (s is null)
            {
                s = new ScenarioState(p.Hash, candidate.Scenario, Path.Combine(p.Dir, candidate.Scenario));
                p.Scenarios[s.Hash] = s;
            }
            Directory.CreateDirectory(s.Dir);
            if (s.Stream is null)
            {
                OpenSegment(s);
            }
            var seg = s.Segments[^1];
            s.Stream!.Write(line);
            s.Stream.Flush();
            seg.Bytes += line.Length;
            seg.Lines++;
            _bytes += line.Length;
            _sinceTrim += line.Length;
            s.Seen++;
            s.Label = candidate.Label;
            if (at > s.LastSeen)
            {
                s.LastSeen = at;
            }
            s.Pending++;
            if (newScenario || s.Pending >= ScenarioWriteEvery)
            {
                WriteScenario(s);
            }
            if (seg.Bytes >= Limits.SegmentBytes || seg.Lines >= Limits.SegmentLines)
            {
                CloseSegment(s);
                WriteScenario(s);
                var report = new TrimCounter();
                TrimScenario(s, report);
            }
            if (_sinceTrim >= Limits.TrimEveryBytes || _bytes > Limits.MaxCandidateBytes ||
                p.Scenarios.Count > Limits.MaxScenariosPerPrefix || _prefixes.Count > Limits.MaxPrefixes)
            {
                TrimLocked();
            }
        }
        return true;
    }

    private PrefixState GetOrAddPrefix(DynamicPrefix prefix)
    {
        if (!_prefixes.TryGetValue(prefix.Hash, out var p))
        {
            p = new PrefixState(prefix.Hash, Path.Combine(CandidatesRoot, prefix.Hash));
            _prefixes[p.Hash] = p;
        }
        if (!p.HasPrefixFile)
        {
            Directory.CreateDirectory(p.Dir);
            string file = Path.Combine(p.Dir, PrefixFile);
            if (!File.Exists(file))
            {
                WriteAtomic(file, prefix.ToJson().ToJsonString(Indented));
            }
            p.HasPrefixFile = true;
            p.Created = DateTime.UtcNow;
        }
        return p;
    }

    private void OpenSegment(ScenarioState s)
    {
        string path;
        do
        {
            string name = DateTime.UtcNow.ToString("yyyyMMddHHmmssfff", CultureInfo.InvariantCulture) + "-" +
                (_seq++ % 10000).ToString("D4", CultureInfo.InvariantCulture) + SegmentExtension;
            path = Path.Combine(s.Dir, name);
        }
        while (File.Exists(path));
        s.Stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read, 4096);
        s.Segments.Add(new Segment(path));
    }

    private static void CloseSegment(ScenarioState s)
    {
        s.Stream?.Dispose();
        s.Stream = null;
    }

    private static void WriteScenario(ScenarioState s)
    {
        var obj = new JsonObject
        {
            ["label"] = s.Label,
            ["seen"] = s.Seen,
            ["last_seen"] = s.LastSeen.ToString("o", CultureInfo.InvariantCulture),
        };
        try
        {
            Directory.CreateDirectory(s.Dir);
            WriteAtomic(Path.Combine(s.Dir, ScenarioFile), obj.ToJsonString(Indented));
            s.Pending = 0;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Left pending: written at the next opportunity.
        }
    }

    // ---- trimming -----------------------------------------------------------------------------------------

    /// <summary>
    /// Deletes candidates beyond the limits: each scenario's oldest segments past <c>MaxPerScenario</c>, the
    /// least recently seen scenarios past <c>MaxScenariosPerPrefix</c>, the least recently seen prefixes past
    /// <c>MaxPrefixes</c>, then the globally oldest segments until the bytes are within
    /// <c>MaxCandidateBytes</c>. A file another process holds is skipped and left for the next trim.
    /// </summary>
    public TrimReport Trim()
    {
        lock (_gate)
        {
            if (InMemory)
            {
                ExpireLocked(_clock());
                return TrimHeldLocked();
            }
            return TrimLocked();
        }
    }

    private TrimReport TrimLocked()
    {
        var r = new TrimCounter();
        _sinceTrim = 0;

        foreach (var s in _prefixes.Values.SelectMany(p => p.Scenarios.Values).ToList())
        {
            TrimScenario(s, r);
        }

        foreach (var p in _prefixes.Values.ToList())
        {
            int excess = p.Scenarios.Count - Limits.MaxScenariosPerPrefix;
            foreach (var s in p.Scenarios.Values.OrderBy(s => s.LastSeen).ThenBy(s => s.Hash, StringComparer.Ordinal).ToList())
            {
                if (excess <= 0)
                {
                    break;
                }
                if (DeleteScenario(p, s, r))
                {
                    r.Scenarios++;
                    excess--;
                }
            }
        }

        int prefixExcess = _prefixes.Count - Limits.MaxPrefixes;
        foreach (var p in _prefixes.Values.OrderBy(p => p.LastSeen).ThenBy(p => p.Hash, StringComparer.Ordinal).ToList())
        {
            if (prefixExcess <= 0)
            {
                break;
            }
            if (DeletePrefix(p, r))
            {
                r.Prefixes++;
                prefixExcess--;
            }
        }

        if (_bytes > Limits.MaxCandidateBytes)
        {
            var all = _prefixes.Values.SelectMany(p => p.Scenarios.Values)
                .SelectMany(s => s.Segments.Select(g => (Scenario: s, Segment: g)))
                .ToList();
            var closed = all.Where(x => !x.Scenario.IsOpen(x.Segment)).OrderBy(x => x.Segment.Name, StringComparer.Ordinal).ThenBy(x => x.Segment.Path, StringComparer.Ordinal);
            var open = all.Where(x => x.Scenario.IsOpen(x.Segment)).OrderBy(x => x.Segment.Name, StringComparer.Ordinal).ThenBy(x => x.Segment.Path, StringComparer.Ordinal);
            foreach (var (s, g) in closed.Concat(open).ToList())
            {
                if (_bytes <= Limits.MaxCandidateBytes)
                {
                    break;
                }
                if (s.IsOpen(g))
                {
                    CloseSegment(s);
                    WriteScenario(s);
                }
                DeleteSegment(s, g, r);
            }
        }

        return new TrimReport(r.Segments, r.Scenarios, r.Prefixes, r.Bytes);
    }

    /// <summary>
    /// Deletes a prefix's candidates and counts: its folder under <c>candidates/</c> (<c>prefix.json</c> included), its
    /// counts file, and in memory its text and held candidates; its adapter versions and registry entry are left as
    /// they are. False when it had none; a file another process holds is left for the next trim.
    /// </summary>
    public bool DeleteCandidates(string prefixHash)
    {
        RequireName(prefixHash, nameof(prefixHash));
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return DeleteCandidatesLocked(prefixHash);
        }
    }

    private bool DeleteCandidatesLocked(string prefixHash)
    {
        bool had = ForgetCounts(prefixHash);
        if (_prefixes.TryGetValue(prefixHash, out var p))
        {
            DeletePrefix(p, new TrimCounter());
            had = true;
        }
        string dir = Path.Combine(CandidatesRoot, prefixHash);
        had |= Directory.Exists(dir);
        TryDeleteDirectory(dir);
        return had;
    }

    private void TrimScenario(ScenarioState s, TrimCounter r)
    {
        int i = 0;
        while (s.Stored > Limits.MaxPerScenario && s.Segments.Count - i > 1)
        {
            var g = s.Segments[i];
            if (!DeleteSegment(s, g, r))
            {
                i++;
            }
        }
    }

    private bool DeleteSegment(ScenarioState s, Segment g, TrimCounter r)
    {
        if (!TryDelete(g.Path))
        {
            return false;
        }
        s.Segments.Remove(g);
        _bytes -= g.Bytes;
        r.Segments++;
        r.Bytes += g.Bytes;
        return true;
    }

    private bool DeleteScenario(PrefixState p, ScenarioState s, TrimCounter r)
    {
        CloseSegment(s);
        foreach (var g in s.Segments.ToList())
        {
            DeleteSegment(s, g, r);
        }
        if (s.Segments.Count > 0)
        {
            return false;
        }
        TryDelete(Path.Combine(s.Dir, ScenarioFile));
        TryDeleteDirectory(s.Dir);
        p.Scenarios.Remove(s.Hash);
        return true;
    }

    private bool DeletePrefix(PrefixState p, TrimCounter r)
    {
        foreach (var s in p.Scenarios.Values.ToList())
        {
            DeleteScenario(p, s, r);
        }
        if (p.Scenarios.Count > 0)
        {
            return false;
        }
        TryDelete(Path.Combine(p.Dir, PrefixFile));
        TryDeleteDirectory(p.Dir);
        _prefixes.Remove(p.Hash);
        return true;
    }

    private static bool TryDelete(string path)
    {
        try
        {
            File.Delete(path);
            return true;
        }
        catch (DirectoryNotFoundException)
        {
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static bool TryDeleteDirectory(string dir)
    {
        try
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    // ---- reading ------------------------------------------------------------------------------------------

    /// <summary>The prefixes that have candidates on disk, or in memory those counted, sorted.</summary>
    public IReadOnlyList<string> Prefixes()
    {
        lock (_gate)
        {
            return (InMemory ? _counted.Keys : (IEnumerable<string>)_prefixes.Keys).OrderBy(k => k, StringComparer.Ordinal).ToList();
        }
    }

    /// <summary>A prefix's canonical prompt and tools: from its <c>prefix.json</c>, or in memory the text held while it
    /// is collecting; else null.</summary>
    public DynamicPrefix? ReadPrefix(string prefixHash)
    {
        RequireName(prefixHash, nameof(prefixHash));
        if (InMemory)
        {
            lock (_gate)
            {
                return _counted.TryGetValue(prefixHash, out var c) ? c.Text : null;
            }
        }
        string file = Path.Combine(CandidatesRoot, prefixHash, PrefixFile);
        try
        {
            return JsonNode.Parse(ReadShared(file)) is { } node ? DynamicPrefix.FromJson(node) : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or FormatException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>A prefix's scenarios as accounted in memory, most seen first.</summary>
    public IReadOnlyList<DynamicScenarioInfo> Scenarios(string prefixHash)
    {
        lock (_gate)
        {
            if (InMemory)
            {
                return HeldScenarios(prefixHash);
            }
            if (!_prefixes.TryGetValue(prefixHash, out var p))
            {
                return [];
            }
            return p.Scenarios.Values
                .Select(s => new DynamicScenarioInfo(s.Hash, s.Label, s.Seen, s.Stored, s.LastSeen))
                .OrderByDescending(s => s.Seen).ThenBy(s => s.Hash, StringComparer.Ordinal)
                .ToList();
        }
    }

    /// <summary>A prefix's candidates (one scenario's when given), oldest first: on disk with unparsable lines skipped,
    /// or those held in memory.</summary>
    public IEnumerable<DynamicCandidate> Read(string prefixHash, string? scenarioHash = null) =>
        InMemory ? ReadHeld(prefixHash, scenarioHash) : ReadFrom(Root, prefixHash, scenarioHash);

    /// <summary>
    /// A prefix's candidates (one scenario's when given) read straight from a store root, oldest first, with no
    /// store open: files are shared for reading and writing, so another process may be recording meanwhile.
    /// Unparsable lines (a half-written last one, say) and files deleted while reading are skipped.
    /// </summary>
    public static IEnumerable<DynamicCandidate> ReadFrom(string root, string prefixHash, string? scenarioHash = null)
    {
        RequireName(prefixHash, nameof(prefixHash));
        if (scenarioHash is not null)
        {
            RequireName(scenarioHash, nameof(scenarioHash));
        }
        string prefixDir = Path.Combine(Path.GetFullPath(root), CandidatesFolder, prefixHash);
        var segments = new List<(string Name, string Path)>();
        try
        {
            IEnumerable<string> dirs = scenarioHash is null
                ? Directory.EnumerateDirectories(prefixDir)
                : [Path.Combine(prefixDir, scenarioHash)];
            foreach (string dir in dirs)
            {
                if (!Directory.Exists(dir))
                {
                    continue;
                }
                foreach (string file in Directory.EnumerateFiles(dir, "*" + SegmentExtension))
                {
                    segments.Add((System.IO.Path.GetFileName(file), file));
                }
            }
        }
        catch (DirectoryNotFoundException)
        {
            yield break;
        }
        segments.Sort((a, b) =>
        {
            int byName = string.CompareOrdinal(a.Name, b.Name);
            return byName != 0 ? byName : string.CompareOrdinal(a.Path, b.Path);
        });
        foreach (var (_, file) in segments)
        {
            List<string> lines;
            try
            {
                lines = ReadLines(file);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                continue;
            }
            foreach (string line in lines)
            {
                if (DynamicCandidate.Parse(line) is { } c)
                {
                    yield return c;
                }
            }
        }
    }

    private static List<string> ReadLines(string file)
    {
        var lines = new List<string>();
        using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var reader = new StreamReader(stream, Encoding.UTF8);
        while (reader.ReadLine() is { } line)
        {
            lines.Add(line);
        }
        return lines;
    }

    private static string ReadShared(string file)
    {
        using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }

    // ---- scanning -----------------------------------------------------------------------------------------

    private void Scan()
    {
        foreach (string prefixDir in Directory.EnumerateDirectories(CandidatesRoot))
        {
            string hash = Path.GetFileName(prefixDir);
            if (!IsName(hash))
            {
                continue;
            }
            string prefixFile = Path.Combine(prefixDir, PrefixFile);
            var p = new PrefixState(hash, prefixDir)
            {
                HasPrefixFile = File.Exists(prefixFile),
                Created = File.Exists(prefixFile) ? File.GetLastWriteTimeUtc(prefixFile) : Directory.GetLastWriteTimeUtc(prefixDir),
            };
            foreach (string scenarioDir in Directory.EnumerateDirectories(prefixDir))
            {
                string shash = Path.GetFileName(scenarioDir);
                if (!IsName(shash))
                {
                    continue;
                }
                var s = new ScenarioState(hash, shash, scenarioDir);
                var files = Directory.EnumerateFiles(scenarioDir, "*" + SegmentExtension)
                    .OrderBy(f => Path.GetFileName(f), StringComparer.Ordinal).ToList();
                DateTime newest = DateTime.MinValue;
                foreach (string f in files)
                {
                    var info = new FileInfo(f);
                    s.Segments.Add(new Segment(f) { Bytes = info.Length, Lines = CountLines(f) });
                    _bytes += info.Length;
                    if (info.LastWriteTimeUtc > newest)
                    {
                        newest = info.LastWriteTimeUtc;
                    }
                }
                s.Seen = s.Stored;
                s.LastSeen = newest;
                try
                {
                    if (JsonNode.Parse(ReadShared(Path.Combine(scenarioDir, ScenarioFile))) is JsonObject obj)
                    {
                        s.Label = obj["label"]?.GetValue<string>() ?? "";
                        s.Seen = Math.Max(s.Stored, obj["seen"]?.GetValue<long>() ?? 0);
                        if (obj["last_seen"]?.GetValue<string>() is { } ls)
                        {
                            s.LastSeen = DateTime.Parse(ls, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind).ToUniversalTime();
                        }
                    }
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or FormatException or InvalidOperationException)
                {
                    // No or unreadable scenario.json: the counts come from the segments.
                }
                if (s.Label.Length == 0 && files.Count > 0)
                {
                    s.Label = ReadLines(files[^1]).Select(DynamicCandidate.Parse).LastOrDefault(c => c is not null)?.Label ?? "";
                }
                if (s.Segments.Count > 0 || File.Exists(Path.Combine(scenarioDir, ScenarioFile)))
                {
                    p.Scenarios[shash] = s;
                }
            }
            _prefixes[hash] = p;
        }
    }

    private static int CountLines(string file)
    {
        using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        byte[] buffer = new byte[64 * 1024];
        int lines = 0;
        int read;
        byte last = (byte)'\n';
        while ((read = stream.Read(buffer, 0, buffer.Length)) > 0)
        {
            lines += buffer.AsSpan(0, read).Count((byte)'\n');
            last = buffer[read - 1];
        }
        return last == (byte)'\n' ? lines : lines + 1;
    }

    // ---- helpers ------------------------------------------------------------------------------------------

    private static bool IsName(string s) =>
        s.Length is > 0 and <= 128 && s.All(c => c is (>= '0' and <= '9') or (>= 'a' and <= 'z') or (>= 'A' and <= 'Z') or '-' or '_');

    private static void RequireName(string s, string param)
    {
        if (!IsName(s))
        {
            throw new ArgumentException($"'{s}' is not a hash or version name (letters, digits, '-' and '_').", param);
        }
    }

    private static void WriteAtomic(string path, string text)
    {
        string dir = Path.GetDirectoryName(path)!;
        string temp = Path.Combine(dir, $".{Path.GetFileName(path)}.{Guid.NewGuid():N}.tmp");
        File.WriteAllText(temp, text, new UTF8Encoding(false));
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                File.Move(temp, path, overwrite: true);
                return;
            }
            catch (Exception ex) when ((ex is IOException or UnauthorizedAccessException) && attempt < 5)
            {
                Thread.Sleep(10 * (attempt + 1));
            }
            catch
            {
                TryDelete(temp);
                throw;
            }
        }
    }

    /// <summary>Closes the open segments, writes the scenario and counts files still pending, and lets go of every
    /// text and candidate held in memory.</summary>
    public void Dispose()
    {
        _timer.Dispose();
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            FlushCountsLocked();
            ClearHeldLocked();
            foreach (var s in _prefixes.Values.SelectMany(p => p.Scenarios.Values))
            {
                CloseSegment(s);
                if (s.Pending > 0)
                {
                    WriteScenario(s);
                }
            }
        }
    }

    private sealed class Segment(string path)
    {
        public string Path { get; } = path;
        public string Name { get; } = System.IO.Path.GetFileName(path);
        public long Bytes { get; set; }
        public int Lines { get; set; }
    }

    private sealed class ScenarioState(string prefix, string hash, string dir)
    {
        public string Prefix { get; } = prefix;
        public string Hash { get; } = hash;
        public string Dir { get; } = dir;
        public string Label { get; set; } = "";
        public long Seen { get; set; }
        public DateTime LastSeen { get; set; } = DateTime.MinValue;
        public List<Segment> Segments { get; } = [];
        public FileStream? Stream { get; set; }
        public int Pending { get; set; }
        public int Stored => Segments.Sum(g => g.Lines);
        public bool IsOpen(Segment g) => Stream is not null && Segments.Count > 0 && ReferenceEquals(Segments[^1], g);
    }

    private sealed class PrefixState(string hash, string dir)
    {
        public string Hash { get; } = hash;
        public string Dir { get; } = dir;
        public bool HasPrefixFile { get; set; }
        public DateTime Created { get; set; }
        public Dictionary<string, ScenarioState> Scenarios { get; } = new(StringComparer.Ordinal);
        public DateTime LastSeen => Scenarios.Count == 0 ? Created : Scenarios.Values.Max(s => s.LastSeen);
    }

    private sealed class TrimCounter
    {
        public int Segments;
        public int Scenarios;
        public int Prefixes;
        public long Bytes;
    }
}
