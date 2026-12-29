using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;

namespace Amql.Inference.DynamicAdapters;

/// <summary>
/// The counts of every prefix, and in memory mode the text and candidates of those collecting.
/// <para>
/// Each request made against a prefix is a sighting (<see cref="Sighted"/>): it counts, and its time is kept. A prefix
/// seen fewer than <see cref="DynamicAdapterLimits.CollectAfter"/> times keeps nothing else, in memory or on disk.
/// From that sighting on it is collecting: in memory mode its text (system prompt and tools) is held, and the
/// candidates recorded under it are held with it, each for <see cref="DynamicAdapterLimits.CandidateLifetime"/> after
/// it was recorded; the text and every candidate go when the prefix has not been seen for
/// <see cref="DynamicAdapterLimits.PrefixIdle"/>, and it is back to its counts, collecting again from its next
/// sighting. The byte budget and the per-scenario, per-prefix and prefix caps hold as on disk. Expiry runs on a timer
/// and before each write.
/// </para>
/// <para>
/// <c>counts/&lt;prefix&gt;.json</c>, the only file of a prefix in memory mode, is
/// <c>{"format":"amql-dynamic-counts-v1","prefix","seen","last_seen","scenarios":[{"hash","seen","last_seen","tool"}],
/// "sample_next"?,"sample_failures"?}</c>: hashes, counts and times. The last two are when a bake from samples may next
/// be tried and how many in a row did not end in a version (<see cref="SampleSchedule"/>). A scenario's <c>tool</c> is the hash of the tool of a scenario that is exactly one call
/// (<see cref="ScenarioHash.ToolHash"/>), resolved against the prefix's tools once its text is held again, so a promotion
/// counts traffic from before a restart. On disk the file has no scenarios (they are in <c>scenario.json</c>).
/// Counts are written on the timer and when the store closes, not with every request.
/// </para>
/// </summary>
public sealed partial class DynamicAdapterStore
{
    /// <summary>The folder of the prefixes' counts.</summary>
    public const string CountsFolder = "counts";

    /// <summary>The counts files' format tag.</summary>
    public const string CountsFormat = "amql-dynamic-counts-v1";

    /// <summary>How often the timer expires held text and writes changed counts.</summary>
    public static readonly TimeSpan TickEvery = TimeSpan.FromSeconds(5);

    private readonly Dictionary<string, Counted> _counted = new(StringComparer.Ordinal);
    private readonly Func<DateTime> _clock;
    private readonly Timer _timer;
    private long _heldBytes;

    /// <summary>Where candidates are kept.</summary>
    public DynamicCandidateStorage Storage => Limits.Storage;

    /// <summary>Whether nothing a client sent or the model replied is written (<see cref="DynamicCandidateStorage.Memory"/>).</summary>
    public bool InMemory => Limits.Storage == DynamicCandidateStorage.Memory;

    private string CountsRoot => Path.Combine(Root, CountsFolder);

    // ---- sightings ----------------------------------------------------------------------------------------

    /// <summary>
    /// Counts a request made against <paramref name="prefix"/> and returns whether it is collecting: seen at least
    /// <see cref="DynamicAdapterLimits.CollectAfter"/> times (this one included). In memory mode a collecting prefix
    /// holds its text from now until it goes idle; below the threshold nothing but the hash, the count and the time
    /// is kept. A request that is not collected must not be recorded.
    /// </summary>
    public bool Sighted(DynamicPrefix prefix)
    {
        RequireName(prefix.Hash, nameof(prefix));
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            DateTime now = _clock();
            ExpireLocked(now);
            var c = CountedFor(prefix.Hash);
            c.Seen++;
            c.LastSeen = now;
            c.Dirty = true;
            bool collecting = c.Seen >= Math.Max(1, Limits.CollectAfter);
            if (collecting && InMemory && c.Text is null)
            {
                c.Text = prefix;
                TrimHeldLocked();
                collecting = c.Text is not null;
            }
            EvictCountedLocked();
            return collecting;
        }
    }

    /// <summary>A prefix's counts and what of it is held, or null when it was never seen (or was forgotten).</summary>
    public DynamicPrefixCounts? Counts(string prefixHash)
    {
        lock (_gate)
        {
            if (!_counted.TryGetValue(prefixHash, out var c))
            {
                return null;
            }
            bool collecting = InMemory ? c.Text is not null : c.Seen >= Math.Max(1, Limits.CollectAfter);
            return new DynamicPrefixCounts(c.Hash, c.Seen, c.LastSeen, collecting, c.Text is not null, c.Held.Count,
                c.Held.Sum(h => h.Bytes), c.Scenarios.Count, c.Scenarios.Values.Count(s => s.Label is not null));
        }
    }

    /// <summary>When a bake from samples of the prefix may next start and how many in a row did not end in a version;
    /// null when none was ever tried (or the prefix is not counted).</summary>
    public (DateTime Next, int Failures)? SampleSchedule(string prefixHash)
    {
        lock (_gate)
        {
            return _counted.TryGetValue(prefixHash, out var c) && c.SampleNext is { } next ? (next, c.SampleFailures) : null;
        }
    }

    /// <summary>Sets <see cref="SampleSchedule"/> for a counted prefix; written with the counts.</summary>
    public void ScheduleSample(string prefixHash, DateTime next, int failures)
    {
        lock (_gate)
        {
            if (_counted.TryGetValue(prefixHash, out var c))
            {
                c.SampleNext = next.ToUniversalTime();
                c.SampleFailures = Math.Max(0, failures);
                c.Dirty = true;
            }
        }
    }

    /// <summary>The prefixes counted (seen at least once), sorted.</summary>
    public IReadOnlyList<string> CountedPrefixes()
    {
        lock (_gate)
        {
            return _counted.Keys.Order(StringComparer.Ordinal).ToList();
        }
    }

    /// <summary>
    /// Drops what has outlived its limit at <paramref name="now"/> (default: the store's clock): candidates recorded
    /// longer than <see cref="DynamicAdapterLimits.CandidateLifetime"/> ago, and the text and candidates of prefixes not
    /// seen for <see cref="DynamicAdapterLimits.PrefixIdle"/>. The timer calls it; so does every write.
    /// </summary>
    public void Expire(DateTime? now = null)
    {
        lock (_gate)
        {
            if (!_disposed)
            {
                ExpireLocked(now ?? _clock());
            }
        }
    }

    /// <summary>Writes the counts that changed since they were last written.</summary>
    public void FlushCounts()
    {
        lock (_gate)
        {
            FlushCountsLocked();
        }
    }

    private void Tick()
    {
        try
        {
            lock (_gate)
            {
                if (_disposed)
                {
                    return;
                }
                ExpireLocked(_clock());
                FlushCountsLocked();
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Written at the next tick.
        }
    }

    private Counted CountedFor(string hash)
    {
        if (!_counted.TryGetValue(hash, out var c))
        {
            c = new Counted(hash);
            _counted[hash] = c;
        }
        return c;
    }

    // ---- holding (memory mode) ----------------------------------------------------------------------------

    private bool Hold(DynamicPrefix prefix, DynamicCandidate candidate)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            DateTime now = _clock();
            ExpireLocked(now);
            if (!_counted.TryGetValue(prefix.Hash, out var c) || c.Text is null)
            {
                return false;
            }
            if (!c.Scenarios.TryGetValue(candidate.Scenario, out var s))
            {
                s = new CountedScenario(candidate.Scenario);
                c.Scenarios[s.Hash] = s;
            }
            s.Seen++;
            s.LastSeen = now;
            s.Label = candidate.Label;
            if (candidate.Calls is { Count: 1 } calls && calls[0]?["name"] is JsonValue v && v.TryGetValue(out string? tool))
            {
                s.Tool = ScenarioHash.ToolHash(prefix.Hash, tool);
            }
            long bytes = Encoding.UTF8.GetByteCount(candidate.ToJsonLine());
            c.Held.Add(new Held(candidate, bytes, now));
            s.Held++;
            _heldBytes += bytes;
            c.Dirty = true;
            TrimHeldLocked(c, s);
            return true;
        }
    }

    private List<DynamicScenarioInfo> HeldScenarios(string prefixHash)
    {
        if (!_counted.TryGetValue(prefixHash, out var c))
        {
            return [];
        }
        var names = c.Text is { } text
            ? text.ToolNames.Distinct(StringComparer.Ordinal).ToDictionary(n => ScenarioHash.ToolHash(prefixHash, n), StringComparer.Ordinal)
            : null;
        return c.Scenarios.Values
            .Select(s => new DynamicScenarioInfo(s.Hash, s.Label ?? "", s.Seen, s.Held, s.LastSeen,
                s.Tool is { } t && names is not null && names.TryGetValue(t, out string? name) ? name : null))
            .OrderByDescending(s => s.Seen).ThenBy(s => s.Hash, StringComparer.Ordinal)
            .ToList();
    }

    private List<DynamicCandidate> ReadHeld(string prefixHash, string? scenarioHash)
    {
        lock (_gate)
        {
            return _counted.TryGetValue(prefixHash, out var c)
                ? c.Held.Where(h => scenarioHash is null || h.Candidate.Scenario == scenarioHash).Select(h => h.Candidate).ToList()
                : [];
        }
    }

    private void ExpireLocked(DateTime now)
    {
        if (!InMemory)
        {
            return;
        }
        foreach (var c in _counted.Values)
        {
            if (c.Text is null)
            {
                continue;
            }
            if (now - c.LastSeen > Limits.PrefixIdle)
            {
                DropText(c);
                continue;
            }
            int old = 0;
            while (old < c.Held.Count && now - c.Held[old].At > Limits.CandidateLifetime)
            {
                old++;
            }
            for (int i = 0; i < old; i++)
            {
                Release(c, c.Held[i]);
            }
            c.Held.RemoveRange(0, old);
        }
    }

    // The memory caps: a scenario's candidates past MaxPerScenario (its oldest), a prefix's scenarios past
    // MaxScenariosPerPrefix (the least recently seen, counts and all), the prefixes holding text past MaxPrefixes
    // (the least recently seen go back to counts), then the globally oldest candidates past MaxCandidateBytes.
    private TrimReport TrimHeldLocked(Counted? recorded = null, CountedScenario? scenario = null)
    {
        int candidates = 0, scenarios = 0, prefixes = 0;
        long freed = 0;
        void Drop(Counted c, int index)
        {
            var h = c.Held[index];
            Release(c, h);
            c.Held.RemoveAt(index);
            candidates++;
            freed += h.Bytes;
        }

        foreach (var c in recorded is null ? _counted.Values.Where(c => c.Text is not null).ToList() : [recorded])
        {
            foreach (var s in scenario is null ? c.Scenarios.Values.ToList() : [scenario])
            {
                while (s.Held > Limits.MaxPerScenario)
                {
                    Drop(c, c.Held.FindIndex(h => h.Candidate.Scenario == s.Hash));
                }
            }
            int excess = c.Scenarios.Count - Limits.MaxScenariosPerPrefix;
            foreach (var s in c.Scenarios.Values.OrderBy(s => s.LastSeen).ThenBy(s => s.Hash, StringComparer.Ordinal).Take(Math.Max(0, excess)).ToList())
            {
                for (int i = c.Held.Count - 1; i >= 0; i--)
                {
                    if (c.Held[i].Candidate.Scenario == s.Hash)
                    {
                        Drop(c, i);
                    }
                }
                c.Scenarios.Remove(s.Hash);
                c.Dirty = true;
                scenarios++;
            }
        }

        var holding = _counted.Values.Where(c => c.Text is not null).ToList();
        foreach (var c in holding.OrderBy(c => c.LastSeen).ThenBy(c => c.Hash, StringComparer.Ordinal).Take(Math.Max(0, holding.Count - Limits.MaxPrefixes)))
        {
            freed += c.Held.Sum(h => h.Bytes);
            candidates += c.Held.Count;
            DropText(c);
            prefixes++;
        }

        while (_heldBytes > Limits.MaxCandidateBytes)
        {
            Counted? oldest = null;
            foreach (var c in _counted.Values)
            {
                if (c.Held.Count > 0 && (oldest is null || c.Held[0].At < oldest.Held[0].At))
                {
                    oldest = c;
                }
            }
            if (oldest is null)
            {
                break;
            }
            Drop(oldest, 0);
        }
        return new TrimReport(candidates, scenarios, prefixes, freed);
    }

    private void Release(Counted c, Held h)
    {
        _heldBytes -= h.Bytes;
        if (c.Scenarios.TryGetValue(h.Candidate.Scenario, out var s))
        {
            s.Held--;
        }
    }

    // Back to counts only: the text, the candidates and the scenarios' labels go.
    private void DropText(Counted c)
    {
        foreach (var h in c.Held)
        {
            _heldBytes -= h.Bytes;
        }
        c.Held.Clear();
        c.Held.TrimExcess();
        c.Text = null;
        foreach (var s in c.Scenarios.Values)
        {
            s.Label = null;
            s.Held = 0;
        }
    }

    private void ClearHeldLocked()
    {
        foreach (var c in _counted.Values)
        {
            DropText(c);
        }
        _counted.Clear();
        _heldBytes = 0;
    }

    // Past MaxCountedPrefixes, the least recently seen prefixes that hold no text are forgotten, files and all.
    private void EvictCountedLocked()
    {
        int excess = _counted.Count - Math.Max(1, Limits.MaxCountedPrefixes);
        if (excess <= 0)
        {
            return;
        }
        foreach (var c in _counted.Values.Where(c => c.Text is null).OrderBy(c => c.LastSeen).ThenBy(c => c.Hash, StringComparer.Ordinal).Take(excess).ToList())
        {
            ForgetCounts(c.Hash);
        }
    }

    private bool ForgetCounts(string hash)
    {
        bool had = false;
        if (_counted.Remove(hash, out var c))
        {
            DropText(c);
            had = true;
        }
        string file = Path.Combine(CountsRoot, hash + ".json");
        had |= File.Exists(file);
        TryDelete(file);
        return had;
    }

    // ---- the counts files ---------------------------------------------------------------------------------

    private void FlushCountsLocked()
    {
        foreach (var c in _counted.Values.Where(c => c.Dirty))
        {
            var obj = new JsonObject
            {
                ["format"] = CountsFormat,
                ["prefix"] = c.Hash,
                ["seen"] = c.Seen,
                ["last_seen"] = c.LastSeen.ToString("o", CultureInfo.InvariantCulture),
            };
            if (InMemory)
            {
                obj["scenarios"] = new JsonArray(c.Scenarios.Values.OrderBy(s => s.Hash, StringComparer.Ordinal).Select(s => (JsonNode?)new JsonObject
                {
                    ["hash"] = s.Hash,
                    ["seen"] = s.Seen,
                    ["last_seen"] = s.LastSeen.ToString("o", CultureInfo.InvariantCulture),
                    ["tool"] = s.Tool,
                }).ToArray());
            }
            if (c.SampleNext is { } next)
            {
                obj["sample_next"] = next.ToString("o", CultureInfo.InvariantCulture);
                obj["sample_failures"] = c.SampleFailures;
            }
            try
            {
                Directory.CreateDirectory(CountsRoot);
                WriteAtomic(Path.Combine(CountsRoot, c.Hash + ".json"), obj.ToJsonString(Indented));
                c.Dirty = false;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // Left dirty: written at the next flush.
            }
        }
    }

    private void LoadCounts()
    {
        if (!Directory.Exists(CountsRoot))
        {
            return;
        }
        foreach (string file in Directory.EnumerateFiles(CountsRoot, "*.json"))
        {
            string hash = Path.GetFileNameWithoutExtension(file);
            if (!IsName(hash))
            {
                continue;
            }
            try
            {
                if (JsonNode.Parse(ReadShared(file)) is not JsonObject obj || (string?)obj["prefix"] != hash)
                {
                    continue;
                }
                var c = CountedFor(hash);
                c.Seen = obj["seen"]?.GetValue<long>() ?? 0;
                c.LastSeen = Time(obj["last_seen"]);
                if (obj["sample_next"] is not null)
                {
                    c.SampleNext = Time(obj["sample_next"]);
                    c.SampleFailures = obj["sample_failures"]?.GetValue<int>() ?? 0;
                }
                foreach (var sn in (obj["scenarios"] as JsonArray ?? []).OfType<JsonObject>())
                {
                    if ((string?)sn["hash"] is not { } sh || !IsName(sh))
                    {
                        continue;
                    }
                    c.Scenarios[sh] = new CountedScenario(sh)
                    {
                        Seen = sn["seen"]?.GetValue<long>() ?? 0,
                        LastSeen = Time(sn["last_seen"]),
                        Tool = (string?)sn["tool"],
                    };
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or FormatException or InvalidOperationException)
            {
                // An unreadable counts file counts from nothing.
            }
        }
        EvictCountedLocked();
    }

    private static DateTime Time(JsonNode? node) =>
        (string?)node is { } text ? DateTime.Parse(text, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind).ToUniversalTime() : DateTime.MinValue;

    private sealed class Counted(string hash)
    {
        public string Hash { get; } = hash;
        public long Seen { get; set; }
        public DateTime LastSeen { get; set; } = DateTime.MinValue;
        public bool Dirty { get; set; }
        public DateTime? SampleNext { get; set; }
        public int SampleFailures { get; set; }
        public DynamicPrefix? Text { get; set; }
        public List<Held> Held { get; } = [];
        public Dictionary<string, CountedScenario> Scenarios { get; } = new(StringComparer.Ordinal);
    }

    private sealed class CountedScenario(string hash)
    {
        public string Hash { get; } = hash;
        public long Seen { get; set; }
        public DateTime LastSeen { get; set; } = DateTime.MinValue;
        public string? Tool { get; set; }
        public string? Label { get; set; }
        public int Held { get; set; }
    }

    private sealed record Held(DynamicCandidate Candidate, long Bytes, DateTime At);
}
