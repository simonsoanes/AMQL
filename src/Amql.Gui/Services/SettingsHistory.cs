using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Amql.Gui.Services;

/// <summary>Turns every write of Studio's settings and histories off for this process (the text UI's snapshot run,
/// which must leave the user's settings as they were); they then live in memory only.</summary>
public static class SettingsWrites
{
    public static bool Off { get; set; }
}

/// <summary>
/// A page's configurations as they were, newest last, kept in a JSON file of their own: a snapshot when something
/// worth going back to happens (a run started, the form left changed), and a position that steps through them.
///
/// <para>Recording always appends a new newest entry and moves to it; an older entry is never rewritten, so
/// changing a configuration that was stepped back to makes a new one. A value equal (as JSON) to the newest
/// entry's is not recorded twice. Entries are stored as deep copies: changing the live object afterwards does not
/// change them, and what <see cref="Earlier"/> and <see cref="Later"/> hand out is a fresh copy each time.</para>
///
/// <para>UI-free; the tests compile it on its own. Saving and loading never throw: a damaged or unreadable file is
/// an empty history, and a file that cannot be written leaves the history in memory.</para>
/// </summary>
public sealed class SettingsHistory<T> where T : class
{
    /// <summary>One configuration and when it was kept.</summary>
    public sealed class Entry
    {
        public DateTime Time { get; init; }

        /// <summary>What it was: "started run x", "edited".</summary>
        public string What { get; init; } = string.Empty;

        public T Value { get; init; } = default!;
    }

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
    };

    private static readonly JsonSerializerOptions Compact = new(JsonOptions) { WriteIndented = false };

    private readonly string _path;
    private readonly int _capacity;
    private readonly List<(DateTime Time, string What, string Json)> _items = new();

    public SettingsHistory(string path, int capacity = 200)
    {
        _path = path;
        _capacity = Math.Max(1, capacity);
        Load();
        Index = _items.Count - 1;
    }

    /// <summary>The file the history is kept in.</summary>
    public string Path => _path;

    public int Capacity => _capacity;

    public int Count => _items.Count;

    /// <summary>Every entry, oldest first; each value a fresh copy.</summary>
    public IReadOnlyList<Entry> Entries => _items.Select(Make).ToList();

    /// <summary>The entry shown: <see cref="Count"/> - 1 is the newest; -1 when there are none.</summary>
    public int Index { get; private set; }

    /// <summary>The entry shown, as a fresh copy; null when the history is empty.</summary>
    public Entry? Current => Index >= 0 && Index < _items.Count ? Make(_items[Index]) : null;

    public bool CanEarlier => Index > 0;

    public bool CanLater => Index >= 0 && Index < _items.Count - 1;

    /// <summary>Moves one entry back and returns it; null (and nothing moves) at the oldest.</summary>
    public Entry? Earlier()
    {
        if (!CanEarlier)
        {
            return null;
        }
        Index--;
        return Current;
    }

    /// <summary>Moves one entry forward and returns it; null (and nothing moves) at the newest.</summary>
    public Entry? Later()
    {
        if (!CanLater)
        {
            return null;
        }
        Index++;
        return Current;
    }

    /// <summary>Moves to the newest entry.</summary>
    public void Newest() => Index = _items.Count - 1;

    /// <summary>Moves to entry <paramref name="index"/> (clamped to the entries there are); records nothing.</summary>
    public void MoveTo(int index) => Index = _items.Count == 0 ? -1 : Math.Clamp(index, 0, _items.Count - 1);

    /// <summary>
    /// Keeps <paramref name="value"/> as the newest entry and moves to it, trims the oldest past the capacity and
    /// saves. Returns false, changing nothing, when it equals (as JSON) the newest entry.
    /// </summary>
    public bool Record(T value, string what) => Record(value, what, DateTime.Now);

    /// <summary><see cref="Record(T, string)"/> with the time given (for tests).</summary>
    public bool Record(T value, string what, DateTime time)
    {
        string json = JsonSerializer.Serialize(value, Compact);
        if (_items.Count > 0 && _items[^1].Json == json)
        {
            return false;
        }
        _items.Add((time, what, json));
        if (_items.Count > _capacity)
        {
            _items.RemoveRange(0, _items.Count - _capacity);
        }
        Index = _items.Count - 1;
        Save();
        return true;
    }

    /// <summary>True when <paramref name="value"/> equals (as JSON) the entry shown; false when there is none.</summary>
    public bool IsCurrent(T value) =>
        Index >= 0 && Index < _items.Count && _items[Index].Json == JsonSerializer.Serialize(value, Compact);

    /// <summary>True when <paramref name="value"/> equals (as JSON) the newest entry; false when there is none.</summary>
    public bool IsNewest(T value) =>
        _items.Count > 0 && _items[^1].Json == JsonSerializer.Serialize(value, Compact);

    /// <summary>"3 of 12 · started run x · 2026-12-20 14:02", or "No history yet".</summary>
    public string Describe()
    {
        if (Index < 0 || Index >= _items.Count)
        {
            return "No history yet";
        }
        var (time, what, _) = _items[Index];
        string when = time.ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture);
        return $"{Index + 1} of {_items.Count} · {(what.Length > 0 ? what : "kept")} · {when}";
    }

    private Entry Make((DateTime Time, string What, string Json) item) => new()
    {
        Time = item.Time,
        What = item.What,
        Value = JsonSerializer.Deserialize<T>(item.Json, Compact)!,
    };

    private void Load()
    {
        try
        {
            if (!File.Exists(_path))
            {
                return;
            }
            if (JsonNode.Parse(File.ReadAllText(_path), documentOptions: new JsonDocumentOptions
                {
                    CommentHandling = JsonCommentHandling.Skip,
                    AllowTrailingCommas = true,
                }) is not JsonObject root ||
                root["entries"] is not JsonArray entries)
            {
                return;
            }
            foreach (var node in entries)
            {
                if (node is not JsonObject o || o["value"] is not { } value)
                {
                    continue;
                }
                try
                {
                    // Round-tripped through T, so an entry reads as the current shape of T would write it.
                    var typed = value.Deserialize<T>(Compact);
                    if (typed is null)
                    {
                        continue;
                    }
                    DateTime time = o["time"] is JsonValue t && t.TryGetValue(out string? text) &&
                                    DateTime.TryParse(text, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var at)
                        ? at
                        : DateTime.MinValue;
                    string what = o["what"] is JsonValue w && w.TryGetValue(out string? whatText) ? whatText ?? "" : "";
                    _items.Add((time, what, JsonSerializer.Serialize(typed, Compact)));
                }
                catch (Exception e) when (e is JsonException or InvalidOperationException or NotSupportedException or FormatException)
                {
                    // one damaged entry is left out; the rest load
                }
            }
            if (_items.Count > _capacity)
            {
                _items.RemoveRange(0, _items.Count - _capacity);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or InvalidOperationException)
        {
            _items.Clear();     // a damaged file is an empty history
        }
    }

    private void Save()
    {
        if (SettingsWrites.Off)
        {
            return;
        }
        try
        {
            var entries = new JsonArray();
            foreach (var (time, what, json) in _items)
            {
                entries.Add(new JsonObject
                {
                    ["time"] = time.ToString("o", CultureInfo.InvariantCulture),
                    ["what"] = what,
                    ["value"] = JsonNode.Parse(json),
                });
            }
            var root = new JsonObject { ["version"] = 1, ["entries"] = entries };
            string? folder = System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(_path));
            if (!string.IsNullOrEmpty(folder))
            {
                Directory.CreateDirectory(folder);
            }
            string tmp = _path + ".tmp";
            File.WriteAllText(tmp, root.ToJsonString(JsonOptions));
            File.Move(tmp, _path, overwrite: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // the history is a convenience: one that cannot be saved stays in memory
        }
    }
}
