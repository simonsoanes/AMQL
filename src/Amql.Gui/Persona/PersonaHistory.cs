using System.IO;
using Amql.Gui.Services;

namespace Amql.Gui.Persona;

// The Persona page's history (docs/persona-vectors.md, section 5, "History"), without any UI; the tests compile this
// file with Services/SettingsHistory.cs. The rules are the Train and Classify pages': an entry when a command or a run
// is started with the spec and when the page is left changed; Earlier and Later load one without recording; a form
// changed since the entry it shows is kept first.

/// <summary>One state of the Persona page: the model, the spec's file and its whole text, the page's mode and the
/// profiles it shows.</summary>
public sealed class PersonaSnapshot
{
    public string Model { get; set; } = "";

    public string? SpecPath { get; set; }

    /// <summary>The spec's whole text as the page held it (unsaved edits included).</summary>
    public string SpecText { get; set; } = "";

    public PersonaPageMode Mode { get; set; } = PersonaPageMode.Set;

    /// <summary>The profile shown (Measured, and the poles on Set), or null.</summary>
    public string? Profile { get; set; }

    /// <summary>Compare's second profile, or null.</summary>
    public string? OtherProfile { get; set; }
}

/// <summary>
/// <c>persona-history.json</c> beside Studio's settings, the newest 200: an entry when a command or run starts with the
/// spec ("measured x", "started run x") and when the page is left changed ("edited").
/// </summary>
public sealed class PersonaHistory
{
    public const string FileName = "persona-history.json";

    public PersonaHistory(string path, int capacity = 200) => Entries = new SettingsHistory<PersonaSnapshot>(path, capacity);

    public SettingsHistory<PersonaSnapshot> Entries { get; }

    /// <summary>A command or a run started with the page as it is: kept as <paramref name="what"/> (unless the newest
    /// entry is the same).</summary>
    public bool RecordStart(PersonaSnapshot now, string what) => Entries.Record(Copy(now), what);

    /// <summary>The page is being left: keeps it as "edited" when it differs from the entry shown (or there is none).</summary>
    public bool RecordEdited(PersonaSnapshot now)
    {
        if (Entries.Current is { } shown && Same(shown.Value, now))
        {
            return false;
        }
        return Entries.Record(Copy(now), "edited");
    }

    public static bool Same(PersonaSnapshot a, PersonaSnapshot b) =>
        a.Model == b.Model && a.SpecPath == b.SpecPath && Normal(a.SpecText) == Normal(b.SpecText) && a.Mode == b.Mode &&
        a.Profile == b.Profile && a.OtherProfile == b.OtherProfile;

    /// <summary>
    /// Steps back (<paramref name="later"/> false) or forward, as the Train page does: a page edited since the entry it
    /// shows is first kept as a new newest entry, and the step is taken from the entry it was edited from (Earlier then
    /// loads that entry itself). Returns the entry to load, or null at the end of the history.
    /// </summary>
    public SettingsHistory<PersonaSnapshot>.Entry? Step(PersonaSnapshot now, bool later)
    {
        int from = Entries.Index, count = Entries.Count;
        if (RecordEdited(now) && from >= 0)
        {
            // Recording past the capacity drops the oldest entries: the one edited from moves down by as many (and
            // when it was dropped itself, the oldest kept stands in for it).
            from -= count + 1 - Entries.Count;
            Entries.MoveTo(Math.Max(from, 0));
            return later ? Entries.Later() : Entries.Current;
        }
        return later ? Entries.Later() : Entries.Earlier();
    }

    /// <summary>
    /// True when an entry's spec is not what its file holds now (the file was changed or saved since, or is gone): the
    /// page then asks whether to write the entry back to the file or save it under a new name.
    /// </summary>
    public static bool DiffersFromFile(PersonaSnapshot entry)
    {
        if (entry.SpecPath is not { Length: > 0 } path)
        {
            return false;
        }
        try
        {
            return !File.Exists(path) || Normal(File.ReadAllText(path)) != Normal(entry.SpecText);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return true;
        }
    }

    private static string Normal(string text) => text.Replace("\r\n", "\n", StringComparison.Ordinal);

    private static PersonaSnapshot Copy(PersonaSnapshot s) => new()
    {
        Model = s.Model, SpecPath = s.SpecPath, SpecText = s.SpecText, Mode = s.Mode, Profile = s.Profile, OtherProfile = s.OtherProfile,
    };
}
