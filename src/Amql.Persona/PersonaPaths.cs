namespace Amql.Persona;

/// <summary>
/// Every file path a spec names, and the check that keeps them inside one folder. A spec is read relative to its own
/// folder; a spec that came from elsewhere (a client's upload to a server) must not reach outside it, read or write.
/// Used by the server before it runs a persona command on an uploaded spec, by the CLI's <c>--confine</c>, and by
/// Studio to know what to upload and to rewrite the paths it uploads.
/// </summary>
public static class PersonaPaths
{
    /// <summary>Each path field of <paramref name="spec"/> that is set: where it is (for messages) and its value.</summary>
    public static List<(string Field, string Path)> Named(PersonaSpec spec)
    {
        var list = new List<(string, string)>();
        void Add(string field, string? path)
        {
            if (path is not null)
            {
                list.Add((field, path));
            }
        }
        Add("neutral", spec.Neutral);
        Add("prompts.persona", spec.Prompts?.Persona);
        Add("prompts.neutral", spec.Prompts?.Neutral);
        Add("vectors.file", spec.Vectors is { File.Length: > 0 } v ? v.File : null);
        Add("guard.suite", (string?)(spec.Guard?["suite"] as System.Text.Json.Nodes.JsonValue));
        foreach (var t in spec.Traits)
        {
            string at = $"traits[{t.Name}].source";
            Add(at + ".file", t.Source.File);
            Add(at + ".positive", t.Source.Positive);
            Add(at + ".negative", t.Source.Negative);
            Add(at + ".probe", t.Source.Probe);
            Add(at + ".vectors", t.Source.Vectors);
        }
        return list;
    }

    /// <summary>Why <paramref name="path"/> is not a plain relative path ('/'-separated names, none empty, "." or "..",
    /// no drive, no root, no backslash), or null when it is.</summary>
    public static string? Problem(string path)
    {
        if (path.Length == 0 || path.Length > 1024)
        {
            return "is empty or too long";
        }
        if (path.Contains('\\') || path.Contains(':') || path.Any(char.IsControl))
        {
            return "holds a backslash, a drive or a control character (write it relative, with '/')";
        }
        if (Path.IsPathRooted(path) || path.StartsWith('/'))
        {
            return "is absolute (write it relative to the spec's folder)";
        }
        foreach (string part in path.Split('/'))
        {
            if (part.Length == 0 || part == "." || part == "..")
            {
                return "has an empty, '.' or '..' part";
            }
        }
        return null;
    }

    /// <summary>True when <paramref name="full"/> is <paramref name="root"/> or lies under it (both made absolute).</summary>
    public static bool IsInside(string root, string full)
    {
        string r = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string f = Path.GetFullPath(full);
        var cmp = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        return f.Equals(r, cmp) || f.StartsWith(r + Path.DirectorySeparatorChar, cmp);
    }

    /// <summary>
    /// What stops <paramref name="spec"/>, read from <paramref name="specPath"/>, from being run confined to
    /// <paramref name="root"/>: a path field that is not plain relative or resolves outside the root, a name (the spec's
    /// or a trait's) that is not a plain name, and a judge server named in the spec (the caller chooses the judge).
    /// Empty when it can run.
    /// </summary>
    public static List<string> ConfinementProblems(PersonaSpec spec, string specPath, string root)
    {
        var problems = new List<string>();
        string folder = Path.GetDirectoryName(Path.GetFullPath(specPath)) ?? ".";
        if (!IsInside(root, specPath))
        {
            problems.Add("the spec is outside the folder it is confined to");
        }
        if (spec.Name is { } name && !PersonaRules.IsValidName(name))
        {
            problems.Add($"name \"{name}\" is not a plain name (a letter or digit, then letters, digits, '_', '.', '-')");
        }
        foreach (var t in spec.Traits)
        {
            if (!PersonaRules.IsValidName(t.Name))
            {
                problems.Add($"trait \"{t.Name}\" is not a plain name");
            }
        }
        if (spec.Judge?.Server is not null)
        {
            problems.Add("judge.server: a spec run here does not choose its judge's server (the request does)");
        }
        foreach (var (field, path) in Named(spec))
        {
            if (Problem(path) is { } why)
            {
                problems.Add($"{field} \"{path}\" {why}");
            }
            else if (!IsInside(root, Path.Combine(folder, path)))
            {
                problems.Add($"{field} \"{path}\" leaves the folder it is confined to");
            }
        }
        return problems;
    }
}
