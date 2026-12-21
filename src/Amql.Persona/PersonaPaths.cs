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
        Add("guard.suite", GuardSuite(spec, out _));
        if (spec.Train?["data"] is System.Text.Json.Nodes.JsonValue data && data.TryGetValue(out string? trainData))
        {
            Add("train.data", trainData);
        }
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

    /// <summary>The guard suite's path, or null (with <paramref name="problem"/> set when <c>guard.suite</c> is there but
    /// not a string).</summary>
    public static string? GuardSuite(PersonaSpec spec, out string? problem)
    {
        problem = null;
        switch (spec.Guard?["suite"])
        {
            case null:
                return null;
            case System.Text.Json.Nodes.JsonValue v when v.TryGetValue(out string? path):
                return path;
            default:
                problem = "guard.suite is a path (a string)";
                return null;
        }
    }

    /// <summary>The keys of <c>train</c> a spec may hold (docs/persona-vectors.md, section 5); <c>data</c> names a file.</summary>
    public static readonly IReadOnlySet<string> TrainKeys = new HashSet<string>(StringComparer.Ordinal)
    {
        "mode", "share", "gate", "lambda", "mu", "taps", "hold", "holdGain", "holdMax", "measureEvery", "reextractEvery", "teacherScale", "data",
    };

    /// <summary>The files a guard suite names (each check's <c>cases</c> or <c>prompts</c> given as a file), relative to
    /// the suite; throws <see cref="FormatException"/> when the suite is not a JSON object with a checks array.</summary>
    public static List<(string Field, string Path)> SuiteFiles(string suiteJson)
    {
        var root = System.Text.Json.Nodes.JsonNode.Parse(suiteJson, documentOptions: new System.Text.Json.JsonDocumentOptions
        {
            CommentHandling = System.Text.Json.JsonCommentHandling.Skip, AllowTrailingCommas = true,
        }) as System.Text.Json.Nodes.JsonObject ?? throw new FormatException("a suite is a JSON object");
        var checks = root["checks"] as System.Text.Json.Nodes.JsonArray ?? throw new FormatException("a suite has a \"checks\" array");
        var list = new List<(string, string)>();
        int i = 0;
        foreach (var node in checks)
        {
            if (node is System.Text.Json.Nodes.JsonObject check)
            {
                foreach (string field in new[] { "cases", "prompts" })
                {
                    switch (check[field])
                    {
                        case null or System.Text.Json.Nodes.JsonArray:
                            break;
                        case System.Text.Json.Nodes.JsonValue v when v.TryGetValue(out string? path):
                            list.Add(($"checks[{i}].{field}", path));
                            break;
                        default:
                            throw new FormatException($"checks[{i}].{field} is a file (a string) or an array");
                    }
                }
            }
            i++;
        }
        return list;
    }

    /// <summary>Windows device names, which name no file in any folder ("NUL.txt" is the device too).</summary>
    private static readonly HashSet<string> Devices = new(StringComparer.OrdinalIgnoreCase)
    {
        "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$",
        "COM0", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "COM¹", "COM²", "COM³",
        "LPT0", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9", "LPT¹", "LPT²", "LPT³",
    };

    /// <summary>True for a name Windows treats as something other than a file of that name: a device (with any
    /// extension), or one ending in '.' or a space (trimmed away when opened).</summary>
    public static bool IsReservedName(string name)
    {
        if (name.Length == 0)
        {
            return false;
        }
        if (name[^1] is '.' or ' ')
        {
            return true;
        }
        int dot = name.IndexOf('.');
        return Devices.Contains((dot < 0 ? name : name[..dot]).TrimEnd(' '));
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
            if (IsReservedName(part))
            {
                return $"has a part Windows reserves (\"{part}\": a device name, or ending in '.' or a space)";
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
        GuardSuite(spec, out string? suiteProblem);
        if (suiteProblem is not null)
        {
            problems.Add(suiteProblem);
        }
        foreach (string key in spec.Train?.Select(kv => kv.Key) ?? [])
        {
            if (!TrainKeys.Contains(key))
            {
                problems.Add($"train.{key} is not a key a confined run takes ({string.Join(", ", TrainKeys)})");
            }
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
        // The guard suite names files of its own, relative to it: held the same way.
        if (GuardSuite(spec, out _) is { } suite && Problem(suite) is null && Path.Combine(folder, suite) is var suitePath &&
            IsInside(root, suitePath) && File.Exists(suitePath))
        {
            string suiteFolder = Path.GetDirectoryName(Path.GetFullPath(suitePath)) ?? folder;
            try
            {
                foreach (var (field, path) in SuiteFiles(File.ReadAllText(suitePath)))
                {
                    if (Problem(path) is { } why)
                    {
                        problems.Add($"guard suite {field} \"{path}\" {why}");
                    }
                    else if (!IsInside(root, Path.Combine(suiteFolder, path)))
                    {
                        problems.Add($"guard suite {field} \"{path}\" leaves the folder it is confined to");
                    }
                }
            }
            catch (Exception e) when (e is FormatException or System.Text.Json.JsonException or IOException)
            {
                problems.Add($"guard suite {suite}: {e.Message}");
            }
        }
        return problems;
    }
}
