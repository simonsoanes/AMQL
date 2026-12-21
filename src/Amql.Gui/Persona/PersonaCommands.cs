using System.IO;

namespace Amql.Gui.Persona;

// The amql-cli command lines the Persona page runs (docs/persona-vectors.md, sections 5 and 6), without any UI; the
// tests compile this file. The page computes nothing itself: each action is one of these commands, shown before it
// runs, as every page does. The judge is the user's choice (section 9): a server and a model, or the server alone and
// the CLI takes the largest model it lists (ServerModels.Largest, shared with Studio's picker). A key never goes on a
// command line: it reaches the CLI in AMQL_JUDGE_API_KEY (JudgeKeyVariable).

/// <summary>The judge (and generator) chosen: a server's address and a model on it; no model means the largest the
/// server lists.</summary>
public sealed record JudgeChoice(string Server, string? Model)
{
    /// <summary>What <c>--judge</c> takes: <c>&lt;server&gt;[:model]</c>.</summary>
    public string Text => Server.Trim().TrimEnd('/') + (Model is { Length: > 0 } m ? ":" + m.Trim() : "");

    public override string ToString() => Text;
}

/// <summary>Where a persona command runs: this computer (amql-cli in a child process) or a connected server's
/// <c>/amql/persona-runs</c>.</summary>
public enum PersonaRunWhere
{
    Local,
    Remote,
}

public static class PersonaCommands
{
    /// <summary>The CLI command the arguments follow.</summary>
    public const string Command = "persona";

    /// <summary>The environment variable the judge's key goes in (never the command line).</summary>
    public const string JudgeKeyVariable = "AMQL_JUDGE_API_KEY";

    /// <summary>The actions a connected server runs (section 5: profile, measure, bake, flag); extract and generate write
    /// into the spec's own folder and run here.</summary>
    public static readonly IReadOnlyList<string> RemoteCommands = ["profile", "measure", "bake", "flag"];

    /// <summary>
    /// The options a server takes for each remote action, mirrored by its <c>/amql/persona-runs</c> allow-list. Every
    /// option that names a path is the server's to choose (the container, the uploaded spec and data, the output), and the
    /// judge goes in the request body, its key in the child's environment.
    /// </summary>
    public static readonly IReadOnlyDictionary<string, IReadOnlySet<string>> RemoteOptions = new Dictionary<string, IReadOnlySet<string>>(StringComparer.Ordinal)
    {
        ["profile"] = new HashSet<string>(StringComparer.Ordinal)
        {
            "--quick", "--traits", "--rollouts", "--rollouts-extract", "--questions", "--axis-questions", "--axis-roles", "--seed",
            "--bootstrap", "--stage", "--max-tokens", "--think", "--judge-max-tokens",
        },
        ["measure"] = new HashSet<string>(StringComparer.Ordinal)
        {
            "--steered", "--steer-scale", "--system", "--ablate", "--reextract", "--rollouts", "--tolerance", "--evals", "--no-guard",
            "--max-tokens", "--think", "--force", "--judge-max-tokens",
        },
        ["bake"] = new HashSet<string>(StringComparer.Ordinal)
        {
            "--tap", "--layers", "--max-layers", "--rounds", "--strength", "--keep-weight", "--ridge", "--tolerance", "--max-tokens",
            "--force", "--think", "--effort",
        },
        ["flag"] = new HashSet<string>(StringComparer.Ordinal)
        {
            "--trait", "--tap", "--proxy", "--prompt", "--reply", "--system", "--max-tokens", "--force", "--think", "--effort",
        },
    };

    /// <summary>Options that name a path or a server: a remote run leaves them out (the server fills its own in).</summary>
    private static readonly HashSet<string> PathOptions = new(StringComparer.Ordinal)
    {
        "--out", "--save", "--spec", "--container", "--patch", "--against", "--baseline", "--neutral", "--guard", "--protect", "--judge",
        "--generator", "--towards", "--from-profile",
    };

    private static void Judge(List<string> a, JudgeChoice? judge)
    {
        if (judge is not null && judge.Server.Trim().Length > 0)
        {
            a.Add("--judge");
            a.Add(judge.Text);
        }
    }

    /// <summary><c>persona profile &lt;container&gt; --out &lt;profile&gt; [--judge …] [--quick] [--patch …] [--against …]</c>:
    /// where the model sits on the built-in traits (read-only).</summary>
    public static List<string> Profile(string container, string outPath, JudgeChoice? judge, bool quick = false, string? patch = null, string? against = null)
    {
        var a = new List<string> { "profile", container.Trim(), "--out", outPath.Trim() };
        Judge(a, judge);
        if (quick) a.Add("--quick");
        if (patch is { Length: > 0 }) { a.Add("--patch"); a.Add(patch.Trim()); }
        if (against is { Length: > 0 }) { a.Add("--against"); a.Add(against.Trim()); }
        return a;
    }

    /// <summary><c>persona measure &lt;container&gt; --spec … [--judge …] [--save …] [--baseline …] [--patch …] [--steered]</c>.</summary>
    public static List<string> Measure(string container, string spec, JudgeChoice? judge, string? save, string? baseline = null, string? patch = null,
        bool steered = false)
    {
        var a = new List<string> { "measure", container.Trim(), "--spec", spec.Trim() };
        Judge(a, judge);
        if (patch is { Length: > 0 }) { a.Add("--patch"); a.Add(patch.Trim()); }
        if (steered) a.Add("--steered");
        if (save is { Length: > 0 }) { a.Add("--save"); a.Add(save.Trim()); }
        if (baseline is { Length: > 0 }) { a.Add("--baseline"); a.Add(baseline.Trim()); }
        return a;
    }

    /// <summary><c>persona bake &lt;container&gt; --spec … --out &lt;patch&gt;</c>: the persona point in the weights, closed form.</summary>
    public static List<string> Bake(string container, string spec, string outPatch) =>
        new() { "bake", container.Trim(), "--spec", spec.Trim(), "--out", outPatch.Trim() };

    /// <summary><c>persona flag &lt;data&gt; --spec … --container … [--out …]</c>: rows scored by projection, as columns.</summary>
    public static List<string> Flag(string data, string spec, string container, string? outFile = null)
    {
        var a = new List<string> { "flag", data.Trim(), "--spec", spec.Trim(), "--container", container.Trim() };
        if (outFile is { Length: > 0 }) { a.Add("--out"); a.Add(outFile.Trim()); }
        return a;
    }

    /// <summary><c>persona extract &lt;container&gt; --spec … [--judge …] [--sweep] [--trait …]</c>.</summary>
    public static List<string> Extract(string container, string spec, JudgeChoice? judge, bool sweep = false, string? trait = null)
    {
        var a = new List<string> { "extract", container.Trim(), "--spec", spec.Trim() };
        Judge(a, judge);
        if (judge is not null)
        {
            // The generator writes a described trait's artefacts: the same choice as the judge (section 9).
            a.Add("--generator");
            a.Add(judge.Text);
        }
        if (sweep) a.Add("--sweep");
        if (trait is { Length: > 0 }) { a.Add("--trait"); a.Add(trait); }
        return a;
    }

    /// <summary><c>persona generate &lt;container&gt; --spec … --out &lt;data&gt; [--judge …]</c>: the steered base's replies as data.</summary>
    public static List<string> Generate(string container, string spec, string outFile, JudgeChoice? judge)
    {
        var a = new List<string> { "generate", container.Trim(), "--spec", spec.Trim(), "--out", outFile.Trim() };
        Judge(a, judge);
        return a;
    }

    /// <summary><c>persona check --spec … [--judge …]</c>: the rules without a model (rule 5 with the judge).</summary>
    public static List<string> Check(string spec, JudgeChoice? judge)
    {
        var a = new List<string> { "check", "--spec", spec.Trim() };
        Judge(a, judge);
        return a;
    }

    /// <summary><c>persona spec --from-profile &lt;profile&gt; --out &lt;spec&gt; [--towards …]</c>: "Start a spec from this".</summary>
    public static List<string> SpecFromProfile(string profile, string outSpec, string? towards = null)
    {
        var a = new List<string> { "spec", "--from-profile", profile.Trim(), "--out", outSpec.Trim() };
        if (towards is { Length: > 0 }) { a.Add("--towards"); a.Add(towards.Trim()); }
        return a;
    }

    /// <summary>The whole command line as text, for showing and copying.</summary>
    public static string CommandLine(IEnumerable<string> arguments) =>
        "amql-cli " + Command + " " + string.Join(' ', arguments.Select(a =>
            a.Length == 0 || a.Any(char.IsWhiteSpace) || a.Contains('"') ? "\"" + a.Replace("\"", "\\\"") + "\"" : a));

    /// <summary>
    /// A local command line as a server's run takes it: the action, and its options without the positional paths and
    /// every option naming a path or the judge (the server fills in the container, the uploaded spec and data, the
    /// output and the judge from the request). Throws when the action does not run on a server.
    /// </summary>
    public static (string Command, List<string> Arguments) Remote(IReadOnlyList<string> local)
    {
        if (local.Count == 0 || !RemoteOptions.TryGetValue(local[0], out var allowed))
        {
            throw new ArgumentException($"persona {(local.Count > 0 ? local[0] : "")} runs on this computer only (a server runs {string.Join(", ", RemoteCommands)})");
        }
        var args = new List<string>();
        for (int i = 1; i < local.Count; i++)
        {
            string a = local[i];
            if (!a.StartsWith("--", StringComparison.Ordinal))
            {
                continue;       // the positional container or data file
            }
            string option = a.Split('=', 2)[0];
            bool takesValue = !a.Contains('=') && i + 1 < local.Count && !local[i + 1].StartsWith("--", StringComparison.Ordinal);
            if (PathOptions.Contains(option))
            {
                if (takesValue) i++;
                continue;
            }
            if (!allowed.Contains(option))
            {
                throw new ArgumentException($"a server does not take {option} for persona {local[0]}");
            }
            args.Add(a);
            if (takesValue)
            {
                args.Add(local[++i]);
            }
        }
        return (local[0], args);
    }

    /// <summary>The folder a server's run is fetched into, beside the action's local output: <c>&lt;folder&gt;/.remote/&lt;run&gt;</c>.</summary>
    public static string RemoteRunFolder(string folder, string run) => Path.Combine(folder, ".remote", run);

    /// <summary>
    /// Where a file a server's run wrote (<paramref name="resultPath"/>, relative to its <c>result/</c>, '/') goes on this
    /// computer: the action's output where a local run would have written it (the <c>--out</c> or <c>--save</c> of
    /// <paramref name="local"/>, and for a profile its per-trait folder beside it), anything else under
    /// <paramref name="runFolder"/> with its relative path kept. Null for a path that is not plain relative.
    /// </summary>
    public static string? LocalPlace(IReadOnlyList<string> local, string storeName, string resultPath, string runFolder)
    {
        if (Amql.Persona.PersonaPaths.Problem(resultPath) is not null)
        {
            return null;
        }
        string? Option(string name)
        {
            for (int i = 0; i < local.Count - 1; i++)
            {
                if (local[i] == name) return local[i + 1];
            }
            return null;
        }
        string command = local.Count > 0 ? local[0] : "";
        string? output = command == "measure" ? Option("--save") : Option("--out");
        string? primary = command switch
        {
            "profile" => storeName + ".persona-profile.json",
            "measure" => "measure.json",
            "bake" => "persona.safetensors",
            "flag" => "flagged.jsonl",
            _ => null,
        };
        if (output is { Length: > 0 } && primary is not null)
        {
            if (resultPath == primary)
            {
                return Path.GetFullPath(output);
            }
            // A profile's per-trait folder (the CLI's: the output without .json) follows its profile.
            string profileFolder = storeName + ".persona-profile/";
            if (command == "profile" && resultPath.StartsWith(profileFolder, StringComparison.Ordinal))
            {
                string localFolder = output.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? output[..^5] : output + ".d";
                return Path.GetFullPath(Path.Combine(localFolder, resultPath[profileFolder.Length..].Replace('/', Path.DirectorySeparatorChar)));
            }
        }
        return Path.GetFullPath(Path.Combine(runFolder, resultPath.Replace('/', Path.DirectorySeparatorChar)));
    }

    /// <summary>True for an address on this computer (localhost, a loopback or unspecified address, this machine's
    /// name): a server elsewhere would reach itself, not this computer's judge.</summary>
    /// <remarks>A convenience, to say early what will not work; it is not a security boundary (a name that resolves to
    /// this computer, or one of its other addresses, passes). The server decides what a run may reach: its
    /// <c>--judge-hosts</c>, checked on every connection.</remarks>
    public static bool IsLoopback(string url)
    {
        if (!Uri.TryCreate(url.Trim(), UriKind.Absolute, out var uri))
        {
            return false;
        }
        string host = uri.Host.Trim('[', ']');
        if (host.Equals("localhost", StringComparison.OrdinalIgnoreCase) || host.EndsWith(".localhost", StringComparison.OrdinalIgnoreCase) ||
            host.Equals(Environment.MachineName, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }
        return System.Net.IPAddress.TryParse(host, out var ip) && (System.Net.IPAddress.IsLoopback(ip) ||
            ip.Equals(System.Net.IPAddress.Any) || ip.Equals(System.Net.IPAddress.IPv6Any));
    }

    /// <summary>A spec's own folder: <c>&lt;name&gt;.persona</c> beside it (its vectors, artefacts and the page's outputs).</summary>
    public static string SpecFolder(string specPath, string? specName)
    {
        string file = Path.GetFileName(specPath);
        string stem = file.EndsWith(Amql.Persona.PersonaSpec.Extension, StringComparison.OrdinalIgnoreCase)
            ? file[..^Amql.Persona.PersonaSpec.Extension.Length]
            : Path.GetFileNameWithoutExtension(file);
        return Path.Combine(Path.GetDirectoryName(Path.GetFullPath(specPath)) ?? ".", (specName ?? stem) + ".persona");
    }

    /// <summary>A container's name for file names: its folder's name.</summary>
    public static string ModelName(string container) => Path.GetFileName(container.Trim().TrimEnd('/', '\\')) is { Length: > 0 } n ? n : "model";

    /// <summary>Where Measure saves its table: <c>&lt;spec folder&gt;/measure-&lt;model&gt;.json</c>.</summary>
    public static string MeasureFile(string specPath, string? specName, string container) =>
        Path.Combine(SpecFolder(specPath, specName), $"measure-{ModelName(container)}.json");

    /// <summary>Where Bake writes its patch: <c>&lt;spec folder&gt;/bake-&lt;model&gt;.safetensors</c>.</summary>
    public static string BakeFile(string specPath, string? specName, string container) =>
        Path.Combine(SpecFolder(specPath, specName), $"bake-{ModelName(container)}.safetensors");

    /// <summary>Where a profile goes: <c>&lt;folder&gt;/&lt;model&gt;.persona-profile.json</c>.</summary>
    public static string ProfileFile(string folder, string container) =>
        Path.Combine(folder, ModelName(container) + ".persona-profile.json");

    /// <summary>
    /// What to send a server for a spec (section 5, "the spec folder is uploaded with the data"): every file the spec
    /// names (prompt files, trait sources, neutral, the guard suite, the vectors file), its folder's vectors and artefacts,
    /// and a copy of the spec whose paths are rewritten to where those files go (relative, '/'), with no judge server
    /// (the request chooses the judge). A file inside the spec's folder keeps its relative path; one outside goes to
    /// <c>files/&lt;n&gt;-&lt;name&gt;</c>. Replies folders marked extraction-only (rule 6) are never sent. Problems (a named
    /// file that is missing or marked extraction-only, a path a server would not take) are said up front, before
    /// anything is sent. <see cref="PersonaUpload.Dispose"/> removes the rewritten copy.
    /// </summary>
    public static PersonaUpload Upload(string specPath)
    {
        var spec = Amql.Persona.PersonaSpec.Load(specPath);
        string root = Path.GetDirectoryName(Path.GetFullPath(specPath)) ?? ".";
        var files = new List<(string Local, string Relative)>();
        var problems = new List<string>();
        int outside = 0;
        string? Place(string full)
        {
            full = Path.GetFullPath(full);
            if (files.FirstOrDefault(f => string.Equals(f.Local, full, StringComparison.OrdinalIgnoreCase)) is { Relative: { } known })
            {
                return known;
            }
            string rel = Path.GetRelativePath(root, full).Replace('\\', '/');
            if (rel.StartsWith("../", StringComparison.Ordinal) || rel == ".." || Path.IsPathRooted(rel))
            {
                rel = $"files/{++outside}-{Path.GetFileName(full)}";
            }
            if (!IsUploadPath(rel))
            {
                problems.Add($"{full}: a server takes paths of letters, digits, '.', '_' and '-' only (rename it)");
                return null;
            }
            files.Add((full, rel));
            return rel;
        }
        string Rewrite(string field, string path, bool required)
        {
            string full = Path.IsPathRooted(path) ? path : Path.Combine(root, path);
            if (!File.Exists(full))
            {
                if (required)
                {
                    problems.Add($"{field} names {full}, which does not exist");
                }
                return path;
            }
            if (Amql.Persona.ExtractionOnly.MarkedFolder(full) is not null)
            {
                problems.Add($"{field} names {full}, in a folder marked extraction-only (rule 6): it is not sent anywhere");
                return path;
            }
            return Place(full) ?? path;
        }
        // The spec's own folder: its vectors (when not named) and artefacts.
        string folder = SpecFolder(specPath, spec.Name);
        if (spec.Vectors is not { File.Length: > 0 })
        {
            string v = Path.Combine(folder, "vectors.safetensors");
            if (File.Exists(v))
            {
                Place(v);
            }
        }
        string artefacts = Path.Combine(folder, "artefacts");
        if (Directory.Exists(artefacts))
        {
            foreach (var f in Directory.EnumerateFiles(artefacts, "*.json").Order(StringComparer.Ordinal))
            {
                if (Amql.Persona.ExtractionOnly.MarkedFolder(f) is null)
                {
                    Place(f);
                }
            }
        }
        if (spec.Neutral is { } n) spec.Neutral = Rewrite("neutral", n, true);
        if (spec.Prompts is { } pr)
        {
            if (pr.Persona is { } pp) pr.Persona = Rewrite("prompts.persona", pp, true);
            if (pr.Neutral is { } pn) pr.Neutral = Rewrite("prompts.neutral", pn, true);
        }
        if (spec.Vectors is { File.Length: > 0 } vr) vr.File = Rewrite("vectors.file", vr.File, false);
        // The guard suite names files of its own (cases, prompts), relative to it: they go up too, and a copy of the
        // suite rewritten to them goes at the top (so every path in it is plain relative, without "..").
        string temp = Path.Combine(Path.GetTempPath(), "amql-persona-upload-" + Guid.NewGuid().ToString("N")[..12]);
        Directory.CreateDirectory(temp);
        string? suiteCopy = null;
        if (Amql.Persona.PersonaPaths.GuardSuite(spec, out string? suiteProblem) is { } suite)
        {
            string full = Path.GetFullPath(Path.IsPathRooted(suite) ? suite : Path.Combine(root, suite));
            if (!File.Exists(full))
            {
                problems.Add($"guard.suite names {full}, which does not exist");
            }
            else
            {
                try
                {
                    var node = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(full), documentOptions: new System.Text.Json.JsonDocumentOptions
                    {
                        CommentHandling = System.Text.Json.JsonCommentHandling.Skip, AllowTrailingCommas = true,
                    })!.AsObject();
                    Amql.Persona.PersonaPaths.SuiteFiles(node.ToJsonString());     // the shape, or a FormatException
                    string suiteFolder = Path.GetDirectoryName(full)!;
                    int i = 0;
                    foreach (var check in node["checks"]!.AsArray())
                    {
                        foreach (string field in new[] { "cases", "prompts" })
                        {
                            if (check?[field] is System.Text.Json.Nodes.JsonValue v && v.TryGetValue(out string? named))
                            {
                                string file = Path.IsPathRooted(named) ? named : Path.Combine(suiteFolder, named);
                                check[field] = Rewrite($"guard suite checks[{i}].{field}", file, true);
                            }
                        }
                        i++;
                    }
                    string rel = "guard-suite.json";
                    for (int k = 2; files.Any(f => f.Relative == rel); k++)
                    {
                        rel = $"guard-suite-{k}.json";
                    }
                    suiteCopy = Path.Combine(temp, rel);
                    File.WriteAllText(suiteCopy, node.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }) + "\n");
                    files.Add((suiteCopy, rel));
                    spec.Guard!["suite"] = rel;
                }
                catch (Exception e) when (e is FormatException or System.Text.Json.JsonException or InvalidOperationException or IOException)
                {
                    problems.Add($"guard.suite {full} does not read as a suite: {e.Message}");
                }
            }
        }
        else if (suiteProblem is not null)
        {
            problems.Add(suiteProblem);
        }
        foreach (var t in spec.Traits)
        {
            var src = t.Source;
            string at = $"traits[{t.Name}].source";
            if (src.File is { } f) src.File = Rewrite(at + ".file", f, true);
            if (src.Positive is { } pos) src.Positive = Rewrite(at + ".positive", pos, true);
            if (src.Negative is { } neg) src.Negative = Rewrite(at + ".negative", neg, true);
            if (src.Probe is { } probe) src.Probe = Rewrite(at + ".probe", probe, true);
            if (src.Vectors is { } vec) src.Vectors = Rewrite(at + ".vectors", vec, true);
        }
        if (spec.Judge is { } j)
        {
            j.Server = null;
        }
        string name = Path.GetFileName(specPath);
        if (!IsUploadPath(name))
        {
            problems.Add($"{name}: a server takes file names of letters, digits, '.', '_' and '-' only (save the spec under such a name)");
        }
        string copy = Path.Combine(temp, name);
        spec.Save(copy);
        files.Insert(0, (copy, name));
        return new PersonaUpload(files, problems, temp);
    }

    /// <summary>A relative path a server takes for an uploaded file: segments of letters, digits, '.', '_' and '-', no
    /// "..", at most six deep.</summary>
    public static bool IsUploadPath(string relative)
    {
        var parts = relative.Split('/');
        return parts.Length is > 0 and <= 6 && parts.All(p =>
            p.Length is > 0 and <= 128 && p != "." && !p.Contains("..", StringComparison.Ordinal) &&
            p.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-') && !Amql.Persona.PersonaPaths.IsReservedName(p));
    }
}

/// <summary>What <see cref="PersonaCommands.Upload"/> found to send: the files (the rewritten spec first) and what stops
/// sending them. Disposing removes the rewritten spec's temporary folder.</summary>
public sealed class PersonaUpload(List<(string Local, string Relative)> files, List<string> problems, string temp) : IDisposable
{
    public IReadOnlyList<(string Local, string Relative)> Files => files;

    public IReadOnlyList<string> Problems => problems;

    public void Dispose()
    {
        try
        {
            Directory.Delete(temp, recursive: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }
}
