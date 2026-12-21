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
    /// The files of a spec that a server needs to run it (section 5, "the spec folder is uploaded with the data"): the spec,
    /// its folder's vectors file and artefacts, and the prompt files the spec names, as (path on this computer, path
    /// relative to the spec's folder with '/'). Replies folders marked extraction-only (rule 6) and anything outside the
    /// spec's folder are left out.
    /// </summary>
    public static List<(string Local, string Relative)> UploadSet(string specPath, Amql.Persona.PersonaSpec spec)
    {
        string root = Path.GetDirectoryName(Path.GetFullPath(specPath)) ?? ".";
        var files = new List<(string, string)> { (Path.GetFullPath(specPath), Path.GetFileName(specPath)) };
        void AddFile(string full)
        {
            full = Path.GetFullPath(full);
            if (!File.Exists(full) || Amql.Persona.ExtractionOnly.MarkedFolder(full) is not null)
            {
                return;
            }
            string rel = Path.GetRelativePath(root, full);
            if (rel.StartsWith("..", StringComparison.Ordinal) || Path.IsPathRooted(rel))
            {
                return;
            }
            rel = rel.Replace('\\', '/');
            if (!files.Any(f => f.Item2 == rel))
            {
                files.Add((full, rel));
            }
        }
        string folder = SpecFolder(specPath, spec.Name);
        string vectors = spec.Vectors?.File is { Length: > 0 } vf ? Path.Combine(root, vf) : Path.Combine(folder, "vectors.safetensors");
        AddFile(vectors);
        string artefacts = Path.Combine(folder, "artefacts");
        if (Directory.Exists(artefacts))
        {
            foreach (var f in Directory.EnumerateFiles(artefacts, "*.json"))
            {
                AddFile(f);
            }
        }
        foreach (var p in new[] { spec.Prompts?.Persona, spec.Prompts?.Neutral })
        {
            if (p is { Length: > 0 } && !Path.IsPathRooted(p))
            {
                AddFile(Path.Combine(root, p));
            }
        }
        return files;
    }

    /// <summary>A relative path a server takes for an uploaded file: segments of letters, digits, '.', '_' and '-', no
    /// "..", at most six deep.</summary>
    public static bool IsUploadPath(string relative)
    {
        var parts = relative.Split('/');
        return parts.Length is > 0 and <= 6 && parts.All(p =>
            p.Length is > 0 and <= 128 && p != "." && !p.Contains("..", StringComparison.Ordinal) &&
            p.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-'));
    }
}
