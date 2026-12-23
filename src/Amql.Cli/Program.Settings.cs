using System.Text.Json.Nodes;
using Amql.Vindex3;

namespace Amql.Cli;

// ── settings: how a model is to be served, kept in its container ──

internal static partial class Program
{
    /// <summary><c>settings &lt;container&gt; [key=value …] [--unset key,…] [--json]</c>: shows the settings a container carries
    /// (<see cref="ModelSettings"/>), after making the changes given.</summary>
    private static int Settings(string[] args)
    {
        const string example = "e.g. 'amql-cli settings <container> draft_together=off temperature=0.7'";
        string dir = Arg(args, 0) ?? throw new CliException($"settings requires a container directory, {example}");
        var changes = new List<KeyValuePair<string, JsonNode?>>();
        for (int i = 1; i < args.Length; i++)
        {
            if (args[i] == "--unset")
            {
                var keys = (++i < args.Length ? args[i] : throw new CliException("--unset needs the names of settings"))
                    .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                changes.AddRange(keys.Select(k => KeyValuePair.Create(k, (JsonNode?)null)));
            }
            else if (args[i] != "--json")
            {
                int eq = args[i].IndexOf('=');
                if (eq < 1)
                {
                    throw new CliException($"'{args[i]}' is not <key>=<value>, {example}");
                }
                changes.Add(KeyValuePair.Create(args[i][..eq].Trim(), (JsonNode?)args[i][(eq + 1)..]));
            }
        }
        JsonObject described;
        try
        {
            if (changes.Count > 0)
            {
                ModelSettings.Change(dir, changes);
            }
            described = ModelSettings.DescribeDir(dir);
        }
        catch (Exception e) when (e is FormatException or ContainerException)
        {
            throw new CliException(e.Message);
        }
        if (HasOption(args, "--json"))
        {
            Console.WriteLine(described.ToJsonString(new System.Text.Json.JsonSerializerOptions
                { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
            return ExitOk;
        }
        foreach (var group in described["groups"]!.AsArray())
        {
            Console.WriteLine($"{group!["title"]}");
            foreach (var s in group["settings"]!.AsArray())
            {
                var setting = ModelSettings.Find((string)s!["key"]!)!;
                string value = s["value"] is { } v ? v.ToString() : $"({setting.Unset})";
                Console.WriteLine($"  {setting.Key,-22} {value,-34} {setting.Title}" + (s["idle"] is { } idle ? $"; {idle}" : ""));
            }
        }
        foreach (var problem in described["problems"]?.AsArray() ?? [])
        {
            Console.Error.WriteLine($"warning: {problem}");
        }
        return ExitOk;
    }
}
