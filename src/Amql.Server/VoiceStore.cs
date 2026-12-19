using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Server;

/// <summary>A named voice: a reference recording, what it says if known, and other names it answers to.</summary>
public sealed record Voice(string Name, IReadOnlyList<string> Aliases, string? Transcript, string Reference, DateTime Created)
{
    public JsonObject ToJson() => new()
    {
        ["id"] = Name,
        ["object"] = "voice",
        ["name"] = Name,
        ["aliases"] = new JsonArray(Aliases.Select(a => (JsonNode?)a).ToArray()),
        ["transcript"] = Transcript,
        ["created"] = new DateTimeOffset(Created).ToUnixTimeSeconds(),
    };
}

/// <summary>
/// Voices on disk, one folder each under the store: <c>voice.json</c> (name, aliases, transcript,
/// created) and the reference recording as it was given. What a model derives from a voice (its
/// speaker embedding) is cached beside it under <c>cache/</c>, keyed by the model's container.
/// </summary>
public sealed partial class VoiceStore(string root)
{
    public string Root { get; } = root;

    [GeneratedRegex("^[a-z0-9][a-z0-9_.-]{0,63}$")]
    private static partial Regex NamePattern();

    public static string CheckName(string name, string param = "name")
    {
        string lower = name.Trim().ToLowerInvariant();
        if (!NamePattern().IsMatch(lower))
        {
            throw new ApiException(400, $"'{name}' is not a voice name: use letters, digits, '.', '_' and '-' (64 at most)", param: param);
        }
        return lower;
    }

    public IReadOnlyList<Voice> List()
    {
        if (!Directory.Exists(Root))
        {
            return [];
        }
        return Directory.EnumerateDirectories(Root).Select(d => Read(d)).OfType<Voice>().OrderBy(v => v.Name, StringComparer.Ordinal).ToList();
    }

    /// <summary>The voice a name or alias names, or null.</summary>
    public Voice? Resolve(string nameOrAlias)
    {
        string key = nameOrAlias.Trim().ToLowerInvariant();
        if (NamePattern().IsMatch(key) && Read(Path.Combine(Root, key)) is { } direct)
        {
            return direct;
        }
        return List().FirstOrDefault(v => v.Aliases.Any(a => a.Equals(key, StringComparison.OrdinalIgnoreCase)));
    }

    /// <summary>Adds or replaces a voice. An alias already held by another voice is refused.</summary>
    public Voice Add(string name, byte[] reference, string extension, string? transcript, IReadOnlyList<string> aliases)
    {
        name = CheckName(name);
        var clean = aliases.Select(a => a.Trim()).Where(a => a.Length > 0).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        foreach (string alias in clean)
        {
            if (Resolve(alias) is { } other && other.Name != name)
            {
                throw new ApiException(409, $"'{alias}' already names the voice '{other.Name}'", param: "aliases");
            }
        }
        string dir = Path.Combine(Root, name);
        if (Directory.Exists(dir))
        {
            Directory.Delete(dir, recursive: true);
        }
        Directory.CreateDirectory(dir);
        string file = "reference" + extension;
        File.WriteAllBytes(Path.Combine(dir, file), reference);
        var voice = new Voice(name, clean, transcript, Path.Combine(dir, file), DateTime.UtcNow);
        File.WriteAllText(Path.Combine(dir, "voice.json"), new JsonObject
        {
            ["name"] = name,
            ["aliases"] = new JsonArray(clean.Select(a => (JsonNode?)a).ToArray()),
            ["transcript"] = transcript,
            ["reference"] = file,
            ["created"] = voice.Created.ToString("O"),
        }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        return voice;
    }

    public bool Delete(string name)
    {
        string dir = Path.Combine(Root, CheckName(name));
        if (!Directory.Exists(dir))
        {
            return false;
        }
        Directory.Delete(dir, recursive: true);
        return true;
    }

    /// <summary>A cached value derived from a voice for one model (null when absent or older than the reference).</summary>
    public static float[]? Cached(Voice voice, string key)
    {
        string path = CachePath(voice, key);
        if (!File.Exists(path) || File.GetLastWriteTimeUtc(path) < File.GetLastWriteTimeUtc(voice.Reference))
        {
            return null;
        }
        try
        {
            return JsonSerializer.Deserialize<float[]>(File.ReadAllText(path));
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public static void Cache(Voice voice, string key, float[] value)
    {
        string path = CachePath(voice, key);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, JsonSerializer.Serialize(value));
    }

    private static string CachePath(Voice voice, string key) =>
        Path.Combine(Path.GetDirectoryName(voice.Reference)!, "cache", key + ".json");

    private static Voice? Read(string dir)
    {
        string meta = Path.Combine(dir, "voice.json");
        if (!File.Exists(meta))
        {
            return null;
        }
        try
        {
            var o = JsonNode.Parse(File.ReadAllText(meta))!.AsObject();
            string reference = Path.Combine(dir, o["reference"]!.GetValue<string>());
            return new Voice(o["name"]!.GetValue<string>(),
                o["aliases"]?.AsArray().Select(a => a!.GetValue<string>()).ToList() ?? [],
                o["transcript"]?.GetValue<string>(), reference,
                DateTime.Parse(o["created"]!.GetValue<string>(), null, System.Globalization.DateTimeStyles.RoundtripKind));
        }
        catch (Exception e) when (e is JsonException or NullReferenceException or InvalidOperationException or FormatException)
        {
            return null;
        }
    }
}
