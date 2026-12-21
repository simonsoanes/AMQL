using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Server;

/// <summary>A named voice: a reference recording, what it says if known, other names it answers to, the pace it
/// is spoken at when a request names none (1: as the model says it), and, for a recording that is not one's own,
/// whose it is: how the voice must be credited, the recording's licence and where it came from.</summary>
public sealed record Voice(string Name, IReadOnlyList<string> Aliases, string? Transcript, string Reference, DateTime Created, double Speed = 1,
    VoiceCredit? Credit = null)
{
    /// <summary>The paces a voice or a request may ask for.</summary>
    public const double MinSpeed = 0.25, MaxSpeed = 4;

    public static double CheckSpeed(double speed, string param = "speed") => speed is >= MinSpeed and <= MaxSpeed
        ? speed
        : throw new ApiException(400, $"'speed' is {speed}; give {MinSpeed} to {MaxSpeed}", param: param);

    public JsonObject ToJson() => new()
    {
        ["id"] = Name,
        ["object"] = "voice",
        ["name"] = Name,
        ["aliases"] = new JsonArray(Aliases.Select(a => (JsonNode?)a).ToArray()),
        ["transcript"] = Transcript,
        ["speed"] = Speed,
        ["attribution"] = Credit?.Attribution,
        ["license"] = Credit?.License,
        ["source"] = Credit?.Source,
        ["created"] = new DateTimeOffset(Created).ToUnixTimeSeconds(),
    };
}

/// <summary>Whose recording a voice is made from: how the voice must be credited where it is offered, the licence of the
/// recording, and where it came from (a URL); each may be absent.</summary>
public sealed record VoiceCredit(string? Attribution, string? License, string? Source)
{
    public bool Empty => Attribution is null && License is null && Source is null;

    /// <summary>These fields over <paramref name="old"/>'s, null when none is left.</summary>
    public VoiceCredit? Over(VoiceCredit? old)
    {
        var merged = new VoiceCredit(Attribution ?? old?.Attribution, License ?? old?.License, Source ?? old?.Source);
        return merged.Empty ? null : merged;
    }
}

/// <summary>
/// Voices on disk, one folder each under the store: <c>voice.json</c> (name, aliases, transcript,
/// speed, attribution, license, source, created) and the reference recording as it was given. What a model derives from a voice (its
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

    public Voice? ResolveDefault()
    {
        var voices = List();
        return voices.Count == 1 ? voices[0]
            : voices.FirstOrDefault(v => v.Name == "default")
                ?? voices.FirstOrDefault(v => v.Aliases.Contains("default", StringComparer.OrdinalIgnoreCase));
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
    public Voice Add(string name, byte[] reference, string extension, string? transcript, IReadOnlyList<string> aliases, double speed = 1,
        VoiceCredit? credit = null)
    {
        Voice.CheckSpeed(speed);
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
        var voice = new Voice(name, clean, transcript, Path.Combine(dir, file), DateTime.UtcNow, speed, credit is { Empty: false } ? credit : null);
        Write(voice);
        return voice;
    }

    /// <summary>Sets the pace a voice is spoken at by default; null when there is no such voice.</summary>
    public Voice? SetSpeed(string nameOrAlias, double speed) => Update(nameOrAlias, speed, null);

    /// <summary>Sets a voice's default pace and the credit fields given (the others are kept); null when there is no such voice.</summary>
    public Voice? Update(string nameOrAlias, double? speed, VoiceCredit? credit)
    {
        if (speed is { } s)
        {
            Voice.CheckSpeed(s);
        }
        if (Resolve(nameOrAlias) is not { } voice)
        {
            return null;
        }
        voice = voice with { Speed = speed ?? voice.Speed, Credit = credit is null ? voice.Credit : credit.Over(voice.Credit) };
        Write(voice);
        return voice;
    }

    private static void Write(Voice voice) =>
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(voice.Reference)!, "voice.json"), new JsonObject
        {
            ["name"] = voice.Name,
            ["aliases"] = new JsonArray(voice.Aliases.Select(a => (JsonNode?)a).ToArray()),
            ["transcript"] = voice.Transcript,
            ["reference"] = Path.GetFileName(voice.Reference),
            ["speed"] = voice.Speed,
            ["attribution"] = voice.Credit?.Attribution,
            ["license"] = voice.Credit?.License,
            ["source"] = voice.Credit?.Source,
            ["created"] = voice.Created.ToString("O"),
        }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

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
                DateTime.Parse(o["created"]!.GetValue<string>(), null, System.Globalization.DateTimeStyles.RoundtripKind),
                o["speed"]?.GetValue<double>() is double speed and >= Voice.MinSpeed and <= Voice.MaxSpeed ? speed : 1,
                new VoiceCredit(o["attribution"]?.GetValue<string>(), o["license"]?.GetValue<string>(), o["source"]?.GetValue<string>()) is { Empty: false } c ? c : null);
        }
        catch (Exception e) when (e is JsonException or NullReferenceException or InvalidOperationException or FormatException)
        {
            return null;
        }
    }
}
