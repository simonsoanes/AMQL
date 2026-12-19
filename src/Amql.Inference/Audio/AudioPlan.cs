using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Inference.Audio;

/// <summary>
/// A container's audio encoder as its perception component describes it: the front end, the
/// program, and the placeholder token its output takes the place of in a prompt.
/// </summary>
public sealed class AudioPlan
{
    public const string Tower = "audio.perception_tower";

    public required LogMelSpec FrontEnd { get; init; }
    public required TowerProgram Program { get; init; }

    /// <summary>The token a prompt carries where audio goes; the tokens around it (−1 when none).</summary>
    public required int Token { get; init; }
    public required int BeginToken { get; init; }
    public required int EndToken { get; init; }

    /// <summary>How a reply holds its transcript, when the model says (null: the reply is the transcript).</summary>
    public TranscriptForm? Transcription { get; init; }

    /// <summary>The container's audio encoder, or null with why there is none.</summary>
    public static AudioPlan? Build(Vindex3Container container, out string? reason)
    {
        reason = null;
        var graph = container.Graph;
        var component = graph?.Components.FirstOrDefault(c => c.Role == ComponentRole.Perception &&
            c.Perception is { ValueKind: JsonValueKind.Object } p && p.TryGetProperty("modality", out var m) && m.GetString() == "audio");
        if (component?.Perception is not { } facts ||
            graph!.Objects.FirstOrDefault(o => o.Id == Tower) is not { Representations.Count: > 0 })
        {
            reason = "the container has no audio encoder";
            return null;
        }
        var placeholder = facts.GetProperty("placeholder");
        var plan = new AudioPlan
        {
            FrontEnd = LogMelSpec.FromJson(facts.GetProperty("front_end")),
            Program = TowerProgram.FromJson(facts.GetProperty("program")),
            Token = placeholder.GetProperty("token").GetInt32(),
            BeginToken = placeholder.TryGetProperty("begin", out var b) ? b.GetInt32() : -1,
            EndToken = placeholder.TryGetProperty("end", out var e) ? e.GetInt32() : -1,
            Transcription = facts.TryGetProperty("transcription", out var t) && t.ValueKind == JsonValueKind.Object
                ? t.Deserialize<TranscriptForm>(ViJson.Options) : null,
        };
        plan.FrontEnd.Check();
        plan.Program.Check();
        return plan;
    }

    /// <summary>A decoded clip as the front end hears it: one channel at its rate.</summary>
    public float[] Hear(AudioClip clip)
    {
        var mono = clip.Mono();
        return clip.SampleRate == FrontEnd.SampleRate ? mono : Resampler.Resample(mono, clip.SampleRate, FrontEnd.SampleRate);
    }

    /// <summary>The ids standing for a clip's rows in a prompt: below zero, where no token is, and
    /// the clip's own (two different clips in one place make two different prompts).</summary>
    public static int[] Ids(float[] samples, int rows)
    {
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(samples.AsSpan());
        long key = BitConverter.ToInt64(System.Security.Cryptography.SHA256.HashData(bytes), 0) ^ 0x6175646961L;
        var ids = new int[rows];
        for (int i = 0; i < rows; i++)
        {
            ulong x = (ulong)key + (ulong)i * 0x9E3779B97F4A7C15UL;
            x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9UL;
            x = (x ^ x >> 27) * 0x94D049BB133111EBUL;
            ids[i] = -1 - (int)((x ^ x >> 31) & 0x3FFFFFFF);
        }
        return ids;
    }

    /// <summary>The prompt with each placeholder token replaced by its clip's rows, and where each clip's rows start.</summary>
    public (int[] Prompt, int[] Starts) Expand(IReadOnlyList<int> tokens, IReadOnlyList<int[]> clipIds)
    {
        var prompt = new List<int>(tokens.Count);
        var starts = new List<int>();
        foreach (int t in tokens)
        {
            if (t != Token)
            {
                prompt.Add(t);
                continue;
            }
            if (starts.Count >= clipIds.Count)
            {
                throw new ArgumentException("the prompt has more audio placeholders than clips");
            }
            starts.Add(prompt.Count);
            prompt.AddRange(clipIds[starts.Count - 1]);
        }
        if (starts.Count != clipIds.Count)
        {
            throw new ArgumentException($"the prompt has {starts.Count} audio placeholders for {clipIds.Count} clips");
        }
        return (prompt.ToArray(), starts.ToArray());
    }
}

/// <summary>What a speech model's reply holds before its transcript, and how a language is asked for.</summary>
public sealed class TranscriptForm
{
    /// <summary>The text after which the transcript starts.</summary>
    public string? Marker { get; init; }

    /// <summary>What the reply says the language is after (up to the marker).</summary>
    public string? LanguagePrefix { get; init; }

    /// <summary>Written after the generation prompt to fix the language; <c>{language}</c> is its name.</summary>
    public string? Forced { get; init; }

    /// <summary>Language codes to the names the model knows them by.</summary>
    public Dictionary<string, string>? Languages { get; init; }

    /// <summary>The name for a code or a name the caller gives; null when the model has no such language.</summary>
    public string? LanguageName(string given)
    {
        if (Languages is null)
        {
            return null;
        }
        if (Languages.TryGetValue(given.ToLowerInvariant(), out var name))
        {
            return name;
        }
        return Languages.Values.FirstOrDefault(n => string.Equals(n, given, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>A reply split into the language it names and its transcript.</summary>
    public (string? Language, string Text) Split(string reply)
    {
        if (Marker is null)
        {
            return (null, reply.Trim());
        }
        int at = reply.IndexOf(Marker, StringComparison.Ordinal);
        if (at < 0)
        {
            return (null, reply.Trim());
        }
        string head = reply[..at].Trim(), text = reply[(at + Marker.Length)..].Trim();
        if (LanguagePrefix is { } prefix && head.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
        {
            head = head[prefix.Length..].Trim();
        }
        return (head.Length == 0 || head.Equals("none", StringComparison.OrdinalIgnoreCase) ? null : head, text);
    }
}
