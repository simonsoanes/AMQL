using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Gui.Services;

/// <summary>What a container's model takes in, read from its system graph. Nothing
/// else of the app, so the tests compile it directly.</summary>
public static class ModelInputs
{
    private static readonly string[] Order = ["image", "audio", "video"];

    /// <summary>"text", then each perception component's declared modality, once each,
    /// in a fixed order (image, audio, video, then any other alphabetically).</summary>
    public static List<string> Of(SystemGraph graph)
    {
        var found = new List<string>();
        foreach (var c in graph.Components.Where(c => c.Role == ComponentRole.Perception))
        {
            if (c.Perception is { ValueKind: JsonValueKind.Object } p &&
                p.TryGetProperty("modality", out var m) && m.ValueKind == JsonValueKind.String &&
                m.GetString() is { Length: > 0 } modality)
            {
                found.Add(modality.Trim().ToLowerInvariant());
            }
        }
        return ["text", .. found.Distinct().OrderBy(Rank).ThenBy(m => m, StringComparer.Ordinal)];
    }

    private static int Rank(string modality) => Array.IndexOf(Order, modality) is var i and >= 0 ? i : Order.Length;
}
