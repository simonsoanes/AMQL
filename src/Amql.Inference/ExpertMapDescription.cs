using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference;

/// <summary>
/// A container's expert map (<see cref="ExpertMap"/>, docs/expert-hints.md) as JSON a client can draw, beside
/// <see cref="ContainerDescription"/>: what it covers and each concept's strongest experts, then its values by concept or
/// by expert. A value is how much more (above 0) or less than usual text about the concept uses the expert, as log-odds. Many
/// reach the map's bound (<see cref="ExpertMap.MostValue"/>), so an expert also has how far <c>ahead</c> a concept is of the next
/// it serves: high for an expert of that concept alone, near 0 for one that serves several alike.
/// </summary>
public static class ExpertMapDescription
{
    /// <summary>How many of a concept's strongest experts the summary names.</summary>
    public const int Strongest = 10;

    /// <summary>The map's size, note, concepts (each with its aliases and strongest experts) and groups; null when the
    /// container has none, <c>error</c> alone when it cannot be read.</summary>
    public static JsonObject? Summary(string containerDir)
    {
        ExpertMap? map;
        try
        {
            map = ExpertMap.Of(containerDir);
        }
        catch (Exception e) when (Unreadable(e))
        {
            return new JsonObject { ["error"] = e.Message };
        }
        if (map is null)
        {
            return null;
        }
        return new JsonObject
        {
            ["layers"] = map.Layers,
            ["experts"] = map.Experts,
            ["strength"] = Round(map.Strength),
            ["weighs"] = map.Weighs,
            ["reply_tokens"] = map.ReplyTokens,
            ["note"] = map.Note,
            ["concepts"] = new JsonArray(map.Concepts.Select((c, i) => (JsonNode?)new JsonObject
            {
                ["name"] = c.Name,
                ["kind"] = c.Kind,
                ["aliases"] = Strings(map.Aliases.Where(a => string.Equals(a.Value, c.Name, StringComparison.OrdinalIgnoreCase)).Select(a => a.Key)),
                ["top"] = Top(map, map.Values(i), [i]),
            }).ToArray()),
            ["groups"] = new JsonObject(map.Groups.Select(g => KeyValuePair.Create(g.Key, (JsonNode?)Strings(g.Value)))),
        };
    }

    /// <summary>
    /// The map's values, layers × experts, a layer at a time. For a concept, alias or group (<paramref name="concept"/>), its
    /// <c>values</c> and strongest experts (<c>top</c>); a group's are its members' mean, ahead of the concepts outside it. For one expert (<paramref name="layer"/>
    /// and <paramref name="expert"/>), its value for every <c>concepts</c>, highest first. For neither, each expert's highest
    /// value, in <c>concept</c> which concept it is for (its place in the summary's list; null in a layer that routes nothing) and
    /// how far <c>ahead</c> of the expert's next concept that is.
    /// </summary>
    /// <exception cref="KeyNotFoundException">There is no map, or no such concept, layer or expert in it.</exception>
    /// <exception cref="InvalidDataException">The map cannot be read.</exception>
    public static JsonObject Values(string containerDir, string? concept = null, int? layer = null, int? expert = null)
    {
        ExpertMap map;
        try
        {
            map = ExpertMap.Of(containerDir) ?? throw new KeyNotFoundException("the container has no expert map (amql-cli expert-map makes one)");
        }
        catch (Exception e) when (Unreadable(e))
        {
            throw new InvalidDataException($"the expert map could not be read: {e.Message}", e);
        }
        var o = new JsonObject { ["layers"] = map.Layers, ["experts"] = map.Experts };
        if (concept is not null)
        {
            var values = map.ValuesNamed(concept) ?? throw new KeyNotFoundException($"the expert map has no concept '{concept}'");
            o["name"] = concept;
            o["values"] = Numbers(values);
            o["top"] = Top(map, values, map.Find(concept));
            return o;
        }
        int size = map.Layers * map.Experts;
        if (layer is not null || expert is not null)
        {
            if (layer is not { } l || expert is not { } e || l < 0 || l >= map.Layers || e < 0 || e >= map.Experts)
            {
                throw new KeyNotFoundException($"name an expert by its layer (0 to {map.Layers - 1}) and its number in it (0 to {map.Experts - 1})");
            }
            o["layer"] = l;
            o["expert"] = e;
            o["concepts"] = new JsonArray(map.Concepts.Select((c, i) => (c.Name, c.Kind, Value: map.Values(i)[l * map.Experts + e]))
                .OrderByDescending(c => c.Value)
                .Select(c => (JsonNode?)new JsonObject { ["name"] = c.Name, ["kind"] = c.Kind, ["value"] = Round(c.Value) }).ToArray());
            return o;
        }
        var best = new float[size];
        var ahead = new float[size];
        var of = new int?[size];
        for (int l = 0; l < map.Layers; l++)
        {
            if (!map.Routes(l))
            {
                continue;
            }
            for (int i = l * map.Experts; i < (l + 1) * map.Experts; i++)
            {
                int most = 0;
                for (int c = 1; c < map.Concepts.Count; c++)
                {
                    most = map.Values(c)[i] > map.Values(most)[i] ? c : most;
                }
                (of[i], best[i]) = (most, map.Values(most)[i]);
                ahead[i] = Ahead(map, i, best[i], [most]);
            }
        }
        o["values"] = Numbers(best);
        o["ahead"] = Numbers(ahead);
        o["concept"] = new JsonArray(of.Select(c => (JsonNode?)c).ToArray());
        return o;
    }

    private static bool Unreadable(Exception e) => e is IOException or InvalidDataException or JsonException or UnauthorizedAccessException;

    // The strongest experts of the concepts `of`, whose values these are. A hint holds a value to the map's bound, and past it a value
    // says more of its layer than of the expert, so those at the bound are alike and go by how far ahead they are.
    private static JsonArray Top(ExpertMap map, ReadOnlySpan<float> values, IReadOnlyList<int> of) =>
        new(Ranked(map, values, of).Take(Strongest)
            .Select(e => (JsonNode?)new JsonObject { ["layer"] = e.Layer, ["expert"] = e.Expert, ["value"] = Round(e.Value), ["ahead"] = Round(e.Ahead) }).ToArray());

    /// <summary>The experts a concept (or group, or alias) uses most, strongest first, by the same order the summary's <c>top</c>
    /// lists: above 0 only, those held at the map's bound by how far ahead they are of the next concept. Empty for an unknown name.</summary>
    public static IReadOnlyList<(int Layer, int Expert, float Value, float Ahead)> StrongestOf(ExpertMap map, string concept, int count)
    {
        var of = map.Find(concept);
        return of.Count == 0 || map.ValuesNamed(concept) is not { } values ? [] : Ranked(map, values, of).Take(count).ToList();
    }

    private static IEnumerable<(int Layer, int Expert, float Value, float Ahead)> Ranked(ExpertMap map, ReadOnlySpan<float> values, IReadOnlyList<int> of)
    {
        var all = values.ToArray();
        return Enumerable.Range(0, all.Length).Where(i => all[i] > 0)
            .Select(i => (At: i, Value: all[i], Held: Math.Min(all[i], ExpertMap.MostValue)))
            .GroupBy(e => e.Held).OrderByDescending(g => g.Key)
            .SelectMany(g => g.Select(e => (e.At, e.Value, Ahead: Ahead(map, e.At, e.Value, of))).OrderByDescending(e => e.Ahead).ThenBy(e => e.At))
            .Select(e => (e.At / map.Experts, e.At % map.Experts, e.Value, e.Ahead))
            .ToList();
    }

    // How far a value of the concepts `of` is above the expert's highest for any other; the value itself when there is no other.
    private static float Ahead(ExpertMap map, int at, float value, IReadOnlyList<int> of)
    {
        float next = float.NegativeInfinity;
        for (int c = 0; c < map.Concepts.Count; c++)
        {
            next = of.Contains(c) ? next : Math.Max(next, map.Values(c)[at]);
        }
        return float.IsFinite(next) ? value - next : value;
    }

    private static JsonArray Strings(IEnumerable<string> of) => new(of.Select(s => (JsonNode?)s).ToArray());

    private static JsonArray Numbers(float[] values) => new(values.Select(v => (JsonNode?)Round(v)).ToArray());

    private static double Round(float v) => Math.Round(v, 3);
}
