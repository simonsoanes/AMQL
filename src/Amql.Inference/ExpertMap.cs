using System.Buffers.Binary;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Amql.Inference;

/// <summary>What one reply asks of the router: a value an expert a layer (null: a layer it says nothing about), and a key that
/// is the same for the same hint of the same map. It lasts for the newest message and the reply's first <c>ReplyTokens</c>.</summary>
public sealed record ExpertHint(string Key, IReadOnlyList<float[]?> ByLayer, bool Weighs, int ReplyTokens);

/// <summary>
/// What a container's routed experts are for, by concept (docs/expert-hints.md): for each named concept, how much more or less
/// than usual each expert of each layer is used by text about it. Measured on the model itself (<c>amql-cli expert-map</c>) and
/// kept in its container, <c>experts/map.json</c> beside <c>experts/map.bin</c>. A request names concepts and weights; the map
/// makes them a hint for the router.
/// </summary>
public sealed class ExpertMap
{
    public sealed record Concept(string Name, string Kind);

    private sealed record Header(int Version, int Layers, int Experts, float Strength, bool Weighs, List<Concept> Concepts,
        Dictionary<string, string>? Aliases, Dictionary<string, List<string>>? Groups, string? Note, int? ReplyTokens = null);

    private static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower, WriteIndented = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    /// <summary>The largest weight a concept takes, either way.</summary>
    public const float MostWeight = 2f;

    /// <summary>The largest a hint's value gets before the map's strength: one expert is not pushed past every other.</summary>
    public const float MostValue = 2.5f;

    private readonly float[] _values;   // concepts × layers × experts
    private readonly Dictionary<string, int[]> _byName = new(StringComparer.OrdinalIgnoreCase);

    public ExpertMap(int layers, int experts, float strength, bool weighs, IReadOnlyList<Concept> concepts, float[] values,
        IReadOnlyDictionary<string, string>? aliases = null, IReadOnlyDictionary<string, List<string>>? groups = null, string? note = null, int replyTokens = 8)
    {
        if (layers < 1 || experts < 1 || concepts.Count == 0 || values.LongLength != (long)concepts.Count * layers * experts ||
            !float.IsFinite(strength) || values.Any(v => !float.IsFinite(v)))
        {
            throw new InvalidDataException("the expert map's values do not fit its concepts, layers and experts");
        }
        (Layers, Experts, Strength, Weighs, Concepts, _values, Note) = (layers, experts, strength, weighs, concepts, values, note);
        ReplyTokens = replyTokens;
        Aliases = aliases ?? new Dictionary<string, string>();
        Groups = groups ?? new Dictionary<string, List<string>>();
        for (int c = 0; c < concepts.Count; c++)
        {
            _byName[concepts[c].Name] = [c];
        }
        foreach (var (name, members) in Groups)
        {
            var of = members.Where(_byName.ContainsKey).SelectMany(m => _byName[m]).ToArray();
            if (of.Length > 0)
            {
                _byName.TryAdd(name, of);
            }
        }
        foreach (var (alias, name) in Aliases)
        {
            if (_byName.TryGetValue(name, out var of))
            {
                _byName.TryAdd(alias, of);
            }
        }
    }

    public int Layers { get; }

    public int Experts { get; }

    /// <summary>What a weight of 1 multiplies the concept's log-odds by before they reach the router's scores.</summary>
    public float Strength { get; }

    /// <summary>Whether the mixture's weights feel a hint as well as the choice of experts.</summary>
    public bool Weighs { get; }

    public IReadOnlyList<Concept> Concepts { get; }

    public IReadOnlyDictionary<string, string> Aliases { get; }

    /// <summary>Names that stand for several concepts at once, evenly.</summary>
    public IReadOnlyDictionary<string, List<string>> Groups { get; }

    public string? Note { get; }

    /// <summary>How many of a reply's first tokens a hint lasts for.</summary>
    public int ReplyTokens { get; }

    public bool Knows(string name) => _byName.ContainsKey(name);

    public ReadOnlySpan<float> Values(int concept) => _values.AsSpan(concept * Layers * Experts, Layers * Experts);

    /// <summary>The concepts a name, alias or group stands for, by their place in <see cref="Concepts"/>; empty when it is not known.</summary>
    public IReadOnlyList<int> Find(string name) => _byName.TryGetValue(name, out var of) ? of : [];

    /// <summary>A concept's values by name or alias, or the mean of a group's; null when the map does not know the name.</summary>
    public float[]? ValuesNamed(string name)
    {
        if (!_byName.TryGetValue(name, out var of))
        {
            return null;
        }
        var mean = new float[Layers * Experts];
        foreach (int c in of)
        {
            var values = Values(c);
            for (int i = 0; i < mean.Length; i++)
            {
                mean[i] += values[i] / of.Length;
            }
        }
        return mean;
    }

    /// <summary>Whether the layer routes over experts: one that does not has no value for any concept.</summary>
    public bool Routes(int layer)
    {
        for (int c = 0; c < Concepts.Count; c++)
        {
            if (Values(c).Slice(layer * Experts, Experts).ContainsAnyExcept(0f))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>The hint of these concepts together, or null when none is known or all weigh nothing. Unknown names are left out:
    /// see <see cref="Knows"/>.</summary>
    public ExpertHint? Compose(IEnumerable<KeyValuePair<string, float>> weights)
    {
        var of = new SortedDictionary<int, float>();
        foreach (var (name, asked) in weights)
        {
            if (!float.IsFinite(asked) || !_byName.TryGetValue(name, out var concepts))
            {
                continue;
            }
            float w = Math.Clamp(asked, -MostWeight, MostWeight) / concepts.Length;
            foreach (int c in concepts)
            {
                of[c] = of.GetValueOrDefault(c) + w;
            }
        }
        foreach (int c in of.Where(p => Math.Abs(p.Value) < 1e-3f).Select(p => p.Key).ToList())
        {
            of.Remove(c);
        }
        if (of.Count == 0)
        {
            return null;
        }
        var byLayer = new float[Layers][];
        for (int l = 0; l < Layers; l++)
        {
            var row = byLayer[l] = new float[Experts];
            foreach (var (c, w) in of)
            {
                var values = _values.AsSpan((c * Layers + l) * Experts, Experts);
                for (int e = 0; e < Experts; e++)
                {
                    row[e] += w * values[e];
                }
            }
            for (int e = 0; e < Experts; e++)
            {
                row[e] = Math.Clamp(row[e], -MostValue, MostValue) * Strength;
            }
        }
        return new ExpertHint(string.Join(",", of.Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.Key}:{p.Value:F3}"))), byLayer, Weighs, ReplyTokens);
    }

    public static string FolderOf(string container) => Path.Combine(container, "experts");

    /// <summary>The container's map, or null when it has none.</summary>
    public static ExpertMap? Of(string container) => File.Exists(Path.Combine(FolderOf(container), "map.json")) ? Load(FolderOf(container)) : null;

    public static ExpertMap Load(string folder)
    {
        var head = JsonSerializer.Deserialize<Header>(File.ReadAllText(Path.Combine(folder, "map.json")), Json);
        if (head is not { Version: 1 } || head.Concepts is null)
        {
            throw new InvalidDataException($"'{folder}' does not hold an expert map this version reads");
        }
        var bytes = File.ReadAllBytes(Path.Combine(folder, "map.bin"));
        var values = new float[bytes.Length / 2];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.AsSpan(i * 2));
        }
        return new ExpertMap(head.Layers, head.Experts, head.Strength, head.Weighs, head.Concepts, values, head.Aliases, head.Groups, head.Note, head.ReplyTokens ?? 8);
    }

    public void Save(string folder)
    {
        Directory.CreateDirectory(folder);
        var bytes = new byte[_values.Length * 2];
        for (int i = 0; i < _values.Length; i++)
        {
            BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(i * 2), (Half)_values[i]);
        }
        File.WriteAllBytes(Path.Combine(folder, "map.bin"), bytes);
        File.WriteAllText(Path.Combine(folder, "map.json"), JsonSerializer.Serialize(new Header(1, Layers, Experts, Strength, Weighs, [.. Concepts],
            Aliases.ToDictionary(), Groups.ToDictionary(), Note, ReplyTokens), Json));
    }

    /// <summary>
    /// A map from how often each concept's text picked each expert: <paramref name="use"/> is concepts × layers × experts, the share of
    /// the concept's tokens that picked the expert. A value is the log-odds of that against the concepts' mean, less the layer's mean,
    /// so that a hint moves the choice between a layer's experts and nothing else.
    /// </summary>
    public static float[] ValuesOf(IReadOnlyList<double[]> use, int layers, int experts)
    {
        const double floor = 0.005;   // an expert seen a few times in a concept's text is not evidence
        static double Odds(double p) => Math.Log((p + floor) / (1 - p + floor));
        int size = layers * experts;
        var usual = new double[size];
        foreach (var u in use)
        {
            for (int i = 0; i < size; i++)
            {
                usual[i] += u[i] / use.Count;
            }
        }
        var values = new float[use.Count * size];
        for (int c = 0; c < use.Count; c++)
        {
            for (int l = 0; l < layers; l++)
            {
                double mean = 0;
                for (int e = 0; e < experts; e++)
                {
                    int i = l * experts + e;
                    double v = Math.Clamp(Odds(use[c][i]) - Odds(usual[i]), -MostValue, MostValue);
                    values[c * size + i] = (float)v;
                    mean += v / experts;
                }
                for (int e = 0; e < experts; e++)
                {
                    values[c * size + l * experts + e] -= (float)mean;
                }
            }
        }
        return values;
    }
}
