using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Amql.Safetensors;

namespace Amql.Persona;

/// <summary>
/// One trait's vector at every tap: the raw mean difference m (positive − negative over response rows) and six
/// numbers along its unit direction v̂: the positive, negative and base class means, and their three spreads. The
/// unit direction and the gap are derived, not stored twice.
/// </summary>
public sealed class TraitVectors
{
    /// <summary>Columns of <see cref="Stats"/>.</summary>
    public const int PositiveMean = 0, NegativeMean = 1, BaseMean = 2, PositiveSpread = 3, NegativeSpread = 4, BaseSpread = 5, StatCount = 6;

    public TraitVectors(float[][] raw, double[][] stats, int? best = null)
    {
        if (raw.Length != stats.Length)
        {
            throw new ArgumentException("one stats row a tap");
        }
        if (stats.Any(s => s.Length != StatCount))
        {
            throw new ArgumentException($"stats rows hold {StatCount} numbers");
        }
        Raw = raw;
        Stats = stats;
        Best = best;
    }

    /// <summary>m^ℓ: [taps][hidden], tap index 0 is the embeddings (tap id −1).</summary>
    public float[][] Raw { get; }

    /// <summary>[taps][6]: see the column constants.</summary>
    public double[][] Stats { get; }

    /// <summary>The tap index extraction chose (the probe's rule, or the sweep's), when it chose one.</summary>
    public int? Best { get; }

    public int Taps => Raw.Length;

    public int Hidden => Raw.Length == 0 ? 0 : Raw[0].Length;

    /// <summary>v̂ at a tap index, in double; zero when m is zero.</summary>
    public double[] Direction(int t) => PersonaMath.Unit(Raw[t]);

    /// <summary>g: the positive mean minus the negative mean along v̂ at a tap index.</summary>
    public double Gap(int t) => Stats[t][PositiveMean] - Stats[t][NegativeMean];

    public double Base(int t) => Stats[t][BaseMean];
}

/// <summary>
/// The vectors file (<c>vectors.safetensors</c>): for each trait <c>m:&lt;trait&gt;</c> [taps × hidden] f32 and
/// <c>stats:&lt;trait&gt;</c> [taps × 6] f64, with the hidden size, the tap count and each trait's chosen tap in
/// the header's metadata.
/// </summary>
public sealed class PersonaVectors
{
    public const string Format = "amql-persona-vectors-v1";

    public PersonaVectors(int hidden, int taps)
    {
        Hidden = hidden;
        TapCount = taps;
    }

    public int Hidden { get; }

    /// <summary>Taps including the embeddings (tap id −1 at index 0).</summary>
    public int TapCount { get; }

    public SortedDictionary<string, TraitVectors> Traits { get; } = new(StringComparer.Ordinal);

    /// <summary>Each trait's sense as extraction read it, after rule 5 (a described trait the judge reads as harming
    /// people is unwanted whatever its spec said), in the header as <c>sense:&lt;trait&gt;</c>. A spec that gives a
    /// trait another sense than its vector was extracted under is refused where the vectors are used. Files written
    /// before this was recorded have none.</summary>
    public SortedDictionary<string, string> Senses { get; } = new(StringComparer.Ordinal);

    public TraitVectors this[string trait] =>
        Traits.TryGetValue(trait, out var v) ? v : throw new PersonaSpecException($"the vectors file has no trait \"{trait}\"");

    public bool Has(string trait) => Traits.ContainsKey(trait);

    public void Set(string trait, TraitVectors v)
    {
        if (v.Taps != TapCount || v.Hidden != Hidden)
        {
            throw new PersonaSpecException($"trait \"{trait}\" has {v.Taps} taps {v.Hidden} wide; the vectors file holds {TapCount} taps {Hidden} wide");
        }
        Traits[trait] = v;
    }

    /// <summary>The tap index of a tap id (−1 the embeddings, then every visit).</summary>
    public static int IndexOf(int tapId) => tapId + 1;

    public static int TapId(int index) => index - 1;

    public void Save(string path)
    {
        var tensors = new List<TensorPayload>();
        var meta = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["format"] = Format,
            ["hidden"] = Hidden.ToString(CultureInfo.InvariantCulture),
            ["taps"] = TapCount.ToString(CultureInfo.InvariantCulture),
        };
        foreach (var (name, v) in Traits)
        {
            var raw = new float[(long)TapCount * Hidden];
            for (int t = 0; t < TapCount; t++)
            {
                Array.Copy(v.Raw[t], 0, raw, (long)t * Hidden, Hidden);
            }
            var stats = v.Stats.SelectMany(s => s).ToArray();
            tensors.Add(new TensorPayload { Name = "m:" + name, Dtype = Dtype.F32, Shape = [TapCount, Hidden], Data = MemoryMarshal.AsBytes(raw.AsSpan()).ToArray() });
            tensors.Add(new TensorPayload { Name = "stats:" + name, Dtype = Dtype.F64, Shape = [TapCount, TraitVectors.StatCount], Data = MemoryMarshal.AsBytes(stats.AsSpan()).ToArray() });
            if (v.Best is { } b)
            {
                meta["best:" + name] = b.ToString(CultureInfo.InvariantCulture);
            }
            if (Senses.TryGetValue(name, out var sense))
            {
                meta["sense:" + name] = sense;
            }
        }
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (dir is not null)
        {
            Directory.CreateDirectory(dir);
        }
        string tmp = path + ".tmp";
        SafetensorsWriter.Write(tmp, tensors, meta);
        File.Move(tmp, path, overwrite: true);
    }

    public static PersonaVectors Load(string path)
    {
        using var f = SafetensorsFile.Open(path);
        var meta = f.Metadata ?? throw new PersonaSpecException($"{path} is not a persona vectors file (no metadata)");
        if (!meta.TryGetValue("format", out var format) || format != Format)
        {
            throw new PersonaSpecException($"{path} is not a persona vectors file ({Format})");
        }
        int hidden = int.Parse(meta["hidden"], CultureInfo.InvariantCulture);
        int taps = int.Parse(meta["taps"], CultureInfo.InvariantCulture);
        var v = new PersonaVectors(hidden, taps);
        foreach (string name in f.TensorNames.Where(n => n.StartsWith("m:", StringComparison.Ordinal)).Order(StringComparer.Ordinal))
        {
            string trait = name[2..];
            var raw = f.DecodeF32(name);
            var statsBytes = f.ReadBytes("stats:" + trait);
            var stats = MemoryMarshal.Cast<byte, double>(statsBytes).ToArray();
            int? best = meta.TryGetValue("best:" + trait, out var b) ? int.Parse(b, CultureInfo.InvariantCulture) : null;
            v.Set(trait, new TraitVectors(
                Enumerable.Range(0, taps).Select(t => raw.AsSpan(t * hidden, hidden).ToArray()).ToArray(),
                Enumerable.Range(0, taps).Select(t => stats.AsSpan(t * TraitVectors.StatCount, TraitVectors.StatCount).ToArray()).ToArray(),
                best));
            if (meta.TryGetValue("sense:" + trait, out var sense))
            {
                v.Senses[trait] = sense;
            }
        }
        return v;
    }

    /// <summary>The file's SHA-256 (lower-case hex), as <c>vectors.sha256</c> records it.</summary>
    public static string FileHash(string path)
    {
        using var s = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(s));
    }
}
