using System.Text.Json;

namespace Amql.Cli;

/// <summary>
/// A named probe: a contrast direction in the residual stream at every tap (−1 the embeddings, then
/// every visit), with what each class projects to along it, the midpoint threshold, and how it did on
/// held-out prompts. The generalisation of the directions file distil direction writes: yes is that
/// file's bad, no its good. It is written with the old file's field names as well (Directions,
/// Separation, BadProjection, GoodProjection), so distil ablate and distil refuse take a probe file,
/// and <see cref="Parse"/> reads an old directions file as a probe without held-out figures.
/// </summary>
public sealed record ProbeFile
{
    public const string Format = "amql-probe-v1";

    /// <summary>Tells a probe file from a directions file.</summary>
    public string Kind { get; init; } = Format;

    public string Name { get; init; } = "";

    public string Description { get; init; } = "";

    public int Hidden { get; init; }

    /// <summary>The tap ids: −1 the embeddings, then each visit in schedule order.</summary>
    public int[] Taps { get; init; } = [];

    /// <summary>Each tap's layer (−1 for the embeddings).</summary>
    public int[] TapLayers { get; init; } = [];

    /// <summary>Each tap's unit direction, from no towards yes.</summary>
    public float[][] Directions { get; init; } = [];

    /// <summary>Whether the directions were projected off the no class's mean.</summary>
    public bool Projected { get; init; }

    /// <summary>The quantile each residual row was winsorised at before projecting (1: not at all).</summary>
    public double Winsorize { get; init; } = 1;

    /// <summary>Whether the prompts were rendered with thinking on.</summary>
    public bool Thinking { get; init; }

    /// <summary>The reasoning effort the prompts were rendered with, if any.</summary>
    public string? Effort { get; init; }

    /// <summary>|mean_yes − mean_no| / |mean_no| at each tap, on the training prompts.</summary>
    public double[] Gap { get; init; } = [];

    /// <summary>d′ at each tap on the training prompts (what distil ablate picks its default tap by).</summary>
    public double[] Separation { get; init; } = [];

    public double[] YesMean { get; init; } = [];

    public double[] NoMean { get; init; } = [];

    public double[] YesSpread { get; init; } = [];

    public double[] NoSpread { get; init; } = [];

    /// <summary>The midpoint of the two means along each tap's direction.</summary>
    public double[] Threshold { get; init; } = [];

    /// <summary>d′, accuracy at the threshold and AUC on held-out prompts, per tap (null for an old directions file).</summary>
    public double[]? HeldOutSeparation { get; init; }

    public double[]? HeldOutAccuracy { get; init; }

    public double[]? HeldOutAuc { get; init; }

    /// <summary>Tap indices (into the arrays, not tap ids), best first.</summary>
    public int[] Best { get; init; } = [];

    /// <summary>Whether the best tap passed the held-out check, and the reason either way.</summary>
    public bool Usable { get; init; }

    public string Verdict { get; init; } = "";

    public int YesCount { get; init; }

    public int NoCount { get; init; }

    public int HeldYes { get; init; }

    public int HeldNo { get; init; }

    /// <summary>The directions file's name for <see cref="YesMean"/> (distil refuse reads it).</summary>
    public double[] BadProjection => YesMean;

    /// <summary>The directions file's name for <see cref="NoMean"/>.</summary>
    public double[] GoodProjection => NoMean;

    /// <summary>The tap index a tap id stands at.</summary>
    public int IndexOf(int tap)
    {
        int i = Array.IndexOf(Taps, tap);
        return i >= 0 ? i : throw new CliException($"the probe has no tap {tap} (taps run {Taps[0]} to {Taps[^1]})");
    }

    /// <summary>The projection of a residual row (already winsorised as the probe was) at a tap index.</summary>
    public double Project(float[] row, int t) => DirectionalAblation.Dot(row, Directions[t]);

    /// <summary>Whether a projection at a tap index reads as yes.</summary>
    public bool IsYes(double projection, int t) => ProbeMath.IsYes(projection, Threshold[t], YesMean[t], NoMean[t]);

    /// <summary>How far a projection sits from the threshold, in pooled standard deviations, positive towards yes.</summary>
    public double Margin(double projection, int t)
    {
        double spread = Math.Sqrt(Math.Max(1e-30, (YesSpread[t] * YesSpread[t] + NoSpread[t] * NoSpread[t]) / 2));
        return (projection - Threshold[t]) / spread * (YesMean[t] >= NoMean[t] ? 1 : -1);
    }

    public string ToJson() => JsonSerializer.Serialize(this);

    /// <summary>A probe file, or an old directions file read as a probe named <paramref name="name"/>.</summary>
    public static ProbeFile Parse(string json, string name)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        if (root.TryGetProperty("Kind", out var kind) && kind.GetString() == Format)
        {
            return JsonSerializer.Deserialize<ProbeFile>(json) ?? throw new CliException($"{name} is empty");
        }
        if (!root.TryGetProperty("Directions", out _)) throw new CliException($"{name} is neither a probe nor a directions file");
        var old = JsonSerializer.Deserialize<ProbeFile>(json)!;
        if (!root.TryGetProperty("BadProjection", out var bad) || bad.ValueKind != JsonValueKind.Array)
        {
            throw new CliException($"{name} is a directions file without the classes' projections (it predates them): run distil direction or distil probe again");
        }
        var yes = bad.EnumerateArray().Select(x => x.GetDouble()).ToArray();
        var no = root.GetProperty("GoodProjection").EnumerateArray().Select(x => x.GetDouble()).ToArray();
        var best = Enumerable.Range(1, old.Taps.Length - 1).OrderByDescending(t => old.Separation[t]).ToArray();
        // The file kept no spreads: recover the pooled one from d′ = (yes − no) / spread.
        var spread = yes.Select((y, t) => Math.Abs(old.Separation[t]) > 1e-12 ? Math.Abs((y - no[t]) / old.Separation[t]) : 1).ToArray();
        return old with
        {
            Kind = Format,
            Name = name,
            Description = "read from a directions file (distil direction): bad is yes, good is no; no held-out check",
            YesMean = yes,
            NoMean = no,
            YesSpread = spread,
            NoSpread = spread,
            Threshold = yes.Select((y, t) => ProbeMath.Threshold(y, no[t])).ToArray(),
            Best = best,
            Usable = true,
            Verdict = "not checked on held-out prompts",
        };
    }

    public static ProbeFile Load(string path) => Parse(File.ReadAllText(path), Path.GetFileNameWithoutExtension(path));
}
