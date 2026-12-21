using System.Globalization;
using System.Text.Json.Nodes;
using Amql.MicroModel.Hosting;

namespace Amql.Gui.Services;

/// <summary>
/// The fields of AMQL Studio's "New micromodel" form, as text the way the user typed them, and the spec they make
/// (docs/micromodels.md, the create body). <see cref="Build"/> checks them with the server's own parser, so a form the
/// server would refuse is refused here first with the same words.
/// </summary>
public sealed class MicroModelForm
{
    public string Key { get; set; } = "";

    /// <summary>Feature names, separated by commas, spaces or new lines.</summary>
    public string Features { get; set; } = "";

    /// <summary>Output names, likewise; empty means one output, "y".</summary>
    public string Outputs { get; set; } = "";

    /// <summary>continuous | binary_gate | scores.</summary>
    public string Kind { get; set; } = "continuous";

    /// <summary>Hidden layer widths, e.g. "32, 32"; empty for the default.</summary>
    public string Hidden { get; set; } = "32";

    /// <summary>auto | cpu | gpu.</summary>
    public string Device { get; set; } = "auto";

    public string LearningRate { get; set; } = "0.001";
    public string BatchSize { get; set; } = "32";
    public string ReplayCapacity { get; set; } = "4096";
    public string StepsPerTick { get; set; } = "1";
    public string Seed { get; set; } = "1";

    public static readonly string[] Kinds = ["continuous", "binary_gate", "scores"];
    public static readonly string[] Devices = ["auto", "cpu", "gpu"];

    private static string[] Names(string text) =>
        text.Split([',', ' ', '\t', '\r', '\n', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    /// <summary>The create body, or null with <paramref name="error"/> saying what is wrong.</summary>
    public JsonObject? Build(out string? error)
    {
        error = null;
        try
        {
            var o = new JsonObject
            {
                ["key"] = Key.Trim(),
                ["features"] = new JsonArray(Names(Features).Select(n => (JsonNode?)n).ToArray()),
                ["kind"] = Kind,
                ["device"] = Device,
            };
            if (Names(Outputs) is { Length: > 0 } outputs)
            {
                o["outputs"] = new JsonArray(outputs.Select(n => (JsonNode?)n).ToArray());
            }
            if (Hidden.Trim().Length > 0)
            {
                o["hidden"] = new JsonArray(Names(Hidden).Select(w => (JsonNode?)Int(w, "a hidden layer's width")).ToArray());
            }
            o["learning"] = new JsonObject
            {
                ["learning_rate"] = Float(LearningRate, "the learning rate"),
                ["batch_size"] = Int(BatchSize, "the batch size"),
                ["replay_capacity"] = Int(ReplayCapacity, "the replay capacity"),
                ["steps_per_tick"] = Int(StepsPerTick, "the steps per tick"),
                ["seed"] = Int(Seed, "the seed"),
            };
            var spec = MicroModelSpec.Parse(JsonNode.Parse(o.ToJsonString()));   // the server's own rules, on the body as it will be sent
            return spec.ToJson();
        }
        catch (MicroModelException e)
        {
            error = e.Message;
            return null;
        }
        catch (Exception e) when (e is FormatException or InvalidOperationException or System.Text.Json.JsonException)
        {
            error = e.Message;
            return null;
        }
    }

    private static int Int(string text, string what) =>
        int.TryParse(text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : throw new FormatException($"{what} is a whole number ('{text}')");

    private static float Float(string text, string what) =>
        float.TryParse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float v) && float.IsFinite(v)
            ? v : throw new FormatException($"{what} is a number ('{text}')");
}

/// <summary>How Studio's model lists recognise a micromodel's container.</summary>
public static class MicroModelView
{
    /// <summary>"2 → 2, continuous" for a micromodel container (its index.json says so), else null. Throws when the
    /// index says micromodel but its spec cannot be read (the list shows it as not servable, with the reason).</summary>
    public static string? ShapeOf(string dir)
    {
        if (!MicroModelContainer.Is(dir))
        {
            return null;
        }
        var spec = MicroModelContainer.ReadSpec(dir);
        return $"{spec.Features.Count} → {spec.Outputs.Count}, {spec.ToJson()["kind"]?.GetValue<string>()?.Replace('_', ' ')}";
    }
}

/// <summary>One version of a micromodel as the live view lists it.</summary>
public sealed record MicroVersionRow(int Version, string Created, long Steps, string Widths, string Sha, bool Promoted)
{
    public string Label => $"v{Version}{(Promoted ? " (promoted)" : "")} · {Created} · {Steps:N0} steps · {Widths} · {Sha}";
}

/// <summary>
/// What AMQL Studio's micromodel view shows, read from <c>GET /amql/micromodels/{id}</c>; rates come from the
/// difference with the previous reading. UI-free, so tested without a window.
/// </summary>
public sealed record MicroModelStatus
{
    public required string Id { get; init; }
    public string SchemaHash { get; init; } = "";
    public IReadOnlyList<string> Features { get; init; } = [];
    public IReadOnlyList<string> Outputs { get; init; } = [];
    public string Kind { get; init; } = "";
    public string Device { get; init; } = "";
    public string Widths { get; init; } = "";
    public long Ticks { get; init; }
    public long Observed { get; init; }
    public long Buffered { get; init; }
    public long Steps { get; init; }
    public long Predictions { get; init; }
    public double? Loss { get; init; }
    public double? ErrorEma { get; init; }
    public long Growths { get; init; }
    public double? LatencyP50Us { get; init; }
    public double? LatencyP99Us { get; init; }
    public string? LastError { get; init; }
    public int? Promoted { get; init; }
    public IReadOnlyList<MicroVersionRow> Versions { get; init; } = [];
    public DateTime ReadUtc { get; init; }

    /// <summary>Since the previous reading; null on the first.</summary>
    public double? TicksPerSecond { get; init; }
    public double? ObservedPerSecond { get; init; }
    public double? PredictionsPerSecond { get; init; }

    private static long L(JsonNode? n) => n is JsonValue v && v.TryGetValue(out long x) ? x : n is JsonValue d && d.TryGetValue(out double y) ? (long)y : 0;

    private static double? D(JsonNode? n) =>
        n is not JsonValue v ? null : v.TryGetValue(out double x) ? x : v.TryGetValue(out long l) ? l : v.TryGetValue(out float f) ? f : v.TryGetValue(out int i) ? i : null;

    private static IReadOnlyList<string> Strings(JsonNode? n) => (n as JsonArray ?? []).Select(x => x?.GetValue<string>() ?? "").ToList();

    private static string WidthsOf(JsonNode? n) => string.Join("→", (n as JsonArray ?? []).Select(x => L(x).ToString(CultureInfo.InvariantCulture)));

    public static MicroModelStatus From(string id, JsonObject d, MicroModelStatus? previous, DateTime nowUtc)
    {
        var live = d["live"] as JsonObject ?? new JsonObject();
        var latency = live["latency_us"] as JsonObject;
        int? promoted = d["promoted"] is JsonValue p && p.TryGetValue(out int pv) ? pv : null;
        var s = new MicroModelStatus
        {
            Id = id,
            SchemaHash = d["schema_hash"]?.GetValue<string>() ?? "",
            Features = Strings(d["features"]),
            Outputs = Strings(d["outputs"]),
            Kind = d["kind"]?.GetValue<string>() ?? "",
            Device = live["device"]?.GetValue<string>() ?? "",
            Widths = WidthsOf(live["widths"]),
            Ticks = L(live["ticks"]),
            Observed = L(live["observed"]),
            Buffered = L(live["buffered"]),
            Steps = L(live["steps"]),
            Predictions = L(live["predictions"]),
            Loss = D(live["loss"]),
            ErrorEma = D(live["error_ema"]),
            Growths = L(live["growths"]),
            LatencyP50Us = D(latency?["p50"]),
            LatencyP99Us = D(latency?["p99"]),
            LastError = live["last_error"]?.GetValue<string>(),
            Promoted = promoted,
            Versions = (d["versions"] as JsonArray ?? []).OfType<JsonObject>().Select(v => new MicroVersionRow(
                (int)L(v["version"]),
                DateTime.TryParse(v["created"]?.GetValue<string>(), CultureInfo.InvariantCulture, DateTimeStyles.AdjustToUniversal, out var c)
                    ? c.ToLocalTime().ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture) : "",
                L(v["steps"]),
                WidthsOf(v["widths"]),
                (v["sha256"]?.GetValue<string>() ?? "") is { Length: >= 12 } sha ? sha[..12] : "",
                promoted == (int)L(v["version"]))).ToList(),
            ReadUtc = nowUtc,
        };
        if (previous is not null && previous.Id == id && nowUtc > previous.ReadUtc)
        {
            double dt = (nowUtc - previous.ReadUtc).TotalSeconds;
            s = s with
            {
                TicksPerSecond = Math.Max(0, s.Ticks - previous.Ticks) / dt,
                ObservedPerSecond = Math.Max(0, s.Observed - previous.Observed) / dt,
                PredictionsPerSecond = Math.Max(0, s.Predictions - previous.Predictions) / dt,
            };
        }
        return s;
    }

    private static string Rate(double? r) => r is { } x ? x.ToString(x >= 100 ? "N0" : "0.#", CultureInfo.InvariantCulture) + "/s" : "–";

    /// <summary>The shape: "dx, dy → vx, vy · continuous · 2→8→2 on the GPU".</summary>
    public string ShapeLine =>
        $"{string.Join(", ", Features)} → {string.Join(", ", Outputs)} · {Kind.Replace('_', ' ')} · {Widths}" +
        (Device.Length > 0 ? $" on the {Device.ToUpperInvariant()}" : "");

    public string TicksLine => $"{Ticks:N0} ticks ({Rate(TicksPerSecond)}) · {Steps:N0} training steps · {Growths} growth{(Growths == 1 ? "" : "s")}";

    public string DataLine => $"{Observed:N0} observed ({Rate(ObservedPerSecond)}), {Buffered:N0} in the replay buffer · {Predictions:N0} predictions ({Rate(PredictionsPerSecond)})";

    public string LossLine =>
        "loss " + (Loss is { } l ? l.ToString("G4", CultureInfo.InvariantCulture) : "–") +
        " · error (average) " + (ErrorEma is { } e ? e.ToString("G4", CultureInfo.InvariantCulture) : "–");

    public string LatencyLine =>
        LatencyP50Us is { } p50
            ? $"latency per call p50 {p50:0.#} µs · p99 {LatencyP99Us ?? 0:0.#} µs"
            : "latency: no calls yet";

    public string VersionsLine =>
        Versions.Count == 0 ? "no versions yet: snapshot the live model to make one"
            : $"{Versions.Count} version{(Versions.Count == 1 ? "" : "s")}" + (Promoted is { } p ? $", v{p} promoted" : ", none promoted");

    /// <summary>Parses the "try it" box: one value per feature, separated by commas or spaces.</summary>
    public float[]? ParseFeatures(string text, out string? error)
    {
        error = null;
        var parts = text.Split([',', ' ', '\t', ';'], StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length != Features.Count)
        {
            error = $"{Features.Count} value{(Features.Count == 1 ? "" : "s")} please ({string.Join(", ", Features)})";
            return null;
        }
        var x = new float[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!float.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out x[i]) || !float.IsFinite(x[i]))
            {
                error = $"'{parts[i]}' is not a number";
                return null;
            }
        }
        return x;
    }

    /// <summary>Outputs beside their names: "vx 0.21 · vy -0.1".</summary>
    public string OutputsLine(IReadOnlyList<float> y) =>
        string.Join(" · ", y.Select((v, i) => $"{(i < Outputs.Count ? Outputs[i] : $"y{i}")} {v.ToString("G5", CultureInfo.InvariantCulture)}"));
}
