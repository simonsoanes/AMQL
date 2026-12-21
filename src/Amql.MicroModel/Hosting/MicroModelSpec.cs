using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Hosting;

/// <summary>An error a caller can act on, with an HTTP status and a stable code.</summary>
public sealed class MicroModelException(int status, string code, string message) : Exception(message)
{
    public int Status { get; } = status;
    public string Code { get; } = code;
}

/// <summary>
/// What a new (empty) live micromodel is: its feature names (the schema), its outputs, its network and
/// how it learns. The JSON form is the body of <c>POST /amql/micromodels</c>; only <c>key</c> and
/// <c>features</c> are required.
/// </summary>
public sealed record MicroModelSpec
{
    public required string Key { get; init; }
    public required IReadOnlyList<string> Features { get; init; }

    /// <summary>The schema's id (default <c>{key}.v1</c>).</summary>
    public string? SchemaId { get; init; }

    /// <summary>Output names (default one, <c>y</c>; or <c>y0…</c> when only a count is given).</summary>
    public IReadOnlyList<string> Outputs { get; init; } = ["y"];

    public MicroModelOutputKind Kind { get; init; } = MicroModelOutputKind.Continuous;

    /// <summary>Hidden layer widths (default one layer of 32).</summary>
    public IReadOnlyList<int> Hidden { get; init; } = [32];

    public Activation HiddenActivation { get; init; } = Activation.Relu;

    /// <summary>Default: sigmoid for a binary gate, linear otherwise.</summary>
    public Activation? OutputActivation { get; init; }

    public double DecisionThreshold { get; init; } = 0.5;

    /// <summary>How old (hours) a client's cached copy of a promoted version may be before it must fetch the
    /// manifest again; 0: no limit. Published in the manifest.</summary>
    public int MaxStalenessHours { get; init; }

    /// <summary>The most bytes a model's replay ring may take (on the CPU or the GPU).</summary>
    public const long MaxReplayBytes = 1L << 30;

    public LearnerOptions Learning { get; init; } = new();

    public MicroDevice Device { get; init; } = MicroDevice.Auto;

    public Activation OutputActivationOrDefault => OutputActivation ?? (Kind == MicroModelOutputKind.BinaryGate ? Activation.Sigmoid : Activation.Linear);

    public FeatureSchema Schema => new(SchemaId ?? $"{Key}.v1", Features.Count, Features);

    /// <summary>Throws <see cref="MicroModelException"/> (400) when anything is out of range.</summary>
    public void Validate()
    {
        static MicroModelException Bad(string m) => new(400, "invalid_micromodel", m);
        if (!IsValidKey(Key))
        {
            throw Bad(KeyRule);
        }
        if (Features.Count is < 1 or > MlpNetwork.MaxLayerWidth)
        {
            throw Bad($"'features' names 1 to {MlpNetwork.MaxLayerWidth} inputs");
        }
        if (Outputs.Count is < 1 or > MlpNetwork.MaxLayerWidth)
        {
            throw Bad($"'outputs' names 1 to {MlpNetwork.MaxLayerWidth} outputs");
        }
        if (Features.Distinct(StringComparer.Ordinal).Count() != Features.Count || Features.Any(string.IsNullOrWhiteSpace))
        {
            throw Bad("feature names are distinct and not empty");
        }
        if (Kind == MicroModelOutputKind.BinaryGate && Outputs.Count != 1)
        {
            throw Bad("a binary_gate has one output");
        }
        if (Hidden.Count > MlpNetwork.MaxLayers - 1 || Hidden.Any(h => h is < 1 or > MlpNetwork.MaxLayerWidth))
        {
            throw Bad($"'hidden' is at most {MlpNetwork.MaxLayers - 1} layers of 1 to {MlpNetwork.MaxLayerWidth}");
        }
        if (!double.IsFinite(DecisionThreshold) || DecisionThreshold is < 0 or > 1)
        {
            throw Bad("'decision_threshold' is from 0 to 1");
        }
        if (MaxStalenessHours < 0)
        {
            throw Bad("'max_staleness_hours' is 0 (no limit) or more");
        }
        try
        {
            Learning.Validate();
        }
        catch (ArgumentException e)
        {
            throw Bad(e.Message);
        }
        if (4L * Learning.ReplayCapacity * (Features.Count + Outputs.Count + 1) > MaxReplayBytes)
        {
            throw Bad($"the replay ring (replay_capacity x (features + outputs + 1) floats) is at most {MaxReplayBytes >> 20} MB");
        }
    }

    public const string KeyRule = "a micromodel's key (its model id and folder name) is 1-128 characters of a-z, A-Z, 0-9, '.', '_' and '-', " +
                                  "starting with a letter or digit, not ending with '.', not a device name (con, nul, com1...) and not 'manifest' or 'stream'";

    private static readonly HashSet<string> Reserved = new(StringComparer.OrdinalIgnoreCase)
    {
        "con", "prn", "aux", "nul", "clock$", "conin$", "conout$",
        "com0", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
        "lpt0", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
        // the routes beside /amql/micromodels/{key}
        "manifest", "stream",
    };

    /// <summary>A key that is safe as a folder name on every OS and as a URL segment beside the fixed routes.</summary>
    public static bool IsValidKey(string? key) =>
        key is { Length: >= 1 and <= 128 } && char.IsAsciiLetterOrDigit(key[0]) && key[^1] != '.' &&
        key.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-') &&
        !Reserved.Contains(key) && !Reserved.Contains(key.Split('.')[0]);

    public MlpNetwork NewNetwork() =>
        MlpNetwork.CreateRandom(Features.Count, Hidden.ToArray(), Outputs.Count, HiddenActivation, OutputActivationOrDefault, Learning.Seed);

    // ── JSON ────────────────────────────────────────────────────────────────────────────────────

    public static MicroModelSpec Parse(JsonNode? body)
    {
        if (body is not JsonObject o)
        {
            throw new MicroModelException(400, "invalid_micromodel", "the body is a JSON object");
        }
        try
        {
            string key = Str(o, "key") ?? throw new MicroModelException(400, "invalid_micromodel", "'key' is required");
            var features = Strings(o, "features") ?? throw new MicroModelException(400, "invalid_micromodel", "'features' (an array of names) is required");
            var outputs = Strings(o, "outputs");
            if (outputs is null && o["output_count"] is { } oc)
            {
                int n = oc.GetValue<int>();
                outputs = Enumerable.Range(0, Math.Clamp(n, 0, MlpNetwork.MaxLayerWidth + 1)).Select(i => $"y{i}").ToArray();
            }
            var spec = new MicroModelSpec
            {
                Key = key,
                Features = features,
                SchemaId = Str(o, "schema_id"),
                Outputs = outputs ?? ["y"],
                Kind = Str(o, "kind") is { } k ? MicroModelArtifact.ParseKind(k) : MicroModelOutputKind.Continuous,
                Hidden = o["hidden"] is JsonArray h ? h.Select(x => x!.GetValue<int>()).ToArray() : [32],
                HiddenActivation = Str(o, "hidden_activation") is { } ha ? MicroModelArtifact.ParseActivation(ha) : Activation.Relu,
                OutputActivation = Str(o, "output_activation") is { } oa ? MicroModelArtifact.ParseActivation(oa) : null,
                DecisionThreshold = o["decision_threshold"]?.GetValue<double>() ?? 0.5,
                MaxStalenessHours = o["max_staleness_hours"]?.GetValue<int>() ?? 0,
                Device = Str(o, "device") switch
                {
                    null or "auto" => MicroDevice.Auto,
                    "cpu" => MicroDevice.Cpu,
                    "gpu" => MicroDevice.Gpu,
                    var d => throw new MicroModelException(400, "invalid_micromodel", $"'device' is auto, cpu or gpu, not '{d}'"),
                },
                Learning = ParseLearning(o["learning"] as JsonObject),
            };
            spec.Validate();
            return spec;
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException or InvalidDataException or JsonException)
        {
            throw new MicroModelException(400, "invalid_micromodel", e.Message);
        }
    }

    private static LearnerOptions ParseLearning(JsonObject? l)
    {
        var d = new LearnerOptions();
        if (l is null)
        {
            return d;
        }
        GrowthOptions? growth = null;
        if (l["growth"] is JsonObject g)
        {
            var gd = new GrowthOptions();
            growth = new GrowthOptions
            {
                HighErrorThreshold = g["high_error"]?.GetValue<double>() ?? gd.HighErrorThreshold,
                MediumErrorThreshold = g["medium_error"]?.GetValue<double>() ?? gd.MediumErrorThreshold,
                MaxHiddenLayers = g["max_hidden_layers"]?.GetValue<int>() ?? gd.MaxHiddenLayers,
                NeuronsPerNewLayer = g["neurons"]?.GetValue<int>() ?? gd.NeuronsPerNewLayer,
                CheckEvery = g["check_every"]?.GetValue<int>() ?? gd.CheckEvery,
                MinStepsBetween = g["min_steps_between"]?.GetValue<int>() ?? gd.MinStepsBetween,
                Mode = Str(g, "mode") switch
                {
                    null or "preserve" => GrowthMode.Preserve,
                    "reinitialise" or "reinitialize" => GrowthMode.Reinitialise,
                    var m => throw new FormatException($"growth mode is preserve or reinitialise, not '{m}'"),
                },
            };
        }
        return new LearnerOptions
        {
            Optimizer = Str(l, "optimizer") switch
            {
                null or "adam" => Optimizer.Adam,
                "sgd" => Optimizer.Sgd,
                var s => throw new FormatException($"optimizer is adam or sgd, not '{s}'"),
            },
            LearningRate = l["learning_rate"]?.GetValue<float>() ?? d.LearningRate,
            Beta1 = l["beta1"]?.GetValue<float>() ?? d.Beta1,
            Beta2 = l["beta2"]?.GetValue<float>() ?? d.Beta2,
            Epsilon = l["epsilon"]?.GetValue<float>() ?? d.Epsilon,
            BatchSize = l["batch_size"]?.GetValue<int>() ?? d.BatchSize,
            ReplayCapacity = l["replay_capacity"]?.GetValue<int>() ?? d.ReplayCapacity,
            StepsPerTick = l["steps_per_tick"]?.GetValue<int>() ?? d.StepsPerTick,
            Seed = l["seed"]?.GetValue<ulong>() ?? d.Seed,
            ErrorEmaDecay = l["error_ema_decay"]?.GetValue<float>() ?? d.ErrorEmaDecay,
            RewardTemperature = l["reward_temperature"]?.GetValue<float>() ?? d.RewardTemperature,
            MaxRewardWeight = l["max_reward_weight"]?.GetValue<float>() ?? d.MaxRewardWeight,
            Growth = growth,
        };
    }

    public JsonObject ToJson()
    {
        var l = Learning;
        var o = new JsonObject
        {
            ["key"] = Key,
            ["schema_id"] = Schema.SchemaId,
            ["features"] = new JsonArray(Features.Select(f => (JsonNode?)f).ToArray()),
            ["outputs"] = new JsonArray(Outputs.Select(f => (JsonNode?)f).ToArray()),
            ["kind"] = MicroModelArtifact.KindName(Kind),
            ["hidden"] = new JsonArray(Hidden.Select(h => (JsonNode?)h).ToArray()),
            ["hidden_activation"] = MicroModelArtifact.ActivationName(HiddenActivation),
            ["output_activation"] = MicroModelArtifact.ActivationName(OutputActivationOrDefault),
            ["decision_threshold"] = DecisionThreshold,
            ["max_staleness_hours"] = MaxStalenessHours,
            ["device"] = Device.ToString().ToLowerInvariant(),
            ["learning"] = new JsonObject
            {
                ["optimizer"] = l.Optimizer == Optimizer.Adam ? "adam" : "sgd",
                ["learning_rate"] = l.LearningRate,
                ["beta1"] = l.Beta1,
                ["beta2"] = l.Beta2,
                ["epsilon"] = l.Epsilon,
                ["batch_size"] = l.BatchSize,
                ["replay_capacity"] = l.ReplayCapacity,
                ["steps_per_tick"] = l.StepsPerTick,
                ["seed"] = l.Seed,
                ["error_ema_decay"] = l.ErrorEmaDecay,
                ["reward_temperature"] = l.RewardTemperature,
                ["max_reward_weight"] = l.MaxRewardWeight,
            },
        };
        if (l.Growth is { } g)
        {
            o["learning"]!["growth"] = new JsonObject
            {
                ["high_error"] = g.HighErrorThreshold,
                ["medium_error"] = g.MediumErrorThreshold,
                ["max_hidden_layers"] = g.MaxHiddenLayers,
                ["neurons"] = g.NeuronsPerNewLayer,
                ["check_every"] = g.CheckEvery,
                ["min_steps_between"] = g.MinStepsBetween,
                ["mode"] = g.Mode == GrowthMode.Preserve ? "preserve" : "reinitialise",
            };
        }
        return o;
    }

    private static string? Str(JsonObject o, string name) => o[name] is JsonValue v ? v.GetValue<string>() : null;

    private static string[]? Strings(JsonObject o, string name) =>
        o[name] is JsonArray a ? a.Select(x => x?.GetValue<string>() ?? throw new FormatException($"'{name}' holds strings")).ToArray() : null;
}
