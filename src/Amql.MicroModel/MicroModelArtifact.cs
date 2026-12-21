using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel;

/// <summary>
/// The portable artifact of one micromodel version: everything needed to run it, nothing about how it
/// was trained. Its SHA-256 is its content address (the descriptor's <c>ArtifactSha256</c>).
/// </summary>
/// <remarks>
/// <para>Layout (little-endian):</para>
/// <code>
/// 0      "AMQM"                 magic
/// 4      u16 format (1)         readers refuse a newer format
/// 6      u16 flags (0)
/// 8      u32 H                  header length
/// 12     H bytes                header: UTF-8 JSON, written in a fixed key order
/// 12+H   zero padding to a multiple of 4
///        u32 N                  parameter count (0 for a RuleTable)
///        N × f32                the network's parameters (MlpNetwork layout)
/// </code>
/// <para>Writing is deterministic: the same model gives the same bytes, so the same SHA-256.</para>
/// </remarks>
public sealed class MicroModelArtifact
{
    public const int FormatVersion = 1;
    private static ReadOnlySpan<byte> Magic => "AMQM"u8;

    public MicroModelArtifact(MicroModelDescriptor descriptor, IReadOnlyList<string> featureNames, IReadOnlyList<string> outputNames,
        MlpNetwork? network, IReadOnlyList<KeyValuePair<string, RuleTable.RuleEntry>>? rules)
    {
        Descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));
        FeatureNames = featureNames ?? throw new ArgumentNullException(nameof(featureNames));
        OutputNames = outputNames ?? throw new ArgumentNullException(nameof(outputNames));
        if (featureNames.Count != descriptor.InputDimension)
        {
            throw new ArgumentException("One feature name per input.", nameof(featureNames));
        }
        if (outputNames.Count != descriptor.OutputDimension)
        {
            throw new ArgumentException("One output name per output.", nameof(outputNames));
        }
        switch (descriptor.Runtime)
        {
            case MicroModelRuntime.AdaptiveMlp when network is null:
                throw new ArgumentException("An AdaptiveMlp artifact needs its network.", nameof(network));
            case MicroModelRuntime.AdaptiveMlp when network.InputCount != descriptor.InputDimension || network.OutputCount != descriptor.OutputDimension:
                throw new ArgumentException("The network's shape differs from the descriptor's.", nameof(network));
            case MicroModelRuntime.RuleTable when rules is null || rules.Count == 0:
                throw new ArgumentException("A RuleTable artifact needs its rules.", nameof(rules));
        }
        Network = network;
        Rules = rules;
    }

    /// <summary>The descriptor (its artifact fields are not part of the artifact).</summary>
    public MicroModelDescriptor Descriptor { get; }
    public IReadOnlyList<string> FeatureNames { get; }
    public IReadOnlyList<string> OutputNames { get; }
    public MlpNetwork? Network { get; }
    public IReadOnlyList<KeyValuePair<string, RuleTable.RuleEntry>>? Rules { get; }

    /// <summary>The model this artifact runs as, under <paramref name="descriptor"/> (which carries the content address).</summary>
    public IMicroModel Materialize(MicroModelDescriptor? descriptor = null)
    {
        var d = descriptor ?? Descriptor;
        return d.Runtime switch
        {
            MicroModelRuntime.AdaptiveMlp => new AdaptiveMlp(d, Network!),
            MicroModelRuntime.RuleTable => new RuleTable(d with { ArtifactUri = null }, Rules!.Select(r => (r.Key, r.Value)).ToArray()),
            _ => throw new NotSupportedException($"No runtime {d.Runtime}."),
        };
    }

    public byte[] Write()
    {
        var header = WriteHeader();
        int pad = (4 - (header.Length % 4)) % 4;
        int n = Network?.ParameterCount ?? 0;
        var bytes = new byte[12 + header.Length + pad + 4 + 4 * n];
        Magic.CopyTo(bytes);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(4), FormatVersion);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(6), 0);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(8), (uint)header.Length);
        header.CopyTo(bytes.AsSpan(12));
        int at = 12 + header.Length + pad;
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(at), (uint)n);
        at += 4;
        if (Network is { } net)
        {
            var p = net.Parameters;
            for (int i = 0; i < n; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(at + 4 * i), p[i]);
            }
        }
        return bytes;
    }

    /// <summary>Reads an artifact; throws <see cref="InvalidDataException"/> on anything malformed.</summary>
    public static MicroModelArtifact Read(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 16 || !bytes[..4].SequenceEqual(Magic))
        {
            throw new InvalidDataException("Not a micromodel artifact.");
        }
        int format = BinaryPrimitives.ReadUInt16LittleEndian(bytes[4..]);
        if (format != FormatVersion)
        {
            throw new InvalidDataException($"Artifact format {format}; this build reads {FormatVersion}.");
        }
        long h = BinaryPrimitives.ReadUInt32LittleEndian(bytes[8..]);
        if (h > bytes.Length - 16)
        {
            throw new InvalidDataException("Truncated artifact header.");
        }
        var root = JsonDocument.Parse(bytes.Slice(12, (int)h).ToArray()).RootElement;
        int at = 12 + (int)h;
        at += (4 - (at % 4)) % 4;
        if (at + 4 > bytes.Length)
        {
            throw new InvalidDataException("Truncated artifact.");
        }
        long n = BinaryPrimitives.ReadUInt32LittleEndian(bytes[at..]);
        at += 4;
        if (n * 4 != bytes.Length - at)
        {
            throw new InvalidDataException("The artifact's parameter count does not match its length.");
        }

        var runtime = ParseRuntime(Str(root, "runtime"));
        var featureNames = root.GetProperty("feature_names").EnumerateArray().Select(e => e.GetString()!).ToArray();
        var outputNames = root.GetProperty("output_names").EnumerateArray().Select(e => e.GetString()!).ToArray();
        var descriptor = new MicroModelDescriptor(
            ModelKey: Str(root, "model_key"),
            Version: root.GetProperty("version").GetInt32(),
            Runtime: runtime,
            FeatureSchemaId: Str(root, "feature_schema_id"),
            FeatureSchemaHash: Str(root, "feature_schema_hash"),
            InputDimension: featureNames.Length,
            OutputDimension: outputNames.Length,
            OutputKind: ParseKind(Str(root, "output_kind")),
            ArtifactUri: null,
            ArtifactSha256: null,
            ArtifactBytes: 0,
            MaxStalenessHours: root.GetProperty("max_staleness_hours").GetInt32(),
            DecisionThreshold: root.GetProperty("decision_threshold").ValueKind == JsonValueKind.Number
                ? root.GetProperty("decision_threshold").GetDouble() : null);

        MlpNetwork? network = null;
        List<KeyValuePair<string, RuleTable.RuleEntry>>? rules = null;
        if (runtime == MicroModelRuntime.AdaptiveMlp)
        {
            var widths = root.GetProperty("widths").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var acts = root.GetProperty("activations").EnumerateArray().Select(e => ParseActivation(e.GetString()!)).ToArray();
            var p = new float[n];
            for (int i = 0; i < n; i++)
            {
                p[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes[(at + 4 * i)..]);
            }
            network = new MlpNetwork(widths, acts, p);
        }
        else
        {
            rules = [];
            foreach (var r in root.GetProperty("rules").EnumerateArray())
            {
                rules.Add(new(Str(r, "hash"), new RuleTable.RuleEntry(
                    r.GetProperty("score").GetSingle(),
                    FloatsOrNull(r, "scores"),
                    r.GetProperty("decision_threshold").ValueKind == JsonValueKind.Number ? r.GetProperty("decision_threshold").GetDouble() : null,
                    FloatsOrNull(r, "thresholds"))));
            }
        }
        return new MicroModelArtifact(descriptor, featureNames, outputNames, network, rules);
    }

    private byte[] WriteHeader()
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            var d = Descriptor;
            w.WriteStartObject();
            w.WriteNumber("format", FormatVersion);
            w.WriteString("model_key", d.ModelKey);
            w.WriteNumber("version", d.Version);
            w.WriteString("runtime", RuntimeName(d.Runtime));
            w.WriteString("feature_schema_id", d.FeatureSchemaId);
            w.WriteString("feature_schema_hash", d.FeatureSchemaHash);
            WriteStrings(w, "feature_names", FeatureNames);
            WriteStrings(w, "output_names", OutputNames);
            w.WriteString("output_kind", KindName(d.OutputKind));
            if (d.DecisionThreshold is { } t)
            {
                w.WriteNumber("decision_threshold", t);
            }
            else
            {
                w.WriteNull("decision_threshold");
            }
            w.WriteNumber("max_staleness_hours", d.MaxStalenessHours);
            if (Network is { } net)
            {
                w.WriteStartArray("widths");
                foreach (int x in net.Widths)
                {
                    w.WriteNumberValue(x);
                }
                w.WriteEndArray();
                WriteStrings(w, "activations", net.Activations.Select(ActivationName).ToArray());
            }
            if (Rules is { } rules)
            {
                w.WriteStartArray("rules");
                foreach (var (hash, e) in rules.OrderBy(r => r.Key, StringComparer.Ordinal))
                {
                    w.WriteStartObject();
                    w.WriteString("hash", hash);
                    w.WriteNumber("score", e.Score);
                    WriteFloats(w, "scores", e.Scores);
                    if (e.DecisionThreshold is { } dt)
                    {
                        w.WriteNumber("decision_threshold", dt);
                    }
                    else
                    {
                        w.WriteNull("decision_threshold");
                    }
                    WriteFloats(w, "thresholds", e.Thresholds);
                    w.WriteEndObject();
                }
                w.WriteEndArray();
            }
            w.WriteEndObject();
        }
        return ms.ToArray();
    }

    private static void WriteStrings(Utf8JsonWriter w, string name, IReadOnlyList<string> values)
    {
        w.WriteStartArray(name);
        foreach (var v in values)
        {
            w.WriteStringValue(v);
        }
        w.WriteEndArray();
    }

    private static void WriteFloats(Utf8JsonWriter w, string name, float[]? values)
    {
        if (values is null)
        {
            w.WriteNull(name);
            return;
        }
        w.WriteStartArray(name);
        foreach (var v in values)
        {
            w.WriteNumberValue(v);
        }
        w.WriteEndArray();
    }

    private static float[]? FloatsOrNull(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Array ? v.EnumerateArray().Select(x => x.GetSingle()).ToArray() : null;

    private static string Str(JsonElement e, string name) =>
        e.GetProperty(name).GetString() ?? throw new InvalidDataException($"'{name}' is missing.");

    public static string RuntimeName(MicroModelRuntime r) => r switch
    {
        MicroModelRuntime.RuleTable => "rule_table",
        MicroModelRuntime.AdaptiveMlp => "adaptive_mlp",
        _ => throw new ArgumentOutOfRangeException(nameof(r)),
    };

    public static MicroModelRuntime ParseRuntime(string s) => s switch
    {
        "rule_table" => MicroModelRuntime.RuleTable,
        "adaptive_mlp" => MicroModelRuntime.AdaptiveMlp,
        _ => throw new InvalidDataException($"Unknown runtime '{s}' (rule_table or adaptive_mlp)."),
    };

    public static string KindName(MicroModelOutputKind k) => k switch
    {
        MicroModelOutputKind.BinaryGate => "binary_gate",
        MicroModelOutputKind.Scores => "scores",
        MicroModelOutputKind.Continuous => "continuous",
        _ => throw new ArgumentOutOfRangeException(nameof(k)),
    };

    public static MicroModelOutputKind ParseKind(string s) => s switch
    {
        "binary_gate" => MicroModelOutputKind.BinaryGate,
        "scores" => MicroModelOutputKind.Scores,
        "continuous" => MicroModelOutputKind.Continuous,
        _ => throw new InvalidDataException($"Unknown output kind '{s}' (binary_gate, scores or continuous)."),
    };

    public static string ActivationName(Activation a) => a switch
    {
        Activation.Linear => "linear",
        Activation.Relu => "relu",
        Activation.Tanh => "tanh",
        Activation.Sigmoid => "sigmoid",
        _ => throw new ArgumentOutOfRangeException(nameof(a)),
    };

    public static Activation ParseActivation(string s) => s switch
    {
        "linear" => Activation.Linear,
        "relu" => Activation.Relu,
        "tanh" => Activation.Tanh,
        "sigmoid" => Activation.Sigmoid,
        _ => throw new InvalidDataException($"Unknown activation '{s}' (linear, relu, tanh or sigmoid)."),
    };
}

/// <summary>Materialises models from <see cref="MicroModelArtifact"/> bytes, refusing an artifact that is not the descriptor's.</summary>
public sealed class ArtifactMaterializer : IMicroModelMaterializer
{
    public IMicroModel Materialize(MicroModelDescriptor descriptor, byte[]? artifactBytes)
    {
        if (artifactBytes is null)
        {
            throw new InvalidDataException("This model has no artifact.");
        }
        var artifact = MicroModelArtifact.Read(artifactBytes);
        var a = artifact.Descriptor;
        if (a.ModelKey != descriptor.ModelKey || a.Runtime != descriptor.Runtime ||
            a.FeatureSchemaHash != descriptor.FeatureSchemaHash ||
            a.InputDimension != descriptor.InputDimension || a.OutputDimension != descriptor.OutputDimension)
        {
            throw new InvalidDataException("The artifact is not the descriptor's model.");
        }
        return artifact.Materialize(descriptor);
    }
}
