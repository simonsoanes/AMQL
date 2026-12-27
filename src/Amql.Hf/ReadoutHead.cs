using System.Text.Json;

namespace Amql.Hf;

/// <summary>
/// A decision readout beside a decoder checkpoint: <c>decision_config.json</c>, and
/// <c>readout.safetensors</c> holding <c>weight</c> [answers x hidden]. The last position's
/// final-normed state times it scores the answers (one row a code), in place of the
/// vocabulary head. The config also says whether the softmax layers attend both ways:
/// run causally, the same weights give a different and wrong distribution, so an
/// attention mode, pooling or format this build has not judged is refused.
/// </summary>
public sealed record ReadoutHead(int Rows, bool Bidirectional, double Temperature)
{
    public const string ConfigFile = "decision_config.json";
    public const string WeightFile = "readout.safetensors";

    /// <summary>The tensor's name in <see cref="WeightFile"/>, which the inventory reads beside the shards.</summary>
    public const string Weight = "weight";

    public static ReadoutHead? Judge(HfInventory inventory, int hidden)
    {
        string path = Path.Combine(inventory.Root, ConfigFile);
        if (!File.Exists(path) || !File.Exists(Path.Combine(inventory.Root, WeightFile)))
        {
            return null;
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var json = doc.RootElement;
        string Text(string name) => json.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
        if (!json.TryGetProperty("format_version", out var version) || version.ValueKind != JsonValueKind.Number || version.GetInt32() != 1 ||
            !Text("format_id").EndsWith("code-readout-v1", StringComparison.Ordinal))
        {
            throw new ModelConfigException($"{ConfigFile}: readout format '{Text("format_id")}' is not one this build has judged");
        }
        if (Text("pooling") != "last")
        {
            throw new ModelConfigException($"{ConfigFile}: pooling '{Text("pooling")}': only the last position is read");
        }
        bool both = Text("attention_mode") switch
        {
            "causal" => false,
            "noncausal_full_attention" => true,
            var mode => throw new ModelConfigException($"{ConfigFile}: attention mode '{mode}' is not served"),
        };
        double temperature = json.TryGetProperty("temperature", out var t) ? t.GetDouble() : 1.0;
        int codes = json.TryGetProperty("codes", out var c) && c.ValueKind == JsonValueKind.Array ? c.GetArrayLength() : 0;
        if (!inventory.TryGet(Weight, out var info) || info.Shape is not [var rows, var width] || rows != codes || width != hidden || !(temperature > 0))
        {
            throw new ModelConfigException($"{WeightFile} does not hold '{Weight}' [{codes} codes x {hidden}] for {ConfigFile}");
        }
        return new ReadoutHead(codes, both, temperature);
    }
}
