using System.Security.Cryptography;
using System.Text.Json;
using Amql.Inference;
using Amql.Safetensors;

namespace Amql.Cli;

/// <summary>
/// Reads a "looped-qwen4-exp-v1" checkpoint (the bridge tensors of a recurrent Qwen4: a safetensors file and the JSON
/// beside it) as a <see cref="LoopAdapter"/>. This is the only code that knows that layout. What it describes that the
/// adapter's arithmetic does not have is refused by name.
/// </summary>
public static class LoopedCheckpointImport
{
    private const string Format = "looped-qwen4-exp-v1";

    /// <summary><paramref name="source"/>: the checkpoint's safetensors file, or a folder with one.</summary>
    public static LoopAdapter Read(string source, string? name = null)
    {
        if (Directory.Exists(source))
        {
            var files = Directory.GetFiles(source, "*.safetensors").Where(f => File.Exists(Path.ChangeExtension(f, ".json"))).ToList();
            source = files.Count == 1 ? files[0] : throw new CliException(
                $"'{source}' has {files.Count} safetensors files with a JSON beside them: name the one to read");
        }
        string manifest = Path.ChangeExtension(source, ".json");
        if (!File.Exists(source) || !File.Exists(manifest))
        {
            throw new CliException($"a looped checkpoint is a safetensors file and its JSON: '{source}', '{manifest}'");
        }
        using var doc = JsonDocument.Parse(File.ReadAllText(manifest));
        var root = doc.RootElement;
        string format = root.TryGetProperty("format", out var f) ? f.GetString() ?? "" : "";
        if (format != Format || !root.TryGetProperty("loop_config", out var config))
        {
            throw new CliException($"'{manifest}' is of format '{format}', not {Format}");
        }
        if (root.TryGetProperty("sha256", out var sha) && sha.GetString() is { Length: > 0 } wanted)
        {
            using var bytes = File.OpenRead(source);
            string got = Convert.ToHexStringLower(SHA256.HashData(bytes));
            if (got != wanted.ToLowerInvariant())
            {
                throw new CliException($"'{source}' is not the file its JSON describes (SHA-256 {got}, not {wanted})");
            }
        }
        int Int(string key, int? fallback = null) => config.TryGetProperty(key, out var v) ? v.GetInt32()
            : fallback ?? throw new CliException($"'{manifest}' does not say {key}");
        // The defaults are the format's own, for a key an older file leaves out.
        string Text(string key, string fallback) => config.TryGetProperty(key, out var v) ? v.GetString() ?? fallback : fallback;
        bool Flag(string key, bool fallback) => config.TryGetProperty(key, out var v) ? v.GetBoolean() : fallback;
        void Refuse(bool when, string what)
        {
            if (when)
            {
                throw new CliException($"the looped checkpoint uses {what}, which is not supported");
            }
        }
        Refuse(Text("s_hat_mode", "rms_match") != "rms_match", $"s_hat_mode '{Text("s_hat_mode", "rms_match")}'");
        Refuse(Text("mixer_source", "layer_tap") != "core_exit", $"mixer_source '{Text("mixer_source", "layer_tap")}'");
        Refuse(!Flag("delta_rms_match", false), "delta_rms_match false (an injection not scaled to the residual)");
        double omega = config.TryGetProperty("loop_cd_omega", out var o) ? o.GetDouble() : 0.15;
        Refuse(omega != 0, FormattableString.Invariant($"loop_cd_omega {omega} (contrast between the passes' logits)"));
        foreach (string lora in new[] { "lora_rank", "coda_lora_rank", "gate_lora_rank", "coda_gate_lora_rank" })
        {
            Refuse(Int(lora, 0) != 0, $"{lora} {Int(lora, 0)} (LoRA beside the bridge)");
        }

        int streams = Int("hc_count"), hidden = Int("hidden_size"), width = streams * hidden;
        int slots = Flag("per_pass_conditioning", true) ? Int("max_passes") - 1 : 0;
        int entryRank = Math.Min(Int("entry_rank"), width), mixerRank = Math.Min(Int("mixer_rank"), width);
        using var file = SafetensorsFile.Open(source);
        var read = new HashSet<string>(StringComparer.Ordinal);
        float[] Tensor(string key, long count)
        {
            if (!file.Contains(key))
            {
                throw new CliException($"the looped checkpoint has no tensor {key}");
            }
            read.Add(key);
            var values = file.DecodeF32(key);
            return values.LongLength == count ? values
                : throw new CliException($"{key} holds {values.LongLength} values, not {count}");
        }
        float[] Norm(string key)
        {
            var w = Tensor(key, width);   // stored about zero: the scale is 1 + w
            return Array.ConvertAll(w, v => 1f + v);
        }
        LoopGate Gate(string prefix, string gate, string pass, string rem) => new(Tensor(prefix + gate, width),
            slots > 0 ? Tensor(prefix + pass, (long)slots * width) : null, slots > 0 ? Tensor(prefix + rem, (long)slots * width) : null);
        const string Entry = "workspace_entry.";
        var mixers = new Dictionary<int, LoopMixer>();
        foreach (int layer in config.GetProperty("mixer_layers").EnumerateArray().Select(v => v.GetInt32()))
        {
            string at = $"cross_pass_mixers.{layer}.";
            mixers[layer] = new LoopMixer(Norm(at + "norm.weight"),
                new LoopLowRank(Tensor(at + "mix_a", (long)mixerRank * width), Tensor(at + "mix_b", (long)width * mixerRank), mixerRank, width),
                Gate(at, "gamma", "gamma_pass", "gamma_rem"), Gate(at, "delta_kappa", "dkappa_pass", "dkappa_rem"));
        }
        var adapter = new LoopAdapter
        {
            Name = name ?? "loop", Source = Path.GetFileName(source), Start = Int("core_start"), End = Int("core_end"),
            Streams = streams, Hidden = hidden, Eps = 1e-6f, DefaultPasses = Int("num_passes"), TrainedPasses = Int("max_trained_passes"), Slots = slots,
            PreviousNorm = Norm(Entry + "norm_s.weight"), AnchorNorm = Norm(Entry + "norm_a.weight"),
            Entry = new LoopLowRank(Tensor(Entry + "entry_a", 2L * entryRank * width), Tensor(Entry + "entry_b", (long)width * entryRank), entryRank, 2 * width),
            Carry = Gate(Entry, "g_state_base", "g_state_pass", "g_state_rem"), Inject = Gate(Entry, "g_mix_base", "g_mix_pass", "g_mix_rem"),
            Mixers = mixers,
        };
        var unread = file.TensorNames.Where(t => !read.Contains(t)).Order(StringComparer.Ordinal).ToList();
        Refuse(unread.Count > 0, $"tensors this format does not name ({string.Join(", ", unread.Take(4))}{(unread.Count > 4 ? ", …" : "")})");
        return adapter;
    }
}
