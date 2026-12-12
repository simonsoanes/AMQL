using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>One PEFT module matched to the stored weight it updates.</summary>
public sealed record PeftTargetMatch(string Module, string ObjectId, string TensorName, long Rows, long Cols, int Rank, double Scale);

/// <summary>What <see cref="PeftLora.Convert"/> wrote.</summary>
public sealed record PeftConversion(string OutDir, IReadOnlyList<PeftTargetMatch> Targets);

/// <summary>
/// Reads a Hugging Face PEFT LoRA folder (<c>adapter_config.json</c> with <c>"peft_type": "LORA"</c> and
/// <c>adapter_model.safetensors</c> of <c>…lora_A.weight</c> / <c>…lora_B.weight</c> pairs) and writes it as an
/// <c>amql-lora-v1</c> adapter for one container. Each module is matched to the container tensor whose name is
/// the longest dotted suffix of the module's weight name (<c>model.layers.3.self_attn.q_proj.weight</c> →
/// <c>3.self_attn.q_proj.weight</c>) and whose shape is B's rows × A's columns; a module that matches none, or
/// more than one equally well, is refused, so nothing is guessed. The scale is PEFT's: <c>lora_alpha / r</c>,
/// or <c>lora_alpha / √r</c> with <c>use_rslora</c>, with <c>rank_pattern</c> / <c>alpha_pattern</c> honoured.
/// Refused: DoRA, embedding and convolution LoRAs, <c>fan_in_fan_out</c>, and <c>modules_to_save</c> or bias
/// tensors (none of them is a low-rank update of a stored matrix).
/// </summary>
public static class PeftLora
{
    public const string Format = "amql-lora-v1";

    private static readonly Regex PairKey = new(@"^(?:base_model\.model\.)?(?<module>.+)\.lora_(?<ab>[AB])(?:\.[^.]+)?\.weight$", RegexOptions.CultureInvariant);

    /// <summary>Whether <paramref name="dir"/> holds a PEFT LoRA (rather than an amql-lora-v1 one).</summary>
    public static bool IsPeft(string dir)
    {
        string config = Path.Combine(dir, LoraAdapter.ConfigFile);
        if (!File.Exists(config))
        {
            return false;
        }
        try
        {
            var o = JsonNode.Parse(File.ReadAllText(config)) as JsonObject;
            return o is not null && o["targets"] is null && o["peft_type"] is not null;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    /// <summary>Writes the PEFT LoRA in <paramref name="peftDir"/> as an amql-lora-v1 adapter in
    /// <paramref name="outDir"/> (which may be the same folder: its two files are replaced), for the weights in
    /// <paramref name="store"/>.</summary>
    public static PeftConversion Convert(string peftDir, string outDir, OperandStore store, string? model = null)
    {
        string configPath = Path.Combine(peftDir, LoraAdapter.ConfigFile);
        string tensorsPath = Path.Combine(peftDir, LoraAdapter.TensorsFile);
        if (!File.Exists(configPath))
        {
            throw new InvalidDataException($"'{peftDir}' has no {LoraAdapter.ConfigFile}");
        }
        if (!File.Exists(tensorsPath))
        {
            throw new InvalidDataException(File.Exists(Path.Combine(peftDir, "adapter_model.bin"))
                ? $"'{peftDir}' holds adapter_model.bin (a pickle); only {LoraAdapter.TensorsFile} is read"
                : $"'{peftDir}' has no {LoraAdapter.TensorsFile}");
        }
        var config = JsonNode.Parse(File.ReadAllText(configPath)) as JsonObject
            ?? throw new InvalidDataException($"{configPath} is not a JSON object");
        string peftType = (string?)config["peft_type"] ?? throw new InvalidDataException($"{configPath} has no peft_type (not a PEFT adapter)");
        if (!peftType.Equals("LORA", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException($"PEFT type {peftType} is not read; only LORA");
        }
        if ((bool?)config["use_dora"] == true)
        {
            throw new InvalidDataException("DoRA adapters (use_dora) are not a plain low-rank update and are not read");
        }
        if ((bool?)config["fan_in_fan_out"] == true)
        {
            throw new InvalidDataException("fan_in_fan_out adapters (transposed Conv1D weights) are not read");
        }
        double alpha = Number(config["lora_alpha"]) ?? Number(config["r"]) ?? 8;
        bool rslora = (bool?)config["use_rslora"] == true;
        var rankPattern = Patterns(config["rank_pattern"]);
        var alphaPattern = Patterns(config["alpha_pattern"]);

        using var file = SafetensorsFile.Open(tensorsPath);
        var pairs = new SortedDictionary<string, (string? A, string? B)>(StringComparer.Ordinal);
        var refused = new List<string>();
        foreach (var name in file.TensorNames)
        {
            var m = PairKey.Match(name);
            if (!m.Success)
            {
                refused.Add(name);
                continue;
            }
            string module = m.Groups["module"].Value;
            pairs.TryGetValue(module, out var p);
            pairs[module] = m.Groups["ab"].Value == "A" ? (name, p.B) : (p.A, name);
        }
        if (refused.Count > 0)
        {
            throw new InvalidDataException($"{refused.Count} tensor(s) are not LoRA A/B pairs of a linear layer " +
                $"(embedding LoRA, DoRA magnitude, bias or modules_to_save are not read): {string.Join(", ", refused.Take(5))}");
        }
        if (pairs.Count == 0)
        {
            throw new InvalidDataException($"{tensorsPath} holds no LoRA pairs");
        }

        var index = Index(store);
        var tensors = new List<TensorPayload>();
        var targets = new JsonArray();
        var matches = new List<PeftTargetMatch>();
        foreach (var (module, (aName, bName)) in pairs)
        {
            if (aName is null || bName is null)
            {
                throw new InvalidDataException($"{module} has lora_{(aName is null ? "A" : "B")} missing");
            }
            var aInfo = file.GetTensor(aName);
            var bInfo = file.GetTensor(bName);
            if (aInfo.Shape.Length != 2 || bInfo.Shape.Length != 2)
            {
                throw new InvalidDataException($"{module}: lora_A [{string.Join("x", aInfo.Shape)}] / lora_B [{string.Join("x", bInfo.Shape)}] " +
                    "are not matrices (a convolution LoRA is not read)");
            }
            int rank = checked((int)aInfo.Shape[0]);
            long cols = aInfo.Shape[1], rows = bInfo.Shape[0];
            if (bInfo.Shape[1] != rank)
            {
                throw new InvalidDataException($"{module}: lora_B is [{string.Join("x", bInfo.Shape)}], not {rows}x{rank}");
            }
            if (Pattern(rankPattern, module) is { } r && (int)r != rank)
            {
                throw new InvalidDataException($"{module}: rank_pattern says rank {r}, lora_A has {rank}");
            }
            double a = Pattern(alphaPattern, module) ?? alpha;
            double scale = rslora ? a / Math.Sqrt(rank) : a / rank;
            var (objectId, tensor) = Match(index, module + ".weight", rows, cols);
            int n = matches.Count;
            string loraA = $"lora_A.{n}", loraB = $"lora_B.{n}";
            tensors.Add(new TensorPayload { Name = loraA, Dtype = Dtype.F32, Shape = [rank, cols], Data = MemoryMarshal.AsBytes(file.DecodeF32(aInfo).AsSpan()).ToArray() });
            tensors.Add(new TensorPayload { Name = loraB, Dtype = Dtype.F32, Shape = [rows, rank], Data = MemoryMarshal.AsBytes(file.DecodeF32(bInfo).AsSpan()).ToArray() });
            targets.Add(new JsonObject
            {
                ["object_id"] = objectId,
                ["tensor_name"] = tensor,
                ["shape"] = new JsonArray(rows, cols),
                ["rank"] = rank,
                ["scale"] = scale,
                ["lora_a"] = loraA,
                ["lora_b"] = loraB,
                ["peft_module"] = module,
            });
            matches.Add(new PeftTargetMatch(module, objectId, tensor, rows, cols, rank, scale));
        }

        var outConfig = new JsonObject
        {
            ["format"] = Format,
            ["model"] = model ?? (string?)config["base_model_name_or_path"],
            ["source"] = "peft",
            ["rank"] = (int?)Number(config["r"]),
            ["alpha"] = alpha,
            ["use_rslora"] = rslora,
            ["targets"] = targets,
        };
        Directory.CreateDirectory(outDir);
        // Written beside, then moved over: the source may be this folder.
        string tmpTensors = Path.Combine(outDir, LoraAdapter.TensorsFile + ".tmp");
        string tmpConfig = Path.Combine(outDir, LoraAdapter.ConfigFile + ".tmp");
        SafetensorsWriter.Write(tmpTensors, tensors, new Dictionary<string, string> { ["format"] = Format });
        File.WriteAllText(tmpConfig, outConfig.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        file.Dispose();
        File.Move(tmpTensors, Path.Combine(outDir, LoraAdapter.TensorsFile), overwrite: true);
        File.Move(tmpConfig, Path.Combine(outDir, LoraAdapter.ConfigFile), overwrite: true);
        // Files AMQL does not know (revision.json, notes) go with the adapter into its new folder. In place
        // (the source is this folder) there is nothing to copy: they are already there.
        string fromRoot = Path.GetFullPath(peftDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string toRoot = Path.GetFullPath(outDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        if (!string.Equals(fromRoot, toRoot, StringComparison.OrdinalIgnoreCase))
        {
            foreach (string src in Directory.EnumerateFiles(peftDir, "*", SearchOption.AllDirectories))
            {
                string rel = Path.GetRelativePath(peftDir, src);
                if (rel is LoraAdapter.ConfigFile or LoraAdapter.TensorsFile || rel.EndsWith(".tmp", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }
                string dest = Path.Combine(outDir, rel);
                Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
                File.Copy(src, dest, overwrite: true);
            }
        }
        return new PeftConversion(outDir, matches);
    }

    private static double? Number(JsonNode? node) =>
        node is JsonValue v && v.TryGetValue<double>(out double d) ? d : null;

    private static List<(Regex Key, double Value)> Patterns(JsonNode? node) =>
        node is JsonObject o
            ? o.Where(kv => Number(kv.Value) is not null)
               .Select(kv => (new Regex($@"^(.*\.)?{kv.Key}$", RegexOptions.CultureInvariant), Number(kv.Value)!.Value)).ToList()
            : [];

    // PEFT's own rule: the first key whose pattern the module's name ends with.
    private static double? Pattern(List<(Regex Key, double Value)> patterns, string module)
    {
        foreach (var (key, value) in patterns)
        {
            if (key.IsMatch(module))
            {
                return value;
            }
        }
        return null;
    }

    private static Dictionary<string, List<(string Object, long[] Shape)>> Index(OperandStore store)
    {
        var index = new Dictionary<string, List<(string, long[])>>(StringComparer.Ordinal);
        foreach (var obj in store.ObjectIds)
        {
            foreach (var t in store.TensorNames(obj))
            {
                if (!index.TryGetValue(t, out var list))
                {
                    index[t] = list = [];
                }
                list.Add((obj, store.TensorInfo(obj, t).Shape));
            }
        }
        return index;
    }

    /// <summary>The stored tensor a module's weight is: the longest dotted suffix of its name that the container
    /// holds at the update's shape, found in exactly one object.</summary>
    private static (string Object, string Tensor) Match(Dictionary<string, List<(string Object, long[] Shape)>> index, string weight, long rows, long cols)
    {
        var parts = weight.Split('.');
        var wrongShape = new List<string>();
        for (int i = 0; i < parts.Length - 1; i++)
        {
            string suffix = string.Join('.', parts, i, parts.Length - i);
            if (!index.TryGetValue(suffix, out var found))
            {
                continue;
            }
            var fits = found.Where(f => f.Shape is [var r, var c] && r == rows && c == cols).ToList();
            if (fits.Count == 1)
            {
                return (fits[0].Object, suffix);
            }
            if (fits.Count > 1)
            {
                throw new InvalidDataException($"{weight}: '{suffix}' is in {string.Join(", ", fits.Select(f => f.Object))}; " +
                    "which one it updates cannot be told");
            }
            wrongShape.AddRange(found.Select(f => $"{f.Object}/{suffix} [{string.Join("x", f.Shape)}]"));
        }
        throw new InvalidDataException($"{weight} ({rows}x{cols}) is not a weight of this model" +
            (wrongShape.Count > 0 ? $"; by name it would be {string.Join(", ", wrongShape)}, at another shape (a fused or transposed tensor is not matched)" : ""));
    }
}
