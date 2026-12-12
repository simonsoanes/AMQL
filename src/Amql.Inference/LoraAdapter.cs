using System.Text.Json.Nodes;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>A LoRA whose target the live merge cannot take without changing the device's weight layout (a quantised
/// tensor): refused before any weights are built, so the old weights go on serving. The adapters route answers 409
/// <c>lora_target_format</c>.</summary>
public sealed class LoraMergeException(string message) : Exception(message);

/// <summary>One low-rank update of a LoRA adapter: <c>scale · B · A</c> added to one stored weight.</summary>
public sealed record LoraTargetWeights(string ObjectId, string TensorName, long Rows, long Cols, int Rank, double Scale, float[] A, float[] B)
{
    public string Key => ObjectId + "/" + TensorName;

    /// <summary>Adds <c>weight · scale · B · A</c> (rows × cols, row-major) to <paramref name="delta"/>.</summary>
    public void AddTo(float[] delta, double weight)
    {
        float s = (float)(Scale * weight);
        Parallel.For(0, Rows, r =>
        {
            var row = delta.AsSpan((int)(r * Cols), (int)Cols);
            for (int k = 0; k < Rank; k++)
            {
                float b = B[r * Rank + k] * s;
                if (b == 0f)
                {
                    continue;
                }
                var a = A.AsSpan((int)(k * Cols), (int)Cols);
                for (int c = 0; c < a.Length; c++)
                {
                    row[c] += b * a[c];
                }
            }
        });
    }
}

/// <summary>
/// An <c>amql-lora-v1</c> adapter directory (<c>adapter_config.json</c> + <c>adapter_model.safetensors</c>, as
/// <c>lora-train</c> and <c>save-lora</c> write them): for each target, the object and tensor it updates, its
/// shape, scale and the <c>lora_A</c> (rank × cols) / <c>lora_B</c> (rows × rank) pair. Served by adding
/// <c>scale · B · A</c> to the base weight as the engine builds it (<see cref="Compose"/>), so the container is
/// never rewritten and taking an adapter away gives the base weights back exactly.
/// </summary>
public sealed class LoraAdapter
{
    public const string ConfigFile = "adapter_config.json";
    public const string TensorsFile = "adapter_model.safetensors";

    private LoraAdapter(string name, string dir, IReadOnlyList<LoraTargetWeights> targets)
    {
        Name = name;
        Dir = dir;
        Targets = targets;
        Sha256 = AdapterFiles.Sha256Of(dir);
    }

    public string Name { get; }

    public string Dir { get; }

    public IReadOnlyList<LoraTargetWeights> Targets { get; }

    /// <summary>The hash of the folder's files as loaded (<see cref="AdapterFiles"/>); null when it is gone.</summary>
    public string? Sha256 { get; }

    /// <summary>Whether <paramref name="dir"/> holds a LoRA adapter.</summary>
    public static bool IsLora(string dir) =>
        File.Exists(Path.Combine(dir, ConfigFile)) && File.Exists(Path.Combine(dir, TensorsFile));

    public static LoraAdapter Load(string dir, string? name = null)
    {
        name ??= Path.GetFileName(Path.GetFullPath(dir).TrimEnd('/', '\\'));
        string configPath = Path.Combine(dir, ConfigFile), tensorsPath = Path.Combine(dir, TensorsFile);
        if (!File.Exists(configPath) || !File.Exists(tensorsPath))
        {
            throw new InvalidDataException($"LoRA '{name}': '{dir}' holds no {ConfigFile} + {TensorsFile}");
        }
        var config = JsonNode.Parse(File.ReadAllText(configPath))?.AsObject()
            ?? throw new InvalidDataException($"LoRA '{name}': {ConfigFile} is empty");
        if (config["targets"] is not JsonArray targets || targets.Count == 0)
        {
            throw new InvalidDataException($"LoRA '{name}': {ConfigFile} lists no targets (an amql-lora-v1 adapter is expected" +
                (config["peft_type"] is not null ? "; this is a Hugging Face PEFT LoRA: convert it with 'amql-cli peft-lora', or send it to the server's adapters route" : "") + ")");
        }
        using var file = SafetensorsFile.Open(tensorsPath);
        var read = new List<LoraTargetWeights>();
        foreach (var node in targets)
        {
            var t = node!.AsObject();
            string Field(string key) => (string?)t[key] ?? throw new InvalidDataException($"LoRA '{name}': a target has no {key}");
            string objectId = Field("object_id"), tensor = Field("tensor_name");
            var shape = t["shape"]?.AsArray() ?? throw new InvalidDataException($"LoRA '{name}': {objectId}/{tensor} has no shape");
            if (shape.Count != 2)
            {
                throw new InvalidDataException($"LoRA '{name}': {objectId}/{tensor} is not a matrix");
            }
            long rows = (long)shape[0]!, cols = (long)shape[1]!;
            int rank = (int?)t["rank"] ?? throw new InvalidDataException($"LoRA '{name}': {objectId}/{tensor} has no rank");
            double scale = (double?)t["scale"] ?? throw new InvalidDataException($"LoRA '{name}': {objectId}/{tensor} has no scale");
            var a = file.DecodeF32(Field("lora_a"));
            var b = file.DecodeF32(Field("lora_b"));
            if (a.LongLength != rank * cols || b.LongLength != rows * rank)
            {
                throw new InvalidDataException($"LoRA '{name}': {objectId}/{tensor}'s A ({a.Length}) and B ({b.Length}) " +
                    $"are not {rank}×{cols} and {rows}×{rank}");
            }
            read.Add(new LoraTargetWeights(objectId, tensor, rows, cols, rank, scale, a, b));
        }
        return new LoraAdapter(name, dir, read);
    }

    /// <summary>Refuses an adapter whose targets the container's store does not hold at their shapes.</summary>
    public void ValidateAgainst(OperandStore store)
    {
        foreach (var t in Targets)
        {
            long[] shape;
            try
            {
                shape = store.TensorInfo(t.ObjectId, t.TensorName).Shape;
            }
            catch (Exception e) when (e is ContainerException or KeyNotFoundException or InvalidOperationException)
            {
                throw new InvalidDataException($"LoRA '{Name}': {t.Key} is not in this model ({e.Message})", e);
            }
            if (shape.Length != 2 || shape[0] != t.Rows || shape[1] != t.Cols)
            {
                throw new InvalidDataException($"LoRA '{Name}': {t.Key} is {t.Rows}×{t.Cols}, the model's [{string.Join("x", shape)}]");
            }
        }
    }

    /// <summary>Refuses a LoRA that cannot be merged into the weights while the model serves: every target must be a
    /// matrix the live merge keeps in the device's form (<see cref="WeightLoader.CanMergeLive"/>). Checked before any
    /// weights are built, so a quantised target is refused up front rather than part-way through a swap. The managed
    /// (training) path does not call this: it widens every form to f32, so a LoRA over a quantised tensor trains fine.</summary>
    public void ValidateLiveMerge(OperandStore store)
    {
        foreach (var t in Targets)
        {
            if (!WeightLoader.CanMergeLive(store, t.ObjectId, t.TensorName, out string why))
            {
                throw new LoraMergeException($"LoRA '{Name}': {why}");
            }
        }
    }

    /// <summary>The weight patch that applies every adapter at its weight (dense f32 deltas, one per updated
    /// tensor, summed where adapters update the same one); null when there are none.</summary>
    public static WeightPatch? Compose(IReadOnlyList<(LoraAdapter Adapter, double Weight)> adapters) =>
        ComposeUpdates(adapters.SelectMany(a => a.Adapter.Targets.Select(t => (t, a.Weight))).ToList());

    /// <summary>The weight patch that applies every low-rank update at its weight, in order (summed where several
    /// update the same tensor); null when there are none. The same updates in the same order give the same patch bit
    /// for bit (each tensor's sum is taken in that order), which is what lets a cluster's nodes compose it from the
    /// factors alone (<see cref="WeightPatch.Factors"/>).</summary>
    public static WeightPatch? ComposeUpdates(IReadOnlyList<(LoraTargetWeights Target, double Weight)> updates)
    {
        var deltas = new Dictionary<string, (LoraTargetWeights First, float[] Delta)>(StringComparer.Ordinal);
        foreach (var (t, weight) in updates)
        {
            if (!deltas.TryGetValue(t.Key, out var d))
            {
                deltas[t.Key] = d = (t, new float[checked(t.Rows * t.Cols)]);
            }
            t.AddTo(d.Delta, weight);
        }
        if (deltas.Count == 0)
        {
            return null;
        }
        var patch = WeightPatch.FromEntries(deltas.Values
            .Select(d => new WeightPatchEntry(d.First.ObjectId, d.First.TensorName, [d.First.Rows, d.First.Cols], d.Delta))
            .ToList(), keepStoredPrecision: true);
        patch.Factors = updates.ToList();
        return patch;
    }
}
