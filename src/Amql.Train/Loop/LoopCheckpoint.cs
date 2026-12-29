using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Safetensors;

namespace Amql.Train;

/// <summary>
/// A paused loop adapter run (<c>&lt;run&gt;/checkpoint/</c>): the bridge's tensors and the optimiser's moments in one
/// safetensors file, and <c>state.json</c> with the step and the settings the run must be resumed with. The order of
/// sequences and the draw of passes follow from the seed and the step (<see cref="LoopTrainer"/>), so nothing else is
/// kept. Written to a fresh folder and then moved into place, so a run stopped while writing keeps the one before.
/// </summary>
public static class LoopCheckpoint
{
    public const string Folder = "checkpoint", TensorFile = "bridge.safetensors", StateFile = "state.json";

    public static void Save(string run, LoopBridge bridge, LoopOptimizer optimizer, JsonObject settings)
    {
        string final = Path.Combine(run, Folder), fresh = final + ".new";
        if (Directory.Exists(fresh))
        {
            Directory.Delete(fresh, recursive: true);
        }
        Directory.CreateDirectory(fresh);
        var tensors = bridge.Values().Select(kv => ("b." + kv.Key, kv.Value)).Concat(optimizer.Moments().Select(kv => (kv.Key, kv.Value)))
            .Select(t => new TensorPayload { Name = t.Item1, Dtype = Dtype.F32, Shape = [t.Item2.LongLength], Data = MemoryMarshal.AsBytes(t.Item2.AsSpan()).ToArray() });
        SafetensorsWriter.Write(Path.Combine(fresh, TensorFile), tensors);
        var state = new JsonObject { ["step"] = optimizer.Step, ["settings"] = settings.DeepClone() };
        File.WriteAllText(Path.Combine(fresh, StateFile), state.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        if (Directory.Exists(final))
        {
            Directory.Delete(final, recursive: true);
        }
        Directory.Move(fresh, final);
    }

    public static bool Exists(string run) => File.Exists(Path.Combine(run, Folder, StateFile));

    /// <summary>The settings a checkpoint was written with.</summary>
    public static JsonObject Settings(string run) =>
        JsonNode.Parse(File.ReadAllText(Path.Combine(run, Folder, StateFile)))!["settings"]!.AsObject();

    /// <summary>Puts the checkpoint's bridge and moments back; returns its step.</summary>
    public static int Restore(string run, LoopBridge bridge, LoopOptimizer optimizer)
    {
        string folder = Path.Combine(run, Folder);
        int step = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, StateFile)))!["step"]!.GetValue<int>();
        using var file = SafetensorsFile.Open(Path.Combine(folder, TensorFile));
        var names = bridge.Parameters.Select(p => p.Name).ToList();
        bridge.Load(names.ToDictionary(n => n, n => file.DecodeF32("b." + n)));
        optimizer.Restore(names.SelectMany(n => new[] { "m." + n, "v." + n }).ToDictionary(n => n, n => file.DecodeF32(n)), step);
        return step;
    }
}
