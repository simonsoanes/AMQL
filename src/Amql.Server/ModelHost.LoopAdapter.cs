using Amql.Vindex3;
using Amql.Inference;

namespace Amql.Server;

public sealed partial class ModelHost
{
    /// <summary>The loop adapter requests to this model may ask for with "loop" (docs/loop-adapters.md), or null.</summary>
    public LoopAdapter? Loop => Generator?.Batch?.Engine.Loop;

    /// <summary>Why a loop adapter in the container is not offered, or null.</summary>
    public string? LoopNote { get; private set; }

    /// <summary>Puts the container's loop adapter on the device beside the model, for the requests that ask for it. One that
    /// cannot run leaves the model as it is, and the note says why.</summary>
    private string? LoadLoop(GpuEngine engine)
    {
        var folders = LoopAdapter.AttachedTo(Path);
        if (folders.Count == 0)
        {
            return null;
        }
        if (folders.Count > 1)
        {
            return LoopNote = $"loop adapters not loaded: the container has {folders.Count} ({string.Join(", ", folders.Select(System.IO.Path.GetFileName))}), and a model serves one";
        }
        try
        {
            var adapter = LoopAdapter.Load(folders[0]);
            if (engine.LoopRefusal(adapter) is { } why)
            {
                return LoopNote = $"loop adapter '{adapter.Name}' not loaded: {why}";
            }
            engine.UseLoop(adapter);
            return $"loop adapter '{adapter.Name}' ready ({engine.LoopBytes / 1e6:F0} MB): off unless a request has \"loop\" (true: {adapter.DefaultPasses} passes; at most {LoopAdapter.MostPasses})";
        }
        catch (Exception e) when (e is IOException or InvalidDataException or ContainerException or System.Text.Json.JsonException or InvalidOperationException)
        {
            return LoopNote = $"loop adapter in {folders[0]} not loaded: {e.Message}";
        }
    }
}
