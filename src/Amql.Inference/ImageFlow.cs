using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>Deterministic flow matching with explicit, already shifted noise levels.
/// The final clean sample is implicit when the checkpoint omits sigma zero.</summary>
public static class ImageFlow
{
    public static float[] Schedule(ImagePipeline pipeline)
    {
        var scheduler = pipeline.Scheduler;
        if (scheduler.GetProperty("_class_name").GetString() != "FlowMatchEulerDiscreteScheduler" ||
            new[] { "stochastic_sampling", "invert_sigmas", "use_dynamic_shifting" }
                .Any(key => scheduler.TryGetProperty(key, out var flag) && flag.GetBoolean()) ||
            (scheduler.TryGetProperty("shift", out var shift) && shift.GetSingle() != 1))
            throw new ImageException("Expected deterministic flow Euler with unshifted explicit sigmas.");
        if (!pipeline.Manifest.TryGetProperty("sample_sigmas", out var values) || values.ValueKind != JsonValueKind.Array)
            throw new ImageException("Missing sample_sigmas.");
        float[] levels = values.Deserialize<float[]>()!;
        if (levels.Length == 0 || levels[0] != 1)
            throw new ImageException("Generation must start at sigma 1.");
        for (int i = 1; i < levels.Length; i++)
            if (!(levels[i] >= 0 && levels[i] < levels[i - 1]))
                throw new ImageException("Sigmas must decrease to zero.");
        return levels[^1] == 0 ? levels : [.. levels, 0f];
    }

    public static void Step(Span<float> sample, ReadOnlySpan<float> velocity, float sigma, float next)
    {
        if (velocity.Length != sample.Length || !(0 <= next && next < sigma && sigma <= 1))
            throw new ArgumentException("Invalid flow step.");
        for (int i = 0; i < sample.Length; i++) sample[i] += (next - sigma) * velocity[i];
    }
}

public abstract class NativeImageModel : IDisposable
{
    /// <summary>Release idle weights and defer new phases until the foreground lease ends.</summary>
    public abstract IDisposable SuspendResidency(bool background = false);
    public abstract void Dispose();
    public abstract string Quantization { get; }
    public abstract void ValidateSize(int width, int height);
    public abstract RgbImage Generate(string prompt, int width, int height, int seed, CancellationToken cancel = default);

    /// <summary>Loads the executor the container's judged plan calls for. A container imported
    /// before plans were stored is judged now, by the same rules.</summary>
    public static NativeImageModel Load(string directory, Action<Action>? deviceTurn = null)
    {
        using var container = Vindex3Container.Open(directory);
        using var store = container.CreateOperandStore();
        var pipeline = container.Graph?.Image ?? throw new ImageException("No image pipeline in container.");
        ImagePlan plan;
        try
        {
            plan = pipeline.Plan ?? Amql.Hf.ImagePlanner.Judge(pipeline, store.TensorNames);
            Amql.Hf.ImagePlanner.Validate(pipeline, plan, store.TensorNames,
                (id, key) => store.ContainsTensor(id, key) ? store.ShapeOf(id, key) : null);
        }
        catch (Amql.Hf.ImagePlanException e)
        {
            throw new ImageException($"No native executor for this pipeline: {e.Message}");
        }
        return plan.Denoiser.Kind switch
        {
            JointFlowModel.Kind => new JointFlowModel(directory, pipeline, plan, store, deviceTurn ?? (work => work())),
            _ => throw new ImageException($"No native executor for denoiser kind '{plan.Denoiser.Kind}'."),
        };
    }
}
