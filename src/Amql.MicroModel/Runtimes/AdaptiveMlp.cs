using System.Diagnostics;

namespace Amql.MicroModel.Runtimes;

/// <summary>
/// One immutable version of an AdaptiveMlp micromodel: a frozen copy of the network behind the
/// <see cref="IMicroModel"/> surface. Learning happens on a separate live network
/// (<see cref="Learning.OnlineLearner"/>); a snapshot of it becomes a new one of these.
/// </summary>
public sealed class AdaptiveMlp : IMicroModelVector
{
    private readonly MlpNetwork _network;

    public AdaptiveMlp(MicroModelDescriptor descriptor, MlpNetwork network)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(network);
        if (descriptor.Runtime != MicroModelRuntime.AdaptiveMlp)
        {
            throw new ArgumentException($"Descriptor runtime must be AdaptiveMlp, got {descriptor.Runtime}.", nameof(descriptor));
        }
        if (network.InputCount != descriptor.InputDimension || network.OutputCount != descriptor.OutputDimension)
        {
            throw new ArgumentException(
                $"The network is {network.InputCount}→{network.OutputCount}; the descriptor declares {descriptor.InputDimension}→{descriptor.OutputDimension}.");
        }
        Descriptor = descriptor;
        _network = network.Clone();
    }

    public MicroModelDescriptor Descriptor { get; }

    /// <summary>A copy of the network (the model's own is never handed out: versions are immutable).</summary>
    public MlpNetwork Network => _network.Clone();

    internal MlpNetwork NetworkUnsafe => _network;

    public void PredictInto(ReadOnlySpan<float> features, Span<float> outputs)
    {
        if (features.Length != Descriptor.InputDimension)
        {
            throw new ArgumentException($"Expected {Descriptor.InputDimension} features, got {features.Length}.", nameof(features));
        }
        _network.Forward(features, outputs);
    }

    public MicroModelPrediction Predict(ReadOnlySpan<float> features)
    {
        long start = Stopwatch.GetTimestamp();
        var y = new float[Descriptor.OutputDimension];
        PredictInto(features, y);
        return ToPrediction(Descriptor, y, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>Reads an output vector as the descriptor's kind says.</summary>
    public static MicroModelPrediction ToPrediction(MicroModelDescriptor d, float[] y, long ticks)
    {
        float score = y.Length > 0 ? y[0] : 0f;
        if (d.OutputKind == MicroModelOutputKind.BinaryGate)
        {
            bool fired = d.DecisionThreshold is { } t && score >= t;
            return new MicroModelPrediction(score, null, fired, Math.Clamp(MathF.Abs(2f * score - 1f), 0f, 1f), ticks);
        }
        return new MicroModelPrediction(score, y.Length > 1 || d.OutputKind == MicroModelOutputKind.Scores ? y : null, false, 1f, ticks);
    }
}
