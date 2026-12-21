namespace Amql.MicroModel;

/// <summary>One loaded micromodel version (ported from Ariadne.MicroModel, §3.2).</summary>
/// <remarks>Pure: no I/O, no logging, no allocation beyond the result. Safe to call at frame rate.</remarks>
public interface IMicroModel
{
    /// <summary>The immutable descriptor of this version.</summary>
    MicroModelDescriptor Descriptor { get; }

    /// <summary>Predicts from features in the declared schema's order.</summary>
    /// <exception cref="ArgumentException">The feature count is not <see cref="MicroModelDescriptor.InputDimension"/>.</exception>
    MicroModelPrediction Predict(ReadOnlySpan<float> features);
}

/// <summary>A micromodel that writes its raw output vector without allocating (the hot path's form).</summary>
public interface IMicroModelVector : IMicroModel
{
    /// <summary>Writes <see cref="MicroModelDescriptor.OutputDimension"/> outputs for one feature vector.</summary>
    void PredictInto(ReadOnlySpan<float> features, Span<float> outputs);
}
