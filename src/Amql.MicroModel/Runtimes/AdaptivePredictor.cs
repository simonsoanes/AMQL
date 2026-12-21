namespace Amql.MicroModel.Runtimes;

/// <summary>
/// Configuration of an <see cref="AdaptivePredictor"/> (ported from Ariadne.MicroModel and
/// Research/Self-Learning-AI/AdaptivePredictor.Core; the two configs are merged).
/// </summary>
public sealed class PredictorConfig
{
    public int InputCount { get; set; } = 4;
    public int OutputCount { get; set; } = 2;
    public double LearningRate { get; set; } = 0.01;

    /// <summary><see cref="AdaptivePredictor.PredictAndTrain"/>: above this MSE a hidden layer is added (while under <see cref="MaxHiddenLayers"/>).</summary>
    public double HighErrorThreshold { get; set; } = 0.5;

    /// <summary><see cref="AdaptivePredictor.PredictAndTrain"/>: above this MSE (and not above the high one) it trains at half rate; below it, not at all.</summary>
    public double MediumErrorThreshold { get; set; } = 0.1;

    public int MaxHiddenLayers { get; set; } = 5;

    /// <summary>Width of the first hidden layer and of each added one (at least the output count for the first, as Ariadne).</summary>
    public int HiddenNeuronCount { get; set; } = 8;

    // Research/Self-Learning-AI's batch training.
    public int MaxTrainingEpochs { get; set; } = 500;
    public double ErrorThreshold { get; set; } = 0.01;
    public double LearningRateDecay { get; set; } = 0.995;

    /// <summary>Ariadne seeded its generator with 42; so does this.</summary>
    public ulong Seed { get; set; } = 42;

    public GrowthMode Growth { get; set; } = GrowthMode.Reinitialise;
}

/// <summary>Result of an <see cref="AdaptivePredictor"/> prediction (ported).</summary>
public sealed class PredictionResult
{
    public float[] PredictedValues { get; init; } = [];
    public int StepsAhead { get; init; }
    public int HiddenLayerCount { get; init; }
    public bool Adapted { get; set; }
}

/// <summary>
/// The adaptive predictor of Ariadne's AdaptiveMlp runtime, ported: a ReLU MLP with a linear output
/// that learns by per-sample SGD and grows hidden layers when its error stays high. The numeric core
/// is <see cref="MlpNetwork"/> (float32, shared with the GPU), not Ariadne's double-precision
/// network; SQLite persistence stays out (artifacts are <see cref="MicroModelArtifact"/>s).
/// </summary>
public sealed class AdaptivePredictor
{
    private readonly PredictorConfig _config;
    private MlpNetwork _network;
    private DeterministicRandom _rng;
    private float[] _grad;
    private float[] _work;

    public AdaptivePredictor(PredictorConfig config)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _rng = new DeterministicRandom(config.Seed);
        _network = MlpNetwork.CreateRandom(config.InputCount, [Math.Max(config.HiddenNeuronCount, config.OutputCount)],
            config.OutputCount, Activation.Relu, Activation.Linear, _rng.NextUInt64());
        _grad = new float[_network.ParameterCount];
        _work = new float[_network.GradientWorkLength(1)];
    }

    /// <summary>A predictor over an existing network (e.g. one read from an artifact).</summary>
    public AdaptivePredictor(PredictorConfig config, MlpNetwork network)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _network = network.Clone();
        _rng = new DeterministicRandom(config.Seed);
        _grad = new float[_network.ParameterCount];
        _work = new float[_network.GradientWorkLength(1)];
    }

    public PredictorConfig Config => _config;
    public int HiddenLayerCount => _network.HiddenLayerCount;

    /// <summary>The live network (a copy).</summary>
    public MlpNetwork Network => _network.Clone();

    /// <summary>Pure inference.</summary>
    public PredictionResult Predict(float[] features, int stepsAhead = 1)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (features.Length != _config.InputCount)
        {
            throw new ArgumentException($"Expected {_config.InputCount} features, got {features.Length}.");
        }
        return new PredictionResult
        {
            PredictedValues = _network.Forward(features),
            StepsAhead = stepsAhead,
            HiddenLayerCount = _network.HiddenLayerCount,
        };
    }

    /// <summary>One SGD step on one sample at the configured rate; returns the sample's MSE before the step.</summary>
    public double TrainStep(float[] features, float[] target) => Train(features, target, (float)_config.LearningRate);

    /// <summary>
    /// Ariadne's online rule: predict, then if the MSE against the target is above the high threshold
    /// (and there is room) add a hidden layer and train; else if above the medium threshold train at half
    /// rate; else leave the network alone.
    /// </summary>
    public PredictionResult PredictAndTrain(float[] features, float[]? target, int stepsAhead = 1)
    {
        var result = Predict(features, stepsAhead);
        if (target is null)
        {
            return result;
        }
        double mse = Mse(target, result.PredictedValues);
        if (mse > _config.HighErrorThreshold && _network.HiddenLayerCount < _config.MaxHiddenLayers)
        {
            Grow();
            Train(features, target, (float)_config.LearningRate);
            result.Adapted = true;
        }
        else if (mse > _config.MediumErrorThreshold)
        {
            Train(features, target, (float)(_config.LearningRate * 0.5));
            result.Adapted = true;
        }
        return result;
    }

    /// <summary>
    /// Research/Self-Learning-AI's batch training: shuffled epochs of per-sample SGD with a decaying rate
    /// until the mean error is under <see cref="PredictorConfig.ErrorThreshold"/>; when the epochs run out
    /// with the error still high, a hidden layer is added and training restarts.
    /// </summary>
    public void Train(IList<float[]> inputs, IList<float[]> targets)
    {
        if (inputs.Count != targets.Count)
        {
            throw new ArgumentException("Inputs and targets must have the same count.");
        }
        double lr = _config.LearningRate;
        var order = Enumerable.Range(0, inputs.Count).ToArray();
        for (int epoch = 0; epoch < _config.MaxTrainingEpochs; epoch++)
        {
            double total = 0;
            Shuffle(order);
            foreach (int i in order)
            {
                total += Train(inputs[i], targets[i], (float)lr);
            }
            if (total / inputs.Count < _config.ErrorThreshold)
            {
                break;
            }
            lr *= _config.LearningRateDecay;
            if (epoch == _config.MaxTrainingEpochs - 1 && HiddenLayerCount < _config.MaxHiddenLayers)
            {
                Grow();
                lr = _config.LearningRate;
                epoch = -1;
            }
        }
    }

    /// <summary>
    /// Research/Self-Learning-AI's corrective cycle: train, then repeatedly train extra on the worst-predicted
    /// samples (up to five repeats each, by relative error), growing when the worst error stays above the threshold.
    /// </summary>
    public PredictionResult TrainWithCorrections(IList<float[]> inputs, IList<float[]> targets)
    {
        bool adapted = false;
        Train(inputs, targets);
        double maxError = MaxError(inputs, targets);
        while (maxError > _config.ErrorThreshold)
        {
            var errors = new double[inputs.Count];
            for (int i = 0; i < inputs.Count; i++)
            {
                errors[i] = Mse(targets[i], _network.Forward(inputs[i]));
            }
            var sorted = Enumerable.Range(0, inputs.Count).OrderByDescending(i => errors[i]).ToArray();
            for (int epoch = 0; epoch < _config.MaxTrainingEpochs / 2; epoch++)
            {
                foreach (int idx in sorted)
                {
                    int repeats = Math.Min(5, 1 + (int)(errors[idx] / maxError * 4));
                    for (int r = 0; r < repeats; r++)
                    {
                        Train(inputs[idx], targets[idx], (float)_config.LearningRate);
                    }
                }
            }
            maxError = MaxError(inputs, targets);
            if (maxError > _config.ErrorThreshold && HiddenLayerCount < _config.MaxHiddenLayers)
            {
                adapted = true;
                Grow();
                Train(inputs, targets);
                maxError = MaxError(inputs, targets);
            }
            else if (HiddenLayerCount >= _config.MaxHiddenLayers)
            {
                break;
            }
        }
        var result = Predict(inputs[^1]);
        result.Adapted = adapted;
        return result;
    }

    private double Train(float[] x, float[] t, float lr)
    {
        if (t.Length != _config.OutputCount)
        {
            throw new ArgumentException($"Expected {_config.OutputCount} targets, got {t.Length}.");
        }
        float loss = _network.Gradient(x, t, default, 1, _grad, _work);
        _network.SgdUpdate(_grad, lr);
        return 2.0 * loss / t.Length;   // ½Σe² → mean of e²
    }

    private void Grow()
    {
        _network = _network.WithHiddenLayer(_config.HiddenNeuronCount, _config.Growth, _rng.NextUInt64());
        _grad = new float[_network.ParameterCount];
        _work = new float[_network.GradientWorkLength(1)];
    }

    private double MaxError(IList<float[]> inputs, IList<float[]> targets)
    {
        double max = 0;
        for (int i = 0; i < inputs.Count; i++)
        {
            max = Math.Max(max, Mse(targets[i], _network.Forward(inputs[i])));
        }
        return max;
    }

    private void Shuffle(int[] a)
    {
        for (int i = a.Length - 1; i > 0; i--)
        {
            int j = (int)(_rng.NextUInt64() % (ulong)(i + 1));
            (a[i], a[j]) = (a[j], a[i]);
        }
    }

    internal static double Mse(ReadOnlySpan<float> target, ReadOnlySpan<float> prediction)
    {
        double mse = 0;
        int n = Math.Min(target.Length, prediction.Length);
        for (int i = 0; i < n; i++)
        {
            double e = target[i] - prediction[i];
            mse += e * e;
        }
        return n > 0 ? mse / n : 0;
    }
}
