using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Learning;

/// <summary>The update rule. Numeric values are on the GPU.</summary>
public enum Optimizer : byte
{
    /// <summary>Plain SGD, Ariadne's rule.</summary>
    Sgd = 0,

    /// <summary>Adam (the default for real-time learning: robust to unscaled features).</summary>
    Adam = 1,
}

/// <summary>How a live micromodel learns from what it observes.</summary>
public sealed record LearnerOptions
{
    public Optimizer Optimizer { get; init; } = Optimizer.Adam;
    public float LearningRate { get; init; } = 1e-3f;
    public float Beta1 { get; init; } = 0.9f;
    public float Beta2 { get; init; } = 0.999f;
    public float Epsilon { get; init; } = 1e-8f;

    /// <summary>Rows per training step, drawn from the replay buffer (fewer while it holds fewer).</summary>
    public int BatchSize { get; init; } = 32;

    /// <summary>Observations kept for replay; the oldest is overwritten when full.</summary>
    public int ReplayCapacity { get; init; } = 4096;

    /// <summary>Training steps after each tick that carried observations (and on background ticks).</summary>
    public int StepsPerTick { get; init; } = 1;

    /// <summary>Seeds the initial weights, growth and replay sampling: the same seed and observations give the same model.</summary>
    public ulong Seed { get; init; } = 1;

    /// <summary>Decay of the error average the growth rule reads (per training step).</summary>
    public float ErrorEmaDecay { get; init; } = 0.98f;

    /// <summary>Reward-weighted regression: an observation with reward r trains with weight exp(β·(r − mean)/std), clipped.</summary>
    public float RewardTemperature { get; init; } = 1f;

    /// <summary>Upper clip of a reward weight.</summary>
    public float MaxRewardWeight { get; init; } = 20f;

    /// <summary>Adaptive growth; null: the architecture is fixed.</summary>
    public GrowthOptions? Growth { get; init; }

    public void Validate()
    {
        if (!(LearningRate > 0) || float.IsInfinity(LearningRate))
        {
            throw new ArgumentException("learning_rate must be a positive number.");
        }
        if (BatchSize is < 1 or > 1024)
        {
            throw new ArgumentException("batch_size is 1 to 1024.");
        }
        if (ReplayCapacity is < 1 or > 1 << 22)
        {
            throw new ArgumentException("replay_capacity is 1 to 4194304.");
        }
        if (StepsPerTick is < 0 or > 256)
        {
            throw new ArgumentException("steps_per_tick is 0 to 256.");
        }
        if (Beta1 is < 0 or >= 1 || Beta2 is < 0 or >= 1 || !(Epsilon > 0))
        {
            throw new ArgumentException("beta1 and beta2 are in [0, 1), epsilon above 0.");
        }
        if (ErrorEmaDecay is < 0 or >= 1)
        {
            throw new ArgumentException("error_ema_decay is in [0, 1).");
        }
        if (!float.IsFinite(RewardTemperature) || RewardTemperature < 0 || RewardTemperature > 100)
        {
            throw new ArgumentException("reward_temperature is a finite number from 0 to 100.");
        }
        if (!float.IsFinite(MaxRewardWeight) || MaxRewardWeight < 0)
        {
            throw new ArgumentException("max_reward_weight is a finite number of 0 or more.");
        }
        Growth?.Validate();
    }
}

/// <summary>
/// Ariadne's adaptive growth, made online: the error average (over training steps) is read every
/// <see cref="CheckEvery"/> steps. Above <see cref="HighErrorThreshold"/> a hidden layer is added (up to
/// <see cref="MaxHiddenLayers"/>, at most once per <see cref="MinStepsBetween"/>). With a medium threshold
/// set, Ariadne's rate rule applies too: above the high threshold full rate, between the two half rate,
/// at or below the medium one the step measures the error without changing the weights ("leave it
/// alone"). With no medium threshold (0) every step trains at full rate.
/// </summary>
public sealed record GrowthOptions
{
    /// <summary>Mean squared error per output above which the network grows.</summary>
    public double HighErrorThreshold { get; init; } = 0.5;

    /// <summary>At or below this error the network is left alone; 0 (the default): always train at full rate.</summary>
    public double MediumErrorThreshold { get; init; }

    public int MaxHiddenLayers { get; init; } = 4;
    public int NeuronsPerNewLayer { get; init; } = 32;
    public int CheckEvery { get; init; } = 200;
    public int MinStepsBetween { get; init; } = 1000;
    public GrowthMode Mode { get; init; } = GrowthMode.Preserve;

    public void Validate()
    {
        if (!(HighErrorThreshold > 0) || MediumErrorThreshold < 0 || MediumErrorThreshold > HighErrorThreshold)
        {
            throw new ArgumentException("growth thresholds: 0 <= medium <= high, high above 0.");
        }
        if (MaxHiddenLayers is < 1 || MaxHiddenLayers >= MlpNetwork.MaxLayers)
        {
            throw new ArgumentException($"growth max_hidden_layers is 1 to {MlpNetwork.MaxLayers - 1}.");
        }
        if (NeuronsPerNewLayer is < 1 or > MlpNetwork.MaxLayerWidth || CheckEvery < 1 || MinStepsBetween < 0)
        {
            throw new ArgumentException("growth neurons, check_every and min_steps_between must be positive.");
        }
    }
}
