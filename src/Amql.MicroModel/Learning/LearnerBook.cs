using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Learning;

/// <summary>One planned training step: what the CPU learner does and the GPU kernel is told.</summary>
/// <param name="Step">The step's index (the replay sampler's counter).</param>
/// <param name="Rows">Minibatch rows (the replay buffer may hold fewer than the batch size).</param>
/// <param name="Count">Replay rows sampled from (slots 0..Count−1).</param>
/// <param name="Update">False: measure the loss only (the error is low enough to leave the network alone).</param>
/// <param name="SgdRate">SGD: the learning rate of this step.</param>
/// <param name="Adam">Adam: this step's constants.</param>
public readonly record struct TrainStepPlan(long Step, int Rows, int Count, bool Update, float SgdRate, AdamStep Adam);

/// <summary>
/// The host-side bookkeeping of a live learner, shared by the CPU learner and the GPU backend so both
/// make the same decisions: replay slots, step counters, the error average, growth and reward weights.
/// </summary>
public sealed class LearnerBook
{
    private readonly LearnerOptions _o;
    private double _rewardMean;
    private double _rewardVar;
    private long _rewards;

    public LearnerBook(LearnerOptions options)
    {
        options.Validate();
        _o = options;
    }

    public LearnerOptions Options => _o;
    public int Capacity => _o.ReplayCapacity;

    /// <summary>Next ring slot to write.</summary>
    public int Head { get; private set; }

    /// <summary>Rows in the replay buffer.</summary>
    public int Count { get; private set; }

    /// <summary>Observations taken since the learner started.</summary>
    public long Observed { get; private set; }

    /// <summary>Training steps run.</summary>
    public long Steps { get; private set; }

    /// <summary>Adam's step counter (reset when the architecture changes).</summary>
    public long AdamT { get; private set; }

    /// <summary>Average per-output squared error of recent training minibatches (NaN before the first).</summary>
    public double ErrorEma { get; private set; } = double.NaN;

    /// <summary>The last minibatch's loss.</summary>
    public float LastLoss { get; private set; } = float.NaN;

    public long LastGrowthStep { get; private set; }
    public int Growths { get; private set; }

    /// <summary>The ring slot for the next observation.</summary>
    public int NextSlot()
    {
        int slot = Head;
        Head = (Head + 1) % Capacity;
        if (Count < Capacity)
        {
            Count++;
        }
        Observed++;
        return slot;
    }

    /// <summary>
    /// Reward-weighted regression: the weight an observation with reward <paramref name="reward"/>
    /// trains with, from a running mean and variance of rewards (updated here).
    /// </summary>
    public float RewardWeight(float reward)
    {
        if (!float.IsFinite(reward))
        {
            return 0f;
        }
        _rewards++;
        if (_rewards == 1)
        {
            _rewardMean = reward;
            _rewardVar = 0;
        }
        else
        {
            const double a = 0.01;
            double d = reward - _rewardMean;
            _rewardMean += a * d;
            _rewardVar = (1 - a) * (_rewardVar + a * d * d);
        }
        double z = (reward - _rewardMean) / Math.Sqrt(_rewardVar + 1e-8);
        return (float)Math.Clamp(Math.Exp(_o.RewardTemperature * z), 0, _o.MaxRewardWeight);
    }

    /// <summary>Plans a tick's training steps, all read against the error average as it stands now.</summary>
    public TrainStepPlan[] PlanTick(int steps)
    {
        if (steps <= 0 || Count == 0)
        {
            return [];
        }
        double scale = 1.0;
        if (_o.Growth is { MediumErrorThreshold: > 0 } g && !double.IsNaN(ErrorEma))
        {
            scale = ErrorEma > g.HighErrorThreshold ? 1.0 : ErrorEma > g.MediumErrorThreshold ? 0.5 : 0.0;
        }
        var plans = new TrainStepPlan[steps];
        int rows = Math.Min(_o.BatchSize, Count);
        long t = AdamT;
        for (int s = 0; s < steps; s++)
        {
            bool update = scale > 0;
            float lr = _o.LearningRate * (float)scale;
            AdamStep adam = default;
            if (update && _o.Optimizer == Optimizer.Adam)
            {
                adam = AdamStep.For(++t, lr, _o.Beta1, _o.Beta2, _o.Epsilon);
            }
            plans[s] = new TrainStepPlan(Steps + s, rows, Count, update, lr, adam);
        }
        return plans;
    }

    /// <summary>
    /// Records the losses of the steps <see cref="PlanTick"/> planned; true when the network should grow
    /// now (the caller grows it and calls <see cref="Grew"/>).
    /// </summary>
    public bool Complete(ReadOnlySpan<TrainStepPlan> plans, ReadOnlySpan<float> losses, int outputs)
    {
        bool grow = false;
        for (int s = 0; s < plans.Length; s++)
        {
            Steps++;
            if (plans[s].Update && _o.Optimizer == Optimizer.Adam)
            {
                AdamT++;
            }
            float loss = losses[s];
            LastLoss = loss;
            if (float.IsFinite(loss))
            {
                double mse = 2.0 * loss / outputs;
                ErrorEma = double.IsNaN(ErrorEma) ? mse : _o.ErrorEmaDecay * ErrorEma + (1 - _o.ErrorEmaDecay) * mse;
            }
            if (_o.Growth is { } g && Steps % g.CheckEvery == 0 && ErrorEma > g.HighErrorThreshold &&
                Steps - LastGrowthStep >= g.MinStepsBetween)
            {
                grow = true;
            }
        }
        return grow;
    }

    /// <summary>The architecture changed: Adam starts again.</summary>
    public void Grew()
    {
        LastGrowthStep = Steps;
        Growths++;
        AdamT = 0;
    }

    /// <summary>The weights were replaced (a rollback): Adam starts again.</summary>
    public void ResetOptimizer() => AdamT = 0;

    /// <summary>The growth seed at the current step.</summary>
    public ulong GrowthSeed => DeterministicRandom.Mix(_o.Seed ^ (ulong)Steps ^ 0xA5A5A5A5UL);

    /// <summary>Whether the network may grow (the rule's room check).</summary>
    public bool MayGrow(int hiddenLayers) => _o.Growth is { } g && hiddenLayers < g.MaxHiddenLayers;

    /// <summary>What <see cref="NextSlot"/> and <see cref="RewardWeight"/> change, to undo a tick that failed before it ran.</summary>
    internal readonly record struct Mark(int Head, int Count, long Observed, double RewardMean, double RewardVar, long Rewards);

    internal Mark Save() => new(Head, Count, Observed, _rewardMean, _rewardVar, _rewards);

    internal void Rollback(Mark m)
    {
        (Head, Count, Observed, _rewardMean, _rewardVar, _rewards) = (m.Head, m.Count, m.Observed, m.RewardMean, m.RewardVar, m.Rewards);
    }

    /// <summary>Restores counters from a checkpoint (the replay buffer itself is not checkpointed).</summary>
    public void Restore(long observed, long steps, double errorEma, int growths)
    {
        Observed = observed;
        Steps = steps;
        ErrorEma = errorEma;
        Growths = growths;
        LastGrowthStep = steps;
    }
}
