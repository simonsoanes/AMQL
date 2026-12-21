namespace Amql.MicroModel.Engine;

/// <summary>
/// One tick's work for a <see cref="MicroModelEngine"/>: predictions and observations for any number of
/// models and agents. Everything in one tick runs together (on the GPU, in one launch); training follows
/// the tick and never delays its predictions. Reusable: <see cref="Clear"/> and fill again.
/// </summary>
public sealed class MicroTick
{
    internal readonly List<PredictItem> Predicts = [];
    internal readonly List<ObserveItem> Observes = [];
    internal readonly List<MicroSlot> Trains = [];

    /// <summary>Train every live model with data, not only those this tick observed for (a background tick).</summary>
    public bool TrainAll { get; set; }

    /// <summary>Trains a live model this tick (its steps per tick) though the tick observes nothing for it.</summary>
    public void Train(MicroSlot slot)
    {
        ArgumentNullException.ThrowIfNull(slot);
        if (!slot.IsLive)
        {
            throw new InvalidOperationException("Only a live model learns; this slot is a frozen version.");
        }
        Trains.Add(slot);
    }

    /// <summary>
    /// Predicts <paramref name="rows"/> feature vectors (row-major, the model's input width each) into
    /// <paramref name="outputs"/> (the output width each). The buffers must stay valid until
    /// <see cref="MicroModelEngine.Run"/> returns.
    /// </summary>
    public void Predict(MicroSlot slot, ReadOnlyMemory<float> features, int rows, Memory<float> outputs)
    {
        ArgumentNullException.ThrowIfNull(slot);
        if (rows < 0 || features.Length < rows * slot.InputCount || outputs.Length < rows * slot.OutputCount)
        {
            throw new ArgumentException($"{rows} rows need {rows * slot.InputCount} features and room for {rows * slot.OutputCount} outputs.");
        }
        if (rows > 0)
        {
            Predicts.Add(new PredictItem(slot, features, rows, outputs));
        }
    }

    /// <summary>
    /// Observes <paramref name="rows"/> (features, target) pairs for a live model. <paramref name="weights"/>
    /// is empty (each 1) or one per row; with <paramref name="rewards"/> true the weights are rewards and the
    /// targets are the actions taken (reward-weighted regression).
    /// </summary>
    public void Observe(MicroSlot slot, ReadOnlyMemory<float> features, ReadOnlyMemory<float> targets, int rows,
        ReadOnlyMemory<float> weights = default, bool rewards = false)
    {
        ArgumentNullException.ThrowIfNull(slot);
        if (!slot.IsLive)
        {
            throw new InvalidOperationException("Only a live model learns; this slot is a frozen version.");
        }
        if (rows < 0 || features.Length < rows * slot.InputCount || targets.Length < rows * slot.OutputCount ||
            (!weights.IsEmpty && weights.Length < rows))
        {
            throw new ArgumentException($"{rows} rows need {rows * slot.InputCount} features, {rows * slot.OutputCount} targets and 0 or {rows} weights.");
        }
        if (rewards && weights.IsEmpty)
        {
            throw new ArgumentException("Rewards need one per row.");
        }
        if (Refusal(features.Span[..(rows * slot.InputCount)], targets.Span[..(rows * slot.OutputCount)],
                weights.IsEmpty ? default : weights.Span[..rows], rewards) is { } why)
        {
            throw new ArgumentException(why);
        }
        if (rows > 0)
        {
            Observes.Add(new ObserveItem(slot, features, targets, rows, weights, rewards));
        }
    }

    /// <summary>
    /// Why observations cannot be learned from, or null: every feature and target must be finite, every weight
    /// finite and not negative, every reward finite. One bad value would otherwise poison the replay buffer and
    /// the weights trained from it.
    /// </summary>
    public static string? Refusal(ReadOnlySpan<float> features, ReadOnlySpan<float> targets, ReadOnlySpan<float> weights, bool rewards)
    {
        if (!AllFinite(features))
        {
            return "a feature is not a finite number";
        }
        if (!AllFinite(targets))
        {
            return "a target is not a finite number";
        }
        if (!AllFinite(weights))
        {
            return rewards ? "a reward is not a finite number" : "a weight is not a finite number";
        }
        if (!rewards)
        {
            foreach (float w in weights)
            {
                if (w < 0)
                {
                    return "a weight is negative";
                }
            }
        }
        return null;
    }

    private static bool AllFinite(ReadOnlySpan<float> v)
    {
        foreach (float x in v)
        {
            if (!float.IsFinite(x))
            {
                return false;
            }
        }
        return true;
    }

    public void Clear()
    {
        Predicts.Clear();
        Observes.Clear();
        Trains.Clear();
        TrainAll = false;
    }

    public bool IsEmpty => Predicts.Count == 0 && Observes.Count == 0 && Trains.Count == 0 && !TrainAll;

    /// <summary>Adds another tick's work to this one (the host combining callers).</summary>
    internal void AddFrom(MicroTick other)
    {
        Predicts.AddRange(other.Predicts);
        Observes.AddRange(other.Observes);
        Trains.AddRange(other.Trains);
        TrainAll |= other.TrainAll;
    }

    internal readonly record struct PredictItem(MicroSlot Slot, ReadOnlyMemory<float> Features, int Rows, Memory<float> Outputs);

    internal readonly record struct ObserveItem(MicroSlot Slot, ReadOnlyMemory<float> Features, ReadOnlyMemory<float> Targets, int Rows,
        ReadOnlyMemory<float> Weights, bool Rewards);
}
