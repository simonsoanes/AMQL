using Amql.Merge;

namespace Amql.Server;

// ── A LoRA trained on the engine and weights this model serves from (AdapterRunRoutes, "hot": true) ─────────
//
// Its device work runs as guest turns of the batch scheduler (BatchScheduler.Guest.cs), as a dynamic bake's does, so
// requests go on between them. The LoRAs a model serves are merged into its weights, so what it trains over is what
// the model runs. Weights that change meanwhile end the run: what it would write was trained over others.

/// <summary>A hot training run's hold on its model: <see cref="Lease"/> is the engine lent to the trainer. Disposed
/// when the run has ended and given back what it held on the device.</summary>
internal sealed class HotTraining : IDisposable
{
    private readonly ModelHost _host;
    private readonly CancellationTokenSource _cancel;
    private readonly ManualResetEventSlim _ended = new(false);
    private readonly int _weights;
    private bool _told;

    internal HotTraining(ModelHost host, double share, int weights, CancellationTokenSource cancel)
    {
        _host = host;
        _cancel = cancel;
        _weights = weights;
        var batch = host.Generator!.Batch!;
        Lease = new LoraEngineLease(batch.Engine, host.Generator.Plan, work => batch.GuestTurn(() =>
        {
            work();
            // Asked in the turn, where no swap can run, and after the work, so the turn that frees the trainer's
            // LoRA always does.
            if (!_told && host.WeightsVersion != _weights)
            {
                _told = true;
                throw new MergeException("the model's weights changed while the run trained over them (a LoRA was applied or removed, or its " +
                    "container updated): run it again over what the model serves now");
            }
        }, share, training: true, stop: cancel.Token));
    }

    public LoraEngineLease Lease { get; }

    /// <summary>Asks the run to stop and waits for it to give the engine back.</summary>
    internal bool Stop(TimeSpan patience)
    {
        try
        {
            _cancel.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // ended
        }
        return _ended.Wait(patience);
    }

    public void Dispose()
    {
        _host.EndHotTraining(this);
        _ended.Set();
    }
}

public sealed partial class ModelHost
{
    private readonly object _hotLock = new();
    private HotTraining? _hot;
    private int _weightsVersion;

    /// <summary>Counts the changes to the weights being served; it moves inside the swap's device turn.</summary>
    internal int WeightsVersion => Volatile.Read(ref _weightsVersion);

    /// <summary>Why no LoRA can be trained on the engine this model serves from, or null when one can.</summary>
    public string? HotTrainingRefusal =>
        Generator is null ? "only a chat model trains a LoRA"
        : Generator.Batch is not { } batch ? $"requests run one at a time ({Generator.BatchRefusal ?? "no device engine"}): training on the served engine shares the batch scheduler"
        : batch.Engine.LoraTrainingRefusal;

    /// <summary>Whether a hot training run holds the engine.</summary>
    internal bool HotTrains
    {
        get
        {
            lock (_hotLock)
            {
                return _hot is not null;
            }
        }
    }

    /// <summary>Lends the engine to one hot training run, whose device work takes at most <paramref name="share"/> of
    /// the device's time while requests run. <paramref name="weights"/> is the <see cref="WeightsVersion"/> its LoRAs
    /// were read at: the run ends when the weights are others. Unloading the model cancels it through <paramref name="cancel"/>.</summary>
    internal HotTraining BeginHotTraining(double share, int weights, CancellationTokenSource cancel)
    {
        lock (_hotLock)
        {
            if (Disposed || _publishing)
            {
                throw new ApiException(409, $"{Id} is being unloaded", code: "model_not_loaded", param: "over");
            }
            if (HotTrainingRefusal is { } refusal)
            {
                throw new ApiException(409, $"{Id} cannot be trained while it serves: {refusal}", code: "hot_training_refused", param: "hot");
            }
            if (_hot is not null)
            {
                throw new ApiException(409, $"{Id} is being trained already", code: "training_busy");
            }
            return _hot = new HotTraining(this, share, weights, cancel);
        }
    }

    internal void EndHotTraining(HotTraining training)
    {
        lock (_hotLock)
        {
            if (ReferenceEquals(_hot, training))
            {
                _hot = null;
            }
        }
    }

    // Before the batch scheduler goes: the run is cancelled and its LoRA and sequence freed.
    private void StopHotTraining()
    {
        HotTraining? hot;
        lock (_hotLock)
        {
            hot = _hot;
        }
        if (hot?.Stop(TimeSpan.FromMinutes(2)) == false)
        {
            ServerApp.Log($"{Id}: the training on it did not stop within two minutes of being cancelled; unloading anyway");
        }
    }
}
