using Amql.Cli;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Server;

// ── A model trained in the server's process, from the weights it serves (docs/remote-training.md, "Training the
// loaded model") ───────────────────────────────────────────────────────────────────────────────────────────────
//
// The run reads the open container and store and starts from the patch the model serves over them (its LoRAs and
// training applied before and not yet saved); the model goes on serving meanwhile. Its result is kept as a patch over
// the store beside the LoRAs, "trained", and put in place of the served weights the way a LoRA change is
// (BatchScheduler.SwapWeights): built beside the old weights when the device has room and copied over between two
// steps, else built over them holding the device meanwhile. A container update brings new weights, so it ends the
// trained patch (saved first with a fold: POST /amql/containers/{name}/fold with "trained": true).

/// <summary>A run training a model in the server's process: its hold on the model, which an unload stops and waits for.</summary>
internal sealed class InSituTraining : IDisposable
{
    private readonly ModelHost _host;
    private readonly CancellationTokenSource _cancel;
    private readonly ManualResetEventSlim _ended = new(false);
    private readonly object _sync = new();
    private Action? _afterEnd;
    private bool _over;

    internal InSituTraining(ModelHost host, string run, CancellationTokenSource cancel)
    {
        _host = host;
        Run = run;
        _cancel = cancel;
    }

    public string Run { get; }

    /// <summary>Asks the run to pause (a checkpoint at the end of its step) and waits for it to end.</summary>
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

    /// <summary>Runs <paramref name="then"/> once the run has ended: now when it has, else on the run's thread as it
    /// lets go of the model. For what must not happen while the run still reads the model's weights.</summary>
    internal void AfterEnd(Action then)
    {
        lock (_sync)
        {
            if (!_over)
            {
                _afterEnd += then;
                return;
            }
        }
        then();
    }

    public void Dispose()
    {
        Action? then;
        lock (_sync)
        {
            if (_over)
            {
                return;
            }
            _over = true;
            then = _afterEnd;
            _afterEnd = null;
        }
        _host.EndInSitu(this);
        _ended.Set();
        then?.Invoke();
    }
}

/// <summary>Weights trained in the server and not saved: the run, its patch over the container's weights, and the
/// container identity they were trained over (a load over other weights drops them).</summary>
public sealed record TrainedWeights(string Run, WeightPatch Patch, string Identity);

/// <summary>How trained weights went in: by a swap while the model served, or (<paramref name="Reload"/>) not yet,
/// since this model cannot swap its weights, or not these (<paramref name="NotSwapped"/> says why): they go in when
/// it is loaded again with <paramref name="Next"/>. <paramref name="Restored"/>: the swap failed part-way and the
/// model is loaded again with the weights it had (<paramref name="Next"/>), so nothing was applied.</summary>
internal sealed record TrainedChange(WeightSwap? Swap, bool Reload, TrainedWeights? Next, string? NotSwapped = null, bool Restored = false);

/// <summary>What a run over a served model starts from: the weights' container and store (held open by the model),
/// the patch it serves over them, the LoRAs' part of it, and the weights' version then.</summary>
internal sealed record InSituStart(string Path, Vindex3Container Container, OperandStore Store, WeightPatch? Served, WeightPatch? Loras, int Version)
{
    internal string Fingerprint { get; init; } = "";
    internal string? PreviousRun { get; init; }
    internal (string Name, string? Hash, double Weight)[] Adapters { get; init; } = [];
    internal Func<OperandRef, int, int, bool, WeightPatchEntry?, GpuEngine.FrozenBuffer?>? Borrow { get; init; }
    public ServedTrainSource Source(CancellationToken stop, string promotion, double minimumGain,
        Amql.Inference.Scheduling.GpuGovernor? governor = null, double? maxValidationLossIncrease = null) => new()
    {
        Container = Container, Store = Store, Start = Served, Stop = stop, Borrow = Borrow, Governor = governor,
        Promotion = promotion, MinimumGain = minimumGain, MaxValidationLossIncrease = maxValidationLossIncrease,
        Fingerprint = Fingerprint, OriginalGeneration = Version >= 0,
    };
}

public sealed partial class ModelHost
{
    // Weights trained here and applied, not saved to the container: a patch over the weight store, applied beside
    // the LoRAs; changed only under _loraLock, published (with the fingerprint) inside the swap's device turn.
    private WeightPatch? _trained;
    private string? _trainedRun;
    private InSituTraining? _inSitu;

    /// <summary>The run whose trained weights the model serves and has not saved to its container; null for none.</summary>
    public string? TrainedRun
    {
        get
        {
            lock (_loraLock)
            {
                return _trainedRun;
            }
        }
    }

    /// <summary>The trained weights as an unload keeps them for the next load (null for none).</summary>
    internal TrainedWeights? TrainedState
    {
        get
        {
            lock (_loraLock)
            {
                return _trained is null ? null : new TrainedWeights(_trainedRun ?? "", _trained, IdentityOf(_weightPath));
            }
        }
    }

    /// <summary>The trained patch the model serves over its container (null for none), for saving it.</summary>
    internal WeightPatch? TrainedPatch
    {
        get
        {
            lock (_loraLock)
            {
                return _trained;
            }
        }
    }

    /// <summary>Why this model cannot be trained in the server's process, or null when it can.</summary>
    public string? InSituRefusal =>
        Generator is null ? "only a model that generates text is trained"
        : Distributed ? "it runs across nodes: train its container in a run of its own (\"container\")"
        : null;

    /// <summary>Whether a run is training it in the server's process (it is not unloaded for being idle meanwhile).</summary>
    internal bool TrainsInSitu
    {
        get
        {
            lock (_hotLock)
            {
                return _inSitu is not null;
            }
        }
    }

    /// <summary>Takes the model for one run in the server's process; unloading it cancels the run through
    /// <paramref name="cancel"/> (a pause, with a checkpoint) and waits for it.</summary>
    internal InSituTraining BeginInSitu(string run, CancellationTokenSource cancel)
    {
        lock (_hotLock)
        {
            if (Disposed || _publishing)
            {
                throw new ApiException(409, $"{Id} is being unloaded", code: "model_not_loaded", param: "over");
            }
            if (InSituRefusal is { } refusal)
            {
                throw new ApiException(409, $"{Id} cannot be trained in the server: {refusal}", code: "in_situ_refused", param: "over");
            }
            if (_inSitu is not null || _hot is not null)
            {
                throw new ApiException(409, $"{Id} is being trained already", code: "training_busy");
            }
            return _inSitu = new InSituTraining(this, run, cancel);
        }
    }

    internal void EndInSitu(InSituTraining training)
    {
        lock (_hotLock)
        {
            if (ReferenceEquals(_inSitu, training))
            {
                if (Generator?.Batch is { } batch) batch.FrozenBorrowed = false;
                _inSitu = null;
            }
        }
    }

    /// <summary>How long an unload waits for a run over the model to pause before it leaves the model's memory to
    /// the run (see <see cref="StopInSitu"/>).</summary>
    internal static TimeSpan InSituPatience { get; set; } = TimeSpan.FromMinutes(5);

    // Before the engines go: the run is paused and given time to save its checkpoint. The run that has not ended by
    // then is returned: it still reads the model's container and store, and on a GPU the engine's own weight buffers
    // (the frozen rows it borrowed), so none of them may be freed under it. The caller frees them when it ends.
    private InSituTraining? StopInSitu()
    {
        InSituTraining? run;
        lock (_hotLock)
        {
            run = _inSitu;
        }
        return run is null || run.Stop(InSituPatience) ? null : run;
    }

    /// <summary>What a run over this model starts from: the weights it serves now.</summary>
    internal InSituStart InSituSource()
    {
        lock (_loraLock)
        {
            var loras = LoraAdapter.Compose(_loras);
            Vindex3Container container;
            lock (_swapped)
            {
                container = _swapped.Count > 0 ? _swapped[^1].Container : _container;
            }
            return new InSituStart(_weightPath, container, WeightStore ?? throw new InvalidOperationException($"{Id} has no weight store"),
                WeightPatch.Sum(_trained, loras), loras, WeightsVersion)
            {
                Fingerprint = Fingerprint, PreviousRun = _trainedRun,
                Adapters = _loras.Select(l => (l.Adapter.Name, l.Adapter.Sha256, l.Weight)).ToArray(),
                Borrow = BorrowFrom(WeightsVersion),
            };
        }
    }

    private Func<OperandRef, int, int, bool, WeightPatchEntry?, GpuEngine.FrozenBuffer?>? BorrowFrom(int version)
    {
        if (Generator?.Batch is not { } batch || Environment.GetEnvironmentVariable("AMQL_SHARE_FROZEN") == "0")
            return null;
        return (operand, rows, cols, native, expected) =>
        {
            // All local swaps enter under this same lock. A swap before the
            // first loan just makes the rest of this load take private copies.
            lock (_loraLock)
            {
                if (version != WeightsVersion || WeightStore is not { } store) return null;
                var buffer = batch.Engine.FrozenRows(store, operand, rows, cols, native, expected);
                if (buffer.HasValue) batch.FrozenBorrowed = true;
                return buffer;
            }
        };
    }

    // Under _loraLock: as TrainedState.
    private TrainedWeights? TrainedStateUnlocked() =>
        _trained is null ? null : new TrainedWeights(_trainedRun ?? "", _trained, IdentityOf(_weightPath));

    /// <summary>The patch the model's weights are built with over the store: its trained weights and these LoRAs.</summary>
    private WeightPatch? ServedPatch(List<(LoraAdapter Adapter, double Weight)> loras, WeightPatch? trained) =>
        WeightPatch.Sum(trained, LoraAdapter.Compose(loras));

    /// <summary>The fingerprint's adapter list: the LoRAs, and the trained weights as one more (by run and patch).</summary>
    private static IEnumerable<(string Name, string? Sha256, double Weight)> Prints(List<(LoraAdapter Adapter, double Weight)> loras, WeightPatch? trained, string? run) =>
        loras.Select(l => (l.Adapter.Name, l.Adapter.Sha256, l.Weight))
            .Concat(trained is null ? [] : [("trained:" + run, (string?)trained.ContentId, 1.0)]);

    /// <summary>
    /// Puts a run's result in place of the served weights: <paramref name="trained"/> is what the run wrote, measured
    /// from the store, having started from <paramref name="start"/>. Refused (409 <c>weights_changed</c>) when the
    /// weights changed since the run started (a LoRA, a container update, another run): what it would put in place
    /// was trained over others. The swap holds the device only while it copies, when there is room beside the old
    /// weights; a model that cannot swap its weights while it serves answers <see cref="TrainedChange.Reload"/>: the
    /// caller loads it again with them (<see cref="ModelRegistry.ReloadTrainedAsync"/>), an outage. A model served
    /// by the batch scheduler is loaded again only when <paramref name="allowReload"/> says the request asked for
    /// it, and has room for it; otherwise 409 <c>reload_needed</c> or <c>reload_would_not_fit</c>, with the served
    /// weights untouched.
    /// </summary>
    internal TrainedChange ApplyTrained(string run, WeightPatch trained, InSituStart start, bool allowReload = false)
    {
        lock (_loraLock)
        {
            if (Disposed)
            {
                throw new ApiException(409, $"{Id} was unloaded while run '{run}' trained: its patch is kept in the run", code: "model_not_loaded");
            }
            if (WeightsVersion != start.Version)
            {
                throw new ApiException(409, $"{Id}'s weights changed while run '{run}' trained (a LoRA, a container update or another run): " +
                    "its patch is kept in the run; save it with a bake, or train again over what the model serves now", code: "weights_changed");
            }
            return SwapTrained(WeightPatch.Retrained(_trained, trained, start.Loras), run, allowReload);
        }
    }

    /// <summary>Takes the trained weights out of the served ones (back to the container's, with the LoRAs); null when
    /// it serves none. <paramref name="allowReload"/> as for <see cref="ApplyTrained"/>.</summary>
    internal TrainedChange? DiscardTrained(bool allowReload = false)
    {
        lock (_loraLock)
        {
            return _trained is null ? null : SwapTrained(null, null, allowReload);
        }
    }

    /// <summary>
    /// Why putting a run's result into this model would mean loading it again whatever the run trains, or null: a
    /// model on a GPU, served by the batch scheduler, whose weights cannot be swapped at all (expert stacks in host
    /// memory, say). Known before the run starts. A model not served by the batch scheduler (on the CPU, or with
    /// <c>--no-batch</c>) is always loaded again for trained weights, as documented, and answers null.
    /// </summary>
    internal string? AlwaysReloads => Generator?.Batch is null ? null : WeightSwapRefusal;

    // The matrices of a trained patch that the device holds in another form once they are changed: a matrix stored
    // plainly as BF16 or F32 keeps its form (WeightLoader.CanMergeLive, the rule a LoRA's targets are held to), one
    // stored in 4- or 8-bit blocks is held as its values, wider. A replacement in the stored form (Native) keeps
    // it. How many, the first, and at most how many bytes more they take (4 a value; what they take now is not
    // taken off, so this is an upper bound).
    private static (int Count, string? First, long Bytes) Widened(WeightPatch? patch, OperandStore store)
    {
        int count = 0;
        string? first = null;
        long bytes = 0;
        foreach (var entry in patch?.Entries ?? [])
        {
            if (entry.Native is not null || entry.Shape.Length != 2 || WeightLoader.CanMergeLive(store, entry.ObjectId, entry.TensorName, out _))
            {
                continue;
            }
            count++;
            first ??= $"'{entry.Key}', stored as {store.DtypeOf(entry.ObjectId, entry.TensorName)}";
            bytes += entry.Shape[0] * entry.Shape[1] * 4;
        }
        return (count, first, bytes);
    }

    // Under _loraLock.
    private TrainedChange SwapTrained(WeightPatch? trained, string? run, bool allowReload)
    {
        var next = trained is null ? null : new TrainedWeights(run ?? "", trained, IdentityOf(_weightPath));
        string what = trained is null ? "taking its trained weights out" : $"putting the weights run '{run}' trained into it";
        string ask = trained is null ? "DELETE with ?reload=true" : "start or resume the run with \"reload\": true";
        if (Generator?.Batch is not { } batch)
        {
            // Its weights are built once, at load (on the CPU, or with --no-batch): it is loaded again with these.
            return new TrainedChange(null, true, next, WeightSwapRefusal);
        }
        // From here a reload is an outage of a model on a GPU, and may need more of its memory: only when asked for.
        TrainedChange Reload(string why, long extra)
        {
            if (!allowReload)
            {
                throw new ApiException(409, $"{Id}: {what} needs the model loaded again, which was not asked for: {why}. " +
                    $"It serves what it served; to have it loaded again (requests wait meanwhile), {ask}", code: "reload_needed");
            }
            if (batch.NoRoomFor(extra) is { } noRoom)
            {
                throw new ApiException(409, $"{Id}: {what} needs the model loaded again ({why}), and it would not fit: {noRoom}. It serves what it served",
                    code: "reload_would_not_fit");
            }
            ServerApp.Log($"{Id}: {what} needs it loaded again ({why}): asked for, so it is");
            return new TrainedChange(null, true, next, why);
        }
        if (WeightSwapRefusal is { } refusal)
        {
            return Reload(refusal, 0);
        }
        var store = WeightStore!;
        // Matrices that change form with the patch (going in, or coming out): the new weights may then not fit the
        // engine's buffers. That is found for certain by building them beside the old ones, and never by building
        // over them, which finds it part-way.
        var (wider, firstWider, moreBytes) = Widened(trained, store);
        var (narrower, firstNarrower, _) = Widened(_trained, store);
        string identity = IdentityOf(_weightPath);
        string fingerprint = StateFingerprint.Of(identity, Entails.Select(a => (a.Name, a.Sha256)), Prints(_loras, trained, run));
        WeightSwap swap;
        try
        {
            swap = batch.SwapWeights(Generator.Weights.Over(store, ServedPatch(_loras, trained)), store,
                () => { _containerIdentity = identity; _fingerprint = fingerprint; Interlocked.Increment(ref _weightsVersion); },
                overwrite: wider + narrower == 0);
        }
        catch (WeightLayoutException e)
        {
            // The device cannot hold these weights in the buffers it has. Thrown before anything was written (they
            // were built beside the old ones, or not at all), so the old weights serve on.
            string why = wider > 0 ? $"{wider} of the matrices it changes are held wider on the device once changed ({firstWider}), so its weight buffers change size ({e.Message})"
                : narrower > 0 ? $"{narrower} of the matrices trained before are held wider on the device than stored ({firstNarrower}), so its weight buffers change size ({e.Message})"
                : $"its weight buffers would change ({e.Message})";
            return Reload(why, wider > 0 ? moreBytes : 0);
        }
        catch (WeightsMixedException e)
        {
            // Not expected: the weights were judged to keep their form, there was no room to build them beside the
            // old ones, and one did not fit. The engine must not serve as it is: the model is loaded again, with the
            // new weights when a reload was asked for and they fit, else with the weights it had.
            bool take = allowReload && batch.NoRoomFor(moreBytes) is null;
            ServerApp.Log($"{Id}: {what} failed part-way ({e.Message}): it is loaded again with {(take ? "the new weights" : "the weights it had")}");
            return take
                ? new TrainedChange(null, true, next, e.Message)
                : new TrainedChange(null, true, TrainedStateUnlocked(), e.Message, Restored: true);
        }
        _trained = trained;
        _trainedRun = trained is null ? null : run;
        _dynamic?.WeightsChanged();
        return new TrainedChange(swap, false, next);
    }
}
