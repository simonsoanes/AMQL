using Amql.Inference;

namespace Amql.Server;

internal sealed record Generation(string Fingerprint, TrainedWeights? Weights);
internal sealed record Publication(Generation Before, int Version, TrainedWeights? Next);

public sealed partial class ModelHost
{
    private bool _publishing;
    private (string Current, Generation Prior)? _history;

    internal (string Current, string? Previous, WeightPatch? Patch, string? Run) GenerationStatus()
    {
        lock (_loraLock) return (Fingerprint, Prior?.Fingerprint, _trained, _trainedRun);
    }

    private Generation? Prior
    {
        get { lock (_loraLock) return _history is { } h && h.Current == Fingerprint ? h.Prior : null; }
    }

    internal void Remember(Generation before)
    {
        lock (_loraLock) _history = (Fingerprint, before);
    }

    internal void Publishing(bool begin)
    {
        lock (_hotLock)
        {
            if (begin && (Disposed || _publishing || _inSitu is not null || _hot is not null))
                throw new ApiException(409, $"{Id} is busy or unloading", code: "training_busy");
            _publishing = begin;
        }
    }

    internal Publication? PreparePublication(InSituStart? start, string? run, WeightPatch? patch, bool rollback)
    {
        lock (_loraLock)
        {
            if (Disposed || (start is not null && start.Version != WeightsVersion) ||
                IdentityOf(_weightPath) != ContainerIdentity) throw Changed();
            var before = new Generation(Fingerprint, TrainedStateUnlocked());
            TrainedWeights? next = null;
            if (rollback)
            {
                var prior = Prior ?? throw new ApiException(409, "No previous generation is available.", code: "no_previous_generation");
                next = prior.Weights;
            }
            else if (start is not null)
            {
                var merged = WeightPatch.Retrained(_trained, patch!, start.Loras);
                if (merged is not null) next = new TrainedWeights(run!, merged, ContainerIdentity);
            }
            else if (_trained is null) return null;
            return new Publication(before, WeightsVersion, next);
        }
    }

    internal ApiException Changed() => new(409, $"{Id}'s weights changed before publication", code: "weights_changed");

    internal void CheckPublication(Publication p)
    {
        if (Disposed || WeightsVersion != p.Version || Fingerprint != p.Before.Fingerprint) throw Changed();
    }

    internal TrainedChange Exclusive(Publication p, bool reload)
    {
        lock (_loraLock)
        {
            CheckPublication(p);
            var change = SwapTrained(p.Next?.Patch, p.Next?.Run, reload);
            if (!change.Reload)
            {
                if (Generator?.Batch is { } batch) ReopenGenerationCaches(batch);
                Remember(p.Before);
            }
            return change;
        }
    }

    internal ModelHost? Fork(Publication p)
    {
        lock (_loraLock)
        {
            CheckPublication(p);
            if (p.Before.Weights?.Run == p.Next?.Run && p.Before.Weights?.Patch.ContentId == p.Next?.Patch.ContentId)
                return null; // never open two writers in the same generation directory
            if (Distributed || _dynamic is not null || _weightPath != Path || ContainerIdentity == "none/none" ||
                Generator?.Batch is not { } batch || batch.HasRetiredStores || WeightSwapRefusal is not null || WeightStore is not { } store ||
                Widened(p.Next?.Patch, store).Count != 0 || Widened(_trained, store).Count != 0 ||
                batch.NoRoomFor(batch.Engine.EstimateGenerationBytes(ServedPatch(_loras, p.Next?.Patch)) + (512L << 20)) is not null)
                return null;

            ModelHost? child = null;
            try
            {
                child = LoadGeneration(Id, Path, AdapterDirs, OwnDefaults, KvDir, Context, sessions: null,
                    loras: LoraSpecs, trained: p.Next, previousEngine: batch.Engine);
                if (child.Generator?.Batch is not { } created || created.Engine.SharedWeightBytes == 0 ||
                    child.ContainerIdentity != ContainerIdentity || child._trained != p.Next?.Patch ||
                    child.Capabilities != Capabilities || child.Fingerprint != StateFingerprint.Of(ContainerIdentity,
                        Entails.Select(a => (a.Name, a.Sha256)), Prints(_loras, p.Next?.Patch, p.Next?.Run))) return null;
                child.ContainerFolder = ContainerFolder;
                child.Apply(Settings);
                child._weightsVersion = p.Version + 1;
                child.Remember(p.Before);
                var ready = child;
                child = null;
                return ready;
            }
            catch (Exception ex) when (ex is InvalidOperationException or OutOfMemoryException or IOException)
            {
                ServerApp.Log($"{Id}: waiting for readers before publication ({ex.Message})");
                return null;
            }
            finally { child?.Dispose(); }
        }
    }
}

public sealed partial class ModelRegistry
{
    internal TrainedChange? TryPublish(ServedModel m, ModelHost host, Publication p)
    {
        void Check()
        {
            if (m.Removed || m.Held is not null || m.State != ModelState.Loaded || m.Host != host)
                throw host.Changed();
            host.CheckPublication(p);
        }

        ModelLease pin;
        lock (m.Sync)
        {
            Check();
            if (m.InFlight == 0 || m.Retired is not null) return null;
            m.InFlight++;
            pin = new ModelLease(this, m, host);
        }
        using (pin)
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var child = host.Fork(p);
            if (child is null) return null;
            try
            {
                Share(child);
                var swap = new WeightSwap("generation", clock.Elapsed, TimeSpan.Zero, null,
                    Bytes: child.Generator!.Batch!.Engine.SharedWeightBytes);
                var result = new TrainedChange(swap, false, p.Next);
                lock (m.Sync)
                {
                    Check();
                    // All leases already counted, including our pin, belong to the old host.
                    m.Retired = host;
                    m.RetiredReaders = m.InFlight;
                    m.Host = child;
                    m.Notes = child.Notes;
                    m.Capabilities = child.Capabilities;
                }
                return result;
            }
            catch { child.Dispose(); throw; }
        }
    }
}
