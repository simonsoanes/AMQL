using Amql.Entail;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Server;

// ── Adapters added and removed while the model serves (docs/server.md, "Adapters at run time") ──────
//
// Entail adapters run beside the model: a new one is read and put in the live set, and every reply admitted
// after that runs it; replies already running keep the set they began with. Taking one out is the same.
//
// A LoRA adapter changes the weights. The model's weights are rebuilt as the stored ones plus the sum of every
// LoRA's scale · B · A (a weight patch over the store; the container is never rewritten) and put in place
// between two steps, as a container update is (ModelHost.SwapWeights). Taking one out rebuilds without it, so
// the stored weights come back exactly. Kept prompt states are dropped with each change, since they were
// computed with the other weights.

/// <summary>A LoRA adapter of a model's settings: its directory and the weight its update is added at.</summary>
public sealed record LoraSpec(string Path, double Weight = 1.0);

/// <summary>What a change to a model's adapters did.</summary>
public sealed record AdapterChange(string Kind, string Name, bool Replaced, WeightSwap? Swap);

public sealed partial class ModelHost
{
    private RequestAdapterPool? _requestAdapters;

    /// <summary>The adapters loaded because a request named them (RequestAdapters.cs).</summary>
    internal RequestAdapterPool RequestAdapters => LazyInitializer.EnsureInitialized(ref _requestAdapters, () => new RequestAdapterPool(this));

    /// <summary>The registry's entry for this model, which lists the adapters it has and does not run; set when the
    /// entry takes this host.</summary>
    internal ServedModel? Served { get; set; }

    // The LoRAs in the weights now, in the order they were added; changed only under _loraLock.
    private List<(LoraAdapter Adapter, double Weight)> _loras = new();
    private readonly object _loraLock = new();

    // The store the weights are built from now: the loaded container's, or the last update's.
    private OperandStore? _weightStore;

    // The container the weights are read from now: the loaded one's, or the last update's (its identity
    // changes with the weights, since index.json records the segment hashes).
    private string _weightPath = "";

    private volatile string _fingerprint = "";
    private volatile string _containerIdentity = "none/none";

    /// <summary>The model's state fingerprint (<c>amql-&lt;24 hex&gt;</c>): its container identity plus its
    /// adapters. Read per reply chunk (a volatile read, no hashing or locking on the token path); recomputed
    /// only when the adapters or the weights change.</summary>
    public string Fingerprint => _fingerprint;

    /// <summary>The container identity the fingerprint rests on (<see cref="Amql.Inference.Distributed.TpIdentity"/>):
    /// two models serve the same container exactly when these are equal and not "none/none". Published with
    /// the fingerprint, at load and whenever the adapters or the weights change.</summary>
    public string ContainerIdentity => _containerIdentity;

    // Recomputes the fingerprint from the container identity and the adapters now. Called at load and after
    // an Entail change; takes _loraLock reentrantly (Monitor) when called inside a LoRA change. A LoRA change
    // and a container update publish it inside the weight swap's device turn instead (see SwapLoras).
    internal void Refingerprint()
    {
        string identity = IdentityOf(_weightPath);
        _containerIdentity = identity;
        _fingerprint = FingerprintOf(identity);
    }

    // The fingerprint for the adapters now over this container identity. The identity is read defensively:
    // a fingerprint must never fail a load, a weight swap or an adapter change.
    private string FingerprintOf(string identity)
    {
        List<(string Name, string? Sha256, double Weight)> loras;
        lock (_loraLock)
        {
            loras = Prints(_loras, _trained, _trainedRun).ToList();
        }
        return StateFingerprint.Of(identity, Entails.Select(a => (a.Name, a.Sha256)), loras);
    }

    // The container identity cluster nodes compare (TpIdentity.Of). A model whose container index is gone, or
    // that was never read from a container folder, has identity "none/none" — the same "none" placeholder
    // TpIdentity gives a missing file — so its fingerprint rests on its adapters alone. TpIdentity.Of throws
    // (FileNotFound/DirectoryNotFound) reading a missing index for its graph; its existing callers keep that.
    private static string IdentityOf(string path)
    {
        try
        {
            return Amql.Inference.Distributed.TpIdentity.Of(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return "none/none";
        }
    }

    /// <summary>The LoRA adapters in the weights, with their weights, directories and file hashes.</summary>
    public IReadOnlyList<(string Name, string Dir, double Weight, string? Sha256)> Loras
    {
        get
        {
            lock (_loraLock)
            {
                return _loras.Select(l => (l.Adapter.Name, l.Adapter.Dir, l.Weight, l.Adapter.Sha256)).ToList();
            }
        }
    }

    /// <summary>The LoRAs as a model's settings write them, for loading it again.</summary>
    public IReadOnlyList<LoraSpec> LoraSpecs => Loras.Select(l => new LoraSpec(l.Dir, l.Weight)).ToList();

    /// <summary>The Entail adapters beside the model, in the order they rule: name, directory and the hash of
    /// its files as loaded. A model served a request at a time has them fixed at load (no live set).</summary>
    public IReadOnlyList<(string Name, string Dir, string? Sha256)> Entails =>
        Generator?.Live is { } live
            ? live.Current.Select(a => (a.Name, a.Dir, a.Sha256)).ToList()
            : AdapterNames.Zip(AdapterDirs, (n, d) => (Name: n, Dir: d, Sha256: AdapterFiles.Sha256Of(ShippedAdapters.Resolve(d, Path)))).ToList();

    /// <summary>Why Entail adapters cannot be changed while the model serves, or null when they can.</summary>
    public string? EntailChangeRefusal =>
        Generator is null ? "only a chat model runs adapters"
        : Generator.Live is null ? $"requests run one at a time ({Generator.BatchRefusal}), and that path's adapters are fixed at load"
        : null;

    /// <summary>Why LoRA adapters cannot be changed while the model serves, or null when they can.</summary>
    public string? LoraChangeRefusal =>
        Generator is null ? "only a chat model takes LoRA adapters while it serves"
        : !Distributed ? WeightSwapRefusal
        : Generator.Batch is not { } batch ? "only a model served by the batch scheduler swaps its weights in place"
        : batch.LoraSwapRefusal;   // a distributed model's LoRA change goes to every node (GpuEngine.ShardPatch.cs)

    /// <summary>Reads the Entail adapter in <paramref name="dir"/> and runs it beside the model from the next
    /// reply admitted, in place of one of the same name.</summary>
    public AdapterChange AddEntail(string name, string dir)
    {
        if (EntailChangeRefusal is { } refusal)
        {
            throw new InvalidOperationException(refusal);
        }
        var root = EntailAdapterRunner.Load(dir, Path);
        try
        {
            // As at load: an adapter the batch cannot copy per reply is refused before it is in the set.
            root.Sibling().Dispose();
        }
        catch
        {
            root.Dispose();
            throw;
        }
        bool replaced = Generator!.Live!.Put(new SharedAdapter(name, dir, root));
        Refingerprint();
        return new AdapterChange("entail", name, replaced, null);
    }

    /// <summary>Stops running the Entail adapter called <paramref name="name"/> for replies admitted from now;
    /// false when there is none.</summary>
    public bool RemoveEntail(string name)
    {
        if (EntailChangeRefusal is { } refusal)
        {
            throw new InvalidOperationException(refusal);
        }
        bool removed = Generator!.Live!.Remove(name);
        if (removed)
        {
            Refingerprint();
        }
        return removed;
    }

    /// <summary>Writes the Hugging Face PEFT LoRA in <paramref name="from"/> as an amql-lora-v1 adapter for this
    /// model's weights in <paramref name="to"/>.</summary>
    public PeftConversion ConvertPeft(string from, string to)
    {
        lock (_loraLock)
        {
            var store = _weightStore ?? _store ?? throw new InvalidOperationException(LoraChangeRefusal ?? "this model has no stored weights");
            return PeftLora.Convert(from, to, store, Id);
        }
    }

    /// <summary>Adds the LoRA in <paramref name="dir"/> to the weights at <paramref name="weight"/> (in place of
    /// one of the same name) while the model serves.</summary>
    public AdapterChange AddLora(string name, string dir, double weight)
    {
        var lora = LoraAdapter.Load(dir, name);
        lock (_loraLock)
        {
            if (LoraChangeRefusal is { } refusal)
            {
                throw new InvalidOperationException(refusal);
            }
            var store = _weightStore ?? _store!;
            lora.ValidateAgainst(store);
            lora.ValidateLiveMerge(store);   // refuse a quantised target before any weights are built
            var next = _loras.ToList();
            int at = next.FindIndex(l => l.Adapter.Name == name);
            if (at >= 0)
            {
                next[at] = (lora, weight);
            }
            else
            {
                next.Add((lora, weight));
            }
            var swap = SwapLoras(store, next);   // publishes the new fingerprint as the weights apply
            return new AdapterChange("lora", name, at >= 0, swap);
        }
    }

    /// <summary>Takes the LoRA called <paramref name="name"/> out of the weights; null when there is none.</summary>
    public AdapterChange? RemoveLora(string name)
    {
        lock (_loraLock)
        {
            int at = _loras.FindIndex(l => l.Adapter.Name == name);
            if (at < 0)
            {
                return null;
            }
            if (LoraChangeRefusal is { } refusal)
            {
                throw new InvalidOperationException(refusal);
            }
            var next = _loras.ToList();
            next.RemoveAt(at);
            var swap = SwapLoras(_weightStore ?? _store!, next);   // publishes the new fingerprint as the weights apply
            return new AdapterChange("lora", name, false, swap);
        }
    }

    // Under _loraLock: the weights rebuilt from the store with exactly these LoRAs, put in place; the list is
    // kept only when they are (a failure leaves the old weights and the old list, or throws past a reload).
    private WeightSwap SwapLoras(OperandStore store, List<(LoraAdapter Adapter, double Weight)> next)
    {
        // The new fingerprint is published inside the swap's device turn, at the instant the weights apply.
        // The staged swap builds the new weights beside the old (replies still run the old ones), then applies
        // them in one device turn that holds the device gate, so the batch thread cannot step during it. The
        // first token computed with the new weights is after that turn; publishing here (not after SwapWeights
        // returns, when the batch thread may already have stepped) means that token's chunk carries the new
        // value — "the new value from the chunk where it changed". Computed ahead from next, so the device turn
        // itself does no hashing or file reads.
        string identity = IdentityOf(_weightPath);
        // Weights trained in the server and not saved stay beside the LoRAs (ModelHost.InSitu.cs).
        string fingerprint = StateFingerprint.Of(identity, Entails.Select(a => (a.Name, a.Sha256)), Prints(next, _trained, _trainedRun));
        var swap = Generator!.Batch!.SwapWeights(Generator.Weights.Over(store, ServedPatch(next, _trained)), store,
            () => { _containerIdentity = identity; _fingerprint = fingerprint; Interlocked.Increment(ref _weightsVersion); });
        _loras = next;
        _dynamic?.WeightsChanged();
        return swap;
    }

    /// <summary>The store the weights are built from now (the last update's, else the loaded container's).</summary>
    internal OperandStore? WeightStore => _weightStore ?? _store;

    private DynamicAdapterHost? _dynamic;
    private bool _dynamicTried;
    private readonly object _dynamicLock = new();

    /// <summary>
    /// The model's dynamic adapters (docs/server.md, "Dynamic adapters"), opened the first time they are asked
    /// for: null for a model that does not chat, when the mode (its own <c>"dynamic_adapters"</c>, else the
    /// server's) is off, or when the store could not be opened (logged once).
    /// </summary>
    internal DynamicAdapterHost? DynamicAdapters(ServerSettings settings)
    {
        if (_dynamicTried || Disposed)
        {
            return _dynamic;
        }
        lock (_dynamicLock)
        {
            if (_dynamicTried || Disposed)
            {
                return _dynamic;
            }
            try
            {
                var mode = DynamicAdapterHost.ModeOf(Defaults.DynamicAdapters) ?? settings.DynamicAdapters.Mode;
                if (mode != DynamicAdapterMode.Off && Generator is not null)
                {
                    var dynamic = settings.DynamicAdapters with
                    {
                        Candidates = DynamicAdapterHost.CandidatesOf(Defaults.DynamicCandidates) ?? settings.DynamicAdapters.Candidates,
                        CollectAfter = Defaults.DynamicCollectAfter ?? settings.DynamicAdapters.CollectAfter,
                        Examples = Defaults.DynamicExamples ?? settings.DynamicAdapters.Examples,
                    };
                    _dynamic = new DynamicAdapterHost(this, mode, dynamic, DynamicAdapterHost.OpenRoot(settings, Id, ContainerFolder), settings);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
            {
                ServerApp.Log($"{Id}: dynamic adapters are off: their store could not be opened ({e.Message})");
            }
            _dynamicTried = true;
            return _dynamic;
        }
    }
}
