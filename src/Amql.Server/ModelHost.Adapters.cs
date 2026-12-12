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
    // The LoRAs in the weights now, in the order they were added; changed only under _loraLock.
    private List<(LoraAdapter Adapter, double Weight)> _loras = new();
    private readonly object _loraLock = new();

    // The store the weights are built from now: the loaded container's, or the last update's.
    private OperandStore? _weightStore;

    // The container the weights are read from now: the loaded one's, or the last update's (its identity
    // changes with the weights, since index.json records the segment hashes).
    private string _weightPath = "";

    private volatile string _fingerprint = "";

    /// <summary>The model's state fingerprint (<c>amql-&lt;24 hex&gt;</c>): its container identity plus its
    /// adapters. Read per reply chunk (a volatile read, no hashing or locking on the token path); recomputed
    /// only when the adapters or the weights change.</summary>
    public string Fingerprint => _fingerprint;

    // Recomputes the fingerprint from the container identity and the adapters now. Called at load and after
    // every adapter or weight change; takes _loraLock reentrantly (Monitor) when called inside a LoRA change.
    internal void Refingerprint()
    {
        List<(string Name, string? Sha256, double Weight)> loras;
        lock (_loraLock)
        {
            loras = _loras.Select(l => (l.Adapter.Name, l.Adapter.Sha256, l.Weight)).ToList();
        }
        _fingerprint = StateFingerprint.Of(Amql.Inference.Distributed.TpIdentity.Of(_weightPath),
            Entails.Select(a => (a.Name, a.Sha256)), loras);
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
    public string? LoraChangeRefusal => Generator is null ? "only a chat model takes LoRA adapters while it serves" : WeightSwapRefusal;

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
            var swap = SwapLoras(store, next);
            Refingerprint();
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
            var swap = SwapLoras(_weightStore ?? _store!, next);
            Refingerprint();
            return new AdapterChange("lora", name, false, swap);
        }
    }

    // Under _loraLock: the weights rebuilt from the store with exactly these LoRAs, put in place; the list is
    // kept only when they are (a failure leaves the old weights and the old list, or throws past a reload).
    private WeightSwap SwapLoras(OperandStore store, List<(LoraAdapter Adapter, double Weight)> next)
    {
        var swap = Generator!.Batch!.SwapWeights(Generator.Weights.Over(store, LoraAdapter.Compose(next)), store);
        _loras = next;
        return swap;
    }
}
