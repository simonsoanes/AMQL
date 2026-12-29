using System.Text.Json;
using Amql.Entail;
using Amql.Inference;

namespace Amql.Server;

// ── Adapters a request names (docs/server.md, "Adapters chosen per request") ───────────────────────────────
//
//   "amql": {"lora": "<name>", "entail": ["<name>", ...], "keep_defaults": true}
//
// A request that names none runs what every request runs: the model's switched-on adapters, the Entail router's
// choice and the dynamic adapter of its prompt. One that names some may name the model's switched-on adapters and
// also those it has and does not run (switched off, or sent to it and never switched on: InactiveAdapters). A
// switched-off one is loaded the first time a request names it and stays loaded for the requests after, but it never
// runs for a request that does not name it.
//
// "entail": only the Entail adapters named run (the router does not choose); with "keep_defaults": true, those the
// request would run anyway run too and the named ones are added after them. "lora": the LoRA runs beside the weights
// (GpuEngine.LoadLora) for this request alone; the LoRAs merged into the weights always run. A sequence runs one LoRA
// beside the weights, so a named one takes the place of the prompt's dynamic adapter, and the prompt is read in full.
// A LoRA already merged into the weights is accepted as named and changes nothing.

/// <summary>What a request's <c>"amql"</c> object names.</summary>
internal sealed record RequestAdapterChoice(string? Lora, IReadOnlyList<string>? Entail, bool KeepDefaults)
{
    /// <summary>The choice in a request's body; null when it names no adapter. A field of the wrong type is a 400.</summary>
    public static RequestAdapterChoice? Read(JsonElement body)
    {
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("amql", out var own) || own.ValueKind != JsonValueKind.Object)
        {
            return null;
        }
        string? lora = null;
        if (own.TryGetProperty("lora", out var l) && l.ValueKind != JsonValueKind.Null)
        {
            lora = l.ValueKind == JsonValueKind.String && l.GetString() is { Length: > 0 } name
                ? name
                : throw new ApiException(400, "'amql.lora' is the name of one LoRA", param: "amql.lora");
        }
        List<string>? entail = null;
        if (own.TryGetProperty("entail", out var e) && e.ValueKind != JsonValueKind.Null)
        {
            entail = e.ValueKind == JsonValueKind.Array && e.EnumerateArray().All(n => n.ValueKind == JsonValueKind.String && n.GetString()!.Length > 0)
                ? e.EnumerateArray().Select(n => n.GetString()!).Distinct(StringComparer.Ordinal).ToList()
                : throw new ApiException(400, "'amql.entail' is a list of Entail adapter names", param: "amql.entail");
        }
        bool keep = false;
        if (own.TryGetProperty("keep_defaults", out var k) && k.ValueKind != JsonValueKind.Null)
        {
            keep = k.ValueKind is JsonValueKind.True or JsonValueKind.False
                ? k.GetBoolean()
                : throw new ApiException(400, "'amql.keep_defaults' is true or false", param: "amql.keep_defaults");
        }
        return lora is null && entail is null ? null : new RequestAdapterChoice(lora, entail, keep);
    }
}

/// <summary>One request's hold on the adapters it named; disposed when the request ends.</summary>
internal sealed class RequestAdapters : IDisposable
{
    private RequestAdapterPool.PooledLora? _lora;
    private SharedAdapter[] _extra;
    private int _disposed;

    internal RequestAdapters(RequestAdapterChoice choice, RequestAdapterPool.PooledLora? lora, bool loraMerged,
        IReadOnlySet<string>? entailLive, SharedAdapter[] extra)
    {
        Choice = choice;
        _lora = lora;
        LoraMerged = loraMerged;
        EntailLive = entailLive;
        _extra = extra;
    }

    public RequestAdapterChoice Choice { get; }

    /// <summary>The LoRA the request runs beside the weights; null when it named none or one merged into them.</summary>
    public DeviceLora? Lora => _lora?.Lora;

    /// <summary>The LoRA named is one of those merged into the weights: it runs as it does for every request.</summary>
    public bool LoraMerged { get; }

    /// <summary>The named Entail adapters that are in the model's live set; null when the request named none.</summary>
    public IReadOnlySet<string>? EntailLive { get; }

    /// <summary>The named Entail adapters that are not in the live set, loaded for the requests that name them. Each
    /// holds a reference of this request's until it is disposed.</summary>
    public SharedAdapter[] EntailExtra => _extra;

    /// <summary>For the <c>X-Amql-Adapters</c> header: what the request named, as it runs (names percent-encoded
    /// outside ASCII letters, digits and <c>-._~</c>, since a header holds ASCII).</summary>
    public string Header()
    {
        static string N(string name) => Uri.EscapeDataString(name);
        var parts = new List<string>();
        if (Choice.Lora is { } lora)
        {
            parts.Add($"lora={N(lora)}{(LoraMerged ? " (merged)" : "")}");
        }
        if (Choice.Entail is { } entail)
        {
            parts.Add($"entail={string.Join(",", entail.Select(N))}{(Choice.KeepDefaults ? " +defaults" : "")}");
        }
        return string.Join("; ", parts);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        LiveAdapters.Release(_extra);
        _extra = [];
        _lora?.Release();
        _lora = null;
    }
}

/// <summary>
/// A model's adapters loaded because a request named them (<see cref="RequestAdapters"/>): those not in its weights or
/// its live set. Each stays loaded for the next request that names it until the cap is passed, or the adapter of that
/// name is replaced or no longer the model's; then the one used longest ago that nothing runs goes.
/// </summary>
internal sealed class RequestAdapterPool(ModelHost host)
{
    /// <summary>The most LoRAs kept beside the weights for requests.</summary>
    public static int MaxLoras = 8;

    /// <summary>The most Entail adapters kept loaded for requests.</summary>
    public static int MaxEntail = 16;

    /// <summary>How long a LoRA no longer kept is asked again, a second apart, to be freed (a reply still giving its
    /// sequence back holds it).</summary>
    public static int FreeRetries = 120;

    private readonly object _lock = new();
    private readonly object _loading = new();
    private bool _cleared;
    private readonly Dictionary<string, PooledLora> _loras = new(StringComparer.Ordinal);
    private readonly Dictionary<string, PooledEntail> _entail = new(StringComparer.Ordinal);
    private long _clock;

    /// <summary>The LoRAs and Entail adapters loaded for requests now, by name.</summary>
    public (IReadOnlyList<string> Loras, IReadOnlyList<string> Entail) Loaded
    {
        get
        {
            lock (_lock)
            {
                return (_loras.Keys.Order(StringComparer.Ordinal).ToList(), _entail.Keys.Order(StringComparer.Ordinal).ToList());
            }
        }
    }

    /// <summary>The adapters <paramref name="choice"/> names, held for one request. An unknown name, or one that
    /// cannot run this way on this model, is a 400 that says why.</summary>
    public RequestAdapters Plan(RequestAdapterChoice choice, ServedModel? served)
    {
        // Read from disk only for a name the model neither merged nor runs.
        List<InactiveAdapter>? inactiveList = null;
        List<InactiveAdapter> Inactive() => inactiveList ??= served is null ? [] : InactiveAdapters.Of(served, host);
        PooledLora? lora = null;
        bool merged = false;
        var extra = new List<SharedAdapter>();
        try
        {
            if (choice.Lora is { } name)
            {
                if (host.Loras.Any(l => l.Name == name))
                {
                    merged = true;
                    DropLora(name);   // switched on since it was loaded for requests: the merged one runs now
                }
                else if (Inactive().FirstOrDefault(a => a.Kind == "lora" && a.Name == name) is { } idle)
                {
                    lora = TakeLora(idle);
                }
                else
                {
                    var known = host.Loras.Select(l => l.Name).Concat(Inactive().Where(a => a.Kind == "lora").Select(a => a.Name)).Distinct().Order(StringComparer.Ordinal).ToList();
                    throw new ApiException(400, $"model '{host.Id}' has no LoRA named '{name}' ({(known.Count == 0 ? "it has none" : "it has " + string.Join(", ", known))})",
                        code: "adapter_not_found", param: "amql.lora");
                }
            }
            HashSet<string>? live = null;
            if (choice.Entail is { } names)
            {
                live = new HashSet<string>(StringComparer.Ordinal);
                var running = host.AdapterNames;
                foreach (string n in names.Where(n => !running.Contains(n) && !Inactive().Any(a => a.Kind == "entail" && a.Name == n)))
                {
                    var known = running.Concat(Inactive().Where(a => a.Kind == "entail").Select(a => a.Name)).Distinct().Order(StringComparer.Ordinal).ToList();
                    throw new ApiException(400, $"model '{host.Id}' has no Entail adapter named '{n}' ({(known.Count == 0 ? "it has none" : "it has " + string.Join(", ", known))})",
                        code: "adapter_not_found", param: "amql.entail");
                }
                // Only the batch scheduler runs a set of its own per reply: served one request at a time, the model
                // runs every adapter it was loaded with, so naming some would change nothing.
                if (host.Generator?.Live is null)
                {
                    throw new ApiException(400, $"model '{host.Id}' is not served in batches, so every request runs the Entail adapters it was loaded with",
                        code: "adapter_unavailable", param: "amql.entail");
                }
                foreach (string n in names)
                {
                    if (running.Contains(n))
                    {
                        live.Add(n);
                    }
                    else
                    {
                        extra.Add(TakeEntail(Inactive().First(a => a.Kind == "entail" && a.Name == n)));
                    }
                }
            }
            return new RequestAdapters(choice, lora, merged, live, [.. extra]);
        }
        catch
        {
            LiveAdapters.Release([.. extra]);
            lora?.Release();
            throw;
        }
    }

    // The pool's own reference on a kept one, under _lock; null when there is none to take.
    private PooledLora? KeptLora(InactiveAdapter idle)
    {
        lock (_lock)
        {
            if (_loras.TryGetValue(idle.Name, out var kept))
            {
                if (kept.Dir == idle.Dir && kept.Weight == idle.Weight && kept.TryAcquire(++_clock))
                {
                    return kept;
                }
                _loras.Remove(idle.Name);
                Retire(kept);   // replaced by a newer upload, or its weight changed
            }
            return null;
        }
    }

    private void DropLora(string name)
    {
        PooledLora? kept;
        lock (_lock)
        {
            if (!_loras.Remove(name, out kept))
            {
                return;
            }
        }
        Retire(kept);
    }

    private PooledLora TakeLora(InactiveAdapter idle)
    {
        var batch = host.Generator?.Batch
            ?? throw new ApiException(400, $"model '{host.Id}' is not served in batches, so it runs no LoRA beside its weights", code: "adapter_unavailable", param: "amql.lora");
        if (batch.Engine.RowLoraRefusal is { } refusal)
        {
            throw new ApiException(400, $"model '{host.Id}' runs no LoRA beside its weights: {refusal}", code: "adapter_unavailable", param: "amql.lora");
        }
        if (KeptLora(idle) is { } quick)
        {
            return quick;
        }
        // Loads go one at a time, outside _lock: a request naming one already kept does not wait for them.
        lock (_loading)
        {
            if (KeptLora(idle) is { } loaded)
            {
                return loaded;   // another request loaded it meanwhile
            }
            LoraAdapter adapter;
            DeviceLora device;
            try
            {
                adapter = LoraAdapter.Load(idle.Dir, idle.Name);
                adapter.ValidateAgainst(host.WeightStore ?? throw new InvalidOperationException("the model has no stored weights to check the LoRA against"));
                device = ModelHost.DeviceTurns.Run(() => batch.Engine.LoadLora(idle.Name, adapter.Targets, idle.Weight));
            }
            catch (Exception e) when (e is InvalidDataException or InvalidOperationException or ArgumentException or IOException)
            {
                throw new ApiException(400, $"LoRA '{idle.Name}' cannot run beside the weights of '{host.Id}': {e.Message}", code: "adapter_unavailable", param: "amql.lora");
            }
            var pooled = new PooledLora(this, idle.Name, idle.Dir, idle.Weight, device);
            var gone = new List<PooledLora>();
            lock (_lock)
            {
                pooled.TryAcquire(++_clock);
                if (_cleared)
                {
                    gone.Add(pooled);   // the model unloaded meanwhile: freed once this request ends
                }
                else
                {
                    _loras[idle.Name] = pooled;
                    while (_loras.Count > MaxLoras && _loras.Values.Where(p => p.Running == 0).MinBy(p => p.LastUsed) is { } oldest)
                    {
                        _loras.Remove(oldest.Name);
                        gone.Add(oldest);
                    }
                }
            }
            Log($"request adapters: LoRA {idle.Name} loaded beside the weights ({device.Bytes / 1024} KiB)");
            foreach (var g in gone)
            {
                Retire(g);
            }
            return pooled;
        }
    }

    // A request's reference on a kept one, under _lock (the pool's own keeps it alive); null when there is none.
    private SharedAdapter? KeptEntail(InactiveAdapter idle)
    {
        SharedAdapter? replaced = null;
        try
        {
            lock (_lock)
            {
                if (_entail.TryGetValue(idle.Name, out var kept))
                {
                    if (kept.Adapter.Dir == idle.Dir)
                    {
                        kept.LastUsed = ++_clock;
                        kept.Adapter.Retain();   // the request's reference; the pool keeps its own
                        return kept.Adapter;
                    }
                    _entail.Remove(idle.Name);
                    replaced = kept.Adapter;   // a newer upload: freed once the replies running it end
                }
                return null;
            }
        }
        finally
        {
            replaced?.Release();
        }
    }

    private SharedAdapter TakeEntail(InactiveAdapter idle)
    {
        if (host.EntailChangeRefusal is { } refusal)
        {
            throw new ApiException(400, $"model '{host.Id}' cannot load an Entail adapter for a request: {refusal}", code: "adapter_unavailable", param: "amql.entail");
        }
        if (KeptEntail(idle) is { } quick)
        {
            return quick;
        }
        lock (_loading)
        {
            if (KeptEntail(idle) is { } loaded)
            {
                return loaded;
            }
            IEntailAdapter root;
            try
            {
                root = EntailAdapterRunner.Load(idle.Dir, host.Path);
            }
            catch (Exception e) when (e is InvalidDataException or InvalidOperationException or ArgumentException or IOException or JsonException)
            {
                throw new ApiException(400, $"Entail adapter '{idle.Name}' cannot be loaded for '{host.Id}': {e.Message}", code: "adapter_unavailable", param: "amql.entail");
            }
            try
            {
                root.Sibling().Dispose();   // as at load: one the batch cannot copy per reply is refused
            }
            catch (Exception e)
            {
                root.Dispose();
                throw new ApiException(400, $"Entail adapter '{idle.Name}' cannot run once per request: {e.Message}", code: "adapter_unavailable", param: "amql.entail");
            }
            var shared = new SharedAdapter(idle.Name, idle.Dir, root);   // its one reference: the request's, or the pool's
            var gone = new List<SharedAdapter>();
            lock (_lock)
            {
                if (!_cleared)
                {
                    shared.Retain();   // the pool's
                    _entail[idle.Name] = new PooledEntail(shared) { LastUsed = ++_clock };
                    while (_entail.Count > MaxEntail && _entail.Values.MinBy(p => p.LastUsed) is { } oldest && !ReferenceEquals(oldest.Adapter, shared))
                    {
                        _entail.Remove(oldest.Adapter.Name);
                        gone.Add(oldest.Adapter);
                    }
                }
            }
            Log($"request adapters: Entail adapter {idle.Name} loaded");
            LiveAdapters.Release([.. gone]);   // freed once the replies running them end
            return shared;
        }
    }

    /// <summary>Lets every adapter of the pool go: the model is unloading. A LoRA still run is freed by the engine.</summary>
    public void Clear()
    {
        List<SharedAdapter> entail;
        List<PooledLora> loras;
        lock (_lock)
        {
            _cleared = true;
            entail = [.. _entail.Values.Select(e => e.Adapter)];
            loras = [.. _loras.Values];
            _entail.Clear();
            _loras.Clear();
        }
        LiveAdapters.Release([.. entail]);
        foreach (var l in loras)
        {
            l.Retire();   // the engine goes with the model: nothing to free one by one
        }
    }

    private void Retire(PooledLora lora)
    {
        if (lora.Retire())
        {
            FreeLater(lora);
        }
    }

    internal void FreeLater(PooledLora lora) => _ = Task.Run(async () =>
    {
        for (int i = 0; i <= FreeRetries && !Volatile.Read(ref _cleared); i++)
        {
            try
            {
                if (host.Generator?.Batch is not { } batch || batch.UnloadLora(lora.Lora))
                {
                    Log($"request adapters: LoRA {lora.Name} freed from the device");
                    return;
                }
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                Log($"request adapters: LoRA {lora.Name} could not be freed yet: {e.Message}");
            }
            await Task.Delay(1000);
        }
        Log($"request adapters: LoRA {lora.Name} is still run after {FreeRetries} s and stays on the device");
    });

    private static void Log(string line) => Console.Error.WriteLine(line);

    private sealed class PooledEntail(SharedAdapter adapter)
    {
        public SharedAdapter Adapter { get; } = adapter;

        public long LastUsed { get; set; }
    }

    /// <summary>A LoRA beside the weights, counted by the requests that run it.</summary>
    internal sealed class PooledLora(RequestAdapterPool pool, string name, string dir, double weight, DeviceLora lora)
    {
        private readonly object _users = new();
        private int _running;
        private bool _retired;

        public string Name { get; } = name;

        public string Dir { get; } = dir;

        public double Weight { get; } = weight;

        public DeviceLora Lora { get; } = lora;

        public long LastUsed { get; private set; }

        public int Running
        {
            get
            {
                lock (_users)
                {
                    return _running;
                }
            }
        }

        public bool TryAcquire(long now)
        {
            lock (_users)
            {
                if (_retired)
                {
                    return false;
                }
                _running++;
                LastUsed = now;
                return true;
            }
        }

        /// <summary>A request that ran it has ended; the last one of a retired LoRA frees it.</summary>
        public void Release()
        {
            bool free;
            lock (_users)
            {
                _running = Math.Max(0, _running - 1);
                free = _retired && _running == 0;
            }
            if (free)
            {
                pool.FreeLater(this);
            }
        }

        /// <summary>No request takes it from now; true when none runs it, so it can be freed now.</summary>
        public bool Retire()
        {
            lock (_users)
            {
                _retired = true;
                return _running == 0;
            }
        }
    }
}
