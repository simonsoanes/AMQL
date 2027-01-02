using System.Collections.Concurrent;
using Amql.Inference;

namespace Amql.Server;

// Prompt- and prefix-tuning adapters on a served model (docs/prompt-prefix-tuning.md, "Serving"). A model holds the
// ones baked into its container (VirtualTokenDefaults) and the ones given to it over the API (kept in its container's
// adapter folder under virtual-tokens/, so they are there again after a restart). A request picks one with
// "amql": {"virtual_tokens": "<name>"}, or "none" for the model alone; a request that picks nothing runs the container's
// default, when it has one. They run only where the model is served one request at a time: the session then primes
// the adapter on the managed runtime before the prompt. The batch scheduler (the device engine) has no way to take
// virtual rows yet, so a model served in batches refuses a request that names one and does not apply a default.

public sealed partial class ModelHost
{
    /// <summary>The folder inside <see cref="ModelAdapters.Root"/> that keeps virtual-token adapters given over the API.</summary>
    internal const string VirtualTokensFolder = "virtual-tokens";

    private readonly ConcurrentDictionary<string, VirtualTokenAdapter> _virtualAdded = new(StringComparer.Ordinal);
    private readonly object _virtualSync = new();
    private Dictionary<string, VirtualTokenAdapter>? _virtualBaked;
    private VirtualTokenAdapter? _virtualDefault;
    private string? _virtualNote;
    private string? _virtualFolder;

    /// <summary>Why this model runs no virtual-token adapter; null when it runs them.</summary>
    internal string? VirtualTokensRefusal =>
        Generator is null ? "it generates no text"
        : Generator.Batch is not null ? "it is served in batches on the device engine, which does not take virtual tokens yet (serve it one request at a time: --no-batch)"
        : VirtualTokenAdapter.PlanRefusal(Generator.Plan, VirtualTuning.Prompt) is { } why ? why
        : null;

    private string VirtualAddedRoot => System.IO.Path.Combine(ModelAdapters.Root(ContainerFolder, Id), VirtualTokensFolder);

    /// <summary>Reads the container's baked adapters and default and the ones added before, once. One that cannot be
    /// read is left out and said in <see cref="VirtualTokensNote"/>.</summary>
    private void LoadVirtual()
    {
        lock (_virtualSync)
        {
            // Read again when the folder its adapters are kept in changes (the host is told it after it opens).
            if (_virtualBaked is not null && _virtualFolder == ContainerFolder)
            {
                return;
            }
            _virtualFolder = ContainerFolder;
            _virtualAdded.Clear();
            _virtualDefault = null;
            var baked = new Dictionary<string, VirtualTokenAdapter>(StringComparer.Ordinal);
            var notes = new List<string>();
            string model = _container.Index.Model;
            void Take(string dir, string name, Action<VirtualTokenAdapter> keep)
            {
                try
                {
                    var a = VirtualTokenAdapter.Load(dir, name);
                    if (Generator is { } g && a.Refusal(g.Plan, model) is { } why)
                    {
                        notes.Add($"{name}: {why}");
                        return;
                    }
                    keep(a);
                }
                catch (Exception e) when (e is InvalidDataException or IOException or UnauthorizedAccessException)
                {
                    notes.Add($"{name}: {e.Message}");
                }
            }
            string root = System.IO.Path.Combine(ContainerFolder, VirtualTokenDefaults.Folder);
            foreach (string name in VirtualTokenDefaults.List(ContainerFolder))
            {
                Take(System.IO.Path.Combine(root, name), name, a => baked[name] = a);
            }
            if (VirtualTokenDefaults.DefaultName(ContainerFolder) is { } d)
            {
                if (baked.TryGetValue(d, out var def))
                {
                    _virtualDefault = def;
                }
                else
                {
                    notes.Add($"the container's default '{d}' could not be loaded");
                }
            }
            if (Directory.Exists(VirtualAddedRoot))
            {
                foreach (string dir in Directory.EnumerateDirectories(VirtualAddedRoot).Where(VirtualTokenAdapter.Is))
                {
                    string name = System.IO.Path.GetFileName(dir);
                    Take(dir, name, a => _virtualAdded[name] = a);
                }
            }
            _virtualNote = notes.Count == 0 ? null : string.Join("; ", notes);
            if (_virtualNote is not null)
            {
                ServerApp.Log($"{Id}: virtual-token adapters: {_virtualNote}");
            }
            if (_virtualDefault is not null && VirtualTokensRefusal is { } refused)
            {
                ServerApp.Log($"{Id}: the container's default virtual-token adapter '{_virtualDefault.Name}' is not applied: {refused}");
            }
            _virtualBaked = baked;
        }
    }

    /// <summary>The container's default adapter, applied to requests that pick none; null when it has none.</summary>
    internal VirtualTokenAdapter? VirtualTokensDefault
    {
        get
        {
            LoadVirtual();
            return _virtualDefault;
        }
    }

    /// <summary>What could not be loaded, if anything.</summary>
    internal string? VirtualTokensNote
    {
        get
        {
            LoadVirtual();
            return _virtualNote;
        }
    }

    /// <summary>Every adapter the model holds, by name (one given over the API shadows a baked one of the same name),
    /// with where it came from.</summary>
    internal IReadOnlyList<(VirtualTokenAdapter Adapter, string Origin)> VirtualTokenAdapters
    {
        get
        {
            LoadVirtual();
            var list = _virtualAdded.Values.Select(a => (a, "added")).ToList();
            list.AddRange(_virtualBaked!.Values.Where(a => !_virtualAdded.ContainsKey(a.Name)).Select(a => (a, "baked")));
            return list.OrderBy(x => x.a.Name, StringComparer.Ordinal).ToList();
        }
    }

    /// <summary>The adapter of that name; null when the model holds none.</summary>
    internal VirtualTokenAdapter? VirtualTokensNamed(string name)
    {
        LoadVirtual();
        return _virtualAdded.TryGetValue(name, out var a) ? a : _virtualBaked!.GetValueOrDefault(name);
    }

    /// <summary>Copies the adapter in <paramref name="dir"/> into the model's adapter folder as <paramref name="name"/>
    /// (replacing one given before under that name) and holds it. Throws with the reason when it is not for this model.</summary>
    internal VirtualTokenAdapter AddVirtualTokens(string name, string dir)
    {
        LoadVirtual();
        var g = Generator ?? throw new InvalidDataException($"{Id} generates no text");
        var adapter = VirtualTokenAdapter.Load(dir, name);
        if (adapter.Refusal(g.Plan, _container.Index.Model) is { } why)
        {
            throw new InvalidDataException($"virtual-token adapter '{name}' is not for {Id}: {why}");
        }
        string to = System.IO.Path.Combine(VirtualAddedRoot, name), staging = to + ".adding";
        lock (_virtualSync)
        {
            Directory.CreateDirectory(VirtualAddedRoot);
            if (Directory.Exists(staging))
            {
                Directory.Delete(staging, recursive: true);
            }
            adapter.Save(staging);
            if (Directory.Exists(to))
            {
                Directory.Delete(to, recursive: true);
            }
            Directory.Move(staging, to);
            var held = VirtualTokenAdapter.Load(to, name);
            _virtualAdded[name] = held;
            return held;
        }
    }

    /// <summary>Takes an adapter given over the API off the model (and its folder away). False when none of that name
    /// was given; a baked one is taken out with <c>amql-cli virtual-tokens unbake</c>, not here.</summary>
    internal bool RemoveVirtualTokens(string name)
    {
        LoadVirtual();
        lock (_virtualSync)
        {
            if (!_virtualAdded.TryRemove(name, out _))
            {
                return false;
            }
            string dir = System.IO.Path.Combine(VirtualAddedRoot, name);
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
            return true;
        }
    }
}
