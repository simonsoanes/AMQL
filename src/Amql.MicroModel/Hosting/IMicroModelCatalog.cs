namespace Amql.MicroModel.Hosting;

/// <summary>
/// Which micromodels exist and how one comes to be open in the <see cref="Host"/>. A server's model list is its
/// catalog (micromodels are models it lists, loads and unloads like any other); <see cref="FolderMicroModelCatalog"/>
/// is the stand-alone form over one folder of containers.
/// </summary>
public interface IMicroModelCatalog
{
    MicroModelHost Host { get; }

    /// <summary>Whether <paramref name="key"/> is open in <see cref="Host"/> (asking makes no host where none is yet).</summary>
    bool IsOpen(string key) => Host.IsOpen(key);

    /// <summary>Every micromodel listed (open or not), by key.</summary>
    IReadOnlyList<string> Keys { get; }

    /// <summary>Opens a listed micromodel that is not open. Throws <see cref="MicroModelException"/> 404 when no
    /// micromodel has this key (another kind of model is not one).</summary>
    ValueTask EnsureOpenAsync(string key, CancellationToken cancel);

    /// <summary>The container folder of a listed micromodel, without opening it (read-only routes describe a model that
    /// is not open from it). Throws <see cref="MicroModelException"/> 404 like <see cref="EnsureOpenAsync"/>.</summary>
    string DirOf(string key);

    /// <summary>Creates an empty micromodel: its container, its listing, open.</summary>
    ValueTask CreateAsync(MicroModelSpec spec, CancellationToken cancel);

    /// <summary>Deletes a micromodel: unlisted, closed, its container deleted.</summary>
    ValueTask DeleteAsync(string key, CancellationToken cancel);
}

/// <summary>Micromodels as the containers in one folder, each under its folder's name (tests, tools, a host without a server).</summary>
public sealed class FolderMicroModelCatalog : IMicroModelCatalog
{
    private readonly string _root;

    public FolderMicroModelCatalog(string root, MicroModelHost host)
    {
        _root = Path.GetFullPath(root);
        Directory.CreateDirectory(_root);
        Host = host;
    }

    public MicroModelHost Host { get; }

    public IReadOnlyList<string> Keys =>
        Directory.EnumerateDirectories(_root).Where(MicroModelContainer.Is).Select(d => Path.GetFileName(d)!)
            .Where(MicroModelSpec.IsValidKey).Order(StringComparer.Ordinal).ToArray();

    public ValueTask EnsureOpenAsync(string key, CancellationToken cancel)
    {
        if (!Host.IsOpen(key))
        {
            Host.Open(key, DirOf(key));
        }
        return ValueTask.CompletedTask;
    }

    public string DirOf(string key)
    {
        string dir = Path.Combine(_root, key);
        return MicroModelSpec.IsValidKey(key) && MicroModelContainer.Is(dir)
            ? dir
            : throw new MicroModelException(404, "micromodel_not_found", $"no micromodel '{key}'");
    }

    public ValueTask CreateAsync(MicroModelSpec spec, CancellationToken cancel)
    {
        spec.Validate();
        string dir = Path.Combine(_root, spec.Key);
        if (Directory.Exists(dir))
        {
            throw new MicroModelException(409, "micromodel_exists", $"'{spec.Key}' already exists");
        }
        MicroModelContainer.Create(dir, spec);
        try
        {
            Host.Open(spec.Key, dir);
        }
        catch
        {
            Directory.Delete(dir, recursive: true);
            throw;
        }
        return ValueTask.CompletedTask;
    }

    public ValueTask DeleteAsync(string key, CancellationToken cancel)
    {
        string dir = Path.Combine(_root, key);
        if (!MicroModelSpec.IsValidKey(key) || !MicroModelContainer.Is(dir))
        {
            throw new MicroModelException(404, "micromodel_not_found", $"no micromodel '{key}'");
        }
        Host.Close(key);
        Directory.Delete(dir, recursive: true);
        return ValueTask.CompletedTask;
    }
}
