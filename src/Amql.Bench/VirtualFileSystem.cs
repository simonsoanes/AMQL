namespace Amql.Bench;

/// <summary>
/// An in-memory file tree for a benchmark workspace. Paths are relative to the
/// workspace root, '/'-separated; the model may also write them absolute,
/// under <see cref="Root"/>. Nothing here touches the real file system: a
/// workspace is loaded from a task's folder once, and the model's edits stay
/// in memory.
/// </summary>
public sealed class VirtualFileSystem
{
    private readonly SortedDictionary<string, string> _files = new(StringComparer.Ordinal);
    private readonly SortedSet<string> _directories = new(StringComparer.Ordinal);

    /// <summary>What the root looks like to the model, e.g. <c>/repo</c>.</summary>
    public string Root { get; }

    public VirtualFileSystem(string root = "/repo")
    {
        Root = root.TrimEnd('/');
    }

    /// <summary>Every file, by relative path, in ordinal order.</summary>
    public IEnumerable<string> Files => _files.Keys;

    /// <summary>Every explicitly created or implied directory, by relative path.</summary>
    public IEnumerable<string> Directories
    {
        get
        {
            var all = new SortedSet<string>(_directories, StringComparer.Ordinal);
            foreach (string f in _files.Keys)
            {
                for (int i = f.IndexOf('/'); i >= 0; i = f.IndexOf('/', i + 1))
                {
                    all.Add(f[..i]);
                }
            }
            return all;
        }
    }

    public int FileCount => _files.Count;

    /// <summary>
    /// Turns what the model wrote into a relative path, resolving '.' and '..'
    /// against <paramref name="cwd"/> (relative). Returns null when it leaves
    /// the workspace. "" is the root.
    /// </summary>
    public string? Resolve(string? path, string cwd = "")
    {
        path = (path ?? "").Trim().Replace('\\', '/');
        if (path.StartsWith(Root + "/", StringComparison.Ordinal) || path == Root)
        {
            path = path[Root.Length..].TrimStart('/');
            cwd = "";
        }
        else if (path.StartsWith('/'))
        {
            return null;
        }
        var parts = new List<string>();
        foreach (string part in (cwd.Length == 0 ? path : cwd + "/" + path).Split('/'))
        {
            if (part.Length == 0 || part == ".")
            {
                continue;
            }
            if (part == "..")
            {
                if (parts.Count == 0)
                {
                    return null;
                }
                parts.RemoveAt(parts.Count - 1);
                continue;
            }
            parts.Add(part);
        }
        return string.Join('/', parts);
    }

    /// <summary>How a relative path is shown to the model.</summary>
    public string Display(string relative) => relative.Length == 0 ? Root : $"{Root}/{relative}";

    public bool FileExists(string relative) => _files.ContainsKey(relative);

    public bool DirectoryExists(string relative)
    {
        if (relative.Length == 0 || _directories.Contains(relative))
        {
            return true;
        }
        string prefix = relative + "/";
        return _files.Keys.Any(f => f.StartsWith(prefix, StringComparison.Ordinal));
    }

    public string Read(string relative) =>
        _files.TryGetValue(relative, out string? text) ? text : throw new FileNotFoundException(Display(relative));

    public bool TryRead(string relative, out string text)
    {
        if (_files.TryGetValue(relative, out string? found))
        {
            text = found;
            return true;
        }
        text = "";
        return false;
    }

    /// <summary>Writes a file, normalising line endings to '\n'.</summary>
    public void Write(string relative, string text)
    {
        if (relative.Length == 0)
        {
            throw new IOException("cannot write the workspace root");
        }
        if (DirectoryExists(relative))
        {
            throw new IOException($"{Display(relative)} is a directory");
        }
        _files[relative] = text.Replace("\r\n", "\n");
    }

    public void CreateDirectory(string relative)
    {
        if (_files.ContainsKey(relative))
        {
            throw new IOException($"{Display(relative)} is a file");
        }
        if (relative.Length > 0)
        {
            _directories.Add(relative);
        }
    }

    public bool Delete(string relative) => _files.Remove(relative);

    /// <summary>Files under a directory (relative), recursively.</summary>
    public IEnumerable<string> FilesUnder(string directory)
    {
        if (directory.Length == 0)
        {
            return _files.Keys;
        }
        string prefix = directory + "/";
        return _files.Keys.Where(f => f.StartsWith(prefix, StringComparison.Ordinal));
    }

    /// <summary>The direct children of a directory: (name, isDirectory).</summary>
    public IEnumerable<(string Name, bool IsDirectory)> Children(string directory)
    {
        string prefix = directory.Length == 0 ? "" : directory + "/";
        var seen = new SortedDictionary<string, bool>(StringComparer.Ordinal);
        foreach (string path in _files.Keys.Concat(_directories))
        {
            if (!path.StartsWith(prefix, StringComparison.Ordinal) || path.Length == prefix.Length)
            {
                continue;
            }
            string rest = path[prefix.Length..];
            int slash = rest.IndexOf('/');
            string name = slash < 0 ? rest : rest[..slash];
            bool isDirectory = slash >= 0 || _directories.Contains(path);
            seen[name] = seen.TryGetValue(name, out bool already) ? already || isDirectory : isDirectory;
        }
        return seen.Select(kv => (kv.Key, kv.Value));
    }

    public VirtualFileSystem Clone()
    {
        var copy = new VirtualFileSystem(Root);
        foreach (var (path, text) in _files)
        {
            copy._files[path] = text;
        }
        foreach (string d in _directories)
        {
            copy._directories.Add(d);
        }
        return copy;
    }

    /// <summary>Makes this tree the same as another: its files and directories, and nothing else.</summary>
    public void ReplaceWith(VirtualFileSystem other)
    {
        _files.Clear();
        _directories.Clear();
        foreach (var (path, text) in other._files)
        {
            _files[path] = text;
        }
        foreach (string d in other._directories)
        {
            _directories.Add(d);
        }
    }

    /// <summary>Lays another tree's files over this one (a task's hidden tests, a solution).</summary>
    public void Overlay(VirtualFileSystem other)
    {
        foreach (var (path, text) in other._files)
        {
            _files[path] = text;
        }
    }

    /// <summary>Loads a real folder's text files. Used only for a task's own files, never on the model's behalf.</summary>
    public static VirtualFileSystem Load(string folder, string root = "/repo")
    {
        var vfs = new VirtualFileSystem(root);
        if (!Directory.Exists(folder))
        {
            return vfs;
        }
        foreach (string file in Directory.GetFiles(folder, "*", SearchOption.AllDirectories))
        {
            string relative = Path.GetRelativePath(folder, file).Replace('\\', '/');
            vfs._files[relative] = File.ReadAllText(file).Replace("\r\n", "\n");
        }
        return vfs;
    }

    /// <summary>Files that differ from <paramref name="original"/>, added ones included, and those it no longer has.</summary>
    public (List<string> Changed, List<string> Deleted) Diff(VirtualFileSystem original)
    {
        var changed = _files.Where(kv => !original._files.TryGetValue(kv.Key, out string? was) || was != kv.Value)
            .Select(kv => kv.Key).ToList();
        var deleted = original._files.Keys.Where(k => !_files.ContainsKey(k)).ToList();
        return (changed, deleted);
    }
}
