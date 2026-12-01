using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Hf.Bootstrap;

/// <summary>One line of the digest sent to the model: its number there, and where it came from.</summary>
public sealed record DigestLine(int Number, string File, int SourceLine, string Text);

/// <summary>
/// The Python source that defines one architecture, found and cut down to
/// what computes the text model: the classes and functions reachable from its
/// causal language model class, as code only.
/// <para>The files are read as text from a transformers source tree
/// (<c>models/&lt;model_type&gt;/</c>) or from the checkpoint's own directory
/// (the remote code its <c>auto_map</c> names). Imports are followed only to
/// modelling and configuration files inside the same root.</para>
/// </summary>
public sealed class ArchSource
{
    /// <summary>Files read at most, the entry's own included.</summary>
    public const int MaxFiles = 12;

    /// <summary>A file larger than this is not read.</summary>
    public const long MaxFileBytes = 2 * 1024 * 1024;

    /// <summary>Methods that set weights up or serve generation, and compute nothing the forward pass needs.</summary>
    private static readonly HashSet<string> SkippedMethods = new(StringComparer.Ordinal)
    {
        "_init_weights", "get_input_embeddings", "set_input_embeddings", "get_output_embeddings", "set_output_embeddings",
        "prepare_inputs_for_generation", "_reorder_cache", "get_decoder", "set_decoder", "extra_repr",
    };

    private readonly List<PythonSource> _files = new();

    public string Root { get; }
    public string ModelType { get; }

    /// <summary>The class the digest starts from.</summary>
    public string Entry { get; private set; } = string.Empty;

    /// <summary>The configuration class, when one was found.</summary>
    public string? ConfigClass { get; private set; }

    /// <summary>The digest: numbered code lines.</summary>
    public IReadOnlyList<DigestLine> Digest { get; private set; } = Array.Empty<DigestLine>();

    /// <summary>Classes and functions reachable from the entry that the size limit left out.</summary>
    public IReadOnlyList<string> Omitted { get; private set; } = Array.Empty<string>();

    /// <summary>Classes and functions in the digest, in order.</summary>
    public IReadOnlyList<string> Included { get; private set; } = Array.Empty<string>();

    /// <summary>The configuration class's literal defaults.</summary>
    public IReadOnlyDictionary<string, JsonNode?> ConfigDefaults { get; private set; } = new Dictionary<string, JsonNode?>();

    public IReadOnlyList<PythonSource> Files => _files;

    private ArchSource(string root, string modelType)
    {
        Root = Path.GetFullPath(root);
        ModelType = modelType;
    }

    /// <summary>Each file read, relative to the root, with the SHA-256 of its bytes.</summary>
    public IReadOnlyList<(string Path, string Sha256)> Provenance { get; private set; } = Array.Empty<(string, string)>();

    /// <summary>
    /// Finds and reads the source for <paramref name="modelType"/>.
    /// <paramref name="root"/> is a transformers source directory (the one that
    /// holds <c>models/</c>) or a checkpoint directory with its own Python files.
    /// </summary>
    public static ArchSource Load(string root, string modelType, JsonElement? config = null, int maxChars = 120_000)
    {
        if (!Regex.IsMatch(modelType, @"^[A-Za-z0-9_\-]{1,64}$"))
        {
            throw new ModelConfigException($"model_type '{modelType}' is not a name this build will look up");
        }
        var source = new ArchSource(root, modelType);
        var hashes = new List<(string, string)>();
        var entryFiles = source.EntryFiles(config);
        if (entryFiles.Count == 0)
        {
            throw new ModelConfigException(
                $"no Python source for model_type '{modelType}' under '{source.Root}' (looked for models/{modelType}/modeling_*.py and the files auto_map names)");
        }
        foreach (var path in entryFiles)
        {
            source.Read(path, hashes);
        }
        source.FollowImports(hashes);
        source.Provenance = hashes;
        source.Build(config, maxChars);
        return source;
    }

    private List<string> EntryFiles(JsonElement? config)
    {
        var found = new List<string>();
        // A checkpoint's own remote code: auto_map names "module.Class".
        if (config is { ValueKind: JsonValueKind.Object } c && c.TryGetProperty("auto_map", out var autoMap) && autoMap.ValueKind == JsonValueKind.Object)
        {
            foreach (var entry in autoMap.EnumerateObject())
            {
                string? target = entry.Value.ValueKind == JsonValueKind.String ? entry.Value.GetString() : null;
                // "repo--module.Class" names another repository: not followed.
                if (target is null || target.Contains("--", StringComparison.Ordinal) || !Regex.IsMatch(target, @"^[A-Za-z_]\w*\.[A-Za-z_]\w*$"))
                {
                    continue;
                }
                string file = Path.Combine(Root, target[..target.IndexOf('.')] + ".py");
                if (System.IO.File.Exists(file) && !found.Contains(file, StringComparer.OrdinalIgnoreCase))
                {
                    found.Add(file);
                }
            }
        }
        if (found.Count > 0)
        {
            return found;
        }
        string models = Directory.Exists(Path.Combine(Root, "models")) ? Path.Combine(Root, "models") : Root;
        string dir = Path.Combine(models, ModelType);
        if (!Directory.Exists(dir))
        {
            // The directory is not always the model_type ("gemma3_text" is in
            // gemma3/): find the configuration whose class states it, preferring
            // the directory the type's name starts with.
            var needle = new Regex($@"^\s*model_type\s*(?::\s*\w+\s*)?=\s*[""']{Regex.Escape(ModelType)}[""']", RegexOptions.Multiline);
            var hits = Directory.Exists(models)
                ? Directory.EnumerateFiles(models, "configuration_*.py", SearchOption.AllDirectories)
                    .Where(f => new FileInfo(f).Length <= MaxFileBytes && needle.IsMatch(System.IO.File.ReadAllText(f)))
                    .Select(f => Path.GetDirectoryName(f)!).Distinct(StringComparer.OrdinalIgnoreCase).ToList()
                : new List<string>();
            dir = hits.Where(h => ModelType.StartsWith(Path.GetFileName(h), StringComparison.Ordinal))
                      .OrderByDescending(h => h.Length).FirstOrDefault() ?? hits.FirstOrDefault() ?? dir;
        }
        if (!Directory.Exists(dir))
        {
            return found;
        }
        found.AddRange(Directory.EnumerateFiles(dir, "configuration_*.py").Order(StringComparer.Ordinal));
        found.AddRange(Directory.EnumerateFiles(dir, "modeling_*.py")
            .Where(f => !Regex.IsMatch(Path.GetFileName(f), @"^modeling_(tf|flax)_")).Order(StringComparer.Ordinal));
        return found;
    }

    private PythonSource? Read(string path, List<(string, string)> hashes)
    {
        string full = Path.GetFullPath(path);
        if (!full.StartsWith(Root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
        {
            return null;   // never outside the root
        }
        string relative = Path.GetRelativePath(Root, full).Replace('\\', '/');
        if (_files.FirstOrDefault(f => f.File == relative) is { } already)
        {
            return already;
        }
        if (_files.Count >= MaxFiles || !System.IO.File.Exists(full) || new FileInfo(full).Length > MaxFileBytes)
        {
            return null;
        }
        byte[] bytes = System.IO.File.ReadAllBytes(full);
        var parsed = PythonSource.Parse(relative, Encoding.UTF8.GetString(bytes));
        _files.Add(parsed);
        hashes.Add((relative, Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant()));
        return parsed;
    }

    private void FollowImports(List<(string, string)> hashes)
    {
        for (int i = 0; i < _files.Count && _files.Count < MaxFiles; i++)
        {
            var file = _files[i];
            var used = file.Blocks.SelectMany(b => file.Identifiers(b)).ToHashSet(StringComparer.Ordinal);
            foreach (var import in file.Imports)
            {
                if (!import.Names.Any(used.Contains))
                {
                    continue;
                }
                int dots = import.Module.TakeWhile(ch => ch == '.').Count();
                string[] parts = import.Module[dots..].Split('.', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 0 || !Regex.IsMatch(parts[^1], @"^(modeling|configuration)_\w+$"))
                {
                    continue;
                }
                string dir = Path.GetDirectoryName(Path.Combine(Root, file.File))!;
                for (int up = 1; up < dots; up++)
                {
                    dir = Path.GetDirectoryName(dir) ?? dir;
                }
                // Another architecture's modelling file, or one beside this one: the
                // library's own plumbing (loading, generation, config handling)
                // computes nothing of the model and is not read.
                string target = Path.GetFullPath(Path.Combine(new[] { dir }.Concat(parts).ToArray()) + ".py");
                string models = Path.Combine(Root, "models") + Path.DirectorySeparatorChar;
                bool beside = string.Equals(Path.GetDirectoryName(target), Path.GetDirectoryName(Path.GetFullPath(Path.Combine(Root, file.File))), StringComparison.OrdinalIgnoreCase);
                bool registry = target.Contains(Path.DirectorySeparatorChar + "auto" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
                if (beside || target.StartsWith(models, StringComparison.OrdinalIgnoreCase) && !registry)
                {
                    Read(target, hashes);
                }
            }
        }
    }

    private (PythonSource File, PyBlock Block)? Find(string name)
    {
        foreach (var file in _files)
        {
            if (file.Blocks.FirstOrDefault(b => b.Name == name) is { } block)
            {
                return (file, block);
            }
        }
        return null;
    }

    private void Build(JsonElement? config, int maxChars)
    {
        var classes = _files.SelectMany(f => f.Blocks.Where(b => b.Kind == "class").Select(b => (File: f, Block: b))).ToList();
        string? declared = config is { ValueKind: JsonValueKind.Object } c && c.TryGetProperty("architectures", out var archs) &&
                           archs.ValueKind == JsonValueKind.Array && archs.GetArrayLength() > 0 && archs[0].ValueKind == JsonValueKind.String
            ? archs[0].GetString()
            : null;
        // The text model: a causal LM class of the entry files, the declared
        // architecture when it is one, else the first that is.
        bool Causal(string n) => n.EndsWith("ForCausalLM", StringComparison.Ordinal) || n.EndsWith("LMHeadModel", StringComparison.Ordinal);
        var entry = classes.FirstOrDefault(x => x.Block.Name == declared && Causal(x.Block.Name));
        entry = entry.Block is not null ? entry : classes.FirstOrDefault(x => Causal(x.Block.Name));
        entry = entry.Block is not null ? entry : classes.FirstOrDefault(x => x.Block.Name.EndsWith("TextModel", StringComparison.Ordinal));
        entry = entry.Block is not null ? entry : classes.FirstOrDefault(x => x.Block.Name == declared);
        entry = entry.Block is not null ? entry : classes.FirstOrDefault(x => x.Block.Name.EndsWith("ForConditionalGeneration", StringComparison.Ordinal));
        entry = entry.Block is not null ? entry : classes.FirstOrDefault(x => x.Block.Name.EndsWith("Model", StringComparison.Ordinal) &&
                                                                              !x.Block.Name.EndsWith("PreTrainedModel", StringComparison.Ordinal));
        if (entry.Block is null)
        {
            throw new ModelConfigException(
                $"the source for '{ModelType}' has no language model class (…ForCausalLM, …TextModel, …Model){(declared is null ? "" : $" and no class '{declared}'")}");
        }
        Entry = entry.Block.Name;

        var config0 = classes.FirstOrDefault(x => x.Block.Name.EndsWith("Config", StringComparison.Ordinal) &&
                                                  x.File.Defaults(x.Block).TryGetValue("model_type", out var mt) &&
                                                  mt is JsonValue v && v.TryGetValue<string>(out var s) && s == ModelType);
        config0 = config0.Block is not null
            ? config0
            : classes.FirstOrDefault(x => x.Block.Name.EndsWith("TextConfig", StringComparison.Ordinal));
        config0 = config0.Block is not null ? config0 : classes.FirstOrDefault(x => x.Block.Name.EndsWith("Config", StringComparison.Ordinal));
        if (config0.Block is not null)
        {
            ConfigClass = config0.Block.Name;
            ConfigDefaults = config0.File.Defaults(config0.Block);
        }

        // Breadth first from the entry, so what is cut by the size limit is what is furthest from it.
        var order = new List<(PythonSource File, PyBlock Block)>();
        var seen = new HashSet<string>(StringComparer.Ordinal) { Entry };
        var queue = new Queue<(PythonSource, PyBlock)>();
        queue.Enqueue((entry.File, entry.Block));
        while (queue.Count > 0)
        {
            var (file, block) = queue.Dequeue();
            order.Add((file, block));
            foreach (var name in file.Identifiers(block, SkippedMethods).Order(StringComparer.Ordinal))
            {
                if (seen.Add(name) && Find(name) is { } next)
                {
                    queue.Enqueue(next);
                }
            }
        }

        var kept = new List<(PythonSource File, PyBlock Block)>();
        var omitted = new List<string>();
        int chars = 0;
        foreach (var item in order)
        {
            int size = item.File.CodeOf(item.Block, SkippedMethods).Sum(l => l.Text.Length + 8);
            if (chars + size > maxChars && kept.Count > 0)
            {
                omitted.Add(item.Block.Name);
                continue;
            }
            chars += size;
            kept.Add(item);
        }
        // Shown in source order, file by file: a reader follows it as written.
        var lines = new List<DigestLine>();
        int number = 1;
        foreach (var item in kept.OrderBy(k => _files.IndexOf(k.File)).ThenBy(k => k.Block.StartLine))
        {
            foreach (var (line, text) in item.File.CodeOf(item.Block, SkippedMethods))
            {
                lines.Add(new DigestLine(number++, item.File.File, line, text));
            }
        }
        Digest = lines;
        Omitted = omitted;
        Included = kept.OrderBy(k => _files.IndexOf(k.File)).ThenBy(k => k.Block.StartLine).Select(k => k.Block.Name).ToList();
    }

    /// <summary>
    /// The modelling code (not the configuration) with the architecture's own name replaced, a
    /// line an entry: two architectures that are one piece of code under two names give the same lines.
    /// </summary>
    public IReadOnlyList<DigestLine> Renamed()
    {
        string prefix = Regex.Replace(Entry, "(ForCausalLM|LMHeadModel|TextModel|ForConditionalGeneration|Model)$", string.Empty);
        string type = Regex.Replace(ModelType, "_text$", string.Empty);
        string Rename(string text)
        {
            if (prefix.Length > 0)
            {
                text = text.Replace(prefix, "Arch", StringComparison.Ordinal);
            }
            return text.Replace(type, "arch", StringComparison.Ordinal);
        }
        return Digest.Where(d => !Path.GetFileName(d.File).StartsWith("configuration_", StringComparison.Ordinal))
            .Select(d => d with { Text = Rename(d.Text) }).ToList();
    }

    /// <summary>How much of this architecture's modelling code another's is, line for line once each
    /// one's own name is taken out (1: the same code), with the lines only this one has and the
    /// lines only the other has.</summary>
    public (double Share, IReadOnlyList<DigestLine> Own, IReadOnlyList<string> Theirs) Compare(ArchSource other)
    {
        var mine = Renamed();
        var theirs = other.Renamed().Select(d => d.Text.Trim()).ToList();
        var pool = theirs.GroupBy(t => t, StringComparer.Ordinal).ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
        var own = new List<DigestLine>();
        int common = 0;
        foreach (var line in mine)
        {
            string text = line.Text.Trim();
            if (pool.TryGetValue(text, out int left) && left > 0)
            {
                pool[text] = left - 1;
                common++;
            }
            else
            {
                own.Add(line);
            }
        }
        var onlyTheirs = pool.Where(p => p.Value > 0).SelectMany(p => Enumerable.Repeat(p.Key, p.Value)).ToList();
        int union = mine.Count + theirs.Count - common;
        return (union == 0 ? 0 : (double)common / union, own, onlyTheirs);
    }

    /// <summary>The digest as text: <c>123| code</c>.</summary>
    public string DigestText()
    {
        var sb = new StringBuilder();
        string? file = null;
        foreach (var line in Digest)
        {
            if (line.File != file)
            {
                file = line.File;
                sb.Append("=== ").Append(file).Append('\n');
            }
            sb.Append(line.Number).Append("| ").Append(line.Text).Append('\n');
        }
        return sb.ToString();
    }
}
