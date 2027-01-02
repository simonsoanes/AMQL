using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Inference;

/// <summary>
/// Virtual-token adapters baked into a container (docs/prompt-prefix-tuning.md, "Bake"): a prompt or prefix cannot be
/// folded into the weights exactly, so baking one copies it into <c>&lt;container&gt;/virtual-tokens/&lt;name&gt;/</c>
/// and, unless told not to, names it in <c>virtual-tokens/default.json</c>: the adapter every session opened on the
/// container puts before its prompt when nothing else is chosen (a server's model, <c>virtual-tokens run</c>). Nothing
/// is baked unless the command is run, and the weights are never touched; <see cref="Unbake"/> takes it out again.
/// </summary>
public static class VirtualTokenDefaults
{
    public const string Folder = "virtual-tokens";
    public const string DefaultFile = "default.json";
    private const string Format = "amql-virtual-default-v1";

    /// <summary>The adapters baked into the container, by name (folder).</summary>
    public static IReadOnlyList<string> List(string containerDir)
    {
        string root = Path.Combine(containerDir, Folder);
        return Directory.Exists(root)
            ? Directory.EnumerateDirectories(root).Where(VirtualTokenAdapter.Is).Select(d => Path.GetFileName(d)!).Order(StringComparer.Ordinal).ToList()
            : [];
    }

    /// <summary>The name of the container's default adapter; null when it has none.</summary>
    public static string? DefaultName(string containerDir)
    {
        string file = Path.Combine(containerDir, Folder, DefaultFile);
        if (!File.Exists(file))
        {
            return null;
        }
        try
        {
            var o = JsonNode.Parse(File.ReadAllText(file)) as JsonObject;
            return (string?)o?["format"] == Format ? (string?)o!["adapter"] : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>The container's default adapter, loaded; null when it names none. One it names that is gone or
    /// unreadable throws, so a default is never silently dropped.</summary>
    public static VirtualTokenAdapter? Default(string containerDir)
    {
        if (DefaultName(containerDir) is not { } name)
        {
            return null;
        }
        string dir = Path.Combine(containerDir, Folder, name);
        if (!VirtualTokenAdapter.Is(dir))
        {
            throw new InvalidDataException($"{containerDir}: its default virtual-token adapter '{name}' is not in {Folder}/");
        }
        return VirtualTokenAdapter.Load(dir, name);
    }

    /// <summary>
    /// Copies the adapter in <paramref name="adapterDir"/> into the container as <paramref name="name"/> (replacing one of
    /// that name) after checking it against <paramref name="plan"/> (the container's, whose index names
    /// <paramref name="model"/>), and with <paramref name="makeDefault"/> names it the container's default. Returns the
    /// folder it now lives in.
    /// </summary>
    public static string Bake(string adapterDir, string containerDir, string name, ComponentOpPlan plan, string? model, bool makeDefault)
    {
        if (!IsName(name))
        {
            throw new ArgumentException($"'{name}' is not a folder name");
        }
        var adapter = VirtualTokenAdapter.Load(adapterDir, name);
        if (adapter.Refusal(plan, model) is { } why)
        {
            throw new InvalidDataException($"virtual-token adapter '{name}' cannot go into this container: {why}");
        }
        string root = Path.Combine(containerDir, Folder), to = Path.Combine(root, name), staging = to + ".baking";
        Directory.CreateDirectory(root);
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
        if (makeDefault)
        {
            WriteDefault(containerDir, name, adapter.Fingerprint);
        }
        return to;
    }

    /// <summary>Takes <paramref name="name"/> out of the container (and out of default.json when it was the default).
    /// False when the container holds none of that name.</summary>
    public static bool Unbake(string containerDir, string name)
    {
        // "." or ".." would name virtual-tokens/ itself or the container: never deleted here.
        if (!IsName(name))
        {
            return false;
        }
        string dir = Path.Combine(containerDir, Folder, name);
        if (!Directory.Exists(dir))
        {
            return false;
        }
        if (DefaultName(containerDir) == name)
        {
            File.Delete(Path.Combine(containerDir, Folder, DefaultFile));
        }
        Directory.Delete(dir, recursive: true);
        return true;
    }

    /// <summary>Names a baked adapter the default, or with null names none (the adapters stay baked).</summary>
    public static void SetDefault(string containerDir, string? name)
    {
        string file = Path.Combine(containerDir, Folder, DefaultFile);
        if (name is null)
        {
            File.Delete(file);
            return;
        }
        string dir = Path.Combine(containerDir, Folder, name);
        if (!IsName(name) || !VirtualTokenAdapter.Is(dir))
        {
            throw new InvalidDataException($"{containerDir} holds no baked virtual-token adapter '{name}'");
        }
        WriteDefault(containerDir, name, VirtualTokenAdapter.Load(dir, name).Fingerprint);
    }

    /// <summary>Whether <paramref name="name"/> is one folder's name inside <see cref="Folder"/>: not empty, not "." or
    /// "..", no separator or other character a file name cannot hold, no leading or trailing space.</summary>
    internal static bool IsName(string name) =>
        !string.IsNullOrWhiteSpace(name) && name is not ("." or "..") && name.IndexOfAny(Path.GetInvalidFileNameChars()) < 0 &&
        name.IndexOfAny(['/', '\\']) < 0 && name == name.Trim();

    private static void WriteDefault(string containerDir, string name, string fingerprint)
    {
        string file = Path.Combine(containerDir, Folder, DefaultFile);
        var o = new JsonObject { ["format"] = Format, ["adapter"] = name, ["sha256"] = fingerprint };
        File.WriteAllText(file + ".tmp", o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        File.Move(file + ".tmp", file, overwrite: true);
    }
}
