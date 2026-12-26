using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Vindex3;

namespace Amql.Server;

/// <summary>
/// The adapters a model was given while it served, kept in its container beside those built into it (docs/server.md, "Adapters at run
/// time"): <c>&lt;container&gt;/adapters/models/&lt;model id&gt;/</c> holds each adapter sent to the server, the model's
/// dynamic adapters, and <see cref="ActiveFile"/>, which says what the model runs. So a container sent, backed up or
/// published takes them with it, and a server given the model under the same id, with no adapter settings of its own,
/// runs them.
/// </summary>
internal static class ModelAdapters
{
    /// <summary>What the model runs: the added adapters by folder, those built into the container by name.</summary>
    public const string ActiveFile = "active.json";

    private const string Format = "amql-model-adapters-v1";

    /// <summary>A model's folder in its container (one for all versions of it).</summary>
    public static string Root(string container, string id) => Path.Combine(ContainerState.ModelAdaptersRoot(container), AdapterRoutes.Safe(id));

    /// <summary>The settings with the adapters the container carries for this model, when the settings name none.
    /// Never throws: what cannot be read is logged and left out.</summary>
    public static ConfiguredModel With(ConfiguredModel spec)
    {
        if (spec.Adapters is not null || spec.Loras is not null || spec.ExactAdapters)
        {
            return spec;
        }
        try
        {
            string root = Root(spec.Path, spec.Id), file = Path.Combine(root, ActiveFile);
            if (!File.Exists(file) || JsonNode.Parse(File.ReadAllText(file)) is not JsonObject o || (string?)o["format"] != Format)
            {
                return spec;
            }
            if ((string?)o["model"] != ModelOf(spec.Path))
            {
                ServerApp.Log($"adapters: {spec.Id}: those in {root} were given to another model ({(string?)o["model"]}); not run");
                return spec;
            }
            string? Folder(JsonNode? entry)
            {
                string? added = (string?)entry?["added"], builtIn = (string?)entry?["built_in"];
                string? name = added ?? builtIn;
                if (name is null || name is "." or ".." || Path.GetFileName(name) != name || name.Contains('\\'))
                {
                    return null;
                }
                string dir = added is not null ? Path.Combine(root, added) : Path.Combine(spec.Path, ShippedAdapters.Folder, builtIn!);
                if (Directory.Exists(dir))
                {
                    return dir;
                }
                ServerApp.Log($"adapters: {spec.Id}: '{name}' is no longer in the container; not run");
                return null;
            }
            var entail = (o["entail"] as JsonArray)?.Select(Folder).OfType<string>().ToList();
            var loras = (o["loras"] as JsonArray ?? []).Select(l => (Dir: Folder(l), Weight: (double?)l?["weight"] ?? 1.0))
                .Where(l => l.Dir is not null).Select(l => new LoraSpec(l.Dir!, l.Weight)).ToList();
            var off = (o["off"] as JsonArray ?? []).Select(a => (Dir: Folder(a), Kind: (string?)a?["kind"], Weight: (double?)a?["weight"] ?? 1.0))
                .Where(a => a.Dir is not null && a.Kind is "entail" or "lora").Select(a => new OffAdapter(a.Dir!, a.Kind!, a.Weight)).ToList();
            return entail is null && loras.Count == 0 && off.Count == 0 ? spec
                : spec with { Adapters = entail, Loras = loras.Count > 0 ? loras : null, Off = off.Count > 0 ? off : null };
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or InvalidOperationException or FormatException or ArgumentException)
        {
            ServerApp.Log($"adapters: {spec.Id}: those in its container could not be read ({e.Message}); not run");
            return spec;
        }
    }

    /// <summary>Writes what the model runs now into its container. An adapter in a folder outside the container is run
    /// from there and is not recorded: it does not go with the container. Never throws (logged).</summary>
    /// <param name="onlyIfRecorded">Bring an existing record up to date, but do not begin one.</param>
    public static void Record(ConfiguredModel spec, bool onlyIfRecorded = false)
    {
        try
        {
            string root = Root(spec.Path, spec.Id), file = Path.Combine(root, ActiveFile);
            if (onlyIfRecorded && !File.Exists(file))
            {
                return;
            }
            JsonObject? Entry(string dir)
            {
                string full = Path.GetFullPath(dir).TrimEnd('/', '\\');
                string? parent = Path.GetDirectoryName(full);
                if (parent is null)
                {
                    return null;
                }
                if (Same(parent, root))
                {
                    return new JsonObject { ["added"] = Path.GetFileName(full) };
                }
                return Path.GetFileName(parent) == ShippedAdapters.Folder && Path.GetDirectoryName(parent) is { } holder && IsContainer(holder, spec.Path)
                    ? new JsonObject { ["built_in"] = Path.GetFileName(full) } : null;
            }
            var loras = new JsonArray();
            foreach (var l in spec.Loras ?? [])
            {
                if (Entry(l.Path) is { } entry)
                {
                    entry["weight"] = l.Weight;
                    loras.Add(entry);
                }
            }
            var off = new JsonArray();
            foreach (var kept in spec.Off ?? [])
            {
                if (Entry(kept.Path) is { } entry)
                {
                    entry["kind"] = kept.Kind;
                    entry["weight"] = kept.Weight;
                    off.Add(entry);
                }
            }
            var o = new JsonObject
            {
                ["format"] = Format,
                ["model"] = ModelOf(spec.Path),
                ["entail"] = spec.Adapters is { } a ? new JsonArray(a.Select(Entry).OfType<JsonObject>().Select(e => (JsonNode?)e).ToArray()) : null,
                ["loras"] = loras,
                ["off"] = off,
            };
            Directory.CreateDirectory(root);
            File.WriteAllText(file + ".tmp", o.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            File.Move(file + ".tmp", file, overwrite: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or ArgumentException)
        {
            ServerApp.Log($"adapters: {spec.Id}: what it runs could not be recorded in its container ({e.Message})");
        }
    }

    /// <summary>
    /// Puts the added adapters a container arrived with (<paramref name="arrived"/>, a version folder) where the
    /// container's are kept. A model id that has some here already keeps its own, unless <paramref name="replace"/>.
    /// </summary>
    public static void Adopt(string arrived, bool replace)
    {
        string from = Path.Combine(arrived, ContainerState.ModelAdaptersFolder), to = ContainerState.ModelAdaptersRoot(arrived);
        if (!Directory.Exists(from) || Same(from, to))
        {
            return;
        }
        try
        {
            Directory.CreateDirectory(to);
            foreach (string dir in Directory.EnumerateDirectories(from).ToList())
            {
                string here = Path.Combine(to, Path.GetFileName(dir));
                if (Directory.Exists(here))
                {
                    if (!replace)
                    {
                        ServerApp.Log($"adapters: {Path.GetFileName(dir)} keeps the adapters it has here, not those the container came with");
                        continue;
                    }
                    Directory.Delete(here, recursive: true);
                }
                Directory.Move(dir, here);
            }
            Directory.Delete(from, recursive: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            ServerApp.Log($"adapters: those {arrived} came with could not all be moved to {to} ({e.Message})");
        }
    }

    private static string? ModelOf(string container) =>
        JsonNode.Parse(File.ReadAllText(Path.Combine(container, "index.json")))?["model"] is JsonValue v && v.TryGetValue(out string? name) ? name : null;

    // The container itself, another version of it, or the 4-bit copy of it that is served.
    private static bool IsContainer(string holder, string container) =>
        Same(ContainerState.ModelAdaptersRoot(holder), ContainerState.ModelAdaptersRoot(container)) ||
        new[] { "-nvfp4-gptq", "-mxfp4-gptq" }.Any(s => Same(holder, Path.GetFullPath(container).TrimEnd('/', '\\') + s));

    internal static bool Same(string a, string b) => Path.GetFullPath(a).TrimEnd('/', '\\')
        .Equals(Path.GetFullPath(b).TrimEnd('/', '\\'), OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
}
