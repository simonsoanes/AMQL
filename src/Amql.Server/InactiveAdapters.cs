using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Inference;

namespace Amql.Server;

/// <summary>An adapter of a model's switched off: its folder, its kind (entail or lora) and the weight a LoRA had, for
/// switching it on again as it was.</summary>
public sealed record OffAdapter(string Path, string Kind, double Weight = 1.0);

/// <summary>An adapter a model has and does not run.</summary>
/// <param name="Origin"><c>added</c>: sent to the server, in the container's folder for the model; <c>built_in</c>: one the
/// container carries for every model; <c>path</c>: a folder elsewhere on this host.</param>
internal sealed record InactiveAdapter(string Name, string Dir, string Kind, double Weight, string Origin);

/// <summary>
/// The adapters a model has but does not run (docs/server.md, "Switching an adapter off and on"): those switched off
/// (<see cref="ConfiguredModel.Off"/>), those its container carries that it was not given, and those sent to it that
/// nothing runs. A name is listed once, and never while an adapter of that name runs.
/// </summary>
internal static class InactiveAdapters
{
    public static List<InactiveAdapter> Of(ServedModel model, ModelHost? host)
    {
        var spec = model.Spec;
        string container = host?.ContainerFolder ?? spec.Path;
        // Not loaded and given no list of its own: it will run every one the container carries.
        bool allBuiltIn = host is null && spec.Adapters is null;
        var runs = host is not null
            ? host.AdapterNames.Concat(host.Loras.Select(l => l.Name))
            : (spec.Adapters ?? []).Concat((spec.Loras ?? []).Select(l => l.Path)).Select(TextGenerator.LiveAdapterName);
        var taken = new HashSet<string>(runs, StringComparer.Ordinal);
        string root = ModelAdapters.Root(container, spec.Id);
        var list = new List<InactiveAdapter>();

        foreach (var off in spec.Off ?? [])
        {
            string name = TextGenerator.LiveAdapterName(off.Path);
            if (Directory.Exists(off.Path) && taken.Add(name))
            {
                list.Add(new InactiveAdapter(name, off.Path, off.Kind, off.Weight, OriginOf(off.Path, root)));
            }
        }
        try
        {
            foreach (string dir in allBuiltIn ? [] : ShippedAdapters.List(container))
            {
                string name = TextGenerator.LiveAdapterName(dir);
                if (Directory.Exists(dir) && taken.Add(name))
                {
                    list.Add(new InactiveAdapter(name, dir, LoraAdapter.IsLora(dir) ? "lora" : "entail", 1.0, "built_in"));
                }
            }
            if (Directory.Exists(root))
            {
                // The newest upload of each name (its folder is name@time); one being unpacked, or on its way out, is neither.
                foreach (string dir in Directory.EnumerateDirectories(root, "*@*").OrderByDescending(d => d, StringComparer.Ordinal))
                {
                    bool lora = LoraAdapter.IsLora(dir);
                    if (!dir.EndsWith(".unpacked", StringComparison.Ordinal) && !AdapterRoutes.Leaving(dir) && (lora || IsEntail(dir)) &&
                        taken.Add(TextGenerator.LiveAdapterName(dir)))
                    {
                        list.Add(new InactiveAdapter(TextGenerator.LiveAdapterName(dir), dir, lora ? "lora" : "entail", 1.0, "added"));
                    }
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            ServerApp.Log($"adapters: {spec.Id}: those it does not run could not all be listed ({e.Message})");
        }
        return list;
    }

    /// <summary>As the adapter routes list them.</summary>
    public static JsonArray ToJson(IEnumerable<InactiveAdapter> list) => new(list.Select(a => (JsonNode?)new JsonObject
    {
        ["name"] = a.Name,
        ["kind"] = a.Kind,
        ["path"] = a.Dir,
        ["weight"] = a.Kind == "lora" ? a.Weight : null,
        ["origin"] = a.Origin,
    }).ToArray());

    private static string OriginOf(string dir, string root)
    {
        string? parent = Path.GetDirectoryName(Path.GetFullPath(dir).TrimEnd('/', '\\'));
        return parent is null ? "path" : ModelAdapters.Same(parent, root) ? "added"
            : Path.GetFileName(parent) == ShippedAdapters.Folder && File.Exists(Path.Combine(Path.GetDirectoryName(parent)!, "index.json")) ? "built_in" : "path";
    }

    private static bool IsEntail(string dir)
    {
        try
        {
            EntailAdapterManifest.Load(dir);
            return true;
        }
        catch (Exception e) when (e is EntailException or IOException or JsonException or InvalidOperationException or NullReferenceException)
        {
            return false;
        }
    }
}
