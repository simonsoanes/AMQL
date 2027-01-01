using System.IO;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Gui.Services;
using Amql.Inference;

namespace Amql.Gui.Explorer;

/// <summary>An adapter the Explorer switches: an Entail adapter or a LoRA by name, one a build run made and the model was not
/// given (<paramref name="FromRun"/>), or a version of a dynamic adapter (its prefix's hash as the name).</summary>
public sealed record AdapterSwitch(string Name, string Kind, bool FromRun = false, string? Version = null);

/// <summary>
/// Where the Explorer reads a container from: a folder on this machine, a model a server runs, or a container in a
/// server's model store. Each answers the same JSON (<see cref="ContainerDescription"/>), so the tree is drawn alike;
/// a server reads its own files and sends only the description and the windows of tensors asked for.
/// </summary>
public abstract class ExplorerSource
{
    private static bool NameCharacter(char c) => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+';

    internal static string AdapterNameFor(string folder) =>
        string.Concat(Path.GetFileName(Path.TrimEndingDirectorySeparator(folder))
            .Select(c => NameCharacter(c) ? c : '-')).TrimStart('.');

    internal static bool ValidAdapterName(string name) => name.Length > 0 && name[0] != '.' && name.All(NameCharacter);

    /// <summary>What the header shows: a folder, or "model on server".</summary>
    public abstract string Title { get; }

    /// <summary>The container folder when it is on this machine (the visualiser, the tokenizer and the layer type
    /// dialogs need its files); null for one on a server.</summary>
    public virtual string? LocalPath => null;

    /// <summary>Null when adapters can be added and removed here; else why not.</summary>
    public abstract string? AdapterChangeRefusal { get; }

    /// <summary>Whether a LoRA can be added (a running model takes both kinds; a container on disk carries Entail adapters).</summary>
    public virtual bool TakesLora => false;

    public abstract Task<JsonObject> DescribeAsync(CancellationToken cancel = default);

    public abstract Task<JsonArray> TensorsAsync(string objectId, CancellationToken cancel = default);

    public abstract Task<JsonObject> TensorAsync(string objectId, string tensor, CancellationToken cancel = default);

    /// <summary>The expert map's values for a concept, for one expert, or what each expert is most for
    /// (<see cref="ExpertMapDescription.Values"/>).</summary>
    public abstract Task<JsonObject> ExpertsAsync(string? concept = null, int? layer = null, int? expert = null, CancellationToken cancel = default);

    /// <summary>Adds the adapter in <paramref name="folder"/> under <paramref name="name"/>; answers what was done.</summary>
    public virtual Task<string> AddAdapterAsync(string name, string folder, string? kind, double weight, CancellationToken cancel = default) =>
        throw new InvalidOperationException(AdapterChangeRefusal ?? "adapters cannot be changed here");

    public virtual Task<string> RemoveAdapterAsync(string name, string? kind, CancellationToken cancel = default) =>
        throw new InvalidOperationException(AdapterChangeRefusal ?? "adapters cannot be changed here");

    /// <summary>Whether adapters are switched on and off here (a model a server runs).</summary>
    public virtual bool Switches => false;

    /// <summary>What to ask before an adapter is switched: a server's replies change at once.</summary>
    internal static string SwitchQuestion(ExplorerSource source, ExplorerNode node) =>
        $"Switch {(node.IsOn ? "off" : "on")} {node.Label}\non {source.Title}?\n\nThis changes the replies that follow, for everyone using the server, and on its peers. "
        + (node.IsOn ? "The adapter is kept, to switch on again."
            : node.Switch is { Version: not null } ? "It is served in place of the version its prompts have now, if any."
            : "A model that is not loaded is loaded for it.");

    /// <summary>Switches an adapter on or off, keeping it; answers what was done.</summary>
    public virtual Task<string> SwitchAdapterAsync(AdapterSwitch adapter, bool on, CancellationToken cancel = default) =>
        throw new InvalidOperationException("adapters are switched on a model a server runs");

    /// <summary>Whether <see cref="TraceAsync"/> runs a prompt where the container is, on a server.</summary>
    public virtual bool Traces => false;

    /// <summary>Runs a prompt with every operator watched and writes the trace into <paramref name="file"/> as it arrives
    /// (<see cref="ServerClient.TraceAsync"/>).</summary>
    public virtual Task<(int Exit, string? Error)> TraceAsync(JsonObject body, string file, Action<string> onLine, CancellationToken cancel) =>
        throw new InvalidOperationException("this container is on this machine: amql-cli runs it");

    /// <summary>The settings the model carries, described (docs/server.md, "Settings a model carries").</summary>
    public abstract Task<JsonObject> SettingsAsync(CancellationToken cancel = default);

    /// <summary>Changes them (null clears one) and answers as <see cref="SettingsAsync"/> does. With
    /// <paramref name="reload"/> a running model is loaded again when a change needs it.</summary>
    public abstract Task<JsonObject> ChangeSettingsAsync(JsonObject changes, bool reload, CancellationToken cancel = default);

    /// <summary>Where the settings of a container on this machine are best changed: through this machine's server when it
    /// lists the model, so that they apply to it at once, else in the folder.</summary>
    public static async Task<ExplorerSource> ForSettingsAsync(ServerProfile profile, string path)
    {
        if (ServerController.Instance.IsRunning && ServerOptions.Served(profile, path) is { Enabled: true } served)
        {
            var client = ServerClient.ForRunningServer();
            if ((await client.ModelSettingsAsync(served.EffectiveId)).Ok)
            {
                return new ServerModelSource(client, "this machine's server", served.EffectiveId);
            }
        }
        return new LocalContainerSource(path);
    }

    protected static T Ok<T>(ApiResult<T> r, string doing) =>
        r.Ok ? r.Value! : throw new InvalidOperationException(r.RouteMissing
            ? $"{doing}: the server's build cannot do this; update it to look into and change its models from here"
            : $"{doing}: {r.Error}");
}

/// <summary>A container folder on this machine. Its adapters are the ones it carries (Entail, in <c>adapters/</c>).</summary>
public sealed class LocalContainerSource(string path) : ExplorerSource
{
    public override string Title => path;

    public override string? LocalPath => path;

    public override string? AdapterChangeRefusal => null;

    public override Task<JsonObject> DescribeAsync(CancellationToken cancel = default) => Task.Run(() => ContainerDescription.Describe(path), cancel);

    public override Task<JsonArray> TensorsAsync(string objectId, CancellationToken cancel = default) =>
        Task.Run(() => ContainerDescription.Tensors(path, objectId), cancel);

    public override Task<JsonObject> TensorAsync(string objectId, string tensor, CancellationToken cancel = default) =>
        Task.Run(() => ContainerDescription.Tensor(path, objectId, tensor), cancel);

    public override Task<JsonObject> ExpertsAsync(string? concept = null, int? layer = null, int? expert = null, CancellationToken cancel = default) =>
        Task.Run(() => ExpertMapDescription.Values(path, concept, layer, expert), cancel);

    public override Task<JsonObject> SettingsAsync(CancellationToken cancel = default) =>
        Task.Run(() => Amql.Vindex3.ModelSettings.DescribeDir(path), cancel);

    public override Task<JsonObject> ChangeSettingsAsync(JsonObject changes, bool reload, CancellationToken cancel = default) => Task.Run(() =>
    {
        Amql.Vindex3.ModelSettings.Change(path, changes);
        return Amql.Vindex3.ModelSettings.DescribeDir(path);
    }, cancel);

    public override Task<string> AddAdapterAsync(string name, string folder, string? kind, double weight, CancellationToken cancel = default) =>
        Task.Run(() =>
        {
            if (kind == "lora" || LoraAdapter.IsLora(folder))
            {
                throw new InvalidOperationException(
                    "a container carries Entail adapters only. Run a LoRA on a served model (explore it from the server monitor), " +
                    "or fold it into the weights with 'amql-cli fold'.");
            }
            ShippedAdapters.Attach(path, [(name, folder)]);
            return $"'{name}' is now carried by the container (copied into adapters/{name}).";
        }, cancel);

    public override Task<string> RemoveAdapterAsync(string name, string? kind, CancellationToken cancel = default) =>
        Task.Run(() => ShippedAdapters.Detach(path, name)
            ? $"'{name}' was taken out of the container and its folder deleted."
            : throw new InvalidOperationException($"the container carries no adapter named '{name}'"), cancel);
}

/// <summary>A model a server runs: described by the server, its adapters changed live through the adapter routes.</summary>
public sealed class ServerModelSource(ServerClient client, string serverLabel, string model) : ExplorerSource
{
    public string Model => model;

    public override string Title => $"{model} on {serverLabel}";

    public override string? AdapterChangeRefusal => null;

    public override bool TakesLora => true;

    public override bool Switches => true;

    public override bool Traces => true;

    public override Task<(int Exit, string? Error)> TraceAsync(JsonObject body, string file, Action<string> onLine, CancellationToken cancel) =>
        client.TraceAsync(model, container: false, body, file, onLine, cancel);

    /// <summary>The server's description, with <c>built</c>: the adapters its finished build runs made over this model that
    /// it was not given yet.</summary>
    public override async Task<JsonObject> DescribeAsync(CancellationToken cancel = default)
    {
        var d = Ok(await client.ExploreAsync(model, cancel: cancel), $"{model} could not be described");
        // A server that keeps no runs, or an older one, has none to show.
        if ((await client.AdapterRunsAsync(cancel)) is { Ok: true, Value: { } runs })
        {
            d["built"] = Built(runs, d["running"] as JsonObject, model);
        }
        return d;
    }

    /// <summary>The runs that ended with an adapter for this model which no adapter it has is named after. A self-train
    /// run's is left out: it is a router, put in by the run itself.</summary>
    internal static JsonArray Built(JsonArray runs, JsonObject? running, string model)
    {
        var has = new[] { "entail", "lora", "inactive" }.SelectMany(k => running?[k] as JsonArray ?? [])
            .Select(a => a?["name"]?.ToString()).ToHashSet(StringComparer.Ordinal);
        return new JsonArray(runs.OfType<JsonObject>()
            .Where(r => r["over"]?.ToString() == model && r["state"]?.ToString() == "finished" && r["kind"]?.ToString() is "entail" or "lora"
                && !has.Contains(r["name"]?.ToString()))
            .Select(r => r.DeepClone()).ToArray());
    }

    public override async Task<string> SwitchAdapterAsync(AdapterSwitch adapter, bool on, CancellationToken cancel = default)
    {
        if (adapter.Version is { } version)
        {
            var served = Ok(await client.SwitchDynamicAdapterAsync(model, adapter.Name, version, on, cancel), $"the dynamic adapter was not switched {(on ? "on" : "off")}");
            string? error = (served["changed"] as JsonObject)?["error"]?.ToString();
            return (on ? $"{version} of prefix {Short(adapter.Name)} is served from the prefix's next request."
                : $"Prefix {Short(adapter.Name)} is served without an adapter; its versions are kept.") + (error is null ? "" : $" It could not be loaded: {error}") + Peers(served);
        }
        if (adapter.FromRun)
        {
            var added = Ok(await client.AddBuiltAdapterAsync(model, adapter.Name, adapter.Kind, cancel), $"'{adapter.Name}' was not added");
            return Said(added, adapter.Name, "added") + Peers(added);
        }
        var answer = Ok(await client.SwitchAdapterAsync(model, adapter.Name, adapter.Kind, on, cancel), $"'{adapter.Name}' was not switched {(on ? "on" : "off")}");
        return (on ? Said(answer, adapter.Name, "switched on") : $"{adapter.Kind} adapter '{adapter.Name}' is off on {model}; it is kept, to switch on again.") + Peers(answer);
    }

    internal static string Short(string hash) => hash.Length > 12 ? hash[..12] : hash;

    public override async Task<JsonArray> TensorsAsync(string objectId, CancellationToken cancel = default) =>
        Ok(await client.ExploreTensorsAsync(model, objectId, cancel: cancel), $"the tensors of {objectId} could not be listed");

    public override async Task<JsonObject> TensorAsync(string objectId, string tensor, CancellationToken cancel = default) =>
        Ok(await client.ExploreTensorAsync(model, objectId, tensor, cancel: cancel), $"{tensor} could not be read");

    public override async Task<JsonObject> ExpertsAsync(string? concept = null, int? layer = null, int? expert = null, CancellationToken cancel = default) =>
        Ok(await client.ExploreExpertsAsync(model, concept, layer, expert, cancel: cancel), $"the expert map of {model} could not be read");

    public override async Task<JsonObject> SettingsAsync(CancellationToken cancel = default) =>
        Ok(await client.ModelSettingsAsync(model, cancel: cancel), $"the settings of {model} could not be read");

    public override async Task<JsonObject> ChangeSettingsAsync(JsonObject changes, bool reload, CancellationToken cancel = default) =>
        Ok(await client.ChangeModelSettingsAsync(model, changes, reload, cancel: cancel), $"the settings of {model} were not changed");

    public override async Task<string> AddAdapterAsync(string name, string folder, string? kind, double weight, CancellationToken cancel = default)
    {
        var answer = Ok(await client.PutAdapterAsync(model, name, folder, kind, weight, cancel), $"'{name}' was not added");
        return Said(answer, name, "added") + Peers(answer);
    }

    public override async Task<string> RemoveAdapterAsync(string name, string? kind, CancellationToken cancel = default)
    {
        var answer = Ok(await client.DeleteAdapterAsync(model, name, kind, cancel), $"'{name}' was not taken away");
        return Said(answer, name, "removed") + Peers(answer);
    }

    private string Said(JsonObject answer, string name, string verb)
    {
        var changed = answer["changed"] as JsonObject;
        string action = changed?["action"]?.GetValue<string>() ?? verb;
        string kind = changed?["kind"]?.GetValue<string>() ?? "";
        string text = $"{kind} adapter '{name}' {action} on {model}; it is kept in the model's settings, so a restart runs the same adapters.".TrimStart();
        if (changed?["weights"] is JsonObject w)
        {
            text += $" Weights rebuilt ({w["mode"]}, {w["built_ms"]} ms to build, device held {w["held_ms"]} ms).";
        }
        return text;
    }

    private static string Peers(JsonObject answer) =>
        answer["peers"] is JsonArray { Count: > 0 } peers ? $" Repeated on {peers.Count} peer server(s)." : "";
}

/// <summary>A container in a server's model store (no model need run from it). Its adapters are seen, not changed:
/// a store container is changed by uploading a new version, or through a model that runs it.</summary>
public sealed class ServerContainerSource(ServerClient client, string serverLabel, string container) : ExplorerSource
{
    public override string Title => $"{container} in {serverLabel}'s model store";

    public override bool Traces => true;

    public override Task<(int Exit, string? Error)> TraceAsync(JsonObject body, string file, Action<string> onLine, CancellationToken cancel) =>
        client.TraceAsync(container, container: true, body, file, onLine, cancel);

    public override string? AdapterChangeRefusal =>
        "a container in a server's store is not changed in place: explore a model that runs it to change the adapters it runs.";

    public override async Task<JsonObject> DescribeAsync(CancellationToken cancel = default) =>
        Ok(await client.ExploreAsync(container, container: true, cancel), $"{container} could not be described");

    public override async Task<JsonArray> TensorsAsync(string objectId, CancellationToken cancel = default) =>
        Ok(await client.ExploreTensorsAsync(container, objectId, container: true, cancel), $"the tensors of {objectId} could not be listed");

    public override async Task<JsonObject> TensorAsync(string objectId, string tensor, CancellationToken cancel = default) =>
        Ok(await client.ExploreTensorAsync(container, objectId, tensor, container: true, cancel: cancel), $"{tensor} could not be read");

    public override async Task<JsonObject> ExpertsAsync(string? concept = null, int? layer = null, int? expert = null, CancellationToken cancel = default) =>
        Ok(await client.ExploreExpertsAsync(container, concept, layer, expert, container: true, cancel), $"the expert map of {container} could not be read");

    public override async Task<JsonObject> SettingsAsync(CancellationToken cancel = default) =>
        Ok(await client.ModelSettingsAsync(container, container: true, cancel), $"the settings of {container} could not be read");

    public override async Task<JsonObject> ChangeSettingsAsync(JsonObject changes, bool reload, CancellationToken cancel = default) =>
        Ok(await client.ChangeModelSettingsAsync(container, changes, reload: false, container: true, cancel), $"the settings of {container} were not changed");
}
