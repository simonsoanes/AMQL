using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>One model as the state file records it.</summary>
/// <param name="Id">The model's id.</param>
/// <param name="FromConfig">It came from the start settings (<c>--model</c>, <c>--config</c>); its settings
/// are recorded only when they were changed at run time.</param>
/// <param name="Spec">Its settings when recorded (a model added at run time, or a start model changed at run
/// time); null: as the start settings give them.</param>
/// <param name="Wanted">Whether it was asked to be loaded (and not unloaded since).</param>
public sealed record StateEntry(string Id, bool FromConfig, ConfiguredModel? Spec, bool Wanted);

/// <summary>What a state file holds: the models in order, the start models deleted at run time, and the peer list
/// saved at run time (<c>PUT /amql/peers</c>; null: none saved, the start settings' list applies).</summary>
public sealed record ServerState(IReadOnlyList<StateEntry> Models, IReadOnlyList<string> RemovedConfig, IReadOnlyList<string>? Peers = null);

/// <summary>
/// The server's state file (<c>--state &lt;file&gt;</c>; docs/server.md, "Settings that survive a restart"):
/// models added at run time, distributions set or removed, start models deleted, and which models are
/// wanted loaded, and the peer list saved at run time (an optional top-level <c>"peers"</c> array, written only once
/// one is saved; it wins over <c>--peers</c>, <c>AMQL_PEERS</c> and <c>--config</c>). It is applied at the next start, after the start settings. Keys are never written: a
/// distribution with its own key is written without it (and waits for it after a restart).
/// <para>Writes are atomic: a temporary file beside it, flushed, then moved over it. A file that cannot
/// be read is reported and ignored (and kept beside it as <c>.unreadable</c>); it never stops the start.</para>
/// </summary>
public sealed class ServerStateFile
{
    public const int Version = 1;
    private readonly object _write = new();
    private string? _last;

    public ServerStateFile(string path) => Path = System.IO.Path.GetFullPath(path);

    public string Path { get; }

    /// <summary>The file's contents; an empty state when it does not exist; null and the reason when it
    /// cannot be read (the file is then copied to <c>.unreadable</c>, once).</summary>
    public ServerState? Read(out string? error)
    {
        error = null;
        if (!File.Exists(Path))
        {
            return new ServerState([], []);
        }
        try
        {
            return Parse(File.ReadAllText(Path));
        }
        catch (Exception e) when (e is JsonException or InvalidDataException or IOException or UnauthorizedAccessException or
                                       InvalidOperationException or FormatException or ArgumentException)
        {
            error = e.Message;
            try
            {
                File.Copy(Path, Path + ".unreadable", overwrite: true);
            }
            catch (Exception)
            {
                // Reported anyway.
            }
            return null;
        }
    }

    /// <summary>Reads a state document; throws <see cref="InvalidDataException"/> (or a JSON error) when it is not one.</summary>
    public static ServerState Parse(string text)
    {
        var root = JsonNode.Parse(text) as JsonObject ?? throw new InvalidDataException("the state file is not a JSON object");
        if (root["version"]?.GetValue<int>() is not Version)
        {
            throw new InvalidDataException($"the state file is not of version {Version}");
        }
        var models = new List<StateEntry>();
        int i = 0;
        foreach (var node in root["models"] as JsonArray ?? throw new InvalidDataException("the state file has no \"models\" array"))
        {
            string where = $"state models[{i++}]";
            var o = node as JsonObject ?? throw new InvalidDataException($"{where}: not an object");
            string id = o["id"]?.GetValue<string>() is { Length: > 0 } s ? s : throw new InvalidDataException($"{where}: no id");
            bool fromConfig = o["source"]?.GetValue<string>() switch
            {
                "config" => true,
                "runtime" => false,
                var other => throw new InvalidDataException($"{where}: source is config or runtime, not '{other}'"),
            };
            ConfiguredModel? spec = null;
            if (o["model"] is JsonObject entry)
            {
                using var doc = JsonDocument.Parse(entry.ToJsonString());
                spec = ServerConfig.ParseModel(doc.RootElement, where, Directory.GetCurrentDirectory(), id);
                if (o["own_key_not_kept"]?.GetValue<bool>() == true && spec.Distribution is { } d)
                {
                    spec = spec with { Distribution = d with { OwnKeyNotKept = true } };
                }
            }
            else if (!fromConfig)
            {
                throw new InvalidDataException($"{where}: a model added at run time needs its settings (\"model\")");
            }
            models.Add(new StateEntry(id, fromConfig, spec, o["wanted"]?.GetValue<bool>() ?? false));
        }
        var removed = (root["removed"] as JsonArray ?? []).Select(n => n!.GetValue<string>()).ToList();
        // "peers" is optional: a file written before it existed has none (the start settings' list applies).
        List<string>? peers = null;
        if (root["peers"] is { } peersNode)
        {
            peers = (peersNode as JsonArray ?? throw new InvalidDataException("the state file's \"peers\" is not an array"))
                .Select((n, k) => AdapterPeers.CheckAddress(n?.GetValue<string>() ?? "", $"state peers[{k}]")).ToList();
        }
        return new ServerState(models, removed, peers);
    }

    /// <summary>The document for <paramref name="state"/>.</summary>
    public static string Format(ServerState state)
    {
        var models = new JsonArray();
        foreach (var m in state.Models)
        {
            var o = new JsonObject { ["id"] = m.Id, ["source"] = m.FromConfig ? "config" : "runtime" };
            if (m.Spec is { } spec)
            {
                o["model"] = ServerConfig.ToJson(spec, out bool ownKey);
                if (ownKey)
                {
                    o["own_key_not_kept"] = true;
                }
            }
            o["wanted"] = m.Wanted;
            models.Add(o);
        }
        var root = new JsonObject
        {
            ["version"] = Version,
            ["models"] = models,
            ["removed"] = new JsonArray(state.RemovedConfig.Select(r => (JsonNode?)r).ToArray()),
        };
        if (state.Peers is { } peers)
        {
            root["peers"] = new JsonArray(peers.Select(p => (JsonNode?)p).ToArray());
        }
        return root.ToJsonString(new JsonSerializerOptions { WriteIndented = true });
    }

    /// <summary>Writes <paramref name="state"/> when it differs from what was last written: a temporary file
    /// beside the state file, flushed to disk, then moved over it. A failure is logged, never thrown: false then.</summary>
    public bool Write(ServerState state)
    {
        string text = Format(state);
        lock (_write)
        {
            if (text == _last)
            {
                return true;
            }
            string temp = Path + ".tmp";
            try
            {
                if (System.IO.Path.GetDirectoryName(Path) is { Length: > 0 } dir)
                {
                    Directory.CreateDirectory(dir);
                }
                using (var file = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
                using (var writer = new StreamWriter(file))
                {
                    writer.Write(text);
                    writer.Flush();
                    file.Flush(flushToDisk: true);
                }
                File.Move(temp, Path, overwrite: true);
                _last = text;
                return true;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} state file {Path}: not written: {e.Message}");
                return false;
            }
        }
    }
}
