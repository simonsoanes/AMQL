using System.Collections.Concurrent;
using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference.DynamicAdapters;

namespace Amql.Server;

/// <summary>
/// Dynamic adapters on every peer (docs/server.md, "Dynamic adapters", "On every peer"). A server with peers
/// (<c>--peers</c>) repeats each change to a finished version on every model of every peer that serves the same
/// container, as <see cref="AdapterPeers"/> does for the adapters people maintain: a version that becomes ready or
/// active is sent whole (<c>PUT …/dynamic-adapters/{prefix}/versions/{version}</c>, its folder as a zip, with the
/// prefix's record only from a store that keeps text on disk; from one that keeps none, the version names its prefix
/// and its baked tools by hash), a prefix left with no active version is deactivated there, and a purged prefix is
/// purged there. Each peer serves its own copy; the model need
/// not be spread across nodes. Candidates never travel, nor anything of a bake in progress. Every call carries
/// <c>?peers=none</c>, under this server's API key; a peer that fails is reported in the answer's <c>peers</c> and
/// the log, and the local change stands. <c>POST …/dynamic-adapters/sync</c> makes every peer carry exactly this
/// model's ready and active versions, and purges there what was purged here.
/// <para>A purge leaves a mark in the registry (when; <see cref="DynamicAdapterStore.PurgedAt"/>): a version of that
/// prefix sent by a peer is refused (409 <c>dynamic_prefix_purged</c>) when it was made ready or active before the
/// purge, so a peer that was down during the purge does not bring it back by a sync of its own, even once newer
/// versions are kept. One made or activated after the purge is taken. The times are each node's own clock.</para>
/// </summary>
internal static class DynamicAdapterPeers
{
    /// <summary>The files a version's identity is the hash of: the LoRA itself, not its registration.</summary>
    public static readonly string[] AdapterFiles = ["adapter_config.json", "adapter_model.safetensors"];

    /// <summary>The file in a sent zip holding the prefix's record (its system prompt and tools), sent only by a store
    /// that keeps text on disk.</summary>
    public const string PrefixEntry = "prefix.json";

    private static readonly ConcurrentDictionary<string, (DateTime Write, long Length, string Sha)> Hashes = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The SHA-256 of a version's LoRA (<see cref="AdapterFiles"/>, each name and its bytes, in order), or null
    /// when its folder holds no LoRA. Kept per folder until a file changes.</summary>
    public static string? Sha256(string dir)
    {
        var files = AdapterFiles.Select(f => new FileInfo(Path.Combine(dir, f))).ToList();
        if (files.Any(f => !f.Exists))
        {
            return null;
        }
        var write = files.Max(f => f.LastWriteTimeUtc);
        long length = files.Sum(f => f.Length);
        if (Hashes.TryGetValue(dir, out var known) && known.Write == write && known.Length == length)
        {
            return known.Sha;
        }
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var f in files)
        {
            sha.AppendData(System.Text.Encoding.UTF8.GetBytes(f.Name + "\n"));
            using var stream = f.OpenRead();
            var buffer = new byte[1 << 16];
            int n;
            while ((n = stream.Read(buffer)) > 0)
            {
                sha.AppendData(buffer, 0, n);
            }
        }
        string hex = Convert.ToHexStringLower(sha.GetHashAndReset());
        Hashes[dir] = (write, length, hex);
        return hex;
    }

    /// <summary>Sends a finished version of <paramref name="prefix"/> to every peer model of this model's container,
    /// to be kept there as <paramref name="state"/> (<c>ready</c> or <c>active</c>).</summary>
    public static async Task<JsonArray> PushAsync(ServerSettings settings, ModelHost host, DynamicAdapterHost dynamic, string prefix,
        string version, string state)
    {
        string zip = ZipOf(dynamic, prefix, version);
        string? sha = Sha256(dynamic.Store.Versions(prefix).First(v => v.Version == version).Dir);
        try
        {
            return await AdapterPeers.OnEveryPeer(settings, host, TimeSpan.Zero, async (http, baseUrl, address, model) =>
            {
                var status = await StatusOf(http, baseUrl, model);
                var held = Version(status, prefix, version);
                if (held is not null && (string?)held["sha256"] == sha && (string?)held["state"] == state)
                {
                    return AdapterPeers.Result(address, model, "unchanged");
                }
                var changed = await Put(http, baseUrl, model, prefix, version, state, host.ContainerIdentity, zip);
                return changed is null
                    ? AdapterPeers.Result(address, model, "refused", detail: $"prefix {prefix} was purged there after {version} was made")
                    : AdapterPeers.Result(address, model, "changed", detail: (string?)changed["detail"]);
            });
        }
        finally
        {
            File.Delete(zip);
        }
    }

    /// <summary>Leaves <paramref name="prefix"/> with no active version on every peer model of this model's container.</summary>
    public static Task<JsonArray> DeactivateAsync(ServerSettings settings, ModelHost host, string prefix) =>
        AdapterPeers.OnEveryPeer(settings, host, TimeSpan.Zero, async (http, baseUrl, address, model) =>
            await Deactivate(http, baseUrl, model, prefix)
                ? AdapterPeers.Result(address, model, "changed")
                : AdapterPeers.Result(address, model, "unchanged"));

    /// <summary>Purges <paramref name="prefix"/> on every peer model of this model's container: <c>changed</c> where the
    /// peer held anything of it, <c>unchanged</c> where it held nothing (it is marked purged there all the same).</summary>
    public static Task<JsonArray> PurgeAsync(ServerSettings settings, ModelHost host, string prefix) =>
        AdapterPeers.OnEveryPeer(settings, host, TimeSpan.Zero, async (http, baseUrl, address, model) =>
            await Purge(http, baseUrl, model, prefix)
                ? AdapterPeers.Result(address, model, "changed")
                : AdapterPeers.Result(address, model, "unchanged"));

    /// <summary>
    /// Makes every peer model of this model's container carry exactly this model's finished versions: each ready
    /// and active one sent where the peer lacks it, holds other bytes (by SHA-256) or holds it in another state, a
    /// prefix purged here purged there unless the peer has a version of it made after the purge, and a prefix this
    /// model serves nothing for left with no active version there. A version the peer refuses because it purged the
    /// prefix after that version was made is counted as refused, not as a failure.
    /// </summary>
    public static async Task<JsonArray> SyncAsync(ServerSettings settings, ModelHost host, DynamicAdapterHost dynamic)
    {
        dynamic.Store.Refresh();
        var wanted = dynamic.Store.Prefixes().Concat(dynamic.Store.ActiveAdapters().Select(a => a.PrefixHash)).Distinct(StringComparer.Ordinal)
            .SelectMany(p => dynamic.Store.Versions(p).Where(v => v.State is "ready" or "active" && Directory.Exists(v.Dir))
                .Select(v => (Prefix: p, v.Version, v.State, Sha: Sha256(v.Dir))))
            .Where(v => v.Sha is not null).ToList();
        var activeHere = wanted.Where(v => v.State == "active").Select(v => v.Prefix).ToHashSet(StringComparer.Ordinal);
        var purgedHere = dynamic.Store.Purged();
        var zips = new ConcurrentDictionary<string, string>(StringComparer.Ordinal);
        string Zip(string prefix, string version) => zips.GetOrAdd(prefix + "/" + version, _ => ZipOf(dynamic, prefix, version));
        try
        {
            return await AdapterPeers.OnEveryPeer(settings, host, TimeSpan.Zero, async (http, baseUrl, address, model) =>
            {
                var status = await StatusOf(http, baseUrl, model);
                int sent = 0, deactivated = 0, purged = 0, refused = 0;
                // Ready ones first, so the active one is the last thing a prefix changes to.
                foreach (var v in wanted.OrderBy(v => v.State == "active"))
                {
                    var held = Version(status, v.Prefix, v.Version);
                    if (held is not null && (string?)held["sha256"] == v.Sha && (string?)held["state"] == v.State)
                    {
                        continue;
                    }
                    if (await Put(http, baseUrl, model, v.Prefix, v.Version, v.State, host.ContainerIdentity, Zip(v.Prefix, v.Version)) is null)
                    {
                        refused++;
                        continue;
                    }
                    sent++;
                }
                var gone = new HashSet<string>(StringComparer.Ordinal);
                foreach (var (hash, at) in purgedHere)
                {
                    // Only what the peer made before the purge here goes; a version it made since stays.
                    if (Prefix(status, hash) is { } there && !(there["versions"] as JsonArray ?? []).OfType<JsonObject>().Any(v => Time(v["at"]) > at) &&
                        await Purge(http, baseUrl, model, hash))
                    {
                        purged++;
                        gone.Add(hash);
                    }
                }
                foreach (var p in (status["prefixes"] as JsonArray ?? []).OfType<JsonObject>())
                {
                    string? hash = (string?)p["hash"];
                    if (hash is not null && !gone.Contains(hash) && p["active"] is JsonObject && !activeHere.Contains(hash) && await Deactivate(http, baseUrl, model, hash))
                    {
                        deactivated++;
                    }
                }
                string detail = $"{sent} version(s) sent, {deactivated} prefix(es) deactivated, {purged} purged" +
                                (refused > 0 ? $", {refused} version(s) refused (the prefix was purged there after they were made)" : "");
                return sent + deactivated + purged == 0
                    ? AdapterPeers.Result(address, model, "unchanged", detail: refused > 0 ? detail : null)
                    : AdapterPeers.Result(address, model, "changed", detail: detail);
            });
        }
        finally
        {
            foreach (string zip in zips.Values)
            {
                File.Delete(zip);
            }
        }
    }

    // The version's folder, and on disk the prefix's record, as one zip.
    private static string ZipOf(DynamicAdapterHost dynamic, string prefix, string version)
    {
        var info = dynamic.Store.Versions(prefix).FirstOrDefault(v => v.Version == version)
            ?? throw new InvalidOperationException($"prefix {prefix} has no version {version}");
        var record = dynamic.Store.InMemory ? null : dynamic.Store.ReadPrefix(prefix);
        string staging = Path.Combine(Path.GetTempPath(), $"amql-dynamic-peer-{Guid.NewGuid():N}");
        Directory.CreateDirectory(staging);
        try
        {
            foreach (string file in Directory.EnumerateFiles(info.Dir).Where(f => !f.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase)))
            {
                File.Copy(file, Path.Combine(staging, Path.GetFileName(file)));
            }
            if (record is not null)
            {
                File.WriteAllText(Path.Combine(staging, PrefixEntry), record.ToJson().ToJsonString());
            }
            return AdapterPeers.ZipOf(staging);
        }
        finally
        {
            Directory.Delete(staging, recursive: true);
        }
    }

    private static async Task<JsonObject> StatusOf(HttpClient http, string baseUrl, string model)
    {
        using var resp = await http.GetAsync($"{baseUrl}/v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters");
        string text = await resp.Content.ReadAsStringAsync();
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"GET dynamic-adapters answered {(int)resp.StatusCode}: {text}");
        }
        var status = JsonNode.Parse(text)!.AsObject();
        if (status["prefixes"] is null)
        {
            throw new InvalidOperationException($"its dynamic adapters are not open ({status["serving_refusal"]})");
        }
        return status;
    }

    private static JsonObject? Prefix(JsonObject status, string prefix) =>
        (status["prefixes"] as JsonArray ?? []).OfType<JsonObject>().FirstOrDefault(p => (string?)p["hash"] == prefix);

    private static DateTime? Time(JsonNode? node) =>
        node is JsonValue v && v.TryGetValue(out string? text) &&
        DateTime.TryParse(text, System.Globalization.CultureInfo.InvariantCulture, System.Globalization.DateTimeStyles.RoundtripKind, out var t)
            ? t.ToUniversalTime()
            : null;

    private static JsonObject? Version(JsonObject status, string prefix, string version) =>
        (status["prefixes"] as JsonArray ?? []).OfType<JsonObject>().FirstOrDefault(p => (string?)p["hash"] == prefix)?["versions"] is JsonArray versions
            ? versions.OfType<JsonObject>().FirstOrDefault(v => (string?)v["version"] == version)
            : null;

    // The answer's changed object, or null when the peer refused the version because it purged the prefix after it was made.
    private static async Task<JsonObject?> Put(HttpClient http, string baseUrl, string model, string prefix, string version, string state,
        string container, string zip)
    {
        using var body = new StreamContent(File.OpenRead(zip));
        body.Headers.ContentType = new("application/zip");
        string url = $"{baseUrl}/v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters/{Uri.EscapeDataString(prefix)}/versions/{Uri.EscapeDataString(version)}" +
                     $"?peers=none&state={state}&container={Uri.EscapeDataString(container)}";
        using var resp = await http.PutAsync(url, body);
        string text = await resp.Content.ReadAsStringAsync();
        if (resp.StatusCode == HttpStatusCode.Conflict && text.Contains("\"dynamic_prefix_purged\"", StringComparison.Ordinal))
        {
            return null;
        }
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"PUT {prefix}/{version} answered {(int)resp.StatusCode}: {text}");
        }
        return JsonNode.Parse(text)!["changed"] as JsonObject ?? new JsonObject();
    }

    // True when the peer held anything of the prefix and holds nothing now.
    private static async Task<bool> Purge(HttpClient http, string baseUrl, string model, string prefix)
    {
        using var resp = await http.DeleteAsync($"{baseUrl}/v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters/{Uri.EscapeDataString(prefix)}?purge=true&peers=none");
        string text = await resp.Content.ReadAsStringAsync();
        if (resp.StatusCode == HttpStatusCode.NotFound)
        {
            return false;
        }
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"DELETE {prefix}?purge=true answered {(int)resp.StatusCode}: {text}");
        }
        return true;
    }

    // True when the peer had an active version for the prefix and has none now.
    private static async Task<bool> Deactivate(HttpClient http, string baseUrl, string model, string prefix)
    {
        using var resp = await http.DeleteAsync($"{baseUrl}/v1/models/{Uri.EscapeDataString(model)}/dynamic-adapters/{Uri.EscapeDataString(prefix)}?peers=none");
        string text = await resp.Content.ReadAsStringAsync();
        if (resp.StatusCode == HttpStatusCode.NotFound)
        {
            return false;
        }
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"DELETE {prefix} answered {(int)resp.StatusCode}: {text}");
        }
        return true;
    }

    /// <summary>
    /// A version sent by a peer, received into <paramref name="dynamic"/>'s store from the unpacked zip in
    /// <paramref name="dir"/>: checked (a prefix record, when sent, hashes to <paramref name="prefixHash"/>, and without
    /// one the hash is taken as given; the LoRA fits this model's weights; <c>dynamic.json</c> names its baked tools or
    /// their hashes), stored under the same prefix and version (the record kept only by a store that keeps text), and
    /// kept as <paramref name="state"/>; an active one is loaded and served when the mode serves. The same bytes in the
    /// same state already here change nothing. Returns the <c>changed</c> object of the answer.
    /// </summary>
    public static JsonObject Receive(ModelHost host, DynamicAdapterHost dynamic, string prefixHash, string version, string state, string dir)
    {
        string prefixFile = Path.Combine(dir, PrefixEntry);
        DynamicPrefix? prefix = null;
        if (File.Exists(prefixFile))
        {
            var record = JsonNode.Parse(File.ReadAllText(prefixFile)) as JsonObject ?? throw new ApiException(400, $"{PrefixEntry} is not a JSON object");
            prefix = ScenarioHash.Prefix((string?)record["system"] ?? "", record["tools"] as JsonArray ?? []);
            if (prefix.Hash != prefixHash)
            {
                throw new ApiException(400, $"{PrefixEntry} is the record of prefix {prefix.Hash}, not {prefixHash}", param: "prefix");
            }
            File.Delete(prefixFile);
        }
        var registration = File.Exists(Path.Combine(dir, DynamicAdapterStore.DynamicFile))
            ? JsonNode.Parse(File.ReadAllText(Path.Combine(dir, DynamicAdapterStore.DynamicFile))) as JsonObject
            : null;
        if (registration?["prefix"] is JsonValue named && named.TryGetValue(out string? namedPrefix) && namedPrefix != prefixHash)
        {
            throw new ApiException(400, $"{DynamicAdapterStore.DynamicFile} is of prefix {namedPrefix}, not {prefixHash}", param: "prefix");
        }
        var tools = BakedTools.Read(registration, "baked_tools", "baked_tool_hashes")
            ?? throw new ApiException(400, $"the zip has no {DynamicAdapterStore.DynamicFile} naming the version's baked tools or their hashes");
        var info = registration!["info"] as JsonObject;
        // A prefix purged here takes back no version made before the purge (a peer that was down then still has it).
        if (dynamic.Store.PurgedAt(prefixHash) is { } purgedAt)
        {
            var made = new[] { Time(registration["ready_at"]), Time(registration["activated_at"]) }.Max();
            if (made is null || made <= purgedAt)
            {
                throw new ApiException(409, $"prefix {prefixHash} was purged here at {purgedAt.ToString("o", System.Globalization.CultureInfo.InvariantCulture)}; " +
                    $"{version} was made {(made is null ? "at a time it does not give" : "before, at " + made.Value.ToString("o", System.Globalization.CultureInfo.InvariantCulture))}, so it is not taken back",
                    code: "dynamic_prefix_purged", param: "prefix");
            }
        }
        string? sha = Sha256(dir) ?? throw new ApiException(400, $"the zip holds no LoRA ({string.Join(", ", AdapterFiles)})");
        try
        {
            var lora = Amql.Inference.LoraAdapter.Load(dir, $"dynamic-{prefixHash}-{version}");
            lora.ValidateAgainst(host.WeightStore ?? throw new ApiException(409, "the model has no stored weights to check the LoRA against"));
        }
        catch (Exception e) when (e is InvalidDataException or IOException or JsonException or ArgumentException)
        {
            throw new ApiException(409, $"the LoRA does not fit this model's weights: {e.Message}", code: "dynamic_version_mismatch");
        }
        dynamic.Store.Refresh();
        var here = dynamic.Store.Versions(prefixHash).FirstOrDefault(v => v.Version == version);
        string? shaHere = here is null ? null : Sha256(here.Dir);
        bool same = shaHere == sha;
        if (here is { State: "active" } && !same && Directory.Exists(here.Dir))
        {
            throw new ApiException(409, $"{version} of prefix {prefixHash} is active here with other bytes: deactivate it first", code: "dynamic_version_conflict");
        }
        if (!(same && here?.State == state))
        {
            if (!same)
            {
                dynamic.Store.ImportVersion(prefixHash, prefix, version, dir);
            }
            if (state == "active")
            {
                dynamic.Store.Activate(prefixHash, version, tools, info);
                dynamic.Refresh(asked: true);
            }
            else
            {
                dynamic.Store.SaveReady(prefixHash, version, tools, info);
            }
        }
        bool serving = state == "active" && dynamic.ServesVersion(prefixHash, version);
        string? detail = state != "active" ? "kept ready: served once activated"
            : serving ? null
            : !dynamic.Serves ? $"stored and active, not served: the mode here is {DynamicAdapterHost.ModeName(dynamic.Mode)}"
            : $"stored and active, not served: {dynamic.ServingRefusal ?? "it did not load (see the status)"}";
        ServerApp.Log($"dynamic adapters: {host.Id}: prefix {prefixHash} {version} received from a peer as {state}" + (detail is null ? "" : $" ({detail})"));
        return new JsonObject
        {
            ["prefix"] = prefixHash,
            ["version"] = version,
            ["state"] = state,
            ["sha256"] = sha,
            ["unchanged"] = same && here?.State == state,
            ["serving"] = serving,
            ["detail"] = detail,
        };
    }
}
