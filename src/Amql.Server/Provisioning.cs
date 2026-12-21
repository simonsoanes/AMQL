using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

/// <summary>
/// A provisioning manifest (docs/provisioning.md): what a server serves and the files it needs, written by a backup
/// (<c>POST /amql/backup</c>) into a folder beside a copy of those files, and read at start by <c>--provision</c>,
/// which brings the files down and serves the models.
/// <code>
/// {"version": 1, "created": "…", "server_args": ["--kv-format", "nvfp4"],
///  "models": [{"id": "qwen", "path": "qwen4-35b", "wanted": true, …any --config setting…}],
///  "files":  [{"path": "qwen4-35b/index.json", "size": 1234, "modified": "2026-12-19T10:00:00Z"}]}
/// </code>
/// Paths are relative to the manifest's folder (or URL), always with forward slashes. A file is brought over when the
/// copy is missing, a different size, or older than the manifest says: nothing is hashed or verified, since the
/// files are large and the storage may be slow or remote, and nothing at the destination is deleted.
/// </summary>
public static class Provisioning
{
    public const string ManifestName = "amql-manifest.json";
    public const int Version = 1;

    /// <summary>Folders inside a container a backup leaves out (paged-out prompt state belongs to the host).</summary>
    private static readonly HashSet<string> SkippedFolders = new(StringComparer.OrdinalIgnoreCase) { "kv-cache" };

    /// <summary>Two dates closer than this are the same (FAT and some web servers keep 2 s).</summary>
    private static readonly TimeSpan Slack = TimeSpan.FromSeconds(2);

    /// <summary>Flags of this server that are not written to a manifest: paths of this host, its secrets, its
    /// hardware, and the models themselves (which the manifest lists). Each takes a value.</summary>
    private static readonly HashSet<string> HostFlags = new(StringComparer.Ordinal)
    {
        "--model", "--config", "--adapter", "--state", "--api-key", "--cluster-key", "--urls", "--model-store", "--voice-store",
        "--train-runs", "--kv-dir", "--prefix-dir", "--dynamic-adapters-dir", "--gpu-device", "--gpu-memory", "--max-ram",
        "--cluster-listen", "--cluster-name", "--cluster-capacity", "--peers", "--ngram-pack", "--memory-pack",
        "--provision", "--provision-key", "--provision-dir", "--provision-serve",
    };

    /// <summary>The server's own flags worth carrying to another host: <paramref name="args"/> less <see cref="HostFlags"/>.</summary>
    public static List<string> PortableArgs(IReadOnlyList<string> args)
    {
        var kept = new List<string>();
        for (int i = 0; i < args.Count; i++)
        {
            if (HostFlags.Contains(args[i]))
            {
                i++;   // and its value
                continue;
            }
            kept.Add(args[i]);
        }
        return kept;
    }

    // ── backup ──────────────────────────────────────────────────────────

    /// <summary>What a backup did.</summary>
    public sealed record BackupResult(int Models, int Files, int Copied, long BytesCopied, string Manifest);

    /// <summary>
    /// Writes <paramref name="models"/> into <paramref name="folder"/>: each container is copied to its top level (so the
    /// folder is also a model store, and containers already there are updated in place), each adapter or LoRA outside
    /// one under adapters/ or loras/, where the copy is missing, a different size or older than the source, then the manifest
    /// is written (last, atomically, so that a reader never sees one naming files not yet there). Files already in the
    /// folder that the manifest no longer names are left alone.
    /// </summary>
    public static BackupResult Backup(IReadOnlyList<(ConfiguredModel Spec, bool Wanted)> models, IReadOnlyList<string> serverArgs,
                                      string folder, Action<string>? log = null, CancellationToken cancel = default,
                                      Func<string, IDisposable?>? hold = null)
    {
        folder = Path.GetFullPath(folder);
        Directory.CreateDirectory(folder);
        // Source path (file or folder) -> its place in the backup, relative.
        var places = new Dictionary<string, string>(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
        var taken = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        string Place(string source, string under)
        {
            source = Path.GetFullPath(source).TrimEnd('/', '\\');
            if (places.TryGetValue(source, out var known))
            {
                return known;
            }
            // Inside a container already placed: the same file in it.
            foreach (var (root, rel) in places)
            {
                if (source.StartsWith(root + Path.DirectorySeparatorChar, places.Comparer == StringComparer.Ordinal ? StringComparison.Ordinal : StringComparison.OrdinalIgnoreCase))
                {
                    return places[source] = rel + "/" + Path.GetRelativePath(root, source).Replace('\\', '/');
                }
            }
            string name = Path.GetFileName(source);
            string place = under.Length > 0 ? $"{under}/{name}" : name;
            if (!taken.Add(place))
            {
                // Another source of that name: a suffix from the source's path, the same at every backup.
                string hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(source)))[..8].ToLowerInvariant();
                place = under.Length > 0 ? $"{under}/{name}-{hash}" : $"{name}-{hash}";
                taken.Add(place);
            }
            return places[source] = place;
        }

        var entries = new JsonArray();
        foreach (var (spec, wanted) in models)
        {
            var o = ServerConfig.ToJson(spec, out _);
            o["path"] = Place(spec.Path, "");   // at the top, as a model store holds them
            if (o["adapters"] is JsonArray adapters)
            {
                o["adapters"] = new JsonArray(adapters.Select(a => (JsonNode?)Place(a!.GetValue<string>(), "adapters")).ToArray());
            }
            if (o["loras"] is JsonArray loras)
            {
                o["loras"] = new JsonArray(loras.Select(l => (JsonNode?)(l is JsonObject lo
                    ? new JsonObject { ["path"] = Place(lo["path"]!.GetValue<string>(), "loras"), ["weight"] = lo["weight"]!.DeepClone() }
                    : JsonValue.Create(Place(l!.GetValue<string>(), "loras")))).ToArray());
            }
            o.Remove("kv_dir");   // a folder of this host
            o["wanted"] = wanted;
            entries.Add(o);
        }

        var files = new JsonArray();
        int count = 0, copied = 0;
        long bytes = 0;
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (source, rel) in places.OrderBy(p => p.Value, StringComparer.Ordinal))
        {
            // a container something still writes (a loaded micromodel) is held still while it is copied
            using var held = hold?.Invoke(source);
            // a micromodel's files are small and rewritten in place by the model that owns them (its checkpoint, a
            // version of the same number made on another node): they are compared by content, not size and date
            bool byContent = Directory.Exists(source) && Amql.MicroModel.Hosting.MicroModelContainer.Is(source);
            IEnumerable<(string File, string Rel)> listed = File.Exists(source) ? [(source, rel)]
                : Directory.Exists(source) ? Walk(source).ToList().Select(f => (f, rel + "/" + Path.GetRelativePath(source, f).Replace('\\', '/')))
                : throw new IOException($"{source}: not found");
            foreach (var (file, fileRel) in listed)
            {
                cancel.ThrowIfCancellationRequested();
                if (!seen.Add(fileRel))
                {
                    continue;   // a container named twice, or an adapter inside one
                }
                var info = new FileInfo(file);
                string target = Path.Combine(folder, fileRel.Replace('/', Path.DirectorySeparatorChar));
                string? sha = byContent ? Sha256Of(file) : null;
                if (sha is not null ? !SameContent(target, info.Length, sha) : NeedsCopy(info.Length, info.LastWriteTimeUtc, target))
                {
                    log?.Invoke($"backup: {fileRel} ({info.Length / (1 << 20)} MiB)");
                    CopyFile(file, target, info.LastWriteTimeUtc, cancel);
                    copied++;
                    bytes += info.Length;
                }
                var entry = new JsonObject
                {
                    ["path"] = fileRel,
                    ["size"] = info.Length,
                    ["modified"] = info.LastWriteTimeUtc.ToString("O", CultureInfo.InvariantCulture),
                };
                if (sha is not null)
                {
                    entry["sha256"] = sha;
                }
                files.Add(entry);
                count++;
            }
        }

        var manifest = new JsonObject
        {
            ["version"] = Version,
            ["created"] = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            ["server_args"] = new JsonArray(serverArgs.Select(a => (JsonNode?)a).ToArray()),
            ["models"] = entries,
            ["files"] = files,
        };
        string path = Path.Combine(folder, ManifestName);
        string temp = path + ".tmp";
        File.WriteAllText(temp, manifest.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        File.Move(temp, path, overwrite: true);
        return new BackupResult(models.Count, count, copied, bytes, path);
    }

    private static IEnumerable<string> Walk(string root)
    {
        foreach (var file in Directory.EnumerateFiles(root))
        {
            if (!file.EndsWith(".tmp", StringComparison.OrdinalIgnoreCase) && !file.EndsWith(".part", StringComparison.OrdinalIgnoreCase))
            {
                yield return file;
            }
        }
        foreach (var dir in Directory.EnumerateDirectories(root))
        {
            if (SkippedFolders.Contains(Path.GetFileName(dir)))
            {
                continue;
            }
            foreach (var file in Walk(dir))
            {
                yield return file;
            }
        }
    }

    /// <summary>The copy at <paramref name="target"/> is missing, a different size, or older than the source.</summary>
    private static string Sha256Of(string path)
    {
        using var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        return Convert.ToHexString(SHA256.HashData(f)).ToLowerInvariant();
    }

    /// <summary>Whether <paramref name="target"/> holds exactly these bytes (by size, then SHA-256).</summary>
    public static bool SameContent(string target, long size, string sha256)
    {
        var have = new FileInfo(target);
        return have.Exists && have.Length == size && string.Equals(Sha256Of(target), sha256, StringComparison.OrdinalIgnoreCase);
    }

    public static bool NeedsCopy(long size, DateTime modifiedUtc, string target)
    {
        var have = new FileInfo(target);
        return !have.Exists || have.Length != size || modifiedUtc - have.LastWriteTimeUtc > Slack;
    }

    private static void CopyFile(string source, string target, DateTime modifiedUtc, CancellationToken cancel)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(target)!);
        string part = target + ".part";
        using (var from = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 20))
        using (var to = new FileStream(part, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
        {
            from.CopyToAsync(to, 1 << 22, cancel).GetAwaiter().GetResult();
        }
        File.Move(part, target, overwrite: true);
        File.SetLastWriteTimeUtc(target, modifiedUtc);
    }

    // ── provisioning ────────────────────────────────────────────────────

    /// <summary>What provisioning gives the start: the server flags the manifest carries and a <c>--config</c> file
    /// of its models, at their local paths.</summary>
    /// <param name="NotWanted">The models the manifest marks <c>"wanted": false</c>: listed, not loaded at start.</param>
    public sealed record Provisioned(IReadOnlyList<string> ServerArgs, string ConfigFile, int Models, IReadOnlyList<string> NotWanted);

    /// <summary>
    /// Reads the manifest at <paramref name="source"/> (a URL or folder holding <see cref="ManifestName"/>, or the
    /// manifest's own URL or path), brings each file it names into <paramref name="folder"/> where the local copy is
    /// missing, a different size or older (an interrupted download resumes), and writes a <c>--config</c> file for its
    /// models there. <paramref name="key"/>, when given, is sent as <c>Authorization: Bearer</c> on every request.
    /// </summary>
    public static async Task<Provisioned> ProvisionAsync(string source, string? key, string folder, Action<string> log, CancellationToken cancel = default)
    {
        folder = Path.GetFullPath(folder);
        Directory.CreateDirectory(folder);
        bool remote = source.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || source.StartsWith("https://", StringComparison.OrdinalIgnoreCase);
        string manifestAt = source.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? source
            : remote ? source.TrimEnd('/') + "/" + ManifestName : Path.Combine(source, ManifestName);
        string baseAt = remote ? manifestAt[..(manifestAt.LastIndexOf('/') + 1)] : Path.GetDirectoryName(Path.GetFullPath(manifestAt))!;

        using var http = new HttpClient(new SocketsHttpHandler { AutomaticDecompression = DecompressionMethods.None }) { Timeout = Timeout.InfiniteTimeSpan };
        if (key is { Length: > 0 })
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }

        log($"provision: reading {Redact(manifestAt)}");
        string text = remote ? await http.GetStringAsync(manifestAt, cancel) : await File.ReadAllTextAsync(manifestAt, cancel);
        var root = JsonNode.Parse(text) as JsonObject ?? throw new InvalidDataException("the manifest is not a JSON object");
        if (root["version"]?.GetValue<int>() is not Version)
        {
            throw new InvalidDataException($"the manifest is not of version {Version}");
        }

        var files = root["files"] as JsonArray ?? [];
        long total = 0, fetched = 0;
        int got = 0;
        foreach (var node in files)
        {
            cancel.ThrowIfCancellationRequested();
            var f = node as JsonObject ?? throw new InvalidDataException("a manifest file entry is not an object");
            string rel = SafeRelative(f["path"]?.GetValue<string>());
            long size = f["size"]?.GetValue<long>() ?? throw new InvalidDataException($"{rel}: no size");
            var modified = DateTime.Parse(f["modified"]?.GetValue<string>() ?? throw new InvalidDataException($"{rel}: no modified date"),
                                          CultureInfo.InvariantCulture, DateTimeStyles.AdjustToUniversal | DateTimeStyles.AssumeUniversal);
            total += size;
            string target = Path.Combine(folder, rel.Replace('/', Path.DirectorySeparatorChar));
            string? sha = f["sha256"]?.GetValue<string>();
            if (sha is not null ? SameContent(target, size, sha) : !NeedsCopy(size, modified, target))
            {
                continue;
            }
            log($"provision: {rel} ({size / (1 << 20)} MiB)");
            if (remote)
            {
                await DownloadAsync(http, baseAt + string.Join('/', rel.Split('/').Select(Uri.EscapeDataString)), target, size, cancel);
                File.SetLastWriteTimeUtc(target, modified);
            }
            else
            {
                CopyFile(Path.Combine(baseAt, rel.Replace('/', Path.DirectorySeparatorChar)), target, modified, cancel);
            }
            if (sha is not null && !SameContent(target, size, sha))
            {
                File.Delete(target);
                throw new InvalidDataException($"{rel}: what arrived does not match the backup's sha256");
            }
            fetched += size;
            got++;
        }
        log($"provision: {files.Count} files, {total / (1L << 30)} GiB; {got} brought over ({fetched / (1L << 20)} MiB)");

        // The models as a --config file in the folder: their paths are relative to it, as written.
        var models = new JsonArray();
        var notWanted = new List<string>();
        foreach (var m in root["models"] as JsonArray ?? [])
        {
            var o = (JsonObject)m!.DeepClone();
            if (o["hf"] is JsonObject hf)
            {
                await BuildFromHubAsync(hf, folder, SafeRelative(o["path"]?.GetValue<string>()), log, cancel);
                o.Remove("hf");
            }
            if (o["wanted"]?.GetValue<bool>() == false)
            {
                // A model's id, as --config gives it: its "id", else its folder's name.
                notWanted.Add(o["id"]?.GetValue<string>() ?? Path.GetFileName(o["path"]!.GetValue<string>()));
            }
            o.Remove("wanted");
            SafeRelative(o["path"]?.GetValue<string>());
            models.Add(o);
        }
        string config = Path.Combine(folder, "amql-provisioned-config.json");
        await File.WriteAllTextAsync(config, new JsonObject { ["models"] = models }.ToJsonString(new JsonSerializerOptions { WriteIndented = true }), cancel);
        var serverArgs = (root["server_args"] as JsonArray ?? []).Select(a => a!.GetValue<string>()).ToList();
        if (serverArgs.FirstOrDefault(a => HostFlags.Contains(a)) is { } refused)
        {
            throw new InvalidDataException($"the manifest's server_args may not set {refused}");
        }
        return new Provisioned(serverArgs, config, models.Count, notWanted);
    }

    /// <summary>The file a container built from the Hub gets once every step has finished: a later start skips it.</summary>
    public const string BuiltMarker = ".amql-provisioned";

    /// <summary>
    /// A model the manifest builds from the Hugging Face Hub instead of naming its files (<c>"hf"</c> on a model):
    /// <code>"hf": {"repo": "owner/name", "revision": "main", "encode_args": [...],
    ///        "quantise": {"format": "nvfp4", "args": ["--rounding", "gptq"]}}</code>
    /// downloaded into <c>.hf/</c>, encoded with <c>amql-cli encode</c> and, with <c>"quantise"</c>, rounded with
    /// <c>amql-cli quantise</c> into the model's <c>path</c> (the plain container then stays beside it as
    /// <c>&lt;path&gt;.encoded</c>). A gated repository needs <c>HF_TOKEN</c> in the environment. Skipped when the
    /// container is already built (<see cref="BuiltMarker"/>); a step that fails stops the start.
    /// </summary>
    private static async Task BuildFromHubAsync(JsonObject hf, string folder, string rel, Action<string> log, CancellationToken cancel)
    {
        string target = Path.Combine(folder, rel.Replace('/', Path.DirectorySeparatorChar));
        if (File.Exists(Path.Combine(target, BuiltMarker)))
        {
            return;
        }
        string repo = hf["repo"]?.GetValue<string>() is { Length: > 0 } r && r.Count(c => c == '/') == 1 && !r.Contains("..")
            ? r : throw new InvalidDataException($"{rel}: \"hf\" needs \"repo\": \"owner/name\"");
        string? revision = hf["revision"]?.GetValue<string>();
        List<string> Args(JsonNode? n) => (n as JsonArray ?? []).Select(a => a!.GetValue<string>()).ToList();
        var quantise = hf["quantise"] ?? hf["quantize"];
        string cli = TrainingRoutes.FindCli()
            ?? throw new InvalidOperationException("building a model from the Hub needs amql-cli (beside the server, AMQL_CLI or PATH)");

        string download = Path.Combine(folder, ".hf", repo.Replace('/', '-'));
        string encoded = quantise is null ? target : target + ".encoded";
        log($"provision: {rel} from https://huggingface.co/{repo}");
        await RunAsync(cli, ["download", repo, "--out", download, .. revision is null ? Array.Empty<string>() : ["--revision", revision]], log, cancel);
        if (!File.Exists(Path.Combine(encoded, BuiltMarker)))
        {
            await RunAsync(cli, ["encode", download, "--out", encoded, .. Args(hf["encode_args"])], log, cancel);
            await File.WriteAllTextAsync(Path.Combine(encoded, BuiltMarker), repo, cancel);
        }
        if (quantise is JsonObject q)
        {
            string format = q["format"]?.GetValue<string>() ?? "nvfp4";
            await RunAsync(cli, ["quantise", encoded, "--out", target, "--format", format, .. Args(q["args"])], log, cancel);
            await File.WriteAllTextAsync(Path.Combine(target, BuiltMarker), repo, cancel);
        }
        else if (quantise is not null)
        {
            throw new InvalidDataException($"{rel}: \"quantise\" is an object: {{\"format\": \"nvfp4\", \"args\": [...]}}");
        }
    }

    private static async Task RunAsync(string cli, IReadOnlyList<string> args, Action<string> log, CancellationToken cancel)
    {
        log($"provision: $ amql-cli {string.Join(' ', args)}");
        var start = new System.Diagnostics.ProcessStartInfo(cli) { UseShellExecute = false };
        foreach (var a in args)
        {
            start.ArgumentList.Add(a);
        }
        using var process = System.Diagnostics.Process.Start(start) ?? throw new IOException($"{cli} did not start");
        await process.WaitForExitAsync(cancel);
        if (process.ExitCode != 0)
        {
            throw new IOException($"amql-cli {args[0]} failed (exit code {process.ExitCode})");
        }
    }

    /// <summary>Downloads to <c>.part</c> beside the target, resuming one already there, a few tries over.</summary>
    private static async Task DownloadAsync(HttpClient http, string url, string target, long size, CancellationToken cancel)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(target)!);
        string part = target + ".part";
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                long have = File.Exists(part) ? new FileInfo(part).Length : 0;
                if (have > size)
                {
                    File.Delete(part);
                    have = 0;
                }
                if (have < size || size == 0)
                {
                    using var request = new HttpRequestMessage(HttpMethod.Get, url);
                    if (have > 0)
                    {
                        request.Headers.Range = new RangeHeaderValue(have, null);
                    }
                    using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
                    response.EnsureSuccessStatusCode();
                    bool resumed = have > 0 && response.StatusCode == HttpStatusCode.PartialContent;
                    await using var body = await response.Content.ReadAsStreamAsync(cancel);
                    await using var to = new FileStream(part, resumed ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
                    await body.CopyToAsync(to, 1 << 22, cancel);
                }
                long got = new FileInfo(part).Length;
                if (got != size)
                {
                    throw new IOException($"{got} bytes of {size}");
                }
                File.Move(part, target, overwrite: true);
                return;
            }
            catch (Exception e) when (attempt < 5 && !cancel.IsCancellationRequested && e is HttpRequestException or IOException)
            {
                Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} provision: {Redact(url)}: {e.Message}; trying again");
                await Task.Delay(TimeSpan.FromSeconds(2 * attempt), cancel);
            }
        }
    }

    /// <summary>A manifest path that stays inside its folder: relative, no <c>..</c>.</summary>
    private static string SafeRelative(string? rel)
    {
        if (rel is not { Length: > 0 } || rel.StartsWith('/') || rel.Contains('\\') || rel.Contains(':') ||
            rel.Split('/').Any(s => s is "" or "." or ".."))
        {
            throw new InvalidDataException($"the manifest names a path outside its folder: '{rel}'");
        }
        return rel;
    }

    /// <summary>A URL without its query or user information, for the log.</summary>
    private static string Redact(string at) =>
        Uri.TryCreate(at, UriKind.Absolute, out var u) && u.Scheme.StartsWith("http", StringComparison.Ordinal)
            ? u.GetLeftPart(UriPartial.Path).Replace(u.UserInfo + "@", "")
            : at;
}
