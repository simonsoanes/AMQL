using System.Collections.Concurrent;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;

namespace Amql.Server;

/// <summary>
/// The model store (<c>--model-store DIR</c>, docs/server.md, "The model store"): containers this host keeps for
/// other machines to manage, listed, received over HTTP and deleted. A container arrives as a manifest (each file's
/// relative path and size), its files' bytes (in pieces, each at an offset, so an upload broken off resumes where it
/// stopped), and a commit that checks each file's size and SHA-256 before the folder appears in the store under its
/// name. A cluster node finds a coordinator's container in its store by the folder's name, so the same container sent
/// to every node of a cluster under one name is found by each.
/// <para>Every route here changes or reads the host's disk: it needs the API key when one is set and, with none,
/// answers only callers on this machine (as the model routes do).</para>
/// </summary>
internal static partial class ModelStoreRoutes
{
    /// <summary>The folder in the store that holds uploads in progress, one folder each, with their manifests.</summary>
    public const string IncomingFolder = ".incoming";

    private const string ManifestFile = ".manifest.json";

    /// <summary>In an upload's folder: the hashes of its files as the server knows them (<see cref="ContainerHashes"/>), taken
    /// over from the store's container with an update's unchanged files. The commit makes it the container's record.</summary>
    private const string IncomingHashes = ".file-hashes.json";

    /// <summary>Beside a file of an update seeded from the store's container: its blocks are the base's, not received.</summary>
    private const string SeededSuffix = ".amql-seeded";

    /// <summary>The folder in the store that holds a container's previous files while an update swaps them.</summary>
    public const string PreviousFolder = ".previous";

    /// <summary>The block an update is compared in: a block whose SHA-256 differs from the base's is sent.</summary>
    public const int BaseBlock = ContainerHashes.BlockBytes;

    /// <summary>Room left on the store's disk beyond what an upload needs.</summary>
    private const long DiskMargin = 1L << 30;

    private static readonly JsonSerializerOptions Json = new()
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    // One begin, commit, abort or delete at a time per container name.
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> Locks = new(StringComparer.OrdinalIgnoreCase);

    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings)
    {
        app.MapGet("/amql/containers", (Delegate)((HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            Directory.CreateDirectory(store);
            var containers = new JsonArray();
            var names = Directory.EnumerateDirectories(store).Select(Path.GetFileName).OfType<string>()
                .Where(n => !n.StartsWith('.')).Select(n => VersionOf(n).Name).Distinct(StringComparer.OrdinalIgnoreCase)
                .OrderBy(n => n, StringComparer.OrdinalIgnoreCase);
            foreach (var name in names)
            {
                // A container updated while served has versions (name@2, …): it is listed once, as its newest.
                string dir = CurrentDir(store, name);
                if (!File.Exists(Path.Combine(dir, "index.json")))
                {
                    continue;
                }
                Sweep(registry, store, name, keep: dir);
                var (bytes, files) = Measure(dir);
                containers.Add(new JsonObject
                {
                    ["name"] = name,
                    ["path"] = dir,
                    ["bytes"] = bytes,
                    ["files"] = files,
                    ["models"] = new JsonArray(UsersOf(registry, store, name).Select(m => (JsonNode?)m.Id).ToArray()),
                    ["versions"] = VersionsJson(registry, store, name),
                    // what kind of model the container is: "micromodel" for one (its index says so), null for a model of weights
                    ["kind"] = Amql.MicroModel.Hosting.MicroModelContainer.Is(dir) ? Amql.MicroModel.Hosting.MicroModelContainer.Kind : null,
                });
            }
            var incoming = new JsonArray();
            string incomingRoot = Path.Combine(store, IncomingFolder);
            if (Directory.Exists(incomingRoot))
            {
                foreach (var dir in Directory.EnumerateDirectories(incomingRoot))
                {
                    if (ReadManifest(dir) is { } manifest)
                    {
                        incoming.Add(new JsonObject
                        {
                            ["name"] = Path.GetFileName(dir),
                            ["bytes"] = manifest.Sum(f => f.Bytes),
                            ["received"] = manifest.Sum(f => Received(dir, f)),
                        });
                    }
                }
            }
            return Results.Json(new JsonObject
            {
                ["object"] = "list",
                ["store"] = store,
                ["free_bytes"] = FreeBytes(store),
                ["data"] = containers,
                ["incoming"] = incoming,
            }, Json);
        }));

        // Begin (or resume) an upload: the manifest, checked against the disk's room; answers what each file already holds.
        app.MapPost("/amql/containers/{name}/upload", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            CheckName(name);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var body = doc!.RootElement;
            var manifest = ParseManifest(body);
            bool update = ManagementRoutes.Flag(body, "update");
            bool replace = update || ManagementRoutes.Flag(body, "replace");
            var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                string final = CurrentDir(store, name);
                if (Directory.Exists(final) && !replace)
                {
                    throw new ApiException(409, $"the store already holds a container named '{name}'; send it with \"replace\": true to overwrite it",
                        code: "container_exists", param: "name");
                }
                string dir = IncomingDir(store, name);
                // A manifest that differs from the one already begun starts over; the same one resumes.
                if (ReadManifest(dir) is { } before && !SameManifest(before, manifest))
                {
                    Directory.Delete(dir, recursive: true);
                }
                Directory.CreateDirectory(dir);
                long needed = manifest.Sum(f => f.Bytes - Received(dir, f));
                if (FreeBytes(store) is { } free && free < needed + DiskMargin)
                {
                    throw new ApiException(507, $"the store's disk has {Gb(free)} free and the container needs {Gb(needed)} more (and {Gb(DiskMargin)} kept free)",
                        "server_error", "insufficient_storage");
                }
                WriteManifest(dir, manifest);
                var answer = UploadJson(name, dir, manifest);
                if (replace && File.Exists(Path.Combine(final, "index.json")))
                {
                    // Each file the store's current container also has can be sent as the blocks that differ from it.
                    foreach (var f in answer["files"]!.AsArray().OfType<JsonObject>())
                    {
                        f["base"] = File.Exists(FileIn(final, (string)f["path"]!));
                    }
                }
                return Results.Json(answer, Json);
            }
            finally
            {
                gate.Release();
            }
        });

        app.MapGet("/amql/containers/{name}/upload", (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            CheckName(name);
            string dir = IncomingDir(Store(settings), name);
            return ReadManifest(dir) is { } manifest
                ? Results.Json(UploadJson(name, dir, manifest), Json)
                : throw NoUpload(name);
        });

        // A file's bytes from ?offset= on (the file is cut there first, so a piece sent again replaces itself).
        app.MapPut("/amql/containers/{name}/files", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            CheckName(name);
            string dir = IncomingDir(Store(settings), name);
            var manifest = ReadManifest(dir) ?? throw NoUpload(name);
            string relative = ctx.Request.Query["path"].FirstOrDefault() ?? throw new ApiException(400, "'path' (the file's path in the container) is required", param: "path");
            var entry = manifest.FirstOrDefault(f => f.Path == relative)
                        ?? throw new ApiException(400, $"'{relative}' is not in the upload's manifest", param: "path");
            long offset = long.TryParse(ctx.Request.Query["offset"].FirstOrDefault() ?? "0", out var o) && o >= 0
                ? o : throw new ApiException(400, "'offset' is a byte position", param: "offset");
            string target = FileIn(dir, entry.Path);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
            {
                limit.MaxRequestBodySize = null;   // a piece may be larger than the API's own bodies
            }
            FileStream file;
            try
            {
                // Unbuffered: the blocks below are written as they are, not cut to a FileStream buffer.
                file = new FileStream(target, FileMode.OpenOrCreate, FileAccess.Write, FileShare.Read, bufferSize: 0, useAsync: true);
            }
            catch (IOException)
            {
                throw new ApiException(409, $"'{relative}' is being written by another request", code: "upload_busy");
            }
            await using (file)
            {
                ContainerHashes.Store(Path.Combine(dir, IncomingHashes), entry.Path, null);   // what is written here changes the file
                bool patch = ctx.Request.Query["patch"].FirstOrDefault() is "1" or "true";
                if (patch)
                {
                    // A block that differs from the base the file was seeded with: written over it, nothing cut.
                    if (file.Length != entry.Bytes)
                    {
                        throw new ApiException(409, $"'{relative}' is not seeded from the store's container (POST …/files/base first)", code: "upload_not_seeded", param: "path");
                    }
                }
                else
                {
                    if (offset > file.Length)
                    {
                        throw new ApiException(409, $"'{relative}' holds {file.Length} bytes; a piece cannot start at {offset}", code: "upload_gap", param: "offset");
                    }
                    file.SetLength(offset);
                }
                file.Position = offset;
                // The network hands the body over in small reads; they are gathered into one block and
                // written at once, so storage (a NAS over SMB above all) sees few large writes.
                var buffer = GC.AllocateUninitializedArray<byte>(MaxWriteBlock);
                long written = offset;
                bool ended = false;
                while (!ended)
                {
                    int block = Volatile.Read(ref _writeBlock), filled = 0;
                    while (filled < block)
                    {
                        int read = await ctx.Request.Body.ReadAsync(buffer.AsMemory(filled, block - filled), ctx.RequestAborted);
                        if (read == 0)
                        {
                            ended = true;
                            break;
                        }
                        filled += read;
                    }
                    if (filled == 0)
                    {
                        break;
                    }
                    if (written + filled > entry.Bytes)
                    {
                        throw new ApiException(400, $"'{relative}' is {entry.Bytes} bytes in the manifest; more was sent", param: "path");
                    }
                    long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    await file.WriteAsync(buffer.AsMemory(0, filled), ctx.RequestAborted);
                    written += filled;
                    if (filled == block)
                    {
                        AdaptWriteBlock(block, System.Diagnostics.Stopwatch.GetElapsedTime(t0));
                    }
                }
                await file.FlushAsync(ctx.RequestAborted);
                return Results.Json(new JsonObject { ["path"] = relative, ["bytes"] = entry.Bytes, ["received"] = patch ? file.Length : written, ["written"] = written - offset }, Json);
            }
        });

        // Seeds an update's file from the same file of the container the store holds now (copied, then cut or grown to
        // the manifest's size) and answers the SHA-256 of each block, so the sender sends only the blocks that differ.
        // The hashes are the ones the container keeps of its files; one it lacks is taken and kept in it. Only a file an
        // update broken off had begun to change is read for them. Nothing else changes in the container being served.
        app.MapPost("/amql/containers/{name}/files/base", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            CheckName(name);
            string dir = IncomingDir(store, name);
            var manifest = ReadManifest(dir) ?? throw NoUpload(name);
            string relative = ctx.Request.Query["path"].FirstOrDefault() ?? throw new ApiException(400, "'path' (the file's path in the container) is required", param: "path");
            var entry = manifest.FirstOrDefault(f => f.Path == relative)
                        ?? throw new ApiException(400, $"'{relative}' is not in the upload's manifest", param: "path");
            string target = FileIn(dir, entry.Path);
            string source = FileIn(CurrentDir(store, name), entry.Path);
            string incoming = Path.Combine(dir, IncomingHashes);
            IResult Seeded(IEnumerable<string> blocks) => Results.Json(new JsonObject
            {
                ["path"] = relative, ["seeded"] = true, ["bytes"] = entry.Bytes, ["block_bytes"] = BaseBlock,
                ["blocks"] = new JsonArray(blocks.Select(b => (JsonNode?)b).ToArray()),
            }, Json);
            if (new FileInfo(target) is { Exists: true } there && there.Length == entry.Bytes &&
                ContainerHashes.Load(incoming).Of(relative, target) is { } arrived)
            {
                return Seeded(arrived.Blocks);   // here already, whole and unchanged since it was hashed
            }
            bool seeded = File.Exists(target) && new FileInfo(target).Length == entry.Bytes && File.Exists(target + SeededSuffix);
            if (!seeded)
            {
                if (!File.Exists(source))
                {
                    return Results.Json(new JsonObject { ["path"] = relative, ["seeded"] = false }, Json);
                }
                var held = await ContainerHashes.OfFileAsync(ContainerHashes.PathIn(CurrentDir(store, name)), relative, source, ctx.RequestAborted);
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                await using (var from = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 20, useAsync: true))
                await using (var to = new FileStream(target, FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 20, useAsync: true))
                {
                    var buffer = GC.AllocateUninitializedArray<byte>(BaseBlock);
                    long copied = 0;
                    while (copied < entry.Bytes)
                    {
                        int read = await from.ReadAsync(buffer.AsMemory(0, (int)Math.Min(BaseBlock, entry.Bytes - copied)), ctx.RequestAborted);
                        if (read == 0)
                        {
                            break;
                        }
                        await to.WriteAsync(buffer.AsMemory(0, read), ctx.RequestAborted);
                        copied += read;
                    }
                    to.SetLength(entry.Bytes);   // the rest of a file that grew is sent as differing blocks
                }
                File.WriteAllText(target + SeededSuffix, "");
                if (File.GetLastWriteTimeUtc(source) == held.Modified)   // else it was written while it was copied: the copy is read below
                {
                    if (held.Bytes == entry.Bytes)
                    {
                        ContainerHashes.Store(incoming, relative, held with { Modified = File.GetLastWriteTimeUtc(target) });
                        return Seeded(held.Blocks);
                    }
                    // Cut or grown: the whole blocks both sizes have are the container's; the rest ("") is sent.
                    long whole = Math.Min(held.Bytes, entry.Bytes) / BaseBlock;
                    return Seeded(Enumerable.Range(0, (int)((entry.Bytes + BaseBlock - 1) / BaseBlock)).Select(i => i < whole ? held.Blocks[i] : ""));
                }
            }
            return Seeded((await ContainerHashes.TakeAsync(target, ctx.RequestAborted)).Blocks);
        });

        // Check every file (its size, and the SHA-256 of what was sent or changed) and move the container into the store under its name.
        app.MapPost("/amql/containers/{name}/commit", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            string store = Store(settings);
            CheckName(name);
            using var doc = await ManagementRoutes.Body(ctx, required: true);
            var hashes = new Dictionary<string, string>(StringComparer.Ordinal);
            if (doc!.RootElement.TryGetProperty("files", out var files) && files.ValueKind == JsonValueKind.Array)
            {
                foreach (var f in files.EnumerateArray())
                {
                    if (f.ValueKind == JsonValueKind.Object && f.TryGetProperty("path", out var p) && p.GetString() is { } path &&
                        f.TryGetProperty("sha256", out var h) && h.GetString() is { } hash)
                    {
                        hashes[path] = hash.ToLowerInvariant();
                    }
                }
            }
            bool update = ManagementRoutes.Flag(doc.RootElement, "update");
            bool replace = update || ManagementRoutes.Flag(doc.RootElement, "replace");
            var drop = DropList(doc.RootElement);
            bool revert = doc.RootElement.TryGetProperty("revert_to", out var revertTo);
            if (update || revert)
            {
                // a micromodel's live model writes its container: swapping its files underneath, or putting an older
                // copy back, would be overwritten; its own versions do this (/amql/micromodels/{id}/rollback)
                string current = CurrentDir(store, name);
                if (Directory.Exists(current))
                {
                    current.NotMicromodel(name);
                }
            }
            if (revert)
            {
                // Back to a version the store keeps: no upload, the same steps as an update (docs/server.md).
                return await RevertAsync(ctx, registry, store, name, update, revertTo, drop, doc.RootElement);
            }
            var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                string dir = IncomingDir(store, name);
                var manifest = ReadManifest(dir) ?? throw NoUpload(name);
                // What arrived is read back and hashed; a file taken over unchanged from the store's container has its hash.
                string incoming = Path.Combine(dir, IncomingHashes);
                var known = ContainerHashes.Load(incoming);
                foreach (var entry in manifest)
                {
                    long received = Received(dir, entry);
                    if (received != entry.Bytes)
                    {
                        throw new ApiException(409, $"'{entry.Path}' holds {received} of its {entry.Bytes} bytes", code: "upload_incomplete");
                    }
                    if (!hashes.TryGetValue(entry.Path, out var expected))
                    {
                        throw new ApiException(400, $"'files' gives no sha256 for '{entry.Path}'", param: "files");
                    }
                    string arrived = FileIn(dir, entry.Path);
                    if (known.Of(entry.Path, arrived) is not { } actual)
                    {
                        known.Set(entry.Path, actual = await ContainerHashes.TakeAsync(arrived, ctx.RequestAborted));
                        if (entry.Bytes >= BaseBlock)
                        {
                            known.Save(incoming);   // a commit broken off does not read a large file again
                        }
                    }
                    if (actual.Sha256 != expected)
                    {
                        // The file is cut, so the next upload sends it whole again.
                        File.Delete(arrived);
                        known.Remove(entry.Path);
                        known.Save(incoming);
                        if (File.Exists(arrived + SeededSuffix))
                        {
                            // Its unchanged blocks came from the store's copy: that one's hashes are taken afresh too.
                            ContainerHashes.Store(ContainerHashes.PathIn(CurrentDir(store, name)), entry.Path, null);
                        }
                        throw new ApiException(422, $"'{entry.Path}' arrived damaged (its SHA-256 differs from the sender's); it has been discarded, send it again",
                            code: "upload_corrupt");
                    }
                }
                if (!File.Exists(FileIn(dir, "index.json")))
                {
                    throw new ApiException(400, "the upload has no index.json: it is not a container", code: "not_a_container");
                }
                string current = CurrentDir(store, name);
                string final = current;
                foreach (var marker in Directory.EnumerateFiles(dir, "*" + SeededSuffix, SearchOption.AllDirectories).ToList())
                {
                    File.Delete(marker);
                }
                File.Delete(Path.Combine(dir, ManifestFile));
                File.Delete(incoming);
                known.Save(ContainerHashes.PathIn(dir));   // the container's record from here on
                if (Directory.Exists(current) && !File.Exists(Path.Combine(dir, Amql.Vindex3.ModelSettings.FileName)))
                {
                    Amql.Vindex3.ModelSettings.Carry(current, dir);   // a new version without settings keeps those people chose
                }
                void KeepUpload()
                {
                    File.Move(ContainerHashes.PathIn(dir), incoming, overwrite: true);
                    WriteManifest(dir, manifest);
                }
                var reloaded = new JsonArray();
                var swapped = new JsonArray();
                double? outageMs = null;
                var effective = new JsonArray();
                var appliedStates = new JsonArray();
                if (drop.Count > 0)
                {
                    // Checked before anything moves: an adapter to drop is one a model served from the container runs.
                    if (CheckDrop(registry, update && Directory.Exists(current) ? UsersOf(registry, store, name) : [], drop) is { } refusal)
                    {
                        KeepUpload();
                        throw new ApiException(400, refusal, param: "drop_adapters");
                    }
                }
                if (Directory.Exists(current))
                {
                    if (!replace)
                    {
                        KeepUpload();
                        throw new ApiException(409, $"the store already holds a container named '{name}'", code: "container_exists", param: "name");
                    }
                    var users = UsersOf(registry, store, name);
                    if (users.Count > 0 && !update)
                    {
                        KeepUpload();
                        throw new ApiException(409, $"'{name}' is served as {string.Join(", ", users.Select(u => u.Id))}: send it as an update to reload them on the new files, or remove them first",
                            code: "container_in_use");
                    }
                    if (users.Count == 0)
                    {
                        Sweep(registry, store, name, keep: null);
                        final = ReadyPlain(store, name, dir) ? Path.Combine(store, name) : NextVersionDir(store, name);
                        await MoveAsync(dir, final);
                        ModelAdapters.Adopt(final, replace: true);
                    }
                    else
                    {
                        // A version beside the served one: nothing is moved under files an engine has open.
                        final = NextVersionDir(store, name);
                        await MoveAsync(dir, final);
                        var applied = await ApplyAsync(ctx, registry, name, final, users, u => Dropped(u.Spec, drop, final), async () =>
                        {
                            // Nothing serves the new files: they go back to the upload, to be mended and committed again.
                            await MoveAsync(final, dir);
                            KeepUpload();
                        });
                        swapped = applied.Swapped;
                        reloaded = applied.Reloaded;
                        effective = applied.Effective;
                        appliedStates = applied.States;
                        double heldMs = applied.HeldMs;
                        outageMs = Math.Round(heldMs, 1);
                        ModelAdapters.Adopt(final, replace: false);   // the models served keep the adapters they run
                        Sweep(registry, store, name, keep: final);
                    }
                }
                else
                {
                    Directory.Move(dir, final);
                }
                ServerApp.Log($"store: received container '{name}' ({Gb(manifest.Sum(f => f.Bytes))}, {manifest.Count} files) as {final}" +
                              (reloaded.Count > 0 ? $"; {string.Join(", ", reloaded.Select(r => (string)r!))} reloaded on it" : "") +
                              (outageMs is { } held ? $", requests held up to {held:0.#} ms" : ""));
                var (bytes, count) = Measure(final);
                var result = new JsonObject { ["name"] = name, ["path"] = final, ["bytes"] = bytes, ["files"] = count };
                if (update)
                {
                    result["swapped"] = swapped;
                    result["reloaded"] = reloaded;
                    result["outage_ms"] = outageMs;
                    result["dropped_adapters"] = new JsonArray(drop.Select(d => (JsonNode?)d).ToArray());
                    result["effective_weights"] = effective;
                    result["effective_weights_unchanged"] = EffectiveUnchanged(effective);
                    result["model_states"] = appliedStates;   // per model: changed / reverted / failed (the guarantee is per model)
                }
                return Results.Json(result, Json, statusCode: 201);
            }
            finally
            {
                gate.Release();
            }
        });

        MapFold(app, registry, settings);
        MapExperts(app, settings);
        MapVersions(app, registry, settings);

        app.MapDelete("/amql/containers/{name}/upload", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            CheckName(name);
            var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                string dir = IncomingDir(Store(settings), name);
                if (!Directory.Exists(dir))
                {
                    throw NoUpload(name);
                }
                Directory.Delete(dir, recursive: true);
                return Results.Json(new JsonObject { ["name"] = name, ["object"] = "container.upload", ["deleted"] = true }, Json);
            }
            finally
            {
                gate.Release();
            }
        });

        app.MapDelete("/amql/containers/{name}", async (HttpContext ctx, string name) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            CheckName(name);
            var gate = Locks.GetOrAdd(name, _ => new SemaphoreSlim(1, 1));
            await gate.WaitAsync(ctx.RequestAborted);
            try
            {
                string store = Store(settings);
                if (!File.Exists(Path.Combine(CurrentDir(store, name), "index.json")))
                {
                    throw new ApiException(404, $"the store holds no container named '{name}'", code: "container_not_found", param: "name");
                }
                if (UsersOf(registry, store, name) is { Count: > 0 } users)
                {
                    throw new ApiException(409, $"'{name}' is served as {string.Join(", ", users.Select(u => u.Id))}: remove those models first", code: "container_in_use");
                }
                foreach (var (version, _) in Versions(store, name))
                {
                    Directory.Delete(version, recursive: true);
                }
                ServerApp.Log($"store: deleted container '{name}'");
                return Results.Json(new JsonObject { ["name"] = name, ["object"] = "container", ["deleted"] = true }, Json);
            }
            finally
            {
                gate.Release();
            }
        });
    }

    // ── helpers ─────────────────────────────────────────────────────────────

    internal sealed record ManifestEntry(string Path, long Bytes);

    private static string Store(ServerSettings settings) => settings.ModelStore
        ?? throw new ApiException(501, "this server has no model store: start it with --model-store <folder>", "not_implemented", "no_model_store");

    /// <summary>A container's name is one folder name: letters, digits and <c>. _ - +</c>, not starting with a dot.</summary>
    internal static void CheckName(string name)
    {
        if (name.Length is 0 or > 128 || name[0] == '.' || !name.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' or '+'))
        {
            throw new ApiException(400, "a container's name is one folder name of letters, digits, '.', '_', '-' and '+', not starting with '.'",
                code: "invalid_container_name", param: "name");
        }
    }

    /// <summary>A path in a container: relative, '/'-separated, every part a plain name (no '..', no drive, no root).</summary>
    internal static bool ValidRelative(string path) =>
        path.Length is > 0 and < 1024 && !path.Contains('\\') && !path.Contains(':') && !path.StartsWith('/') &&
        path.Split('/').All(part => part.Length > 0 && part != "." && part != ".." && part.IndexOfAny(Path.GetInvalidFileNameChars()) < 0) &&
        path != ManifestFile && path != IncomingHashes && !path.EndsWith(SeededSuffix, StringComparison.OrdinalIgnoreCase);

    private static string IncomingDir(string store, string name) => Path.Combine(store, IncomingFolder, name);

    private static string FileIn(string dir, string relative)
    {
        string full = Path.GetFullPath(Path.Combine(dir, relative.Replace('/', Path.DirectorySeparatorChar)));
        string root = Path.GetFullPath(dir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
        return full.StartsWith(root, StringComparison.Ordinal) ? full : throw new ApiException(400, $"'{relative}' is not a path inside the container", param: "path");
    }

    private static List<ManifestEntry> ParseManifest(JsonElement body)
    {
        if (!body.TryGetProperty("files", out var files) || files.ValueKind != JsonValueKind.Array || files.GetArrayLength() == 0)
        {
            throw new ApiException(400, "'files' lists the container's files: [{\"path\": \"index.json\", \"bytes\": 1234}, …]", param: "files");
        }
        var list = new List<ManifestEntry>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var f in files.EnumerateArray())
        {
            string? path = f.ValueKind == JsonValueKind.Object && f.TryGetProperty("path", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;
            if (path is null || !ValidRelative(path))
            {
                throw new ApiException(400, $"'{path}' is not a relative path inside a container", param: "files");
            }
            if (!f.TryGetProperty("bytes", out var b) || !b.TryGetInt64(out long bytes) || bytes < 0)
            {
                throw new ApiException(400, $"'{path}' needs its size in 'bytes'", param: "files");
            }
            if (!seen.Add(path))
            {
                throw new ApiException(400, $"'{path}' is listed twice", param: "files");
            }
            list.Add(new ManifestEntry(path, bytes));
        }
        return list;
    }

    private static bool SameManifest(List<ManifestEntry> a, List<ManifestEntry> b) =>
        a.Count == b.Count && a.OrderBy(x => x.Path, StringComparer.Ordinal).SequenceEqual(b.OrderBy(x => x.Path, StringComparer.Ordinal));

    private static List<ManifestEntry>? ReadManifest(string dir)
    {
        string path = Path.Combine(dir, ManifestFile);
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            return JsonSerializer.Deserialize<List<ManifestEntry>>(File.ReadAllText(path));
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static void WriteManifest(string dir, List<ManifestEntry> manifest) =>
        File.WriteAllText(Path.Combine(dir, ManifestFile), JsonSerializer.Serialize(manifest));

    private static long Received(string dir, ManifestEntry f)
    {
        var info = new FileInfo(FileIn(dir, f.Path));
        return info.Exists ? Math.Min(info.Length, f.Bytes) : 0;
    }

    private static JsonObject UploadJson(string name, string dir, List<ManifestEntry> manifest) => new()
    {
        ["name"] = name,
        ["object"] = "container.upload",
        ["bytes"] = manifest.Sum(f => f.Bytes),
        ["received"] = manifest.Sum(f => Received(dir, f)),
        ["files"] = new JsonArray(manifest.Select(f => (JsonNode?)new JsonObject
        {
            ["path"] = f.Path,
            ["bytes"] = f.Bytes,
            ["received"] = Received(dir, f),
        }).ToArray()),
    };

    private static ApiException NoUpload(string name) =>
        new(404, $"no upload of '{name}' has begun (POST /amql/containers/{name}/upload with its manifest first)", code: "upload_not_found", param: "name");

    private static IEnumerable<string> ModelsUsing(ModelRegistry registry, string dir)
    {
        string root = Path.GetFullPath(dir).TrimEnd(Path.DirectorySeparatorChar);
        foreach (var m in registry.Models)
        {
            string path;
            try
            {
                path = Path.GetFullPath(m.Spec.Path).TrimEnd(Path.DirectorySeparatorChar);
            }
            catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
            {
                continue;
            }
            if (string.Equals(path, root, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            {
                yield return m.Id;
            }
        }
    }

    /// <summary>A store folder's container name and version: <c>name</c> is version 1, <c>name@n</c> version n
    /// (made by an update while the container was served; '@' is not in a container's name).</summary>
    internal static (string Name, int Version) VersionOf(string folder)
    {
        int at = folder.LastIndexOf('@');
        return at > 0 && int.TryParse(folder.AsSpan(at + 1), out int v) && v > 1 ? (folder[..at], v) : (folder, 1);
    }

    /// <summary>Every version folder of a container in the store, oldest first.</summary>
    internal static List<(string Dir, int Version)> Versions(string store, string name)
    {
        var list = new List<(string, int)>();
        if (!Directory.Exists(store))
        {
            return list;
        }
        foreach (var dir in Directory.EnumerateDirectories(store))
        {
            var (n, v) = VersionOf(Path.GetFileName(dir));
            if (string.Equals(n, name, StringComparison.OrdinalIgnoreCase))
            {
                list.Add((dir, v));
            }
        }
        return list.OrderBy(x => x.Item2).ToList();
    }

    /// <summary>The folder a container's newest version is in (its plain name when it has none).</summary>
    internal static string CurrentDir(string store, string name) =>
        Versions(store, name).Where(v => File.Exists(Path.Combine(v.Dir, "index.json"))).Select(v => v.Dir).LastOrDefault()
        ?? Path.Combine(store, name);

    private static string NextVersionDir(string store, string name) =>
        Path.Combine(store, $"{name}@{Math.Max(1, Versions(store, name).Select(v => v.Version).DefaultIfEmpty(1).Max()) + 1}");

    /// <summary>The models served from any version of a container.</summary>
    private static List<ServedModel> UsersOf(ModelRegistry registry, string store, string name) =>
        Versions(store, name).SelectMany(v => ModelsUsing(registry, v.Dir)).Distinct().Select(registry.Find).OfType<ServedModel>().ToList();

    /// <summary>Deletes a container's versions other than <paramref name="keep"/> that no model is served from. One
    /// whose files an engine still has open (a model whose weights were swapped from it, until it is unloaded) stays
    /// on Windows, and goes at a later sweep.</summary>
    private static void Sweep(ModelRegistry registry, string store, string name, string? keep)
    {
        foreach (var (dir, _) in Versions(store, name))
        {
            if ((keep is not null && string.Equals(Path.GetFullPath(dir), Path.GetFullPath(keep), StringComparison.OrdinalIgnoreCase)) ||
                ModelsUsing(registry, dir).Any() || Spared(registry, store, dir))
            {
                continue;
            }
            try
            {
                if (DeleteModel(dir))
                {
                    ServerApp.Log($"store: deleted {dir}, superseded");
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // Still open: the next sweep.
            }
        }
    }

    /// <summary>Deletes a superseded version's model. The folder of the container's plain name also keeps the adapters of
    /// every version (<see cref="ModelAdapters"/>), which stay. Whether anything was deleted.</summary>
    private static bool DeleteModel(string dir)
    {
        if (!Directory.Exists(Path.Combine(dir, Amql.Vindex3.ContainerState.ModelAdaptersFolder)))
        {
            Directory.Delete(dir, recursive: true);
            return true;
        }
        bool any = false;
        File.Delete(Path.Combine(dir, "index.json"));   // first: what is left of a deletion cut short is no container
        foreach (string file in Directory.EnumerateFiles(dir).ToList())
        {
            File.Delete(file);
            any = true;
        }
        string kept = Path.Combine(dir, Amql.Vindex3.ContainerState.ModelAdaptersFolder);
        string adapters = Path.GetDirectoryName(kept)!;
        foreach (string sub in Directory.EnumerateDirectories(dir).Where(d => !ModelAdapters.Same(d, adapters))
                     .Concat(Directory.EnumerateDirectories(adapters).Where(d => !ModelAdapters.Same(d, kept))).ToList())
        {
            Directory.Delete(sub, recursive: true);
            any = true;
        }
        return any;
    }

    /// <summary>Makes the container's plain name free for the files in <paramref name="incoming"/>, which no model is served
    /// from: true when it is. Adapters kept there go into the incoming folder, unless it came with some for that model.</summary>
    private static bool ReadyPlain(string store, string name, string incoming)
    {
        string plain = Path.Combine(store, name);
        if (!Directory.Exists(plain))
        {
            return true;
        }
        string kept = Path.Combine(plain, Amql.Vindex3.ContainerState.ModelAdaptersFolder);
        if (!Directory.Exists(kept) || Directory.EnumerateFiles(plain, "*", SearchOption.AllDirectories)
                .Any(f => !f.StartsWith(kept + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)))
        {
            return false;   // files an engine still has open
        }
        try
        {
            string to = Path.Combine(incoming, Amql.Vindex3.ContainerState.ModelAdaptersFolder);
            Directory.CreateDirectory(to);
            foreach (string dir in Directory.EnumerateDirectories(kept).ToList())
            {
                if (!Directory.Exists(Path.Combine(to, Path.GetFileName(dir))))
                {
                    Directory.Move(dir, Path.Combine(to, Path.GetFileName(dir)));
                }
            }
            Directory.Delete(plain, recursive: true);
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>True when the only files that differ between two versions are weight segments (the files the
    /// container's index names as segments): the plan, tokenizer and template are the same, so the weights can be
    /// put in place under the model as it was planned.</summary>
    private static bool OnlyWeightsDiffer(string before, string after)
    {
        try
        {
            using var container = Amql.Vindex3.Vindex3Container.Open(after);
            var segments = container.Index.Representations.Values.Select(r => Path.GetFullPath(Path.Combine(after, r.Segment)))
                .ToHashSet(StringComparer.OrdinalIgnoreCase);
            var a = ContainerFiles(before);
            var b = ContainerFiles(after);
            if (!a.Keys.ToHashSet(StringComparer.Ordinal).SetEquals(b.Keys))
            {
                return false;
            }
            foreach (var (relative, file) in b)
            {
                if (segments.Contains(Path.GetFullPath(file)))
                {
                    continue;
                }
                var other = a[relative];
                if (relative == "index.json")
                {
                    // The index records each segment's hashes, which change with the weights: compared without them.
                    if (!JsonNode.DeepEquals(WithoutFoldRecord(WithoutHashes(JsonNode.Parse(File.ReadAllText(other)))),
                            WithoutFoldRecord(WithoutHashes(JsonNode.Parse(File.ReadAllText(file))))))
                    {
                        return false;
                    }
                    continue;
                }
                if (new FileInfo(other).Length != new FileInfo(file).Length || !File.ReadAllBytes(other).AsSpan().SequenceEqual(File.ReadAllBytes(file)))
                {
                    return false;
                }
            }
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or Amql.Vindex3.ContainerException or JsonException)
        {
            return false;
        }
    }

    private static JsonNode? WithoutHashes(JsonNode? node)
    {
        switch (node)
        {
            case JsonObject o:
                foreach (var key in o.Select(p => p.Key).ToList())
                {
                    if (key.Replace("_", "").ToLowerInvariant() is "payloadsha256" or "segmentsha256")
                    {
                        o.Remove(key);
                    }
                    else
                    {
                        WithoutHashes(o[key]);
                    }
                }
                break;
            case JsonArray a:
                foreach (var item in a)
                {
                    WithoutHashes(item);
                }
                break;
        }
        return node;
    }

    private static Dictionary<string, string> ContainerFiles(string dir) =>
        Amql.Vindex3.ContainerState.ModelFiles(dir)
            .ToDictionary(f => Path.GetRelativePath(dir, f).Replace('\\', '/'), f => f, StringComparer.Ordinal);

    private static (long Bytes, int Files) Measure(string dir)
    {
        long bytes = 0;
        int files = 0;
        string record = ContainerHashes.PathIn(Path.GetFullPath(dir));
        foreach (var f in new DirectoryInfo(dir).EnumerateFiles("*", SearchOption.AllDirectories).Where(f => f.FullName != record))
        {
            bytes += f.Length;
            files++;
        }
        return (bytes, files);
    }

    internal static long? FreeBytes(string folder)
    {
        try
        {
            return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(folder))!).AvailableFreeSpace;
        }
        catch (Exception e) when (e is ArgumentException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private const int MinWriteBlock = 4 << 20, MaxWriteBlock = 64 << 20;

    /// <summary>The size an upload's writes are gathered to: starts at 4 MiB and doubles to 64 MiB while a block
    /// is written quickly (fast storage takes larger writes better), halving again when writes slow.</summary>
    private static int _writeBlock = MinWriteBlock;

    private static void AdaptWriteBlock(int block, TimeSpan took)
    {
        int next = took < TimeSpan.FromMilliseconds(50) ? Math.Min(block * 2, MaxWriteBlock)
            : took > TimeSpan.FromMilliseconds(500) ? Math.Max(block / 2, MinWriteBlock)
            : block;
        Volatile.Write(ref _writeBlock, next);
    }

    // A folder just released by an engine may stay open for a moment (mapped views closing): tried a few times.
    private static async Task MoveAsync(string from, string to)
    {
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                Directory.Move(from, to);
                return;
            }
            catch (Exception e) when ((e is IOException or UnauthorizedAccessException) && attempt < 20)
            {
                if (attempt == 2)
                {
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                }
                await Task.Delay(250);
            }
        }
    }

    private static string Gb(long bytes) => $"{bytes / (double)(1L << 30):0.##} GiB";
}
