using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference.Distributed;
using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.Hosting.Systemd;

namespace Amql.Server;

/// <summary>
/// A running server replaces itself with a newer build without dropping the requests it is
/// answering, and — when it coordinates a cluster — rolls the update across the other nodes
/// first and itself last (docs/cluster-update.md).
/// <para>
/// The lifecycle is <b>prep → drain → replace</b>. <i>Prep</i> fetches the code and compiles it
/// into a staging directory every node can read (the shared cluster mount). <i>Drain</i> stops
/// accepting new inference requests (503 <c>server_draining</c>) and waits for the ones in flight
/// to finish. <i>Replace</i> spawns a successor process from the staging directory with the same
/// arguments and a state file holding the loaded models, then releases the port; the successor
/// binds it (retrying until the old process lets go) and reloads the models. Management, health
/// and the update endpoint itself stay answerable throughout, so a coordinator can watch a node
/// come back on the new build.
/// </para>
/// <para>
/// A distributed model spans nodes, so updating both its nodes at once would end it twice; the
/// coordinator therefore updates one node at a time. A model spread over two nodes that both need
/// the update still blips while each node replaces itself — the cluster ends and reforms around
/// the gap — which is the minimum impact a binary swap of both holders allows.
/// </para>
/// </summary>
internal static class SelfUpdate
{
    /// <summary>This build's identity (the informational version, which carries the commit).</summary>
    public static string Build => TpComputation.Build;

    /// <summary>This process's start time — a restart marker a coordinator watches to tell that a
    /// node replaced itself, even when the build id is unchanged (a rebuild of the same commit).</summary>
    public static string Started { get; } =
        System.Diagnostics.Process.GetCurrentProcess().StartTime.ToUniversalTime().ToString("O");

    /// <summary>The systemd notify socket this process was started with (read before the host's
    /// notifier deletes it from the environment); null when not under systemd.</summary>
    public static string? NotifySocket { get; set; }

    /// <summary>The link a service starts the server through (<c>AMQL_CURRENT_LINK</c>, set by the
    /// systemd unit of scripts/service/install-server-linux.sh), else null. With one, an update copies
    /// the stage beside the link (<c>builds/</c>, local disk) and runs the successor from that copy;
    /// the successor points the link at its build once it serves, so a later restart of the service,
    /// or a reboot, keeps the update. A successor that never serves leaves the link on the old build.</summary>
    public static string? CurrentLink =>
        Environment.GetEnvironmentVariable("AMQL_CURRENT_LINK") is { Length: > 0 } link ? link : null;

    private static readonly object Gate = new();
    private static UpdateRun? _current;
    private static int _inference;
    private static volatile bool _draining;

    /// <summary>The longest leaving conversations with a peer may add to an update's outage.</summary>
    private static readonly TimeSpan PeerHandover = TimeSpan.FromSeconds(15);

    /// <summary>Whether new inference requests are being refused while the server drains.</summary>
    public static bool IsDraining => _draining;

    /// <summary>The inference paths a drain refuses (management, health and update stay open).</summary>
    public static bool Blocks(string path) => _draining && IsInferencePath(path);

    /// <summary>Whether a path is an inference request the drain counts and waits on.</summary>
    public static bool IsInferencePath(string path) =>
        path.StartsWith("/v1/images/", StringComparison.OrdinalIgnoreCase) ||
        path.StartsWith("/v1/chat/", StringComparison.Ordinal) ||
        path.StartsWith("/v1/responses", StringComparison.Ordinal) ||
        path.StartsWith("/v1/decisions", StringComparison.Ordinal) ||
        path.StartsWith("/v1/systemone", StringComparison.Ordinal) ||
        path.StartsWith("/api/v1/decisions", StringComparison.Ordinal) ||
        path.StartsWith("/v1/embeddings", StringComparison.Ordinal) ||
        path.StartsWith("/v1/classify", StringComparison.Ordinal) ||
        path.StartsWith("/v1/audio/", StringComparison.Ordinal) ||
        path.StartsWith("/amql/voices/train", StringComparison.Ordinal) ||
        path.StartsWith("/v1/realtime", StringComparison.Ordinal);

    /// <summary>Counts an inference request for the drain to wait on (the request middleware).</summary>
    public static void EnterInference() => Interlocked.Increment(ref _inference);

    public static void ExitInference() => Interlocked.Decrement(ref _inference);

    /// <summary>The current or last update, as the API reports it; null when none has run.</summary>
    public static JsonObject? Status()
    {
        lock (Gate)
        {
            return _current?.ToJson();
        }
    }

    /// <summary>Starts an update in the background; refuses (409) when one is already running.</summary>
    public static JsonObject Start(ModelRegistry registry, WebApplication app, UpdateRequest request)
    {
        lock (Gate)
        {
            if (_current is { Phase: not ("done" or "failed") })
            {
                throw new ApiException(409, "an update is already running on this server", "conflict", "update_in_progress");
            }
            var run = new UpdateRun(request);
            _current = run;
            _ = Task.Run(() => RunAsync(run, registry, app));
            return run.ToJson();
        }
    }

    private sealed class UpdateRun
    {
        public UpdateRequest Request { get; }
        public string Phase { get; set; } = "starting";
        public string? Error { get; set; }
        public string? TargetBuild { get; set; }
        public List<string> Log { get; } = new();
        public List<NodeProgress> Nodes { get; } = new();
        public DateTimeOffset Started { get; } = DateTimeOffset.UtcNow;
        public DateTimeOffset? Finished { get; set; }

        public UpdateRun(UpdateRequest request) => Request = request;

        public void Say(string line)
        {
            lock (Log)
            {
                Log.Add($"{DateTimeOffset.UtcNow:HH:mm:ss} {line}");
            }
        }

        public JsonObject ToJson()
        {
            lock (Log)
            {
                return new JsonObject
                {
                    ["phase"] = Phase,
                    ["build"] = Build,
                    ["target_build"] = TargetBuild,
                    ["mode"] = Request.Mode,
                    ["stage"] = Request.Stage,
                    ["error"] = Error,
                    ["started"] = Started.ToString("O"),
                    ["finished"] = Finished?.ToString("O"),
                    ["draining"] = _draining,
                    ["in_flight"] = _inference,
                    ["nodes"] = new JsonArray(Nodes.Select(n => (JsonNode?)n.ToJson()).ToArray()),
                    ["log"] = new JsonArray(Log.Select(l => (JsonNode?)l).ToArray()),
                };
            }
        }
    }

    private sealed class NodeProgress
    {
        public string Address { get; init; } = "";
        public string State { get; set; } = "pending";
        public string? Error { get; set; }

        public JsonObject ToJson() => new()
        {
            ["address"] = Address,
            ["state"] = State,
            ["error"] = Error,
        };
    }

    private static async Task RunAsync(UpdateRun run, ModelRegistry registry, WebApplication app)
    {
        var req = run.Request;
        try
        {
            // ── prep: fetch + compile into the staging directory ──────────
            if (req.Mode is "full" or "prep")
            {
                run.Phase = "prep";
                run.Say($"prep: ref={req.Ref} repo={req.Repo} stage={(string.IsNullOrEmpty(req.Stage) ? "(auto: commit-named)" : req.Stage)}");
                await PrepAsync(run, req);
                run.TargetBuild = ReadStagedBuild(req.Stage);
                run.Say($"prep done; staged build {run.TargetBuild ?? "(unknown)"}");
                if (req.Mode == "prep")
                {
                    run.Phase = "done";
                    run.Finished = DateTimeOffset.UtcNow;
                    return;
                }
            }
            else
            {
                run.TargetBuild = ReadStagedBuild(req.Stage);
            }

            if (string.IsNullOrEmpty(req.Stage) || !File.Exists(Path.Combine(req.Stage, "amql-server")))
            {
                throw new InvalidOperationException($"the staging directory '{req.Stage}' has no amql-server; prep first or give a built stage");
            }

            // ── coordinate: the other nodes first, one at a time ──────────
            if (req.Nodes.Count > 0)
            {
                run.Phase = "coordinating";
                foreach (var address in req.Nodes)
                {
                    var node = new NodeProgress { Address = address };
                    run.Nodes.Add(node);
                    await UpdateNodeAsync(run, node, req);
                }
            }

            // ── replace self last ─────────────────────────────────────────
            // Under a service, the successor runs from a local copy (before the drain: no serving
            // time is spent copying), which it makes the service's build once it serves.
            string runFrom = req.Stage;
            if (CurrentLink is { } link)
            {
                runFrom = CopyToBuilds(run, req.Stage, link);
            }
            run.Phase = "draining";
            run.Say("draining: refusing new inference, waiting for requests in flight");
            _draining = true;
            await WaitDrainedAsync(registry, TimeSpan.FromMinutes(req.DrainMinutes));
            run.Say("drained; spawning successor");
            run.Phase = "replacing";
            // micromodels learn in memory: their final weights reach their containers now, and nothing writes them
            // after, so the successor opens each as this process left it even if it starts before this one exits
            if (registry.CloseMicromodelsForHandover() is var micro and > 0)
            {
                run.Say($"{micro} micromodel(s) checkpointed and closed for the successor");
            }
            // conversations kept in GPU memory go to a peer that is up, where clients sent there meanwhile and the
            // successor find them; what no peer takes reaches the disk (--kv-restart, --kv-disk) before the successor looks
            var handing = System.Diagnostics.Stopwatch.StartNew();
            if (await registry.HandConversationsToPeersAsync(PeerHandover) is var handed and > 0)
            {
                run.Say($"{handed} conversation(s) left with a peer in {handing.Elapsed.TotalSeconds:F1} s");
            }
            var saving = System.Diagnostics.Stopwatch.StartNew();
            if (await Task.Run(registry.SaveConversationsForHandover) is var kept and > 0)
            {
                run.Say($"{kept} conversation(s) saved for the successor in {saving.Elapsed.TotalSeconds:F1} s");
            }
            SpawnSuccessor(run, runFrom, registry, app);
            // Let the successor bind the port we are about to release.
            await Task.Delay(500);
            run.Say("stopping this process; the successor takes over");
            run.Phase = "done";
            run.Finished = DateTimeOffset.UtcNow;
            await app.StopAsync();
        }
        catch (Exception e)
        {
            run.Phase = "failed";
            run.Error = e.Message;
            run.Finished = DateTimeOffset.UtcNow;
            run.Say($"failed: {e.Message}");
            _draining = false;
        }
    }

    private static async Task WaitDrainedAsync(ModelRegistry registry, TimeSpan timeout)
    {
        var deadline = DateTimeOffset.UtcNow + timeout;
        while (DateTimeOffset.UtcNow < deadline)
        {
            int active = _inference + registry.Models.Sum(m => m.InFlight);
            if (active == 0)
            {
                return;
            }
            await Task.Delay(250);
        }
        throw new TimeoutException($"requests still in flight after {timeout.TotalMinutes:0.#} min; not replacing");
    }

    /// <summary>Fetches the code and compiles native + managed into the staging directory.</summary>
    private static async Task PrepAsync(UpdateRun run, UpdateRequest req)
    {
        if (string.IsNullOrEmpty(req.Repo) || !Directory.Exists(req.Repo))
        {
            throw new InvalidOperationException("prep needs 'repo' (the AMQL checkout) or AMQL_REPO_DIR");
        }
        // Fetch and check out first so the default stage can be named by the exact commit
        // being built. A commit-named directory is never the one the live server executes
        // from, so publishing the new apphost over it cannot fail with ETXTBSY — the old
        // default (BaseDirectory/../amql-new) resolved back to the running dir itself.
        string bootLog = Path.Combine(Path.GetTempPath(), $"amql-prep-{Guid.NewGuid():N}.log");
        await Run(run, bootLog, "git", $"-C \"{req.Repo}\" fetch origin", req.Repo);
        await Run(run, bootLog, "git", $"-C \"{req.Repo}\" checkout {req.Ref}", req.Repo);
        await Run(run, bootLog, "git", $"-C \"{req.Repo}\" pull --ff-only", req.Repo);
        string commit = (await Capture("git", $"-C \"{req.Repo}\" rev-parse --short HEAD", req.Repo)).Trim();
        if (string.IsNullOrEmpty(req.Stage))
        {
            // AMQL_UPDATE_STAGE_ROOT (a folder every node reads, e.g. the shared mount) when set: a
            // service runs from a root-owned or local folder whose parent neither it nor the other
            // nodes can use. Else beside the running build, as a hand-started node always has.
            string parent = Environment.GetEnvironmentVariable("AMQL_UPDATE_STAGE_ROOT") is { Length: > 0 } stageRoot
                ? stageRoot
                : Path.GetDirectoryName(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar)) ?? AppContext.BaseDirectory;
            req.Stage = Path.Combine(parent, $"amql-{commit}");
            // A same-commit rebuild would otherwise land on the running dir again.
            string running = Path.GetFullPath(AppContext.BaseDirectory).TrimEnd(Path.DirectorySeparatorChar);
            if (Path.GetFullPath(req.Stage).TrimEnd(Path.DirectorySeparatorChar) == running)
            {
                req.Stage += "-r" + DateTimeOffset.UtcNow.ToString("HHmmss");
            }
            run.Say($"stage: {req.Stage} (named by commit {commit})");
        }
        Directory.CreateDirectory(req.Stage);
        string log = Path.Combine(req.Stage, "build.log");
        if (File.Exists(bootLog))
        {
            File.Copy(bootLog, log, overwrite: true);
            File.Delete(bootLog);
        }
        await File.WriteAllTextAsync(Path.Combine(req.Stage, "build-info.json"),
            JsonSerializer.Serialize(new { commit, @ref = req.Ref, repo = req.Repo, built = DateTimeOffset.UtcNow.ToString("O") }));
        // The CUDA build cache is deployment configuration, not a source default: pass through
        // AMQL_CACHE_SOURCE/DEST from the server's environment (the launcher and the cluster-update
        // settings export them) so an unchanged native tree is fetched, not recompiled (binary-cache.sh).
        // With neither set, binary-cache.sh uses its public fetch root and does not upload — no
        // deployment path is baked into the server.
        var buildEnv = new Dictionary<string, string>();
        if (Environment.GetEnvironmentVariable("AMQL_CACHE_SOURCE") is { Length: > 0 } cacheSource)
        {
            buildEnv["AMQL_CACHE_SOURCE"] = cacheSource;
        }
        if (Environment.GetEnvironmentVariable("AMQL_CACHE_DEST") is { Length: > 0 } cacheDest)
        {
            buildEnv["AMQL_CACHE_DEST"] = cacheDest;
            Directory.CreateDirectory(cacheDest);
        }
        await Run(run, log, "bash", $"\"{Path.Combine(req.Repo, "native/amql_cuda/build-cuda.sh")}\"", req.Repo, buildEnv);
        // The micromodel GPU library (native/amql_micro): seconds to build, for this node's GPU only. Built before the
        // publish so Amql.MicroModel's project copies it too. A failure is reported, not fatal: micromodels then run on
        // the CPU on this node, and everything else is unaffected.
        bool micro = false;
        // A library left from an earlier build must not ship when this one fails (the publish copies what is there).
        string microLib = Path.Combine(req.Repo, "native/amql_micro/bin/libamql_micro.so");
        File.Delete(microLib);
        try
        {
            await Run(run, log, "bash", $"\"{Path.Combine(req.Repo, "native/amql_micro/build-micro.sh")}\"", req.Repo,
                new Dictionary<string, string> { ["AMQL_MICRO_NATIVE"] = "1" });
            micro = true;
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            run.Say($"micromodel GPU library not built ({e.Message}): micromodels will run on the CPU on this build");
        }
        string dotnet = req.Dotnet;
        foreach (var proj in new[] { "Amql.Cli", "Amql.Server" })
        {
            await Run(run, log, dotnet,
                $"publish \"{Path.Combine(req.Repo, "src", proj, proj + ".csproj")}\" -c Release -r linux-arm64 --self-contained true " +
                $"-p:PublishSingleFile=false -o \"{req.Stage}\" -nologo -v quiet -m:1 -p:UseSharedCompilation=false", req.Repo);
        }
        File.Copy(Path.Combine(req.Repo, "native/amql_cuda/bin/libamql_cuda.so"), Path.Combine(req.Stage, "libamql_cuda.so"), overwrite: true);
        if (micro)
        {
            File.Copy(microLib, Path.Combine(req.Stage, "libamql_micro.so"), overwrite: true);
        }
        else
        {
            File.Delete(Path.Combine(req.Stage, "libamql_micro.so"));
        }
        foreach (var extra in new[] { "start-amql-node.sh", "test-secret.txt" })
        {
            string src = Path.Combine(req.Stage, extra);
            // Keep the launcher and secret already beside the running server, if the stage has none.
            // Best effort: under a service the running build is root's (/opt/amql-server/bin), and a
            // secret there may be unreadable to the service user; the stage works without either.
            if (!File.Exists(src))
            {
                string beside = Path.Combine(AppContext.BaseDirectory, extra);
                if (File.Exists(beside))
                {
                    try
                    {
                        File.Copy(beside, src, overwrite: true);
                    }
                    catch (Exception e) when (e is UnauthorizedAccessException or IOException)
                    {
                        run.Say($"not copied into the stage: {extra} ({e.Message})");
                    }
                }
            }
        }
        // Mark the apphosts executable and drop the wrong-platform native stubs the publish
        // copies. Done in-process: a `bash -c '…'` argument string is mangled by
        // ProcessStartInfo's quote parsing (single quotes are not honoured).
        foreach (var exe in new[] { "amql-server", "amql-cli" })
        {
            string p = Path.Combine(req.Stage, exe);
            if (File.Exists(p) && !OperatingSystem.IsWindows())
            {
                File.SetUnixFileMode(p, File.GetUnixFileMode(p)
                    | UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute);
            }
        }
        foreach (var dll in new[] { "amql_cuda.dll", "amql_hip.dll", "amql_micro.dll" })
        {
            string p = Path.Combine(req.Stage, dll);
            if (File.Exists(p))
            {
                File.Delete(p);
            }
        }
    }

    private static async Task Run(UpdateRun run, string log, string file, string args, string cwd,
        IReadOnlyDictionary<string, string>? env = null)
    {
        run.Say($"$ {file} {args}");
        var psi = new ProcessStartInfo
        {
            FileName = file,
            Arguments = args,
            WorkingDirectory = cwd,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        if (env is not null)
        {
            foreach (var (k, v) in env)
            {
                psi.Environment[k] = v;
            }
        }
        using var p = Process.Start(psi)!;
        string output = await p.StandardOutput.ReadToEndAsync() + await p.StandardError.ReadToEndAsync();
        await p.WaitForExitAsync();
        await File.AppendAllTextAsync(log, $"$ {file} {args}\n{output}\n");
        if (p.ExitCode != 0)
        {
            throw new InvalidOperationException($"{file} exited {p.ExitCode}: {Tail(output)}");
        }
    }

    private static string Tail(string s)
    {
        var lines = s.Split('\n');
        return string.Join('\n', lines.TakeLast(6));
    }

    private static async Task<string> Capture(string file, string args, string cwd)
    {
        var psi = new ProcessStartInfo
        {
            FileName = file,
            Arguments = args,
            WorkingDirectory = cwd,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        using var p = Process.Start(psi)!;
        string output = await p.StandardOutput.ReadToEndAsync();
        await p.WaitForExitAsync();
        return output;
    }

    /// <summary>The build id the staged binaries report (read from their version file).</summary>
    private static string? ReadStagedBuild(string stage)
    {
        try
        {
            string marker = Path.Combine(stage, "build-info.json");
            if (File.Exists(marker))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(marker));
                return doc.RootElement.TryGetProperty("commit", out var b) ? b.GetString() : null;
            }
        }
        catch (Exception)
        {
            // Best effort: the coordinator falls back to polling the node's reported build.
        }
        return null;
    }

    /// <summary>Tells one node to replace itself from the shared stage, and waits for it to come
    /// back healthy on the new build with its models loaded.</summary>
    private static async Task UpdateNodeAsync(UpdateRun run, NodeProgress node, UpdateRequest req)
    {
        node.State = "updating";
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(req.DrainMinutes + 5) };
        string key = req.ApiKey ?? "";
        string baseUrl = node.Address.TrimEnd('/');
        // The node's build and process-start now, so we can tell when it has replaced itself.
        var (originalBuild, originalStarted) = await NodeHealthAsync(http, baseUrl, key);
        run.Say($"node {node.Address}: build {originalBuild ?? "(unknown)"}; triggering replace from {req.Stage}");
        using (var trigger = new HttpRequestMessage(HttpMethod.Post, baseUrl + "/amql/update"))
        {
            trigger.Headers.TryAddWithoutValidation("Authorization", $"Bearer {key}");
            trigger.Content = new StringContent(
                JsonSerializer.Serialize(new { mode = "replace", stage = req.Stage, drain_minutes = req.DrainMinutes }),
                Encoding.UTF8, "application/json");
            using var resp = await http.SendAsync(trigger);
            if (!resp.IsSuccessStatusCode)
            {
                node.State = "failed";
                node.Error = $"trigger answered {(int)resp.StatusCode}";
                throw new InvalidOperationException($"node {node.Address}: {node.Error}");
            }
        }
        // The node restarts, so connections refuse for a moment; wait for a NEW process (its start
        // time changes, even on a same-build rebuild) with its models loaded again.
        var deadline = DateTimeOffset.UtcNow + TimeSpan.FromMinutes(req.DrainMinutes + 5);
        while (DateTimeOffset.UtcNow < deadline)
        {
            await Task.Delay(2000);
            try
            {
                using var health = await http.GetAsync(baseUrl + "/health");
                if (!health.IsSuccessStatusCode)
                {
                    continue;
                }
                using var doc = JsonDocument.Parse(await health.Content.ReadAsStringAsync());
                string? build = doc.RootElement.TryGetProperty("build", out var b) ? b.GetString() : null;
                string? started = doc.RootElement.TryGetProperty("started", out var st) ? st.GetString() : null;
                bool modelsBack = doc.RootElement.TryGetProperty("models", out var ms) && ms.GetArrayLength() > 0;
                bool restarted = started is not null && started != originalStarted;
                bool newBuild = build is not null && build != originalBuild;
                if ((restarted || newBuild) && modelsBack)
                {
                    node.State = "done";
                    run.Say($"node {node.Address}: back on build {build} (restarted)");
                    return;
                }
            }
            catch (HttpRequestException)
            {
                // The node is down mid-replace; keep waiting.
            }
            catch (TaskCanceledException)
            {
                // Timeout on one poll; keep waiting.
            }
        }
        node.State = "failed";
        node.Error = "did not come back on the new build in time";
        throw new InvalidOperationException($"node {node.Address}: {node.Error}");
    }

    private static async Task<(string? Build, string? Started)> NodeHealthAsync(HttpClient http, string baseUrl, string key)
    {
        try
        {
            using var msg = new HttpRequestMessage(HttpMethod.Get, baseUrl + "/health");
            msg.Headers.TryAddWithoutValidation("Authorization", $"Bearer {key}");
            using var resp = await http.SendAsync(msg);
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
            string? build = doc.RootElement.TryGetProperty("build", out var b) ? b.GetString() : null;
            string? started = doc.RootElement.TryGetProperty("started", out var st) ? st.GetString() : null;
            return (build, started);
        }
        catch (Exception)
        {
            return (null, null);
        }
    }

    /// <summary>Copies the stage into <c>builds/</c> beside the service's link, under a new name
    /// (a same-commit rebuild never lands on the running build), and returns the copy.</summary>
    private static string CopyToBuilds(UpdateRun run, string stage, string link)
    {
        string builds = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(link)) ?? "/", "builds");
        string name = Path.GetFileName(Path.GetFullPath(stage).TrimEnd(Path.DirectorySeparatorChar));
        string dest = Path.Combine(builds, $"{name}-{DateTimeOffset.UtcNow:yyyyMMddHHmmss}");
        string partial = dest + ".partial";
        Directory.CreateDirectory(builds);
        if (Directory.Exists(partial))
        {
            Directory.Delete(partial, recursive: true);
        }
        run.Say($"copying the stage to {dest} (the service runs local builds)");
        CopyTree(stage, partial);
        Directory.Move(partial, dest);
        return dest;
    }

    private static void CopyTree(string from, string to)
    {
        Directory.CreateDirectory(to);
        foreach (var entry in new DirectoryInfo(from).EnumerateFileSystemInfos())
        {
            string target = Path.Combine(to, entry.Name);
            if (entry.LinkTarget is { } linkTarget)
            {
                File.CreateSymbolicLink(target, linkTarget);
            }
            else if (entry is DirectoryInfo dir)
            {
                CopyTree(dir.FullName, target);
            }
            else
            {
                File.Copy(entry.FullName, target);
                if (!OperatingSystem.IsWindows())
                {
                    File.SetUnixFileMode(target, File.GetUnixFileMode(entry.FullName));
                }
            }
        }
    }

    /// <summary>A successor that serves points the service's link at its own build (set by its
    /// predecessor with <c>AMQL_PROMOTE_BUILD</c>), then removes the builds in <c>builds/</c> other than
    /// this one and the one the link pointed at before (kept to go back to). Best effort: a failure
    /// leaves the link as it was, and the service restarts on the build it had.</summary>
    public static void PromoteIfSuccessor()
    {
        if (Environment.GetEnvironmentVariable("AMQL_PROMOTE_BUILD") != "1" || CurrentLink is not { } link || OperatingSystem.IsWindows())
        {
            return;
        }
        try
        {
            string self = Path.GetFullPath(AppContext.BaseDirectory).TrimEnd(Path.DirectorySeparatorChar);
            string? before = new FileInfo(link).LinkTarget;
            string tmp = link + ".new";
            if (File.Exists(tmp) || new FileInfo(tmp).LinkTarget is not null)
            {
                File.Delete(tmp);
            }
            File.CreateSymbolicLink(tmp, self);
            // rename(2) over the old link, atomically; mv -T treats the destination as the link itself.
            var psi = new ProcessStartInfo("mv") { UseShellExecute = false };
            foreach (var a in new[] { "-Tf", tmp, link })
            {
                psi.ArgumentList.Add(a);
            }
            using (var mv = Process.Start(psi)!)
            {
                mv.WaitForExit();
                if (mv.ExitCode != 0)
                {
                    throw new IOException($"mv exited {mv.ExitCode}");
                }
            }
            Console.WriteLine($"update:    {link} -> {self}: a restart of the service runs this build");
            string builds = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(link)) ?? "/", "builds");
            string? kept = before is null ? null : Path.GetFullPath(before, Path.GetDirectoryName(Path.GetFullPath(link)) ?? "/").TrimEnd(Path.DirectorySeparatorChar);
            if (Directory.Exists(builds) && Path.GetDirectoryName(self) == Path.GetFullPath(builds).TrimEnd(Path.DirectorySeparatorChar))
            {
                foreach (var dir in Directory.EnumerateDirectories(builds))
                {
                    string full = Path.GetFullPath(dir).TrimEnd(Path.DirectorySeparatorChar);
                    if (full != self && full != kept)
                    {
                        Directory.Delete(full, recursive: true);
                    }
                }
            }
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"update:    could not point {link} at this build ({e.Message}); a restart of the service runs the build it had");
        }
    }

    /// <summary>Spawns the successor process from the staging directory with the same arguments and
    /// a state file holding the loaded models; it retries binding the port until this process lets go.</summary>
    private static void SpawnSuccessor(UpdateRun run, string runFrom, ModelRegistry registry, WebApplication app)
    {
        string exe = Path.Combine(runFrom, "amql-server");
        if (!File.Exists(exe))
        {
            throw new InvalidOperationException($"no amql-server in '{runFrom}'");
        }
        // Persist the loaded models so the successor restores them: into the server's own --state file when
        // it has one (the successor gets the same arguments, so it keeps writing there and its changes outlive
        // a restart), else into a temporary one given to the successor alone.
        string? stateFile = null;
        if (registry.StateFile is null)
        {
            stateFile = Path.Combine(Path.GetTempPath(), $"amql-update-state-{Guid.NewGuid():N}.json");
            registry.StateFile = new ServerStateFile(stateFile);
        }
        registry.SaveState();

        var original = Environment.GetCommandLineArgs();
        var psi = new ProcessStartInfo
        {
            FileName = exe,
            // Run with the stage as the working directory (not the predecessor's, which may be
            // an old stage): the successor's logs and cuFile log belong beside the binaries it runs.
            WorkingDirectory = runFrom,
            UseShellExecute = false,
        };
        // Skip arg0 (the old executable/dll); keep the rest verbatim.
        foreach (string arg in original.Skip(1))
        {
            psi.ArgumentList.Add(arg);
        }
        if (stateFile is not null)
        {
            psi.ArgumentList.Add("--state");
            psi.ArgumentList.Add(stateFile);
        }
        psi.Environment["AMQL_BIND_RETRY"] = "60";
        // The successor waits for this process to exit fully (releasing the cluster and HTTP
        // ports) before it binds anything, so it never races us for a port.
        psi.Environment["AMQL_PREDECESSOR_PID"] = Environment.ProcessId.ToString();
        if (CurrentLink is not null)
        {
            psi.Environment["AMQL_PROMOTE_BUILD"] = "1";   // point the service's link at this build once serving
        }
        // Under systemd the successor becomes the service's main process, so this one exiting does not
        // end the service (and take the successor with it). The unit's NotifyAccess=main then ignores
        // this process's STOPPING=1 as it shuts down. The host's own notifier: it read NOTIFY_SOCKET at
        // the start, and the variable is gone from the environment since. The successor gets the
        // socket too: its parent is this process, not systemd, so without it its host has no notifier
        // and could not hand the service on at the next update (the service would stop with it).
        var systemd = app.Services.GetService(typeof(ISystemdNotifier)) as ISystemdNotifier;
        if (systemd is { IsEnabled: true } && NotifySocket is { Length: > 0 } socket)
        {
            psi.Environment["NOTIFY_SOCKET"] = socket;
        }
        run.Say($"successor: {exe} {string.Join(' ', psi.ArgumentList)}");
        var child = Process.Start(psi);
        if (child is null)
        {
            throw new InvalidOperationException("could not spawn the successor process");
        }
        run.Say($"successor pid {child.Id}");
        if (systemd is { IsEnabled: true })
        {
            systemd.Notify(new ServiceState($"MAINPID={child.Id}"));
            run.Say($"systemd: main pid is now {child.Id}");
            Console.WriteLine($"update:    systemd main pid handed to the successor, pid {child.Id}");
        }
    }
}

/// <summary>The body of <c>POST /amql/update</c>.</summary>
/// <param name="Mode">"full" (prep + coordinate + replace), "prep" (build only), "replace" (drain + swap from a built stage).</param>
/// <param name="Ref">The git ref to update to (full/prep).</param>
/// <param name="Repo">The AMQL checkout to build from (full/prep; or AMQL_REPO_DIR).</param>
/// <param name="Nodes">The other servers' base URLs to update first, in order (the coordinator goes last);
/// the server's peers (<c>--peers</c>) when the body gives none.</param>
/// <param name="DrainMinutes">How long to wait for requests in flight before replacing.</param>
internal sealed record UpdateRequest(string Mode, string Ref, string? Repo, string Dotnet,
    IReadOnlyList<string> Nodes, double DrainMinutes, string? ApiKey)
{
    /// <summary>The staging directory. Empty means "name it by the commit being built"
    /// (resolved during prep), which can never collide with the running server's own dir.</summary>
    public string Stage { get; set; } = "";

    public static UpdateRequest Parse(JsonElement body, string? apiKey, IReadOnlyList<string>? defaultNodes = null)
    {
        string Str(string name, string fallback) =>
            body.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String && v.GetString() is { Length: > 0 } s ? s : fallback;
        string mode = Str("mode", "full");
        if (mode is not ("full" or "prep" or "replace"))
        {
            throw new ApiException(400, "'mode' is full, prep or replace", param: "mode");
        }
        string stage = Str("stage", "");
        if (stage.Length > 0)
        {
            stage = Path.GetFullPath(stage);
        }
        // AMQL_REPO_DIR, else the checkout this build came from (its stage's build-info.json, or the checkout it sits in).
        string repo = Str("repo", VersionRoutes.Repo() ?? "");
        string dotnet = Str("dotnet", DefaultDotnet());
        var nodes = new List<string>();
        if (body.TryGetProperty("nodes", out var ns) && ns.ValueKind == JsonValueKind.Array)
        {
            foreach (var n in ns.EnumerateArray())
            {
                if (n.ValueKind == JsonValueKind.String && n.GetString() is { Length: > 0 } a)
                {
                    nodes.Add(a);
                }
            }
        }
        // The body gives none: a full update takes the server's peers as the nodes to update first. A replace is this
        // server alone: it is what a coordinator sends a node, and two peers naming each other would each send it back.
        if (nodes.Count == 0 && mode == "full" && defaultNodes is { Count: > 0 })
        {
            nodes.AddRange(defaultNodes);
        }
        double drain = body.TryGetProperty("drain_minutes", out var dm) && dm.ValueKind == JsonValueKind.Number ? dm.GetDouble() : 10;
        if (drain <= 0 || drain > 120)
        {
            throw new ApiException(400, "'drain_minutes' is between 0 and 120", param: "drain_minutes");
        }
        return new UpdateRequest(mode, Str("ref", VersionRoutes.Ref()),repo.Length > 0 ? repo : null, dotnet, nodes, drain, apiKey) { Stage = stage };
    }

    /// <summary>The dotnet to build with: an explicit AMQL_DOTNET, else the user-local SDK
    /// (~/.dotnet, which carries the .NET 11 the projects target), else PATH. The system
    /// dotnet may be an older SDK that cannot target net11.0 (NETSDK1045).</summary>
    private static string DefaultDotnet()
    {
        string? env = Environment.GetEnvironmentVariable("AMQL_DOTNET");
        if (!string.IsNullOrEmpty(env))
        {
            return env;
        }
        string home = Environment.GetEnvironmentVariable("HOME")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string local = Path.Combine(home, ".dotnet", "dotnet");
        return File.Exists(local) ? local : "dotnet";
    }
}
