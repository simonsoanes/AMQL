using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

// ── a run's weights into the store: the container it trained, updated, or a new one (docs/remote-training.md, "Bake") ──

internal static partial class TrainingRoutes
{
    /// <summary>
    /// <c>POST /amql/training/runs/{name}/bake {"as"?, "best"?, "container"?}</c>: the run's weights (its latest
    /// checkpoint, or <c>best/</c> with <c>"best": true</c>) baked into a container of the store. Left out, <c>as</c>
    /// means the container the run trained: an update of it is staged, which <c>POST /amql/containers/{name}/commit</c>
    /// with <c>"update": true</c> and the files answered puts in place (models served from it get the weights then).
    /// With <c>as</c> another name, a new container is written under it, the trained one unchanged. amql-cli does the
    /// baking (<c>train export … --bake</c>), on the container's newest version.
    /// </summary>
    private static async Task<JsonObject> BakeAsync(ServerSettings settings, RunSupervisor trainer, string name, string dir, JsonElement body,
        CancellationToken cancel)
    {
        string store = settings.ModelStore ?? throw new ApiException(501, "this server has no model store: start it with --model-store <folder>",
            "not_implemented", "no_model_store");
        bool hasBody = body.ValueKind == JsonValueKind.Object;
        string? @as = hasBody ? Text(body, "as") : null;
        bool best = hasBody && ManagementRoutes.Flag(body, "best");
        if (trainer.IsGoing(name))
        {
            throw new ApiException(409, $"run '{name}' is going: bake it once it has finished or paused", code: "training_busy");
        }
        if (LatestCheckpoint(dir) is null)
        {
            throw new ApiException(409, $"run '{name}' has no checkpoint to bake", code: "no_checkpoint");
        }
        if (best && !Directory.Exists(Path.Combine(dir, "best")))
        {
            throw new ApiException(409, $"run '{name}' kept no best checkpoint (it is kept when the run has held-out data)", code: "no_best", param: "best");
        }
        // The container trained, by its store name (a version folder name@n is the container name).
        string? containerName = hasBody ? Text(body, "container") : null;
        if (containerName is null)
        {
            string? recorded = ReadRun(dir)?.Container;
            if (recorded is null || !Path.GetFullPath(recorded).StartsWith(Path.GetFullPath(store).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar,
                    StringComparison.OrdinalIgnoreCase))
            {
                throw new ApiException(400, "the run does not name a container of this store: give 'container'", code: "invalid_argument", param: "container");
            }
            containerName = ModelStoreRoutes.VersionOf(Path.GetFileName(recorded.TrimEnd('/', '\\'))).Name;
        }
        ModelStoreRoutes.CheckName(containerName);
        string source = ModelStoreRoutes.CurrentDir(store, containerName);
        if (!File.Exists(Path.Combine(source, "index.json")))
        {
            throw new ApiException(404, $"the store holds no container named '{containerName}'", code: "container_not_found", param: "container");
        }
        string cli = FindCli() ?? throw new ApiException(501, "amql-cli was not found beside the server, in AMQL_CLI or on PATH", "not_implemented", "no_cli");
        var output = new List<string>();
        var written = await ModelStoreRoutes.WriteStagedAsync(store, containerName, @as, async (target, ct) =>
        {
            var args = new List<string> { "train", "export", dir, "--container", source, "--patch-out", Path.Combine(dir, "bake.safetensors"), "--bake", target };
            if (best)
            {
                args.Insert(3, "--best");
            }
            int code = await RunCliAsync(cli, dir, args, output, ct);
            if (code != 0)
            {
                throw new ApiException(500, $"amql-cli train export ended with exit code {code}: {string.Join(" | ", output.TakeLast(6))}", "server_error", "bake_failed");
            }
        }, cancel);
        ServerApp.Log($"training: run '{name}' baked into {(written.Staged ? $"an update of '{containerName}', staged" : $"'{written.Name}'")}");
        return new JsonObject
        {
            ["object"] = "training.bake",
            ["run"] = name,
            ["name"] = written.Name,
            ["from"] = source,
            ["best"] = best,
            ["staged"] = written.Staged,
            ["path"] = written.Staged ? null : written.Path,
            ["files"] = written.Files,
            ["output"] = new JsonArray(output.TakeLast(40).Select(l => (JsonNode?)l).ToArray()),
        };
    }

    /// <summary>amql-cli to its end at below-normal priority, killed with the server; its lines into <paramref name="output"/>.</summary>
    private static async Task<int> RunCliAsync(string cli, string workingDirectory, List<string> args, List<string> output, CancellationToken cancel)
    {
        var info = new ProcessStartInfo
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            WorkingDirectory = workingDirectory,
        };
        if (cli.EndsWith(".dll", StringComparison.OrdinalIgnoreCase))
        {
            info.FileName = "dotnet";
            info.ArgumentList.Add(cli);
        }
        else
        {
            info.FileName = cli;
        }
        foreach (var a in args)
        {
            info.ArgumentList.Add(a);
        }
        info.Environment.Remove("AMQL_CLUSTER_KEY");
        using var process = new Process { StartInfo = info };
        void Add(string? line)
        {
            if (line is null) return;
            lock (output) output.Add(line);
        }
        process.OutputDataReceived += (_, e) => Add(e.Data);
        process.ErrorDataReceived += (_, e) => Add(e.Data);
        if (!process.Start())
        {
            throw new ApiException(500, "amql-cli did not start", "server_error");
        }
        ChildJob.Add(process);
        try
        {
            process.PriorityClass = ProcessPriorityClass.BelowNormal;
        }
        catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception or PlatformNotSupportedException)
        {
        }
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        try
        {
            await process.WaitForExitAsync(cancel);
        }
        catch (OperationCanceledException)
        {
            try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            throw;
        }
        return process.ExitCode;
    }
}
