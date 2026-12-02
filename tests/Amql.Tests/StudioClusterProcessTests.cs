using System.Diagnostics;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Inference;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's cluster management end to end (docs/amql-studio.md, "Running a model across servers"): the page's
/// logic (<see cref="ClusterModel"/> over <see cref="ServerClient"/>, as the window and the terminal view drive it)
/// against two real amql-server processes on loopback, each started the way the app starts one
/// (<see cref="ServerLaunch"/>, the builder behind <c>ServerController.StartAsync</c>). A coordinates a small local
/// model and accepts joins; B is a node-only server whose key is in its environment, never on its command line.
/// Needs a CUDA device and the server built beside the tests (bin/win-x64/&lt;configuration&gt;/amql-server.exe);
/// skips otherwise. No window, console or browser is opened.
/// </summary>
[Collection("gpu")]
public sealed class StudioClusterProcessTests : IClassFixture<ServerClusterTests.ChatModel>
{
    private readonly ServerClusterTests.ChatModel _c;
    private readonly ITestOutputHelper _out;
    private const string Key = "studio-process-key";
    private const string Prompt = "What is two plus two?";

    public StudioClusterProcessTests(ServerClusterTests.ChatModel c, ITestOutputHelper output)
    {
        _c = c;
        _out = output;
    }

    private static string? ServerExe()
    {
        string dir = AppContext.BaseDirectory;
        string configuration = dir.Contains($"{Path.DirectorySeparatorChar}Release{Path.DirectorySeparatorChar}") ? "Release" : "Debug";
        for (var d = new DirectoryInfo(dir); d is not null; d = d.Parent)
        {
            if (File.Exists(Path.Combine(d.FullName, "AMQL.slnx")))
            {
                string exe = Path.Combine(d.FullName, "bin", OperatingSystem.IsWindows() ? "win-x64" : "linux-x64", configuration,
                    OperatingSystem.IsWindows() ? "amql-server.exe" : "amql-server");
                return File.Exists(exe) ? exe : null;
            }
        }
        return null;
    }

    private static bool Ready(out string exe)
    {
        exe = ServerExe() ?? "";
        CudaShim.Reset();
        return exe.Length > 0 && CudaShim.Enabled && Amql.Server.TpClusterBackend.EngineAvailable(out _);
    }

    /// <summary>A server process started from the app's own start information.</summary>
    private sealed class Proc : IDisposable
    {
        private readonly StringBuilder _log = new();
        public required Process Process;
        public required string Name;

        public string Log
        {
            get
            {
                lock (_log)
                {
                    return _log.ToString();
                }
            }
        }

        public static Proc Start(ProcessStartInfo info, string name, ITestOutputHelper output)
        {
            var p = new Process { StartInfo = info };
            var proc = new Proc { Process = p, Name = name };
            p.OutputDataReceived += (_, e) => proc.Add(e.Data);
            p.ErrorDataReceived += (_, e) => proc.Add(e.Data);
            p.Start();
            try
            {
                p.PriorityClass = ProcessPriorityClass.BelowNormal;
            }
            catch (Exception)
            {
            }
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            output.WriteLine($"{DateTime.Now:HH:mm:ss.fff} started {name} (pid {p.Id})");
            return proc;
        }

        private void Add(string? line)
        {
            if (line is not null)
            {
                lock (_log)
                {
                    _log.AppendLine(line);
                }
            }
        }

        public void Kill()
        {
            try
            {
                Process.Kill(entireProcessTree: true);
                Process.WaitForExit(30_000);
            }
            catch (InvalidOperationException)
            {
            }
        }

        public void Dispose()
        {
            Kill();
            Process.Dispose();
        }
    }

    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromMinutes(3) };

    private static async Task WaitHealthy(Proc p, string url)
    {
        var clock = Stopwatch.StartNew();
        while (clock.Elapsed < TimeSpan.FromMinutes(2))
        {
            Assert.False(p.Process.HasExited, $"{p.Name} exited:\n{p.Log}");
            try
            {
                using var r = await Http.GetAsync(url + "/health");
                if (r.IsSuccessStatusCode)
                {
                    return;
                }
            }
            catch (HttpRequestException)
            {
            }
            await Task.Delay(100);
        }
        Assert.Fail($"{p.Name} did not answer /health:\n{p.Log}");
    }

    private static async Task<JsonObject> Get(string url) =>
        JsonNode.Parse(await Http.GetStringAsync(url))!.AsObject();

    /// <summary>A greedy reply as its token ids (the test model's text is mostly U+FFFD).</summary>
    private static async Task<(HttpStatusCode Status, string Text)> Chat(string url, string model)
    {
        using var content = new StringContent(JsonSerializer.Serialize(new
        {
            model, max_tokens = 16, temperature = 0, messages = new[] { new { role = "user", content = Prompt } },
            logprobs = true, top_logprobs = 1, return_tokens_as_token_ids = true,
        }), Encoding.UTF8, "application/json");
        using var r = await Http.PostAsync(url + "/v1/chat/completions", content);
        string text = await r.Content.ReadAsStringAsync();
        return r.StatusCode == HttpStatusCode.OK
            ? (r.StatusCode, ServerClusterTests.TokenIds(JsonNode.Parse(text)!.AsObject()))
            : (r.StatusCode, text);
    }

    private async Task<T> Until<T>(Func<Task<T?>> probe, string what, int seconds = 90) where T : class
    {
        var clock = Stopwatch.StartNew();
        while (true)
        {
            if (await probe() is { } done)
            {
                _out.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {what}: {clock.Elapsed.TotalSeconds:F1} s");
                return done;
            }
            Assert.True(clock.Elapsed.TotalSeconds < seconds, $"not within {seconds} s: {what}");
            await Task.Delay(200);
        }
    }

    /// <summary>The model as the page shows it after a refresh (its poll), when <paramref name="test"/> holds.</summary>
    private static Func<Task<ServerModelInfo?>> Shown(ClusterModel page, string id, Func<ServerModelInfo, bool> test) => async () =>
    {
        await page.RefreshAsync();
        return page.Models.FirstOrDefault(m => m.Id == id) is { } m && test(m) ? m : null;
    };

    [Fact]
    public async Task The_page_runs_a_model_across_two_real_servers_through_every_state_and_action()
    {
        if (!Ready(out string exe))
        {
            return;
        }
        using var dir = new TempDir();
        string aDir = Path.Combine(dir.Path, "a"), bDir = Path.Combine(dir.Path, "b");
        Directory.CreateDirectory(aDir);
        Directory.CreateDirectory(bDir);
        int aPort = ClusterOperationsTests.FreePort(), bPort = ClusterOperationsTests.FreePort();
        int aNode = ClusterOperationsTests.FreePort(), bNode = ClusterOperationsTests.FreePort();
        string aUrl = $"http://127.0.0.1:{aPort}", bUrl = $"http://127.0.0.1:{bPort}";
        string bAddress = $"127.0.0.1:{bNode}";

        // A: a small local model, accepting joins, no key yet (the page sets it below).
        var aProfile = new ServerProfile
        {
            Port = aPort, KvFormat = "f32", NoWarm = true,
            Models = { new Amql.Gui.Services.ServedModel { Path = _c.Lm, Id = "local" } },
            Cluster = new ClusterSettings { AcceptJoins = true, ListenAddress = "127.0.0.1", ListenPort = aNode },
        };
        var (aInfo, _) = ServerLaunch.StartInfo(exe, [], null, ServerLaunch.WriteConfig(aProfile.Models, aDir), aProfile, aDir);
        Assert.False(aInfo.Environment.ContainsKey("AMQL_CLUSTER_KEY") && aInfo.Environment["AMQL_CLUSTER_KEY"] is { Length: > 0 });

        // B: node-only, its key saved protected as the page saves it; the start puts it in the environment only.
        ProcessStartInfo NodeStart(string key)
        {
            var settings = new ClusterSettings
            {
                AcceptJoins = true, ListenAddress = "127.0.0.1", ListenPort = bNode,
                ProtectedKey = SecretStore.Protect(key, bDir, ClusterModel.KeyFileName),
            };
            Assert.DoesNotContain(key, settings.ProtectedKey, StringComparison.Ordinal);
            var profile = new ServerProfile { Port = bPort, KvFormat = "f32", NoWarm = true, Cluster = settings };
            var (info, commandLine) = ServerLaunch.StartInfo(exe, [], null, null, profile, bDir);
            Assert.Equal(key, info.Environment["AMQL_CLUSTER_KEY"]);
            Assert.DoesNotContain(info.ArgumentList, x => x.Contains(key, StringComparison.Ordinal));
            Assert.DoesNotContain(key, commandLine, StringComparison.Ordinal);
            Assert.DoesNotContain("--config", info.ArgumentList);
            Assert.Contains("--cluster-listen", info.ArgumentList);
            return info;
        }

        int saves = 0;
        var page = new ClusterModel(aProfile.Cluster, () => new ServerClient(aUrl, ""), aDir, () => saves++);
        Proc? a = null, b = null;
        try
        {
            b = Proc.Start(NodeStart(Key), "B", _out);
            a = Proc.Start(aInfo, "A", _out);
            await WaitHealthy(b, bUrl);
            await WaitHealthy(a, aUrl);

            // The key through the page: saved protected, set on the running server (PUT /v1/cluster/key).
            var keyed = await page.SetKeyAsync(Key);
            Assert.True(keyed.Ok, keyed.Message);
            Assert.Equal("Key saved and set on the running server.", keyed.Message);
            Assert.Equal(Key, SecretStore.Unprotect(aProfile.Cluster.ProtectedKey, aDir));
            Assert.Contains("default", (await Get(aUrl + "/v1/cluster"))["keys"]!.AsArray().Select(k => k!.GetValue<string>()));
            Assert.Null(page.Unavailable);
            Assert.Null(page.RefreshError);
            Assert.Equal($"127.0.0.1:{aNode}", page.Info!.Listening);

            // B on the saved list; the probe: reachable, same build, its device and free memory.
            Assert.Null(page.SaveServer(null, "B", bAddress));
            Assert.True(saves > 0);
            await page.ProbeAsync();
            Assert.Null(page.ProbeError);
            var row = page.Summarize(bAddress);
            _out.WriteLine($"B's row: {row}; this build {page.Build}");
            Assert.Equal("reachable", row.Status);
            Assert.True(row.Good);
            Assert.EndsWith("(same build)", row.Build);
            Assert.StartsWith(page.Build!, row.Build);
            Assert.NotEqual("", row.Device);
            Assert.EndsWith(" free", row.Free);
            Assert.Equal("ready", page.Probes[bAddress].State);
            Assert.True(page.Probes[bAddress].Capacity > 0);

            // The preview of a model A does not list: the plan by its container; nothing is added to A.
            var run = new ClusterRun("x", ServerLaunch.ModelEntry(new Amql.Gui.Services.ServedModel { Path = _c.Lm, Id = "x" }));
            run.Tick(bAddress, true);
            run.CoordinatorCapacity = "1";
            run.Context = "2048";
            var preview = await page.PreviewAsync(run);
            _out.WriteLine($"preview: {string.Join(" | ", preview.Nodes)}\n{preview.Divisions}\n{preview.PlanText}");
            Assert.Null(preview.Error);
            Assert.Null(preview.Note);
            Assert.False(preview.HasProblems);
            Assert.Equal(2, preview.Nodes.Count);
            Assert.Equal("This server", preview.Nodes[0].Label);
            Assert.Matches(@" of 1\.0 GB$", preview.Nodes[0].Share);
            Assert.Equal("B", preview.Nodes[1].Label);
            Assert.NotEqual("", preview.Nodes[1].Share);
            Assert.StartsWith("Divided between the nodes:", preview.Divisions);
            Assert.Contains("On this server alone:", preview.Divisions);
            Assert.StartsWith("shard plan ", preview.PlanText);
            Assert.DoesNotContain((await Get(aUrl + "/v1/models"))["data"]!.AsArray(), m => m!["id"]!.GetValue<string>() == "x");
            Assert.Empty((await Get(bUrl + "/v1/cluster"))["memberships"]!.AsArray());

            // Apply: the model added, its distribution set, loaded; the page shows it ready with B's bytes.
            var applied = await page.ApplyAsync(run);
            _out.WriteLine($"apply: {applied.Message}");
            Assert.True(applied.Ok, applied.Message);
            var ready = await Until(Shown(page, "x", m => m.Cluster?.State == "ready"), "x ready after Apply");
            Assert.Equal("loaded", ready.State);
            var node = Assert.Single(ready.Cluster!.Nodes);
            Assert.Equal(bAddress, node.Address);
            Assert.Equal("ready", node.State);
            Assert.True(node.Bytes > 0, $"B's bytes: {node.Bytes}");
            Assert.Equal(1L << 30, ready.Cluster.Capacity);
            Assert.Equal(2048, ready.Cluster.Context);
            Assert.StartsWith("ready across 2 servers · ", ClusterModel.StateText(ready, DateTimeOffset.Now));
            _out.WriteLine($"ready: {ClusterModel.StateText(ready, DateTimeOffset.Now)}; {page.NodeText(node)}");
            Assert.Contains("x", page.Distributed.Select(m => m.Id));
            Assert.Single((await Get(bUrl + "/v1/cluster"))["memberships"]!.AsArray());

            // A reply across the two equals the local model's, token for token.
            var (status, expected) = await Chat(aUrl, "local");
            Assert.Equal(HttpStatusCode.OK, status);
            Assert.Equal((HttpStatusCode.OK, expected), await Chat(aUrl, "x"));

            // B stops: the page shows x waiting, with the server's reason and the time to the next attempt.
            b.Kill();
            var waiting = await Until(Shown(page, "x", m => m.Cluster is { State: "waiting", LastError: not null, NextAttemptInSeconds: not null }),
                "x waiting after B stopped");
            string waitingText = ClusterModel.StateText(waiting, DateTimeOffset.Now);
            _out.WriteLine($"waiting: {waitingText}; node: {page.NodeText(waiting.Cluster!.Nodes[0])}");
            Assert.StartsWith("waiting: " + waiting.Cluster.LastError, waitingText);
            Assert.Contains("next attempt in ", waitingText);
            Assert.NotEqual("ready", waiting.Cluster.Nodes[0].State);
            Assert.False(waiting.Cluster.Refused);
            var refusedChat = await Chat(aUrl, "x");
            Assert.Equal(HttpStatusCode.ServiceUnavailable, refusedChat.Status);
            Assert.Contains("model_waiting_for_cluster", refusedChat.Text);

            // Retry now: the server takes it (202) and tries in the background.
            var retried = await page.RetryAsync("x");
            _out.WriteLine($"retry: {retried.Message}");
            Assert.True(retried.Ok, retried.Message);
            Assert.StartsWith("x: trying again now", retried.Message);

            // B again: x is ready with no action.
            b.Dispose();
            b = Proc.Start(NodeStart(Key), "B", _out);
            await Until(Shown(page, "x", m => m.Cluster?.State == "ready"), "x ready again after B restarted", 120);
            Assert.Equal((HttpStatusCode.OK, expected), await Chat(aUrl, "x"));

            // B with the wrong key: the per-node problem as the server words it, the model refused.
            b.Kill();
            await Until(Shown(page, "x", m => m.Cluster?.State == "waiting"), "x waiting before the wrong key");
            b.Dispose();
            b = Proc.Start(NodeStart("not-the-key"), "B (wrong key)", _out);
            await WaitHealthy(b, bUrl);
            var refused = await Until(Shown(page, "x", m => m.Cluster is { State: "waiting", Refused: true } c && c.Nodes[0].State == "refused"),
                "x refused by B's key", 120);
            var bad = refused.Cluster!.Nodes[0];
            string nodeText = page.NodeText(bad);
            _out.WriteLine($"wrong key: {ClusterModel.StateText(refused, DateTimeOffset.Now)}; node: {nodeText}");
            Assert.NotNull(bad.Error);
            Assert.Contains(bad.Error!, nodeText);
            Assert.Contains("key", bad.Error!, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("refused: a node must be fixed", ClusterModel.StateText(refused, DateTimeOffset.Now));
            await page.ProbeAsync();
            Assert.False(page.Summarize(bAddress).Good);
            Assert.StartsWith("wrong key", page.Summarize(bAddress).Status);
            Assert.Contains(bad.Error!, page.Summarize(bAddress).Status);

            // Fixed on B through B's own page (its key set at run time), then Retry now on A: ready.
            var bPage = new ClusterModel(new ClusterSettings(), () => new ServerClient(bUrl, ""), bDir, () => { });
            var fixedKey = await bPage.SetKeyAsync(Key);
            Assert.True(fixedKey.Ok, fixedKey.Message);
            Assert.True((await page.RetryAsync("x")).Ok);
            await Until(Shown(page, "x", m => m.Cluster?.State == "ready"), "x ready after B's key was fixed and Retry now");
            Assert.Equal((HttpStatusCode.OK, expected), await Chat(aUrl, "x"));

            // Run locally: the distribution goes, x serves alone (B's share released).
            var local = await page.RunLocallyAsync("x");
            Assert.True(local.Ok, local.Message);
            Assert.Null(page.Models.Single(m => m.Id == "x").Cluster);
            Assert.DoesNotContain("x", page.Distributed.Select(m => m.Id));
            Assert.Equal((HttpStatusCode.OK, expected), await Chat(aUrl, "x"));
            Assert.Equal("loaded", (await Get(aUrl + "/v1/models/x"))["state"]!.GetValue<string>());
            await Until(async () => (await Get(bUrl + "/v1/cluster"))["memberships"]!.AsArray().Count == 0 ? "" : null, "B's share released");

            // Unload.
            var unloaded = await page.UnloadAsync("x");
            Assert.True(unloaded.Ok, unloaded.Message);
            Assert.Equal("unloaded", page.Models.Single(m => m.Id == "x").State);

            // The key removed through the page: gone from the settings and from the server (DELETE /v1/cluster/key).
            var cleared = await page.ClearKeyAsync();
            Assert.True(cleared.Ok, cleared.Message);
            Assert.False(aProfile.Cluster.HasKey);
            Assert.Empty((await Get(aUrl + "/v1/cluster"))["keys"]!.AsArray());
            Assert.Empty(page.Info!.Keys);
            Assert.False(a.Process.HasExited);
        }
        finally
        {
            if (a is not null)
            {
                _out.WriteLine($"--- A ---\n{a.Log[^Math.Min(a.Log.Length, 4000)..]}");
                a.Dispose();
            }
            if (b is not null)
            {
                _out.WriteLine($"--- B ---\n{b.Log[^Math.Min(b.Log.Length, 2000)..]}");
                b.Dispose();
            }
        }
    }
}
