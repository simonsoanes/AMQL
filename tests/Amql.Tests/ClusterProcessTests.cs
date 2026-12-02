using System.Diagnostics;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Killing and restarting real amql-server processes (docs/tensor-parallel.md, "Operating a cluster"):
/// a node killed while idle, mid-reply, mid-prefill and while being joined; a coordinator killed and
/// restarted from its state file and from <c>--config</c>; both restarted in each order; ten kill and
/// restart cycles. The surviving server serves its local model throughout, in-flight requests fail with
/// an error, the model returns with no API call, replies after recovery equal the local model's, and
/// device memory and threads do not grow. Needs a CUDA device and the server built beside the tests
/// (bin/win-x64/&lt;configuration&gt;/amql-server.exe); skips otherwise.
/// </summary>
[Collection("gpu")]
public sealed class ClusterProcessTests : IClassFixture<ServerClusterTests.ChatModel>
{
    private readonly ServerClusterTests.ChatModel _c;
    private readonly ITestOutputHelper _out;
    private const string Key = "process-test-key";
    private const string Prompt = "What is two plus two?";

    public ClusterProcessTests(ServerClusterTests.ChatModel c, ITestOutputHelper output)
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
        return exe.Length > 0 && CudaShim.Enabled && TpClusterBackend.EngineAvailable(out _);
    }

    /// <summary>One amql-server process.</summary>
    private sealed class ServerProcess : IDisposable
    {
        private readonly StringBuilder _log = new();
        public required Process Process;
        public required int Port;
        public required HttpClient Client;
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

        public static ServerProcess Start(string exe, string name, int port, IEnumerable<string> args, ITestOutputHelper output,
            IReadOnlyDictionary<string, string>? environment = null)
        {
            var info = new ProcessStartInfo(exe)
            {
                UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true,
            };
            foreach (string a in new[] { "--urls", $"http://127.0.0.1:{port}", "--kv-format", "f32", "--no-warm", "--cluster-name", name }.Concat(args))
            {
                info.ArgumentList.Add(a);
            }
            info.Environment["AMQL_CLUSTER_KEY"] = Key;
            foreach (var (k, v) in environment ?? new Dictionary<string, string>())
            {
                info.Environment[k] = v;
            }
            var p = new Process { StartInfo = info };
            var server = new ServerProcess
            {
                Process = p, Port = port, Name = name,
                Client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}"), Timeout = TimeSpan.FromMinutes(3) },
            };
            p.OutputDataReceived += (_, e) => server.Add(e.Data);
            p.ErrorDataReceived += (_, e) => server.Add(e.Data);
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
            output.WriteLine($"{DateTime.Now:HH:mm:ss.fff} started {name} (pid {p.Id}) on {port}");
            return server;
        }

        private void Add(string? line)
        {
            if (line is null)
            {
                return;
            }
            lock (_log)
            {
                _log.AppendLine(line);
            }
        }

        public async Task WaitHealthy()
        {
            var clock = Stopwatch.StartNew();
            while (clock.Elapsed < TimeSpan.FromMinutes(2))
            {
                if (Process.HasExited)
                {
                    Assert.Fail($"{Name} exited ({Process.ExitCode}):\n{Log}");
                }
                try
                {
                    using var r = await Client.GetAsync("/health");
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
            Assert.Fail($"{Name} did not answer /health:\n{Log}");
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

        public async Task<JsonObject> Get(string path)
        {
            using var r = await Client.GetAsync(path);
            return JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsObject();
        }

        public async Task<(HttpStatusCode Status, JsonObject Body)> Send(HttpMethod method, string path, string? body = null)
        {
            using var request = new HttpRequestMessage(method, path);
            if (body is not null)
            {
                request.Content = new StringContent(body, Encoding.UTF8, "application/json");
            }
            using var response = await Client.SendAsync(request);
            string text = await response.Content.ReadAsStringAsync();
            return (response.StatusCode, text.Length == 0 ? new JsonObject() : JsonNode.Parse(text)!.AsObject());
        }

        /// <summary>A greedy reply as its token ids ("token_id:N,…", the server's <c>return_tokens_as_token_ids</c>):
        /// the test model's text is mostly U+FFFD, so two replies are compared by their tokens. The error's body
        /// when it fails.</summary>
        public async Task<(HttpStatusCode Status, string Text)> Chat(string model, string prompt, int tokens = 16)
        {
            var (status, body) = await Send(HttpMethod.Post, "/v1/chat/completions", JsonSerializer.Serialize(new
            {
                model, max_tokens = tokens, temperature = 0, messages = new[] { new { role = "user", content = prompt } },
                logprobs = true, top_logprobs = 1, return_tokens_as_token_ids = true,
            }));
            if (status != HttpStatusCode.OK)
            {
                return (status, body.ToJsonString());
            }
            return (status, ServerClusterTests.TokenIds(body));
        }

        public async Task<string?> State(string model)
        {
            try
            {
                return (await Get($"/v1/models/{model}"))["state"]?.GetValue<string>();
            }
            catch (HttpRequestException)
            {
                return null;
            }
        }

        /// <summary>The model's <c>cluster.state</c> (forming, ready, waiting, …), or null.</summary>
        public async Task<string?> ClusterState(string model)
        {
            try
            {
                return (await Get($"/v1/models/{model}"))["cluster"]?["state"]?.GetValue<string>();
            }
            catch (HttpRequestException)
            {
                return null;
            }
        }

        public void Dispose()
        {
            Kill();
            Client.Dispose();
            Process.Dispose();
        }
    }

    private async Task Until(Func<Task<bool>> done, string what, int seconds = 90)
    {
        var clock = Stopwatch.StartNew();
        while (!await done())
        {
            Assert.True(clock.Elapsed.TotalSeconds < seconds, $"not within {seconds} s: {what}");
            await Task.Delay(100);
        }
        _out.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {what}: {clock.Elapsed.TotalSeconds:F1} s");
    }

    private string Config(string dir, int nodePort)
    {
        string path = Path.Combine(dir, "a.json");
        File.WriteAllText(path, JsonSerializer.Serialize(new
        {
            models = new object[]
            {
                new { id = "local", path = _c.Lm },
                new { id = "x", path = _c.Lm, cluster = new { nodes = new[] { $"127.0.0.1:{nodePort}" }, capacity = "1GiB", context = 2048 } },
            },
        }));
        return path;
    }

    /// <summary>The card's used memory, every process's: from nvidia-smi when it answers (on Windows the CUDA
    /// runtime's free figure, seen from this process, did not move when another process allocated), else from it.</summary>
    private static long UsedMiB()
    {
        try
        {
            using var smi = Process.Start(new ProcessStartInfo("nvidia-smi", "--query-gpu=memory.used --format=csv,noheader,nounits")
            {
                RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true,
            })!;
            string first = smi.StandardOutput.ReadToEnd().Split('\n', StringSplitOptions.RemoveEmptyEntries)[0].Trim();
            smi.WaitForExit(10_000);
            if (long.TryParse(first, out long mib))
            {
                return mib;
            }
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException or IndexOutOfRangeException)
        {
        }
        var (free, total) = GpuEngine.DeviceMemory();
        return (total - free) >> 20;
    }

    private static int Threads(ServerProcess p)
    {
        p.Process.Refresh();
        return p.Process.Threads.Count;
    }

    private ServerProcess StartNode(string exe, int httpPort, int nodePort, string name = "B", int loadDelayMs = 0) =>
        ServerProcess.Start(exe, name, httpPort, ["--cluster-listen", $"127.0.0.1:{nodePort}"], _out,
            loadDelayMs > 0 ? new Dictionary<string, string> { [ShardLoadDelay] = loadDelayMs.ToString(System.Globalization.CultureInfo.InvariantCulture) } : null);

    /// <summary>The node's test hook (TpNode.ShardLoadDelay): its join's answer waits this long after the shard is
    /// on the device, so a kill lands while the shard is loading.</summary>
    private const string ShardLoadDelay = "AMQL_TEST_SHARD_LOAD_DELAY_MS";

    /// <summary>What the node logs while its shard load is held open by the hook.</summary>
    private const string HeldMark = "the join's answer waits";

    [Fact]
    public async Task A_Node_Killed_Idle_Mid_Reply_Mid_Prefill_During_A_Join_And_Ten_Times_Over_Comes_Back_Without_Intervention()
    {
        if (!Ready(out string exe))
        {
            return;
        }
        using var dir = new TempDir();
        int aPort = ClusterOperationsTests.FreePort(), bPort = ClusterOperationsTests.FreePort(), nodePort = ClusterOperationsTests.FreePort();
        var b = StartNode(exe, bPort, nodePort);
        var a = ServerProcess.Start(exe, "A", aPort, ["--config", Config(dir.Path, nodePort)], _out);
        try
        {
            await b.WaitHealthy();
            await a.WaitHealthy();
            var (_, expected) = await a.Chat("local", Prompt);
            await Until(async () => await a.State("x") == "loaded", "x formed");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));

            // Idle: kill B; x waits, local serves; B again: x returns with no call.
            b.Kill();
            await Until(async () => await a.State("x") == "waiting", "x waiting after B killed while idle");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("local", Prompt));
            var waiting = await a.Chat("x", Prompt);
            Assert.Equal(HttpStatusCode.ServiceUnavailable, waiting.Status);
            Assert.Contains("model_waiting_for_cluster", waiting.Text);
            b.Dispose();
            b = StartNode(exe, bPort, nodePort);
            await Until(async () => await a.State("x") == "loaded", "x back after B restarted (idle kill)");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));

            // Mid-reply (mid-step): a streamed reply is under way when B goes.
            var reply = Task.Run(async () =>
            {
                using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
                {
                    Content = new StringContent(JsonSerializer.Serialize(new
                    {
                        model = "x", max_tokens = 1500, temperature = 0, stream = true, messages = new[] { new { role = "user", content = "Tell me a long story" } },
                    }), Encoding.UTF8, "application/json"),
                };
                var text = new StringBuilder();
                try
                {
                    using var response = await a.Client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
                    using var reader = new StreamReader(await response.Content.ReadAsStreamAsync());
                    int chunks = 0;
                    while (await reader.ReadLineAsync() is { } line)
                    {
                        text.AppendLine(line);
                        if (line.StartsWith("data:") && ++chunks == 5)
                        {
                            b.Kill();
                        }
                    }
                }
                catch (Exception e)
                {
                    text.AppendLine($"EXCEPTION {e.GetType().Name}: {e.Message}");
                }
                return text.ToString();
            });
            string streamed = await reply;
            Assert.True(!b.Process.HasExited || streamed.Contains("error", StringComparison.OrdinalIgnoreCase) || streamed.Contains("EXCEPTION"),
                $"the reply in flight did not fail with an error:\n{streamed[^Math.Min(streamed.Length, 600)..]}");
            _out.WriteLine($"mid-reply: B killed: {b.Process.HasExited}; the stream ended: {streamed[^Math.Min(streamed.Length, 300)..]}");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("local", Prompt));
            await Until(async () => await a.State("x") == "waiting", "x waiting after the mid-reply kill");
            b.Dispose();
            b = StartNode(exe, bPort, nodePort);
            await Until(async () => await a.State("x") == "loaded", "x back after B restarted (mid-reply kill)");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));

            // Mid-prefill: a long prompt (about 1,800 tokens) is being read when B goes.
            string longPrompt = string.Join(" ", Enumerable.Repeat("the quick brown fox jumps over the lazy dog", 46));
            var prefill = a.Chat("x", longPrompt, 4);
            await Task.Delay(30);
            b.Kill();
            var (prefillStatus, prefillText) = await prefill;
            _out.WriteLine($"mid-prefill: {prefillStatus}: {prefillText[..Math.Min(300, prefillText.Length)]}");
            Assert.True(prefillStatus is HttpStatusCode.OK or HttpStatusCode.ServiceUnavailable, $"mid-prefill: {prefillStatus} {prefillText}");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("local", Prompt));
            await Until(async () => await a.State("x") == "waiting", "x waiting after the mid-prefill kill");
            b.Dispose();
            b = StartNode(exe, bPort, nodePort);
            await Until(async () => await a.State("x") == "loaded", "x back after B restarted (mid-prefill kill)");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));

            // During a join's shard load: B's load is held open (the test hook) and B is killed while it is, so the
            // kill lands mid-load whatever the model's size; A's join is still waiting for B's answer.
            b.Kill();
            await Until(async () => await a.State("x") == "waiting", "x waiting before the join kill");
            b.Dispose();
            b = StartNode(exe, bPort, nodePort, loadDelayMs: 60_000);
            await Until(() => Task.FromResult(b.Log.Contains(HeldMark) || b.Process.HasExited), "B's shard loaded and held", 120);
            Assert.False(b.Process.HasExited, b.Log);
            Assert.Equal("forming", await a.ClusterState("x"));   // the join has not been answered
            b.Kill();
            _out.WriteLine($"join kill: B's log ended:\n{b.Log[^Math.Min(b.Log.Length, 400)..]}");
            Assert.False(a.Process.HasExited);
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("local", Prompt));
            await Until(async () => await a.ClusterState("x") == "waiting" && await a.State("x") == "waiting", "x waiting after the mid-load kill");
            b.Dispose();
            b = StartNode(exe, bPort, nodePort);
            await Until(async () => await a.State("x") == "loaded", "x back after B restarted (join kill)");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));

            // Ten more cycles: no growth in device memory or threads, no crash.
            var used = new List<long>();
            var threads = new List<int>();
            for (int cycle = 0; cycle < 10; cycle++)
            {
                b.Kill();
                await Until(async () => await a.State("x") == "waiting", $"cycle {cycle}: waiting");
                Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("local", Prompt));
                b.Dispose();
                b = StartNode(exe, bPort, nodePort);
                await Until(async () => await a.State("x") == "loaded", $"cycle {cycle}: back");
                Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));
                await Task.Delay(500);
                used.Add(UsedMiB());
                threads.Add(Threads(a));
                _out.WriteLine($"cycle {cycle}: device {used[^1]} MiB used (card), A {threads[^1]} threads");
            }
            Assert.False(a.Process.HasExited);
            Assert.True(used[^1] - used[0] < 256, $"device memory grew: {string.Join(", ", used)} MiB");
            Assert.True(threads[^1] - threads[0] < 12, $"A's threads grew: {string.Join(", ", threads)}");
        }
        finally
        {
            _out.WriteLine($"--- A ---\n{a.Log[^Math.Min(a.Log.Length, 4000)..]}");
            a.Dispose();
            b.Dispose();
        }
    }

    [Fact]
    public async Task A_Coordinator_Killed_And_Restarted_From_Its_State_File_Or_Config_Comes_Back_And_The_Node_Leaks_No_Shard()
    {
        if (!Ready(out string exe))
        {
            return;
        }
        using var dir = new TempDir();
        int aPort = ClusterOperationsTests.FreePort(), bPort = ClusterOperationsTests.FreePort(), nodePort = ClusterOperationsTests.FreePort();
        string state = Path.Combine(dir.Path, "a.state.json");
        File.WriteAllText(state, "{ this is not a state file");
        var b = StartNode(exe, bPort, nodePort);
        ServerProcess? a = null;
        try
        {
            await b.WaitHealthy();
            await Task.Delay(1000);
            long idle = UsedMiB();

            // A corrupt state file is reported and ignored: the server starts.
            a = ServerProcess.Start(exe, "A", aPort, ["--state", state, "--model", $"local={_c.Lm}"], _out);
            await a.WaitHealthy();
            Assert.Contains("cannot be read", a.Log);
            Assert.True(File.Exists(state + ".unreadable"));

            // A distributed model added at run time, loaded.
            string body = JsonSerializer.Serialize(new
            {
                path = _c.Lm, load = true, cluster = new { nodes = new[] { $"127.0.0.1:{nodePort}" }, capacity = "1GiB", context = 2048 },
            });
            Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/x", body)).Status);
            var (_, expected) = await a.Chat("local", Prompt);
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));
            await Task.Delay(500);
            long formed = UsedMiB();
            var member = Assert.Single((await b.Get("/v1/cluster"))["memberships"]!.AsArray())!;

            // Killed and restarted at once: x comes back from the state file; B holds one membership, a new one.
            for (int round = 0; round < 2; round++)
            {
                a.Kill();
                var clock = Stopwatch.StartNew();
                a.Dispose();
                a = ServerProcess.Start(exe, "A", aPort, ["--state", state, "--model", $"local={_c.Lm}"], _out);
                await a.WaitHealthy();
                await Until(async () => await a.State("x") == "loaded", $"round {round}: x back from the state file");
                _out.WriteLine($"round {round}: A killed to x formed again: {clock.Elapsed.TotalSeconds:F1} s");
                Assert.True(clock.Elapsed < TimeSpan.FromSeconds(55), "the restarted coordinator waited out the node's 60 s timeout");
                Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));
                var now = Assert.Single((await b.Get("/v1/cluster"))["memberships"]!.AsArray())!;
                Assert.NotEqual(member["id"]!.GetValue<string>(), now["id"]!.GetValue<string>());
                member = now;
                await Task.Delay(500);
                long used = UsedMiB();
                _out.WriteLine($"round {round}: device {idle} MiB idle, {formed} MiB formed before, {used} MiB formed again (card)");
                Assert.True(Math.Abs(used - formed) < 256, $"device memory {formed} MiB formed before, {used} MiB after the restart: a shard leaked?");
            }

            // Killed for good: B frees its shard (the card goes back to idle, A's own engines gone too).
            a.Kill();
            await Until(async () => (await b.Get("/v1/cluster"))["memberships"]!.AsArray().Count == 0, "B's membership released after A was killed");
            await Task.Delay(1000);
            long after = UsedMiB();
            _out.WriteLine($"A gone: device {after} MiB used, {idle} MiB before anything formed");
            Assert.True(after - idle < 256, $"device memory {idle} MiB before, {after} MiB after A went: a shard leaked on B?");

            // Unloaded, then restarted: no longer wanted, across the restart.
            a.Dispose();
            a = ServerProcess.Start(exe, "A", aPort, ["--state", state, "--model", $"local={_c.Lm}"], _out);
            await a.WaitHealthy();
            await Until(async () => await a.State("x") == "loaded", "x back before the unload");
            Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/x/unload")).Status);
            Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/y", JsonSerializer.Serialize(new { path = _c.Lm }))).Status);
            Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Delete, "/v1/models/y")).Status);
            a.Kill();
            a.Dispose();
            a = ServerProcess.Start(exe, "A", aPort, ["--state", state, "--model", $"local={_c.Lm}"], _out);
            await a.WaitHealthy();
            await Task.Delay(3000);
            Assert.Equal("unloaded", await a.State("x"));
            Assert.Null(await a.State("y"));
            Assert.Empty((await b.Get("/v1/cluster"))["memberships"]!.AsArray());

            // From --config instead of a state file.
            a.Kill();
            a.Dispose();
            a = ServerProcess.Start(exe, "A", aPort, ["--config", Config(dir.Path, nodePort)], _out);
            await a.WaitHealthy();
            await Until(async () => await a.State("x") == "loaded", "x formed from --config");
            a.Kill();
            a.Dispose();
            a = ServerProcess.Start(exe, "A", aPort, ["--config", Config(dir.Path, nodePort)], _out);
            await a.WaitHealthy();
            await Until(async () => await a.State("x") == "loaded", "x formed again from --config after a kill");
            Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));
            Assert.Single((await b.Get("/v1/cluster"))["memberships"]!.AsArray());
            Assert.False(b.Process.HasExited);
        }
        finally
        {
            if (a is not null)
            {
                _out.WriteLine($"--- A ---\n{a.Log[^Math.Min(a.Log.Length, 3000)..]}");
                a.Dispose();
            }
            _out.WriteLine($"--- B ---\n{b.Log[^Math.Min(b.Log.Length, 3000)..]}");
            b.Dispose();
        }
    }

    /// <summary>A real model whose shard is large enough to see on the device (skipped where it is not).</summary>
    private const string VisibleModel = @"D:\Dev\AMQL\containers\qwen3.5-0.8b";

    [Fact]
    public async Task A_Join_Whose_Coordinator_Dies_Mid_Load_Frees_What_It_Loaded()
    {
        if (!Ready(out string exe) || !File.Exists(Path.Combine(VisibleModel, "index.json")))
        {
            return;
        }
        using var dir = new TempDir();
        int aPort = ClusterOperationsTests.FreePort(), bPort = ClusterOperationsTests.FreePort(), nodePort = ClusterOperationsTests.FreePort();
        var b = StartNode(exe, bPort, nodePort, loadDelayMs: 45_000);
        ServerProcess? a = null;
        try
        {
            await b.WaitHealthy();
            await Task.Delay(1000);
            long idle = UsedMiB();
            string config = Path.Combine(dir.Path, "a.json");
            File.WriteAllText(config, JsonSerializer.Serialize(new
            {
                models = new object[]
                {
                    new { id = "x", path = VisibleModel, cluster = new { nodes = new[] { $"127.0.0.1:{nodePort}" }, capacity = "1GiB", context = 2048 } },
                },
            }));
            // Not waited healthy: A forms its distributed models before it answers, and that waits on B's held join.
            a = ServerProcess.Start(exe, "A", aPort, ["--config", config], _out);
            await Until(() => Task.FromResult(b.Log.Contains(HeldMark) || b.Process.HasExited || a.Process.HasExited), "B's shard loaded and held", 180);
            Assert.False(a.Process.HasExited, a.Log);
            Assert.False(b.Process.HasExited, b.Log);
            long held = UsedMiB();
            var member = Assert.Single((await b.Get("/v1/cluster"))["memberships"]!.AsArray())!;
            long bytes = member["bytes_held"]!.GetValue<long>();
            _out.WriteLine($"device {idle} MiB with B idle, {held} MiB with A up and B's shard ({bytes >> 20} MiB planned) loaded and held");
            Assert.True(held - idle > (bytes >> 20) / 2, "the shard is not on the device while the load is held");

            // The coordinator dies while the node's load is held: the node finds it at its answer and frees the shard.
            a.Kill();
            await Until(async () => (await b.Get("/v1/cluster"))["memberships"]!.AsArray().Count == 0, "B's membership gone after A died mid-load", 90);
            await Task.Delay(1000);
            long after = UsedMiB();
            _out.WriteLine($"A killed mid-load: device {after} MiB (B idle was {idle} MiB)");
            Assert.True(after - idle < 256, $"device memory {idle} MiB before, {after} MiB after the coordinator died mid-load: B kept its shard?");
            Assert.False(b.Process.HasExited);
            Assert.Contains("left cluster", b.Log);
        }
        finally
        {
            if (a is not null)
            {
                _out.WriteLine($"--- A ---\n{a.Log[^Math.Min(a.Log.Length, 2000)..]}");
                a.Dispose();
            }
            _out.WriteLine($"--- B ---\n{b.Log[^Math.Min(b.Log.Length, 3000)..]}");
            b.Dispose();
        }
    }

    [Fact]
    public async Task Both_Restarted_In_Either_Order_Form_Again()
    {
        if (!Ready(out string exe))
        {
            return;
        }
        using var dir = new TempDir();
        int aPort = ClusterOperationsTests.FreePort(), bPort = ClusterOperationsTests.FreePort(), nodePort = ClusterOperationsTests.FreePort();
        string config = Config(dir.Path, nodePort);
        ServerProcess? a = null, b = null;
        try
        {
            string? expected = null;
            foreach (bool nodeFirst in new[] { true, false, true })
            {
                if (nodeFirst)
                {
                    b = StartNode(exe, bPort, nodePort);
                    await b.WaitHealthy();
                    a = ServerProcess.Start(exe, "A", aPort, ["--config", config], _out);
                    await a.WaitHealthy();
                }
                else
                {
                    a = ServerProcess.Start(exe, "A", aPort, ["--config", config], _out);
                    await a.WaitHealthy();
                    Assert.Equal("waiting", await a.State("x"));
                    Assert.Equal(HttpStatusCode.OK, (await a.Chat("local", Prompt)).Status);
                    b = StartNode(exe, bPort, nodePort);
                    await b.WaitHealthy();
                }
                expected ??= (await a.Chat("local", Prompt)).Text;
                await Until(async () => await a.State("x") == "loaded", $"x formed ({(nodeFirst ? "node" : "coordinator")} first)");
                Assert.Equal((HttpStatusCode.OK, expected), await a.Chat("x", Prompt));
                a.Dispose();
                b.Dispose();
                a = b = null;
            }
        }
        finally
        {
            a?.Dispose();
            b?.Dispose();
        }
    }
}
