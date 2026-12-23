using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference.DynamicAdapters;
using Amql.Server;

namespace Amql.Tests;

// A prefix purged (DELETE …/dynamic-adapters/{prefix}?purge=true) and a version no longer served freed from the device.
public sealed partial class DynamicAdapterServerTests
{
    private static Task<(HttpStatusCode Code, JsonObject Body)> Purge(Served s, string prefix, bool local = false) =>
        Send(s, HttpMethod.Delete, $"/v1/models/on/dynamic-adapters/{prefix}?purge=true" + (local ? "&peers=none" : ""));

    private static JsonObject? PrefixOf(JsonObject status, string hash) =>
        status["prefixes"]!.AsArray().FirstOrDefault(p => p!["hash"]!.GetValue<string>() == hash)?.AsObject();

    private static int OnDevice(JsonObject status) => status["stats"]!["loaded_loras"]!.GetValue<int>();

    private static List<string> FilesOf(string root, string hash) =>
        Directory.Exists(root)
            ? Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories).Select(f => Path.GetRelativePath(root, f))
                .Where(f => f.Contains(hash, StringComparison.Ordinal)).ToList()
            : [];

    // Nothing of the prefix in the status (but its purge mark) or under the store's root, and no dynamic LoRA on the device.
    private async Task Gone(Served s, string root, string hash)
    {
        var status = await Status(s, "on");
        Assert.Null(PrefixOf(status, hash));
        Assert.Contains(status["purged"]!.AsArray(), p => p!["hash"]!.GetValue<string>() == hash);
        Assert.Equal(0, OnDevice(status));
        Assert.Empty(FilesOf(root, hash));
        Assert.DoesNotContain(s.Registry.Find("on")!.Host!.Generator!.Batch?.Engine.Loras ?? [], l => l.Name.Contains(hash, StringComparison.Ordinal));
    }

    [Fact]
    public async Task A_purge_removes_a_prefix_here_and_on_every_peer_and_a_peers_older_copy_does_not_come_back()
    {
        bool gpu = Gpu() && SeamBuilt();
        string lm = Engine();
        var disk = new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On, Control = 0 };
        // The peer keeps its candidates in memory, the head on disk: a purge is the same in both.
        await using var peer = await Start(InMemory(DynamicAdapterMode.On, 1), Path.Combine(_dir.Path, "peer"), null, lm, ("on", null));
        await using var head = await Start(disk, Path.Combine(_dir.Path, "head"), [peer.Http.BaseAddress!.ToString().TrimEnd('/')], lm, ("on", null));
        // A server the head does not know of (as one that was down during the purge), whose own peer is the head.
        await using var late = await Start(disk, Path.Combine(_dir.Path, "late"), [head.Http.BaseAddress!.ToString().TrimEnd('/')], lm, ("on", null));
        string headRoot = DynamicAdapterHost.RootFor(head.Settings, "on", Engine());
        string peerRoot = DynamicAdapterHost.RootFor(peer.Settings, "on", Engine());
        string lateRoot = DynamicAdapterHost.RootFor(late.Settings, "on", Engine());
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        var tokenizer = head.Registry.Find("on")!.Host!.Generator!.Tokenizer;
        var headDynamic = head.Registry.Find("on")!.Host!.DynamicAdapters(head.Settings)!;
        var peerDynamic = peer.Registry.Find("on")!.Host!.DynamicAdapters(peer.Settings)!;
        Seed(headDynamic, prefix, tokenizer);
        for (int i = 0; i < 3; i++)
        {
            Assert.True(peerDynamic.Store.Sighted(prefix));
            Assert.True(peerDynamic.Store.Record(prefix, WeatherCall(prefix, tokenizer, i)));
        }
        peerDynamic.Store.FlushCounts();
        var mine = Ask("on", Tools(), user: "Weather please 99");
        int full = gpu ? PromptTokens(await Chat(head, mine)) : 0;

        // Two versions, the second active, on the head and its peer; and the late server's own copy, made before the purge.
        Ready(headRoot, prefix);
        var (code, body) = await Send(head, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate");
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        Ready(headRoot, prefix, scale: 30);
        (code, body) = await Send(head, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate", new JsonObject { ["version"] = "v0002" });
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal("previous", Version(await Status(peer, "on"), prefix.Hash, "v0001")!["state"]!.GetValue<string>());
        Activate(lateRoot, prefix);
        using (await late.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
        }
        if (gpu)
        {
            Assert.Equal("v0002", (await Chat(head, mine))["dynamic_adapter"]!["version"]!.GetValue<string>());
            Assert.Equal("v0002", (await Chat(peer, mine))["dynamic_adapter"]!["version"]!.GetValue<string>());
            Assert.Equal(1, OnDevice(await Status(head, "on")));
        }
        Assert.NotEmpty(FilesOf(headRoot, prefix.Hash));
        Assert.NotEmpty(FilesOf(peerRoot, prefix.Hash));

        // Purged on the head alone (?peers=none): everything of it goes there; the peer, as if it were down, keeps it.
        await Task.Delay(20);
        (code, body) = await Purge(head, prefix.Hash, local: true);
        _out.WriteLine(body.ToJsonString());
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        var changed = body["changed"]!;
        Assert.True(changed["existed"]!.GetValue<bool>());
        Assert.Equal(2, changed["versions_removed"]!.GetValue<int>());
        Assert.True(changed["was_active"]!.GetValue<bool>());
        Assert.True(changed["candidates_deleted"]!.GetValue<bool>());
        Assert.Equal(0, changed["unloading"]!.GetValue<int>());
        Assert.False(body.ContainsKey("peers"));
        await Gone(head, headRoot, prefix.Hash);
        Assert.Empty(DynamicAdapterStore.ReadFrom(headRoot, prefix.Hash));
        Assert.NotNull(PrefixOf(await Status(peer, "on"), prefix.Hash));

        // The late server's sync sends its older copy: the head refuses it, and stays clear of the prefix.
        (code, body) = await Send(late, HttpMethod.Post, "/v1/models/on/dynamic-adapters/sync");
        _out.WriteLine(body.ToJsonString());
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        var fromLate = body["peers"]!.AsArray().Single(p => p!["model"] is not null)!;
        Assert.Equal("unchanged", fromLate["state"]!.GetValue<string>());
        Assert.Contains("refused", fromLate["detail"]!.GetValue<string>());
        var headStatus = await Status(head, "on");
        Assert.Null(PrefixOf(headStatus, prefix.Hash));

        // The head's sync purges it on the peer that missed the purge.
        (code, body) = await Send(head, HttpMethod.Post, "/v1/models/on/dynamic-adapters/sync");
        _out.WriteLine(body.ToJsonString());
        var synced = body["peers"]!.AsArray().Single(p => p!["model"] is not null)!;
        Assert.Equal("changed", synced["state"]!.GetValue<string>());
        Assert.Contains("1 purged", synced["detail"]!.GetValue<string>());
        await Gone(peer, peerRoot, prefix.Hash);
        Assert.Null(peerDynamic.Store.Counts(prefix.Hash));

        // Purged again, here and on the peer: neither holds anything of it.
        (code, body) = await Purge(head, prefix.Hash);
        Assert.Equal(HttpStatusCode.NotFound, code);
        Assert.Equal("dynamic_adapter_not_found", body["error"]!["code"]!.GetValue<string>());
        if (gpu)
        {
            // Served unadapted from now on, with its full prompt, on both.
            var after = await Chat(head, mine);
            Assert.Null(after["dynamic_adapter"]);
            Assert.Equal(full, PromptTokens(after));
            Assert.Null((await Chat(peer, mine))["dynamic_adapter"]);
        }

        // A version baked after the purge takes the next number and goes to the peer, which takes it; purged with the
        // peers this time, both lose it.
        Ready(headRoot, prefix);
        headDynamic.Store.Refresh();
        Assert.Equal("v0003", Assert.Single(headDynamic.Store.Versions(prefix.Hash)).Version);
        (code, body) = await Send(head, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate");
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal("changed", body["peers"]!.AsArray().Single(p => p!["model"] is not null)!["state"]!.GetValue<string>());
        Assert.Equal("active", Version(await Status(peer, "on"), prefix.Hash, "v0003")!["state"]!.GetValue<string>());
        // The late server's older copy is still refused, now that the head has a newer version.
        (code, body) = await Send(late, HttpMethod.Post, "/v1/models/on/dynamic-adapters/sync");
        Assert.Contains("refused", body["peers"]!.AsArray().Single(p => p!["model"] is not null)!["detail"]!.GetValue<string>());
        Assert.Null(Version(await Status(head, "on"), prefix.Hash, "v0001"));
        (code, body) = await Purge(head, prefix.Hash);
        _out.WriteLine(body.ToJsonString());
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal("changed", body["peers"]!.AsArray().Single(p => p!["model"] is not null)!["state"]!.GetValue<string>());
        await Gone(head, headRoot, prefix.Hash);
        await Gone(peer, peerRoot, prefix.Hash);

        // The command line's delete: a purge of what nothing holds is not an error; a plain delete of it is.
        var said = new StringWriter();
        Assert.Equal(0, DynamicBakeClient.Delete(head.Http, "on", prefix.Hash, purge: true, candidates: false, local: false, said));
        Assert.Contains("nothing of it was held here or on the peers", said.ToString());
        Assert.ThrowsAny<Exception>(() => DynamicBakeClient.Delete(head.Http, "on", prefix.Hash, purge: false, candidates: false, local: true, said));
        Ready(headRoot, prefix);
        said = new StringWriter();
        Assert.Equal(0, DynamicBakeClient.Delete(head.Http, "on", prefix.Hash, purge: true, candidates: false, local: true, said));
        _out.WriteLine(said.ToString());
        Assert.Contains($"prefix {prefix.Hash}: purged (1 version(s) removed", said.ToString());
        await Gone(head, headRoot, prefix.Hash);

        using var bad = await head.Http.DeleteAsync("/v1/models/on/dynamic-adapters/not..a..hash?purge=true");
        Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
    }

    [Fact]
    public async Task A_version_no_longer_served_leaves_the_device_once_no_request_runs_it()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On, Control = 0 }, ("on", null));
        var host = s.Registry.Find("on")!.Host!;
        var engine = host.Generator!.Batch!.Engine;
        var dynamic = host.DynamicAdapters(s.Settings)!;
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        int full = PromptTokens(await Chat(s, Ask("on", Tools())));
        Activate(Root("on"), prefix);
        using (await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
        }
        Assert.Equal(1, OnDevice(await Status(s, "on")));
        Assert.Single(engine.Loras);

        // An adapted reply leaves a kept sequence that ran the LoRA; deactivated, the LoRA leaves the device all the same.
        var adapted = await Chat(s, Ask("on", Tools()));
        Assert.NotNull(adapted["dynamic_adapter"]);
        var (code, body) = await Send(s, HttpMethod.Delete, $"/v1/models/on/dynamic-adapters/{prefix.Hash}");
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal(0, OnDevice(body));
        Assert.Empty(engine.Loras);
        Assert.Equal("previous", Version(body, prefix.Hash, "v0001")!["state"]!.GetValue<string>());   // a deactivate keeps the files
        var unadapted = await Chat(s, Ask("on", Tools()));
        Assert.Null(unadapted["dynamic_adapter"]);
        Assert.Equal(full, PromptTokens(unadapted));

        // Activated again: loaded again, and served as before.
        (code, body) = await Send(s, HttpMethod.Post, $"/v1/models/on/dynamic-adapters/{prefix.Hash}/activate", new JsonObject { ["version"] = "v0001" });
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal(1, OnDevice(body));
        var again = await Chat(s, Ask("on", Tools()));
        Assert.Equal(Reply(adapted), Reply(again));

        // A request planned on the version is in flight when the prefix is purged: the LoRA stays for it, and a request
        // planned after the purge is served without it.
        var turn = dynamic.Plan([new ChatMessage("system", SystemPrompt), new ChatMessage("user", "Weather?")],
            Tools().Select(t => JsonSerializer.SerializeToElement(t)).ToList(), false, new Dictionary<string, JsonElement>(), 0);
        Assert.True(turn.Adapted);
        // And a real one, streamed and long, running on the device as the purge comes.
        var streamed = Ask("on", Tools(), user: "Weather in Paris, then Leeds, then Oslo?", maxTokens: 256, temperature: 1.0);
        streamed["stream"] = true;
        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions") { Content = new StringContent(streamed.ToJsonString(), Encoding.UTF8, "application/json") };
        using var response = await s.Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var reader = new StreamReader(await response.Content.ReadAsStreamAsync());
        // Once it has generated, the batch is held between two iterations (a guest's turn that waits), so the reply is
        // mid-generation for as long as the purge takes.
        string? line;
        while ((line = await reader.ReadLineAsync()) is not null && !(line.Contains("\"content\":\"", StringComparison.Ordinal) && !line.Contains("\"content\":\"\"", StringComparison.Ordinal)) && !line.Contains("tool_calls", StringComparison.Ordinal))
        {
        }
        Assert.NotNull(line);
        using var hold = new SemaphoreSlim(0);
        using var held = new SemaphoreSlim(0);
        var guest = Task.Run(() => host.Generator!.Batch!.GuestTurn(() =>
        {
            held.Release();
            hold.Wait();
        }));
        await held.WaitAsync();

        (code, body) = await Purge(s, prefix.Hash);
        _out.WriteLine(body.ToJsonString());
        hold.Release();
        await guest;
        Assert.True(code == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal(2, body["changed"]!["unloading"]!.GetValue<int>());   // the planned turn and the streamed reply
        Assert.Equal(1, OnDevice(body));
        Assert.True(body["stats"]!["unloading_loras"]!.GetValue<int>() == 1);
        Assert.Null(PrefixOf(body, prefix.Hash));
        Assert.Empty(FilesOf(Root("on"), prefix.Hash));
        var planned = await Chat(s, Ask("on", Tools()));
        Assert.Null(planned["dynamic_adapter"]);
        Assert.Equal(full, PromptTokens(planned));

        // The streamed reply ends as it would have; once it and the planned turn have, the LoRA leaves the device.
        string rest = await reader.ReadToEndAsync();
        Assert.Contains("[DONE]", rest);
        Assert.DoesNotContain("\"error\"", rest);
        Assert.Single(engine.Loras);
        turn.Dispose();
        turn.Dispose();   // once only
        var until = DateTime.UtcNow + TimeSpan.FromSeconds(20);
        while (OnDevice(await Status(s, "on")) > 0 && DateTime.UtcNow < until)
        {
            await Task.Delay(100);
        }
        var status = await Status(s, "on");
        Assert.Equal(0, OnDevice(status));
        Assert.Equal(0, status["stats"]!["unloading_loras"]!.GetValue<int>());
        Assert.Empty(engine.Loras);
        Assert.Null((await Chat(s, Ask("on", Tools())))["dynamic_adapter"]);
    }

    [Fact]
    public async Task A_purge_cancels_a_bake_of_its_prefix_first_and_nothing_of_the_bake_is_left()
    {
        if (!Gpu())
        {
            return;
        }
        Assert.True(SeamBuilt(), "amql_cuda.dll has no amqe_lora_add: rebuild native/amql_cuda");
        await using var s = await Start(new DynamicAdapterSettings { Candidates = DynamicCandidateStorage.Disk, CollectAfter = 1, Mode = DynamicAdapterMode.On, Control = 0 }, ("on", null));
        var host = s.Registry.Find("on")!.Host!;
        var engine = host.Generator!.Batch!.Engine;
        var prefix = ScenarioHash.Prefix(SystemPrompt, Tools());
        Activate(Root("on"), prefix, tools: ["add"]);
        using (await s.Http.PostAsync("/v1/models/on/dynamic-adapters/refresh", null))
        {
        }
        Seed(host.DynamicAdapters(s.Settings)!, prefix, host.Generator.Tokenizer);
        var (code, started) = await Send(s, HttpMethod.Post, BakeRoute, new JsonObject { ["prefix"] = prefix.Hash, ["steps"] = 100_000, ["eval_every"] = 100_000 });
        Assert.True(code == HttpStatusCode.Accepted, started.ToJsonString());
        var deadline = DateTime.UtcNow.AddMinutes(2);
        JsonObject job;
        while ((job = await Job(s))["step"]!.GetValue<int>() < 2 && Running(job) && DateTime.UtcNow < deadline)
        {
            await Task.Delay(50);
        }
        Assert.True(Running(job), job.ToJsonString());

        var (purged, body) = await Purge(s, prefix.Hash);
        _out.WriteLine(body["changed"]!.ToJsonString());
        Assert.True(purged == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal(started["id"]!.GetValue<string>(), body["changed"]!["bake_cancelled"]!.GetValue<string>());
        Assert.Equal("cancelled", (await Job(s))["state"]!.GetValue<string>());
        // The version the bake was training (rejected as it stopped) went with the rest, and no LoRA is left beside the weights.
        Assert.Equal(2, body["changed"]!["versions_removed"]!.GetValue<int>());
        Assert.Empty(engine.Loras);
        await Gone(s, Root("on"), prefix.Hash);
        Assert.Null((await Chat(s, Ask("on", Tools())))["dynamic_adapter"]);
    }
}
