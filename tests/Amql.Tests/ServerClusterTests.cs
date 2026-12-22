using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Hf;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// amql-server with the real cluster backend (<see cref="TpClusterBackend"/>): in-process servers on the
/// one GPU, each with its node endpoint on loopback, serving models spread over each other. Chat replies
/// through a cluster equal a local server's; two servers that each coordinate a model the other holds a
/// shard of generate at once without deadlocking on the device lock; keys, leaving, re-forming, removing
/// a distribution. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class ServerClusterTests : IClassFixture<ServerClusterTests.ChatModel>, IDisposable
{
    /// <summary>
    /// A chat model the GPU engine runs (qwen-lm-tiny's heads are too narrow for it): the arch-zoo
    /// qwen3 geometry (softmax attention, four layers) with qwen-lm-tiny's tokenizer and chat template,
    /// its embedding and head widened to that vocabulary with seeded values.
    /// </summary>
    public sealed class ChatModel : IDisposable
    {
        private readonly TempDir _dir = new();

        public string Lm => Path.Combine(_dir.Path, "lm");

        public ChatModel()
        {
            string fixtures = ServerTests.Hosts.Fixtures;
            string source = Path.Combine(fixtures, "arch-zoo", "qwen3"), chat = Path.Combine(fixtures, "qwen-lm-tiny");
            string hf = Path.Combine(_dir.Path, "hf");
            Directory.CreateDirectory(hf);
            foreach (string file in new[] { "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json" })
            {
                File.Copy(Path.Combine(chat, file), Path.Combine(hf, file));
            }
            var config = JsonNode.Parse(File.ReadAllText(Path.Combine(source, "config.json")))!.AsObject();
            int vocab = JsonNode.Parse(File.ReadAllText(Path.Combine(chat, "config.json")))!["vocab_size"]!.GetValue<int>();
            int oldVocab = config["vocab_size"]!.GetValue<int>();
            config["vocab_size"] = vocab;
            config["eos_token_id"] = 349;
            config["bos_token_id"] = null;
            config["max_position_embeddings"] = 4096;
            File.WriteAllText(Path.Combine(hf, "config.json"), config.ToJsonString());

            var random = new Random(7);
            var tensors = new List<Amql.Safetensors.TensorPayload>();
            using (var weights = Amql.Safetensors.SafetensorsFile.Open(Path.Combine(source, "model.safetensors")))
            {
                foreach (string name in weights.TensorNames)
                {
                    var info = weights.GetTensor(name);
                    var bytes = weights.ReadBytes(info);
                    var shape = info.Shape.ToArray();
                    if (shape.Length == 2 && shape[0] == oldVocab && info.Dtype == Amql.Safetensors.Dtype.F32)
                    {
                        // The embedding and the head: the trained rows, then seeded ones for the rest of the vocabulary.
                        var grown = new float[vocab * shape[1]];
                        Buffer.BlockCopy(bytes, 0, grown, 0, bytes.Length);
                        for (long i = bytes.Length / 4; i < grown.Length; i++)
                        {
                            grown[i] = (float)(random.NextDouble() - 0.5) * 0.2f;
                        }
                        bytes = new byte[grown.Length * 4];
                        Buffer.BlockCopy(grown, 0, bytes, 0, bytes.Length);
                        shape[0] = vocab;
                    }
                    tensors.Add(new Amql.Safetensors.TensorPayload { Name = name, Dtype = info.Dtype, Shape = shape, Data = bytes });
                }
            }
            Amql.Safetensors.SafetensorsWriter.Write(Path.Combine(hf, "model.safetensors"), tensors);
            ModelToContainer.Encode(hf, Lm, "chat-tiny-gpu");
        }

        public void Dispose() => _dir.Dispose();
    }

    private readonly ChatModel _c;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public ServerClusterTests(ChatModel c)
    {
        _c = c;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled && TpClusterBackend.EngineAvailable(out _);
    }

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App;
        public required HttpClient Client;
        public required ModelRegistry Registry;
        public required ClusterKeyRing Keys;
        public required IClusterBackend Backend;

        public string Node => Backend.Listening!;

        public async ValueTask DisposeAsync()
        {
            Client.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
            await Backend.DisposeAsync();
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

        public Task<string> Chat(string model, string prompt, int tokens = 16) => Chat(model, [("user", prompt)], tokens);

        public async Task<string> Chat(string model, (string Role, string Content)[] messages, int tokens = 16)
        {
            var (status, body) = await Send(HttpMethod.Post, "/v1/chat/completions", JsonSerializer.Serialize(new
            {
                model, max_tokens = tokens, temperature = 0,
                messages = messages.Select(m => new { role = m.Role, content = m.Content }).ToArray(),
                logprobs = true, top_logprobs = 1, return_tokens_as_token_ids = true,
            }));
            Assert.True(status == HttpStatusCode.OK, $"{model}: {status} {body.ToJsonString()}");
            return TokenIds(body);
        }
    }

    /// <summary>A reply's tokens as "token_id:N,…" (the request asked <c>return_tokens_as_token_ids</c>): the test
    /// model's text is mostly U+FFFD, so replies are compared by their token ids.</summary>
    internal static string TokenIds(JsonObject body)
    {
        var ids = body["choices"]![0]!["logprobs"]!["content"]!.AsArray().Select(t => t!["token"]!.GetValue<string>()).ToList();
        Assert.NotEmpty(ids);
        Assert.All(ids, id => Assert.StartsWith("token_id:", id));
        return string.Join(",", ids);
    }

    private static async Task<Server> Start(string? key, bool listen = true)
    {
        var keys = new ClusterKeyRing();
        if (key is not null)
        {
            keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, key));
        }
        var backend = new TpClusterBackend();
        var registry = new ModelRegistry(new LocalModelLoader(warm: false), backend, keys);
        if (listen)
        {
            await backend.StartNodeAsync(new ClusterNodeOptions(new IPEndPoint(IPAddress.Loopback, 0), keys, null, registry, ModelHost.DeviceGate),
                CancellationToken.None);
        }
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 16));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        return new Server
        {
            App = app, Client = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(5) }, Registry = registry,
            Keys = keys, Backend = backend,
        };
    }

    private string Put(string path, string extra = "") => $$"""{"path": {{JsonSerializer.Serialize(path)}}{{extra}}}""";

    private static string Spread(string node, string extra = "") =>
        $$"""{"nodes": [{{JsonSerializer.Serialize(node)}}], "capacity": "1GiB", "context": 2048{{extra}}}""";

    private static readonly string[] Prompts = ["Hello there", "What is two plus two?", "Name a colour", "Tell me a story"];

    [Fact]
    public async Task Two_Servers_Each_Coordinating_A_Model_The_Other_Holds_A_Shard_Of_Generate_At_Once()
    {
        if (!GpuAvailable())
        {
            return;
        }
        // The replies a local server gives, greedy.
        await using var reference = await Start(null, listen: false);
        await reference.Send(HttpMethod.Put, "/v1/models/ref", Put(_c.Lm));
        var expected = new Dictionary<string, string>();
        foreach (var p in Prompts)
        {
            expected[p] = await reference.Chat("ref", p);
        }

        await using var a = await Start("shared-secret");
        await using var b = await Start("shared-secret");
        // A coordinates x across itself and B; B coordinates y across itself and A; A serves a local model too.
        Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/x", Put(_c.Lm, $$""", "cluster": {{Spread(b.Node)}}"""))).Status);
        Assert.Equal(HttpStatusCode.Created, (await b.Send(HttpMethod.Put, "/v1/models/y", Put(_c.Lm, $$""", "cluster": {{Spread(a.Node)}}"""))).Status);
        Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/local", Put(_c.Lm))).Status);
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/x/load")).Status);
        Assert.Equal(HttpStatusCode.OK, (await b.Send(HttpMethod.Post, "/v1/models/y/load")).Status);

        // Every model at once, several requests each: with a device lock held across a link wait,
        // A's step of x would wait on B's shard while B's step of y waited on A's.
        var runs = new List<Task<(string Model, string Prompt, string Text)>>();
        for (int round = 0; round < 3; round++)
        {
            foreach (var p in Prompts)
            {
                runs.Add(Task.Run(async () => ("x", p, await a.Chat("x", p))));
                runs.Add(Task.Run(async () => ("y", p, await b.Chat("y", p))));
                runs.Add(Task.Run(async () => ("local", p, await a.Chat("local", p))));
            }
        }
        var all = Task.WhenAll(runs);
        Assert.True(await Task.WhenAny(all, Task.Delay(TimeSpan.FromMinutes(3))) == all, "the servers did not finish: a deadlock on the device lock?");
        foreach (var (model, prompt, text) in await all)
        {
            Assert.True(expected[prompt] == text, $"{model}, '{prompt}': '{text}' where a local server says '{expected[prompt]}'");
        }

        // Each reports its cluster, the plan and the other's membership.
        var x = (await a.Send(HttpMethod.Get, "/v1/models/x")).Body;
        Assert.Equal("loaded", x["state"]!.GetValue<string>());
        Assert.False(x["speculation"]!.GetValue<bool>());
        Assert.Contains("images", x["distributed"]!["not_supported"]!.ToJsonString());
        Assert.False(x["images"]!.GetValue<bool>());
        var cluster = (await a.Send(HttpMethod.Get, "/v1/models/x/cluster")).Body;
        Assert.NotNull(cluster["plan"]);
        Assert.Equal(2, cluster["distribution"]!["node_states"]!.AsArray().Count);
        Assert.Contains("node 1", cluster["plan_text"]!.GetValue<string>());
        Assert.All(cluster["distribution"]!["node_states"]!.AsArray(), n => Assert.Equal("ready", n!["state"]!.GetValue<string>()));
        var memberships = (await b.Send(HttpMethod.Get, "/v1/cluster")).Body["memberships"]!.AsArray();
        var member = Assert.Single(memberships)!;
        Assert.Equal("x", member["model"]!.GetValue<string>());
        Assert.Equal("default", member["key"]!.GetValue<string>());
        Assert.True(member["bytes_held"]!.GetValue<long>() > 0);
    }

    private async Task<string> Fingerprint(Server s, string model) =>
        (await s.Send(HttpMethod.Get, $"/v1/models/{model}")).Body["fingerprint"]!.GetValue<string>();

    private async Task<string[]> Replies(Server s, string model, string[] prompts)
    {
        var replies = new string[prompts.Length];
        for (int i = 0; i < prompts.Length; i++)
        {
            replies[i] = await s.Chat(model, prompts[i]);
        }
        return replies;
    }

    /// <summary>
    /// Adapters on a model spread across two servers, held to a local server running the same adapters: a LoRA given
    /// at load (every node's shard built under it), a LoRA put in and taken out while it serves (every node changed
    /// between two passes, in place), and an Entail adapter put in and taken out while it serves (run on the
    /// coordinator). Greedy replies equal the local server's, and the state fingerprint follows the adapters and
    /// comes back to its first value.
    /// </summary>
    [Fact]
    public async Task A_Distributed_Model_Takes_Loras_At_Load_And_While_It_Serves_And_Entail_Adapters_While_It_Serves()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        List<(string, string, long, long)> targets;
        using (var container = Amql.Vindex3.Vindex3Container.Open(_c.Lm))
        using (var store = container.CreateOperandStore())
        {
            var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == Amql.Vindex3.ComponentRole.PrimaryText).Id, store);
            targets = plan.Layers.SelectMany(l => new[] { l.Attention!.QProj, l.Ffn!.Dense!.Down })
                .Select(r => (r.ObjectId, r.TensorName, store.ShapeOf(r.ObjectId, r.TensorName)))
                .Select(t => (t.ObjectId, t.TensorName, t.Item3[0], t.Item3[1])).ToList();
        }
        string lora = AdapterHotSwapTests.WriteLora(Path.Combine(dir.Path, "facts"), targets, 4.0, 5);
        string entail = Path.Combine(dir.Path, "no-repeat");   // rules out a token said three times running
        Amql.Entail.EntailSparseAdapter.Write("state again\nrepeat again over 3 times 1\nforbid repeat 3 when again", _c.Lm, entail);
        string loras = $$""", "loras": [{{JsonSerializer.Serialize(lora)}}]""";
        string[] prompts = [.. Prompts.Take(2), "12+34="];

        // What a local server replies: the model alone, with the LoRA, with the Entail adapter.
        await using var reference = await Start(null, listen: false);
        await reference.Send(HttpMethod.Put, "/v1/models/base", Put(_c.Lm, """, "adapters": [] """));
        await reference.Send(HttpMethod.Put, "/v1/models/lora", Put(_c.Lm, """, "adapters": [] """ + loras));
        await reference.Send(HttpMethod.Put, "/v1/models/no-repeat", Put(_c.Lm, $$""", "adapters": [{{JsonSerializer.Serialize(entail)}}] """));
        var plain = await Replies(reference, "base", prompts);
        var withLora = await Replies(reference, "lora", prompts);
        var withEntail = await Replies(reference, "no-repeat", prompts);
        Assert.NotEqual(plain, withLora);   // the LoRA changes what the model says
        Assert.NotEqual(plain, withEntail);   // and so does the Entail adapter

        await using var a = await Start("shared-secret");
        await using var b = await Start("shared-secret");

        // Given at load: formed under it.
        Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/x",
            Put(_c.Lm, """, "adapters": [] """ + loras + $$""", "cluster": {{Spread(b.Node)}}"""))).Status);
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/x/load")).Status);
        Assert.Equal(withLora, await Replies(a, "x", prompts));
        Assert.Equal(await Fingerprint(reference, "lora"), await Fingerprint(a, "x"));
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/x/unload")).Status);

        // Put in and taken out while it serves.
        Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/y",
            Put(_c.Lm, $$""", "adapters": [], "cluster": {{Spread(b.Node)}}"""))).Status);
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/y/load")).Status);
        string first = await Fingerprint(a, "y");
        Assert.Equal(await Fingerprint(reference, "base"), first);
        Assert.Equal(plain, await Replies(a, "y", prompts));
        var listed = (await a.Send(HttpMethod.Get, "/v1/models/y/adapters")).Body;
        Assert.Null(listed["lora_fixed"]);
        Assert.Null(listed["entail_fixed"]);
        var host = a.Registry.Find("y")!.Host!;

        var (status, body) = await a.Send(HttpMethod.Put, "/v1/models/y/adapters/facts", Put(lora));
        Assert.True(status == HttpStatusCode.Created, body.ToJsonString());
        Assert.Equal("patched", body["changed"]!["weights"]!["mode"]!.GetValue<string>());
        Assert.Same(host, a.Registry.Find("y")!.Host);   // not reloaded
        Assert.Equal(withLora, await Replies(a, "y", prompts));
        Assert.Equal(await Fingerprint(reference, "lora"), await Fingerprint(a, "y"));
        (status, body) = await a.Send(HttpMethod.Delete, "/v1/models/y/adapters/facts");
        Assert.True(status == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal(plain, await Replies(a, "y", prompts));
        Assert.Equal(first, await Fingerprint(a, "y"));

        (status, body) = await a.Send(HttpMethod.Put, "/v1/models/y/adapters/no-repeat", Put(entail));
        Assert.True(status == HttpStatusCode.Created, body.ToJsonString());
        Assert.Equal(withEntail, await Replies(a, "y", prompts));
        Assert.Equal(await Fingerprint(reference, "no-repeat"), await Fingerprint(a, "y"));
        Assert.NotEqual(first, await Fingerprint(a, "y"));
        (status, body) = await a.Send(HttpMethod.Delete, "/v1/models/y/adapters/no-repeat");
        Assert.True(status == HttpStatusCode.OK, body.ToJsonString());
        Assert.Equal(plain, await Replies(a, "y", prompts));
        Assert.Equal(first, await Fingerprint(a, "y"));
        Assert.Same(host, a.Registry.Find("y")!.Host);
    }

    [Fact]
    public async Task Keys_Leaving_And_Removing_A_Distribution()
    {
        if (!GpuAvailable())
        {
            return;
        }
        await using var a = await Start("secret-a");
        await using var b = await Start(null);

        // B has no key: refused, and the model is failed with the reason.
        await a.Send(HttpMethod.Put, "/v1/models/x", Put(_c.Lm, $$""", "cluster": {{Spread(b.Node)}}"""));
        var (status, body) = await a.Send(HttpMethod.Post, "/v1/models/x/load");
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Contains("no cluster key", body["error"]!["message"]!.GetValue<string>());

        // Another key on B: refused too.
        b.Keys.Set(new ClusterKey(ClusterKeyRing.DefaultName, "secret-b"));
        (status, body) = await a.Send(HttpMethod.Post, "/v1/models/x/load");
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Contains("prove", body["error"]!["message"]!.GetValue<string>());

        // A named key on B that A's distribution gives as its own: formed.
        b.Keys.Set(new ClusterKey("lab", "lab-secret"));
        await a.Send(HttpMethod.Put, "/v1/models/x/cluster", Spread(b.Node, """, "key": "lab-secret" """));
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/x/load")).Status);
        string first = await a.Chat("x", Prompts[0]);
        var member = Assert.Single(b.Backend.Memberships);
        Assert.Equal("lab", member.KeyName);

        // B leaves: A's cluster ends, the model goes back to waiting and the retry forms it again (B is still
        // there and holds the key), with no request.
        Assert.Equal(HttpStatusCode.OK, (await b.Send(HttpMethod.Delete, $"/v1/cluster/memberships/{member.Id}")).Status);
        var model = a.Registry.Find("x")!;
        for (int i = 0; i < 600 && !(model.State == ModelState.Loaded && b.Backend.Memberships.Count == 1 && b.Backend.Memberships[0].Id != member.Id); i++)
        {
            await Task.Delay(50);
        }
        var x = (await a.Send(HttpMethod.Get, "/v1/models/x")).Body;
        Assert.Equal("loaded", x["state"]!.GetValue<string>());
        Assert.NotEqual(member.Id, Assert.Single(b.Backend.Memberships).Id);
        Assert.Equal(first, await a.Chat("x", Prompts[0]));
        Assert.Single(b.Backend.Memberships);

        // The distribution removed: B's shard is freed and A serves the model alone.
        Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Delete, "/v1/models/x/cluster")).Status);
        for (int i = 0; i < 200 && b.Backend.Memberships.Count > 0; i++)
        {
            await Task.Delay(50);
        }
        Assert.Empty(b.Backend.Memberships);
        Assert.Equal(first, await a.Chat("x", Prompts[0]));
        Assert.Null((await a.Send(HttpMethod.Get, "/v1/models/x")).Body["distributed"]);
    }

    [Fact]
    public async Task A_Distributed_Model_Pages_A_Conversation_Out_And_Back_And_Replies_As_Without()
    {
        if (!GpuAvailable())
        {
            return;
        }
        var saved = (KvPaging.Defaults, KvPaging.DiskRoot, KvPaging.DiskEnabled);
        using var dir = new TempDir();
        try
        {
            string first = string.Join(" ", Enumerable.Repeat("The quick brown fox jumps over the lazy dog near the river bank.", 20));
            const string second = "Now say that again, but shorter.";

            // The replies without eviction: a local server keeps the conversation in GPU memory.
            await using var reference = await Start(null, listen: false);
            await reference.Send(HttpMethod.Put, "/v1/models/ref", Put(_c.Lm));
            string r1 = await reference.Chat("ref", first);
            string r2 = await reference.Chat("ref", [("user", first), ("assistant", r1), ("user", second)]);

            // Every kept prompt leaves GPU memory at once (a budget of 1 byte) and pages to disk: the record
            // in the model's folder, each node's part in its own folder under the server's KV folder.
            KvPaging.Defaults = KvPaging.Defaults with { GpuBudgetBytes = 1, MinPageTokens = 1 };
            KvPaging.DiskRoot = dir.Path;
            await using var a = await Start("shared-secret");
            await using var b = await Start("shared-secret");
            Assert.Equal(HttpStatusCode.Created, (await a.Send(HttpMethod.Put, "/v1/models/x", Put(_c.Lm, $$""", "cluster": {{Spread(b.Node)}}"""))).Status);
            Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Post, "/v1/models/x/load")).Status);
            var info = (await a.Send(HttpMethod.Get, "/v1/models/x")).Body;
            Assert.True(info["kv_disk"]!.GetValue<bool>());
            Assert.DoesNotContain("paged to disk", info["distributed"]!["not_supported"]!.ToJsonString());

            Assert.Equal(r1, await a.Chat("x", first));
            string records = Path.Combine(dir.Path, "x"), pages = Path.Combine(dir.Path, "_cluster-pages");
            for (int i = 0; i < 200 && Directory.GetFiles(records, "*.kvpage").Length == 0; i++)
            {
                await Task.Delay(25);   // the record is written in the background
            }
            Assert.Single(Directory.GetFiles(records, "*.kvpage"));
            var nodePages = Directory.GetFiles(pages, "*.tppage", SearchOption.AllDirectories);
            Assert.Equal(2, nodePages.Length);   // the coordinator's part and node 1's
            Assert.Equal(2, nodePages.Select(Path.GetDirectoryName).Distinct().Count());

            // The next turn starts with the first: restored from the pages, and the reply is the same.
            Assert.Equal(r2, await a.Chat("x", [("user", first), ("assistant", r1), ("user", second)]));
            var generator = a.Registry.Find("x")!.Host!.Generator!;
            var batch = generator.GetType().GetProperty("Batch", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(generator)!;
            long restored = (long)batch.GetType().GetField("RestoredTokens")!.GetValue(batch)!;
            Assert.True(restored > 0, "the second turn did not restore from disk");

            // The distribution removed: the cluster's pages go with its memberships.
            Assert.Equal(HttpStatusCode.OK, (await a.Send(HttpMethod.Delete, "/v1/models/x/cluster")).Status);
            for (int i = 0; i < 200 && (b.Backend.Memberships.Count > 0 || Directory.GetFiles(pages, "*.tppage", SearchOption.AllDirectories).Length > 0); i++)
            {
                await Task.Delay(50);
            }
            Assert.Empty(Directory.GetFiles(pages, "*.tppage", SearchOption.AllDirectories));
        }
        finally
        {
            (KvPaging.Defaults, KvPaging.DiskRoot, KvPaging.DiskEnabled) = saved;
        }
    }

    [Fact]
    public async Task Room_For_A_Join_Is_Made_By_Unloading_Idle_Models_Or_The_Join_Is_Refused_With_The_Numbers()
    {
        if (!GpuAvailable())
        {
            return;
        }
        var host = new CountingHost(["old", "newer"]);
        Assert.Null(await TpClusterBackend.MakeRoomAsync(host, 1L << 20, CancellationToken.None));
        Assert.Equal(0, host.Asked);
        long free = GpuEngine.DeviceMemory().Free;
        var why = await TpClusterBackend.MakeRoomAsync(host, free + (64L << 30), CancellationToken.None);
        Assert.NotNull(why);
        Assert.Contains("GiB free", why);
        Assert.Contains("after unloading old, newer", why);
        Assert.Equal(3, host.Asked);
    }

    private sealed class CountingHost(string[] idle) : IClusterHost
    {
        public int Asked;

        public Task<string?> UnloadIdleModelAsync(CancellationToken cancel) =>
            Task.FromResult<string?>(Asked++ < idle.Length ? idle[Asked - 1] : null);
    }
}
