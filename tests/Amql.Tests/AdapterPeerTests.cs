using System.IO.Compression;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Adapters on every peer (docs/server.md, "Adapters on every peer"): a change on one server is repeated on
/// the peer models of the same container, ?peers=none changes only the head, an unreachable peer is reported
/// and the head's change stands, a peer does not propagate again, and sync adds, removes and replaces. The
/// peer list's parsing, the container field and the client itself (through a fake HTTP handler) run on the
/// CPU; the two-server tests need the batch scheduler (a live adapter change is refused without it) and run
/// on the GPU with the engine fixture, skipped without one, as AdapterHotSwapTests' route tests do.
/// </summary>
public sealed class AdapterPeerTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    // ── the peer list ─────────────────────────────────────────────────

    [Fact]
    public void Peers_parse_from_a_comma_list_and_the_config_file()
    {
        Assert.Equal(new[] { "http://a:8010", "http://b:8010" }, AdapterPeers.ParseList("http://a:8010, http://b:8010/"));
        Assert.Empty(AdapterPeers.ParseList(null));
        Assert.Empty(AdapterPeers.ParseList(" , "));
        Assert.Throws<ArgumentException>(() => AdapterPeers.ParseList("a:8010"));
        Assert.Throws<ArgumentException>(() => AdapterPeers.ParseList("http://a:8010,not-a-url"));

        string lm = Tiny();
        string file = Path.Combine(_dir.Path, "models.json");
        File.WriteAllText(file, $$"""
            {"peers": ["http://a:8010", "http://b:8010/"], "models": [{"id": "m", "path": "{{lm.Replace('\\', '/')}}"}]}
            """);
        var models = ServerConfig.Read(file, out var peers);
        Assert.Single(models);
        Assert.Equal(new[] { "http://a:8010", "http://b:8010" }, peers);

        File.WriteAllText(file, """{"peers": ["a:8010"], "models": []}""");
        Assert.Throws<InvalidDataException>(() => ServerConfig.Read(file, out _));
    }

    [Fact]
    public void An_update_takes_the_peers_as_its_nodes_when_the_body_gives_none()
    {
        var req = UpdateRequest.Parse(JsonDocument.Parse("{}").RootElement, null, ["http://a:8010"]);
        Assert.Equal(new[] { "http://a:8010" }, req.Nodes);
        var given = UpdateRequest.Parse(JsonDocument.Parse("""{"nodes": ["http://c:8010"]}""").RootElement, null, ["http://a:8010"]);
        Assert.Equal(new[] { "http://c:8010" }, given.Nodes);
        var none = UpdateRequest.Parse(JsonDocument.Parse("{}").RootElement, null);
        Assert.Empty(none.Nodes);
    }

    // ── the container field, on the CPU ───────────────────────────────

    [Fact]
    public async Task Container_is_reported_for_a_loaded_and_an_unloaded_model()
    {
        string lm = Tiny();
        await using var s = await Start("tiny", lm);
        string identity = TpIdentity.Of(lm);
        Assert.NotEqual("none/none", identity);

        var loaded = await Model(s, "tiny");
        Assert.Equal(identity, (string?)loaded["container"]);

        // Another id over the same container: the same identity; an unloaded one is read from its path.
        using var put = await s.Http.PutAsync("/v1/models/tiny2", Json(new JsonObject { ["path"] = lm, ["adapters"] = new JsonArray() }));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        var unloaded = await Model(s, "tiny2");
        Assert.Equal("unloaded", (string?)unloaded["state"]);
        Assert.Equal(identity, (string?)unloaded["container"]);

        // A path that cannot be read: null, never a failure of the listing.
        using var gone = await s.Http.PutAsync("/v1/models/gone", Json(new JsonObject { ["path"] = Path.Combine(_dir.Path, "not-there") }));
        Assert.True(gone.IsSuccessStatusCode, await gone.Content.ReadAsStringAsync());
        Assert.Null((string?)(await Model(s, "gone"))["container"]);

        var list = JsonNode.Parse(await s.Http.GetStringAsync("/v1/models"))!["data"]!.AsArray();
        Assert.All(list, m => Assert.True(m!.AsObject().ContainsKey("container")));
    }

    [Fact]
    public async Task A_failed_change_does_not_reach_the_peers()
    {
        string lm = Tiny();
        var recorder = new FakePeer();
        await using var s = await Start("tiny", lm, peers: ["http://peer:8010"], handler: () => recorder);
        using var put = await s.Http.PutAsync("/v1/models/tiny/adapters/facts",
            Json(new JsonObject { ["path"] = Path.Combine(_dir.Path, "not-there") }));
        Assert.Equal(HttpStatusCode.BadRequest, put.StatusCode);
        Assert.False(JsonNode.Parse(await put.Content.ReadAsStringAsync())!.AsObject().ContainsKey("peers"));
        using var del = await s.Http.DeleteAsync("/v1/models/tiny/adapters/nothing");
        Assert.Equal(HttpStatusCode.NotFound, del.StatusCode);
        Assert.Empty(recorder.Calls);

        // A peers value other than none is refused before anything changes.
        using var bad = await s.Http.DeleteAsync("/v1/models/tiny/adapters/nothing?peers=some");
        Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
        Assert.Contains("peers is none", await bad.Content.ReadAsStringAsync());
        Assert.Empty(recorder.Calls);
    }

    // ── the client through a fake peer, on the CPU ────────────────────

    [Fact]
    public async Task A_put_sends_the_folder_as_a_zip_with_peers_none_and_the_callers_when()
    {
        string lm = Tiny();
        var fake = new FakePeer();
        await using var s = await Start("tiny", lm, peers: ["http://peer:8010"], handler: () => fake, apiKey: "key");
        var host = s.Registry.Find("tiny")!.Host!;
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "facts"), [("o", "w", 3, 4)], 1.0, 5);
        File.WriteAllText(Path.Combine(loraDir, "revision.json"), """{"id":"r-facts"}""");
        fake.Reply = req => req.RequestUri!.AbsolutePath switch
        {
            "/v1/models" => Ok(new JsonObject { ["data"] = new JsonArray(new JsonObject { ["id"] = "m", ["container"] = host.ContainerIdentity }) }),
            "/v1/models/m/adapters" when req.Method == HttpMethod.Get => Ok(new JsonObject { ["entail"] = new JsonArray(), ["lora"] = new JsonArray() }),
            _ => Ok(new JsonObject { ["fingerprint"] = host.Fingerprint }),
        };

        var peers = await AdapterPeers.PutAsync(s.Settings, host, "facts", loraDir, "lora", 0.5, "idle", TimeSpan.FromSeconds(5));
        var entry = Assert.Single(peers)!.AsObject();
        Assert.Equal("http://peer:8010", (string?)entry["address"]);
        Assert.Equal("m", (string?)entry["model"]);
        Assert.Equal("changed", (string?)entry["state"]);
        Assert.Equal(host.Fingerprint, (string?)entry["fingerprint"]);

        var put = fake.Calls.Single(c => c.Method == "PUT");
        Assert.Contains("/v1/models/m/adapters/facts?", put.Url);
        Assert.Contains("peers=none", put.Url);
        Assert.Contains("kind=lora", put.Url);
        Assert.Contains("weight=0.5", put.Url);
        Assert.Contains("when=idle", put.Url);
        Assert.Contains("within_s=5", put.Url);
        Assert.Equal("application/zip", put.ContentType);
        Assert.Equal("Bearer key", put.Auth);
        // The zip carries the folder's files, revision.json and unknown files included.
        using var zip = new ZipArchive(new MemoryStream(put.Body!), ZipArchiveMode.Read);
        Assert.Contains(zip.Entries, e => e.Name == LoraAdapter.ConfigFile);
        Assert.Contains(zip.Entries, e => e.Name == LoraAdapter.TensorsFile);
        Assert.Contains(zip.Entries, e => e.Name == "revision.json");
    }

    [Fact]
    public async Task A_delete_reaches_the_peer_and_a_404_there_is_unchanged()
    {
        string lm = Tiny();
        var fake = new FakePeer();
        await using var s = await Start("tiny", lm, peers: ["http://peer:8010"], handler: () => fake);
        var host = s.Registry.Find("tiny")!.Host!;
        fake.Reply = req => req.RequestUri!.AbsolutePath switch
        {
            "/v1/models" => Ok(new JsonObject { ["data"] = new JsonArray(new JsonObject { ["id"] = "m", ["container"] = host.ContainerIdentity }) }),
            "/v1/models/m/adapters" when req.Method == HttpMethod.Get => Ok(new JsonObject
            {
                ["entail"] = new JsonArray(),
                ["lora"] = new JsonArray(new JsonObject { ["name"] = "facts", ["sha256"] = "x", ["weight"] = 1 }),
            }),
            _ => Ok(new JsonObject { ["fingerprint"] = host.Fingerprint }),
        };
        var peers = await AdapterPeers.DeleteAsync(s.Settings, host, "facts", "lora", null, TimeSpan.Zero);
        var entry = Assert.Single(peers)!.AsObject();
        Assert.Equal("changed", (string?)entry["state"]);
        var del = fake.Calls.Single(c => c.Method == "DELETE");
        Assert.Contains("peers=none", del.Url);
        Assert.Contains("kind=lora", del.Url);

        // The peer runs no such adapter: already in the wanted state.
        fake.Reply = req => req.RequestUri!.AbsolutePath switch
        {
            "/v1/models" => Ok(new JsonObject { ["data"] = new JsonArray(new JsonObject { ["id"] = "m", ["container"] = host.ContainerIdentity }) }),
            "/v1/models/m/adapters" when req.Method == HttpMethod.Get => Ok(new JsonObject
            {
                ["entail"] = new JsonArray(),
                ["lora"] = new JsonArray(new JsonObject { ["name"] = "facts", ["sha256"] = "x", ["weight"] = 1 }),
            }),
            _ => new HttpResponseMessage(HttpStatusCode.NotFound)
            {
                Content = new StringContent("""{"error":{"code":"adapter_not_found"}}""", Encoding.UTF8, "application/json"),
            },
        };
        peers = await AdapterPeers.DeleteAsync(s.Settings, host, "facts", null, null, TimeSpan.Zero);
        Assert.Equal("unchanged", (string?)Assert.Single(peers)!["state"]);
    }

    [Fact]
    public async Task A_peer_of_another_container_is_left_alone_and_an_unreachable_one_reported()
    {
        string lm = Tiny();
        var fake = new FakePeer();
        await using var s = await Start("tiny", lm, peers: ["http://peer:8010"], handler: () => fake);
        var host = s.Registry.Find("tiny")!.Host!;
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "facts"), [("o", "w", 3, 4)], 1.0, 5);

        fake.Reply = _ => Ok(new JsonObject { ["data"] = new JsonArray(new JsonObject { ["id"] = "m", ["container"] = "other/identity" }) });
        var peers = await AdapterPeers.PutAsync(s.Settings, host, "facts", loraDir, "lora", 1.0, null, TimeSpan.Zero);
        var entry = Assert.Single(peers)!.AsObject();
        Assert.Equal("no_model", (string?)entry["state"]);
        Assert.Null((string?)entry["model"]);
        Assert.Single(fake.Calls);   // the listing alone; nothing sent to a model of another container

        fake.Calls.Clear();
        fake.Reply = _ => throw new HttpRequestException("connection refused");
        peers = await AdapterPeers.PutAsync(s.Settings, host, "facts", loraDir, "lora", 1.0, null, TimeSpan.Zero);
        entry = Assert.Single(peers)!.AsObject();
        Assert.Equal("unreachable", (string?)entry["state"]);
        Assert.NotNull((string?)entry["detail"]);
    }

    [Fact]
    public async Task A_peer_whose_fingerprint_differs_is_failed()
    {
        string lm = Tiny();
        var fake = new FakePeer();
        await using var s = await Start("tiny", lm, peers: ["http://peer:8010"], handler: () => fake);
        var host = s.Registry.Find("tiny")!.Host!;
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "facts"), [("o", "w", 3, 4)], 1.0, 5);
        fake.Reply = req => req.RequestUri!.AbsolutePath switch
        {
            "/v1/models" => Ok(new JsonObject { ["data"] = new JsonArray(new JsonObject { ["id"] = "m", ["container"] = host.ContainerIdentity }) }),
            "/v1/models/m/adapters" when req.Method == HttpMethod.Get => Ok(new JsonObject { ["entail"] = new JsonArray(), ["lora"] = new JsonArray() }),
            _ => Ok(new JsonObject { ["fingerprint"] = "amql-000000000000000000000000" }),
        };
        var peers = await AdapterPeers.PutAsync(s.Settings, host, "facts", loraDir, "lora", 1.0, null, TimeSpan.Zero);
        var entry = Assert.Single(peers)!.AsObject();
        Assert.Equal("failed", (string?)entry["state"]);
        Assert.Contains("fingerprints differ", (string?)entry["detail"]);
    }

    [Fact]
    public async Task Sync_removes_what_is_extra_on_a_peer()
    {
        string lm = Tiny();
        var fake = new FakePeer();
        await using var s = await Start("tiny", lm, peers: ["http://peer:8010"], handler: () => fake);
        var host = s.Registry.Find("tiny")!.Host!;   // runs no adapters: the peer must end with none
        int listings = 0;
        fake.Reply = req => req.RequestUri!.AbsolutePath switch
        {
            "/v1/models" => Ok(new JsonObject { ["data"] = new JsonArray(new JsonObject { ["id"] = "m", ["container"] = host.ContainerIdentity }) }),
            "/v1/models/m/adapters" when req.Method == HttpMethod.Get && ++listings == 1 => Ok(new JsonObject
            {
                ["entail"] = new JsonArray(new JsonObject { ["name"] = "e", ["sha256"] = "a" }),
                ["lora"] = new JsonArray(new JsonObject { ["name"] = "l", ["sha256"] = "b", ["weight"] = 1 }),
                ["fingerprint"] = "amql-000000000000000000000000",
            }),
            "/v1/models/m/adapters" when req.Method == HttpMethod.Get => Ok(new JsonObject
            {
                ["entail"] = new JsonArray(),
                ["lora"] = new JsonArray(),
                ["fingerprint"] = host.Fingerprint,
            }),
            _ => Ok(new JsonObject { ["fingerprint"] = host.Fingerprint }),
        };
        var peers = await AdapterPeers.SyncAsync(s.Settings, host);
        var entry = Assert.Single(peers)!.AsObject();
        Assert.Equal("changed", (string?)entry["state"]);
        Assert.Equal(2, fake.Calls.Count(c => c.Method == "DELETE"));
        Assert.Contains(fake.Calls, c => c.Method == "DELETE" && c.Url.Contains("kind=entail") && c.Url.Contains("peers=none"));
        Assert.Contains(fake.Calls, c => c.Method == "DELETE" && c.Url.Contains("kind=lora") && c.Url.Contains("peers=none"));
    }

    // ── two servers side by side, on the GPU ──────────────────────────

    [Fact]
    public async Task A_put_on_the_head_reaches_a_peer_model_of_the_same_container()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), Targets(lm), 1.0, 5);
        File.WriteAllText(Path.Combine(loraDir, "revision.json"), """{"id":"r-facts"}""");
        await using var peer = await Start("peer", lm);
        await using var head = await Start("head", lm, peers: [peer.Url]);

        using var put = await head.Http.PutAsync("/v1/models/head/adapters/facts?weight=0.5", ZipBody(Zip(loraDir)));
        string text = await put.Content.ReadAsStringAsync();
        Assert.True(put.StatusCode == HttpStatusCode.Created, text);
        var entry = Assert.Single(JsonNode.Parse(text)!["peers"]!.AsArray())!.AsObject();
        Assert.Equal(peer.Url, (string?)entry["address"]);
        Assert.Equal("peer", (string?)entry["model"]);
        Assert.Equal("changed", (string?)entry["state"]);

        string headF = await Fingerprint(head, "head");
        Assert.Equal(headF, await Fingerprint(peer, "peer"));
        Assert.Equal(headF, (string?)entry["fingerprint"]);
        var lora = Assert.Single((await Listed(peer, "peer"))["lora"]!.AsArray())!;
        Assert.Equal("facts", (string?)lora["name"]);
        Assert.Equal(0.5, (double?)lora["weight"]);
        Assert.Equal("r-facts", (string?)lora["revision"]!["id"]);   // unknown files survive the peer's upload
    }

    [Fact]
    public async Task A_delete_on_the_head_reaches_the_peer()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), Targets(lm), 1.0, 5);
        await using var peer = await Start("peer", lm);
        await using var head = await Start("head", lm, peers: [peer.Url]);
        using (var put = await head.Http.PutAsync("/v1/models/head/adapters/facts", ZipBody(Zip(loraDir))))
        {
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        string withLora = await Fingerprint(head, "head");
        Assert.Equal(withLora, await Fingerprint(peer, "peer"));

        using var del = await head.Http.DeleteAsync("/v1/models/head/adapters/facts");
        string text = await del.Content.ReadAsStringAsync();
        Assert.True(del.IsSuccessStatusCode, text);
        var entry = Assert.Single(JsonNode.Parse(text)!["peers"]!.AsArray())!.AsObject();
        Assert.Equal("changed", (string?)entry["state"]);
        Assert.Empty((await Listed(peer, "peer"))["lora"]!.AsArray());
        string baseF = await Fingerprint(head, "head");
        Assert.Equal(baseF, await Fingerprint(peer, "peer"));
        Assert.NotEqual(withLora, baseF);
    }

    [Fact]
    public async Task A_peer_with_no_model_of_the_container_is_no_model()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        string other = OtherContainer(lm, Path.Combine(_dir.Path, "other"));
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), Targets(lm), 1.0, 5);
        await using var peer = await Start("peer", other);
        await using var head = await Start("head", lm, peers: [peer.Url]);

        using var put = await head.Http.PutAsync("/v1/models/head/adapters/facts", ZipBody(Zip(loraDir)));
        string text = await put.Content.ReadAsStringAsync();
        Assert.True(put.StatusCode == HttpStatusCode.Created, text);
        var entry = Assert.Single(JsonNode.Parse(text)!["peers"]!.AsArray())!.AsObject();
        Assert.Equal("no_model", (string?)entry["state"]);
        Assert.Null((string?)entry["model"]);
        Assert.Empty((await Listed(peer, "peer"))["lora"]!.AsArray());   // the other container is left alone
        Assert.Single((await Listed(head, "head"))["lora"]!.AsArray());   // the head's change stands

        // A peer with no models at all is no_model too.
        using var remove = await peer.Http.DeleteAsync("/v1/models/peer");
        Assert.True(remove.IsSuccessStatusCode, await remove.Content.ReadAsStringAsync());
        string lora2 = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts2"), Targets(lm), 1.0, 6);
        using var put2 = await head.Http.PutAsync("/v1/models/head/adapters/facts2", ZipBody(Zip(lora2)));
        Assert.True(put2.IsSuccessStatusCode, await put2.Content.ReadAsStringAsync());
        Assert.Equal("no_model", (string?)Assert.Single(JsonNode.Parse(await put2.Content.ReadAsStringAsync())!["peers"]!.AsArray())!["state"]);
    }

    [Fact]
    public async Task Peers_none_changes_only_the_head()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), Targets(lm), 1.0, 5);
        await using var peer = await Start("peer", lm);
        await using var head = await Start("head", lm, peers: [peer.Url]);
        using var put = await head.Http.PutAsync("/v1/models/head/adapters/facts?peers=none", ZipBody(Zip(loraDir)));
        string text = await put.Content.ReadAsStringAsync();
        Assert.True(put.StatusCode == HttpStatusCode.Created, text);
        Assert.False(JsonNode.Parse(text)!.AsObject().ContainsKey("peers"));
        Assert.Single((await Listed(head, "head"))["lora"]!.AsArray());
        Assert.Empty((await Listed(peer, "peer"))["lora"]!.AsArray());
    }

    [Fact]
    public async Task An_unreachable_peer_is_reported_and_the_heads_change_stands()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), Targets(lm), 1.0, 5);
        await using var peer = await Start("peer", lm);
        await using var head = await Start("head", lm, peers: [peer.Url, "http://127.0.0.1:1"]);
        using var put = await head.Http.PutAsync("/v1/models/head/adapters/facts", ZipBody(Zip(loraDir)));
        string text = await put.Content.ReadAsStringAsync();
        Assert.True(put.StatusCode == HttpStatusCode.Created, text);   // the status stays what it was
        var peers = JsonNode.Parse(text)!["peers"]!.AsArray();
        Assert.Equal(2, peers.Count);
        var reached = peers.Single(p => (string?)p!["address"] == peer.Url)!.AsObject();
        Assert.Equal("changed", (string?)reached["state"]);
        var down = peers.Single(p => (string?)p!["address"] == "http://127.0.0.1:1")!.AsObject();
        Assert.Equal("unreachable", (string?)down["state"]);
        Assert.Single((await Listed(head, "head"))["lora"]!.AsArray());
        Assert.Equal(await Fingerprint(head, "head"), await Fingerprint(peer, "peer"));
    }

    [Fact]
    public async Task A_peer_does_not_propagate_again()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), Targets(lm), 1.0, 5);
        // The peer believes it has a peer of its own; every call it sends would go through the recorder.
        var recorder = new FakePeer();
        await using var peer = await Start("peer", lm, peers: ["http://head.example"], handler: () => recorder);
        await using var head = await Start("head", lm, peers: [peer.Url]);
        using var put = await head.Http.PutAsync("/v1/models/head/adapters/facts", ZipBody(Zip(loraDir)));
        string text = await put.Content.ReadAsStringAsync();
        Assert.True(put.StatusCode == HttpStatusCode.Created, text);
        Assert.Equal("changed", (string?)Assert.Single(JsonNode.Parse(text)!["peers"]!.AsArray())!["state"]);
        Assert.Single((await Listed(peer, "peer"))["lora"]!.AsArray());
        Assert.Empty(recorder.Calls);   // ?peers=none: the peer applied the change and called no one
    }

    [Fact]
    public async Task Sync_adds_removes_and_replaces_until_the_peer_matches()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        var targets = Targets(lm);
        string keep = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "keep"), targets, 1.0, 11);
        string freshV1 = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "fresh-v1"), targets, 1.0, 12);
        string freshV2 = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "fresh-v2"), targets, 1.0, 13);
        string extra = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "extra"), targets, 1.0, 14);
        string program = File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt"));
        string a = Path.Combine(_dir.Path, "maths-a"), b = Path.Combine(_dir.Path, "maths-b");
        EntailSparseAdapter.Write(program, lm, a);
        EntailSparseAdapter.Write(program, lm, b);

        await using var peer = await Start("peer", lm);
        // The peer starts with an extra LoRA, an older "fresh", and the Entail adapters in the wrong order.
        foreach (var (name, dir) in new[] { ("extra", extra), ("fresh", freshV1) })
        {
            using var put = await peer.Http.PutAsync($"/v1/models/peer/adapters/{name}", ZipBody(Zip(dir)));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        foreach (string dir in new[] { b, a })
        {
            using var put = await peer.Http.PutAsync($"/v1/models/peer/adapters/{Path.GetFileName(dir)}", Json(new JsonObject { ["path"] = dir }));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }

        await using var head = await Start("head", lm, peers: [peer.Url]);
        // The head's state is set without propagation (?peers=none); sync is what reconciles the peer.
        using (var put = await head.Http.PutAsync("/v1/models/head/adapters/keep?weight=0.5&peers=none", ZipBody(Zip(keep))))
        {
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        using (var put = await head.Http.PutAsync("/v1/models/head/adapters/fresh?peers=none", ZipBody(Zip(freshV2))))
        {
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        foreach (string dir in new[] { a, b })
        {
            using var put = await head.Http.PutAsync($"/v1/models/head/adapters/{Path.GetFileName(dir)}?peers=none", Json(new JsonObject { ["path"] = dir }));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        Assert.NotEqual(await Fingerprint(head, "head"), await Fingerprint(peer, "peer"));

        using var sync = await head.Http.PostAsync("/v1/models/head/adapters/sync", null);
        string text = await sync.Content.ReadAsStringAsync();
        Assert.True(sync.IsSuccessStatusCode, text);
        var answer = JsonNode.Parse(text)!.AsObject();
        Assert.Equal(await Fingerprint(head, "head"), (string?)answer["fingerprint"]);
        var entry = Assert.Single(answer["peers"]!.AsArray())!.AsObject();
        Assert.Equal("changed", (string?)entry["state"]);

        Assert.Equal(await Fingerprint(head, "head"), await Fingerprint(peer, "peer"));
        var listed = await Listed(peer, "peer");
        var loras = listed["lora"]!.AsArray();
        Assert.Equal(2, loras.Count);
        Assert.Equal("keep", (string?)loras.Single(l => (string?)l!["name"] == "keep")!["name"]);
        Assert.Equal(0.5, (double?)loras.Single(l => (string?)l!["name"] == "keep")!["weight"]);
        Assert.Equal(AdapterFiles.Sha256Of(freshV2), (string?)loras.Single(l => (string?)l!["name"] == "fresh")!["sha256"]);
        Assert.Equal(new[] { "maths-a", "maths-b" }, listed["entail"]!.AsArray().Select(e => (string?)e!["name"]));

        // A second sync changes nothing.
        using var again = await head.Http.PostAsync("/v1/models/head/adapters/sync", null);
        Assert.True(again.IsSuccessStatusCode, await again.Content.ReadAsStringAsync());
        Assert.Equal("unchanged", (string?)Assert.Single(JsonNode.Parse(await again.Content.ReadAsStringAsync())!["peers"]!.AsArray())!["state"]);
    }

    [Fact]
    public async Task A_server_with_no_peers_answers_without_a_peers_field()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Engine();
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "facts"), Targets(lm), 1.0, 5);
        await using var s = await Start("solo", lm);
        using var put = await s.Http.PutAsync("/v1/models/solo/adapters/facts", ZipBody(Zip(loraDir)));
        string text = await put.Content.ReadAsStringAsync();
        Assert.True(put.StatusCode == HttpStatusCode.Created, text);
        Assert.False(JsonNode.Parse(text)!.AsObject().ContainsKey("peers"));
        using var del = await s.Http.DeleteAsync("/v1/models/solo/adapters/facts");
        Assert.True(del.IsSuccessStatusCode, await del.Content.ReadAsStringAsync());
        Assert.False(JsonNode.Parse(await del.Content.ReadAsStringAsync())!.AsObject().ContainsKey("peers"));
        using var sync = await s.Http.PostAsync("/v1/models/solo/adapters/sync", null);
        Assert.True(sync.IsSuccessStatusCode, await sync.Content.ReadAsStringAsync());
        Assert.Empty(JsonNode.Parse(await sync.Content.ReadAsStringAsync())!["peers"]!.AsArray());
    }

    // ── the servers and their fixtures ────────────────────────────────

    private sealed class Served : IAsyncDisposable
    {
        public required WebApplication App { get; init; }
        public required HttpClient Http { get; init; }
        public required ModelRegistry Registry { get; init; }
        public required ServerSettings Settings { get; init; }
        public required string Url { get; init; }

        public async ValueTask DisposeAsync()
        {
            Http.Dispose();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private async Task<Served> Start(string model, string path, IReadOnlyList<string>? peers = null,
        Func<HttpMessageHandler>? handler = null, string? apiKey = null)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var settings = new ServerSettings(DefaultMaxTokens: 2)
        {
            ModelStore = Path.Combine(_dir.Path, "store-" + Guid.NewGuid().ToString("N")),
            Peers = peers ?? [],
            PeerHandler = handler,
            ApiKey = apiKey,
        };
        var app = ServerApp.Build(registry, settings);
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var http = new HttpClient { BaseAddress = new Uri(url) };
        if (apiKey is not null)
        {
            http.DefaultRequestHeaders.TryAddWithoutValidation("Authorization", $"Bearer {apiKey}");
        }
        using var put = await http.PutAsync($"/v1/models/{model}", Json(new JsonObject { ["path"] = path, ["adapters"] = new JsonArray(), ["load"] = true }));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        return new Served { App = app, Http = http, Registry = registry, Settings = settings, Url = url };
    }

    private string Tiny()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        return lm;
    }

    private string Engine()
    {
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        return lm;
    }

    /// <summary>A copy of the container with another identity (its index differs), still loadable.</summary>
    private static string OtherContainer(string from, string to)
    {
        foreach (string file in Directory.GetFiles(from, "*", SearchOption.AllDirectories))
        {
            string dest = Path.Combine(to, Path.GetRelativePath(from, file));
            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            File.Copy(file, dest);
        }
        File.AppendAllText(Path.Combine(to, "index.json"), " ");
        return to;
    }

    /// <summary>Every dense FFN down-projection and the first layer's attention output projection, if there is one.</summary>
    private static List<(string, string, long, long)> Targets(string container)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store);
        return plan.Layers.Select(l => l.Ffn?.Dense?.Down).OfType<OperandRef>()
            .Select(r => (r.ObjectId, r.TensorName, store.TensorInfo(r.ObjectId, r.TensorName).Shape))
            .Where(t => t.Shape.Length == 2)
            .Select(t => (t.ObjectId, t.TensorName, t.Shape[0], t.Shape[1])).ToList();
    }

    private byte[] Zip(string dir)
    {
        string zip = Path.Combine(_dir.Path, $"zip-{Guid.NewGuid():N}.zip");
        ZipFile.CreateFromDirectory(dir, zip, CompressionLevel.Fastest, includeBaseDirectory: true);
        return File.ReadAllBytes(zip);
    }

    private static ByteArrayContent ZipBody(byte[] bytes)
    {
        var body = new ByteArrayContent(bytes);
        body.Headers.ContentType = new("application/zip");
        return body;
    }

    private static StringContent Json(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static HttpResponseMessage Ok(JsonObject o) => new(HttpStatusCode.OK)
    {
        Content = new StringContent(o.ToJsonString(), Encoding.UTF8, "application/json"),
    };

    private static async Task<JsonObject> Model(Served s, string model) =>
        JsonNode.Parse(await s.Http.GetStringAsync($"/v1/models/{model}"))!.AsObject();

    private static async Task<JsonObject> Listed(Served s, string model) =>
        JsonNode.Parse(await s.Http.GetStringAsync($"/v1/models/{model}/adapters"))!.AsObject();

    private static async Task<string> Fingerprint(Served s, string model) =>
        (string?)(await Model(s, model))["fingerprint"] ?? throw new InvalidOperationException("no fingerprint on " + model);

    /// <summary>A peer that answers as scripted and records every call; shared across the clients a test makes.</summary>
    private sealed class FakePeer : HttpMessageHandler
    {
        public List<(string Method, string Url, string? ContentType, byte[]? Body, string? Auth)> Calls { get; } = new();

        public Func<HttpRequestMessage, HttpResponseMessage> Reply { get; set; } =
            _ => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("{}", Encoding.UTF8, "application/json") };

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            byte[]? body = request.Content is null ? null : await request.Content.ReadAsByteArrayAsync(cancellationToken);
            Calls.Add((request.Method.Method, request.RequestUri!.ToString(), request.Content?.Headers.ContentType?.ToString(),
                body, request.Headers.Authorization?.ToString()));
            return Reply(request);
        }

        protected override void Dispose(bool disposing)
        {
            // Kept alive: one instance serves every client the test makes.
        }
    }
}
