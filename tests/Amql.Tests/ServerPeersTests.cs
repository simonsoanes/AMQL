using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Hf;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using ServerState = Amql.Server.ServerState;

namespace Amql.Tests;

/// <summary>
/// The server's peers read and changed through its API (docs/server.md, "Peers"): <c>GET/PUT/DELETE /amql/peers</c>,
/// the list saved in the state file and taken at the next start over the start settings', every reader seeing a
/// change at once, validation, the probe of each peer's <c>/health</c>, and the Studio view-model that edits the
/// node's list (<see cref="PeersModel"/>) over a real in-process server. All on the CPU; peers are fake handlers.
/// </summary>
public sealed class ServerPeersTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    // ── the list, the state file and the start ───────────────────────

    [Fact]
    public async Task A_put_reaches_every_reader_at_once_and_a_repeat_in_flight_keeps_its_list()
    {
        string lm = Tiny();
        var fake = new FakePeer();
        await using var s = await Start(state: true, handler: () => fake, model: lm);
        var host = s.Registry.Find("tiny")!.Host!;
        Assert.Empty(s.Settings.Peers);
        var before = s.Settings.Peers;

        using var put = await s.Http.PutAsync("/amql/peers?probe=false", Json(new JsonObject { ["peers"] = new JsonArray("http://peer:8010/") }));
        string text = await put.Content.ReadAsStringAsync();
        Assert.True(put.IsSuccessStatusCode, text);
        var answer = JsonNode.Parse(text)!.AsObject();
        Assert.Equal("state", (string?)answer["source"]);
        var entry = Assert.Single(answer["peers"]!.AsArray())!.AsObject();
        Assert.Equal("http://peer:8010", (string?)entry["url"]);   // trailing slash trimmed
        Assert.False(entry.ContainsKey("reachable"));               // ?probe=false

        // Every reader: the settings' list (adapter repeat, dynamic adapters), the update's default nodes.
        Assert.Equal(new[] { "http://peer:8010" }, s.Settings.Peers);
        Assert.Equal(new[] { "http://peer:8010" }, UpdateRequest.Parse(System.Text.Json.JsonDocument.Parse("{}").RootElement, null, s.Settings.Peers).Nodes);
        Assert.Empty(before);   // a snapshot taken before the change keeps the list it had

        // An adapter change after the PUT goes to the new peer, without a restart.
        fake.Reply = req => req.RequestUri!.AbsolutePath switch
        {
            "/v1/models" => Ok(new JsonObject { ["data"] = new JsonArray(new JsonObject { ["id"] = "m", ["container"] = host.ContainerIdentity }) }),
            "/v1/models/m/adapters" when req.Method == HttpMethod.Get => Ok(new JsonObject { ["entail"] = new JsonArray(), ["lora"] = new JsonArray() }),
            _ => Ok(new JsonObject { ["fingerprint"] = host.Fingerprint }),
        };
        string loraDir = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "facts"), [("o", "w", 3, 4)], 1.0, 5);
        var peers = await AdapterPeers.PutAsync(s.Settings, host, "facts", loraDir, "lora", 1.0, null, TimeSpan.Zero);
        Assert.Equal("http://peer:8010", (string?)Assert.Single(peers)!["address"]);
        Assert.Contains(fake.Calls, c => c.Method == "PUT" && c.Url.StartsWith("http://peer:8010/v1/models/m/adapters/facts?", StringComparison.Ordinal));
    }

    [Fact]
    public async Task The_saved_list_is_kept_in_the_state_file_and_wins_at_the_next_start_until_deleted()
    {
        string statePath = Path.Combine(_dir.Path, "state.json");
        await using (var s = await Start(state: true, statePath: statePath, start: ["http://flag-peer:8010"], startSource: "flag"))
        {
            var got = await Get(s, probe: false);
            Assert.Equal("flag", (string?)got["source"]);
            Assert.Equal("flag", (string?)got["peers"]![0]!["source"]);
            Assert.True((bool?)got["can_change"]);

            using var put = await s.Http.PutAsync("/amql/peers?probe=false", Json(new JsonObject { ["peers"] = new JsonArray("http://a:8010", "https://b:8443") }));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        var state = new ServerStateFile(statePath).Read(out string? error);
        Assert.Null(error);
        Assert.Equal(new[] { "http://a:8010", "https://b:8443" }, state!.Peers);
        Assert.Contains("\"peers\"", File.ReadAllText(statePath));

        // The next start: the state file's list wins over the start settings'.
        await using (var s = await Start(state: true, statePath: statePath, start: ["http://flag-peer:8010"], startSource: "flag"))
        {
            Assert.Equal(new[] { "http://a:8010", "https://b:8443" }, s.Settings.Peers);
            var got = await Get(s, probe: false);
            Assert.Equal("state", (string?)got["source"]);
            Assert.Equal("http://flag-peer:8010", (string?)got["start"]!["peers"]![0]);
            Assert.Equal("flag", (string?)got["start"]!["source"]);

            // An empty saved list is a list too: no peers, whatever the start settings say.
            using var none = await s.Http.PutAsync("/amql/peers?probe=false", Json(new JsonObject { ["peers"] = new JsonArray() }));
            Assert.True(none.IsSuccessStatusCode, await none.Content.ReadAsStringAsync());
            Assert.Empty(s.Settings.Peers);
            Assert.Equal("state", (string?)(await Get(s, probe: false))["source"]);

            // DELETE: back to the start settings', and the state file forgets the list.
            using var del = await s.Http.DeleteAsync("/amql/peers?probe=false");
            string text = await del.Content.ReadAsStringAsync();
            Assert.True(del.IsSuccessStatusCode, text);
            Assert.Equal("flag", (string?)JsonNode.Parse(text)!["source"]);
            Assert.Equal(new[] { "http://flag-peer:8010" }, s.Settings.Peers);
        }
        Assert.Null(new ServerStateFile(statePath).Read(out _)!.Peers);
        Assert.DoesNotContain("\"peers\"", File.ReadAllText(statePath));
        await using (var s = await Start(state: true, statePath: statePath, start: ["http://flag-peer:8010"], startSource: "flag"))
        {
            Assert.Equal(new[] { "http://flag-peer:8010" }, s.Settings.Peers);
        }
    }

    [Fact]
    public void A_state_file_without_peers_still_loads_and_one_with_them_keeps_its_models()
    {
        var old = ServerStateFile.Parse("""{"version":1,"models":[{"id":"m","source":"config","wanted":true}],"removed":["x"]}""");
        Assert.Null(old.Peers);
        Assert.Single(old.Models);
        Assert.DoesNotContain("peers", ServerStateFile.Format(old));

        var text = ServerStateFile.Format(old with { Peers = ["http://a:8010"] });
        var again = ServerStateFile.Parse(text);
        Assert.Equal(new[] { "http://a:8010" }, again.Peers);
        Assert.Equal("m", Assert.Single(again.Models).Id);
        Assert.Equal(new[] { "x" }, again.RemovedConfig);
        Assert.Throws<ArgumentException>(() => ServerStateFile.Parse("""{"version":1,"models":[],"peers":["ftp://a"]}"""));

        var start = PeerList.AtStart(["http://f:1"], "env", null);
        Assert.Equal("env", start.Source);
        Assert.Equal(new[] { "http://f:1" }, start.Current);
        var saved = PeerList.AtStart(["http://f:1"], "env", again);
        Assert.Equal("state", saved.Source);
        Assert.Equal(new[] { "http://a:8010" }, saved.Current);
        Assert.Equal("none", PeerList.AtStart([], "flag", null).Source);
    }

    // ── validation, refusals and auth ───────────────────────────────

    [Fact]
    public async Task A_list_that_is_not_one_is_refused_and_nothing_changes()
    {
        await using var s = await Start(state: true, start: ["http://keep:8010"]);
        string self = s.Url;
        var bad = new (JsonNode Body, string Expect)[]
        {
            (new JsonObject { ["peers"] = new JsonArray("not-a-url") }, "invalid_peer"),
            (new JsonObject { ["peers"] = new JsonArray("ftp://a:21") }, "invalid_peer"),
            (new JsonObject { ["peers"] = new JsonArray("http://user:secret@a:8010") }, "invalid_peer"),
            (new JsonObject { ["peers"] = new JsonArray("http://a:8010/?x=1") }, "invalid_peer"),
            (new JsonObject { ["peers"] = new JsonArray(1) }, "invalid_peer"),
            (new JsonObject { ["peers"] = new JsonArray("http://a:8010", "HTTP://A:8010/") }, "duplicate_peer"),
            (new JsonObject { ["peers"] = new JsonArray(self) }, "peer_is_self"),
            (new JsonObject { ["peers"] = new JsonArray(self.Replace("127.0.0.1", "localhost")) }, "peer_is_self"),
            (new JsonObject { ["peers"] = new JsonArray(Enumerable.Range(0, PeerList.Max + 1).Select(i => (JsonNode?)$"http://p{i}:8010").ToArray()) }, "too_many_peers"),
            (new JsonObject { ["nodes"] = new JsonArray() }, "peers"),
        };
        foreach (var (body, expect) in bad)
        {
            using var put = await s.Http.PutAsync("/amql/peers", Json(body));
            string text = await put.Content.ReadAsStringAsync();
            Assert.True(put.StatusCode == HttpStatusCode.BadRequest, $"{body.ToJsonString()}: {(int)put.StatusCode} {text}");
            Assert.Contains(expect, text);
            Assert.DoesNotContain("secret", text);
        }
        Assert.Equal(new[] { "http://keep:8010" }, s.Settings.Peers);
        Assert.Null(s.Registry.Peers!.Saved);
        using var probe = await s.Http.GetAsync("/amql/peers?probe=maybe");
        Assert.Equal(HttpStatusCode.BadRequest, probe.StatusCode);
    }

    [Fact]
    public async Task A_server_without_a_state_file_refuses_a_put_and_says_why()
    {
        await using var s = await Start(state: false, start: ["http://keep:8010"]);
        using var put = await s.Http.PutAsync("/amql/peers", Json(new JsonObject { ["peers"] = new JsonArray("http://a:8010") }));
        string text = await put.Content.ReadAsStringAsync();
        Assert.Equal(HttpStatusCode.Conflict, put.StatusCode);
        Assert.Contains("peers_not_persisted", text);
        Assert.Contains("--state", text);
        Assert.Equal(new[] { "http://keep:8010" }, s.Settings.Peers);
        var got = await Get(s, probe: false);
        Assert.False((bool?)got["can_change"]);
        Assert.Contains("--state", (string?)got["reason"]);
    }

    [Fact]
    public async Task The_routes_need_the_api_key()
    {
        await using var s = await Start(state: true, apiKey: "sekrit");
        using var anonymous = new HttpClient { BaseAddress = new Uri(s.Url) };
        using var get = await anonymous.GetAsync("/amql/peers");
        Assert.Equal(HttpStatusCode.Unauthorized, get.StatusCode);
        using var put = await anonymous.PutAsync("/amql/peers", Json(new JsonObject { ["peers"] = new JsonArray("http://a:8010") }));
        Assert.Equal(HttpStatusCode.Unauthorized, put.StatusCode);
        using var del = await anonymous.DeleteAsync("/amql/peers");
        Assert.Equal(HttpStatusCode.Unauthorized, del.StatusCode);
        Assert.Empty(s.Settings.Peers);
        using var ok = await s.Http.GetAsync("/amql/peers");
        Assert.True(ok.IsSuccessStatusCode);
        Assert.DoesNotContain("sekrit", await ok.Content.ReadAsStringAsync());
    }

    // ── the probe ────────────────────────────────────────────────────

    [Fact]
    public async Task Get_probes_each_peers_health_without_the_key()
    {
        var fake = new FakePeer
        {
            Reply = req => req.RequestUri!.Host switch
            {
                "up" => Ok(new JsonObject { ["status"] = "ok", ["build"] = "1.2.3+abc", ["models"] = new JsonArray("qwen", "gemma") }),
                "sick" => new HttpResponseMessage(HttpStatusCode.ServiceUnavailable) { Content = new StringContent("{}") },
                _ => throw new HttpRequestException("connection refused"),
            },
        };
        await using var s = await Start(state: true, start: ["http://up:8010", "http://sick:8010", "http://down:8010"], handler: () => fake, apiKey: "sekrit");
        var got = await Get(s, probe: true);
        var peers = got["peers"]!.AsArray();
        Assert.Equal(3, peers.Count);
        var up = peers[0]!.AsObject();
        Assert.True((bool?)up["reachable"]);
        Assert.Equal("1.2.3+abc", (string?)up["build"]);
        Assert.Equal(new[] { "qwen", "gemma" }, up["models"]!.AsArray().Select(m => (string?)m));
        Assert.Null((string?)up["error"]);
        Assert.False((bool?)peers[1]!["reachable"]);
        Assert.Contains("503", (string?)peers[1]!["error"]);
        Assert.False((bool?)peers[2]!["reachable"]);
        Assert.Contains("refused", (string?)peers[2]!["error"]);
        Assert.All(fake.Calls, c => Assert.EndsWith("/health", c.Url));
        Assert.All(fake.Calls, c => Assert.Null(c.Auth));   // /health needs no key, so none is sent
        Assert.NotNull((string?)got["self"]!["build"]);

        fake.Calls.Clear();
        var quiet = await Get(s, probe: false);
        Assert.Empty(fake.Calls);
        Assert.False(quiet["peers"]![0]!.AsObject().ContainsKey("reachable"));
    }

    // ── Studio's view-model over a real server ──────────────────────

    [Fact]
    public async Task Studio_edits_the_nodes_list_and_shows_what_the_node_answers()
    {
        var fake = new FakePeer { Reply = _ => Ok(new JsonObject { ["build"] = "9.9.9", ["models"] = new JsonArray("m") }) };
        await using var s = await Start(state: true, start: ["http://start:8010"], handler: () => fake, apiKey: "k");
        using var http = new HttpClient();
        var model = new PeersModel(() => new ServerClient(s.Url, "k", http));
        int changes = 0;
        model.Changed += () => changes++;

        await model.RefreshAsync();
        Assert.Null(model.Error);
        Assert.True(model.CanChange);
        Assert.Equal(new[] { "http://start:8010" }, model.Draft);
        Assert.Equal("9.9.9", model.Rows.Single().Status!.Build);
        Assert.False(model.Dirty);
        Assert.Contains("--peers", model.Summary);

        Assert.Null(model.Add("10.0.0.3:8010"));               // http:// added
        Assert.NotNull(model.Add("http://10.0.0.3:8010/"));    // already there
        Assert.NotNull(model.Add("ftp://x"));
        model.Remove("http://start:8010");
        Assert.True(model.Dirty);
        Assert.Null(model.Rows.Single().Status);                // not on the node yet
        Assert.Equal(new[] { "http://start:8010" }, s.Settings.Peers);   // nothing sent before Save

        // A refresh while editing keeps the draft.
        await model.RefreshAsync(probe: false);
        Assert.Equal(new[] { "http://10.0.0.3:8010" }, model.Draft);

        Assert.True(await model.SaveAsync());
        Assert.False(model.Dirty);
        Assert.Equal(new[] { "http://10.0.0.3:8010" }, s.Settings.Peers);
        Assert.Equal("state", model.Node!.Source);
        Assert.Equal(new[] { "http://10.0.0.3:8010" }, model.Node.Peers.Select(p => p.Url));
        Assert.True(model.Node.Peers.Single().Reachable);
        Assert.Contains("start", model.Summary);

        // The node refuses: the error is shown and the node's list stays as it was.
        Assert.Null(model.Add(s.Url));
        Assert.False(await model.SaveAsync());
        Assert.True(model.MessageIsError);
        Assert.Contains("this server itself", model.Message);
        Assert.Equal(new[] { "http://10.0.0.3:8010" }, s.Settings.Peers);
        model.Revert();
        Assert.False(model.Dirty);

        Assert.True(await model.ResetAsync());
        Assert.Equal(new[] { "http://start:8010" }, s.Settings.Peers);
        Assert.Equal(new[] { "http://start:8010" }, model.Draft);
        Assert.Equal("flag", model.Node!.Source);
        Assert.True(changes > 0);
    }

    [Fact]
    public async Task Studio_says_why_a_server_without_a_state_file_cannot_change_its_peers()
    {
        await using var s = await Start(state: false, start: ["http://start:8010"]);
        using var http = new HttpClient();
        var model = new PeersModel(() => new ServerClient(s.Url, "", http));
        await model.RefreshAsync(probe: false);
        Assert.False(model.CanChange);
        Assert.Contains("--state", model.Summary);
        Assert.Null(model.Add("http://a:8010"));
        Assert.False(await model.SaveAsync());
        Assert.Contains("--state", model.Message);

        var none = new PeersModel(() => null);
        await none.RefreshAsync();
        Assert.NotNull(none.Error);
        Assert.Empty(none.Draft);
    }

    // ── the server and its fixtures ─────────────────────────────────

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

    /// <summary>A server as amql-server starts one: the start list, then the state file's list over it.</summary>
    private async Task<Served> Start(bool state, string? statePath = null, IReadOnlyList<string>? start = null, string startSource = "flag",
        Func<HttpMessageHandler>? handler = null, string? apiKey = null, string? model = null)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        ServerState? read = null;
        if (state)
        {
            var file = new ServerStateFile(statePath ?? Path.Combine(_dir.Path, $"state-{Guid.NewGuid():N}.json"));
            read = file.Read(out _);
            registry.StateFile = file;
        }
        var settings = new ServerSettings(DefaultMaxTokens: 2)
        {
            PeerList = PeerList.AtStart(start ?? [], startSource, read),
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
        if (model is not null)
        {
            using var put = await http.PutAsync("/v1/models/tiny", Json(new JsonObject { ["path"] = model, ["adapters"] = new JsonArray(), ["load"] = true }));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        }
        return new Served { App = app, Http = http, Registry = registry, Settings = settings, Url = url };
    }

    private static async Task<JsonObject> Get(Served s, bool probe)
    {
        using var resp = await s.Http.GetAsync("/amql/peers" + (probe ? "" : "?probe=false"));
        string text = await resp.Content.ReadAsStringAsync();
        Assert.True(resp.IsSuccessStatusCode, text);
        return JsonNode.Parse(text)!.AsObject();
    }

    private string Tiny()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        return lm;
    }

    private static StringContent Json(JsonNode o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static HttpResponseMessage Ok(JsonObject o) => new(HttpStatusCode.OK)
    {
        Content = new StringContent(o.ToJsonString(), Encoding.UTF8, "application/json"),
    };

    /// <summary>Peers that answer as scripted and record every call; shared across the clients a test makes.</summary>
    private sealed class FakePeer : HttpMessageHandler
    {
        private readonly object _gate = new();

        public List<(string Method, string Url, string? Auth)> Calls { get; } = new();

        public Func<HttpRequestMessage, HttpResponseMessage> Reply { get; set; } =
            _ => new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("{}", Encoding.UTF8, "application/json") };

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            lock (_gate)
            {
                Calls.Add((request.Method.Method, request.RequestUri!.ToString(), request.Headers.Authorization?.ToString()));
            }
            return Task.FromResult(Reply(request));
        }

        protected override void Dispose(bool disposing)
        {
            // Kept alive: one instance serves every client the test makes.
        }
    }
}
