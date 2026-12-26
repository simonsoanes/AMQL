using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>The places a server keeps for its peers' replies.</summary>
public class ReplyPlacesTests
{
    private static ReplyPeers Peers() => new(new KvPeers(() => [], null), null);

    private static Task<Action?> Ready(Action? drop) => Task.FromResult(drop);

    private static HeaderDictionary With(string ticket) => new() { [ReplyPeers.TicketHeader] = ticket };

    [Fact]
    public async Task One_Of_Several_Askers_Gets_The_Last_Place()
    {
        using var peers = Peers();
        var tickets = await Task.WhenAll(Enumerable.Range(0, 16).Select(_ => Task.Run(() => peers.KeepPlaceAsync(1, () => Ready(() => { })))));
        Assert.Single(tickets, t => t is not null);
        Assert.Equal(1, peers.Load);
        using (var seat = peers.Sit(With(tickets.Single(t => t is not null)!)))
        {
            Assert.True(seat.Handed);
            Assert.Equal((1, 0), (peers.Load, seat.Others));
            Assert.Null(await peers.KeepPlaceAsync(1, () => Ready(() => { })));
        }
        Assert.Equal(0, peers.Load);
        // Used once.
        Assert.Equal(503, Assert.Throws<ApiException>(() => peers.Sit(With(tickets.Single(t => t is not null)!))).Status);
        Assert.Equal(0, peers.Load);
    }

    private sealed class Clock : TimeProvider
    {
        public DateTimeOffset Now = DateTimeOffset.UnixEpoch;
        public override DateTimeOffset GetUtcNow() => Now;
    }

    /// <summary>Too slow for a reply: asked for none for a while, longer each time, and for everything else as before.</summary>
    [Fact]
    public void A_Slow_Peer_Rests_From_Replies_Alone()
    {
        const string Slow = "http://slow", Other = "http://other";
        var clock = new Clock();
        using var kv = new KvPeers(() => [Slow, Other], null, time: clock);
        using var peers = new ReplyPeers(kv, null, time: clock);
        var log = new List<string>();
        foreach (int rest in new[] { 30, 60, 120, 240, 480, 600, 600 })
        {
            peers.Slow(Slow, "late", log.Add);
            peers.Slow(Slow, "late", log.Add);   // asked at the same time: counted once
            Assert.Equal([Other], peers.Ready());
            Assert.Equal([Slow, Other], kv.Ready());
            Assert.Equal(rest, (double)peers.Describe()["resting"]![0]!["rests_s"]!);
            clock.Now += TimeSpan.FromSeconds(rest - 1);
            Assert.Equal([Other], peers.Ready());
            clock.Now += TimeSpan.FromSeconds(1);
            Assert.Equal([Slow, Other], peers.Ready());
            Assert.Empty(peers.Describe()["resting"]!.AsArray());
        }
        Assert.Equal(7, log.Count);
        peers.InTime(Slow);
        peers.Slow(Slow, "late", log.Add);
        Assert.Contains("for 30 s", log[^1]);
        kv.Failed(Other, "gone", null);   // one that is unwell is asked for nothing
        Assert.Empty(peers.Ready());
    }

    [Fact]
    public async Task A_Place_That_Cannot_Be_Made_Ready_Is_Given_Back()
    {
        using var peers = Peers();
        Assert.Null(await peers.KeepPlaceAsync(1, () => Ready(null)));
        await Assert.ThrowsAsync<InvalidOperationException>(() => peers.KeepPlaceAsync(1, () => throw new InvalidOperationException()));
        Assert.Equal(0, peers.Load);
    }

    [Fact]
    public async Task A_Place_Nobody_Comes_For_Is_Given_Up()
    {
        var was = ReplyPeers.TicketStands;
        ReplyPeers.TicketStands = TimeSpan.FromMilliseconds(50);
        try
        {
            using var peers = Peers();
            int dropped = 0;
            string ticket = (await peers.KeepPlaceAsync(1, () => Ready(() => Interlocked.Increment(ref dropped))))!;
            for (int i = 0; i < 200 && Volatile.Read(ref dropped) == 0; i++)
            {
                await Task.Delay(20);
            }
            Assert.Equal((0, 1), (peers.Load, dropped));
            Assert.Throws<ApiException>(() => peers.Sit(With(ticket)));
        }
        finally
        {
            ReplyPeers.TicketStands = was;
        }
    }
}

/// <summary>Two servers over one model: a request that finds the first busy is answered by the second, with the reply the
/// first would have given, and whatever goes wrong there is made good here.</summary>
[Collection("gpu")]
public sealed class ReplyPeersServerTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly ServerClusterTests.ChatModel _model = new();
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly PrefixDisk _disk = PrefixDisk.Defaults;
    private readonly (string?, bool, bool, KvPaging) _paging = (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled, KvPaging.Defaults);
    private readonly bool _run;
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(60) };

    public ReplyPeersServerTests(ITestOutputHelper output)
    {
        _output = output;
        CudaShim.Reset();
        _run = CudaShim.Enabled && TextGenerator.BatchingEnabled;
        GpuEngine.RequestedKvFormat = "f32";
        PrefixDisk.Defaults = new PrefixDisk { Enabled = false };
        (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled, KvPaging.Defaults) = (null, false, false, new KvPaging());
        if (!_run)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
        }
    }

    public void Dispose()
    {
        _model.Dispose();
        GpuEngine.RequestedKvFormat = _kvFormat;
        PrefixDisk.Defaults = _disk;
        (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled, KvPaging.Defaults) = _paging;
    }

    private sealed class Node : IAsyncDisposable
    {
        public required WebApplication App;
        public required ModelRegistry Registry;
        public required ServerSettings Settings;
        public required string Url;
        public ModelHost Host => Registry.Find("lm")!.Host!;
        public ReplyPeers Replies => Registry.ReplyPeers!;
        public long Count(string what) => (long)Replies.Describe()[what]!;
        public ReplyPeers.Seat Busy() => Replies.Sit(new HeaderDictionary());

        public async ValueTask DisposeAsync()
        {
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private async Task<Node> Start(params string[] peers)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var host = ModelHost.Load("lm", _model.Lm);
        registry.Add(ModelRegistry.SpecOf(host), host);
        var settings = new ServerSettings(DefaultMaxTokens: 8) { ApiKey = "secret", PeerList = new PeerList(peers) };
        var app = ServerApp.Build(registry, settings);
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        var node = new Node { App = app, Registry = registry, Settings = settings, Url = UrlOf(app) };
        await Http.GetAsync(node.Url + "/health");   // the first request of a process can take longer than a peer is given
        return node;
    }

    private static string UrlOf(WebApplication app) => app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();

    private async Task<(Node A, Node B)> Pair()
    {
        var a = await Start();
        var b = await Start(a.Url);
        a.Settings.PeerList.Set([b.Url]);
        Assert.Equal(a.Host.Generator!.Batch!.PeerKey, b.Host.Generator!.Batch!.PeerKey);
        return (a, b);
    }

    private static string Words(int n, int salt) => string.Join(" ", Enumerable.Range(0, n).Select(i => $"item {i * 7 + salt} is here."));

    private static JsonObject Say(string role, string text) => new() { ["role"] = role, ["content"] = text };

    private static JsonObject Chat(JsonArray messages, bool stream = false) => new()
    {
        ["model"] = "lm", ["messages"] = messages.DeepClone(), ["temperature"] = 0, ["max_tokens"] = 8, ["stream"] = stream,
        ["stream_options"] = stream ? new JsonObject { ["include_usage"] = true } : null,
    };

    private static async Task<HttpResponseMessage> Post(string url, string path, JsonObject body, CancellationToken cancel = default)
    {
        var ask = new HttpRequestMessage(HttpMethod.Post, url + path) { Content = JsonContent.Create(body) };
        ask.Headers.Add("Authorization", "Bearer secret");
        return await Http.SendAsync(ask, HttpCompletionOption.ResponseHeadersRead, cancel);
    }

    private static async Task<JsonNode> Ask(Node node, string path, JsonObject body)
    {
        using var resp = await Post(node.Url, path, body);
        string text = await resp.Content.ReadAsStringAsync();
        Assert.True(resp.IsSuccessStatusCode, text);
        return JsonNode.Parse(text)!;
    }

    private static async Task<List<JsonNode>> Events(Node node, string path, JsonObject body)
    {
        using var resp = await Post(node.Url, path, body);
        string text = await resp.Content.ReadAsStringAsync();
        Assert.Equal("text/event-stream", resp.Content.Headers.ContentType?.MediaType);
        return text.Split('\n').Where(l => l.StartsWith("data: {")).Select(l => JsonNode.Parse(l[6..])!).ToList();
    }

    private static string Text(JsonNode completion) => (string)completion["choices"]![0]!["message"]!["content"]!;

    private static int Cached(JsonNode completion) => (int)completion["usage"]!["prompt_tokens_details"]!["cached_tokens"]!;

    [Theory]
    [InlineData("f32")]
    [InlineData("nvfp4")]
    public async Task A_Busy_Server_Has_The_Free_One_Reply_With_The_Conversation(string kv)
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = kv;
        var (a, b) = await Pair();
        await using var _ = a;
        await using var __ = b;
        await using var alone = await Start();
        JsonArray talk = [Say("system", Words(150, 1)), Say("user", Words(70, 2))];
        var first = await Ask(a, "/v1/chat/completions", Chat(talk));
        Assert.Equal((0L, 0L), (a.Count("handed"), b.Count("taken")));   // nothing else to do: written here
        int before = (int)first["usage"]!["prompt_tokens"]!;
        talk.Add(Say("assistant", "It is noted."));
        talk.Add(Say("user", Words(30, 40)));
        JsonNode second;
        using (a.Busy())
        {
            second = await Ask(a, "/v1/chat/completions", Chat(talk));
            Assert.Equal((1L, 1L, 0L), (a.Count("handed"), b.Count("taken"), a.Count("came_back")));
            _output.WriteLine($"{kv}: {Cached(second)} of {second["usage"]!["prompt_tokens"]} tokens came over");
            Assert.True(Cached(second) >= KvPeers.LeastGain && Cached(second) > before - 64, $"{Cached(second)} of {before}");
            Assert.Equal(Text(await Ask(alone, "/v1/chat/completions", Chat(talk))), Text(second));

            // The same again, streamed.
            var events = await Events(a, "/v1/chat/completions", Chat(talk, stream: true));
            Assert.Equal(2, a.Count("handed"));
            Assert.Equal(Text(second), string.Concat(events.Where(e => e["choices"] is JsonArray { Count: > 0 }).Select(e => (string?)e["choices"]![0]!["delta"]!["content"])));
            Assert.Contains(events, e => e["usage"] is JsonObject);
        }
        // Free again, it writes its own, and has the conversation back from the peer.
        talk.Add(Say("assistant", Text(second)));
        talk.Add(Say("user", Words(30, 90)));
        var third = await Ask(a, "/v1/chat/completions", Chat(talk));
        Assert.Equal(2, a.Count("handed"));
        Assert.True(Cached(third) >= Cached(second), $"{Cached(third)}");
        Assert.Equal(Text(await Ask(alone, "/v1/chat/completions", Chat(talk))), Text(third));
        await Settled(a, b);
    }

    private static async Task Settled(params Node[] nodes)
    {
        for (int i = 0; i < 250 && nodes.Any(n => n.Replies.Load != 0); i++)
        {
            await Task.Delay(20);
        }
        Assert.All(nodes, n => Assert.Equal(0, n.Replies.Load));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_Response_Written_Elsewhere_Can_Be_Gone_On_From_Here(bool stream)
    {
        if (!_run)
        {
            return;
        }
        var (a, b) = await Pair();
        await using var _ = a;
        await using var __ = b;
        await using var alone = await Start();
        JsonObject Of(JsonNode input, string? previous = null, bool sse = false)
        {
            var o = new JsonObject { ["model"] = "lm", ["input"] = input, ["temperature"] = 0, ["max_output_tokens"] = 8, ["stream"] = sse, ["instructions"] = "Be brief." };
            if (previous is not null)
            {
                o["previous_response_id"] = previous;
            }
            return o;
        }
        using var busy = a.Busy();
        var one = stream
            ? (await Events(a, "/v1/responses", Of("Hello there.", sse: true)))[^1]["response"]!
            : await Ask(a, "/v1/responses", Of("Hello there."));
        Assert.Equal(1, a.Count("handed"));
        var same = await Ask(alone, "/v1/responses", Of("Hello there."));
        string Said(JsonNode r) => string.Concat(r["output"]!.AsArray().Where(i => (string?)i!["type"] == "message").Select(i => (string)i!["content"]![0]!["text"]!));
        Assert.Equal(Said(same), Said(one));
        // What follows is written here, from what was kept here of the peer's reply.
        var two = await Ask(a, "/v1/responses", Of("And then?", (string)one["id"]!));
        Assert.Equal(1, a.Count("handed"));
        var expected = await Ask(alone, "/v1/responses", Of("And then?", (string)same["id"]!));
        Assert.Equal((int)expected["usage"]!["input_tokens"]!, (int)two["usage"]!["input_tokens"]!);
        Assert.Equal(Said(expected), Said(two));
    }

    [Fact]
    public async Task It_Stays_Where_Moving_Gains_Nothing()
    {
        if (!_run)
        {
            return;
        }
        var (a, b) = await Pair();
        await using var _ = a;
        await using var __ = b;
        var body = Chat([Say("user", "Hello.")]);
        using (a.Busy())
        using (b.Busy())
        {
            await Ask(a, "/v1/chat/completions", body);      // one beside it at either
            Assert.Equal(0, a.Count("handed"));
            using (a.Busy())
            {
                await Ask(a, "/v1/chat/completions", body);  // two here, one there
                Assert.Equal(1, a.Count("handed"));
            }
        }
        using (a.Busy())
        {
            void Set(Node node, bool on) => node.Host.Apply(ModelSettings.Empty.With([KeyValuePair.Create("share_replies", (JsonNode?)on)]));
            Set(a, false);
            await Ask(a, "/v1/chat/completions", body);
            Set(a, true);
            Set(b, false);
            await Ask(a, "/v1/chat/completions", body);
            Assert.Equal(1, a.Count("handed"));
            Set(b, true);
            await Ask(a, "/v1/chat/completions", body);
            Assert.Equal(2, a.Count("handed"));
            Assert.Equal(0, b.Count("handed"));              // never passed back
            // A request that is wrong is refused here, before anyone is asked.
            using var wrong = await Post(a.Url, "/v1/chat/completions", new JsonObject { ["model"] = "lm", ["messages"] = new JsonArray() });
            Assert.Equal(HttpStatusCode.BadRequest, wrong.StatusCode);
        }
        await Settled(a, b);
    }

    [Fact]
    public async Task Many_At_Once_Are_Spread_And_All_Answered_Alike()
    {
        if (!_run)
        {
            return;
        }
        var (a, b) = await Pair();
        await using var _ = a;
        await using var __ = b;
        await using var alone = await Start();
        var talks = Enumerable.Range(0, 12).Select(i => new JsonArray(Say("system", Words(40, 1)), Say("user", Words(20 + i, 100 * i)))).ToList();
        var expected = new List<string>();
        foreach (var talk in talks)
        {
            expected.Add(Text(await Ask(alone, "/v1/chat/completions", Chat(talk))));
        }
        var got = await Task.WhenAll(talks.Select(t => Ask(a, "/v1/chat/completions", Chat(t))));
        _output.WriteLine($"{a.Count("handed")} of {talks.Count} handed over");
        Assert.InRange(a.Count("handed"), 1, talks.Count - 1);
        Assert.Equal(expected, got.Select(Text));
        await Settled(a, b);
    }

    /// <summary>A peer of the test's own: it has room, and then answers as it is told to.</summary>
    private static async Task<WebApplication> FalsePeer(Func<HttpContext, Task> answer, Func<HttpContext, Task>? asked = null)
    {
        var app = WebApplication.CreateSlimBuilder().Build();
        app.Urls.Add("http://127.0.0.1:0");
        app.MapPost("/amql/kv/reply", asked ?? (ctx => ctx.Response.WriteAsync("""{"ticket":"t"}""")));
        app.MapPost("/v1/chat/completions", answer);
        app.MapPost("/v1/responses", answer);
        await app.StartAsync();
        await Http.GetAsync(UrlOf(app) + "/");
        return app;
    }

    [Theory]
    [InlineData("refuses", false)]
    [InlineData("refuses", true)]
    [InlineData("hangs up", false)]
    [InlineData("hangs up", true)]
    [InlineData("breaks off", false)]
    [InlineData("breaks off", true)]
    public async Task What_A_Peer_Fails_To_Write_Is_Written_Here(string how, bool stream)
    {
        if (!_run)
        {
            return;
        }
        await using var peer = await FalsePeer(async ctx =>
        {
            Assert.Equal("t", ctx.Request.Headers[ReplyPeers.TicketHeader].ToString());
            if (how == "refuses")
            {
                ctx.Response.StatusCode = 503;
                return;
            }
            if (how == "breaks off")
            {
                ctx.Response.ContentType = stream ? "text/event-stream" : "application/json";
                await ctx.Response.WriteAsync(stream ? "data: {\"cho" : "{\"id\":");   // no whole event
                await ctx.Response.Body.FlushAsync();
            }
            ctx.Abort();
        });
        await using var a = await Start(UrlOf(peer));
        var body = Chat([Say("user", "Hello.")], stream);
        using (a.Busy())
        {
            string got = stream
                ? string.Concat((await Events(a, "/v1/chat/completions", body)).Where(e => e["choices"] is JsonArray { Count: > 0 }).Select(e => (string?)e["choices"]![0]!["delta"]!["content"]))
                : Text(await Ask(a, "/v1/chat/completions", body));
            Assert.Equal(1, a.Count("came_back"));
            Assert.Equal(got, Text(await Ask(a, "/v1/chat/completions", Chat([Say("user", "Hello.")]))));
        }
        await Settled(a);
    }

    /// <summary>The peer opens the stream, as every server does before it reads the prompt, and then fails: the client gets
    /// one whole answer under the id it was given.</summary>
    [Theory]
    [InlineData("chat", 1, false)]
    [InlineData("chat", 1, true)]
    [InlineData("responses", 1, false)]
    [InlineData("responses", 2, false)]
    [InlineData("responses", 2, true)]
    public async Task A_Stream_That_Fails_While_The_Prompt_Is_Read_Is_Written_Here(string api, int opened, bool says)
    {
        if (!_run)
        {
            return;
        }
        await using var peer = await FalsePeer(async ctx =>
        {
            ctx.Response.ContentType = "text/event-stream";
            for (int i = 0; i < opened; i++)
            {
                await ctx.Response.WriteAsync(api == "chat"
                    ? "data: {\"id\":\"theirs\",\"created\":7,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n"
                    : $"event: response.{(i == 0 ? "created" : "in_progress")}\ndata: {{\"type\":\"response.{(i == 0 ? "created" : "in_progress")}\",\"sequence_number\":{i},\"response\":{{\"id\":\"theirs\",\"created_at\":7,\"error\":null}}}}\n\n");
            }
            await ctx.Response.Body.FlushAsync();
            await Task.Delay(100);
            if (says)
            {
                await ctx.Response.WriteAsync("data: {\"error\":{\"message\":\"out of memory\"}}\n\n");
                return;
            }
            ctx.Abort();
        });
        await using var a = await Start(UrlOf(peer));
        string path = api == "chat" ? "/v1/chat/completions" : "/v1/responses";
        var body = api == "chat" ? Chat([Say("user", "Hello.")], stream: true)
            : new JsonObject { ["model"] = "lm", ["input"] = "Hello.", ["temperature"] = 0, ["max_output_tokens"] = 8, ["stream"] = true };
        using (a.Busy())
        {
            var got = await Events(a, path, body);
            Assert.Equal(1, a.Count("came_back"));
            Assert.DoesNotContain(got, e => e["error"] is JsonObject);
            var alone = await Events(a, path, body);   // the peer rests: written here from the start
            Assert.Equal(alone.Count, got.Count);
            if (api == "chat")
            {
                string Said(List<JsonNode> events) => string.Concat(events.Where(e => e["choices"] is JsonArray { Count: > 0 }).Select(e => (string?)e["choices"]![0]!["delta"]!["content"]));
                Assert.All(got, e => Assert.Equal(("theirs", 7L), ((string)e["id"]!, (long)e["created"]!)));
                Assert.Equal(Said(alone), Said(got));
            }
            else
            {
                Assert.Equal(Enumerable.Range(0, got.Count), got.Select(e => (int)e["sequence_number"]!));
                Assert.Equal(alone.Select(e => (string?)e["type"]), got.Select(e => (string?)e["type"]));
                Assert.Equal("theirs", (string)got[^1]["response"]!["id"]!);
                Assert.Equal(alone[^1]["response"]!["usage"]!["output_tokens"]!.ToJsonString(), got[^1]["response"]!["usage"]!["output_tokens"]!.ToJsonString());
            }
        }
        await Settled(a);
    }

    [Fact]
    public async Task A_Stream_That_Breaks_Half_Way_Ends_With_An_Error()
    {
        if (!_run)
        {
            return;
        }
        await using var peer = await FalsePeer(async ctx =>
        {
            ctx.Response.ContentType = "text/event-stream";
            await ctx.Response.WriteAsync("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"It\"},\"finish_reason\":null}]}\n\n");
            await ctx.Response.Body.FlushAsync();
            await Task.Delay(200);
            ctx.Abort();
        });
        await using var a = await Start(UrlOf(peer));
        using (a.Busy())
        {
            var events = await Events(a, "/v1/chat/completions", Chat([Say("user", "Hello.")], stream: true));
            Assert.Equal(2, events.Count);
            Assert.NotNull(events[^1]["error"]);
            Assert.Equal(1, a.Count("broken_off"));
        }
        await Settled(a);
    }

    [Fact]
    public async Task A_Client_That_Leaves_Ends_The_Reply_At_The_Peer()
    {
        if (!_run)
        {
            return;
        }
        var left = new TaskCompletionSource();
        await using var peer = await FalsePeer(async ctx =>
        {
            ctx.RequestAborted.Register(() => left.TrySetResult());
            ctx.Response.ContentType = "text/event-stream";
            await ctx.Response.WriteAsync("data: {\"choices\":[]}\n\n");
            await ctx.Response.Body.FlushAsync();
            await Task.Delay(Timeout.Infinite, ctx.RequestAborted);
        });
        await using var a = await Start(UrlOf(peer));
        using (a.Busy())
        {
            using (var resp = await Post(a.Url, "/v1/chat/completions", Chat([Say("user", "Hello.")], stream: true)))
            {
                using var reader = new StreamReader(await resp.Content.ReadAsStreamAsync());
                Assert.StartsWith("data: ", await reader.ReadLineAsync());
            }
            await left.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal(0, a.Count("broken_off"));   // not the peer's doing
            Assert.True(a.Registry.KvPeers!.Any);
        }
        await Settled(a);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_Peer_That_Does_Not_Answer_In_Time_Is_Still_Asked_For_Conversations(bool gone)
    {
        if (!_run)
        {
            return;
        }
        int asked = 0;
        await using var peer = await FalsePeer(_ => throw new InvalidOperationException("nothing was handed over"), async ctx =>
        {
            Interlocked.Increment(ref asked);
            if (gone)
            {
                ctx.Abort();
                return;
            }
            await Task.Delay(Timeout.Infinite, ctx.RequestAborted);
        });
        await using var a = await Start(UrlOf(peer));
        var alone = Text(await Ask(a, "/v1/chat/completions", Chat([Say("user", "Hello.")])));
        using (a.Busy())
        {
            for (int i = 0; i < 2; i++)   // the second finds the peer resting
            {
                Assert.Equal(alone, Text(await Ask(a, "/v1/chat/completions", Chat([Say("user", "Hello.")]))));
            }
        }
        Assert.Equal((1, 0L), (asked, a.Count("handed")));
        Assert.Equal(!gone, a.Registry.KvPeers!.Any);
        Assert.Equal(gone ? 0 : 1, a.Replies.Describe()["resting"]!.AsArray().Count);
        await Settled(a);
    }

    /// <summary>The state cannot be brought over: the busy server keeps the reply, rather than have a long prompt read again.</summary>
    [Fact]
    public async Task A_Conversation_That_Cannot_Come_Over_Stays()
    {
        if (!_run)
        {
            return;
        }
        var (a, b) = await Pair();
        await using var _ = a;
        await using var __ = b;
        b.Settings.PeerList.Set([]);   // b does not know where to fetch it
        JsonArray talk = [Say("system", Words(150, 1)), Say("user", Words(70, 2))];
        await Ask(a, "/v1/chat/completions", Chat(talk));
        talk.Add(Say("assistant", "It is noted."));
        talk.Add(Say("user", "And now?"));
        using (a.Busy())
        {
            var r = await Ask(a, "/v1/chat/completions", Chat(talk));
            Assert.Equal(0, a.Count("handed"));
            Assert.True(Cached(r) >= KvPeers.LeastGain);
        }
        await Settled(a, b);
    }
}
