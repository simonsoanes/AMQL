using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Cli;
using Amql.Inference;
using Amql.Vindex3;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>When a peer is asked for a conversation, and when it is left alone: scripted peers and a clock of the test's.</summary>
public class KvPeersTests
{
    private sealed class Clock : TimeProvider
    {
        public DateTimeOffset Now = DateTimeOffset.UnixEpoch.AddYears(50);
        public override DateTimeOffset GetUtcNow() => Now;
    }

    private sealed class Script(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> reply) : HttpMessageHandler
    {
        public readonly List<string> Calls = new();

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancel)
        {
            lock (Calls)
            {
                Calls.Add(request.RequestUri!.Host + " " + request.RequestUri.AbsolutePath.Split('/')[^1]);
            }
            return reply(request, cancel);
        }
    }

    /// <summary>A body that comes at so many bytes a second.</summary>
    private sealed class Trickle(long length, double perSecond) : Stream
    {
        private long _at;
        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancel = default)
        {
            int n = (int)Math.Min(Math.Min(buffer.Length, 1 << 20), length - _at);
            await Task.Delay(TimeSpan.FromSeconds(n / perSecond), cancel);
            _at += n;
            return n;
        }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => _at; set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override long Seek(long o, SeekOrigin s) => throw new NotSupportedException();
        public override void SetLength(long v) => throw new NotSupportedException();
        public override void Write(byte[] b, int o, int c) => throw new NotSupportedException();
    }

    private static HttpResponseMessage Found(int mark, long bytes) => new(HttpStatusCode.OK)
    {
        Content = new StringContent(new JsonObject { ["mark"] = mark, ["bytes"] = bytes }.ToJsonString(), Encoding.UTF8, "application/json"),
    };

    private static HttpResponseMessage State(long bytes, double perSecond = 1e12)
    {
        var content = new StreamContent(new Trickle(bytes, perSecond));
        content.Headers.ContentLength = bytes;
        return new HttpResponseMessage(HttpStatusCode.OK) { Content = content };
    }

    private static bool IsFind(HttpRequestMessage r) => r.RequestUri!.AbsolutePath.EndsWith("/find", StringComparison.Ordinal);

    private static KvPeers Peers(Script script, Clock clock, params string[] urls) => new(() => urls, "k", () => script, clock);

    private static Task<(int Mark, ChunkedBuffer State, string Peer)?> Ask(KvPeers peers, int prompt = 4000, int have = 0, double speed = 1000,
        CancellationToken cancel = default) => peers.FetchAsync("key", new int[prompt], have, false, speed, null, cancel);

    [Fact]
    public async Task The_Peer_That_Keeps_Most_Sends_It()
    {
        var script = new Script((r, _) => Task.FromResult(IsFind(r) ? Found(r.RequestUri!.Host == "a" ? 1500 : 3000, 5000) : State(5000)));
        using var peers = Peers(script, new Clock(), "http://a:1", "http://b:1");
        var got = await Ask(peers);
        Assert.Equal((3000, 5000L, "http://b:1"), (got!.Value.Mark, got.Value.State.Length, got.Value.Peer));
        Assert.Contains("b state", script.Calls);
        Assert.DoesNotContain("a state", script.Calls);
    }

    [Fact]
    public async Task A_Small_Gain_Is_Not_Fetched()
    {
        var script = new Script((r, _) => Task.FromResult(IsFind(r) ? Found(3000, 5000) : State(5000)));
        using var peers = Peers(script, new Clock(), "http://a:1");
        Assert.Null(await Ask(peers, have: 2500));       // 500 tokens more
        Assert.Equal(["a find"], script.Calls);
        Assert.Null(await Ask(peers, have: 3500));       // 500 tokens left to read: not worth a question
        Assert.Single(script.Calls);
    }

    [Fact]
    public async Task A_Peer_That_Does_Not_Answer_Rests_Longer_Each_Time()
    {
        bool answers = false;
        var script = new Script(async (r, cancel) =>
        {
            if (!answers)
            {
                await Task.Delay(Timeout.Infinite, cancel);
            }
            return IsFind(r) ? Found(3000, 5000) : State(5000);
        });
        var clock = new Clock();
        using var peers = Peers(script, clock, "http://a:1");
        var took = System.Diagnostics.Stopwatch.StartNew();
        Assert.Null(await Ask(peers));
        Assert.InRange(took.Elapsed.TotalSeconds, 0.1, 3);   // a tenth of the four seconds the prompt takes to read
        Assert.False(peers.Any);
        Assert.Null(await Ask(peers));
        Assert.Single(script.Calls);                          // not asked again

        clock.Now += TimeSpan.FromSeconds(31);
        Assert.Null(await Ask(peers));
        Assert.Equal(2, script.Calls.Count);
        clock.Now += TimeSpan.FromSeconds(31);                // the second rest is 60 s
        Assert.False(peers.Any);
        clock.Now += TimeSpan.FromSeconds(30);
        answers = true;
        Assert.NotNull(await Ask(peers));
        answers = false;                                      // it answered: the count starts again
        Assert.Null(await Ask(peers));
        clock.Now += TimeSpan.FromSeconds(31);
        Assert.True(peers.Any);
    }

    [Fact]
    public async Task One_Dead_Peer_Does_Not_Keep_The_Other_From_Sending()
    {
        var script = new Script(async (r, cancel) =>
        {
            if (r.RequestUri!.Host == "dead")
            {
                throw new HttpRequestException("refused");
            }
            await Task.Yield();
            return IsFind(r) ? Found(3000, 5000) : State(5000);
        });
        using var peers = Peers(script, new Clock(), "http://dead:1", "http://b:1");
        Assert.Equal("http://b:1", (await Ask(peers))!.Value.Peer);
        Assert.Equal("http://b:1", (await Ask(peers))!.Value.Peer);
        Assert.Single(script.Calls, c => c.StartsWith("dead", StringComparison.Ordinal));
    }

    [Fact]
    public async Task A_Slow_Transfer_Is_Given_Up_And_Its_Speed_Remembered()
    {
        const long Size = 40 << 20;
        double speed = 10e6;
        var script = new Script((r, _) => Task.FromResult(IsFind(r) ? Found(3000, Size) : State(Size, speed)));
        var clock = new Clock();
        using var peers = Peers(script, clock, "http://a:1");
        // 3,000 tokens at 3,000 a second: half a second allowed, and 40 MiB at 10 MB/s takes four.
        Assert.Null(await Ask(peers, speed: 3000));
        Assert.Equal(["a find", "a state"], script.Calls);
        Assert.False(peers.Any);
        clock.Now += TimeSpan.FromSeconds(31);
        Assert.Null(await Ask(peers, speed: 3000));
        Assert.Equal(["a find", "a state", "a find"], script.Calls);   // asked, and what it has takes too long
        Assert.True(peers.Any);                                        // which is no failure
        // Read far slower, the same transfer is worth its time.
        Assert.NotNull(await Ask(peers, speed: 100));
        // The speed is measured again in the end.
        speed = 1e12;
        clock.Now += TimeSpan.FromMinutes(11);
        Assert.NotNull(await Ask(peers, speed: 3000));
    }

    [Fact]
    public async Task A_Client_That_Leaves_Is_Not_The_Peers_Failure()
    {
        var script = new Script(async (r, cancel) =>
        {
            await Task.Delay(Timeout.Infinite, cancel);
            return Found(0, 0);
        });
        using var peers = Peers(script, new Clock(), "http://a:1");
        using var gone = new CancellationTokenSource(50);
        Assert.Null(await Ask(peers, prompt: 100000, cancel: gone.Token));
        Assert.True(peers.Any);
    }

    [Theory]
    [InlineData(HttpStatusCode.NotFound, false)]
    [InlineData(HttpStatusCode.Unauthorized, false)]
    [InlineData(HttpStatusCode.ServiceUnavailable, true)]   // of a state: it has no memory to send it now
    [InlineData(HttpStatusCode.NoContent, true)]            // it has gone since
    public async Task What_A_Refusal_Means(HttpStatusCode status, bool askedAgain)
    {
        var script = new Script((r, _) => Task.FromResult(askedAgain && IsFind(r) ? Found(3000, 5000) : new HttpResponseMessage(status)));
        using var peers = Peers(script, new Clock(), "http://a:1");
        Assert.Null(await Ask(peers));
        Assert.Equal(askedAgain, peers.Any);
    }

    [Fact]
    public async Task A_State_Cut_Short_Is_Not_Used()
    {
        var script = new Script((r, _) =>
        {
            if (IsFind(r))
            {
                return Task.FromResult(Found(3000, 5000));
            }
            var content = new StreamContent(new MemoryStream(new byte[1000]));
            content.Headers.ContentLength = 5000;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = content });
        });
        using var peers = Peers(script, new Clock(), "http://a:1");
        Assert.Null(await Ask(peers));
        Assert.False(peers.Any);
    }
}

/// <summary>Two or three servers side by side over one model: a conversation begun on one goes on at another without being
/// read again, with the reply it would have had, and survives the server that had it being replaced.</summary>
[Collection("gpu")]
public sealed class KvPeersServerTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly ServerClusterTests.ChatModel _model = new();
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly PrefixDisk _disk = PrefixDisk.Defaults;
    private readonly (string?, bool, bool, KvPaging) _paging = (KvPaging.DiskRoot, KvPaging.DiskEnabled, KvPaging.RestartEnabled, KvPaging.Defaults);
    private readonly bool _run;

    public KvPeersServerTests(ITestOutputHelper output)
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
        public BatchScheduler Batch => Host.Generator!.Batch!;
        public ModelHost Host => Registry.Find("lm")!.Host!;
        public JsonObject Status => Registry.KvPeers!.Describe();

        public async ValueTask DisposeAsync()
        {
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private async Task<Node> Start(string? key = "secret", params string[] peers)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var host = ModelHost.Load("lm", _model.Lm);
        registry.Add(ModelRegistry.SpecOf(host), host);
        var settings = new ServerSettings(DefaultMaxTokens: 8) { ApiKey = key, PeerList = new PeerList(peers) };
        var app = ServerApp.Build(registry, settings);
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        return new Node
        {
            App = app, Registry = registry, Settings = settings,
            Url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First(),
        };
    }

    private static string Words(int n, int salt) => string.Join(" ", Enumerable.Range(0, n).Select(i => $"item {i * 7 + salt} is here."));

    private static readonly GenerationParams Greedy = new(8, 0f, 1f, 0, Array.Empty<string>());

    private static GenerationResult Say(Node node, List<ChatMessage> talk) =>
        node.Host.Generator!.Generate(node.Host.Generator.EncodePrompt(talk, false), Greedy, null, CancellationToken.None);

    private static int[] ReadWhole(Node node, List<ChatMessage> talk)
    {
        BatchScheduler.PrefixReuse = false;
        try
        {
            return Say(node, talk).Tokens.ToArray();
        }
        finally
        {
            BatchScheduler.PrefixReuse = true;
        }
    }

    private static List<ChatMessage> Talk(int salt, int system = 1) => [new("system", Words(150, system)), new("user", Words(70, salt))];

    private static void Next(List<ChatMessage> talk, int salt)
    {
        talk.Add(new("assistant", "It is noted."));
        talk.Add(new("user", Words(30, salt)));
    }

    [Theory]
    [InlineData("f32")]
    [InlineData("nvfp4")]
    public async Task A_Conversation_Goes_On_At_Any_Server(string kv)
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = kv;
        await using var a = await Start();
        await using var b = await Start("secret", a.Url);
        a.Settings.PeerList.Set([b.Url]);
        Assert.Equal(a.Batch.PeerKey, b.Batch.PeerKey);
        var nodes = new[] { a, b };
        var talk = Talk(2);
        int before = Say(a, talk).CachedTokens;
        Assert.Equal(0, before);
        // Round robin: each turn at the other server, whose own copy is a turn behind.
        for (int turn = 1; turn <= 3; turn++)
        {
            int last = nodes[0].Host.Generator!.EncodePrompt(talk, false).Length;
            Next(talk, 10 * turn);
            var node = nodes[turn % 2];
            var r = Say(node, talk);
            _output.WriteLine($"{kv} turn {turn}: {r.CachedTokens} of {r.PromptTokens} tokens; {node.Status.ToJsonString()}");
            if (turn == 1)
            {
                Assert.True(r.CachedTokens >= KvPeers.LeastGain && r.CachedTokens > last - 64, $"{r.CachedTokens} of {last}");
                Assert.Equal(1, (long)b.Status["fetched"]!);
                Assert.Equal(1, (long)a.Status["sent"]!);
                // It stays where it was, too.
                Assert.Equal(r.CachedTokens, a.Batch.Offer(node.Host.Generator!.EncodePrompt(talk, false), false).Mark);
            }
            Assert.Equal(ReadWhole(node, talk), r.Tokens);
        }
        // Another conversation under the same system prompt starts from the earlier mark.
        Say(a, Talk(5));
        await using var c = await Start("secret", a.Url);
        var other = Say(c, Talk(77));
        _output.WriteLine($"another conversation: {other.CachedTokens} tokens");
        Assert.True(other.CachedTokens >= KvPeers.LeastGain);
        Assert.Equal(ReadWhole(c, Talk(77)), other.Tokens);
    }

    /// <summary>A conversation whose first server took up a shorter one's sequence, which keeps fewer exact rows than
    /// this prompt would be given: the peer goes on in the layout it was saved in, and holds the same bytes.</summary>
    [Fact]
    public async Task A_Conversation_Begun_In_A_Shorter_Ones_Sequence_Goes_On_At_A_Peer()
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = "nvfp4";
        await using var a = await Start();
        await using var b = await Start("secret", a.Url);
        Say(a, [new("system", "Be brief."), new("user", "Hello.")]);
        List<ChatMessage> talk = [new("system", "Be brief."), new("user", Words(200, 3))];
        Assert.True(Say(a, talk).CachedTokens > 0);
        Next(talk, 10);
        var prompt = a.Host.Generator!.EncodePrompt(talk, false);
        var offer = a.Batch.Offer(prompt, false);
        var sent = await a.Batch.ExportAsync(a.Batch.PeerKey, prompt[..offer.Mark], false, CancellationToken.None);
        var r = Say(b, talk);
        _output.WriteLine($"{r.CachedTokens} of {r.PromptTokens} tokens");
        Assert.Equal(offer.Mark, r.CachedTokens);
        Assert.Equal(Say(a, talk).Tokens, r.Tokens);
        // Kept there under the earlier mark now.
        var held = await b.Batch.ExportAsync(b.Batch.PeerKey, prompt[..offer.Mark], false, CancellationToken.None);
        Assert.Equal(Bytes(sent!), Bytes(held!));
    }

    /// <summary>Conversations that wait and begin alike hold the common rows once: each goes on with the reply it would
    /// have had, a peer can still have one, and the blocks go with the last that holds them.</summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("nvfp4")]
    public async Task Waiting_Conversations_Share_Their_Common_Rows(string kv)
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = kv;
        var was = (BatchScheduler.ShareAfter, BatchScheduler.ShareTokens);
        try
        {
            (BatchScheduler.ShareAfter, BatchScheduler.ShareTokens) = (TimeSpan.Zero, 1024);
            await using var a = await Start();
            List<ChatMessage> Of(int salt) => [new("system", Words(180, 1)), new("user", Words(70, salt))];
            var talks = new[] { Of(2), Of(300), Of(600) };
            foreach (var talk in talks)
            {
                Say(a, talk);
            }
            int shared = a.Host.Generator!.EncodePrompt(talks[0], false).AsSpan().CommonPrefixLength(a.Host.Generator.EncodePrompt(talks[1], false)) / GpuEngine.BlockRows;
            Assert.True(shared >= 2, $"{shared} blocks in common");
            await Until(() => a.Batch.Engine.SharedBlocks is { Blocks: > 0 } s && s.Unshared - s.Bytes >= 2 * shared * (s.Bytes / s.Blocks), "the three share");
            var (blocks, bytes, unshared) = a.Batch.Engine.SharedBlocks;
            _output.WriteLine($"{kv}: {blocks} blocks, {bytes} bytes for {unshared}");

            // A peer takes one that is in blocks; it stays there.
            await using var b = await Start("secret", a.Url);
            Next(talks[2], 40);
            var there = Say(b, talks[2]);
            Assert.True(there.CachedTokens > 1024);
            Assert.Equal(ReadWhole(b, talks[2]), there.Tokens.ToArray());
            Assert.Equal(blocks, a.Batch.Engine.SharedBlocks.Blocks);

            foreach (var talk in talks[..2])
            {
                Next(talk, 50);
                var r = Say(a, talk);
                Assert.True(r.CachedTokens > 1024, $"{r.CachedTokens}");
                Assert.Equal(ReadWhole(a, talk), r.Tokens.ToArray());
            }
            // A new conversation under the same prompt starts from its end.
            Assert.True(Say(a, Of(900)).CachedTokens > 1024);
        }
        finally
        {
            (BatchScheduler.ShareAfter, BatchScheduler.ShareTokens) = was;
        }
    }

    /// <summary>A long prompt read by two servers, half the layers each: the reply is the one a server alone writes, the
    /// sequence can be gone on from, and a peer that is busy, not set to help or gone leaves the prompt to this one.</summary>
    [Fact]
    public async Task A_Long_Prompt_Is_Read_By_Two_Servers()
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = "nvfp4";
        await using var a = await Start();
        await using var b = await Start("secret", a.Url);
        a.Settings.PeerList.Set([b.Url]);
        var (from, one) = (BatchScheduler.SplitFrom, BatchScheduler.OneServer);
        int chunk = a.Batch.Engine.PromptChunkRows;
        (BatchScheduler.SplitFrom, BatchScheduler.OneServer) = (0, false);
        void Set(Node node, bool on) => node.Host.Apply(ModelSettings.Empty.With([KeyValuePair.Create("split_prompts", (JsonNode?)on)]));
        List<ChatMessage> Long(int salt) => [new("system", "Be brief."), new("user", Words(250, salt))];
        try
        {
            Assert.True(a.Host.Generator!.EncodePrompt(Long(1), false).Length > 2 * chunk + 64, $"chunks of {chunk}");
            var alone = ReadWhole(a, Long(1));
            Assert.Equal(0, a.Batch.SplitReads);   // off as shipped

            Set(a, true);
            Assert.Equal(alone, ReadWhole(a, Long(1)));
            Assert.Equal(0, a.Batch.SplitReads);   // the peer is not set to help

            Set(b, true);
            Assert.Equal(alone, ReadWhole(a, Long(1)));
            Assert.Equal((1, 1), (a.Batch.SplitReads, b.Batch.SplitHelped));
            Assert.True(a.Batch.SplitTokens >= 2 * chunk && a.Batch.SplitTokens == b.Batch.SplitHelpedTokens, $"{a.Batch.SplitTokens}");

            // Kept, and gone on from.
            var talk = Long(2);
            var expected = ReadWhole(b, talk);
            Assert.Equal(expected, Say(a, talk).Tokens.ToArray());
            Next(talk, 5);
            var next = Say(a, talk);
            Assert.True(next.CachedTokens > 2 * chunk);
            Assert.Equal(ReadWhole(b, talk), next.Tokens.ToArray());

            // A peer that is slower than this server alone, or stops part way: its layers are read here and nothing changes.
            var grace = BatchScheduler.SplitGrace;
            try
            {
                BatchScheduler.HelpDelay = TimeSpan.FromSeconds(3);
                BatchScheduler.SplitGrace = TimeSpan.FromSeconds(0.5);
                Assert.Equal(alone, ReadWhole(a, Long(1)));
                Assert.Equal(1, a.Batch.SplitLost);
                _output.WriteLine(a.Status.ToJsonString());
            }
            finally
            {
                (BatchScheduler.HelpDelay, BatchScheduler.SplitGrace) = (TimeSpan.Zero, grace);
            }

            // The peer goes away: read here.
            long reads = a.Batch.SplitReads;
            await b.App.StopAsync();
            Assert.Equal(alone, ReadWhole(a, Long(1)));
            Assert.Equal(reads, a.Batch.SplitReads);
        }
        finally
        {
            (BatchScheduler.SplitFrom, BatchScheduler.OneServer) = (from, one);
        }
    }

    /// <summary>While two servers read a prompt together: a short request is let in and answered, and when the long one's
    /// client leaves it ends at the next chunk, both servers are free again and nothing it left behind is wrong.</summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("nvfp4")]
    public async Task A_Prompt_Read_By_Two_Servers_Is_Given_Up(string kv)
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = kv;
        await using var a = await Start();
        await using var b = await Start("secret", a.Url);
        a.Settings.PeerList.Set([b.Url]);
        var (from, one) = (BatchScheduler.SplitFrom, BatchScheduler.OneServer);
        foreach (var node in new[] { a, b })
        {
            node.Host.Apply(ModelSettings.Empty.With([KeyValuePair.Create("split_prompts", (JsonNode?)true)]));
        }
        List<ChatMessage> talk = [new("system", "Be brief."), new("user", Words(300, 1))], brief = [new("user", "A short one.")];
        try
        {
            var (expected, short_) = (ReadWhole(b, talk), ReadWhole(b, brief));
            (BatchScheduler.SplitFrom, BatchScheduler.OneServer) = (0, false);
            BatchScheduler.ReadDelay = TimeSpan.FromMilliseconds(400);
            using var gone = new CancellationTokenSource();
            var dropped = Task.Factory.StartNew(() => a.Host.Generator!.Generate(a.Host.Generator.EncodePrompt(talk, false), Greedy, null, gone.Token), TaskCreationOptions.LongRunning);
            await Until(() => a.Batch.Reading, "the prompt is never read");
            Assert.Equal(short_, (await Task.Run(() => Say(a, brief))).Tokens.ToArray());
            Assert.False(dropped.IsCompleted);
            Assert.Equal(1, a.Batch.LetInBeside);
            var clock = System.Diagnostics.Stopwatch.StartNew();
            gone.Cancel();
            Assert.Equal("cancelled", (await dropped).FinishReason);
            Assert.InRange(clock.ElapsedMilliseconds, 0, 1500);
            Assert.Equal(0, a.Batch.SplitReads);   // it was given up in the shared read
            await Until(() => !b.Batch.Helping, "the peer goes on helping");
            BatchScheduler.ReadDelay = TimeSpan.Zero;
            Assert.Equal(expected, Say(a, talk).Tokens.ToArray());
            Assert.Equal(1, a.Batch.SplitReads);   // the peer was free again
        }
        finally
        {
            BatchScheduler.ReadDelay = TimeSpan.Zero;
            (BatchScheduler.SplitFrom, BatchScheduler.OneServer) = (from, one);
        }
    }

    /// <summary>A prompt read by two servers stops at a restart point when what follows is shared too: nothing between the
    /// two reads is read by one server alone, and a rewritten prompt reads on from the point. A shorter one is read in one go.</summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("nvfp4")]
    public async Task A_Shared_Prompt_Keeps_A_Point_Only_Between_Two_Shared_Reads(string kv)
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = kv;
        var was = (BatchScheduler.SplitFrom, BatchScheduler.OneServer, BatchScheduler.RestartAt, BatchScheduler.RestartRoom, BatchScheduler.RestartGain);
        await using var a = await Start();
        await using var b = await Start("secret", a.Url);
        a.Settings.PeerList.Set([b.Url]);
        int chunk = a.Batch.Engine.PromptChunkRows, point = 2 * chunk;
        List<ChatMessage> Talk(int first, int last) => [new("system", "Be brief."), new("user", Words(first, 1)), new("assistant", "It is noted."), new("user", Words(30, last))];
        List<ChatMessage> Rewritten(int first, int last)   // the first message is another from four fifths on
        {
            var talk = Talk(first, last);
            string said = talk[1].Content!;
            talk[1] = talk[1] with { Content = said[..(said.Length * 4 / 5)] + " changed" };
            return talk;
        }
        int Length(List<ChatMessage> talk) => a.Host.Generator!.EncodePrompt(talk, false).Length;
        try
        {
            (BatchScheduler.SplitFrom, BatchScheduler.OneServer) = (0, false);
            (BatchScheduler.RestartAt, BatchScheduler.RestartRoom, BatchScheduler.RestartGain) = ([100, point, 100_000], 64, 64);
            foreach (var node in new[] { a, b })
            {
                node.Host.Apply(ModelSettings.Empty.With([KeyValuePair.Create("split_prompts", (JsonNode?)true)]));
            }
            using (var http = new HttpClient())   // see A_Peer_With_The_Start_Is_Handed_The_Rest
            {
                await http.GetAsync(b.Url + "/health");
            }

            // (A read is shared up to the last message, about 300 tokens here.) Too little after the point: one read, all the whole chunks, no point.
            int words = 60;
            while (Length(Talk(words, 3)) < point + chunk + 400)
            {
                words += 5;
            }
            Assert.True(Length(Talk(words, 3)) < point + 2 * chunk);
            Say(a, Talk(words, 3));
            Assert.Equal((1, 3 * chunk), (a.Batch.SplitReads, a.Batch.SplitTokens));
            Assert.Equal(0, Say(a, Rewritten(words, 700)).CachedTokens);

            // Enough on both sides: two reads that together are all the whole chunks, and the point between them.
            while (Length(Talk(words, 3)) < point + 2 * chunk + 400)
            {
                words += 5;
            }
            var (reads, tokens) = (a.Batch.SplitReads, a.Batch.SplitTokens);
            var one = Talk(words, 5);
            var first = Say(a, one);
            Assert.Equal((2, 4 * chunk), (a.Batch.SplitReads - reads, a.Batch.SplitTokens - tokens));
            var changed = Rewritten(words, 900);
            var after = Say(a, changed);
            Assert.Equal(point, after.CachedTokens);
            Assert.Equal(0, a.Batch.SplitLost);
            Assert.Equal(ReadWhole(b, one), first.Tokens);
            Assert.Equal(ReadWhole(b, changed), after.Tokens);
        }
        finally
        {
            (BatchScheduler.SplitFrom, BatchScheduler.OneServer, BatchScheduler.RestartAt, BatchScheduler.RestartRoom, BatchScheduler.RestartGain) = was;
        }
    }

    private static readonly string Session = KvSession.Hash("one"), Other = KvSession.Hash("two");

    private static GenerationResult Say(Node node, List<ChatMessage> talk, string? session) =>
        node.Host.Generator!.Generate(node.Host.Generator.EncodePrompt(talk, false), Greedy with { Session = session }, null, CancellationToken.None);

    private static async Task Until(Func<bool> done, string what)
    {
        for (int i = 0; i < 500 && !done(); i++)
        {
            await Task.Delay(20);
        }
        Assert.True(done(), what);
    }

    private static string Show(Node node) => string.Join(", ", node.Batch.KeptCopies.Select(k => $"{k.MarkedAt}{(k.Passed ? " passed" : "")}"));

    /// <summary>Taking turns at two servers: each has its own copy extended with the other's rows alone, and lets it go when
    /// the conversation stays with the other.</summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("nvfp4")]
    public async Task Each_Server_Extends_Its_Copy_And_Lets_Go_Of_It(string kv)
    {
        if (!_run)
        {
            return;
        }
        GpuEngine.RequestedKvFormat = kv;
        await using var a = await Start();
        await using var b = await Start("secret", a.Url);
        a.Settings.PeerList.Set([b.Url]);
        using (var http = new HttpClient())   // see A_Peer_With_The_Start_Is_Handed_The_Rest
        {
            await http.GetAsync(a.Url + "/health");
        }
        var nodes = new[] { a, b };
        List<ChatMessage> talk = [new("system", Words(30, 1)), new("user", Words(60, 2))];
        Say(a, talk, Session);
        for (int turn = 1; turn <= 2; turn++)
        {
            talk.Add(new("assistant", "It is noted."));
            talk.Add(new("user", Words(90, 100 * turn)));
            var node = nodes[turn % 2];
            long whole = nodes[(turn + 1) % 2].Batch.Offer(node.Host.Generator!.EncodePrompt(talk, false), false).Bytes;
            long before = (long)node.Status["fetched_bytes"]!;
            var r = Say(node, talk, Session);
            long came = (long)node.Status["fetched_bytes"]! - before;
            _output.WriteLine($"{kv} turn {turn}: {r.CachedTokens} of {r.PromptTokens} tokens, {came} of {whole} bytes; a: {Show(a)}; b: {Show(b)}");
            Assert.True(turn == 1 ? came == whole : came > 0 && came < whole * 0.8, $"{came} of {whole}");
            Assert.Single(node.Batch.KeptCopies);   // extended, not beside the old one
            Assert.Equal(ReadWhole(node, talk), r.Tokens);
        }
        var saved = BatchScheduler.PassedAfter;
        try
        {
            await Until(() => b.Batch.KeptCopies.Any(k => k.Passed), "b does not hear that a went on");
            Assert.All(a.Batch.KeptCopies, k => Assert.False(k.Passed));
            BatchScheduler.PassedAfter = TimeSpan.Zero;
            await Until(() => b.Batch.KeptCopies.Length == 0, "b keeps a copy the conversation left");
            Assert.Single(a.Batch.KeptCopies);
        }
        finally
        {
            BatchScheduler.PassedAfter = saved;
        }
    }

    /// <summary>An update hands the peer the rows it does not have, when it has the start.</summary>
    [Fact]
    public async Task A_Peer_With_The_Start_Is_Handed_The_Rest()
    {
        if (!_run)
        {
            return;
        }
        await using var b = await Start();
        await using var a = await Start("secret", b.Url);
        // The first request a test process makes can take longer than a peer is given to answer.
        using (var http = new HttpClient())
        {
            await http.GetAsync(b.Url + "/health");
        }
        a.Settings.PeerList.Set([]);
        var talk = Talk(2);
        Say(b, talk);
        Say(a, talk);
        a.Settings.PeerList.Set([b.Url]);
        for (int turn = 0; turn < 2; turn++)
        {
            Next(talk, turn + 20);
            Say(a, talk, Session);
        }
        Assert.Single(b.Batch.KeptCopies);
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        a.Batch.Configure(KvPaging.Defaults, null, log.Enqueue);
        Assert.Equal(1, await a.Registry.HandConversationsToPeersAsync(TimeSpan.FromSeconds(10)));
        _output.WriteLine(string.Join("\n", log));
        Assert.Contains(log, l => l.Contains(" to ") && l.Contains("for a peer"));
        Assert.Single(b.Batch.KeptCopies);
        Next(talk, 90);
        int length = a.Host.Generator!.EncodePrompt(talk, false).Length;
        var r = Say(b, talk, Session);
        Assert.True(r.CachedTokens > length - 600, $"{r.CachedTokens} of {length}");
        Assert.Equal(ReadWhole(b, talk), r.Tokens);
    }

    [Fact]
    public async Task What_A_Conversation_Left_Is_Dropped_And_Its_Branches_Stay()
    {
        if (!_run)
        {
            return;
        }
        await using var a = await Start();
        List<ChatMessage> Open(int words, int salt) => [new("system", "Be brief."), new("user", Words(words, salt))];
        var main = Open(230, 1);
        Say(a, main, Session);
        // Short calls under the same conversation, and another conversation: the long one stays.
        for (int i = 0; i < 4; i++)
        {
            Say(a, Open(40, 50 + i), Session);
            Say(a, Open(240, 70 + i), Other);
        }
        _output.WriteLine(Show(a));
        int Length(List<ChatMessage> t) => a.Host.Generator!.EncodePrompt(t, false).Length;
        bool Has(List<ChatMessage> t, bool passed) => a.Batch.KeptCopies.Any(k => k.Passed == passed && Math.Abs(k.MarkedAt - Length(t)) < 24);
        Assert.True(Has(main, passed: false));
        // Its history rewritten once: the old one is its second branch still. Twice: it has been left.
        var second = Open(180, 2);
        Say(a, second, Session);
        Assert.True(Has(main, passed: false), Show(a));
        var third = Open(170, 3);
        Say(a, third, Session);
        _output.WriteLine(Show(a));
        Assert.True(Has(main, passed: true), Show(a));
        Assert.True(Has(second, passed: false) && Has(third, passed: false), Show(a));
        // Used again before it goes, it is one of the branches again.
        Next(main, 9);
        Assert.True(Say(a, main, Session).CachedTokens > 0);
        Assert.True(Has(main, passed: false), Show(a));
        // The same requests without a name: nothing is told apart, nothing is dropped.
        await using var plain = await Start();
        Say(plain, Open(300, 1));
        Say(plain, Open(200, 2));
        Say(plain, Open(190, 3));
        Assert.Equal(3, plain.Batch.KeptCopies.Length);
        Assert.DoesNotContain(plain.Batch.KeptCopies, k => k.Passed);
    }

    [Fact]
    public void A_Conversation_Is_Named_By_Its_Header()
    {
        var headers = new Microsoft.AspNetCore.Http.HeaderDictionary();
        Assert.Null(KvSession.Of(headers));
        headers["X-Conversation-Id"] = "c";
        Assert.Equal(KvSession.Hash("c"), KvSession.Of(headers));
        headers["X-Session-Affinity"] = " s ";
        Assert.Equal(KvSession.Hash("s"), KvSession.Of(headers));
        Assert.True(KvSession.IsHash(KvSession.Hash("s")));
        Assert.False(KvSession.IsHash("s"));
    }

    private static byte[] Bytes(Stream state)
    {
        var copy = new MemoryStream();
        state.CopyTo(copy);
        return copy.ToArray();
    }

    [Fact]
    public async Task State_Made_Otherwise_Is_Not_Offered()
    {
        if (!_run)
        {
            return;
        }
        await using var a = await Start();
        Say(a, Talk(2));
        GpuEngine.RequestedKvFormat = "fp16";
        await using var b = await Start("secret", a.Url);
        Assert.NotEqual(a.Batch.PeerKey, b.Batch.PeerKey);
        Assert.Equal(0, Say(b, Talk(2)).CachedTokens);
        Assert.Equal(0, (long)b.Status["fetched"]!);
    }

    [Fact]
    public async Task Another_Key_Gets_Nothing_And_The_Reply_Still_Comes()
    {
        if (!_run)
        {
            return;
        }
        await using var a = await Start();
        Say(a, Talk(2));
        await using var b = await Start("another", a.Url);
        Assert.Equal(0, Say(b, Talk(2)).CachedTokens);
        Assert.False(b.Registry.KvPeers!.Any);
        using var http = new HttpClient();
        foreach (string what in new[] { "find", "state", "hold", "passed" })
        {
            using var resp = await http.PostAsync($"{a.Url}/amql/kv/{what}?key={a.Batch.PeerKey}", new ByteArrayContent(new byte[8]));
            Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
        }
    }

    /// <summary>The preferred server is busy: its running replies go on, and are the same, while states are copied off it.</summary>
    [Fact]
    public async Task A_Busy_Server_Sends_What_It_Keeps()
    {
        if (!_run)
        {
            return;
        }
        await using var a = await Start();
        await using var b = await Start("secret", a.Url);
        var talks = Enumerable.Range(0, 4).Select(i => Talk(100 + i)).ToArray();
        foreach (var t in talks)
        {
            Say(a, t);
        }
        var g = a.Host.Generator!;
        var busy = g.EncodePrompt([new("system", Words(20, 5)), new("user", Words(200, 6))], false);
        var p = new GenerationParams(200, 0f, 1f, 0, Array.Empty<string>());
        var alone = g.Generate(busy, p, null, CancellationToken.None).Tokens.ToArray();
        using var stop = new CancellationTokenSource();
        int replies = 0;
        var load = Enumerable.Range(0, 3).Select(_ => Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                Assert.Equal(alone, g.Generate(busy, p, null, CancellationToken.None).Tokens);
                Interlocked.Increment(ref replies);
            }
        })).ToArray();
        try
        {
            foreach (var t in talks)
            {
                Next(t, 7);
            }
            var got = await Task.WhenAll(talks.Select(t => Task.Run(() => Say(b, t))));
            _output.WriteLine($"cached {string.Join(", ", got.Select(r => r.CachedTokens))}; {replies} replies meanwhile; {b.Status.ToJsonString()}");
            // Each whole conversation, or at the least another's system prompt already here.
            Assert.All(got, r => Assert.True(r.CachedTokens > 0));
            Assert.True((long)b.Status["fetched"]! >= 1);
        }
        finally
        {
            stop.Cancel();
        }
        await Task.WhenAll(load);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task An_Update_Leaves_Conversations_With_A_Peer_And_Else_On_Disk(bool peerUp)
    {
        if (!_run)
        {
            return;
        }
        KvPaging.RestartEnabled = true;
        string folder = Path.Combine(_model.Lm, "kv-cache");
        int Files() => Directory.Exists(folder) ? Directory.GetFiles(folder, "*.kvpage").Length : 0;
        var b = await Start();
        await using var _b = b;
        if (!peerUp)
        {
            await b.App.StopAsync();
        }
        var talks = new[] { Talk(2), Talk(3, system: 4) };
        await using (var old = await Start("secret", b.Url))
        {
            foreach (var t in talks)
            {
                Say(old, t);
            }
            // As SelfUpdate does once drained.
            int handed = await old.Registry.HandConversationsToPeersAsync(TimeSpan.FromSeconds(10));
            int saved = old.Registry.SaveConversationsForHandover();
            _output.WriteLine($"peer up {peerUp}: {handed} with the peer, {saved} on disk");
            Assert.Equal(peerUp ? (2, 0, 0) : (0, 2, 2), (handed, saved, Files()));
            Assert.Equal(0, await old.Registry.HandConversationsToPeersAsync(TimeSpan.FromSeconds(10)));
        }
        await using var next = await Start("secret", b.Url);
        foreach (var t in talks)
        {
            Next(t, 9);
            var r = Say(next, t);
            Assert.True(r.CachedTokens >= 512, $"{r.CachedTokens} tokens carried over");
            Assert.Equal(ReadWhole(next, t), r.Tokens);
        }
        if (peerUp)
        {
            Assert.True((long)next.Status["fetched"]! >= 1);
            // The peer goes on from them itself, too.
            var t = Talk(3, system: 4);
            Next(t, 11);
            Assert.True(Say(b, t).CachedTokens >= 512);
        }
    }

    [Theory]
    [InlineData(0L)]
    [InlineData(1L << 30)]
    public async Task Over_The_Memory_Limit_Requests_Take_Turns_And_The_Minimum_Stays(long minimum)
    {
        if (!_run)
        {
            return;
        }
        List<ChatMessage>[] talks = [.. Enumerable.Range(1, 6).Select(i => Talk(i * 3, system: i))];
        int[][] expected;
        await using (var plain = await Start())
        {
            expected = [.. talks.Select(t => ReadWhole(plain, t))];
        }
        long total = GpuEngine.DeviceMemoryTotal();
        if (GpuEngine.DeviceMemoryAvailable() is var free && (free < total / 4 || free > total * 0.995))
        {
            return;   // something else holds the device, or nothing is measured
        }
        // A floor just above what is free now: over the limit, with more than half the margin left.
        KvPaging.Defaults = new KvPaging { MemoryLimit = 1 - Math.Min(0.999, 1.3 * free / total), GpuMinimumBytes = minimum };
        await using var node = await Start();
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        node.Batch.Configure(KvPaging.Defaults, null, log.Enqueue);
        var got = new int[talks.Length][];
        await Task.WhenAll(talks.Select((t, i) => Task.Factory.StartNew(() => got[i] = Say(node, t).Tokens.ToArray(), TaskCreationOptions.LongRunning)))
            .WaitAsync(TimeSpan.FromSeconds(60));
        _output.WriteLine($"{free >> 20} of {total >> 20} MiB free\n" + string.Join("\n", log));
        Assert.Equal(expected, got);
        Assert.Contains(log, l => l.Contains("waits for the running ones"));
        Assert.Equal(minimum == 0, log.Any(l => l.Contains("the memory limit;")));
        Next(talks[5], 5);
        Assert.Equal(minimum > 0, Say(node, talks[5]).CachedTokens > 0);
    }

    [Fact]
    public async Task A_Peer_Without_Room_Is_Left_As_It_Is()
    {
        if (!_run)
        {
            return;
        }
        KvPaging.Defaults = new KvPaging { GpuBudgetBytes = 1 };
        await using var b = await Start();
        KvPaging.Defaults = new KvPaging();
        await using var a = await Start("secret", b.Url);
        Say(a, Talk(2));
        Assert.Equal(0, await a.Registry.HandConversationsToPeersAsync(TimeSpan.FromSeconds(10)));
        Assert.True(a.Registry.KvPeers!.Any);   // no room is no failure
        var talk = Talk(2);
        Next(talk, 5);
        Assert.True(Say(a, talk).CachedTokens >= KvPeers.LeastGain);   // still here
    }
}
