using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// A client that drops a request and at once sends the next one for the same conversation (BatchScheduler.Waiting.cs):
/// what it dropped ends at once, a long prompt of somebody else does not hold the next one back, and what was read of a
/// dropped prompt is not read again. Each slice of a prompt is followed by a pause here, so a long one takes seconds.
/// </summary>
[Collection("gpu")]
public sealed class CancelThenResendTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly ServerClusterTests.ChatModel _model = new();
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly PrefixDisk _disk = PrefixDisk.Defaults;
    private readonly KvPaging _paging = KvPaging.Defaults;
    private readonly int _slice = BatchScheduler.SliceRows;
    private readonly ConcurrentQueue<string> _log = new();
    private readonly bool _run;

    public CancelThenResendTests(ITestOutputHelper output)
    {
        _output = output;
        CudaShim.Reset();
        _run = CudaShim.Enabled && TextGenerator.BatchingEnabled;
        GpuEngine.RequestedKvFormat = "f32";
        PrefixDisk.Defaults = new PrefixDisk { Enabled = false };
        KvPaging.Defaults = new KvPaging();
        BatchScheduler.SliceRows = 1;   // one prompt chunk
        if (!_run)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
        }
    }

    public void Dispose()
    {
        _output.WriteLine(string.Join("\n", _log));
        _model.Dispose();
        GpuEngine.RequestedKvFormat = _kvFormat;
        PrefixDisk.Defaults = _disk;
        KvPaging.Defaults = _paging;
        BatchScheduler.SliceRows = _slice;
        BatchScheduler.ReadDelay = TimeSpan.Zero;
        BatchScheduler.LetsIn = true;
    }

    private sealed class Node : IAsyncDisposable
    {
        public required WebApplication App;
        public required ModelRegistry Registry;
        public required HttpClient Http;
        public TextGenerator Generator => Registry.Find("lm")!.Host!.Generator!;
        public BatchScheduler Batch => Generator.Batch!;

        public async ValueTask DisposeAsync()
        {
            Http.Dispose();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private async Task<Node> Start()
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var host = ModelHost.Load("lm", _model.Lm);
        registry.Add(ModelRegistry.SpecOf(host), host);
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 8));
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        var node = new Node
        {
            App = app, Registry = registry,
            Http = new HttpClient { BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()) },
        };
        node.Batch.Configure(KvPaging.Defaults, null, _log.Enqueue);
        return node;
    }

    private static string Words(int n, int salt) => string.Join(" ", Enumerable.Range(0, n).Select(i => $"item {i * 7 + salt} is here."));

    private static readonly GenerationParams Greedy = new(8, 0f, 1f, 0, []);

    private static GenerationResult Say(Node node, List<ChatMessage> talk, CancellationToken cancel = default) =>
        node.Generator.Generate(node.Generator.EncodePrompt(talk, false), Greedy, null, cancel);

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

    private static Task<GenerationResult> Begin(Node node, List<ChatMessage> talk, CancellationToken cancel = default) =>
        Task.Factory.StartNew(() => Say(node, talk, cancel), TaskCreationOptions.LongRunning);

    private static async Task Until(Func<bool> done, string what)
    {
        for (var clock = Stopwatch.StartNew(); !done(); await Task.Delay(5))
        {
            Assert.True(clock.Elapsed < TimeSpan.FromSeconds(30), what);
        }
    }

    private static List<ChatMessage> Long(int salt, int items = 300) => [new("system", "Be brief."), new("user", Words(items, salt))];

    // Sends a chat request and, unless it is given up first, waits for the reply; the time to its first content.
    private static async Task<TimeSpan> Post(Node node, JsonArray messages, bool stream, CancellationToken cancel)
    {
        var clock = Stopwatch.StartNew();
        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
        {
            Content = JsonContent.Create(new JsonObject { ["model"] = "lm", ["messages"] = messages.DeepClone(), ["stream"] = stream, ["max_tokens"] = 4, ["temperature"] = 0 }),
        };
        request.Headers.Add("X-Session-Affinity", "voice");
        using var response = await node.Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancel);
        response.EnsureSuccessStatusCode();
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cancel));
        string text = await reader.ReadToEndAsync(cancel);
        Assert.DoesNotContain("\"error\"", text);
        return clock.Elapsed;
    }

    /// <summary>The case seen on 2026-12-25: a very long prompt is being read, a client drops four requests in a row and
    /// sends a fifth. The four end at once and the fifth is answered while the long prompt is still being read.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Four_Dropped_Requests_And_A_Long_Prompt_Do_Not_Hold_The_Fifth_Back(bool stream)
    {
        if (!_run)
        {
            return;
        }
        await using var node = await Start();
        var expected = ReadWhole(node, Long(1));
        JsonArray talk = [new JsonObject { ["role"] = "user", ["content"] = "Good evening, what is the weather?" }];
        await Post(node, talk, stream, CancellationToken.None);

        BatchScheduler.ReadDelay = TimeSpan.FromMilliseconds(1500);
        BatchScheduler.LetsIn = false;   // the four wait, as they did
        var other = Begin(node, Long(1));
        await Until(() => node.Batch.Reading, "the long prompt is never read");
        for (int i = 0; i < 4; i++)
        {
            using var gone = new CancellationTokenSource(150);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Post(node, talk, stream, gone.Token));
        }
        await Until(() => _log.Count(l => l.Contains("while it waited")) == 4, "a dropped request still waits");
        Assert.False(other.IsCompleted);
        Assert.Equal(4, Interlocked.Read(ref node.Batch.GoneWaiting));
        var ended = _log.Where(l => l.Contains("while it waited")).ToList();
        Assert.All(ended, l => Assert.InRange(int.Parse(System.Text.RegularExpressions.Regex.Match(l, @"stopped (\d+) ms").Groups[1].Value), 0, 250));

        BatchScheduler.LetsIn = true;
        talk.Add(new JsonObject { ["role"] = "assistant", ["content"] = "Noted." });
        talk.Add(new JsonObject { ["role"] = "user", ["content"] = "Are you there?" });
        var took = await Post(node, talk, stream, CancellationToken.None);
        _output.WriteLine($"the fifth took {took.TotalMilliseconds:F0} ms");
        Assert.False(other.IsCompleted, "the long prompt was read to its end first");
        Assert.True(node.Batch.LetInBeside > 0);
        BatchScheduler.ReadDelay = TimeSpan.Zero;
        Assert.Equal(expected, (await other).Tokens.ToArray());   // read around the others, and the same
    }

    /// <summary>A prompt dropped part way is gone on from where its reading stopped, and so is the conversation whose kept
    /// state it had taken.</summary>
    [Fact]
    public async Task What_Was_Read_Of_A_Dropped_Prompt_Is_Not_Read_Again()
    {
        if (!_run)
        {
            return;
        }
        await using var node = await Start();
        var talk = Long(2, 150);
        var expected = ReadWhole(node, talk);
        int chunk = node.Batch.Engine.PromptChunkRows;

        BatchScheduler.ReadDelay = TimeSpan.FromMilliseconds(300);
        using (var gone = new CancellationTokenSource())
        {
            var dropped = Begin(node, talk, gone.Token);
            await Until(() => node.Batch.Reading, "the prompt is never read");
            gone.Cancel();
            Assert.Equal("cancelled", (await dropped).FinishReason);
        }
        Assert.Equal(1, node.Batch.PartKept);
        BatchScheduler.ReadDelay = TimeSpan.Zero;
        var again = Say(node, talk);
        Assert.True(again.CachedTokens >= chunk, $"{again.CachedTokens} tokens reused");
        Assert.Equal(expected, again.Tokens.ToArray());

        // The next turn takes the kept conversation and is dropped: the one after it still finds the conversation.
        int whole = node.Generator.EncodePrompt(talk, false).Length;
        talk.Add(new("assistant", "It is noted."));
        talk.Add(new("user", Words(120, 5)));
        expected = ReadWhole(node, talk);
        BatchScheduler.ReadDelay = TimeSpan.FromMilliseconds(300);
        using (var gone = new CancellationTokenSource())
        {
            var dropped = Begin(node, talk, gone.Token);
            await Until(() => node.Batch.Reading, "the next turn is never read");
            gone.Cancel();
            Assert.Equal("cancelled", (await dropped).FinishReason);
        }
        BatchScheduler.ReadDelay = TimeSpan.Zero;
        again = Say(node, talk);
        Assert.True(again.CachedTokens > whole / 2, $"{again.CachedTokens} of {whole} tokens reused");
        Assert.Equal(expected, again.Tokens.ToArray());
    }

    /// <summary>A client that leaves while the last of its prompt is read, or while its reply runs, with its next request
    /// already waiting: no reply is begun or gone on with, and the waiting request goes on from what was read.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task The_Next_Request_Waiting_Already_Goes_On_From_What_Was_Dropped_Late(bool replying)
    {
        if (!_run)
        {
            return;
        }
        await using var node = await Start();
        var talk = Long(6, 150);
        var expected = ReadWhole(node, talk);
        int whole = node.Generator.EncodePrompt(talk, false).Length;
        using var gone = new CancellationTokenSource();
        Task<GenerationResult>? next = null;
        // On the batch thread, so nothing runs between the leaving and the next request's arrival.
        void Leave()
        {
            gone.Cancel();
            next = Begin(node, talk);
            SpinWait.SpinUntil(() => node.Batch.Queue > 0, 5000);
        }
        BatchScheduler.OnRead = replying ? null : at =>
        {
            if (at == whole && next is null)
            {
                Leave();
            }
        };
        BatchScheduler.OnBegun = !replying ? null : () =>
        {
            if (next is null)
            {
                Leave();
            }
        };
        try
        {
            var dropped = await Begin(node, talk, gone.Token);
            Assert.Equal("cancelled", dropped.FinishReason);
            Assert.Empty(dropped.Tokens);
            var again = await next!;
            Assert.True(again.CachedTokens > whole / 2, $"{again.CachedTokens} of {whole} tokens reused");
            Assert.Equal(expected, again.Tokens.ToArray());
            Assert.Contains(_log, l => l.Contains(replying ? "while it replied" : "while its prompt was read"));
        }
        finally
        {
            (BatchScheduler.OnRead, BatchScheduler.OnBegun) = (null, null);
        }
    }

    /// <summary>Prompts read in shared passes: the short one answers while the long one is read, and one that is dropped
    /// takes nobody with it.</summary>
    [Fact]
    public async Task One_Dropped_Of_Several_Read_Together_Ends_Alone()
    {
        if (!_run)
        {
            return;
        }
        await using var node = await Start();
        List<ChatMessage>[] talks = [[new("user", "A short one.")], Long(3), Long(4)];
        var expected = talks.Select(t => ReadWhole(node, t)).ToArray();
        BatchScheduler.ReadDelay = TimeSpan.FromMilliseconds(400);
        BatchScheduler.LetsIn = false;   // all three wait for the first and come in together
        var first = Begin(node, Long(5));
        await Until(() => node.Batch.Reading, "the first prompt is never read");
        using var gone = new CancellationTokenSource();
        var all = talks.Select((t, i) => Begin(node, t, i == 2 ? gone.Token : default)).ToArray();
        await first;
        Assert.Equal(expected[0], (await all[0]).Tokens.ToArray());
        Assert.False(all[1].IsCompleted, "the short prompt waited for the long one");
        gone.Cancel();
        Assert.Equal("cancelled", (await all[2]).FinishReason);
        BatchScheduler.ReadDelay = TimeSpan.Zero;
        Assert.Equal(expected[1], (await all[1]).Tokens.ToArray());
    }
}
