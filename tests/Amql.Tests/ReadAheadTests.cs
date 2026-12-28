using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>Where a prompt read ahead is marked and how far it is read (no device needed).</summary>
public sealed class ReadAheadMarkTests
{
    // 1 opens a turn; 10 system, 11 user, 12 assistant; 2 ends a turn, 3 is the line after it.
    private static readonly int[] System = [1, 10, 50, 51, 2, 3];
    private static readonly int[] Said = [1, 11, 60, 2, 3, 1, 12, 61, 62, 2, 3];
    private static readonly int[] Draft = [1, 11, 70, 71, 72, 73, 74, 75, 76, 77, 2, 3];
    private static readonly int[] Context = [1, 11, 80, 81, 2, 3];
    private static readonly int[] Reply = [1, 12, 3];

    [Fact]
    public void The_Newest_Messages_Begin_After_The_Last_Reply()
    {
        int[] prompt = [.. System, .. Said, .. Draft, .. Context, .. Reply];
        var (boundary, end) = PromptMark.Ahead(prompt, 1, 11, null, open: false);
        Assert.Equal(System.Length + Said.Length, boundary);
        Assert.Equal(prompt.Length - Reply.Length, end);
    }

    [Fact]
    public void A_New_Conversation_Is_Marked_After_The_System_Block()
    {
        int[] prompt = [.. System, .. Draft, .. Reply];
        Assert.Equal((System.Length, prompt.Length - Reply.Length), PromptMark.Ahead(prompt, 1, 11, null, open: false));
    }

    [Fact]
    public void A_Message_Still_Being_Written_Is_Read_To_Just_Before_Its_Last_Words()
    {
        int[] prompt = [.. System, .. Said, .. Draft, .. Reply];
        var (boundary, end) = PromptMark.Ahead(prompt, 1, 11, null, open: true);
        Assert.Equal(System.Length + Said.Length, boundary);
        int[] longer = [.. System, .. Said, .. Draft[..^3], 99, 98, 97, 2, 3, .. Reply];   // the last word became another
        Assert.True(prompt.AsSpan(0, end).SequenceEqual(longer.AsSpan(0, end)));
        Assert.True(end > boundary);
    }

    [Fact]
    public void A_Short_Message_Leaves_The_History_Alone()
    {
        int[] prompt = [.. System, .. Said, 1, 11, 70, 2, 3, .. Reply];
        Assert.Equal((0, System.Length + Said.Length), PromptMark.Ahead(prompt, 1, 11, null, open: true));
    }

    [Fact]
    public void Only_The_Next_Step_Of_A_Kept_Conversation_May_Make_Room()
    {
        Assert.True(BatchScheduler.GoesOn(6000, 9000));
        Assert.False(BatchScheduler.GoesOn(2000, 9000));   // another conversation with the same system block
        Assert.False(BatchScheduler.GoesOn(0, 1));
    }

    [Fact]
    public void Unknown_Turns_Are_Read_Whole_Or_Not_At_All()
    {
        Assert.Equal((0, 4), PromptMark.Ahead([1, 2, 3, 4, 5], null, null, null, open: false));
        Assert.Equal((0, 0), PromptMark.Ahead([1, 2, 3, 4, 5], null, null, null, open: true));
    }
}

/// <summary>Requests for no tokens over HTTP (BatchScheduler.Prepared.cs).</summary>
[Collection("gpu")]
public sealed class ReadAheadTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly ServerClusterTests.ChatModel _model = new();
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly PrefixDisk _disk = PrefixDisk.Defaults;
    private readonly KvPaging _paging = KvPaging.Defaults;
    private readonly int _slice = BatchScheduler.SliceRows;
    private readonly bool _run;
    private readonly List<string> _log = [];
    private ModelRegistry? _registry;
    private WebApplication? _app;
    private HttpClient? _http;

    public ReadAheadTests(ITestOutputHelper output)
    {
        _output = output;
        CudaShim.Reset();
        _run = CudaShim.Enabled && TextGenerator.BatchingEnabled;
        GpuEngine.RequestedKvFormat = "f32";
        PrefixDisk.Defaults = new PrefixDisk { Enabled = false };
        KvPaging.Defaults = new KvPaging();
        if (!_run)
        {
            output.WriteLine("skipped: no CUDA device or batching off");
        }
    }

    public void Dispose()
    {
        lock (_log)
        {
            _output.WriteLine(string.Join("\n", _log));
        }
        _http?.Dispose();
        _app?.DisposeAsync().AsTask().Wait();
        _registry?.DisposeAsync().AsTask().Wait();
        _model.Dispose();
        GpuEngine.RequestedKvFormat = _kvFormat;
        PrefixDisk.Defaults = _disk;
        KvPaging.Defaults = _paging;
        BatchScheduler.SliceRows = _slice;
        BatchScheduler.ReadDelay = TimeSpan.Zero;
    }

    private BatchScheduler Batch => _registry!.Find("lm")!.Host!.Generator!.Batch!;

    private async Task Start()
    {
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var host = ModelHost.Load("lm", _model.Lm);
        _registry.Add(ModelRegistry.SpecOf(host), host);
        _app = ServerApp.Build(_registry, new ServerSettings(DefaultMaxTokens: 8));
        _app.Urls.Add("http://127.0.0.1:0");
        await _app.StartAsync();
        _http = new HttpClient { BaseAddress = new Uri(_app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()) };
        Batch.Configure(KvPaging.Defaults, null, line =>
        {
            lock (_log)
            {
                _log.Add(line);
            }
        });
    }

    private static string Words(int n, int salt) => string.Join(" ", Enumerable.Range(0, n).Select(i => $"item {i * 7 + salt} is here."));

    private static JsonArray Talk(params string[] said) =>
        new(said.Select((text, i) => (JsonNode?)new JsonObject { ["role"] = i % 2 == 0 ? "user" : "assistant", ["content"] = text }).ToArray());

    private async Task<JsonElement> Post(JsonArray talk, int most, bool open = false, string path = "/v1/chat/completions", CancellationToken cancel = default)
    {
        bool chat = path.EndsWith("completions");
        var body = new JsonObject
        {
            ["model"] = "lm", [chat ? "messages" : "input"] = talk.DeepClone(), [chat ? "max_tokens" : "max_output_tokens"] = most, ["temperature"] = 0,
        };
        if (open)
        {
            body["amql"] = new JsonObject { ["open"] = true };
        }
        using var request = new HttpRequestMessage(HttpMethod.Post, path) { Content = JsonContent.Create(body) };
        request.Headers.Add("X-Session-Affinity", "typing");
        using var response = await _http!.SendAsync(request, cancel);
        string text = await response.Content.ReadAsStringAsync(cancel);
        Assert.True(response.StatusCode == HttpStatusCode.OK, text);
        return JsonDocument.Parse(text).RootElement.Clone();
    }

    private static int Cached(JsonElement answer) => answer.GetProperty("usage").GetProperty("prompt_tokens_details").GetProperty("cached_tokens").GetInt32();
    private static int Prompt(JsonElement answer) => answer.GetProperty("usage").GetProperty("prompt_tokens").GetInt32();
    private static string Text(JsonElement answer) => answer.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;

    private async Task<string> Fresh(JsonArray talk)
    {
        BatchScheduler.PrefixReuse = false;
        try
        {
            return Text(await Post(talk, 8));
        }
        finally
        {
            BatchScheduler.PrefixReuse = true;
        }
    }

    [Fact]
    public async Task The_Request_After_One_For_No_Tokens_Reads_Only_The_Replys_Opening()
    {
        if (!_run)
        {
            return;
        }
        await Start();
        var talk = Talk(Words(60, 1), "Noted.", Words(60, 3));
        string expected = await Fresh(talk);

        var ahead = await Post(talk, 0);
        Assert.Equal("", Text(ahead));
        Assert.Equal("length", ahead.GetProperty("choices")[0].GetProperty("finish_reason").GetString());
        Assert.Equal(0, ahead.GetProperty("usage").GetProperty("completion_tokens").GetInt32());
        Assert.True(ahead.GetProperty("usage").GetProperty("amql").GetProperty("prepared").GetBoolean());

        var real = await Post(talk, 8);
        Assert.InRange(Prompt(real) - Cached(real), 1, 16);
        Assert.Equal(expected, Text(real));
        Assert.Equal(1, Batch.PreparedWhole);
    }

    [Fact]
    public async Task A_Message_Read_As_It_Is_Typed_And_Then_Edited_Keeps_The_History()
    {
        if (!_run)
        {
            return;
        }
        await Start();
        string first = Words(60, 1), draft = Words(80, 5);
        // Three stages of the message, each further on than the last.
        int history = Prompt(await Post(Talk(first, "Noted.", "x"), 0));
        await Post(Talk(first, "Noted.", draft[..200]), 0, open: true);
        await Post(Talk(first, "Noted.", draft[..700]), 0, open: true);
        await Post(Talk(first, "Noted.", draft[..1200]), 0, open: true);

        var sent = Talk(first, "Noted.", draft);
        string expected = Text(await Post(sent, 8));
        // The person goes back and starts the message again: the history is still there.
        await Post(Talk(first, "Noted.", draft[..1200]), 0, open: true);
        var edited = Talk(first, "Noted.", "Something else. " + draft);
        var real = await Post(edited, 8);
        Assert.True(Cached(real) >= history - 32, $"{Cached(real)} of {history} tokens of history reused");
        Assert.Equal(await Fresh(edited), Text(real));
        Assert.Equal(await Fresh(sent), expected);
    }

    [Fact]
    public async Task It_Gives_Way_To_A_Request_For_A_Reply()
    {
        if (!_run)
        {
            return;
        }
        await Start();
        BatchScheduler.SliceRows = 1;   // one prompt chunk
        BatchScheduler.ReadDelay = TimeSpan.FromMilliseconds(400);
        var ahead = Post(Talk(Words(300, 1)), 0);
        for (int i = 0; i < 2000 && !Batch.Reading; i++)
        {
            await Task.Delay(5);
        }
        Assert.True(Batch.Reading);
        var reply = await Post(Talk("Hello there."), 4);
        Assert.True(reply.GetProperty("usage").GetProperty("completion_tokens").GetInt32() > 0);
        var answer = await ahead;
        Assert.False(answer.GetProperty("usage").GetProperty("amql").GetProperty("prepared").GetBoolean());
        Assert.Equal(1, Batch.PreparedGaveWay);
    }

    [Fact]
    public async Task One_That_Ends_While_It_Waits_Gives_Back_What_It_Took_From_Disk()
    {
        if (!_run)
        {
            return;
        }
        await Start();
        using var folder = new TempDir();
        using var store = new KvPageStore(folder.Path, "fp", 1L << 30, 0);
        Batch.Configure(new KvPaging { MinPageTokens = 1, DiskDir = folder.Path }, store, _ => { });
        string history = Words(120, 3);
        await Post(Talk(history), 2);
        Assert.True(Batch.SaveKept() > 0);
        int kept = store.Count;
        Assert.True(kept > 0);

        bool letsIn = BatchScheduler.LetsIn;
        BatchScheduler.LetsIn = false;
        BatchScheduler.SliceRows = 1;   // one prompt chunk
        BatchScheduler.ReadDelay = TimeSpan.FromMilliseconds(400);
        try
        {
            var busy = Post(Talk(Words(300, 9)), 1);
            for (int i = 0; i < 2000 && !Batch.Reading; i++)
            {
                await Task.Delay(5);
            }
            Assert.True(Batch.Reading);
            using var gone = new CancellationTokenSource(150);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Post(Talk(history, "Yes.", "And then?"), 0, cancel: gone.Token));
            await busy;
            for (int i = 0; i < 400 && store.Count < kept; i++)
            {
                await Task.Delay(5);
            }
            Assert.Equal(1, Batch.GoneWaiting);
            Assert.Equal(kept, store.Count);
        }
        finally
        {
            BatchScheduler.LetsIn = letsIn;
            store.Flush();
        }
    }

    [Fact]
    public async Task Responses_Answers_Empty_And_Incomplete_And_Keeps_No_Response()
    {
        if (!_run)
        {
            return;
        }
        await Start();
        var answer = await Post(Talk(Words(20, 1)), 0, path: "/v1/responses");
        Assert.Equal("incomplete", answer.GetProperty("status").GetString());
        Assert.Equal("max_output_tokens", answer.GetProperty("incomplete_details").GetProperty("reason").GetString());
        Assert.Equal(0, answer.GetProperty("output").GetArrayLength());
        Assert.Equal(0, answer.GetProperty("usage").GetProperty("output_tokens").GetInt32());
        using var after = await _http!.PostAsJsonAsync("/v1/responses", new { model = "lm", input = "More.", previous_response_id = answer.GetProperty("id").GetString() });
        Assert.Equal(HttpStatusCode.NotFound, after.StatusCode);
        using var negative = await _http!.PostAsJsonAsync("/v1/responses", new { model = "lm", input = "More.", max_output_tokens = -1 });
        Assert.Equal(HttpStatusCode.BadRequest, negative.StatusCode);
    }
}
