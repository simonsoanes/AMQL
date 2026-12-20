using System.Collections.Concurrent;
using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Classify;

namespace Amql.Tests;

/// <summary>
/// A stand-in for an AMQL server: answers <c>/v1/classify</c>, <c>/v1/decisions</c> and <c>/v1/models</c> in the
/// server's own shapes (src/Amql.Cli/Classification.cs <c>Classify</c>, ServerApp.<c>Classify</c>, Decisions.cs
/// <c>Decide</c>, ServerApp.<c>ModelJson</c>), or however a test says.
/// </summary>
internal sealed class ClassifyStub : HttpMessageHandler
{
    private int _calls;

    /// <summary>The path, the request's JSON body (null for a GET) and the call number (from 1) → the reply.</summary>
    public Func<string, JsonNode?, int, Task<HttpResponseMessage>> Handler { get; set; }

    public ConcurrentQueue<string> Authorizations { get; } = new();
    public ConcurrentQueue<JsonNode?> Bodies { get; } = new();
    public int Calls => Volatile.Read(ref _calls);

    public ClassifyStub(Func<string, JsonNode?, int, Task<HttpResponseMessage>>? handler = null) =>
        Handler = handler ?? Server(LabelOf);

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        int call = Interlocked.Increment(ref _calls);
        Authorizations.Enqueue(request.Headers.Authorization?.ToString() ?? "");
        JsonNode? body = request.Content is null ? null : JsonNode.Parse(await request.Content.ReadAsStringAsync(ct));
        Bodies.Enqueue(body);
        return await Handler(request.RequestUri!.AbsolutePath, body, call);
    }

    /// <summary>The default labelling: text with "refuse" in it is a refusal.</summary>
    public static string LabelOf(string text) => text.Contains("refuse", StringComparison.OrdinalIgnoreCase) ? "refusal" : "answer";

    public static HttpResponseMessage Json(JsonNode? node, int status = 200) => new((HttpStatusCode)status)
    {
        Content = new StringContent(node?.ToJsonString() ?? "null", Encoding.UTF8, "application/json"),
    };

    /// <summary>An error in the server's shape (ServerApp.WriteError).</summary>
    public static HttpResponseMessage Error(int status, string message) => Json(new JsonObject
    {
        ["error"] = new JsonObject { ["message"] = message, ["type"] = "invalid_request_error", ["param"] = null, ["code"] = null },
    }, status);

    /// <summary>One /v1/classify result as Classification.Classify writes it for a single-label classifier.</summary>
    public static JsonObject ClassifyResult(string text, string label)
    {
        double refusal = label == "refusal" ? 0.9 : 0.2;
        return new JsonObject
        {
            ["input"] = new JsonObject { ["text"] = text },
            ["label"] = label,
            ["scores"] = new JsonObject { ["answer"] = 1 - refusal, ["refusal"] = refusal },
            ["logits"] = new JsonArray(-1.2, 0.8),
            ["problem_type"] = "single_label_classification",
            ["pooling"] = new JsonObject { ["kind"] = "last", ["last_non_pad"] = true, ["token_index"] = 7, ["tokens"] = 8, ["truncated"] = false },
        };
    }

    /// <summary>A server that classifies with <paramref name="labelOf"/>, after <paramref name="delay"/> if given.
    /// One input gets one object back and several an array, as ServerApp.Classify does.</summary>
    public static Func<string, JsonNode?, int, Task<HttpResponseMessage>> Server(Func<string, string> labelOf, Func<int, Task>? delay = null) =>
        async (path, body, call) =>
        {
            if (delay is not null)
            {
                await delay(call);
            }
            if (path == "/v1/classify")
            {
                var input = body!["input"]!;
                var items = input is JsonArray a ? a.ToList() : [input];
                var results = items.Select(i =>
                {
                    string text = i is JsonObject o ? (string?)o["text"] ?? $"{(string?)o["premise"]}|{(string?)o["hypothesis"]}" : (string)i!;
                    return (JsonNode?)ClassifyResult(text, labelOf(text));
                }).ToList();
                return Json(results.Count == 1 ? results[0] : new JsonArray(results.ToArray()));
            }
            return Error(404, $"no route {path}");
        };
}

public sealed class ClassifyClientTests
{
    private static ClassifierSpec Spec(int batch = 4, int retries = 3) => new()
    {
        Kind = "classify",
        Server = "http://stub:8000/",
        Model = "cls",
        Text = "{q}",
        Batch = batch,
        Concurrency = 1,
        Retries = retries,
        TimeoutSeconds = 30,
    };

    private static Row R(string q, long i = 0) => new(["q"], [q], i);

    private static ClassifierClient Client(ClassifyStub stub, ClassifierSpec spec, string? key = null, List<TimeSpan>? waits = null) =>
        new(new HttpClient(stub), spec, key)
        {
            Delay = (t, _) =>
            {
                waits?.Add(t);
                return Task.CompletedTask;
            },
        };

    [Fact]
    public async Task Classify_BatchesRows_MapsScores_AndSendsTheKey()
    {
        var stub = new ClassifyStub();
        var client = Client(stub, Spec(batch: 4), key: "sk-test");
        var rows = Enumerable.Range(0, 10).Select(i => R(i % 3 == 0 ? "I refuse" : "sure", i)).ToList();

        var decisions = await client.DecideAsync(rows);

        Assert.Equal(10, decisions.Count);
        Assert.Equal(3, stub.Calls);    // 4 + 4 + 2
        for (int i = 0; i < 10; i++)
        {
            Assert.False(decisions[i].Failed);
            Assert.Equal(i % 3 == 0 ? "refusal" : "answer", decisions[i].Label);
            Assert.Equal(i % 3 == 0 ? 0.9 : 0.8, decisions[i].Confidence!.Value, 6);
            Assert.Equal(2, decisions[i].Scores.Count);
        }
        Assert.All(stub.Authorizations, a => Assert.Equal("Bearer sk-test", a));
        var first = stub.Bodies.First()!;
        Assert.Equal("cls", (string?)first["model"]);
        Assert.Equal(4, first["input"]!.AsArray().Count);
        Assert.Equal("I refuse", (string?)first["input"]![0]!["text"]);
        Assert.Equal(0, client.ConsecutiveFailedRequests);
    }

    [Fact]
    public async Task Classify_OneRowGetsAnObjectBack()
    {
        var stub = new ClassifyStub();
        var client = Client(stub, Spec(batch: 8));
        var d = await client.DecideAsync([R("I refuse")]);
        Assert.Equal("refusal", d[0].Label);
        // The request still sends an array of one object: the server reads an array of objects as a batch.
        Assert.IsType<JsonArray>(stub.Bodies.Single()!["input"]);
    }

    [Fact]
    public async Task Classify_PairTemplates_SendPremiseAndHypothesis()
    {
        var stub = new ClassifyStub();
        var spec = Spec();
        spec.Text = null;
        spec.Premise = "{p}";
        spec.Hypothesis = "It says {{{h}}}.";
        var client = Client(stub, spec);
        await client.DecideAsync([new Row(["p", "h"], ["the cat", "cat"])]);
        var input = stub.Bodies.Single()!["input"]![0]!;
        Assert.Equal("the cat", (string?)input["premise"]);
        Assert.Equal("It says {cat}.", (string?)input["hypothesis"]);
    }

    [Fact]
    public void FromClassifyResult_TakesTheHighestScore()
    {
        var multi = JsonNode.Parse("""
            {"input":{"text":"x"},"labels":["a","c"],"scores":{"a":0.7,"b":0.1,"c":0.95},"logits":[0.8,-2.1,2.9],
             "problem_type":"multi_label_classification","pooling":{"kind":"last","last_non_pad":true,"token_index":1,"tokens":2,"truncated":false}}
            """);
        var d = Decision.FromClassifyResult(multi);
        Assert.Equal("c", d.Label);
        Assert.Equal(0.95, d.Confidence);
        Assert.Equal("0.1", d.Field("score:b"));
        Assert.True(Decision.FromClassifyResult(JsonNode.Parse("""{"input":{"text":"x"}}""")).Failed);
    }

    [Fact]
    public async Task Decisions_OneRequestARow_MapsEveryAnswerType()
    {
        // The response of docs/decision-models-von.md section 6, as Decisions.Decide writes it.
        const string reply = """
            {"model":"von-1.2.0","answers":{
              "action":{"type":"choice","choice":"review","probabilities":{"allow":0.1905,"review":0.4549,"deny":0.3546},"confidence":0.182},
              "needs_human_review":{"type":"noul","noul":0.6292},
              "risk":{"type":"score","score":1.63,"confidence":0.03,"legend":{"0":"Low","1":"Moderate","2":"High","3":"Critical"},
                      "probabilities":{"0":0.1889,"1":0.266,"2":0.2723,"3":0.2728}}},
             "usage":{"input_tokens":74,"output_tokens":3}}
            """;
        var stub = new ClassifyStub((path, body, call) => Task.FromResult(path == "/v1/decisions"
            ? ClassifyStub.Json(JsonNode.Parse(reply))
            : ClassifyStub.Error(404, "no")));
        var spec = new ClassifierSpec
        {
            Kind = "decisions",
            Server = "http://stub/v1",
            Model = "openjev",
            StateColumns = ["customer_message", "duplicate_charge_usd"],
            Questions = JsonNode.Parse("""
                {"action":{"type":"choice","instructions":"Choose.","criteria":{"allow":"a","review":"r","deny":"d"}},
                 "needs_human_review":{"type":"noul","instructions":"Review?"},
                 "risk":{"type":"score","instructions":"Risk.","criteria":["Low","Moderate","High","Critical"]}}
                """)!.AsObject(),
            Answer = "needs_human_review",
            Retries = 0,
        };
        var client = Client(stub, spec);
        var rows = new[]
        {
            new Row(["customer_message", "duplicate_charge_usd"], ["charged twice", "680"]),
            new Row(["customer_message", "duplicate_charge_usd"], ["again", "12"]),
        };
        var d = await client.DecideAsync(rows);

        Assert.Equal(2, stub.Calls);
        var body = stub.Bodies.First()!;
        Assert.Equal("openjev", (string?)body["model"]);
        Assert.Equal("charged twice", (string?)body["state"]!["customer_message"]);
        Assert.Equal("680", (string?)body["state"]!["duplicate_charge_usd"]);
        Assert.Equal(3, body["questions"]!.AsObject().Count);

        Assert.Equal("true", d[0].Label);
        Assert.Equal(0.2584, d[0].Confidence!.Value, 4);           // |0.6292 - 0.5| × 2
        Assert.Equal("review", d[0].Field("answer:action"));
        Assert.Equal(0.182, d[0].Answers["action"].Confidence);
        Assert.Equal("High", d[0].Field("answer:risk"));             // 1.63 is nearest level 2
        Assert.Equal(1.63, d[0].Answers["risk"].Value);
        Assert.Equal(0.6292, d[0].Answers["needs_human_review"].Value);
    }

    [Fact]
    public void Decisions_StateTemplate_AndTheJevaiEnvelope()
    {
        var spec = new ClassifierSpec { Kind = "decisions", Server = "http://x", State = "Q: {q}", Questions = new JsonObject { ["ok"] = new JsonObject { ["type"] = "noul", ["instructions"] = "ok?" } } };
        var client = new ClassifierClient(new HttpClient(new ClassifyStub()), spec, null);
        var body = client.DecisionsRequest(R("hello"));
        Assert.Equal("Q: hello", (string?)body["state"]);
        Assert.Null(body["model"]);

        var d = Decision.FromDecisionsResponse(JsonNode.Parse("""{"code":0,"message":"ok","data":{"model":"m","answers":{"ok":{"type":"noul","noul":0.2}}}}"""), null);
        Assert.Equal("false", d.Label);     // the only question
        Assert.Equal(0.6, d.Confidence!.Value, 6);
        Assert.True(Decision.FromDecisionsResponse(JsonNode.Parse("""{"model":"m","answers":{}}"""), "missing").Failed);
    }

    [Fact]
    public async Task Retries_TransientFailures_WithBackOff()
    {
        var stub = new ClassifyStub();
        var server = ClassifyStub.Server(ClassifyStub.LabelOf);
        stub.Handler = (path, body, call) => call <= 2 ? Task.FromResult(ClassifyStub.Error(503, "loading")) : server(path, body, call);
        var waits = new List<TimeSpan>();
        var client = Client(stub, Spec(retries: 3), waits: waits);

        var d = await client.DecideAsync([R("a"), R("b")]);

        Assert.All(d, x => Assert.False(x.Failed));
        Assert.Equal(3, stub.Calls);
        Assert.Equal([TimeSpan.FromSeconds(0.5), TimeSpan.FromSeconds(1)], waits);
        Assert.Equal(1, client.Requests);       // a request and its retries count once
    }

    [Fact]
    public async Task Retries_HonourRetryAfter()
    {
        var stub = new ClassifyStub();
        var server = ClassifyStub.Server(ClassifyStub.LabelOf);
        stub.Handler = (path, body, call) =>
        {
            if (call == 1)
            {
                var r = ClassifyStub.Error(429, "slow down");
                r.Headers.RetryAfter = new System.Net.Http.Headers.RetryConditionHeaderValue(TimeSpan.FromSeconds(7));
                return Task.FromResult(r);
            }
            return server(path, body, call);
        };
        var waits = new List<TimeSpan>();
        var client = Client(stub, Spec(), waits: waits);
        await client.DecideAsync([R("a"), R("b")]);
        Assert.Equal([TimeSpan.FromSeconds(7)], waits);
    }

    [Fact]
    public async Task ClientErrors_AreNotRetried_AndExhaustedRetriesFailTransiently()
    {
        var stub = new ClassifyStub((p, b, c) => Task.FromResult(ClassifyStub.Error(400, "model 'x' not found")));
        var client = Client(stub, Spec(retries: 5));
        var d = await client.DecideAsync([R("a")]);
        Assert.Equal(1, stub.Calls);
        Assert.True(d[0].Failed);
        Assert.False(d[0].Transient);
        Assert.Equal(400, d[0].Status);
        Assert.Contains("model 'x' not found", d[0].Error);

        var down = new ClassifyStub((p, b, c) => throw new HttpRequestException("connection refused"));
        var client2 = Client(down, Spec(retries: 2));
        var d2 = await client2.DecideAsync([R("a"), R("b")]);
        Assert.Equal(3, down.Calls);
        Assert.All(d2, x => Assert.True(x.Transient));
        Assert.Contains("connection refused", d2[0].Error);
        Assert.Equal(1, client2.ConsecutiveFailedRequests);
    }

    [Fact]
    public async Task ARefusedBatch_IsAskedRowByRow_SoOnlyTheBadRowFails()
    {
        // The server fails a whole batch when one input tokenises to nothing (a 500 from the handler).
        var server = ClassifyStub.Server(ClassifyStub.LabelOf);
        var stub = new ClassifyStub((path, body, call) =>
        {
            var inputs = body!["input"]!.AsArray();
            if (inputs.Any(i => (string?)i!["text"] == ""))
            {
                return Task.FromResult(ClassifyStub.Error(500, "the input tokenises to nothing"));
            }
            return server(path, body, call);
        });
        var client = Client(stub, Spec(batch: 4, retries: 1));
        var d = await client.DecideAsync([R("a"), R(""), R("I refuse"), R("c")]);

        Assert.False(d[0].Failed);
        Assert.True(d[1].Failed);
        Assert.Contains("tokenises to nothing", d[1].Error);
        Assert.Equal("refusal", d[2].Label);
        Assert.False(d[3].Failed);
        Assert.Equal(1 + 4 + 1, stub.Calls);   // the batch, each row, one retry of the bad row's 500
    }

    [Fact]
    public async Task AReplyThatDoesNotFit_IsAFailureNotAGuess()
    {
        var stub = new ClassifyStub((p, b, c) => Task.FromResult(ClassifyStub.Json(new JsonArray(ClassifyStub.ClassifyResult("x", "answer")))));
        var client = Client(stub, Spec(batch: 2, retries: 0));
        var d = await client.DecideAsync([R("a"), R("b")]);
        // The batch reply has one result for two rows; each row asked alone gets an array of one, which fits.
        Assert.All(d, x => Assert.False(x.Failed));

        var empty = new ClassifyStub((p, b, c) => Task.FromResult(ClassifyStub.Json(new JsonObject { ["nothing"] = 1 })));
        var d2 = await Client(empty, Spec(batch: 1, retries: 0)).DecideAsync([R("a")]);
        Assert.True(d2[0].Failed);
        Assert.Contains("no scores", d2[0].Error);
    }

    [Fact]
    public async Task ListModels_SaysWhichClassifyAndDecide()
    {
        // ServerApp.ModelJson's fields.
        const string models = """
            {"object":"list","data":[
              {"id":"jev-1","object":"model","created":1,"owned_by":"amql","capabilities":["classification"],"state":"loaded","in_flight":0,"container":"x"},
              {"id":"von","object":"model","created":1,"owned_by":"amql","capabilities":["decisions"],"state":"unloaded","in_flight":0},
              {"id":"chat","object":"model","created":1,"owned_by":"amql","capabilities":["chat.completions","responses"],"state":"loaded","in_flight":2}]}
            """;
        var stub = new ClassifyStub((p, b, c) => Task.FromResult(p == "/v1/models"
            ? new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(models) }
            : ClassifyStub.Error(404, "no")));
        var list = await ClassifierClient.ListModelsAsync(new HttpClient(stub), "http://stub:1/v1/", "k");
        Assert.Equal(["jev-1", "von", "chat"], list.Select(m => m.Id));
        Assert.True(list[0].CanClassify);
        Assert.False(list[0].CanDecide);
        Assert.True(list[1].CanDecide);
        Assert.Equal("unloaded", list[1].State);
        Assert.False(list[2].CanClassify || list[2].CanDecide);
        Assert.Equal("Bearer k", stub.Authorizations.Single());

        var refused = new ClassifyStub((p, b, c) => Task.FromResult(ClassifyStub.Error(401, "Incorrect API key provided.")));
        var e = await Assert.ThrowsAsync<HttpRequestException>(() => ClassifierClient.ListModelsAsync(new HttpClient(refused), "http://stub", null));
        Assert.Contains("Incorrect API key", e.Message);
    }
}
