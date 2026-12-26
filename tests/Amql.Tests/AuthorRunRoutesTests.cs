using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>Authoring runs on a server (<c>/amql/author-runs</c>): recorded replies, no model and no GPU.</summary>
public sealed class AuthorRunRoutesTests : IAsyncLifetime
{
    private readonly TempDir _dir = new();
    private WebApplication _app = null!;
    private ModelRegistry _registry = null!;
    private HttpClient _http = null!;

    private string Runs => Path.Combine(_dir.Path, "runs");

    private static string Example(string file) => EntailTests.RepoFile("examples", "entail-author", file);

    public async Task InitializeAsync()
    {
        _registry = new ModelRegistry(new LocalModelLoader(warm: false));
        _app = ServerApp.Build(_registry, new ServerSettings(ApiKey: "k", DefaultMaxTokens: 8) { TrainRuns = Runs });
        _app.Urls.Add("http://127.0.0.1:0");
        await _app.StartAsync();
        string url = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(url) };
        _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "k");
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        await _app.StopAsync();
        await _app.DisposeAsync();
        await _registry.DisposeAsync();
        _dir.Dispose();
    }

    private async Task<(HttpStatusCode Code, JsonObject Body)> Send(HttpMethod method, string path, JsonObject? body = null)
    {
        using var req = new HttpRequestMessage(method, path);
        if (body is not null)
            req.Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        using var res = await _http.SendAsync(req);
        string text = await res.Content.ReadAsStringAsync();
        return (res.StatusCode, text.Length > 0 && text.TrimStart().StartsWith('{') ? JsonNode.Parse(text)!.AsObject() : new JsonObject { ["text"] = text });
    }

    private async Task<JsonObject> Finished(string name)
    {
        for (int i = 0; i < 300; i++)
        {
            var (_, info) = await Send(HttpMethod.Get, "/amql/author-runs/" + name);
            if (!(bool)info["going"]!)
                return info;
            await Task.Delay(100);
        }
        throw new TimeoutException(name);
    }

    [Fact]
    public async Task ARunGoesFromContractToExportOverTheApi()
    {
        var start = new JsonObject
        {
            ["contract"] = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json"))),
            ["responses"] = File.ReadAllText(Example("entry_permission.replies.jsonl")), ["search"] = "off",
        };
        var (code, _) = await Send(HttpMethod.Post, "/amql/author-runs/ep", start);
        Assert.Equal(HttpStatusCode.Created, code);
        var info = await Finished("ep");
        Assert.Equal("qualified", (string?)info["status"]);
        Assert.Equal("unblocked(anyvalid(a,b),c)", (string?)info["plan"]);

        var (_, attempts) = await Send(HttpMethod.Get, "/amql/author-runs/ep/attempts");
        Assert.Equal(3, (int)attempts["total"]!);
        var (_, program) = await Send(HttpMethod.Get, "/amql/author-runs/ep/program");
        Assert.Contains("program author_entry_permission_", (string?)program["text"]);

        // A second POST with a contract is refused; the list shows the run.
        Assert.Equal(HttpStatusCode.Conflict, (await Send(HttpMethod.Post, "/amql/author-runs/ep", start)).Code);
        var (_, list) = await Send(HttpMethod.Get, "/amql/author-runs");
        Assert.Single(list["data"]!.AsArray());

        var (exportCode, export) = await Send(HttpMethod.Post, "/amql/author-runs/ep/export");
        Assert.Equal(HttpStatusCode.OK, exportCode);
        Assert.False((bool)export["active"]!);
        Assert.Equal("structured-only", (string?)export["training_handoff"]!["status"]);
        Assert.Equal(HttpStatusCode.Conflict, (await Send(HttpMethod.Post, "/amql/author-runs/ep/export")).Code); // only to a new folder

        Assert.Equal(HttpStatusCode.OK, (await Send(HttpMethod.Delete, "/amql/author-runs/ep")).Code);
        Assert.Equal(HttpStatusCode.NotFound, (await Send(HttpMethod.Get, "/amql/author-runs/ep")).Code);
    }

    /// <summary>However a look at a run falls against its end, it never reads as cut off.</summary>
    [Fact]
    public async Task ARunThatFinishesWhileItIsLookedAtIsNotInterrupted()
    {
        for (int run = 0; run < 12; run++)
        {
            string path = "/amql/author-runs/r" + run;
            var (code, _) = await Send(HttpMethod.Post, path, new JsonObject
            {
                ["contract"] = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json"))),
                ["responses"] = File.ReadAllText(Example("entry_permission.replies.jsonl")), ["search"] = "off",
            });
            Assert.Equal(HttpStatusCode.Created, code);
            var last = await Task.WhenAll(Enumerable.Range(0, 4).Select(async _ =>
            {
                var limit = DateTime.UtcNow.AddSeconds(30);
                while (DateTime.UtcNow < limit)
                {
                    var (_, info) = await Send(HttpMethod.Get, path);   // at once again: the moment is short
                    if (!(bool)info["going"]!)
                    {
                        return (string?)info["status"];
                    }
                }
                throw new TimeoutException(path);
            }));
            Assert.All(last, status => Assert.Equal("qualified", status));
        }
    }

    [Fact]
    public async Task BadRequestsAreRefusedBeforeARunStarts()
    {
        var bad = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json")))!.AsObject();
        bad["checker"]!["values"] = JsonNode.Parse("[0,1]");
        var (code, body) = await Send(HttpMethod.Post, "/amql/author-runs/bad", new JsonObject { ["contract"] = bad, ["responses"] = "" });
        Assert.Equal(HttpStatusCode.BadRequest, code);
        Assert.Contains("not valid", body.ToJsonString());
        Assert.Equal(HttpStatusCode.BadRequest, (await Send(HttpMethod.Post, "/amql/author-runs/x",
            new JsonObject { ["contract"] = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json"))) })).Code); // no proposer
        Assert.Equal(HttpStatusCode.NotFound, (await Send(HttpMethod.Post, "/amql/author-runs/y",
            new JsonObject { ["contract"] = JsonNode.Parse(File.ReadAllText(Example("entry_permission.json"))), ["over"] = "missing" })).Code);
        Assert.Equal(HttpStatusCode.BadRequest, (await Send(HttpMethod.Post, "/amql/author-runs/z", new JsonObject { ["oops"] = 1 })).Code);
    }

    [Fact]
    public async Task TheRoutesAreMcpTools()
    {
        var names = McpCatalog.All.Select(r => r.Name).ToHashSet();
        foreach (var tool in new[] { "list_author_runs", "start_author_run", "get_author_run", "get_author_run_attempts", "get_author_run_program",
                     "stop_author_run", "export_author_run", "delete_author_run" })
            Assert.Contains(tool, names);
        await Task.CompletedTask;
    }
}
