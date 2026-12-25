using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>AMQL Studio served by the server (docs/studio-web-ui.md): its files, who may call from where, what a
/// server and its peers are on the dashboard, and the hour's history. No models, over the wire.</summary>
public sealed class StudioRoutesTests
{
    private sealed class Running(WebApplication app, HttpClient http) : IAsyncDisposable
    {
        public HttpClient Http => http;
        public string Url => http.BaseAddress!.ToString().TrimEnd('/');

        public static async Task<Running> Start(ServerSettings settings, string? key = null)
        {
            var app = ServerApp.Build([], settings);
            app.Urls.Add("http://127.0.0.1:0");
            await app.StartAsync();
            var http = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false })
            {
                BaseAddress = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()),
            };
            if (key is not null)
            {
                http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
            }
            return new Running(app, http);
        }

        public Task StopAsync() => app.StopAsync();

        public async ValueTask DisposeAsync()
        {
            http.Dispose();
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }

    private static HttpRequestMessage Request(HttpMethod method, string path, params (string, string)[] headers)
    {
        var r = new HttpRequestMessage(method, path);
        foreach (var (k, v) in headers)
        {
            r.Headers.TryAddWithoutValidation(k, v);
        }
        return r;
    }

    [Fact]
    public async Task The_page_needs_no_key_and_runs_only_its_own_files()
    {
        await using var s = await Running.Start(new ServerSettings(ApiKey: "sk"));
        using var page = await s.Http.GetAsync("/studio/");
        Assert.Equal(HttpStatusCode.OK, page.StatusCode);
        Assert.Equal("text/html", page.Content.Headers.ContentType!.MediaType);
        string csp = page.Headers.GetValues("Content-Security-Policy").Single();
        Assert.Contains("connect-src 'self';", csp);
        Assert.Contains("script-src 'self';", csp);
        Assert.DoesNotContain("unsafe", csp);
        // Nothing the policy would refuse is in the page: every script and style is a file.
        string html = await page.Content.ReadAsStringAsync();
        Assert.DoesNotMatch(new Regex(@"<script(?![^>]*\ssrc=)|<style|\sstyle=|\son\w+=|https?://"), html);
        Assert.Equal("text/javascript", (await s.Http.GetAsync("/studio/app.js")).Content.Headers.ContentType!.MediaType);

        // Asked for again, it is not sent again.
        using var again = await s.Http.SendAsync(Request(HttpMethod.Get, "/studio/", ("If-None-Match", page.Headers.ETag!.ToString())));
        Assert.Equal(HttpStatusCode.NotModified, again.StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Http.GetAsync("/studio/nothing.js")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Http.GetAsync("/studio/pages/%2e%2e/x")).StatusCode);
        Assert.Equal(HttpStatusCode.MethodNotAllowed, (await s.Http.PostAsync("/studio/", null)).StatusCode);

        var config = (await s.Http.GetFromJsonAsync<JsonObject>("/studio/config.json"))!;
        Assert.True((bool)config["needs_key"]!);
        Assert.DoesNotContain("\"sk\"", config.ToJsonString());
        // What the page shows still needs it.
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Http.GetAsync("/amql/nodes")).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Http.GetAsync("/amql/status/stream")).StatusCode);
    }

    /// <summary>A module that is misnamed or left out of the assembly would only show in a browser.</summary>
    [Fact]
    public async Task Every_file_the_page_asks_for_is_there()
    {
        await using var s = await Running.Start(new ServerSettings());
        string app = await s.Http.GetStringAsync("/studio/app.js");
        var pages = Regex.Matches(app, @"\['(\w+)', '\w+'\]").Select(m => $"pages/{m.Groups[1].Value}.js").ToList();
        Assert.True(pages.Count >= 6, $"app.js lists {pages.Count} pages");
        Assert.Subset(StudioRoutes.FileNames.ToHashSet(), pages.ToHashSet());
        foreach (string file in StudioRoutes.FileNames)
        {
            string text = await s.Http.GetStringAsync("/studio/" + file);
            foreach (Match m in Regex.Matches(text, @"(?:from |src=|href=|new URL\()['""]([^'""#]+)['""]"))
            {
                using var asked = await s.Http.GetAsync(new Uri(new Uri(s.Http.BaseAddress!, "/studio/" + file), m.Groups[1].Value));
                Assert.True(asked.IsSuccessStatusCode, $"{file} asks for {m.Groups[1].Value}");
            }
            Assert.DoesNotContain("innerHTML", text);
        }
    }

    [Fact]
    public async Task A_browser_at_the_root_is_sent_to_the_page_and_an_api_client_is_not()
    {
        await using var s = await Running.Start(new ServerSettings());
        using var browser = await s.Http.SendAsync(Request(HttpMethod.Get, "/", ("Accept", "text/html,application/xhtml+xml,*/*;q=0.8")));
        Assert.Equal(HttpStatusCode.Redirect, browser.StatusCode);
        Assert.Equal("studio/", browser.Headers.Location!.ToString());
        Assert.Equal(HttpStatusCode.NotFound, (await s.Http.SendAsync(Request(HttpMethod.Get, "/", ("Accept", "*/*")))).StatusCode);
    }

    [Fact]
    public async Task Turned_off_there_is_no_page()
    {
        await using var s = await Running.Start(new ServerSettings { Studio = false });
        Assert.Equal(HttpStatusCode.NotFound, (await s.Http.GetAsync("/studio/")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await s.Http.SendAsync(Request(HttpMethod.Get, "/", ("Accept", "text/html")))).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await s.Http.GetAsync("/amql/nodes")).StatusCode);
    }

    [Fact]
    public async Task Only_pages_of_the_origins_named_may_call()
    {
        await using var s = await Running.Start(new ServerSettings(ApiKey: "sk") { StudioOrigins = StudioRoutes.ParseOrigins("http://spark:8000/, HTTP://10.0.0.2:80") });
        (string, string)[] asks = [("Access-Control-Request-Method", "PUT"), ("Access-Control-Request-Headers", "authorization")];
        using var named = await s.Http.SendAsync(Request(HttpMethod.Options, "/v1/models/x", [("Origin", "http://spark:8000"), .. asks]));
        Assert.Equal(HttpStatusCode.NoContent, named.StatusCode);
        Assert.Equal("http://spark:8000", named.Headers.GetValues("Access-Control-Allow-Origin").Single());
        Assert.False(named.Headers.Contains("Access-Control-Allow-Credentials"));
        using var other = await s.Http.SendAsync(Request(HttpMethod.Options, "/v1/models/x", [("Origin", "http://evil:8000"), .. asks]));
        Assert.False(other.Headers.Contains("Access-Control-Allow-Origin"));
        // A refusal can be read by the page too, so that it can ask for the key.
        using var refused = await s.Http.SendAsync(Request(HttpMethod.Get, "/amql/status", ("Origin", "http://10.0.0.2")));
        Assert.Equal(HttpStatusCode.Unauthorized, refused.StatusCode);
        Assert.True(refused.Headers.Contains("Access-Control-Allow-Origin"));
        // And the page may call them.
        Assert.Contains("connect-src 'self' http://spark:8000 http://10.0.0.2;", (await s.Http.GetAsync("/studio/")).Headers.GetValues("Content-Security-Policy").Single());

        await using var none = await Running.Start(new ServerSettings());
        using var refusedAll = await none.Http.SendAsync(Request(HttpMethod.Options, "/v1/models/x", [("Origin", "http://spark:8000"), .. asks]));
        Assert.False(refusedAll.Headers.Contains("Access-Control-Allow-Origin"));
    }

    [Theory]
    [InlineData("*")]
    [InlineData("spark:8000")]
    [InlineData("http://spark:8000/studio")]
    [InlineData("http://*.lan")]
    [InlineData("ftp://spark")]
    [InlineData("http://me:pw@spark")]
    [InlineData("http://spark;script-src *")]
    public void What_is_not_an_origin_is_refused(string text) => Assert.Throws<ArgumentException>(() => StudioRoutes.ParseOrigins(text));

    [Fact]
    public async Task A_server_and_its_peers_are_one_answer()
    {
        await using var peer = await Running.Start(new ServerSettings(ApiKey: "sk"));
        await using var stranger = await Running.Start(new ServerSettings(ApiKey: "another"));
        await using var s = await Running.Start(new ServerSettings(ApiKey: "sk") { Peers = [peer.Url, stranger.Url, "http://127.0.0.1:9"] }, "sk");
        var answer = (await s.Http.GetFromJsonAsync<JsonObject>("/amql/nodes"))!;
        var nodes = answer["nodes"]!.AsArray();
        Assert.Equal(4, nodes.Count);
        Assert.True((bool)nodes[0]!["self"]!);
        Assert.Equal(60, nodes[0]!["history"]!["requests"]!.AsArray().Count);
        Assert.Equal((peer.Url, true, Environment.MachineName), ((string)nodes[1]!["url"]!, (bool)nodes[1]!["reachable"]!, (string)nodes[1]!["host"]!));
        Assert.Equal(60, nodes[1]!["history"]!["requests"]!.AsArray().Count);
        Assert.Equal((false, "it does not take this server's API key"), ((bool)nodes[2]!["reachable"]!, (string)nodes[2]!["error"]!));
        Assert.False((bool)nodes[3]!["reachable"]!);
        Assert.DoesNotContain("\"sk\"", answer.ToJsonString());
        Assert.Single((await s.Http.GetFromJsonAsync<JsonObject>("/amql/nodes?peers=false"))!["nodes"]!.AsArray());
    }

    [Fact]
    public async Task The_stream_gives_the_status_again_and_again_and_ends_with_the_server()
    {
        await using var s = await Running.Start(new ServerSettings());
        using var answer = await s.Http.GetAsync("/amql/status/stream", HttpCompletionOption.ResponseHeadersRead);
        Assert.Equal("text/event-stream", answer.Content.Headers.ContentType!.MediaType);
        using var reader = new StreamReader(await answer.Content.ReadAsStreamAsync());
        for (int i = 0; i < 2; i++)
        {
            string line = (await reader.ReadLineAsync())!;
            Assert.StartsWith("data: ", line);
            Assert.NotNull(JsonNode.Parse(line[6..])!["totals"]);
            Assert.Equal("", await reader.ReadLineAsync());
        }
        // An open page does not hold a shutdown up.
        var clock = System.Diagnostics.Stopwatch.StartNew();
        await s.StopAsync();
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(10), $"{clock.Elapsed}");
    }

    [Fact]
    public void The_hour_rolls_a_minute_at_a_time()
    {
        var start = new DateTime(2026, 12, 25, 10, 0, 5, DateTimeKind.Utc);
        var history = new MinuteHistory();
        for (int i = 0; i < 500; i++)   // more than the recent list holds
        {
            history.Finished(start, 10, failed: i == 0);
        }
        history.Sampled(start, 2, 50, null);
        history.Sampled(start.AddSeconds(15), 4, 70, null);
        history.Finished(start.AddMinutes(1), 7, failed: false);

        var now = history.ToJson(start.AddMinutes(1));
        Assert.Equal((60, 500, 1), (now["requests"]!.AsArray().Count, (int)now["requests"]![58]!, (int)now["requests"]![59]!));
        Assert.Equal((5000L, 1), ((long)now["completion_tokens"]![58]!, (int)now["failures"]![58]!));
        Assert.Equal((3.0, 60.0), ((double)now["active"]![58]!, (double)now["gpu_percent"]![58]!));
        Assert.Null(now["cpu_percent"]![58]);
        Assert.Null(now["gpu_percent"]![59]);

        // An hour after, the first minute is gone; after a gap longer than the window, all of it is, without a call between.
        var later = history.ToJson(start.AddMinutes(60));
        Assert.Equal((1, 0), ((int)later["requests"]![0]!, (int)later["requests"]![59]!));
        Assert.All(history.ToJson(start.AddMinutes(300))["requests"]!.AsArray(), n => Assert.Equal(0, (int)n!));
        history.Finished(start.AddMinutes(120), 1, failed: false);   // the same place in the ring as the first
        Assert.Equal(1, history.ToJson(start.AddMinutes(120))["requests"]!.AsArray().Sum(n => (int)n!));
    }
}
