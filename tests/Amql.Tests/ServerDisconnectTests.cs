using System.Net.Sockets;
using System.Text;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// A client that closes its connection cancels the request's token through the server's own pipeline
/// (its logging and API-key middleware included), so work that polls the token at each step, as the
/// generation loop does (GenerationRun.Next), stops at its next step. No model: the endpoint stands in
/// for a reply, after reading the body as the chat endpoints do.
/// </summary>
public sealed class ServerDisconnectTests
{
    [Fact]
    public async Task A_Closed_Connection_Stops_Work_That_Polls_The_Request_Token()
    {
        var outcome = new TaskCompletionSource<(bool Cancelled, long Steps)>(TaskCreationOptions.RunContinuationsAsynchronously);
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var app = ServerApp.Build([], new ServerSettings(ApiKey: "sk-test"));
        app.MapPost("/v1/probe", async (HttpContext ctx) =>
        {
            using var body = await System.Text.Json.JsonDocument.ParseAsync(ctx.Request.Body, cancellationToken: ctx.RequestAborted);
            var cancel = ctx.RequestAborted;
            await Task.Run(() =>
            {
                started.TrySetResult();
                var clock = System.Diagnostics.Stopwatch.StartNew();
                long steps = 0;
                while (!cancel.IsCancellationRequested && clock.Elapsed.TotalSeconds < 20)
                {
                    Thread.Sleep(5);   // one "token"
                    steps++;
                }
                outcome.TrySetResult((cancel.IsCancellationRequested, steps));
            });
            return "done";
        });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        try
        {
            var uri = new Uri(app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
            var clock = System.Diagnostics.Stopwatch.StartNew();
            using (var tcp = new TcpClient())
            {
                await tcp.ConnectAsync(uri.Host, uri.Port);
                var stream = tcp.GetStream();
                const string json = "{\"messages\":[]}";
                string request = $"POST /v1/probe HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer sk-test\r\nContent-Type: application/json\r\n" +
                                 $"Content-Length: {json.Length}\r\n\r\n{json}";
                await stream.WriteAsync(Encoding.ASCII.GetBytes(request));
                await started.Task.WaitAsync(TimeSpan.FromSeconds(10));
            }   // the client gives up and closes the connection
            var (cancelled, _) = await outcome.Task.WaitAsync(TimeSpan.FromSeconds(30));
            Assert.True(cancelled, "the request's token was never cancelled");
            Assert.True(clock.Elapsed < TimeSpan.FromSeconds(10), $"the work went on for {clock.Elapsed}");
        }
        finally
        {
            await app.StopAsync();
            await app.DisposeAsync();
        }
    }
}
