using System.Net;
using System.Net.WebSockets;
using System.Text;
using Amql.Manager;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// <c>GET /v1/realtime</c> through the manager: the WebSocket is joined to the instance's own (an echo
/// standing in for amql-server here), with the query passed on, messages both ways and a close passed on;
/// keys as for the other model routes.
/// </summary>
public sealed class ManagerRealtimeTests : IAsyncDisposable
{
    private const string ManagerKey = "manager-key";
    private readonly TempDir _dir = new();
    private WebApplication _manager = null!;
    private WebApplication _instanceServer = null!;
    private Uri _address = null!;

    private async Task Start()
    {
        // The instance: echoes each message with the query it was opened with.
        _instanceServer = WebApplication.CreateSlimBuilder().Build();
        _instanceServer.Urls.Add("http://127.0.0.1:0");
        _instanceServer.UseWebSockets();
        _instanceServer.MapGet("/v1/realtime", async (HttpContext ctx) =>
        {
            using var ws = await ctx.WebSockets.AcceptWebSocketAsync();
            var buffer = new byte[4096];
            while (true)
            {
                var r = await ws.ReceiveAsync(buffer, CancellationToken.None);
                if (r.MessageType == WebSocketMessageType.Close)
                {
                    await ws.CloseAsync(WebSocketCloseStatus.NormalClosure, "bye", CancellationToken.None);
                    return;
                }
                string echo = ctx.Request.QueryString + " " + Encoding.UTF8.GetString(buffer, 0, r.Count);
                await ws.SendAsync(Encoding.UTF8.GetBytes(echo), WebSocketMessageType.Text, true, CancellationToken.None);
            }
        });
        await _instanceServer.StartAsync();
        int port = new Uri(_instanceServer.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First()).Port;

        string path = Path.Combine(_dir.Path, "manager.json");
        File.WriteAllText(path, $$"""
            { "urls": "http://127.0.0.1:0", "data_dir": "data", "api_key": "{{ManagerKey}}", "first_model_port": 8300,
              "models": [{ "id": "a", "path": "containers/a", "served_name": "a-chat", "port": 8301 }] }
            """);
        _manager = ManagerApp.Build(ManagerConfig.Load(path));
        await _manager.StartAsync();
        _address = new Uri(_manager.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
        var instance = _manager.Services.GetRequiredService<ModelPool>().Get("a")!;
        instance.State = ModelState.Ready;
        instance.Port = port;
        instance.Served = ["a-chat"];
    }

    public async ValueTask DisposeAsync()
    {
        await _manager.DisposeAsync();
        await _instanceServer.DisposeAsync();
        _dir.Dispose();
    }

    private Uri Ws(string query) => new UriBuilder(_address) { Scheme = "ws", Path = "/v1/realtime", Query = query }.Uri;

    [Fact]
    public async Task The_Manager_Joins_A_Realtime_Socket_To_The_Instance()
    {
        await Start();
        using var ws = new ClientWebSocket();
        ws.Options.SetRequestHeader("Authorization", "Bearer " + ManagerKey);
        await ws.ConnectAsync(Ws("model=a-chat"), CancellationToken.None);
        var buffer = new byte[4096];
        foreach (string text in new[] { "{\"type\":\"session.update\"}", "{\"type\":\"input_audio_buffer.commit\"}" })
        {
            await ws.SendAsync(Encoding.UTF8.GetBytes(text), WebSocketMessageType.Text, true, CancellationToken.None);
            var r = await ws.ReceiveAsync(buffer, CancellationToken.None);
            Assert.Equal("?model=a-chat " + text, Encoding.UTF8.GetString(buffer, 0, r.Count));
        }
        await ws.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "done", CancellationToken.None);
        var close = await ws.ReceiveAsync(buffer, CancellationToken.None);
        Assert.Equal(WebSocketMessageType.Close, close.MessageType);
    }

    [Fact]
    public async Task The_Manager_Refuses_An_Unknown_Model_Or_No_Key()
    {
        await Start();
        using (var unknown = new ClientWebSocket())
        {
            unknown.Options.SetRequestHeader("Authorization", "Bearer " + ManagerKey);
            unknown.Options.CollectHttpResponseDetails = true;
            await Assert.ThrowsAsync<WebSocketException>(() => unknown.ConnectAsync(Ws("model=nonesuch"), CancellationToken.None));
            Assert.Equal(HttpStatusCode.NotFound, unknown.HttpStatusCode);
        }
        using (var anonymous = new ClientWebSocket())
        {
            anonymous.Options.CollectHttpResponseDetails = true;
            await Assert.ThrowsAsync<WebSocketException>(() => anonymous.ConnectAsync(Ws("model=a-chat"), CancellationToken.None));
            Assert.Equal(HttpStatusCode.Unauthorized, anonymous.HttpStatusCode);
        }
    }
}
