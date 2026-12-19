using System.Net.WebSockets;

namespace Amql.Manager;

/// <summary>
/// <c>GET /v1/realtime</c> through the manager: the client's WebSocket is accepted here and joined to
/// one on the instance that serves <c>?model=</c> (started on demand, as the model routes do), and
/// messages are passed both ways unchanged until either side closes. The instance counts as in use for
/// the whole session. One instance serves a session: a realtime session that composes a transcription,
/// a chat and a speech model needs all three on the instance named.
/// </summary>
internal static class RealtimeForwarding
{
    public static void Map(WebApplication app, ModelPool pool, string instanceKey)
    {
        app.UseWebSockets(new WebSocketOptions { KeepAliveInterval = TimeSpan.FromSeconds(30) });
        app.MapGet("/v1/realtime", (HttpContext ctx) => ForwardAsync(ctx, pool, instanceKey));
    }

    private static async Task ForwardAsync(HttpContext ctx, ModelPool pool, string instanceKey)
    {
        if (!ctx.WebSockets.IsWebSocketRequest)
        {
            ctx.Response.StatusCode = 400;
            await ctx.Response.WriteAsJsonAsync(ManagerApp.Error("/v1/realtime is a WebSocket: connect with an Upgrade: websocket request", "invalid_request_error"), ManagerApp.Json);
            return;
        }
        string? model = ctx.Request.Query["model"].FirstOrDefault() is { Length: > 0 } m ? m : null;
        var keyed = ctx.Items[instanceKey] as ModelInstance;
        var instance = model is null ? keyed ?? (pool.All.Count == 1 ? pool.All.First() : null) : pool.Resolve(model);
        if (instance is null)
        {
            ctx.Response.StatusCode = 404;
            await ctx.Response.WriteAsJsonAsync(ManagerApp.Error(model is null ? "name the instance's model with ?model=" : $"no model '{model}'", "model_not_found"), ManagerApp.Json);
            return;
        }
        if (keyed is not null && keyed != instance)
        {
            ctx.Response.StatusCode = 403;
            await ctx.Response.WriteAsJsonAsync(ManagerApp.Error($"this key is for '{keyed.Entry.ServedName ?? keyed.Entry.Id}', not '{model}'", "forbidden"), ManagerApp.Json);
            return;
        }
        if (instance.State != ModelState.Ready)
        {
            if (!instance.Entry.StartOnDemand || !await pool.StartAsync(instance.Entry.Id, ctx.RequestAborted))
            {
                ctx.Response.StatusCode = 503;
                await ctx.Response.WriteAsJsonAsync(ManagerApp.Error($"model '{instance.Entry.Id}' is not running", "model_not_running"), ManagerApp.Json);
                return;
            }
        }

        using var use = pool.Use(instance);
        using var upstream = new ClientWebSocket();
        foreach (string protocol in ctx.WebSockets.WebSocketRequestedProtocols.Where(p => p == "realtime"))
        {
            upstream.Options.AddSubProtocol(protocol);
        }
        try
        {
            await upstream.ConnectAsync(new Uri($"ws://127.0.0.1:{instance.Port}/v1/realtime{ctx.Request.QueryString}"), ctx.RequestAborted);
        }
        catch (WebSocketException e)
        {
            // The instance refused the upgrade (an unknown model, say): its reason is in its log.
            ctx.Response.StatusCode = 502;
            await ctx.Response.WriteAsJsonAsync(ManagerApp.Error($"model '{instance.Entry.Id}' refused the session: {e.Message}", "upstream_refused"), ManagerApp.Json);
            return;
        }
        using var client = await ctx.WebSockets.AcceptWebSocketAsync(upstream.SubProtocol);
        using var done = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
        var up = PumpAsync(client, upstream, done);
        var down = PumpAsync(upstream, client, done);
        await Task.WhenAny(up, down);
        done.Cancel();
        await Task.WhenAll(up.ContinueWith(_ => { }), down.ContinueWith(_ => { }));
    }

    /// <summary>Passes messages from one socket to the other; a close is passed on and ends both directions.</summary>
    private static async Task PumpAsync(WebSocket from, WebSocket to, CancellationTokenSource done)
    {
        var buffer = new byte[64 * 1024];
        try
        {
            while (!done.IsCancellationRequested)
            {
                var result = await from.ReceiveAsync(buffer, done.Token);
                if (result.MessageType == WebSocketMessageType.Close)
                {
                    if (to.State is WebSocketState.Open or WebSocketState.CloseReceived)
                    {
                        await to.CloseOutputAsync(result.CloseStatus ?? WebSocketCloseStatus.NormalClosure, result.CloseStatusDescription, CancellationToken.None);
                    }
                    return;
                }
                await to.SendAsync(buffer.AsMemory(0, result.Count), result.MessageType, result.EndOfMessage, done.Token);
            }
        }
        catch (Exception e) when (e is WebSocketException or OperationCanceledException)
        {
            if (to.State is WebSocketState.Open or WebSocketState.CloseReceived)
            {
                try
                {
                    await to.CloseOutputAsync(WebSocketCloseStatus.EndpointUnavailable, "the other side went away", CancellationToken.None);
                }
                catch (Exception)
                {
                }
            }
        }
    }
}
