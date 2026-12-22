using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http.Features;

namespace Amql.Server;

/// <summary>
/// What a peer's <see cref="KvPeers"/> calls (docs/server.md, "Conversations on every peer"): <c>POST /amql/kv/find</c>
/// (how much of these tokens is kept here), <c>/state</c> (that state) and <c>/hold</c> (keep this one). Tokens go in the
/// body, so no log line holds them. Management routes: the API key, or with none set a caller on this machine. They
/// stay open while the server drains for an update, which is when its peers need them.
/// </summary>
internal static class KvPeerRoutes
{
    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings, KvPeers peers)
    {
        if (!KvPeers.Enabled)
        {
            return;   // 404: the peers leave this server alone
        }

        app.MapPost("/amql/kv/find", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var tokens = await TokensAsync(ctx, null);
            var (mark, bytes) = Batch(ctx, registry)?.Offer(tokens, Extended(ctx)) ?? default;
            return Results.Json(new JsonObject { ["mark"] = mark, ["bytes"] = bytes });
        }));

        app.MapPost("/amql/kv/state", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var tokens = await TokensAsync(ctx, null);
            if (Batch(ctx, registry) is not { } batch)
            {
                return Results.StatusCode(204);
            }
            if (!KvPeers.HasRoom(batch.Offer(tokens, Extended(ctx), whole: true).Bytes))
            {
                return Results.StatusCode(503);
            }
            var state = await batch.ExportAsync(Key(ctx), tokens, Extended(ctx), ctx.RequestAborted);
            if (state is null)
            {
                return Results.StatusCode(204);
            }
            ctx.Response.ContentType = "application/octet-stream";
            ctx.Response.ContentLength = state.Length;
            await state.SendAsync(ctx.Response.Body, ctx.RequestAborted);
            peers.Sent(state.Length);
            return Results.Empty;
        }));

        app.MapPost("/amql/kv/hold", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            if (SelfUpdate.IsDraining || Batch(ctx, registry) is not { } batch)
            {
                return Results.StatusCode(503);
            }
            if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
            {
                limit.MaxRequestBodySize = null;
            }
            long length = ctx.Request.ContentLength ?? throw new ApiException(411, "a state is sent with its length");
            var count = new byte[4];
            await ctx.Request.Body.ReadExactlyAsync(count, ctx.RequestAborted);
            int n = BinaryPrimitives.ReadInt32LittleEndian(count);
            if (n <= 0 || n > MostTokens || 4 + 4L * n >= length)
            {
                throw new ApiException(400, "the body is a count, that many tokens and their state");
            }
            long bytes = length - 4 - 4L * n;
            if (!KvPeers.HasRoom(bytes) || !batch.RoomToHold(bytes))
            {
                return Results.StatusCode(503);
            }
            var tokens = await TokensAsync(ctx, n);
            var state = new ChunkedBuffer();
            await state.ReceiveAsync(ctx.Request.Body, bytes, ctx.RequestAborted);
            double age = double.TryParse(ctx.Request.Query["age"], NumberStyles.Float, CultureInfo.InvariantCulture, out double a) ? Math.Max(0, a) : 0;
            if (!await batch.HoldAsync(Key(ctx), tokens, state, Extended(ctx), DateTime.UtcNow - TimeSpan.FromSeconds(Math.Min(age, 1e6)), ctx.RequestAborted))
            {
                return Results.StatusCode(503);
            }
            peers.Took();
            return Results.Json(new JsonObject { ["held"] = n });
        }));
    }

    private const int MostTokens = 16 << 20;

    private static string Key(HttpContext ctx) => ctx.Request.Query["key"].ToString();

    private static bool Extended(HttpContext ctx) => ctx.Request.Query["extended"] == "1";

    /// <summary>The model whose states are good for the asking one: the same weights, LoRAs and engine geometry.</summary>
    private static BatchScheduler? Batch(HttpContext ctx, ModelRegistry registry)
    {
        string key = Key(ctx);
        foreach (var m in registry.Models)
        {
            ModelHost? host;
            lock (m.Sync)
            {
                host = m.State == ModelState.Loaded ? m.Host : null;
            }
            if (host?.Generator?.Batch is { } batch && key.Length > 0 && batch.PeerKey == key)
            {
                return batch;
            }
        }
        return null;
    }

    private static async Task<int[]> TokensAsync(HttpContext ctx, int? count)
    {
        long bytes = count is { } n ? 4L * n : ctx.Request.ContentLength ?? 0;
        if (bytes <= 0 || bytes % 4 != 0 || bytes > 4L * MostTokens)
        {
            throw new ApiException(400, "the body is the prompt's tokens, four bytes each");
        }
        var body = new byte[bytes];
        await ctx.Request.Body.ReadExactlyAsync(body, ctx.RequestAborted);
        return MemoryMarshal.Cast<byte, int>(body).ToArray();
    }
}
