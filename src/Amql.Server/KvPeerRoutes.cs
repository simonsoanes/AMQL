using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http.Features;

namespace Amql.Server;

/// <summary>
/// What a peer's <see cref="KvPeers"/> calls (docs/server.md, "Conversations on every peer"): <c>POST /amql/kv/find</c>
/// (how much of these tokens is kept here), <c>/state</c> (that state, or the rows after a start the peer has),
/// <c>/hold</c> (keep this one) and <c>/passed</c> (a conversation has come this far there). Tokens go in the
/// body, so no log line holds them. Management routes: the API key, or with none set a caller on this machine. They
/// stay open while the server drains for an update, which is when its peers need them.
/// </summary>
internal static class KvPeerRoutes
{
    public static void Map(WebApplication app, ModelRegistry registry, ServerSettings settings, KvPeers peers, ReplyPeers replies)
    {
        if (!KvPeers.Enabled)
        {
            return;   // 404: the peers leave this server alone
        }

        app.MapPost("/amql/kv/find", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var tokens = await TokensAsync(ctx, null);
            var o = Batch(ctx, registry)?.Offer(tokens, Extended(ctx)) ?? default;
            return Results.Json(new JsonObject { ["mark"] = o.Mark, ["bytes"] = o.Bytes, ["fixed"] = o.Fixed, ["layout"] = o.Layout });
        }));

        app.MapPost("/amql/kv/passed", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var tokens = await TokensAsync(ctx, null);
            if (Batch(ctx, registry) is not { } batch)
            {
                return Results.StatusCode(204);
            }
            var newest = new List<(int, TimeSpan)>();
            foreach (string item in ctx.Request.Query["newest"].ToString().Split(',', StringSplitOptions.RemoveEmptyEntries).Take(8))
            {
                var parts = item.Split(':');
                if (parts.Length != 2 || !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int mark) ||
                    !double.TryParse(parts[1], NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out double seconds))
                {
                    throw new ApiException(400, "'newest' is mark:seconds, separated by commas");
                }
                newest.Add((mark, TimeSpan.FromSeconds(Math.Min(seconds, 1e6))));
            }
            await batch.PassedAtPeerAsync(Key(ctx), tokens, Session(ctx), newest, Extended(ctx), ctx.RequestAborted);
            return Results.StatusCode(204);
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
            KvOffer? part = int.TryParse(ctx.Request.Query["from"], NumberStyles.None, CultureInfo.InvariantCulture, out int from) && from > 0 &&
                int.TryParse(ctx.Request.Query["layout"], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int layout)
                ? new KvOffer(from, 0, 0, layout) : null;
            var state = await batch.ExportAsync(Key(ctx), tokens, Extended(ctx), ctx.RequestAborted, part);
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

        // Whether this server would read a prompt's lower layers for a peer now; then the reading of them.
        app.MapGet("/amql/kv/split", (Delegate)((HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var ask = Split(ctx);
            return Results.StatusCode(Batch(ctx, registry)?.HelpRefusal(Key(ctx), ask) is null && Batch(ctx, registry) is not null ? 204 : 503);
        }));

        app.MapPost("/amql/kv/split", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var ask = Split(ctx);
            if (Batch(ctx, registry) is not { } batch || batch.HelpRefusal(Key(ctx), ask) is not null)
            {
                return Results.StatusCode(503);
            }
            if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
            {
                limit.MaxRequestBodySize = null;
            }
            long bytes = (ctx.Request.ContentLength ?? throw new ApiException(411, "the tokens are sent with their length")) - 4 - 4L * ask.Tokens;
            var count = new byte[4];
            await ctx.Request.Body.ReadExactlyAsync(count, ctx.RequestAborted);
            if (BinaryPrimitives.ReadInt32LittleEndian(count) != ask.Tokens || bytes < 0 || bytes > 0 != ask.From > 0)
            {
                throw new ApiException(400, "the body is a count, that many tokens and the state before them");
            }
            if (!KvPeers.HasRoom(bytes))
            {
                return Results.StatusCode(503);
            }
            var tokens = await TokensAsync(ctx, ask.Tokens);
            ChunkedBuffer? state = null;
            if (bytes > 0)
            {
                state = new ChunkedBuffer();
                await state.ReceiveAsync(ctx.Request.Body, bytes, ctx.RequestAborted);
            }
            bool began = false;
            bool helped = await batch.HelpAsync(Key(ctx), ask, tokens, state, async () =>
            {
                began = true;
                ctx.Response.ContentType = "application/octet-stream";
                await ctx.Response.StartAsync(ctx.RequestAborted);
                return ctx.Response.Body;
            }, ctx.RequestAborted);
            return helped || began ? Results.Empty : Results.StatusCode(503);
        }));

        // Whether this server would write a peer's reply now: it keeps a place for it and has the conversation when it says yes.
        app.MapPost("/amql/kv/reply", (Delegate)(async (HttpContext ctx) =>
        {
            ManagementRoutes.Manager(ctx, settings);
            var tokens = await TokensAsync(ctx, null);
            int Whole(string name) => int.TryParse(ctx.Request.Query[name], NumberStyles.None, CultureInfo.InvariantCulture, out int v) ? v
                : throw new ApiException(400, $"'{name}' is a whole number");
            int mark = Whole("mark"), below = Whole("below");
            if (SelfUpdate.IsDraining || Batch(ctx, registry, ctx.Request.Query["model"].ToString()) is not { } batch)
            {
                return Results.StatusCode(503);
            }
            string? ticket = await replies.KeepPlaceAsync(below, () => batch.ReadyForAsync(Key(ctx), tokens, mark, Extended(ctx), ctx.RequestAborted));
            return ticket is null ? Results.StatusCode(503) : Results.Json(new JsonObject { ["ticket"] = ticket });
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
            if (!await batch.HoldAsync(Key(ctx), tokens, state, Extended(ctx), DateTime.UtcNow - TimeSpan.FromSeconds(Math.Min(age, 1e6)), ctx.RequestAborted, Session(ctx)))
            {
                return Results.StatusCode(503);
            }
            peers.Took();
            return Results.Json(new JsonObject { ["held"] = n });
        }));
    }

    private static SplitAsk Split(HttpContext ctx)
    {
        int Int(string name) => int.TryParse(ctx.Request.Query[name], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int v) ? v
            : throw new ApiException(400, $"'{name}' is a whole number");
        int four = Int("four");
        var ask = new SplitAsk(Int("layer"), Int("from"), Int("end"), Int("chunk"), Int("exact"), Int("f16") == 1, Int("planned"),
            four < 0 ? null : (Amql.Inference.FourBitPrompts)four);
        return ask.From >= 0 && ask.End > ask.From && ask.End <= MostTokens && ask.Exact >= 0 ? ask : throw new ApiException(400, "'from' to 'end' is a stretch of a prompt");
    }

    private const int MostTokens = 16 << 20;

    private static string Key(HttpContext ctx) => ctx.Request.Query["key"].ToString();

    private static string? Session(HttpContext ctx) => ctx.Request.Query["session"].ToString() is var s && KvSession.IsHash(s) ? s : null;

    private static bool Extended(HttpContext ctx) => ctx.Request.Query["extended"] == "1";

    /// <summary>The model whose states are good for the asking one: the same weights, LoRAs and engine geometry.</summary>
    private static BatchScheduler? Batch(HttpContext ctx, ModelRegistry registry, string? id = null)
    {
        string key = Key(ctx);
        foreach (var m in registry.Models.Where(m => id is null || m.Id == id))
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
