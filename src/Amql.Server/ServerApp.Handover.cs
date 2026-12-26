using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

// A chat or Responses request that a peer answers (ReplyPeers.cs; docs/server.md, "Replies on a free server"): the
// answer passes through as it comes.
public static partial class ServerApp
{
    /// <summary>Lets a peer with less to do write the reply. True when the client has its answer (or as much of it as came);
    /// false when the request is to be served here, nothing having been sent. <paramref name="finished"/> gets the finished
    /// response object of the Responses API.</summary>
    private static async Task<bool> HandedOver(HttpContext ctx, ModelRegistry models, ModelHost model, JsonElement body, ChatTurn turn,
        ReplyPeers.Seat? seat, Action<JsonElement>? finished = null)
    {
        if (seat is null || models.ReplyPeers is not { } replies || !(model.Settings.Flag("share_replies") ?? true) ||
            model.Generator?.Batch is not { } batch || turn.Params.Lora is not null || turn.Params.Memory is not null ||
            // The peer must choose the same model.
            !body.TryGetProperty("model", out var name) || name.ValueKind != JsonValueKind.String || name.GetString() != model.Id ||
            await replies.HandAsync(seat, batch, model.Id, turn.Prompt, turn.Params.MaxTokens, ctx.Request.Path.Value!, body.GetRawText(),
                ctx.Request.Headers, Log, ctx.RequestAborted) is not { } handed)
        {
            return false;
        }
        using var answer = handed.Answer;
        var trace = ServerStats.Current;
        if (trace is not null)
        {
            trace.HandedTo = handed.Peer;   // the peer counts its tokens
        }
        try
        {
            void Begin()
            {
                ctx.Response.ContentType = answer.Content.Headers.ContentType?.ToString();
                foreach (var h in answer.Headers.Where(h => h.Key.StartsWith("X-Amql-", StringComparison.OrdinalIgnoreCase)))
                {
                    ctx.Response.Headers[h.Key] = h.Value.ToArray();
                }
            }
            if (answer.Content.Headers.ContentType?.MediaType != "text/event-stream")
            {
                var whole = await answer.Content.ReadAsByteArrayAsync(ctx.RequestAborted);
                if (finished is not null)
                {
                    using var doc = JsonDocument.Parse(whole);
                    finished(doc.RootElement);
                }
                Begin();
                ctx.Response.ContentLength = whole.Length;
                await ctx.Response.Body.WriteAsync(whole, ctx.RequestAborted);
                return true;
            }

            using var lines = new StreamReader(await answer.Content.ReadAsStreamAsync(ctx.RequestAborted), new UTF8Encoding(false));
            var ready = new StringBuilder();
            bool last = false;
            while (await lines.ReadLineAsync(ctx.RequestAborted) is { } line)
            {
                ready.Append(line).Append('\n');
                if (line.StartsWith("event: ", StringComparison.Ordinal))
                {
                    last = line is "event: response.completed" or "event: response.incomplete";
                }
                else if (last && finished is not null && line.StartsWith("data: ", StringComparison.Ordinal))
                {
                    using var doc = JsonDocument.Parse(line.AsMemory(6));
                    finished(doc.RootElement.GetProperty("response"));   // before the client can name it in its next request
                }
                if (line.Length > 0)
                {
                    continue;
                }
                if (!ctx.Response.HasStarted)
                {
                    Begin();
                    ctx.Response.Headers.CacheControl = "no-cache";
                }
                await ctx.Response.WriteAsync(ready.ToString(), ctx.RequestAborted);
                await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
                ready.Clear();
            }
            return ctx.Response.HasStarted ? true : throw new IOException("it sent nothing");
        }
        catch (Exception e) when (KvPeers.Expected(e))
        {
            ctx.RequestAborted.ThrowIfCancellationRequested();
            replies.Lost(seat, handed.Peer, $"a reply broke off: {e.Message}", restart: !ctx.Response.HasStarted, Log);
            if (!ctx.Response.HasStarted)
            {
                if (trace is not null)
                {
                    trace.HandedTo = null;
                }
                return false;
            }
            var error = new JsonObject { ["error"] = new JsonObject { ["message"] = "the server writing this reply was lost", ["type"] = "server_error" } };
            await ctx.Response.WriteAsync($"data: {error.ToJsonString(Json)}\n\n", ctx.RequestAborted);
            return true;
        }
    }
}
