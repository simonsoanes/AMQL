using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Amql.Server;

// A chat or Responses request that a peer answers (ReplyPeers.cs; docs/server.md, "Replies on a free server"): the
// answer passes through as it comes.
public static partial class ServerApp
{
    /// <summary>A streamed answer a peer opened and then failed to write: what the client has been told of it, which this
    /// server's own reply goes on from.</summary>
    private sealed record Opened(string Id, long Created, int Events);

    /// <summary>Whether an event says something of the reply itself, after which another server cannot begin it again. The
    /// events that open an answer come before its prompt is read.</summary>
    private static bool Begins(JsonElement data) =>
        data.TryGetProperty("type", out var type) ? type.GetString() is not ("response.created" or "response.in_progress")
        : !data.TryGetProperty("choices", out var choices) || choices.GetArrayLength() == 0 ||
          (choices[0].TryGetProperty("finish_reason", out var finish) && finish.ValueKind == JsonValueKind.String) ||
          choices[0].GetProperty("delta").EnumerateObject().Any(p => p.Name != "role" && !(p.Name == "content" && p.Value.ValueKind == JsonValueKind.String && p.Value.GetString()!.Length == 0));

    private static Opened OpenedBy(JsonElement data, int events)
    {
        var answer = data.TryGetProperty("response", out var response) ? response : data;
        return new Opened(answer.GetProperty("id").GetString()!, answer.GetProperty(answer.TryGetProperty("created_at", out _) ? "created_at" : "created").GetInt64(), events);
    }

    /// <summary>Lets a peer with less to do write the reply. Done when the client has its answer (or as much of it as came);
    /// else the request is to be served here, going on from what was opened, if anything was. <paramref name="finished"/> gets the finished
    /// response object of the Responses API.</summary>
    private static async Task<(bool Done, Opened? Opened)> HandedOver(HttpContext ctx, ModelRegistry models, ModelHost model, JsonElement body, ChatTurn turn,
        ReplyPeers.Seat? seat, Action<JsonElement>? finished = null)
    {
        // A bake's own sample request stays here: its reply goes to that bake.
        if (seat is null || models.ReplyPeers is not { } replies || !(model.Settings.Flag("share_replies") ?? true) || turn.Dynamic?.Sampling == true || turn.Adapters is not null ||
            model.Generator?.Batch is not { } batch || turn.Params.Lora is not null ||
            // A virtual-token adapter stays here: a peer holds its own adapters, and its default, under the same names.
            model.Generator.VirtualTokensFor(turn.Params) is not null || turn.Params.Passes > 1 || turn.Params.ExpertHint is not null || turn.Params.ExpertLimit is not null || turn.Params.Memory is not null ||
            // The peer must choose the same model.
            !body.TryGetProperty("model", out var name) || name.ValueKind != JsonValueKind.String || name.GetString() != model.Id ||
            await replies.HandAsync(seat, batch, model.Id, turn.Prompt, turn.Params.MaxTokens, ctx.Request.Path.Value!, body.GetRawText(),
                ctx.Request.Headers, Log, ctx.RequestAborted) is not { } handed)
        {
            return default;
        }
        using var answer = handed.Answer;
        var trace = ServerStats.Current;
        if (trace is not null)
        {
            trace.HandedTo = handed.Peer;   // the peer counts its tokens
        }
        bool begun = false;
        Opened? opened = null;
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
                return (true, null);
            }

            using var lines = new StreamReader(await answer.Content.ReadAsStreamAsync(ctx.RequestAborted), new UTF8Encoding(false));
            var ready = new StringBuilder();
            bool last = false;
            Opened? opening = null;
            int events = 0;
            while (await lines.ReadLineAsync(ctx.RequestAborted) is { } line)
            {
                ready.Append(line).Append('\n');
                if (line.StartsWith("event: ", StringComparison.Ordinal))
                {
                    last = line is "event: response.completed" or "event: response.incomplete";
                }
                else if (!begun && line.StartsWith("data: {", StringComparison.Ordinal))
                {
                    using var doc = JsonDocument.Parse(line.AsMemory(6));
                    if (doc.RootElement.TryGetProperty("error", out var said) && said.ValueKind == JsonValueKind.Object)
                    {
                        throw new IOException(said.TryGetProperty("message", out var m) ? m.ToString() : "it answered an error");
                    }
                    begun = Begins(doc.RootElement);
                    opening = begun ? null : OpenedBy(doc.RootElement, ++events);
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
                opened = opening ?? opened;
            }
            return begun ? (true, null) : throw new IOException("it ended without a reply");
        }
        catch (Exception e) when (KvPeers.Expected(e))
        {
            ctx.RequestAborted.ThrowIfCancellationRequested();
            replies.Lost(seat, handed.Peer, $"a reply broke off: {e.Message}", restart: !begun, Log);
            if (!begun)
            {
                if (trace is not null)
                {
                    trace.HandedTo = null;
                }
                return (false, opened);
            }
            var error = new JsonObject { ["error"] = new JsonObject { ["message"] = "the server writing this reply was lost", ["type"] = "server_error" } };
            await ctx.Response.WriteAsync($"data: {error.ToJsonString(Json)}\n\n", ctx.RequestAborted);
            return (true, null);
        }
    }
}
