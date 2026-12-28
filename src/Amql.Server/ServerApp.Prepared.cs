using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

// A request for no tokens at all: its prompt is read and kept, and the conversation's next request goes on from there
// (docs/server.md, "Reading a prompt ahead"). The answer is an empty one that reached its limit, with the usage.
public static partial class ServerApp
{
    /// <summary>Whether the request asks for its prompt to be read and nothing to be said: a token limit of 0.</summary>
    private static bool ReadsAhead(JsonElement body, int maxTokens, JsonFormat? format)
    {
        if (maxTokens != 0)
        {
            return false;
        }
        foreach (string field in (string[])["vote", "context_contrast"])
        {
            if (body.TryGetProperty(field, out var v) && v.ValueKind is not (JsonValueKind.Null or JsonValueKind.False))
            {
                throw new ApiException(400, $"a token limit of 0 only reads the prompt, which '{field}' has no part in", param: field);
            }
        }
        if (format is not null)
        {
            throw new ApiException(400, "a token limit of 0 only reads the prompt: leave the output format out", param: "max_tokens");
        }
        return true;
    }

    /// <summary><c>"amql": {"open": true}</c>: the newest message is still being written.</summary>
    private static bool StillWritten(JsonElement body) =>
        body.TryGetProperty("amql", out var own) && own.ValueKind == JsonValueKind.Object &&
        own.TryGetProperty("open", out var open) && open.ValueKind == JsonValueKind.True;

    private static async Task<(PreparedPrompt Read, JsonObject Work)> ReadAhead(HttpContext ctx, ModelHost model, JsonElement body, ChatTurn turn)
    {
        var read = await Locked(model, ctx.RequestAborted, () =>
            {
                try
                {
                    return model.Generator!.ReadAhead(turn.Prompt, turn.Params, StillWritten(body), ctx.RequestAborted);
                }
                catch (ArgumentException e)
                {
                    throw new ApiException(400, e.Message, code: "context_length_exceeded");
                }
            })
            ?? throw new ApiException(400, $"model '{model.Id}' keeps no prompts (it is not served in batches), so reading one ahead would save nothing", param: "max_tokens");
        var trace = ServerStats.Current;
        ctx.Response.Headers["X-AMQL-Cached-Tokens"] = read.Cached.ToString(System.Globalization.CultureInfo.InvariantCulture);
        ctx.Response.Headers["X-AMQL-Prepared-Tokens"] = read.ReadTo.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return (read, new JsonObject
        {
            ["prepared"] = read.Whole,
            ["prepared_tokens"] = read.ReadTo,
            ["prefilled_tokens"] = Math.Max(0, read.ReadTo - read.Cached),
            ["queue_ms"] = trace?.QueueMs,
            ["prefill_ms"] = trace?.PrefillMs,
            ["cache_generation"] = trace?.CacheGeneration,
        });
    }

    private static bool Streams(JsonElement body) => body.TryGetProperty("stream", out var s) && s.ValueKind == JsonValueKind.True;

    private static async Task SendEvents(HttpContext ctx, IEnumerable<string> events)
    {
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers.CacheControl = "no-cache";
        await ctx.Response.WriteAsync(string.Concat(events), ctx.RequestAborted);
    }

    private static async Task PreparedChat(HttpContext ctx, ModelHost model, JsonElement body, ChatTurn turn)
    {
        var (read, work) = await ReadAhead(ctx, model, body, turn);
        bool stream = Streams(body);
        var answer = new JsonObject
        {
            ["id"] = "chatcmpl-" + Guid.NewGuid().ToString("N"),
            ["object"] = stream ? "chat.completion.chunk" : "chat.completion",
            ["created"] = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            ["model"] = model.Id,
            ["system_fingerprint"] = model.Fingerprint,
            ["choices"] = new JsonArray(new JsonObject
            {
                ["index"] = 0,
                [stream ? "delta" : "message"] = new JsonObject { ["role"] = "assistant", ["content"] = "" },
                ["logprobs"] = null,
                ["finish_reason"] = "length",
            }),
            ["usage"] = new JsonObject
            {
                ["prompt_tokens"] = read.PromptTokens,
                ["completion_tokens"] = 0,
                ["total_tokens"] = read.PromptTokens,
                ["prompt_tokens_details"] = new JsonObject { ["cached_tokens"] = read.Cached },
                ["amql"] = work,
            },
        };
        if (stream)
        {
            await SendEvents(ctx, [$"data: {answer.ToJsonString(Json)}\n\n", "data: [DONE]\n\n"]);
            return;
        }
        await ctx.Response.WriteAsJsonAsync(answer, Json);
    }

    private static async Task PreparedResponse(HttpContext ctx, ModelHost model, JsonElement body, ChatTurn turn)
    {
        var (read, work) = await ReadAhead(ctx, model, body, turn);
        string id = "resp_" + Guid.NewGuid().ToString("N");
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        JsonObject Response(bool done) => new()
        {
            ["id"] = id,
            ["object"] = "response",
            ["created_at"] = created,
            ["status"] = done ? "incomplete" : "in_progress",
            ["model"] = model.Id,
            ["system_fingerprint"] = model.Fingerprint,
            ["output"] = new JsonArray(),
            ["incomplete_details"] = done ? new JsonObject { ["reason"] = "max_output_tokens" } : null,
            ["max_output_tokens"] = 0,
            ["parallel_tool_calls"] = turn.Parallel,
            ["tool_choice"] = "auto",
            ["tools"] = new JsonArray(),
            ["store"] = false,   // nothing was said, so there is nothing to go on from
            ["error"] = null,
            ["usage"] = !done ? null : new JsonObject
            {
                ["input_tokens"] = read.PromptTokens,
                ["output_tokens"] = 0,
                ["total_tokens"] = read.PromptTokens,
                ["input_tokens_details"] = new JsonObject { ["cached_tokens"] = read.Cached },
                ["output_tokens_details"] = new JsonObject { ["reasoning_tokens"] = 0 },
                ["amql"] = work.DeepClone(),
            },
        };
        if (!Streams(body))
        {
            await ctx.Response.WriteAsJsonAsync(Response(true), Json);
            return;
        }
        string Event(string type, int number, bool done) =>
            $"event: {type}\ndata: {new JsonObject { ["type"] = type, ["sequence_number"] = number, ["response"] = Response(done) }.ToJsonString(Json)}\n\n";
        await SendEvents(ctx, [Event("response.created", 0, false), Event("response.incomplete", 1, true)]);
    }
}
