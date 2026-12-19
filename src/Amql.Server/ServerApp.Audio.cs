using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Amql.Inference.Audio;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

public static partial class ServerApp
{
    /// <summary>The longest clip a transcription request takes, in seconds.</summary>
    public const int MaxTranscriptionSeconds = 20 * 60;

    // ── audio transcriptions ─────────────────────────────────────────────

    /// <summary>
    /// <c>POST /v1/audio/transcriptions</c>, OpenAI's form: multipart with <c>file</c>, <c>model</c>,
    /// <c>language</c>, <c>prompt</c>, <c>response_format</c> (<c>json</c>, <c>text</c>,
    /// <c>verbose_json</c>) and <c>stream</c> (SSE <c>transcript.text.delta</c> then
    /// <c>transcript.text.done</c>). The file is WAV or FLAC at any rate and channel count.
    /// </summary>
    private static async Task<IResult> Transcriptions(HttpContext ctx, ModelRegistry models)
    {
        if (!ctx.Request.HasFormContentType)
        {
            throw new ApiException(400, "send the audio as multipart/form-data with a 'file' field", param: "file");
        }
        var form = await ctx.Request.ReadFormAsync(ctx.RequestAborted);
        string? Field(string name) => form.TryGetValue(name, out var v) && v.Count > 0 && !string.IsNullOrEmpty(v[0]) ? v[0] : null;
        var file = form.Files.GetFile("file") ?? throw new ApiException(400, "'file' is required", param: "file");
        string format = Field("response_format") ?? "json";
        if (format is not ("json" or "text" or "verbose_json"))
        {
            throw new ApiException(400, $"'response_format' {format} is not offered: use json, text or verbose_json", param: "response_format");
        }
        bool stream = Field("stream") is { } s && (s.Equals("true", StringComparison.OrdinalIgnoreCase) || s == "1");
        string? language = Field("language");
        string? prompt = Field("prompt");
        if (Field("temperature") is { } t && (!float.TryParse(t, System.Globalization.CultureInfo.InvariantCulture, out float temperature) || temperature != 0))
        {
            throw new ApiException(400, "'temperature' must be 0: transcripts are said greedily", param: "temperature");
        }

        AudioClip clip;
        using (var bytes = new MemoryStream())
        {
            await file.CopyToAsync(bytes, ctx.RequestAborted);
            try
            {
                clip = AudioFile.Read(bytes.ToArray());
            }
            catch (AudioException e)
            {
                throw new ApiException(400, e.Message, param: "file");
            }
        }
        double seconds = clip.Frames / (double)clip.SampleRate;
        if (seconds > MaxTranscriptionSeconds)
        {
            throw new ApiException(400, $"the clip is {seconds / 60:F1} minutes long; at most {MaxTranscriptionSeconds / 60} are taken", param: "file");
        }

        using var named = JsonDocument.Parse(new JsonObject { ["model"] = Field("model") }.ToJsonString());
        var asked = System.Diagnostics.Stopwatch.StartNew();
        bool wasLoaded = (Field("model") is { } asking && models.Models.FirstOrDefault(m => m.Id == asking) is { } one
                ? [one] : models.Models.Where(m => m.Capabilities is { } c && c.HasFlag(Capability.Transcription)))
            .All(m => m.State == ModelState.Loaded);
        var model = await Route(ctx, models, named.RootElement, Capability.Transcription);
        double routeMs = asked.Elapsed.TotalMilliseconds;
        // One line a request, to check a client's report from the logs: what came in and what went back, never the
        // audio or the words.
        void Heard(Amql.Cli.Transcript t, double gateMs) =>
            Log($"transcription: {model.Id}{(stream ? " (stream)" : "")}: {seconds:F2} s at {clip.SampleRate} Hz x {clip.Channels}; " +
                $"{t.Text.Length} chars, {t.Tokens.Length} tokens; " +
                $"{(wasLoaded ? "model loaded" : $"model loaded for the request ({routeMs:F0} ms)")}; waited {gateMs:F0} ms; " +
                $"encode {t.EncodeMs:F0} ms, prefill {t.PrefillMs:F0} ms, decode {t.DecodeMs:F0} ms");
        var recognizer = model.Recognizer!;
        if (language is not null && recognizer.Languages is { } known &&
            !known.ContainsKey(language.ToLowerInvariant()) && !known.Values.Any(n => n.Equals(language, StringComparison.OrdinalIgnoreCase)))
        {
            throw new ApiException(400, $"this model does not know the language '{language}'", param: "language");
        }
        int maxTokens = Math.Max(64, (int)(seconds * 12) + 64);

        if (!stream)
        {
            Amql.Cli.Transcript heard;
            try
            {
                var queued = System.Diagnostics.Stopwatch.StartNew();
                double gateMs = 0;
                heard = await Locked(model, ctx.RequestAborted, () =>
                {
                    gateMs = queued.Elapsed.TotalMilliseconds;
                    return recognizer.Transcribe(clip, language, prompt, maxTokens);
                });
                Heard(heard, gateMs);
            }
            catch (ArgumentException e)
            {
                throw new ApiException(400, e.Message, param: "language");
            }
            return format switch
            {
                "text" => Results.Text(heard.Text + "\n", "text/plain; charset=utf-8"),
                "verbose_json" => Results.Json(new JsonObject
                {
                    ["task"] = "transcribe",
                    ["language"] = heard.Language?.ToLowerInvariant(),
                    ["duration"] = Math.Round(seconds, 3),
                    ["text"] = heard.Text,
                    ["segments"] = new JsonArray(new JsonObject
                    {
                        ["id"] = 0, ["seek"] = 0, ["start"] = 0.0, ["end"] = Math.Round(seconds, 3), ["text"] = heard.Text,
                        ["tokens"] = new JsonArray(heard.Tokens.Select(x => (JsonNode?)x).ToArray()),
                    }),
                    ["usage"] = Usage(seconds),
                }, Json),
                _ => Results.Json(new JsonObject { ["text"] = heard.Text, ["usage"] = Usage(seconds) }, Json),
            };
        }

        var channel = Channel.CreateUnbounded<string>();
        string Event(JsonObject e) => $"data: {e.ToJsonString(Json)}\n\n";
        var running = Task.Run(async () =>
        {
            var queued = System.Diagnostics.Stopwatch.StartNew();
            await model.Gate.WaitAsync(ctx.RequestAborted);
            double gateMs = queued.Elapsed.TotalMilliseconds;
            try
            {
                var heard = recognizer.Transcribe(clip, language, prompt, maxTokens,
                    delta => channel.Writer.TryWrite(Event(new JsonObject { ["type"] = "transcript.text.delta", ["delta"] = delta })));
                Heard(heard, gateMs);
                channel.Writer.TryWrite(Event(new JsonObject
                {
                    ["type"] = "transcript.text.done", ["text"] = heard.Text, ["usage"] = Usage(seconds),
                }));
                channel.Writer.TryComplete();
            }
            catch (Exception e)
            {
                channel.Writer.TryComplete(e);
            }
            finally
            {
                model.Gate.Release();
            }
        });
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers.CacheControl = "no-cache";
        try
        {
            await foreach (var chunk in channel.Reader.ReadAllAsync(ctx.RequestAborted))
            {
                await ctx.Response.WriteAsync(chunk, ctx.RequestAborted);
                await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
            }
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Log($"{ctx.Request.Method} {ctx.Request.Path} -> failed while streaming{Environment.NewLine}{e}");
            var error = new JsonObject { ["error"] = new JsonObject { ["message"] = e.Message, ["type"] = e is ArgumentException ? "invalid_request_error" : "server_error" } };
            await ctx.Response.WriteAsync($"data: {error.ToJsonString(Json)}\n\n");
        }
        await running;
        return Results.Empty;
    }

    /// <summary>What a transcription used, as OpenAI reports it for audio billed by length.</summary>
    private static JsonObject Usage(double seconds) => new() { ["type"] = "duration", ["seconds"] = Math.Ceiling(seconds) };
}
