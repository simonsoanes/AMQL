using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

public static partial class ServerApp
{
    /// <summary>The voice store: <c>--voice-store</c>, else a <c>voices</c> folder beside the model store; null without either.</summary>
    public static string? VoiceStoreRoot(ServerSettings settings)
    {
        if (settings.VoiceStore is { } voices)
        {
            return voices;
        }
        if (settings.ModelStore is not { } store)
        {
            return null;
        }
        string full = Path.GetFullPath(store).TrimEnd('/', '\\');
        string? parent = Path.GetDirectoryName(full);
        // A model store at the top of a drive (/models) has no parent a service may write to: voices go inside it,
        // in a folder the store's listing does not show, as dynamic adapters do.
        return parent is null || Path.GetPathRoot(full) == parent
            ? Path.Combine(full, ".voices")
            : Path.Combine(parent, "voices");
    }

    private static VoiceStore Voices(ServerSettings settings) =>
        VoiceStoreRoot(settings) is { } root ? new VoiceStore(root)
            : throw new ApiException(501, "this server has no voice store: start it with --voice-store <folder> (or --model-store)", type: "server_error");

    private static void MapSpeech(WebApplication app, ModelRegistry models, ServerSettings settings)
    {
        app.MapPost("/v1/audio/speech", (Delegate)((HttpContext ctx) => Speech(ctx, models, settings)));
        app.MapGet("/v1/audio/voices", () => Results.Json(new JsonObject
        {
            ["object"] = "list",
            ["data"] = new JsonArray(Voices(settings).List().Select(v => (JsonNode?)v.ToJson()).ToArray()),
        }, Json));
        app.MapPost("/amql/voices", (Delegate)((HttpContext ctx) => AddVoice(ctx, settings)));
        app.MapPost("/amql/voices/train", (Delegate)((HttpContext ctx) => TrainVoice(ctx, models, settings)));
        app.MapPatch("/amql/voices/{name}", (Delegate)(async (HttpContext ctx, string name) =>
        {
            using var doc = await ReadBody(ctx);
            var root = doc.RootElement;
            double? speed = null;
            if (root.TryGetProperty("speed", out var given))
            {
                speed = given.ValueKind == JsonValueKind.Number ? given.GetDouble() : throw new ApiException(400, "'speed' is not a number", param: "speed");
            }
            string? Text(string field) => root.TryGetProperty(field, out var v)
                ? v.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(v.GetString()) ? v.GetString()!.Trim()
                    : throw new ApiException(400, $"'{field}' is not text", param: field)
                : null;
            var credit = new VoiceCredit(Text("attribution"), Text("license"), Text("source"));
            if (speed is null && credit.Empty)
            {
                throw new ApiException(400, "give the voice's 'speed' (0.25 to 4; 1: as the model says it), or its 'attribution', 'license' or 'source'", param: "speed");
            }
            var voice = Voices(settings).Update(name, speed, credit.Empty ? null : credit)
                ?? throw new ApiException(404, $"there is no voice '{name}'", code: "voice_not_found", param: "name");
            Log($"voice '{voice.Name}' updated: spoken at {voice.Speed:0.###}x" + (voice.Credit?.Attribution is { } a ? $"; credited as {a}" : ""));
            return Results.Json(voice.ToJson(), Json);
        }));
        app.MapDelete("/amql/voices/{name}", (string name) => Voices(settings).Delete(name)
            ? Results.Json(new JsonObject { ["id"] = name.ToLowerInvariant(), ["object"] = "voice", ["deleted"] = true }, Json)
            : throw new ApiException(404, $"there is no voice '{name}'", code: "voice_not_found", param: "name"));
    }

    /// <summary><c>POST /amql/voices</c>: multipart with <c>name</c>, <c>file</c> (WAV, FLAC or MP3, a few seconds to a
    /// minute of one speaker), optional <c>transcript</c>, <c>aliases</c> (comma separated), <c>speed</c>, and for a recording that is not
    /// one's own <c>attribution</c>, <c>license</c> and <c>source</c>. Replaces a voice of that name.</summary>
    private static async Task<IResult> AddVoice(HttpContext ctx, ServerSettings settings)
    {
        var store = Voices(settings);
        if (!ctx.Request.HasFormContentType)
        {
            throw new ApiException(400, "send the voice as multipart/form-data with 'name' and 'file' fields", param: "file");
        }
        var form = await ctx.Request.ReadFormAsync(ctx.RequestAborted);
        string? Field(string n) => form.TryGetValue(n, out var v) && v.Count > 0 && !string.IsNullOrWhiteSpace(v[0]) ? v[0] : null;
        string name = Field("name") ?? throw new ApiException(400, "'name' is required", param: "name");
        var file = form.Files.GetFile("file") ?? throw new ApiException(400, "'file' is required", param: "file");
        using var bytes = new MemoryStream();
        await file.CopyToAsync(bytes, ctx.RequestAborted);
        AudioClip clip;
        try
        {
            clip = AudioFile.Read(bytes.ToArray());
        }
        catch (AudioException e)
        {
            throw new ApiException(400, e.Message, param: "file");
        }
        double seconds = clip.Frames / (double)clip.SampleRate;
        if (seconds < 1 || seconds > 10 * 60)
        {
            throw new ApiException(400, $"the recording is {seconds:F1} s long; give between 1 s and 10 minutes of one speaker", param: "file");
        }
        string extension = bytes.ToArray() switch
        {
            [(byte)'f', (byte)'L', (byte)'a', (byte)'C', ..] => ".flac",
            [(byte)'R', (byte)'I', (byte)'F', (byte)'F', ..] or [(byte)'R', (byte)'F', (byte)'6', (byte)'4', ..] or [(byte)'B', (byte)'W', (byte)'6', (byte)'4', ..] => ".wav",
            [(byte)'I', (byte)'D', (byte)'3', ..] or [0xFF, >= 0xE0, ..] => ".mp3",
            [(byte)'O', (byte)'g', (byte)'g', (byte)'S', ..] => ".opus",
            _ => ".wav",
        };
        double speed = 1;
        if (Field("speed") is { } given && !double.TryParse(given, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out speed))
        {
            throw new ApiException(400, "'speed' is not a number", param: "speed");
        }
        var voice = store.Add(name, bytes.ToArray(), extension, Field("transcript"),
            Field("aliases")?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) ?? [], speed,
            new VoiceCredit(Field("attribution"), Field("license"), Field("source")));
        Log($"voice '{voice.Name}' stored ({seconds:F1} s)");
        return Results.Json(voice.ToJson(), Json);
    }

    /// <summary>
    /// <c>POST /v1/audio/speech</c>, OpenAI's form: JSON with <c>model</c>, <c>input</c>, <c>voice</c>,
    /// <c>response_format</c> (<c>pcm</c>: 16-bit mono at the model's rate; <c>wav</c>; <c>flac</c>; <c>mp3</c>: constant
    /// bitrate, 64 kbit/s at 24 kHz; <c>opus</c>: Ogg Opus, CELT at 32 kbit/s, a page every 100 ms),
    /// <c>speed</c> (0.25 to 4; the voice's own when left out: see <c>PATCH /amql/voices/{name}</c>) and <c>stream_format</c> (<c>audio</c>: the bytes as they are made;
    /// <c>sse</c>: <c>speech.audio.delta</c> events of base64 PCM, then <c>speech.audio.done</c>). Audio is
    /// sent as it is generated either way. AMQL also takes <c>language</c> (a name the model knows) and <c>seed</c>.
    /// </summary>
    private static async Task<IResult> Speech(HttpContext ctx, ModelRegistry models, ServerSettings settings)
    {
        using var doc = await ReadBody(ctx);
        var body = doc.RootElement;
        string? Str(string n) => body.TryGetProperty(n, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        string input = Str("input") ?? throw new ApiException(400, "'input' is required", param: "input");
        if (input.Trim().Length == 0)
        {
            throw new ApiException(400, "'input' is empty", param: "input");
        }
        if (input.Length > SpeechSynthesizer.MaxInput)
        {
            throw new ApiException(400, $"'input' is {input.Length} characters; at most {SpeechSynthesizer.MaxInput} are taken", param: "input");
        }
        string? voiceName = null;
        if (body.TryGetProperty("voice", out var vo))
        {
            voiceName = Str("voice") ?? (vo.ValueKind == JsonValueKind.Object &&
                vo.TryGetProperty("id", out var vid) && vid.ValueKind == JsonValueKind.String ? vid.GetString() : null)
                ?? throw new ApiException(400, "'voice' must be a name or an object with a string id", param: "voice");
        }
        string format = Str("response_format") ?? "wav";
        if (format is not ("pcm" or "wav" or "flac" or "mp3" or "opus"))
        {
            throw new ApiException(400, $"'response_format' {format} is not offered: use pcm, wav, flac, mp3 or opus", param: "response_format");
        }
        string streamFormat = Str("stream_format") ?? "audio";
        if (streamFormat is not ("audio" or "sse"))
        {
            throw new ApiException(400, $"'stream_format' {streamFormat} is not offered: use audio or sse", param: "stream_format");
        }
        if (streamFormat == "sse" && format != "pcm")
        {
            throw new ApiException(400, "with stream_format sse the audio is sent as base64 PCM: set response_format to pcm", param: "response_format");
        }
        double? askedSpeed = body.TryGetProperty("speed", out var sp) && sp.ValueKind == JsonValueKind.Number ? Voice.CheckSpeed(sp.GetDouble()) : null;
        string? language = Str("language");
        int seed = body.TryGetProperty("seed", out var sd) && sd.TryGetInt32(out int s) ? s : Random.Shared.Next();

        var store = Voices(settings);
        var voice = voiceName is null
            ? store.ResolveDefault() ?? throw new ApiException(400, "Specify 'voice' from GET /v1/audio/voices or register a voice with alias 'default'", param: "voice")
            : store.Resolve(voiceName)
            ?? throw new ApiException(400, $"there is no voice '{voiceName}' (GET /v1/audio/voices lists them)", code: "voice_not_found", param: "voice");
        var model = await Route(ctx, models, body, Capability.Speech);
        var synthesizer = model.Synthesizer!;
        if (!synthesizer.Knows(language))
        {
            throw new ApiException(400, $"this model does not know the language '{language}': ask for one of {string.Join(", ", synthesizer.Languages)}, or name none and it follows the text", param: "language");
        }
        int rate = synthesizer.SampleRate;
        if (format == "opus" && rate is not (8000 or 12000 or 16000 or 24000 or 48000))
        {
            throw new ApiException(400, $"this model speaks at {rate} Hz, which Opus does not take: use pcm, wav or flac", param: "response_format");
        }
        if (format == "mp3" && !Mp3Encoder.MakesRate(rate))
        {
            throw new ApiException(400, $"this model speaks at {rate} Hz, which MP3 does not carry: use pcm, wav or flac", param: "response_format");
        }

        var channel = Channel.CreateUnbounded<float[]>();
        var abort = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
        var running = Task.Run(async () =>
        {
            await model.EnterAsync(abort.Token);
            try
            {
                var speaker = synthesizer.Speaker(voice);
                var spoken = synthesizer.Speak(input, speaker, language, new SpeechSampling { Seed = seed }, a => channel.Writer.TryWrite(a), abort.Token,
                    askedSpeed ?? voice.Speed);
                Log($"spoke {spoken.Seconds:F1} s ({spoken.Frames} frames) in {spoken.TotalMs:F0} ms; first audio {spoken.FirstAudioMs:F0} ms; voice {voice.Name}");
                channel.Writer.TryComplete();
            }
            catch (Exception e)
            {
                channel.Writer.TryComplete(e);
            }
            finally
            {
                model.Exit();
            }
        });

        var flac = format == "flac" ? new FlacWriter(rate) : null;
        var mp3 = format == "mp3" ? new Mp3Encoder(rate) : null;
        var opus = format == "opus" ? new Amql.Inference.Audio.Opus.OggOpusWriter(rate) : null;
        bool started = false;
        async Task Send(byte[] bytes)
        {
            if (bytes.Length > 0)
            {
                await ctx.Response.Body.WriteAsync(bytes, ctx.RequestAborted);
                await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
            }
        }
        string Event(JsonObject e) => $"data: {e.ToJsonString(Json)}\n\n";
        try
        {
            await foreach (var audio in channel.Reader.ReadAllAsync(ctx.RequestAborted))
            {
                if (!started)
                {
                    started = true;
                    ctx.Response.ContentType = streamFormat == "sse" ? "text/event-stream" : format switch
                    {
                        "pcm" => "audio/pcm",
                        "flac" => "audio/flac",
                        "mp3" => "audio/mpeg",
                        "opus" => "audio/ogg",
                        _ => "audio/wav",
                    };
                    ctx.Response.Headers.CacheControl = "no-cache";
                    ctx.Response.Headers["X-Sample-Rate"] = rate.ToString(System.Globalization.CultureInfo.InvariantCulture);
                    await Send(streamFormat == "sse" ? [] : format == "wav" ? StreamingWavHeader(rate) : flac?.Header() ?? mp3?.Header() ?? opus?.Header() ?? []);
                }
                if (streamFormat == "sse")
                {
                    var pcm = new byte[audio.Length * 2];
                    AudioFile.Pcm16(audio, pcm);
                    await Send(System.Text.Encoding.UTF8.GetBytes(Event(new JsonObject { ["type"] = "speech.audio.delta", ["audio"] = Convert.ToBase64String(pcm) })));
                }
                else if (flac is not null)
                {
                    await Send(flac.Write(audio));
                }
                else if (mp3 is not null)
                {
                    await Send(mp3.Write(audio));
                }
                else if (opus is not null)
                {
                    await Send(opus.Write(audio));
                }
                else
                {
                    var pcm = new byte[audio.Length * 2];
                    AudioFile.Pcm16(audio, pcm);
                    await Send(pcm);
                }
            }
            if (!started)
            {
                await running;   // nothing was said: an error before any audio is an ordinary error reply
            }
            if (streamFormat == "sse")
            {
                await Send(System.Text.Encoding.UTF8.GetBytes(Event(new JsonObject
                {
                    ["type"] = "speech.audio.done",
                    ["usage"] = new JsonObject { ["input_tokens"] = input.Length, ["output_tokens"] = 0, ["total_tokens"] = input.Length },
                })));
            }
            else if (flac is not null)
            {
                await Send(flac.Finish());
            }
            else if (mp3 is not null)
            {
                await Send(mp3.Finish());
            }
            else if (opus is not null)
            {
                await Send(opus.Finish());
            }
        }
        catch (Exception e) when (started && e is not OperationCanceledException)
        {
            // The status is sent; the client sees the stream end early (in SSE, an error event).
            Log($"{ctx.Request.Method} {ctx.Request.Path} -> failed while streaming{Environment.NewLine}{e}");
            if (streamFormat == "sse")
            {
                var error = new JsonObject { ["type"] = "error", ["error"] = new JsonObject { ["message"] = e.Message, ["type"] = "server_error" } };
                await ctx.Response.WriteAsync(Event(error));
            }
        }
        finally
        {
            abort.Cancel();
            try
            {
                await running;
            }
            catch (Exception) when (started || ctx.RequestAborted.IsCancellationRequested)
            {
            }
        }
        return Results.Empty;
    }

    /// <summary>A 16-bit mono WAV header whose lengths say "as long as the stream", for audio sent as it is made.</summary>
    private static byte[] StreamingWavHeader(int rate)
    {
        var header = AudioFile.WriteWav([], rate, 1);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(4), 0xFFFFFFFF);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(40), 0xFFFFFFFF - 36);
        return header;
    }
}
