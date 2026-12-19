using System.Buffers.Binary;
using System.Diagnostics;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Amql.Cli;
using Amql.Inference.Audio;

namespace Amql.Server;

/// <summary>A realtime session's settings, as <c>session.update</c> (or <c>transcription_session.update</c>) leaves them.</summary>
public sealed record RealtimeConfig
{
    /// <summary><c>realtime</c> (hear, reply, speak) or <c>transcription</c> (hear only).</summary>
    public string Type { get; init; } = "realtime";

    public string Id { get; init; } = "sess_" + Guid.NewGuid().ToString("N")[..24];

    /// <summary>The chat model of a realtime session.</summary>
    public string? Model { get; init; }

    public string? Instructions { get; init; }

    /// <summary>Whether replies are spoken (<c>audio</c>) or written (<c>text</c>).</summary>
    public bool Audio { get; init; } = true;

    public int InputRate { get; init; } = 24000;

    public string? TranscriptionModel { get; init; }
    public string? Language { get; init; }
    public string? Prompt { get; init; }

    /// <summary>Server turn detection: null when the client commits.</summary>
    public VadSettings? Vad { get; init; } = new();

    public string? SpeechModel { get; init; }
    public string? Voice { get; init; }

    /// <summary>The pace replies are spoken at; null: the voice's own.</summary>
    public double? Speed { get; init; }

    public int? MaxOutputTokens { get; init; }
    public float? Temperature { get; init; }
}

/// <summary><c>server_vad</c>'s settings (OpenAI's names and defaults).</summary>
public sealed record VadSettings(double Threshold = 0.5, int PrefixPaddingMs = 300, int SilenceDurationMs = 500,
    bool CreateResponse = true, bool InterruptResponse = true);

/// <summary>
/// One realtime WebSocket, speaking OpenAI's Realtime events (the GA names; the beta's
/// <c>transcription_session.update</c>, <c>input_audio_format</c>, <c>input_audio_transcription</c> and
/// flat <c>turn_detection</c> and <c>voice</c> are taken too).
/// <para>Client events: <c>session.update</c>, <c>transcription_session.update</c>,
/// <c>input_audio_buffer.append</c> / <c>.commit</c> / <c>.clear</c>, <c>conversation.item.create</c>
/// (text messages), <c>response.create</c>, <c>response.cancel</c>.</para>
/// <para>Committed audio is transcribed in order on one worker; a reply (realtime sessions) runs the chat
/// model, cuts its text into sentences as it comes and speaks each with the speech model while the rest is
/// still written. <c>response.cancel</c>, and speech starting under <c>server_vad</c>, stop a reply at the
/// next token and the next audio frame; audio already queued for the client is dropped.</para>
/// </summary>
public sealed class RealtimeSession
{
    /// <summary>The rate of the audio a session sends (OpenAI's <c>pcm16</c>).</summary>
    public const int OutputRate = 24000;

    /// <summary>The largest client message taken.</summary>
    public const int MaxMessageBytes = 16 << 20;

    private readonly WebSocket _socket;
    private readonly IRealtimeBackend _backend;
    private readonly Channel<Outgoing> _out = Channel.CreateUnbounded<Outgoing>(new UnboundedChannelOptions { SingleReader = true });
    private readonly Channel<Func<Task>> _work = Channel.CreateUnbounded<Func<Task>>(new UnboundedChannelOptions { SingleReader = true });
    private readonly CancellationTokenSource _closing = new();
    private readonly object _lock = new();
    private volatile RealtimeConfig _config;

    // The input buffer and turn detection: touched by the receive loop alone.
    private float[] _buffer = new float[24000];
    private int _count;
    private long _bufferStart;          // the session sample buffer[0] is
    private EnergyVad? _vad;
    private string? _speechItem;        // the item speech under server_vad will become
    private long _speechStart;

    // The conversation and replies (under _lock).
    private readonly List<Item> _items = new();
    private readonly HashSet<string> _cancelled = new(StringComparer.Ordinal);
    private (string Id, CancellationTokenSource Cancel, string Reason)? _active;
    private int _queuedResponses;
    private int _busy;                  // work items running or queued

    private sealed class Item(string id, string role)
    {
        public string Id { get; } = id;
        public string Role { get; } = role;
        public string? Text { get; set; }
        public bool Audio { get; init; }
        public long? CommittedAt { get; init; }   // Stopwatch timestamp, for latency

        /// <summary>The user's audio as a WAV file, kept for a chat model that hears it itself (null: not kept).</summary>
        public byte[]? Heard { get; set; }
    }

    /// <summary>A message for the client; one tagged with a reply is dropped once that reply is cancelled.</summary>
    private readonly record struct Outgoing(string Json, string? Response);

    public RealtimeSession(WebSocket socket, IRealtimeBackend backend, RealtimeConfig config)
    {
        _socket = socket;
        _backend = backend;
        _config = config;
        ResetVad();
    }

    public RealtimeConfig Config => _config;

    public async Task RunAsync(CancellationToken aborted)
    {
        using var link = CancellationTokenSource.CreateLinkedTokenSource(aborted, _closing.Token);
        var writer = Task.Run(() => WriteLoop(link.Token));
        var worker = Task.Run(WorkLoop);
        var drain = Task.Run(() => WatchDrain(link.Token));
        Send(Event("session.created", new JsonObject { ["session"] = Describe(_config, beta: false) }));
        try
        {
            await ReceiveLoop(link.Token);
        }
        catch (Exception e) when (e is OperationCanceledException or WebSocketException)
        {
        }
        finally
        {
            _closing.Cancel();
            CancelActive("client_cancelled");
            _work.Writer.TryComplete();
            try
            {
                await worker;
            }
            catch (Exception)
            {
            }
            _out.Writer.TryComplete();
            try
            {
                await writer;
                await drain;
            }
            catch (Exception)
            {
            }
            if (_socket.State is WebSocketState.Open or WebSocketState.CloseReceived)
            {
                try
                {
                    using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                    await _socket.CloseAsync(WebSocketCloseStatus.NormalClosure, "", timeout.Token);
                }
                catch (Exception)
                {
                }
            }
        }
    }

    // ── the socket ───────────────────────────────────────────────────────

    private async Task ReceiveLoop(CancellationToken cancel)
    {
        var chunk = new byte[64 * 1024];
        using var message = new MemoryStream();
        while (_socket.State == WebSocketState.Open && !cancel.IsCancellationRequested)
        {
            message.SetLength(0);
            WebSocketReceiveResult result;
            do
            {
                result = await _socket.ReceiveAsync(chunk, cancel);
                if (result.MessageType == WebSocketMessageType.Close)
                {
                    return;
                }
                if (message.Length + result.Count > MaxMessageBytes)
                {
                    Error("invalid_request_error", "message_too_large", $"a message is at most {MaxMessageBytes >> 20} MiB");
                    await _socket.CloseAsync(WebSocketCloseStatus.MessageTooBig, "message too large", CancellationToken.None);
                    return;
                }
                message.Write(chunk, 0, result.Count);
            }
            while (!result.EndOfMessage);
            if (result.MessageType != WebSocketMessageType.Text)
            {
                Error("invalid_request_error", "invalid_event", "events are JSON text messages");
                continue;
            }
            JsonDocument doc;
            try
            {
                doc = JsonDocument.Parse(message.GetBuffer().AsMemory(0, (int)message.Length));
            }
            catch (JsonException e)
            {
                Error("invalid_request_error", "invalid_json", $"the message is not JSON: {e.Message}");
                continue;
            }
            using (doc)
            {
                var root = doc.RootElement;
                string? eventId = root.ValueKind == JsonValueKind.Object && root.TryGetProperty("event_id", out var id) && id.ValueKind == JsonValueKind.String
                    ? id.GetString() : null;
                try
                {
                    Handle(root);
                }
                catch (ApiException e)
                {
                    Error(e.Type, e.Code, e.Message, e.Param, eventId);
                }
            }
        }
    }

    private async Task WriteLoop(CancellationToken cancel)
    {
        await foreach (var o in _out.Reader.ReadAllAsync())
        {
            if (o.Response is not null)
            {
                lock (_lock)
                {
                    if (_cancelled.Contains(o.Response))
                    {
                        continue;
                    }
                }
            }
            if (_socket.State != WebSocketState.Open)
            {
                continue;   // drain the channel so writers never block
            }
            try
            {
                await _socket.SendAsync(Encoding.UTF8.GetBytes(o.Json), WebSocketMessageType.Text, true, cancel);
            }
            catch (Exception e) when (e is WebSocketException or OperationCanceledException or ObjectDisposedException)
            {
                _closing.Cancel();
            }
        }
    }

    /// <summary>A server that is draining for an update closes idle sessions (going away), so the drain can finish.</summary>
    private async Task WatchDrain(CancellationToken cancel)
    {
        while (!cancel.IsCancellationRequested)
        {
            try
            {
                await Task.Delay(1000, cancel);
            }
            catch (OperationCanceledException)
            {
                return;
            }
            if (SelfUpdate.IsDraining && Volatile.Read(ref _busy) == 0)
            {
                ServerApp.Log("realtime: closing an idle session, the server is draining for an update");
                try
                {
                    await _socket.CloseOutputAsync(WebSocketCloseStatus.EndpointUnavailable, "the server is updating", CancellationToken.None);
                }
                catch (Exception)
                {
                }
                _closing.Cancel();
                return;
            }
        }
    }

    private void Send(JsonObject e, string? response = null) => _out.Writer.TryWrite(new Outgoing(e.ToJsonString(), response));

    private static JsonObject Event(string type, JsonObject? fields = null)
    {
        var e = new JsonObject { ["type"] = type, ["event_id"] = "event_" + Guid.NewGuid().ToString("N")[..24] };
        if (fields is not null)
        {
            foreach (var (k, v) in fields.ToList())
            {
                fields.Remove(k);
                e[k] = v;
            }
        }
        return e;
    }

    private void Error(string type, string? code, string message, string? param = null, string? eventId = null) =>
        Send(Event("error", new JsonObject
        {
            ["error"] = new JsonObject
            {
                ["type"] = type, ["code"] = code, ["message"] = message, ["param"] = param, ["event_id"] = eventId,
            },
        }));

    private void Enqueue(Func<Task> work)
    {
        Interlocked.Increment(ref _busy);
        if (!_work.Writer.TryWrite(work))
        {
            Interlocked.Decrement(ref _busy);
        }
    }

    private async Task WorkLoop()
    {
        await foreach (var work in _work.Reader.ReadAllAsync())
        {
            try
            {
                await work();
            }
            catch (OperationCanceledException) when (_closing.IsCancellationRequested)
            {
            }
            catch (ApiException e)
            {
                Error(e.Type, e.Code, e.Message, e.Param);
            }
            catch (Exception e)
            {
                ServerApp.Log($"realtime: {e}");
                Error("server_error", null, e.Message);
            }
            finally
            {
                Interlocked.Decrement(ref _busy);
            }
        }
    }

    // ── client events ────────────────────────────────────────────────────

    private void Handle(JsonElement e)
    {
        if (e.ValueKind != JsonValueKind.Object || !e.TryGetProperty("type", out var t) || t.ValueKind != JsonValueKind.String)
        {
            throw new ApiException(400, "an event is a JSON object with a 'type'", code: "invalid_event");
        }
        switch (t.GetString())
        {
            case "session.update":
            case "transcription_session.update":
                Update(e, beta: t.GetString() == "transcription_session.update");
                break;
            case "input_audio_buffer.append":
                Append(e);
                break;
            case "input_audio_buffer.commit":
                Commit();
                break;
            case "input_audio_buffer.clear":
                Drop(End);
                ResetVad();
                Send(Event("input_audio_buffer.cleared"));
                break;
            case "conversation.item.create":
                CreateItem(e);
                break;
            case "response.create":
                RealtimeOnly("response.create");
                lock (_lock)
                {
                    if (_active is not null || _queuedResponses > 0)
                    {
                        throw new ApiException(400, "the conversation already has a reply in progress", code: "conversation_already_has_active_response");
                    }
                    _queuedResponses++;
                }
                var instructions = e.TryGetProperty("response", out var r) && r.ValueKind == JsonValueKind.Object &&
                    r.TryGetProperty("instructions", out var ins) && ins.ValueKind == JsonValueKind.String ? ins.GetString() : null;
                var config = _config;
                Enqueue(() => Respond(instructions is null ? config : config with { Instructions = instructions }, null));
                break;
            case "response.cancel":
                if (!CancelActive("client_cancelled"))
                {
                    throw new ApiException(400, "there is no reply in progress to cancel", code: "response_cancel_not_active");
                }
                break;
            case var other:
                throw new ApiException(400, $"unknown or unsupported event '{other}'", code: "unknown_event", param: "type");
        }
    }

    /// <summary>The session sample just past the buffer's end.</summary>
    private long End => _bufferStart + _count;

    private void RealtimeOnly(string what)
    {
        if (_config.Type != "realtime")
        {
            throw new ApiException(400, $"{what} is for realtime sessions; this is a transcription session", code: "invalid_event");
        }
    }

    private void Update(JsonElement e, bool beta)
    {
        if (!e.TryGetProperty("session", out var s) || s.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "'session' must be an object", param: "session");
        }
        var c = Apply(_config, s, beta, _backend);
        bool vadChanged = c.Vad != _config.Vad || c.InputRate != _config.InputRate;
        if (c.InputRate != _config.InputRate)
        {
            Drop(End);   // samples at the old rate would be heard at the wrong speed
        }
        _config = c;
        if (vadChanged)
        {
            ResetVad();
        }
        Send(Event(beta ? "transcription_session.updated" : "session.updated", new JsonObject { ["session"] = Describe(c, beta) }));
    }

    /// <summary>The chat model of a realtime session, or null when there is none to choose yet.</summary>
    private static string? ChatModel(IRealtimeBackend backend, RealtimeConfig c)
    {
        try
        {
            return c.Type == "realtime" ? backend.Choose(c.Model, Capability.Chat) : null;
        }
        catch (ApiException)
        {
            return null;
        }
    }

    /// <summary><paramref name="name"/> when it is one of the session's chat model's own voices (case as the model
    /// spells it), else null.</summary>
    private static string? OwnVoice(IRealtimeBackend backend, RealtimeConfig c, string name) =>
        ChatModel(backend, c) is { } chat ? backend.OwnVoices(chat).FirstOrDefault(v => v.Equals(name, StringComparison.OrdinalIgnoreCase)) : null;

    /// <summary>Whether a reply is said by the chat model itself: it has voices of its own, no speech model was
    /// named, and the voice (if set) is one of its own. Otherwise the session's speech model says it.</summary>
    private static bool SpeaksItself(IRealtimeBackend backend, RealtimeConfig c, string chat) =>
        c.SpeechModel is null && backend.OwnVoices(chat) is { Count: > 0 } own &&
        (c.Voice is null || own.Contains(c.Voice, StringComparer.OrdinalIgnoreCase));

    /// <summary>A config with a session object's fields applied (GA and beta names); nothing changes on an error.</summary>
    public static RealtimeConfig Apply(RealtimeConfig c, JsonElement s, bool beta, IRealtimeBackend backend)
    {
        static string? Str(JsonElement o, string n) => o.ValueKind == JsonValueKind.Object && o.TryGetProperty(n, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
        static JsonElement Obj(JsonElement o, string n) => o.ValueKind == JsonValueKind.Object && o.TryGetProperty(n, out var v) ? v : default;

        if (beta)
        {
            c = c with { Type = "transcription" };
        }
        if (Str(s, "type") is { } type)
        {
            c = type is "realtime" or "transcription" ? c with { Type = type }
                : throw new ApiException(400, $"session type '{type}' is not offered: realtime or transcription", param: "session.type");
        }
        if (Str(s, "model") is { } model && c.Type == "realtime")
        {
            c = c with { Model = backend.Choose(model, Capability.Chat) };
        }
        if (Obj(s, "instructions") is { ValueKind: JsonValueKind.String or JsonValueKind.Null } instructions)
        {
            c = c with { Instructions = instructions.ValueKind == JsonValueKind.String ? instructions.GetString() : null };
        }
        var modalities = Obj(s, "output_modalities") is { ValueKind: JsonValueKind.Array } om ? om : Obj(s, "modalities");
        if (modalities.ValueKind == JsonValueKind.Array)
        {
            var names = modalities.EnumerateArray().Select(m => m.GetString()).ToList();
            if (names.Any(n => n is not ("text" or "audio")) || names.Count == 0)
            {
                throw new ApiException(400, "output_modalities are [\"audio\"] or [\"text\"]", param: "session.output_modalities");
            }
            c = c with { Audio = names.Contains("audio") };
        }

        var audio = Obj(s, "audio");
        var input = Obj(audio, "input");
        var output = Obj(audio, "output");

        // Input format: {"type": "audio/pcm", "rate": 24000} (GA) or "pcm16" (beta).
        var inFormat = Obj(input, "format");
        if (inFormat.ValueKind == JsonValueKind.Object)
        {
            c = c with { InputRate = PcmRate(inFormat, "session.audio.input.format", input: true) };
        }
        else if (Str(s, "input_audio_format") is { } inBeta)
        {
            c = inBeta == "pcm16" ? c with { InputRate = 24000 }
                : throw new ApiException(400, $"input_audio_format '{inBeta}' is not offered: pcm16", param: "session.input_audio_format");
        }
        var outFormat = Obj(output, "format");
        if (outFormat.ValueKind == JsonValueKind.Object)
        {
            PcmRate(outFormat, "session.audio.output.format", input: false);
        }
        else if (Str(s, "output_audio_format") is { } outBeta && outBeta != "pcm16")
        {
            throw new ApiException(400, $"output_audio_format '{outBeta}' is not offered: pcm16", param: "session.output_audio_format");
        }

        var transcription = Obj(input, "transcription") is { ValueKind: JsonValueKind.Object } gt ? gt : Obj(s, "input_audio_transcription");
        if (transcription.ValueKind == JsonValueKind.Object)
        {
            string? asr = Str(transcription, "model");
            c = c with
            {
                TranscriptionModel = asr is null ? c.TranscriptionModel : backend.Choose(asr, Capability.Transcription),
                Language = Str(transcription, "language") is { Length: > 0 } lang ? lang : null,
                Prompt = Str(transcription, "prompt") is { Length: > 0 } prompt ? prompt : null,
            };
        }

        bool hasTurn = input.ValueKind == JsonValueKind.Object && input.TryGetProperty("turn_detection", out var turn) ||
                       s.TryGetProperty("turn_detection", out turn);
        if (hasTurn)
        {
            c = c with { Vad = Turn(turn) };
        }

        var voice = Obj(output, "voice") is { ValueKind: not JsonValueKind.Undefined } v1 ? v1 : Obj(s, "voice");
        if (voice.ValueKind is JsonValueKind.String or JsonValueKind.Object)
        {
            string? name = voice.ValueKind == JsonValueKind.String ? voice.GetString() : Str(voice, "id");
            if (name is null)
            {
                throw new ApiException(400, "a voice is a name, or {\"id\": name}", param: "session.audio.output.voice");
            }
            c = c with { Voice = OwnVoice(backend, c, name) ?? backend.Voice(name).Name };
        }
        if ((Str(output, "model") ?? Str(s, "speech_model")) is { } speech)
        {
            c = c with { SpeechModel = backend.Choose(speech, Capability.Speech) };
        }
        if (Obj(output, "speed") is { ValueKind: JsonValueKind.Number } speed)
        {
            c = c with { Speed = Amql.Server.Voice.CheckSpeed(speed.GetDouble(), "session.audio.output.speed") };
        }
        var most = Obj(s, "max_output_tokens") is { ValueKind: not JsonValueKind.Undefined } mo ? mo : Obj(s, "max_response_output_tokens");
        if (most.ValueKind == JsonValueKind.Number)
        {
            c = c with { MaxOutputTokens = most.TryGetInt32(out int n) && n >= 1 ? n : throw new ApiException(400, "max_output_tokens must be at least 1", param: "session.max_output_tokens") };
        }
        else if (most.ValueKind == JsonValueKind.String && most.GetString() == "inf")
        {
            c = c with { MaxOutputTokens = null };
        }
        if (Obj(s, "temperature") is { ValueKind: JsonValueKind.Number } temperature)
        {
            c = c with { Temperature = temperature.GetSingle() };
        }
        return c;
    }

    private static int PcmRate(JsonElement format, string param, bool input)
    {
        string? type = format.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
        if (type != "audio/pcm")
        {
            throw new ApiException(400, $"audio format '{type}' is not offered: audio/pcm (16-bit mono)", param: param);
        }
        int rate = format.TryGetProperty("rate", out var r) && r.TryGetInt32(out int given) ? given : 24000;
        // Input at other rates is resampled (an AMQL extension); output is 24 kHz, as OpenAI's.
        if (input ? rate is < 8000 or > 48000 : rate != OutputRate)
        {
            throw new ApiException(400, input ? $"an input rate of {rate} Hz is not offered: 8000 to 48000" : $"output is {OutputRate} Hz", param: param + ".rate");
        }
        return rate;
    }

    private static VadSettings? Turn(JsonElement turn)
    {
        if (turn.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (turn.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "turn_detection is null or an object", param: "session.turn_detection");
        }
        string type = turn.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString()! : "server_vad";
        if (type != "server_vad")
        {
            throw new ApiException(400, $"turn_detection '{type}' is not offered: server_vad, or null to commit from the client", param: "session.turn_detection.type");
        }
        var d = new VadSettings();
        double threshold = turn.TryGetProperty("threshold", out var th) && th.ValueKind == JsonValueKind.Number ? th.GetDouble() : d.Threshold;
        int prefix = turn.TryGetProperty("prefix_padding_ms", out var p) && p.ValueKind == JsonValueKind.Number ? p.GetInt32() : d.PrefixPaddingMs;
        int silence = turn.TryGetProperty("silence_duration_ms", out var sd) && sd.ValueKind == JsonValueKind.Number ? sd.GetInt32() : d.SilenceDurationMs;
        if (threshold is < 0 or > 1 || prefix is < 0 or > 10_000 || silence is < 20 or > 10_000)
        {
            throw new ApiException(400, "turn_detection: threshold is 0 to 1, prefix_padding_ms 0 to 10000, silence_duration_ms 20 to 10000", param: "session.turn_detection");
        }
        return new VadSettings(threshold, prefix, silence,
            !(turn.TryGetProperty("create_response", out var cr) && cr.ValueKind == JsonValueKind.False),
            !(turn.TryGetProperty("interrupt_response", out var ir) && ir.ValueKind == JsonValueKind.False));
    }

    /// <summary>The session as OpenAI describes it (GA shape), or the beta's transcription session.</summary>
    public static JsonObject Describe(RealtimeConfig c, bool beta)
    {
        JsonNode? Turn() => c.Vad is { } v
            ? new JsonObject
            {
                ["type"] = "server_vad", ["threshold"] = v.Threshold, ["prefix_padding_ms"] = v.PrefixPaddingMs,
                ["silence_duration_ms"] = v.SilenceDurationMs, ["create_response"] = v.CreateResponse, ["interrupt_response"] = v.InterruptResponse,
            }
            : null;
        JsonObject Transcription() => new() { ["model"] = c.TranscriptionModel, ["language"] = c.Language, ["prompt"] = c.Prompt ?? "" };
        if (beta)
        {
            return new JsonObject
            {
                ["id"] = c.Id, ["object"] = "realtime.transcription_session",
                ["input_audio_format"] = c.InputRate == 24000 ? "pcm16" : $"pcm16@{c.InputRate}",
                ["input_audio_transcription"] = Transcription(),
                ["turn_detection"] = Turn(),
            };
        }
        var input = new JsonObject
        {
            ["format"] = new JsonObject { ["type"] = "audio/pcm", ["rate"] = c.InputRate },
            ["transcription"] = Transcription(),
            ["turn_detection"] = Turn(),
        };
        if (c.Type == "transcription")
        {
            return new JsonObject
            {
                ["type"] = "transcription", ["object"] = "realtime.transcription_session", ["id"] = c.Id,
                ["audio"] = new JsonObject { ["input"] = input },
            };
        }
        return new JsonObject
        {
            ["type"] = "realtime", ["object"] = "realtime.session", ["id"] = c.Id, ["model"] = c.Model,
            ["output_modalities"] = new JsonArray(c.Audio ? "audio" : "text"),
            ["instructions"] = c.Instructions ?? "",
            ["audio"] = new JsonObject
            {
                ["input"] = input,
                ["output"] = new JsonObject
                {
                    ["format"] = new JsonObject { ["type"] = "audio/pcm", ["rate"] = OutputRate },
                    ["voice"] = c.Voice, ["model"] = c.SpeechModel, ["speed"] = c.Speed ?? 1.0,
                },
            },
            ["max_output_tokens"] = c.MaxOutputTokens is { } n ? n : "inf",
        };
    }

    // ── the input buffer ─────────────────────────────────────────────────

    private void ResetVad()
    {
        var c = _config;
        _vad = c.Vad is { } v ? new EnergyVad(c.InputRate, v.Threshold, v.SilenceDurationMs) : null;
        // The detector counts from the buffer's end; its positions are offset by it.
        _vadOrigin = End;
        _speechItem = null;
    }

    private long _vadOrigin;

    private void Append(JsonElement e)
    {
        if (!e.TryGetProperty("audio", out var a) || a.ValueKind != JsonValueKind.String)
        {
            throw new ApiException(400, "'audio' (base64 16-bit PCM) is required", param: "audio");
        }
        byte[] bytes;
        try
        {
            bytes = Convert.FromBase64String(a.GetString()!);
        }
        catch (FormatException)
        {
            throw new ApiException(400, "'audio' is not base64", param: "audio");
        }
        var c = _config;
        int n = bytes.Length / 2;
        if (_count + n > (long)ServerApp.MaxTranscriptionSeconds * c.InputRate)
        {
            throw new ApiException(400, $"the input audio buffer holds at most {ServerApp.MaxTranscriptionSeconds / 60} minutes: commit or clear it",
                code: "input_audio_buffer_full");
        }
        if (_count + n > _buffer.Length)
        {
            Array.Resize(ref _buffer, Math.Max(_buffer.Length * 2, _count + n));
        }
        for (int i = 0; i < n; i++)
        {
            _buffer[_count + i] = BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(2 * i)) / 32768f;
        }
        _count += n;
        if (_vad is null || c.Vad is not { } v)
        {
            return;
        }
        foreach (var change in _vad.Feed(_buffer.AsSpan(_count - n, n)))
        {
            long at = _vadOrigin + change.Sample;
            if (change.Started)
            {
                _speechItem = NewId("item");
                _speechStart = Math.Max(_bufferStart, at - (long)v.PrefixPaddingMs * c.InputRate / 1000);
                Send(Event("input_audio_buffer.speech_started", new JsonObject { ["audio_start_ms"] = Ms(_speechStart, c), ["item_id"] = _speechItem }));
                if (v.InterruptResponse)
                {
                    CancelActive("turn_detected");
                }
            }
            else
            {
                string item = _speechItem ?? NewId("item");
                Send(Event("input_audio_buffer.speech_stopped", new JsonObject { ["audio_end_ms"] = Ms(at, c), ["item_id"] = item }));
                var samples = _buffer.AsSpan((int)(_speechStart - _bufferStart), (int)(at - _speechStart)).ToArray();
                Drop(at);
                _speechItem = null;
                Committed(item, samples, c, respond: c.Type == "realtime" && v.CreateResponse);
            }
        }
        if (!_vad.Speaking)
        {
            // Keep only the padding a start would reach back to.
            Drop(Math.Max(_bufferStart, End - (long)v.PrefixPaddingMs * c.InputRate / 1000 - (long)c.InputRate * EnergyVad.FrameMs * (EnergyVad.StartFrames + 1) / 1000));
        }
    }

    private static long Ms(long sample, RealtimeConfig c) => sample * 1000 / c.InputRate;

    /// <summary>Drops the buffer before a session sample.</summary>
    private void Drop(long before)
    {
        int n = (int)Math.Clamp(before - _bufferStart, 0, _count);
        if (n == 0)
        {
            return;
        }
        Array.Copy(_buffer, n, _buffer, 0, _count - n);
        _count -= n;
        _bufferStart += n;
    }

    private void Commit()
    {
        var c = _config;
        if (_count < c.InputRate / 10)
        {
            throw new ApiException(400, $"the input audio buffer holds {_count * 1000 / c.InputRate} ms; a commit needs at least 100 ms",
                code: "input_audio_buffer_commit_empty");
        }
        string item = _speechItem ?? NewId("item");
        var samples = _buffer.AsSpan(0, _count).ToArray();
        Drop(End);
        ResetVad();
        Committed(item, samples, c, respond: false);
    }

    private void Committed(string itemId, float[] samples, RealtimeConfig c, bool respond)
    {
        string? previous;
        var item = new Item(itemId, "user") { Audio = true, CommittedAt = Stopwatch.GetTimestamp() };
        lock (_lock)
        {
            previous = _items.Count > 0 ? _items[^1].Id : null;
            _items.Add(item);
            if (respond)
            {
                _queuedResponses++;
            }
        }
        Send(Event("input_audio_buffer.committed", new JsonObject { ["previous_item_id"] = previous, ["item_id"] = itemId }));
        Send(Event("conversation.item.added", new JsonObject { ["previous_item_id"] = previous, ["item"] = ItemJson(item, "in_progress") }));
        // A chat model that hears takes the audio itself; it is transcribed too only when the session names a recogniser.
        if (c.Type == "realtime" && ChatModel(_backend, c) is { } chat && _backend.Hears(chat))
        {
            item.Heard = AudioFile.WriteWav(samples, c.InputRate, 1);
            if (c.TranscriptionModel is not null)
            {
                Enqueue(() => Hear(item, samples, c));
            }
            else
            {
                Send(Event("conversation.item.done", new JsonObject { ["item"] = ItemJson(item, "completed") }));
            }
        }
        else
        {
            Enqueue(() => Hear(item, samples, c));
        }
        if (respond)
        {
            Enqueue(() => Respond(c, item));
        }
    }

    private async Task Hear(Item item, float[] samples, RealtimeConfig c)
    {
        var clock = Stopwatch.StartNew();
        string text;
        try
        {
            string model = _backend.Choose(c.TranscriptionModel, Capability.Transcription);
            text = await _backend.Transcribe(model, samples, c.InputRate, c.Language, c.Prompt,
                delta => Send(Event("conversation.item.input_audio_transcription.delta", new JsonObject
                {
                    ["item_id"] = item.Id, ["content_index"] = 0, ["delta"] = delta,
                })), _closing.Token);
        }
        catch (ApiException e)
        {
            item.Text = "";
            Send(Event("conversation.item.input_audio_transcription.failed", new JsonObject
            {
                ["item_id"] = item.Id, ["content_index"] = 0,
                ["error"] = new JsonObject { ["type"] = e.Type, ["code"] = e.Code, ["message"] = e.Message, ["param"] = e.Param },
            }));
            return;
        }
        item.Text = text;
        double seconds = samples.Length / (double)c.InputRate;
        ServerApp.Log($"realtime: heard {seconds:F1} s in {clock.ElapsedMilliseconds} ms: {JsonSerializer.Serialize(text.Length > 60 ? text[..60] + "…" : text)}");
        Send(Event("conversation.item.input_audio_transcription.completed", new JsonObject
        {
            ["item_id"] = item.Id, ["content_index"] = 0, ["transcript"] = text,
            ["usage"] = new JsonObject { ["type"] = "duration", ["seconds"] = Math.Ceiling(seconds) },
        }));
        Send(Event("conversation.item.done", new JsonObject { ["item"] = ItemJson(item, "completed") }));
    }

    private static string NewId(string prefix) => prefix + "_" + Guid.NewGuid().ToString("N")[..24];

    private static JsonObject ItemJson(Item item, string status)
    {
        JsonObject Part() => item.Role == "user"
            ? item.Audio
                ? new JsonObject { ["type"] = "input_audio", ["transcript"] = item.Text }
                : new JsonObject { ["type"] = "input_text", ["text"] = item.Text }
            : item.Audio
                ? new JsonObject { ["type"] = "output_audio", ["transcript"] = item.Text ?? "" }
                : new JsonObject { ["type"] = "output_text", ["text"] = item.Text ?? "" };
        return new JsonObject
        {
            ["id"] = item.Id, ["object"] = "realtime.item", ["type"] = "message", ["role"] = item.Role, ["status"] = status,
            ["content"] = item.Role == "assistant" && status == "in_progress" ? new JsonArray() : new JsonArray(Part()),
        };
    }

    private void CreateItem(JsonElement e)
    {
        RealtimeOnly("conversation.item.create");
        if (!e.TryGetProperty("item", out var it) || it.ValueKind != JsonValueKind.Object)
        {
            throw new ApiException(400, "'item' must be an object", param: "item");
        }
        string type = it.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString()! : "message";
        string role = it.TryGetProperty("role", out var r) && r.ValueKind == JsonValueKind.String ? r.GetString()! : "user";
        if (type != "message" || role is not ("user" or "assistant" or "system"))
        {
            throw new ApiException(400, "only message items (user, assistant or system) can be created", param: "item");
        }
        var text = new StringBuilder();
        if (it.TryGetProperty("content", out var content) && content.ValueKind == JsonValueKind.Array)
        {
            foreach (var part in content.EnumerateArray())
            {
                string pt = part.TryGetProperty("type", out var ptt) ? ptt.GetString() ?? "" : "";
                if (pt is "input_text" or "text" or "output_text" && part.TryGetProperty("text", out var tx) && tx.ValueKind == JsonValueKind.String)
                {
                    text.Append(tx.GetString());
                }
                else
                {
                    throw new ApiException(400, $"content part '{pt}' cannot be created here: send text (audio goes through input_audio_buffer)", param: "item.content");
                }
            }
        }
        var item = new Item(it.TryGetProperty("id", out var id) && id.ValueKind == JsonValueKind.String ? id.GetString()! : NewId("item"), role)
        {
            Text = text.ToString(),
        };
        string? previous;
        lock (_lock)
        {
            previous = _items.Count > 0 ? _items[^1].Id : null;
            _items.Add(item);
        }
        Send(Event("conversation.item.added", new JsonObject { ["previous_item_id"] = previous, ["item"] = ItemJson(item, "completed") }));
        Send(Event("conversation.item.done", new JsonObject { ["previous_item_id"] = previous, ["item"] = ItemJson(item, "completed") }));
    }

    // ── replies ──────────────────────────────────────────────────────────

    /// <summary>Cancels the reply in progress, if there is one.</summary>
    private bool CancelActive(string reason)
    {
        lock (_lock)
        {
            if (_active is not { } a)
            {
                return false;
            }
            _active = a with { Reason = reason };
            _cancelled.Add(a.Id);
            a.Cancel.Cancel();
            return true;
        }
    }

    private List<ChatMessage> Messages(RealtimeConfig c, Item reply)
    {
        var messages = new List<ChatMessage>();
        if (c.Instructions is { Length: > 0 } instructions)
        {
            messages.Add(new ChatMessage("system", instructions));
        }
        lock (_lock)
        {
            foreach (var item in _items)
            {
                if (item.Heard is { } heard && item != reply)
                {
                    messages.Add(new ChatMessage(item.Role, "") { Parts = [new ChatPart(null) { Audio = heard }] });
                    continue;
                }
                if (item == reply || string.IsNullOrWhiteSpace(item.Text))
                {
                    continue;
                }
                if (item.Role == "system")
                {
                    if (messages.Count == 0)
                    {
                        messages.Add(new ChatMessage("system", item.Text!));
                    }
                    continue;   // the template takes one system message, first
                }
                messages.Add(new ChatMessage(item.Role, item.Text!));
            }
        }
        return messages;
    }

    private async Task Respond(RealtimeConfig c, Item? after)
    {
        string responseId = NewId("resp");
        using var cancel = CancellationTokenSource.CreateLinkedTokenSource(_closing.Token);
        var item = new Item(NewId("item"), "assistant") { Audio = c.Audio, Text = "" };
        string? previous;
        lock (_lock)
        {
            _queuedResponses = Math.Max(0, _queuedResponses - 1);
            _active = (responseId, cancel, "client_cancelled");
            previous = _items.Count > 0 ? _items[^1].Id : null;
        }
        // A turn that was spoken over before its reply began is not answered.
        bool interrupted = after is not null && _speechItem is not null && c.Vad is { InterruptResponse: true };
        JsonObject Response(string status, JsonObject? details = null, JsonArray? output = null, JsonObject? usage = null) => new()
        {
            ["id"] = responseId, ["object"] = "realtime.response", ["status"] = status, ["status_details"] = details,
            ["output"] = output ?? new JsonArray(), ["conversation_id"] = c.Id,
            ["output_modalities"] = new JsonArray(c.Audio ? "audio" : "text"),
            ["max_output_tokens"] = c.MaxOutputTokens is { } n ? n : "inf",
            ["audio"] = new JsonObject { ["output"] = new JsonObject { ["format"] = new JsonObject { ["type"] = "audio/pcm", ["rate"] = OutputRate }, ["voice"] = c.Voice } },
            ["usage"] = usage,
        };
        Send(Event("response.created", new JsonObject { ["response"] = Response("in_progress") }));

        string chat, speech = "";
        Voice? voice = null;
        string? ownVoice = null;
        try
        {
            if (interrupted)
            {
                cancel.Cancel();
                lock (_lock)
                {
                    _active = (responseId, cancel, "turn_detected");
                }
            }
            chat = _backend.Choose(c.Model, Capability.Chat);
            if (c.Audio && SpeaksItself(_backend, c, chat))
            {
                ownVoice = c.Voice ?? _backend.OwnVoices(chat)[0];
            }
            else if (c.Audio)
            {
                speech = _backend.Choose(c.SpeechModel, Capability.Speech);
                voice = _backend.Voice(c.Voice ?? throw new ApiException(400,
                    "a spoken reply needs a voice: set session.audio.output.voice (GET /v1/audio/voices lists them)", code: "voice_not_found", param: "session.audio.output.voice"));
            }
        }
        catch (ApiException e)
        {
            Finish();
            Error(e.Type, e.Code, e.Message, e.Param);
            Send(Event("response.done", new JsonObject
            {
                ["response"] = Response("failed", new JsonObject
                {
                    ["type"] = "failed", ["error"] = new JsonObject { ["type"] = e.Type, ["code"] = e.Code, ["message"] = e.Message },
                }),
            }));
            return;
        }

        lock (_lock)
        {
            _items.Add(item);
        }
        Send(Event("conversation.item.added", new JsonObject { ["previous_item_id"] = previous, ["item"] = ItemJson(item, "in_progress") }));
        Send(Event("response.output_item.added", new JsonObject { ["response_id"] = responseId, ["output_index"] = 0, ["item"] = ItemJson(item, "in_progress") }));
        Send(Event("response.content_part.added", new JsonObject
        {
            ["response_id"] = responseId, ["item_id"] = item.Id, ["output_index"] = 0, ["content_index"] = 0,
            ["part"] = c.Audio ? new JsonObject { ["type"] = "output_audio", ["transcript"] = "" } : new JsonObject { ["type"] = "output_text", ["text"] = "" },
        }));

        JsonObject Delta(string type, string delta) => Event(type, new JsonObject
        {
            ["response_id"] = responseId, ["item_id"] = item.Id, ["output_index"] = 0, ["content_index"] = 0, ["delta"] = delta,
        });

        var clock = Stopwatch.StartNew();
        double firstText = -1, firstAudio = -1;
        var written = new StringBuilder();
        var said = new StringBuilder();
        var sentences = Channel.CreateUnbounded<string>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        var cutter = new SentenceCutter();
        Exception? failure = null;
        void SendAudio(float[] samples, int rate)
        {
            if (cancel.IsCancellationRequested || samples.Length == 0)
            {
                return;
            }
            var pcm = rate == OutputRate ? samples : Resampler.Resample(samples, rate, OutputRate);
            var bytes = new byte[pcm.Length * 2];
            AudioFile.Pcm16(pcm, bytes);
            if (firstAudio < 0)
            {
                firstAudio = clock.Elapsed.TotalMilliseconds;
                if (after?.CommittedAt is { } committed)
                {
                    ServerApp.Log($"realtime: first reply audio {Stopwatch.GetElapsedTime(committed).TotalMilliseconds:F0} ms after the commit " +
                        $"({firstText:F0} ms to the first text, {firstAudio:F0} ms to the first audio from the reply's start)");
                }
            }
            Send(Delta("response.output_audio.delta", Convert.ToBase64String(bytes)), responseId);
        }
        var replying = Task.Run(async () =>
        {
            try
            {
                if (ownVoice is not null)
                {
                    // The model says its reply itself, once it is written: the transcript goes as it is written.
                    await _backend.ReplySpoken(chat, Messages(c, item), new RealtimeReplyOptions(c.MaxOutputTokens, c.Temperature), ownVoice, delta =>
                    {
                        if (cancel.IsCancellationRequested)
                        {
                            return;
                        }
                        if (firstText < 0)
                        {
                            firstText = clock.Elapsed.TotalMilliseconds;
                        }
                        lock (written)
                        {
                            written.Append(delta);
                            said.Append(delta);
                        }
                        Send(Delta("response.output_audio_transcript.delta", delta), responseId);
                    }, SendAudio, cancel.Token);
                    return;
                }
                await _backend.Reply(chat, Messages(c, item), new RealtimeReplyOptions(c.MaxOutputTokens, c.Temperature), delta =>
                {
                    if (cancel.IsCancellationRequested)
                    {
                        return;
                    }
                    if (firstText < 0)
                    {
                        firstText = clock.Elapsed.TotalMilliseconds;
                    }
                    lock (written)
                    {
                        written.Append(delta);
                    }
                    if (c.Audio)
                    {
                        foreach (string s in cutter.Add(delta))
                        {
                            sentences.Writer.TryWrite(s);
                        }
                    }
                    else
                    {
                        Send(Delta("response.output_text.delta", delta), responseId);
                    }
                }, cancel.Token);
                if (c.Audio && !cancel.IsCancellationRequested && cutter.Flush() is { } rest)
                {
                    sentences.Writer.TryWrite(rest);
                }
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested)
            {
            }
            catch (Exception e)
            {
                failure = e;
                cancel.Cancel();
            }
            finally
            {
                sentences.Writer.TryComplete();
            }
        });
        if (c.Audio)
        {
            try
            {
                await foreach (string sentence in sentences.Reader.ReadAllAsync(cancel.Token))
                {
                    string piece = (said.Length > 0 ? " " : "") + sentence;
                    said.Append(piece);
                    Send(Delta("response.output_audio_transcript.delta", piece), responseId);
                    var speaking = _backend.Speak(speech, c.Speed is { } pace ? voice! with { Speed = pace } : voice!, sentence, null, SendAudio, cancel.Token);
                    // A cancelled reply ends now: the speech model stops at its next frame on its own time,
                    // still holding its gate, and nothing more it makes is sent.
                    _ = speaking.ContinueWith(t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);
                    await speaking.WaitAsync(cancel.Token);
                }
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested)
            {
            }
            catch (Exception e)
            {
                failure ??= e;
                cancel.Cancel();
            }
        }
        try
        {
            await replying.WaitAsync(cancel.Token);   // the chat model stops at its next token
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
        }

        string reason;
        lock (_lock)
        {
            reason = _active?.Reason ?? "client_cancelled";
        }
        bool cancelled = cancel.IsCancellationRequested && failure is null;
        string text;
        lock (written)
        {
            text = c.Audio ? said.ToString() : written.ToString();
        }
        item.Text = text;   // a reply cut short is remembered as far as it was said
        Finish();
        if (failure is ApiException api)
        {
            Error(api.Type, api.Code, api.Message, api.Param);
        }
        else if (failure is not null)
        {
            ServerApp.Log($"realtime: the reply failed{Environment.NewLine}{failure}");
            Error("server_error", null, failure.Message);
        }
        string status = failure is not null ? "failed" : cancelled ? "cancelled" : "completed";
        if (!cancelled && failure is null)
        {
            if (c.Audio)
            {
                Send(Event("response.output_audio.done", new JsonObject { ["response_id"] = responseId, ["item_id"] = item.Id, ["output_index"] = 0, ["content_index"] = 0 }));
                Send(Event("response.output_audio_transcript.done", new JsonObject
                {
                    ["response_id"] = responseId, ["item_id"] = item.Id, ["output_index"] = 0, ["content_index"] = 0, ["transcript"] = text,
                }));
            }
            else
            {
                Send(Event("response.output_text.done", new JsonObject
                {
                    ["response_id"] = responseId, ["item_id"] = item.Id, ["output_index"] = 0, ["content_index"] = 0, ["text"] = text,
                }));
            }
        }
        var done = ItemJson(item, cancelled || failure is not null ? "incomplete" : "completed");
        Send(Event("response.content_part.done", new JsonObject
        {
            ["response_id"] = responseId, ["item_id"] = item.Id, ["output_index"] = 0, ["content_index"] = 0, ["part"] = done["content"]![0]!.DeepClone(),
        }));
        Send(Event("response.output_item.done", new JsonObject { ["response_id"] = responseId, ["output_index"] = 0, ["item"] = done.DeepClone() }));
        Send(Event("conversation.item.done", new JsonObject { ["item"] = done.DeepClone() }));
        Send(Event("response.done", new JsonObject
        {
            ["response"] = Response(status,
                cancelled ? new JsonObject { ["type"] = "cancelled", ["reason"] = reason }
                : failure is not null ? new JsonObject { ["type"] = "failed", ["error"] = new JsonObject { ["type"] = "server_error", ["message"] = failure.Message } }
                : null,
                new JsonArray(done.DeepClone()),
                new JsonObject
                {
                    // AMQL's own: from the reply's start to its first text and first audio.
                    ["amql_first_text_ms"] = firstText < 0 ? null : Math.Round(firstText, 1),
                    ["amql_first_audio_ms"] = firstAudio < 0 ? null : Math.Round(firstAudio, 1),
                }),
        }));
        ServerApp.Log($"realtime: reply {status} in {clock.ElapsedMilliseconds} ms ({text.Length} characters{(c.Audio ? " said" : "")})");

        void Finish()
        {
            lock (_lock)
            {
                if (_active?.Id == responseId)
                {
                    _active = null;
                }
            }
        }
    }
}
