using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace Amql.Server;

/// <summary>What a realtime session needs of the server's models: choose them by name, hear a clip,
/// write a reply, speak a sentence. The server's own goes through the registry (each use leases its
/// model and takes its gate); tests put fakes in its place.</summary>
public interface IRealtimeBackend
{
    /// <summary>The id of the model a session names (or, unnamed, the only one) for a use; an
    /// <see cref="ApiException"/> says why there is none.</summary>
    string Choose(string? name, Capability need);

    /// <summary>Whether a named model is known to serve a use (false when it does not, or is not yet known).</summary>
    bool Serves(string name, Capability need);

    /// <summary>A voice by name or alias; an <see cref="ApiException"/> when there is none.</summary>
    Voice Voice(string name);

    /// <summary>The transcript of mono samples at <paramref name="rate"/>, the pieces handed to <paramref name="onDelta"/> as they are said.</summary>
    Task<string> Transcribe(string model, float[] samples, int rate, string? language, string? prompt, Action<string> onDelta, CancellationToken cancel);

    /// <summary>A chat reply to <paramref name="messages"/>, its text handed to <paramref name="onText"/> as it is written;
    /// it stops at the next token once <paramref name="cancel"/> is cancelled.</summary>
    Task<string> Reply(string model, IReadOnlyList<ChatMessage> messages, RealtimeReplyOptions options, Action<string> onText, CancellationToken cancel);

    /// <summary>Says <paramref name="text"/> in a voice, handing mono samples and their rate to <paramref name="onAudio"/>
    /// as they are made; stops at the next frame once <paramref name="cancel"/> is cancelled.</summary>
    Task Speak(string model, Voice voice, string text, string? language, Action<float[], int> onAudio, CancellationToken cancel);

    /// <summary>Whether a chat model hears audio itself (read from its container; no load).</summary>
    bool Hears(string model) => false;

    /// <summary>The voices a chat model speaks its replies in itself (read from its container; empty: none).</summary>
    IReadOnlyList<string> OwnVoices(string model) => [];

    /// <summary>A chat reply said in the model's own voice: its text to <paramref name="onText"/> as it is written,
    /// then its audio to <paramref name="onAudio"/> as it is made; stops at the next token or frame once
    /// <paramref name="cancel"/> is cancelled.</summary>
    Task<string> ReplySpoken(string model, IReadOnlyList<ChatMessage> messages, RealtimeReplyOptions options, string voice,
        Action<string> onText, Action<float[], int> onAudio, CancellationToken cancel) =>
        throw new ApiException(400, $"model '{model}' does not speak its replies itself", code: "model_not_supported", param: "session.audio.output.model");
}

/// <summary>How a realtime reply is written: a token limit (null: the model's default) and a temperature (null: its default).</summary>
public sealed record RealtimeReplyOptions(int? MaxTokens = null, float? Temperature = null);

public static partial class ServerApp
{
    /// <summary>Backends put in place of the server's own, per registry (for tests): given the server's, return the one to use.</summary>
    internal static readonly ConditionalWeakTable<ModelRegistry, Func<IRealtimeBackend, IRealtimeBackend>> RealtimeBackends = new();

    private static void MapRealtime(WebApplication app, ModelRegistry models, ServerSettings settings)
    {
        app.UseWebSockets(new WebSocketOptions { KeepAliveInterval = TimeSpan.FromSeconds(30) });
        app.MapGet("/v1/realtime", (HttpContext ctx) => Realtime(ctx, models, settings));
    }

    /// <summary>
    /// <c>GET /v1/realtime</c>, a WebSocket speaking OpenAI's Realtime events (see <see cref="RealtimeSession"/>).
    /// <c>?model=</c> names a transcription model (a transcription session) or a chat model (a realtime session);
    /// <c>?intent=transcription</c> asks for a transcription session. A name that cannot serve is refused
    /// before the upgrade, as an ordinary error reply.
    /// </summary>
    private static async Task Realtime(HttpContext ctx, ModelRegistry models, ServerSettings settings)
    {
        if (!ctx.WebSockets.IsWebSocketRequest)
        {
            throw new ApiException(400, "/v1/realtime is a WebSocket: connect with an Upgrade: websocket request");
        }
        IRealtimeBackend backend = new RegistryRealtimeBackend(models, settings);
        if (RealtimeBackends.TryGetValue(models, out var replace))
        {
            backend = replace(backend);
        }
        string? model = ctx.Request.Query["model"].FirstOrDefault() is { Length: > 0 } m ? m : null;
        string? intent = ctx.Request.Query["intent"].FirstOrDefault();
        if (intent is { Length: > 0 } && intent is not ("transcription" or "realtime"))
        {
            throw new ApiException(400, $"'intent' {intent} is not offered: use transcription, or leave it out", param: "intent");
        }
        var config = new RealtimeConfig();
        if (intent == "transcription" || (model is not null && backend.Serves(model, Capability.Transcription)))
        {
            config = config with
            {
                Type = "transcription",
                TranscriptionModel = model is null ? null : backend.Choose(model, Capability.Transcription),
            };
        }
        else if (model is not null)
        {
            config = config with { Model = backend.Choose(model, Capability.Chat) };
        }
        if (ServerStats.Current is { } trace && (config.Model ?? config.TranscriptionModel) is { } named)
        {
            trace.Model = named;
        }
        string? protocol = ctx.WebSockets.WebSocketRequestedProtocols.FirstOrDefault(p => p == "realtime");
        using var socket = await ctx.WebSockets.AcceptWebSocketAsync(protocol);
        var session = new RealtimeSession(socket, backend, config);
        await session.RunAsync(ctx.RequestAborted);
    }

    // ── audio content parts in chat ──────────────────────────────────────

    /// <summary>An <c>input_audio</c> content part (<c>{"input_audio": {"data": base64, "format": "wav"}}</c>):
    /// WAV or FLAC, checked to be readable here.</summary>
    private static ChatPart InputAudio(JsonElement part, string where)
    {
        if (!part.TryGetProperty("input_audio", out var audio) || audio.ValueKind != JsonValueKind.Object ||
            !audio.TryGetProperty("data", out var data) || data.ValueKind != JsonValueKind.String)
        {
            throw new ApiException(400, $"{where}: an input_audio part is {{\"input_audio\": {{\"data\": base64, \"format\": \"wav\"}}}}", param: where);
        }
        string format = audio.TryGetProperty("format", out var f) && f.ValueKind == JsonValueKind.String ? f.GetString()! : "wav";
        if (format is not ("wav" or "flac" or "mp3"))
        {
            throw new ApiException(400, $"{where}: audio format '{format}' is not offered: send wav, flac or mp3", param: where);
        }
        byte[] bytes;
        try
        {
            bytes = Convert.FromBase64String(data.GetString()!);
        }
        catch (FormatException)
        {
            throw new ApiException(400, $"{where}: the audio's 'data' is not base64", param: where);
        }
        try
        {
            var clip = AudioFile.Read(bytes);
            if (clip.Frames / (double)clip.SampleRate > MaxTranscriptionSeconds)
            {
                throw new ApiException(400, $"{where}: the clip is longer than {MaxTranscriptionSeconds / 60} minutes", param: where);
            }
        }
        catch (AudioException e)
        {
            throw new ApiException(400, $"{where}: {e.Message}", param: where);
        }
        return new ChatPart(null) { Audio = bytes };
    }

    /// <summary>Refuses audio parts for a model that cannot hear them: one with no audio encoder, or whose encoder
    /// is not wired to its chat path (a speech recogniser, a model served across nodes), saying which case it is.</summary>
    private static void RefuseAudio(ModelHost model, IReadOnlyList<ChatMessage> messages)
    {
        if (!messages.Any(m => m.Parts?.Any(p => p.Audio is not null) == true) || model.Generator?.Hearing is not null)
        {
            return;
        }
        bool tower = HasAudioEncoder(model.Path);
        throw new ApiException(400, tower
            ? $"model '{model.Id}' has an audio encoder, but audio in chat is not served yet: send the clip to /v1/audio/transcriptions"
            : $"model '{model.Id}' does not hear audio (it has no audio encoder): send the clip to /v1/audio/transcriptions",
            code: "audio_not_supported", param: "messages");
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> AudioEncoders = new(StringComparer.Ordinal);

    /// <summary>What a container says of a chat model's own hearing and voices, read once per path.</summary>
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, (bool Hears, string[] Voices)> OwnAudio = new(StringComparer.Ordinal);

    private static (bool Hears, string[] Voices) ReadOwnAudio(string path) => OwnAudio.GetOrAdd(path, p =>
    {
        try
        {
            using var container = Amql.Vindex3.Vindex3Container.Open(p);
            bool hears = AudioPlan.Build(container, out _) is { Transcription: null };
            // A speech generator beside the text model (it reads the model's state): its preset voices.
            var voices = container.Graph?.Components
                .Select(c => c.Speech)
                .Where(f => f is { ValueKind: JsonValueKind.Object } x && x.TryGetProperty("context", out _) &&
                            x.TryGetProperty("prompt", out var pr) && pr.TryGetProperty("speakers", out _))
                .SelectMany(f => f!.Value.GetProperty("prompt").GetProperty("speakers").EnumerateObject().Select(n => n.Name))
                .ToArray() ?? [];
            return (hears, voices);
        }
        catch (Exception)
        {
            return (false, []);
        }
    });

    private static bool HasAudioEncoder(string path) => AudioEncoders.GetOrAdd(path, p =>
    {
        try
        {
            using var container = Amql.Vindex3.Vindex3Container.Open(p);
            return AudioPlan.Build(container, out _) is not null;
        }
        catch (Exception)
        {
            return false;
        }
    });

    // ── the server's own realtime backend ────────────────────────────────

    /// <summary>Realtime uses of the registry's models: each leases its model for that use alone (so a session
    /// does not hold a model loaded between turns) and takes the model's gate, as requests do.</summary>
    private sealed class RegistryRealtimeBackend(ModelRegistry models, ServerSettings settings) : IRealtimeBackend
    {
        public string Choose(string? name, Capability need)
        {
            var listed = models.Models;
            var capable = listed.Where(m => m.Capabilities is { } c && c.HasFlag(need)).ToList();
            return ServerApp.Choose(listed, capable, name, need, lenientName: false).Id;
        }

        public bool Serves(string name, Capability need) =>
            models.Find(name)?.Capabilities is { } c && c.HasFlag(need);

        public Voice Voice(string name) =>
            Voices(settings).Resolve(name)
            ?? throw new ApiException(400, $"there is no voice '{name}' (GET /v1/audio/voices lists them)", code: "voice_not_found", param: "voice");

        private async Task<ModelLease> Lease(string id, Capability need, CancellationToken cancel)
        {
            var served = models.Find(id) ?? throw new ApiException(404, $"The model '{id}' does not exist", code: "model_not_found", param: "model");
            var lease = await models.AcquireAsync(served, cancel);
            if (!lease.Host.Capabilities.HasFlag(need))
            {
                lease.Dispose();
                throw new ApiException(400, $"model '{id}' does not serve {CapabilityNames(need).First()}", code: "model_not_supported", param: "model");
            }
            return lease;
        }

        public async Task<string> Transcribe(string model, float[] samples, int rate, string? language, string? prompt,
            Action<string> onDelta, CancellationToken cancel)
        {
            using var lease = await Lease(model, Capability.Transcription, cancel);
            var recognizer = lease.Host.Recognizer!;
            if (language is not null && recognizer.Languages is { } known &&
                !known.ContainsKey(language.ToLowerInvariant()) && !known.Values.Any(n => n.Equals(language, StringComparison.OrdinalIgnoreCase)))
            {
                throw new ApiException(400, $"model '{model}' does not know the language '{language}'", param: "language");
            }
            int target = recognizer.Plan.FrontEnd.SampleRate;
            var heard = rate == target ? samples : Resampler.Resample(samples, rate, target);
            int maxTokens = Math.Max(64, (int)(heard.Length / (double)target * 12) + 64);
            var transcript = await Locked(lease.Host, cancel,
                () => recognizer.Transcribe(new AudioClip(target, 1, heard), language, prompt, maxTokens, onDelta));
            return transcript.Text;
        }

        public async Task<string> Reply(string model, IReadOnlyList<ChatMessage> messages, RealtimeReplyOptions options,
            Action<string> onText, CancellationToken cancel)
        {
            using var lease = await Lease(model, Capability.Chat, cancel);
            var host = lease.Host;
            var body = new JsonObject { ["model"] = model };
            if (options.Temperature is { } t)
            {
                body["temperature"] = t;
            }
            using var doc = JsonDocument.Parse(body.ToJsonString());
            int maxTokens = options.MaxTokens ?? MaxTokens(host, settings);
            // A spoken reply does not think first: its thinking would be heard as silence.
            var turn = Turn(host, doc.RootElement, settings, messages.ToList(), null, maxTokens, "none", null, null);
            using var dynamicUse = turn.Dynamic;
            using var adapterUse = turn.Adapters;
            var (_, reply) = await Locked(host, cancel, () => Run(host, turn, e =>
            {
                if (e is ReplyEvent.Content c)
                {
                    onText(c.Delta);
                }
            }, cancel, null));
            return reply.Content;
        }

        public bool Hears(string model) => models.Find(model) is { } m && ReadOwnAudio(m.Spec.Path).Hears;

        public IReadOnlyList<string> OwnVoices(string model) => models.Find(model) is { } m ? ReadOwnAudio(m.Spec.Path).Voices : [];

        public async Task<string> ReplySpoken(string model, IReadOnlyList<ChatMessage> messages, RealtimeReplyOptions options, string voice,
            Action<string> onText, Action<float[], int> onAudio, CancellationToken cancel)
        {
            using var lease = await Lease(model, Capability.SpokenReplies, cancel);
            var host = lease.Host;
            var speaker = host.Voice!;
            var body = new JsonObject { ["model"] = model };
            if (options.Temperature is { } t)
            {
                body["temperature"] = t;
            }
            using var doc = JsonDocument.Parse(body.ToJsonString());
            int maxTokens = options.MaxTokens ?? MaxTokens(host, settings);
            var turn = Turn(host, doc.RootElement, settings, messages.ToList(), null, maxTokens, "none", null, null);
            using var dynamicUse = turn.Dynamic;
            using var adapterUse = turn.Adapters;
            // The prompt's read keeps the model's state where the speech generator reads it.
            var read = speaker.Capture(turn.Prompt);
            turn = turn with { Params = turn.Params with { Residual = read } };
            return await Locked(host, cancel, () =>
            {
                var (result, reply) = Run(host, turn, e =>
                {
                    if (e is ReplyEvent.Content c)
                    {
                        onText(c.Delta);
                    }
                }, cancel, null);
                cancel.ThrowIfCancellationRequested();
                speaker.Speak(turn.Prompt, read, result.Tokens, voice, speaker.Plan.Sampling with { Seed = Random.Shared.Next() },
                    a => onAudio(a, speaker.SampleRate), cancel);
                return reply.Content;
            });
        }

        public async Task Speak(string model, Voice voice, string text, string? language, Action<float[], int> onAudio, CancellationToken cancel)
        {
            using var lease = await Lease(model, Capability.Speech, cancel);
            var synthesizer = lease.Host.Synthesizer!;
            if (!synthesizer.Knows(language))
            {
                throw new ApiException(400, $"model '{model}' does not know the language '{language}': ask for one of {string.Join(", ", synthesizer.Languages)}", param: "language");
            }
            await Locked(lease.Host, cancel, () =>
            {
                var speaker = synthesizer.Speaker(voice);
                return synthesizer.Speak(text, speaker, language, new SpeechSampling { Seed = Random.Shared.Next() },
                    a => onAudio(a, synthesizer.SampleRate), cancel, voice.Speed);
            });
        }
    }
}
