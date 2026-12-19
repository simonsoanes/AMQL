using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference.Audio;
using Amql.Merge;
using Amql.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// <c>GET /v1/realtime</c>: the event protocol, commit and clear, turn detection on synthetic audio,
/// replies spoken sentence by sentence, cancel and barge-in, and refusals; then audio parts in chat
/// completions. In process, on the CPU: the recogniser and the speech model are fakes put in place of
/// the server's backend; the chat model is the fakes' scripted one or the real tiny model.
/// </summary>
public sealed class RealtimeTests : IClassFixture<RealtimeTests.Host>
{
    private const string Key = "sk-test";

    /// <summary>How the fakes behave; reset by each test.</summary>
    public sealed class Script
    {
        public string[] Sentences = ["Hello there. ", "How are you today? ", "I am fine"];
        public int WordDelayMs = 5;
        public int FramesPerSentence = 3;
        public int FrameDelayMs = 5;
        public readonly List<IReadOnlyList<ChatMessage>> Asked = new();
        public int Spoken;   // frames
        public readonly List<string> OwnVoicesUsed = new();
    }

    public sealed class Host : IAsyncLifetime
    {
        private readonly TempDir _dir = new();
        public ModelHost Lm = null!;
        public WebApplication App = null!;
        public Uri Address = null!;
        public HttpClient Client = null!;
        public Script Script = new();

        public async Task InitializeAsync()
        {
            string lm = Path.Combine(_dir.Path, "lm");
            ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
            Lm = ModelHost.Load("lm", lm);
            var registry = new ModelRegistry(new LocalModelLoader(warm: false));
            registry.Add(ModelRegistry.SpecOf(Lm), Lm);
            string voices = Path.Combine(_dir.Path, "voices");
            var tone = Enumerable.Range(0, 24000 * 2).Select(i => 0.2f * MathF.Sin(i * 0.05f)).ToArray();
            new VoiceStore(voices).Add("test-voice", AudioFile.WriteWav(tone, 24000, 1), ".wav", null, ["alias-voice"]);
            ServerApp.RealtimeBackends.Add(registry, real => new Fakes(real, Script));
            App = ServerApp.Build(registry, new ServerSettings(ApiKey: Key, DefaultMaxTokens: 8) { VoiceStore = voices });
            App.Urls.Add("http://127.0.0.1:0");
            await App.StartAsync();
            Address = new Uri(App.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
            Client = new HttpClient { BaseAddress = Address };
            Client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", Key);
        }

        public async Task DisposeAsync()
        {
            Client.Dispose();
            await App.StopAsync();
            await App.DisposeAsync();
            Lm.Dispose();
            _dir.Dispose();
        }
    }

    /// <summary>A recogniser ("asr", which says how long the clip it heard was at 16 kHz), a speech model ("tts",
    /// frames of a tone) and a chat model ("chat", the script's sentences word by word); anything else is the server's.</summary>
    private sealed class Fakes(IRealtimeBackend real, Script script) : IRealtimeBackend
    {
        private static readonly Dictionary<string, Capability> Known = new()
        {
            ["asr"] = Capability.Transcription, ["tts"] = Capability.Speech, ["chat"] = Capability.Chat,
            ["omni"] = Capability.Chat,
        };

        public bool Hears(string model) => model == "omni";

        public IReadOnlyList<string> OwnVoices(string model) => model == "omni" ? ["Anna", "Ben"] : [];

        public async Task<string> ReplySpoken(string model, IReadOnlyList<ChatMessage> messages, RealtimeReplyOptions options, string voice,
            Action<string> onText, Action<float[], int> onAudio, CancellationToken cancel)
        {
            Assert.Equal("omni", model);
            lock (script.Asked)
            {
                script.Asked.Add(messages);
                script.OwnVoicesUsed.Add(voice);
            }
            string text = string.Concat(script.Sentences);
            onText(text);
            for (int f = 0; f < script.FramesPerSentence; f++)
            {
                cancel.ThrowIfCancellationRequested();
                await Task.Delay(script.FrameDelayMs, CancellationToken.None);
                onAudio(Enumerable.Range(0, 1920).Select(i => 0.1f * MathF.Sin(i * 0.1f)).ToArray(), 24000);
                Interlocked.Increment(ref script.Spoken);
            }
            return text;
        }

        public string Choose(string? name, Capability need)
        {
            if (name is null)
            {
                return Known.First(k => k.Value == need).Key;
            }
            if (Known.TryGetValue(name, out var c))
            {
                return c == need ? name : throw new ApiException(400, $"model '{name}' does not serve that", code: "model_not_supported", param: "model");
            }
            return real.Choose(name, need);
        }

        public bool Serves(string name, Capability need) => Known.TryGetValue(name, out var c) ? c == need : real.Serves(name, need);

        public Voice Voice(string name) => real.Voice(name);

        public async Task<string> Transcribe(string model, float[] samples, int rate, string? language, string? prompt,
            Action<string> onDelta, CancellationToken cancel)
        {
            Assert.Equal("asr", model);
            var heard = Resampler.Resample(samples, rate, 16000);
            await Task.Delay(5, cancel);
            string text = $"heard {heard.Length * 1000 / 16000} ms";
            onDelta("heard ");
            onDelta(text["heard ".Length..]);
            return text;
        }

        public async Task<string> Reply(string model, IReadOnlyList<ChatMessage> messages, RealtimeReplyOptions options,
            Action<string> onText, CancellationToken cancel)
        {
            if (model is not ("chat" or "omni"))
            {
                return await real.Reply(model, messages, options, onText, cancel);
            }
            lock (script.Asked)
            {
                script.Asked.Add(messages);
            }
            var said = new StringBuilder();
            foreach (string sentence in script.Sentences)
            {
                foreach (string word in sentence.Split(' ').Select((w, i) => i == 0 ? w : " " + w))
                {
                    if (cancel.IsCancellationRequested)
                    {
                        return said.ToString();
                    }
                    await Task.Delay(script.WordDelayMs, CancellationToken.None);
                    onText(word);
                    said.Append(word);
                }
            }
            return said.ToString();
        }

        public async Task Speak(string model, Voice voice, string text, string? language, Action<float[], int> onAudio, CancellationToken cancel)
        {
            Assert.Equal("tts", model);
            Assert.Equal("test-voice", voice.Name);
            for (int f = 0; f < script.FramesPerSentence; f++)
            {
                cancel.ThrowIfCancellationRequested();
                await Task.Delay(script.FrameDelayMs, CancellationToken.None);
                onAudio(Enumerable.Range(0, 1920).Select(i => 0.1f * MathF.Sin(i * 0.1f)).ToArray(), 24000);
                Interlocked.Increment(ref script.Spoken);
            }
        }
    }

    private readonly Host _h;

    public RealtimeTests(Host h)
    {
        _h = h;
        _h.Script = new Script();   // the fakes of each new connection read it
    }

    // ── a client ────────────────────────────────────────────────────────

    private sealed class Client : IAsyncDisposable
    {
        public readonly ClientWebSocket Socket = new();
        public readonly List<JsonObject> Seen = new();
        private readonly System.Threading.Channels.Channel<JsonObject?> _in = System.Threading.Channels.Channel.CreateUnbounded<JsonObject?>();

        /// <summary>Reads the socket in the background (cancelling a receive would abort the socket).</summary>
        public void Start() => _ = Task.Run(async () =>
        {
            var buffer = new byte[1 << 20];
            using var message = new MemoryStream();
            try
            {
                while (true)
                {
                    message.SetLength(0);
                    WebSocketReceiveResult r;
                    do
                    {
                        r = await Socket.ReceiveAsync(buffer, CancellationToken.None);
                        if (r.MessageType == WebSocketMessageType.Close)
                        {
                            _in.Writer.TryWrite(null);
                            return;
                        }
                        message.Write(buffer, 0, r.Count);
                    }
                    while (!r.EndOfMessage);
                    _in.Writer.TryWrite(JsonNode.Parse(message.ToArray())!.AsObject());
                }
            }
            catch (Exception)
            {
                _in.Writer.TryWrite(null);
            }
        });

        public async Task Send(JsonObject e) =>
            await Socket.SendAsync(Encoding.UTF8.GetBytes(e.ToJsonString()), WebSocketMessageType.Text, true, CancellationToken.None);

        public Task Send(string json) =>
            Socket.SendAsync(Encoding.UTF8.GetBytes(json), WebSocketMessageType.Text, true, CancellationToken.None);

        /// <summary>The next event (null when the socket closes or nothing comes in time).</summary>
        public async Task<JsonObject?> Read(int timeoutMs = 10_000)
        {
            using var timeout = new CancellationTokenSource(timeoutMs);
            try
            {
                var e = await _in.Reader.ReadAsync(timeout.Token);
                if (e is not null)
                {
                    Seen.Add(e);
                }
                return e;
            }
            catch (OperationCanceledException)
            {
                return null;
            }
        }

        /// <summary>Events up to and including the first of <paramref name="type"/>; fails when it does not come.</summary>
        public async Task<List<JsonObject>> Until(string type, int timeoutMs = 10_000)
        {
            var got = new List<JsonObject>();
            var clock = Stopwatch.StartNew();
            while (clock.ElapsedMilliseconds < timeoutMs)
            {
                var e = await Read((int)Math.Max(1, timeoutMs - clock.ElapsedMilliseconds));
                if (e is null)
                {
                    break;
                }
                got.Add(e);
                if (Type(e) == type)
                {
                    return got;
                }
            }
            Assert.Fail($"no {type} came; saw {string.Join(", ", got.Select(Type))}");
            return got;
        }

        public ValueTask DisposeAsync()
        {
            Socket.Abort();
            Socket.Dispose();
            return ValueTask.CompletedTask;
        }
    }

    private static string Type(JsonObject e) => e["type"]!.GetValue<string>();

    private async Task<Client> Connect(string query = "")
    {
        var c = new Client();
        c.Socket.Options.SetRequestHeader("Authorization", "Bearer " + Key);
        var ws = new UriBuilder(_h.Address) { Scheme = "ws", Path = "/v1/realtime", Query = query }.Uri;
        await c.Socket.ConnectAsync(ws, CancellationToken.None);
        c.Start();
        var created = await c.Read();
        Assert.Equal("session.created", Type(created!));
        return c;
    }

    /// <summary>16-bit PCM, base64, of a tone (or silence) at 24 kHz.</summary>
    private static string Pcm(int ms, float amplitude, int rate = 24000)
    {
        int n = rate * ms / 1000;
        var bytes = new byte[n * 2];
        for (int i = 0; i < n; i++)
        {
            short v = (short)(amplitude * 32767 * MathF.Sin(i * 2 * MathF.PI * 220 / rate));
            bytes[2 * i] = (byte)v;
            bytes[2 * i + 1] = (byte)(v >> 8);
        }
        return Convert.ToBase64String(bytes);
    }

    private static JsonObject Append(string pcm) => new() { ["type"] = "input_audio_buffer.append", ["audio"] = pcm };

    private static async Task Speak(Client c, int ms, float amplitude)
    {
        for (int at = 0; at < ms; at += 100)
        {
            await c.Send(Append(Pcm(Math.Min(100, ms - at), amplitude)));
        }
    }

    private const string RealtimeSession = """
        {"type":"session.update","session":{"type":"realtime","model":"chat","instructions":"Be brief.",
         "audio":{"input":{"transcription":{"model":"asr"},"turn_detection":null},
                  "output":{"voice":"alias-voice","model":"tts"}}}}
        """;

    // ── a chat model that hears and speaks itself ───────────────────────

    [Fact]
    public async Task A_Model_That_Hears_Takes_The_Audio_And_Speaks_In_Its_Own_Voice()
    {
        await using var c = await Connect("model=omni");
        await c.Send("""
            {"type":"session.update","session":{"type":"realtime","model":"omni",
             "audio":{"input":{"turn_detection":null},"output":{"voice":"ben"}}}}
            """);
        var updated = (await c.Until("session.updated"))[^1];
        Assert.Equal("Ben", updated["session"]!["audio"]!["output"]!["voice"]!.GetValue<string>());
        await Speak(c, 500, 0.3f);
        await c.Send("""{"type":"input_audio_buffer.commit"}""");
        await c.Send("""{"type":"response.create"}""");
        var events = await c.Until("response.done");
        // No recogniser was named: the audio was not transcribed, it went to the model as a clip.
        Assert.DoesNotContain(events, e => Type(e).StartsWith("conversation.item.input_audio_transcription", StringComparison.Ordinal));
        var asked = _h.Script.Asked.Single();
        var clip = asked.Single(m => m.Role == "user").Parts!.Single().Audio!;
        Assert.Equal(24000 / 2, AudioFile.Read(clip).Frames);
        Assert.Equal(["Ben"], _h.Script.OwnVoicesUsed);
        Assert.Equal(3, events.Count(e => Type(e) == "response.output_audio.delta"));
        Assert.Equal(string.Concat(_h.Script.Sentences), string.Concat(events.Where(e => Type(e) == "response.output_audio_transcript.delta")
            .Select(e => e["delta"]!.GetValue<string>())));
        Assert.Equal("completed", events[^1]["response"]!["status"]!.GetValue<string>());
    }

    [Fact]
    public async Task A_Model_That_Hears_Can_Reply_Through_The_Speech_Model()
    {
        await using var c = await Connect("model=omni");
        await c.Send("""
            {"type":"session.update","session":{"type":"realtime","model":"omni",
             "audio":{"input":{"transcription":{"model":"asr"},"turn_detection":null},"output":{"voice":"alias-voice","model":"tts"}}}}
            """);
        await c.Until("session.updated");
        await Speak(c, 500, 0.3f);
        await c.Send("""{"type":"input_audio_buffer.commit"}""");
        await c.Send("""{"type":"response.create"}""");
        var events = await c.Until("response.done");
        // A recogniser was named, so the clip is transcribed too; the model still hears the clip itself.
        Assert.Contains(events, e => Type(e) == "conversation.item.input_audio_transcription.completed");
        Assert.NotNull(_h.Script.Asked.Single().Single(m => m.Role == "user").Parts!.Single().Audio);
        Assert.Empty(_h.Script.OwnVoicesUsed);
        Assert.Equal(_h.Script.Sentences.Length * _h.Script.FramesPerSentence, events.Count(e => Type(e) == "response.output_audio.delta"));
        Assert.Equal("completed", events[^1]["response"]!["status"]!.GetValue<string>());
    }

    // ── transcription sessions ──────────────────────────────────────────

    [Fact]
    public async Task Transcription_Session_Commits_And_Transcribes()
    {
        await using var c = await Connect("intent=transcription");
        await c.Send("""{"type":"transcription_session.update","session":{"input_audio_format":"pcm16","input_audio_transcription":{"model":"asr"},"turn_detection":null}}""");
        var updated = (await c.Until("transcription_session.updated"))[^1];
        Assert.Equal("asr", updated["session"]!["input_audio_transcription"]!["model"]!.GetValue<string>());
        Assert.Null(updated["session"]!["turn_detection"]);

        await Speak(c, 1000, 0.3f);
        await c.Send("""{"type":"input_audio_buffer.commit"}""");
        var events = await c.Until("conversation.item.input_audio_transcription.completed");
        var committed = events.Single(e => Type(e) == "input_audio_buffer.committed");
        string item = committed["item_id"]!.GetValue<string>();
        Assert.Contains(events, e => Type(e) == "conversation.item.added" && e["item"]!["id"]!.GetValue<string>() == item);
        Assert.Equal("heard 1000 ms", string.Concat(events.Where(e => Type(e) == "conversation.item.input_audio_transcription.delta")
            .Select(e => e["delta"]!.GetValue<string>())));
        Assert.Equal("heard 1000 ms", events[^1]["transcript"]!.GetValue<string>());
        Assert.Equal(item, events[^1]["item_id"]!.GetValue<string>());
        // No server turn detection: nothing was said to start or stop.
        Assert.DoesNotContain(events, e => Type(e).StartsWith("input_audio_buffer.speech_", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Commit_Needs_Audio_And_Clear_Empties_The_Buffer()
    {
        await using var c = await Connect("intent=transcription");
        await c.Send("""{"type":"session.update","session":{"type":"transcription","audio":{"input":{"turn_detection":null}}}}""");
        await c.Until("session.updated");
        await c.Send("""{"type":"input_audio_buffer.commit","event_id":"e1"}""");
        var error = (await c.Until("error"))[^1];
        Assert.Equal("input_audio_buffer_commit_empty", error["error"]!["code"]!.GetValue<string>());
        Assert.Equal("e1", error["error"]!["event_id"]!.GetValue<string>());

        await Speak(c, 500, 0.3f);
        await c.Send("""{"type":"input_audio_buffer.clear"}""");
        await c.Until("input_audio_buffer.cleared");
        await c.Send("""{"type":"input_audio_buffer.commit"}""");
        Assert.Equal("input_audio_buffer_commit_empty", (await c.Until("error"))[^1]["error"]!["code"]!.GetValue<string>());

        // After a clear, what comes next is committed alone.
        await Speak(c, 300, 0.3f);
        await c.Send("""{"type":"input_audio_buffer.commit"}""");
        Assert.Equal("heard 300 ms", (await c.Until("conversation.item.input_audio_transcription.completed"))[^1]["transcript"]!.GetValue<string>());
    }

    [Fact]
    public async Task Server_Vad_Cuts_Synthetic_Speech_Into_Turns()
    {
        await using var c = await Connect("intent=transcription");
        await c.Send("""
            {"type":"session.update","session":{"type":"transcription","audio":{"input":{"transcription":{"model":"asr"},
             "turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500}}}}}
            """);
        await c.Until("session.updated");
        await Speak(c, 500, 0.001f);    // −60 dBFS: below the threshold
        await Speak(c, 1000, 0.3f);
        await Speak(c, 1000, 0.001f);
        await Speak(c, 600, 0.3f);
        await Speak(c, 1000, 0f);
        var events = await c.Until("conversation.item.input_audio_transcription.completed");
        events.AddRange(await c.Until("conversation.item.input_audio_transcription.completed"));

        var started = events.Where(e => Type(e) == "input_audio_buffer.speech_started").ToList();
        var stopped = events.Where(e => Type(e) == "input_audio_buffer.speech_stopped").ToList();
        Assert.Equal(2, started.Count);
        Assert.Equal(2, stopped.Count);
        // Speech at 500 ms, less the 300 ms of padding; stopped after 500 ms of silence.
        Assert.Equal(200, started[0]["audio_start_ms"]!.GetValue<long>());
        Assert.Equal(2000, stopped[0]["audio_end_ms"]!.GetValue<long>());
        Assert.Equal(2200, started[1]["audio_start_ms"]!.GetValue<long>());
        Assert.Equal(3600, stopped[1]["audio_end_ms"]!.GetValue<long>());
        Assert.Equal(started[0]["item_id"]!.GetValue<string>(), stopped[0]["item_id"]!.GetValue<string>());
        var heard = events.Where(e => Type(e) == "conversation.item.input_audio_transcription.completed").Select(e => e["transcript"]!.GetValue<string>()).ToList();
        Assert.Equal(["heard 1800 ms", "heard 1400 ms"], heard);
        Assert.Equal(2, events.Count(e => Type(e) == "input_audio_buffer.committed"));
    }

    [Fact]
    public void Energy_Vad_Starts_On_Voiced_Frames_And_Stops_After_Silence()
    {
        var vad = new EnergyVad(16000, 0.5, 200);
        var quiet = new float[16000 / 10];
        var loud = Enumerable.Range(0, 16000 / 10).Select(i => 0.3f * MathF.Sin(i * 0.2f)).ToArray();
        Assert.Empty(vad.Feed(quiet));
        // A click of one frame is not speech.
        Assert.Empty(vad.Feed(loud.AsSpan(0, 320)));
        Assert.Empty(vad.Feed(quiet));
        var start = vad.Feed(loud);
        Assert.Equal([new VadEvent(true, 3520)], start);
        Assert.Empty(vad.Feed(quiet.AsSpan(0, 1000)));
        var stop = vad.Feed(new float[3200]);
        Assert.Single(stop);
        Assert.False(stop[0].Started);
        Assert.Equal(3520 + 1600 + 3200, stop[0].Sample);
        Assert.InRange(EnergyVad.Level(loud), 0.8, 0.9);
        Assert.Equal(0, EnergyVad.Level(quiet));
    }

    [Fact]
    public void Sentences_Are_Cut_As_The_Text_Arrives()
    {
        var cut = new SentenceCutter();
        Assert.Empty(cut.Add("Hello the"));
        Assert.Equal(["Hello there."], cut.Add("re. How"));
        Assert.Empty(cut.Add(" are you?"));   // the ? waits for what follows it
        Assert.Equal(["How are you?"], cut.Add(" I'm"));
        Assert.Empty(cut.Add(" **fine**"));
        Assert.Equal(["I'm fine"], cut.Add("\n"));
        Assert.Equal(["Pi is 3.14 exactly."], cut.Add("Pi is 3.14 exactly. "));
        Assert.Null(cut.Flush());
        string longRun = string.Join(", ", Enumerable.Repeat("one two three", 20));
        var parts = cut.Add(longRun);
        Assert.All(parts, p => Assert.True(p.Length <= SentenceCutter.Longest));
        Assert.NotEmpty(parts);
        Assert.NotNull(cut.Flush());
    }

    // ── realtime sessions ───────────────────────────────────────────────

    [Fact]
    public async Task Realtime_Session_Hears_Replies_And_Speaks_Sentence_By_Sentence()
    {
        await using var c = await Connect("model=chat");
        await c.Send(RealtimeSession);
        var session = (await c.Until("session.updated"))[^1]["session"]!;
        Assert.Equal("test-voice", session["audio"]!["output"]!["voice"]!.GetValue<string>());
        Assert.Equal("tts", session["audio"]!["output"]!["model"]!.GetValue<string>());

        await Speak(c, 800, 0.3f);
        await c.Send("""{"type":"input_audio_buffer.commit"}""");
        await c.Until("conversation.item.input_audio_transcription.completed");
        await c.Send("""{"type":"response.create"}""");
        var events = await c.Until("response.done");
        string[] order = ["response.created", "conversation.item.added", "response.output_item.added", "response.content_part.added",
            "response.output_audio_transcript.delta", "response.output_audio.delta", "response.output_audio.done",
            "response.output_audio_transcript.done", "response.content_part.done", "response.output_item.done", "response.done"];
        var types = events.Select(Type).ToList();
        int last = -1;
        foreach (string t in order)
        {
            int at = types.IndexOf(t);
            Assert.True(at > last, $"{t} out of order in {string.Join(", ", types)}");
            last = at;
        }
        string transcript = string.Concat(events.Where(e => Type(e) == "response.output_audio_transcript.delta").Select(e => e["delta"]!.GetValue<string>()));
        Assert.Equal("Hello there. How are you today? I am fine", transcript);
        // Three sentences, each spoken before the next one's transcript.
        Assert.Equal(3, events.Count(e => Type(e) == "response.output_audio_transcript.delta"));
        int bytes = events.Where(e => Type(e) == "response.output_audio.delta").Sum(e => Convert.FromBase64String(e["delta"]!.GetValue<string>()).Length);
        Assert.Equal(3 * 3 * 1920 * 2, bytes);
        var done = events[^1]["response"]!;
        Assert.Equal("completed", done["status"]!.GetValue<string>());
        Assert.Equal(transcript, done["output"]![0]!["content"]![0]!["transcript"]!.GetValue<string>());

        // The chat model was asked with the instructions and what was heard; the next turn includes the reply.
        await c.Send("""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"And you?"}]}}""");
        await c.Until("conversation.item.done");
        await c.Send("""{"type":"response.create"}""");
        await c.Until("response.done");
        var asked = _h.Script.Asked[^1];
        Assert.Equal(["system", "user", "assistant", "user"], asked.Select(m => m.Role));
        Assert.Equal("Be brief.", asked[0].Content);
        Assert.Equal("heard 800 ms", asked[1].Content);
        Assert.Equal(transcript, asked[2].Content);
    }

    [Fact]
    public async Task Response_Cancel_Stops_The_Reply_Promptly()
    {
        _h.Script.Sentences = Enumerable.Range(0, 20).Select(i => $"Sentence number {i} is here. ").ToArray();
        _h.Script.FramesPerSentence = 20;
        _h.Script.FrameDelayMs = 20;
        await using var c = await Connect("model=chat");
        await c.Send(RealtimeSession);
        await c.Until("session.updated");
        await c.Send("""{"type":"response.cancel"}""");
        Assert.Equal("response_cancel_not_active", (await c.Until("error"))[^1]["error"]!["code"]!.GetValue<string>());

        await c.Send("""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Talk."}]}}""");
        await c.Send("""{"type":"response.create"}""");
        await c.Until("response.output_audio.delta");
        await c.Send("""{"type":"response.create"}""");
        Assert.Equal("conversation_already_has_active_response", (await c.Until("error"))[^1]["error"]!["code"]!.GetValue<string>());
        var clock = Stopwatch.StartNew();
        await c.Send("""{"type":"response.cancel"}""");
        var done = (await c.Until("response.done"))[^1]["response"]!;
        Assert.InRange(clock.ElapsedMilliseconds, 0, 1000);
        Assert.Equal("cancelled", done["status"]!.GetValue<string>());
        Assert.Equal("client_cancelled", done["status_details"]!["reason"]!.GetValue<string>());
        int spoken = _h.Script.Spoken;
        Assert.True(spoken < 40, $"{spoken} frames were spoken");
        // Nothing of the cancelled reply follows its end.
        var after = await c.Read(300);
        Assert.True(after is null || !Type(after).StartsWith("response.output_audio", StringComparison.Ordinal));

        // The session goes on.
        _h.Script.Sentences = ["Short."];
        _h.Script.FramesPerSentence = 1;
        await c.Send("""{"type":"response.create"}""");
        Assert.Equal("completed", (await c.Until("response.done"))[^1]["response"]!["status"]!.GetValue<string>());
    }

    [Fact]
    public async Task Speech_Under_Server_Vad_Answers_And_Barges_In()
    {
        _h.Script.Sentences = Enumerable.Range(0, 20).Select(i => $"Sentence number {i} is here. ").ToArray();
        _h.Script.FramesPerSentence = 20;
        _h.Script.FrameDelayMs = 20;
        await using var c = await Connect("model=chat");
        await c.Send("""
            {"type":"session.update","session":{"type":"realtime","audio":{"input":{"transcription":{"model":"asr"},
             "turn_detection":{"type":"server_vad","silence_duration_ms":300}},"output":{"voice":"test-voice","model":"tts"}}}}
            """);
        await c.Until("session.updated");
        await Speak(c, 600, 0.3f);
        await Speak(c, 500, 0f);
        // The turn is committed, heard and answered without the client asking.
        var events = await c.Until("response.output_audio.delta");
        Assert.Contains(events, e => Type(e) == "input_audio_buffer.committed");
        Assert.Contains(events, e => Type(e) == "conversation.item.input_audio_transcription.completed");
        Assert.Contains(events, e => Type(e) == "response.created");

        // Speaking over the reply stops it.
        var clock = Stopwatch.StartNew();
        await Speak(c, 200, 0.3f);
        events = await c.Until("response.done");
        Assert.InRange(clock.ElapsedMilliseconds, 0, 1500);
        Assert.Contains(events, e => Type(e) == "input_audio_buffer.speech_started");
        var done = events[^1]["response"]!;
        Assert.Equal("cancelled", done["status"]!.GetValue<string>());
        Assert.Equal("turn_detected", done["status_details"]!["reason"]!.GetValue<string>());
    }

    [Fact]
    public async Task Realtime_Session_Runs_The_Real_Chat_Model()
    {
        await using var c = await Connect("model=lm");
        await c.Send("""{"type":"session.update","session":{"type":"realtime","output_modalities":["text"],"max_output_tokens":6}}""");
        await c.Until("session.updated");
        await c.Send("""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}}""");
        await c.Send("""{"type":"response.create"}""");
        var events = await c.Until("response.done", 60_000);
        var done = events[^1]["response"]!;
        Assert.Equal("completed", done["status"]!.GetValue<string>());
        string text = string.Concat(events.Where(e => Type(e) == "response.output_text.delta").Select(e => e["delta"]!.GetValue<string>()));
        Assert.Equal(text, events.Single(e => Type(e) == "response.output_text.done")["text"]!.GetValue<string>());

        // Spoken: the real model's text through the fake speech model.
        await c.Send("""{"type":"session.update","session":{"type":"realtime","output_modalities":["audio"],"audio":{"output":{"voice":"test-voice","model":"tts"}}}}""");
        await c.Until("session.updated");
        await c.Send("""{"type":"response.create"}""");
        events = await c.Until("response.done", 60_000);
        Assert.Equal("completed", events[^1]["response"]!["status"]!.GetValue<string>());
    }

    // ── refusals ────────────────────────────────────────────────────────

    [Fact]
    public async Task Bad_Requests_And_Settings_Are_Refused_Clearly()
    {
        // Not a WebSocket.
        using (var plain = await _h.Client.GetAsync("/v1/realtime"))
        {
            Assert.Equal(HttpStatusCode.BadRequest, plain.StatusCode);
            Assert.Contains("WebSocket", await plain.Content.ReadAsStringAsync());
        }
        // A model that does not transcribe, for a transcription session: refused before the upgrade.
        foreach (string query in new[] { "intent=transcription&model=lm", "model=nonesuch", "model=asr&intent=other" })
        {
            using var refused = new ClientWebSocket();
            refused.Options.SetRequestHeader("Authorization", "Bearer " + Key);
            refused.Options.CollectHttpResponseDetails = true;
            var uri = new UriBuilder(_h.Address) { Scheme = "ws", Path = "/v1/realtime", Query = query }.Uri;
            await Assert.ThrowsAsync<WebSocketException>(() => refused.ConnectAsync(uri, CancellationToken.None));
            Assert.True(refused.HttpStatusCode is HttpStatusCode.BadRequest or HttpStatusCode.NotFound, $"{query}: {refused.HttpStatusCode}");
        }
        // Without the key.
        using (var anonymous = new ClientWebSocket())
        {
            anonymous.Options.CollectHttpResponseDetails = true;
            await Assert.ThrowsAsync<WebSocketException>(() => anonymous.ConnectAsync(new UriBuilder(_h.Address) { Scheme = "ws", Path = "/v1/realtime" }.Uri, CancellationToken.None));
            Assert.Equal(HttpStatusCode.Unauthorized, anonymous.HttpStatusCode);
        }

        await using var c = await Connect("model=chat");
        async Task<string?> Refused(string json)
        {
            await c.Send(json);
            return (await c.Until("error"))[^1]["error"]!["code"]?.GetValue<string>();
        }
        Assert.Equal("voice_not_found", await Refused("""{"type":"session.update","session":{"audio":{"output":{"voice":"nobody"}}}}"""));
        Assert.Equal("model_not_supported", await Refused("""{"type":"session.update","session":{"audio":{"input":{"transcription":{"model":"tts"}}}}}"""));
        Assert.Equal("model_not_found", await Refused("""{"type":"session.update","session":{"audio":{"output":{"model":"nonesuch"}}}}"""));
        Assert.Null(await Refused("""{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"semantic_vad"}}}}}"""));
        Assert.Null(await Refused("""{"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcmu"}}}}}"""));
        Assert.Null(await Refused("""{"type":"session.update","session":{"audio":{"output":{"format":{"type":"audio/pcm","rate":16000}}}}}"""));
        Assert.Equal("unknown_event", await Refused("""{"type":"conversation.item.truncate"}"""));
        Assert.Equal("invalid_json", await Refused("not json"));
        // A refused update changes nothing: no voice was set, so a spoken reply fails, saying why.
        await c.Send("""{"type":"response.create"}""");
        var events = await c.Until("response.done");
        Assert.Contains(events, e => Type(e) == "error" && e["error"]!["code"]?.GetValue<string>() == "voice_not_found");
        Assert.Equal("failed", events[^1]["response"]!["status"]!.GetValue<string>());

        // Replies belong to realtime sessions.
        await using var t = await Connect("intent=transcription");
        await t.Send("""{"type":"response.create"}""");
        Assert.Equal("invalid_event", (await t.Until("error"))[^1]["error"]!["code"]!.GetValue<string>());
    }

    // ── audio in chat completions ───────────────────────────────────────

    [Fact]
    public async Task Chat_Audio_Parts_Are_Refused_For_A_Model_That_Cannot_Hear()
    {
        string wav = Convert.ToBase64String(AudioFile.WriteWav(new float[8000], 16000, 1));
        async Task<(HttpStatusCode, JsonNode)> Ask(string part)
        {
            using var content = new StringContent($$"""
                {"model":"lm","messages":[{"role":"user","content":[{"type":"text","text":"What is said?"},{{part}}]}]}
                """, Encoding.UTF8, "application/json");
            using var r = await _h.Client.PostAsync("/v1/chat/completions", content);
            return (r.StatusCode, JsonNode.Parse(await r.Content.ReadAsStringAsync())!);
        }
        var (status, body) = await Ask("{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" + wav + "\",\"format\":\"wav\"}}");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("audio_not_supported", body["error"]!["code"]!.GetValue<string>());
        Assert.Contains("does not hear audio", body["error"]!["message"]!.GetValue<string>());

        (status, body) = await Ask("""{"type":"input_audio","input_audio":{"data":"AAAA","format":"aac"}}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Contains("aac", body["error"]!["message"]!.GetValue<string>());
        (status, body) = await Ask("""{"type":"input_audio","input_audio":{"data":"not base64!","format":"wav"}}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
        (status, _) = await Ask("""{"type":"input_audio","input_audio":{"data":"AAAAAAAA","format":"wav"}}""");
        Assert.Equal(HttpStatusCode.BadRequest, status);
    }
}
