using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Amql.Vindex3;

namespace Amql.Server;

public sealed partial class ModelHost
{
    private SpeechRecognizer? _recognizer;

    /// <summary>Speech to text, for a container whose audio encoder feeds a model that says transcripts.</summary>
    public SpeechRecognizer? Recognizer
    {
        get => _recognizer;
        private init
        {
            _recognizer = value;
            if (value is not null)
            {
                Capabilities |= Capability.Transcription;
            }
        }
    }

    /// <summary>A speech recogniser for this container, or null (with a note) when it is not one: one whose
    /// audio encoder's facts say how a reply holds its transcript. Such a model is served for transcription
    /// only; its chat template has no place for text from the user.</summary>
    private static ModelHost? LoadRecognizer(string id, string path, Vindex3Container container, OperandStore store, ComponentOpPlan plan,
        HfTokenizer tokenizer, ChatTemplate template, Func<ComponentOpPlan, OperandStore, DecodeSession> session, bool distributed, List<string> notes)
    {
        if (AudioPlan.Build(container, out _) is not { Transcription: not null } audio)
        {
            return null;
        }
        if (distributed)
        {
            notes.Add("speech recognition does not run across nodes");
            return new ModelHost(id, path, container, store, null, null, null, null, notes);
        }
        if (!CudaShim.Enabled)
        {
            notes.Add("speech recognition runs on the CUDA engine, which is off");
            return new ModelHost(id, path, container, store, null, null, null, null, notes);
        }
        var recognizer = new SpeechRecognizer(session(plan, store), audio, store, tokenizer, template, StopTokens.Resolve(path, tokenizer, template));
        notes.Add($"speech recognition: /v1/audio/transcriptions ({audio.FrontEnd.SampleRate} Hz, {audio.Transcription.Languages?.Count ?? 0} languages named); no chat surface");
        return new ModelHost(id, path, container, store, null, null, null, null, notes) { Recognizer = recognizer };
    }
}

/// <summary>A speech recogniser as the server holds it: one device session, one clip at a time
/// (the host's gate orders requests).</summary>
public sealed class SpeechRecognizer : IDisposable
{
    private readonly DecodeSession _session;
    private readonly SpeechTranscriber _transcriber;

    public AudioPlan Plan { get; }

    public SpeechRecognizer(DecodeSession session, AudioPlan plan, OperandStore store, HfTokenizer tokenizer, ChatTemplate template, IReadOnlySet<int> stops)
    {
        _session = session;
        Plan = plan;
        session.Prefill([stops.First()]);   // builds the device engine
        var engine = session.DeviceEngine() ?? throw new InvalidOperationException("speech recognition needs the device engine");
        _transcriber = new SpeechTranscriber(engine, plan, store, tokenizer, template, stops);
    }

    /// <summary>The languages a request may name (codes and names), or null when the model names none.</summary>
    public IReadOnlyDictionary<string, string>? Languages => Plan.Transcription?.Languages;

    /// <summary>Transcribes a decoded clip; <paramref name="language"/> is checked first (an
    /// <see cref="ArgumentException"/> names what is wrong).</summary>
    public Transcript Transcribe(AudioClip clip, string? language, string? prompt, int maxTokens, Action<string>? onText = null) =>
        _transcriber.Transcribe(Plan.Hear(clip), language, prompt, maxTokens, onText);

    /// <summary>One short clip of silence, so the tower's weights are on the device before a request.</summary>
    public void Warm() => _transcriber.Transcribe(new float[Plan.FrontEnd.SampleRate / 2], maxTokens: 1);

    public void Dispose() => _session.Dispose();
}

public sealed partial class ModelHost
{
    private SpeechSynthesizer? _synthesizer;

    /// <summary>Text to speech, for a container with a speech generator.</summary>
    public SpeechSynthesizer? Synthesizer
    {
        get => _synthesizer;
        private init
        {
            _synthesizer = value;
            if (value is not null)
            {
                Capabilities |= Capability.Speech;
            }
        }
    }

    /// <summary>A speech synthesiser for this container, or null when it has no speech generator.</summary>
    private static ModelHost? LoadSynthesizer(string id, string path, Vindex3Container container, OperandStore store, ComponentOpPlan plan,
        HfTokenizer tokenizer, Func<ComponentOpPlan, OperandStore, DecodeSession> session, bool distributed, List<string> notes)
    {
        // One beside a text model (it reads the text model's state) is that model's voice, not a host of its own.
        if (SpeechPlan.Build(container, store, out _) is not { Context: null } speech)
        {
            return null;
        }
        if (distributed)
        {
            notes.Add("speech synthesis does not run across nodes");
            return new ModelHost(id, path, container, store, null, null, null, null, notes);
        }
        if (!CudaShim.Enabled)
        {
            notes.Add("speech synthesis runs on the CUDA engine, which is off");
            return new ModelHost(id, path, container, store, null, null, null, null, notes);
        }
        if (CodecDecoderPlan.Build(container, out string? why) is not { } codec)
        {
            notes.Add($"speech synthesis needs a codec decoder: {why}");
            return new ModelHost(id, path, container, store, null, null, null, null, notes);
        }
        var speaker = SpeakerEncoderPlan.Build(container, out _);
        var synthesizer = new SpeechSynthesizer(speech, session(plan, store), session(Planner.Plan(container, SpeechPlan.Depth, store), store),
            new GpuSpeechCodec(codec, speaker, store, StreamContext), speaker, store, tokenizer, ContainerKey(path));
        notes.Add($"speech synthesis: /v1/audio/speech ({codec.SampleRate} Hz, {speech.Prompt.Languages.Count} languages named" +
            (speaker is null ? ", no speaker encoder: voices cannot be cloned)" : ")") + "; no chat surface");
        return new ModelHost(id, path, container, store, null, null, null, null, notes) { Synthesizer = synthesizer };
    }

    /// <summary>Frames of left context before each streamed group of frames. The codec's own chunk rule
    /// (25) leaves audible seams between groups; more context costs little on the device.</summary>
    public const int StreamContext = 72;

    /// <summary>A short key that changes when the container does, for caches derived from it.</summary>
    private static string ContainerKey(string path)
    {
        string index = System.IO.Path.Combine(path, "index.json");
        var bytes = File.Exists(index) ? File.ReadAllBytes(index) : System.Text.Encoding.UTF8.GetBytes(path);
        return Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes))[..16];
    }
}

/// <summary>What one utterance took.</summary>
public sealed record SpokenSpeech(int Frames, double Seconds, double FirstAudioMs, double TotalMs);

/// <summary>A speech synthesiser as the server holds it: the main and depth decoders on the device,
/// the codec decoder, and the speaker encoder for cloning voices. One utterance at a time (the host's
/// gate orders requests).</summary>
public sealed class SpeechSynthesizer : IDisposable
{
    /// <summary>The most characters one request may say (OpenAI's limit).</summary>
    public const int MaxInput = 4096;

    private readonly SpeechPlan _plan;
    private readonly DecodeSession _main, _depth;
    private readonly GpuRowDecoder _mainRows, _depthRows;
    private readonly SpeakerEncoderPlan? _speaker;
    private readonly OperandStore _store;
    private readonly HfTokenizer _tokenizer;
    private readonly string _key;
    private readonly Dictionary<string, float[]> _speakers = new(StringComparer.Ordinal);

    public ISpeechCodec Codec { get; }

    public SpeechSynthesizer(SpeechPlan plan, DecodeSession main, DecodeSession depth, ISpeechCodec codec, SpeakerEncoderPlan? speaker,
        OperandStore store, HfTokenizer tokenizer, string key)
    {
        _plan = plan;
        _main = main;
        _depth = depth;
        Codec = codec;
        _speaker = speaker;
        _store = store;
        _tokenizer = tokenizer;
        _key = key;
        main.Prefill([0]);
        depth.Prefill([0]);
        _mainRows = new GpuRowDecoder(main.DeviceEngine() ?? throw new InvalidOperationException("speech synthesis needs the device engine"));
        _depthRows = new GpuRowDecoder(depth.DeviceEngine() ?? throw new InvalidOperationException("speech synthesis needs the device engine")).UseCodeHeads(plan);
    }

    public int SampleRate => Codec.SampleRate;

    /// <summary>The languages the model can be asked for by name; with none named (or "auto") it picks from the text.</summary>
    public IReadOnlyCollection<string> Languages => _plan.Prompt.Languages.Keys.ToList();

    /// <summary>Whether <paramref name="language"/> may be asked for: none, "auto", or a name the model knows (any case).</summary>
    public bool Knows(string? language) =>
        language is null || language.Equals("auto", StringComparison.OrdinalIgnoreCase) || _plan.Prompt.Languages.ContainsKey(language);

    /// <summary>The speaker row for a voice: cached in memory and beside the voice; else from its reference
    /// recording through the speaker encoder.</summary>
    public float[] Speaker(Voice voice)
    {
        string memo = voice.Name + "|" + File.GetLastWriteTimeUtc(voice.Reference).Ticks;
        lock (_speakers)
        {
            if (_speakers.TryGetValue(memo, out var known))
            {
                return known;
            }
        }
        var row = VoiceStore.Cached(voice, _key);
        if (row is null || row.Length != _plan.Width)
        {
            AudioClip clip;
            try
            {
                clip = AudioFile.Read(File.ReadAllBytes(voice.Reference));
            }
            catch (AudioException e)
            {
                throw new ApiException(500, $"the voice '{voice.Name}' has a reference recording that cannot be read: {e.Message}", type: "server_error");
            }
            row = Embed(clip.Mono(), clip.SampleRate);
            VoiceStore.Cache(voice, _key, row);
        }
        lock (_speakers)
        {
            _speakers[memo] = row;
        }
        return row;
    }

    /// <summary>Whether the model can take a speaker from a recording.</summary>
    public bool Clones => _speaker is not null;

    /// <summary>The speaker row of a mono recording at <paramref name="rate"/> Hz, through the speaker encoder.</summary>
    public float[] Embed(float[] mono, int rate)
    {
        var encoder = _speaker ?? throw new ApiException(400, "this model has no speaker encoder, so it cannot take a voice from a recording", param: "voice");
        int most = rate * 30;   // the speaker encoder pools over time; half a minute is plenty
        var heard = Resampler.Resample(mono.Length > most ? mono[..most] : mono, rate, encoder.FrontEnd.SampleRate);
        return Codec is GpuSpeechCodec { HasSpeaker: true } device ? device.SpeakerEmbedding(heard) : encoder.Embed(_store, heard);
    }

    /// <summary>
    /// Says <paramref name="text"/> in the voice whose row is <paramref name="speaker"/>, a sentence group at a
    /// time, handing samples to <paramref name="onAudio"/> as they are decoded. Stops early when cancelled.
    /// </summary>
    public SpokenSpeech Speak(string text, float[] speaker, string? language, SpeechSampling sampling, Action<float[]> onAudio,
        CancellationToken cancel = default, double speed = 1)
    {
        // A pace other than the model's own: the samples pass through a time-stretch that keeps the pitch.
        var stretch = TimeStretch.Changes(speed) ? new TimeStretch(Codec.SampleRate, speed) : null;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        double first = 0;
        int frames = 0;
        long samples = 0;
        void Emit(float[] audio)
        {
            if (audio.Length == 0)
            {
                return;
            }
            if (stretch is not null && (audio = stretch.Add(audio)).Length == 0)
            {
                return;
            }
            first = first == 0 ? clock.Elapsed.TotalMilliseconds : first;
            samples += audio.Length;
            onAudio(audio);
        }
        var generator = new SpeechGenerator(_plan, _mainRows, _depthRows);
        foreach (string part in Sentences(text))
        {
            cancel.ThrowIfCancellationRequested();
            var ids = _tokenizer.EncodeToIds(_plan.Prompt.Text.Replace("{text}", part, StringComparison.Ordinal)).ToList();
            var (rows, trailing) = _plan.PromptRows(ids, speaker, language);
            var stream = new SpeechStream(Codec);
            // About 12 frames a second of speech; four times a slow reading of the text is plenty.
            int most = Math.Min(sampling.MaxFrames, 40 + part.Length * 2);
            var said = generator.Generate(rows, trailing, sampling with { MaxFrames = most, Seed = sampling.Seed + frames },
                frame =>
                {
                    if (cancel.IsCancellationRequested)
                    {
                        return false;   // no codec work for a reply nobody will hear
                    }
                    Emit(stream.Add(frame));
                    return true;
                }, cancel);
            cancel.ThrowIfCancellationRequested();
            Emit(stream.Flush());
            frames += said.Count;
        }
        if (stretch?.Flush() is { Length: > 0 } rest)
        {
            samples += rest.Length;
            onAudio(rest);
        }
        return new SpokenSpeech(frames, samples / (double)Codec.SampleRate, first, clock.Elapsed.TotalMilliseconds);
    }

    /// <summary>The text cut at sentence ends into parts of a few hundred characters, so each part is
    /// said from its own prompt and the first is heard sooner.</summary>
    public static List<string> Sentences(string text, int most = 300)
    {
        var parts = new List<string>();
        var current = new System.Text.StringBuilder();
        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            bool end = (c is '.' or '!' or '?' or ';' or '\n' or '。' or '！' or '？') && (i + 1 == text.Length || char.IsWhiteSpace(text[i + 1]) || c > 0x3000);
            if (end || i + 1 == text.Length)
            {
                string sentence = text[start..(i + 1)].Trim();
                start = i + 1;
                if (sentence.Length == 0)
                {
                    continue;
                }
                if (current.Length > 0 && current.Length + sentence.Length + 1 > most)
                {
                    parts.Add(current.ToString());
                    current.Clear();
                }
                current.Append(current.Length > 0 ? " " : "").Append(sentence);
            }
        }
        if (current.Length > 0)
        {
            parts.Add(current.ToString());
        }
        return parts;
    }

    /// <summary>A short utterance, so the weights are on the device before a request.</summary>
    public void Warm() => Speak("Hello.", new float[_plan.Width], null, SpeechSampling.Greedy with { MaxFrames = 4 }, _ => { });

    public void Dispose()
    {
        _mainRows.Dispose();
        _depthRows.Dispose();
        (Codec as IDisposable)?.Dispose();
        _main.Dispose();
        _depth.Dispose();
    }
}
