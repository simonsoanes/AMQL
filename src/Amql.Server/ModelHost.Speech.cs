using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Audio;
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
