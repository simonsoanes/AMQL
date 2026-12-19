using Amql.Cli;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Inference.Speech;
using Amql.Vindex3;

namespace Amql.Server;

public sealed partial class ModelHost
{
    private ReplySpeaker? _voice;

    /// <summary>The model's own voice: a speech generator beside the text model that says its replies,
    /// reading the model's state as it reads the prompt (null: none).</summary>
    public ReplySpeaker? Voice
    {
        get => _voice;
        private init
        {
            _voice = value;
            if (value is not null)
            {
                Capabilities |= Capability.SpokenReplies;
            }
        }
    }

    /// <summary>Whether the chat model hears audio parts itself.</summary>
    public bool Hears
    {
        get => Capabilities.HasFlag(Capability.Hearing);
        private init
        {
            if (value)
            {
                Capabilities |= Capability.Hearing;
            }
        }
    }

    /// <summary>The speech generator beside a chat model, or null (with a note when there is one that cannot run).</summary>
    private static ReplySpeaker? LoadVoice(Vindex3Container container, OperandStore store,
        Func<ComponentOpPlan, OperandStore, DecodeSession> session, bool distributed, List<string> notes)
    {
        if (SpeechPlan.Build(container, store, out _) is not { Context: not null } speech)
        {
            return null;
        }
        if (distributed || !CudaShim.Enabled)
        {
            notes.Add("spoken replies run on one CUDA engine, which this server does not have");
            return null;
        }
        if (CodecDecoderPlan.Build(container, out string? why) is not { } codec)
        {
            notes.Add($"spoken replies need a codec decoder: {why}");
            return null;
        }
        var voice = new ReplySpeaker(speech, session(Planner.Plan(container, speech.Decoder, store), store),
            session(Planner.Plan(container, SpeechPlan.Depth, store), store), new GpuSpeechCodec(codec, null, store, StreamContext));
        notes.Add($"spoken replies in the model's own voices ({string.Join(", ", speech.Prompt.Speakers.Keys)}; {codec.SampleRate} Hz)");
        return voice;
    }
}

/// <summary>
/// A speech generator beside a text model, as the server holds it: it says a reply from the prompt the
/// text model read (the users' turns as text rows and, at the rows it heard or saw, the model's state
/// part way up) and the reply's tokens. The main and depth decoders run on the device; one reply at a
/// time (the host's gate orders requests).
/// </summary>
public sealed class ReplySpeaker : IDisposable
{
    private readonly DecodeSession _main, _depth;
    private readonly GpuRowDecoder _mainRows, _depthRows;

    public SpeechPlan Plan { get; }
    public ISpeechCodec Codec { get; }

    public ReplySpeaker(SpeechPlan plan, DecodeSession main, DecodeSession depth, ISpeechCodec codec)
    {
        Plan = plan;
        _main = main;
        _depth = depth;
        Codec = codec;
        main.Prefill([0]);
        depth.Prefill([0]);
        _mainRows = new GpuRowDecoder(main.DeviceEngine() ?? throw new InvalidOperationException("spoken replies need the device engine"));
        _depthRows = new GpuRowDecoder(depth.DeviceEngine() ?? throw new InvalidOperationException("spoken replies need the device engine")).UseCodeHeads(plan);
    }

    public int SampleRate => Codec.SampleRate;

    /// <summary>The voices the model has, by name.</summary>
    public IReadOnlyCollection<string> Voices => Plan.Prompt.Speakers.Keys.ToList();

    /// <summary>Whether <paramref name="name"/> is one of the model's voices.</summary>
    public bool Knows(string name) => Plan.Prompt.Speakers.ContainsKey(name);

    /// <summary>What the prompt's read must keep for a spoken reply: the state entering the context layer at
    /// the rows the model heard or saw in the users' turns.</summary>
    public ResidualCapture Capture(IReadOnlyList<int> prompt)
    {
        var context = Plan.Context!;
        var wanted = context.UserPositions(prompt).Where(i => context.IsContext(prompt[i])).ToHashSet();
        return new ResidualCapture(context.Layer, wanted.Contains);
    }

    /// <summary>
    /// Says a reply: <paramref name="prompt"/> is what the text model read (it ends with the reply's header),
    /// <paramref name="read"/> what its read kept, <paramref name="reply"/> the reply's tokens (without the
    /// stop token). Samples go to <paramref name="onAudio"/> as they are decoded; stops at the next frame once
    /// <paramref name="cancel"/> is cancelled.
    /// </summary>
    public SpokenSpeech Speak(IReadOnlyList<int> prompt, ResidualCapture read, IReadOnlyList<int> reply, string voice,
        SpeechSampling sampling, Action<float[]> onAudio, CancellationToken cancel = default)
    {
        if (!Plan.Prompt.Speakers.TryGetValue(voice, out int speakerId))
        {
            throw new ApiException(400, $"this model's voices are {string.Join(", ", Voices)}, not '{voice}'", code: "voice_not_found", param: "voice");
        }
        if (reply.Count == 0)
        {
            return new SpokenSpeech(0, 0, 0, 0);
        }
        var clock = System.Diagnostics.Stopwatch.StartNew();
        double first = 0;
        long samples = 0;
        void Emit(float[] audio)
        {
            if (audio.Length == 0)
            {
                return;
            }
            first = first == 0 ? clock.Elapsed.TotalMilliseconds : first;
            samples += audio.Length;
            onAudio(audio);
        }
        var user = Plan.UserRows(prompt, p => read.Rows.TryGetValue(p, out var row) ? row
            : throw new InvalidOperationException($"the prompt's read kept no state at position {p}"));
        var header = prompt.Skip(prompt.Count - Plan.Prompt.LeadTokens).ToList();
        var (rows, trailing) = Plan.PromptRows([.. header, .. reply], Plan.CodecRow(speakerId).ToArray(), null);
        var stream = new SpeechStream(Codec);
        var generator = new SpeechGenerator(Plan, _mainRows, _depthRows);
        // About 12 frames a second of speech; a slow reading is a few frames a token.
        int most = Math.Min(sampling.MaxFrames, 40 + reply.Count * 8);
        var said = generator.Generate([.. user, .. rows], trailing, sampling with { MaxFrames = most }, frame =>
        {
            if (cancel.IsCancellationRequested)
            {
                return false;
            }
            Emit(stream.Add(frame));
            return true;
        }, cancel);
        cancel.ThrowIfCancellationRequested();
        Emit(stream.Flush());
        return new SpokenSpeech(said.Count, samples / (double)Codec.SampleRate, first, clock.Elapsed.TotalMilliseconds);
    }

    public void Dispose()
    {
        _mainRows.Dispose();
        _depthRows.Dispose();
        (Codec as IDisposable)?.Dispose();
        _main.Dispose();
        _depth.Dispose();
    }
}
