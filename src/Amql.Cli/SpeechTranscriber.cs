using System.Diagnostics;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Audio;
using Amql.Vindex3;

namespace Amql.Cli;

/// <summary>What a transcription produced: the language the model named (or was told), the text,
/// the tokens it said, and how long the stages took.</summary>
public sealed record Transcript(string? Language, string Text, int[] Tokens, int PromptTokens,
    double EncodeMs, double PrefillMs, double DecodeMs, double FirstTokenMs);

/// <summary>
/// Speech to text on a device engine whose container has an audio encoder: the clip goes through
/// the front end and the tower, the chat template places it in a user turn, and the language model
/// says the transcript greedily. Nothing here knows a model family: the template, the placeholder
/// tokens and how a reply holds its transcript all come from the container and its checkpoint.
/// </summary>
public sealed class SpeechTranscriber
{
    private readonly GpuEngine _engine;
    private readonly AudioPlan _plan;
    private readonly HfTokenizer _tokenizer;
    private readonly ChatTemplate _template;
    private readonly IReadOnlySet<int> _stops;

    public SpeechTranscriber(GpuEngine engine, AudioPlan plan, OperandStore store, HfTokenizer tokenizer, ChatTemplate template, IReadOnlySet<int> stops)
    {
        _engine = engine;
        _plan = plan;
        _tokenizer = tokenizer;
        _template = template;
        _stops = stops;
        engine.UseAudio(plan, store);
    }

    public AudioPlan Plan => _plan;

    /// <summary>The prompt tokens for one clip, with the audio placeholder still single.</summary>
    public List<int> PromptTokens(string? language, string? context)
    {
        var turn = new ChatMessage("user", "") { Parts = [new ChatPart(null) { Audio = [] }] };
        var messages = string.IsNullOrEmpty(context) ? new[] { turn } : new[] { new ChatMessage("system", context), turn };
        string text = _template.Apply(messages);
        if (language is not null)
        {
            if (_plan.Transcription is not { Forced: { } forced } form)
            {
                throw new ArgumentException("this model does not say how to ask for a language");
            }
            string name = form.LanguageName(language) ?? throw new ArgumentException($"this model does not know the language '{language}'");
            text += forced.Replace("{language}", name);
        }
        return [.. _tokenizer.EncodeToIds(text)];
    }

    /// <summary>Transcribes one clip of samples at the front end's rate. <paramref name="onText"/>
    /// hears each new piece of the transcript as it is said.</summary>
    public Transcript Transcribe(float[] samples, string? language = null, string? context = null, int maxTokens = 448,
        Action<string>? onText = null)
    {
        var clock = Stopwatch.StartNew();
        var audio = _engine.EncodeAudio(samples, out int rows);
        double encodeMs = clock.Elapsed.TotalMilliseconds;

        var template = PromptTokens(language, context);
        var (prompt, starts) = _plan.Expand(template, [AudioPlan.Ids(samples, rows)]);
        var seq = _engine.NewSequence();
        try
        {
            seq.Images = [new ImageSpan(starts[0], rows, audio)];
            var logits = _engine.Prefill(seq, prompt);
            double prefillMs = clock.Elapsed.TotalMilliseconds - encodeMs;
            double firstMs = 0;
            var said = new List<int>();
            string shown = "";
            bool inText = _plan.Transcription is null || language is not null;
            for (int i = 0; i < maxTokens; i++)
            {
                int token = ArgMax(logits);
                if (i == 0)
                {
                    firstMs = clock.Elapsed.TotalMilliseconds;
                }
                if (_stops.Contains(token))
                {
                    break;
                }
                said.Add(token);
                if (onText is not null)
                {
                    string now = Visible(said, language, ref inText);
                    if (now.Length > shown.Length && now.StartsWith(shown, StringComparison.Ordinal) && !now.EndsWith('�'))
                    {
                        onText(now[shown.Length..]);
                        shown = now;
                    }
                }
                if (said.Count == maxTokens)
                {
                    break;
                }
                logits = _engine.Step([seq], [token])[0];
            }
            double decodeMs = clock.Elapsed.TotalMilliseconds - encodeMs - prefillMs;
            string reply = _tokenizer.DecodeText(said, skipSpecialTokens: false);
            var (named, text) = language is not null || _plan.Transcription is null
                ? (language, reply.Trim())
                : _plan.Transcription.Split(reply);
            if (onText is not null && text.Length > shown.Length && text.StartsWith(shown, StringComparison.Ordinal))
            {
                onText(text[shown.Length..]);
            }
            return new Transcript(named, text, [.. said], prompt.Length, encodeMs, prefillMs, decodeMs, firstMs);
        }
        finally
        {
            _engine.Release(seq);
        }
    }

    /// <summary>The transcript so far, leaving out the language header until the marker is said.</summary>
    private string Visible(List<int> said, string? language, ref bool inText)
    {
        string reply = _tokenizer.DecodeText(said, skipSpecialTokens: false);
        if (language is not null || _plan.Transcription?.Marker is not { } marker)
        {
            return reply.TrimStart();
        }
        int at = reply.IndexOf(marker, StringComparison.Ordinal);
        if (at < 0)
        {
            return "";
        }
        inText = true;
        return reply[(at + marker.Length)..].TrimStart();
    }

    private static int ArgMax(float[] row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++)
        {
            if (row[i] > row[best])
            {
                best = i;
            }
        }
        return best;
    }
}
