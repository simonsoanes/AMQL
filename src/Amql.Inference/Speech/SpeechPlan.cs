using System.Text.Json;
using Amql.Vindex3;

namespace Amql.Inference.Speech;

/// <summary>How a prompt is laid out on a speech generator's two tracks, as its container records it.</summary>
public sealed class SpeechPrompt
{
    /// <summary>The text template; <c>{text}</c> is where the words go.</summary>
    public required string Text { get; init; }

    /// <summary>Template tokens before the words (a text-only role header) and after them.</summary>
    public required int LeadTokens { get; init; }
    public required int TrailTokens { get; init; }
    public required int TextPad { get; init; }
    public required int TextBos { get; init; }
    public required int TextEos { get; init; }

    /// <summary>The codec track's prefix: ids, or null where the speaker row (<see cref="Speaker"/>) or the language id goes.</summary>
    public required IReadOnlyList<string> PrefixAuto { get; init; }
    public required IReadOnlyList<string> PrefixLanguage { get; init; }
    public required IReadOnlyDictionary<string, int> Languages { get; init; }

    /// <summary>The code that ends the speech, and the fewest frames before it may.</summary>
    public required int End { get; init; }
    public required int MinFrames { get; init; }

    public const string Speaker = "speaker", Language = "language";
}

/// <summary>
/// A container's speech generator: the main decoder (the primary text component) over rows that add
/// a text track to a frame's codes, the depth decoder that says a frame's other codes, the text
/// track's embedding and projection, and the depth module's per-code tables and heads.
/// </summary>
public sealed class SpeechPlan
{
    public const string Depth = "depth";

    public required int CodesPerFrame { get; init; }
    public required int CodebookSize { get; init; }
    public required int Width { get; init; }
    public required SpeechPrompt Prompt { get; init; }
    public required string TextActivation { get; init; }

    private OperandStore _store = null!;
    private OperandRef _textEmbedding = null!;
    private (float[] W, float[]? B, int Out, int In)[] _projection = [];
    private float[] _codec = [];
    private float[][] _tables = [];
    private float[][] _heads = [];

    /// <summary>The container's speech generator, or null with why there is none.</summary>
    public static SpeechPlan? Build(Vindex3Container container, OperandStore store, out string? reason)
    {
        reason = null;
        var depth = container.Graph?.Components.FirstOrDefault(c => c.Role == ComponentRole.Depth && c.Speech is not null);
        if (depth?.Speech is not { } facts)
        {
            reason = "the container has no speech generator";
            return null;
        }
        var p = facts.GetProperty("prompt");
        List<string> Prefix(string name) => p.GetProperty(name).EnumerateArray()
            .Select(e => e.ValueKind == JsonValueKind.Number ? e.GetInt32().ToString(System.Globalization.CultureInfo.InvariantCulture) : e.GetString()!).ToList();
        int codes = facts.GetProperty("codes_per_frame").GetInt32();
        int layers = facts.GetProperty("text_projection_layers").GetInt32();
        var heads = Enumerable.Range(0, codes - 1).Select(k => store.ResolveWidened("depth.code_heads", $"{k}.weight")).ToArray();
        var plan = new SpeechPlan
        {
            CodesPerFrame = codes,
            CodebookSize = (int)heads[0].Shape[0],
            Width = (int)heads[0].Shape[1],
            TextActivation = facts.GetProperty("text_activation").GetString()!,
            Prompt = new SpeechPrompt
            {
                Text = p.GetProperty("text").GetString()!,
                LeadTokens = p.GetProperty("lead_tokens").GetInt32(),
                TrailTokens = p.GetProperty("trail_tokens").GetInt32(),
                TextPad = p.GetProperty("text_pad").GetInt32(),
                TextBos = p.GetProperty("text_bos").GetInt32(),
                TextEos = p.GetProperty("text_eos").GetInt32(),
                PrefixAuto = Prefix("codec_prefix_auto"),
                PrefixLanguage = Prefix("codec_prefix_language"),
                Languages = p.GetProperty("languages").EnumerateObject().ToDictionary(l => l.Name, l => l.Value.GetInt32(), StringComparer.OrdinalIgnoreCase),
                End = p.GetProperty("end").GetInt32(),
                MinFrames = p.GetProperty("min_frames").GetInt32(),
            },
            _store = store,
            _heads = heads.Select(h => h.Values).ToArray(),
            _tables = Enumerable.Range(0, codes - 1).Select(k => store.ResolveWidened("depth.code_tables", $"{k}.weight").Values).ToArray(),
            _codec = store.ResolveWidened("target.embedding", store.TensorNames("target.embedding").Single()).Values,
            _textEmbedding = new OperandRef("speech.text_embedding", "weight"),
            _projection = Enumerable.Range(0, layers).Select(i =>
            {
                var w = store.ResolveWidened("speech.text_projection", $"{i}.weight");
                var b = store.ContainsTensor("speech.text_projection", $"{i}.bias") ? store.ResolveWidened("speech.text_projection", $"{i}.bias").Values : null;
                return (w.Values, b, (int)w.Shape[0], (int)w.Shape[1]);
            }).ToArray(),
        };
        return plan;
    }

    /// <summary>A text token's row on the text track: its embedding through the projection.</summary>
    public float[] TextRow(int token)
    {
        int width = (int)_store.ShapeOf(_textEmbedding.ObjectId, _textEmbedding.TensorName)[1];
        var x = new float[width];
        _store.ReadRowsWidened(_textEmbedding, [token], x);
        for (int i = 0; i < _projection.Length; i++)
        {
            var (w, b, outs, ins) = _projection[i];
            var y = Linear(w, b, outs, ins, x);
            if (i < _projection.Length - 1)
            {
                for (int j = 0; j < y.Length; j++)
                {
                    y[j] = Audio.TowerCpu.Activate(TextActivation, y[j]);
                }
            }
            x = y;
        }
        return x;
    }

    /// <summary>A code's row in the main decoder's embedding (code 0's table, and the control ids).</summary>
    public ReadOnlySpan<float> CodecRow(int id) => _codec.AsSpan(id * Width, Width);

    /// <summary>Code <paramref name="k"/> + 1's row (k from 0) in the depth module's tables.</summary>
    public ReadOnlySpan<float> CodeRow(int k, int code) => _tables[k].AsSpan(code * Width, Width);

    /// <summary>The logits of code <paramref name="k"/> + 1 from the depth decoder's normed state.</summary>
    public float[] CodeLogits(int k, ReadOnlySpan<float> hidden) => Linear(_heads[k], null, CodebookSize, Width, hidden);

    /// <summary>The main decoder's input row after a frame: its codes' rows summed, plus a text-track row.</summary>
    public float[] FrameRow(ReadOnlySpan<int> frame, ReadOnlySpan<float> text)
    {
        var row = CodecRow(frame[0]).ToArray();
        for (int k = 1; k < frame.Length; k++)
        {
            var add = CodeRow(k - 1, frame[k]);
            for (int j = 0; j < row.Length; j++)
            {
                row[j] += add[j];
            }
        }
        for (int j = 0; j < row.Length; j++)
        {
            row[j] += text[j];
        }
        return row;
    }

    /// <summary>
    /// The prompt's rows and the text rows still to come: <paramref name="tokens"/> is the template
    /// with the words, tokenized whole. The codec prefix pairs with the text track right-aligned:
    /// the text pad under all but its last two entries, the text start under the second-last and
    /// the first word under the last; the other words, then the text end, ride on the frames said.
    /// </summary>
    public (List<float[]> Rows, List<float[]> Trailing) PromptRows(IReadOnlyList<int> tokens, float[] speaker, string? language)
    {
        var p = Prompt;
        var words = tokens.Skip(p.LeadTokens).Take(tokens.Count - p.LeadTokens - p.TrailTokens).ToList();
        if (words.Count == 0)
        {
            throw new ArgumentException("there is no text to say");
        }
        if (speaker.Length != Width)
        {
            throw new ArgumentException($"a speaker row is {Width} wide, not {speaker.Length}");
        }
        int? languageId = null;
        if (language is not null && !language.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            languageId = p.Languages.TryGetValue(language, out int id) ? id
                : throw new ArgumentException($"this model does not know the language '{language}' ({string.Join(", ", p.Languages.Keys)})");
        }
        var prefix = (languageId is null ? p.PrefixAuto : p.PrefixLanguage).Select(e => e switch
        {
            SpeechPrompt.Speaker => speaker,
            SpeechPrompt.Language => CodecRow(languageId!.Value).ToArray(),
            _ => CodecRow(int.Parse(e, System.Globalization.CultureInfo.InvariantCulture)).ToArray(),
        }).ToList();

        var rows = tokens.Take(p.LeadTokens).Select(TextRow).ToList();
        var pad = TextRow(p.TextPad);
        for (int i = 0; i < prefix.Count; i++)
        {
            var text = i < prefix.Count - 2 ? pad : i == prefix.Count - 2 ? TextRow(p.TextBos) : TextRow(words[0]);
            rows.Add(Add(text, prefix[i]));
        }
        var trailing = words.Skip(1).Select(TextRow).Append(TextRow(p.TextEos)).ToList();
        return (rows, trailing);
    }

    internal static float[] Add(float[] a, float[] b)
    {
        var r = new float[a.Length];
        for (int i = 0; i < a.Length; i++)
        {
            r[i] = a[i] + b[i];
        }
        return r;
    }

    private static float[] Linear(float[] w, float[]? b, int outs, int ins, ReadOnlySpan<float> x)
    {
        var y = new float[outs];
        for (int o = 0; o < outs; o++)
        {
            var row = w.AsSpan(o * ins, ins);
            float sum = 0;
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                var acc = System.Numerics.Vector<float>.Zero;
                int step = System.Numerics.Vector<float>.Count;
                for (; i + step <= ins; i += step)
                {
                    acc += new System.Numerics.Vector<float>(row[i..]) * new System.Numerics.Vector<float>(x[i..]);
                }
                sum = System.Numerics.Vector.Sum(acc);
            }
            for (; i < ins; i++)
            {
                sum += row[i] * x[i];
            }
            y[o] = sum + (b?[o] ?? 0f);
        }
        return y;
    }
}
