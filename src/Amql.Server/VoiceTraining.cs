using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Amql.Server;

/// <summary>
/// The measures behind training a voice from recordings of one speaker: cutting the recordings into clean
/// pieces, joining a reference from the first of them, the pace of speech, how far a transcript is from the
/// text it should say, and how alike two speaker rows are. No model is used here; the server's speech and
/// transcription models are driven by <c>POST /amql/voices/train</c>.
/// </summary>
public static partial class VoiceTraining
{
    /// <summary>Energy is measured over frames this long.</summary>
    public const double FrameSeconds = 0.02;

    /// <summary>A frame is speech when its level is within this many decibels of the loudest frame, and above
    /// <see cref="FloorDb"/> (so silence is not speech for being as loud as the rest of the silence).</summary>
    public const double SpeechDb = 35, FloorDb = -70;

    /// <summary>A recording longer than this is cut at its pauses into pieces of at most <see cref="PieceSeconds"/>.</summary>
    public const double LongSeconds = 15, PieceSeconds = 12, CutPauseSeconds = 0.3;

    /// <summary>The level of each frame, in decibels.</summary>
    public static double[] FrameDb(ReadOnlySpan<float> samples, int rate)
    {
        int w = Math.Max(1, (int)(rate * FrameSeconds));
        int n = samples.Length / w;
        var db = new double[n];
        for (int f = 0; f < n; f++)
        {
            double sum = 0;
            foreach (float s in samples.Slice(f * w, w))
            {
                sum += s * (double)s;
            }
            db[f] = 20 * Math.Log10(Math.Sqrt(sum / w) + 1e-9);
        }
        return db;
    }

    /// <summary>Which frames are speech: within <see cref="SpeechDb"/> of the loudest, above <see cref="FloorDb"/>.</summary>
    public static bool[] Voiced(ReadOnlySpan<float> samples, int rate)
    {
        var db = FrameDb(samples, rate);
        double peak = db.Length == 0 ? 0 : db.Max();
        return db.Select(d => d > peak - SpeechDb && d > FloorDb).ToArray();
    }

    /// <summary>The recording from a tenth of a second before its first speech to a tenth after its last, faded in
    /// and out over 10 ms; empty when it holds no speech.</summary>
    public static float[] Trim(float[] samples, int rate)
    {
        var on = Voiced(samples, rate);
        int first = Array.IndexOf(on, true), last = Array.LastIndexOf(on, true);
        if (first < 0)
        {
            return [];
        }
        int w = (int)(rate * FrameSeconds), margin = rate / 10;
        int from = Math.Max(0, first * w - margin), to = Math.Min(samples.Length, (last + 1) * w + margin);
        var cut = samples[from..to];
        int fade = Math.Min(cut.Length / 2, rate / 100);
        for (int i = 0; i < fade; i++)
        {
            float g = i / (float)fade;
            cut[i] *= g;
            cut[^(i + 1)] *= g;
        }
        return cut;
    }

    /// <summary>A recording as clean pieces: one, trimmed, when it is short; else cut in the middle of pauses of at
    /// least <see cref="CutPauseSeconds"/> into pieces of at most <see cref="PieceSeconds"/> (a stretch with no such
    /// pause stays whole). Pieces under a second are dropped.</summary>
    public static List<float[]> Pieces(float[] samples, int rate)
    {
        var pieces = new List<float[]>();
        if (samples.Length <= rate * LongSeconds)
        {
            pieces.Add(Trim(samples, rate));
        }
        else
        {
            var on = Voiced(samples, rate);
            int w = (int)(rate * FrameSeconds), need = (int)Math.Ceiling(CutPauseSeconds / FrameSeconds), most = (int)(PieceSeconds / FrameSeconds);
            var cuts = new List<int>();
            for (int f = 0, run = 0; f < on.Length; f++)
            {
                run = on[f] ? 0 : run + 1;
                if (run > 0 && (f + 1 == on.Length || on[f + 1]) && run >= need)
                {
                    cuts.Add(f - run / 2);
                }
            }
            cuts.Add(on.Length);
            int start = 0, last = 0;
            foreach (int cut in cuts)
            {
                if (cut - start > most && last > start)
                {
                    pieces.Add(Trim(samples[(start * w)..Math.Min(samples.Length, last * w)], rate));
                    start = last;
                }
                last = cut;
            }
            pieces.Add(Trim(samples[(start * w)..Math.Min(samples.Length, last * w)], rate));
        }
        return pieces.Where(p => p.Length >= rate).ToList();
    }

    /// <summary>The first pieces joined, 0.3 s apart, until there are at least <paramref name="seconds"/> of them,
    /// at an RMS level of 0.1; and how many pieces it took.</summary>
    public static (float[] Reference, int Used) Reference(IReadOnlyList<float[]> pieces, int rate, double seconds)
    {
        var joined = new List<float>();
        int used = 0;
        foreach (var piece in pieces)
        {
            if (joined.Count >= rate * seconds)
            {
                break;
            }
            if (used > 0)
            {
                joined.AddRange(new float[(int)(rate * 0.3)]);
            }
            joined.AddRange(piece);
            used++;
        }
        var all = joined.ToArray();
        double rms = Math.Sqrt(all.Sum(s => s * (double)s) / Math.Max(1, all.Length));
        float gain = rms > 0 ? (float)(0.1 / rms) : 1;
        for (int i = 0; i < all.Length; i++)
        {
            all[i] = Math.Clamp(all[i] * gain, -1f, 1f);
        }
        return (all, used);
    }

    /// <summary>Recordings one after another with <paramref name="gap"/> seconds of silence between them.</summary>
    public static float[] Join(IEnumerable<float[]> parts, int rate, double gap = 0.6)
    {
        var joined = new List<float>();
        foreach (var part in parts)
        {
            if (joined.Count > 0)
            {
                joined.AddRange(new float[(int)(rate * gap)]);
            }
            joined.AddRange(part);
        }
        return joined.ToArray();
    }

    /// <summary>Seconds from the first frame of speech to the end of the last, pauses included.</summary>
    public static double SpeechSpan(ReadOnlySpan<float> samples, int rate)
    {
        var on = Voiced(samples, rate);
        int first = Array.IndexOf(on, true), last = Array.LastIndexOf(on, true);
        return first < 0 ? 0 : (last - first + 1) * FrameSeconds;
    }

    [GeneratedRegex(@"[\p{IsCJKUnifiedIdeographs}\p{IsHiragana}\p{IsKatakana}㐀-䶿]|[\p{L}\p{N}\p{M}']+")]
    private static partial Regex UnitPattern();

    /// <summary>The units a text is counted in: each word, and each character of a script written without spaces
    /// (Chinese, Japanese). Pace is these per minute; the error rate is over them.</summary>
    public static List<string> Units(string text) =>
        UnitPattern().Matches(text.Normalize(NormalizationForm.FormC).ToLowerInvariant().Replace('’', '\''))
            .Select(m => m.Value.Trim('\'')).Where(u => u.Length > 0).ToList();

    /// <summary>Units per minute of speech span over a set of (recording, what it says).</summary>
    public static double Pace(IEnumerable<(float[] Samples, string Text)> said, int rate)
    {
        double units = 0, seconds = 0;
        foreach (var (samples, text) in said)
        {
            units += Units(text).Count;
            seconds += SpeechSpan(samples, rate);
        }
        return seconds > 0 ? units / seconds * 60 : 0;
    }

    /// <summary>Edits (substitutions, insertions, deletions) from <paramref name="said"/> to <paramref name="heard"/>
    /// over <see cref="Units"/>, and the number of units said.</summary>
    public static (int Errors, int Units) Errors(string said, string heard)
    {
        var a = Units(said);
        var b = Units(heard);
        var d = Enumerable.Range(0, b.Count + 1).ToArray();
        for (int i = 1; i <= a.Count; i++)
        {
            int diagonal = d[0];
            d[0] = i;
            for (int j = 1; j <= b.Count; j++)
            {
                int above = d[j];
                d[j] = Math.Min(Math.Min(d[j] + 1, d[j - 1] + 1), diagonal + (a[i - 1] == b[j - 1] ? 0 : 1));
                diagonal = above;
            }
        }
        return (d[b.Count], a.Count);
    }

    public static double Cosine(float[] a, float[] b)
    {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < Math.Min(a.Length, b.Length); i++)
        {
            ab += a[i] * (double)b[i];
            aa += a[i] * (double)a[i];
            bb += b[i] * (double)b[i];
        }
        return aa > 0 && bb > 0 ? ab / Math.Sqrt(aa * bb) : 0;
    }

    /// <summary>The mean cosine of <paramref name="row"/> to each of <paramref name="real"/>, leaving out
    /// <paramref name="skip"/> (a real recording is not compared with itself).</summary>
    public static double Likeness(float[] row, IReadOnlyList<float[]> real, int skip = -1)
    {
        var others = real.Where((_, i) => i != skip).ToList();
        return others.Count == 0 ? double.NaN : others.Average(r => Cosine(row, r));
    }

    /// <summary>How a training run sets the voice's pace.</summary>
    public abstract record PaceTarget
    {
        /// <summary>The speaker's own pace, measured from the held-out recordings.</summary>
        public sealed record Own : PaceTarget;

        /// <summary>As the model says it: speed 1.</summary>
        public sealed record Model : PaceTarget;

        /// <summary>A fixed number of words (or characters, for Chinese and Japanese) a minute.</summary>
        public sealed record Fixed(double PerMinute) : PaceTarget;

        /// <summary>The pace of other recordings sent with the run (another voice to stand in for).</summary>
        public sealed record Match : PaceTarget;

        public static PaceTarget Parse(string? text, bool hasRecordings) => text?.Trim().ToLowerInvariant() switch
        {
            null or "" => hasRecordings ? new Match() : new Own(),
            "own" => new Own(),
            "model" => new Model(),
            "match" => new Match(),
            var t when double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double wpm) && wpm is > 20 and < 600 => new Fixed(wpm),
            _ => throw new ApiException(400, $"'pace' is '{text}': give own, model, match (with pace recordings) or words a minute (20 to 600)", param: "pace"),
        };
    }
}
