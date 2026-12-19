namespace Amql.Server;

/// <summary>A change the voice activity detector saw, at a sample counted from the start of what it was fed.</summary>
public readonly record struct VadEvent(bool Started, long Sample);

/// <summary>
/// Server-side turn detection by energy, for realtime sessions with <c>turn_detection.type</c>
/// <c>server_vad</c>. The audio is read in 20 ms frames; a frame is voiced when its level reaches
/// the threshold, where the level is its RMS in dBFS mapped from −80 dB (0) to 0 dB (1), so the
/// default threshold 0.5 is −40 dBFS. Speech starts after 60 ms of voiced frames (at the first of
/// them) and stops once <c>silence_duration_ms</c> of unvoiced frames follow it (at the end of that
/// silence). It knows nothing of words: steady noise above the threshold counts as speech.
/// </summary>
public sealed class EnergyVad
{
    /// <summary>The frame, in milliseconds.</summary>
    public const int FrameMs = 20;

    /// <summary>Voiced frames in a row before speech is said to start.</summary>
    public const int StartFrames = 3;

    private readonly int _frame;
    private readonly double _threshold;
    private readonly int _silenceFrames;
    private readonly float[] _partial;
    private int _partialCount;
    private long _position;       // samples read into whole frames
    private int _voicedRun, _silentRun;
    private long _runStart;

    /// <param name="rate">Samples a second of what is fed.</param>
    /// <param name="threshold">0 to 1 (see the class summary).</param>
    /// <param name="silenceMs">How long a pause ends the speech.</param>
    public EnergyVad(int rate, double threshold, int silenceMs)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(rate, 1000);
        _frame = rate * FrameMs / 1000;
        _threshold = Math.Clamp(threshold, 0, 1);
        _silenceFrames = Math.Max(1, (silenceMs + FrameMs - 1) / FrameMs);
        _partial = new float[_frame];
    }

    /// <summary>Whether speech has started and not stopped.</summary>
    public bool Speaking { get; private set; }

    /// <summary>Samples read so far into whole frames.</summary>
    public long Position => _position;

    /// <summary>The level of a frame, 0 (−80 dBFS or quieter) to 1 (0 dBFS).</summary>
    public static double Level(ReadOnlySpan<float> frame)
    {
        double sum = 0;
        foreach (float x in frame)
        {
            sum += x * (double)x;
        }
        double rms = Math.Sqrt(sum / Math.Max(1, frame.Length));
        double db = rms > 0 ? 20 * Math.Log10(rms) : -200;
        return Math.Clamp((db + 80) / 80, 0, 1);
    }

    /// <summary>Reads more audio, returning where speech started and stopped in it.</summary>
    public List<VadEvent> Feed(ReadOnlySpan<float> samples)
    {
        var events = new List<VadEvent>();
        while (samples.Length > 0)
        {
            int take = Math.Min(_frame - _partialCount, samples.Length);
            samples[..take].CopyTo(_partial.AsSpan(_partialCount));
            _partialCount += take;
            samples = samples[take..];
            if (_partialCount < _frame)
            {
                break;
            }
            _partialCount = 0;
            long start = _position;
            _position += _frame;
            bool voiced = Level(_partial) >= _threshold;
            if (!Speaking)
            {
                if (!voiced)
                {
                    _voicedRun = 0;
                    continue;
                }
                if (_voicedRun++ == 0)
                {
                    _runStart = start;
                }
                if (_voicedRun >= StartFrames)
                {
                    Speaking = true;
                    _silentRun = 0;
                    events.Add(new VadEvent(true, _runStart));
                }
                continue;
            }
            _silentRun = voiced ? 0 : _silentRun + 1;
            if (_silentRun >= _silenceFrames)
            {
                Speaking = false;
                _voicedRun = 0;
                _silentRun = 0;
                events.Add(new VadEvent(false, _position));
            }
        }
        return events;
    }

    /// <summary>Forgets any speech in progress (after a commit or a clear); the position carries on.</summary>
    public void Reset()
    {
        Speaking = false;
        _voicedRun = 0;
        _silentRun = 0;
    }
}

/// <summary>
/// Cuts a reply into sentences as its text arrives, so each can be spoken while the rest is still
/// being written. A sentence ends at <c>. ! ? ;</c> (or their full-width forms) followed by white
/// space, or at a line break; a run longer than <see cref="Longest"/> characters without one is cut
/// at its last comma or space. Markdown marks a reader would not say (<c>* # `</c>, list bullets)
/// are dropped from what is returned.
/// </summary>
public sealed class SentenceCutter
{
    public const int Longest = 200;

    private readonly System.Text.StringBuilder _pending = new();

    /// <summary>The sentences the new text completes.</summary>
    public List<string> Add(string text)
    {
        var done = new List<string>();
        _pending.Append(text);
        while (true)
        {
            int cut = -1;
            for (int i = 0; i < _pending.Length; i++)
            {
                char c = _pending[i];
                if (c == '\n')
                {
                    cut = i + 1;
                    break;
                }
                if (c is '。' or '！' or '？')
                {
                    cut = i + 1;
                    break;
                }
                if (c is '.' or '!' or '?' or ';' && i + 1 < _pending.Length && char.IsWhiteSpace(_pending[i + 1]))
                {
                    cut = i + 1;
                    break;
                }
            }
            if (cut < 0 && _pending.Length > Longest)
            {
                string s = _pending.ToString();
                int comma = s.LastIndexOf(", ", Longest, StringComparison.Ordinal);
                int space = s.LastIndexOf(' ', Longest);
                cut = comma > 0 ? comma + 1 : space > 0 ? space + 1 : Longest;
            }
            if (cut < 0)
            {
                return done;
            }
            string sentence = Clean(_pending.ToString(0, cut));
            _pending.Remove(0, cut);
            if (sentence.Length > 0)
            {
                done.Add(sentence);
            }
        }
    }

    /// <summary>What is left once the text has all arrived.</summary>
    public string? Flush()
    {
        string rest = Clean(_pending.ToString());
        _pending.Clear();
        return rest.Length > 0 ? rest : null;
    }

    /// <summary>The text as it is said: markdown marks and bullets dropped, white space folded.</summary>
    public static string Clean(string text)
    {
        var b = new System.Text.StringBuilder(text.Length);
        foreach (string raw in text.Split('\n'))
        {
            string line = raw.Trim();
            if (line.StartsWith("- ", StringComparison.Ordinal) || line.StartsWith("+ ", StringComparison.Ordinal))
            {
                line = line[2..];
            }
            foreach (char c in line)
            {
                if (c is '*' or '#' or '`')
                {
                    continue;
                }
                b.Append(c);
            }
            b.Append(' ');
        }
        return System.Text.RegularExpressions.Regex.Replace(b.ToString(), @"\s+", " ").Trim();
    }
}
