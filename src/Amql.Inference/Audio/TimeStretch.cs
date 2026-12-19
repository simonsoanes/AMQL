namespace Amql.Inference.Audio;

/// <summary>
/// Changes the pace of mono audio without changing its pitch, by WSOLA (waveform-similarity overlap-add,
/// Verhelst and Roelands 1993): frames of the input are laid down at a fixed output hop, each taken near where
/// the pace puts it, at the offset whose waveform best continues the frame before. Streaming: samples go in as
/// they come and come out as soon as no later frame overlaps them. For speech at 0.5 to 2 times its pace.
/// </summary>
public sealed class TimeStretch
{
    private readonly double _speed;
    private readonly int _frame, _hop, _search;
    private readonly float[] _window;
    private readonly List<float> _input = [];
    private float[] _output = [];
    private long _inputBase;    // input index of _input[0]
    private long _outputBase;   // output index of _output[0]
    private long _frames;       // frames laid down
    private long _previous = -1;   // input index the last frame was taken from
    private long _given;        // samples handed out

    /// <param name="speed">How much faster than the input (1.1: ten percent faster).</param>
    public TimeStretch(int sampleRate, double speed)
    {
        if (speed is < 0.25 or > 4 || double.IsNaN(speed))
        {
            throw new ArgumentOutOfRangeException(nameof(speed), "a speed from 0.25 to 4");
        }
        _speed = speed;
        _frame = Math.Max(16, (int)Math.Round(sampleRate * 0.030)) & ~1;   // 30 ms: a few pitch periods of speech
        _hop = _frame / 2;
        _search = Math.Max(1, (int)Math.Round(sampleRate * 0.010));
        _window = new float[_frame];
        for (int i = 0; i < _frame; i++)
        {
            _window[i] = (float)(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / _frame));   // periodic Hann: halves overlapped sum to one
        }
    }

    /// <summary>Whether this stretch changes anything.</summary>
    public static bool Changes(double speed) => Math.Abs(speed - 1) > 1e-3;

    /// <summary>Adds input; gives the output samples now final.</summary>
    public float[] Add(ReadOnlySpan<float> samples)
    {
        foreach (float s in samples)
        {
            _input.Add(s);
        }
        return Run(flush: false);
    }

    /// <summary>The rest, as if silence followed the input.</summary>
    public float[] Flush() => Run(flush: true);

    private float[] Run(bool flush)
    {
        long inputEnd = _inputBase + _input.Count;
        // The input pace and the output pace end together: the last frame starts where the input runs out.
        while (true)
        {
            long nominal = (long)Math.Round(_frames * _hop * _speed);
            long natural = _previous < 0 ? nominal : _previous + _hop;
            long need = Math.Max(nominal + _search, natural) + _frame;
            if (need > inputEnd && !(flush && nominal < inputEnd))
            {
                break;
            }
            long at = _previous < 0 ? nominal : Best(nominal, natural, inputEnd);
            Lay(at);
            _previous = at;
            _frames++;
        }
        long final = flush ? _outputBase + _output.Length : _frames * _hop;
        if (flush)
        {
            final = Math.Min(final, (long)Math.Round((_inputBase + _input.Count) / _speed));
        }
        int give = (int)Math.Max(0, final - _given);
        var result = new float[give];
        for (int i = 0; i < give; i++)
        {
            long o = _given + i - _outputBase;
            result[i] = o >= 0 && o < _output.Length ? _output[o] : 0f;
        }
        _given += give;
        Trim();
        return result;
    }

    /// <summary>The input offset near <paramref name="nominal"/> whose frame best continues the one at <paramref name="natural"/>.</summary>
    private long Best(long nominal, long natural, long inputEnd)
    {
        long best = nominal;
        double bestScore = double.NegativeInfinity;
        long from = Math.Max(_inputBase, nominal - _search), to = Math.Min(nominal + _search, inputEnd - _frame);
        for (long c = from; c <= to; c++)
        {
            double dot = 0, energy = 1e-9;
            for (int i = 0; i < _frame; i += 2)   // every other sample: half the cost, the same choice for speech
            {
                float x = At(c + i);
                dot += x * At(natural + i);
                energy += x * x;
            }
            double score = dot / Math.Sqrt(energy);
            if (score > bestScore)
            {
                bestScore = score;
                best = c;
            }
        }
        return best;
    }

    private float At(long index)
    {
        long i = index - _inputBase;
        return i >= 0 && i < _input.Count ? _input[(int)i] : 0f;
    }

    private void Lay(long at)
    {
        long start = _frames * _hop;
        long end = start + _frame - _outputBase;
        if (end > _output.Length)
        {
            Array.Resize(ref _output, (int)end);
        }
        for (int i = 0; i < _frame; i++)
        {
            _output[start - _outputBase + i] += _window[i] * At(at + i);
        }
    }

    /// <summary>Drops input no frame can reach again and output already given.</summary>
    private void Trim()
    {
        long keepInput = Math.Min((long)Math.Round(_frames * _hop * _speed) - _search, _previous < 0 ? 0 : _previous + _hop) - 1;
        int dropIn = (int)Math.Clamp(keepInput - _inputBase, 0, _input.Count);
        if (dropIn > 4096)
        {
            _input.RemoveRange(0, dropIn);
            _inputBase += dropIn;
        }
        int dropOut = (int)Math.Clamp(_given - _outputBase, 0, _output.Length);
        if (dropOut > 4096)
        {
            _output = _output[dropOut..];
            _outputBase += dropOut;
        }
    }
}
