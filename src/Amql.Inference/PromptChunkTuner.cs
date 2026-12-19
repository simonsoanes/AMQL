namespace Amql.Inference;

/// <summary>Try progressively smaller chunks on real server slices. Only descend
/// after a clear win. Compare adjacent samples in alternating order so growing
/// attention costs do not always favour the same shape.</summary>
internal sealed class PromptChunkTuner
{
    private readonly int _capacity;
    private readonly int _slice;
    private readonly int _minimum;
    private readonly double[] _ratios = new double[4];
    private int _best, _candidate, _trial;
    private long _first;
    private bool _done;

    internal PromptChunkTuner(int capacity)
    {
        _capacity = _best = capacity;
        _slice = (4096 + capacity - 1) / capacity * capacity;
        _minimum = capacity == 512 ? 128 : 512;
        _candidate = Next(capacity);
        _done = _candidate < _minimum;
    }

    private static int Next(int rows) => (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)rows) / 2;

    // ABBA twice. The first pair warms up both shapes.
    internal int Rows => !_done && _trial % 4 is 1 or 2 ? _candidate : _best;
    internal int Choose(int tokens, bool head) => _done || Sampling(tokens, head) ? Rows : _capacity;
    internal bool Sampling(int tokens, bool head) => !_done && tokens == _slice && !head;

    internal void Observe(long ticks)
    {
        if (_done || ticks <= 0) return;
        if (_trial % 2 == 0)
        {
            _first = ticks;
            _trial++;
            return;
        }
        int pair = _trial++ / 2;
        _ratios[pair] = pair % 2 == 0 ? (double)ticks / _first : (double)_first / ticks;
        // Stop paying for obviously slower shapes after two losses, one in each order.
        if (pair == 1 && _ratios[0] > 1.10 && _ratios[1] > 1.10)
        {
            Finish();
        }
        else if (pair == 3)
        {
            Array.Sort(_ratios, 1, 3);
            if (_ratios[2] <= 0.95)
            {
                _best = _candidate;
                _candidate = Next(_best);
                _trial = 0;
                if (_candidate >= _minimum) return;
            }
            Finish();
        }
    }

    private void Finish()
    {
        _done = true;
        Console.Error.WriteLine($"AMQL prompt autotune chose {_best} rows (capacity {_capacity})");
    }
}
