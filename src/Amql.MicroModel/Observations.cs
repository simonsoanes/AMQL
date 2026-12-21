namespace Amql.MicroModel;

// Ported from Ariadne.MicroModel (Claude-ResponsiveMicroAI.md §9: everything observes, the server trains).

/// <summary>What happened at one prediction: the raw material of the improvement loop.</summary>
public sealed class MicroModelObservation
{
    public string ModelKey { get; init; } = string.Empty;
    public int Version { get; init; }
    public long ObservationId { get; init; }

    /// <summary>The features, in the schema's order.</summary>
    public ReadOnlyMemory<float> Features { get; init; } = ReadOnlyMemory<float>.Empty;

    /// <summary>What the model said.</summary>
    public MicroModelPrediction Result { get; init; }

    /// <summary>The correct output when known (a teacher's label, a demonstration, a correction); empty otherwise.</summary>
    public ReadOnlyMemory<float> Label { get; init; } = ReadOnlyMemory<float>.Empty;

    /// <summary>Outcome credit when known (a reward); NaN otherwise.</summary>
    public float Reward { get; init; } = float.NaN;

    /// <summary>Ticks for the whole observe → predict → record cycle.</summary>
    public long ElapsedTicks { get; init; }

    /// <summary>BinaryGate: whether the model fired.</summary>
    public bool Fired => Result.Fired;
}

/// <summary>
/// Bounded, thread-safe sliding window of observations. When full the oldest is dropped: the hot path
/// never blocks on I/O and memory never grows without bound, however far the recorder falls behind.
/// </summary>
public sealed class BoundedObservationBuffer
{
    private readonly MicroModelObservation?[] _slots;
    private readonly object _gate = new();
    private int _head;
    private int _count;
    private long _totalAdded;
    private long _totalDropped;

    public BoundedObservationBuffer(int capacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        _slots = new MicroModelObservation[capacity];
    }

    public int Capacity => _slots.Length;

    public int Count
    {
        get { lock (_gate) return _count; }
    }

    /// <summary>Observations accepted since construction (including ones later dropped).</summary>
    public long TotalAdded
    {
        get { lock (_gate) return _totalAdded; }
    }

    /// <summary>Observations evicted by overflow, oldest first.</summary>
    public long TotalDropped
    {
        get { lock (_gate) return _totalDropped; }
    }

    public void Add(MicroModelObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        lock (_gate)
        {
            if (_count == _slots.Length)
            {
                _head = (_head + 1) % _slots.Length;
                _count--;
                _totalDropped++;
            }
            _slots[(_head + _count) % _slots.Length] = observation;
            _count++;
            _totalAdded++;
        }
    }

    /// <summary>Moves every buffered observation to <paramref name="sink"/> in FIFO order and empties the buffer.</summary>
    public int Drain(IList<MicroModelObservation> sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        lock (_gate)
        {
            int n = _count;
            for (int i = 0; i < n; i++)
            {
                sink.Add(_slots[_head]!);
                _slots[_head] = null;
                _head = (_head + 1) % _slots.Length;
            }
            _count = 0;
            return n;
        }
    }
}
