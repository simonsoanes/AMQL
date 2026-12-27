namespace Amql.Inference;

/// <summary>
/// Sequences kept between uses. A new sequence allocates two buffers for every layer and frees them when it is
/// released, and a device free waits for all the device's work, other models' included: for a prompt of a few
/// hundred tokens that costs as much as reading it. A kept one only has its position and recurrent state set back.
/// Used by one thread at a time, as the engine is; the engine frees what is kept when it is disposed.
/// </summary>
public sealed class SequencePool
{
    /// <summary>A sequence whose cache grew past this is released rather than kept, so one long prompt does not hold memory.</summary>
    public const int KeptRows = 8192;

    private readonly GpuEngine _engine;
    private readonly int _most;
    private readonly Stack<GpuSequence> _kept = new();

    public SequencePool(GpuEngine engine, int most = GpuEngine.MaxBatch + 1)
    {
        _engine = engine;
        _most = most;
    }

    /// <summary>How many sequences wait to be used again.</summary>
    public int Kept => _kept.Count;

    /// <summary>A sequence at position 0.</summary>
    public GpuSequence Take()
    {
        if (!_kept.TryPop(out var seq))
        {
            return _engine.NewSequence();
        }
        try
        {
            _engine.Reset(seq);
            return seq;
        }
        catch
        {
            _engine.Release(seq);
            throw;
        }
    }

    /// <summary>A sequence that stands where <paramref name="source"/> does, as <see cref="GpuEngine.Fork"/> makes one.</summary>
    public GpuSequence Fork(GpuSequence source) => _engine.Fork(source, into: Take());

    /// <summary>Gives back a sequence whose work ended well. One whose pass failed is released by its user instead.</summary>
    public void Give(GpuSequence seq)
    {
        if (_kept.Count < _most && seq.KvCapacity <= KeptRows)
        {
            _kept.Push(seq);
        }
        else
        {
            _engine.Release(seq);
        }
    }
}
