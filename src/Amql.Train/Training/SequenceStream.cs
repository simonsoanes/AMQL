namespace Amql.Train;

/// <summary>
/// Training sequences that arrive while a run trains (<see cref="Trainer"/>'s stream constructor): addressed by
/// position from 0 in the order they arrived, each position always the same sequence, the total known once the source
/// is exhausted. <c>amql-cli train --classify</c> is one: rows of plain data sorted by a classifier as the run goes.
/// </summary>
public interface ISequenceStream
{
    /// <summary>Sequences that can be read now (positions 0 to <c>Available - 1</c>). Never falls.</summary>
    long Available { get; }

    /// <summary>Every sequence there will be, once the source is exhausted; null until then.</summary>
    long? Total { get; }

    /// <summary>Why no more sequences will come although the source is not exhausted (the classifier stopped); null
    /// while they may.</summary>
    string? Stopped { get; }

    /// <summary>
    /// Training needs every position before <paramref name="end"/>: the source may run ahead of it by its own bound.
    /// Waits at most <paramref name="timeout"/> for them, the total or a stop; true when they can be read or the total
    /// is known (every position there will be can then be read).
    /// </summary>
    bool WaitFor(long end, TimeSpan timeout);

    /// <summary>The sequence at a position below <see cref="Available"/>.</summary>
    TrainSequence Read(long position);
}

/// <summary>A stream's sequences as the list <see cref="Trainer.BatchOf"/> reads: index <c>i</c> is position <c>i</c>.
/// <see cref="Count"/> is what can be read now.</summary>
internal sealed class StreamSequences(ISequenceStream stream) : IReadOnlyList<TrainSequence>
{
    public ISequenceStream Stream { get; } = stream;

    public TrainSequence this[int index] => Stream.Read(index);

    public int Count => (int)Math.Min(int.MaxValue, Stream.Available);

    public IEnumerator<TrainSequence> GetEnumerator()
    {
        for (int i = 0; i < Count; i++)
        {
            yield return this[i];
        }
    }

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}
