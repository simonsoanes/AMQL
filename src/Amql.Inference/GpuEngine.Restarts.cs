namespace Amql.Inference;

public sealed partial class GpuEngine
{
    // Restart points: the recurrent state at a few places of a long prompt, beside the sequence's two marks. A client
    // that writes part of a conversation anew leaves a prompt that agrees with what is kept for tens of thousands of
    // tokens, but not up to a mark; without a state part way it is read from the start. A point costs the recurrent
    // state alone (the cache rows are the sequence's own) and is only ever copied from (ForkAt).

    /// <summary>Whether sequences here can keep restart points: not on looped or distributed models, nor with
    /// windowed layers, whose caches slide past the rows a point needs.</summary>
    public bool KeepsRestarts => _visits is null && _shard is null && _window == 0;

    /// <summary>Saves the sequence's state where it stands as a restart point; its marks are left as they are.
    /// Nothing is saved where <see cref="KeepsRestarts"/> is false or images moved the rotary positions.</summary>
    public void KeepRestart(GpuSequence seq)
    {
        Live(seq);
        if (!KeepsRestarts || seq.Position <= 0 || seq.RopeDelta != 0 || seq.Images is not null || seq.RestartPoints.Contains(seq.Position))
        {
            return;
        }
        var points = seq.Restarts ??= [];
        var slot = points.FirstOrDefault(p => p.At <= 0);
        if (slot is null)
        {
            points.Add(slot = new GpuSequence.EarlierMark());
        }
        seq.SwapMarks(slot);
        try
        {
            Mark(seq);
        }
        finally
        {
            seq.SwapMarks(slot);
        }
    }

    /// <summary>A copy of the sequence as it stood at one of its restart points, marked there. The sequence keeps its
    /// marks and points; it is to be rewound before it reads again (as after <see cref="Rewind"/> with keepLater).
    /// The rows before the point stay as they were written, exact or 4-bit, as when a sequence is rewound;
    /// <paramref name="exactRows"/> says how many first rows are to be exact only where that goes past it.</summary>
    public GpuSequence ForkAt(GpuSequence seq, int at, int? exactRows = null)
    {
        Live(seq);
        var slot = seq.Restarts?.FirstOrDefault(p => p.At == at && at > 0);
        if (slot is null || seq.RopeDelta != 0)
        {
            throw new InvalidOperationException($"the sequence has no restart point at {at}");
        }
        seq.SwapMarks(slot);
        GpuSequence copy;
        try
        {
            Rewind(seq, keepLater: true);
            copy = Fork(seq, exactRows is null ? null : seq.ExactRows < at ? seq.ExactRows : Math.Max(at, exactRows.Value));
        }
        finally
        {
            seq.SwapMarks(slot);
        }
        try
        {
            Mark(copy);
            KeepRestart(copy);   // its mark moves on with the conversation
            return copy;
        }
        catch
        {
            Release(copy);
            throw;
        }
    }

    /// <summary>Gives back the memory of a sequence's restart points; the bytes freed.</summary>
    public long DropRestarts(GpuSequence seq)
    {
        if (seq.Restarts is not { Count: > 0 } points)
        {
            return 0;
        }
        long bytes = RestartBytes(seq);
        Check(Native.amqe_sync(_engine), "restart points");
        foreach (var ptr in points.SelectMany(p => p.Buffers()).Where(p => p != IntPtr.Zero))
        {
            Free(ptr);
        }
        seq.Restarts = null;
        return bytes;
    }

    /// <summary>Device memory a sequence's restart points hold.</summary>
    public long RestartBytes(GpuSequence seq)
    {
        long bytes = 0;
        foreach (var point in seq.Restarts ?? [])
        {
            for (int i = 0; i < _layers.Length; i++)
            {
                if (point.State?[i] is { } s && s != IntPtr.Zero)
                {
                    bytes += _layers[i].StateBytes + _layers[i].ConvHistoryBytes;
                }
            }
        }
        return bytes;
    }

    // The points past where the sequence now stands: the rows read next are not theirs.
    private static void ForgetRestartsPast(GpuSequence seq, int position)
    {
        foreach (var point in seq.Restarts ?? [])
        {
            if (point.At > position)
            {
                point.Forget();
            }
        }
    }
}
