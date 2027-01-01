using Amql.Inference;

namespace Amql.Server;

// Restart points of kept conversations (GpuEngine.Restarts.cs): where a long prompt's state is saved on the way, and
// the prompts read on from there. A client that rewrites part of its history sends a prompt that agrees with the kept
// one for a long way but not up to a mark. The points are where such prompts were seen to part (30 hours of agent
// traffic, 2026-12-25: 4-8K and 20-28K tokens for most), then further apart, since each holds a recurrent state.
internal sealed partial class BatchScheduler
{
    /// <summary>The prompt positions at which a long prompt's state is kept (AMQL_RESTART_POINTS: a comma list, 0 for none).</summary>
    internal static int[] RestartAt =
        Environment.GetEnvironmentVariable("AMQL_RESTART_POINTS") is { Length: > 0 } list
            ? list.Split(',').Select(p => int.TryParse(p, out int at) ? at : 0).Where(at => at > 0).Order().ToArray()
            : [4096, 20480, 49152, 98304];

    /// <summary>A point closer than this to a prompt's end is left out: its marks stand there.</summary>
    internal static int RestartRoom = 2048;

    /// <summary>A point is used when it saves at least this many tokens over the best mark.</summary>
    internal static int RestartGain = 2048;

    /// <summary>Prompts read on from a restart point, and the tokens that saved.</summary>
    internal long Restarted, RestartedTokens;

    private bool Restarts(int length) => PrefixReuse && _engine.KeepsRestarts && RestartAt.Length > 0 && length > RestartAt[0] + RestartRoom;

    // The first point past `at` that a prompt of this length keeps; 0: none.
    private int NextRestart(GpuSequence seq, int at, int length) => Restarts(length) && seq.Images is null
        ? RestartAt.FirstOrDefault(p => p > at && p <= length - RestartRoom) : 0;

    /// <summary>The rows of the next slice, cut at the whole chunk that reaches a restart point inside it.</summary>
    private int ToRestart(GpuSequence seq, int at, int n, int length)
    {
        int point = NextRestart(seq, at, length), chunk = _engine.PromptChunkRows;
        return point > 0 ? Math.Min(n, (point - at + chunk - 1) / chunk * chunk) : n;
    }

    /// <summary>Saves the state once a slice that began at <paramref name="from"/> has reached a restart point. Without
    /// the memory for it nothing is saved: a point is never worth a conversation.</summary>
    private void KeepRestart(GpuSequence seq, int from, int length)
    {
        int point = NextRestart(seq, from, length);
        if (point == 0 || GpuEngine.ExpertHintOf(seq) is not null || seq.Position < point || seq.Position > length - RestartRoom ||
            (CudaShim.Enabled && Bounds.Short(GpuEngine.DeviceMemoryAvailable())))
        {
            return;
        }
        Device(() =>
        {
            try
            {
                _engine.KeepRestart(seq);
            }
            catch (InvalidOperationException e)
            {
                _engine.DropRestarts(seq);
                _log?.Invoke($"kv: no restart point at {seq.Position} tokens: {e.Message}");
            }
            return 0;
        });
    }

    /// <summary>Where a read shared with a peer stops to keep a point, or 0 to read on: the lower layers' state is the
    /// peer's until its last row, so a point can only be kept between two such reads. The second point alone is worth the
    /// break (most prompts that part from a kept one do so just past it).</summary>
    private int SplitStop(GpuSequence seq, int from, int to, int length) =>
        RestartAt.Length > 1 && NextRestart(seq, Math.Max(from, RestartAt[0]), length) is var point && point == RestartAt[1]
            ? SplitStopAt(from, to, point, _engine.PromptChunkRows, SplitFrom) : 0;

    /// <summary>The whole chunk of a read from <paramref name="from"/> that reaches the point, when the rows on both sides
    /// of it are enough to share (<see cref="SplitRows"/> of at least <paramref name="least"/>); else 0. Rows left over
    /// that are too few to share would be read by one server alone, which costs far more than the point saves.</summary>
    internal static int SplitStopAt(int from, int to, int point, int chunk, int least)
    {
        int stop = from + (point - from + chunk - 1) / chunk * chunk;
        least = Math.Max(least, 2 * chunk);
        return stop - from >= least && SplitRows(stop, to, chunk) >= least ? stop : 0;
    }

    /// <summary>The rows of a prompt a peer shares: whole chunks, never the last row, whose logits are made here.</summary>
    internal static int SplitRows(int from, int to, int chunk) => Math.Max(0, to - from - 1) / chunk * chunk;

    /// <summary>A copy of a kept sequence at its last restart point the prompt agrees up to, when that is far enough past
    /// <paramref name="mark"/>, where a mark would have it start. The kept one stays for its own conversation. Null: none,
    /// or no memory for a copy. Inside a device turn.</summary>
    private GpuSequence? RestartFor(int[] prompt, int mark, bool extended, DeviceLora? lora, int passes, ExpertLimit? limit)
    {
        if (!Restarts(prompt.Length))
        {
            return null;
        }
        (GpuSequence? Seq, int At) best = (null, mark + RestartGain - 1);
        foreach (var seq in _free)
        {
            if (seq.Extended != extended || seq.Passes != passes || !ReferenceEquals(GpuEngine.LoraOf(seq), lora) || GpuEngine.ExpertLimitOf(seq) != limit || !_held.TryGetValue(seq, out var held))
            {
                continue;
            }
            int agrees = Math.Min(held.AsSpan().CommonPrefixLength(prompt), prompt.Length - 1);
            foreach (int at in seq.RestartPoints)
            {
                if (at > best.At && at <= agrees)
                {
                    best = (seq, at);
                }
            }
        }
        if (best.Seq is not { } kept)
        {
            return null;
        }
        try
        {
            Wake(kept, 0);
            var own = _engine.ForkAt(kept, best.At, ExactFor(prompt));
            Restarted++;
            RestartedTokens += best.At - mark;
            _log?.Invoke($"kv: read on from a restart point at {best.At} tokens of a kept conversation (its marks gave {mark})");
            return own;
        }
        catch (Exception e) when (e is InvalidOperationException or InvalidDataException)
        {
            _log?.Invoke($"kv: could not start from a restart point at {best.At} tokens: {e.Message}");
            return null;
        }
    }

    /// <summary>Gives back the restart points of the least recently used kept sequence that has any; the bytes freed.</summary>
    private long ShedRestarts()
    {
        var seq = _free.Where(s => _engine.RestartBytes(s) > 0).OrderBy(s => _usedAt.GetValueOrDefault(s)).FirstOrDefault();
        return seq is null ? 0 : Device(() => _engine.DropRestarts(seq));
    }
}
