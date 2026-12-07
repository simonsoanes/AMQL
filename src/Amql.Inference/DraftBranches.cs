namespace Amql.Inference;

/// <summary>
/// A reply's draft branches: besides its first draft (run on the reply's own sequence, the lead)
/// it may verify one or two others in the same pass, each on a twin of the lead (a
/// <see cref="GpuEngine.Fork"/> made once, kept for the reply, and brought back level with the
/// lead by <see cref="GpuEngine.Follow"/> before it runs again). Every branch begins with the token
/// the reply chose; the reply then reads the rows of whichever branch still agrees with what it
/// chooses (<see cref="Walk"/>), so it takes the longest prefix any branch drafted right, and its
/// tokens are exactly those of plain decode (each row read is the row a step there gives).
/// The lead stays the reply's sequence (with its mark for prefix reuse): when a twin's branch
/// held, the lead follows the twin.
/// </summary>
public sealed class DraftBranches
{
    /// <summary>The most branches a reply verifies at once.</summary>
    public const int HardCap = 3;

    private readonly List<GpuSequence> _twins = new();
    private readonly List<int> _agree = new();   // per twin: positions it shares with the lead

    /// <summary>Twins made so far.</summary>
    public int Count => _twins.Count;

    public GpuSequence this[int i] => _twins[i];

    /// <summary>Makes twins until there are <paramref name="count"/>, while the device keeps
    /// <paramref name="reserve"/> bytes free beyond each; false when it cannot.</summary>
    public bool Ensure(GpuEngine engine, GpuSequence lead, int count, long reserve)
    {
        while (_twins.Count < count)
        {
            if (!engine.CanFollow || lead.VerifyRows != 0)
            {
                return false;
            }
            if (CudaShim.Enabled && GpuEngine.DeviceMemory().Free - engine.DeviceBytes(lead) < reserve)
            {
                return false;
            }
            var twin = engine.Fork(lead);
            _twins.Add(twin);
            _agree.Add(twin.Position);
        }
        return true;
    }

    /// <summary>Brings the first <paramref name="count"/> twins level with the lead.</summary>
    public void Ready(GpuEngine engine, GpuSequence lead, int count)
    {
        for (int i = 0; i < count; i++)
        {
            if (_agree[i] != lead.Position || _twins[i].Position != lead.Position || _twins[i].VerifyRows != 0)
            {
                engine.Follow(_twins[i], lead, _agree[i]);
            }
            _agree[i] = lead.Position;
        }
    }

    /// <summary>
    /// After a verify in which the lead and the first <paramref name="used"/> twins ran their
    /// branches from <paramref name="from"/>: the winning branch keeps its first
    /// <paramref name="kept"/> rows, and when it was a twin's the lead follows it. Twins that did
    /// not win agree with the lead up to <paramref name="from"/> only (their rows after are
    /// their own); they are brought level before they run again.
    /// </summary>
    public void Settle(GpuEngine engine, GpuSequence lead, int used, int winner, int kept, int from)
    {
        if (winner == 0)
        {
            engine.Accept(lead, kept);
            for (int i = 0; i < used; i++)
            {
                _agree[i] = from;
            }
            return;
        }
        var won = _twins[winner - 1];
        engine.Accept(won, kept);
        engine.Follow(lead, won, from);
        for (int i = 0; i < used; i++)
        {
            _agree[i] = i == winner - 1 ? won.Position : from;
        }
    }

    /// <summary>Lets every twin go.</summary>
    public void Release(GpuEngine engine)
    {
        foreach (var twin in _twins)
        {
            engine.Release(twin);
        }
        _twins.Clear();
        _agree.Clear();
    }

    /// <summary>Where a walk over branches ended.</summary>
    /// <param name="Kept">Rows read (and kept) from the winning branch: the chosen token and the drafts that held.</param>
    /// <param name="Winner">The branch they were read from (0 the lead).</param>
    /// <param name="Pending">The reply's first choice that no branch drafted, to run next; null when the reply ended.</param>
    public readonly record struct Walked(int Kept, int Winner, int? Pending);

    /// <summary>
    /// The reply reads branch rows in order: <paramref name="read"/>(r) feeds it the logits of
    /// row r of the verify and returns what it chooses next (null when it is over; Stop to end the
    /// walk there with that choice still to run). <paramref name="branches"/>[b] are branch b's
    /// tokens, all beginning with the chosen token, at rows <paramref name="at"/>[b] onwards. Each
    /// row read is one the branches still in play share, so it is the row plain decode gives.
    /// </summary>
    public static Walked Walk(IReadOnlyList<int[]> branches, IReadOnlyList<int> at, Func<int, (int? Choice, bool Stop)> read)
    {
        var live = Enumerable.Range(0, branches.Count).ToList();
        int depth = 0;
        while (true)
        {
            int b = live[0];
            var (choice, stop) = read(at[b] + depth);
            depth++;
            if (choice is not { } c)
            {
                return new Walked(depth, b, null);
            }
            if (stop)
            {
                return new Walked(depth, b, c);
            }
            var next = live.Where(x => depth < branches[x].Length && branches[x][depth] == c).ToList();
            if (next.Count == 0)
            {
                return new Walked(depth, b, c);
            }
            live = next;
        }
    }

    /// <summary>Rows of <paramref name="branch"/> that agree with the first <paramref name="kept"/>
    /// rows of <paramref name="winner"/> (at least the shared first token).</summary>
    public static int Agreeing(int[] branch, int[] winner, int kept)
    {
        int k = 1;
        while (k < kept && k < branch.Length && branch[k] == winner[k])
        {
            k++;
        }
        return k;
    }
}

/// <summary>
/// Whether draft branches pay: over a window of branched steps, the tokens the extra branches
/// won (beyond what the first draft alone would have kept) per extra verify row they cost. Below
/// <paramref name="minGainPerRow"/> branching stops for a while (64 chances, doubling each time
/// it fails again, up to 4096), then tries again; under load the caller gives branches only the
/// rows no reply's own draft wanted.
/// </summary>
public sealed class BranchGate(double minGainPerRow, int window = 32)
{
    private const int FirstPause = 64, LongestPause = 4096;
    private int _steps, _rows, _gained, _pause = FirstPause, _off;

    public double MinGainPerRow { get; } = minGainPerRow;

    /// <summary>Branched steps, extra rows and tokens they won, since the start (for the log and tests).</summary>
    public (long Steps, long Rows, long Gained, long Pauses) Totals => (_totalSteps, _totalRows, _totalGained, _pauses);
    private long _totalSteps, _totalRows, _totalGained, _pauses;

    /// <summary>Whether to branch at this chance (a chance passed up while paused counts down the pause).</summary>
    public bool Open()
    {
        if (_off > 0)
        {
            _off--;
            return false;
        }
        return true;
    }

    /// <summary>A branched step: <paramref name="rows"/> extra rows verified, <paramref name="gained"/>
    /// tokens kept beyond what the first branch alone held.</summary>
    public void Saw(int rows, int gained)
    {
        _steps++;
        _rows += rows;
        _gained += gained;
        _totalSteps++;
        _totalRows += rows;
        _totalGained += gained;
        if (_steps < window)
        {
            return;
        }
        if (_gained < MinGainPerRow * _rows)
        {
            _off = _pause;
            _pause = Math.Min(LongestPause, _pause * 2);
            _pauses++;
        }
        else
        {
            _pause = FirstPause;
        }
        _steps = _rows = _gained = 0;
    }
}
