namespace Amql.Server;

/// <summary>
/// How the device's time is divided between a long prompt being read and the replies already running, which go on
/// between two of its slices (docs/server.md, "Concurrency"). The replies are owed a share of the time: each slice
/// read while they wait adds to what they are owed, each of their turns takes from it, and a turn lasts until they
/// have had it. The slices are cut to about <see cref="SliceSeconds"/> at the rate the last one was read, so a reply
/// does not stand still for the seconds a whole slice takes on a slow device. The prompt keeps the rest of the time:
/// with replies running throughout, it takes at most 1 / (1 - share) as long as alone, and the turns past
/// <see cref="LeastTurn"/>.
/// </summary>
internal sealed class ReplyShare
{
    /// <summary>The share when none is set: a reply beside a long prompt is written half as fast as alone.</summary>
    internal const double Usual = 0.5;

    /// <summary>The most that can be asked for: the prompt always has a tenth of the time.</summary>
    internal const double Most = 0.9;

    /// <summary>The replies' turn is never shorter: what it was before there was a share (0 asks for only that).</summary>
    internal static readonly TimeSpan LeastTurn = TimeSpan.FromMilliseconds(250);

    /// <summary>Nor longer, whatever one slice took: the prompt's reading, and what waits to come in beside it, go on.</summary>
    internal static readonly TimeSpan MostTurn = TimeSpan.FromSeconds(5);

    /// <summary>How long a slice read beside running replies should take.</summary>
    internal const double SliceSeconds = 0.5;

    /// <summary>A slice is never fewer rows than this (or a chunk, if shorter): below it a prompt's passes are too small
    /// to be read at their best rate.</summary>
    internal const int LeastRows = 1024;

    private double _share;
    private TimeSpan _owed;

    /// <summary>The time read beside running replies, and the time of their turns, since the start (for tests and logs).</summary>
    internal TimeSpan ReadBeside { get; private set; }
    internal TimeSpan Turns { get; private set; }

    public ReplyShare(double share = Usual) => Share = share;

    /// <summary>The share of the time the running replies keep; 0 for turns of <see cref="LeastTurn"/> after whole
    /// slices, as it was. It may change while a prompt is read.</summary>
    public double Share
    {
        get => _share;
        set => _share = double.IsNaN(value) ? Usual : Math.Clamp(value, 0, Most);
    }

    /// <summary>Part of a prompt was read in <paramref name="took"/> while replies waited (<paramref name="replies"/>
    /// of them; with none nothing is owed, and what was is forgotten).</summary>
    public void Read(TimeSpan took, int replies)
    {
        if (replies <= 0)
        {
            _owed = TimeSpan.Zero;
            return;
        }
        if (took <= TimeSpan.Zero)
        {
            return;
        }
        ReadBeside += took;
        if (_share > 0)
        {
            var owed = _owed + took * (_share / (1 - _share));
            _owed = owed < MostTurn ? owed : MostTurn;
        }
    }

    /// <summary>The running replies generated for <paramref name="took"/>.</summary>
    public void Replied(TimeSpan took)
    {
        if (took <= TimeSpan.Zero)
        {
            return;
        }
        Turns += took;
        _owed = _owed > took ? _owed - took : TimeSpan.Zero;
    }

    /// <summary>How long the running replies go on now, before the next slice.</summary>
    public TimeSpan Turn => _owed > LeastTurn ? _owed : LeastTurn;

    /// <summary>The rows of the next slice: <paramref name="whole"/> with no reply running, no share or no rate known
    /// yet; otherwise what is read in <see cref="SliceSeconds"/> at <paramref name="rowsPerSecond"/>, in whole chunks
    /// where a chunk is short enough and in steps of <see cref="LeastRows"/> where it is not. A small share has longer
    /// slices: each must earn the least turn, or the replies would have more than their share and the prompt less.</summary>
    public int Slice(int whole, int chunk, double rowsPerSecond, int replies)
    {
        if (_share <= 0 || replies <= 0 || rowsPerSecond <= 0 || whole <= 0)
        {
            return whole;
        }
        int step = Math.Max(1, Math.Min(chunk, LeastRows));
        double rows = rowsPerSecond * SliceSeconds, earning = rowsPerSecond * LeastTurn.TotalSeconds * (1 - _share) / _share;
        if (rows >= whole || earning >= whole)
        {
            return whole;
        }
        int steps = Math.Max(1, Math.Max((int)(rows / step), (int)Math.Ceiling(earning / step)));
        return Math.Min(whole, steps * step);
    }
}
