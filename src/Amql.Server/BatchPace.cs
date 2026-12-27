using Amql.Inference;

namespace Amql.Server;

/// <summary>
/// Which of the replies running together should draft, and which drafts are worth checking, from what steps have cost
/// on this device with this model and how each reply's own drafts have held. Both kinds of step give the same replies,
/// so only speed is at stake, and which is faster depends on the device, on how many run and on what they write: code
/// drafts well, prose does not. For each number of replies it keeps the time of a plain step, of a verify by its rows,
/// and of what a drafted step takes besides; for each reply (<see cref="Reply"/>), what asking the drafter brings.
/// </summary>
internal sealed class BatchPace
{
    /// <summary>Steps of each kind timed before they are compared.</summary>
    internal const int Learn = 10;

    /// <summary>Drafted steps a reply is judged on.</summary>
    internal const int Trial = 4;

    /// <summary>How much faster drafted steps must be: their times leave out recording each new mix of rows, a
    /// few ms once for each of the dozen or so that a set of replies meets.</summary>
    internal const double Margin = 1.08;

    private const double Fade = 0.98;      // of the costs, which are the device's: they move slowly, with the context
    private const double ReplyFade = 0.9;  // of what a reply's drafts bring, which moves with what it writes

    /// <summary>What drafting has brought one reply while others ran beside it.</summary>
    internal sealed class Reply
    {
        internal int Asked, Wait = FirstWait, Since;
        internal double Weight, Kept, Rows, Hoped;

        private const int FirstWait = 128, LongestWait = 2048;

        /// <summary>Drafts kept, and rows checked, a step that asked.</summary>
        internal (double Kept, double Rows) Usual => Weight > 0 ? (Kept / Weight, Rows / Weight) : (0, 0);

        /// <summary>What a draft's chance is to be multiplied by: how often this reply's have held over how often the
        /// drafter said they would.</summary>
        public float Trust => (float)Math.Clamp((Kept + 1) / (Hoped + 1), 0.3, 1.2);

        /// <summary>The drafter was asked: <paramref name="rows"/> of its drafts were checked, <paramref name="hoped"/>
        /// should have held by its own chances, and <paramref name="kept"/> did.</summary>
        public void Drafted(int rows, double hoped, int kept)
        {
            Asked++;
            Weight = Weight * ReplyFade + 1;
            Rows = Rows * ReplyFade + rows;
            Hoped = Hoped * ReplyFade + hoped;
            Kept = Kept * ReplyFade + kept;
        }

        /// <summary>Passed over for a step: true when it is time to try it again.</summary>
        internal bool Again()
        {
            if (++Since < Wait)
            {
                return false;
            }
            Since = 0;
            Wait = Math.Min(2 * Wait, LongestWait);
            Asked = Trial - 2;   // two steps more, and what was known half forgotten
            Weight /= 2;
            Rows /= 2;
            Hoped /= 2;
            Kept /= 2;
            return true;
        }

        internal void Pays()
        {
            Since = 0;
            Wait = FirstWait;
        }
    }

    private sealed class Costs
    {
        public int PlainSeen, DraftedSeen, Steps;
        public double Plain;                 // ms of a plain step
        public double W, R, V, RR, RV;       // verifies: weight, rows, ms and their products, fading
        public double Besides;               // ms of a drafted step outside its verify

        /// <summary>A verify's ms without rows and for each, or null until enough were seen. When they were all of one
        /// size, a plain step of the <paramref name="n"/> replies stands for a verify without drafts.</summary>
        public (double Base, double Row)? Line(int n)
        {
            if (W < 4)
            {
                return null;
            }
            double r = R / W, v = V / W, spread = RR / W - r * r;
            if (spread < 0.05 && (PlainSeen < Learn || r < n + 0.5))
            {
                return null;
            }
            double row = spread < 0.05 ? (v - Plain) / (r - n) : (RV / W - r * v) / spread;
            row = Math.Clamp(row, 0, v / r);   // never more a row than the average row's
            return (v - row * r, row);
        }
    }

    private readonly Costs[] _by = Enumerable.Range(0, GpuEngine.MaxBatch + 1).Select(_ => new Costs()).ToArray();

    /// <summary>Which of the <paramref name="replies"/> to ask the drafter for this step: those whose drafts together
    /// make the step faster than a plain one. None: a plain step is.</summary>
    public bool[] Ask(IReadOnlyList<Reply> replies)
    {
        int n = replies.Count;
        var ask = new bool[n];
        var c = _by[n];
        if (n >= GpuEngine.MaxBatch)
        {
            return ask;   // no row left for a draft
        }
        if (c.DraftedSeen < Learn)
        {
            // A rejected proposal can fall back to a plain step without ever
            // timing a verify. Do not keep paying for it throughout warm-up.
            for (int i = 0; i < n; i++)
            {
                var reply = replies[i];
                ask[i] = reply.Asked < Trial || reply.Kept > 0 || reply.Again();
            }
            return ask;
        }
        if (c.PlainSeen < Learn || c.Line(n) is not { } line)
        {
            return ask;
        }
        double plain = Margin * n / c.Plain;
        // Not even if every draft of a full verify held.
        if (GpuEngine.MaxBatch / (line.Base + line.Row * GpuEngine.MaxBatch + c.Besides) < plain)
        {
            return ask;
        }
        // Now and then a few plain steps, in case they have become the faster (their time moves with the context).
        if (++c.Steps % 512 < 3)
        {
            return ask;
        }
        // The best first: each goes in while it brings more than its rows take.
        double tokens = n, ms = line.Base + line.Row * n + c.Besides, best = 0;
        int taken = 0, counted = 0;
        var order = Enumerable.Range(0, n).Where(i => replies[i].Asked >= Trial).OrderByDescending(i => replies[i].Usual.Kept).ToList();
        foreach (int i in order)
        {
            var (kept, rows) = replies[i].Usual;
            tokens += kept;
            ms += line.Row * rows;
            counted++;
            if (kept > 0 && tokens / ms > best)
            {
                (best, taken) = (tokens / ms, counted);
            }
        }
        bool pays = best > plain;
        for (int k = 0; k < order.Count; k++)
        {
            var reply = replies[order[k]];
            if (pays && k < taken)
            {
                ask[order[k]] = true;
                reply.Pays();
            }
            else
            {
                ask[order[k]] = reply.Again();
            }
        }
        for (int i = 0; i < n; i++)
        {
            ask[i] |= replies[i].Asked < Trial;   // nothing known of it yet
        }
        return ask;
    }

    /// <summary>The least chance of holding that pays for a draft's row in a pass of <paramref name="rows"/> rows before
    /// it: the tokens the row's time would give anyway.</summary>
    public float Floor(int n, int rows)
    {
        var c = _by[n];
        return c.PlainSeen >= Learn && c.Line(n) is { } line ? (float)Math.Clamp(n / c.Plain * line.Row, 0.2, 0.95)
            : rows <= DraftPace.CheapRows ? DraftPace.WholeFloor : DraftPace.WholeFloorPast;
    }

    /// <summary>Whether a verify of <paramref name="rows"/> rows that should bring <paramref name="tokens"/> tokens is
    /// better than a plain step, the drafts being made already. True until the costs are known.</summary>
    public bool Pays(int n, int rows, double tokens)
    {
        var c = _by[n];
        return c.PlainSeen < Learn || c.Line(n) is not { } line || tokens / (line.Base + line.Row * rows) >= n / c.Plain;
    }

    /// <summary>A plain step of <paramref name="n"/> replies took <paramref name="ms"/>.</summary>
    public void Plain(int n, double ms)
    {
        var c = _by[n];
        c.Plain = c.PlainSeen++ == 0 ? ms : c.Plain + (ms - c.Plain) * (1 - (c.PlainSeen < 50 ? 0.9 : Fade));
    }

    /// <summary>A drafted step took <paramref name="ms"/>, of which its verify of <paramref name="rows"/> rows took
    /// <paramref name="verifyMs"/>. One that asked no drafter (<paramref name="asked"/> false: only copies were
    /// checked) says nothing of what drafting takes besides.</summary>
    public void Drafted(int n, int rows, double verifyMs, double ms, bool asked)
    {
        var c = _by[n];
        c.W = c.W * Fade + 1;
        c.R = c.R * Fade + rows;
        c.V = c.V * Fade + verifyMs;
        c.RR = c.RR * Fade + (double)rows * rows;
        c.RV = c.RV * Fade + rows * verifyMs;
        if (asked)
        {
            c.Besides = c.DraftedSeen++ == 0 ? ms - verifyMs : c.Besides + (ms - verifyMs - c.Besides) * (1 - (c.DraftedSeen < 50 ? 0.9 : Fade));
        }
    }

    private int _firstPlain, _firstDrafted;
    private double _firstPlainMs, _firstDraftedMs;

    /// <summary>A step whose pass was run for the first time (and recorded), which costs more: for the log.</summary>
    public void First(bool drafted, double ms)
    {
        if (drafted)
        {
            _firstDrafted++;
            _firstDraftedMs += ms;
        }
        else
        {
            _firstPlain++;
            _firstPlainMs += ms;
        }
    }

    /// <summary>What steps of <paramref name="n"/> replies cost, for a log; null until both kinds are known.</summary>
    public string? Describe(int n) => _by[n] is { PlainSeen: >= Learn, DraftedSeen: >= Learn } c && c.Line(n) is { } line
        ? FormattableString.Invariant($"{n} together: plain {c.Plain:F1} ms; drafted {c.Besides:F1} + {line.Base:F1} + {line.Row:F1} a row; {c.PlainSeen} plain, {c.DraftedSeen} drafted; first runs {_firstPlain} plain at {_firstPlainMs / Math.Max(1, _firstPlain):F0} ms, {_firstDrafted} drafted at {_firstDraftedMs / Math.Max(1, _firstDrafted):F0} ms")
        : null;
}
