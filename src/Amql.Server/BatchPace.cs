using Amql.Inference;

namespace Amql.Server;

/// <summary>
/// Whether replies running together should draft, and which drafts are worth checking, from what steps have cost on
/// this device with this model. Both kinds of step give the same replies, so only speed is at stake, and which is
/// faster depends on the device and on how many run: a verify's extra rows cost little beside a lone reply's step and
/// much beside a full batch's. For each number of replies it keeps the time of a plain step, the time of a verify by
/// its rows, what a drafted step takes besides, and the tokens it brings; it tries the slower kind again now and then.
/// </summary>
internal sealed class BatchPace
{
    /// <summary>Steps of each kind timed before they are compared.</summary>
    internal const int Learn = 10;

    private const int TryAgain = 4;   // drafted steps in a trial of the slower kind
    private const double Fade = 0.95;

    /// <summary>How much faster drafted steps must be: their times leave out recording each new mix of rows, a
    /// few ms once for each of the dozen or so that a set of replies meets.</summary>
    internal const double Margin = 1.1;

    private sealed class Costs
    {
        public int PlainSeen, DraftedSeen, Trial, Wait, Since;
        public double Plain;                       // ms of a plain step
        public double W, R, V, RR, RV;             // verifies: weight, rows, ms and their products, fading
        public double Besides, Tokens, Step;       // of a drafted step: ms outside the verify; tokens and ms, fading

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

    /// <summary>Whether <paramref name="n"/> replies should ask the drafter for this step.</summary>
    public bool Draft(int n)
    {
        var c = _by[n];
        if (n >= GpuEngine.MaxBatch)
        {
            return false;   // no row left for a draft
        }
        if (c.DraftedSeen < Learn)
        {
            return true;
        }
        if (c.PlainSeen < Learn)
        {
            return false;
        }
        double plain = Margin * n / c.Plain, drafted = c.Tokens / c.Step;
        if (drafted > plain)
        {
            // Now and then a few plain steps, in case they have become the faster (their time moves with the context).
            c.Wait = 0;
            c.Since++;
            return c.Since % 512 >= TryAgain;
        }
        if (c.Trial > 0)
        {
            c.Trial--;
            return true;
        }
        c.Since++;
        if (c.Wait == 0)
        {
            c.Wait = 256;
            c.Since = 0;
        }
        if (c.Since < c.Wait)
        {
            return false;
        }
        c.Since = 0;
        c.Wait = Hopeless(n) ? 4096 : Math.Min(2 * c.Wait, 4096);
        c.Trial = TryAgain - 1;
        return true;
    }

    /// <summary>Other replies run now: how well the last ones' drafts held says little of these.</summary>
    public void Began(int n)
    {
        var c = _by[n];
        if (c.DraftedSeen < Learn || c.PlainSeen < Learn || c.Trial > 0)
        {
            return;
        }
        double plain = Margin * n / c.Plain, drafted = c.Tokens / c.Step;
        if (drafted <= plain && drafted > 0.85 * plain && !Hopeless(n))   // a close call that better drafts would turn
        {
            c.Trial = TryAgain;
            c.Wait = c.Since = 0;
        }
    }

    /// <summary>Whether plain steps would win though every draft of a full verify held.</summary>
    private bool Hopeless(int n) =>
        _by[n].Line(n) is { } line && GpuEngine.MaxBatch / (line.Base + line.Row * GpuEngine.MaxBatch + _by[n].Besides) < Margin * n / _by[n].Plain;

    /// <summary>The least chance of holding that pays for a draft's row in a pass of <paramref name="rows"/> rows before
    /// it: the tokens the row's time would give anyway.</summary>
    public float Floor(int n, int rows)
    {
        var c = _by[n];
        double rate = Math.Max(c.PlainSeen >= Learn ? n / c.Plain : 0, c.DraftedSeen >= Learn ? c.Tokens / c.Step : 0);
        return rate > 0 && c.Line(n) is { } line ? (float)Math.Clamp(rate * line.Row, 0.2, 0.95)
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
        c.Plain = c.PlainSeen++ == 0 ? ms : c.Plain + (ms - c.Plain) * (1 - Fade);
    }

    /// <summary>A drafted step brought <paramref name="tokens"/> tokens in <paramref name="ms"/>, of which its verify of
    /// <paramref name="rows"/> rows took <paramref name="verifyMs"/>. One that asked no drafter (<paramref name="asked"/>
    /// false: only copies were checked) says nothing of the drafter's worth.</summary>
    public void Drafted(int n, int rows, double verifyMs, double ms, int tokens, bool asked)
    {
        var c = _by[n];
        c.W = c.W * Fade + 1;
        c.R = c.R * Fade + rows;
        c.V = c.V * Fade + verifyMs;
        c.RR = c.RR * Fade + (double)rows * rows;
        c.RV = c.RV * Fade + rows * verifyMs;
        if (!asked)
        {
            return;
        }
        c.Besides = c.DraftedSeen++ == 0 ? ms - verifyMs : c.Besides + (ms - verifyMs - c.Besides) * (1 - Fade);
        c.Tokens = c.Tokens * Fade + tokens;
        c.Step = c.Step * Fade + ms;
    }
}
