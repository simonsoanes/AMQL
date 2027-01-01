using Amql.Vindex3;

namespace Amql.Inference;

// ── expert limits: how many experts a sequence's tokens run (docs/expert-limits.md) ──
//
// Each sequence has its own, so requests with different limits share a batch. The rows of a pass that run the same one are
// a run: routed, computed and joined by themselves, with the picks they ask for and no more, so a row's result is the same
// whatever runs beside it. A run that picks more than the model's own count goes through in pieces of rows that fit the
// pairs the buffers were made for, so every expert of a layer can be asked for without more memory. With no limit on any
// sequence a pass is the one run it always was.

public sealed partial class GpuEngine
{
    /// <summary>The (row, expert) pairs the routed layers' buffers hold.</summary>
    private long _pairRoom;

    // The most pairs one launch takes: a pair is a block of the grid's second dimension on the paths of few rows.
    private const int MostPairs = 65535;

    private readonly record struct ExpertRun(int Start, int Rows, int Picks, float Cover);

    private readonly List<ExpertRun> _expertRuns = new();

    /// <summary>Why this engine takes no expert limits, or null when it does.</summary>
    public string? ExpertLimitRefusal =>
        _visits is not null ? "a model run by visit routes inside its experts' kernel"
        : _shard is not null ? "a distributed model takes no expert limits yet"
        : !_layers.Any(l => l.Moe is not null) ? "the model has no routed experts"
        : null;

    /// <summary>What a limit comes to on this model: null when it is what the model does anyway, and the same value for two
    /// that say the same (a count past the experts is all of them). Reads only what is fixed once the model is loaded.</summary>
    public ExpertLimit? LimitOf(ExpertLimit? asked)
    {
        if (asked is null)
        {
            return null;
        }
        if (ExpertLimit.Refusal(asked.Count, asked.Coverage) is { } why)
        {
            throw new ArgumentException(why, nameof(asked));
        }
        if (asked.Count == 0 && asked.Coverage is 0 or 1)
        {
            return null;
        }
        if (ExpertLimitRefusal is { } refusal)
        {
            throw new InvalidOperationException($"no expert limit: {refusal}");
        }
        var routed = _layers.Where(l => l.Moe is not null).Select(l => l.Moe!.Op).ToList();
        int count = routed.All(o => asked.Picks(o.TopK, o.NumExperts) == o.TopK) ? 0
            : routed.All(o => asked.Picks(o.TopK, o.NumExperts) == o.NumExperts) ? ExpertLimit.All
            : asked.Count;
        float coverage = asked.Coverage is > 0 and < 1 ? asked.Coverage : 0;
        return count == 0 && coverage == 0 ? null : new ExpertLimit(count, coverage);
    }

    /// <summary>The limit <paramref name="seq"/> runs from its next pass on, or null for the model's own count. What the
    /// sequence already holds was computed with the one it ran then.</summary>
    public void SetExpertLimit(GpuSequence seq, ExpertLimit? limit)
    {
        limit = LimitOf(limit);
        if (seq.ExpertLimit != limit)
        {
            seq.ExpertLimit = limit;
            _graphReady = false;   // how many experts each row runs is part of a captured pass
        }
    }

    /// <summary>The limit the sequence runs, or null.</summary>
    public static ExpertLimit? ExpertLimitOf(GpuSequence seq) => seq.ExpertLimit;

    /// <summary>A pass's rows by the experts they run, in pieces the buffers hold: one of every row when no sequence has a limit.</summary>
    private List<ExpertRun> ExpertRuns(RoutedFfnOp op, int rows, bool whole)
    {
        _expertRuns.Clear();
        void Add(int start, int n, ExpertLimit? limit)
        {
            if (limit is null)
            {
                _expertRuns.Add(new(start, n, op.TopK, 0));
                return;
            }
            int picks = limit.Picks(op.TopK, op.NumExperts);
            int most = (int)Math.Min(Math.Min(_pairRoom, MostPairs) / picks, int.MaxValue);
            if (most < 1)
            {
                throw new InvalidOperationException($"{picks} experts a token do not fit this engine's buffers of {_pairRoom} picks");
            }
            int pieces = (n + most - 1) / most;
            for (int i = 0; i < pieces; i++)
            {
                int from = (int)((long)n * i / pieces), to = (int)((long)n * (i + 1) / pieces);
                _expertRuns.Add(new(start + from, to - from, picks, limit.Coverage));
            }
        }

        if (_loraLayer < 0 || _loraSeqs is not { } seqs || Array.TrueForAll(seqs, s => s.ExpertLimit is null))
        {
            Add(0, rows, null);
            return _expertRuns;
        }
        if (whole)
        {
            throw new InvalidOperationException("the experts' inputs are gathered with the model's own expert count: take the limit off the sequence");
        }
        bool segmented = Segmented, batch = seqs.Length > 1 && !segmented;
        int count = segmented || batch ? seqs.Length : 1;
        for (int s = 0; s < count;)
        {
            var limit = seqs[s].ExpertLimit;
            int start = segmented ? SegAt(s) : batch ? s : 0;
            int n = segmented ? SegRows(s, rows) : batch ? 1 : rows;
            int next = s + 1;
            while (next < count && seqs[next].ExpertLimit == limit && (segmented ? SegAt(next) : next) == start + n)
            {
                n += segmented ? SegRows(next, rows) : 1;
                next++;
            }
            s = next;
            if (n > 0)
            {
                Add(start, n, limit);
            }
        }
        return _expertRuns;
    }
}
