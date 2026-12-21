namespace Amql.Train;

/// <summary>One loss tap: its id (a visit), the traits' unit directions there ([k][hidden], in double, and on the
/// backend as [k, hidden] f32) and their terms.</summary>
public sealed class PersonaLossTap
{
    public required int Tap { get; init; }
    public required double[][] Directions { get; init; }
    public required PersonaTraitTerm[] Terms { get; init; }
    internal Tensor? Device { get; set; }
}

/// <summary>
/// One pass's rows as the activation loss sees them, and what it collects: the figures at each loss tap, and (when
/// asked) every response row's projection there, as the base projections are taken.
/// </summary>
public sealed class PersonaPass
{
    /// <summary>The response rows, their sequences and targets (<see cref="PersonaRows.Base"/> unused here).</summary>
    public required PersonaRows Rows { get; init; }

    /// <summary>Shift form: the base's projections at each loss tap, [slot][response row][trait]; null: the absolute
    /// form.</summary>
    public double[][][]? Base { get; init; }

    public int PassRows { get; init; }

    /// <summary>λ (0 reads and collects without a loss).</summary>
    public double Lambda { get; init; }

    /// <summary>The step's normalisers: response rows (N) and sequences (S) of all its persona passes.</summary>
    public int NormRows { get; init; }

    public int NormSequences { get; init; }

    public bool Backward { get; init; }

    /// <summary>Keep every response row's projection at each loss tap in <see cref="Captured"/>.</summary>
    public bool Capture { get; init; }

    public PersonaTapFigures[] Figures { get; internal set; } = [];

    /// <summary>[slot][response row][trait] when <see cref="Capture"/>.</summary>
    public double[][][]? Captured { get; internal set; }

    /// <summary>With <see cref="Capture"/>: each response row's residual norm at each loss tap, [slot][response row]
    /// (norm growth is one way to meet a raw projection; the measurement reports it).</summary>
    public double[][]? CapturedNorms { get; internal set; }

    public double Loss => Figures.Sum(f => f.Loss);
}

/// <summary>
/// The persona's loss taps on one backend: reads P = H·V̂ᵀ at each, evaluates <see cref="PersonaLoss"/> on the host in
/// double and, for a pass that runs backward, gives ∂L/∂H = ∂L/∂P·V̂ (two products and rows × k numbers a tap; no
/// device kernel of its own).
/// </summary>
public sealed class PersonaTaps : IDisposable
{
    private readonly IBackend _b;
    private readonly int[] _slotOf;

    public PersonaTaps(IBackend backend, int taps, int hidden, IReadOnlyList<PersonaLossTap> loss)
    {
        _b = backend;
        Hidden = hidden;
        Loss = loss.OrderBy(t => t.Tap).ToList();
        _slotOf = Enumerable.Repeat(-1, taps).ToArray();
        for (int s = 0; s < Loss.Count; s++)
        {
            var t = Loss[s];
            if (t.Tap < 0 || t.Tap >= taps)
            {
                throw new ArgumentException($"loss tap {t.Tap} is outside the model's taps 0..{taps - 1}");
            }
            if (_slotOf[t.Tap] >= 0)
            {
                throw new ArgumentException($"loss tap {t.Tap} given twice");
            }
            if (t.Directions.Length != t.Terms.Length || t.Directions.Any(d => d.Length != hidden))
            {
                throw new ArgumentException($"loss tap {t.Tap}: {t.Directions.Length} directions for {t.Terms.Length} traits, each {hidden} wide");
            }
            _slotOf[t.Tap] = s;
            var flat = new float[t.Directions.Length * hidden];
            for (int i = 0; i < t.Directions.Length; i++)
            {
                for (int h = 0; h < hidden; h++)
                {
                    flat[i * hidden + h] = (float)t.Directions[i][h];
                }
            }
            t.Device = backend.Alloc(t.Directions.Length, hidden);
            backend.Upload(t.Device, flat);
        }
        TapCount = taps;
    }

    public int Hidden { get; }
    public int TapCount { get; }
    public IReadOnlyList<PersonaLossTap> Loss { get; }

    /// <summary>The highest loss tap: a pass with the activation loss alone stops there.</summary>
    public int TopTap => Loss[^1].Tap;

    public int Traits => Loss.Count == 0 ? 0 : Loss[0].Terms.Length;

    /// <summary>The reader of <see cref="TapHooks.Read"/> for <paramref name="pass"/>.</summary>
    public Func<int, Tensor, Tape, Tensor?> Reader(PersonaPass pass)
    {
        pass.Figures = Loss.Select(t => PersonaTapFigures.For(t.Terms.Length)).ToArray();
        if (pass.Capture)
        {
            pass.Captured = new double[Loss.Count][][];
            pass.CapturedNorms = new double[Loss.Count][];
        }
        return (tap, h, tape) =>
        {
            int slot = tap < _slotOf.Length ? _slotOf[tap] : -1;
            if (slot < 0)
            {
                return null;
            }
            var lt = Loss[slot];
            int rows = h.Rows;
            int k = lt.Terms.Length;
            if (rows != pass.PassRows)
            {
                throw new ArgumentException($"tap {tap}: {rows} rows, the pass has {pass.PassRows}");
            }
            using var p = _b.Alloc(rows, k);
            _b.Gemm(false, true, rows, k, Hidden, 1f, h, 0, Hidden, lt.Device!, 0, Hidden, 0f, p, 0, k);
            var pv = p.ToArray();
            double Projection(int r, int i) => pv[r * k + i];
            if (pass.Capture)
            {
                pass.Captured![slot] = pass.Rows.Rows.Select(r => Enumerable.Range(0, k).Select(i => Projection(r, i)).ToArray()).ToArray();
                var hv = h.ToArray();
                pass.CapturedNorms![slot] = pass.Rows.Rows.Select(r =>
                {
                    double sum = 0;
                    for (int c = 0; c < Hidden; c++) sum += (double)hv[r * Hidden + c] * hv[r * Hidden + c];
                    return Math.Sqrt(sum);
                }).ToArray();
            }
            if (pass.Lambda == 0)
            {
                return null;
            }
            var rowsHere = new PersonaRows
            {
                Rows = pass.Rows.Rows, Sequence = pass.Rows.Sequence, Targets = pass.Rows.Targets, Base = pass.Base?[slot],
                Neutral = pass.Rows.Neutral, NeutralAllowance = pass.Rows.NeutralAllowance,
            };
            var (figures, dp) = PersonaLoss.Evaluate(lt.Terms, rowsHere, Projection, rows, pass.Lambda, pass.NormRows, pass.NormSequences);
            pass.Figures[slot].Add(figures);
            if (!pass.Backward)
            {
                return null;
            }
            var flat = new float[rows * k];
            bool any = false;
            for (int r = 0; r < rows; r++)
            {
                for (int i = 0; i < k; i++)
                {
                    flat[r * k + i] = (float)dp[r][i];
                    any |= flat[r * k + i] != 0;
                }
            }
            if (!any)
            {
                return null;
            }
            var d = tape.Scratch(rows, k);
            _b.Upload(d, flat);
            var g = tape.Scratch(rows, Hidden);
            _b.Gemm(false, false, rows, Hidden, k, 1f, d, 0, k, lt.Device!, 0, Hidden, 0f, g, 0, Hidden);
            return g;
        };
    }

    public void Dispose()
    {
        foreach (var t in Loss)
        {
            t.Device?.Dispose();
            t.Device = null;
        }
    }
}
