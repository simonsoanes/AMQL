namespace Amql.Train;

/// <summary>How preference training runs (docs/training.md, "Preference training (DPO)").</summary>
public sealed class DpoOptions
{
    /// <summary>β: how strongly the margin counts, and so how far the model may move from its reference.</summary>
    public double Beta { get; set; } = 0.1;
}

/// <summary>Sums over preference pairs: of a step's micro-batches, or of an evaluation.</summary>
public sealed class DpoStats
{
    public int Pairs { get; private set; }
    public int Positive { get; private set; }
    public double LossSum { get; private set; }
    public double MarginSum { get; private set; }
    public double ChosenSum { get; private set; }
    public double RejectedSum { get; private set; }

    internal void Add(double loss, double chosen, double rejected)
    {
        double margin = chosen - rejected;
        Pairs++;
        Positive += margin > 0 ? 1 : 0;
        LossSum += loss;
        MarginSum += margin;
        ChosenSum += chosen;
        RejectedSum += rejected;
    }

    public double Loss => Pairs == 0 ? double.NaN : LossSum / Pairs;
    public double Margin => Pairs == 0 ? double.NaN : MarginSum / Pairs;

    /// <summary>The share of pairs whose margin is above 0. A margin of exactly 0, as at the reference, is not.</summary>
    public double Accuracy => Pairs == 0 ? double.NaN : Positive / (double)Pairs;

    /// <summary>Mean log π_θ − log π_ref of the chosen, and of the rejected, sequences.</summary>
    public double Chosen => Pairs == 0 ? double.NaN : ChosenSum / Pairs;
    public double Rejected => Pairs == 0 ? double.NaN : RejectedSum / Pairs;
}

/// <summary>
/// The DPO loss of a micro-batch (Rafailov et al. 2023, arXiv:2305.18290, Eq. 7). For pair k with the margin
/// <c>m = [log π_θ(y_w|x) − log π_ref(y_w|x)] − [log π_θ(y_l|x) − log π_ref(y_l|x)]</c>, each log-probability the sum
/// over the completion's tokens: <c>ℓ_k = −log σ(β·m)</c>, and the loss is <c>scale·Σ ℓ_k</c>.
/// <para>∂ℓ/∂m = −β·σ(−β·m), and a token's nll enters m with −1 (chosen) or +1 (rejected): so every chosen row weighs
/// +scale·β·σ(−β·m) and every rejected one the negative. That scalar needs both sequences' sums, so a pair is always in
/// one micro-batch.</para>
/// </summary>
internal sealed class DpoObjective : IRowObjective
{
    private readonly int[] _sequence;
    private readonly double[] _reference;
    private readonly double _beta, _scale;
    private readonly DpoStats _stats;

    /// <summary><paramref name="sequence"/>[i]: the sequence target row i belongs to; sequence 2k is pair k's chosen one
    /// and 2k+1 its rejected one. <paramref name="reference"/>: each sequence's log π_ref.</summary>
    public DpoObjective(int[] sequence, double[] reference, double beta, double scale, DpoStats stats)
    {
        if (reference.Length % 2 != 0)
        {
            throw new ArgumentException("sequences come in pairs");
        }
        _sequence = sequence;
        _reference = reference;
        _beta = beta;
        _scale = scale;
        _stats = stats;
    }

    public double Weigh(ReadOnlySpan<float> nll, Span<float> weights)
    {
        if (nll.Length != _sequence.Length)
        {
            throw new ArgumentException($"{nll.Length} target rows, {_sequence.Length} expected");
        }
        var shift = new double[_reference.Length];      // log π_θ − log π_ref of each sequence
        for (int s = 0; s < shift.Length; s++)
        {
            shift[s] = -_reference[s];
        }
        for (int i = 0; i < nll.Length; i++)
        {
            shift[_sequence[i]] -= nll[i];
        }
        var weigh = new double[_reference.Length];
        double loss = 0;
        for (int k = 0; k < shift.Length; k += 2)
        {
            double z = _beta * (shift[k] - shift[k + 1]);
            double pair = MinusLogSigmoid(z);
            loss += _scale * pair;
            double g = _scale * _beta * Sigmoid(-z);
            weigh[k] = g;
            weigh[k + 1] = -g;
            _stats.Add(pair, shift[k], shift[k + 1]);
        }
        for (int i = 0; i < nll.Length; i++)
        {
            weights[i] = (float)weigh[_sequence[i]];
        }
        return loss;
    }

    internal static double Sigmoid(double z) => z >= 0 ? 1 / (1 + Math.Exp(-z)) : Math.Exp(z) / (1 + Math.Exp(z));

    /// <summary>−log σ(z) = log(1 + e^−z), without overflow.</summary>
    internal static double MinusLogSigmoid(double z) => z >= 0 ? Log1p(Math.Exp(-z)) : -z + Log1p(Math.Exp(z));

    private static double Log1p(double x) => double.LogP1(x);
}
