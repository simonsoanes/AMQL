namespace Amql.Train;

/// <summary>A loop adapter run's settings apart from the loss and the optimiser (docs/loop-adapter-training.md).</summary>
public sealed record LoopTrainOptions
{
    /// <summary>Pass counts drawn for each micro-batch.</summary>
    public IReadOnlyList<int> Passes { get; init; } = [2, 3];

    public int Steps { get; init; } = 1000;
    public int Accumulate { get; init; } = 1;

    /// <summary>Held-out losses every this many steps (and at the abort check and the end).</summary>
    public int EvalEvery { get; init; } = 25;

    /// <summary>The step after which the abort rule is checked; 0: never.</summary>
    public int AbortStep { get; init; } = 75;

    /// <summary>The run stops at <see cref="AbortStep"/> if held-out <c>nll₁ − nll₂</c> is below this (nats a token).</summary>
    public double AbortGain { get; init; } = 0.01;

    public int Seed { get; init; } = 1;

    public LoopLossOptions Loss { get; init; } = new();

    /// <summary>The most passes trained: the gate slots past it are never reached.</summary>
    public int TrainedPasses => Passes.Max();
}

/// <summary>A held-out report: the loss a learned token at 1, 2 and 3 passes, over <see cref="Tokens"/> tokens.</summary>
public sealed record LoopHeldOut(int Step, double Nll1, double Nll2, double Nll3, long Tokens)
{
    public double Gain2 => Nll1 - Nll2;
    public double Gain3 => Nll1 - Nll3;
}

/// <summary>One optimiser step's figures.</summary>
public sealed record LoopStepReport(int Step, double Loss, double Ce, double Kl, double Stop, int Passes, IReadOnlyDictionary<LoopClipSet, double> Norms);

/// <summary>
/// The loop adapter's training loop over cached boundaries (<see cref="LoopBoundaryCache"/>): each micro-batch is one
/// sequence at a pass count drawn from <see cref="LoopTrainOptions.Passes"/>, through <see cref="LoopForward"/> and
/// <see cref="LoopLoss.Head"/>; the gradients of <see cref="LoopTrainOptions.Accumulate"/> of them are averaged into
/// one <see cref="LoopOptimizer"/> step. The order of sequences and the draw of passes depend only on the seed and the
/// step, so a run resumed from a checkpoint draws what it would have drawn.
/// </summary>
public sealed class LoopTrainer
{
    private readonly TrainableModel _model;
    private readonly LoopBridge _bridge;
    private readonly LoopOptimizer _optimizer;
    private readonly LoopBoundaryCache _train;
    private readonly LoopBoundaryCache? _held;
    private readonly IBackend _b;

    public LoopTrainer(TrainableModel model, LoopBridge bridge, LoopOptimizer optimizer, LoopBoundaryCache train, LoopBoundaryCache? held,
        LoopTrainOptions options)
    {
        if (LoopForward.Refusal(model, bridge.Shape) is { } why)
        {
            throw new ArgumentException($"loop training: {why}");
        }
        if (options.Passes.Count == 0 || options.Passes.Any(p => p < 2 || p > LoopTrainSlots(bridge.Shape)))
        {
            throw new ArgumentException($"loop training: pass counts {string.Join(",", options.Passes)}; each 2 to {LoopTrainSlots(bridge.Shape)} (the slots + 1)");
        }
        if (train.Count == 0)
        {
            throw new ArgumentException("loop training: no training sequences");
        }
        _model = model;
        _bridge = bridge;
        _optimizer = optimizer;
        _train = train;
        _held = held;
        _b = model.Backend;
        Options = options;
    }

    private static int LoopTrainSlots(LoopBridgeShape s) => Math.Max(2, s.Slots + 1);

    public LoopTrainOptions Options { get; }

    /// <summary>Steps taken (the optimiser's count).</summary>
    public int Step => _optimizer.Step;

    /// <summary>The sequence micro-batch <paramref name="k"/> of the run reads: every sequence once an epoch, in an order
    /// shuffled by the seed and the epoch.</summary>
    public int SequenceAt(long k)
    {
        int n = _train.Count;
        long epoch = k / n;
        var order = Enumerable.Range(0, n).ToArray();
        new Random(Mix(Options.Seed, epoch, 0x6c6f6f70)).Shuffle(order);
        return order[(int)(k % n)];
    }

    /// <summary>The pass count micro-batch <paramref name="k"/> trains at.</summary>
    public int PassesAt(long k) => Options.Passes[new Random(Mix(Options.Seed, k, 0x70617373)).Next(Options.Passes.Count)];

    /// <summary>A seed from the run's seed and a count, the same in every process (HashCode is not).</summary>
    private static int Mix(int seed, long count, long salt)
    {
        ulong z = unchecked((ulong)seed * 0x9E3779B97F4A7C15UL ^ (ulong)count * 0xBF58476D1CE4E5B9UL ^ (ulong)salt);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return (int)((z ^ (z >> 31)) & 0x7FFFFFFF);
    }

    /// <summary>
    /// The heaviest micro-batch the run will take, run once with its backward pass before training: the longest
    /// training sequence at the most passes. Its gradients are dropped (the bridge's are zeroed after), so the run is
    /// unchanged; on the device it shows whether a step fits, as the memory it needed (an out-of-memory exception
    /// carries the sizes when it does not).
    /// </summary>
    public void Probe()
    {
        int longest = Enumerable.Range(0, _train.Count).MaxBy(i => _train.Batches[i].Ids.Length);
        try
        {
            MicroBatch(_train, longest, Options.Passes.Max(), backward: true, 1f, Options.Loss);
        }
        finally
        {
            _bridge.ZeroGrad();
        }
    }

    /// <summary>One optimiser step: the next micro-batches, their gradients averaged, then AdamW.</summary>
    public LoopStepReport TrainStep()
    {
        int step = _optimizer.Step;
        double loss = 0, ce = 0, kl = 0, stop = 0;
        int passes = 0;
        for (int a = 0; a < Options.Accumulate; a++)
        {
            long k = (long)step * Options.Accumulate + a;
            int i = SequenceAt(k);
            passes = PassesAt(k);
            var r = MicroBatch(_train, i, passes, backward: true, 1f / Options.Accumulate, Options.Loss);
            loss += r.Total / Options.Accumulate;
            ce += r.Ce / Options.Accumulate;
            kl += r.Kl / Options.Accumulate;
            stop += r.Stop / Options.Accumulate;
        }
        var norms = _optimizer.Apply(Options.Steps);
        return new LoopStepReport(step + 1, loss, ce, kl, stop, passes, norms);
    }

    private LoopLossResult MicroBatch(LoopBoundaryCache cache, int i, int passes, bool backward, float scale, LoopLossOptions loss)
    {
        var batch = cache.Batches[i];
        var teachers = cache.Teachers(i);
        using var micro = _model.LoopMicro();   // streaming: the outer scope, open through the backward pass
        var (head, multiplier, softcap) = _model.LoopHead();
        using var anchor = cache.Anchor(_b, i);
        using var first = LoopForward.FirstPass(_model, _bridge.Shape, anchor, batch);
        using var tape = new Tape(_b) { Recording = backward };
        var hidden = LoopForward.Hidden(tape, _model, _bridge, batch, anchor, first, passes, Options.TrainedPasses);
        var mask = batch.Targets.Select(t => t >= 0 ? 1f : 0f).ToArray();
        var (result, dHidden) = LoopLoss.Head(_b, hidden.Value, head, multiplier, softcap, batch.Targets, teachers, mask, mask, mask, loss, backward);
        if (dHidden is not null)
        {
            if (scale != 1f)
            {
                _b.Axpby(0f, dHidden, scale, dHidden);
            }
            tape.Backward(hidden, rootGrad: dHidden);
            dHidden.Dispose();
        }
        return result;
    }

    /// <summary>The held-out loss a learned token at 1, 2 and 3 passes (teacher-forced, cross-entropy only), over every
    /// held-out sequence; null without held-out rows.</summary>
    public LoopHeldOut? HeldOut()
    {
        if (_held is null || _held.Count == 0)
        {
            return null;
        }
        var ceOnly = Options.Loss with { KlWeight = 0, StopWeight = 0, FocalGamma = 0 };
        var sums = new double[4];
        long tokens = 0;
        for (int i = 0; i < _held.Count; i++)
        {
            long n = _held.Batches[i].Targets.Count(t => t >= 0);
            if (n == 0)
            {
                continue;
            }
            tokens += n;
            foreach (int t in new[] { 1, 2, 3 })
            {
                sums[t] += MicroBatch(_held, i, t, backward: false, 1f, ceOnly).Ce * n;
            }
        }
        return tokens == 0 ? null : new LoopHeldOut(_optimizer.Step, sums[1] / tokens, sums[2] / tokens, sums[3] / tokens, tokens);
    }

    /// <summary>Whether the abort rule stops the run on this report (at its step, a gain at 2 passes below the bar).</summary>
    public bool Aborts(LoopHeldOut report) =>
        Options.AbortStep > 0 && report.Step == Options.AbortStep && report.Gain2 < Options.AbortGain;
}
