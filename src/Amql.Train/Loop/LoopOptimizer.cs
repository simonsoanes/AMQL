namespace Amql.Train;

/// <summary>The learning rates, decay and clipping of a loop adapter's run (docs/loop-adapter-training.md, "Optimiser").</summary>
public sealed record LoopOptimizerOptions
{
    /// <summary>The base learning rate: the low-rank reads and the inject gate's base step at this.</summary>
    public double LearningRate { get; init; } = 1e-4;

    /// <summary>The carry gate's base steps at this many times the base rate.</summary>
    public double GateMultiplier { get; init; } = 15;

    /// <summary>The slot tables, the mixers' scale gates and the norms step at this fraction of the base rate.</summary>
    public double SlowFraction { get; init; } = 0.4;

    /// <summary>Decoupled weight decay, on the low-rank reads only (never on a gate or a norm).</summary>
    public double WeightDecay { get; init; } = 0.01;

    public double Beta1 { get; init; } = 0.9;
    public double Beta2 { get; init; } = 0.95;
    public double Epsilon { get; init; } = 1e-8;

    /// <summary>Each clip set's gradient norm is clipped to this on its own (0: no clipping).</summary>
    public double ClipNorm { get; init; } = 1.0;

    public int WarmupSteps { get; init; } = 15;

    /// <summary>The cosine schedule's floor, as a fraction of each group's rate.</summary>
    public double MinRatio { get; init; } = 0.1;
}

/// <summary>A tensor's place in the optimiser: its rate as a multiple of the base rate, its decay and its clip set.</summary>
public readonly record struct LoopGroup(double RateMultiplier, double WeightDecay, LoopClipSet Clip);

/// <summary>The sets whose gradient norms are clipped separately (the reference trainer's three).</summary>
public enum LoopClipSet
{
    /// <summary>The carry gate's base alone.</summary>
    Carry,

    /// <summary>Every other gate, slot table and norm.</summary>
    Gates,

    /// <summary>The low-rank reads.</summary>
    Weights,
}

/// <summary>
/// AdamW over a <see cref="LoopBridge"/>'s tensors with a learning rate, decay and clip set by role (the reference
/// trainer's groups, docs/loop-adapter-training.md): the carry gate's base at <c>lr·GateMultiplier</c>, the inject
/// gate's base and the low-rank reads at <c>lr</c>, the mixers' gain bases at <c>lr / √mixers</c>, the slot tables, the
/// scale bases and the norms at <c>lr·SlowFraction</c>; decay on the low-rank reads only. Warmup then cosine to
/// <c>MinRatio</c>. The moments are f32 and live beside the tensors.
/// </summary>
public sealed class LoopOptimizer : IDisposable
{
    private readonly LoopBridge _bridge;
    private readonly IBackend _b;
    private readonly Tensor[] _m, _v;

    public LoopOptimizer(LoopBridge bridge, LoopOptimizerOptions options)
    {
        _bridge = bridge;
        _b = bridge.Backend;
        Options = options;
        var ps = bridge.Parameters;
        _m = ps.Select(p => _b.Zeros(p.Var.Rows, p.Var.Cols)).ToArray();
        _v = ps.Select(p => _b.Zeros(p.Var.Rows, p.Var.Cols)).ToArray();
        Groups = ps.Select(p => GroupOf(p.Role, options, bridge.Shape.Mixers.Count)).ToArray();
    }

    public LoopOptimizerOptions Options { get; }

    /// <summary>Each tensor's group, in the order of <see cref="LoopBridge.Parameters"/>.</summary>
    public IReadOnlyList<LoopGroup> Groups { get; }

    /// <summary>Steps taken.</summary>
    public int Step { get; private set; }

    public static LoopGroup GroupOf(LoopRole role, LoopOptimizerOptions o, int mixers) => role switch
    {
        LoopRole.CarryBase => new(o.GateMultiplier, 0, LoopClipSet.Carry),
        LoopRole.InjectBase => new(1, 0, LoopClipSet.Gates),
        LoopRole.GainBase => new(1 / Math.Sqrt(Math.Max(1, mixers)), 0, LoopClipSet.Gates),
        LoopRole.ScaleBase or LoopRole.SlotTable or LoopRole.Norm => new(o.SlowFraction, 0, LoopClipSet.Gates),
        LoopRole.LowRank => new(1, o.WeightDecay, LoopClipSet.Weights),
        _ => throw new ArgumentOutOfRangeException(nameof(role)),
    };

    /// <summary>The schedule's factor at step <paramref name="step"/> (0-based) of <paramref name="total"/>.</summary>
    public static double Schedule(int step, int total, int warmup, double minRatio)
    {
        if (step < warmup)
        {
            return (step + 1.0) / Math.Max(1, warmup);
        }
        double progress = Math.Clamp((double)(step - warmup) / Math.Max(1, total - warmup), 0, 1);
        return minRatio + 0.5 * (1 - minRatio) * (1 + Math.Cos(Math.PI * progress));
    }

    /// <summary>Each clip set's gradient norm before clipping.</summary>
    public Dictionary<LoopClipSet, double> Norms()
    {
        var sums = new Dictionary<LoopClipSet, double>();
        var ps = _bridge.Parameters;
        for (int i = 0; i < ps.Count; i++)
        {
            sums[Groups[i].Clip] = sums.GetValueOrDefault(Groups[i].Clip) + _b.SumSquares(ps[i].Var.Grad!);
        }
        return sums.ToDictionary(kv => kv.Key, kv => Math.Sqrt(kv.Value));
    }

    /// <summary>
    /// Clips each set, takes one AdamW step at the schedule's rate for step <see cref="Step"/> of
    /// <paramref name="totalSteps"/>, and zeroes the gradients. Returns the norms before clipping; a non-finite norm
    /// skips the step (gradients zeroed, the step not counted).
    /// </summary>
    public Dictionary<LoopClipSet, double> Apply(int totalSteps)
    {
        var o = Options;
        var norms = Norms();
        if (norms.Values.Any(v => !double.IsFinite(v)))
        {
            _bridge.ZeroGrad();
            return norms;
        }
        double factor = Schedule(Step, totalSteps, o.WarmupSteps, o.MinRatio);
        Step++;
        float bias1 = (float)(1 - Math.Pow(o.Beta1, Step)), bias2 = (float)(1 - Math.Pow(o.Beta2, Step));
        var ps = _bridge.Parameters;
        for (int i = 0; i < ps.Count; i++)
        {
            var g = Groups[i];
            var grad = ps[i].Var.Grad!;
            double norm = norms[g.Clip];
            if (o.ClipNorm > 0 && norm > o.ClipNorm)
            {
                _b.Axpby(0f, grad, (float)(o.ClipNorm / (norm + 1e-6)), grad);
            }
            float lr = (float)(o.LearningRate * g.RateMultiplier * factor);
            _b.AdamW(ps[i].Var.Value, grad, _m[i], _v[i], lr, (float)o.Beta1, (float)o.Beta2, (float)o.Epsilon, (float)g.WeightDecay, bias1, bias2);
        }
        _bridge.ZeroGrad();
        return norms;
    }

    /// <summary>The moments by tensor name (<c>m.&lt;name&gt;</c>, <c>v.&lt;name&gt;</c>), for a checkpoint.</summary>
    public Dictionary<string, float[]> Moments()
    {
        var ps = _bridge.Parameters;
        var all = new Dictionary<string, float[]>(StringComparer.Ordinal);
        for (int i = 0; i < ps.Count; i++)
        {
            all["m." + ps[i].Name] = _m[i].ToArray();
            all["v." + ps[i].Name] = _v[i].ToArray();
        }
        return all;
    }

    /// <summary>Puts back the moments and the step count a checkpoint held (<see cref="Moments"/>).</summary>
    public void Restore(IReadOnlyDictionary<string, float[]> moments, int step)
    {
        var ps = _bridge.Parameters;
        for (int i = 0; i < ps.Count; i++)
        {
            foreach (var (prefix, into) in new[] { ("m.", _m[i]), ("v.", _v[i]) })
            {
                if (!moments.TryGetValue(prefix + ps[i].Name, out var values) || values.LongLength != into.Length)
                {
                    throw new ArgumentException($"loop optimiser: the checkpoint has no {prefix}{ps[i].Name} of {into.Length} values");
                }
                _b.Upload(into, values);
            }
        }
        Step = step;
    }

    public void Dispose()
    {
        foreach (var t in _m.Concat(_v))
        {
            t.Dispose();
        }
    }
}
