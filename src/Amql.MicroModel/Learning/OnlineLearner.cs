using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Learning;

/// <summary>
/// Real-time learning on the CPU: observations (a target, a teacher's label, or an action with its
/// reward) go into a replay buffer, and each training step draws a minibatch from it and updates the
/// live network. Ariadne's adaptive growth runs on the error average. Deterministic: the same seed, the
/// same observations and the same calls give the same weights, and the GPU backend gives the same
/// weights too (to the bit for ReLU/linear networks; see <see cref="MlpNetwork"/>).
/// </summary>
/// <remarks>Not thread-safe: one tick at a time (the engine serialises ticks).</remarks>
public sealed class OnlineLearner
{
    private readonly LearnerOptions _o;
    private readonly int _in;
    private readonly int _out;
    private readonly float[] _rx;
    private readonly float[] _ry;
    private readonly float[] _rw;
    private MlpNetwork _net;
    private float[] _grad;
    private float[] _work;
    private float[] _m;
    private float[] _v;
    private readonly float[] _bx;
    private readonly float[] _by;
    private readonly float[] _bw;

    public OnlineLearner(MlpNetwork initial, LearnerOptions options)
    {
        ArgumentNullException.ThrowIfNull(initial);
        ArgumentNullException.ThrowIfNull(options);
        _o = options;
        Book = new LearnerBook(options);
        _net = initial.Clone();
        _in = initial.InputCount;
        _out = initial.OutputCount;
        _rx = new float[options.ReplayCapacity * _in];
        _ry = new float[options.ReplayCapacity * _out];
        _rw = new float[options.ReplayCapacity];
        _bx = new float[options.BatchSize * _in];
        _by = new float[options.BatchSize * _out];
        _bw = new float[options.BatchSize];
        _grad = [];
        _work = [];
        _m = [];
        _v = [];
        Resize();
    }

    public LearnerOptions Options => _o;
    public LearnerBook Book { get; }

    /// <summary>The live network (mutated by training; take a <see cref="Snapshot"/> to keep a version).</summary>
    public MlpNetwork Network => _net;

    /// <summary>A frozen copy of the live network.</summary>
    public MlpNetwork Snapshot() => _net.Clone();

    /// <summary>Predicts with the live network.</summary>
    public void Predict(ReadOnlySpan<float> features, Span<float> outputs) => _net.Forward(features, outputs);

    /// <summary>A supervised observation: these features should give this target (weight 1 unless said).</summary>
    public void Observe(ReadOnlySpan<float> features, ReadOnlySpan<float> target, float weight = 1f)
    {
        if (features.Length != _in || target.Length != _out)
        {
            throw new ArgumentException($"An observation is {_in} features and {_out} targets.");
        }
        int slot = Book.NextSlot();
        features.CopyTo(_rx.AsSpan(slot * _in, _in));
        target.CopyTo(_ry.AsSpan(slot * _out, _out));
        _rw[slot] = weight;
    }

    /// <summary>A rewarded action: imitated in proportion to how much better than usual its reward was.</summary>
    public void ObserveReward(ReadOnlySpan<float> features, ReadOnlySpan<float> action, float reward) =>
        Observe(features, action, Book.RewardWeight(reward));

    /// <summary>Runs up to <paramref name="steps"/> training steps; the last loss (NaN with nothing to learn from).</summary>
    public float Train(int steps)
    {
        var plans = Book.PlanTick(steps);
        if (plans.Length == 0)
        {
            return float.NaN;
        }
        var losses = new float[plans.Length];
        for (int s = 0; s < plans.Length; s++)
        {
            losses[s] = Step(plans[s]);
        }
        if (Book.Complete(plans, losses, _out) && Book.MayGrow(_net.HiddenLayerCount))
        {
            Grow();
        }
        return losses[^1];
    }

    /// <summary>One planned step (the GPU kernel's reference).</summary>
    internal float Step(in TrainStepPlan p)
    {
        int rows = p.Rows;
        for (int r = 0; r < rows; r++)
        {
            int idx = DeterministicRandom.ReplayIndex(_o.Seed, p.Step, r, p.Count);
            _rx.AsSpan(idx * _in, _in).CopyTo(_bx.AsSpan(r * _in));
            _ry.AsSpan(idx * _out, _out).CopyTo(_by.AsSpan(r * _out));
            _bw[r] = _rw[idx];
        }
        float loss = _net.Gradient(_bx, _by, _bw.AsSpan(0, rows), rows, _grad, _work);
        if (p.Update)
        {
            if (_o.Optimizer == Optimizer.Sgd)
            {
                _net.SgdUpdate(_grad, p.SgdRate);
            }
            else
            {
                _net.AdamUpdate(_grad, _m, _v, p.Adam);
            }
        }
        return loss;
    }

    /// <summary>Adds a hidden layer now (the growth rule does this by itself).</summary>
    public void Grow()
    {
        var g = _o.Growth ?? new GrowthOptions();
        _net = _net.WithHiddenLayer(g.NeuronsPerNewLayer, g.Mode, Book.GrowthSeed);
        Book.Grew();
        Resize();
    }

    /// <summary>Replaces the live weights (a rollback to a version); the optimizer starts again, the replay buffer is kept.</summary>
    public void Reset(MlpNetwork network)
    {
        if (network.InputCount != _in || network.OutputCount != _out)
        {
            throw new ArgumentException("The network's inputs and outputs differ from the learner's.");
        }
        _net = network.Clone();
        Book.ResetOptimizer();
        Resize();
    }

    private void Resize()
    {
        _grad = new float[_net.ParameterCount];
        _work = new float[_net.GradientWorkLength(_o.BatchSize)];
        _m = new float[_net.ParameterCount];
        _v = new float[_net.ParameterCount];
    }
}
