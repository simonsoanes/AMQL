namespace Amql.Train;

/// <summary>A fused streamed step found a gradient that is not finite after it had already updated some units: the
/// step cannot be skipped as a resident run skips it. The run stops; the last checkpoint is intact.</summary>
public sealed class StreamAbortException(string message) : Exception(message);

/// <summary>
/// The optimiser side of the stream: a step's gradients collected unit by unit, the global norm summed in the
/// resident trainer's order, each unit stepped by the resident optimiser's own kernels (AdamW, or Rowan and its AdamW
/// weights), either in the backward pass (fused, without a clip) or in a second pass over the units. A unit no
/// gradient reached in a step (an expert no token chose) is not moved: the steps it misses are logged and replayed
/// with a zero gradient, kernel for kernel, before it is next read — the resident trainer steps it with a zero
/// gradient every step, and this computes the same values later.
/// </summary>
public sealed partial class ParameterStream
{
    private bool _inStep;
    private int _step;
    private int _micros;
    private int _micro;
    private double _lr;
    private float _bias1;
    private float _bias2;
    private bool _fuse;
    private double _lossSoFar;
    private double[] _sum = [];
    private int _lastApplied;
    private readonly List<(int Step, double Lr)> _stepLog = new();

    /// <summary>Some unit was stepped inside this step's backward pass (fused).</summary>
    public bool FusedAny { get; private set; }

    /// <summary>The last step applied; every unit is brought up to it before it is read.</summary>
    public int LastApplied => _lastApplied;

    /// <summary>Starts a step: every gradient is zero, no unit is used yet.</summary>
    internal void BeginStep(int step, int micros, double lr)
    {
        if (_scopes.Count > 0)
        {
            throw new InvalidOperationException("a step began inside a stream scope");
        }
        _inStep = true;
        _step = step;
        _micros = micros;
        _micro = -1;
        _lr = lr;
        _bias1 = Bias1(step);
        _bias2 = Bias2(step);
        // Fused only without the clip: the clip's scale needs the norm of every gradient first.
        _fuse = _o.Fuse && !(_t.ClipNorm > 0) && !_o.FinalizeAfterBackward;
        FusedAny = false;
        _lossSoFar = 0;
        _sum = new double[_trained.Count];
        foreach (var u in Units)
        {
            u.MinLayer = int.MaxValue;
            u.OuterUse = false;
            u.Touched = false;
            u.Finalized = false;
            u.Stepped = false;
        }
        ClearReached();
    }

    /// <summary>Native NVFP4: no unit reached yet (a unit steps only when a backward reaches it, as resident).</summary>
    private void ClearReached()
    {
        foreach (var sp in _trained)
        {
            if (sp.Native is { } u)
            {
                u.Reached = false;
            }
        }
    }

    /// <summary>A native unit no backward reached this step: no gradient, no step, no decay (as resident).</summary>
    private static bool Unreached(StreamParam sp) => sp.Native is { Reached: false };

    private float Bias1(int step) => (float)(1 - Math.Pow(_t.Beta1, step));
    private float Bias2(int step) => (float)(1 - Math.Pow(_t.Beta2, step));

    private void MicroStarted(bool backward)
    {
        if (_inStep && backward)
        {
            _micro++;
        }
    }

    private void MicroEnded()
    {
    }

    /// <summary>
    /// The head's loss and gradient are done (before the backward pass): its unit is let go until it is next needed
    /// (a tied head is the embedding, taken again at the end of the backward pass). The loss so far decides whether
    /// the last micro-batch may step units as it goes: not when it is not finite (the step will be skipped).
    /// </summary>
    internal void HeadDone(Parameter head, double loss)
    {
        if (_inStep)
        {
            _lossSoFar += loss;
            if (_micro == _micros - 1 && !double.IsFinite(_lossSoFar))
            {
                _fuse = false;
            }
        }
        if (_scopes.Count == 0)
        {
            return;
        }
        var scope = _scopes[^1];
        var unit = _params[head].Unit;
        for (int i = scope.Pinned.Count - 1; i >= 0; i--)
        {
            var s = scope.Pinned[i];
            if (s.Unit != unit)
            {
                continue;
            }
            if (scope.Grads && s.Part == StreamPart.Grad)
            {
                Modified(s);
            }
            s.Pins--;
            scope.Pinned.RemoveAt(i);
            scope.PinnedSet.Remove(s);
        }
    }

    private void RecordUse(StreamUnit unit, Scope scope)
    {
        if (!_inStep)
        {
            return;
        }
        if (scope.Kind == ScopeKind.Layer)
        {
            if (!scope.Backward)
            {
                unit.MinLayer = Math.Min(unit.MinLayer, scope.Layer);
            }
        }
        else if (scope.Kind is ScopeKind.Micro or ScopeKind.Embedding)
        {
            unit.OuterUse = true;
        }
    }

    /// <summary>
    /// A layer's backward is done. In the step's last micro-batch, a unit last used here (no layer below it and
    /// nothing outside the layers reads it) has its whole gradient: its squares are summed now, and with fusing it
    /// is stepped at once, while it is resident.
    /// </summary>
    private void LayerBackwardDone(Scope scope)
    {
        if (!_inStep || _micro != _micros - 1 || _o.FinalizeAfterBackward)
        {
            return;
        }
        foreach (var unit in scope.Units.OrderBy(u => u.Index))
        {
            if (!unit.Trainable || unit.Finalized || unit.OuterUse || unit.MinLayer != scope.Layer || !unit.Touched)
            {
                continue;
            }
            Finalize(unit);
            if (_fuse && Finite(unit))
            {
                StepUnit(unit, clip: false, 1f);
                FusedAny = true;
            }
            else
            {
                _fuse = false;
            }
        }
    }

    private bool Finite(StreamUnit unit) => Trained(unit).All(sp => double.IsFinite(_sum[sp.TrainIndex]));

    private IEnumerable<StreamParam> Trained(StreamUnit unit) => unit.Parameters.Where(p => p.Trainable).Select(p => _params[p]);

    /// <summary>The unit's gradients are whole: the sum of squares of each, as the resident trainer takes it.</summary>
    private void Finalize(StreamUnit unit)
    {
        using var scope = Open(ScopeKind.Internal, -1, grads: false, backward: false, position: _position);
        foreach (var sp in Trained(unit))
        {
            if (Unreached(sp))
            {
                _sum[sp.TrainIndex] = 0;   // resident leaves it out of the norm: adding +0 changes no sum
                continue;
            }
            Acquire(sp.G!, scope);
            if (_o.ReduceGradient is { } reduce)
            {
                reduce(sp.P, sp.G.Shell);
                Modified(sp.G!);
            }
            _sum[sp.TrainIndex] = _b.SumSquares(sp.G.Shell);
        }
        unit.Finalized = true;
    }

    /// <summary>
    /// After the last micro-batch: the remaining units' gradients summed, and the global norm over every trained
    /// weight in the resident trainer's order (a weight no gradient reached adds its zero).
    /// </summary>
    internal double FinishGradients()
    {
        _position = EmbedBackwardAt;
        foreach (var unit in StepOrder())
        {
            if (unit.Trainable && unit.Touched && !unit.Finalized)
            {
                Finalize(unit);
            }
        }
        double squares = 0;
        foreach (var sp in _trained)
        {
            squares += sp.Unit.Touched ? _sum[sp.TrainIndex] : 0.0;
        }
        return Math.Sqrt(squares);
    }

    /// <summary>The units in the order the step pass takes them: the resident ones first (no reading), then down
    /// the layers, so the ones the next forward pass starts with are stepped last and stay resident.</summary>
    private IEnumerable<StreamUnit> StepOrder() =>
        Units.OrderBy(u => u.Slots.Any(s => s.Resident) ? 0 : 1).ThenByDescending(u => u.Layer).ThenBy(u => u.Index);

    /// <summary>Applies the step to every unit a gradient reached and not yet stepped (fused), clipped as the
    /// resident trainer clips. Units no gradient reached are left behind, to be caught up.</summary>
    internal void Apply(bool clip, float clipScale)
    {
        _position = EmbedBackwardAt;
        foreach (var unit in StepOrder().ToList())
        {
            if (unit.Trainable && unit.Touched && !unit.Stepped)
            {
                StepUnit(unit, clip, clipScale);
            }
            else if (unit.Trainable && !unit.Touched)
            {
                TotalNativeUnreached += Trained(unit).Count(sp => sp.Native is not null);
            }
        }
        _lastApplied = _step;
        _stepLog.Add((_step, _lr));
        int oldest = Units.Where(u => u.Trainable).Select(u => u.SteppedThrough).DefaultIfEmpty(_lastApplied).Min();
        _stepLog.RemoveAll(e => e.Step <= oldest);
        _inStep = false;
    }

    /// <summary>The step is not applied (a pause dropped it, or its loss or gradient was not finite): every gradient
    /// back to zero.</summary>
    internal void DropStep()
    {
        if (_scopes.Count > 0)
        {
            throw new InvalidOperationException("gradients reset inside a stream scope");
        }
        foreach (var sp in _trained)
        {
            if (!(sp.G!.OriginValid && sp.G.Origin == SlotOrigin.Zero))
            {
                ResetToZero(sp.G);
            }
        }
        ClearReached();
        _inStep = false;
    }

    /// <summary>One unit's step: each trained weight's gradient clipped (when the step clips), then the optimiser's
    /// kernel, the NVFP4 master rounded again; the gradient back to zero.</summary>
    private void StepUnit(StreamUnit unit, bool clip, float clipScale)
    {
        using var scope = Open(ScopeKind.Internal, -1, grads: false, backward: false, position: _position);
        foreach (var sp in Trained(unit))
        {
            if (Unreached(sp))
            {
                TotalNativeUnreached++;
                continue;
            }
            AcquireForStep(sp, scope);
            Acquire(sp.G!, scope);
            if (clip)
            {
                _b.Axpby(0f, sp.G.Shell, clipScale, sp.G.Shell);
            }
            StepParam(sp, _step, _lr, _bias1, _bias2, sp.G.Shell);
            Stepped(sp);
            ResetToZero(sp.G!);
            sp.Native?.Reached = false;
        }
        unit.Stepped = true;
        unit.SteppedThrough = _step;
    }

    private void AcquireForStep(StreamParam sp, Scope scope)
    {
        Acquire(sp.W, scope);
        if (sp.Scales is not null)
        {
            Acquire(sp.Scales, scope);
            if (sp.Value is not null)
            {
                AcquireValue(sp, scope);
            }
        }
        foreach (var s in sp.StateSlots())
        {
            Acquire(s, scope);
        }
    }

    /// <summary>The weight and its state changed; an NVFP4 master's rounded value is of the new weight.</summary>
    private void Stepped(StreamParam sp)
    {
        Modified(sp.W);
        foreach (var s in sp.StateSlots())
        {
            Modified(s);
        }
        if (sp.Value is not null)
        {
            // The step rounded (and clamped) the new master.
            sp.Value.DerivedFrom = sp.W.Version;
            sp.ClampedVersion = sp.W.Version;
        }
    }

    /// <summary>
    /// The resident optimiser's update of one weight, on its resident tensors: AdamW as <see cref="Trainer"/> applies
    /// it, or Rowan's fused kernel on a matrix weight as <see cref="Rowan.Step"/> applies it (its row norms made from
    /// the weight first, as Rowan's constructor makes them); then the NVFP4 master rounded again.
    /// </summary>
    private void StepParam(StreamParam sp, int step, double lr, float bias1, float bias2, Tensor grad)
    {
        var p = sp.P;
        var o = _t;
        if (sp.Native is { } unit)
        {
            // Native NVFP4 (Nvfp4Step): decoded with its residual, AdamW with the run's moments, encoded back with the
            // keys a resident run draws (the run's seed, the step, the weight).
            Nvfp4Step.AdamW(_b, unit, p.Native!.Id, _set.NativeSettings!, o.OptimizerState, Maps, new Nvfp4Step.Hyper((float)lr, (float)o.Beta1,
                (float)o.Beta2, (float)o.Epsilon, (float)o.WeightDecay, bias1, bias2), o.Seed, step, _stats ??= _b.Zeros(1, 4));
            return;
        }
        if (p.MomentFormat != StateFormat.F32)
        {
            if (sp.RowanMatrix)
            {
                // A Rowan matrix weight's packed moment: the BF16 kernel, the state it is (docs/rowan.md).
                int m = (int)p.Shape[0], n = (int)p.Shape[1];
                var w = As(p.Updated, m, n);
                if (!sp.RowWReady)
                {
                    _b.RowSquares(w, p.RowW!);
                    sp.RowWReady = true;
                }
                float rowanBias1 = o.RowanUnitGain ? (float)(1 - Math.Pow(o.Beta1, step + 1)) : bias1;
                float decay = (float)(1 - lr * o.WeightDecay);
                _b.RowanStepBf16(w, As(grad, m, n), p.M!, p.RowV!, p.RowW!, (float)lr, (float)o.Beta1, (float)o.Beta2, rowanBias1, bias2,
                    (float)o.Epsilon, (float)o.RowanTrust, Rowan.RmsFloor, decay);
            }
            else
            {
                _b.AdamWCompact(p.Updated, grad, p.M!, p.V!, p.MomentFormat, Maps!, (float)lr, (float)o.Beta1, (float)o.Beta2, (float)o.Epsilon,
                    (float)o.WeightDecay, bias1, bias2);
            }
            p.Round(_b);
            return;
        }
        if (!sp.RowanMatrix)
        {
            _b.AdamW(p.Updated, grad, p.M!, p.V!, (float)lr, (float)o.Beta1, (float)o.Beta2, (float)o.Epsilon, (float)o.WeightDecay, bias1, bias2);
        }
        else
        {
            int m = (int)p.Shape[0], n = (int)p.Shape[1];
            var w = As(p.Updated, m, n);
            if (!sp.RowWReady)
            {
                _b.RowSquares(w, p.RowW!);
                sp.RowWReady = true;
            }
            float rowanBias1 = o.RowanUnitGain ? (float)(1 - Math.Pow(o.Beta1, step + 1)) : bias1;
            float decay = (float)(1 - lr * o.WeightDecay);
            _b.RowanStep(w, As(grad, m, n), As(p.M!, m, n), p.RowV!, p.RowW!, (float)lr, (float)o.Beta1, (float)o.Beta2, rowanBias1, bias2,
                (float)o.Epsilon, (float)o.RowanTrust, Rowan.RmsFloor, decay);
        }
        p.Round(_b);
    }

    private Tensor? _maps;
    private Tensor? _stats;

    /// <summary>The dynamic maps of 8-bit moments on the backend (as the resident trainer uploads them), for a compact
    /// state format.</summary>
    private Tensor? Maps
    {
        get
        {
            if (_t.OptimizerState == StateFormat.F32)
            {
                return null;
            }
            if (_maps is null)
            {
                _maps = _b.Alloc(1, 512);
                _b.Upload(_maps, Nvfp4Codec.Maps());
            }
            return _maps;
        }
    }

    private static Tensor As(Tensor t, int rows, int cols) => t.Rows == rows && t.Cols == cols ? t : t.View(rows, cols);

    /// <summary>
    /// Brings a unit that missed steps (no gradient reached it) up to date: each missed step replayed with a zero
    /// gradient by the same kernel, in order, as the resident trainer applied them.
    /// </summary>
    private void CatchUp(StreamUnit unit)
    {
        var missed = _stepLog.Where(e => e.Step > unit.SteppedThrough && e.Step <= _lastApplied).ToList();
        if (missed.Count > 0)
        {
            using var scope = Open(ScopeKind.Internal, -1, grads: false, backward: false, position: _position);
            // A native unit takes no step it was not reached in (resident leaves it as it is): nothing to replay.
            foreach (var sp in Trained(unit).Where(sp => sp.Native is null))
            {
                AcquireForStep(sp, scope);
                using var zero = _b.Zeros(sp.P.Grad!.Rows, sp.P.Grad.Cols);
                foreach (var (step, lr) in missed)
                {
                    StepParam(sp, step, lr, Bias1(step), Bias2(step), zero);
                }
                Stepped(sp);
            }
            Interlocked.Add(ref Traffic.CatchUpSteps, missed.Count);
            TotalCatchUpSteps += missed.Count;
        }
        unit.SteppedThrough = _lastApplied;
    }

    /// <summary>Every unit brought up to the last applied step (before a checkpoint or an export).</summary>
    public void CatchUpAll()
    {
        if (_scopes.Count > 0)
        {
            throw new InvalidOperationException("caught up inside a stream scope");
        }
        _position = EmbedBackwardAt;
        foreach (var unit in Units)
        {
            if (unit.Trainable && unit.SteppedThrough < _lastApplied)
            {
                CatchUp(unit);
            }
        }
        _stepLog.Clear();
    }

    /// <summary>Zero-gradient replays done since the stream was made.</summary>
    public long TotalCatchUpSteps { get; private set; }

    /// <summary>Native NVFP4 units passed over by a step because no backward reached them (no step, no decay), summed
    /// over the steps.</summary>
    public long TotalNativeUnreached { get; private set; }

    /// <summary>Units that have missed at least one applied step.</summary>
    public int Lagging => Units.Count(u => u.Trainable && u.SteppedThrough < _lastApplied);

    // ── for tests ────────────────────────────────────────────────────────

    /// <summary>Tests: makes a weight resident (as a read in a forward pass would) and lets it go.</summary>
    internal void TestTouch(Parameter p)
    {
        using var scope = Open(ScopeKind.Internal, -1, grads: false, backward: false, position: _position);
        AcquireParam(_params[p], scope);
    }

    /// <summary>Tests: evicts one part of a weight from the device, as the budget would.</summary>
    internal void TestEvict(Parameter p, StreamPart part)
    {
        var sp = _params[p];
        var s = part switch
        {
            StreamPart.Weight => sp.W,
            StreamPart.Value => sp.Value!,
            StreamPart.Scales => sp.Scales!,
            _ => throw new ArgumentException(part.ToString()),
        };
        if (s.Resident)
        {
            EvictDevice(s);
        }
    }

    /// <summary>Tests: a part's current contents.</summary>
    internal float[] TestRead(Parameter p, StreamPart part) => ReadCurrent(part == StreamPart.Weight ? _params[p].W : _params[p].Value!);
}
