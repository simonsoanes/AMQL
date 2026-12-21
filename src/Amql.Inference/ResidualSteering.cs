namespace Amql.Inference;

/// <summary>One change to the residual stream after a visit (docs/persona-vectors.md, sections 4 B and F).</summary>
/// <param name="Tap">The visit whose output it changes, in schedule order (a plain stack: the layer). The
/// embeddings (tap −1) are never changed.</param>
/// <param name="ResponseOnly">True changes only rows at or past the sequence's response start
/// (<see cref="GenericRuntime.ResponseStart"/>, <see cref="GpuSequence.ResponseStart"/>); false, every row.</param>
public abstract record ResidualOp(int Tap, bool ResponseOnly);

/// <summary>A constant added to every chosen row: h ← h + Scale·Vector. The runtimes add the product
/// rounded to f32 once (<see cref="Scaled"/>), so the managed runtime and the device engine add the same floats.</summary>
public sealed record ResidualAddend(int Tap, float[] Vector, float Scale = 1f, bool ResponseOnly = false) : ResidualOp(Tap, ResponseOnly)
{
    /// <summary>Scale·Vector in f32: what is added.</summary>
    public float[] Scaled() => Vector.Select(v => (float)((double)Scale * v)).ToArray();
}

/// <summary>
/// A projection clamp on a unit direction v: a row whose projection ⟨h, v⟩ is below <see cref="Floor"/> is lifted to
/// it, one above <see cref="Ceiling"/> lowered to it, and every other row is left as it is, bit for bit. With a floor
/// alone this is the assistant-axis paper's activation capping (Lu et al., Eq. 1):
/// h ← h − v·min(⟨h, v⟩ − τ, 0). Either side may be absent (null).
/// </summary>
public sealed record ResidualClamp(int Tap, float[] Direction, float? Floor, float? Ceiling, bool ResponseOnly = false) : ResidualOp(Tap, ResponseOnly);

/// <summary>
/// A set of residual changes (<see cref="ResidualAddend"/>, <see cref="ResidualClamp"/>) applied after the visits they
/// name, in the order given, by both runtimes: <see cref="GenericRuntime.Steering"/> and <see cref="GpuEngine.Steering"/>
/// (or <see cref="DecodeSession.Steering"/>, which sets both). Structure in the plan: a visit index and a vector, no
/// model named. Absent (null), nothing is added and nothing is paid.
/// </summary>
public sealed class ResidualSteering
{
    public ResidualSteering(int hidden, IEnumerable<ResidualOp> ops)
    {
        if (hidden < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hidden));
        }
        Hidden = hidden;
        var list = new List<ResidualOp>();
        foreach (var op in ops)
        {
            if (op.Tap < 0)
            {
                throw new ArgumentException($"tap {op.Tap}: the embeddings (tap −1) are never steered; taps count visits from 0");
            }
            switch (op)
            {
                case ResidualAddend a:
                    if (a.Vector.Length != hidden)
                    {
                        throw new ArgumentException($"tap {a.Tap}: a vector of {a.Vector.Length} values for a residual of {hidden}");
                    }
                    if (!float.IsFinite(a.Scale) || a.Vector.Any(v => !float.IsFinite(v)))
                    {
                        throw new ArgumentException($"tap {a.Tap}: the addend is not finite");
                    }
                    list.Add(a);
                    break;
                case ResidualClamp c:
                    if (c.Direction.Length != hidden)
                    {
                        throw new ArgumentException($"tap {c.Tap}: a direction of {c.Direction.Length} values for a residual of {hidden}");
                    }
                    if (c.Floor is null && c.Ceiling is null)
                    {
                        throw new ArgumentException($"tap {c.Tap}: a clamp needs a floor, a ceiling or both");
                    }
                    if (c.Floor is { } lo && c.Ceiling is { } hi && !(lo <= hi))
                    {
                        throw new ArgumentException($"tap {c.Tap}: floor {lo} above ceiling {hi}");
                    }
                    if (c.Floor is { } f && !float.IsFinite(f) || c.Ceiling is { } g && !float.IsFinite(g))
                    {
                        throw new ArgumentException($"tap {c.Tap}: a clamp bound is not finite");
                    }
                    list.Add(c with { Direction = Unit(c.Direction, c.Tap) });
                    break;
                default:
                    throw new ArgumentException($"unknown residual op {op.GetType().Name}");
            }
        }
        if (list.Count == 0)
        {
            throw new ArgumentException("no residual ops: leave the steering unset instead");
        }
        Ops = list;
    }

    /// <summary>The residual width every vector has.</summary>
    public int Hidden { get; }

    /// <summary>The ops in the order they apply (at one tap, in list order).</summary>
    public IReadOnlyList<ResidualOp> Ops { get; }

    public IEnumerable<ResidualAddend> Addends => Ops.OfType<ResidualAddend>();

    public IEnumerable<ResidualClamp> Clamps => Ops.OfType<ResidualClamp>();

    /// <summary>The highest tap an op names.</summary>
    public int MaxTap => Ops.Max(o => o.Tap);

    /// <summary>Whether any op is limited to response rows.</summary>
    public bool AnyResponseOnly => Ops.Any(o => o.ResponseOnly);

    /// <summary>A hash of every op (kind, tap, rows, scale, bounds, vector bits), in hex: two steerings with the same
    /// fingerprint change the residual alike. What a saved state's geometry records.</summary>
    public string Fingerprint => _fingerprint ??= ComputeFingerprint();

    private string? _fingerprint;

    private string ComputeFingerprint()
    {
        using var hash = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        void Int(int v) => hash.AppendData(BitConverter.GetBytes(v));
        void Float(float v) => hash.AppendData(BitConverter.GetBytes(v));
        Int(Hidden);
        foreach (var op in Ops)
        {
            Int(op is ResidualAddend ? 0 : 1);
            Int(op.Tap);
            Int(op.ResponseOnly ? 1 : 0);
            float[] vector;
            if (op is ResidualAddend a)
            {
                Float(a.Scale);
                vector = a.Vector;
            }
            else
            {
                var c = (ResidualClamp)op;
                Float(c.Floor ?? float.NegativeInfinity);
                Float(c.Ceiling ?? float.PositiveInfinity);
                vector = c.Direction;
            }
            hash.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(vector.AsSpan()));
        }
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    /// <summary>This steering's ops followed by <paramref name="other"/>'s (null: this one).</summary>
    public ResidualSteering Then(ResidualSteering? other)
    {
        if (other is null)
        {
            return this;
        }
        if (other.Hidden != Hidden)
        {
            throw new ArgumentException($"steering of width {Hidden} and of width {other.Hidden} cannot be combined");
        }
        return new ResidualSteering(Hidden, Ops.Concat(other.Ops));
    }

    /// <summary>Why <paramref name="plan"/> cannot be steered by this, or null when it can: the residual's width,
    /// a tap past the schedule, a multi-stream residual.</summary>
    public string? Refusal(ComponentOpPlan plan)
    {
        if (plan.ResidualStreams > 1)
        {
            return "a multi-stream gated residual has no single residual row to steer";
        }
        if (plan.HiddenSize != Hidden)
        {
            return $"the steering is for a residual of {Hidden}, the model's is {plan.HiddenSize}";
        }
        int visits = plan.Schedule.Count;
        if (MaxTap >= visits)
        {
            return $"tap {MaxTap} is past the model's last visit ({visits - 1})";
        }
        return null;
    }

    /// <summary>The ops at each tap, in order; empty arrays where none.</summary>
    public ResidualOp[][] ByTap(int taps)
    {
        var result = new ResidualOp[taps][];
        for (int t = 0; t < taps; t++)
        {
            result[t] = Ops.Where(o => o.Tap == t).ToArray();
        }
        return result;
    }

    /// <summary>Applies <paramref name="op"/> to one row on the host: the managed runtime's arithmetic. An addend adds
    /// its f32 product <paramref name="scaled"/>; a clamp takes the projection in double and moves the row only when it
    /// is outside the bounds.</summary>
    public static void ApplyRow(Span<float> row, ResidualOp op, float[]? scaled)
    {
        switch (op)
        {
            case ResidualAddend:
                var add = scaled!;
                for (int c = 0; c < row.Length; c++)
                {
                    row[c] += add[c];
                }
                break;
            case ResidualClamp clamp:
                var v = clamp.Direction;
                double p = 0;
                for (int c = 0; c < row.Length; c++)
                {
                    p += (double)row[c] * v[c];
                }
                double lift = Lift(p, clamp.Floor, clamp.Ceiling);
                if (lift != 0)
                {
                    for (int c = 0; c < row.Length; c++)
                    {
                        row[c] = (float)(row[c] + lift * v[c]);
                    }
                }
                break;
        }
    }

    /// <summary>How far along the direction a row of projection <paramref name="p"/> is moved: up to the floor, down
    /// to the ceiling, else 0.</summary>
    public static double Lift(double p, float? floor, float? ceiling) =>
        floor is { } lo && p < lo ? lo - p : ceiling is { } hi && p > hi ? hi - p : 0;

    private static float[] Unit(float[] direction, int tap)
    {
        double norm = Math.Sqrt(direction.Sum(v => (double)v * v));
        if (!(norm > 0) || !double.IsFinite(norm))
        {
            throw new ArgumentException($"tap {tap}: a clamp's direction has no length");
        }
        return direction.Select(v => (float)(v / norm)).ToArray();
    }
}
