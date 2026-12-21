namespace Amql.Train;

/// <summary>How a run trains NVFP4 weights natively (docs/training.md, "Native NVFP4 training"), fixed when it starts.</summary>
public sealed record Nvfp4NativeSettings(Nvfp4Residual Residual, Nvfp4Rounding Rounding)
{
    public static Nvfp4NativeSettings Default { get; } = new(Nvfp4Residual.None, Nvfp4Rounding.Stochastic);
}

/// <summary>
/// One unit of a weight trained natively as NVFP4: a block of whole rows (the whole weight, or one expert of a packed
/// stack) with everything its step reads and writes, and nothing else. Its codes, block scales and global are the
/// container's layout; the residual and the optimiser moments sit beside them in their packed forms. A unit's step
/// (<see cref="Nvfp4Step"/>) is a function of the unit and its gradient alone, and <see cref="Save"/> /
/// <see cref="Load"/> move all of its state as bytes, so a unit can live off the device between steps.
/// </summary>
public sealed class Nvfp4Unit : IDisposable
{
    public required int FirstRow { get; init; }
    public required int Rows { get; init; }
    public required int Cols { get; init; }
    public long Elements => (long)Rows * Cols;

    /// <summary>The unit's first element in the whole weight (the draw of an element is keyed by it).</summary>
    public long FirstElement => (long)FirstRow * Cols;

    /// <summary>FP4 E2M1 codes, two to a byte (the even element in the low nibble).</summary>
    public required Tensor Codes { get; init; }

    /// <summary>E4M3 block scales, one byte per 16 elements. Fixed: training does not change them.</summary>
    public required Tensor Scales { get; init; }

    /// <summary>The f32 global (the tensor's, or this expert's amax / denominator).</summary>
    public required float Global { get; init; }

    /// <summary>What the rounding left behind, in steps (with <see cref="Nvfp4Residual"/> other than None).</summary>
    public Tensor? Residual { get; set; }

    /// <summary>The gradient of the step being taken (f32, Rows × Cols): made by the first backward that reaches the
    /// unit, released after the step. A unit no token reached has none, and its step does nothing.</summary>
    public Tensor? Grad { get; set; }

    /// <summary>The optimiser's moments in their packed form (<see cref="StateFormat"/>); null until the unit's first step.</summary>
    public Tensor? M { get; set; }

    public Tensor? V { get; set; }

    public long CodeBytes => Elements / 2;
    public long ScaleBytes => Elements / Nvfp4Codec.Block;

    public static long ResidualBytes(Nvfp4Residual kind, long elements) => kind switch
    {
        Nvfp4Residual.E4M3 => elements,
        Nvfp4Residual.Bf16 => 2 * elements,
        _ => 0,
    };

    /// <summary>The unit's rows [row, row + rows) decoded from the codes alone (what the forward pass reads).</summary>
    public Tensor Decode(IBackend b, int row, int rows) => Decode(b, (long)row * Cols, rows, Cols);

    /// <summary>rows × cols of the unit's elements from element <paramref name="first"/> on (the unit read in another
    /// shape), decoded from the codes alone.</summary>
    public Tensor Decode(IBackend b, long first, int rows, int cols)
    {
        if (first < 0 || first + (long)rows * cols > Elements)
        {
            throw new ArgumentOutOfRangeException(nameof(first), $"elements [{first}, {first + (long)rows * cols}) of a unit of {Elements}");
        }
        var y = b.Alloc(rows, cols);
        b.Nvfp4Decode(Codes, Scales, Global, first, null, Nvfp4Residual.None, y);
        return y;
    }

    public Tensor GradTensor(IBackend b)
    {
        Reached = true;
        return Grad ??= b.Zeros(Rows, Cols);
    }

    /// <summary>A backward reached the unit in the step being taken (<see cref="GradTensor"/> was asked for). Resident,
    /// the same as a gradient existing; streamed, the gradient is a part the stream holds whether or not anything
    /// reached it, and this says whether the unit steps.</summary>
    public bool Reached { get; set; }

    /// <summary>The unit's state as bytes: codes, the residual and both moments (empty when not made yet). The scales
    /// and global do not change and are the container's.</summary>
    public (byte[] Codes, byte[] Residual, byte[] M, byte[] V) Save(Nvfp4Residual residual, StateFormat format)
    {
        long stateBytes = 4 * Nvfp4Codec.PackedFloats(format, Elements);
        return (PackedBytes.Download(Codes, CodeBytes),
            Residual is null ? [] : PackedBytes.Download(Residual, ResidualBytes(residual, Elements)),
            M is null ? [] : PackedBytes.Download(M, stateBytes),
            V is null ? [] : PackedBytes.Download(V, stateBytes));
    }

    /// <summary>Puts state saved by <see cref="Save"/> back. Empty moments (or all zero) leave none made.</summary>
    public void Load(IBackend b, ReadOnlySpan<byte> codes, ReadOnlySpan<byte> residual, ReadOnlySpan<byte> m, ReadOnlySpan<byte> v)
    {
        if (codes.Length != CodeBytes)
        {
            throw new InvalidDataException($"a unit of {Elements} elements given {codes.Length} bytes of codes");
        }
        PackedBytes.Upload(Codes, codes);
        if (Residual is not null && residual.Length > 0)
        {
            PackedBytes.Upload(Residual, residual);
        }
        M?.Dispose();
        V?.Dispose();
        M = m.Length == 0 || !m.ContainsAnyExcept((byte)0) ? null : PackedBytes.Upload(b, m);
        V = v.Length == 0 || !v.ContainsAnyExcept((byte)0) ? null : PackedBytes.Upload(b, v);
        if ((M is null) != (V is null))
        {
            // One moment all zero and the other not: keep both.
            M ??= PackedBytes.Zeros(b, m.Length);
            V ??= PackedBytes.Zeros(b, v.Length);
        }
    }

    public void ReleaseGrad()
    {
        Grad?.Dispose();
        Grad = null;
        Reached = false;
    }

    public void Dispose()
    {
        Codes.Dispose();
        Scales.Dispose();
        Residual?.Dispose();
        Grad?.Dispose();
        M?.Dispose();
        V?.Dispose();
    }
}

/// <summary>
/// A weight trained natively as NVFP4: no f32 copy of it exists between operations. The forward and backward passes
/// decode the rows they read into a scratch tensor (<see cref="Ops.Linear"/>, <see cref="Ops.LinearSlice"/>,
/// <see cref="Ops.MatMul"/>) and release it; the gradient collects in the units the backward reached; the step
/// updates each such unit in place (<see cref="Nvfp4Step"/>).
/// </summary>
public sealed class Nvfp4Native : IDisposable
{
    public required string Key { get; init; }
    public required int Rows { get; init; }
    public required int Cols { get; init; }
    public required IReadOnlyList<Nvfp4Unit> Units { get; init; }

    /// <summary>Mixed into <see cref="Id"/>: zero for a whole weight; for a node's slice of one (tensor parallelism),
    /// set from the slice, so no two slices of a weight draw the same numbers.</summary>
    public ulong Salt { get; init; }

    /// <summary>The weight's id in the draw (<see cref="Nvfp4Codec.WeightId"/> of its key, with <see cref="Salt"/>).</summary>
    public ulong Id => Nvfp4Codec.WeightId(Key) ^ Salt;

    public long Elements => (long)Rows * Cols;

    /// <summary>The unit holding rows [row, row + rows) whole.</summary>
    public Nvfp4Unit UnitOf(int row, int rows)
    {
        foreach (var u in Units)
        {
            if (row >= u.FirstRow && row + rows <= u.FirstRow + u.Rows)
            {
                return u;
            }
        }
        throw new ArgumentException($"'{Key}': rows [{row}, {row + rows}) are not within one of its {Units.Count} units");
    }

    /// <summary>Bytes held on the backend now (codes, scales, residuals, moments, gradients).</summary>
    public long DeviceBytes => Units.Sum(u =>
        (u.Codes.Length + u.Scales.Length + (u.Residual?.Length ?? 0) + (u.Grad?.Length ?? 0) + (u.M?.Length ?? 0) + (u.V?.Length ?? 0)) * 4);

    public void ReleaseGrads()
    {
        foreach (var u in Units)
        {
            u.ReleaseGrad();
        }
    }

    public void Dispose()
    {
        foreach (var u in Units)
        {
            u.Dispose();
        }
    }
}

/// <summary>
/// The step of one native NVFP4 unit, a pure function of the unit (codes, scales, global, residual, moments) and its
/// gradient: the unit is decoded with its residual into a transient f32 tensor, AdamW (with moments f32, BF16 or 8-bit
/// blockwise) moves it, and it is encoded back into the codes (stochastically or to the nearest, keyed by the run's
/// seed, the step and the weight), leaving the new residual. Nothing else is read or written.
/// </summary>
public static class Nvfp4Step
{
    public readonly record struct Hyper(float Lr, float Beta1, float Beta2, float Eps, float WeightDecay, float Bias1, float Bias2);

    public static void AdamW(IBackend b, Nvfp4Unit u, ulong weightId, Nvfp4NativeSettings settings, StateFormat format, Tensor? maps,
        Hyper h, int seed, int step, Tensor stats)
    {
        var g = u.Grad ?? throw new InvalidOperationException("a unit with no gradient takes no step");
        long packed = Nvfp4Codec.PackedFloats(format, u.Elements);
        u.M ??= b.Zeros(1, checked((int)packed));
        u.V ??= b.Zeros(1, checked((int)packed));
        using var w = b.Alloc(u.Rows, u.Cols);
        b.Nvfp4Decode(u.Codes, u.Scales, u.Global, 0, u.Residual, settings.Residual, w);
        if (format == StateFormat.F32)
        {
            b.AdamW(w, g, u.M, u.V, h.Lr, h.Beta1, h.Beta2, h.Eps, h.WeightDecay, h.Bias1, h.Bias2);
        }
        else
        {
            b.AdamWCompact(w, g, u.M, u.V, format, maps ?? throw new ArgumentNullException(nameof(maps)), h.Lr, h.Beta1, h.Beta2, h.Eps,
                h.WeightDecay, h.Bias1, h.Bias2);
        }
        // E2M1 has no NaN or infinity: a value that is not finite would land on a code (and the host's and the device's
        // encoders need not pick the same one). Refused here, on both, before anything is encoded.
        if (!double.IsFinite(b.SumSquares(w)))
        {
            throw new InvalidOperationException($"native NVFP4 step {step}: the unit of rows [{u.FirstRow}, {u.FirstRow + u.Rows}) of weight " +
                                                $"{weightId:X16} came out not finite; its codes are left as they were");
        }
        b.Nvfp4Encode(w, u.Codes, u.Scales, u.Global, 0, u.Residual, settings.Residual, settings.Rounding,
            Nvfp4Codec.Key(seed, step, weightId), u.FirstElement, stats);
    }
}
