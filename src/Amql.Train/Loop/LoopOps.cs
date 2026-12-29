namespace Amql.Train;

/// <summary>
/// The differentiable pieces of a loop adapter (docs/loop-adapter-training.md): the bridge that runs a range of
/// layers again over the residual they left. The residual is <c>streams × hidden</c> wide; every norm and every RMS
/// here is taken per stream (a group of <c>hidden</c> columns). Built from the existing kernels, so each runs on both
/// backends; the gates are computed on the host, in the inference code's own float arithmetic
/// (<c>Amql.Inference.LoopGate.At</c>), so a trained gate is the gate the adapter serves, bit for bit.
///
/// What the RMS matching matches to (the anchor at the entry, the running residual at a mixer) is a constant to the
/// gradient, as in the reference trainer: only the matched value's direction and the gates learn.
/// </summary>
public static class LoopOps
{
    /// <summary>
    /// The gate of one pass, a [1, width] row: <c>tanh(base + byPass[pass] + byLeft[left])</c>, each table [slots, width]
    /// (either may be absent). <paramref name="pass"/> and <paramref name="left"/> are slots already clamped
    /// (<see cref="Slots"/>). The sum is formed in float in that order and <c>tanh</c> taken by <see cref="MathF.Tanh"/>,
    /// as the served gate is. Backward: ∂pre = (1 − g²)·∂g, added to the base and to row <paramref name="pass"/> /
    /// <paramref name="left"/> of the tables.
    /// </summary>
    public static Var Gate(Tape tape, Var bias, Var? byPass, Var? byLeft, int pass, int left)
    {
        var b = tape.Backend;
        int n = bias.Cols;
        if (bias.Rows != 1 || (byPass is not null && byPass.Cols != n) || (byLeft is not null && byLeft.Cols != n))
        {
            throw new ArgumentException($"gate: base {bias.Rows}x{bias.Cols}, tables of {byPass?.Cols} and {byLeft?.Cols} columns");
        }
        if (byPass is not null && (pass < 0 || pass >= byPass.Rows) || byLeft is not null && (left < 0 || left >= byLeft.Rows))
        {
            throw new ArgumentOutOfRangeException(nameof(pass), $"gate slots ({pass}, {left}) of tables with {byPass?.Rows} and {byLeft?.Rows} rows");
        }
        var v = bias.Value.ToArray();
        float[]? rowP = byPass is null ? null : Row(byPass.Value, pass);
        float[]? rowL = byLeft is null ? null : Row(byLeft.Value, left);
        var g = new float[n];
        for (int i = 0; i < n; i++)
        {
            float x = v[i];
            if (rowP is not null)
            {
                x += rowP[i];
            }
            if (rowL is not null)
            {
                x += rowL[i];
            }
            g[i] = MathF.Tanh(x);
        }
        var y = tape.Output(b.Alloc(1, n), bias.RequiresGrad || (byPass?.RequiresGrad ?? false) || (byLeft?.RequiresGrad ?? false));
        b.Upload(y.Value, g);
        tape.Record(y, () =>
        {
            var dy = y.Grad!.ToArray();
            var dpre = new float[n];
            for (int i = 0; i < n; i++)
            {
                dpre[i] = (1f - g[i] * g[i]) * dy[i];
            }
            using var d = b.Alloc(1, n);
            b.Upload(d, dpre);
            if (bias.RequiresGrad)
            {
                b.Axpby(1f, d, 1f, tape.GradOf(bias));
            }
            if (byPass is { RequiresGrad: true })
            {
                using var at = b.Indices([pass]);
                b.EmbeddingBackward(at, d, tape.GradOf(byPass));
            }
            if (byLeft is { RequiresGrad: true })
            {
                using var at = b.Indices([left]);
                b.EmbeddingBackward(at, d, tape.GradOf(byLeft));
            }
        });
        return y;
    }

    private static float[] Row(Tensor table, int row)
    {
        var all = table.ToArray();
        return all.AsSpan(row * table.Cols, table.Cols).ToArray();
    }

    /// <summary>
    /// The gate slots of extra pass <paramref name="pass"/> (1-based: pass 0 is the model) of <paramref name="passes"/>:
    /// (passes run before it, passes still to come after it), each clamped to the trained slots, so more passes than
    /// were trained reuse the last ones. The rule of <c>Amql.Inference.LoopAdapter.SlotsFor</c>.
    /// </summary>
    public static (int Pass, int Left) Slots(int pass, int passes, int slots, int trainedPasses)
    {
        if (pass < 1 || pass >= passes)
        {
            throw new ArgumentOutOfRangeException(nameof(pass), $"pass {pass} of {passes}");
        }
        int cap = Math.Max(0, Math.Min(slots - 1, trainedPasses - 2));
        return (Math.Clamp(pass - 1, 0, cap), Math.Clamp(passes - 1 - pass, 0, cap));
    }

    /// <summary>Each <paramref name="group"/>-wide slice of a row RMS-normalised on its own, times its slice of
    /// <paramref name="weight"/> ([1, x.Cols]): <c>x / √(mean(x²) + eps) ⊙ w</c>.</summary>
    public static Var GroupRmsNorm(Tape tape, Var x, Var weight, int group, double eps) =>
        ScaleRows(tape, Ops.Norm(tape, x, NormKind.Rms, group, null, 0f, null, eps), weight);

    /// <summary>
    /// <c>x ⊙ w</c>, the [1, cols] row <paramref name="w"/> broadcast over every row of <paramref name="x"/> without being
    /// expanded into a matrix (<see cref="IBackend.MulRowBroadcast"/>; <see cref="Ops.MulRow"/> expands it). Backward:
    /// <c>∂x += ∂y ⊙ w</c>, <c>∂w += Σ_rows ∂y ⊙ x</c> (<see cref="IBackend.ColumnDot"/>, summed in double).
    /// </summary>
    public static Var ScaleRows(Tape tape, Var x, Var w)
    {
        var b = tape.Backend;
        int c = x.Cols;
        if (w.Value.Length != c)
        {
            throw new ArgumentException($"row scale of {w.Value.Length} over {c} columns");
        }
        var row = w.Value.Rows == 1 ? w.Value : w.Value.View(1, c);
        var y = tape.Output(b.Alloc(x.Rows, c), x.RequiresGrad || w.RequiresGrad);
        b.MulRowBroadcast(x.Value, row, y.Value, accumulate: false);
        tape.StoreActivation(y.Value);
        if (!tape.Recording || !y.RequiresGrad)
        {
            return y;
        }
        tape.Record(y, () =>
        {
            if (x.RequiresGrad)
            {
                b.MulRowBroadcast(y.Grad!, row, tape.GradOf(x), accumulate: true);
            }
            if (w.RequiresGrad)
            {
                var g = tape.GradOf(w);
                b.ColumnDot(y.Grad!, x.Value, g.Rows == 1 ? g : g.View(1, c), accumulate: true);
            }
        });
        return y;
    }

    /// <summary>
    /// <c>src · rms(reference) / rms(src)</c> per <paramref name="group"/>-wide slice: <paramref name="src"/> rescaled
    /// to the RMS of <paramref name="reference"/>, slice by slice, both RMS taken as <c>√(mean(·²) + eps)</c>. The
    /// reference's RMS is a constant to the gradient (it is read from its value); the gradient reaches
    /// <paramref name="src"/> through its own normalisation.
    /// </summary>
    public static Var RmsMatch(Tape tape, Var src, Tensor reference, int group, double eps)
    {
        if (src.Rows != reference.Rows || src.Cols != reference.Cols)
        {
            throw new ArgumentException($"rms match of {src.Rows}x{src.Cols} to {reference.Rows}x{reference.Cols}");
        }
        var unit = Ops.Norm(tape, src, NormKind.Rms, group, null, 0f, null, eps);
        return Ops.Mul(tape, unit, Var.Constant(GroupRms(tape, reference, group, eps)));
    }

    /// <summary>
    /// The RMS of every <paramref name="group"/>-wide slice of <paramref name="x"/>'s rows, spread over the slice's
    /// columns: [rows, cols], <c>√(mean(x²) + eps)</c>. No gradient; the tape owns the result. (Mean by a product with
    /// a [cols, groups] averaging table, the root by <see cref="IBackend.SignedRoot"/> over positive values.)
    /// </summary>
    public static Tensor GroupRms(Tape tape, Tensor x, int group, double eps)
    {
        var b = tape.Backend;
        int rows = x.Rows, cols = x.Cols;
        if (group <= 0 || cols % group != 0)
        {
            throw new ArgumentException($"groups of {group} over {cols} columns");
        }
        int groups = cols / group;
        using var squares = b.Alloc(rows, cols);
        b.Mul(x, x, squares, accumulate: false);
        var table = new float[cols * groups];
        for (int c = 0; c < cols; c++)
        {
            table[c * groups + c / group] = 1f / group;
        }
        using var average = b.Alloc(cols, groups);
        b.Upload(average, table);
        using var mean = b.Alloc(rows, groups);
        b.Gemm(false, false, rows, groups, cols, 1f, squares, 0, cols, average, 0, groups, 0f, mean, 0, groups);
        using (var floor = b.Alloc(rows, groups))
        {
            b.Fill(floor, (float)eps);
            b.Axpby(1f, floor, 1f, mean);
        }
        using var root = b.Alloc(rows, groups);
        b.SignedRoot(0f, mean, root);
        var spread = tape.Scratch(rows, cols);
        using var map = b.Indices(Enumerable.Range(0, cols).Select(c => c / group).ToArray());
        b.GatherCols(root, map, spread);
        return spread;
    }

    /// <summary>A low-rank read <c>up · (down · x)</c>: <paramref name="down"/> [rank, x.Cols], <paramref name="up"/> [out, rank]
    /// (the layout of <c>Amql.Inference.LoopLowRank</c>).</summary>
    public static Var LowRank(Tape tape, Var x, Var down, Var up) => Ops.Linear(tape, Ops.Linear(tape, x, down), up);

    /// <summary>
    /// The entry of an extra pass: with <c>ns</c>, <c>na</c> the per-stream normed previous exit and anchor,
    /// <c>δ = up·down·[ns, na]</c>, and both <c>ns</c> and <c>δ</c> RMS-matched per stream to the anchor,
    /// <c>anchor + carry ⊙ (match(ns) − anchor) + inject ⊙ match(δ)</c>. The anchor is the residual that entered pass 0,
    /// a constant (the layers below the range are frozen); <paramref name="previous"/> is the residual the pass before
    /// left. Both gates zero give the anchor exactly.
    /// </summary>
    public static Var Entry(Tape tape, Var anchor, Var previous, LoopEntryWeights w, int pass, int left, int group, double eps)
    {
        var ns = GroupRmsNorm(tape, previous, w.PreviousNorm, group, eps);
        var na = GroupRmsNorm(tape, anchor, w.AnchorNorm, group, eps);
        var delta = LowRank(tape, Ops.Concat(tape, ns, na), w.Down, w.Up);
        var carry = Gate(tape, w.Carry.Base, w.Carry.ByPass, w.Carry.ByLeft, pass, left);
        var inject = Gate(tape, w.Inject.Base, w.Inject.ByPass, w.Inject.ByLeft, pass, left);
        var rms = Var.Constant(GroupRms(tape, anchor.Value, group, eps));
        var hat = Ops.Mul(tape, Ops.Norm(tape, ns, NormKind.Rms, group, null, 0f, null, eps), rms);
        var d = Ops.Mul(tape, Ops.Norm(tape, delta, NormKind.Rms, group, null, 0f, null, eps), rms);
        var toward = ScaleRows(tape, Ops.Add(tape, hat, anchor, 1f, -1f), carry);
        return Ops.Add(tape, anchor, Ops.Add(tape, toward, ScaleRows(tape, d, inject)));
    }

    /// <summary>
    /// A cross-pass mixer before one layer of an extra pass: <c>δ = up·down·norm(previous)</c> RMS-matched per stream to
    /// <paramref name="x"/>, then <c>x + scale ⊙ x + gain ⊙ match(δ)</c>. <paramref name="previous"/> is the residual the
    /// pass before left the range with. Both gates zero give <paramref name="x"/> exactly.
    /// </summary>
    public static Var Mix(Tape tape, Var x, Var previous, LoopMixerWeights w, int pass, int left, int group, double eps)
    {
        var delta = LowRank(tape, GroupRmsNorm(tape, previous, w.Norm, group, eps), w.Down, w.Up);
        var gain = Gate(tape, w.Gain.Base, w.Gain.ByPass, w.Gain.ByLeft, pass, left);
        var scale = Gate(tape, w.Scale.Base, w.Scale.ByPass, w.Scale.ByLeft, pass, left);
        var d = RmsMatch(tape, delta, x.Value, group, eps);
        return Ops.Add(tape, x, Ops.Add(tape, ScaleRows(tape, x, scale), ScaleRows(tape, d, gain)));
    }

    /// <summary>
    /// A segment holding layer <paramref name="layer"/>, recomputed in the backward pass: <see cref="Ops.Recompute"/>
    /// itself on a resident model; under streaming the same arithmetic (run untaped, run again taped in the backward)
    /// with the layer's weights made resident in the stream's scope for each run. An untaped caller runs it once.
    /// </summary>
    public static Var Recompute(Tape tape, TrainableModel model, int layer, Var x, Func<Tape, Var, Var> segment)
    {
        if (model.Stream is null)
        {
            return Ops.Recompute(tape, x, segment);
        }
        var b = tape.Backend;
        if (!tape.Recording)
        {
            using (model.LoopScope(layer, backward: false))
            {
                return segment(tape, x);
            }
        }
        Tensor result;
        using (model.LoopScope(layer, backward: false))
        using (var first = new Tape(b) { Recording = false })
        {
            var output = segment(first, Var.Constant(x.Value));
            result = b.Alloc(output.Rows, output.Cols);
            b.Copy(output.Value, result);
        }
        tape.StoreActivation(result);
        var y = tape.Output(result, true);     // parameters inside may want a gradient even when the input does not
        tape.Record(y, () =>
        {
            using var scope = model.LoopScope(layer, backward: true);
            using var again = new Tape(b) { Parent = tape };
            var inner = again.Input(x.Value, x.RequiresGrad);
            var output = segment(again, inner);
            again.Backward(output, rootGrad: y.Grad!);
            if (x.RequiresGrad && inner.Grad is not null)
            {
                b.Axpby(1f, inner.Grad, 1f, tape.GradOf(x));
            }
        });
        return y;
    }

    /// <summary>
    /// <see cref="Ops.Recompute"/> for a segment of two inputs: <paramref name="segment"/> runs untaped in the forward
    /// (only its output is kept) and again, taped, in the backward, adding the gradients of both inputs and of the
    /// parameters it reads. A pass's mixer layer reads the residual and the exit of the pass before.
    /// </summary>
    public static Var Recompute2(Tape tape, TrainableModel model, int layer, Var x, Var y, Func<Tape, Var, Var, Var> segment)
    {
        var b = tape.Backend;
        Tensor result;
        using (model.LoopScope(layer, backward: false))
        using (var first = new Tape(b) { Recording = false })
        {
            var output = segment(first, Var.Constant(x.Value), Var.Constant(y.Value));
            result = b.Alloc(output.Rows, output.Cols);
            b.Copy(output.Value, result);
        }
        tape.StoreActivation(result);
        var z = tape.Output(result, true);     // parameters inside may want a gradient even when neither input does
        tape.Record(z, () =>
        {
            using var scope = model.LoopScope(layer, backward: true);
            using var again = new Tape(b) { Parent = tape };
            var ix = again.Input(x.Value, x.RequiresGrad);
            var iy = again.Input(y.Value, y.RequiresGrad);
            var output = segment(again, ix, iy);
            again.Backward(output, rootGrad: z.Grad!);
            if (x.RequiresGrad && ix.Grad is not null)
            {
                b.Axpby(1f, ix.Grad, 1f, tape.GradOf(x));
            }
            if (y.RequiresGrad && iy.Grad is not null)
            {
                b.Axpby(1f, iy.Grad, 1f, tape.GradOf(y));
            }
        });
        return z;
    }
}

/// <summary>A gate's base [1, width] and its per-slot tables [slots, width] (either may be absent).</summary>
public sealed record LoopGateWeights(Var Base, Var? ByPass, Var? ByLeft);

/// <summary>The entry's norms [1, width], its low-rank read (down [rank, 2·width], up [width, rank]) and its two gates.</summary>
public sealed record LoopEntryWeights(Var PreviousNorm, Var AnchorNorm, Var Down, Var Up, LoopGateWeights Carry, LoopGateWeights Inject);

/// <summary>A mixer's norm [1, width], its low-rank read (down [rank, width], up [width, rank]) and its two gates.</summary>
public sealed record LoopMixerWeights(Var Norm, Var Down, Var Up, LoopGateWeights Gain, LoopGateWeights Scale);
