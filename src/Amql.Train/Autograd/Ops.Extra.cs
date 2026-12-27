namespace Amql.Train;

/// <summary>
/// The operations of the architectures beyond the plain decoder: depth mixes,
/// routed experts, conditioned attention, hyper-connections and the n-gram
/// embedding. Most are built from the existing kernels; the rest call the
/// kernels of IBackend.Extra.cs.
/// </summary>
public static partial class Ops
{
    /// <summary>y = x·W: x [n, k], W [k, m] (a table read as it is stored, not transposed).</summary>
    public static Var MatMul(Tape tape, Var x, Var w)
    {
        var b = tape.Backend;
        int n = x.Rows, k = x.Cols, m = w.Cols;
        if (w.Rows != k)
        {
            throw new ArgumentException($"matmul: input width {k}, table {w.Rows}x{w.Cols}");
        }
        var y = tape.Output(b.Alloc(n, m), Any(x, w));
        using (var wv = WeightRows.Read(b, w, 0, k))
        {
            b.Gemm(false, false, n, m, k, 1f, x.Value, 0, k, wv.Tensor, wv.Offset, m, 0f, y.Value, 0, m);
        }
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
        {
            if (x.RequiresGrad)
            {
                using var wv = WeightRows.Read(b, w, 0, k);
                b.Gemm(false, true, n, k, m, 1f, y.Grad!, 0, m, wv.Tensor, wv.Offset, m, 1f, tape.GradOf(x), 0, k);
            }
            if (w.RequiresGrad)
            {
                var (gw, go) = WeightRows.Grad(tape, w, 0, k);
                b.Gemm(true, false, k, m, n, 1f, x.Value, 0, k, y.Grad!, 0, m, 1f, gw, go, m);
            }
        });
        return y;
    }

    /// <summary>y = x·W[start .. start + rows)ᵀ: a block of a weight's rows (one expert of a
    /// stacked tensor, one row of a query table).</summary>
    public static Var LinearSlice(Tape tape, Var x, Var w, int start, int rows)
    {
        var b = tape.Backend;
        int n = x.Rows, k = x.Cols;
        if (w.Cols != k || start + rows > w.Rows)
        {
            throw new ArgumentException($"linear slice: input width {k}, rows [{start}, {start + rows}) of {w.Rows}x{w.Cols}");
        }
        var y = tape.Output(b.Alloc(n, rows), Any(x, w));
        using (var wv = WeightRows.Read(b, w, start, rows))
        {
            b.Gemm(false, true, n, rows, k, 1f, x.Value, 0, k, wv.Tensor, wv.Offset, k, 0f, y.Value, 0, rows);
        }
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
        {
            if (x.RequiresGrad)
            {
                using var wv = WeightRows.Read(b, w, start, rows);
                b.Gemm(false, false, n, k, rows, 1f, y.Grad!, 0, rows, wv.Tensor, wv.Offset, k, 1f, tape.GradOf(x), 0, k);
            }
            if (w.RequiresGrad)
            {
                var (gw, go) = WeightRows.Grad(tape, w, start, rows);
                b.Gemm(true, false, rows, k, n, 1f, y.Grad!, 0, rows, x.Value, 0, k, 1f, gw, go, k);
            }
        });
        return y;
    }

    /// <summary>The columns of every part side by side.</summary>
    public static Var Concat(Tape tape, params Var[] parts)
    {
        var b = tape.Backend;
        int n = parts[0].Rows;
        int width = parts.Sum(p => p.Cols);
        var y = tape.Output(b.Zeros(n, width), Any(parts));
        var maps = new IndexTensor[parts.Length];
        int at = 0;
        for (int i = 0; i < parts.Length; i++)
        {
            maps[i] = tape.Own(b.Indices(Enumerable.Range(at, parts[i].Cols).ToArray()));
            b.ScatterColsAdd(parts[i].Value, maps[i], y.Value);
            at += parts[i].Cols;
        }
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
        {
            for (int i = 0; i < parts.Length; i++)
            {
                if (parts[i].RequiresGrad)
                {
                    using var part = b.Alloc(n, parts[i].Cols);
                    b.GatherCols(y.Grad!, maps[i], part);
                    b.Axpby(1f, part, 1f, tape.GradOf(parts[i]));
                }
            }
        });
        return y;
    }

    /// <summary>Each row of x times the row vector (w + offset): w [1, x.Cols].</summary>
    public static Var MulRow(Tape tape, Var x, Var w, float offset = 0f)
    {
        var b = tape.Backend;
        int n = x.Rows, c = x.Cols;
        if (w.Value.Length != c)
        {
            throw new ArgumentException($"row scale of {w.Value.Length} over {c} columns");
        }
        var wRow = w.Value.Rows == 1 ? w.Value : w.Value.View(1, c);
        var expanded = b.Alloc(n, c);
        using (var zeros = b.Indices(new int[n]))
        {
            b.Embedding(wRow, zeros, expanded);
        }
        if (offset != 0f)
        {
            using var shift = b.Alloc(n, c);
            b.Fill(shift, offset);
            b.Axpby(1f, shift, 1f, expanded);
        }
        var y = tape.Output(b.Alloc(n, c), Any(x, w));
        b.Mul(x.Value, expanded, y.Value, accumulate: false);
        tape.StoreActivation(y.Value);
        if (!Keeps(tape, y))
        {
            expanded.Dispose();
            return y;
        }
        tape.Record(y, () =>
        {
            if (x.RequiresGrad)
            {
                b.Mul(y.Grad!, expanded, tape.GradOf(x), accumulate: true);
            }
            if (w.RequiresGrad)
            {
                using var prod = b.Alloc(n, c);
                b.Mul(y.Grad!, x.Value, prod, accumulate: false);
                var g = tape.GradOf(w);
                b.SumRows(prod, g.Rows == 1 ? g : g.View(1, c));
            }
        }, expanded);
        return y;
    }

    /// <summary>A one-column x repeated across <paramref name="width"/> columns.</summary>
    public static Var BroadcastCol(Tape tape, Var x, int width)
    {
        if (x.Cols != 1)
        {
            throw new ArgumentException($"broadcast of a {x.Cols}-column value");
        }
        return GatherCols(tape, x, tape.Own(tape.Backend.Indices(new int[width])));
    }

    /// <summary>Σ over parts of each part's rows added into rows <c>idx</c> of an
    /// [rows, cols] zero matrix (the inverse of picking rows).</summary>
    public static Var ScatterRows(Tape tape, IReadOnlyList<(Var Part, IndexTensor Rows)> parts, int rows, int cols)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Zeros(rows, cols), Any(parts.Select(p => p.Part).ToArray()));
        foreach (var (part, idx) in parts)
        {
            b.EmbeddingBackward(idx, part.Value, y.Value);
        }
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
        {
            foreach (var (part, idx) in parts)
            {
                if (part.RequiresGrad)
                {
                    using var picked = b.Alloc(part.Rows, cols);
                    b.Embedding(y.Grad!, idx, picked);
                    b.Axpby(1f, picked, 1f, tape.GradOf(part));
                }
            }
        });
        return y;
    }

    /// <summary>Softmax over each row.</summary>
    public static Var RowSoftmax(Tape tape, Var x)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.RowSoftmax(x.Value, y.Value);
        tape.Record(y, () => b.RowSoftmaxBackward(y.Value, y.Grad!, tape.GradOf(x)));
        return y;
    }

    /// <summary>Each row of <paramref name="width"/> scaled down to length <paramref name="threshold"/> when longer.</summary>
    public static Var Clip(Tape tape, Var x, int width, double threshold)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.ClipForward(width, (float)threshold, x.Value, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.ClipBackward(width, (float)threshold, x.Value, y.Grad!, tape.GradOf(x)));
        return y;
    }

    /// <summary>Each row divided by its sum plus <paramref name="eps"/>.</summary>
    public static Var SumNormalize(Tape tape, Var x, float eps)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.SumNormalizeForward(eps, x.Value, y.Value);
        tape.Record(y, () => b.SumNormalizeBackward(eps, x.Value, y.Grad!, tape.GradOf(x)));
        return y;
    }

    /// <summary>Keys or values as an inference engine stores them (<see cref="KvRounding"/>), [rows, heads·headDim].
    /// The gradient passes straight through: the rounding's own derivative is zero almost everywhere,
    /// so the gradient is that of the values before it, taken at the rounded ones.</summary>
    public static Var KvRound(Tape tape, Var x, KvRounding format, int heads, int headDim)
    {
        if (format == KvRounding.F32)
        {
            return x;
        }
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.KvRound(format, heads, headDim, x.Value, y.Value);
        tape.Record(y, () => b.Axpby(1f, y.Grad!, 1f, tape.GradOf(x)));
        return y;
    }

    /// <summary>sign(x)·√max(|x|, floor).</summary>
    public static Var SignedRoot(Tape tape, Var x, float floor)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.SignedRoot(floor, x.Value, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.SignedRootBackward(floor, x.Value, y.Grad!, tape.GradOf(x)));
        return y;
    }

    /// <summary>The depthwise causal convolution with token-dependent taps (see
    /// <see cref="IBackend.DynamicConvForward"/>): taps [kernel, channels], dyn [rows, heads·kernel].</summary>
    public static Var DynamicConv(Tape tape, Var x, Var taps, Var dyn, int batch, int seq, int kernel, int heads)
    {
        var b = tape.Backend;
        int channels = x.Cols;
        var y = tape.Output(b.Alloc(x.Rows, channels), Any(x, taps, dyn));
        b.DynamicConvForward(batch, seq, channels, kernel, heads, x.Value, taps.Value, dyn.Value, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.DynamicConvBackward(batch, seq, channels, kernel, heads, x.Value, taps.Value, dyn.Value, y.Grad!,
            GradOrScratch(tape, x), GradOrScratch(tape, taps), GradOrScratch(tape, dyn)));
        return y;
    }

    /// <summary>The dilated depthwise causal convolution (see <see cref="IBackend.DilatedConvForward"/>): w [channels, kernel].</summary>
    public static Var DilatedConv(Tape tape, Var x, Var w, int batch, int seq, int kernel, int dilation)
    {
        var b = tape.Backend;
        int channels = x.Cols;
        var y = tape.Output(b.Alloc(x.Rows, channels), Any(x, w));
        b.DilatedConvForward(batch, seq, channels, kernel, dilation, x.Value, w.Value, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.DilatedConvBackward(batch, seq, channels, kernel, dilation, x.Value, w.Value, y.Grad!,
            GradOrScratch(tape, x), GradOrScratch(tape, w)));
        return y;
    }

    /// <summary>Softmax attention with a relative score bias profile ([rows, QHeads·extent])
    /// and sink logits ([rows, QHeads]), either of which may be absent.</summary>
    public static Var AttentionEx(Tape tape, Var q, Var k, Var v, AttentionShape s, Var? profile, int extent, Var? sinks)
    {
        var b = tape.Backend;
        if (s.Queries > 0 && s.Queries != s.Seq)
        {
            throw new NotSupportedException("biased attention queries every row (AttentionShape.Queries is not supported here)");
        }
        var o = tape.Output(b.Alloc(q.Rows, s.QDim), Any(q, k, v, profile, sinks));
        int probRows = s.Batch * s.QHeads * s.Seq;
        var probs = b.Alloc(probRows, s.Seq);
        Tensor? capped = s.Softcap > 0 ? b.Alloc(probRows, s.Seq) : null;
        b.AttentionExForward(s, q.Value, k.Value, v.Value, o.Value, probs, capped, profile?.Value, extent, sinks?.Value);
        tape.StoreActivation(o.Value);
        if (!Keeps(tape, o))
        {
            probs.Dispose();
            capped?.Dispose();
            return o;
        }
        tape.StoreActivation(probs);
        tape.Record(o, () => b.AttentionExBackward(s, q.Value, k.Value, v.Value, probs, capped, o.Grad!,
            GradOrScratch(tape, q), GradOrScratch(tape, k), GradOrScratch(tape, v),
            profile is { RequiresGrad: true } ? tape.GradOf(profile) : null, extent,
            sinks is { RequiresGrad: true } ? tape.GradOf(sinks) : null),
            capped is null ? new[] { probs } : new[] { probs, capped });
        return o;
    }
}

/// <summary>
/// The rows of a weight a product reads: the weight's own storage at their offset, or, for a weight held natively as
/// NVFP4 (<see cref="Var.Native"/>), those rows decoded into a scratch tensor freed when the read is disposed. And
/// where their gradient goes: the weight's gradient at their offset, or the gradient of the unit holding them.
/// </summary>
internal readonly struct WeightRows : IDisposable
{
    private readonly bool _owned;

    private WeightRows(Tensor tensor, long offset, bool owned)
    {
        Tensor = tensor;
        Offset = offset;
        _owned = owned;
    }

    public Tensor Tensor { get; }
    public long Offset { get; }

    public static WeightRows Read(IBackend b, Var w, int row, int rows)
    {
        if (w.Native is not { } native)
        {
            return new WeightRows(w.Value, (long)row * w.Cols, false);
        }
        var (unit, first) = Locate(w, native, row, rows);
        return new WeightRows(unit.Decode(b, first, rows, w.Cols), 0, true);
    }

    public static (Tensor Grad, long Offset) Grad(Tape tape, Var w, int row, int rows)
    {
        if (w.Native is not { } native)
        {
            return (tape.GradOf(w), (long)row * w.Cols);
        }
        var (unit, first) = Locate(w, native, row, rows);
        return (unit.GradTensor(tape.Backend), first);
    }

    /// <summary>The unit holding rows [row, row + rows) of <paramref name="w"/> and the element they start at in it. Read
    /// in the weight's own shape, by its units' rows; read in another (one unit only, ParameterSet.ViewOf), by element.</summary>
    private static (Nvfp4Unit Unit, long First) Locate(Var w, Nvfp4Native native, int row, int rows)
    {
        if (w.Cols == native.Cols)
        {
            var unit = native.UnitOf(row, rows);
            return (unit, (long)(row - unit.FirstRow) * w.Cols);
        }
        var only = native.Units[0];
        long first = (long)row * w.Cols;
        if (native.Units.Count != 1 || row < 0 || first + (long)rows * w.Cols > only.Elements)
        {
            throw new ArgumentException($"'{native.Key}': rows [{row}, {row + rows}) of {w.Cols} columns are not within its one unit");
        }
        return (only, first);
    }

    public void Dispose()
    {
        if (_owned)
        {
            Tensor.Dispose();
        }
    }
}
