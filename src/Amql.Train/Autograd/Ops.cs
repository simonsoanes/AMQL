namespace Amql.Train;

/// <summary>
/// The differentiable operations a model is built from. Each runs its forward
/// kernel, and when an input wants a gradient (and the tape records), keeps what
/// its backward needs and records the matching backward kernels. What it keeps is
/// freed as soon as that backward has run.
/// </summary>
public static partial class Ops
{
    private static bool Any(params Var?[] vars)
    {
        foreach (var v in vars)
        {
            if (v is not null && v.RequiresGrad)
            {
                return true;
            }
        }
        return false;
    }

    private static bool Keeps(Tape tape, Var y) => tape.Recording && y.RequiresGrad;

    /// <summary>The gradient of <paramref name="v"/>, or a throwaway when none is wanted.</summary>
    private static Tensor GradOrScratch(Tape tape, Var v) =>
        v.RequiresGrad ? tape.GradOf(v) : tape.ScratchZeros(v.Rows, v.Cols);

    /// <summary>y = x·Wᵀ (+ bias): x [n, in], W [out, in] (the checkpoint's own layout).
    /// <paramref name="outRows"/> limits the product to W's first rows.</summary>
    public static Var Linear(Tape tape, Var x, Var w, Var? bias = null, int? outRows = null)
    {
        var b = tape.Backend;
        int n = x.Rows;
        int k = x.Cols;
        int o = outRows ?? w.Rows;
        if (w.Cols != k)
        {
            throw new ArgumentException($"linear: input width {k}, weight {w.Rows}x{w.Cols}");
        }
        var y = tape.Output(b.Alloc(n, o), Any(x, w, bias));
        using (var wv = WeightRows.Read(b, w, 0, o))
        {
            b.Gemm(false, true, n, o, k, 1f, x.Value, 0, k, wv.Tensor, wv.Offset, k, 0f, y.Value, 0, o);
        }
        if (bias is not null)
        {
            b.AddRowVector(y.Value, bias.Value);
        }
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
        {
            var dy = y.Grad!;
            if (x.RequiresGrad)
            {
                // dx += dy·W
                using var wv = WeightRows.Read(b, w, 0, o);
                b.Gemm(false, false, n, k, o, 1f, dy, 0, o, wv.Tensor, wv.Offset, k, 1f, tape.GradOf(x), 0, k);
            }
            if (w.RequiresGrad)
            {
                // dW += dyᵀ·x
                var (gw, go) = WeightRows.Grad(tape, w, 0, o);
                b.Gemm(true, false, o, k, n, 1f, dy, 0, o, x.Value, 0, k, 1f, gw, go, k);
            }
            if (bias is { RequiresGrad: true })
            {
                b.SumRows(dy, tape.GradOf(bias));
            }
        });
        return y;
    }

    /// <summary>a·x + c·z.</summary>
    public static Var Add(Tape tape, Var x, Var z, float a = 1f, float c = 1f)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x, z));
        b.Copy(z.Value, y.Value);
        b.Axpby(a, x.Value, c, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
        {
            if (x.RequiresGrad)
            {
                b.Axpby(a, y.Grad!, 1f, tape.GradOf(x));
            }
            if (z.RequiresGrad)
            {
                b.Axpby(c, y.Grad!, 1f, tape.GradOf(z));
            }
        });
        return y;
    }

    public static Var Scale(Tape tape, Var x, float s)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.Copy(x.Value, y.Value);
        b.Axpby(0f, x.Value, s, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.Axpby(s, y.Grad!, 1f, tape.GradOf(x)));
        return y;
    }

    public static Var Mul(Tape tape, Var x, Var z)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x, z));
        b.Mul(x.Value, z.Value, y.Value, accumulate: false);
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
        {
            if (x.RequiresGrad)
            {
                b.Mul(y.Grad!, z.Value, tape.GradOf(x), accumulate: true);
            }
            if (z.RequiresGrad)
            {
                b.Mul(y.Grad!, x.Value, tape.GradOf(z), accumulate: true);
            }
        });
        return y;
    }

    public static Var Act(Tape tape, ActKind kind, Var x)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.Act(kind, x.Value, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.ActBackward(kind, x.Value, y.Grad!, tape.GradOf(x)));
        return y;
    }

    /// <summary>act(g) ⊙ u.</summary>
    public static Var Glu(Tape tape, ActKind kind, Var g, Var u)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(g.Rows, g.Cols), Any(g, u));
        b.Glu(kind, g.Value, u.Value, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.GluBackward(kind, g.Value, u.Value, y.Grad!, GradOrScratch(tape, g), GradOrScratch(tape, u)));
        return y;
    }

    public static Var Softcap(Tape tape, Var x, float cap)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.Softcap(cap, x.Value, y.Value);
        tape.Record(y, () => b.SoftcapBackward(cap, y.Value, y.Grad!, tape.GradOf(x)));
        return y;
    }

    /// <summary>The same values seen as another shape (no copy).</summary>
    public static Var Reshape(Tape tape, Var x, int rows, int cols)
    {
        var b = tape.Backend;
        var y = tape.Adopt(new Var(x.Value.View(rows, cols), x.RequiresGrad && tape.Recording));
        tape.Record(y, () => b.Axpby(1f, y.Grad!.View(x.Rows, x.Cols), 1f, tape.GradOf(x)));
        return y;
    }

    /// <summary>y[r, j] = x[r, map[j]] — column ranges, head splits, repeated heads.</summary>
    public static Var GatherCols(Tape tape, Var x, IndexTensor map)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, map.Length), Any(x));
        b.GatherCols(x.Value, map, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.ScatterColsAdd(y.Grad!, map, tape.GradOf(x)));
        return y;
    }

    /// <summary>y[i, :] = table[ids[i], :] — token embedding, or picking rows.</summary>
    public static Var Rows(Tape tape, Var table, IndexTensor ids)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(ids.Length, table.Cols), Any(table));
        b.Embedding(table.Value, ids, y.Value);
        tape.StoreActivation(y.Value);
        tape.Record(y, () => b.EmbeddingBackward(ids, y.Grad!, tape.GradOf(table)));
        return y;
    }

    /// <summary>A norm over rows of <paramref name="width"/> (a per-head norm has width = head dim).</summary>
    public static Var Norm(Tape tape, Var x, NormKind kind, int width, Var? w, float offset, Var? bias, double eps)
    {
        var b = tape.Backend;
        int rows = (int)(x.Value.Length / width);
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x, w, bias));
        var stats = b.Alloc(rows, 2);
        b.NormForward(kind, width, x.Value, w?.Value, offset, bias?.Value, (float)eps, y.Value, stats);
        if (!Keeps(tape, y))
        {
            stats.Dispose();
            return y;
        }
        tape.Record(y, () => b.NormBackward(kind, width, x.Value, w?.Value, offset, stats, y.Grad!, GradOrScratch(tape, x),
            w is { RequiresGrad: true } ? tape.GradOf(w) : null,
            bias is { RequiresGrad: true } ? tape.GradOf(bias) : null), stats);
        return y;
    }

    public static Var L2Norm(Tape tape, Var x, int width, double eps)
    {
        var b = tape.Backend;
        int rows = (int)(x.Value.Length / width);
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        var stats = b.Alloc(rows, 1);
        b.L2NormForward(width, x.Value, (float)eps, y.Value, stats);
        if (!Keeps(tape, y))
        {
            stats.Dispose();
            return y;
        }
        tape.Record(y, () => b.L2NormBackward(width, y.Value, stats, y.Grad!, tape.GradOf(x)), stats);
        return y;
    }

    public static Var GatedRmsNorm(Tape tape, Var x, Var z, Var w, int width, double eps, bool sigmoidGate)
    {
        var b = tape.Backend;
        int rows = (int)(x.Value.Length / width);
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x, z, w));
        var stats = b.Alloc(rows, 1);
        b.GatedRmsNormForward(width, x.Value, z.Value, w.Value, (float)eps, sigmoidGate, y.Value, stats);
        if (!Keeps(tape, y))
        {
            stats.Dispose();
            return y;
        }
        tape.Record(y, () => b.GatedRmsNormBackward(width, x.Value, z.Value, w.Value, sigmoidGate, stats, y.Grad!,
            GradOrScratch(tape, x), GradOrScratch(tape, z), GradOrScratch(tape, w)), stats);
        return y;
    }

    public static Var Rope(Tape tape, Var x, RopeTable table, IndexTensor positions, int heads)
    {
        var b = tape.Backend;
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.Rope(x.Value, positions, table.Partner, table.Self, table.Other, heads, table.HeadDim, y.Value, transpose: false);
        tape.StoreActivation(y.Value);
        tape.Record(y, () =>
            b.Rope(y.Grad!, positions, table.Partner, table.Self, table.Other, heads, table.HeadDim, tape.GradOf(x), transpose: true));
        return y;
    }

    public static Var Attention(Tape tape, Var q, Var k, Var v, AttentionShape s)
    {
        var b = tape.Backend;
        if (q.Rows != s.Batch * s.QueryRows || k.Rows != s.Batch * s.Seq || v.Rows != k.Rows)
        {
            throw new ArgumentException($"attention of {s.Batch} sequences of {s.Seq} rows ({s.QueryRows} queried) given {q.Rows} query rows and {k.Rows} key rows");
        }
        var o = tape.Output(b.Alloc(q.Rows, s.QDim), Any(q, k, v));
        int probRows = s.Batch * s.QHeads * s.QueryRows;
        var probs = b.Alloc(probRows, s.Seq);
        Tensor? capped = s.Softcap > 0 ? b.Alloc(probRows, s.Seq) : null;
        b.AttentionForward(s, q.Value, k.Value, v.Value, o.Value, probs, capped);
        tape.StoreActivation(o.Value);
        if (!Keeps(tape, o))
        {
            probs.Dispose();
            capped?.Dispose();
            return o;
        }
        tape.StoreActivation(probs);
        tape.Record(o, () => b.AttentionBackward(s, q.Value, k.Value, v.Value, probs, capped, o.Grad!,
            GradOrScratch(tape, q), GradOrScratch(tape, k), GradOrScratch(tape, v)),
            capped is null ? new[] { probs } : new[] { probs, capped });
        return o;
    }

    public static Var CausalConv(Tape tape, Var x, Var w, Var? bias, int batch, int seq, int kernel, bool silu)
    {
        var b = tape.Backend;
        int channels = x.Cols;
        var y = tape.Output(b.Alloc(x.Rows, channels), Any(x, w, bias));
        Tensor? pre = silu ? b.Alloc(x.Rows, channels) : null;
        b.CausalConvForward(batch, seq, channels, kernel, x.Value, w.Value, bias?.Value, silu, y.Value, pre);
        tape.StoreActivation(y.Value);
        if (!Keeps(tape, y))
        {
            pre?.Dispose();
            return y;
        }
        tape.Record(y, () => b.CausalConvBackward(batch, seq, channels, kernel, x.Value, w.Value, silu, pre, y.Grad!,
            GradOrScratch(tape, x), GradOrScratch(tape, w), bias is { RequiresGrad: true } ? tape.GradOf(bias) : null),
            pre is null ? Array.Empty<Tensor>() : new[] { pre });
        return y;
    }

    /// <summary>The decay g and write strength β of the delta rule from their projections.
    /// One backward serves both; it is recorded on g, which the recurrence reads first, so
    /// it runs after the recurrence's backward has given both their gradients.</summary>
    public static (Var G, Var Beta) DeltaGates(Tape tape, Var a, Var bProj, Var aLog, Var dtBias, int heads)
    {
        var b = tape.Backend;
        bool wants = Any(a, bProj, aLog, dtBias);
        var beta = tape.Output(b.Alloc(a.Rows, a.Cols), wants);
        var g = tape.Output(b.Alloc(a.Rows, a.Cols), wants);
        b.DeltaGatesForward(heads, a.Value, bProj.Value, aLog.Value, dtBias.Value, g.Value, beta.Value);
        tape.Record(g, () => b.DeltaGatesBackward(heads, a.Value, aLog.Value, dtBias.Value, g.Value, beta.Value,
            g.Grad!, beta.Grad ?? tape.ScratchZeros(beta.Rows, beta.Cols),
            GradOrScratch(tape, a), GradOrScratch(tape, bProj), GradOrScratch(tape, aLog), GradOrScratch(tape, dtBias)));
        return (g, beta);
    }

    public static Var Delta(Tape tape, Var q, Var k, Var v, Var g, Var beta, DeltaShape s)
    {
        var b = tape.Backend;
        int multiple = b.DeltaValueMultiple;
        if (s.ValueDim % multiple != 0)
        {
            // The backend takes value heads in multiples of `multiple` columns: widen each head with copies of
            // its first column and keep only the real columns of the output. Every value column has its own
            // state column, so the extra ones never touch the real outputs; the dropped outputs get no
            // gradient, so their columns give none back to q, k, v, g or β.
            int wide = (s.ValueDim + multiple - 1) / multiple * multiple;
            var widen = new int[s.Heads * wide];
            var narrow = new int[s.Heads * s.ValueDim];
            for (int h = 0; h < s.Heads; h++)
            {
                for (int c = 0; c < wide; c++)
                {
                    widen[h * wide + c] = h * s.ValueDim + (c < s.ValueDim ? c : 0);
                }
                for (int c = 0; c < s.ValueDim; c++)
                {
                    narrow[h * s.ValueDim + c] = h * wide + c;
                }
            }
            var wideV = GatherCols(tape, v, tape.Own(b.Indices(widen)));
            var wideO = Delta(tape, q, k, wideV, g, beta, s with { ValueDim = wide });
            return GatherCols(tape, wideO, tape.Own(b.Indices(narrow)));
        }
        var o = tape.Output(b.Alloc(q.Rows, s.Heads * s.ValueDim), Any(q, k, v, g, beta));
        int cpRows = s.Batch * s.Chunks * s.Heads;
        var checkpoints = b.Alloc(cpRows, s.KeyDim * s.ValueDim);
        b.DeltaForward(s, q.Value, k.Value, v.Value, g.Value, beta.Value, o.Value, checkpoints);
        if (!Keeps(tape, o))
        {
            checkpoints.Dispose();
            return o;
        }
        tape.Record(o, () => b.DeltaBackward(s, q.Value, k.Value, v.Value, g.Value, beta.Value, checkpoints, o.Grad!,
            GradOrScratch(tape, q), GradOrScratch(tape, k), GradOrScratch(tape, v),
            // The gates' gradients always exist: their backward reads both.
            tape.GradOf(g), tape.GradOf(beta)), checkpoints);
        return o;
    }

    /// <summary>
    /// Runs <paramref name="segment"/> without keeping its activations and, in the
    /// backward pass, runs it again to back-propagate through it: activation
    /// memory for one segment at a time instead of all of them.
    /// </summary>
    public static Var Recompute(Tape tape, Var x, Func<Tape, Var, Var> segment)
    {
        var b = tape.Backend;
        if (!tape.Recording)
        {
            // A forward only (an evaluation): the segment's intermediates are freed with its own tape, so a whole
            // model's forward holds one layer's at a time, as training does.
            using var only = new Tape(b) { Recording = false };
            var output = segment(only, Var.Constant(x.Value));
            var kept = b.Alloc(output.Rows, output.Cols);
            b.Copy(output.Value, kept);
            tape.StoreActivation(kept);
            return tape.Output(kept, false);
        }
        Tensor result;
        using (var first = new Tape(b) { Recording = false })
        {
            var output = segment(first, Var.Constant(x.Value));
            result = b.Alloc(output.Rows, output.Cols);
            b.Copy(output.Value, result);
        }
        var y = tape.Output(result, true);
        tape.StoreActivation(result);
        tape.Record(y, () =>
        {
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
}

public static partial class Ops
{
    /// <summary>
    /// A block drafter's attention over whole sequences (<see cref="BlockAttentionShape"/>): each anchor's block queries
    /// against the context keys its window reaches and its block's own keys, read in place from <paramref name="kc"/>,
    /// <paramref name="vc"/> (row = position) and <paramref name="kb"/>, <paramref name="vb"/>. It keeps each row and
    /// head's log-sum-exp for the backward, not the probabilities.
    /// </summary>
    public static Var BlockAttention(Tape tape, Var q, Var kc, Var vc, Var kb, Var vb, IndexTensor anchors, BlockAttentionShape s)
    {
        var b = tape.Backend;
        var o = tape.Output(b.Alloc(q.Rows, s.QDim), Any(q, kc, vc, kb, vb));
        var lse = b.Alloc(q.Rows, s.QHeads);
        b.BlockAttentionForward(s, q.Value, kc.Value, vc.Value, kb.Value, vb.Value, anchors, o.Value, lse);
        tape.StoreActivation(o.Value);
        if (!Keeps(tape, o))
        {
            lse.Dispose();
            return o;
        }
        tape.Record(o, () => b.BlockAttentionBackward(s, q.Value, kc.Value, vc.Value, kb.Value, vb.Value, anchors, o.Value, lse, o.Grad!,
            GradOrScratch(tape, q), GradOrScratch(tape, kc), GradOrScratch(tape, vc), GradOrScratch(tape, kb), GradOrScratch(tape, vb)),
            new[] { lse });
        return o;
    }
}
