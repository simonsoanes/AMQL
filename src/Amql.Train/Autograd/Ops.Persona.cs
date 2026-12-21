namespace Amql.Train;

// ── the residual at a tap: a constant row added, a loss read (docs/persona-vectors.md, section 4) ─────────────────

public static partial class Ops
{
    /// <summary>
    /// y = x + <paramref name="row"/> on every row of x, or with <paramref name="rowMask"/> ([x.Rows, 1] of 0 and 1)
    /// on the rows marked 1 only: a constant offset of the residual (preventative steering, counter-steering). The row
    /// takes no gradient; dx = dy. Masked, the addend is m·row (a product of one term), so a row marked 1 is x + row
    /// exactly as unmasked.
    /// </summary>
    public static Var AddRow(Tape tape, Var x, Tensor row, Tensor? rowMask = null)
    {
        var b = tape.Backend;
        if (row.Rows != 1 || row.Cols != x.Cols)
        {
            throw new ArgumentException($"add row: a row of {row.Rows}x{row.Cols} for a residual {x.Cols} wide");
        }
        if (rowMask is not null && (rowMask.Rows != x.Rows || rowMask.Cols != 1))
        {
            throw new ArgumentException($"add row: a mask of {rowMask.Rows}x{rowMask.Cols} for {x.Rows} rows");
        }
        var y = tape.Output(b.Alloc(x.Rows, x.Cols), Any(x));
        b.Copy(x.Value, y.Value);
        if (rowMask is null)
        {
            b.AddRowVector(y.Value, row);
        }
        else
        {
            // y += m·row: [rows, 1]·[1, cols], one product a value, so 1·r + x and 0·r + x round as r + x and x.
            b.Gemm(false, false, x.Rows, x.Cols, 1, 1f, rowMask, 0, 1, row, 0, x.Cols, 1f, y.Value, 0, x.Cols);
        }
        tape.Record(y, () => b.Axpby(1f, y.Grad!, 1f, tape.GradOf(x)));
        return y;
    }

    /// <summary>
    /// A tap: y is x (the same values, no copy) and, in the backward pass, dx = dy + <paramref name="side"/>: the
    /// gradient of a loss read from x here (the activation loss), seeded into dy when the forward runs, so it goes
    /// down the stack with whatever the layers above give and is there even when nothing above is run (a pass that
    /// stops at its highest tap). <paramref name="side"/> is read now; the caller keeps ownership.
    /// </summary>
    public static Var Tap(Tape tape, Var x, Tensor? side)
    {
        var b = tape.Backend;
        var y = tape.Adopt(new Var(x.Value.View(x.Rows, x.Cols), x.RequiresGrad && tape.Recording));
        if (side is not null && y.RequiresGrad)
        {
            if (side.Rows != x.Rows || side.Cols != x.Cols)
            {
                throw new ArgumentException($"tap: a gradient of {side.Rows}x{side.Cols} for a residual {x.Rows}x{x.Cols}");
            }
            b.Axpby(1f, side, 1f, tape.GradOf(y));
        }
        tape.Record(y, () => b.Axpby(1f, y.Grad!, 1f, tape.GradOf(x)));
        return y;
    }
}
