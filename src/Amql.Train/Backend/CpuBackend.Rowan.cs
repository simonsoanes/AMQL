using System.Buffers;
using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>
/// The managed Rowan kernels (IBackend.Rowan.cs): a task a row, the elementwise arithmetic f32 and the row sums
/// double, as the device's. The look-ahead stays in a rented buffer a row, so the whole step is one pass pair over
/// the weight: g read, m read/write, p read/write — five touches an element against AdamW's seven.
/// </summary>
public sealed partial class CpuBackend
{
    internal static void CheckRowShape(Tensor row, int rows, string what)
    {
        if (row.Rows != 1 || row.Cols != rows)
        {
            throw new ArgumentException($"{what}: a row of {row.Rows}x{row.Cols}; 1x{rows} expected");
        }
    }

    internal static void CheckRowsShape(Tensor x, Tensor row, string what) => CheckRowShape(row, x.Rows, what);

    internal static void CheckSameShape(Tensor a, Tensor b, string what)
    {
        if (a.Rows != b.Rows || a.Cols != b.Cols)
        {
            throw new ArgumentException($"{what}: {a.Rows}x{a.Cols} and {b.Rows}x{b.Cols}; the same shape expected");
        }
    }

    internal static void CheckPackedShape(Tensor p, Tensor m, string what)
    {
        if (m.Rows != 1 || m.Cols != (p.Length + 1) / 2)
        {
            throw new ArgumentException($"{what}: a packed moment of {m.Rows}x{m.Cols} for a {p.Rows}x{p.Cols} weight");
        }
    }

    public void RowSquares(Tensor x, Tensor row)
    {
        CheckRowsShape(x, row, "row squares");
        var xs = H(x);
        var rs = H(row);
        int cols = x.Cols;
        For(x.Rows, j =>
        {
            double acc = 0;
            long start = (long)j * cols;
            for (int c = 0; c < cols; c++)
            {
                double v = xs[start + c];
                acc += v * v;
            }
            rs[j] = (float)acc;
        });
    }

    public void RowanStep(Tensor p, Tensor g, Tensor m, Tensor rowV, Tensor rowW2, float lr, float beta1, float beta2,
        float bias1, float bias2, float eps, float trust, float floor, float decay, Range? rows = null)
    {
        CheckSameShape(p, g, "Rowan step");
        CheckSameShape(p, m, "Rowan step");
        CheckRowsShape(p, rowV, "Rowan step");
        CheckRowsShape(p, rowW2, "Rowan step");
        var ps = H(p);
        var gs = H(g);
        var ms = H(m);
        var vs = H(rowV);
        var ws = H(rowW2);
        int cols = p.Cols;
        float b1 = beta1, b2 = beta2, bc1 = bias1;
        double width = Math.Sqrt(cols);
        var (first, count) = (rows ?? Range.All).GetOffsetAndLength(p.Rows);
        For(count, index =>
        {
            int j = first + index;
            long start = (long)j * cols;
            var u = ArrayPool<float>.Shared.Rent(cols);
            double g2 = 0, u2 = 0;
            for (int c = 0; c < cols; c++)
            {
                long i = start + c;
                float gi = gs[i];
                float mi = b1 * ms[i] + (1 - b1) * gi;
                float ui = (b1 * mi + (1 - b1) * gi) / bc1;
                ms[i] = mi;
                u[c] = ui;
                g2 += (double)gi * gi;
                u2 += (double)ui * ui;
            }
            vs[j] = (float)(b2 * (double)vs[j] + (1 - (double)b2) * g2 / cols);
            double denom = Math.Sqrt(vs[j] / bias2) + eps;
            double unorm = Math.Sqrt(u2);
            double lambda = 1;
            if (trust > 0 && unorm > 0)
            {
                double allowed = trust * (Math.Sqrt(ws[j]) + floor * width);
                lambda = Math.Min(1, allowed / (lr * unorm / denom));
            }
            float s = denom > 0 ? (float)(lr * lambda / denom) : 0f;
            double acc = 0;
            for (int c = 0; c < cols; c++)
            {
                long i = start + c;
                float old = ps[i];
                acc += (double)old * old;
                ps[i] = decay * old - s * u[c];
            }
            ws[j] = (float)acc;
            ArrayPool<float>.Shared.Return(u);
        });
    }

    public void RowanStepBf16(Tensor p, Tensor g, Tensor m, Tensor rowV, Tensor rowW2, float lr, float beta1, float beta2,
        float bias1, float bias2, float eps, float trust, float floor, float decay)
    {
        CheckSameShape(p, g, "Rowan step");
        CheckPackedShape(p, m, "Rowan step");
        CheckRowsShape(p, rowV, "Rowan step");
        CheckRowsShape(p, rowW2, "Rowan step");
        var ps = H(p);
        var gs = H(g);
        var ms = H(m);
        var vs = H(rowV);
        var ws = H(rowW2);
        int cols = p.Cols;
        float b1 = beta1, b2 = beta2, bc1 = bias1;
        double width = Math.Sqrt(cols);
        For(p.Rows, j =>
        {
            var mh = MemoryMarshal.Cast<float, ushort>(ms.AsSpan());
            long start = (long)j * cols;
            var u = ArrayPool<float>.Shared.Rent(cols);
            double g2 = 0, u2 = 0;
            for (int c = 0; c < cols; c++)
            {
                long i = start + c;
                float gi = gs[i];
                float mi = b1 * Nvfp4Codec.DecodeBf16(mh[(int)i]) + (1 - b1) * gi;
                mh[(int)i] = Nvfp4Codec.EncodeBf16(mi);
                // The state is the quantised M: U is evaluated at what is stored, so this pass, the look-ahead
                // and the trust cap's ‖U‖ all see the same value.
                float ui = (b1 * Nvfp4Codec.DecodeBf16(mh[(int)i]) + (1 - b1) * gi) / bc1;
                u[c] = ui;
                g2 += (double)gi * gi;
                u2 += (double)ui * ui;
            }
            vs[j] = (float)(b2 * (double)vs[j] + (1 - (double)b2) * g2 / cols);
            double denom = Math.Sqrt(vs[j] / bias2) + eps;
            double unorm = Math.Sqrt(u2);
            double lambda = 1;
            if (trust > 0 && unorm > 0)
            {
                double allowed = trust * (Math.Sqrt(ws[j]) + floor * width);
                lambda = Math.Min(1, allowed / (lr * unorm / denom));
            }
            float s = denom > 0 ? (float)(lr * lambda / denom) : 0f;
            double acc = 0;
            for (int c = 0; c < cols; c++)
            {
                long i = start + c;
                float old = ps[i];
                acc += (double)old * old;
                ps[i] = decay * old - s * u[c];
            }
            ws[j] = (float)acc;
            ArrayPool<float>.Shared.Return(u);
        });
    }
}