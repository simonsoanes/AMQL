using System.Numerics;
using System.Runtime.InteropServices;

namespace Amql.Train;

/// <summary>
/// The managed backend: every kernel in plain C#, rows split over a bounded
/// number of threads (half the cores unless told otherwise, so a run leaves the
/// machine usable). It is the reference the CUDA backend is checked against and
/// the path for machines without a GPU.
/// </summary>
public sealed partial class CpuBackend : IBackend
{
    private long _allocated;
    private readonly ParallelOptions _parallel;

    public CpuBackend(int? threads = null)
    {
        Threads = Math.Max(1, threads ?? Math.Max(1, Environment.ProcessorCount / 2));
        _parallel = new ParallelOptions { MaxDegreeOfParallelism = Threads };
    }

    public int Threads { get; }
    public DeviceKind Kind => DeviceKind.Cpu;
    public string Describe() => $"cpu ({Threads} threads)";
    public long AllocatedBytes => Interlocked.Read(ref _allocated);

    private void For(int count, Action<int> body)
    {
        if (count <= 1 || Threads == 1)
        {
            for (int i = 0; i < count; i++)
            {
                body(i);
            }
            return;
        }
        Parallel.For(0, count, _parallel, body);
    }

    /// <summary>Splits [0, n) into a few contiguous ranges, one per task.</summary>
    private void Ranges(long n, Action<long, long> body)
    {
        int tasks = (int)Math.Min(Threads * 4L, Math.Max(1, n / 16384));
        if (tasks <= 1)
        {
            body(0, n);
            return;
        }
        long step = (n + tasks - 1) / tasks;
        For(tasks, t =>
        {
            long start = t * step;
            long end = Math.Min(n, start + step);
            if (start < end)
            {
                body(start, end);
            }
        });
    }

    private static float[] H(Tensor t) => t.Host ?? throw new InvalidOperationException("tensor has no host storage");
    private static int[] H(IndexTensor t) => t.Host ?? throw new InvalidOperationException("index tensor has no host storage");

    // ── storage ──────────────────────────────────────────────────────────

    public Tensor Alloc(int rows, int cols)
    {
        long n = (long)rows * cols;
        var data = GC.AllocateUninitializedArray<float>(checked((int)n));
        Interlocked.Add(ref _allocated, n * 4);
        return new Tensor(this, rows, cols, data, IntPtr.Zero);
    }

    public Tensor Zeros(int rows, int cols)
    {
        long n = (long)rows * cols;
        var data = new float[checked((int)n)];
        Interlocked.Add(ref _allocated, n * 4);
        return new Tensor(this, rows, cols, data, IntPtr.Zero);
    }

    public IndexTensor Indices(ReadOnlySpan<int> values) => new(this, values.Length, values.ToArray(), IntPtr.Zero);

    public void Release(Tensor t)
    {
        if (t.Host is not null)
        {
            Interlocked.Add(ref _allocated, -t.Length * 4);
            t.Host = null;
        }
    }

    public void Release(IndexTensor t)
    {
    }

    public void Upload(Tensor t, ReadOnlySpan<float> source) => source.CopyTo(H(t));
    public void Download(Tensor t, Span<float> target) => H(t).AsSpan(0, (int)t.Length).CopyTo(target);
    public void Fill(Tensor t, float value) => H(t).AsSpan(0, (int)t.Length).Fill(value);
    public void Copy(Tensor source, Tensor target) => H(source).AsSpan(0, (int)source.Length).CopyTo(H(target));
    public void Synchronize()
    {
    }

    public void Dispose()
    {
    }

    // ── elementwise ──────────────────────────────────────────────────────

    public void Axpby(float a, Tensor x, float b, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        Ranges(y.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                ys[i] = a * xs[i] + (b == 0 ? 0 : b * ys[i]);
            }
        });
    }

    public void Mul(Tensor x, Tensor z, Tensor y, bool accumulate)
    {
        var xs = H(x);
        var zs = H(z);
        var ys = H(y);
        Ranges(y.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                ys[i] = accumulate ? ys[i] + xs[i] * zs[i] : xs[i] * zs[i];
            }
        });
    }

    internal static float Activate(ActKind kind, float x) => kind switch
    {
        ActKind.Silu => x / (1f + MathF.Exp(-x)),
        ActKind.GeluTanh => 0.5f * x * (1f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x))),
        ActKind.Relu => x > 0 ? x : 0,
        ActKind.Sigmoid => 1f / (1f + MathF.Exp(-x)),
        _ => x,
    };

    internal static float Derivative(ActKind kind, float x)
    {
        switch (kind)
        {
            case ActKind.Silu:
            {
                float s = 1f / (1f + MathF.Exp(-x));
                return s * (1f + x * (1f - s));
            }
            case ActKind.GeluTanh:
            {
                const float c = 0.7978845608f;
                float inner = c * (x + 0.044715f * x * x * x);
                float t = MathF.Tanh(inner);
                return 0.5f * (1f + t) + 0.5f * x * (1f - t * t) * c * (1f + 3f * 0.044715f * x * x);
            }
            case ActKind.Relu:
                return x > 0 ? 1 : 0;
            case ActKind.Sigmoid:
            {
                float s = 1f / (1f + MathF.Exp(-x));
                return s * (1f - s);
            }
            default:
                return 1;
        }
    }

    public void Act(ActKind kind, Tensor x, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        Ranges(y.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                ys[i] = Activate(kind, xs[i]);
            }
        });
    }

    public void ActBackward(ActKind kind, Tensor x, Tensor dy, Tensor dx)
    {
        var xs = H(x);
        var dys = H(dy);
        var dxs = H(dx);
        Ranges(x.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                dxs[i] += dys[i] * Derivative(kind, xs[i]);
            }
        });
    }

    public void Glu(ActKind kind, Tensor g, Tensor u, Tensor y)
    {
        var gs = H(g);
        var us = H(u);
        var ys = H(y);
        Ranges(y.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                ys[i] = Activate(kind, gs[i]) * us[i];
            }
        });
    }

    public void GluBackward(ActKind kind, Tensor g, Tensor u, Tensor dy, Tensor dg, Tensor du)
    {
        var gs = H(g);
        var us = H(u);
        var dys = H(dy);
        var dgs = H(dg);
        var dus = H(du);
        Ranges(g.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                dgs[i] += dys[i] * us[i] * Derivative(kind, gs[i]);
                dus[i] += dys[i] * Activate(kind, gs[i]);
            }
        });
    }

    public void Softcap(float cap, Tensor x, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        Ranges(y.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                ys[i] = cap * MathF.Tanh(xs[i] / cap);
            }
        });
    }

    public void SoftcapBackward(float cap, Tensor y, Tensor dy, Tensor dx)
    {
        var ys = H(y);
        var dys = H(dy);
        var dxs = H(dx);
        Ranges(y.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                float t = ys[i] / cap;
                dxs[i] += dys[i] * (1f - t * t);
            }
        });
    }

    // ── rows and columns ─────────────────────────────────────────────────

    public void AddRowVector(Tensor y, Tensor v)
    {
        var ys = H(y);
        var vs = H(v);
        int cols = y.Cols;
        For(y.Rows, r =>
        {
            var row = ys.AsSpan(r * cols, cols);
            for (int c = 0; c < cols; c++)
            {
                row[c] += vs[c];
            }
        });
    }

    public void SumRows(Tensor dy, Tensor dv)
    {
        var dys = H(dy);
        var dvs = H(dv);
        int cols = dy.Cols;
        int rows = dy.Rows;
        int blocks = Math.Max(1, Math.Min(Threads, (cols + 63) / 64));
        int width = (cols + blocks - 1) / blocks;
        For(blocks, blk =>
        {
            int c0 = blk * width;
            int c1 = Math.Min(cols, c0 + width);
            for (int c = c0; c < c1; c++)
            {
                double acc = 0;
                for (int r = 0; r < rows; r++)
                {
                    acc += dys[(long)r * cols + c];
                }
                dvs[c] += (float)acc;
            }
        });
    }

    public void GatherCols(Tensor x, IndexTensor idx, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        var map = H(idx);
        int inCols = x.Cols;
        int outCols = y.Cols;
        For(y.Rows, r =>
        {
            long src = (long)r * inCols;
            long dst = (long)r * outCols;
            for (int j = 0; j < outCols; j++)
            {
                ys[dst + j] = xs[src + map[j]];
            }
        });
    }

    public void ScatterColsAdd(Tensor dy, IndexTensor idx, Tensor dx)
    {
        var dys = H(dy);
        var dxs = H(dx);
        var map = H(idx);
        int inCols = dx.Cols;
        int outCols = dy.Cols;
        For(dy.Rows, r =>
        {
            long dst = (long)r * inCols;
            long src = (long)r * outCols;
            for (int j = 0; j < outCols; j++)
            {
                dxs[dst + map[j]] += dys[src + j];
            }
        });
    }

    public void Embedding(Tensor table, IndexTensor ids, Tensor y)
    {
        var ts = H(table);
        var ys = H(y);
        var map = H(ids);
        int width = table.Cols;
        For(ids.Length, i => Array.Copy(ts, (long)map[i] * width, ys, (long)i * width, width));
    }

    public void EmbeddingBackward(IndexTensor ids, Tensor dy, Tensor dtable)
    {
        var dys = H(dy);
        var dts = H(dtable);
        var map = H(ids);
        int width = dtable.Cols;
        // Rows sharing a token add into the same table row: split by column ranges.
        int blocks = Math.Max(1, Math.Min(Threads, width / 64));
        int span = (width + blocks - 1) / blocks;
        For(blocks, blk =>
        {
            int c0 = blk * span;
            int c1 = Math.Min(width, c0 + span);
            for (int i = 0; i < map.Length; i++)
            {
                long src = (long)i * width;
                long dst = (long)map[i] * width;
                for (int c = c0; c < c1; c++)
                {
                    dts[dst + c] += dys[src + c];
                }
            }
        });
    }

    // ── matrix products ──────────────────────────────────────────────────

    public void Gemm(bool transA, bool transB, int m, int n, int k, float alpha,
        Tensor a, long aOffset, int lda, Tensor b, long bOffset, int ldb,
        float beta, Tensor c, long cOffset, int ldc)
    {
        var aData = H(a);
        var bData = H(b);
        var cData = H(c);

        // op(A) as m×k rows, contiguous.
        float[] am;
        if (!transA && lda == k)
        {
            am = aData;
        }
        else
        {
            am = GC.AllocateUninitializedArray<float>(m * k);
            For(m, i =>
            {
                for (int p = 0; p < k; p++)
                {
                    am[(long)i * k + p] = transA ? aData[aOffset + (long)p * lda + i] : aData[aOffset + (long)i * lda + p];
                }
            });
            aOffset = 0;
        }
        long aBase = am == aData ? aOffset : 0;

        int fw = Vector<float>.Count;
        if (transB)
        {
            // C[i, j] = A[i, :]·B[j, :] — both rows contiguous.
            const int Tile = 4;
            int tiles = (m + Tile - 1) / Tile;
            void TileRows(int tile, int j0, int j1)
            {
                int i0 = tile * Tile;
                int i1 = Math.Min(m, i0 + Tile);
                for (int j = j0; j < j1; j++)
                {
                    var bRow = bData.AsSpan((int)(bOffset + (long)j * ldb), k);
                    for (int i = i0; i < i1; i++)
                    {
                        var aRow = am.AsSpan((int)(aBase + (long)i * k), k);
                        float dot = Dot(aRow, bRow, fw);
                        long ci = cOffset + (long)i * ldc + j;
                        cData[ci] = alpha * dot + (beta == 0 ? 0 : beta * cData[ci]);
                    }
                }
            }
            if (tiles >= Threads || n < 256)
            {
                For(tiles, t => TileRows(t, 0, n));
            }
            else
            {
                // Few rows (a single prompt, a bias): split the columns instead.
                int colBlocks = Threads * 2;
                int span = (n + colBlocks - 1) / colBlocks;
                For(tiles * colBlocks, task =>
                {
                    int t = task / colBlocks;
                    int j0 = (task % colBlocks) * span;
                    TileRows(t, j0, Math.Min(n, j0 + span));
                });
            }
            return;
        }

        // C[i, :] = Σ_p A[i, p]·B[p, :] — B rows contiguous.
        For(m, i =>
        {
            Span<float> acc = n <= 4096 ? stackalloc float[n] : new float[n];
            acc.Clear();
            for (int p = 0; p < k; p++)
            {
                float av = am[aBase + (long)i * k + p];
                if (av == 0)
                {
                    continue;
                }
                var bRow = bData.AsSpan((int)(bOffset + (long)p * ldb), n);
                var avv = new Vector<float>(av);
                int j = 0;
                for (; j <= n - fw; j += fw)
                {
                    (new Vector<float>(acc.Slice(j, fw)) + avv * new Vector<float>(bRow.Slice(j, fw))).CopyTo(acc.Slice(j, fw));
                }
                for (; j < n; j++)
                {
                    acc[j] += av * bRow[j];
                }
            }
            long ci = cOffset + (long)i * ldc;
            for (int j = 0; j < n; j++)
            {
                cData[ci + j] = alpha * acc[j] + (beta == 0 ? 0 : beta * cData[ci + j]);
            }
        });
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b, int fw)
    {
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - fw; i += fw)
        {
            sum += new Vector<float>(a.Slice(i, fw)) * new Vector<float>(b.Slice(i, fw));
        }
        float s = Vector.Sum(sum);
        for (; i < a.Length; i++)
        {
            s += a[i] * b[i];
        }
        return s;
    }

    // ── norms ────────────────────────────────────────────────────────────

    public void NormForward(NormKind kind, int width, Tensor x, Tensor? w, float offset, Tensor? bias, float eps, Tensor y, Tensor stats)
    {
        var xs = H(x);
        var ys = H(y);
        var st = H(stats);
        var ws = w is null ? null : H(w);
        var bs = bias is null ? null : H(bias);
        int rows = (int)(x.Length / width);
        For(rows, r =>
        {
            long o = (long)r * width;
            double mean = 0;
            if (kind == NormKind.Layer)
            {
                for (int i = 0; i < width; i++)
                {
                    mean += xs[o + i];
                }
                mean /= width;
            }
            double ss = 0;
            for (int i = 0; i < width; i++)
            {
                double d = xs[o + i] - mean;
                ss += d * d;
            }
            double inv = 1.0 / Math.Sqrt(ss / width + eps);
            st[2L * r] = (float)inv;
            st[2L * r + 1] = (float)mean;
            for (int i = 0; i < width; i++)
            {
                float scale = (ws is null ? 1f : ws[i]) + offset;
                ys[o + i] = (float)((xs[o + i] - mean) * inv * scale) + (bs is null ? 0 : bs[i]);
            }
        });
    }

    public void NormBackward(NormKind kind, int width, Tensor x, Tensor? w, float offset, Tensor stats, Tensor dy,
        Tensor dx, Tensor? dw, Tensor? dbias)
    {
        var xs = H(x);
        var st = H(stats);
        var dys = H(dy);
        var dxs = H(dx);
        var ws = w is null ? null : H(w);
        int rows = (int)(x.Length / width);
        For(rows, r =>
        {
            long o = (long)r * width;
            double inv = st[2L * r];
            double mean = st[2L * r + 1];
            // x̂ = (x − μ)·inv; y = x̂·s;  dx̂ = dy·s
            // RMS:   dx = inv·(dx̂ − x̂·mean(dx̂·x̂))
            // Layer: dx = inv·(dx̂ − mean(dx̂) − x̂·mean(dx̂·x̂))
            double sumDxh = 0, sumDxhXh = 0;
            for (int i = 0; i < width; i++)
            {
                double xh = (xs[o + i] - mean) * inv;
                double dxh = dys[o + i] * ((ws is null ? 1f : ws[i]) + offset);
                sumDxh += dxh;
                sumDxhXh += dxh * xh;
            }
            double meanDxh = kind == NormKind.Layer ? sumDxh / width : 0;
            double meanDxhXh = sumDxhXh / width;
            for (int i = 0; i < width; i++)
            {
                double xh = (xs[o + i] - mean) * inv;
                double dxh = dys[o + i] * ((ws is null ? 1f : ws[i]) + offset);
                dxs[o + i] += (float)(inv * (dxh - meanDxh - xh * meanDxhXh));
            }
        });
        if (dw is not null || dbias is not null)
        {
            var dws = dw is null ? null : H(dw);
            var dbs = dbias is null ? null : H(dbias);
            int blocks = Math.Max(1, Math.Min(Threads, width / 32));
            int span = (width + blocks - 1) / blocks;
            For(blocks, blk =>
            {
                int c0 = blk * span;
                int c1 = Math.Min(width, c0 + span);
                for (int i = c0; i < c1; i++)
                {
                    double accW = 0, accB = 0;
                    for (int r = 0; r < rows; r++)
                    {
                        long o = (long)r * width;
                        double xh = (xs[o + i] - st[2L * r + 1]) * st[2L * r];
                        accW += dys[o + i] * xh;
                        accB += dys[o + i];
                    }
                    if (dws is not null)
                    {
                        dws[i] += (float)accW;
                    }
                    if (dbs is not null)
                    {
                        dbs[i] += (float)accB;
                    }
                }
            });
        }
    }

    public void L2NormForward(int width, Tensor x, float eps, Tensor y, Tensor stats)
    {
        var xs = H(x);
        var ys = H(y);
        var st = H(stats);
        int rows = (int)(x.Length / width);
        For(rows, r =>
        {
            long o = (long)r * width;
            double ss = 0;
            for (int i = 0; i < width; i++)
            {
                ss += (double)xs[o + i] * xs[o + i];
            }
            double inv = 1.0 / Math.Sqrt(ss + eps);
            st[r] = (float)inv;
            for (int i = 0; i < width; i++)
            {
                ys[o + i] = (float)(xs[o + i] * inv);
            }
        });
    }

    public void L2NormBackward(int width, Tensor y, Tensor stats, Tensor dy, Tensor dx)
    {
        var ys = H(y);
        var st = H(stats);
        var dys = H(dy);
        var dxs = H(dx);
        int rows = (int)(y.Length / width);
        For(rows, r =>
        {
            long o = (long)r * width;
            double inv = st[r];
            double dot = 0;
            for (int i = 0; i < width; i++)
            {
                dot += (double)dys[o + i] * ys[o + i];
            }
            // y = x·inv, inv = (Σx² + eps)^-½  →  dx = inv·(dy − y·(y·dy))
            for (int i = 0; i < width; i++)
            {
                dxs[o + i] += (float)(inv * (dys[o + i] - ys[o + i] * dot));
            }
        });
    }

    public void GatedRmsNormForward(int width, Tensor x, Tensor z, Tensor w, float eps, bool sigmoidGate, Tensor y, Tensor stats)
    {
        var xs = H(x);
        var zs = H(z);
        var ws = H(w);
        var ys = H(y);
        var st = H(stats);
        int rows = (int)(x.Length / width);
        var act = sigmoidGate ? ActKind.Sigmoid : ActKind.Silu;
        For(rows, r =>
        {
            long o = (long)r * width;
            double ss = 0;
            for (int i = 0; i < width; i++)
            {
                ss += (double)xs[o + i] * xs[o + i];
            }
            double inv = 1.0 / Math.Sqrt(ss / width + eps);
            st[r] = (float)inv;
            for (int i = 0; i < width; i++)
            {
                ys[o + i] = (float)(xs[o + i] * inv * ws[i] * Activate(act, zs[o + i]));
            }
        });
    }

    public void GatedRmsNormBackward(int width, Tensor x, Tensor z, Tensor w, bool sigmoidGate, Tensor stats, Tensor dy,
        Tensor dx, Tensor dz, Tensor dw)
    {
        var xs = H(x);
        var zs = H(z);
        var ws = H(w);
        var st = H(stats);
        var dys = H(dy);
        var dxs = H(dx);
        var dzs = H(dz);
        var dws = H(dw);
        int rows = (int)(x.Length / width);
        var act = sigmoidGate ? ActKind.Sigmoid : ActKind.Silu;
        For(rows, r =>
        {
            long o = (long)r * width;
            double inv = st[r];
            double dot = 0;
            for (int i = 0; i < width; i++)
            {
                double xh = xs[o + i] * inv;
                float gate = Activate(act, zs[o + i]);
                double dxh = dys[o + i] * ws[i] * gate;
                dot += dxh * xh;
                dzs[o + i] += (float)(dys[o + i] * xh * ws[i] * Derivative(act, zs[o + i]));
            }
            double meanDot = dot / width;
            for (int i = 0; i < width; i++)
            {
                double xh = xs[o + i] * inv;
                double dxh = dys[o + i] * ws[i] * Activate(act, zs[o + i]);
                dxs[o + i] += (float)(inv * (dxh - xh * meanDot));
            }
        });
        for (int i = 0; i < width; i++)
        {
            double acc = 0;
            for (int r = 0; r < rows; r++)
            {
                long o = (long)r * width;
                acc += dys[o + i] * xs[o + i] * st[r] * Activate(act, zs[o + i]);
            }
            dws[i] += (float)acc;
        }
    }

    // ── position ─────────────────────────────────────────────────────────

    public void Rope(Tensor x, IndexTensor pos, IndexTensor partner, Tensor self, Tensor other, int heads, int headDim, Tensor y, bool transpose)
    {
        var xs = H(x);
        var ys = H(y);
        var ps = H(pos);
        var pr = H(partner);
        var ss = H(self);
        var os = H(other);
        int cols = x.Cols;
        For(x.Rows, r =>
        {
            long tableRow = (long)ps[r] * headDim;
            long row = (long)r * cols;
            for (int h = 0; h < heads; h++)
            {
                long head = row + (long)h * headDim;
                for (int i = 0; i < headDim; i++)
                {
                    int j = pr[i];
                    if (!transpose)
                    {
                        ys[head + i] = ss[tableRow + i] * xs[head + i] + os[tableRow + i] * xs[head + j];
                    }
                    else
                    {
                        // The transpose of y = S·x + O·x[partner]: dx[i] = S[i]·dy[i] + O[j]·dy[j], j = partner(i).
                        ys[head + i] += ss[tableRow + i] * xs[head + i] + os[tableRow + j] * xs[head + j];
                    }
                }
            }
        });
    }

    // ── softmax attention ────────────────────────────────────────────────

    private static bool Masked(in AttentionShape s, int i, int j) =>
        (s.Causal && j > i) || (s.Window > 0 && i - j >= s.Window);

    public void AttentionForward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor o, Tensor probs, Tensor? capped)
    {
        var qs = H(q);
        var ks = H(k);
        var vs = H(v);
        var os = H(o);
        var ps = H(probs);
        var cs = capped is null ? null : H(capped);
        int t = s.Seq, tq = s.QueryRows, off = t - tq;
        int d = s.HeadDim;
        int group = s.QHeads / s.KvHeads;
        For(s.Batch * s.QHeads * tq, task =>
        {
            int i = task % tq;
            int h = task / tq % s.QHeads;
            int b = task / tq / s.QHeads;
            int kvh = h / group;
            long probRow = ((long)(b * s.QHeads + h) * tq + i) * t;
            var qRow = qs.AsSpan((int)(((long)b * tq + i) * s.QDim + h * d), d);
            double max = double.NegativeInfinity;
            for (int j = 0; j < t; j++)
            {
                if (Masked(s, off + i, j))
                {
                    ps[probRow + j] = float.NegativeInfinity;
                    continue;
                }
                var kRow = ks.AsSpan((int)(((long)b * t + j) * s.KvDim + kvh * d), d);
                float score = Dot(qRow, kRow, Vector<float>.Count) * s.Scale;
                if (s.Softcap > 0)
                {
                    score = s.Softcap * MathF.Tanh(score / s.Softcap);
                    cs![probRow + j] = score;
                }
                ps[probRow + j] = score;
                max = Math.Max(max, score);
            }
            double sum = 0;
            for (int j = 0; j < t; j++)
            {
                double e = double.IsNegativeInfinity(ps[probRow + j]) ? 0 : Math.Exp(ps[probRow + j] - max);
                ps[probRow + j] = (float)e;
                sum += e;
            }
            float invSum = sum > 0 ? (float)(1.0 / sum) : 0f;
            var oRow = os.AsSpan((int)(((long)b * tq + i) * s.QDim + h * d), d);
            oRow.Clear();
            for (int j = 0; j < t; j++)
            {
                float p = ps[probRow + j] *= invSum;
                if (p == 0)
                {
                    continue;
                }
                var vRow = vs.AsSpan((int)(((long)b * t + j) * s.KvDim + kvh * d), d);
                for (int c = 0; c < d; c++)
                {
                    oRow[c] += p * vRow[c];
                }
            }
        });
    }

    public void AttentionBackward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor probs, Tensor? capped, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv)
    {
        var qs = H(q);
        var ks = H(k);
        var vs = H(v);
        var ps = H(probs);
        var cs = capped is null ? null : H(capped);
        var dos = H(dOut);
        var dqs = H(dq);
        var dks = H(dk);
        var dvs = H(dv);
        int t = s.Seq, tq = s.QueryRows;
        int d = s.HeadDim;
        int group = s.QHeads / s.KvHeads;
        // One task per (sequence, kv head): its keys and values collect from
        // every query head of the group, and nothing else writes them.
        For(s.Batch * s.KvHeads, task =>
        {
            int kvh = task % s.KvHeads;
            int b = task / s.KvHeads;
            var dS = new float[t];
            for (int h = kvh * group; h < (kvh + 1) * group; h++)
            {
                for (int i = 0; i < tq; i++)
                {
                    long probRow = ((long)(b * s.QHeads + h) * tq + i) * t;
                    int qOff = (int)(((long)b * tq + i) * s.QDim + h * d);
                    var doRow = dos.AsSpan(qOff, d);
                    double dot = 0;
                    for (int j = 0; j < t; j++)
                    {
                        float p = ps[probRow + j];
                        if (p == 0)
                        {
                            dS[j] = 0;
                            continue;
                        }
                        int kvOff = (int)(((long)b * t + j) * s.KvDim + kvh * d);
                        float dp = Dot(doRow, vs.AsSpan(kvOff, d), Vector<float>.Count);
                        dS[j] = dp;
                        dot += p * dp;
                        // dV[j] += p·dO
                        for (int c = 0; c < d; c++)
                        {
                            dvs[kvOff + c] += p * doRow[c];
                        }
                    }
                    for (int j = 0; j < t; j++)
                    {
                        float p = ps[probRow + j];
                        if (p == 0)
                        {
                            continue;
                        }
                        float g = (float)(p * (dS[j] - dot));
                        if (cs is not null)
                        {
                            float tc = cs[probRow + j] / s.Softcap;
                            g *= 1f - tc * tc;
                        }
                        g *= s.Scale;
                        int kvOff = (int)(((long)b * t + j) * s.KvDim + kvh * d);
                        for (int c = 0; c < d; c++)
                        {
                            dqs[qOff + c] += g * ks[kvOff + c];
                            dks[kvOff + c] += g * qs[qOff + c];
                        }
                    }
                }
            }
        });
    }

    // ── causal convolution ───────────────────────────────────────────────

    public void CausalConvForward(int batch, int seq, int channels, int kernel, Tensor x, Tensor w, Tensor? bias, bool silu, Tensor y, Tensor? pre)
    {
        var xs = H(x);
        var ws = H(w);
        var bs = bias is null ? null : H(bias);
        var ys = H(y);
        var pres = pre is null ? null : H(pre);
        For(batch * seq, row =>
        {
            int b = row / seq;
            int t = row % seq;
            for (int c = 0; c < channels; c++)
            {
                float acc = bs?[c] ?? 0f;
                for (int j = 0; j < kernel; j++)
                {
                    int src = t - (kernel - 1) + j;
                    if (src >= 0)
                    {
                        acc += ws[c * kernel + j] * xs[((long)b * seq + src) * channels + c];
                    }
                }
                long o = (long)row * channels + c;
                if (pres is not null)
                {
                    pres[o] = acc;
                }
                ys[o] = silu ? Activate(ActKind.Silu, acc) : acc;
            }
        });
    }

    public void CausalConvBackward(int batch, int seq, int channels, int kernel, Tensor x, Tensor w, bool silu, Tensor? pre, Tensor dy,
        Tensor dx, Tensor dw, Tensor? dbias)
    {
        var xs = H(x);
        var ws = H(w);
        var pres = pre is null ? null : H(pre);
        var dys = H(dy);
        var dxs = H(dx);
        var dws = H(dw);
        var dbs = dbias is null ? null : H(dbias);
        // dpre = dy·act'(pre)
        var dpre = new float[dy.Length];
        Ranges(dy.Length, (s0, e0) =>
        {
            for (long i = s0; i < e0; i++)
            {
                dpre[i] = silu ? dys[i] * Derivative(ActKind.Silu, pres![i]) : dys[i];
            }
        });
        For(batch * seq, row =>
        {
            int b = row / seq;
            int t = row % seq;
            for (int c = 0; c < channels; c++)
            {
                // x[t] feeds y[t + (K−1) − j] through tap j.
                float acc = 0;
                for (int j = 0; j < kernel; j++)
                {
                    int dst = t + (kernel - 1) - j;
                    if (dst < seq)
                    {
                        acc += ws[c * kernel + j] * dpre[((long)b * seq + dst) * channels + c];
                    }
                }
                dxs[(long)row * channels + c] += acc;
            }
        });
        For(channels, c =>
        {
            for (int j = 0; j < kernel; j++)
            {
                double acc = 0;
                for (int b = 0; b < batch; b++)
                {
                    for (int t = 0; t < seq; t++)
                    {
                        int src = t - (kernel - 1) + j;
                        if (src >= 0)
                        {
                            acc += dpre[((long)b * seq + t) * channels + c] * xs[((long)b * seq + src) * channels + c];
                        }
                    }
                }
                dws[c * kernel + j] += (float)acc;
            }
            if (dbs is not null)
            {
                double acc = 0;
                for (long r = 0; r < (long)batch * seq; r++)
                {
                    acc += dpre[r * channels + c];
                }
                dbs[c] += (float)acc;
            }
        });
    }

    // ── gated delta rule ─────────────────────────────────────────────────

    public void DeltaGatesForward(int heads, Tensor a, Tensor b, Tensor aLog, Tensor dtBias, Tensor g, Tensor beta)
    {
        var aS = H(a);
        var bS = H(b);
        var al = H(aLog);
        var dt = H(dtBias);
        var gs = H(g);
        var bes = H(beta);
        Ranges(a.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                int h = (int)(i % heads);
                double x = aS[i] + dt[h];
                double sp = x > 20 ? x : Math.Log(1 + Math.Exp(x));
                gs[i] = (float)(-Math.Exp(al[h]) * sp);
                bes[i] = 1f / (1f + MathF.Exp(-bS[i]));
            }
        });
    }

    public void DeltaGatesBackward(int heads, Tensor a, Tensor aLog, Tensor dtBias, Tensor g, Tensor beta, Tensor dg, Tensor dBeta,
        Tensor da, Tensor db, Tensor daLog, Tensor ddtBias)
    {
        var aS = H(a);
        var al = H(aLog);
        var dt = H(dtBias);
        var gs = H(g);
        var bes = H(beta);
        var dgs = H(dg);
        var dbes = H(dBeta);
        var das = H(da);
        var dbs = H(db);
        var dal = H(daLog);
        var ddt = H(ddtBias);
        int rows = (int)(a.Length / heads);
        For(heads, h =>
        {
            double accLog = 0, accDt = 0;
            double ea = Math.Exp(al[h]);
            for (int r = 0; r < rows; r++)
            {
                long i = (long)r * heads + h;
                double x = aS[i] + dt[h];
                double sig = 1.0 / (1.0 + Math.Exp(-x));
                double dx = dgs[i] * -ea * sig;
                das[i] += (float)dx;
                accDt += dx;
                accLog += dgs[i] * gs[i];
                dbs[i] += dbes[i] * bes[i] * (1f - bes[i]);
            }
            dal[h] += (float)accLog;
            ddt[h] += (float)accDt;
        });
    }

    public int DeltaValueMultiple => 1;

    public void DeltaForward(DeltaShape s, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor o, Tensor checkpoints)
    {
        var qs = H(q);
        var ks = H(k);
        var vs = H(v);
        var gs = H(g);
        var bs = H(beta);
        var os = H(o);
        var cps = H(checkpoints);
        int K = s.KeyDim, V = s.ValueDim, Hn = s.Heads, T = s.Seq;
        long kv = (long)K * V;
        For(s.Batch * Hn, task =>
        {
            int h = task % Hn;
            int b = task / Hn;
            var S = new float[kv];
            var m = new double[V];
            var delta = new float[V];
            var acc = new double[V];
            for (int t = 0; t < T; t++)
            {
                if (t % s.Chunk == 0)
                {
                    long at = (((long)b * s.Chunks + t / s.Chunk) * Hn + h) * kv;
                    Array.Copy(S, 0, cps, at, kv);
                }
                long row = (long)b * T + t;
                float decay = MathF.Exp(gs[row * Hn + h]);
                float be = bs[row * Hn + h];
                long kOff = row * Hn * K + (long)h * K;
                long vOff = row * Hn * V + (long)h * V;
                Array.Clear(m);
                for (int kk = 0; kk < K; kk++)
                {
                    float kval = ks[kOff + kk];
                    long sr = (long)kk * V;
                    for (int d = 0; d < V; d++)
                    {
                        S[sr + d] *= decay;
                        m[d] += S[sr + d] * kval;
                    }
                }
                for (int d = 0; d < V; d++)
                {
                    delta[d] = (float)((vs[vOff + d] - m[d]) * be);
                }
                Array.Clear(acc);
                for (int kk = 0; kk < K; kk++)
                {
                    float kval = ks[kOff + kk];
                    float qval = qs[kOff + kk];
                    long sr = (long)kk * V;
                    for (int d = 0; d < V; d++)
                    {
                        S[sr + d] += kval * delta[d];
                        acc[d] += S[sr + d] * qval;
                    }
                }
                for (int d = 0; d < V; d++)
                {
                    os[vOff + d] = (float)(acc[d] * s.Scale);
                }
            }
        });
    }

    public void DeltaBackward(DeltaShape s, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor checkpoints, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv, Tensor dg, Tensor dBeta)
    {
        var qs = H(q);
        var ks = H(k);
        var vs = H(v);
        var gs = H(g);
        var bs = H(beta);
        var cps = H(checkpoints);
        var dos = H(dOut);
        var dqs = H(dq);
        var dks = H(dk);
        var dvs = H(dv);
        var dgs = H(dg);
        var dbs = H(dBeta);
        int K = s.KeyDim, V = s.ValueDim, Hn = s.Heads, T = s.Seq, C = s.Chunk;
        long kv = (long)K * V;
        For(s.Batch * Hn, task =>
        {
            int h = task % Hn;
            int b = task / Hn;
            var prev = new float[C * kv];      // the state before each step of the chunk
            var deltas = new float[C * V];
            var mems = new float[C * V];
            var dS = new double[kv];
            var S = new float[kv];
            var dDelta = new double[V];
            var dm = new double[V];
            for (int c = s.Chunks - 1; c >= 0; c--)
            {
                int t0 = c * C;
                int t1 = Math.Min(T, t0 + C);
                Array.Copy(cps, (((long)b * s.Chunks + c) * Hn + h) * kv, S, 0, kv);
                // Recompute the chunk's states, keeping each step's input state.
                for (int t = t0; t < t1; t++)
                {
                    int local = t - t0;
                    Array.Copy(S, 0, prev, local * kv, kv);
                    long row = (long)b * T + t;
                    float decay = MathF.Exp(gs[row * Hn + h]);
                    float be = bs[row * Hn + h];
                    long kOff = row * Hn * K + (long)h * K;
                    long vOff = row * Hn * V + (long)h * V;
                    var mm = new double[V];
                    for (int kk = 0; kk < K; kk++)
                    {
                        float kval = ks[kOff + kk];
                        long sr = (long)kk * V;
                        for (int d = 0; d < V; d++)
                        {
                            S[sr + d] *= decay;
                            mm[d] += S[sr + d] * kval;
                        }
                    }
                    for (int d = 0; d < V; d++)
                    {
                        mems[local * V + d] = (float)mm[d];
                        float dl = (float)((vs[vOff + d] - mm[d]) * be);
                        deltas[local * V + d] = dl;
                    }
                    for (int kk = 0; kk < K; kk++)
                    {
                        float kval = ks[kOff + kk];
                        long sr = (long)kk * V;
                        for (int d = 0; d < V; d++)
                        {
                            S[sr + d] += kval * deltas[local * V + d];
                        }
                    }
                }
                for (int t = t1 - 1; t >= t0; t--)
                {
                    int local = t - t0;
                    long row = (long)b * T + t;
                    float decay = MathF.Exp(gs[row * Hn + h]);
                    float be = bs[row * Hn + h];
                    long kOff = row * Hn * K + (long)h * K;
                    long vOff = row * Hn * V + (long)h * V;
                    long pOff = local * kv;
                    // S_t = decay·prev + k ⊗ δ
                    // dq = scale·S_t·dO;  dS += scale·q ⊗ dO
                    for (int kk = 0; kk < K; kk++)
                    {
                        float kval = ks[kOff + kk];
                        float qval = qs[kOff + kk];
                        long sr = (long)kk * V;
                        double accQ = 0;
                        for (int d = 0; d < V; d++)
                        {
                            float st = decay * prev[pOff + sr + d] + kval * deltas[local * V + d];
                            float dov = dos[vOff + d];
                            accQ += st * dov;
                            dS[sr + d] += s.Scale * qval * dov;
                        }
                        dqs[kOff + kk] += (float)(accQ * s.Scale);
                    }
                    // dδ = dSᵀk;  dk += dS·δ
                    Array.Clear(dDelta);
                    for (int kk = 0; kk < K; kk++)
                    {
                        float kval = ks[kOff + kk];
                        long sr = (long)kk * V;
                        double accK = 0;
                        for (int d = 0; d < V; d++)
                        {
                            dDelta[d] += dS[sr + d] * kval;
                            accK += dS[sr + d] * deltas[local * V + d];
                        }
                        dks[kOff + kk] += (float)accK;
                    }
                    // δ = β(v − m): dv += β·dδ;  dβ += Σ dδ(v − m);  dm = −β·dδ
                    double accBeta = 0;
                    for (int d = 0; d < V; d++)
                    {
                        dvs[vOff + d] += (float)(be * dDelta[d]);
                        accBeta += dDelta[d] * (vs[vOff + d] - mems[local * V + d]);
                        dm[d] = -be * dDelta[d];
                    }
                    dbs[row * Hn + h] += (float)accBeta;
                    // m = S'ᵀk (S' = decay·prev): dS' = dS + k ⊗ dm;  dk += S'·dm
                    double accA = 0;
                    for (int kk = 0; kk < K; kk++)
                    {
                        float kval = ks[kOff + kk];
                        long sr = (long)kk * V;
                        double accK = 0;
                        for (int d = 0; d < V; d++)
                        {
                            float sPrev = prev[pOff + sr + d];
                            accK += decay * sPrev * dm[d];
                            double dsp = dS[sr + d] + kval * dm[d];
                            accA += dsp * sPrev;
                            dS[sr + d] = dsp * decay;
                        }
                        dks[kOff + kk] += (float)accK;
                    }
                    // S' = exp(g)·prev: dg = Σ dS'⊙prev · exp(g)
                    dgs[row * Hn + h] += (float)(accA * decay);
                }
            }
        });
    }

    // ── loss and optimiser ───────────────────────────────────────────────

    public void RowArgmax(Tensor x, Tensor best)
    {
        var xs = H(x);
        var bs = H(best);
        int cols = x.Cols;
        For(x.Rows, r =>
        {
            var row = xs.AsSpan((int)((long)r * cols), cols);
            int arg = 0;
            for (int i = 1; i < cols; i++)
            {
                if (row[i] > row[arg]) arg = i;
            }
            bs[r] = arg;
        });
    }

    public void CrossEntropy(Tensor logits, IndexTensor targets, Tensor weight, Tensor loss)
    {
        var ls = H(logits);
        var ts = H(targets);
        var ws = H(weight);
        var los = H(loss);
        int vocab = logits.Cols;
        For(logits.Rows, r =>
        {
            var row = ls.AsSpan((int)((long)r * vocab), vocab);
            int target = ts[r];
            if (target < 0)
            {
                row.Clear();
                los[r] = 0;
                return;
            }
            float max = float.NegativeInfinity;
            for (int i = 0; i < vocab; i++)
            {
                max = Math.Max(max, row[i]);
            }
            double sum = 0;
            for (int i = 0; i < vocab; i++)
            {
                sum += Math.Exp(row[i] - max);
            }
            double lse = max + Math.Log(sum);
            los[r] = (float)(lse - row[target]);
            float w = ws[r];
            for (int i = 0; i < vocab; i++)
            {
                row[i] = (float)(Math.Exp(row[i] - lse) * w);
            }
            row[target] -= w;
        });
    }

    public double SumSquares(Tensor x)
    {
        var xs = H(x);
        double total = 0;
        object gate = new();
        Ranges(x.Length, (s, e) =>
        {
            double acc = 0;
            for (long i = s; i < e; i++)
            {
                acc += (double)xs[i] * xs[i];
            }
            lock (gate)
            {
                total += acc;
            }
        });
        return total;
    }

    public double Sum(Tensor x)
    {
        var xs = H(x);
        double total = 0;
        for (long i = 0; i < x.Length; i++)
        {
            total += xs[i];
        }
        return total;
    }

    public void AdamW(Tensor p, Tensor g, Tensor m, Tensor v, float lr, float beta1, float beta2, float eps, float weightDecay,
        float bias1, float bias2)
    {
        var ps = H(p);
        var gs = H(g);
        var ms = H(m);
        var vs = H(v);
        Ranges(p.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                float gi = gs[i];
                ms[i] = beta1 * ms[i] + (1 - beta1) * gi;
                vs[i] = beta2 * vs[i] + (1 - beta2) * gi * gi;
                float mh = ms[i] / bias1;
                float vh = vs[i] / bias2;
                ps[i] -= lr * (mh / (MathF.Sqrt(vh) + eps) + weightDecay * ps[i]);
            }
        });
    }
}
