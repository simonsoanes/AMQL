using Amql.Vindex3;

namespace Amql.Inference.Audio;

/// <summary>
/// Runs a tower's program on the CPU: the reference the CUDA executor is checked against, and
/// the path a build without a GPU takes. Weights are read widened to f32 as each step needs them.
/// </summary>
public sealed class TowerCpu(TowerProgram program, OperandStore store, string objectId)
{
    private static readonly ParallelOptions Cores = new() { MaxDegreeOfParallelism = Math.Max(1, Math.Min(8, Environment.ProcessorCount / 4)) };

    /// <summary>What the last run held before each step, when <see cref="Keep"/> is set: by step index.</summary>
    public Dictionary<int, float[]>? Kept { get; private set; }
    public bool Keep { get; set; }

    private float[] W(string stem) => store.ResolveWidened(objectId, stem + ".weight", SegmentRead.Once).Values;
    private long[] Shape(string stem) => store.ShapeOf(objectId, stem + ".weight");
    private float[]? B(string stem) =>
        store.ContainsTensor(objectId, stem + ".bias") ? store.ResolveWidened(objectId, stem + ".bias", SegmentRead.Once).Values : null;

    /// <summary>The tower's output for one clip's features, [rows × <see cref="TowerProgram.OutWidth"/>].</summary>
    public float[] Run(LogMelFeatures features, out int rows) => Execute(features.Values, 0, 0, features, out rows);

    /// <summary>The program's output for rows [<paramref name="rows"/> × <paramref name="cols"/>] (a program
    /// over rows: time by channels), [outRows × <see cref="TowerProgram.OutWidth"/>].</summary>
    public float[] RunRows(float[] input, int rows, int cols, out int outRows)
    {
        if (input.Length != (long)rows * cols)
        {
            throw new ArgumentException($"{input.Length} values are not {rows} rows of {cols}");
        }
        if (program.InWidth > 0 && cols != program.InWidth)
        {
            throw new ArgumentException($"the program takes {program.InWidth} columns; {cols} were given");
        }
        return Execute(input, rows, cols, null, out outRows);
    }

    private float[] Execute(float[] start, int startRows, int startCols, LogMelFeatures? features, out int rows)
    {
        program.Check();
        Kept = Keep ? new Dictionary<int, float[]>() : null;
        // The current tensor: either [n, c, h, w] (dims set) or rows [rows × cols].
        float[] x = start;
        int n = 0, c = 0, h = 0, w = 0, cols = startCols;
        rows = startRows;
        int[]? heard = null;          // per chunk: heard length along w (or rows once flattened)
        int[] chunkRows = [];         // rows of each chunk once flattened
        bool grid = false;
        var saved = new Dictionary<string, float[]>();
        var shapes = new Dictionary<string, (int Rows, int Cols)>();
        int index = 0;
        foreach (var step in program.Flat())
        {
            if (Kept is not null)
            {
                Kept[index] = x;
            }
            index++;
            switch (step.Op)
            {
                case TowerStep.Ops.ChunkFrames:
                {
                    if (features is null)
                    {
                        throw new ContainerException("the program chunks features, but it was given rows");
                    }
                    int size = step.Size, frames = features.Frames, bins = features.Bins;
                    n = (frames + size - 1) / size;
                    c = 1; h = bins; w = size;
                    var chunked = new float[(long)n * h * w];
                    heard = new int[n];
                    for (int k = 0; k < n; k++)
                    {
                        heard[k] = Math.Clamp(features.ValidFrames - k * size, 0, size);
                        for (int b = 0; b < bins; b++)
                        {
                            for (int t = 0; t < size && k * size + t < frames; t++)
                            {
                                chunked[((long)k * h + b) * w + t] = features.Values[(long)b * frames + k * size + t];
                            }
                        }
                    }
                    x = chunked;
                    grid = true;
                    break;
                }
                case TowerStep.Ops.Conv2d:
                {
                    var shape = Shape(step.Tensor!);
                    int co = (int)shape[0], ci = (int)shape[1], kh = (int)shape[2], kw = (int)shape[3];
                    if (!grid || ci != c)
                    {
                        throw new ContainerException($"the tower's '{step.Tensor}' takes {ci} channels; the step before gives {c}");
                    }
                    var weight = W(step.Tensor!);
                    var bias = B(step.Tensor!);
                    int s = step.Stride, p = step.Padding;
                    int ho = TowerProgram.Convolved(h, kh, s, p), wo = TowerProgram.Convolved(w, kw, s, p);
                    var output = new float[(long)n * co * ho * wo];
                    var input = x;
                    int hh = h, ww = w;
                    Parallel.For(0, n * co, Cores, job =>
                    {
                        int k = job / co, o = job % co;
                        float b0 = bias?[o] ?? 0f;
                        for (int y = 0; y < ho; y++)
                        {
                            for (int t = 0; t < wo; t++)
                            {
                                float acc = b0;
                                for (int i = 0; i < ci; i++)
                                {
                                    for (int dy = 0; dy < kh; dy++)
                                    {
                                        int iy = y * s - p + dy;
                                        if ((uint)iy >= (uint)hh)
                                        {
                                            continue;
                                        }
                                        long rowBase = (((long)k * ci + i) * hh + iy) * ww;
                                        long wBase = (((long)o * ci + i) * kh + dy) * kw;
                                        for (int dx = 0; dx < kw; dx++)
                                        {
                                            int it = t * s - p + dx;
                                            if ((uint)it < (uint)ww)
                                            {
                                                acc += weight[wBase + dx] * input[rowBase + it];
                                            }
                                        }
                                    }
                                }
                                output[(((long)k * co + o) * ho + y) * wo + t] = Activate(step.Activation, acc);
                            }
                        }
                    });
                    for (int k = 0; k < n; k++)
                    {
                        heard![k] = TowerProgram.Convolved(heard[k], kw, s, p);
                    }
                    x = output;
                    c = co; h = ho; w = wo;
                    break;
                }
                case TowerStep.Ops.FlattenChunks:
                {
                    if (!grid)
                    {
                        throw new ContainerException("the tower flattens what is not a grid");
                    }
                    rows = n * w;
                    cols = c * h;
                    var flat = new float[(long)rows * cols];
                    for (int k = 0; k < n; k++)
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            for (int y = 0; y < h; y++)
                            {
                                for (int t = 0; t < w; t++)
                                {
                                    flat[((long)k * w + t) * cols + ch * h + y] = x[(((long)k * c + ch) * h + y) * w + t];
                                }
                            }
                        }
                    }
                    chunkRows = Enumerable.Repeat(w, n).ToArray();
                    x = flat;
                    grid = false;
                    break;
                }
                case TowerStep.Ops.Linear:
                {
                    var shape = Shape(step.Tensor!);
                    int outW = (int)shape[0], inW = (int)shape[1];
                    if (grid || inW != cols)
                    {
                        throw new ContainerException($"the tower's '{step.Tensor}' takes {inW} columns; the step before gives {cols}");
                    }
                    x = Linear(x, rows, inW, W(step.Tensor!), B(step.Tensor!), outW, step.Activation);
                    cols = outW;
                    break;
                }
                case TowerStep.Ops.Positions:
                {
                    var pe = new float[cols];
                    int r0 = 0;
                    foreach (int cr in chunkRows)
                    {
                        for (int t = 0; t < cr; t++)
                        {
                            TowerProgram.Sinusoid(t, cols, step.MaxTimescale, pe);
                            for (int j = 0; j < cols; j++)
                            {
                                x[(long)(r0 + t) * cols + j] += pe[j];
                            }
                        }
                        r0 += cr;
                    }
                    break;
                }
                case TowerStep.Ops.KeepHeard:
                {
                    var keep = new List<float>();
                    int r0 = 0, kept = 0;
                    var newChunkRows = new int[chunkRows.Length];
                    for (int k = 0; k < chunkRows.Length; k++)
                    {
                        int take = Math.Min(heard![k], chunkRows[k]);
                        keep.AddRange(x.AsSpan(r0 * cols, take * cols).ToArray());
                        newChunkRows[k] = take;
                        kept += take;
                        r0 += chunkRows[k];
                    }
                    x = keep.ToArray();
                    rows = kept;
                    chunkRows = newChunkRows;
                    break;
                }
                case TowerStep.Ops.LayerNorm:
                {
                    var g = W(step.Tensor!);
                    var b = B(step.Tensor!);
                    var y = new float[x.Length];
                    float eps = (float)step.Eps;
                    var src = x;
                    int cc = cols;
                    Parallel.For(0, rows, Cores, r =>
                    {
                        var row = src.AsSpan(r * cc, cc);
                        double mean = 0;
                        foreach (float v in row) mean += v;
                        mean /= cc;
                        double var = 0;
                        foreach (float v in row) var += (v - mean) * (v - mean);
                        float inv = (float)(1.0 / Math.Sqrt(var / cc + eps));
                        for (int j = 0; j < cc; j++)
                        {
                            y[r * cc + j] = (float)(row[j] - mean) * inv * g[j] + (b?[j] ?? 0f);
                        }
                    });
                    x = y;
                    break;
                }
                case TowerStep.Ops.Attention:
                    x = Attention(step, x, rows, cols);
                    break;
                case TowerStep.Ops.Save:
                    saved[step.Name!] = x;
                    shapes[step.Name!] = (rows, cols);
                    break;
                case TowerStep.Ops.Add:
                {
                    var other = Register(saved, step.Name!);
                    if (other.Length != x.Length)
                    {
                        throw new ContainerException($"the tower adds '{step.Name}' ({other.Length} values) to {x.Length}");
                    }
                    var sum = new float[x.Length];
                    for (int i = 0; i < sum.Length; i++)
                    {
                        sum[i] = x[i] + other[i];
                    }
                    x = sum;
                    break;
                }
                case TowerStep.Ops.Load:
                    x = Register(saved, step.Name!);
                    (rows, cols) = shapes[step.Name!];
                    break;
                case TowerStep.Ops.Conv1d:
                    x = Conv1d(x, rows, cols, step.Tensor!, step.Stride, step.Dilation, step.Groups, step.PadMode!, step.Activation, out rows, out cols);
                    break;
                case TowerStep.Ops.ConvTranspose1d:
                    x = ConvTranspose1d(x, rows, cols, step, out rows, out cols);
                    break;
                case TowerStep.Ops.ChainedSplitConv1d:
                    x = ChainedSplit(x, rows, cols, step);
                    break;
                case TowerStep.Ops.Activate:
                {
                    var y = new float[x.Length];
                    for (int i = 0; i < y.Length; i++)
                    {
                        y[i] = Activate(step.Activation, x[i]);
                    }
                    x = y;
                    break;
                }
                case TowerStep.Ops.SnakeBeta:
                {
                    var alpha = Vector(step.Tensor! + ".alpha", cols);
                    var beta = Vector(step.Tensor! + ".beta", cols);
                    float eps = (float)step.Eps;
                    var a = new float[cols];
                    var inv = new float[cols];
                    for (int j = 0; j < cols; j++)
                    {
                        a[j] = MathF.Exp(alpha[j]);
                        inv[j] = 1f / (MathF.Exp(beta[j]) + eps);
                    }
                    var y = new float[x.Length];
                    var src = x;
                    int cc = cols;
                    Parallel.For(0, rows, Cores, r =>
                    {
                        for (int j = 0; j < cc; j++)
                        {
                            float v = src[(long)r * cc + j];
                            float sn = MathF.Sin(v * a[j]);
                            y[(long)r * cc + j] = v + inv[j] * sn * sn;
                        }
                    });
                    x = y;
                    break;
                }
                case TowerStep.Ops.Scale:
                {
                    var g = Vector(step.Param!, cols);
                    var y = new float[x.Length];
                    for (long i = 0; i < y.Length; i++)
                    {
                        y[i] = x[i] * g[i % cols];
                    }
                    x = y;
                    break;
                }
                case TowerStep.Ops.RmsNorm:
                {
                    var g = Vector(step.Tensor! + ".weight", cols);
                    var y = new float[x.Length];
                    double eps = step.Eps;
                    var src = x;
                    int cc = cols;
                    Parallel.For(0, rows, Cores, r =>
                    {
                        var row = src.AsSpan(r * cc, cc);
                        double sq = 0;
                        foreach (float v in row) sq += (double)v * v;
                        float inv = (float)(1.0 / Math.Sqrt(sq / cc + eps));
                        for (int j = 0; j < cc; j++)
                        {
                            y[(long)r * cc + j] = row[j] * inv * g[j];
                        }
                    });
                    x = y;
                    break;
                }
                case TowerStep.Ops.Mul:
                {
                    var other = Register(saved, step.Name!);
                    var (oRows, oCols) = shapes[step.Name!];
                    if (oCols != cols || (oRows != rows && oRows != 1 && rows != 1))
                    {
                        throw new ContainerException($"the tower multiplies [{rows}×{cols}] by '{step.Name}' [{oRows}×{oCols}]");
                    }
                    int outRows = Math.Max(rows, oRows);
                    var y = new float[(long)outRows * cols];
                    for (int r = 0; r < outRows; r++)
                    {
                        long a0 = (long)(rows == 1 ? 0 : r) * cols, b0 = (long)(oRows == 1 ? 0 : r) * cols;
                        for (int j = 0; j < cols; j++)
                        {
                            y[(long)r * cols + j] = x[a0 + j] * other[b0 + j];
                        }
                    }
                    x = y;
                    rows = outRows;
                    break;
                }
                case TowerStep.Ops.SliceColumns:
                {
                    if (step.Start + step.Width > cols)
                    {
                        throw new ContainerException($"the tower takes columns {step.Start}..{step.Start + step.Width - 1} of {cols}");
                    }
                    var y = new float[(long)rows * step.Width];
                    for (int r = 0; r < rows; r++)
                    {
                        Array.Copy(x, (long)r * cols + step.Start, y, (long)r * step.Width, step.Width);
                    }
                    x = y;
                    cols = step.Width;
                    break;
                }
                case TowerStep.Ops.ConcatColumns:
                {
                    var parts = step.Names!.Select(name => (X: Register(saved, name), Shape: shapes[name])).ToList();
                    int outRows = parts.Max(p => p.Shape.Rows);
                    if (parts.Any(p => p.Shape.Rows != outRows && p.Shape.Rows != 1))
                    {
                        throw new ContainerException("the tower joins registers of different row counts");
                    }
                    int outCols = parts.Sum(p => p.Shape.Cols);
                    var y = new float[(long)outRows * outCols];
                    for (int r = 0; r < outRows; r++)
                    {
                        int at = 0;
                        foreach (var (px, (pr, pc)) in parts)
                        {
                            Array.Copy(px, (long)(pr == 1 ? 0 : r) * pc, y, (long)r * outCols + at, pc);
                            at += pc;
                        }
                    }
                    x = y;
                    rows = outRows;
                    cols = outCols;
                    break;
                }
                case TowerStep.Ops.MeanRows:
                {
                    var y = new float[cols];
                    for (int j = 0; j < cols; j++)
                    {
                        double sum = 0;
                        for (int r = 0; r < rows; r++)
                        {
                            sum += x[(long)r * cols + j];
                        }
                        y[j] = (float)(sum / rows);
                    }
                    x = y;
                    rows = 1;
                    break;
                }
                case TowerStep.Ops.SoftmaxRows:
                {
                    var y = new float[x.Length];
                    for (int j = 0; j < cols; j++)
                    {
                        float top = float.NegativeInfinity;
                        for (int r = 0; r < rows; r++)
                        {
                            top = MathF.Max(top, x[(long)r * cols + j]);
                        }
                        double sum = 0;
                        for (int r = 0; r < rows; r++)
                        {
                            float e = MathF.Exp(x[(long)r * cols + j] - top);
                            y[(long)r * cols + j] = e;
                            sum += e;
                        }
                        for (int r = 0; r < rows; r++)
                        {
                            y[(long)r * cols + j] = (float)(y[(long)r * cols + j] / sum);
                        }
                    }
                    x = y;
                    break;
                }
                case TowerStep.Ops.PoolStats:
                {
                    float[]? weights = null;
                    if (step.Name is not null)
                    {
                        weights = Register(saved, step.Name);
                        if (shapes[step.Name] != (rows, cols))
                        {
                            throw new ContainerException($"the tower pools [{rows}×{cols}] with weights '{step.Name}' of another shape");
                        }
                    }
                    var y = new float[2 * cols];
                    for (int j = 0; j < cols; j++)
                    {
                        double mean = 0;
                        for (int r = 0; r < rows; r++)
                        {
                            double wt = weights?[(long)r * cols + j] ?? 1.0 / rows;
                            mean += wt * x[(long)r * cols + j];
                        }
                        double var = 0;
                        for (int r = 0; r < rows; r++)
                        {
                            double wt = weights?[(long)r * cols + j] ?? 1.0 / rows;
                            double d = x[(long)r * cols + j] - mean;
                            var += wt * d * d;
                        }
                        y[j] = (float)mean;
                        y[cols + j] = (float)Math.Sqrt(Math.Max(var, step.Eps));
                    }
                    x = y;
                    rows = 1;
                    cols *= 2;
                    break;
                }
                case TowerStep.Ops.CodebookSum:
                    x = CodebookSum(x, rows, cols, step, out cols);
                    break;
                case TowerStep.Ops.CodeEmbedding:
                    x = CodeEmbedding(x, rows, cols, step, out cols);
                    break;
                case TowerStep.Ops.Clamp:
                {
                    float lo = (float)step.Min, hi = (float)step.Max;
                    var y = new float[x.Length];
                    for (int i = 0; i < y.Length; i++)
                    {
                        y[i] = Math.Clamp(x[i], lo, hi);
                    }
                    x = y;
                    break;
                }
                default:
                    throw new UnsupportedOperatorException($"tower step '{step.Op}'");
            }
        }
        if (grid || cols != program.OutWidth)
        {
            throw new ContainerException($"the tower's program ends with {cols} columns; the text model takes {program.OutWidth}");
        }
        return x;
    }

    public static float[] Linear(float[] x, int rows, int inW, float[] weight, float[]? bias, int outW, string? activation)
    {
        var y = new float[(long)rows * outW];
        Parallel.For(0, outW, Cores, o =>
        {
            var wRow = weight.AsSpan(o * inW, inW);
            float b = bias?[o] ?? 0f;
            for (int r = 0; r < rows; r++)
            {
                var xRow = x.AsSpan(r * inW, inW);
                float acc = 0f;
                for (int j = 0; j < inW; j++)
                {
                    acc += wRow[j] * xRow[j];
                }
                y[(long)r * outW + o] = Activate(activation, acc + b);
            }
        });
        return y;
    }

    private float[] Attention(TowerStep step, float[] x, int rows, int cols)
    {
        var qShape = Shape(step.Q!);
        var kShape = Shape(step.K!);
        int qWidth = (int)qShape[0], kWidth = (int)kShape[0];
        int heads = step.Heads, d = qWidth / heads;
        if (qShape[1] != cols || qWidth % heads != 0 || kWidth % d != 0 || heads % (kWidth / d) != 0)
        {
            throw new ContainerException($"the tower's attention '{step.Q}' does not fit {heads} heads over {cols} columns");
        }
        int kvHeads = kWidth / d, group = heads / kvHeads;
        var q = Linear(x, rows, cols, W(step.Q!), B(step.Q!), qWidth, null);
        var k = Linear(x, rows, cols, W(step.K!), B(step.K!), kWidth, null);
        var v = Linear(x, rows, cols, W(step.V!), B(step.V!), kWidth, null);
        if (step.RopeTheta > 0)
        {
            Rotate(q, rows, qWidth, d, step.RopeTheta);
            Rotate(k, rows, kWidth, d, step.RopeTheta);
        }
        var ctx = new float[(long)rows * qWidth];
        float scale = 1f / MathF.Sqrt(d);
        // Which rows each row sees: its window both ways, or (causal) itself and the window's rows before it.
        var windows = step.Causal ? new[] { (Start: 0, Rows: rows) } : TowerProgram.Windows(rows, step.Window).ToArray();
        bool causal = step.Causal;
        int span = step.Window;
        Parallel.ForEach(windows.SelectMany(win => Enumerable.Range(0, heads).Select(hd => (win, hd))), Cores, job =>
        {
            var ((start, count), hd) = job;
            int kv = hd / group;
            var scores = new float[count];
            for (int i = 0; i < count; i++)
            {
                int qi = start + i;
                int lo = 0, hi = count;
                if (causal)
                {
                    hi = i + 1;
                    lo = span > 0 ? Math.Max(0, i - span + 1) : 0;
                }
                float top = float.NegativeInfinity;
                for (int j = lo; j < hi; j++)
                {
                    float s = 0f;
                    for (int e = 0; e < d; e++)
                    {
                        s += q[(long)qi * qWidth + hd * d + e] * k[(long)(start + j) * kWidth + kv * d + e];
                    }
                    scores[j] = s * scale;
                    top = MathF.Max(top, scores[j]);
                }
                float sum = 0f;
                for (int j = lo; j < hi; j++)
                {
                    scores[j] = MathF.Exp(scores[j] - top);
                    sum += scores[j];
                }
                for (int e = 0; e < d; e++)
                {
                    float acc = 0f;
                    for (int j = lo; j < hi; j++)
                    {
                        acc += scores[j] * v[(long)(start + j) * kWidth + kv * d + e];
                    }
                    ctx[(long)qi * qWidth + hd * d + e] = acc / sum;
                }
            }
        });
        var oShape = Shape(step.O!);
        if (oShape[1] != qWidth)
        {
            throw new ContainerException($"the tower's '{step.O}' takes {oShape[1]} columns; the heads give {qWidth}");
        }
        return Linear(ctx, rows, qWidth, W(step.O!), B(step.O!), (int)oShape[0], null);
    }

    /// <summary>Rotary positions on each head of each row (pairs i, i + d/2; position = row index).</summary>
    public static void Rotate(float[] x, int rows, int width, int d, double theta)
    {
        int half = d / 2;
        var inv = new double[half];
        for (int i = 0; i < half; i++)
        {
            inv[i] = 1.0 / Math.Pow(theta, 2.0 * i / d);
        }
        for (int r = 0; r < rows; r++)
        {
            for (int i = 0; i < half; i++)
            {
                // As the reference: f32 angle, f32 cos and sin.
                float angle = (float)r * (float)inv[i];
                float cos = MathF.Cos(angle), sin = MathF.Sin(angle);
                for (int h0 = 0; h0 < width; h0 += d)
                {
                    long a = (long)r * width + h0 + i, b = a + half;
                    float x1 = x[a], x2 = x[b];
                    x[a] = x1 * cos - x2 * sin;
                    x[b] = x2 * cos + x1 * sin;
                }
            }
        }
    }

    private static float[] Register(Dictionary<string, float[]> saved, string name) =>
        saved.TryGetValue(name, out var x) ? x : throw new ContainerException($"the tower reads a register '{name}' it never saved");

    private float[] Vector(string name, int length)
    {
        var shape = store.ShapeOf(objectId, name);
        if (shape.Length != 1 || shape[0] != length)
        {
            throw new ContainerException($"the tower's '{name}' is [{string.Join(", ", shape)}]; {length} values were expected");
        }
        return store.ResolveWidened(objectId, name, SegmentRead.Once).Values;
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = a.Length, i = 0;
        var acc = System.Numerics.Vector<float>.Zero;
        int width = System.Numerics.Vector<float>.Count;
        for (; i <= n - width; i += width)
        {
            acc += new System.Numerics.Vector<float>(a[i..]) * new System.Numerics.Vector<float>(b[i..]);
        }
        float sum = System.Numerics.Vector.Sum(acc);
        for (; i < n; i++)
        {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /// <summary>A conv1d over rows [t × c]: weight [c' × c/g × k], read as taps [k][c'][c/g].</summary>
    private float[] Conv1d(float[] x, int rows, int cols, string stem, int stride, int dilation, int groups, string padMode,
        string? activation, out int outRows, out int outCols)
    {
        var shape = Shape(stem);
        if (shape.Length != 3)
        {
            throw new ContainerException($"the tower's '{stem}' is not a conv1d weight");
        }
        int co = (int)shape[0], cig = (int)shape[1], kernel = (int)shape[2];
        stride = Math.Max(1, stride);
        dilation = Math.Max(1, dilation);
        groups = Math.Max(1, groups);
        if (cig * groups != cols || co % groups != 0)
        {
            throw new ContainerException($"the tower's '{stem}' takes {cig}×{groups} channels; the step before gives {cols}");
        }
        int effective = (kernel - 1) * dilation + 1;
        int left, right;
        switch (padMode)
        {
            case "causal":
                (left, right) = TowerProgram.CausalPad(rows, kernel, stride, dilation);
                break;
            case "reflect_same":
                left = (effective - 1) / 2;
                right = effective - 1 - left;
                if ((left > 0 || right > 0) && Math.Max(left, right) >= rows)
                {
                    throw new ContainerException($"the tower reflects {Math.Max(left, right)} rows of a {rows}-row input");
                }
                break;
            default:
                left = right = 0;
                break;
        }
        bool reflect = padMode == "reflect_same";
        int padded = rows + left + right;
        outRows = padded < effective ? 0 : (padded - effective) / stride + 1;
        outCols = co;
        var weight = W(stem);
        var bias = B(stem);
        int og = co / groups;
        // taps[k][o][i]: each output channel's weights for one tap, contiguous over its group's inputs.
        var taps = new float[(long)kernel * co * cig];
        for (int o = 0; o < co; o++)
        {
            for (int i = 0; i < cig; i++)
            {
                for (int t = 0; t < kernel; t++)
                {
                    taps[((long)t * co + o) * cig + i] = weight[((long)o * cig + i) * kernel + t];
                }
            }
        }
        var y = new float[(long)outRows * co];
        int nRows = rows, nOut = outRows;
        // A depthwise (one channel per group) conv reads one column per output: a k-tap filter.
        Parallel.For(0, (nOut + 15) / 16, Cores, block =>
        {
            var gathered = new float[cols];
            for (int r = block * 16; r < Math.Min(nOut, block * 16 + 16); r++)
            {
                var outRow = y.AsSpan((int)((long)r * co), co);
                for (int o = 0; o < co; o++)
                {
                    outRow[o] = bias?[o] ?? 0f;
                }
                for (int t = 0; t < kernel; t++)
                {
                    int src = r * stride - left + t * dilation;
                    if (src < 0 || src >= nRows)
                    {
                        if (!reflect)
                        {
                            continue;
                        }
                        src = src < 0 ? -src : 2 * (nRows - 1) - src;
                    }
                    var inRow = x.AsSpan((int)((long)src * cols), cols);
                    for (int o = 0; o < co; o++)
                    {
                        int g = o / og;
                        outRow[o] += Dot(taps.AsSpan((int)(((long)t * co + o) * cig), cig), inRow.Slice(g * cig, cig));
                    }
                }
                if (activation is not null)
                {
                    for (int o = 0; o < co; o++)
                    {
                        outRow[o] = Activate(activation, outRow[o]);
                    }
                }
            }
        });
        return y;
    }

    /// <summary>A transposed conv1d over rows: weight [c × c' × k]; input row t adds to rows t·stride + k.</summary>
    private float[] ConvTranspose1d(float[] x, int rows, int cols, TowerStep step, out int outRows, out int outCols)
    {
        var shape = Shape(step.Tensor!);
        if (shape.Length != 3 || shape[0] != cols)
        {
            throw new ContainerException($"the tower's '{step.Tensor}' takes {(shape.Length == 3 ? shape[0] : 0)} channels; the step before gives {cols}");
        }
        int co = (int)shape[1], kernel = (int)shape[2], stride = step.Stride;
        int full = (rows - 1) * stride + kernel;
        int skip = step.TrimStart;
        outRows = Math.Max(0, full - step.Trim - skip);
        outCols = co;
        var weight = W(step.Tensor!);
        var bias = B(step.Tensor!);
        // taps[k][o][i]
        var taps = new float[(long)kernel * co * cols];
        for (int i = 0; i < cols; i++)
        {
            for (int o = 0; o < co; o++)
            {
                for (int t = 0; t < kernel; t++)
                {
                    taps[((long)t * co + o) * cols + i] = weight[((long)i * co + o) * kernel + t];
                }
            }
        }
        var y = new float[(long)outRows * co];
        int nRows = rows, nOut = outRows, ci = cols;
        string? act = step.Activation;
        Parallel.For(0, (nOut + 15) / 16, Cores, block =>
        {
            for (int p = block * 16; p < Math.Min(nOut, block * 16 + 16); p++)
            {
                var outRow = y.AsSpan((int)((long)p * co), co);
                for (int o = 0; o < co; o++)
                {
                    outRow[o] = bias?[o] ?? 0f;
                }
                // Rows t with t·stride ≤ q < t·stride + k, q the row of the full output.
                int q = p + skip;
                int tHi = Math.Min(nRows - 1, q / stride);
                for (int t = tHi; t >= 0 && q - t * stride < kernel; t--)
                {
                    int tap = q - t * stride;
                    var inRow = x.AsSpan((int)((long)t * ci), ci);
                    for (int o = 0; o < co; o++)
                    {
                        outRow[o] += Dot(taps.AsSpan((int)(((long)tap * co + o) * ci), ci), inRow);
                    }
                }
                if (act is not null)
                {
                    for (int o = 0; o < co; o++)
                    {
                        outRow[o] = Activate(act, outRow[o]);
                    }
                }
            }
        });
        return y;
    }

    private float[] ChainedSplit(float[] x, int rows, int cols, TowerStep step)
    {
        int parts = step.Parts;
        if (cols % parts != 0)
        {
            throw new ContainerException($"the tower splits {cols} channels into {parts} parts");
        }
        int width = cols / parts;
        var y = new float[x.Length];
        float[]? previous = null;
        for (int part = 0; part < parts; part++)
        {
            var slice = new float[(long)rows * width];
            for (int r = 0; r < rows; r++)
            {
                Array.Copy(x, (long)r * cols + part * width, slice, (long)r * width, width);
            }
            float[] output;
            if (part == 0)
            {
                output = slice;
            }
            else
            {
                if (part >= 2)
                {
                    for (int i = 0; i < slice.Length; i++)
                    {
                        slice[i] += previous![i];
                    }
                }
                string stem = step.Tensor!.Replace("{k}", (part - 1).ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
                output = Conv1d(slice, rows, width, stem, step.Stride, step.Dilation, 1, step.PadMode!, step.Activation, out int outRows, out int outCols);
                if (outRows != rows || outCols != width)
                {
                    throw new ContainerException($"the tower's '{stem}' changes the shape of its part");
                }
            }
            for (int r = 0; r < rows; r++)
            {
                Array.Copy(output, (long)r * width, y, (long)r * cols + part * width, width);
            }
            previous = output;
        }
        return y;
    }

    private float[] CodeEmbedding(float[] codes, int rows, int cols, TowerStep step, out int outCols)
    {
        if (step.First + step.Count > cols)
        {
            throw new ContainerException($"the tower reads codebooks {step.First}..{step.First + step.Count - 1} of {cols} columns of codes");
        }
        var shape = Shape(step.Tensor!);
        int entries = (int)shape[0], dim = (int)shape[1];
        var table = W(step.Tensor!);
        var y = new float[(long)rows * dim];
        float scale = step.Mean ? 1f / step.Count : 1f;
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < step.Count; j++)
            {
                int code = (int)codes[(long)r * cols + step.First + j];
                if (code < 0 || code >= step.Stride || (long)j * step.Stride + code >= entries)
                {
                    throw new ArgumentException($"code {code} at frame {r} is outside codebook {step.First + j}'s {step.Stride} entries");
                }
                long at = ((long)j * step.Stride + code) * dim;
                for (int e = 0; e < dim; e++)
                {
                    y[(long)r * dim + e] += table[at + e] * scale;
                }
            }
        }
        outCols = dim;
        return y;
    }

    private float[] CodebookSum(float[] codes, int rows, int cols, TowerStep step, out int outCols)
    {
        if (step.First + step.Count > cols)
        {
            throw new ContainerException($"the tower reads codebooks {step.First}..{step.First + step.Count - 1} of {cols} columns of codes");
        }
        float[]? y = null;
        int dim = 0;
        for (int j = 0; j < step.Count; j++)
        {
            string stem = step.Tensor!.Replace("{j}", j.ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
            var shape = store.ShapeOf(objectId, stem + ".embedding_sum");
            int entries = (int)shape[0];
            dim = (int)shape[1];
            var sums = store.ResolveWidened(objectId, stem + ".embedding_sum", SegmentRead.Once).Values;
            var usage = Vector(stem + ".cluster_usage", entries);
            y ??= new float[(long)rows * dim];
            for (int r = 0; r < rows; r++)
            {
                int code = (int)codes[(long)r * cols + step.First + j];
                if ((uint)code >= (uint)entries)
                {
                    throw new ArgumentException($"code {code} at frame {r} is outside codebook {step.First + j}'s {entries} entries");
                }
                float n = MathF.Max(usage[code], (float)step.Eps);
                for (int e = 0; e < dim; e++)
                {
                    y[(long)r * dim + e] += sums[(long)code * dim + e] / n;
                }
            }
        }
        outCols = dim;
        return y!;
    }

    public static float Activate(string? fn, float x) => fn switch
    {
        null => x,
        "gelu_erf" => Gelu.Exact(x),
        "gelu_tanh" => Activations.GeluTanh(x),
        "silu" => x / (1f + MathF.Exp(-x)),
        "relu" => MathF.Max(0f, x),
        "tanh" => MathF.Tanh(x),
        "sigmoid" => 1f / (1f + MathF.Exp(-x)),
        "elu" => x > 0 ? x : MathF.Exp(x) - 1f,
        _ => throw new UnsupportedOperatorException($"activation '{fn}'"),
    };
}
