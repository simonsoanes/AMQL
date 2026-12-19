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
    public float[] Run(LogMelFeatures features, out int rows)
    {
        program.Check();
        Kept = Keep ? new Dictionary<int, float[]>() : null;
        // The current tensor: either [n, c, h, w] (dims set) or rows [rows × cols].
        float[] x = features.Values;
        int n = 0, c = 0, h = 0, w = 0, cols = 0;
        rows = 0;
        int[]? heard = null;          // per chunk: heard length along w (or rows once flattened)
        int[] chunkRows = [];         // rows of each chunk once flattened
        bool grid = false;
        var saved = new Dictionary<string, float[]>();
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
                    break;
                case TowerStep.Ops.Add:
                {
                    var other = saved[step.Name!];
                    var sum = new float[x.Length];
                    for (int i = 0; i < sum.Length; i++)
                    {
                        sum[i] = x[i] + other[i];
                    }
                    x = sum;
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
        int heads = step.Heads, d = cols / heads;
        float[] Project(string stem) => Linear(x, rows, cols, W(stem), B(stem), cols, null);
        var q = Project(step.Q!);
        var k = Project(step.K!);
        var v = Project(step.V!);
        var ctx = new float[(long)rows * cols];
        float scale = 1f / MathF.Sqrt(d);
        var windows = TowerProgram.Windows(rows, step.Window).ToArray();
        Parallel.ForEach(windows.SelectMany(win => Enumerable.Range(0, heads).Select(hd => (win, hd))), Cores, job =>
        {
            var ((start, count), hd) = job;
            var scores = new float[count];
            for (int i = 0; i < count; i++)
            {
                int qi = start + i;
                float top = float.NegativeInfinity;
                for (int j = 0; j < count; j++)
                {
                    float s = 0f;
                    for (int e = 0; e < d; e++)
                    {
                        s += q[(long)qi * cols + hd * d + e] * k[(long)(start + j) * cols + hd * d + e];
                    }
                    scores[j] = s * scale;
                    top = MathF.Max(top, scores[j]);
                }
                float sum = 0f;
                for (int j = 0; j < count; j++)
                {
                    scores[j] = MathF.Exp(scores[j] - top);
                    sum += scores[j];
                }
                for (int e = 0; e < d; e++)
                {
                    float acc = 0f;
                    for (int j = 0; j < count; j++)
                    {
                        acc += scores[j] * v[(long)(start + j) * cols + hd * d + e];
                    }
                    ctx[(long)qi * cols + hd * d + e] = acc / sum;
                }
            }
        });
        return Linear(ctx, rows, cols, W(step.O!), B(step.O!), cols, null);
    }

    public static float Activate(string? fn, float x) => fn switch
    {
        null => x,
        "gelu_erf" => Gelu.Exact(x),
        "gelu_tanh" => Activations.GeluTanh(x),
        "silu" => x / (1f + MathF.Exp(-x)),
        "relu" => MathF.Max(0f, x),
        _ => throw new UnsupportedOperatorException($"activation '{fn}'"),
    };
}
