using Amql.Vindex3;

namespace Amql.Inference;

/// <summary>
/// The managed path of a stream-mixed stack: <see cref="WindowMemoryForward"/>'s
/// walk over host arrays. The runtime holds one sequence. The first layer opens
/// a pass and the last one closes it, so layers run once each, in order, over
/// rows that continue the sequence.
/// </summary>
public sealed partial class GenericRuntime
{
    private WindowMemoryForward? _mixWalk;
    private WindowMemorySequence? _mixSequence;
    private int _mixNext;

    /// <summary>Diagnostics and tests: (layer, pass row, memory entries listed) and (layer, pass row, experts).</summary>
    public Action<int, int, int[]>? MemorySelectionTrace { get; set; }
    public Action<int, int, int[]>? ClampedExpertTrace { get; set; }

    private void ResetWindowMemoryState()
    {
        _mixSequence = null;
        _mixWalk = null;
        _mixNext = 0;
    }

    private Tensor2D RunStreamMixLayer(Tensor2D x, int layer, StreamMixLayerOp op, int[] queryPositions, bool appendKv)
    {
        if (x.Cols != _plan.ResidualWidth)
        {
            throw new ArgumentException($"layer {layer}: a {x.Cols}-wide residual, the mixed streams carry {_plan.ResidualWidth}");
        }
        _mixSequence ??= new WindowMemorySequence(_plan.Layers.Count);
        if (layer == 0)
        {
            _mixWalk = new WindowMemoryForward(op.Stack, new HostRowOps(this)) { SelectionTrace = MemorySelectionTrace, RoutingTrace = ClampedExpertTrace };
            _mixWalk.Begin([new WindowMemoryForward.Segment(_mixSequence, 0, x.Rows)]);
            _mixNext = 0;
        }
        if (!appendKv || layer != _mixNext || _mixWalk!.Rows != x.Rows || queryPositions.Length != x.Rows ||
            queryPositions[0] != _mixSequence.Position || queryPositions[^1] != _mixSequence.Position + x.Rows - 1)
        {
            throw new UnsupportedOperatorException(
                $"layer {layer}: a stack of mixed streams runs its layers once each, in order, over the tokens that follow position {_mixSequence.Position}");
        }
        var y = _mixWalk.Layer(layer, new RowBuf { Host = x.Data, Width = x.Cols, Rows = x.Rows });
        if (++_mixNext == _plan.Layers.Count)
        {
            _mixWalk.Advance();
        }
        var result = new Tensor2D(y.Host!, x.Rows, x.Cols);
        ApplyPatches(result, layer, queryPositions);
        Report(layer, "residual_out", null, result, 0);
        return result;
    }

    /// <summary>The streams of a pass's last rows read into one state by the last site, then normalised.</summary>
    private Tensor2D StreamMixFinal(Tensor2D x)
    {
        var walk = _mixWalk ?? throw new InvalidOperationException("the final read follows the layers of a pass");
        var state = walk.Final(new RowBuf { Host = x.Data, Width = x.Cols, Rows = x.Rows }, x.Rows);
        var result = new Tensor2D(state.Host!, x.Rows, _plan.HiddenSize);
        ApplyNorm(result, _plan.FinalNorm!, result.Cols);
        return result;
    }

    /// <summary>The operations alone, for tests that hold another engine's against them.</summary>
    internal RowOps WalkOps => new HostRowOps(this);

    private sealed class HostRowOps(GenericRuntime runtime) : RowOps
    {
        private WeightLoader Weights => runtime._weights;

        public override RowBuf Scratch(int rows, int width) => new() { Host = new float[checked(rows * width)], Rows = rows, Width = width };
        public override void Release(RowBuf buffer) { }
        public override void EndPass() { }
        public override RowBuf Keep(int rows, int width) => Scratch(rows, width);
        public override void Free(RowBuf buffer) => buffer.Host = null;

        public override void Upload(RowBuf target, ReadOnlySpan<float> values) => values.CopyTo(target.Host.AsSpan(target.Offset));
        public override void Download(RowBuf source, Span<float> values) => source.Host.AsSpan(source.Offset, values.Length).CopyTo(values);
        public override void Copy(RowBuf source, RowBuf target, int rows) => source.Span(rows).CopyTo(target.Host.AsSpan(target.Offset));

        private static Tensor2D Rows(RowBuf x, int rows) => new(x.Span(rows).ToArray(), rows, x.Width);

        public override void Product(ProductOp op, RowBuf x, RowBuf y, int rows) =>
            TensorOps.MatMulTransposedB(Rows(x, rows), Weights.Matrix(op.Weight, op.Rows, op.Cols)).Data.CopyTo(y.Span(rows));

        public override void GroupedProduct(ProductOp op, RowBuf x, RowBuf y, int rows, int groups)
        {
            var w = Weights.Matrix(op.Weight, op.Rows, op.Cols);
            int each = op.Rows / groups;
            for (int r = 0; r < rows; r++)
            {
                var source = x.At(r).Span(1);
                var target = y.At(r).Span(1);
                for (int o = 0; o < op.Rows; o++)
                {
                    target[o] = TensorOps.Dot(w.Row(o), source.Slice(o / each * op.Cols, op.Cols));
                }
            }
        }

        public override void Norm(OperandRef weight, int width, double eps, RowBuf x, RowBuf y, int rows)
        {
            var w = Weights.Vector(weight, width);
            for (int r = 0; r < rows; r++)
            {
                var target = y.At(r).Span(1);
                x.At(r).Span(1).CopyTo(target);
                Norms.ApplyRow(target, NormType.RmsNorm, eps, w, 0f);
            }
        }

        public override void Round(RowBuf x, int rows, int width, BlockQuantSpec spec) => ActivationQuant.Round(x.Span(rows), width, spec);

        public override void Rotate(RowBuf x, int rows, int groups, int groupWidth, int tail, float[] frequencies, RowBuf positions, bool inverse)
        {
            for (int r = 0; r < rows; r++)
            {
                var row = x.At(r).Span(1);
                double position = positions.Span(rows)[r];
                for (int p = 0; p < tail / 2; p++)
                {
                    double angle = position * frequencies[p];
                    float cos = (float)Math.Cos(angle), sin = (float)(inverse ? -Math.Sin(angle) : Math.Sin(angle));
                    for (int g = 0; g < groups; g++)
                    {
                        int at = g * groupWidth + groupWidth - tail + 2 * p;
                        float a = row[at], b = row[at + 1];
                        row[at] = a * cos - b * sin;
                        row[at + 1] = a * sin + b * cos;
                    }
                }
            }
        }

        public override void MixCoefficients(MixSiteOp site, StreamMixStack stack, RowBuf x, RowBuf projected, RowBuf read, RowBuf write, RowBuf mix, int rows)
        {
            int s = stack.Streams;
            var offsets = Weights.Vector(site.Base, (2 + s) * s);
            var scale = Weights.Vector(site.Scale, 3);
            for (int r = 0; r < rows; r++)
            {
                StreamMixKernel.Coefficients(x.At(r).Span(1), projected.At(r).Span(1), offsets, scale, s, stack.NormEps, stack.Iterations, stack.Eps,
                    read.At(r).Span(1), write.At(r).Span(1), mix.At(r).Span(1));
            }
        }

        public override void StreamRead(RowBuf x, RowBuf read, RowBuf output, int rows, int streams, int hidden) =>
            StreamMixKernel.Read(x.Span(rows), rows, streams, hidden, read.Span(rows), output.Span(rows));

        public override void StreamWrite(RowBuf branch, RowBuf x, RowBuf write, RowBuf mix, RowBuf y, int rows, int streams, int hidden) =>
            StreamMixKernel.Write(branch.Span(rows), x.Span(rows), rows, streams, hidden, write.Span(rows), mix.Span(rows), y.Span(rows));

        public override void Attend(RowBuf q, int rows, int heads, int dim, RowBuf window, int first, int span, RowBuf? memory,
            RowBuf? lists, int listed, OperandRef sink, float scale, RowBuf output)
        {
            var sinks = Weights.Vector(sink, heads);
            KernelPool.For(rows, r =>
            {
                var keys = new List<(float[] Data, int At)>();
                for (int j = Math.Max(0, first + r - span + 1); j <= first + r; j++)
                {
                    keys.Add((window.Host!, window.Offset + j * dim));
                }
                if (memory is not null && lists is not null)
                {
                    foreach (float entry in lists.At(r).Span(1))
                    {
                        if (entry >= 0)
                        {
                            keys.Add((memory.Host!, memory.Offset + (int)entry * dim));
                        }
                    }
                }
                var logits = new float[keys.Count];
                for (int h = 0; h < heads; h++)
                {
                    var query = q.At(r).Span(1).Slice(h * dim, dim);
                    float max = sinks[h];
                    for (int j = 0; j < logits.Length; j++)
                    {
                        logits[j] = TensorOps.Dot(query, keys[j].Data.AsSpan(keys[j].At, dim)) * scale;
                        max = MathF.Max(max, logits[j]);
                    }
                    double total = Math.Exp(sinks[h] - max);
                    for (int j = 0; j < logits.Length; j++)
                    {
                        logits[j] = MathF.Exp(logits[j] - max);
                        total += logits[j];
                    }
                    var target = output.At(r).Span(1).Slice(h * dim, dim);
                    target.Clear();
                    for (int j = 0; j < logits.Length; j++)
                    {
                        float p = (float)(logits[j] / total);
                        var value = keys[j].Data.AsSpan(keys[j].At, dim);
                        for (int i = 0; i < dim; i++)
                        {
                            target[i] += p * value[i];
                        }
                    }
                }
            });
        }

        public override void Select(RowBuf q, RowBuf weights, int rows, int heads, int dim, RowBuf? keys, long position, int ratio,
            float weightScale, RowBuf? within, RowBuf? blocks, int blockSize, RowBuf lists)
        {
            KernelPool.For(rows, r =>
            {
                var list = lists.At(r).Span(1);
                list.Fill(-1f);
                blocks?.At(r).Span(1).Fill(-1f);
                int visible = (int)((position + r + 1) / ratio);
                if (keys is null || visible == 0)
                {
                    return;
                }
                var scores = new float[visible];
                IndexScoreKernel.Scores(q.At(r).Span(1), weights.At(r).Span(1), weightScale, heads, dim, keys.Span(visible), visible, scores);
                bool[]? allowed = null;
                if (within is not null)
                {
                    allowed = new bool[visible];
                    foreach (float block in within.At(r).Span(1))
                    {
                        for (int m = (int)block * blockSize; block >= 0 && m < Math.Min(visible, ((int)block + 1) * blockSize); m++)
                        {
                            allowed[m] = true;
                        }
                    }
                }
                if (blocks is not null)
                {
                    Put(IndexScoreKernel.BestBlocks(scores, blocks.Width, blockSize), blocks.At(r).Span(1));
                }
                Put(IndexScoreKernel.TopK(scores, visible, lists.Width, allowed), list);
            });

            static void Put(int[] chosen, Span<float> target)
            {
                for (int i = 0; i < chosen.Length; i++)
                {
                    target[i] = chosen[i];
                }
            }
        }

        public override void Pool(RowBuf values, RowBuf gates, int groups, int ratio, int width, RowBuf output)
        {
            for (int g = 0; g < groups; g++)
            {
                var v = values.At(g * ratio).Span(ratio);
                var w = gates.At(g * ratio).Span(ratio);
                var target = output.At(g).Span(1);
                for (int c = 0; c < width; c++)
                {
                    float max = float.NegativeInfinity;
                    for (int i = 0; i < ratio; i++)
                    {
                        max = MathF.Max(max, w[i * width + c]);
                    }
                    float total = 0f, sum = 0f;
                    for (int i = 0; i < ratio; i++)
                    {
                        float p = MathF.Exp(w[i * width + c] - max);
                        total += p;
                        sum += p * v[i * width + c];
                    }
                    target[c] = sum / total;
                }
            }
        }

        public override void Route(ClampedExpertsOp op, RowBuf logits, RowBuf indices, RowBuf weights, int rows)
        {
            var bias = op.SelectionBias is { } b ? Weights.Vector(b, op.Experts) : null;
            for (int r = 0; r < rows; r++)
            {
                var row = logits.At(r).Span(1);
                var score = new float[op.Experts];
                for (int e = 0; e < score.Length; e++)
                {
                    // log(1 + e^x), without overflow
                    score[e] = MathF.Sqrt(MathF.Max(row[e], 0f) + float.LogP1(MathF.Exp(-MathF.Abs(row[e]))));
                }
                var chosen = Enumerable.Range(0, score.Length)
                    .OrderByDescending(e => bias is null ? score[e] : score[e] + bias[e]).ThenBy(e => e).Take(op.TopK).ToArray();
                float total = 0f;
                foreach (int e in chosen)
                {
                    total += score[e];
                }
                for (int k = 0; k < chosen.Length; k++)
                {
                    indices.At(r).Span(1)[k] = chosen[k];
                    weights.At(r).Span(1)[k] = score[chosen[k]] / (total + 1e-20f) * op.RouteScale;
                }
            }
        }

        public override void Experts(ClampedExpertsOp op, RowBuf x, RowBuf indices, RowBuf weights, RowBuf y, int rows, BlockQuantSpec? middle)
        {
            int inner = op.Intermediate, hidden = y.Width;
            var gateUp = runtime.Rows.Experts(op.GateUp, op.Experts, 2 * inner, hidden);
            var down = runtime.Rows.Experts(op.Down, op.Experts, hidden, inner);
            KernelPool.For(rows, r =>
            {
                var input = x.At(r).Span(1);
                var target = y.At(r).Span(1);
                target.Clear();
                var w = new float[Math.Max(hidden, inner)];
                var mid = new float[inner];
                for (int k = 0; k < op.TopK; k++)
                {
                    int e = (int)indices.At(r).Span(1)[k];
                    float weight = weights.At(r).Span(1)[k];
                    for (int j = 0; j < inner; j++)
                    {
                        gateUp.Row(e, j, w.AsSpan(0, hidden));
                        float gate = TensorOps.Dot(w.AsSpan(0, hidden), input);
                        gateUp.Row(e, inner + j, w.AsSpan(0, hidden));
                        mid[j] = weight * Glu(gate, TensorOps.Dot(w.AsSpan(0, hidden), input), op.Limit);
                    }
                    if (middle is not null)
                    {
                        ActivationQuant.Round(mid, inner, middle);
                    }
                    for (int i = 0; i < hidden; i++)
                    {
                        down.Row(e, i, w.AsSpan(0, inner));
                        target[i] += TensorOps.Dot(w.AsSpan(0, inner), mid);
                    }
                }
            });
        }

        private static float Glu(float gate, float up, float limit) =>
            Activations.Silu(MathF.Min(gate, limit)) * Math.Clamp(up, -limit, limit);

        public override void ClampedSwiglu(RowBuf gate, RowBuf up, RowBuf output, int rows, int width, float limit)
        {
            var g = gate.Span(rows);
            var u = up.Span(rows);
            var y = output.Span(rows);
            for (int i = 0; i < y.Length; i++)
            {
                y[i] = Glu(g[i], u[i], limit);
            }
        }

        public override void Add(RowBuf y, RowBuf z, int rows)
        {
            var a = y.Span(rows);
            var b = z.Span(rows);
            for (int i = 0; i < a.Length; i++)
            {
                a[i] += b[i];
            }
        }

        public override void NgramAdd(NgramEmbeddingOp op, int layer, RowBuf x, int rows)
        {
            var streams = new Tensor2D(x.Host!, rows, x.Width);
            AddInPlace(streams, runtime.RunNgramEmbedding(streams, layer, op));
        }
    }
}
