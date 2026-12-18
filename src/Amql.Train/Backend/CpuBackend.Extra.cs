using System.Numerics;

namespace Amql.Train;

/// <summary>The managed kernels of <see cref="IBackend"/>'s extra operators (IBackend.Extra.cs).</summary>
public sealed partial class CpuBackend
{
    // ── rows ─────────────────────────────────────────────────────────────

    public void RowSoftmax(Tensor x, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        int c = x.Cols;
        For(x.Rows, r =>
        {
            long o = (long)r * c;
            double max = double.NegativeInfinity;
            for (int j = 0; j < c; j++)
            {
                max = Math.Max(max, xs[o + j]);
            }
            double sum = 0;
            for (int j = 0; j < c; j++)
            {
                double e = Math.Exp(xs[o + j] - max);
                ys[o + j] = (float)e;
                sum += e;
            }
            float inv = (float)(1.0 / sum);
            for (int j = 0; j < c; j++)
            {
                ys[o + j] *= inv;
            }
        });
    }

    public void RowSoftmaxBackward(Tensor y, Tensor dy, Tensor dx)
    {
        var ys = H(y);
        var dys = H(dy);
        var dxs = H(dx);
        int c = y.Cols;
        For(y.Rows, r =>
        {
            long o = (long)r * c;
            double dot = 0;
            for (int j = 0; j < c; j++)
            {
                dot += (double)ys[o + j] * dys[o + j];
            }
            for (int j = 0; j < c; j++)
            {
                dxs[o + j] += (float)(ys[o + j] * (dys[o + j] - dot));
            }
        });
    }

    public void ClipForward(int width, float threshold, Tensor x, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        For((int)(x.Length / width), r =>
        {
            long o = (long)r * width;
            double ss = 0;
            for (int i = 0; i < width; i++)
            {
                ss += (double)xs[o + i] * xs[o + i];
            }
            double f = Math.Min(1.0, threshold / (Math.Sqrt(ss) + 1e-6));
            for (int i = 0; i < width; i++)
            {
                ys[o + i] = (float)(xs[o + i] * f);
            }
        });
    }

    public void ClipBackward(int width, float threshold, Tensor x, Tensor dy, Tensor dx)
    {
        var xs = H(x);
        var dys = H(dy);
        var dxs = H(dx);
        For((int)(x.Length / width), r =>
        {
            long o = (long)r * width;
            double ss = 0, xdy = 0;
            for (int i = 0; i < width; i++)
            {
                ss += (double)xs[o + i] * xs[o + i];
                xdy += (double)xs[o + i] * dys[o + i];
            }
            double n = Math.Sqrt(ss);
            double f = threshold / (n + 1e-6);
            if (f >= 1.0)
            {
                for (int i = 0; i < width; i++)
                {
                    dxs[o + i] += dys[o + i];
                }
                return;
            }
            // y = x·c/(n + ε): dy/dx = f·I − c/(n + ε)²·x xᵀ/n.
            double k = threshold / ((n + 1e-6) * (n + 1e-6)) * xdy / n;
            for (int i = 0; i < width; i++)
            {
                dxs[o + i] += (float)(f * dys[o + i] - k * xs[o + i]);
            }
        });
    }

    public void SumNormalizeForward(float eps, Tensor x, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        int c = x.Cols;
        For(x.Rows, r =>
        {
            long o = (long)r * c;
            double s = eps;
            for (int j = 0; j < c; j++)
            {
                s += xs[o + j];
            }
            for (int j = 0; j < c; j++)
            {
                ys[o + j] = (float)(xs[o + j] / s);
            }
        });
    }

    public void SumNormalizeBackward(float eps, Tensor x, Tensor dy, Tensor dx)
    {
        var xs = H(x);
        var dys = H(dy);
        var dxs = H(dx);
        int c = x.Cols;
        For(x.Rows, r =>
        {
            long o = (long)r * c;
            double s = eps, dot = 0;
            for (int j = 0; j < c; j++)
            {
                s += xs[o + j];
                dot += (double)dys[o + j] * xs[o + j];
            }
            double back = dot / (s * s);
            for (int j = 0; j < c; j++)
            {
                dxs[o + j] += (float)(dys[o + j] / s - back);
            }
        });
    }

    // ── convolutions ─────────────────────────────────────────────────────

    public void DynamicConvForward(int batch, int seq, int channels, int kernel, int heads, Tensor x, Tensor taps, Tensor dyn, Tensor y)
    {
        var xs = H(x);
        var ts = H(taps);
        var ds = H(dyn);
        var ys = H(y);
        int perHead = channels / heads;
        For(batch * seq, row =>
        {
            int t = row % seq;
            for (int c = 0; c < channels; c++)
            {
                int h = c / perHead;
                double sum = 0;
                for (int lag = 0; lag < kernel && lag <= t; lag++)
                {
                    double tap = ts[lag * channels + c] + (double)ds[(long)row * heads * kernel + h * kernel + lag];
                    sum += tap * xs[(long)(row - lag) * channels + c];
                }
                ys[(long)row * channels + c] = (float)sum;
            }
        });
    }

    public void DynamicConvBackward(int batch, int seq, int channels, int kernel, int heads, Tensor x, Tensor taps, Tensor dyn, Tensor dy,
        Tensor dx, Tensor dTaps, Tensor dDyn)
    {
        var xs = H(x);
        var ts = H(taps);
        var ds = H(dyn);
        var dys = H(dy);
        var dxs = H(dx);
        var dts = H(dTaps);
        var dds = H(dDyn);
        int perHead = channels / heads;
        int rows = batch * seq;
        // dx[t', c] += Σ_lag (taps + dyn[t' + lag]) · dy[t' + lag, c]
        For(rows, row =>
        {
            int t = row % seq;
            for (int c = 0; c < channels; c++)
            {
                int h = c / perHead;
                double sum = 0;
                for (int lag = 0; lag < kernel && t + lag < seq; lag++)
                {
                    long at = row + lag;
                    double tap = ts[lag * channels + c] + (double)ds[at * heads * kernel + h * kernel + lag];
                    sum += tap * dys[at * channels + c];
                }
                dxs[(long)row * channels + c] += (float)sum;
            }
        });
        // dTaps[lag, c] += Σ_t dy[t, c]·x[t − lag, c]
        For(kernel * channels, task =>
        {
            int lag = task / channels, c = task % channels;
            double sum = 0;
            for (int row = 0; row < rows; row++)
            {
                if (row % seq >= lag)
                {
                    sum += (double)dys[(long)row * channels + c] * xs[(long)(row - lag) * channels + c];
                }
            }
            dts[task] += (float)sum;
        });
        // dDyn[t, h·K + lag] += Σ_{c of h} dy[t, c]·x[t − lag, c]
        For(rows, row =>
        {
            int t = row % seq;
            for (int h = 0; h < heads; h++)
            {
                for (int lag = 0; lag < kernel && lag <= t; lag++)
                {
                    double sum = 0;
                    for (int c = h * perHead; c < (h + 1) * perHead; c++)
                    {
                        sum += (double)dys[(long)row * channels + c] * xs[(long)(row - lag) * channels + c];
                    }
                    dds[(long)row * heads * kernel + h * kernel + lag] += (float)sum;
                }
            }
        });
    }

    public void DilatedConvForward(int batch, int seq, int channels, int kernel, int dilation, Tensor x, Tensor w, Tensor y)
    {
        var xs = H(x);
        var ws = H(w);
        var ys = H(y);
        For(batch * seq, row =>
        {
            int t = row % seq;
            for (int c = 0; c < channels; c++)
            {
                double sum = 0;
                for (int j = 0; j < kernel; j++)
                {
                    int back = (kernel - 1 - j) * dilation;
                    if (t >= back)
                    {
                        sum += (double)ws[c * kernel + j] * xs[(long)(row - back) * channels + c];
                    }
                }
                ys[(long)row * channels + c] = (float)sum;
            }
        });
    }

    public void DilatedConvBackward(int batch, int seq, int channels, int kernel, int dilation, Tensor x, Tensor w, Tensor dy,
        Tensor dx, Tensor dw)
    {
        var xs = H(x);
        var ws = H(w);
        var dys = H(dy);
        var dxs = H(dx);
        var dws = H(dw);
        int rows = batch * seq;
        For(rows, row =>
        {
            int t = row % seq;
            for (int c = 0; c < channels; c++)
            {
                double sum = 0;
                for (int j = 0; j < kernel; j++)
                {
                    int ahead = (kernel - 1 - j) * dilation;
                    if (t + ahead < seq)
                    {
                        sum += (double)ws[c * kernel + j] * dys[(long)(row + ahead) * channels + c];
                    }
                }
                dxs[(long)row * channels + c] += (float)sum;
            }
        });
        For(channels * kernel, task =>
        {
            int c = task / kernel, j = task % kernel;
            int back = (kernel - 1 - j) * dilation;
            double sum = 0;
            for (int row = 0; row < rows; row++)
            {
                if (row % seq >= back)
                {
                    sum += (double)dys[(long)row * channels + c] * xs[(long)(row - back) * channels + c];
                }
            }
            dws[task] += (float)sum;
        });
    }

    // ── elementwise ──────────────────────────────────────────────────────

    public void Nvfp4Round(Tensor master, Tensor scales, float global, Tensor value)
    {
        const int block = Amql.Safetensors.Nvfp4.BlockElements;
        if (master.Length != value.Length || master.Length != scales.Length * block)
        {
            throw new ArgumentException($"NVFP4 round: {master.Length} values, {value.Length} outputs, {scales.Length} block scales");
        }
        var ms = H(master);
        var ss = H(scales);
        var vs = H(value);
        // Whole blocks per range, so each range is the shared rounding over its own blocks.
        Ranges(scales.Length, (s, e) =>
            Amql.Safetensors.Nvfp4.RoundMaster(ms.AsSpan((int)(s * block), (int)((e - s) * block)), ss.AsSpan((int)s, (int)(e - s)), global,
                vs.AsSpan((int)(s * block), (int)((e - s) * block))));
    }

    public void KvRound(KvRounding format, int heads, int headDim, Tensor x, Tensor y)
    {
        if (x.Length != y.Length || x.Length % ((long)heads * headDim) != 0)
        {
            throw new ArgumentException($"KV round: {x.Length} values, {y.Length} outputs, heads of {heads}x{headDim}");
        }
        var xs = H(x);
        var ys = H(y);
        Ranges(x.Length / headDim, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                Amql.Train.KvRound.Head(format, xs.AsSpan((int)(i * headDim), headDim), ys.AsSpan((int)(i * headDim), headDim));
            }
        });
    }

    public void SignedRoot(float floor, Tensor x, Tensor y)
    {
        var xs = H(x);
        var ys = H(y);
        Ranges(x.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                ys[i] = MathF.Sign(xs[i]) * MathF.Sqrt(MathF.Max(MathF.Abs(xs[i]), floor));
            }
        });
    }

    public void SignedRootBackward(float floor, Tensor x, Tensor dy, Tensor dx)
    {
        var xs = H(x);
        var dys = H(dy);
        var dxs = H(dx);
        Ranges(x.Length, (s, e) =>
        {
            for (long i = s; i < e; i++)
            {
                float a = MathF.Abs(xs[i]);
                if (a > floor)
                {
                    dxs[i] += dys[i] * 0.5f / MathF.Sqrt(a);
                }
            }
        });
    }

    // ── attention with a relative bias and sinks ─────────────────────────

    public void AttentionExForward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor o, Tensor probs, Tensor? capped,
        Tensor? profile, int extent, Tensor? sinks)
    {
        var qs = H(q);
        var ks = H(k);
        var vs = H(v);
        var os = H(o);
        var ps = H(probs);
        var cs = capped is null ? null : H(capped);
        var prof = profile is null ? null : H(profile);
        var sk = sinks is null ? null : H(sinks);
        int t = s.Seq;
        int d = s.HeadDim;
        int group = s.QHeads / s.KvHeads;
        For(s.Batch * s.QHeads * t, task =>
        {
            int i = task % t;
            int h = task / t % s.QHeads;
            int b = task / t / s.QHeads;
            int kvh = h / group;
            long probRow = ((long)(b * s.QHeads + h) * t + i) * t;
            long queryRow = (long)b * t + i;
            var qRow = qs.AsSpan((int)(queryRow * s.QDim + h * d), d);
            double sink = sk is null ? double.NegativeInfinity : sk[queryRow * s.QHeads + h];
            double max = sink;
            for (int j = 0; j < t; j++)
            {
                if (Masked(s, i, j))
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
                int dist = i - j;
                if (prof is not null && dist >= 0 && dist < extent)
                {
                    score += prof[queryRow * s.QHeads * extent + h * extent + dist];
                }
                ps[probRow + j] = score;
                max = Math.Max(max, score);
            }
            double sum = sk is null ? 0 : Math.Exp(sink - max);
            for (int j = 0; j < t; j++)
            {
                double e = double.IsNegativeInfinity(ps[probRow + j]) ? 0 : Math.Exp(ps[probRow + j] - max);
                ps[probRow + j] = (float)e;
                sum += e;
            }
            float invSum = sum > 0 ? (float)(1.0 / sum) : 0f;
            var oRow = os.AsSpan((int)(queryRow * s.QDim + h * d), d);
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

    public void AttentionExBackward(AttentionShape s, Tensor q, Tensor k, Tensor v, Tensor probs, Tensor? capped, Tensor dOut,
        Tensor dq, Tensor dk, Tensor dv, Tensor? dProfile, int extent, Tensor? dSinks)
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
        var dps = dProfile is null ? null : H(dProfile);
        var dss = dSinks is null ? null : H(dSinks);
        int t = s.Seq;
        int d = s.HeadDim;
        int group = s.QHeads / s.KvHeads;
        For(s.Batch * s.KvHeads, task =>
        {
            int kvh = task % s.KvHeads;
            int b = task / s.KvHeads;
            var dS = new float[t];
            for (int h = kvh * group; h < (kvh + 1) * group; h++)
            {
                for (int i = 0; i < t; i++)
                {
                    long probRow = ((long)(b * s.QHeads + h) * t + i) * t;
                    long queryRow = (long)b * t + i;
                    int qOff = (int)(queryRow * s.QDim + h * d);
                    var doRow = dos.AsSpan(qOff, d);
                    double dot = 0, mass = 0;
                    for (int j = 0; j < t; j++)
                    {
                        float p = ps[probRow + j];
                        mass += p;
                        if (p == 0)
                        {
                            dS[j] = 0;
                            continue;
                        }
                        int kvOff = (int)(((long)b * t + j) * s.KvDim + kvh * d);
                        float dp = Dot(doRow, vs.AsSpan(kvOff, d), Vector<float>.Count);
                        dS[j] = dp;
                        dot += p * dp;
                        for (int c = 0; c < d; c++)
                        {
                            dvs[kvOff + c] += p * doRow[c];
                        }
                    }
                    if (dss is not null)
                    {
                        // The sink's share is what the keys leave: its logit's gradient is −p_sink·Σ p·dp.
                        dss[queryRow * s.QHeads + h] += (float)(-(1.0 - mass) * dot);
                    }
                    for (int j = 0; j < t; j++)
                    {
                        float p = ps[probRow + j];
                        if (p == 0)
                        {
                            continue;
                        }
                        float g = (float)(p * (dS[j] - dot));
                        int dist = i - j;
                        if (dps is not null && dist >= 0 && dist < extent)
                        {
                            dps[queryRow * s.QHeads * extent + h * extent + dist] += g;
                        }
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
}
