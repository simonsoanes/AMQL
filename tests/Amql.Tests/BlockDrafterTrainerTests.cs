using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// The block drafter's training forward against a reference written from the engine's kernels
/// (amqe_dyn_conv2, amqe_attn_prep, amqe_attention), in double precision and plain loops: the
/// per-row convolution's [stage][tap][group] layout, each head's interleaved query and gate, the
/// partial rotary turn of the leading pairs, the window over context and block. Then its gradient
/// against central differences of its own loss, every tensor of a tiny drafter.
/// </summary>
public class BlockDrafterTrainerTests
{
    private const int Hidden = 16, Taps = 2, Vocab = 11, Layers = 2, Inter = 12, Mask = 10;

    private static BlockDraftPolicy Policy(bool gated, int headDim = 8) => new()
    {
        Block = 4, MaskToken = Mask, TapLayers = [1, 2], Window = 5, Heads = 2, KvHeads = 1, HeadDim = headDim, Intermediate = Inter,
        RopeTheta = 100.0, RotaryDim = 4, OutputGate = gated, NormEps = 1e-6, ConvGroup = 4, TopK = 4, Rank = 0,
    };

    private static Dictionary<string, float[]> Weights(BlockDraftPolicy p, Random r)
    {
        float[] R(long n, double scale, double mean = 0) => Enumerable.Range(0, (int)n).Select(_ => (float)(mean + scale * (r.NextDouble() * 2 - 1))).ToArray();
        int qProj = p.Heads * p.HeadDim * (p.OutputGate ? 2 : 1), kv = p.KvHeads * p.HeadDim, g = Hidden / p.ConvGroup;
        var w = new Dictionary<string, float[]>
        {
            ["fc.weight"] = R(Hidden * Taps * Hidden, 0.3),
            ["hidden_norm.weight"] = R(Hidden, 0.2, 1),
            ["norm.weight"] = R(Hidden, 0.2, 1),
        };
        for (int i = 0; i < Layers; i++)
        {
            string l = $"layers.{i}.";
            w[l + "input_layernorm.weight"] = R(Hidden, 0.2, 1);
            w[l + "post_attention_layernorm.weight"] = R(Hidden, 0.2, 1);
            w[l + "self_attn.q_proj.weight"] = R(qProj * Hidden, 0.4);
            w[l + "self_attn.k_proj.weight"] = R(kv * Hidden, 0.4);
            w[l + "self_attn.v_proj.weight"] = R(kv * Hidden, 0.4);
            w[l + "self_attn.o_proj.weight"] = R(Hidden * p.Heads * p.HeadDim, 0.3);
            w[l + "self_attn.q_norm.weight"] = R(p.HeadDim, 0.2, 1);
            w[l + "self_attn.k_norm.weight"] = R(p.HeadDim, 0.2, 1);
            w[l + "mlp.gate_proj.weight"] = R(Inter * Hidden, 0.4);
            w[l + "mlp.up_proj.weight"] = R(Inter * Hidden, 0.4);
            w[l + "mlp.down_proj.weight"] = R(Hidden * Inter, 0.3);
            foreach (string conv in new[] { "attention_conv", "mlp_conv" })
            {
                w[l + conv + ".base_kernel"] = R(4 * Hidden, 0.5, 0.5);
                w[l + conv + ".kernel_projection.weight"] = R(4 * g * Hidden, 0.3);
            }
        }
        return w;
    }

    internal sealed record Setup(BlockDraftPolicy Policy, Dictionary<string, float[]> W, float[] Embed, float[] Head, BlockExample Ex);

    private static Setup Make(bool gated, int seed, int headDim = 8, bool predicted = false)
    {
        var r = new Random(seed);
        var p = Policy(gated, headDim);
        int n = 13;
        var tokens = Enumerable.Range(0, n).Select(_ => r.Next(Vocab - 1)).ToArray();
        var ex = new BlockExample
        {
            Tokens = tokens,
            Taps = Enumerable.Range(0, n * Taps * Hidden).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray(),
            // Context lengths 2, 5 and 5 (the window): two batches, one anchor short of the window.
            Anchors = [2, 6, 9],
            // Text the model does not always agree with: its own choice differs at positions 4, 8 and 11,
            // so anchor 2 keeps rows 1-2, anchor 6 rows 1-2 and anchor 9 rows 1-2 (each to the first disagreement).
            Predicted = predicted ? tokens.Select((t, i) => i is 4 or 8 or 11 ? (t + 1) % (Vocab - 1) : t).ToArray() : null,
        };
        var embed = Enumerable.Range(0, Vocab * Hidden).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray();
        var head = Enumerable.Range(0, Vocab * Hidden).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray();
        var weights = Weights(p, r);
        // The model's hidden rows, for the distributional losses (drawn last, so the rest is as before).
        var model = new Random(seed + 1000);
        ex = new BlockExample
        {
            Tokens = ex.Tokens, Taps = ex.Taps, Anchors = ex.Anchors, Predicted = ex.Predicted,
            Hidden = Enumerable.Range(0, n * Hidden).Select(_ => (float)(model.NextDouble() * 2 - 1)).ToArray(),
        };
        return new Setup(p, weights, embed, head, ex);
    }

    internal static Setup Setup_(bool gated, int seed) => Make(gated, seed);
    internal static BlockDrafterTrainer Trainer_(IBackend b, Setup s) => Trainer(b, s);

    [Fact]
    public void OnlineTeacherMatchesFullHeadAndDoesNotOwnTheTapBuffer()
    {
        using var b = new CpuBackend(1);
        var s = Make(true, 91);
        using var full = Trainer(b, s);
        var teacher = new BlockTeacher(4, (first, count, tile) =>
        {
            var rows = new float[4 * Hidden];
            s.Head.AsSpan(first * Hidden, count * Hidden).CopyTo(rows);
            b.Upload(tile, rows);
        }, (ids, rows) => b.Upload(rows, ids.SelectMany(id => s.Embed.Skip(id * Hidden).Take(Hidden)).ToArray()));
        using var tiled = new BlockDrafterTrainer(b, s.Policy, Hidden, Taps, s.W, [], Vocab, 1.5, null,
            _ => throw new InvalidOperationException(), Layers, 64, teacher: teacher) { Decay = 3, KvFormat = KvRounding.F32 };
        using var taps = b.Alloc(s.Ex.Tokens.Length, Taps * Hidden);
        b.Upload(taps, s.Ex.Taps);
        var ex = new BlockExample { Tokens = s.Ex.Tokens, Anchors = s.Ex.Anchors, Taps = [], ResidentTaps = taps };
        Assert.Equal(full.Run(s.Ex, true), tiled.RunSequence(ex, chunk: 2), 5);
        Assert.False(taps.Disposed);
        Assert.Equal((Vocab - 4) * Hidden * 4L, full.HeldBytes - tiled.HeldBytes);
        foreach (var (a, z) in full.Parameters.Zip(tiled.Parameters))
        {
            foreach (var (expected, actual) in a.Var.Grad!.ToArray().Zip(z.Var.Grad!.ToArray()))
                Assert.InRange(Math.Abs(expected - actual), 0, 1e-5f);
        }
    }

    [Fact]
    public void OnlineTrainingUsesEveryCompleteAnswerBlock()
    {
        Assert.Empty(BlockDrafterTrainer.AnswerAnchors(10, 7, 8));
        Assert.Equal([10], BlockDrafterTrainer.AnswerAnchors(10, 8, 8));
        Assert.Equal(Enumerable.Range(10, 57), BlockDrafterTrainer.AnswerAnchors(10, 64, 8));
    }
    internal static Setup WithSelector_(Setup s, int seed) => WithSelector(s, seed);
    internal static BlockDrafterTrainer SelectorTrainer_(IBackend b, Setup s, double weight) => SelectorTrainer(b, s, weight);

    private static BlockDrafterTrainer Trainer(IBackend b, Setup s, Dictionary<string, float[]>? w = null, KvRounding kv = KvRounding.F32) =>
        new(b, s.Policy, Hidden, Taps, w ?? s.W, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64) { Decay = 3.0, KvFormat = kv };

    private static BlockDrafterTrainer Trainer(IBackend b, Setup s, BlockWeighting weighting, BlockTokenLoss loss, Dictionary<string, float[]>? w = null) =>
        new(b, s.Policy, Hidden, Taps, w ?? s.W, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64)
        { Decay = 3.0, Weighting = weighting, TokenLoss = loss, WeightAlpha = 0.5, LkEta = 3.0 };

    // ── the reference ──

    private static double[] RmsNorm(ReadOnlySpan<double> x, float[] w, double eps)
    {
        double ss = 0;
        foreach (double v in x) ss += v * v;
        double inv = 1.0 / Math.Sqrt(ss / x.Length + eps);
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = x[i] * inv * w[i];
        return y;
    }

    private static double[] MatVec(float[] w, int rows, int cols, double[] x)
    {
        var y = new double[rows];
        for (int r = 0; r < rows; r++)
        {
            double s = 0;
            for (int c = 0; c < cols; c++) s += w[r * cols + c] * x[c];
            y[r] = s;
        }
        return y;
    }

    /// <summary>Per head: RMS norm over the head, then the leading pairs turned (amqe_attn_prep).</summary>
    private static double[] NormTurn(double[] x, int heads, int hd, float[] normW, double eps, BlockDraftPolicy p, int position)
    {
        var y = new double[heads * hd];
        int rotary = p.RotaryDim ?? hd, pairs = rotary / 2;
        for (int h = 0; h < heads; h++)
        {
            var b = RmsNorm(x.AsSpan(h * hd, hd), normW, eps);
            for (int i = 0; i < pairs; i++)
            {
                int ia = p.RopeInterleaved ? 2 * i : i, ib = p.RopeInterleaved ? ia + 1 : i + pairs;
                double angle = position * (1.0 / Math.Pow(p.RopeTheta, 2.0 * i / rotary));
                double c = Math.Cos(angle), s = Math.Sin(angle), x1 = b[ia], x2 = b[ib];
                b[ia] = x1 * c - x2 * s;
                b[ib] = x1 * s + x2 * c;
            }
            Array.Copy(b, 0, y, h * hd, hd);
        }
        return y;
    }

    /// <summary>amqe_dyn_conv2: base [stage][tap][C], each row's additions [stage][tap][group].</summary>
    private static double[][] Conv(double[][] x, float[] baseK, double[][] dyn, int stage, int groups)
    {
        int c = x[0].Length, group = c / groups;
        var y = new double[x.Length][];
        for (int t = 0; t < x.Length; t++)
        {
            y[t] = new double[c];
            for (int ch = 0; ch < c; ch++)
            {
                double own = baseK[(stage * 2 + 0) * c + ch] + dyn[t][stage * 2 * groups + 0 * groups + ch / group];
                double v = own * x[t][ch];
                if (t > 0)
                {
                    v += (baseK[(stage * 2 + 1) * c + ch] + dyn[t][stage * 2 * groups + 1 * groups + ch / group]) * x[t - 1][ch];
                }
                y[t][ch] = v;
            }
        }
        return y;
    }

    /// <summary>Keys or values as the engine's cache holds them: each head rounded from f32 by the KV format.</summary>
    private static double[] Stored(double[] x, int hd, KvRounding kv)
    {
        var f = x.Select(v => (float)v).ToArray();
        var y = new float[f.Length];
        for (int h = 0; h < f.Length; h += hd)
        {
            KvRound.Head(kv, f.AsSpan(h, hd), y.AsSpan(h, hd));
        }
        return kv == KvRounding.F32 ? x : y.Select(v => (double)v).ToArray();
    }

    private static double ReferenceLoss(Setup s, double decay, KvRounding kv = KvRounding.F32,
        BlockWeighting weighting = BlockWeighting.Decay, BlockTokenLoss tokenLoss = BlockTokenLoss.CrossEntropy, double alpha = 0.5,
        Action<int, int, double[]>? rowProbe = null, bool plain = false)
    {
        // plain: DFlash without DFlash 2's convolutions (each sublayer reads and adds its rows as they are).
        var p = s.Policy;
        var w = s.W;
        int hd = p.HeadDim, qDim = p.Heads * hd, kvDim = p.KvHeads * hd, groups = Hidden / p.ConvGroup, block = p.Block, n = s.Ex.Tokens.Length;
        double eps = p.NormEps, scale = 1.0 / Math.Sqrt(hd);
        var u = new double[n][];
        for (int t = 0; t < n; t++)
        {
            var tap = s.Ex.Taps.AsSpan(t * Taps * Hidden, Taps * Hidden).ToArray().Select(v => (double)v).ToArray();
            u[t] = RmsNorm(MatVec(w["fc.weight"], Hidden, Taps * Hidden, tap), w["hidden_norm.weight"], eps);
        }
        double total = 0, weightSum = 0;
        foreach (int s0 in s.Ex.Anchors)
        {
            // Row j is scored against the model's own choice, and only while it agreed with the text before.
            int Target(int at) => s.Ex.Predicted?[at] ?? s.Ex.Tokens[at];
            int validRows = 1;
            while (validRows < block - 1 && Target(s0 + validRows) == s.Ex.Tokens[s0 + validRows])
            {
                validRows++;
            }
            var x = new double[block][];
            for (int j = 0; j < block; j++)
            {
                int tok = j == 0 ? s.Ex.Tokens[s0] : p.MaskToken;
                x[j] = s.Embed.AsSpan(tok * Hidden, Hidden).ToArray().Select(v => (double)v).ToArray();
            }
            for (int l = 0; l < Layers; l++)
            {
                string pre = $"layers.{l}.";
                var kN = w[pre + "self_attn.k_norm.weight"];
                // Keys and values by position: the context's from u, the block's from its rows.
                var keys = new Dictionary<int, (double[] K, double[] V)>();
                for (int t = 0; t < s0; t++)
                {
                    keys[t] = (Stored(NormTurn(MatVec(w[pre + "self_attn.k_proj.weight"], kvDim, Hidden, u[t]), p.KvHeads, hd, kN, eps, p, t), hd, kv),
                        Stored(MatVec(w[pre + "self_attn.v_proj.weight"], kvDim, Hidden, u[t]), hd, kv));
                }
                var h1 = x.Select(r => RmsNorm(r, w[pre + "input_layernorm.weight"], eps)).ToArray();
                var dyn = h1.Select(r => MatVec(w[pre + "attention_conv.kernel_projection.weight"], 4 * groups, Hidden, r)).ToArray();
                var hc = plain ? h1 : Conv(h1, w[pre + "attention_conv.base_kernel"], dyn, 0, groups);
                int qProj = p.OutputGate ? 2 * qDim : qDim;
                var qs = new double[block][];
                var gates = new double[block][];
                for (int j = 0; j < block; j++)
                {
                    var qf = MatVec(w[pre + "self_attn.q_proj.weight"], qProj, Hidden, hc[j]);
                    var q = new double[qDim];
                    gates[j] = new double[qDim];
                    for (int h = 0; h < p.Heads; h++)
                    {
                        for (int c = 0; c < hd; c++)
                        {
                            q[h * hd + c] = p.OutputGate ? qf[h * 2 * hd + c] : qf[h * hd + c];
                            gates[j][h * hd + c] = p.OutputGate ? qf[h * 2 * hd + hd + c] : 0;
                        }
                    }
                    qs[j] = NormTurn(q, p.Heads, hd, w[pre + "self_attn.q_norm.weight"], eps, p, s0 + j);
                    keys[s0 + j] = (Stored(NormTurn(MatVec(w[pre + "self_attn.k_proj.weight"], kvDim, Hidden, hc[j]), p.KvHeads, hd, kN, eps, p, s0 + j), hd, kv),
                        Stored(MatVec(w[pre + "self_attn.v_proj.weight"], kvDim, Hidden, hc[j]), hd, kv));
                }
                var attn = new double[block][];
                for (int j = 0; j < block; j++)
                {
                    int at = s0 + j;
                    var outRow = new double[qDim];
                    for (int h = 0; h < p.Heads; h++)
                    {
                        int kvh = h / (p.Heads / p.KvHeads);
                        var visible = keys.Keys.Where(k => k <= at && at - k < p.Window).OrderBy(k => k).ToList();
                        var sc = visible.Select(k =>
                        {
                            double d = 0;
                            for (int c = 0; c < hd; c++) d += qs[j][h * hd + c] * keys[k].K[kvh * hd + c];
                            return d * scale;
                        }).ToArray();
                        double max = sc.Max(), z = sc.Sum(v => Math.Exp(v - max));
                        for (int c = 0; c < hd; c++)
                        {
                            double v = 0;
                            for (int i = 0; i < visible.Count; i++) v += Math.Exp(sc[i] - max) / z * keys[visible[i]].V[kvh * hd + c];
                            if (p.OutputGate) v *= 1.0 / (1.0 + Math.Exp(-gates[j][h * hd + c]));
                            outRow[h * hd + c] = v;
                        }
                    }
                    attn[j] = MatVec(w[pre + "self_attn.o_proj.weight"], Hidden, qDim, outRow);
                }
                var add = plain ? attn : Conv(attn, w[pre + "attention_conv.base_kernel"], dyn, 1, groups);
                for (int j = 0; j < block; j++) for (int c = 0; c < Hidden; c++) x[j][c] += add[j][c];

                var h2 = x.Select(r => RmsNorm(r, w[pre + "post_attention_layernorm.weight"], eps)).ToArray();
                var dm = h2.Select(r => MatVec(w[pre + "mlp_conv.kernel_projection.weight"], 4 * groups, Hidden, r)).ToArray();
                var hm = plain ? h2 : Conv(h2, w[pre + "mlp_conv.base_kernel"], dm, 0, groups);
                var down = hm.Select(r =>
                {
                    var g = MatVec(w[pre + "mlp.gate_proj.weight"], Inter, Hidden, r);
                    var up = MatVec(w[pre + "mlp.up_proj.weight"], Inter, Hidden, r);
                    var a = g.Select((gv, i) => gv / (1 + Math.Exp(-gv)) * up[i]).ToArray();
                    return MatVec(w[pre + "mlp.down_proj.weight"], Hidden, Inter, a);
                }).ToArray();
                var addM = plain ? down : Conv(down, w[pre + "mlp_conv.base_kernel"], dm, 1, groups);
                for (int j = 0; j < block; j++) for (int c = 0; c < Hidden; c++) x[j][c] += addM[j][c];
            }
            if (rowProbe is not null)
            {
                for (int j = 1; j < block; j++) rowProbe(s0, j, RmsNorm(x[j], w["norm.weight"], eps));
            }
            // Each row's loss and its chance of being kept: against the model's choice, or its distribution there
            // (the model's hidden row before the row's position, through the head).
            var rowLoss = new double[validRows + 1];
            var acc = new double[validRows + 1];
            for (int j = 1; j <= validRows; j++)
            {
                var y = RmsNorm(x[j], w["norm.weight"], eps);
                var logits = MatVec(s.Head, Vocab, Hidden, y).Select(v => v * 1.5).ToArray();
                double max = logits.Max(), lse = max + Math.Log(logits.Sum(v => Math.Exp(v - max)));
                var q = logits.Select(v => Math.Exp(v - lse)).ToArray();
                if (tokenLoss == BlockTokenLoss.CrossEntropy)
                {
                    rowLoss[j] = lse - logits[Target(s0 + j)];
                    acc[j] = q[Target(s0 + j)];
                    continue;
                }
                var hRow = s.Ex.Hidden!.AsSpan((s0 + j - 1) * Hidden, Hidden).ToArray().Select(v => (double)v).ToArray();
                var tl = MatVec(s.Head, Vocab, Hidden, hRow).Select(v => v * 1.5).ToArray();
                double tmax = tl.Max(), tz = tl.Sum(v => Math.Exp(v - tmax));
                var pm = tl.Select(v => Math.Exp(v - tmax) / tz).ToArray();
                double a = 0, tv = 0, kl = 0, bc = 0;
                for (int v = 0; v < Vocab; v++)
                {
                    a += Math.Min(pm[v], q[v]);
                    tv += 0.5 * Math.Abs(pm[v] - q[v]);
                    kl += pm[v] * Math.Log(pm[v] / q[v]);
                    bc += Math.Sqrt(pm[v] * q[v]);
                }
                double lambda = Math.Exp(-3.0 * a);
                acc[j] = a;
                rowLoss[j] = tokenLoss switch
                {
                    BlockTokenLoss.Kl => kl,
                    BlockTokenLoss.Tv => tv,
                    BlockTokenLoss.Lk => lambda * kl + (1 - lambda) * tv,
                    BlockTokenLoss.LkAlpha => -Math.Log(a),
                    _ => -2 * Math.Log(bc),
                };
            }
            // Row weights: the fixed decay, or D-PACE's Σ_{m ≥ j} Π_{i ≤ m} q̃_i and its two factors.
            double Smooth(int i) => (1 - alpha) * acc[i] + alpha;
            double Prefix(int m) => Enumerable.Range(1, m).Aggregate(1.0, (pr, i) => pr * Smooth(i));
            for (int j = 1; j <= validRows; j++)
            {
                double suffix = Enumerable.Range(j, validRows - j + 1).Sum(Prefix);
                double weight = weighting switch
                {
                    BlockWeighting.Decay => Math.Exp(-(j - 1) / decay),
                    BlockWeighting.Dpace => suffix,
                    BlockWeighting.DpaceCumulative => Prefix(j),
                    _ => suffix / Prefix(j),
                };
                total += weight * rowLoss[j];
                weightSum += weight;
            }
        }
        return total / weightSum;
    }

    [Theory]
    [InlineData(true, KvRounding.F32, false)]
    [InlineData(false, KvRounding.F32, false)]
    [InlineData(true, KvRounding.Fp16, false)]
    [InlineData(true, KvRounding.Nvfp4, false)]
    [InlineData(false, KvRounding.Nvfp4, false)]
    [InlineData(true, KvRounding.F32, true)]
    [InlineData(false, KvRounding.Nvfp4, true)]
    public void Loss_Matches_The_Engines_Kernels(bool gated, KvRounding kv, bool predicted)
    {
        // NVFP4 rounds blocks of 16, so its heads are 16 wide.
        var s = Make(gated, 7, kv == KvRounding.Nvfp4 ? 16 : 8, predicted);
        using var b = new CpuBackend(threads: 2);
        using var trainer = Trainer(b, s, kv: kv);
        double loss = trainer.Run(s.Ex, backward: false);
        double reference = ReferenceLoss(s, 3.0, kv);
        if (kv != KvRounding.F32)
        {
            double unrounded = ReferenceLoss(s, 3.0);
            Assert.True(Math.Abs(unrounded - reference) > 1e-5, $"{kv} keys and values left the loss at {reference}: the rounding is not being tested");
        }
        Assert.True(Math.Abs(loss - reference) < 1e-4 * Math.Max(1, Math.Abs(reference)), $"trainer {loss}, reference {reference}");
    }

    [Fact]
    public void Predict_Picks_Each_Rows_Best_Token_On_Both_Backends()
    {
        var s = Make(gated: true, seed: 3);
        var r = new Random(4);
        const int rows = 9;
        var hidden = Enumerable.Range(0, rows * Hidden).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray();
        var want = new int[rows];
        for (int i = 0; i < rows; i++)
        {
            double best = double.NegativeInfinity;
            for (int v = 0; v < Vocab; v++)
            {
                double z = 0;
                for (int c = 0; c < Hidden; c++) z += (double)s.Head[v * Hidden + c] * hidden[i * Hidden + c];
                if (z > best) { best = z; want[i] = v; }
            }
        }
        using var cpu = new CpuBackend(threads: 2);
        using (var t = Trainer(cpu, s))
        {
            Assert.Equal(want, t.Predict(hidden, rows));
        }
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        using (var t = Trainer(gpu, s))
        {
            Assert.Equal(want, t.Predict(hidden, rows));
        }
        // A BF16 head on the device: the same loss to BF16's precision.
        using var f32 = Trainer(gpu, s);
        using var bf16 = new BlockDrafterTrainer(gpu, s.Policy, Hidden, Taps, s.W, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(id => s.Embed.AsSpan(id * Hidden, Hidden).ToArray()).ToArray(), Layers, 64, bf16Head: true) { Decay = 3.0 };
        double a = f32.Run(s.Ex, backward: false), b = bf16.Run(s.Ex, backward: false);
        Assert.True(Math.Abs(a - b) < 2e-2 * Math.Max(1, Math.Abs(a)), $"f32 head {a}, BF16 head {b}");
    }

    [Fact]
    public void Rows_Past_A_Disagreement_Are_Not_Scored()
    {
        // The same text, once as a greedy reply and once with the model disagreeing: the loss must differ,
        // and with the model agreeing everywhere it must be the greedy reply's loss exactly.
        var greedy = Make(gated: true, seed: 7);
        var disagreeing = Make(gated: true, seed: 7, predicted: true);
        using var b = new CpuBackend(threads: 2);
        using var t = Trainer(b, greedy);
        double plain = t.Run(greedy.Ex, backward: false);
        double agreed = t.Run(new BlockExample { Tokens = greedy.Ex.Tokens, Taps = greedy.Ex.Taps, Anchors = greedy.Ex.Anchors, Predicted = greedy.Ex.Tokens }, backward: false);
        double masked = t.Run(disagreeing.Ex, backward: false);
        Assert.Equal(plain, agreed, 10);
        Assert.True(Math.Abs(plain - masked) > 1e-4, $"greedy {plain}, with disagreements {masked}");
    }

    [Theory]
    [InlineData(KvRounding.F32)]
    [InlineData(KvRounding.Fp16)]
    [InlineData(KvRounding.Nvfp4)]
    public void Cuda_Matches_Cpu(KvRounding kv)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;   // no device or no kernels: the CPU tests stand alone
        }
        var s = Make(gated: true, seed: 5, kv == KvRounding.Nvfp4 ? 16 : 8);
        using var cpu = new CpuBackend(threads: 2);
        using var onCpu = Trainer(cpu, s, kv: kv);
        using var onGpu = Trainer(gpu, s, kv: kv);
        double a = onCpu.Run(s.Ex, backward: true), b = onGpu.Run(s.Ex, backward: true);
        Assert.True(Math.Abs(a - b) < 1e-4 * Math.Max(1, Math.Abs(a)), $"CPU {a}, CUDA {b}");
        foreach (var (pc, pg) in onCpu.Parameters.Zip(onGpu.Parameters))
        {
            var gc = pc.Var.Grad!.ToArray();
            var gg = pg.Var.Grad!.ToArray();
            double scale = Math.Max(1e-3, gc.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < gc.Length; i++)
            {
                Assert.True(Math.Abs(gc[i] - gg[i]) < 2e-3 * scale, $"{pc.Name}[{i}]: CPU {gc[i]}, CUDA {gg[i]}");
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gradient_Matches_Central_Differences(bool predicted)
    {
        var s = Make(gated: true, seed: 11, predicted: predicted);
        using var b = new CpuBackend(threads: 2);
        using var trainer = Trainer(b, s);
        trainer.Run(s.Ex, backward: true);
        var grads = trainer.Parameters.ToDictionary(p => p.Name, p => p.Var.Grad!.ToArray());
        var r = new Random(3);
        const float h = 1e-2f;
        int checkedCount = 0;
        foreach (var (name, values) in s.W)
        {
            // A few entries of every tensor.
            foreach (int i in Enumerable.Range(0, 4).Select(_ => r.Next(values.Length)).Distinct())
            {
                double At(float delta)
                {
                    var w = s.W.ToDictionary(kv => kv.Key, kv => (float[])kv.Value.Clone());
                    w[name][i] += delta;
                    using var t = Trainer(b, s, w);
                    return t.Run(s.Ex, backward: false);
                }
                double numeric = (At(h) - At(-h)) / (2 * h);
                double analytic = grads[name][i];
                Assert.True(Math.Abs(numeric - analytic) < 2e-3 + 2e-2 * Math.Abs(numeric),
                    $"{name}[{i}]: analytic {analytic}, central difference {numeric}");
                checkedCount++;
            }
        }
        Assert.True(checkedCount > 60);
    }

    [Fact]
    public void Each_Rows_Own_Loss_Matches_The_Reference_And_Masking_Off_Counts_Every_Row()
    {
        // The model's choices differ from the text somewhere, so the mask leaves rows out.
        var s = Make(gated: true, seed: 7, predicted: true);
        using var b = new CpuBackend(threads: 2);
        using var masked = Trainer(b, s);
        double maskedLoss = masked.Run(s.Ex, backward: false);
        var losses = masked.LastRowLosses!;
        var counted = masked.LastRowCounted!;
        Assert.Contains(false, counted);
        int each = s.Policy.Block - 1;
        for (int ai = 0; ai < s.Ex.Anchors.Length; ai++)
        {
            int s0 = s.Ex.Anchors[ai];
            var rows = ReferenceRows(s, s0);
            for (int j = 1; j < s.Policy.Block; j++)
            {
                var logits = MatVec(s.Head, Vocab, Hidden, rows[j]).Select(v => v * 1.5).ToArray();
                double max = logits.Max(), lse = max + Math.Log(logits.Sum(v => Math.Exp(v - max)));
                double want = lse - logits[s.Ex.Predicted![s0 + j]];
                double got = losses[ai * each + j - 1];
                Assert.True(Math.Abs(got - want) < 1e-4 * Math.Max(1, want), $"anchor {s0} row {j}: trainer {got}, reference {want}");
            }
        }

        using var open = new BlockDrafterTrainer(b, s.Policy, Hidden, Taps, s.W, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64) { Decay = 3.0 };
        open.MaskAfterMismatch = false;
        double openLoss = open.Run(s.Ex, backward: false);
        Assert.All(open.LastRowCounted!, Assert.True);
        Assert.Equal(losses, open.LastRowLosses!);
        Assert.True(Math.Abs(openLoss - maskedLoss) > 1e-4, "masking changed nothing: it is not being tested");
    }

    [Fact]
    public void A_Sequence_With_Its_Own_Targets_Scores_Every_Row_Against_Its_Tokens()
    {
        // A text whose model choices differ (as a sampled reply's would) taken with its own tokens as targets
        // (Predicted null, as BlockTapSource.Text gives with ownTargets): every row counts, even with the mask on,
        // and row j's loss is the reference's against the token itself.
        var s = Make(gated: true, seed: 7, predicted: true);
        var own = new BlockExample { Tokens = s.Ex.Tokens, Taps = s.Ex.Taps, Anchors = s.Ex.Anchors, Hidden = s.Ex.Hidden };
        using var b = new CpuBackend(threads: 2);
        using var trainer = Trainer(b, s);
        Assert.True(trainer.MaskAfterMismatch);
        trainer.Run(own, backward: false);
        Assert.All(trainer.LastRowCounted!, Assert.True);
        int each = s.Policy.Block - 1;
        bool differs = false;
        for (int ai = 0; ai < own.Anchors.Length; ai++)
        {
            int s0 = own.Anchors[ai];
            var rows = ReferenceRows(s, s0);
            for (int j = 1; j < s.Policy.Block; j++)
            {
                var logits = MatVec(s.Head, Vocab, Hidden, rows[j]).Select(v => v * 1.5).ToArray();
                double max = logits.Max(), lse = max + Math.Log(logits.Sum(v => Math.Exp(v - max)));
                double want = lse - logits[own.Tokens[s0 + j]];
                double got = trainer.LastRowLosses![ai * each + j - 1];
                Assert.True(Math.Abs(got - want) < 1e-4 * Math.Max(1, want), $"anchor {s0} row {j}: trainer {got}, reference {want}");
                differs |= s.Ex.Predicted![s0 + j] != own.Tokens[s0 + j];
            }
        }
        Assert.True(differs, "the model's choices never differ from the tokens: the targets are not being tested");
    }

    [Theory]
    [InlineData(BlockTokenLoss.CrossEntropy, false, 1)]
    [InlineData(BlockTokenLoss.CrossEntropy, false, 2)]
    [InlineData(BlockTokenLoss.CrossEntropy, true, 1)]
    [InlineData(BlockTokenLoss.Kl, false, 2)]
    public void A_Sequence_In_Chunks_Against_One_Context_Matches_Its_Anchors_Run_Apart(BlockTokenLoss loss, bool selector, int chunk)
    {
        // Today's trainer runs each piece's anchors with the sequence's context made again; RunSequence makes the
        // context once and gathers every chunk's gradient into it. Over the same anchors, counted by the same shares,
        // the loss and every gradient are the same (to float summation order). All rows count, so each anchor's row
        // weights add up alike and the whole sequence in one Run is the same again.
        var s = Make(gated: true, seed: 11);
        if (selector)
        {
            s = WithSelector(s, 13);
        }
        using var b = new CpuBackend(threads: 2);
        BlockDrafterTrainer New() => selector
            ? SelectorTrainer(b, s, 0.5)
            : Trainer(b, s, BlockWeighting.Decay, loss);
        using var apart = New();
        using var chunked = New();
        using var whole = New();
        foreach (var t in new[] { apart, chunked, whole })
        {
            t.MaskAfterMismatch = false;
        }
        int a = s.Ex.Anchors.Length;
        double want = 0;
        for (int a0 = 0; a0 < a; a0 += chunk)
        {
            var part = new BlockExample
            {
                Tokens = s.Ex.Tokens, Taps = s.Ex.Taps, Anchors = s.Ex.Anchors[a0..Math.Min(a, a0 + chunk)], Predicted = s.Ex.Predicted, Hidden = s.Ex.Hidden,
            };
            float share = (float)part.Anchors.Length / a;
            want += share * apart.Run(part, backward: true, scale: share);
        }
        double got = chunked.RunSequence(s.Ex, chunk);
        double one = whole.Run(s.Ex, backward: true);
        Assert.True(Math.Abs(got - want) < 1e-6 * Math.Max(1, Math.Abs(want)), $"chunked {got}, apart {want}");
        Assert.True(Math.Abs(one - want) < 1e-5 * Math.Max(1, Math.Abs(want)), $"whole {one}, apart {want}");
        foreach (var ((pa, pc), pw) in apart.Parameters.Zip(chunked.Parameters).Zip(whole.Parameters))
        {
            var ga = pa.Var.Grad!.ToArray();
            var gc = pc.Var.Grad!.ToArray();
            var gw = pw.Var.Grad!.ToArray();
            double scale = Math.Max(1e-6, ga.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < ga.Length; i++)
            {
                Assert.True(Math.Abs(ga[i] - gc[i]) < 1e-5 * scale, $"{pa.Name}[{i}]: apart {ga[i]}, chunked {gc[i]}");
                Assert.True(Math.Abs(ga[i] - gw[i]) < 1e-5 * scale, $"{pa.Name}[{i}]: apart {ga[i]}, whole {gw[i]}");
            }
        }
    }

    [Fact]
    public void A_Sequence_In_Chunks_On_Cuda_Matches_Cpu()
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;   // no device or no kernels: the CPU tests stand alone
        }
        var s = Make(gated: true, seed: 5);
        using var cpu = new CpuBackend(threads: 2);
        using var onCpu = Trainer(cpu, s);
        using var onGpu = Trainer(gpu, s);
        double a = onCpu.RunSequence(s.Ex, 2), b = onGpu.RunSequence(s.Ex, 2);
        Assert.True(Math.Abs(a - b) < 1e-4 * Math.Max(1, Math.Abs(a)), $"CPU {a}, CUDA {b}");
        foreach (var (pc, pg) in onCpu.Parameters.Zip(onGpu.Parameters))
        {
            var gc = pc.Var.Grad!.ToArray();
            var gg = pg.Var.Grad!.ToArray();
            double scale = Math.Max(1e-3, gc.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < gc.Length; i++)
            {
                Assert.True(Math.Abs(gc[i] - gg[i]) < 2e-3 * scale, $"{pc.Name}[{i}]: CPU {gc[i]}, CUDA {gg[i]}");
            }
        }
    }

    private static BlockDrafterTrainer RowanTrainer(IBackend b, Setup s, double trust) =>
        new(b, s.Policy, Hidden, Taps, s.W, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64)
        { Decay = 3.0, Optimizer = BlockOptimizer.Rowan, RowanTrust = trust };

    [Fact]
    public void The_Int8_Head_Diagnostic_Rounds_As_The_Engine_Holds_The_Head()
    {
        var rng = new Random(11);
        int rows = 7, cols = 33;
        var head = Enumerable.Range(0, rows * cols).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 0.05f).ToArray();
        Array.Clear(head, 2 * cols, cols);   // an all-zero row stays zero
        var rounded = Amql.Cli.DrafterJob.Int8RowsRounded(head, rows, cols);
        var (codes, scales) = Amql.Safetensors.Int8Rows.Quantize(head, rows, cols);
        for (int r = 0; r < rows; r++)
        {
            float peak = head.AsSpan(r * cols, cols).ToArray().Max(MathF.Abs);
            Assert.Equal(peak / 127f, scales[r]);
            for (int c = 0; c < cols; c++)
            {
                int i = r * cols + c;
                Assert.Equal((sbyte)codes[i] * scales[r], rounded[i]);
                Assert.True(Math.Abs(rounded[i] - head[i]) <= scales[r] / 2 * (1 + 1e-5), $"[{r},{c}]: {rounded[i]} for {head[i]}");
            }
        }
        Assert.All(rounded.AsSpan(2 * cols, cols).ToArray(), v => Assert.Equal(0f, v));
    }

    [Fact]
    public void A_Saved_State_Names_The_Optimiser_It_Was_Saved_Under()
    {
        var s = Make(gated: true, seed: 5);
        using var b = new CpuBackend(threads: 2);
        string dir = Path.Combine(Path.GetTempPath(), "amql-saved-optimiser-" + Guid.NewGuid().ToString("N"));
        try
        {
            Assert.Null(BlockDrafterTrainer.SavedOptimizer(dir));
            foreach (var optimizer in new[] { BlockOptimizer.Rowan, BlockOptimizer.AdamW })
            {
                using var trainer = new BlockDrafterTrainer(b, s.Policy, Hidden, Taps, s.W, s.Head, Vocab, 1.5, null,
                    ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64)
                    { Decay = 3.0, Optimizer = optimizer };
                trainer.SaveState(dir);
                Assert.Equal(optimizer, BlockDrafterTrainer.SavedOptimizer(dir));
                // drafter train: a resume without --optimizer keeps the state's; asked for, the one asked for.
                Assert.Equal(optimizer, Amql.Cli.DrafterJob.OptimizerFor(null, dir));
                Assert.Equal(BlockOptimizer.AdamW, Amql.Cli.DrafterJob.OptimizerFor("adamw", dir));
            }
            Assert.Equal(BlockOptimizer.Rowan, Amql.Cli.DrafterJob.OptimizerFor(null, null));
            Assert.Equal(BlockOptimizer.Rowan, Amql.Cli.DrafterJob.OptimizerFor(null, Path.Combine(dir, "none")));
            Assert.Equal(BlockOptimizer.Rowan, Amql.Cli.DrafterJob.OptimizerFor("Rowan", null));
            Assert.Null(Amql.Cli.DrafterJob.OptimizerFor("sgd", null));
            Assert.Equal(BlockOptimizer.Rowan, new Amql.Cli.DrafterJobOptions().Optimizer);
            File.WriteAllBytes(Path.Combine(dir, "drafter-state.bin"), [3, (byte)'x', (byte)'y', (byte)'z']);
            Assert.Throws<InvalidDataException>(() => BlockDrafterTrainer.SavedOptimizer(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void Under_Rowan_A_Matrix_With_An_All_Zero_Row_Takes_Adamw_And_A_Resume_Keeps_That_Choice()
    {
        var s = WithSelector(Make(gated: true, seed: 3), 4);
        var w = new Dictionary<string, float[]>(s.W);
        var codebook = (float[])w[BlockDrafterTrainer.SelectorSuccessors].Clone();
        Array.Clear(codebook, 0, Rank);   // its first row zero
        w[BlockDrafterTrainer.SelectorSuccessors] = codebook;
        using var b = new CpuBackend(threads: 2);
        string dir = Path.Combine(Path.GetTempPath(), "amql-rowan-exempt-" + Guid.NewGuid().ToString("N"));
        try
        {
            Dictionary<string, float[]> after;
            using (var trainer = new BlockDrafterTrainer(b, s.Policy, Hidden, Taps, w, s.Head, Vocab, 1.5, null,
                       ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64)
                   { Decay = 3.0, Optimizer = BlockOptimizer.Rowan, RowanTrust = 0.01, SelectorWeight = 1.0 })
            {
                Assert.All(trainer.Parameters.Where(p => p.IsMatrix), p => Assert.Null(p.V));
                trainer.PrepareOptimizer();
                Assert.Equal([BlockDrafterTrainer.SelectorSuccessors], trainer.RowanExempt);
                var exempt = trainer.Parameters.Single(p => p.Name == BlockDrafterTrainer.SelectorSuccessors);
                Assert.Null(exempt.RowV);
                Assert.NotNull(exempt.V);
                Assert.NotNull(trainer.Parameters.Single(p => p.Name == BlockDrafterTrainer.SelectorPredecessors).RowV);

                // AdamW's first step on it: W −= lr·g/(|g| + ε), so the zero row moves by lr per element at once.
                trainer.RunSequence(s.Ex, 2);
                var g = exempt.Var.Grad!.ToArray();
                trainer.Update(1e-2f, clip: 0);
                var got = exempt.Var.Value.ToArray();
                for (int i = 0; i < codebook.Length; i++)
                {
                    double want = codebook[i] - 1e-2 * g[i] / (Math.Abs(g[i]) + 1e-8);
                    Assert.True(Math.Abs(got[i] - want) <= 1e-5, $"[{i}]: {got[i]}, AdamW {want}");
                }
                trainer.SaveState(dir);
                after = trainer.Weights();
            }
            // Loaded into a trainer whose weights have no zero row: the state's choice stands.
            using var resumed = RowanTrainer(b, s, 0.01);
            resumed.LoadState(dir);
            Assert.Equal([BlockDrafterTrainer.SelectorSuccessors], resumed.RowanExempt);
            foreach (var (name, values) in resumed.Weights()) Assert.Equal(after[name], values);
            resumed.RunSequence(s.Ex, 2);
            resumed.Update(1e-2f, clip: 0);
            // And a trainer prepared from those non-zero weights uses Rowan for every matrix.
            using var fresh = RowanTrainer(b, s, 0.01);
            fresh.PrepareOptimizer();
            Assert.Empty(fresh.RowanExempt);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void The_Fused_Attention_Gives_The_Same_Loss_Drafts_And_Gradients(bool selector)
    {
        var s = selector ? WithSelector(Make(gated: true, seed: 8), 9) : Make(gated: true, seed: 8);
        using var b = new CpuBackend(threads: 2);
        BlockDrafterTrainer Make_(bool fused) => new(b, s.Policy, Hidden, Taps, s.W, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64)
        { Decay = 3.0, SelectorWeight = selector ? 0.5 : 0, FusedAttention = fused };
        using var batched = Make_(false);
        using var fused = Make_(true);
        foreach (var chunk in new[] { 0, 2 })
        {
            double lb = chunk == 0 ? batched.Run(s.Ex, backward: true) : batched.RunSequence(s.Ex, chunk);
            double lf = chunk == 0 ? fused.Run(s.Ex, backward: true) : fused.RunSequence(s.Ex, chunk);
            Assert.Equal(lb, lf, 5);
            foreach (var (pb, pf) in batched.Parameters.Zip(fused.Parameters))
            {
                var gb = pb.Var.Grad!.ToArray();
                var gf = pf.Var.Grad!.ToArray();
                double scale = Math.Max(1e-6, gb.Max(x => Math.Abs((double)x)));
                for (int i = 0; i < gb.Length; i++)
                {
                    Assert.True(Math.Abs(gb[i] - gf[i]) <= 1e-4 * scale, $"chunk {chunk}, {pb.Name}[{i}]: fused {gf[i]}, batched {gb[i]}");
                }
            }
            batched.ZeroGrads();
            fused.ZeroGrads();
        }
        Assert.Equal(batched.Drafts(s.Ex), fused.Drafts(s.Ex));
        Assert.Equal(batched.Evaluate(s.Ex).Kept, fused.Evaluate(s.Ex).Kept);
    }

    [Fact]
    public void An_Adamw_Run_Matches_A_Double_Reference_Over_Several_Steps()
    {
        // Past step 1 the moments carry: m = β₁m + (1−β₁)g, v = β₂v + (1−β₂)g², W −= lr·(m/(1−β₁ᵗ))/(√(v/(1−β₂ᵗ)) + ε),
        // with the learning rate changing each step (as warm-up and the cosine change it) and no decay.
        var s = Make(gated: true, seed: 5);
        using var b = new CpuBackend(threads: 2);
        using var trainer = Trainer(b, s);
        const float b1 = 0.9f, b2 = 0.95f, eps = 1e-8f;
        var m = trainer.Parameters.ToDictionary(p => p.Name, p => new double[p.Var.Value.Length]);
        var v = trainer.Parameters.ToDictionary(p => p.Name, p => new double[p.Var.Value.Length]);
        float[] rates = [1e-2f, 6e-3f, 3e-3f, 1e-3f, 5e-4f];
        for (int t = 1; t <= rates.Length; t++)
        {
            trainer.Run(s.Ex, backward: true);
            var before = trainer.Parameters.ToDictionary(p => p.Name, p => (W: p.Var.Value.ToArray(), G: p.Var.Grad!.ToArray()));
            float lr = rates[t - 1];
            trainer.Update(lr, clip: 0, beta1: b1, beta2: b2, eps: eps);
            double bias1 = 1 - Math.Pow(b1, t), bias2 = 1 - Math.Pow(b2, t);
            foreach (var p in trainer.Parameters)
            {
                var (w, g) = before[p.Name];
                var got = p.Var.Value.ToArray();
                var pm = m[p.Name];
                var pv = v[p.Name];
                for (int i = 0; i < w.Length; i++)
                {
                    pm[i] = b1 * pm[i] + (1 - b1) * (double)g[i];
                    pv[i] = b2 * pv[i] + (1 - b2) * (double)g[i] * g[i];
                    double want = w[i] - lr * (pm[i] / bias1) / (Math.Sqrt(pv[i] / bias2) + eps);
                    double step = Math.Max(1e-7, Math.Abs(w[i] - want));
                    Assert.True(Math.Abs(got[i] - want) <= 2e-3 * step + 1e-7, $"step {t}, {p.Name}[{i}]: {got[i]}, reference {want}");
                }
            }
        }
        Assert.Equal(rates.Length, trainer.Steps);
    }

    [Fact]
    public void A_Zero_Matrix_Row_Moves_Under_Rowan_Only_At_The_Floor_Rate_At_First()
    {
        // A fresh drafter has zero rows (the selector's successor codebook). Rowan caps a row's step at
        // τ(‖w‖ + ω√n): for a zero row τω√n, against AdamW's first step of about lr√n (each element lr·g/|g|). So a zero
        // row starts at τω/lr of AdamW's rate (1/6 at the recipe's lr 6e-4, τ 0.01, ω 0.01) and gains about τ of its own
        // norm a step after that. Pinned here so the effect is known; it is why Rowan is not used on a fresh drafter
        // until zero-initialised tensors are handled (AdamW for them, or a floor that matches AdamW's first step).
        const int cols = 256;
        const float lr = 6e-4f, trust = 0.01f, b1 = 0.9f, b2 = 0.95f, eps = 1e-8f;
        using var b = new CpuBackend(threads: 1);
        var r = new Random(4);
        var grad = Enumerable.Range(0, 2 * cols).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray();
        var start = new float[2 * cols];
        for (int c = 0; c < cols; c++) start[cols + c] = (float)(0.02 * (r.NextDouble() * 2 - 1));   // row 1 initialised, row 0 zero
        Tensor Host(float[] values)
        {
            var t = b.Alloc(2, cols);
            b.Upload(t, values);
            return t;
        }
        using var pr = Host(start);
        using var pa = Host(start);
        using var g = Host(grad);
        using var mr = b.Zeros(2, cols);
        using var ma = b.Zeros(2, cols);
        using var va = b.Zeros(2, cols);
        using var rowV = b.Zeros(1, 2);
        using var rowW = b.Zeros(1, 2);
        b.RowSquares(pr, rowW);
        double RowNorm(Tensor t, int row) => Math.Sqrt(t.ToArray().Skip(row * cols).Take(cols).Sum(x => (double)x * x));
        var rowanNorms = new List<double>();
        var adamNorms = new List<double>();
        for (int t = 1; t <= 200; t++)
        {
            float bias1 = (float)(1 - Math.Pow(b1, t)), bias2 = (float)(1 - Math.Pow(b2, t));
            b.RowanStep(pr, g, mr, rowV, rowW, lr, b1, b2, bias1, bias2, eps, trust, Rowan.RmsFloor, 1f);
            b.AdamW(pa, g, ma, va, lr, b1, b2, eps, 0f, bias1, bias2);
            rowanNorms.Add(RowNorm(pr, 0));
            adamNorms.Add(RowNorm(pa, 0));
        }
        double floorStep = trust * Rowan.RmsFloor * Math.Sqrt(cols);
        Assert.Equal(floorStep, rowanNorms[0], 6);                      // the zero row's first step is the floor's
        Assert.Equal(lr * Math.Sqrt(cols), adamNorms[0], 6);            // AdamW's is lr per element
        Assert.Equal(trust * Rowan.RmsFloor / lr, rowanNorms[0] / adamNorms[0], 3);   // 1/6
        Assert.True(rowanNorms[1] > rowanNorms[0]);                     // it moves, and grows
        // With a constant gradient AdamW's row grows by lr√n a step; Rowan's by τ(‖w‖ + ω√n), about 1% compound from
        // the floor, so its step reaches AdamW's only once ‖w‖ passes lr√n/τ − ω√n (0.8 here), after about
        // ln(1 + 0.8/0.16)/τ ≈ 180 steps; by then its row has gone about half as far.
        Assert.True(rowanNorms[49] < 0.3 * adamNorms[49], $"step 50: Rowan {rowanNorms[49]:G4}, AdamW {adamNorms[49]:G4}");
        double rowanStep = rowanNorms[^1] - rowanNorms[^2], adamStep = adamNorms[^1] - adamNorms[^2];
        Assert.True(Math.Abs(rowanStep - adamStep) < 0.1 * adamStep, $"step 200: Rowan's step {rowanStep:G4}, AdamW's {adamStep:G4}");
        Assert.InRange(rowanNorms[^1] / adamNorms[^1], 0.4, 0.6);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.01)]
    public void A_Rowan_Step_Matches_The_Reference_On_Matrices_And_Adamw_On_The_Rest(double trust)
    {
        // Step 1 from the docs/rowan.md formula in double: M = (1−β₁)G, U = (β₁M + (1−β₁)G)/(1−β₁), r = (1−β₂)·mean(G²),
        // denom = √(r/(1−β₂)) + ε, λ = min(1, τ(√h + ω√n)/(lr‖U‖/denom)) with h the row's Σw² before the step,
        // W −= lr·λ·U/denom. A one-row or one-column tensor (a norm's weight) takes AdamW's step 1 instead:
        // W −= lr·G/(|G| + ε) to within ε.
        var s = Make(gated: true, seed: 3);
        using var b = new CpuBackend(threads: 2);
        using var trainer = RowanTrainer(b, s, trust);
        trainer.RunSequence(s.Ex, 2);
        var before = trainer.Parameters.ToDictionary(p => p.Name, p => (W: p.Var.Value.ToArray(), G: p.Var.Grad!.ToArray(), p.Var.Value.Rows, p.Var.Value.Cols));
        const float lr = 1e-2f, b1 = 0.9f, b2 = 0.95f, eps = 1e-8f;
        trainer.Update(lr, clip: 0, beta1: b1, beta2: b2, eps: eps);
        int matrices = 0, others = 0;
        foreach (var p in trainer.Parameters)
        {
            var (w, g, rows, cols) = before[p.Name];
            var got = p.Var.Value.ToArray();
            if (rows >= 2 && cols >= 2)
            {
                matrices++;
                for (int j = 0; j < rows; j++)
                {
                    double sq = 0, h = 0, uu = 0;
                    var u = new double[cols];
                    for (int c = 0; c < cols; c++)
                    {
                        double gi = g[j * cols + c], m = (1 - b1) * gi;
                        u[c] = (b1 * m + (1 - b1) * gi) / (1 - b1);
                        sq += gi * gi;
                        h += (double)w[j * cols + c] * w[j * cols + c];
                        uu += u[c] * u[c];
                    }
                    double r = (1 - b2) * sq / cols, denom = Math.Sqrt(r / (1 - b2)) + eps;
                    double lambda = trust > 0 && uu > 0 ? Math.Min(1, trust * (Math.Sqrt(h) + Rowan.RmsFloor * Math.Sqrt(cols)) / (lr * Math.Sqrt(uu) / denom)) : 1;
                    for (int c = 0; c < cols; c++)
                    {
                        double want = denom > 0 ? w[j * cols + c] - lr * lambda * u[c] / denom : w[j * cols + c];
                        double step = Math.Max(1e-7, Math.Abs(w[j * cols + c] - want));
                        Assert.True(Math.Abs(got[j * cols + c] - want) <= 1e-3 * step + 1e-7, $"{p.Name}[{j},{c}]: {got[j * cols + c]}, reference {want}");
                    }
                }
                Assert.NotNull(p.RowV);
                Assert.Null(p.V);
            }
            else
            {
                others++;
                for (int i = 0; i < w.Length; i++)
                {
                    double want = w[i] - lr * g[i] / (Math.Abs(g[i]) + eps);
                    Assert.True(Math.Abs(got[i] - want) <= 1e-5, $"{p.Name}[{i}]: {got[i]}, AdamW step 1 {want}");
                }
                Assert.NotNull(p.V);
                Assert.Null(p.RowV);
            }
        }
        Assert.True(matrices > 5 && others > 0, $"{matrices} matrices, {others} others");
    }

    [Fact]
    public void A_Rowan_Run_Resumes_From_Its_State_And_Refuses_An_Adamw_State()
    {
        var s = Make(gated: true, seed: 4);
        string dir = Path.Combine(Path.GetTempPath(), "amql-rowan-state-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var b = new CpuBackend(threads: 2);
            using var first = RowanTrainer(b, s, 0.01);
            for (int i = 0; i < 2; i++)
            {
                first.RunSequence(s.Ex, 2);
                first.Update(1e-2f);
            }
            first.SaveState(dir);
            using var resumed = RowanTrainer(b, s, 0.01);
            resumed.LoadState(dir);
            Assert.Equal(first.Steps, resumed.Steps);
            foreach (var t in new[] { first, resumed })
            {
                t.RunSequence(s.Ex, 2);
                t.Update(1e-2f);
            }
            foreach (var (pa, pb) in first.Parameters.Zip(resumed.Parameters))
            {
                Assert.Equal(pa.Var.Value.ToArray(), pb.Var.Value.ToArray());
            }

            using var adamw = Trainer(b, s);
            Assert.Throws<InvalidDataException>(() => adamw.LoadState(dir));
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    [Fact]
    public void A_Rowan_Step_On_Cuda_Matches_Cpu()
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;   // no device or no kernels: the CPU tests stand alone
        }
        var s = Make(gated: true, seed: 5);
        using var cpu = new CpuBackend(threads: 2);
        using var onCpu = RowanTrainer(cpu, s, 0.01);
        using var onGpu = RowanTrainer(gpu, s, 0.01);
        foreach (var t in new[] { onCpu, onGpu })
        {
            for (int i = 0; i < 3; i++)
            {
                t.RunSequence(s.Ex, 2);
                t.Update(1e-2f);
            }
        }
        foreach (var (pc, pg) in onCpu.Parameters.Zip(onGpu.Parameters))
        {
            var wc = pc.Var.Value.ToArray();
            var wg = pg.Var.Value.ToArray();
            double scale = Math.Max(1e-3, wc.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < wc.Length; i++)
            {
                Assert.True(Math.Abs(wc[i] - wg[i]) < 1e-3 * scale, $"{pc.Name}[{i}]: CPU {wc[i]}, CUDA {wg[i]}");
            }
        }
    }

    [Fact]
    public void Bf16_Products_On_Cuda_Stay_Close_To_F32()
    {
        // The full trainer's BF16 switch under the drafter: products in BF16 with f32 accumulation, the tape's
        // activations held as BF16. Not equal, but close: the loss to 2% and each tensor's gradient pointing the same
        // way (cosine above 0.99), while differing at all (the switch is on).
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;   // no device or no kernels: the CPU tests stand alone
        }
        var s = Make(gated: true, seed: 5);
        using var f32 = Trainer(gpu, s);
        double a = f32.RunSequence(s.Ex, 2);
        var want = f32.Parameters.ToDictionary(p => p.Name, p => p.Var.Grad!.ToArray());
        gpu.Bf16 = true;
        try
        {
            using var bf16 = Trainer(gpu, s);
            double b = bf16.RunSequence(s.Ex, 2);
            Assert.True(Math.Abs(a - b) < 0.02 * Math.Max(1, Math.Abs(a)), $"f32 {a}, bf16 {b}");
            bool differs = a != b;
            foreach (var p in bf16.Parameters)
            {
                var g = p.Var.Grad!.ToArray();
                var w = want[p.Name];
                double dot = 0, nw = 0, ng = 0;
                for (int i = 0; i < g.Length; i++)
                {
                    dot += (double)g[i] * w[i];
                    nw += (double)w[i] * w[i];
                    ng += (double)g[i] * g[i];
                    differs |= g[i] != w[i];
                }
                if (nw > 1e-20)
                {
                    double cos = dot / Math.Sqrt(nw * ng);
                    Assert.True(cos > 0.99, $"{p.Name}: cosine {cos:F4}");
                }
            }
            Assert.True(differs, "BF16 made exactly the f32 numbers: the switch did nothing");
        }
        finally
        {
            gpu.Bf16 = false;
        }
    }

    [Fact]
    public void A_Plain_Start_Is_Plain_DFlash_At_Step_Zero()
    {
        // The convolutions as attach --block-plain makes them (base [stage][tap: own, previous][C]: each stage's own
        // tap 1, the projection zero) and a fresh selector (its successor codebook zero, as SpecForge starts one).
        var s = WithSelector(Make(gated: true, seed: 5), 9);
        var w = new Dictionary<string, float[]>(s.W);
        int groups = Hidden / s.Policy.ConvGroup;
        foreach (var key in s.W.Keys.Where(k => k.EndsWith(".base_kernel", StringComparison.Ordinal)))
        {
            var identity = new float[4 * Hidden];
            Array.Fill(identity, 1f, 0, Hidden);
            Array.Fill(identity, 1f, 2 * Hidden, Hidden);
            w[key] = identity;
        }
        foreach (var key in s.W.Keys.Where(k => k.EndsWith("_conv.kernel_projection.weight", StringComparison.Ordinal)))
        {
            w[key] = new float[4 * groups * Hidden];
        }
        w[BlockDrafterTrainer.SelectorSuccessors] = new float[w[BlockDrafterTrainer.SelectorSuccessors].Length];
        var start = s with { W = w };
        using var b = new CpuBackend(threads: 2);
        using var trainer = SelectorTrainer(b, start, 0);
        double got = trainer.Run(start.Ex, backward: false);
        double plainDflash = ReferenceLoss(start, 3.0, plain: true);
        Assert.True(Math.Abs(got - plainDflash) < 1e-4 * Math.Max(1, plainDflash), $"trainer {got}, plain DFlash {plainDflash}");
        Assert.True(Math.Abs(ReferenceLoss(s, 3.0, plain: true) - ReferenceLoss(s, 3.0)) > 1e-4, "the convolutions add nothing: the check is empty");
        // The selector's walk is each row's best token.
        var walked = trainer.Drafts(start.Ex);
        trainer.DraftWithSelector = false;
        Assert.Equal(trainer.Drafts(start.Ex), walked);
    }

    [Fact]
    public void Drafts_Without_The_Selector_Are_Each_Rows_Best_Token()
    {
        var s = WithSelector(Make(gated: true, seed: 7), 21);
        using var b = new CpuBackend(threads: 2);
        using var trainer = SelectorTrainer(b, s, 0.7);
        var walked = trainer.Drafts(s.Ex);
        trainer.DraftWithSelector = false;
        var plain = trainer.Drafts(s.Ex);
        int each = s.Policy.Block - 1;
        for (int ai = 0; ai < s.Ex.Anchors.Length; ai++)
        {
            var rows = ReferenceRows(s, s.Ex.Anchors[ai]);
            for (int j = 1; j < s.Policy.Block; j++)
            {
                var logits = MatVec(s.Head, Vocab, Hidden, rows[j]);
                int best = Enumerable.Range(0, Vocab).MaxBy(v => logits[v]);
                Assert.Equal(best, plain[ai * each + j - 1]);
            }
        }
        Assert.NotEqual(walked, plain);
    }

    [Theory]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.CrossEntropy, false)]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.CrossEntropy, true)]
    [InlineData(BlockWeighting.DpaceCumulative, BlockTokenLoss.CrossEntropy, true)]
    [InlineData(BlockWeighting.DpaceContinuation, BlockTokenLoss.Kl, false)]
    [InlineData(BlockWeighting.Decay, BlockTokenLoss.Kl, true)]
    [InlineData(BlockWeighting.Decay, BlockTokenLoss.Tv, false)]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.Lk, false)]
    [InlineData(BlockWeighting.Decay, BlockTokenLoss.LkAlpha, true)]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.Renyi, true)]
    public void Weighting_And_Token_Loss_Match_The_Reference(BlockWeighting weighting, BlockTokenLoss loss, bool predicted)
    {
        var s = Make(gated: true, seed: 7, predicted: predicted);
        using var b = new CpuBackend(threads: 2);
        using var trainer = Trainer(b, s, weighting, loss);
        double got = trainer.Run(s.Ex, backward: false);
        double want = ReferenceLoss(s, 3.0, weighting: weighting, tokenLoss: loss);
        double plain = ReferenceLoss(s, 3.0);
        Assert.True(Math.Abs(want - plain) > 1e-4, $"{weighting}/{loss} gave the plain loss {plain}: nothing is being tested");
        Assert.True(Math.Abs(got - want) < 1e-4 * Math.Max(1, Math.Abs(want)), $"{weighting}/{loss}: trainer {got}, reference {want}");
    }

    [Theory]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.CrossEntropy, true)]
    [InlineData(BlockWeighting.Decay, BlockTokenLoss.Kl, false)]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.Renyi, true)]
    [InlineData(BlockWeighting.Decay, BlockTokenLoss.LkAlpha, false)]
    public void Gradient_With_Its_Weights_Held_Matches_Central_Differences(BlockWeighting weighting, BlockTokenLoss loss, bool predicted)
    {
        // D-PACE's weights are constants to the gradient, so the differences hold them at this point's values.
        var s = Make(gated: true, seed: 11, predicted: predicted);
        using var b = new CpuBackend(threads: 2);
        using var trainer = Trainer(b, s, weighting, loss);
        trainer.Run(s.Ex, backward: true);
        var held = trainer.LastRowWeights!;
        var grads = trainer.Parameters.ToDictionary(p => p.Name, p => p.Var.Grad!.ToArray());
        var r = new Random(3);
        const float h = 1e-2f;
        int checkedCount = 0;
        foreach (var (name, values) in s.W)
        {
            foreach (int i in Enumerable.Range(0, 3).Select(_ => r.Next(values.Length)).Distinct())
            {
                double At(float delta)
                {
                    var w = s.W.ToDictionary(kv => kv.Key, kv => (float[])kv.Value.Clone());
                    w[name][i] += delta;
                    using var t = Trainer(b, s, weighting, loss, w);
                    t.FixedRowWeights = held;
                    return t.Run(s.Ex, backward: false);
                }
                double numeric = (At(h) - At(-h)) / (2 * h);
                double analytic = grads[name][i];
                Assert.True(Math.Abs(numeric - analytic) < 2e-3 + 2e-2 * Math.Abs(numeric),
                    $"{weighting}/{loss} {name}[{i}]: analytic {analytic}, central difference {numeric}");
                checkedCount++;
            }
        }
        Assert.True(checkedCount > 50);
    }

    [Theory]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.CrossEntropy)]
    [InlineData(BlockWeighting.Dpace, BlockTokenLoss.Renyi)]
    public void Weighting_And_Token_Loss_Cuda_Matches_Cpu(BlockWeighting weighting, BlockTokenLoss loss)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        var s = Make(gated: true, seed: 5, predicted: true);
        using var cpu = new CpuBackend(threads: 2);
        using var onCpu = Trainer(cpu, s, weighting, loss);
        using var onGpu = Trainer(gpu, s, weighting, loss);
        double a = onCpu.Run(s.Ex, backward: true), c = onGpu.Run(s.Ex, backward: true);
        Assert.True(Math.Abs(a - c) < 1e-4 * Math.Max(1, Math.Abs(a)), $"CPU {a}, CUDA {c}");
        foreach (var (pc, pg) in onCpu.Parameters.Zip(onGpu.Parameters))
        {
            var gc = pc.Var.Grad!.ToArray();
            var gg = pg.Var.Grad!.ToArray();
            double scale = Math.Max(1e-3, gc.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < gc.Length; i++)
            {
                Assert.True(Math.Abs(gc[i] - gg[i]) < 2e-3 * scale, $"{pc.Name}[{i}]: CPU {gc[i]}, CUDA {gg[i]}");
            }
        }
    }

    // ── the path selector (DFlash 2's pair-score lattice) ──

    private const int Rank = 3;

    private static Setup WithSelector(Setup s, int seed)
    {
        var p = s.Policy;
        var policy = new BlockDraftPolicy
        {
            Block = p.Block, MaskToken = p.MaskToken, TapLayers = p.TapLayers, Window = p.Window, Heads = p.Heads, KvHeads = p.KvHeads,
            HeadDim = p.HeadDim, Intermediate = p.Intermediate, RopeTheta = p.RopeTheta, RotaryDim = p.RotaryDim, OutputGate = p.OutputGate,
            NormEps = p.NormEps, ConvGroup = p.ConvGroup, TopK = 4, Rank = Rank,
        };
        var r = new Random(seed);
        float[] R(int n, double scale) => Enumerable.Range(0, n).Select(_ => (float)(scale * (r.NextDouble() * 2 - 1))).ToArray();
        var w = new Dictionary<string, float[]>(s.W)
        {
            [BlockDrafterTrainer.SelectorProjection] = R(Rank * Hidden, 0.8),
            [BlockDrafterTrainer.SelectorPredecessors] = R(Vocab * Rank, 1.0),
            [BlockDrafterTrainer.SelectorSuccessors] = R(Vocab * Rank, 1.0),
        };
        return s with { Policy = policy, W = w };
    }

    private static BlockDrafterTrainer SelectorTrainer(IBackend b, Setup s, double weight, bool stop = false, Dictionary<string, float[]>? w = null) =>
        new(b, s.Policy, Hidden, Taps, w ?? s.W, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64)
        { Decay = 3.0, SelectorWeight = weight, SelectorStopGradient = stop };

    [Fact]
    public void Evaluate_Keeps_The_Selector_Loss_Apart_From_The_Drafter_Loss_Whatever_Its_Weight()
    {
        var s = WithSelector(Make(gated: true, seed: 21), 22);
        using var b = new CpuBackend();
        using var light = SelectorTrainer(b, s, 0.25);
        using var heavy = SelectorTrainer(b, s, 4.0);
        using var none = SelectorTrainer(b, s, 0.0);
        var (dl, sl, kl) = light.Evaluate(s.Ex);
        var (dh, sh, kh) = heavy.Evaluate(s.Ex);
        var (dn, sn, _) = none.Evaluate(s.Ex);
        Assert.True(sl > 0);
        Assert.Equal(sl, sh, 9);
        Assert.Equal(dl, dh, 9);                           // the drafter's own loss does not move with the weight
        Assert.Equal(dn, dl, 9);                           // and is the loss with no selector term at all
        Assert.Equal(0, sn);
        Assert.Equal(dl + 0.25 * sl, light.Run(s.Ex, false), 9);   // Run still trains on the sum
        Assert.Equal(kl, kh);
        Assert.StartsWith("the backend's", light.SelectorTopKPath());
        // The counters see every counted row once a pass, and only the rows the selector's loss used are "in top".
        light.SelectorRowsSeen = light.SelectorRowsInTop = 0;
        light.Evaluate(s.Ex);
        Assert.True(light.SelectorRowsSeen > 0);
        Assert.InRange(light.SelectorRowsInTop, 1, light.SelectorRowsSeen);
        Assert.Equal(0, none.SelectorRowsSeen);
        using (var plain = Trainer(b, Make(gated: true, seed: 21))) Assert.Null(plain.SelectorTopKPath());
        Assert.Equal(sl, SelectorReference(s, 1.0, out _) - SelectorReference(s, 0, out _), 4);
        Assert.Equal(dl, SelectorReference(s, 0, out _), 4);
    }

    /// <summary>The block's final-normed rows 1 … block − 1 for the anchor at s0, from the reference forward.</summary>
    private static double[][] ReferenceRows(Setup s, int s0)
    {
        var rows = new double[s.Policy.Block][];
        ReferenceLoss(s, 3.0, rowProbe: (anchor, j, y) => { if (anchor == s0) rows[j] = y; });
        return rows;
    }

    private static double SelectorReference(Setup s, double weight, out int[][] walk)
    {
        var p = s.Policy;
        int k = p.TopK, block = p.Block;
        var hp = s.W[BlockDrafterTrainer.SelectorProjection];
        var pa = s.W[BlockDrafterTrainer.SelectorPredecessors];
        var pb = s.W[BlockDrafterTrainer.SelectorSuccessors];
        int Target(int at) => s.Ex.Predicted?[at] ?? s.Ex.Tokens[at];
        double total = 0, weightSum = 0;
        walk = new int[s.Ex.Anchors.Length][];
        for (int ai = 0; ai < s.Ex.Anchors.Length; ai++)
        {
            int s0 = s.Ex.Anchors[ai];
            int validRows = 1;
            while (validRows < block - 1 && Target(s0 + validRows) == s.Ex.Tokens[s0 + validRows]) validRows++;
            var rows = ReferenceRows(s, s0);
            double[] Unary(int j) => MatVec(s.Head, Vocab, Hidden, rows[j]).Select(v => v * 1.5).ToArray();
            int[] Top(double[] u) => Enumerable.Range(0, Vocab).OrderByDescending(v => u[v]).Take(k).ToArray();
            double Score(int j, int a, int b, double[] u)
            {
                var hy = MatVec(hp, Rank, Hidden, rows[j]);
                double t = 0;
                for (int c = 0; c < Rank; c++) t += pa[a * Rank + c] * hy[c] * pb[b * Rank + c];
                return u[b] + t;
            }
            for (int j = 1; j <= validRows; j++)
            {
                var u = Unary(j);
                double max = u.Max(), lse = max + Math.Log(u.Sum(v => Math.Exp(v - max)));
                double rowWeight = Math.Exp(-(j - 1) / 3.0);
                total += rowWeight * (lse - u[Target(s0 + j)]);
                weightSum += rowWeight;
                var cand = Top(u);
                int gold = Target(s0 + j);
                if (!cand.Contains(gold)) continue;
                int a = j == 1 ? s.Ex.Tokens[s0] : Target(s0 + j - 1);
                var sc = cand.Select(b => Score(j, a, b, u)).ToArray();
                double sm = sc.Max(), slse = sm + Math.Log(sc.Sum(v => Math.Exp(v - sm)));
                total += weight * rowWeight * (slse - sc[Array.IndexOf(cand, gold)]);
            }
            // The engine's walk: each row picks its best candidate after the token picked before it.
            walk[ai] = new int[block - 1];
            int prev = s.Ex.Tokens[s0];
            for (int j = 1; j < block; j++)
            {
                var u = Unary(j);
                var cand = Top(u);
                prev = cand.OrderByDescending(b => Score(j, prev, b, u)).First();
                walk[ai][j - 1] = prev;
            }
        }
        return total / weightSum;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Selector_Loss_And_Walk_Match_The_Reference(bool predicted)
    {
        var s = WithSelector(Make(gated: true, seed: 7, predicted: predicted), 21);
        using var b = new CpuBackend(threads: 2);
        using var trainer = SelectorTrainer(b, s, 0.7);
        double got = trainer.Run(s.Ex, backward: false);
        double want = SelectorReference(s, 0.7, out var walk);
        double without = SelectorReference(s, 0, out _);
        Assert.True(Math.Abs(want - without) > 1e-4, "the selector added nothing: it is not being tested");
        Assert.True(Math.Abs(got - want) < 1e-4 * Math.Max(1, Math.Abs(want)), $"trainer {got}, reference {want}");
        var drafts = trainer.Drafts(s.Ex);
        Assert.Equal(walk.SelectMany(x => x).ToArray(), drafts);
        // The walk is not simply each row's best unary token.
        using var plain = Trainer(b, s with { Policy = Policy(true), W = s.W.Where(kv => !kv.Key.StartsWith("candidate_selector.")).ToDictionary() });
        Assert.NotEqual(plain.Drafts(s.Ex), drafts);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Selector_Gradient_Matches_Central_Differences(bool stop)
    {
        var s = WithSelector(Make(gated: true, seed: 11, predicted: true), 23);
        using var b = new CpuBackend(threads: 2);
        using var trainer = SelectorTrainer(b, s, 0.7, stop);
        trainer.Run(s.Ex, backward: true);
        var grads = trainer.Parameters.ToDictionary(p => p.Name, p => p.Var.Grad!.ToArray());
        var r = new Random(5);
        const float h = 1e-2f;
        int checkedCount = 0, selectorNonZero = 0;
        foreach (var (name, values) in s.W)
        {
            bool selector = name.StartsWith("candidate_selector.");
            foreach (int i in Enumerable.Range(0, selector ? 12 : 3).Select(_ => r.Next(values.Length)).Distinct())
            {
                double At(float delta)
                {
                    var w = s.W.ToDictionary(kv => kv.Key, kv => (float[])kv.Value.Clone());
                    w[name][i] += delta;
                    using var t = SelectorTrainer(b, s, 0.7, stop, w);
                    return t.Run(s.Ex, backward: false);
                }
                double numeric = (At(h) - At(-h)) / (2 * h);
                double analytic = grads[name][i];
                if (stop && !selector)
                {
                    // The selector's loss reaches its own tensors only: the drafter's gradient is the plain loss's.
                    continue;
                }
                Assert.True(Math.Abs(numeric - analytic) < 2e-3 + 2e-2 * Math.Abs(numeric), $"{name}[{i}]: analytic {analytic}, central difference {numeric}");
                if (selector && Math.Abs(analytic) > 1e-4) selectorNonZero++;
                checkedCount++;
            }
        }
        Assert.True(selectorNonZero > 5, $"only {selectorNonZero} selector entries had a gradient");
        Assert.True(checkedCount > (stop ? 20 : 60));
        if (stop)
        {
            // With the stop the drafter's own tensors get exactly what they get with no selector loss.
            using var none = SelectorTrainer(b, s, 0.0);
            none.Run(s.Ex, backward: true);
            foreach (var p in none.Parameters.Where(p => !p.Name.StartsWith("candidate_selector.")))
            {
                var want = p.Var.Grad!.ToArray();
                var got = grads[p.Name];
                for (int i = 0; i < want.Length; i++) Assert.True(Math.Abs(want[i] - got[i]) < 1e-6, $"{p.Name}[{i}]: {got[i]} with the stopped selector, {want[i]} without");
            }
        }
    }

    [Fact]
    public void A_Selector_Left_Out_Of_The_Loss_Is_Not_Updated()
    {
        var s = WithSelector(Make(gated: true, seed: 3), 25);
        using var b = new CpuBackend(threads: 2);
        using var trainer = SelectorTrainer(b, s, 0.0);
        trainer.Run(s.Ex, backward: true);
        trainer.Update(1e-2f);
        var after = trainer.Weights();
        Assert.Equal(s.W[BlockDrafterTrainer.SelectorSuccessors], after[BlockDrafterTrainer.SelectorSuccessors]);
        Assert.NotEqual(s.W["fc.weight"], after["fc.weight"]);
        trainer.SelectorWeight = 1.0;
        trainer.Run(s.Ex, backward: true);
        trainer.Update(1e-2f);
        Assert.NotEqual(s.W[BlockDrafterTrainer.SelectorSuccessors], trainer.Weights()[BlockDrafterTrainer.SelectorSuccessors]);
    }

    [Fact]
    public void Selector_Cuda_Matches_Cpu()
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;
        }
        var s = WithSelector(Make(gated: true, seed: 5, predicted: true), 27);
        using var cpu = new CpuBackend(threads: 2);
        using var onCpu = SelectorTrainer(cpu, s, 0.7);
        using var onGpu = SelectorTrainer(gpu, s, 0.7);
        double a = onCpu.Run(s.Ex, backward: true), c = onGpu.Run(s.Ex, backward: true);
        Assert.True(Math.Abs(a - c) < 1e-4 * Math.Max(1, Math.Abs(a)), $"CPU {a}, CUDA {c}");
        Assert.Equal(onCpu.Drafts(s.Ex), onGpu.Drafts(s.Ex));
        foreach (var (pc, pg) in onCpu.Parameters.Zip(onGpu.Parameters))
        {
            var gc = pc.Var.Grad!.ToArray();
            var gg = pg.Var.Grad!.ToArray();
            double scale = Math.Max(1e-3, gc.Max(v => Math.Abs((double)v)));
            for (int i = 0; i < gc.Length; i++)
            {
                Assert.True(Math.Abs(gc[i] - gg[i]) < 2e-3 * scale, $"{pc.Name}[{i}]: CPU {gc[i]}, CUDA {gg[i]}");
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Cropped_Drafts_And_Margins_Match_The_Whole_Sequence(bool predicted)
    {
        // The window is 5 and the sequence 13 long, so the crop takes effect and its groups split the anchors.
        var s = Make(gated: true, seed: 9, predicted: predicted);
        using var b = new CpuBackend(threads: 2);
        using var t = Trainer(b, s);
        var plain = t.Drafts(s.Ex);
        var (whole, margins) = t.DraftsWithMargins(s.Ex);
        var (cropped, croppedMargins) = t.CroppedDraftsWithMargins(s.Ex);
        Assert.Equal(plain, whole);
        Assert.Equal(whole, cropped);
        Assert.All(margins, m => Assert.True(m >= 0));
        for (int i = 0; i < margins.Length; i++)
        {
            Assert.True(Math.Abs(margins[i] - croppedMargins[i]) < 1e-4, $"row {i}: margin {margins[i]} whole, {croppedMargins[i]} cropped");
        }
    }

    // ── the memory plan against what the trainer holds, and the forward-only trainer ──

    private static (Setup S, Dictionary<string, float[]> W) WithZeroRow(int seed)
    {
        var s = WithSelector(Make(gated: true, seed: seed), seed + 1);
        var w = new Dictionary<string, float[]>(s.W);
        var codebook = (float[])w[BlockDrafterTrainer.SelectorSuccessors].Clone();
        Array.Clear(codebook, 0, Rank);   // its first row zero: Rowan leaves it to AdamW
        w[BlockDrafterTrainer.SelectorSuccessors] = codebook;
        return (s, w);
    }

    private static BlockDrafterTrainer Made(IBackend b, Setup s, Dictionary<string, float[]> w, BlockOptimizer optimizer, bool forwardOnly = false) =>
        new(b, s.Policy, Hidden, Taps, w, s.Head, Vocab, 1.5, null,
            ids => ids.SelectMany(t => s.Embed.AsSpan(t * Hidden, Hidden).ToArray()).ToArray(), Layers, 64, forwardOnly: forwardOnly)
        { Decay = 3.0, Optimizer = optimizer, RowanTrust = 0.01, SelectorWeight = 1.0 };

    [Theory]
    [InlineData(BlockOptimizer.AdamW, false)]
    [InlineData(BlockOptimizer.Rowan, false)]
    [InlineData(BlockOptimizer.Rowan, true)]
    public void The_Memory_Plan_Counts_The_Parameters_State_The_Trainer_Holds(BlockOptimizer optimizer, bool forwardOnly)
    {
        var (s, w) = WithZeroRow(21);
        using var b = new CpuBackend(threads: 2);
        using var trainer = Made(b, s, w, optimizer, forwardOnly);
        if (!forwardOnly)
        {
            trainer.PrepareOptimizer();
        }
        Assert.Equal(optimizer == BlockOptimizer.Rowan && !forwardOnly ? [BlockDrafterTrainer.SelectorSuccessors] : [], trainer.RowanExempt);
        var plan = BlockDrafterMemory.Of(s.Policy, Hidden, Taps, Vocab, Layers, 64, optimizer: optimizer,
            rowanExempt: trainer.RowanExempt.ToHashSet(), forwardOnly: forwardOnly);
        Assert.Equal(plan.FixedBytes, trainer.HeldBytes);
        // The shapes the plan counts are the trainer's own.
        Assert.Equal(trainer.Parameters.Select(p => (p.Name, p.Var.Value.Rows, p.Var.Value.Cols)),
            BlockDrafterTrainer.ParameterShapes(s.Policy, Hidden, Taps, Vocab, Layers));
    }

    [Fact]
    public void Under_Rowan_The_Plan_Holds_Less_Than_Under_AdamW_By_The_Matrices_Second_Moments()
    {
        var (s, _) = WithZeroRow(22);
        var exempt = new HashSet<string> { BlockDrafterTrainer.SelectorSuccessors };
        var adamw = BlockDrafterMemory.Of(s.Policy, Hidden, Taps, Vocab, Layers, 64);
        var rowan = BlockDrafterMemory.Of(s.Policy, Hidden, Taps, Vocab, Layers, 64, optimizer: BlockOptimizer.Rowan, rowanExempt: exempt);
        long saved = BlockDrafterTrainer.ParameterShapes(s.Policy, Hidden, Taps, Vocab, Layers)
            .Where(t => t.Rows >= 2 && t.Cols >= 2 && !exempt.Contains(t.Name))
            .Sum(t => 4L * ((long)t.Rows * t.Cols - 2 * t.Rows));
        Assert.Equal(adamw.FixedBytes - saved, rowan.FixedBytes);
        // The step's parts do not depend on the optimiser.
        Assert.Equal(adamw.PerAnchorBytes, rowan.PerAnchorBytes);
        Assert.Equal(adamw.PerPositionBytes, rowan.PerPositionBytes);
    }

    [Theory]
    [InlineData(BlockOptimizer.AdamW)]
    [InlineData(BlockOptimizer.Rowan)]
    public void A_Forward_Only_Trainer_Holds_Only_Weights_And_Scores_A_Saved_State_As_The_Full_Trainer_Does(BlockOptimizer optimizer)
    {
        var (s, w) = WithZeroRow(23);
        using var b = new CpuBackend(threads: 2);
        string dir = Path.Combine(Path.GetTempPath(), "amql-forward-only-" + Guid.NewGuid().ToString("N"));
        try
        {
            using (var trainer = Made(b, s, w, optimizer))
            {
                trainer.RunSequence(s.Ex, 2);
                trainer.Update(1e-2f, clip: 0);
                trainer.RunSequence(s.Ex, 2);
                trainer.Update(1e-2f, clip: 0);
                trainer.SaveState(dir);
            }
            using var full = Made(b, s, w, optimizer);
            full.LoadState(dir);
            using var scorer = Made(b, s, s.W, optimizer, forwardOnly: true);
            Assert.True(scorer.ForwardOnly);
            Assert.All(scorer.Parameters, p =>
            {
                Assert.Null(p.Var.Grad);
                Assert.Null(p.M);
                Assert.Null(p.V);
                Assert.Null(p.RowV);
                Assert.Null(p.RowW);
            });
            scorer.LoadWeights(dir);
            Assert.Equal(2, scorer.Steps);
            var weights = full.Weights();
            foreach (var (name, values) in scorer.Weights()) Assert.Equal(weights[name], values);
            var (fl, fs, fk) = full.Evaluate(s.Ex);
            var (sl, ss, sk) = scorer.Evaluate(s.Ex);
            Assert.Equal(fl, sl);
            Assert.Equal(fs, ss);
            Assert.Equal(fk, sk);
            Assert.Equal(full.Drafts(s.Ex), scorer.Drafts(s.Ex));
            // It scores; it does not step.
            Assert.Throws<InvalidOperationException>(() => scorer.RunSequence(s.Ex, 2));
            Assert.Throws<InvalidOperationException>(() => scorer.Update(1e-2f));
            Assert.Throws<InvalidOperationException>(() => scorer.PrepareOptimizer());
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void Loading_Weights_Refuses_A_State_Of_Another_Shape()
    {
        var (s, w) = WithZeroRow(24);
        using var b = new CpuBackend(threads: 2);
        string dir = Path.Combine(Path.GetTempPath(), "amql-forward-only-shape-" + Guid.NewGuid().ToString("N"));
        try
        {
            using (var other = Trainer(b, Make(gated: true, seed: 24)))   // no path selector: fewer tensors
            {
                other.SaveState(dir);
            }
            using var scorer = Made(b, s, w, BlockOptimizer.Rowan, forwardOnly: true);
            Assert.Throws<InvalidDataException>(() => scorer.LoadWeights(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }
}
