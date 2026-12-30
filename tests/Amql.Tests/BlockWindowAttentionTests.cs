using Amql.Train;

namespace Amql.Tests;

/// <summary>The fused block attention (IBackend.BlockAttention.cs) against the trainer's batched form (gathered windows
/// through Ops.Attention with Queries = block) and against central differences.</summary>
public class BlockWindowAttentionTests
{
    private sealed record Case(BlockAttentionShape Shape, int N, int[] Anchors, float[] Q, float[] Kc, float[] Vc, float[] Kb, float[] Vb, float[] R)
    {
        public int Rows => Anchors.Length * Shape.Block;
    }

    private static Case Make(int seed, int n = 14, int window = 5, int block = 3, int qHeads = 4, int kvHeads = 2, int d = 8, int[]? anchors = null)
    {
        var r = new Random(seed);
        anchors ??= [1, 2, 4, 7, 9, n - block];
        var s = new BlockAttentionShape(qHeads, kvHeads, d, (float)(1 / Math.Sqrt(d)), window, block);
        int rows = anchors.Length * block;
        float[] R(int count) => Enumerable.Range(0, count).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray();
        return new Case(s, n, anchors, R(rows * s.QDim), R(n * s.KvDim), R(n * s.KvDim), R(rows * s.KvDim), R(rows * s.KvDim), R(rows * s.QDim));
    }

    private static Tensor T(IBackend b, float[] v, int rows, int cols)
    {
        var t = b.Alloc(rows, cols);
        b.Upload(t, v);
        return t;
    }

    // The output and the five gradients of Σ R ⊙ o, by the fused op or by the trainer's batched form.
    private static (float[] O, float[][] Grads) Run(IBackend b, Case c, bool fused)
    {
        var s = c.Shape;
        using var tape = new Tape(b) { Recording = true };
        var q = tape.Leaf(T(b, c.Q, c.Rows, s.QDim));
        var kc = tape.Leaf(T(b, c.Kc, c.N, s.KvDim));
        var vc = tape.Leaf(T(b, c.Vc, c.N, s.KvDim));
        var kb = tape.Leaf(T(b, c.Kb, c.Rows, s.KvDim));
        var vb = tape.Leaf(T(b, c.Vb, c.Rows, s.KvDim));
        var own = new List<IDisposable>();
        IndexTensor Idx(int[] v)
        {
            var t = b.Indices(v);
            own.Add(t);
            return t;
        }
        try
        {
            Var o;
            if (fused)
            {
                o = Ops.BlockAttention(tape, q, kc, vc, kb, vb, Idx(c.Anchors), s);
            }
            else
            {
                // As BlockDrafterTrainer.Blocks: a table of the context's rows then the blocks', anchors grouped by
                // their context length, each group through Ops.Attention with the queries at the end.
                int n = c.N, rows = c.Rows, block = s.Block;
                var kTable = Ops.ScatterRows(tape, [(kc, Idx(Enumerable.Range(0, n).ToArray())), (kb, Idx(Enumerable.Range(n, rows).ToArray()))], n + rows, s.KvDim);
                var vTable = Ops.ScatterRows(tape, [(vc, Idx(Enumerable.Range(0, n).ToArray())), (vb, Idx(Enumerable.Range(n, rows).ToArray()))], n + rows, s.KvDim);
                var parts = new List<(Var, IndexTensor)>();
                foreach (var g in Enumerable.Range(0, c.Anchors.Length).GroupBy(i => Math.Min(c.Anchors[i], s.Window)))
                {
                    int ctx = g.Key, len = ctx + block;
                    var members = g.ToArray();
                    var kIds = new int[members.Length * len];
                    var blockRows = new int[members.Length * block];
                    for (int m = 0; m < members.Length; m++)
                    {
                        int i = members[m], at = c.Anchors[i];
                        for (int x = 0; x < len; x++) kIds[m * len + x] = x < ctx ? at - ctx + x : n + i * block + (x - ctx);
                        for (int j = 0; j < block; j++) blockRows[m * block + j] = i * block + j;
                    }
                    var shape = new AttentionShape(members.Length, len, s.QHeads, s.KvHeads, s.HeadDim, s.Scale, 0f, true, s.Window) { Queries = block };
                    var rowIdx = Idx(blockRows);
                    var kIdx = Idx(kIds);
                    parts.Add((Ops.Attention(tape, Ops.Rows(tape, q, rowIdx), Ops.Rows(tape, kTable, kIdx), Ops.Rows(tape, vTable, kIdx), shape), rowIdx));
                }
                o = Ops.ScatterRows(tape, parts, rows, s.QDim);
            }
            var output = o.Value.ToArray();   // before the backward, which frees what it no longer needs
            b.Upload(tape.GradOf(o), c.R);
            tape.BackwardFromGrads();
            return (output, [.. new[] { q, kc, vc, kb, vb }.Select(v => tape.GradOf(v).ToArray())]);
        }
        finally
        {
            foreach (var d in own) d.Dispose();
        }
    }

    private static void Close(float[] want, float[] got, double tol, string what)
    {
        Assert.Equal(want.Length, got.Length);
        double scale = want.Max(x => Math.Abs((double)x));
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(Math.Abs(want[i] - got[i]) <= tol * Math.Max(scale, 1e-6), $"{what}[{i}]: {got[i]}, want {want[i]}");
        }
    }

    [Theory]
    [InlineData(1, 5, 3, 4, 2)]   // grouped-query heads, windows that start at 0 and windows that slide
    [InlineData(2, 4, 4, 2, 2)]   // block = window: the last row sees only its block and none of the context
    [InlineData(3, 9, 2, 3, 1)]   // one KV head for three query heads, every anchor's window reaching back to 0
    public void Matches_The_Trainers_Batched_Attention_Forward_And_Backward(int seed, int window, int block, int qHeads, int kvHeads)
    {
        var c = Make(seed, window: window, block: block, qHeads: qHeads, kvHeads: kvHeads);
        using var b = new CpuBackend(threads: 2);
        var (wantO, wantG) = Run(b, c, fused: false);
        var (gotO, gotG) = Run(b, c, fused: true);
        Close(wantO, gotO, 1e-5, "o");
        string[] names = ["q", "kc", "vc", "kb", "vb"];
        for (int g = 0; g < names.Length; g++)
        {
            Close(wantG[g], gotG[g], 1e-5, names[g]);
        }
        // Context rows past every anchor's reach get no gradient; rows inside it do.
        int last = c.Anchors.Max();
        Assert.All(Enumerable.Range(last * c.Shape.KvDim, (c.N - last) * c.Shape.KvDim), i => Assert.Equal(0f, gotG[1][i]));
        Assert.Contains(gotG[1].Take(last * c.Shape.KvDim), x => x != 0);
    }

    [Fact]
    public void Gradients_Match_Central_Differences()
    {
        var c = Make(4, n: 9, window: 4, block: 3, anchors: [1, 3, 6]);
        using var b = new CpuBackend(threads: 1);
        var (_, grads) = Run(b, c, fused: true);
        double Loss(Case x)
        {
            var (o, _) = Run(b, x, fused: true);
            return o.Zip(x.R, (a, r) => (double)a * r).Sum();
        }
        var inputs = new Func<Case, float[]>[] { x => x.Q, x => x.Kc, x => x.Vc, x => x.Kb, x => x.Vb };
        string[] names = ["q", "kc", "vc", "kb", "vb"];
        const float h = 1e-2f;
        for (int g = 0; g < inputs.Length; g++)
        {
            var values = inputs[g](c);
            for (int i = 0; i < values.Length; i += 3)
            {
                float keep = values[i];
                values[i] = keep + h;
                double up = Loss(c);
                values[i] = keep - h;
                double down = Loss(c);
                values[i] = keep;
                double want = (up - down) / (2 * h);
                Assert.True(Math.Abs(want - grads[g][i]) <= 2e-3 + 2e-3 * Math.Abs(want), $"{names[g]}[{i}]: {grads[g][i]}, central difference {want}");
            }
        }
    }

    [Fact]
    public void Each_Rows_Score_Gradients_Sum_To_Zero()
    {
        // D taken from the keys (Σ p·(dO·v)) makes Σ_k dS_k = scale·(Σ p·dP − D·Σ p) = 0 for every row and head.
        var c = Make(6);
        var s = c.Shape;
        using var b = new CpuBackend(threads: 1);
        using var q = T(b, c.Q, c.Rows, s.QDim);
        using var kc = T(b, c.Kc, c.N, s.KvDim);
        using var vc = T(b, c.Vc, c.N, s.KvDim);
        using var kb = T(b, c.Kb, c.Rows, s.KvDim);
        using var vb = T(b, c.Vb, c.Rows, s.KvDim);
        using var at = b.Indices(c.Anchors);
        using var o = b.Alloc(c.Rows, s.QDim);
        using var lse = b.Alloc(c.Rows, s.QHeads);
        b.BlockAttentionForward(s, q, kc, vc, kb, vb, at, o, lse);
        var p = new double[s.Window + s.Block];
        var dS = new double[s.Window + s.Block];
        for (int r = 0; r < c.Rows; r++)
        {
            for (int h = 0; h < s.QHeads; h++)
            {
                int keys = CpuBackend.BlockRowGradients(s, c.Q, c.Kc, c.Vc, c.Kb, c.Vb, c.Anchors, lse.ToArray(), c.R, r, h, p, dS);
                Assert.Equal(1.0, p.Take(keys).Sum(), 5);
                double sum = dS.Take(keys).Sum(), size = dS.Take(keys).Sum(Math.Abs);
                // Within the rounding of the f32 log-sum-exp (the probabilities sum to 1 only to it).
                Assert.True(Math.Abs(sum) <= 1e-5 * Math.Max(size, 1e-9), $"row {r}, head {h}: Σ dS {sum:E2} of Σ|dS| {size:E2}");
            }
        }
    }

    [Theory]
    [InlineData(1, 5, 3, 4, 2, 8)]
    [InlineData(2, 4, 4, 2, 2, 16)]
    [InlineData(3, 9, 2, 3, 1, 40)]   // a head wider than a warp: two warps a channel row
    public void The_Device_Kernel_Matches_The_Cpu_And_Repeats_Bit_For_Bit(int seed, int window, int block, int qHeads, int kvHeads, int d)
    {
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is null)
        {
            return;   // no device: nothing to compare
        }
        var c = Make(seed, n: 30, window: window, block: block, qHeads: qHeads, kvHeads: kvHeads, d: d, anchors: [1, 2, 5, 11, 12, 20, 30 - block]);
        using var cpu = new CpuBackend(threads: 2);
        var (wantO, wantG) = Run(cpu, c, fused: true);
        (float[] O, float[][] Grads) first;
        try
        {
            first = Run(gpu, c, fused: true);
        }
        catch (EntryPointNotFoundException)
        {
            return;   // a native library from before amql_block_attention.cu
        }
        var second = Run(gpu, c, fused: true);
        // An anchor past the context is refused on the host, before any launch.
        // (The same number of anchors, so the shapes pass and only the range is wrong.)
        var past = c.Anchors.ToArray();
        past[^1] = c.N;
        var zero = c.Anchors.ToArray();
        zero[0] = 0;
        Assert.Contains("outside", Assert.Throws<ArgumentException>(() => Run(gpu, c with { Anchors = past }, fused: true)).Message);
        Assert.Contains("outside", Assert.Throws<ArgumentException>(() => Run(gpu, c with { Anchors = zero }, fused: true)).Message);
        Close(wantO, first.O, 1e-5, "o");
        string[] names = ["q", "kc", "vc", "kb", "vb"];
        for (int g = 0; g < names.Length; g++)
        {
            Close(wantG[g], first.Grads[g], 1e-4, names[g]);
            Assert.Equal(first.Grads[g], second.Grads[g]);   // no atomics: the same order every run
        }
        Assert.Equal(first.O, second.O);
    }

    [Fact]
    public void Refuses_A_Block_Longer_Than_The_Window_And_An_Anchor_Out_Of_Range()
    {
        using var b = new CpuBackend(threads: 1);
        var c = Make(5, window: 2, block: 3);
        Assert.Throws<ArgumentException>(() => Run(b, c, fused: true));
        var bad = Make(5, anchors: [0, 3]);
        Assert.ThrowsAny<Exception>(() => Run(b, bad, fused: true));
    }
}
