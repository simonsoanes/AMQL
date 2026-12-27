using Xunit.Abstractions;
using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// Attention whose queries are only the last rows of each sequence (<see cref="AttentionShape.Queries"/>):
/// a block drafter's block against its context. Its forward against a double-precision reference in plain
/// loops, and against the square attention's last rows (whatever the earlier rows' queries are). Its
/// gradients against central differences and CUDA against the CPU are among the autograd cases
/// (<c>attn-rect*</c> in <see cref="TrainAutogradTests"/>).
/// </summary>
public class BlockAttentionTests(ITestOutputHelper output)
{
    private const int Batch = 2, Seq = 9, Queries = 4, QHeads = 4, KvHeads = 2, Hd = 8;

    private static float[] Draw(int n, Random r) => Enumerable.Range(0, n).Select(_ => (float)(r.NextDouble() * 2 - 1)).ToArray();

    /// <summary>Query i of sequence b stands at row Seq − Queries + i and sees rows j ≤ that within the window.</summary>
    private static double[] Reference(float[] q, float[] k, float[] v, float scale, float cap, int window)
    {
        int qDim = QHeads * Hd, kvDim = KvHeads * Hd, group = QHeads / KvHeads;
        var o = new double[Batch * Queries * qDim];
        for (int b = 0; b < Batch; b++)
        {
            for (int i = 0; i < Queries; i++)
            {
                int at = Seq - Queries + i;
                for (int h = 0; h < QHeads; h++)
                {
                    int kvh = h / group;
                    var visible = Enumerable.Range(0, Seq).Where(j => j <= at && (window <= 0 || at - j < window)).ToArray();
                    var scores = visible.Select(j =>
                    {
                        double d = 0;
                        for (int c = 0; c < Hd; c++)
                        {
                            d += (double)q[(b * Queries + i) * qDim + h * Hd + c] * k[(b * Seq + j) * kvDim + kvh * Hd + c];
                        }
                        d *= scale;
                        return cap > 0 ? cap * Math.Tanh(d / cap) : d;
                    }).ToArray();
                    double max = scores.Max(), z = scores.Sum(x => Math.Exp(x - max));
                    for (int c = 0; c < Hd; c++)
                    {
                        double acc = 0;
                        for (int n = 0; n < visible.Length; n++)
                        {
                            acc += Math.Exp(scores[n] - max) / z * v[(b * Seq + visible[n]) * kvDim + kvh * Hd + c];
                        }
                        o[(b * Queries + i) * qDim + h * Hd + c] = acc;
                    }
                }
            }
        }
        return o;
    }

    private static float[] Run(IBackend be, float[] q, float[] k, float[] v, AttentionShape s, int qRows)
    {
        using var tape = new Tape(be) { Recording = false };
        Var Leaf(float[] x, int rows)
        {
            var t = be.Alloc(rows, x.Length / rows);
            be.Upload(t, x);
            return tape.Leaf(t, false);
        }
        var o = Ops.Attention(tape, Leaf(q, qRows), Leaf(k, Batch * Seq), Leaf(v, Batch * Seq), s);
        return o.Value.ToArray();
    }

    [Theory]
    [InlineData(0, 0f)]
    [InlineData(5, 0f)]
    [InlineData(3, 2.5f)]
    public void Matches_A_Double_Precision_Reference(int window, float cap)
    {
        var r = new Random(window + 1);
        var q = Draw(Batch * Queries * QHeads * Hd, r);
        var k = Draw(Batch * Seq * KvHeads * Hd, r);
        var v = Draw(Batch * Seq * KvHeads * Hd, r);
        var want = Reference(q, k, v, 0.4f, cap, window);
        var shape = new AttentionShape(Batch, Seq, QHeads, KvHeads, Hd, 0.4f, cap, true, window) { Queries = Queries };
        using var cpu = new CpuBackend(threads: 2);
        var backends = new List<IBackend> { cpu };
        using var gpu = CudaBackend.TryCreate(out _);
        if (gpu is not null)
        {
            backends.Add(gpu);
        }
        output.WriteLine($"compared on {string.Join(", ", backends.Select(b => b.Describe()))}");
        foreach (var be in backends)
        {
            var got = Run(be, q, k, v, shape, Batch * Queries);
            for (int i = 0; i < want.Length; i++)
            {
                Assert.True(Math.Abs(got[i] - want[i]) < 2e-5, $"{be.Describe()} [{i}]: {got[i]} against {want[i]}");
            }
        }
    }

    [Fact]
    public void Equals_The_Square_Attentions_Last_Rows()
    {
        var r = new Random(9);
        int qDim = QHeads * Hd;
        var qAll = Draw(Batch * Seq * qDim, r);
        var k = Draw(Batch * Seq * KvHeads * Hd, r);
        var v = Draw(Batch * Seq * KvHeads * Hd, r);
        var qLast = new float[Batch * Queries * qDim];
        for (int b = 0; b < Batch; b++)
        {
            Array.Copy(qAll, (b * Seq + Seq - Queries) * qDim, qLast, b * Queries * qDim, Queries * qDim);
        }
        using var cpu = new CpuBackend(threads: 2);
        var square = Run(cpu, qAll, k, v, new AttentionShape(Batch, Seq, QHeads, KvHeads, Hd, 0.4f, 0f, true, 6), Batch * Seq);
        var rect = Run(cpu, qLast, k, v, new AttentionShape(Batch, Seq, QHeads, KvHeads, Hd, 0.4f, 0f, true, 6) { Queries = Queries }, Batch * Queries);
        for (int b = 0; b < Batch; b++)
        {
            for (int i = 0; i < Queries * qDim; i++)
            {
                Assert.Equal(square[(b * Seq + Seq - Queries) * qDim + i], rect[b * Queries * qDim + i], 6);
            }
        }
    }
}
