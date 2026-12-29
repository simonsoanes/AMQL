using Amql.Train;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The loop adapter kernels (src/Amql.Train/Backend/IBackend.Loop.cs, native/amql_cuda/amql_train.cu) against their
/// host twins (CpuBackend.Loop.cs: LoopTeacherRow.From and LoopLoss.Row, the code phase A checked against torch and
/// central differences). Without a CUDA device the tests pass vacuously, as the other CUDA comparisons do;
/// AMQL_REQUIRE_GPU=1 fails instead. Tiny shapes: well under 1 GB, seconds.
/// </summary>
public sealed class LoopKernelTests
{
    private static CudaBackend? Gpu()
    {
        var gpu = CudaBackend.TryCreate(out var why);
        if (gpu is null && Environment.GetEnvironmentVariable("AMQL_REQUIRE_GPU") == "1")
        {
            Assert.Fail($"AMQL_REQUIRE_GPU=1 but no CUDA backend: {why}");
        }
        return gpu;
    }

    private static Tensor Up(IBackend b, int rows, int cols, float[] values)
    {
        var t = b.Alloc(rows, cols);
        b.Upload(t, values);
        return t;
    }

    private static float[] Random(Random rng, int n, float scale) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();

    private static void Close(string what, float[] expected, float[] actual, double rel, double abs)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double tol = abs + rel * Math.Abs(expected[i]);
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol, $"{what}[{i}]: host {expected[i]:G9}, device {actual[i]:G9}");
        }
    }

    [Fact]
    public void The_Row_Broadcast_And_Its_Column_Sums_Are_The_Hosts()
    {
        using var gpu = Gpu();
        if (gpu is null)
        {
            return;
        }
        var cpu = new CpuBackend();
        var rng = new Random(3);
        int rows = 37, cols = 300;
        var x = Random(rng, rows * cols, 2);
        var dy = Random(rng, rows * cols, 1);
        var w = Random(rng, cols, 1.5f);
        var y0 = Random(rng, rows * cols, 1);
        var o0 = Random(rng, cols, 1);
        float[] Run(IBackend b, bool accumulate, out float[] dot)
        {
            using var tx = Up(b, rows, cols, x);
            using var tw = Up(b, 1, cols, w);
            using var ty = Up(b, rows, cols, y0);
            using var td = Up(b, rows, cols, dy);
            using var to = Up(b, 1, cols, o0);
            b.MulRowBroadcast(tx, tw, ty, accumulate);
            b.ColumnDot(td, tx, to, accumulate);
            dot = to.ToArray();
            return ty.ToArray();
        }
        foreach (bool accumulate in new[] { false, true })
        {
            var host = Run(cpu, accumulate, out var hostDot);
            var device = Run(gpu, accumulate, out var deviceDot);
            Assert.Equal(host, device);                      // one float product (and add) each: bit for bit
            Close($"column dot (accumulate {accumulate})", hostDot, deviceDot, 1e-6, 1e-6);
        }
    }

    /// <summary>Logits with ties (repeated values, so the lower index must win), very negative entries, and a top-k
    /// that is not a power of two; the ids must be the host's exactly, in its order.</summary>
    [Theory]
    [InlineData(1, 5000, 1)]
    [InlineData(6, 5000, 37)]
    [InlineData(3, 20000, 128)]
    [InlineData(2, 3000, 1024)]
    public void The_Teacher_Rows_Are_The_Hosts(int rows, int vocab, int k)
    {
        using var gpu = Gpu();
        if (gpu is null)
        {
            return;
        }
        var cpu = new CpuBackend();
        var rng = new Random(rows * 31 + k);
        var z = new float[rows * vocab];
        for (int i = 0; i < z.Length; i++)
        {
            // Values on a coarse grid make many ties among the top tokens.
            z[i] = MathF.Round((float)(rng.NextDouble() * 12 - 6) * 4) / 4;
            if (rng.Next(50) == 0)
            {
                z[i] = -1e30f;
            }
        }
        var targets = Enumerable.Range(0, rows).Select(r => r % 3 == 2 ? -1 : rng.Next(vocab)).ToArray();
        int[] stops = [0, 5, vocab - 1];
        (float[] Ids, float[] Logp, float[] Stop, float[] Nll) Run(IBackend b)
        {
            using var logits = Up(b, rows, vocab, z);
            using var t = b.Indices(targets);
            using var s = b.Indices(stops);
            using var ids = b.Alloc(rows, k);
            using var logp = b.Alloc(rows, k);
            using var stop = b.Alloc(rows, 1);
            using var nll = b.Alloc(rows, 1);
            b.LoopTeachers(logits, t, s, k, ids, logp, stop, nll);
            return (ids.ToArray(), logp.ToArray(), stop.ToArray(), nll.ToArray());
        }
        var host = Run(cpu);
        var device = Run(gpu);
        Assert.Equal(host.Ids, device.Ids);
        Close("top log-probabilities", host.Logp, device.Logp, 1e-6, 1e-6);
        Close("stop chance", host.Stop, device.Stop, 1e-5, 1e-9);
        Close("target loss", host.Nll, device.Nll, 1e-6, 1e-6);
    }

    /// <summary>Rows with and without a target, with and without a teacher, with and without the hazard, the bucket
    /// live and floored: the loss parts and the gradient are the host's.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void The_Loss_Rows_And_Their_Gradient_Are_The_Hosts(bool softTeacher)
    {
        using var gpu = Gpu();
        if (gpu is null)
        {
            return;
        }
        var cpu = new CpuBackend();
        var rng = new Random(softTeacher ? 11 : 12);
        int rows = 8, vocab = 4000, k = 64;
        var z = Random(rng, rows * vocab, softTeacher ? 3 : 9);
        // The teachers: the top k of other logits, so the student's mass on them differs.
        var teacherZ = Random(rng, rows * vocab, softTeacher ? 2 : 12);
        var teachers = Enumerable.Range(0, rows)
            .Select(r => LoopTeacherRow.From(teacherZ.AsSpan(r * vocab, vocab), rng.Next(vocab), k, [1, 2, 3])).ToArray();
        var targets = Enumerable.Range(0, rows).Select(r => r == 3 ? -1 : rng.Next(vocab)).ToArray();
        var top = teachers.SelectMany(t => t.Top).ToArray();
        var topLogp = teachers.SelectMany(t => t.TopLogp).ToArray();
        var stopProb = teachers.Select(t => (float)t.StopProb).ToArray();
        var scales = new float[rows * 5];
        for (int r = 0; r < rows; r++)
        {
            scales[r * 5] = 0.1f + 0.05f * r;
            scales[r * 5 + 1] = 0.2f / rows;
            scales[r * 5 + 2] = 0.15f / rows;
            scales[r * 5 + 3] = r == 5 ? 0f : 1f;     // row 5 has no teacher
            scales[r * 5 + 4] = r % 2 == 0 ? 1f : 0f; // the hazard on even rows
        }
        int[] stops = [1, 2, 3];
        foreach (bool grad in new[] { false, true })
        {
            (float[] Parts, float[] Grad) Run(IBackend b)
            {
                using var logits = Up(b, rows, vocab, z);
                using var t = b.Indices(targets);
                using var ids = b.Indices(top);
                using var lp = Up(b, rows, k, topLogp);
                using var sp = Up(b, rows, 1, stopProb);
                using var s = b.Indices(stops);
                using var sc = Up(b, rows, 5, scales);
                using var parts = b.Alloc(rows, 3);
                b.LoopLossRows(logits, t, ids, lp, sp, s, sc, parts, k, grad);
                return (parts.ToArray(), logits.ToArray());
            }
            var host = Run(cpu);
            var device = Run(gpu);
            Close($"loss parts (grad {grad})", host.Parts, device.Parts, 1e-5, 1e-7);
            if (grad)
            {
                double scale = host.Grad.Max(v => Math.Abs((double)v));
                Close("gradient", host.Grad, device.Grad, 1e-4, 1e-6 * scale);
            }
            else
            {
                Assert.Equal(z, device.Grad);     // without a gradient the logits are left alone
            }
        }
    }
}
