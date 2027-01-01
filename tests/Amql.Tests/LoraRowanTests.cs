using Amql.Merge;
using Amql.Train;

namespace Amql.Tests;

/// <summary>Rowan on a LoRA's factors (LoraTrainer.Rowan.cs) is the full trainer's Rowan.</summary>
public sealed class LoraRowanTests
{
    [Theory]
    [InlineData(0.0, 0.0)]
    [InlineData(0.01, 0.0)]
    [InlineData(0.01, 0.1)]
    public void The_Step_Is_The_Trainers_Kernel(double trust, double weightDecay)
    {
        const int rows = 5, cols = 7;
        const double lr = 2e-3, clip = 0.5, b1 = 0.9, b2 = 0.95;
        var rng = new Random(3);
        float[] Random(double scale) => Enumerable.Range(0, rows * cols).Select(_ => (float)((rng.NextDouble() * 2 - 1) * scale)).ToArray();
        using var b = new CpuBackend(2);
        Tensor Up(float[] v, int r, int c)
        {
            var t = b.Alloc(r, c);
            b.Upload(t, v);
            return t;
        }

        var p = Random(0.05);
        Array.Clear(p, 0, cols);   // a row that starts at zero, as all of a LoRA's B does
        var m = new float[p.Length];
        var v = new float[rows];
        var h = LoraTrainer.RowSquares(p, rows);
        var kp = Up(p, rows, cols);
        var km = Up(m, rows, cols);
        var kv = Up(v, 1, rows);
        var kh = b.Alloc(1, rows);
        b.RowSquares(kp, kh);
        for (int step = 1; step <= 6; step++)
        {
            var g = step == 4 ? new float[p.Length] : Random(Math.Pow(10, -step));
            double c1 = 1 - Math.Pow(b1, step), c2 = 1 - Math.Pow(b2, step);
            LoraTrainer.RowanStep(p, g, m, v, h, rows, lr, clip, b1, b2, c1, c2, 1e-8, trust, weightDecay);
            b.RowanStep(kp, Up(Array.ConvertAll(g, x => (float)(x * clip)), rows, cols), km, kv, kh, (float)lr, (float)b1, (float)b2, (float)c1, (float)c2,
                1e-8f, (float)trust, (float)LoraTrainer.RowanFloor, (float)(1 - lr * weightDecay));
            Same(kp.ToArray(), p);
            Same(km.ToArray(), m);
            Same(kv.ToArray(), v);
            Same(kh.ToArray(), h);
        }
    }

    private static void Same(float[] want, float[] got)
    {
        double unit = Math.Max(want.Max(Math.Abs), 1e-30);
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(Math.Abs(want[i] - got[i]) <= 1e-6 * unit, $"[{i}] {got[i]} for {want[i]}");
        }
    }

    /// <summary>Rowan is the LoRA trainer's default (dynamic bakes take the options' default), Adam when asked for; its
    /// trust cap stays off.</summary>
    [Fact]
    public void Rowan_Is_The_Default_And_Adam_Stays_Selectable()
    {
        Assert.Equal((LoraOptimizer.Rowan, 0.0), (new LoraTrainOptions().Optimizer, new LoraTrainOptions().RowanTrust));
        Assert.Equal(LoraOptimizer.Rowan, Amql.Cli.DynamicBake.TrainOptions(new Amql.Cli.DynamicBakeSettings { ContainerDir = "c", Root = "r" }, [0], null).Optimizer);
        Assert.Null(Amql.Cli.TrainedLora.OptimizerOf(null));
        Assert.Equal(LoraOptimizer.Adam, Amql.Cli.TrainedLora.OptimizerOf("Adam"));
        Assert.Equal(LoraOptimizer.Rowan, Amql.Cli.TrainedLora.OptimizerOf("rowan"));
        Assert.ThrowsAny<Exception>(() => Amql.Cli.TrainedLora.OptimizerOf("sgd"));
    }
}
