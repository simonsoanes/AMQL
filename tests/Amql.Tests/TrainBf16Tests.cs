using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

public partial class TrainAutogradTests
{
    private static CudaBackend? PrecisionGpu()
    {
        var gpu = Gpu();
        if (gpu is null) return null;
        if (GpuRuntime.Selected is { Vendor: GpuVendor.Amd })
        {
            gpu.Dispose();
            return null;
        }
        gpu.CapBytes = 512L << 20;
        gpu.Tf32 = false;
        return gpu;
    }

    [Fact]
    public void Bf16_Products_Round_Both_Inputs_And_Accumulate_In_Float()
    {
        using var gpu = PrecisionGpu();
        if (gpu is null) return;
        gpu.Bf16 = true;
        using var a = gpu.Alloc(1, 5);
        using var b = gpu.Alloc(1, 5);
        using var c = gpu.Alloc(1, 3);
        gpu.Upload(a, [0, 1.003f, 1.005f, 0, 0]);
        gpu.Upload(b, [0, 0, 1.005f, 1.003f, 0]);
        gpu.Upload(c, [7, 0.0001f, 9]);
        for (int i = 0; i < 3; i++)
            gpu.Gemm(false, true, 1, 1, 2, 1, a, 1, 2, b, 2, 2, 1, c, 1, 3);
        // Exact binary products. The seed is smaller than a BF16 ulp on every addition.
        float expected = 0.0001f;
        for (int i = 0; i < 3; i++) expected += 2 * (1 + 1f / 128);
        Assert.Equal(new[] { 7f, expected, 9f }, c.ToArray());
    }

    [Fact]
    public void Bf16_Forward_And_Each_Input_Gradient_Against_F32()
    {
        using var gpu = PrecisionGpu();
        if (gpu is null) return;
        gpu.Bf16 = true;
        // Exercise both workspace bounds (sequence longer and shorter than a
        // head) and repeated expert rows with overlapping weight gradients.
        var longAttention = new Case("long-attention", [(34, 32), (34, 16), (34, 16)], (t, v) =>
            Ops.Attention(t, v[0], v[1], v[2], new AttentionShape(2, 17, 4, 2, 8, 0.35f, 0, true, 0)));
        var experts = new Case("expert-replay", [(6, 8), (12, 8)], (t, v) =>
            Ops.Recompute(t, v[0], (inner, x) =>
            {
                var rows = inner.Own(inner.Backend.Indices([1, 4, 1]));
                var picked = Ops.Rows(inner, x, rows);
                var a = Ops.LinearSlice(inner, picked, v[1], 4, 4);
                var b = Ops.LinearSlice(inner, picked, v[1], 4, 4);
                return Ops.ScatterRows(inner, [(Ops.Add(inner, a, b), rows)], 6, 4);
            }));
        foreach (var c in Cases().Append(longAttention).Append(experts))
        {
            var inputs = Inputs(c, 23);
            var reference = Run(Cpu, c, inputs, null, true);
            var mixed = Run(gpu, c, inputs, null, true);
            // A BF16 rounding costs up to 1/256. Allow several roundings for
            // chained products and softmax backward. Compare to the tensor peak
            // because individual dot products can cancel to zero.
            void Compare(string what, float[] a, float[] b)
            {
                double peak = a.Max(x => Math.Abs((double)x));
                double error = a.Zip(b, (x, y) => Math.Abs((double)x - y)).Max();
                Assert.True(error <= 0.025 * peak + 2e-6, $"{c.Name} {what}: error {error}, peak {peak}");
            }
            Compare("output", reference.Output, mixed.Output);
            for (int i = 0; i < inputs.Length; i++)
                Compare($"gradient {i}", reference.Grads![i], mixed.Grads![i]);
            Assert.Equal(0L, gpu.AllocatedBytes);
        }
    }

    [Fact]
    public void Bf16_Storage_Views_And_Range()
    {
        using var gpu = PrecisionGpu();
        if (gpu is null) return;
        gpu.Bf16 = true;
        using (var tape = new Tape(gpu))
        {
            var x = tape.Leaf(gpu.Alloc(1, 4096));
            var data = new float[4096];
            float[] probes = [1 + 1f / 256, 1 + 3f / 256, float.MaxValue, float.Epsilon, float.NaN, -1e30f];
            probes.CopyTo(data, 0);
            gpu.Upload(x.Value, data);
            var y = Ops.Scale(tape, x, 1);
            Assert.Equal(4096L * (4 + 2), gpu.AllocatedBytes);
            var view = Ops.Reshape(tape, y, 64, 64);
            var values = view.Value.ToArray();
            Assert.Equal(1f, values[0]);
            Assert.Equal(1 + 2f / 128, values[1]);
            Assert.Equal(float.PositiveInfinity, values[2]);
            Assert.Equal(0, values[3]);
            Assert.True(float.IsNaN(values[4]));
            Assert.True(float.IsFinite(values[5]) && values[5] < -9e29f);
            var z = Ops.Scale(tape, view, 2);
            Assert.Equal(values, view.Value.ToArray());
            tape.Backward(z);
            Assert.All(x.Grad!.ToArray(), g => Assert.Equal(2, g));
        }
        Assert.Equal(0L, gpu.AllocatedBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Bf16_Hybrid_Loss_And_Weight_Gradients(bool recompute)
    {
        using var gpu = PrecisionGpu();
        if (gpu is null) return;
        gpu.Bf16 = true;
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(TrainModelTests.WriteHybrid(dir.Path));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var reference = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), 16);
        using var model = new TrainableModel(plan, store, gpu, new TrainSelection(), 16) { RecomputeLayers = recompute };
        var batch = new TokenBatch { Batch = 1, Seq = 8, Ids = [1, 2, 3, 4, 5, 6, 7, 8], Targets = [-1, 3, 4, 5, 6, 7, 8, 9] };
        float w = 1f / batch.TargetCount;
        reference.Parameters.ZeroGrads();
        model.Parameters.ZeroGrads();
        double expected = reference.Step(batch, w, true);
        double loss = model.Step(batch, w, true);
        // Multiple residual blocks amplify rounding. Budget 1% for the mean
        // loss and 8% relative L2 per tensor for the much longer backward path.
        Assert.InRange(Math.Abs(loss - expected), 0, expected * 0.01);
        foreach (var p in reference.Parameters.Trainable)
        {
            var a = p.Grad!.ToArray();
            var b = model.Parameters.Find(p.Key)!.Grad!.ToArray();
            double norm = Math.Sqrt(a.Sum(x => (double)x * x));
            double error = Math.Sqrt(a.Zip(b, (x, y) => Math.Pow(x - y, 2)).Sum());
            Assert.True(error <= 0.08 * norm + 1e-6, $"{p.Key}: error {error}, norm {norm}");
        }
    }
}
