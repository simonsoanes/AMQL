using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;

namespace Amql.Tests;

[Collection("gpu")]
public sealed class NomicGpuTests
{
    [Fact]
    public async Task Nomic_runs_while_decode_holds_the_device_and_serialises_other_encoders()
    {
        if (Environment.GetEnvironmentVariable("AMQL_TEST_NOMIC_MODEL") is not { Length: > 0 } path) return;
        using var first = ModelHost.Load("one", path);
        using var second = ModelHost.Load("two", path);
        Assert.True(first.IndependentEmbedding);
        Assert.True(second.IndependentEmbedding);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        await ModelHost.DeviceGate.WaitAsync(timeout.Token);
        try
        {
            await first.EnterAsync(timeout.Token);
            try
            {
                var encoder = first.Embedder!;
                var vector = encoder.Embed(encoder.Encode("search_query: how do tides work?"));
                Assert.InRange(vector.Sum(v => v * v), 0.999f, 1.001f);
                using var cancel = new CancellationTokenSource();
                var waiting = second.EnterAsync(cancel.Token);
                Assert.False(waiting.IsCompleted);
                cancel.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiting);
            }
            finally { first.Exit(); }
            first.Dispose();
            await second.EnterAsync(timeout.Token);
            second.Exit();
        }
        finally { ModelHost.DeviceGate.Release(); }
    }

    [Fact]
    public void Half_graph_preserves_embeddings_across_input_and_scratch_changes()
    {
        if (Environment.GetEnvironmentVariable("AMQL_TEST_NOMIC_MODEL") is not { Length: > 0 } path) return;
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        string? half = Environment.GetEnvironmentVariable("AMQL_NOMIC_FP16");
        string? graphs = Environment.GetEnvironmentVariable("AMQL_NOMIC_GRAPHS");
        NomicBertEncoder Load(string mode)
        {
            Environment.SetEnvironmentVariable("AMQL_NOMIC_FP16", mode);
            Environment.SetEnvironmentVariable("AMQL_NOMIC_GRAPHS", mode);
            return NomicBertEncoder.Load(container, store);
        }
        try
        {
            var reference = Load("0");
            var fast = Load("1");
            Assert.True(fast.UsingFp16);
            long captures = GpuEngine.CapturesBegun;
            var random = new Random(123);
            // The third visit captures. Change every input, grow scratch, then
            // revisit the original length to catch stale graph pointers.
            foreach (int length in new[] { 13, 13, 13, 13, 32, 13, 257, 13, 13, 13, 13 })
            {
                var ids = Enumerable.Range(0, length).Select(_ => random.Next(fast.VocabSize)).ToArray();
                var a = Pool(reference.Forward(ids));
                var b = Pool(fast.Forward(ids));
                Assert.True(fast.UsingFp16);
                double cosine = a.Zip(b, (x, y) => x * y).Sum()
                    / Math.Sqrt(a.Sum(x => x * x) * b.Sum(y => y * y));
                Assert.True(cosine > 0.9999, $"Length {length}, cosine {cosine}");
            }
            Assert.True(GpuEngine.CapturesBegun >= captures + 2);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_NOMIC_FP16", half);
            Environment.SetEnvironmentVariable("AMQL_NOMIC_GRAPHS", graphs);
        }
    }

    private static double[] Pool(Tensor2D hidden)
    {
        var sum = new double[hidden.Cols];
        for (int i = 0; i < hidden.Rows; i++)
        {
            var row = hidden.Row(i);
            for (int j = 0; j < row.Length; j++) sum[j] += row[j];
        }
        return sum;
    }
}
