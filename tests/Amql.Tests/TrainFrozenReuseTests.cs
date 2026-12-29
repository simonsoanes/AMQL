using Amql.Inference;
using Amql.Train;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The reuse of frozen lower layers (<c>TrainableModel.Frozen.cs</c>): when the lowest weights a run trains are in
/// layer k, the layers below are run without a tape and their output is kept per batch of token ids. A run over a
/// loaded model has it on by default. Here the same steps are taken with the reuse off, on, and on with no room to
/// keep anything, over the architectures of <c>fixtures/arch-zoo</c>: losses and gradients must agree.
/// </summary>
public class TrainFrozenReuseTests
{
    private readonly ITestOutputHelper _output;

    public TrainFrozenReuseTests(ITestOutputHelper output) => _output = output;

    public static TheoryData<string> Families() => new()
    {
        "llama", "qwen3", "qwen3_5-gdn", "gemma3_text",
        "mixtral", "olmoe", "qwen2_moe", "qwen3_moe", "gemma4-moe",
        "qwen4_exp-tiny", "qwen4_exp-nvfp4-tiny", "inkling2_loop",
    };

    private static TokenBatch Batch(int[] ids, int seqs, int seq, int shift)
    {
        var input = new int[seqs * seq];
        var targets = new int[seqs * seq];
        for (int b = 0; b < seqs; b++)
        {
            for (int t = 0; t < seq; t++)
            {
                int k = (t + b * 5 + shift) % ids.Length;
                input[b * seq + t] = ids[k];
                targets[b * seq + t] = ids[(k + 1) % ids.Length];
            }
        }
        targets[1] = -1;
        return new TokenBatch { Ids = input, Targets = targets, Batch = seqs, Seq = seq };
    }

    // The sequences of a batch in another order, or some of them alone: a batch of another shape, or the same
    // sequences at other places in it, which the reuse reads afresh (on the device their rounding can differ).
    private static TokenBatch Rows(TokenBatch batch, params int[] rows) => Rows(rows.Select(r => (batch, r)).ToArray());

    // Sequences of several batches together (of one padded length).
    private static TokenBatch Rows(params (TokenBatch Batch, int Row)[] rows) => new()
    {
        Batch = rows.Length, Seq = rows[0].Batch.Seq,
        Ids = rows.SelectMany(r => r.Batch.Ids.Skip(r.Row * r.Batch.Seq).Take(r.Batch.Seq)).ToArray(),
        Targets = rows.SelectMany(r => r.Batch.Targets.Skip(r.Row * r.Batch.Seq).Take(r.Batch.Seq)).ToArray(),
    };

    // The weights of the top layer alone: every key the whole model trains that names the layer's index.
    private static TrainSelection TopLayer(TrainArchTests.Fixture f, out int trained)
    {
        int top = f.Plan.Layers.Count - 1;
        var selection = TrainSelection.From([$@"_stack/{top}\."], []);
        using var probe = new TrainableModel(f.Plan, f.Store, new CpuBackend(2), selection, 64);
        trained = probe.Parameters.Trainable.Count();
        return selection;
    }

    internal void CompareOn(string family, Func<IBackend> backend, string device, double tolerance)
    {
        using var f = new TrainArchTests.Fixture(family);
        var selection = TopLayer(f, out int trained);
        Assert.True(trained > 0, $"{family}: the pattern selected no weight of the top layer");
        var (ids, _) = ArchZooTests.Golden(family);
        TokenBatch first = Batch(ids, 2, 6, 0), second = Batch(ids, 2, 6, 3);
        // Repeats; the first batch's sequences swapped and alone; and a batch of two kept sequences, each at its
        // place, but from two reads (with routed experts its rows can round otherwise beside each other).
        var batches = new[] { first, second, Batch(ids, 2, 6, 0), Batch(ids, 3, 5, 1), second, Rows(first, 1, 0), Rows(first, 1), Rows((first, 0), (second, 1)) };

        IBackend bOff = backend(), bOn = backend(), bMiss = backend(), bAgain = backend();
        try
        {
            using var off = new TrainableModel(f.Plan, f.Store, bOff, selection, 64);
            using var on = new TrainableModel(f.Plan, f.Store, bOn, selection, 64, frozenCacheBytes: 64L << 20);
            using var miss = new TrainableModel(f.Plan, f.Store, bMiss, selection, 64, frozenCacheBytes: 1);
            // A second model without the reuse: how far two runs of the same step differ on this backend anyway (on
            // the device, sums over experts and rows are not taken in a fixed order).
            using var again = new TrainableModel(f.Plan, f.Store, bAgain, selection, 64);
            Assert.Equal(0, off.FrozenLayers);
            Assert.Equal(on.FrozenLayers, miss.FrozenLayers);
            double worstLoss = 0, worstGrad = 0, noise = 0;
            foreach (bool backward in new[] { true, false })
            {
                foreach (var batch in batches)
                {
                    float w = 1f / batch.TargetCount;
                    var losses = new List<double>();
                    foreach (var model in new[] { off, on, miss, again })
                    {
                        model.Parameters.ZeroGrads();
                        losses.Add(model.Step(batch, w, backward));
                    }
                    losses.RemoveAt(3);
                    foreach (double loss in losses.Skip(1))
                    {
                        worstLoss = Math.Max(worstLoss, Math.Abs(loss - losses[0]));
                        Assert.True(Math.Abs(loss - losses[0]) <= tolerance * Math.Max(1, Math.Abs(losses[0])),
                            $"{family} on {device}: loss {losses[0]:R} without the reuse, {losses[1]:R} with it, {losses[2]:R} with nothing kept");
                    }
                    if (!backward)
                    {
                        continue;
                    }
                    // Against the largest gradient of the step: a weight whose own gradient is next to nothing (a
                    // sum that cancels) is not held to a fraction of itself.
                    double scale = Math.Max(1e-12, off.Parameters.Trainable.Max(p => p.Grad!.ToArray().Max(v => Math.Abs((double)v))));
                    foreach (var p in off.Parameters.Trainable)
                    {
                        var a = p.Grad!.ToArray();
                        var same = again.Parameters.Find(p.Key)!.Grad!.ToArray();
                        for (int i = 0; i < a.Length; i++)
                        {
                            noise = Math.Max(noise, Math.Abs(a[i] - same[i]) / scale);
                        }
                        foreach (var other in new[] { on, miss })
                        {
                            var q = other.Parameters.Find(p.Key)!;
                            Assert.True(q.Trainable, $"{family}: {p.Key} is not trained with the reuse");
                            var b = q.Grad!.ToArray();
                            for (int i = 0; i < a.Length; i++)
                            {
                                double d = Math.Abs(a[i] - b[i]) / scale;
                                worstGrad = Math.Max(worstGrad, d);
                                Assert.True(d <= tolerance, $"{family} on {device}: gradient {p.Key}[{i}] is {a[i]:G9} without the reuse and {b[i]:G9} with it");
                            }
                        }
                    }
                }
            }
            Assert.Equal(off.Parameters.Trainable.Count(), on.Parameters.Trainable.Count());
            Assert.Equal(0, miss.FrozenHits);
            if (on.FrozenLayers > 0)
            {
                // A batch is put together only when it is a read again. First pass: the two repeats (4); the mixed
                // batch is read and kept, replacing what the first and second batches kept at those places. Second
                // pass: those two are read again (and the mixed one, after them), the rest are reads again
                // (2+3+2, the swapped pair 2, the one alone 1).
                Assert.True(on.FrozenHits == 4 + 10, $"{family}: {on.FrozenHits} sequences were found kept, where 14 were used again as read");
            }
            _output.WriteLine($"{family} on {device}: {on.FrozenLayers} of {f.Plan.Layers.Count} layers frozen below the trained ones, {trained} weights trained, " +
                              $"{on.FrozenHits} sequences reused; worst difference: loss {worstLoss:G3}, gradient {worstGrad:G3} of the step's largest " +
                              $"({noise:G3} between two models without the reuse)");
        }
        finally
        {
            (bOff as IDisposable)?.Dispose();
            (bOn as IDisposable)?.Dispose();
            (bMiss as IDisposable)?.Dispose();
            (bAgain as IDisposable)?.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void The_top_layer_trains_the_same_with_and_without_the_reuse_on_the_cpu(string family) =>
        CompareOn(family, () => new CpuBackend(2), "cpu", 1e-6);

    /// <summary>The reuse is in use where it should be: a plain stack with only its top layer trained.</summary>
    [Fact]
    public void A_plain_stack_reuses_every_layer_below_the_trained_one()
    {
        using var f = new TrainArchTests.Fixture("llama");
        var selection = TopLayer(f, out _);
        using var on = new TrainableModel(f.Plan, f.Store, new CpuBackend(2), selection, 64, frozenCacheBytes: 64L << 20);
        Assert.Equal(f.Plan.Layers.Count - 1, on.FrozenLayers);
        // With the embedding trained too, nothing below a trained weight is frozen.
        using var all = new TrainableModel(f.Plan, f.Store, new CpuBackend(2), new TrainSelection(), 64, frozenCacheBytes: 64L << 20);
        Assert.Equal(0, all.FrozenLayers);
    }
}

/// <summary>The same on the device, where a run over a loaded model trains.</summary>
[Collection("gpu")]
public class TrainFrozenReuseGpuTests
{
    private readonly ITestOutputHelper _output;

    public TrainFrozenReuseGpuTests(ITestOutputHelper output) => _output = output;

    [Theory]
    [MemberData(nameof(TrainFrozenReuseTests.Families), MemberType = typeof(TrainFrozenReuseTests))]
    public void The_top_layer_trains_the_same_with_and_without_the_reuse_on_cuda(string family)
    {
        var first = CudaBackend.TryCreate(out _);
        if (first is null)
        {
            return;
        }
        first.Dispose();
        new TrainFrozenReuseTests(_output).CompareOn(family, () => CudaBackend.TryCreate(out _)!, "cuda", 2e-5);
    }
}
