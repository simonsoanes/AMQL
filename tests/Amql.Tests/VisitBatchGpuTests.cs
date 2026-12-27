using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Batched steps and marks on the device engine's visit path (GpuEngine.VisitBatch.cs),
/// on the tiny looped fixture: every row of a batch against the same sequence
/// stepped alone, to the bit. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class VisitBatchGpuTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public VisitBatchGpuTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    private static readonly ArchMapper.EncodeOptions NoVision = new() { IncludeVision = false, IncludeMtp = false };

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    private static int[] Tokens(int[] ids, int count, int from) => Enumerable.Range(0, count).Select(i => ids[(from + i * 7) % ids.Length]).ToArray();

    /// <summary>
    /// Four sequences with prompts of 3, 21, 130 and 600 tokens (the window is 4, so rings
    /// wrap; the longest grows its slots) step together for 24 tokens: one joins after 5
    /// steps, one leaves after 12, the batch's order changes, and each row equals the same
    /// sequence stepped alone, bit for bit. Then the same with graphs off (each sequence's
    /// step run in turn). In f32 and FP16 rows.
    /// </summary>
    [Theory]
    [InlineData("f32", true)]
    [InlineData("fp16", true)]
    [InlineData("f32", false)]
    public void A_Batch_Row_Is_The_Lone_Step(string format, bool graphs)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "inkling2_loop"), containerDir, "looped", NoVision);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.True(plan.RunsByVisit);
        GpuEngine.RequestedKvFormat = format;
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        Assert.Null(gpu.BatchRefusal);
        gpu.ExactPrefill = true;
        gpu.UseGraphs = graphs;
        var (ids, _) = ArchZooTests.Golden("inkling2_loop");
        int[] lengths = [3, 21, 130, 600];
        const int Steps = 24;
        var prompts = lengths.Select((n, i) => Tokens(ids, n, i)).ToArray();
        var feeds = lengths.Select((_, i) => Tokens(ids, Steps, 11 + 3 * i)).ToArray();

        // Alone: each sequence read and stepped by itself.
        var alone = new float[lengths.Length][][];
        for (int i = 0; i < lengths.Length; i++)
        {
            var seq = gpu.NewSequence();
            gpu.Prefill(seq, prompts[i]);
            alone[i] = feeds[i].Select(t => gpu.Step([seq], [t])[0]).ToArray();
            gpu.Release(seq);
        }

        // Together: sequence 1 joins at step 5, sequence 2 leaves after step 12; the order turns each step.
        var seqs = lengths.Select(_ => gpu.NewSequence()).ToArray();
        try
        {
            for (int i = 0; i < seqs.Length; i++)
            {
                gpu.Prefill(seqs[i], prompts[i]);
            }
            var fed = new int[seqs.Length];
            long together = gpu.VisitBatchesTogether, inTurn = gpu.VisitBatchesInTurn;
            int batches = 0;
            for (int step = 0; fed.Any(f => f < Steps); step++)
            {
                var rows = Enumerable.Range(0, seqs.Length)
                    .Where(i => fed[i] < Steps && (i != 1 || step >= 5) && (i != 2 || step < 12 || fed.Where((_, j) => j != 2).All(f => f == Steps)))
                    .OrderBy(i => (i + step) % seqs.Length).ToArray();
                var logits = gpu.Step(rows.Select(i => seqs[i]).ToArray(), rows.Select(i => feeds[i][fed[i]]).ToArray());
                batches += rows.Length > 1 ? 1 : 0;
                for (int r = 0; r < rows.Length; r++)
                {
                    int i = rows[r];
                    Assert.True(logits[r].SequenceEqual(alone[i][fed[i]]),
                        $"{format}, graphs {graphs}: sequence {i} (prompt {lengths[i]}), step {fed[i]}, row {r} of {rows.Length} differs from its lone step");
                    fed[i]++;
                }
            }
            Assert.True(batches > 10);
            Assert.Equal(batches, graphs ? gpu.VisitBatchesTogether - together : gpu.VisitBatchesInTurn - inTurn);
            for (int i = 0; i < seqs.Length; i++)
            {
                Assert.Equal(lengths[i] + Steps, seqs[i].Position);
            }
            _output.WriteLine($"{format}, graphs {graphs}: {batches} batch steps, every row equal to its lone step");
        }
        finally
        {
            foreach (var seq in seqs)
            {
                gpu.Release(seq);
            }
        }
    }

    /// <summary>
    /// Marks on the visit path: a sequence marked after 40 tokens and again (the first kept)
    /// after 700, read 600 tokens further (past the windowed rings' spare rows) and rewound to
    /// each mark, steps as a sequence that only read up to there; a reset forgets both.
    /// </summary>
    [Fact]
    public void A_Rewound_Sequence_Steps_As_One_Read_To_Its_Mark()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "inkling2_loop"), containerDir, "looped", NoVision);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        GpuEngine.RequestedKvFormat = "f32";
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        gpu.ExactPrefill = true;
        var (ids, _) = ArchZooTests.Golden("inkling2_loop");
        var tokens = Tokens(ids, 1300, 0);
        var next = Tokens(ids, 12, 5);

        float[][] After(int read)
        {
            var fresh = gpu.NewSequence();
            // Token by token, as the marked sequence below reads them: a chunk's rows differ from a step's in summation order.
            foreach (int t in tokens.AsSpan(0, read))
            {
                gpu.Step([fresh], [t]);
            }
            var rows = next.Select(t => gpu.Step([fresh], [t])[0]).ToArray();
            gpu.Release(fresh);
            return rows;
        }
        var at40 = After(40);
        var at700 = After(700);

        var seq = gpu.NewSequence();
        try
        {
            void Read(int from, int to)
            {
                foreach (int t in tokens.AsSpan(from, to - from))
                {
                    gpu.Step([seq], [t]);
                }
            }
            Read(0, 40);
            gpu.Mark(seq);
            Read(40, 700);
            gpu.Mark(seq, keepEarlier: true);
            Assert.Equal((700, 40), (seq.MarkedAt, seq.EarlierMarkedAt));
            Read(700, 1300);
            gpu.Rewind(seq);
            Assert.Equal(700, seq.Position);
            for (int i = 0; i < next.Length; i++)
            {
                Assert.True(gpu.Step([seq], [next[i]])[0].SequenceEqual(at700[i]), $"after the rewind to 700, step {i}");
            }
            gpu.Rewind(seq);   // again, from just past it
            Assert.True(gpu.Step([seq], [next[0]])[0].SequenceEqual(at700[0]), "after a second rewind to 700");
            gpu.Rewind(seq, earlier: true);
            Assert.Equal((40, 40, -1), (seq.Position, seq.MarkedAt, seq.EarlierMarkedAt));
            for (int i = 0; i < next.Length; i++)
            {
                Assert.True(gpu.Step([seq], [next[i]])[0].SequenceEqual(at40[i]), $"after the rewind to 40, step {i}");
            }
            gpu.Reset(seq);
            Assert.Equal(-1, seq.MarkedAt);
            Assert.Throws<InvalidOperationException>(() => gpu.Rewind(seq));
        }
        finally
        {
            gpu.Release(seq);
        }
    }
}
