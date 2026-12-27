using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Batched steps and marks on the device engine's visit path (GpuEngine.VisitBatch.cs,
/// GpuEngine.VisitRows.cs), on the tiny looped fixture: every row of a batch against the
/// same sequence stepped alone, to the bit, with the rows sharing their launches (the
/// B-row step GEMV), queued, and in turn. Skips without a CUDA device.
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
    /// sequence stepped alone, bit for bit. The rows share their launches (with graphs off
    /// too, run directly); with sharing off each sequence's own step is queued, or with
    /// graphs off as well run in turn. In f32 and FP16 rows.
    /// </summary>
    [Theory]
    [InlineData("f32", true, true)]
    [InlineData("fp16", true, true)]
    [InlineData("f32", false, true)]
    [InlineData("f32", true, false)]
    [InlineData("fp16", true, false)]
    [InlineData("f32", false, false)]
    public void A_Batch_Row_Is_The_Lone_Step(string format, bool graphs, bool share)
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
        Assert.Null(gpu.SharedBatchRefusal);
        gpu.ExactPrefill = true;
        gpu.UseGraphs = graphs;
        gpu.ShareBatchRows = share;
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
            long together = gpu.VisitBatchesTogether, inTurn = gpu.VisitBatchesInTurn, shared = gpu.VisitBatchesShared;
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
                        $"{format}, graphs {graphs}, share {share}: sequence {i} (prompt {lengths[i]}), step {fed[i]}, row {r} of {rows.Length} differs from its lone step");
                    fed[i]++;
                }
            }
            Assert.True(batches > 10);
            Assert.Equal(share ? batches : 0, gpu.VisitBatchesShared - shared);
            Assert.Equal(share || graphs ? batches : 0, gpu.VisitBatchesTogether - together);
            Assert.Equal(share || graphs ? 0 : batches, gpu.VisitBatchesInTurn - inTurn);
            for (int i = 0; i < seqs.Length; i++)
            {
                Assert.Equal(lengths[i] + Steps, seqs[i].Position);
            }
            _output.WriteLine($"{format}, graphs {graphs}, share {share}: {batches} batch steps, every row equal to its lone step");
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
    /// Batches of 2, 4 and 8 whose rows share their launches: sequences with prompts of 1 to
    /// 600 tokens step together for 20 tokens, the second joining after 4 steps and the last
    /// leaving after 10 (so the batch takes every size up to its largest, and the 2-, 4- and
    /// 8-row forms of the step GEMV all run), the order turning each step; each row equals the
    /// same sequence stepped alone, bit for bit. A set of sequences runs directly the first
    /// time and from its captured graph after. In f32 and FP16 rows.
    /// </summary>
    [Theory]
    [InlineData("f32", 2)]
    [InlineData("f32", 4)]
    [InlineData("f32", 8)]
    [InlineData("fp16", 2)]
    [InlineData("fp16", 4)]
    [InlineData("fp16", 8)]
    public void Rows_That_Share_Their_Launches_Are_Lone_Steps(string format, int size)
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
        GpuEngine.RequestedKvFormat = format;
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        Assert.Null(gpu.SharedBatchRefusal);
        gpu.ExactPrefill = true;
        var (ids, _) = ArchZooTests.Golden("inkling2_loop");
        int[] lengths = new[] { 3, 21, 130, 600, 1, 64, 300, 9 }[..size];
        const int Steps = 20;
        var prompts = lengths.Select((n, i) => Tokens(ids, n, i)).ToArray();
        var feeds = lengths.Select((_, i) => Tokens(ids, Steps, 11 + 3 * i)).ToArray();

        var alone = new float[size][][];
        for (int i = 0; i < size; i++)
        {
            var seq = gpu.NewSequence();
            gpu.Prefill(seq, prompts[i]);
            alone[i] = feeds[i].Select(t => gpu.Step([seq], [t])[0]).ToArray();
            gpu.Release(seq);
        }

        var seqs = lengths.Select(_ => gpu.NewSequence()).ToArray();
        try
        {
            for (int i = 0; i < size; i++)
            {
                gpu.Prefill(seqs[i], prompts[i]);
            }
            var fed = new int[size];
            long shared = gpu.VisitBatchesShared, replayed = gpu.VisitBatchesSharedReplayed, inTurn = gpu.VisitBatchesInTurn;
            int batches = 0;
            var sizes = new SortedSet<int>();
            for (int step = 0; fed.Any(f => f < Steps); step++)
            {
                var rows = Enumerable.Range(0, size)
                    .Where(i => fed[i] < Steps && (i != 1 || step >= 4) && (i != size - 1 || size < 3 || step < 10 || fed.Where((_, j) => j != i).All(f => f == Steps)))
                    .OrderBy(i => (i + step) % size).ToArray();
                var logits = gpu.Step(rows.Select(i => seqs[i]).ToArray(), rows.Select(i => feeds[i][fed[i]]).ToArray());
                if (rows.Length > 1)
                {
                    batches++;
                    sizes.Add(rows.Length);
                }
                for (int r = 0; r < rows.Length; r++)
                {
                    int i = rows[r];
                    Assert.True(logits[r].SequenceEqual(alone[i][fed[i]]),
                        $"{format}, {size} sequences: sequence {i} (prompt {lengths[i]}), step {fed[i]}, row {r} of {rows.Length} differs from its lone step");
                    fed[i]++;
                }
            }
            Assert.Contains(size, sizes);
            Assert.Equal(batches, gpu.VisitBatchesShared - shared);
            Assert.Equal(0, gpu.VisitBatchesInTurn - inTurn);
            Assert.True(gpu.VisitBatchesSharedReplayed - replayed >= batches - 2 * sizes.Count - 2,
                $"{gpu.VisitBatchesSharedReplayed - replayed} of {batches} batch steps replayed a graph");
            for (int i = 0; i < size; i++)
            {
                Assert.Equal(lengths[i] + Steps, seqs[i].Position);
            }
            _output.WriteLine($"{format}, {size} sequences: {batches} shared batch steps of {string.Join(", ", sizes)} rows " +
                              $"({gpu.VisitBatchesSharedReplayed - replayed} from a graph), every row equal to its lone step");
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
    /// On a real looped container (<c>AMQL_LOOPED_CONTAINER</c>, a container directory; skipped
    /// without it): eight sequences with prompts of 5 to 700 tokens step alone, then in shared
    /// batches of 2, 3, 4, 5 and 8, and every row equals its lone step bit for bit (the stored
    /// weight formats, the wide matrices' forms of the step GEMV and the KV format the
    /// container asks for, none of which the tiny fixture reaches). Then the time a step takes
    /// alone, queued and shared, for 2, 4 and 8 rows.
    /// </summary>
    [Fact]
    public void A_Real_Looped_Container_Batches_To_The_Bit()
    {
        string? path = Environment.GetEnvironmentVariable("AMQL_LOOPED_CONTAINER");
        if (string.IsNullOrWhiteSpace(path) || !Directory.Exists(path) || !GpuAvailable())
        {
            return;
        }
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.True(plan.RunsByVisit);
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        Assert.Null(gpu.BatchRefusal);
        Assert.Null(gpu.SharedBatchRefusal);
        int vocab = plan.Embedding!.VocabSize;
        var random = new Random(7);
        int[] Draw(int n) => Enumerable.Range(0, n).Select(_ => 1000 + random.Next(Math.Min(vocab, 60000) - 1000)).ToArray();
        int[] lengths = [5, 40, 200, 700, 17, 90, 330, 64];
        const int Steps = 20;
        var prompts = lengths.Select(Draw).ToArray();
        var feeds = lengths.Select(_ => Draw(Steps)).ToArray();

        var alone = new float[lengths.Length][][];
        for (int i = 0; i < lengths.Length; i++)
        {
            var seq = gpu.NewSequence();
            gpu.Prefill(seq, prompts[i]);
            alone[i] = feeds[i].Select(t => gpu.Step([seq], [t])[0]).ToArray();
            gpu.Release(seq);
        }
        var seqs = lengths.Select(_ => gpu.NewSequence()).ToArray();
        try
        {
            for (int i = 0; i < seqs.Length; i++)
            {
                gpu.Prefill(seqs[i], prompts[i]);
            }
            // Steps 0-3 in pairs, 4-7 in threes, 8-11 in fours, 12-15 in fives, 16-19 all eight.
            long shared = gpu.VisitBatchesShared;
            for (int t = 0; t < Steps; t++)
            {
                int size = new[] { 2, 3, 4, 5, 8 }[t / 4];
                for (int from = 0; from < seqs.Length; from += size)
                {
                    var rows = Enumerable.Range(from, Math.Min(size, seqs.Length - from)).Reverse().ToArray();
                    var logits = gpu.Step(rows.Select(i => seqs[i]).ToArray(), rows.Select(i => feeds[i][t]).ToArray());
                    for (int r = 0; r < rows.Length; r++)
                    {
                        Assert.True(logits[r].SequenceEqual(alone[rows[r]][t]),
                            $"sequence {rows[r]} (prompt {lengths[rows[r]]}), step {t}, row {r} of {rows.Length} differs from its lone step");
                    }
                }
            }
            Assert.True(gpu.VisitBatchesShared - shared >= Steps);
            _output.WriteLine($"{Path.GetFileName(path)}: {gpu.VisitBatchesShared - shared} shared batch steps of 2, 3, 4, 5 and 8 rows, every row equal to its lone step");

            // Timing: steps of one sequence, then of 2, 4 and 8 together, queued and shared.
            double Time(int rows, bool share, int steps)
            {
                gpu.ShareBatchRows = share;
                var batch = seqs.Take(rows).ToArray();
                var tokens = Draw(rows);
                for (int w = 0; w < 4; w++)
                {
                    gpu.StepInPlace(batch, tokens);
                }
                var watch = System.Diagnostics.Stopwatch.StartNew();
                for (int n = 0; n < steps; n++)
                {
                    gpu.StepInPlace(batch, tokens);
                }
                return watch.Elapsed.TotalMilliseconds / steps;
            }
            double one = Time(1, true, 64);
            _output.WriteLine($"alone: {one:F2} ms a step ({1000 / one:F0} tok/s)");
            foreach (int rows in new[] { 2, 4, 8 })
            {
                double queued = Time(rows, false, 32), together = Time(rows, true, 32);
                _output.WriteLine($"{rows} rows: queued {queued:F2} ms a step ({rows * 1000 / queued:F0} tok/s in all), " +
                                  $"shared {together:F2} ms ({rows * 1000 / together:F0} tok/s in all, {queued / together:F2}x)");
            }
        }
        finally
        {
            gpu.ShareBatchRows = true;
            foreach (var seq in seqs)
            {
                gpu.Release(seq);
            }
        }
    }

    /// <summary>
    /// The time one sequence's step takes on a real looped container (<c>AMQL_LOOPED_CONTAINER</c>;
    /// skipped without it): three runs of 128 steps after a 5-token prompt. A measurement to
    /// compare builds by, with no assertion on the time.
    /// </summary>
    [Fact]
    public void A_Real_Looped_Container_Lone_Step_Time()
    {
        string? path = Environment.GetEnvironmentVariable("AMQL_LOOPED_CONTAINER");
        if (string.IsNullOrWhiteSpace(path) || !Directory.Exists(path) || !GpuAvailable())
        {
            return;
        }
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        var random = new Random(7);
        int vocab = plan.Embedding!.VocabSize;
        int[] Draw(int n) => Enumerable.Range(0, n).Select(_ => 1000 + random.Next(Math.Min(vocab, 60000) - 1000)).ToArray();
        var seq = gpu.NewSequence();
        try
        {
            gpu.Prefill(seq, Draw(5));
            var tokens = Draw(8 + 3 * 128);
            for (int w = 0; w < 8; w++)
            {
                gpu.StepInPlace([seq], [tokens[w]]);
            }
            for (int run = 0; run < 3; run++)
            {
                var watch = System.Diagnostics.Stopwatch.StartNew();
                for (int n = 0; n < 128; n++)
                {
                    gpu.StepInPlace([seq], [tokens[8 + run * 128 + n]]);
                }
                double ms = watch.Elapsed.TotalMilliseconds / 128;
                _output.WriteLine($"alone, run {run}: {ms:F3} ms a step ({1000 / ms:F1} tok/s)");
            }
        }
        finally
        {
            gpu.Release(seq);
        }
    }

    /// <summary>
    /// A shared batch between a mark and a rewind: two sequences marked after their prompts
    /// step together, one is rewound and stepped alone, then both together again; every row
    /// equals the lone sequence's. And a sequence whose rows grow inside a batch (its graph and
    /// the batch's are dropped and captured again) still steps as it does alone.
    /// </summary>
    [Fact]
    public void A_Shared_Batch_Keeps_Marks_And_Growing_Rows()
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
        // 500 and 30 tokens read, then 40 steps: the first passes the 512 rows a new sequence holds.
        int[] lengths = [500, 30];
        const int Steps = 40;
        var prompts = lengths.Select((n, i) => Tokens(ids, n, i)).ToArray();
        var feeds = lengths.Select((_, i) => Tokens(ids, Steps, 5 + 3 * i)).ToArray();
        var alone = new float[2][][];
        for (int i = 0; i < 2; i++)
        {
            var seq = gpu.NewSequence();
            gpu.Prefill(seq, prompts[i]);
            alone[i] = feeds[i].Select(t => gpu.Step([seq], [t])[0]).ToArray();
            gpu.Release(seq);
        }
        var seqs = lengths.Select(_ => gpu.NewSequence()).ToArray();
        try
        {
            for (int i = 0; i < 2; i++)
            {
                gpu.Prefill(seqs[i], prompts[i]);
                gpu.Mark(seqs[i]);
            }
            long shared = gpu.VisitBatchesShared;
            void Together(int from, int to)
            {
                for (int t = from; t < to; t++)
                {
                    var logits = gpu.Step(seqs, [feeds[0][t], feeds[1][t]]);
                    for (int i = 0; i < 2; i++)
                    {
                        Assert.True(logits[i].SequenceEqual(alone[i][t]), $"sequence {i}, step {t} of a shared batch differs from its lone step");
                    }
                }
            }
            Together(0, Steps);   // sequence 0 grows past 512 rows at step 12
            Assert.Equal(Steps, gpu.VisitBatchesShared - shared);
            // Sequence 1 back to its mark: it grew no rows (70 positions), so it steps as it did, alone and in a batch.
            gpu.Rewind(seqs[1]);
            Assert.Equal(lengths[1], seqs[1].Position);
            for (int t = 0; t < 6; t++)
            {
                Assert.True(gpu.Step([seqs[1]], [feeds[1][t]])[0].SequenceEqual(alone[1][t]), $"after the rewind, lone step {t}");
            }
            gpu.Rewind(seqs[1]);
            var other = gpu.NewSequence();
            try
            {
                gpu.Prefill(other, prompts[1]);
                for (int t = 0; t < 10; t++)
                {
                    var logits = gpu.Step([other, seqs[1]], [feeds[1][t], feeds[1][t]]);
                    Assert.True(logits[0].SequenceEqual(alone[1][t]) && logits[1].SequenceEqual(alone[1][t]), $"after the rewind, shared step {t}");
                }
            }
            finally
            {
                gpu.Release(other);
            }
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
    /// A plan the shared walk does not take (single-branch layers under a state loop): its
    /// batches fall back to each sequence's own step queued in turn, and every row still
    /// equals the lone step, bit for bit.
    /// </summary>
    [Fact]
    public void A_Plan_The_Shared_Walk_Does_Not_Take_Steps_Queued()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", "dory2"), containerDir, "tiny", NoVision);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.True(plan.RunsByVisit);
        GpuEngine.RequestedKvFormat = "f32";
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        Assert.Null(gpu.BatchRefusal);
        Assert.NotNull(gpu.SharedBatchRefusal);
        gpu.ExactPrefill = true;
        var (ids, _) = ArchZooTests.Golden("dory2");
        int[] lengths = [4, 19, 150];
        const int Steps = 12;
        var prompts = lengths.Select((n, i) => Tokens(ids, n, i)).ToArray();
        var feeds = lengths.Select((_, i) => Tokens(ids, Steps, 11 + 3 * i)).ToArray();
        var alone = new float[lengths.Length][][];
        for (int i = 0; i < lengths.Length; i++)
        {
            var seq = gpu.NewSequence();
            gpu.Prefill(seq, prompts[i]);
            alone[i] = feeds[i].Select(t => gpu.Step([seq], [t])[0]).ToArray();
            gpu.Release(seq);
        }
        var seqs = lengths.Select(_ => gpu.NewSequence()).ToArray();
        try
        {
            for (int i = 0; i < seqs.Length; i++)
            {
                gpu.Prefill(seqs[i], prompts[i]);
            }
            long together = gpu.VisitBatchesTogether;
            for (int t = 0; t < Steps; t++)
            {
                var rows = Enumerable.Range(0, seqs.Length).OrderBy(i => (i + t) % seqs.Length).ToArray();
                var logits = gpu.Step(rows.Select(i => seqs[i]).ToArray(), rows.Select(i => feeds[i][t]).ToArray());
                for (int r = 0; r < rows.Length; r++)
                {
                    Assert.True(logits[r].SequenceEqual(alone[rows[r]][t]), $"sequence {rows[r]}, step {t}: a queued batch row differs from its lone step");
                }
            }
            Assert.Equal(Steps, gpu.VisitBatchesTogether - together);
            Assert.Equal(0, gpu.VisitBatchesShared);
            _output.WriteLine($"queued: {gpu.SharedBatchRefusal}; {Steps} batch steps of {seqs.Length}, every row equal to its lone step");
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
    public void A_Rewound_Sequence_Steps_As_One_Read_To_Its_Mark() => Rewound(reserve: true);

    /// <summary>
    /// The same while the sequence's rows grow under its marks (a new sequence holds few rows and
    /// doubles them as it reads). An attention's split count follows the rows a slot holds, so a
    /// sequence that grew further sums in another order than one that read less: equal within
    /// rounding here, bit for bit above where both are given their rows first.
    /// </summary>
    [Fact]
    public void A_Rewound_Sequence_Whose_Rows_Grew_Steps_As_One_Read_To_Its_Mark() => Rewound(reserve: false);

    private static void Rewound(bool reserve)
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
            if (reserve)
            {
                gpu.Reserve(fresh, 2048);
            }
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

        bool Same(float[] got, float[] want)
        {
            if (reserve)
            {
                return got.SequenceEqual(want);
            }
            float scale = want.Max(MathF.Abs), worst = 0;
            for (int i = 0; i < want.Length; i++)
            {
                worst = MathF.Max(worst, MathF.Abs(got[i] - want[i]));
            }
            return got.Length == want.Length && worst <= 1e-4f * MathF.Max(1f, scale);
        }

        var seq = gpu.NewSequence();
        try
        {
            if (reserve)
            {
                gpu.Reserve(seq, 2048);
            }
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
                Assert.True(Same(gpu.Step([seq], [next[i]])[0], at700[i]), $"after the rewind to 700, step {i}");
            }
            gpu.Rewind(seq);   // again, from just past it
            Assert.True(Same(gpu.Step([seq], [next[0]])[0], at700[0]), "after a second rewind to 700");
            gpu.Rewind(seq, earlier: true);
            Assert.Equal((40, 40, -1), (seq.Position, seq.MarkedAt, seq.EarlierMarkedAt));
            for (int i = 0; i < next.Length; i++)
            {
                Assert.True(Same(gpu.Step([seq], [next[i]])[0], at40[i]), $"after the rewind to 40, step {i}");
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
