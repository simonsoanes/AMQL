using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>A kept sequence gives the logits a new one gives, bit for bit, whatever it held before.</summary>
[Collection("gpu")]
public class SequencePoolTests(ITestOutputHelper output)
{
    [System.Runtime.InteropServices.DllImport("amql_cuda")]
    private static extern int amqe_dense_w4a4_rows(int rows);

    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen3_5-gdn")]
    [InlineData("gemma3_text")]
    public void A_Kept_Sequence_Reads_As_A_New_One(string family)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            output.WriteLine("skipped: no CUDA device");
            return;
        }
        using var dir = new TempDir();
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), Path.Combine(dir.Path, "c"), family,
            new ArchMapper.EncodeOptions { IncludeVision = false });
        using var container = Vindex3Container.Open(Path.Combine(dir.Path, "c"));
        using var store = container.CreateOperandStore();
        var (ids, _) = ArchZooTests.Golden(family);
        int[] Text(int salt, int length) => Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 50 + salt) % ids.Length]).ToArray();
        using var session = new DecodeSession(Planner.Plan(container, "target", store).ForReading(), store);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        Assert.Equal(ComponentOpPlan.ReadingChunkRows, engine.PromptChunkRows);
        int[] start = Text(1, 200), rest = Text(2, 90), alone = Text(3, 700);

        var first = engine.NewSequence();
        engine.PrefillSlice(first, start, false);
        float[] forked = engine.PrefillSlice(engine.Fork(first), rest, true);
        float[] lone = engine.PrefillSlice(engine.NewSequence(), alone, true);

        var pool = new SequencePool(engine);
        var used = Enumerable.Range(0, 3).Select(_ => pool.Take()).ToList();
        engine.PrefillMany(used, [Text(4, 1100), Text(5, 40), Text(6, 300)]);
        used.ForEach(pool.Give);
        Assert.Equal(3, pool.Kept);

        var source = pool.Take();
        engine.PrefillSlice(source, start, false);
        var fork = pool.Fork(source);
        Assert.Equal(start.Length, fork.Position);
        Assert.Equal(forked, engine.PrefillSlice(fork, rest, true));
        Assert.Equal(lone, engine.PrefillSlice(pool.Take(), alone, true));
        Assert.Equal(0, pool.Kept);
    }

    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen3_5-gdn")]
    public void A_Head_Over_A_Few_Tokens_Gives_Their_Logits(string family)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            output.WriteLine("skipped: no CUDA device");
            return;
        }
        using var dir = new TempDir();
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), Path.Combine(dir.Path, "c"), family,
            new ArchMapper.EncodeOptions { IncludeVision = false });
        using var container = Vindex3Container.Open(Path.Combine(dir.Path, "c"));
        using var store = container.CreateOperandStore();
        var (ids, _) = ArchZooTests.Golden(family);
        using var session = new DecodeSession(Planner.Plan(container, "target", store).ForReading(), store);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        int[][] prompts = [ids[..8], ids[..5], ids[..3]];
        List<GpuSequence> Fresh() => prompts.Select(_ => engine.NewSequence()).ToList();
        float[][] all = engine.PrefillMany(Fresh(), prompts);
        float[] one = engine.PrefillSlice(engine.NewSequence(), prompts[0], true);
        int[] tokens = [7, 2, one.Length - 1];

        Assert.True(engine.ScoreOnly(tokens));
        Assert.Equal(tokens.Length, engine.Scored);
        void Same(float[] full, float[] few)
        {
            Assert.Equal(tokens.Length, few.Length);
            for (int i = 0; i < tokens.Length; i++)
            {
                Assert.Equal(full[tokens[i]], few[i], 1e-4f);
            }
        }
        Same(one, engine.PrefillSlice(engine.NewSequence(), prompts[0], true));
        float[][] some = engine.PrefillMany(Fresh(), prompts);
        for (int i = 0; i < prompts.Length; i++)
        {
            Same(all[i], some[i]);
        }
        Assert.Throws<InvalidOperationException>(() => engine.ScoreOnly(tokens));
    }

    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen3_5-gdn")]
    public void Short_Passes_Run_On_Four_Bit_Copies_And_Leave_The_Others_Alone(string family)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !GpuEngine.FourBitPromptsRun)
        {
            output.WriteLine("skipped: no CUDA device with 4-bit products");
            return;
        }
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", family), path, family,
            new ArchMapper.EncodeOptions { IncludeVision = false });
        var (ids, _) = ArchZooTests.Golden(family);
        int[] Text(int salt, int length) => Enumerable.Range(0, length).Select(i => ids[(i * 7 + i / 50 + salt) % ids.Length]).ToArray();
        int[] state = Text(1, 200), question = Text(2, 40), other = Text(3, 24);

        (float[] Long, float[] Short, float[] Split, float[][] Together, long Passes, int Matrices) Read(int? most, bool reading = true)
        {
            ModelSettings.Change(path, [new("four_bit_reads", most)]);
            using var container = Vindex3Container.Open(path);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            using var session = new DecodeSession(reading ? plan.ForReading() : plan, store);
            session.Prefill(new[] { ids[0] });
            var engine = session.DeviceEngine()!;
            Assert.Equal(reading ? most ?? 0 : 0, engine.FourBitReads);
            Assert.Equal(engine.FourBitReads > 0, engine.FourBitReadBytes > 0);
            long before = engine.FourBitReadPasses;
            var seq = engine.NewSequence();
            engine.PrefillSlice(seq, state, false);
            Assert.Equal(before, engine.FourBitReadPasses);
            float[] split = engine.PrefillSlice(engine.Fork(seq), question, true);
            float[][] together = engine.PrefillMany([engine.Fork(seq), engine.Fork(seq)], [question, other]);
            long passes = engine.FourBitReadPasses - before;
            // After short passes, a long one gives what it gave without them.
            float[] whole = engine.PrefillSlice(engine.NewSequence(), Text(3, 300), true);
            float[] alone = engine.PrefillSlice(engine.NewSequence(), question, true);
            return (whole, alone, split, together, passes, engine.Fp4Matrices);
        }

        var plain = Read(null);
        (float[] Long, float[] Short, float[] Split, float[][] Together, long Passes, int Matrices) few, writes;
        GpuEngine.FourBitReadsAnyShape = true;   // the test models are 64 and 96 wide
        try
        {
            few = Read(100);
            writes = Read(100, reading: false);
        }
        finally
        {
            GpuEngine.FourBitReadsAnyShape = false;
        }
        Assert.Equal((0, 2, 0), (plain.Passes, few.Passes, writes.Passes));
        Assert.Equal(plain.Matrices, few.Matrices);
        Assert.Equal(plain.Long, few.Long);
        Assert.Equal(plain.Split, writes.Split);
        Assert.NotEqual(plain.Split, few.Split);
        Assert.NotEqual(plain.Together[1], few.Together[1]);
        // The copies are what an engine with every projection at 4 bits holds.
        var saved = GpuEngine.WeightFormat;
        GpuEngine.WeightFormat = GpuWeightFormat.Nvfp4;
        Assert.Equal(0, amqe_dense_w4a4_rows(9));   // with 4-bit inputs too, where a matrix takes them
        try
        {
            var four = Read(null);
            Assert.True(four.Matrices > plain.Matrices);
            Assert.Equal(four.Short, few.Short);
        }
        finally
        {
            GpuEngine.WeightFormat = saved;
            amqe_dense_w4a4_rows(0);
        }
        Assert.NotEqual(plain.Short, few.Short);
    }
}
