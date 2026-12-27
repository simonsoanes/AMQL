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
}
