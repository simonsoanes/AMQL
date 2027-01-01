using Amql.Inference;

namespace Amql.Tests;

/// <summary>
/// What a serving engine allocates after its weights (DeviceNeeds.cs), which expert placement keeps free under
/// <c>--gpu-memory</c>: the prompt scratch from the widths, the native library's own, a batch of sequences, and the
/// warning when a load leaves less. None needs a GPU.
/// </summary>
public sealed class DeviceNeedsTests
{
    private const long GiB = 1L << 30, MiB = 1L << 20;

    // A wide hybrid mixture of experts: four residual streams, recurrent and attention layers, an n-gram layer.
    private static ScratchWidths Wide => new()
    {
        Hidden = 2048, Residual = 8192, Streams = 4, Lowrank = 256, Projection = 12352, Query = 4096, Context = 4096,
        Conv = 8192, Value = 4096, Key = 2048, ValueHeads = 32, Ffn = 512, Gated = true, NgramHeads = 16, NgramEmbed = 2048,
        Picks = 8, Experts = 256, ExpertInter = 512,
    };

    private static ScratchWidths Plain => new() { Hidden = 64, Residual = 64, Projection = 256, Query = 64, Context = 64, Ffn = 128 };

    [Fact]
    public void Scratch_Is_Each_Width_Times_The_Rows()
    {
        var s = new PromptScratch(Plain, 1024);
        Assert.Equal((1024 * 64 * 4L, 1024 * 256 * 4L, 1024 * 128 * 4L), (s.Hidden, s.Projection, s.Ffn));
        Assert.Equal(16, s.Gate);   // no gate: a placeholder
        Assert.Equal((0, 0, 0), (s.StreamInject, s.NgramIds, s.Route));
        // tokens, residual, query, context, three one-wide rows, queries and keys, head gates, ffn, 3 hidden; 2 projections of 1 MiB take a page each.
        long small = 1024 * 4 * (1 + 64 + 64 + 64 + 1 + 1 + 2 + 2 + 128 + 3 * 64) + 16;
        Assert.Equal(small + 2 * 2 * MiB, s.Total);
    }

    [Fact]
    public void A_Wide_Model_At_Long_Chunks_Needs_More_Scratch_Than_The_Old_Reserve_Left_For_Everything()
    {
        long total = new PromptScratch(Wide, 4096).Total;
        // 136,216 floats a row by hand (68,289 dense, 16,648 for the streams, 28,704 n-gram, 22,575 experts).
        Assert.InRange(total, 136_000L * 4096 * 4, 136_000L * 4096 * 4 + 64 * MiB);
        // The old reserve at a 20.5 GiB cap was 2.56 GiB, sequences and the native scratch included.
        Assert.True(total + DeviceNeeds.ExpertPromptBytes(4096, Wide) > (long)(20.5 * GiB) / 8);
        // Linear in the rows, page rounding aside.
        Assert.InRange(new PromptScratch(Wide, 1024).Total, total / 4, total / 4 + 64 * MiB);
    }

    [Fact]
    public void Native_Scratch_Follows_The_Shapes_The_Library_Allocates()
    {
        // 32,768 pairs and a part block for each of 256 experts: 40,704 rows, gathered as BF16 and multiplied in f32.
        long rows = 40_704;
        Assert.Equal(DeviceNeeds.Granted(rows * 2048 * 2) + DeviceNeeds.Granted(rows * 2048 * 4) + 32 * MiB, DeviceNeeds.ExpertPromptBytes(4096, Wide));
        Assert.Equal(0, DeviceNeeds.ExpertPromptBytes(4096, Plain));
        Assert.Equal(DeviceNeeds.Granted(32L * 128 * 2176 * 4), DeviceNeeds.RecurrentPromptBytes(4096, 32, 128, 128));
        Assert.True(DeviceNeeds.RecurrentPromptBytes(4096, 32, 64, 128) > DeviceNeeds.RecurrentPromptBytes(4096, 32, 128, 128));
        // Under the budget the whole span's scores, past it one segment's whatever the span.
        Assert.Equal(DeviceNeeds.Granted(4L * 1024 * 4096 * 4) + DeviceNeeds.Granted(4096L * 512 * 5 * 4), DeviceNeeds.AttentionPromptBytes(1024, 4096, 8, 2, 256));
        Assert.Equal(DeviceNeeds.AttentionPromptBytes(4096, 65536, 16, 2, 256), DeviceNeeds.AttentionPromptBytes(4096, 262144, 16, 2, 256));
    }

    [Fact]
    public void Allocations_Past_A_Mebibyte_Take_Whole_Pages()
    {
        Assert.Equal(16, DeviceNeeds.Granted(4));
        Assert.Equal(98_304, DeviceNeeds.Granted(98_304));
        Assert.Equal(2 * MiB, DeviceNeeds.Granted(MiB));
        Assert.Equal(2 * MiB, DeviceNeeds.Granted(2 * MiB));
        Assert.Equal(4 * MiB, DeviceNeeds.Granted(2 * MiB + 1));
    }

    [Fact]
    public void The_Reserve_Is_Everything_Still_To_Come()
    {
        var needs = new DeviceNeeds(Scratch: 3 * GiB, Grown: GiB / 2, PerSequence: GiB / 4, Batch: 8);
        Assert.Equal(GiB / 2 + 2 * GiB, needs.Requests);
        Assert.Equal(3 * GiB + GiB / 2 + 2 * GiB + GiB, needs.Reserve(working: GiB));
    }

    [Fact]
    public void A_Load_That_Leaves_Less_Than_A_Full_Batch_Says_So_And_Names_The_Cap_It_Takes()
    {
        var needs = new DeviceNeeds(Scratch: 3 * GiB, Grown: GiB / 2, PerSequence: GiB / 4, Batch: 8);
        long cap = (long)(20.5 * GiB);
        Assert.Null(needs.HeadroomWarning(cap, cap - needs.Requests));   // exactly enough
        string some = needs.HeadroomWarning(cap, held: 19 * GiB)!;       // 1.5 GiB: the scratch and four replies
        Assert.Contains("leaves 1.50 GiB for requests", some);
        Assert.Contains("room for about 4,", some);
        Assert.Contains("--gpu-memory 21.5;", some);
        Assert.Contains("AMQL_EXPERTS=host", some);
        string none = needs.HeadroomWarning(cap, held: cap + GiB)!;       // past the cap: nothing, never negative
        Assert.Contains("leaves 0.00 GiB", none);
        Assert.Contains("room for about 0,", none);
    }
}
