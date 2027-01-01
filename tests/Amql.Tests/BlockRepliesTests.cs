using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Replies made several sequences at a time (<see cref="BlockReplies"/>) on a tiny model: at temperature 0 a batch
/// gives each prompt the tokens it gets alone and the tokens <see cref="BlockTapSource.Greedy"/> gives it, however
/// the batch fills and empties (more live sequences than a pass holds, replies ending at different lengths).
/// Skipped without a CUDA device. The record reader drafter train uses for them runs on the CPU.
/// </summary>
[Collection("gpu")]
public sealed class BlockRepliesTests : IDisposable
{
    private const string Family = "qwen4_exp-mtp-tiny";
    private readonly string _kvFormat = Set();

    private static string Set()
    {
        string was = GpuEngine.RequestedKvFormat;
        GpuEngine.RequestedKvFormat = "f32";
        return was;
    }

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    [Fact]
    public void A_Batch_Gives_Each_Prompt_The_Tokens_It_Gets_Alone_At_Temperature_Zero()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo", Family), path, Family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = true });
        Attach.BlockDrafterFromMtp(path, new BlockFromMtpOptions { Layers = 1, TargetLayers = [0, 1], Block = 4, Window = 32, MaskToken = 0 });
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, "target", store), store);
        var (ids, _) = ArchZooTests.Golden(Family);
        session.Prefill(new[] { ids[0] });
        var engine = session.DeviceEngine()!;
        var none = new HashSet<int>();

        // Eleven prompts of different lengths and reply lengths: more live than one pass holds (8), and the batch
        // refills as the short ones end.
        var prompts = Enumerable.Range(0, 11)
            .Select(i => new ReplyPrompt(100 + i, ids.AsSpan(i % 3, 3 + i % 4).ToArray(), 6 + 3 * (i % 5)))
            .ToList();
        Dictionary<long, int[]> Made(int batch) =>
            new BlockReplies(engine) { Batch = batch }.Make(prompts, none).ToDictionary(r => r.Index, r => r.Reply);
        var alone = Made(1);
        Assert.Equal(prompts.Count, alone.Count);
        foreach (int batch in new[] { 4, 11 })
        {
            var together = Made(batch);
            foreach (var p in prompts)
            {
                Assert.Equal(p.MaxTokens, together[p.Index].Length);
                Assert.Equal(alone[p.Index], together[p.Index]);
            }
        }
        // Drafting with the block drafter (row invariance on, as it is with a drafter): the same tokens, alone and
        // together, at temperature 0 and, with the same seed, at 0.8.
        Assert.True(new GpuReplyEngine(engine, draft: true).Drafts);
        foreach (double t in new[] { 0.0, 0.8 })
        {
            var sampled = prompts.Select(p => p with { Temperature = t }).ToList();
            var plainly = new BlockReplies(engine) { Batch = 1 }.Make(sampled, none).ToDictionary(r => r.Index, r => r.Reply);
            foreach (int batch in new[] { 1, 2, 4, 11 })
            {
                var maker = new BlockReplies(engine, draft: true) { Batch = batch };
                var drafted = maker.Make(sampled, none).ToDictionary(r => r.Index, r => r.Reply);
                foreach (var p in prompts)
                {
                    Assert.Equal(plainly[p.Index], drafted[p.Index]);
                }
                if (batch == 1)
                {
                    Assert.True(maker.Drafted > 0);
                }
            }
        }
        // With a stop token (one a reply makes early): replies end on it, the same alone and together.
        var stopAt = new HashSet<int> { alone[prompts[5].Index][2] };
        var stoppedAlone = new BlockReplies(engine) { Batch = 1 }.Make(prompts, stopAt).ToDictionary(r => r.Index);
        var stoppedTogether = new BlockReplies(engine) { Batch = 11 }.Make(prompts, stopAt).ToDictionary(r => r.Index);
        Assert.Contains(stoppedAlone.Values, r => r.Stopped);
        foreach (var p in prompts)
        {
            var a = stoppedAlone[p.Index];
            Assert.Equal(a.Reply, stoppedTogether[p.Index].Reply);
            Assert.Equal(a.Stopped, stoppedTogether[p.Index].Stopped);
            Assert.True(a.Stopped ? stopAt.Contains(a.Reply[^1]) : a.Reply.Length == p.MaxTokens);
        }
        // A made reply taken back as text with its own targets: no model choices, every row its own token's.
        var asText = new BlockTapSource(engine, 4, (_, _) => throw new InvalidOperationException("no head pass with own targets"));
        var p0 = prompts[4];
        var own = asText.Text([.. p0.Prompt, .. alone[p0.Index]], p0.Prompt.Length, new Random(1), ownTargets: true)!;
        Assert.Null(own.Predicted);
        // The rule drafter train's own replies follow (its reply is what comes after the prompt).
        var source = new BlockTapSource(engine, 4, (_, _) => throw new InvalidOperationException());
        foreach (var p in prompts.Where(p => p.MaxTokens > 4).Take(3))
        {
            var greedy = source.Greedy(p.Prompt, none, p.MaxTokens, new Random(1))!;
            Assert.Equal(alone[p.Index], greedy.Tokens[p.Prompt.Length..]);
        }
    }

    [Fact]
    public void A_Made_Replys_Prompt_And_Reply_Tokens_Are_Read_Back_As_They_Were_Made()
    {
        string record = """{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}],"prompt_tokens":[1,2,3],"reply_tokens":[7,8,9]}""";
        var made = DrafterJob.ReplyTokens(record)!.Value;
        Assert.Equal([1, 2, 3], made.Prompt);
        Assert.Equal([7, 8, 9], made.Reply);
        Assert.Null(DrafterJob.ReplyTokens("""{"messages":[]}"""));   // a dataset's record: its text is read instead
        Assert.Null(DrafterJob.ReplyTokens("""{"prompt_tokens":[],"reply_tokens":[1]}"""));
    }

    [Fact]
    public void Each_Prompts_Random_Source_Is_Its_Own()
    {
        // The same index and seed draw the same; another index or seed does not.
        double a = BlockReplies.RandomFor(1, 42).NextDouble();
        Assert.Equal(a, BlockReplies.RandomFor(1, 42).NextDouble());
        Assert.NotEqual(a, BlockReplies.RandomFor(1, 43).NextDouble());
        Assert.NotEqual(a, BlockReplies.RandomFor(2, 42).NextDouble());
    }
}
