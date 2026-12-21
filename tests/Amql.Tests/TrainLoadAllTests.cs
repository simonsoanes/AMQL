using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Every weight a step reads is made when the model is built (TrainableModel.LoadAll), before the trainer allocates the
/// optimiser's moments: none is first touched during a step, so every trained weight has its state, is saved, and under
/// streaming has its unit. The NVFP4 review found two gaps: gemma 4's layer_scalar (read during a step, so trained
/// without moments: a resident save crashed and a streamed run threw on it), and the question whether the hashed n-gram
/// tables (LoadHyperWeights) are made in time on every path.
/// </summary>
public class TrainLoadAllTests
{
    private readonly ITestOutputHelper _output;

    public TrainLoadAllTests(ITestOutputHelper output) => _output = output;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static TrainOptions Options() => new()
    {
        Steps = 2, LearningRate = 3e-3, MinLearningRate = 1e-4, WarmupSteps = 1, WeightDecay = 0.01, ClipNorm = 1,
        Batch = 2, Accumulate = 1, SeqLen = 12, SaveEvery = 1, SaveMinutes = 0, EvalEvery = 0, Keep = 1,
    };

    private static List<TrainSequence> Data(int vocab) => TrainLocalIdentityTests.Sequences(5, 6, 13, Math.Min(vocab, 120));

    [Theory]
    [InlineData("gemma4-moe", false)]
    [InlineData("gemma4-moe", true)]
    [InlineData("gemma4-dense", false)]
    [InlineData("qwen4_exp-tiny", false)]
    [InlineData("qwen4_exp-tiny", true)]
    [InlineData("qwen3_moe", true)]
    [InlineData("inkling2_loop", false)]       // a depth loop, a block residual, a short convolution, packed experts (not streamed: a plan run by visit)
    [InlineData("qwen3_5-gdn", false)]         // gated delta-net layers with their convolution
    [InlineData("qwen3_5-gdn", true)]
    [InlineData("qwen4_exp-gdn-tiny", false)]  // hyper-connections over gated delta-net layers
    [InlineData("qwen4_exp-gdn-tiny", true)]
    [InlineData("qwen4_exp-nvfp4-tiny", false)] // the same as qwen4_exp-tiny with its weights stored in NVFP4
    public void No_Weight_Is_First_Read_During_A_Step(string family, bool streamed)
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), path, family, new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var o = Options();
        using var model = new TrainableModel(plan, store, new CpuBackend(2), new TrainSelection(), o.SeqLen, streamed: streamed);
        var built = model.Parameters.All.Select(p => p.Key).ToHashSet(StringComparer.Ordinal);
        // The n-gram tables are among them (LoadHyperWeights runs inside LoadAll).
        foreach (var layer in plan.Layers.Where(l => l.Ngram is not null))
        {
            foreach (var shard in layer.Ngram!.Shards)
            {
                Assert.Contains(shard.ObjectId + "/" + shard.TensorName, built);
            }
        }
        using var stream = streamed
            ? new ParameterStream(model, new StreamOptions { DeviceBytes = 64 << 10, HostBytes = 32 << 10, DiskDirectory = Path.Combine(dir.Path, "store") }, o)
            : null;
        var state = new TrainState { Model = family, Options = o };
        var trainer = new Trainer(model, state, Data(plan.Output!.VocabSize), [], Path.Combine(dir.Path, "run"), (_, _) => { });
        // Every trained weight has its moments once the trainer is made (shells under streaming, filled when stepped).
        Assert.All(model.Parameters.Trainable, p => Assert.True(p.M is not null && p.V is not null, $"'{p.Key}' has no moments"));
        var done = trainer.Run(new PauseControl());
        Assert.True(done.Finished);
        var after = model.Parameters.All.Select(p => p.Key).ToHashSet(StringComparer.Ordinal);
        Assert.True(after.SetEquals(built), $"first read during a step: {string.Join(", ", after.Except(built))}");
        _output.WriteLine($"{family}{(streamed ? " streamed" : "")}: {built.Count} weights, all made before the first step; checkpoints written");
        if (plan.Layers.Any(l => l.OutputScale is not null))
        {
            // The scale is trained like any weight and is in the checkpoint (it was not before), and it is differentiated
            // (TrainableModel.OutputScale), so its moments saw a gradient: AdamW does not move it by weight decay alone.
            var scale = plan.Layers.First(l => l.OutputScale is not null).OutputScale!;
            var p = model.Parameters.Find(scale.ObjectId + "/" + scale.TensorName)!;
            Assert.True(p.Trainable);
            if (!streamed)
            {
                Assert.True(p.V!.ToArray()[0] > 0, "the output scale's second moment is zero: it never had a gradient");
            }
        }
    }
}
