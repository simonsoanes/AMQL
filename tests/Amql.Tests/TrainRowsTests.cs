using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// <c>train --train-rows</c> (<see cref="RowUpdateMask"/>): the masked gradient against central differences, every
/// unlisted row and every other weight bit-identical after a run (plain and tied head, with and without weight decay),
/// and a listed row's first step the same as an unmasked step. Tiny create-model containers on the CPU backend.
/// </summary>
public sealed class TrainRowsTests
{
    private const int Vocab = 40;
    private static readonly int[] Listed = [3, 7, 11, 39];

    internal static string Container(string root, bool tied, string name = "c")
    {
        string dir = Path.Combine(root, name);
        ModelInitializer.Create(new ModelSpec("rows-test", "test", HiddenSize: 32, NumLayers: 2, NumQHeads: 2, NumKvHeads: 1, HeadDim: 16,
            IntermediateSize: 48, VocabSize: Vocab, ContextLength: 64, NormEps: 1e-5, TieEmbeddings: tied,
            LayerTypes: ["full_attention", "full_attention"]), dir);
        return dir;
    }

    private static List<TrainSequence> Sequences()
    {
        var rng = new Random(5);
        var list = new List<TrainSequence>();
        for (int s = 0; s < 6; s++)
        {
            // Every sequence holds listed and unlisted ids, as inputs and as targets.
            var ids = Enumerable.Range(0, 12).Select(i => i % 3 == 0 ? Listed[rng.Next(Listed.Length)] : rng.Next(Vocab)).ToArray();
            list.Add(new TrainSequence(ids, Enumerable.Repeat(true, ids.Length).ToArray()));
        }
        return list;
    }

    private static TrainableModel Model(Vindex3Container container, OperandStore store, out ComponentOpPlan plan)
    {
        plan = Planner.Plan(container, "target", store);
        var keys = RowUpdateMask.TokenWeightKeys(plan).Select(k => "^" + System.Text.RegularExpressions.Regex.Escape(k) + "$");
        return new TrainableModel(plan, store, new CpuBackend(2), TrainSelection.From(keys, []), 16);
    }

    private static Dictionary<string, float[]> Snapshot(TrainableModel model) =>
        model.Parameters.All.ToDictionary(p => p.Key, p => p.Value.ToArray());

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void The_Masked_Gradient_Is_The_Loss_Gradient_On_Listed_Rows_And_Zero_Elsewhere(bool tied)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Container(dir.Path, tied));
        using var store = container.CreateOperandStore();
        using var model = Model(container, store, out _);
        using var mask = RowUpdateMask.For(model, Listed);
        var seq = Sequences()[0];
        var batch = new TokenBatch { Ids = seq.Tokens[..^1], Targets = seq.Tokens[1..], Batch = 1, Seq = seq.Tokens.Length - 1 };
        float w = 1f / batch.TargetCount;
        model.Parameters.ZeroGrads();
        model.Step(batch, w, backward: true);
        mask.MaskGradients();
        var listed = new HashSet<int>(Listed);
        int probes = 0;
        foreach (var p in model.Parameters.Trainable)
        {
            var grad = p.Grad!.ToArray();
            var values = p.Value.ToArray();
            int cols = p.Value.Cols;
            for (int r = 0; r < p.Value.Rows; r++)
            {
                if (!listed.Contains(r))
                {
                    Assert.All(grad.AsSpan(r * cols, cols).ToArray(), g => Assert.Equal(0f, g));
                    continue;
                }
                // The largest entries of a listed row against central differences of the loss (in f64 over the f32 model).
                foreach (int j in Enumerable.Range(0, cols).OrderByDescending(j => Math.Abs(grad[r * cols + j])).Take(2))
                {
                    int i = r * cols + j;
                    float keep = values[i];
                    double h = 1e-2;
                    values[i] = (float)(keep + h);
                    model.Backend.Upload(p.Value, values);
                    double up = model.Step(batch, w, backward: false);
                    values[i] = (float)(keep - h);
                    model.Backend.Upload(p.Value, values);
                    double down = model.Step(batch, w, backward: false);
                    values[i] = keep;
                    model.Backend.Upload(p.Value, values);
                    double numeric = (up - down) / (2 * h);
                    Assert.True(Math.Abs(numeric - grad[i]) <= 0.03 * Math.Abs(grad[i]) + 2e-4,
                        $"{p.Key}[{r},{j}]: analytic {grad[i]}, numeric {numeric}");
                    probes++;
                }
            }
        }
        Assert.True(probes >= Listed.Length * 2);
    }

    [Theory]
    [InlineData(true, 0.0, Optimizer.AdamW)]
    [InlineData(true, 0.1, Optimizer.AdamW)]
    [InlineData(false, 0.0, Optimizer.AdamW)]
    [InlineData(false, 0.1, Optimizer.AdamW)]
    [InlineData(true, 0.0, Optimizer.Rowan)]
    [InlineData(true, 0.1, Optimizer.Rowan)]
    [InlineData(false, 0.0, Optimizer.Rowan)]
    [InlineData(false, 0.1, Optimizer.Rowan)]
    public void Unlisted_Rows_And_Every_Other_Weight_Are_Bit_Identical_After_A_Run(bool tied, double weightDecay, Optimizer optimizer)
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Container(dir.Path, tied));
        using var store = container.CreateOperandStore();
        using var model = Model(container, store, out var plan);
        var before = Snapshot(model);
        using var mask = RowUpdateMask.For(model, Listed);
        Assert.Equal(tied ? 1 : 2, mask.Keys.Count);
        var state = new TrainState
        {
            Model = "rows-test",
            Options = new TrainOptions
            {
                Steps = 6, LearningRate = 1e-2, WarmupSteps = 0, Batch = 2, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0,
                Optimizer = optimizer, WeightDecay = weightDecay, ClipNorm = 1.0, Keep = 1, TrainRows = [.. Listed],
            },
        };
        var trainer = new Trainer(model, state, Sequences(), [], Path.Combine(dir.Path, "run"), (_, _) => { }) { RowMask = mask };
        trainer.Run(new PauseControl());
        Assert.Equal(6, state.Step);

        var tokenKeys = RowUpdateMask.TokenWeightKeys(plan).ToHashSet();
        var listed = new HashSet<int>(Listed);
        foreach (var p in model.Parameters.All)
        {
            var after = p.Value.ToArray();
            var was = before[p.Key];
            if (!tokenKeys.Contains(p.Key))
            {
                Assert.True(was.AsSpan().SequenceEqual(after), $"{p.Key} changed");
                continue;
            }
            int cols = p.Value.Cols;
            int movedRows = 0;
            for (int r = 0; r < p.Value.Rows; r++)
            {
                var a = after.AsSpan(r * cols, cols);
                var b = was.AsSpan(r * cols, cols);
                bool same = MemoryMarshalBits(a).SequenceEqual(MemoryMarshalBits(b));
                if (listed.Contains(r))
                {
                    if (!same) movedRows++;
                }
                else
                {
                    Assert.True(same, $"{p.Key} row {r} (not listed) changed");
                }
            }
            Assert.Equal(Listed.Length, movedRows);
        }
    }

    private static ReadOnlySpan<int> MemoryMarshalBits(ReadOnlySpan<float> s) => System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(s);

    [Theory]
    [InlineData(true, Optimizer.AdamW)]
    [InlineData(false, Optimizer.AdamW)]
    [InlineData(true, Optimizer.Rowan)]
    [InlineData(false, Optimizer.Rowan)]
    public void A_Listed_Row_Takes_The_Same_First_Step_As_Without_The_Mask(bool tied, Optimizer optimizer)
    {
        // Without clipping and weight decay the first step of a listed row depends on its own gradient only.
        float[] Run(bool masked, out List<string> keys)
        {
            using var dir = new TempDir();
            using var container = Vindex3Container.Open(Container(dir.Path, tied));
            using var store = container.CreateOperandStore();
            using var model = Model(container, store, out var plan);
            using var mask = masked ? RowUpdateMask.For(model, Listed) : null;
            var state = new TrainState
            {
                Model = "rows-test",
                Options = new TrainOptions { Optimizer = optimizer, Steps = 1, LearningRate = 1e-2, WarmupSteps = 0, Batch = 2, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, ClipNorm = 0, Keep = 1 },
            };
            new Trainer(model, state, Sequences(), [], Path.Combine(dir.Path, "run"), (_, _) => { }) { RowMask = mask }.Run(new PauseControl());
            keys = RowUpdateMask.TokenWeightKeys(plan).ToList();
            var p = model.Parameters.Find(keys[0])!;
            int cols = p.Value.Cols;
            var all = p.Value.ToArray();
            return Listed.SelectMany(r => all.AsSpan(r * cols, cols).ToArray()).ToArray();
        }
        var withMask = Run(true, out _);
        var without = Run(false, out _);
        Assert.Equal(without, withMask);
    }
}
