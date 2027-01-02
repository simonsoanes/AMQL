using Amql.Inference;
using Amql.Train;

namespace Amql.Tests;

/// <summary>
/// <c>train --train-experts</c> (<see cref="ExpertSelection"/>): experts named as layer:expert or by a concept of the expert
/// map, the refusals, and a Rowan run on a tiny routed model (qwen3_moe: a dense first layer, then routed layers of 4 experts)
/// in which the chosen experts' weights move and every other weight, the router included, stays bit-identical.
/// </summary>
public sealed class ExpertTrainingTests
{
    // 4 layers x 4 experts; "python" uses layer 2 expert 3 most, then layer 1 expert 0; "prose" layer 3 expert 1.
    private static ExpertMap Map(int layers = 4)
    {
        var values = new float[2 * layers * 4];
        values[0 * layers * 4 + 2 * 4 + 3] = 2.0f;
        values[0 * layers * 4 + 1 * 4 + 0] = 1.0f;
        values[0 * layers * 4 + 3 * 4 + 2] = -1.0f;
        values[1 * layers * 4 + 3 * 4 + 1] = 1.5f;
        return new ExpertMap(layers, 4, 1f, false, [new ExpertMap.Concept("python", "topic"), new ExpertMap.Concept("prose", "topic")], values,
            aliases: new Dictionary<string, string> { ["py"] = "python" });
    }

    [Fact]
    public void Experts_Are_Named_By_Layer_And_Index_Or_By_A_Concepts_Strongest()
    {
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        var log = new List<string>();
        Assert.Equal([new ExpertChoice(1, 2), new ExpertChoice(3, 0)], ExpertSelection.Resolve(["1:2, 3:0", "1:2"], f.Plan, null));
        Assert.Equal([new ExpertChoice(2, 3)], ExpertSelection.Resolve(["python"], f.Plan, Map(), log.Add));
        Assert.Equal([new ExpertChoice(2, 3), new ExpertChoice(1, 0)], ExpertSelection.Resolve(["py:2"], f.Plan, Map(), log.Add));
        // Only experts it uses more than usual: asking for 5 gives the 2 there are, and says so.
        Assert.Equal(2, ExpertSelection.Resolve(["python:5"], f.Plan, Map(), log.Add).Count);
        Assert.Contains(log, l => l.Contains("not 5"));

        var keys = ExpertSelection.Keys([new ExpertChoice(1, 2)], f.Plan);
        Assert.Equal(3, keys.Count);
        Assert.All(keys, k => Assert.Contains(".2.", k));
        Assert.All(keys, k => Assert.True(f.Store.ContainsTensor(k[..k.IndexOf('/')], k[(k.IndexOf('/') + 1)..]), k));
    }

    [Theory]
    [InlineData("0:1", "no routed experts")]          // the dense first layer
    [InlineData("1:4", "has 4 experts")]
    [InlineData("9:0", "layers 0 to 3")]
    [InlineData("1:x", "layer:expert")]
    [InlineData("golang", "not a concept")]
    [InlineData("python:0", "name:N")]
    public void Experts_The_Model_Or_Map_Does_Not_Have_Are_Refused(string spec, string says)
    {
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        Assert.Contains(says, Assert.Throws<ArgumentException>(() => ExpertSelection.Resolve([spec], f.Plan, Map())).Message);
    }

    [Fact]
    public void A_Concept_Needs_A_Map_Of_The_Models_Shape()
    {
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        Assert.Contains("no expert map", Assert.Throws<ArgumentException>(() => ExpertSelection.Resolve(["python"], f.Plan, null)).Message);
        Assert.Contains("another model", Assert.Throws<ArgumentException>(() => ExpertSelection.Resolve(["python"], f.Plan, Map(layers: 6))).Message);
    }

    [Fact]
    public void Packed_Experts_Are_Refused_For_Now()
    {
        using var f = new TrainArchTests.Fixture("inkling2_loop");
        int layer = f.Plan.Layers.FindIndex(l => l.Ffn?.Routed is { Packed: not null });
        Assert.True(layer >= 0);
        Assert.Contains("packs its experts", Assert.Throws<ArgumentException>(() => ExpertSelection.Resolve([$"{layer}:0"], f.Plan, null)).Message);
    }

    [Fact]
    public void With_Their_Routes_The_Chosen_Experts_Router_Rows_Move_And_No_Other_Row()
    {
        using var dir = new TempDir();
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        var chosen = ExpertSelection.Resolve(["1:2", "1:3", "3:0"], f.Plan, null);
        var routes = ExpertSelection.RouteRows(chosen, f.Plan);
        Assert.Equal(2, routes.Count);
        Assert.Equal([2, 3], routes[0].Rows);
        using var model = f.Model(new CpuBackend(2), selection: TrainSelection.From(ExpertSelection.Patterns(chosen, f.Plan, routes: true), []));
        Assert.Equal(chosen.Count * 3 + 2, model.Parameters.Trainable.Count());
        var before = model.Parameters.All.ToDictionary(p => p.Key, p => p.Value.ToArray());
        var o = Options(chosen);
        o.TrainExpertRoutes = true;
        using var mask = RowUpdateMask.ForRows(model, routes);
        var done = new Trainer(model, new TrainState { Model = "expert-test", Options = o }, Data(), [], Path.Combine(dir.Path, "run"), (_, _) => { })
        {
            RowMask = mask,
        }.Run(new PauseControl());
        Assert.True(done.Finished);

        foreach (var (key, rows) in routes)
        {
            var p = model.Parameters.Find(key)!;
            int cols = p.Updated.Cols;
            var after = p.Value.ToArray();
            for (int row = 0; row < p.Updated.Rows; row++)
            {
                var was = before[key].AsSpan(row * cols, cols).ToArray();
                var now = after.AsSpan(row * cols, cols).ToArray();
                if (rows.Contains(row)) Assert.NotEqual(was, now);
                else Assert.Equal(was, now);
            }
        }
        var trained = ExpertSelection.Keys(chosen, f.Plan).Concat(routes.Select(r => r.Key)).ToHashSet(StringComparer.Ordinal);
        foreach (var p in model.Parameters.All.Where(p => !trained.Contains(p.Key)))
        {
            Assert.Equal(before[p.Key], p.Value.ToArray());
        }
    }

    private static TrainOptions Options(IReadOnlyList<ExpertChoice> chosen) => new()
    {
        Optimizer = Optimizer.Rowan, Steps = 3, LearningRate = 3e-3, MinLearningRate = 3e-3, WarmupSteps = 0,
        Schedule = LrSchedule.Constant, Batch = 4, Accumulate = 1, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Keep = 1,
        TrainExperts = chosen.Select(c => c.ToString()).ToList(),
    };

    private static List<TrainSequence> Data()
    {
        var rng = new Random(3);
        return Enumerable.Range(0, 16).Select(_ =>
        {
            var ids = Enumerable.Range(0, 18).Select(_ => rng.Next(100)).ToArray();
            return new TrainSequence(ids, ids.Select((_, i) => i >= 1).ToArray());
        }).ToList();
    }

    [Fact]
    public void A_Rowan_Run_Moves_The_Chosen_Experts_Alone()
    {
        using var dir = new TempDir();
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        var chosen = ExpertSelection.Resolve(["1:2", "3:0"], f.Plan, null);
        var trained = ExpertSelection.Keys(chosen, f.Plan).ToHashSet(StringComparer.Ordinal);
        using var model = f.Model(new CpuBackend(2), selection: TrainSelection.From(ExpertSelection.Patterns(chosen, f.Plan), []));
        // Every expert of the model, the router and the rest: a parameter each, trainable exactly when chosen.
        Assert.Equal(trained.Order(StringComparer.Ordinal), model.Parameters.Trainable.Select(p => p.Key).Order(StringComparer.Ordinal));
        var before = model.Parameters.All.ToDictionary(p => p.Key, p => p.Value.ToArray());
        Assert.Contains(before.Keys, k => k.Contains("router", StringComparison.Ordinal) || k.Contains(".gate.", StringComparison.Ordinal));

        var o = new TrainOptions
        {
            Optimizer = Optimizer.Rowan, Steps = 3, LearningRate = 3e-3, MinLearningRate = 3e-3, WarmupSteps = 0,
            Schedule = LrSchedule.Constant, Batch = 4, Accumulate = 1, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Keep = 1,
            TrainExperts = chosen.Select(c => c.ToString()).ToList(),
        };
        var rng = new Random(3);
        var data = Enumerable.Range(0, 16).Select(_ =>
        {
            var ids = Enumerable.Range(0, 18).Select(_ => rng.Next(100)).ToArray();
            return new TrainSequence(ids, ids.Select((_, i) => i >= 1).ToArray());
        }).ToList();
        var done = new Trainer(model, new TrainState { Model = "expert-test", Options = o }, data, [], Path.Combine(dir.Path, "run"), (_, _) => { })
            .Run(new PauseControl());
        Assert.True(done.Finished);

        foreach (var p in model.Parameters.All)
        {
            var after = p.Value.ToArray();
            if (trained.Contains(p.Key))
            {
                Assert.NotEqual(before[p.Key], after);
                Assert.NotNull(p.RowV);   // stepped by Rowan, as a matrix
            }
            else
            {
                Assert.Equal(before[p.Key], after);
            }
        }
    }
}
