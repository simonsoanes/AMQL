using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>
/// <c>expert-add</c> / <c>expert-merge</c> (<see cref="NewExpert"/>): a new named expert made from source experts, saved as an
/// <c>amql-expert-v1</c> adapter, and merged into a new version of a tiny routed model (qwen3_moe: layer 0 dense, layers 1-3
/// routed over 4 experts). The merged model has 5 experts a routed layer, the new one a byte copy of its source with the
/// source's router row; every other tensor keeps its bytes; the expert map gains the column and the concept; and
/// <c>--train-experts</c> with its routes trains it.
/// </summary>
public sealed class NewExpertTests
{
    private static readonly int[] Routed = [1, 2, 3];

    // "python" uses expert 3 most in layer 1, expert 0 in layer 2, expert 2 in layer 3.
    private static ExpertMap Map()
    {
        var values = new float[2 * 4 * 4];
        values[1 * 4 + 3] = 2f;
        values[2 * 4 + 0] = 1.5f;
        values[3 * 4 + 2] = 0.5f;
        values[16 + 1 * 4 + 1] = 1f;
        return new ExpertMap(4, 4, 1f, false, [new ExpertMap.Concept("python", "topic"), new ExpertMap.Concept("prose", "topic")], values);
    }

    private static Dictionary<string, byte[]> Tensors(string container)
    {
        using var c = Vindex3Container.Open(container);
        var all = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        foreach (var rep in c.Index.Representations.Values)
        {
            using var seg = SegmentFile.Open(Path.Combine(container, rep.Segment));
            foreach (var t in seg.Header.Tensors)
                all[rep.Object + "/" + t.Name] = seg.ReadBytes(t.Name);
        }
        return all;
    }

    [Fact]
    public void An_Adapter_Merged_Is_Expert_N_Of_Every_Routed_Layer_A_Copy_Of_Its_Source()
    {
        using var dir = new TempDir();
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        var made = NewExpert.Make(f.Path, "extra", null, ["1:2, 2:0", "3:1"]);
        Assert.Equal(Routed, made.Layers.Select(l => l.Index));
        string adapter = Path.Combine(dir.Path, "adapter");
        made.Save(adapter);
        Assert.True(ExpertAdapter.IsOne(adapter));
        var loaded = ExpertAdapter.Load(adapter);
        Assert.Equal(made.Layers.Sum(l => l.Pieces.Count), loaded.Layers.Sum(l => l.Pieces.Count));

        string outDir = Path.Combine(dir.Path, "c2");
        var report = NewExpert.Merge(f.Path, [loaded], outDir);
        Assert.Equal(5, report.ExpertsNow);
        Assert.Equal([("extra", 4)], report.Experts);

        using (var c = Vindex3Container.Open(outDir))
        using (var store = c.CreateOperandStore())
        {
            var plan = Planner.Plan(c, "target", store);
            Assert.All(Routed, l => Assert.Equal(5, plan.Layers[l].Ffn!.Routed!.NumExperts));
            // The inference runtime serves it: a prompt and a step on the CPU.
            using var session = new DecodeSession(plan, store) { AllowGpuEngine = false };
            Assert.All(session.Prefill([5, 17, 42, 9]).FirstRow().ToArray(), v => Assert.True(float.IsFinite(v)));
            Assert.All(session.Step(3).FirstRow().ToArray(), v => Assert.True(float.IsFinite(v)));
        }
        var before = Tensors(f.Path);
        var after = Tensors(outDir);
        var sources = new Dictionary<int, int> { [1] = 2, [2] = 0, [3] = 1 };
        foreach (var (key, bytes) in before)
        {
            if (key.EndsWith(".mlp.gate.weight", StringComparison.Ordinal))
            {
                int layer = int.Parse(key.Split('/')[1].Split('.')[0]);
                int row = bytes.Length / 4;
                Assert.Equal(bytes, after[key][..bytes.Length]);                         // rows 0-3 as they were
                Assert.Equal(bytes[(sources[layer] * row)..((sources[layer] + 1) * row)], after[key][bytes.Length..]);   // row 4 = the source's
            }
            else
            {
                Assert.Equal(bytes, after[key]);
            }
        }
        foreach (int l in Routed)
            foreach (string stem in new[] { "gate_proj", "up_proj", "down_proj" })
                Assert.Equal(before[$"target.decoder_stack/{l}.mlp.experts.{sources[l]}.{stem}.weight"], after[$"target.decoder_stack/{l}.mlp.experts.4.{stem}.weight"]);
        Assert.Equal(before.Count + 3 * Routed.Length, after.Count);

        // Made from the 4-expert model, so not for the 5-expert one.
        Assert.Contains("made from a model", Assert.Throws<MergeException>(() => NewExpert.Merge(outDir, [loaded], Path.Combine(dir.Path, "c3"))).Message);
    }

    [Fact]
    public void A_Concept_Chooses_The_Sources_And_The_Map_Names_The_New_Expert()
    {
        using var dir = new TempDir();
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        Map().Save(ExpertMap.FolderOf(f.Path));
        var made = NewExpert.Make(f.Path, "python-plus", "python", []);
        Assert.Equal([3, 0, 2], made.Layers.Select(l => l.Source));
        // Sources by concept, one named in its place.
        Assert.Equal([3, 1, 2], NewExpert.Make(f.Path, "python-two", "python", ["2:1"]).Layers.Select(l => l.Source));
        Assert.Contains("already a concept", Assert.Throws<MergeException>(() => NewExpert.Make(f.Path, "prose", "python", [])).Message);

        string outDir = Path.Combine(dir.Path, "c2");
        Assert.True(NewExpert.Merge(f.Path, [made], outDir).MapUpdated);
        var map = ExpertMap.Of(outDir)!;
        Assert.Equal(5, map.Experts);
        Assert.Equal(["python", "prose", "python-plus"], map.Concepts.Select(c => c.Name));
        // The new column holds its source's values for every concept; the new concept its own expert alone.
        var python = map.ValuesNamed("python")!;
        Assert.Equal(2f, python[1 * 5 + 4]);
        Assert.Equal(1.5f, python[2 * 5 + 4]);
        var own = map.ValuesNamed("python-plus")!;
        Assert.All(Routed, l => Assert.True(own[l * 5 + 4] >= 1f));
        Assert.Equal(3, own.Count(v => v != 0));

        // --train-experts finds the new expert of every routed layer by its name.
        using var c = Vindex3Container.Open(outDir);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        var chosen = ExpertSelection.Resolve(["python-plus:3"], plan, map);
        Assert.Equal(Routed.Select(l => new ExpertChoice(l, 4)), chosen.OrderBy(c => c.Layer));
    }

    [Fact]
    public void The_New_Expert_And_Its_Router_Rows_Train_With_Rowan_And_Nothing_Else_Moves()
    {
        using var dir = new TempDir();
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        string outDir = Path.Combine(dir.Path, "c2");
        NewExpert.Merge(f.Path, [NewExpert.Make(f.Path, "extra", null, ["1:2,2:0,3:1"])], outDir);
        using var c = Vindex3Container.Open(outDir);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, "target", store);
        var chosen = Routed.Select(l => new ExpertChoice(l, 4)).ToList();
        var routes = ExpertSelection.RouteRows(chosen, plan);
        using var model = new TrainableModel(plan, store, new CpuBackend(2), TrainSelection.From(ExpertSelection.Patterns(chosen, plan, routes: true), []), 64);
        var before = model.Parameters.All.ToDictionary(p => p.Key, p => p.Value.ToArray());
        var o = new TrainOptions
        {
            Optimizer = Optimizer.Rowan, Steps = 3, LearningRate = 3e-3, MinLearningRate = 3e-3, WarmupSteps = 0,
            Schedule = LrSchedule.Constant, Batch = 4, Accumulate = 1, SeqLen = 16, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Keep = 1,
            TrainExperts = chosen.Select(x => x.ToString()).ToList(), TrainExpertRoutes = true,
        };
        var rng = new Random(5);
        var data = Enumerable.Range(0, 16).Select(_ =>
        {
            var ids = Enumerable.Range(0, 18).Select(_ => rng.Next(100)).ToArray();
            return new TrainSequence(ids, ids.Select((_, i) => i >= 1).ToArray());
        }).ToList();
        using var mask = RowUpdateMask.ForRows(model, routes);
        Assert.True(new Trainer(model, new TrainState { Model = "new-expert", Options = o }, data, [], Path.Combine(dir.Path, "run"), (_, _) => { }) { RowMask = mask }
            .Run(new PauseControl()).Finished);

        var experts = ExpertSelection.Keys(chosen, plan).ToHashSet(StringComparer.Ordinal);
        var routers = routes.Select(r => r.Key).ToHashSet(StringComparer.Ordinal);
        foreach (var p in model.Parameters.All)
        {
            var now = p.Value.ToArray();
            if (experts.Contains(p.Key))
            {
                Assert.NotEqual(before[p.Key], now);
            }
            else if (routers.Contains(p.Key))
            {
                int cols = p.Updated.Cols;
                Assert.Equal(before[p.Key][..(4 * cols)], now[..(4 * cols)]);
                Assert.NotEqual(before[p.Key][(4 * cols)..], now[(4 * cols)..]);
            }
            else
            {
                Assert.Equal(before[p.Key], now);
            }
        }
    }

    [Fact]
    public void Adding_And_Training_Take_The_Same_Strongest_Expert_When_Values_Tie_At_The_Bound()
    {
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        // Layer 1: experts 0 and 2 both past the bound for "python"; "prose" also uses expert 0, so expert 2 is further ahead.
        var values = new float[2 * 4 * 4];
        values[1 * 4 + 0] = 3f; values[1 * 4 + 2] = 3f; values[16 + 1 * 4 + 0] = 1f;
        values[2 * 4 + 1] = 1f; values[3 * 4 + 3] = 1f;
        var map = new ExpertMap(4, 4, 1f, false, [new ExpertMap.Concept("python", "topic"), new ExpertMap.Concept("prose", "topic")], values);
        map.Save(ExpertMap.FolderOf(f.Path));
        var trained = ExpertSelection.Resolve(["python:9"], f.Plan, map).GroupBy(c => c.Layer).ToDictionary(g => g.Key, g => g.First().Expert);
        var added = NewExpert.Make(f.Path, "python-plus", "python", []).Layers.ToDictionary(l => l.Index, l => l.Source);
        Assert.Equal(2, trained[1]);
        Assert.Equal(trained[1], added[1]);
        Assert.Equal(trained[2], added[2]);
        Assert.Equal(trained[3], added[3]);
    }

    [Fact]
    public void Training_Refuses_A_Map_Of_Another_Expert_Count()
    {
        using var f = new TrainArchTests.Fixture("qwen3_moe");
        var map = new ExpertMap(4, 6, 1f, false, [new ExpertMap.Concept("python", "topic")], Enumerable.Repeat(0.5f, 4 * 6).ToArray());
        Assert.Contains("6 experts", Assert.Throws<ArgumentException>(() => ExpertSelection.Resolve(["python"], f.Plan, map)).Message);
    }

    [Fact]
    public void What_It_Is_Not_Built_For_Is_Refused()
    {
        using (var f = new TrainArchTests.Fixture("qwen3_moe"))
        {
            Assert.Contains("no source expert", Assert.Throws<MergeException>(() => NewExpert.Make(f.Path, "extra", null, ["1:2"])).Message);
            Assert.Contains("no expert map", Assert.Throws<MergeException>(() => NewExpert.Make(f.Path, "extra", "python", [])).Message);
            Assert.Contains("no routed experts", Assert.Throws<MergeException>(() => NewExpert.Make(f.Path, "extra", null, ["0:1,1:2,2:0,3:1"])).Message);
            Assert.Contains("reads as a layer", Assert.Throws<MergeException>(() => NewExpert.Make(f.Path, "12", null, ["1:2,2:0,3:1"])).Message);
        }
        using (var f = new TrainArchTests.Fixture("inkling2_loop"))
        {
            Assert.Contains("packs its experts", Assert.Throws<MergeException>(() => NewExpert.Make(f.Path, "extra", null, ["1:0"])).Message);
        }
    }
}
