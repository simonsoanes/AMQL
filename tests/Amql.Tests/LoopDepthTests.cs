using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The loop's depth on the row-exact path, on the tiny looped fixture (12 layers,
/// [4, 8) three times, a tail of 4): a static count of passes (fewer or more than
/// planned) is a schedule whose passes share nothing but the saved state, and a
/// per-token exit carries the token's last visit of each layer into the slots of
/// the visits it skips.
/// </summary>
public sealed class LoopDepthTests
{
    private readonly ITestOutputHelper _output;

    public LoopDepthTests(ITestOutputHelper output) => _output = output;

    private static readonly ArchMapper.EncodeOptions NoVision = new() { IncludeVision = false, IncludeMtp = false };

    private static string Encode(TempDir dir)
    {
        string quantised = Path.Combine(dir.Path, "q"), decoded = Path.Combine(dir.Path, "dq");
        LoopedCheckpointTests.WriteCheckpoints(quantised, decoded);
        string container = Path.Combine(dir.Path, "qc");
        ModelToContainer.Encode(quantised, container, "looped-q", NoVision);
        return container;
    }

    private static int[] Tokens()
    {
        var (ids, _) = ArchZooTests.Golden("inkling2_loop");
        // The prompt, then more of it, so the windowed slots wrap and the convolutions' histories turn over.
        return ids.Concat(ids.Reverse()).ToArray();
    }

    /// <summary>Every position's logits and every visit's output, the runtime stepped a token at a time.</summary>
    private static (List<float[]> Logits, List<(int Visit, float[] H)> Visits, List<int> Passes) Run(GenericRuntime runtime, int[] tokens)
    {
        var logits = new List<float[]>();
        var visits = new List<(int, float[])>();
        var passes = new List<int>();
        runtime.VisitOutputCapture = (v, h) => visits.Add((v, h));
        foreach (int token in tokens)
        {
            logits.Add(runtime.FinalNormAndHead(runtime.StepForward(token)).Row(0).ToArray());
            passes.Add(runtime.LastLoopPasses);
        }
        runtime.VisitOutputCapture = null;
        return (logits, visits, passes);
    }

    [Fact]
    public void Schedule_Runs_Fewer_Or_More_Passes_In_The_Planners_Slots()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);

        Assert.Same(plan, LoopDepth.WithPasses(plan, 3));
        Assert.Equal(plan.Schedule, LoopDepth.Visits(12, 4, 8, 3));

        var one = LoopDepth.WithPasses(plan, 1);
        Assert.Equal(12, one.Schedule.Count);
        Assert.Equal(Enumerable.Range(0, 12), one.Schedule.Select(v => v.CacheSlot));

        // A fourth pass: four slots past the twenty the plan declares, the same layers' weights.
        var four = LoopDepth.WithPasses(plan, 4);
        Assert.Equal(4, four.DepthLoop!.Passes);
        Assert.Equal(24, four.Schedule.Count);
        Assert.Equal(24, four.Schedule.Select(v => v.CacheSlot).Distinct().Count());
        Assert.Equal(new[] { 20, 21, 22, 23 }, four.Schedule.Where(v => v.Pass == 3).Select(v => v.CacheSlot));
        Assert.Equal(new[] { 4, 5, 6, 7 }, four.Schedule.Where(v => v.Pass == 3).Select(v => v.Layer));
        Assert.Same(plan.Layers, four.Layers);
        Assert.Equal(new[] { 7, 11, 15, 19 }, LoopDepth.PassEnds(four));
        Assert.Null(GpuEngine.Unsupported(four));

        Assert.Throws<UnsupportedOperatorException>(() => LoopDepth.WithPasses(plan, 0));
    }

    [Fact]
    public void Requested_Iterations_Equal_To_The_Plans_Are_Bit_Identical_To_None()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var tokens = Tokens();
        var plain = Run(new GenericRuntime(Planner.Plan(container, "target", store), store), tokens);
        ComponentOpPlan capped;
        try
        {
            LoopDepth.RequestedIterations = 3;
            capped = Planner.Plan(container, "target", store);
        }
        finally
        {
            LoopDepth.RequestedIterations = null;
        }
        var same = Run(new GenericRuntime(capped, store), tokens);
        Assert.Equal(plain.Logits.Count, same.Logits.Count);
        for (int t = 0; t < tokens.Length; t++)
        {
            Assert.Equal(plain.Logits[t], same.Logits[t]);
        }
        Assert.All(same.Passes, p => Assert.Equal(3, p));
    }

    /// <summary>A pass reads only its own visits' slots, so the first k passes of
    /// every token are the same whatever the count after them: what lets a
    /// measurement read every k's convergence from one run.</summary>
    [Fact]
    public void A_Passes_Output_Does_Not_Depend_On_The_Passes_After_It()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var tokens = Tokens();
        var counts = new[] { 1, 2, 3, 4 };
        var runs = counts.Select(n => Run(new GenericRuntime(LoopDepth.WithPasses(plan, n), store), tokens)).ToArray();
        var fullEnds = LoopDepth.PassEnds(LoopDepth.WithPasses(plan, 4));
        for (int i = 0; i < counts.Length; i++)
        {
            var ends = LoopDepth.PassEnds(LoopDepth.WithPasses(plan, counts[i]));
            var mine = runs[i].Visits.Where(x => ends.Contains(x.Visit)).ToList();
            var full = runs[^1].Visits.Where(x => fullEnds.Take(counts[i]).Contains(x.Visit)).ToList();
            Assert.Equal(full.Count, mine.Count);
            for (int j = 0; j < mine.Count; j++)
            {
                Assert.Equal(full[j].H, mine[j].H);
            }
            Assert.All(runs[i].Logits, l => Assert.All(l, x => Assert.True(float.IsFinite(x))));
        }
        // The passes do something: one pass is not three.
        Assert.Contains(Enumerable.Range(0, tokens.Length), t => !runs[0].Logits[t].SequenceEqual(runs[2].Logits[t]));
        for (int i = 0; i < counts.Length; i++)
        {
            _output.WriteLine($"{counts[i]} passes: worst logit difference to 3: " +
                $"{Enumerable.Range(0, tokens.Length).Max(t => runs[i].Logits[t].Zip(runs[2].Logits[t], (a, b) => Math.Abs(a - b)).Max()):G4}");
        }
    }

    [Fact]
    public void Exit_At_Threshold_Zero_Never_Leaves_Early()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var tokens = Tokens();
        var plain = Run(new GenericRuntime(plan, store), tokens);
        var never = Run(new GenericRuntime(plan, store) { LoopExit = new LoopExitOptions(0, MinPasses: 1) }, tokens);
        for (int t = 0; t < tokens.Length; t++)
        {
            Assert.Equal(plain.Logits[t], never.Logits[t]);
        }
        Assert.All(never.Passes, p => Assert.Equal(3, p));
        Assert.Equal(plain.Visits.Count, never.Visits.Count);
    }

    /// <summary>Every token leaving after pass 2 is the static count of 2: the rows
    /// carried into the third pass's slots are never read.</summary>
    [Fact]
    public void Exit_Of_Every_Token_At_Pass_Two_Is_The_Count_Of_Two()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var tokens = Tokens();
        var two = Run(new GenericRuntime(LoopDepth.WithPasses(plan, 2), store), tokens);
        var runtime = new GenericRuntime(plan, store) { LoopExit = new LoopExitOptions(double.PositiveInfinity, MinPasses: 2) };
        var exits = Run(runtime, tokens);
        Assert.All(exits.Passes, p => Assert.Equal(2, p));
        for (int t = 0; t < tokens.Length; t++)
        {
            Assert.Equal(two.Logits[t], exits.Logits[t]);
        }
        // The third pass's slots hold the second's rows at every position.
        var schedule = plan.Schedule;
        foreach (var third in schedule.Where(v => v.Pass == 2))
        {
            int second = schedule.Single(v => v.Pass == 1 && v.Layer == third.Layer).CacheSlot;
            for (int t = 0; t < tokens.Length; t++)
            {
                Assert.Equal(runtime.VisitSlotRow(second, t), runtime.VisitSlotRow(third.CacheSlot, t));
                Assert.Equal(runtime.VisitSlotRow(second, t, value: true), runtime.VisitSlotRow(third.CacheSlot, t, value: true));
            }
        }
    }

    /// <summary>Some tokens leave and some do not: a later token's third pass
    /// attends over every position, the early ones' rows carried forward, and the
    /// result is the same run to run.</summary>
    [Fact]
    public void Mixed_Exits_Leave_No_Hole_And_Are_Deterministic()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var tokens = Tokens();
        var ends = LoopDepth.PassEnds(plan);

        // The second pass's relative change at each position; the threshold its median.
        var full = Run(new GenericRuntime(plan, store), tokens);
        var first = full.Visits.Where(x => x.Visit == ends[0]).Select(x => x.H).ToList();
        var second = full.Visits.Where(x => x.Visit == ends[1]).Select(x => x.H).ToList();
        var change = first.Zip(second, (a, b) => LoopDepth.RelativeChange(b, a)).ToArray();
        double threshold = change.Order().ElementAt(change.Length / 2);
        _output.WriteLine($"changes after pass 2: {string.Join(", ", change.Select(c => c.ToString("G3")))}; threshold {threshold:G3}");

        var options = new LoopExitOptions(threshold, MinPasses: 2);
        var runtime = new GenericRuntime(plan, store) { LoopExit = options };
        var mixed = Run(runtime, tokens);
        Assert.Contains(2, mixed.Passes);
        Assert.Contains(3, mixed.Passes);
        // The first token's decision is the full run's (nothing before it was carried).
        Assert.Equal(change[0] < threshold ? 2 : 3, mixed.Passes[0]);
        var schedule = plan.Schedule;
        for (int t = 0; t < tokens.Length; t++)
        {
            Assert.All(mixed.Logits[t], x => Assert.True(float.IsFinite(x)));
            foreach (var third in schedule.Where(v => v.Pass == 2))
            {
                var row = runtime.VisitSlotRow(third.CacheSlot, t);
                Assert.NotNull(row);
                if (mixed.Passes[t] == 2)
                {
                    int secondSlot = schedule.Single(v => v.Pass == 1 && v.Layer == third.Layer).CacheSlot;
                    Assert.Equal(runtime.VisitSlotRow(secondSlot, t), row);
                }
            }
        }
        // Until the first exit, the run is the full one.
        int firstExit = mixed.Passes.IndexOf(2);
        for (int t = 0; t < firstExit; t++)
        {
            Assert.Equal(full.Logits[t], mixed.Logits[t]);
        }
        var again = Run(new GenericRuntime(plan, store) { LoopExit = options }, tokens);
        Assert.Equal(mixed.Passes, again.Passes);
        for (int t = 0; t < tokens.Length; t++)
        {
            Assert.Equal(mixed.Logits[t], again.Logits[t]);
        }
    }

    /// <summary>The measurement's runs on the CPU path: the trained count is its own
    /// reference, the changes are the full run's, and a threshold that stops every
    /// token at pass 2 reads what the count of 2 chose, which an exit at 2 chooses too.</summary>
    [Fact]
    public void Measurement_Reads_Every_Count_And_The_Passes_Changes()
    {
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Encode(dir));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var tokens = Tokens();
        var report = LoopDepthMeasure.Run(plan, [1, 2, 4], 16, p => new LoopDepthMeasure.CpuReader(p, store),
            _ => [(tokens, 0), (tokens[..7], 3)], line => _output.WriteLine(line));
        int n = tokens.Length + 4;
        Assert.Equal(n, report.Positions);
        Assert.Equal(new[] { 1, 2, 3, 4 }, report.Counts);
        var rows = report.ByCount();
        Assert.Equal(1.0, rows.Single(r => r.Passes == 3).Agree);
        Assert.Equal(0, rows.Single(r => r.Passes == 3).MeanKl);
        Assert.True(rows.Single(r => r.Passes == 1).MeanKl > 0);
        Assert.All(report.Change[1], c => Assert.True(double.IsNaN(c)));
        for (int k = 2; k <= 4; k++)
        {
            Assert.All(report.Change[k], c => Assert.True(c >= 0 && double.IsFinite(c)));
        }
        Assert.Equal(0, report.ByThreshold(0).Stopped);
        var all = report.ByThreshold(double.PositiveInfinity);
        Assert.Equal(n, all.Stopped);
        Assert.Equal(rows.Single(r => r.Passes == 2).Agree, all.Agree);

        // The count of 2's choices are what an exit of every token at 2 gives.
        var exits = Run(new GenericRuntime(plan, store) { LoopExit = new LoopExitOptions(double.PositiveInfinity) }, tokens);
        var two = report.Choices[Array.IndexOf(report.Counts, 2)];
        for (int t = 0; t < tokens.Length; t++)
        {
            Assert.Equal(exits.Logits[t].Select((x, i) => (x, i)).MaxBy(p => p.x).i, two[t]);
        }
        foreach (var row in rows)
        {
            _output.WriteLine($"{row.Passes} passes: agree {row.Agree:P0}, KL {row.MeanKl:G3}");
        }
        foreach (double threshold in new[] { 0.05, 0.1, 0.2, 0.5 })
        {
            var r = report.ByThreshold(threshold);
            _output.WriteLine($"< {threshold}: stop {string.Join("/", r.StopShare.Select(s => s.ToString("P0")))}, agree {r.Agree:P0}, moving at 3 {r.Unsettled:P0}, of them 4 changes {r.ExtraChanges:P0}");
        }
    }

    [Theory]
    [InlineData("0.05", 0.05, 2)]
    [InlineData("0", 0.0, 2)]
    [InlineData("0.1:3", 0.1, 3)]
    public void Exit_Option_Parses(string text, double threshold, int min)
    {
        var options = LoopExitOptions.Parse(text);
        Assert.Equal(threshold, options.Threshold);
        Assert.Equal(min, options.MinPasses);
        Assert.False(options.Exits(1, 0));
        Assert.False(new LoopExitOptions(0).Exits(3, 0));
    }

    [Fact]
    public void Relative_Change_And_Cosine()
    {
        Assert.Equal(0, LoopDepth.RelativeChange(new float[] { 1, 2 }, new float[] { 1, 2 }));
        Assert.Equal(0.5, LoopDepth.RelativeChange(new float[] { 2, 0 }, new float[] { 1, 0 }), 12);
        Assert.Equal(1, LoopDepth.Cosine(new float[] { 1, 2 }, new float[] { 2, 4 }), 12);
        Assert.Equal(0, LoopDepth.Cosine(new float[] { 1, 0 }, new float[] { 0, 3 }), 12);
    }
}
