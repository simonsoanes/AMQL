using System.Diagnostics;
using Amql.Inference;
using Amql.Vindex3;
using Xunit.Abstractions;

namespace Amql.Tests;

[Collection("gpu")]
public sealed class ExpertGenerationGpuTests(ITestOutputHelper output)
{
    [Fact]
    public void Native_expert_fork_matches_clean_load_and_survives_parent_disposal()
    {
        if (Environment.GetEnvironmentVariable("AMQL_TEST_EXPERT_MODEL") is not { } path) return;
        // The drafters read layers by their place in the whole stack, and only a group of it is kept here.
        string? drafting = Environment.GetEnvironmentVariable("AMQL_MTP");
        Environment.SetEnvironmentVariable("AMQL_MTP", "0");
        try { Run(path); }
        finally { Environment.SetEnvironmentVariable("AMQL_MTP", drafting); }
    }

    private void Run(string path)
    {
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store).With(null, null);
        // Compare the same device layout on both sides. A second copy of a
        // 12 GiB n-gram table otherwise spills to pinned host storage.
        var group = plan.Layers.Chunk(4).First(g => g.Length == 4 && g.All(l => l.Ngram is null));
        plan.Layers.Clear();
        plan.Layers.AddRange(group);
        var routed = plan.Layers[0].Ffn!.Routed!;
        var op = new OperandRef(routed.Router.ObjectId, $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}");
        var raw = store.ResolveRawFp4(op.ObjectId, op.TensorName, SegmentRead.Once)!.Value;
        Assert.False(raw.Mxfp4);
        var codes = (byte[])raw.Elements.Clone();
        codes[0] ^= 1;
        var entry = WeightPatchEntry.FromNative(op, store.ShapeOf(op.ObjectId, op.TensorName),
            new(codes, raw.Scales, raw.Global, raw.Rows, raw.Cols, raw.Elements,
                new Lazy<float[]>(() => throw new InvalidOperationException("Unexpected dense materialisation"))));
        var patch = WeightPatch.FromEntries([entry], keepStoredPrecision: true);
        var time = Stopwatch.StartNew();
        using var parent = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason) ?? throw new Exception(reason);
        double load = time.Elapsed.TotalMilliseconds;
        int[] prompt = [12, 44, 17, 25, 87, 87, 156, 24];
        var original = parent.Prefill(parent.NewSequence(), prompt);
        time.Restart();
        using var child = GpuEngine.TryCreate(plan, new WeightLoader(store, patch), out reason, parent) ?? throw new Exception(reason);
        double fork = time.Elapsed.TotalMilliseconds;
        output.WriteLine($"load_ms={load:F1} fork_ms={fork:F1} shared={child.SharedWeightBytes} private={child.WeightBytes - child.SharedWeightBytes}");
        Assert.True(child.SharesLiveWeights);
        // What the status API reports: mapped allocations when mapping is on, none when it is off.
        bool mapping = Environment.GetEnvironmentVariable("AMQL_EXPERT_VMM") != "0";
        Assert.Equal(mapping, parent.MapsExperts);
        Assert.Equal(mapping, parent.ExpertMappedCounts.Allocations > 0);
        Assert.Equal(mapping, child.ExpertMappedCounts.Allocations > 0);
        output.WriteLine($"mapped parent={parent.ExpertMappedCounts} child={child.ExpertMappedCounts}");
        Assert.Equal(original, parent.Prefill(parent.NewSequence(), prompt));
        var digests = child.WeightDigests();
        Assert.False(parent.WeightDigests().SequenceEqual(digests));
        parent.Dispose();
        Assert.False(child.SharesLiveWeights);
        using var clean = GpuEngine.TryCreate(plan, new WeightLoader(store, patch), out reason) ?? throw new Exception(reason);
        var expected = clean.WeightDigests();
        Assert.Equal(expected.Count, digests.Count);
        for (int i = 0; i < expected.Count; i++) Assert.True(expected[i] == digests[i], $"weight allocation {i}");
        Assert.Equal(clean.Prefill(clean.NewSequence(), prompt), child.Prefill(child.NewSequence(), prompt));
    }

    /// <summary>On the whole of a real container (<c>AMQL_TEST_EXPERT_AB</c>, skipped without it): its load, a prompt
    /// and plain decoding with the expert stacks in mapped blocks and in ordinary buffers, each loaded in turn in one
    /// process, and the same bits from both. <c>AMQL_TEST_EXPERT_AB_TEXT</c> is the prompt's text,
    /// <c>AMQL_TEST_EXPERT_AB_ROUNDS</c> the loads of each (3).</summary>
    [Fact]
    public void Mapped_and_ordinary_expert_memory_alternated_on_a_real_container()
    {
        if (Environment.GetEnvironmentVariable("AMQL_TEST_EXPERT_AB") is not { Length: > 0 } path) return;
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("AMQL_TEST_EXPERT_AB_ROUNDS"), out int n) ? n : 3;
        string? was = Environment.GetEnvironmentVariable("AMQL_EXPERT_VMM");
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var ids = Amql.Hf.HfTokenizer.FromTokenizerFile(Path.Combine(path, "tokenizer.json"))
            .EncodeToIds(File.ReadAllText(Environment.GetEnvironmentVariable("AMQL_TEST_EXPERT_AB_TEXT")!)).Take(8192).ToArray();
        var changed = new List<WeightPatchEntry>();
        var unchanged = new List<WeightPatchEntry>();
        foreach (var layer in plan.Layers)
        {
            if (layer.Ffn?.Routed is not { } routed) continue;
            var op = new OperandRef(routed.Router.ObjectId, $"{routed.ExpertDownPrefix}0.{routed.ExpertDownStem}");
            var raw = store.ResolveRawFp4(op.ObjectId, op.TensorName, SegmentRead.Once)!.Value;
            foreach (var (list, flip) in new[] { (changed, (byte)1), (unchanged, (byte)0) })
            {
                var codes = (byte[])raw.Elements.Clone();
                codes[0] ^= flip;
                list.Add(WeightPatchEntry.FromNative(op, store.ShapeOf(op.ObjectId, op.TensorName),
                    new(codes, raw.Scales, raw.Global, raw.Rows, raw.Cols, raw.Elements,
                        new Lazy<float[]>(() => throw new InvalidOperationException("Unexpected dense materialisation")))));
            }
        }
        var patch = WeightPatch.FromEntries(changed, keepStoredPrecision: true);
        var same = WeightPatch.FromEntries(unchanged, keepStoredPrecision: true);
        static long Free() => CudaShim.TryMemoryInfo(out long free, out _) ? free : 0;
        static double Median(List<double> v)
        {
            var sorted = v.Order().ToArray();
            return (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
        }
        var load = new[] { new List<double>(), new List<double>() };
        var prompt = new[] { new List<double>(), new List<double>() };
        var decode = new[] { new List<double>(), new List<double>() };
        var held = new[] { new List<double>(), new List<double>() };
        var last = new float[2][];
        try
        {
            for (int r = 0; r < 2 * rounds; r++)
            {
                int arm = r % 2;
                Environment.SetEnvironmentVariable("AMQL_EXPERT_VMM", arm == 1 ? "1" : "0");
                long before = Free();
                var time = Stopwatch.StartNew();
                using (var engine = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason) ?? throw new Exception(reason))
                {
                    load[arm].Add(time.Elapsed.TotalMilliseconds);
                    held[arm].Add((before - (Free())) / 1048576.0);
                    float[] logits = [];
                    for (int i = 0; i < 6; i++)   // the first reads the prompt cold
                    {
                        var seq = engine.NewSequence();
                        time.Restart();
                        logits = engine.Prefill(seq, ids);
                        if (i > 0) prompt[arm].Add(time.Elapsed.TotalMilliseconds);
                        // Plain decoding after the prompt, three times a load.
                        if (i >= 3)
                        {
                            time.Restart();
                            for (int t = 0; t < 192; t++)
                            {
                                int next = 0;
                                for (int v = 1; v < logits.Length; v++) if (logits[v] > logits[next]) next = v;
                                logits = engine.Step(new[] { seq }, new[] { next })[0];
                            }
                            decode[arm].Add(192000 / time.Elapsed.TotalMilliseconds);
                        }
                        engine.Release(seq);
                    }
                    last[arm] = logits;
                    // One expert changed in every layer, as a run that trains a few experts leaves them: what a
                    // generation beside this one would hold of its own, and the fork itself where that fits.
                    long needs = engine.EstimateGenerationBytes(patch), room = Free();
                    string forked = "not forked (no room)";
                    if (needs + (2048L << 20) < room)
                    {
                        // The same codes written again: the generation's own blocks and the tables it reads from
                        // this engine give this engine's bits.
                        using (var twin = GpuEngine.TryCreate(plan, new WeightLoader(store, same), out reason, engine) ?? throw new Exception(reason))
                        {
                            Assert.Equal(engine.NgramPlacements, twin.NgramPlacements);
                            Assert.Equal(engine.Prefill(engine.NewSequence(), ids.AsSpan(0, 512)), twin.Prefill(twin.NewSequence(), ids.AsSpan(0, 512)));
                        }
                        time.Restart();
                        using var child = GpuEngine.TryCreate(plan, new WeightLoader(store, patch), out reason, engine) ?? throw new Exception(reason);
                        forked = $"forked in {time.Elapsed.TotalMilliseconds:F0} ms, {(child.WeightBytes - child.SharedWeightBytes) >> 20} MiB of its own";
                        Assert.True(child.SharesLiveWeights);
                        // Every stack where this engine has it: none read again into host memory for want of room.
                        Assert.Equal(engine.ExpertPlacementCounts.DeviceStacks, child.ExpertPlacementCounts.DeviceStacks);
                        Assert.Equal(0, child.ExpertPlacementCounts.HostStacks);
                    }
                    output.WriteLine($"round {r / 2} {(arm == 1 ? "mapped" : "ordinary")}: a generation with {patch.Entries.Count} experts changed needs {needs >> 20} MiB, {room >> 20} MiB free: {forked}");
                    var placed = engine.ExpertPlacementCounts;
                    output.WriteLine($"round {r / 2} {(arm == 1 ? "mapped" : "ordinary")}: load {load[arm][^1]:F0} ms, held {held[arm][^1]:F0} MiB, " +
                        $"prompt {ids.Length * 1000 / Median(prompt[arm].TakeLast(5).ToList()):F0} tok/s, decode {Median(decode[arm].TakeLast(3).ToList()):F1} tok/s, " +
                        $"stacks {placed.DeviceStacks} on the device, {placed.HostStacks} in host memory, n-gram {string.Join("; ", engine.NgramPlacements)}");
                }
                // The blocks go back with the engine.
                long after = Free();
                Assert.True(before - after < 512L << 20, $"{(before - after) >> 20} MiB still held after the engine was let go");
            }
        }
        finally { Environment.SetEnvironmentVariable("AMQL_EXPERT_VMM", was); }
        for (int arm = 0; arm < 2; arm++)
        {
            output.WriteLine($"{(arm == 1 ? "mapped" : "ordinary")}: load median {Median(load[arm]):F0} ms, held {Median(held[arm]):F0} MiB, " +
                $"prompt median {ids.Length * 1000 / Median(prompt[arm]):F0} tok/s, decode median {Median(decode[arm]):F1} tok/s");
        }
        Assert.Equal(last[0], last[1]);
    }
}
