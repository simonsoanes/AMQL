using System.Net;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// A cluster at FP16 and NVFP4 KV against the single engine at the same format (docs/tensor-parallel.md,
/// "KV formats across nodes"). Each node rounds its own heads' K and V to the format exactly as the single
/// engine does; what differs is the f32 value rounded, which differs by summation order (the partials are
/// summed in another order: ~1e-6 relative, the f32 KV tests' 2e-3 tolerance has room to spare). Where such
/// a difference crosses a rounding boundary the stored entry moves by one step of the format, which is the
/// same kind of change the format itself makes to every entry, on far fewer entries. So the cluster's
/// largest distance from the single engine at a format over a 700-token prompt and 8 steps is held to a
/// tenth of the format's own largest distance from f32 KV on the single engine over the same run, plus the
/// f32 tolerance.
/// <para>Routed experts turn a rounding-sized difference into a large one where two experts are all but
/// tied for a pick: the cluster then picks the other, and that row's output moves by far more than rounding
/// (and with it, if it is a prompt row, the keys and values of the layers after it, which later steps read).
/// So the comparison is made with the expert selection held equal: each engine's router scores and picks
/// are read at every routing (<see cref="GpuEngine.SelectionProbe"/>), the cluster is given the single
/// engine's picks wherever its own differ, and each such difference is checked to be a near tie: the single
/// engine's margin between the two swapped experts is below the cluster's perturbation of that margin, and
/// that perturbation is no larger than twice the largest router-score difference on the routings where the
/// two agreed (the run's own rounding). No plan is left out and node 0 is given exactly its staging beside
/// its share.</para>
/// </summary>
[Collection("gpu")]
public class TensorParallelKvFormatTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };

    private static double Diff(float[] a, float[] b) => a.Zip(b).Max(p => Math.Abs(p.First - p.Second));

    public static TheoryData<string, string, int> Shapes()
    {
        var data = new TheoryData<string, string, int>();
        foreach (var family in new[] { "qwen3", "qwen3_5-gdn", "llama-bias", "qwen3_moe", "mixtral", "gemma4-moe" })
        {
            foreach (var kv in new[] { "fp16", "nvfp4" })
            {
                data.Add(family, kv, 2);
                data.Add(family, kv, 3);
            }
        }
        return data;
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public async Task A_Cluster_Stores_The_Format_As_The_Single_Engine_Does(string family, string kv, int nodeCount)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            Assert.False(Environment.GetEnvironmentVariable("AMQL_TEST_REQUIRE_GPU") is "1", "no CUDA device");
            return;
        }
        string saved = GpuEngine.RequestedKvFormat;
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var (ids, _) = ArchZooTests.Golden(family);
        var prompt = Enumerable.Range(0, 700).Select(i => ids[(i * 7 + i / 50) % ids.Length]).ToArray();
        var nodes = new List<TpNode>();
        try
        {
            GpuEngine.RequestedKvFormat = "f32";
            using var s32 = new DecodeSession(plan, store);
            var e32 = s32.DeviceEngine()!;
            GpuEngine.RequestedKvFormat = kv;
            using var sk = new DecodeSession(plan, store);
            var ek = sk.DeviceEngine()!;
            Assert.Equal(kv, ek.KvFormat);
            e32.ExactPrefill = ek.ExactPrefill = true;

            long total = ShardPlanner.Build(plan, [long.MaxValue / 4],
                new ShardOptions { PlannedContext = 2048, KvFormat = kv, BytesOf = TpCluster.DeviceBytes(store) }).Bytes[0];
            long each = (long)(total * 1.3 / nodeCount);
            nodes.AddRange(Enumerable.Range(1, nodeCount - 1)
                .Select(_ => TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "k", Link = Tcp })));
            // The coordinator's staging buffers (ShardPlanner.StagingBytes, counted on node 0) on top of its share.
            long staging = ShardPlanner.StagingBytes(plan, nodeCount,
                new ShardOptions { ExchangeBytes = (long)GpuEngine.ChunkRowsFor(plan) * plan.HiddenSize * 4 });
            using var cluster = await TpCluster.FormAsync(containerDir,
                new TpClusterOptions { CoordinatorCapacityBytes = each + staging, Link = Tcp, KvFormat = kv },
                nodes.Select(n => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = each }).ToList(), "k", 2048);
            var tp = cluster.Engine;
            Assert.Equal(kv, tp.KvFormat);
            tp.ExactPrefill = true;

            var selection = new SelectionMatch();
            ek.SelectionProbe = selection.Single;
            tp.SelectionProbe = selection.Cluster;

            var a = tp.NewSequence();
            var b = ek.NewSequence();
            var c = e32.NewSequence();
            var lb = ek.Prefill(b, prompt);   // the single engine first: the cluster is given its picks
            var la = tp.Prefill(a, prompt);
            var lc = e32.Prefill(c, prompt);
            var gaps = new List<(string What, double Gap, double Format, double Scale)>();
            void Measure(string what)
            {
                gaps.Add((what, Diff(la, lb), Diff(lb, lc), Math.Max(1, lb.Max(Math.Abs))));
                output.WriteLine($"{what}: cluster {gaps[^1].Gap:G3} from one engine at {kv}; {kv} {gaps[^1].Format:G3} from f32 KV");
            }
            Measure("the prompt");
            int t = Sampler.ArgMax(lc);
            for (int s = 0; s < 8; s++)
            {
                lb = ek.Step(new[] { b }, [t])[0];
                la = tp.Step(new[] { a }, [t])[0];
                lc = e32.Step(new[] { c }, [t])[0];
                Measure($"step {s}");
                t = Sampler.ArgMax(lc);
            }
            ek.SelectionProbe = tp.SelectionProbe = null;

            // Every routing of the single engine was seen on the cluster, and every difference of selection was a near tie.
            selection.AssertMatched();
            foreach (var f in selection.Flips)
            {
                output.WriteLine($"near tie: layer {f.Layer} routing {f.Routing} row {f.Row}: expert {f.Lost} for {f.Gained}, " +
                    $"margin {f.Margin:E2} on one engine, perturbation {f.Perturbation:E2}; the cluster was given the single engine's picks");
            }
            output.WriteLine($"routings {selection.Routings}, rows {selection.Rows}: picks differed on {selection.Flips.Count} rows; " +
                $"largest router-score difference where they agreed {selection.Agreed:G3}");
            foreach (var f in selection.Flips)
            {
                Assert.True(f.Margin <= Math.Abs(f.Perturbation) && Math.Abs(f.Perturbation) <= 2 * selection.Agreed,
                    $"layer {f.Layer} routing {f.Routing} row {f.Row}: picks differ with a margin of {f.Margin:E2} on one engine against a " +
                    $"perturbation of {f.Perturbation:E2} (twice the largest where the picks agreed: {2 * selection.Agreed:E2}): not a near tie");
            }

            // The format's perturbation of the run's KV against the cluster's: both move the same stored
            // entries, so the run's largest of each is compared (a step's own sensitivity differs between
            // the two perturbations' directions).
            double format = gaps.Max(g => g.Format), worst = gaps.Max(g => g.Gap);
            double bound = 2e-3 * gaps.Max(g => g.Scale) + 0.1 * format;
            output.WriteLine($"largest: cluster {worst:G3}, the format {format:G3} ({worst / Math.Max(1e-9, format):G3} of it); bound {bound:G3}");
            Assert.True(worst <= bound, $"{family} {kv} over {nodeCount} nodes: {worst:G3} from the single engine, bound {bound:G3}");
            tp.Release(a);
            ek.Release(b);
            e32.Release(c);
        }
        finally
        {
            GpuEngine.RequestedKvFormat = saved;
            foreach (var n in nodes)
            {
                await n.DisposeAsync();
            }
        }
    }

    /// <summary>The single engine's routings, matched in order per layer by the cluster's: where the cluster's
    /// picks for a row are another set of experts, it is given the single engine's and the difference is kept.</summary>
    private sealed class SelectionMatch
    {
        private readonly Dictionary<int, List<ExpertRouting>> _single = new();
        private readonly Dictionary<int, int> _seen = new();

        public readonly List<(int Layer, int Routing, int Row, int Lost, int Gained, double Margin, double Perturbation)> Flips = new();
        public int Routings, Rows;
        public double Agreed;   // the largest router-score difference on rows whose picks agree

        public int[]? Single(ExpertRouting r)
        {
            AssertOwnTopK(r, "the single engine");
            (_single.TryGetValue(r.Layer, out var list) ? list : _single[r.Layer] = new()).Add(r);
            return null;
        }

        public int[]? Cluster(ExpertRouting c)
        {
            AssertOwnTopK(c, "the cluster");
            int n = _seen.TryGetValue(c.Layer, out var v) ? v : 0;
            _seen[c.Layer] = n + 1;
            Assert.True(_single.TryGetValue(c.Layer, out var list) && n < list.Count,
                $"layer {c.Layer}: the cluster routed {n + 1} times, the single engine {list?.Count ?? 0}");
            var s = list[n];
            Assert.True(s.Rows == c.Rows && s.Experts == c.Experts && s.TopK == c.TopK, $"layer {c.Layer} routing {n}: another shape");
            Routings++;
            int e = c.Experts, k = c.TopK;
            bool differ = false;
            for (int row = 0; row < c.Rows; row++)
            {
                Rows++;
                var sp = s.Picks.AsSpan(row * k, k).ToArray();
                var cp = c.Picks.AsSpan(row * k, k).ToArray();
                if (sp.Order().SequenceEqual(cp.Order()))
                {
                    for (int j = 0; j < e; j++)
                    {
                        Agreed = Math.Max(Agreed, Math.Abs(c.Scores[(long)row * e + j] - s.Scores[(long)row * e + j]));
                    }
                    continue;
                }
                differ = true;
                foreach (int lost in sp.Except(cp))
                {
                    foreach (int gained in cp.Except(sp))
                    {
                        double margin = s.Scores[(long)row * e + lost] - s.Scores[(long)row * e + gained];
                        double perturbation = (c.Scores[(long)row * e + lost] - s.Scores[(long)row * e + lost])
                                              - (c.Scores[(long)row * e + gained] - s.Scores[(long)row * e + gained]);
                        Flips.Add((c.Layer, n, row, lost, gained, margin, perturbation));
                    }
                }
            }
            return differ ? s.Picks : null;
        }

        public void AssertMatched()
        {
            foreach (var (layer, list) in _single)
            {
                int seen = _seen.TryGetValue(layer, out var v) ? v : 0;
                Assert.True(seen == list.Count, $"layer {layer}: the single engine routed {list.Count} times, the cluster's coordinator {seen}");
            }
        }

        // The picks are the top k of the scores computed on the host (up to float rounding in the kernel).
        private static void AssertOwnTopK(ExpertRouting r, string who)
        {
            int e = r.Experts, k = r.TopK;
            for (int row = 0; row < r.Rows; row++)
            {
                var scores = r.Scores.AsSpan(row * e, e).ToArray();
                var picks = r.Picks.AsSpan(row * k, k).ToArray();
                double lowest = picks.Min(p => scores[p]);
                double best = double.NegativeInfinity, size = 0;
                for (int j = 0; j < e; j++)
                {
                    size = Math.Max(size, Math.Abs(scores[j]));
                    if (!picks.Contains(j))
                    {
                        best = Math.Max(best, scores[j]);
                    }
                }
                Assert.True(picks.Distinct().Count() == k && lowest >= best - 1e-5 * (1 + size),
                    $"{who}, layer {r.Layer} row {row}: picks [{string.Join(",", picks)}] are not the top {k} of its scores");
            }
        }
    }
}
