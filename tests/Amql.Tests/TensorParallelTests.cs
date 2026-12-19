using System.Net;
using System.Runtime.InteropServices;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Distributed;
using Amql.Merge;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Tensor parallelism (docs/tensor-parallel.md). The planner is pure and is held to its
/// rules here: every unit of every divisible operator on exactly one node, whole
/// operators whole, bytes in proportion to capacity, refusals with the numbers. Slicing
/// is checked against slices of full reads on small containers, BF16 and 4-bit, without
/// a GPU. The handshake is checked over loopback. The end-to-end tests (GPU) form clusters
/// of in-process nodes over loopback TCP and hold their logits to the single engine's.
/// </summary>
public class TensorParallelTests
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };

    // ── the planner ──────────────────────────────────────────────────────────

    private static OperandRef R(string name) => new("target.decoder_stack", name);

    /// <summary>A plan of the given shape: softmax attention layers (every
    /// <paramref name="linearEvery"/>th one linear attention instead, when set), dense FFNs
    /// (routed experts every <paramref name="routedEvery"/>th layer, when set).</summary>
    internal static ComponentOpPlan Synthetic(int layers = 8, int hidden = 1024, int heads = 16, int kv = 4, int headDim = 64, int inter = 4096,
        int linearEvery = 0, int routedEvery = 0, bool wholeAttention = false, int vocab = 32000, bool tied = false, int? tableRows = null)
    {
        NormOp N(string name, int width) => new() { Weight = R(name), Kind = NormType.RmsNorm, Eps = 1e-6, Width = width };
        var list = new List<LayerPlan>();
        for (int l = 0; l < layers; l++)
        {
            AttentionOp? attention = null;
            LinearAttentionOp? linear = null;
            if (linearEvery > 0 && l % linearEvery != linearEvery - 1)
            {
                linear = new LinearAttentionOp
                {
                    InProjQkv = R($"{l}.qkv"), InProjZ = R($"{l}.z"), InProjA = R($"{l}.a"), InProjB = R($"{l}.b"), Conv1d = R($"{l}.conv"),
                    ALog = R($"{l}.alog"), DtBias = R($"{l}.dt"), NormWeight = R($"{l}.gnorm"), OutProj = R($"{l}.out"),
                    NumKHeads = 4, HeadKDim = 64, NumVHeads = 8, HeadVDim = 64, ConvKernel = 4, HiddenSize = hidden, NormEps = 1e-6,
                };
            }
            else
            {
                attention = new AttentionOp
                {
                    NumQHeads = heads, NumKvHeads = kv, HeadDim = headDim, Position = new PositionNone(),
                    QProj = R($"{l}.q"), KProj = R($"{l}.k"), VProj = R($"{l}.v"), OProj = R($"{l}.o"),
                    QNorm = wholeAttention ? N($"{l}.qn", heads * headDim) : N($"{l}.qn", headDim),
                };
            }
            var ffn = routedEvery > 0 && l % routedEvery == 0
                ? new LayerFfn
                {
                    Routed = new RoutedFfnOp
                    {
                        Router = R($"{l}.router"), NumExperts = 8, TopK = 2, ExpertIntermediateSize = 512, HiddenSize = hidden,
                        Activation = Activation.Silu, RoutingPolicy = ExpertRoutingPolicy.SoftmaxThenSelect,
                        ExpertGatePrefix = $"{l}.experts.", ExpertUpPrefix = $"{l}.experts.", ExpertDownPrefix = $"{l}.experts.",
                    },
                }
                : new LayerFfn
                {
                    Dense = new DenseFfnOp
                    {
                        Up = R($"{l}.up"), Gate = R($"{l}.gate"), Down = R($"{l}.down"), Activation = Activation.Silu,
                        IntermediateSize = inter, HiddenSize = hidden,
                    },
                };
            list.Add(new LayerPlan
            {
                Attention = attention, LinearAttention = linear, Ffn = ffn,
                PreAttentionNorm = N($"{l}.ln1", hidden), PreFfnNorm = N($"{l}.ln2", hidden),
            });
        }
        return new ComponentOpPlan
        {
            ComponentId = "target",
            Embedding = new EmbeddingOp { Table = R("embed"), VocabSize = tableRows ?? vocab, HiddenSize = hidden },
            Layers = list,
            FinalNorm = N("norm", hidden),
            Output = new OutputOp
            {
                Projection = tied ? R("embed") : R("head"), VocabSize = vocab, HiddenSize = hidden, ReusesEmbedding = tied, TableRows = tableRows,
            },
        };
    }

    /// <summary>Every unit of every divisible operator on exactly one node, in contiguous
    /// ranges in node order; every whole operator on exactly one node; bytes within capacity.</summary>
    private static void AssertCovers(ComponentOpPlan model, ShardPlan plan)
    {
        Assert.Equal(model.Layers.Count, plan.Layers);
        foreach (var op in plan.Operators)
        {
            var shards = Enumerable.Range(0, plan.Nodes).Select(n => plan.Shard(op.Layer, op.Slot, n)).ToList();
            if (op.Divisible)
            {
                Assert.DoesNotContain(shards, s => s.Kind == ShardKind.Whole);
                int next = 0;
                foreach (var s in shards.Where(s => s.Holds))
                {
                    Assert.Equal(next, s.Start);
                    Assert.True(s.Count > 0);
                    next += s.Count;
                }
                Assert.Equal(op.Units, next);
            }
            else
            {
                Assert.Equal(1, shards.Count(s => s.Kind == ShardKind.Whole));
                Assert.Equal(plan.Nodes - 1, shards.Count(s => s.Kind == ShardKind.None));
            }
        }
        // Layers with no operator of a kind have none anywhere.
        for (int l = 0; l < plan.Layers; l++)
        {
            for (int n = 0; n < plan.Nodes; n++)
            {
                if (!plan.Operators.Any(o => o.Layer == l && !o.Ffn))
                {
                    Assert.False(plan.Mixer(l, n).Holds);
                }
            }
        }
        for (int n = 0; n < plan.Nodes; n++)
        {
            Assert.True(plan.Bytes[n] <= plan.Capacities[n], $"node {n} holds {plan.Bytes[n]} of {plan.Capacities[n]}");
        }
        Assert.Equal(plan.FixedBytes + plan.Operators.Sum(o => o.Bytes) + (plan.Head?.Operator.Bytes ?? 0), plan.Bytes.Sum());
        if (plan.Head is { } head)
        {
            // Every scored vocabulary row on exactly one node, in contiguous ranges in node order.
            int next = 0;
            for (int n = 0; n < plan.Nodes; n++)
            {
                var (start, count) = plan.HeadRows(n);
                if (count > 0)
                {
                    Assert.Equal(next, start);
                    next += count;
                }
            }
            Assert.Equal(head.Rows, next);
            Assert.Equal(model.Output!.VocabSize, head.Rows);
        }
    }

    public static TheoryData<int[]> CapacityShapes() => new()
    {
        { new[] { 1 } },
        { new[] { 1, 1 } },
        { new[] { 3, 1 } },
        { new[] { 1, 1, 1 } },
        { new[] { 4, 2, 1 } },
        { new[] { 7, 2, 3, 5 } },
        { new[] { 1, 1, 1, 1 } },
    };

    [Theory]
    [MemberData(nameof(CapacityShapes))]
    public void Planner_Places_Every_Unit_Once_In_Proportion(int[] shape)
    {
        var model = Synthetic();
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        // Room for the whole model and a fifth more, divided as the shape says.
        var capacities = shape.Select(s => (long)(total * 1.2 * s / shape.Sum())).ToArray();
        var plan = ShardPlanner.Build(model, capacities);
        AssertCovers(model, plan);
        // Only divisible operators: each node ends near its share of the total (within a
        // couple of units of the largest operator).
        long unit = plan.Operators.Max(o => o.UnitBytes);
        for (int n = 0; n < shape.Length; n++)
        {
            double target = (double)total * capacities[n] / capacities.Sum();
            Assert.True(Math.Abs(plan.Bytes[n] - target) <= 2.0 * unit * plan.Layers / shape.Length + total * 0.02,
                $"node {n}: {plan.Bytes[n]} bytes against a target of {target:F0}");
        }
    }

    // The first version's divisions alone (training's): routed experts whole.
    private static readonly ShardOptions FirstVersion = new() { Divisions = ShardDivisions.None };

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void Whole_Operators_Stay_Whole_And_Spread(int nodes)
    {
        var model = Synthetic(layers: 12, linearEvery: 4, routedEvery: 3);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4], FirstVersion).Bytes[0];
        var plan = ShardPlanner.Build(model, Enumerable.Repeat(total * 2 / nodes, nodes).ToArray(), FirstVersion);
        AssertCovers(model, plan);
        Assert.Contains(plan.Operators, o => !o.Divisible && !o.Ffn);   // linear attention
        Assert.Contains(plan.Operators, o => !o.Divisible && o.Ffn);    // routed experts
        Assert.DoesNotContain(plan.Operators, o => o.Experts);
        // With room to spare and the coordinator's fixed pieces, whole operators go to workers too.
        Assert.Contains(Enumerable.Range(1, nodes - 1), n => plan.Operators.Any(o => !o.Divisible &&
            (o.Ffn ? plan.Ffn(o.Layer, n) : plan.Mixer(o.Layer, n)).Kind == ShardKind.Whole));
    }

    // ── routed experts divided by expert ─────────────────────────────────────

    /// <summary>A plan of routed layers whose experts are large (16 of them, wide), beside a
    /// dense FFN every other one when <paramref name="hybrid"/>.</summary>
    private static ComponentOpPlan Routed(int layers = 4, int hidden = 1024, int experts = 16, int inter = 2048, bool hybrid = false, bool shared = false)
    {
        NormOp N(string name, int width) => new() { Weight = R(name), Kind = NormType.RmsNorm, Eps = 1e-6, Width = width };
        var list = new List<LayerPlan>();
        for (int l = 0; l < layers; l++)
        {
            list.Add(new LayerPlan
            {
                Attention = new AttentionOp
                {
                    NumQHeads = 16, NumKvHeads = 4, HeadDim = 64, Position = new PositionNone(),
                    QProj = R($"{l}.q"), KProj = R($"{l}.k"), VProj = R($"{l}.v"), OProj = R($"{l}.o"),
                },
                Ffn = new LayerFfn
                {
                    Routed = new RoutedFfnOp
                    {
                        Router = R($"{l}.router"), NumExperts = experts, TopK = 4, ExpertIntermediateSize = inter, HiddenSize = hidden,
                        Activation = Activation.Silu, RoutingPolicy = ExpertRoutingPolicy.SoftmaxThenSelect,
                        ExpertGatePrefix = $"{l}.experts.", ExpertUpPrefix = $"{l}.experts.", ExpertDownPrefix = $"{l}.experts.",
                        RouterScale = R($"{l}.router_scale"), ExpertScale = R($"{l}.expert_scale"),
                        Hybrid = hybrid && l % 2 == 0
                            ? new HybridFfn
                            {
                                Dense = new DenseFfnOp
                                {
                                    Up = R($"{l}.up"), Gate = R($"{l}.gate"), Down = R($"{l}.down"), Activation = Activation.Silu,
                                    IntermediateSize = 1000, HiddenSize = hidden,
                                },
                                DenseOut = N($"{l}.dense_out", hidden), RoutedIn = N($"{l}.routed_in", hidden), RoutedOut = N($"{l}.routed_out", hidden),
                            }
                            : null,
                        SharedExpert = shared
                            ? new DenseFfnOp
                            {
                                Up = R($"{l}.shared.up"), Gate = R($"{l}.shared.gate"), Down = R($"{l}.shared.down"), Activation = Activation.Silu,
                                IntermediateSize = 512, HiddenSize = hidden,
                            }
                            : null,
                        SharedExpertGate = shared ? R($"{l}.shared_gate") : null,
                    },
                },
                PreAttentionNorm = N($"{l}.ln1", hidden), PreFfnNorm = N($"{l}.ln2", hidden), PostFfnNorm = N($"{l}.ln3", hidden),
            });
        }
        return new ComponentOpPlan
        {
            ComponentId = "target",
            Embedding = new EmbeddingOp { Table = R("embed"), VocabSize = 32000, HiddenSize = hidden },
            Layers = list,
            FinalNorm = N("norm", hidden),
            Output = new OutputOp { Projection = R("head"), VocabSize = 32000, HiddenSize = hidden },
        };
    }

    [Fact]
    public void A_Coordinator_Offering_Nothing_Keeps_Its_Fixed_Pieces_And_No_Operator()
    {
        var model = Synthetic(layers: 12, linearEvery: 4, routedEvery: 3);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4], FirstVersion).Bytes[0];
        var plan = ShardPlanner.Build(model, [0, total * 2, total * 2], FirstVersion);
        AssertCovers(model, plan);
        Assert.Equal(plan.FixedBytes, plan.Bytes[0]);   // the embedding, head and norms alone
        Assert.True(plan.Bytes[1] > 0 && plan.Bytes[2] > 0);
        // Alone, a coordinator offering nothing still cannot hold the model.
        Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(model, [0], FirstVersion));
    }

    [Fact]
    public void An_Expert_Stack_Larger_Than_Any_Node_Now_Plans()
    {
        var model = Routed(layers: 2);
        var r = model.Layers[0].Ffn!.Routed!;
        long stack = 3L * r.NumExperts * r.ExpertIntermediateSize * r.HiddenSize * 2;   // gate, up, down: BF16
        long whole = ShardPlanner.Build(model, [long.MaxValue / 4], FirstVersion).Bytes[0];
        // Every node offers less than one layer's experts, together more than the model.
        long each = Math.Min(stack * 9 / 10, whole);
        int nodes = (int)(whole * 13 / 10 / each) + 1;
        var caps = Enumerable.Repeat(each, nodes).ToArray();
        Assert.True(stack > caps.Max());
        // Before: the routed FFN is one whole piece that fits on no node.
        var refused = Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(model, caps, FirstVersion));
        Assert.Contains("fits on no node", refused.Message);
        // Now: divided by expert, and every expert of every layer on exactly one node.
        var plan = ShardPlanner.Build(model, caps);
        AssertCovers(model, plan);
        for (int l = 0; l < plan.Layers; l++)
        {
            Assert.True(plan.ExpertsDivided(l));
            Assert.True(Enumerable.Range(0, nodes).Count(n => plan.Experts(l, n).Holds) >= 2, $"layer {l}'s experts are on one node");
            Assert.False(plan.Ffn(l, 0).Holds);   // no dense FFN beside them: the FFN slot is empty
        }
        Assert.Contains("experts", plan.Describe());
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void Divided_Experts_Add_Up_And_Plan_Deterministically(bool hybrid, bool shared)
    {
        var model = Routed(layers: 4, hybrid: hybrid, shared: shared);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        long[] caps = [total / 2, total / 3, total / 4];
        var a = ShardPlanner.Build(model, caps);
        var b = ShardPlanner.Build(model, caps);
        AssertCovers(model, a);
        Assert.Equal(a.Fingerprint, b.Fingerprint);
        Assert.Equal(a.Describe(), b.Describe());
        var back = ShardPlan.FromJson(a.ToJson());
        Assert.Equal(a.Fingerprint, back.Fingerprint);
        Assert.Equal(a.Describe(), back.Describe());
        Assert.Equal(ShardDivisions.All, back.Divisions);
        for (int l = 0; l < a.Layers; l++)
        {
            Assert.Equal(a.ExpertsDivided(l), back.ExpertsDivided(l));
            for (int n = 0; n < a.Nodes; n++)
            {
                Assert.Equal(a.Experts(l, n), back.Experts(l, n));
            }
        }
        // The divided plan differs from the first version's, and its bytes add up: the router and
        // the norms around the experts are the coordinator's fixed pieces.
        var first = ShardPlanner.Build(model, caps.Select(c => c * 2).ToArray(), FirstVersion);
        Assert.NotEqual(first.Fingerprint, ShardPlanner.Build(model, caps.Select(c => c * 2).ToArray()).Fingerprint);
        // The same bytes but the router's and the experts' scales, which the whole routed FFN's count
        // left out (they are small) and the coordinator's fixed pieces now count, and the shared
        // expert's gate, which now goes with the experts' first unit.
        long scales = model.Layers.Sum(lp => 1024L * 4 + lp.Ffn!.Routed!.NumExperts * 4 + (shared ? 1024L * 2 : 0));
        Assert.Equal(first.Bytes.Sum() + scales, ShardPlanner.Build(model, caps.Select(c => c * 2).ToArray()).Bytes.Sum());
        var routerBytes = model.Layers.Sum(lp => lp.Ffn!.Routed!.NumExperts * 1024L * 2 + 1024 * 4 + lp.Ffn.Routed.NumExperts * 4
            + (lp.Ffn.Routed.Hybrid is null ? 0 : 3 * 1024 * 4));
        // (Experts alone: with every division the head is divided too, and the embedding and head
        // leave the fixed pieces.)
        var expertsOnly = ShardPlanner.Build(model, caps, new ShardOptions { Divisions = ShardDivisions.Experts });
        Assert.Equal(first.FixedBytes + routerBytes, expertsOnly.FixedBytes);
        Assert.True(a.Head is not null && a.FixedBytes < expertsOnly.FixedBytes);
        // Each experts operator: units are experts; a shared expert goes with the first.
        foreach (var op in a.Operators.Where(o => o.Experts))
        {
            Assert.True(op.Divisible);
            Assert.Equal(16, op.Units);
            Assert.Equal(shared ? 3L * 512 * 1024 * 2 + 1024 * 2 : 0, op.FirstBytes);
            Assert.Equal(op.Bytes, Enumerable.Range(0, a.Nodes).Sum(n => a.Experts(op.Layer, n) is { Holds: true } s
                ? ShardPlanner.UnitsBytes(op, s.Start, s.Count) : 0));
        }
        // A dense FFN beside the experts is its own divisible operator in the FFN slot.
        Assert.Equal(hybrid ? 2 : 0, a.Operators.Count(o => o.Slot == ShardSlot.Ffn && o.Divisible));
        // A node's sliced plan: its experts as a stack of their own, nothing of the router.
        for (int n = 0; n < a.Nodes; n++)
        {
            var slice = ShardSlicer.Slice(model, a, n);
            for (int l = 0; l < a.Layers; l++)
            {
                var held = a.Experts(l, n);
                var routed = slice.Plan.Layers[l].Ffn?.Routed;
                Assert.Equal(held.Holds, routed is not null);
                if (routed is not null)
                {
                    Assert.True(routed.StackOnly);
                    Assert.Equal(held.Start, routed.FirstExpert);
                    Assert.Equal(held.Count, routed.NumExperts);
                    Assert.Null(routed.Hybrid);
                    Assert.Null(routed.RouterScale);
                    Assert.Equal(shared && held.Start == 0, routed.SharedExpert is not null);
                }
                Assert.Equal(a.Ffn(l, n).Holds, slice.Plan.Layers[l].Ffn?.Dense is not null);
                Assert.Equal(n == 0, slice.Plan.Layers[l].PreFfnNorm is not null);
                Assert.Equal(n == 0, slice.Plan.Layers[l].PostFfnNorm is not null);
            }
        }
    }

    [Fact]
    public void Training_Plans_Keep_Experts_Whole_As_Before()
    {
        // ShardDivisions.None: the routed FFN is one whole piece in the FFN slot, the plan's
        // text, fingerprint and JSON as the first version wrote them (no experts slot).
        var model = Routed(layers: 4, hybrid: true);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4], FirstVersion).Bytes[0];
        var plan = ShardPlanner.Build(model, [total, total], FirstVersion);
        Assert.Equal(ShardDivisions.None, plan.Divisions);
        Assert.All(plan.Operators.Where(o => o.Ffn), o => Assert.False(o.Divisible));
        Assert.DoesNotContain(plan.Operators, o => o.Experts);
        string json = plan.ToJson();
        Assert.DoesNotContain("\"Experts\"", json);
        Assert.DoesNotContain("\"Divisions\"", json);
        Assert.DoesNotContain("FirstBytes", json);
        Assert.Equal(plan.Fingerprint, ShardPlan.FromJson(json).Fingerprint);
        for (int l = 0; l < plan.Layers; l++)
        {
            Assert.False(plan.ExpertsDivided(l));
            Assert.Equal(1, Enumerable.Range(0, 2).Count(n => plan.Ffn(l, n).Kind == ShardKind.Whole));
        }
        Assert.Contains("layer  op     units", plan.Describe());
    }

    [Fact]
    public void An_Attention_Normed_Over_Every_Head_Is_Whole()
    {
        var model = Synthetic(layers: 2, wholeAttention: true);
        var plan = ShardPlanner.Build(model, [long.MaxValue / 8, long.MaxValue / 8]);
        AssertCovers(model, plan);
        Assert.All(plan.Operators.Where(o => !o.Ffn), o => Assert.False(o.Divisible));
        Assert.Contains("over every head", plan.Operators.First(o => !o.Ffn).What);
    }

    [Fact]
    public void A_Small_Node_Holds_None_Of_Some_Operators()
    {
        var model = Synthetic(layers: 8, kv: 2);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        var plan = ShardPlanner.Build(model, [total, total, total / 50]);
        AssertCovers(model, plan);
        Assert.Contains(plan.Operators, o => !(o.Ffn ? plan.Ffn(o.Layer, 2) : plan.Mixer(o.Layer, 2)).Holds);
        Assert.True(plan.Bytes[2] <= total / 50);
        Assert.True(plan.HoldsAny(2) || plan.Bytes[2] == 0);
    }

    [Fact]
    public void A_Node_With_No_Room_Gets_Nothing()
    {
        var model = Synthetic(layers: 4);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        var plan = ShardPlanner.Build(model, [total * 2, 0]);
        AssertCovers(model, plan);
        Assert.False(plan.HoldsAny(1));
        Assert.Empty(plan.Holders(0, ffn: false));
    }

    [Fact]
    public void A_Model_Too_Big_Fails_With_The_Numbers()
    {
        var model = Synthetic();
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        var e = Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(model, [total / 3, total / 3]));
        Assert.Contains("GB", e.Message);
        Assert.Contains("offer", e.Message);
        // The coordinator's fixed pieces must fit on the coordinator.
        var fixedTooBig = Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(model, [1000, total * 2]));
        Assert.Contains("coordinator", fixedTooBig.Message);
    }

    [Fact]
    public void A_Plan_Is_Deterministic_And_Round_Trips()
    {
        var model = Synthetic(layers: 6, linearEvery: 3, routedEvery: 2);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        long[] caps = [total / 2, total / 3, total / 4];
        var a = ShardPlanner.Build(model, caps);
        var b = ShardPlanner.Build(model, caps);
        Assert.Equal(a.Fingerprint, b.Fingerprint);
        Assert.Equal(a.Describe(), b.Describe());
        var back = ShardPlan.FromJson(a.ToJson());
        Assert.Equal(a.Fingerprint, back.Fingerprint);
        Assert.Equal(a.Describe(), back.Describe());
        // Another context, another plan (each node's KV share changes).
        var longer = ShardPlanner.Build(model, caps, new ShardOptions { PlannedContext = 16384 });
        Assert.NotEqual(a.Fingerprint, longer.Fingerprint);
        // A tampered assignment is refused.
        string json = a.ToJson().Replace("[1,", "[2,");
        if (json != a.ToJson())
        {
            Assert.ThrowsAny<Exception>(() => ShardPlan.FromJson(json));
        }
        Assert.Contains("node 2", a.Describe());
    }

    [Fact]
    public void FFN_Units_Are_32_Rows_With_A_Short_Last_One()
    {
        var model = Synthetic(layers: 2, inter: 100);
        var plan = ShardPlanner.Build(model, [long.MaxValue / 8, long.MaxValue / 8]);
        var ffn = plan.Operators.First(o => o.Ffn);
        Assert.Equal(4, ffn.Units);   // 32 + 32 + 32 + 4
        Assert.Throws<ArgumentException>(() => ShardPlanner.Build(model, [1L << 40], new ShardOptions { FfnUnitRows = 48 }));
    }

    // ── the head and the embedding, by vocabulary ───────────────────────────

    private static readonly ShardOptions FirstRound = new() { Divisions = 0 };

    [Fact]
    public void The_Head_Divides_In_Units_Of_1024_Rows_With_A_Short_Last_One()
    {
        var model = Synthetic(layers: 4, vocab: 32000 + 300);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        var plan = ShardPlanner.Build(model, [total / 2, total / 3, total / 3]);
        AssertCovers(model, plan);
        var head = Assert.IsType<ShardHead>(plan.Head);
        Assert.Equal(32, head.Operator.Units);   // 31 of 1,024 rows and one of 556
        Assert.Equal(1024, head.Operator.UnitRows);
        Assert.True(plan.HeadHolders().Any(), "the workers hold part of the head");
        // Its bytes are the table's (two bytes an element, the default count).
        Assert.Equal(32300L * 1024 * 2, head.Operator.Bytes);
        // Deterministic, round-trips, and printed.
        Assert.Equal(plan.Fingerprint, ShardPlanner.Build(model, [total / 2, total / 3, total / 3]).Fingerprint);
        var back = ShardPlan.FromJson(plan.ToJson());
        Assert.Equal(plan.Fingerprint, back.Fingerprint);
        Assert.Equal(plan.Describe(), back.Describe());
        Assert.Equal(plan.HeadRows(1), back.HeadRows(1));
        Assert.Contains("head", plan.Describe());
        Assert.True(plan.HoldsAny(1) && plan.HoldsAny(2));
    }

    [Fact]
    public void Without_The_Vocabulary_Division_The_Head_And_Embedding_Stay_On_The_Coordinator()
    {
        // Training passes no division: its plans are the first round's, fingerprints included.
        var model = Synthetic(layers: 6, linearEvery: 3, routedEvery: 2);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4], FirstRound).Bytes[0];
        var plan = ShardPlanner.Build(model, [total / 2, total / 3, total / 4], FirstRound);
        Assert.Null(plan.Head);
        Assert.Equal(OperatorShard.Whole, plan.HeadShard(0));
        Assert.Empty(plan.HeadHolders());
        Assert.Equal(2L * 32000 * 1024 * 2 + (6 * 2 + 1) * 1024 * 4, plan.FixedBytes);   // embedding, head, norms
        Assert.Contains("(embedding, head, norms)", plan.Describe());
        Assert.DoesNotContain("\"Head\"", plan.ToJson());
        Assert.Null(ShardPlan.FromJson(plan.ToJson()).Head);
        // The divided plan is another plan.
        Assert.NotEqual(plan.Fingerprint, ShardPlanner.Build(model, [total / 2, total / 3, total / 4]).Fingerprint);
    }

    [Fact]
    public void A_Table_Larger_Than_The_Coordinator_Now_Plans()
    {
        // A 256k vocabulary: embedding and head 0.5 GB each, the coordinator offering less than one.
        var model = Synthetic(layers: 4, vocab: 256 * 1024);
        long table = 256L * 1024 * 1024 * 2;
        long[] caps = [table / 4, 2 * table, 2 * table];
        var refused = Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(model, caps, FirstRound));
        Assert.Contains("coordinator", refused.Message);
        var plan = ShardPlanner.Build(model, caps);
        AssertCovers(model, plan);
        Assert.False(plan.Head!.EmbeddingOnDevice);   // its share has no room: rows read on the host
        Assert.Equal((4 * 2 + 1) * 1024 * 4, plan.FixedBytes);
        Assert.Contains("read on the host", plan.Describe());
        Assert.True(plan.Bytes[0] <= caps[0]);
        // Only a coordinator too small for the norms is refused.
        Assert.Throws<ShardPlanException>(() => ShardPlanner.Build(model, [1000, 3 * table, 3 * table]));
    }

    [Fact]
    public void An_Untied_Embedding_Is_On_The_Device_When_The_Coordinators_Share_Has_Room()
    {
        var model = Synthetic(layers: 4);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        var even = ShardPlanner.Build(model, [total, total]);
        Assert.True(even.Head!.EmbeddingOnDevice);
        Assert.Equal(32000L * 1024 * 2 + (4 * 2 + 1) * 1024 * 4, even.FixedBytes);
        Assert.Contains("lookups on the device", even.Describe());
        // A coordinator whose share is smaller than the table reads rows on the host.
        long embedding = 32000L * 1024 * 2;
        var small = ShardPlanner.Build(model, [embedding / 2, total, total]);
        Assert.False(small.Head!.EmbeddingOnDevice);
        AssertCovers(model, small);
    }

    [Fact]
    public void A_Tied_Table_Is_The_Heads_Rows_And_A_Padded_One_Scores_Its_First_Rows()
    {
        var tied = Synthetic(layers: 2, vocab: 4000, tied: true, tableRows: 4096);
        long total = ShardPlanner.Build(tied, [long.MaxValue / 4]).Bytes[0];
        var plan = ShardPlanner.Build(tied, [total, total]);
        AssertCovers(tied, plan);
        var head = plan.Head!;
        Assert.False(head.EmbeddingOnDevice);
        Assert.Equal((2 * 2 + 1) * 1024 * 4, plan.FixedBytes);   // the table is counted once, in the head
        Assert.Equal(4, head.Operator.Units);                   // 4,000 scored rows: 3 x 1,024 + 928
        Assert.Equal(4000L * 1024 * 2, head.Operator.Bytes);    // the padding rows are in no unit
        var (s1, c1) = plan.HeadRows(1);
        Assert.Equal(4000, s1 + c1);
        // Each holder reads its rows of the one table.
        var slice = ShardSlicer.Slice(tied, plan, 1);
        Assert.Equal(new TensorSlice(false, s1, c1), slice.Slices[R("embed")]);
        Assert.Equal(c1, slice.Plan.Output!.VocabSize);
        Assert.Null(slice.Plan.Embedding);
        Assert.Null(slice.Plan.Output.Multiplier);
    }

    [Fact]
    public void A_Head_Whose_Rows_Cannot_Be_Cut_Stays_Whole_With_The_Reason()
    {
        var model = Synthetic(layers: 2);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        var refusing = ShardPlanner.Build(model, [total, total], new ShardOptions
        {
            SliceRefusal = (operand, slice) => operand == R("head") ? $"'{operand.TensorName}' cannot be cut by rows" : null,
        });
        AssertCovers(model, refusing);
        Assert.Null(refusing.Head);
        Assert.Contains("cannot be cut by rows", refusing.HeadWhole);
        Assert.Contains("the head is whole: 'head' cannot be cut by rows", refusing.Describe());
        // As the first round plans it, fixed pieces and all; the reason survives the JSON.
        var first = ShardPlanner.Build(model, [total, total], FirstRound);
        Assert.Equal(first.Fingerprint, refusing.Fingerprint);
        Assert.Equal(first.FixedBytes, refusing.FixedBytes);
        Assert.Equal(refusing.Describe(), ShardPlan.FromJson(refusing.ToJson()).Describe());
        // Every cut asked is a row cut of a unit.
        var asked = new List<TensorSlice>();
        ShardPlanner.Build(model, [total, total], new ShardOptions { SliceRefusal = (o, s) => { if (o == R("head")) { asked.Add(s); } return null; } });
        Assert.Equal(32, asked.Count);   // 31 of 1,024 rows, one of 256
        Assert.All(asked, s => Assert.False(s.Columns));
        Assert.Equal(256, asked[^1].Count);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]   // more nodes than key heads: some hold none of a layer
    public void Linear_Attention_Divides_By_Key_Heads(int nodes)
    {
        var model = Synthetic(layers: 8, linearEvery: 4);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        var plan = ShardPlanner.Build(model, Enumerable.Repeat(total * 2 / nodes, nodes).ToArray());
        AssertCovers(model, plan);
        var linear = plan.Operators.Where(o => !o.Ffn && model.Layers[o.Layer].LinearAttention is not null).ToList();
        Assert.NotEmpty(linear);
        Assert.All(linear, o =>
        {
            Assert.True(o.Divisible);
            Assert.Equal(4, o.Units);   // key heads, each with its two value heads
            Assert.Contains("key heads", o.What);
        });
        if (nodes > 4)
        {
            Assert.Contains(linear, o => Enumerable.Range(0, nodes).Any(n => !plan.Mixer(o.Layer, n).Holds));
        }
        // Each holder's sliced plan has its heads; its state follows (the engine sizes it from these).
        for (int n = 0; n < nodes; n++)
        {
            var shard = ShardSlicer.Slice(model, plan, n);
            foreach (var o in linear)
            {
                var s = plan.Mixer(o.Layer, n);
                var held = shard.Plan.Layers[o.Layer].LinearAttention;
                Assert.Equal(s.Holds ? s.Count : 0, held?.NumKHeads ?? 0);
                Assert.Equal(s.Holds ? 2 * s.Count : 0, held?.NumVHeads ?? 0);
            }
        }
    }

    [Fact]
    public void Linear_Attention_Slices_Are_Its_Heads_Rows_Channels_And_Columns()
    {
        var lin = Synthetic(layers: 1, linearEvery: 2).Layers[0].LinearAttention!;
        // Key heads 1 and 2 of 4 (64 wide), value heads 2..5 of 8 (64 wide), conv taps 4.
        var slices = ShardSlicer.LinearSlices(lin, 1, 2).ToDictionary(p => p.Operand, p => p.Slice);
        int keyDim = lin.KeyDim;
        Assert.Equal(new TensorSlice(false, [new(64, 128), new(keyDim + 64, 128), new(2 * keyDim + 128, 256)]), slices[lin.InProjQkv]);
        Assert.Equal(new TensorSlice(false, 128, 256), slices[lin.InProjZ]);
        Assert.Equal(new TensorSlice(false, 2, 4), slices[lin.InProjA]);
        Assert.Equal(new TensorSlice(false, 2, 4), slices[lin.InProjB]);
        Assert.Equal(new TensorSlice(false, 2, 4), slices[lin.ALog]);
        Assert.Equal(new TensorSlice(false, 2, 4), slices[lin.DtBias]);
        Assert.Equal(new TensorSlice(false, [new(64 * 4, 128 * 4), new((keyDim + 64) * 4, 128 * 4), new((2 * keyDim + 128) * 4, 256 * 4)]),
            slices[lin.Conv1d]);
        Assert.Equal(new TensorSlice(true, 128, 256), slices[lin.OutProj]);
        Assert.False(slices.ContainsKey(lin.NormWeight));
        // Every head: one range (adjacent ranges are joined).
        Assert.Equal(new TensorSlice(false, 0, lin.ConvDim), ShardSlicer.LinearSlices(lin, 0, 4).First().Slice);
        Assert.Throws<InvalidOperationException>(() => slices[lin.InProjQkv].Start);
        Assert.Equal(512, slices[lin.InProjQkv].Count);
        Assert.Equal(2 * keyDim + 128 + 5, slices[lin.InProjQkv].At(128 + 128 + 5));
    }

    [Fact]
    public void Linear_Attention_Stays_Whole_When_Not_Allowed_Or_A_Cut_Cannot_Be_Taken()
    {
        var model = Synthetic(layers: 4, linearEvery: 2);
        long total = ShardPlanner.Build(model, [long.MaxValue / 4]).Bytes[0];
        long[] caps = [total, total];
        // Not allowed (training's plans): whole, named exactly as before the division.
        var none = ShardPlanner.Build(model, caps, new ShardOptions { Divisions = 0 });
        AssertCovers(model, none);
        Assert.All(none.Operators.Where(o => !o.Ffn && model.Layers[o.Layer].LinearAttention is not null), o =>
        {
            Assert.False(o.Divisible);
            Assert.Equal("linear attention", o.What);
        });
        // A cut the stored format cannot take: whole, the reason printed with the plan.
        var refusing = ShardPlanner.Build(model, caps, new ShardOptions
        {
            SliceRefusal = (operand, slice) => slice.Columns ? $"'{operand.TensorName}' cannot be cut by columns" : null,
        });
        AssertCovers(model, refusing);
        var whole = refusing.Operators.Where(o => !o.Ffn && model.Layers[o.Layer].LinearAttention is not null).ToList();
        Assert.All(whole, o => Assert.False(o.Divisible));
        Assert.Contains("cannot be cut by columns", refusing.Describe());
        // The same bytes either way: only where they go differs.
        Assert.Equal(none.Bytes.Sum(), refusing.Bytes.Sum());
        Assert.Equal(none.Bytes.Sum(), ShardPlanner.Build(model, caps).Bytes.Sum());
    }

    // ── slicing ──────────────────────────────────────────────────────────────

    private static string Encode(TempDir dir, string family, string name = "c")
    {
        string containerDir = Path.Combine(dir.Path, name);
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        return containerDir;
    }

    /// <summary>A plan that splits every divisible operator over the nodes (equal capacities).</summary>
    private static ShardPlan Split(ComponentOpPlan plan, OperandStore store, int nodes)
    {
        var options = new ShardOptions { BytesOf = TpCluster.DeviceBytes(store), PlannedContext = 256 };
        long total = ShardPlanner.Build(plan, [long.MaxValue / 4], options).Bytes[0];
        return ShardPlanner.Build(plan, Enumerable.Repeat(total, nodes).ToArray(), options);
    }

    /// <summary>A slice taken from the whole tensor's values: its row ranges (or each row's
    /// column ranges) one after another. A 1-D vector is one row (its slice's ranges are elements).</summary>
    internal static T[] Cut<T>(T[] full, int rows, int cols, TensorSlice s)
    {
        var cut = new List<T>();
        if (!s.Columns)
        {
            foreach (var r in s.Ranges)
            {
                cut.AddRange(full.AsSpan(r.Start * cols, r.Count * cols).ToArray());
            }
            return [.. cut];
        }
        for (int row = 0; row < rows; row++)
        {
            foreach (var r in s.Ranges)
            {
                cut.AddRange(full.AsSpan(row * cols + r.Start, r.Count).ToArray());
            }
        }
        return [.. cut];
    }

    /// <summary>A slice of a vector's elements.</summary>
    internal static T[] CutVector<T>(T[] full, TensorSlice s) => Cut(full, 1, 1, new TensorSlice(false, s.Ranges));

    /// <summary>A slice of stored bytes, <paramref name="perByte"/> elements a byte along the
    /// columns (2 for 4-bit elements, the block size for their scales): row ranges are whole
    /// rows of <paramref name="rowBytes"/>; column ranges are those elements' bytes of each row.</summary>
    internal static byte[] CutBytes(byte[] full, int rows, int rowBytes, TensorSlice s, int perByte)
    {
        if (!s.Columns)
        {
            return Cut(full, rows, rowBytes, s);
        }
        return Cut(full, rows, rowBytes, new TensorSlice(true, s.Ranges.Select(r => new SliceRange(r.Start / perByte, r.Count / perByte))));
    }

    [Theory]
    [InlineData("qwen3", 2)]
    [InlineData("qwen3", 3)]
    [InlineData("qwen3_5-gdn", 2)]   // the output gate: [q | gate] rows per head
    [InlineData("llama-bias", 2)]    // biases sliced with their rows, O's added once
    public void A_Shard_Reads_Exactly_Its_Slices(string family, int nodes)
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, family);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, "target", store);
        var plan = Split(full, store, nodes);
        var weights = new WeightLoader(store);
        int sliced = 0;
        for (int node = 0; node < nodes; node++)
        {
            var shard = ShardSlicer.Slice(full, plan, node);
            var loader = weights.WithSlices(shard.Slices);
            foreach (var (operand, slice) in shard.Slices)
            {
                var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
                var all = store.ResolveWidened(operand).Values;
                bool conv = full.Layers.Any(l => l.LinearAttention?.Conv1d == operand);
                if (shape.Length == 1 || conv)
                {
                    // Vectors, and a conv weight read as its channels' taps.
                    Assert.Equal(CutVector(all, slice), loader.Vector(operand, slice.Count));
                    continue;
                }
                int rows = (int)shape[0], cols = (int)shape[1];
                int sr = slice.Columns ? rows : slice.Count, sc = slice.Columns ? slice.Count : cols;
                var reads = loader.ReadAsDevice(operand, sr, sc);
                Assert.Equal(Cut(all, rows, cols, slice), reads.Values);
                if (reads.StoredBf16 is { } bits)
                {
                    var widened = new float[bits.Length / 2];
                    for (int i = 0; i < widened.Length; i++)
                    {
                        widened[i] = BitConverter.Int32BitsToSingle(BitConverter.ToUInt16(bits, 2 * i) << 16);
                    }
                    Assert.Equal(reads.Values, widened);
                }
                sliced++;
            }
            // The sliced plan: fewer heads and narrower FFNs, as the shard says.
            for (int l = 0; l < full.Layers.Count; l++)
            {
                if (plan.Mixer(l, node) is { Kind: ShardKind.Range } m && full.Layers[l].Attention is { } a)
                {
                    Assert.Equal(m.Count, shard.Plan.Layers[l].Attention!.NumKvHeads);
                    Assert.Equal(m.Count * a.NumQHeads / a.NumKvHeads, shard.Plan.Layers[l].Attention!.NumQHeads);
                    Assert.Equal(m.Start == 0 ? a.OBias : null, shard.Plan.Layers[l].Attention!.OBias);
                }
                if (plan.Mixer(l, node) is { Kind: ShardKind.Range } lm && full.Layers[l].LinearAttention is { } lin)
                {
                    var held = shard.Plan.Layers[l].LinearAttention!;
                    Assert.Equal(lm.Count, held.NumKHeads);
                    Assert.Equal(lm.Count * lin.NumVHeads / lin.NumKHeads, held.NumVHeads);
                    // Its q, k and v rows (one range when it holds every head).
                    Assert.Equal(lm.Count == lin.NumKHeads ? 1 : 3, shard.Slices[lin.InProjQkv].Ranges.Count);
                    Assert.False(shard.Slices.ContainsKey(lin.NormWeight));       // whole on every holder
                }
                if (plan.Ffn(l, node) is { Kind: ShardKind.None })
                {
                    Assert.Null(shard.Plan.Layers[l].Ffn);
                }
            }
            Assert.Equal(node == 0, shard.Plan.Embedding is not null);
        }
        Assert.True(sliced > 0);
    }

    [Theory]
    [InlineData(Fp4Format.Nvfp4, "qwen3")]
    [InlineData(Fp4Format.Mxfp4, "qwen3")]
    [InlineData(Fp4Format.Nvfp4, "qwen3_5-gdn")]   // a linear attention's three row ranges of one tensor
    public void A_4_Bit_Shard_Reads_Its_Elements_And_Block_Scales(Fp4Format format, string family)
    {
        using var dir = new TempDir();
        string source = Encode(dir, family);
        string quantised = Path.Combine(dir.Path, "q");
        QuantiseContainer.Transform(source, quantised, new QuantiseOptions(format) { Rounding = Fp4Rounding.Nearest });
        using var container = Vindex3Container.Open(quantised);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, "target", store);
        var plan = Split(full, store, 2);
        var weights = new WeightLoader(store);
        int block = format == Fp4Format.Nvfp4 ? 16 : 32;
        int checkedFp4 = 0;
        for (int node = 0; node < 2; node++)
        {
            var shard = ShardSlicer.Slice(full, plan, node);
            var loader = weights.WithSlices(shard.Slices);
            foreach (var (operand, slice) in shard.Slices)
            {
                if (store.ResolveRawFp4(operand.ObjectId, operand.TensorName) is not { } raw)
                {
                    continue;
                }
                int rows = raw.Rows, cols = raw.Cols;
                int sr = slice.Columns ? rows : slice.Count, sc = slice.Columns ? slice.Count : cols;
                if (slice.Columns && slice.Ranges.Any(r => r.Start % block != 0 || r.Count % block != 0))
                {
                    Assert.Throws<UnsupportedOperatorException>(() => loader.ReadAsDevice(operand, sr, sc));
                    continue;
                }
                var reads = loader.ReadAsDevice(operand, sr, sc);
                Assert.Equal(CutBytes(raw.Elements, rows, cols / 2, slice, 2), reads.Fp4Elements);
                Assert.Equal(CutBytes(raw.Scales, rows, cols / block, slice, block), reads.Fp4Scales);
                // The decoded values are the full tensor's decoded values, cut.
                Assert.Equal(Cut(store.ResolveWidened(operand).Values, rows, cols, slice), reads.Values);
                checkedFp4++;
            }
        }
        Assert.True(checkedFp4 > 0);
    }

    private static int[] Bits(float[] values) => values.Select(BitConverter.SingleToInt32Bits).ToArray();

    /// <summary>
    /// A slice of several ranges, rows or columns, of every stored form the loader serves —
    /// BF16 (its stored bits, read straight into one allocation), f32, raw NVFP4 and MXFP4
    /// (elements and block scales; the direct read and the managed one), block-scaled FP8,
    /// BF16 and f32 under a patch, a vector and a 3-D conv weight read as a vector — equals the
    /// same rows or columns taken from the whole tensor's read, bit for bit.
    /// </summary>
    [Fact]
    public void A_Slice_Of_Several_Ranges_Is_Those_Rows_And_Columns_Of_The_Whole_In_Every_Stored_Form()
    {
        using var dir = new TempDir();
        const string stack = "target.decoder_stack";
        const int rows = 40, cols = 128;
        var spec = SyntheticModel.BuildSpec(new Dims());
        var rng = new Random(11);
        byte[] Bytes(long n, byte mask = 0xff)
        {
            var b = new byte[n];
            rng.NextBytes(b);
            for (int i = 0; i < b.Length; i++)
            {
                b[i] &= mask;
            }
            return b;
        }
        float[] Floats(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var tensors = spec.Representations.Single(r => r.ObjectId == stack).Tensors;
        var bf16 = new byte[rows * cols * 2];
        for (int i = 0; i < rows * cols; i++)
        {
            ushort v = (ushort)(rng.Next(0, 0x10000) & 0xBFFF);   // finite
            bf16[2 * i] = (byte)v;
            bf16[2 * i + 1] = (byte)(v >> 8);
        }
        tensors.Add(new NamedTensorData { Name = "tp.bf16", Dtype = Amql.Safetensors.Dtype.BF16, Shape = [rows, cols], Data = bf16 });
        tensors.Add(new NamedTensorData { Name = "tp.f32", Dtype = Amql.Safetensors.Dtype.F32, Shape = [rows, cols], Data = SyntheticModel.ToBytes(Floats(rows * cols)) });
        tensors.Add(new NamedTensorData { Name = "tp.nvfp4", Dtype = Amql.Safetensors.Dtype.FP4, Shape = [rows, cols], Data = Bytes(rows * cols / 2) });
        tensors.Add(new NamedTensorData { Name = "tp.nvfp4_scale", Dtype = Amql.Safetensors.Dtype.F8_E4M3, Shape = [rows, cols / 16], Data = Bytes(rows * cols / 16, 0x77) });
        tensors.Add(new NamedTensorData { Name = "tp.nvfp4_scale_2", Dtype = Amql.Safetensors.Dtype.F32, Shape = [1], Data = SyntheticModel.ToBytes([0.375f]) });
        tensors.Add(new NamedTensorData { Name = "tp.mxfp4", Dtype = Amql.Safetensors.Dtype.FP4, Shape = [rows, cols], Data = Bytes(rows * cols / 2) });
        tensors.Add(new NamedTensorData
        {
            Name = "tp.mxfp4_scale", Dtype = Amql.Safetensors.Dtype.U8, Shape = [rows, cols / 32],
            Data = Bytes(rows * cols / 32, 0x07).Select(b => (byte)(b + 120)).ToArray(),
        });
        tensors.Add(new NamedTensorData { Name = "tp.vec", Dtype = Amql.Safetensors.Dtype.F32, Shape = [rows], Data = SyntheticModel.ToBytes(Floats(rows)) });
        tensors.Add(new NamedTensorData { Name = "tp.conv", Dtype = Amql.Safetensors.Dtype.F32, Shape = [24, 1, 4], Data = SyntheticModel.ToBytes(Floats(96)) });
        string root = Path.Combine(dir.Path, "synthetic");
        ContainerEncoder.Encode(root, spec);
        using var container = Vindex3Container.Open(root);
        using var store = container.CreateOperandStore();
        OperandRef Op(string name) => new(stack, name);

        var rowRanges = new TensorSlice(false, [new(1, 3), new(8, 5), new(39, 1)]);
        var colRanges = new TensorSlice(true, [new(32, 32), new(96, 32)]);   // on 4-bit block boundaries (16 and 32)
        var patch = WeightPatch.FromEntries(new[] { "tp.bf16", "tp.f32" }.Select(n =>
            new WeightPatchEntry(stack, n, [rows, cols], Enumerable.Range(0, rows * cols).Select(i => 0.01f * MathF.Sin(i)).ToArray())).ToList());
        var storedRawFp4 = typeof(WeightLoader).GetMethod("StoredRawFp4",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        int compared = 0, direct = 0;
        // A LoRA's patch keeps a BF16 matrix BF16 (rounded after the delta): a slice of it is held so too.
        var keep = WeightPatch.FromEntries(patch.Entries, keepStoredPrecision: true);
        foreach (var (name, under) in new[] { ("tp.bf16", 0), ("tp.f32", 0), ("tp.nvfp4", 0), ("tp.mxfp4", 0), ("tp.bf16", 1), ("tp.f32", 1), ("tp.bf16", 2) })
        {
            var op = Op(name);
            var loader = new WeightLoader(store, under switch { 1 => patch, 2 => keep, _ => null });
            var whole = loader.ReadAsDevice(op, rows, cols);
            if (under == 2)
            {
                Assert.NotNull(loader.DeviceValues(op, rows, cols).Bf16);
            }
            foreach (var slice in new[] { rowRanges, colRanges })
            {
                var cut = loader.WithSlices(new Dictionary<OperandRef, TensorSlice> { [op] = slice });
                Assert.Null(cut.SliceRefusal(op, slice));
                int sr = slice.Columns ? rows : slice.Count, sc = slice.Columns ? slice.Count : cols;
                var reads = cut.ReadAsDevice(op, sr, sc);
                Assert.Equal(Bits(Cut(whole.Values, rows, cols, slice)), Bits(reads.Values));
                if (under == 2)
                {
                    Assert.NotNull(cut.DeviceValues(op, sr, sc).Bf16);   // held as BF16, as the whole matrix is
                }
                if (whole.StoredBf16 is { } bits)
                {
                    // The bytes read straight to the device: the stored bits of those rows or columns.
                    var all = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(bits).ToArray();
                    var got = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(reads.StoredBf16!).ToArray();
                    Assert.Equal(Cut(all, rows, cols, slice), got);
                    direct++;
                }
                if (whole.Fp4Elements is { } elements)
                {
                    int block = name == "tp.mxfp4" ? 32 : 16;
                    Assert.Equal(CutBytes(elements, rows, cols / 2, slice, 2), reads.Fp4Elements);
                    Assert.Equal(CutBytes(whole.Fp4Scales!, rows, cols / block, slice, block), reads.Fp4Scales);
                    // The managed read (a segment that does not read directly) cuts the same bytes.
                    var managed = ((byte[], byte[], float, bool, int, int))storedRawFp4.Invoke(cut, [op])!;
                    Assert.Equal(reads.Fp4Elements, managed.Item1);
                    Assert.Equal(reads.Fp4Scales, managed.Item2);
                    Assert.Equal((sr, sc), (managed.Item5, managed.Item6));
                    if (store.ReadsDirect(stack, name))
                    {
                        direct++;
                    }
                }
                compared++;
            }
        }
        Assert.Equal(14, compared);
        Assert.True(direct > 0 || !SegmentIo.Direct, "no direct read was exercised");

        // Vectors: elements of the vector; a conv weight [channels, 1, taps] by its channels' taps.
        var plain = new WeightLoader(store);
        var vec = store.ResolveWidened(Op("tp.vec")).Values;
        Assert.Equal(Bits(CutVector(vec, rowRanges)),
            Bits(plain.WithSlices(new Dictionary<OperandRef, TensorSlice> { [Op("tp.vec")] = rowRanges }).Vector(Op("tp.vec"), rowRanges.Count)));
        var convSlice = new TensorSlice(false, [new(2 * 4, 3 * 4), new(10 * 4, 5 * 4)]);
        var conv = store.ResolveWidened(Op("tp.conv")).Values;
        Assert.Equal(Bits(CutVector(conv, convSlice)),
            Bits(plain.WithSlices(new Dictionary<OperandRef, TensorSlice> { [Op("tp.conv")] = convSlice }).Vector(Op("tp.conv"), convSlice.Count)));

        // A cut a 4-bit format cannot take is known before any read.
        var offBlock = new TensorSlice(true, [new(0, 16), new(40, 8)]);
        Assert.Contains("block", plain.SliceRefusal(Op("tp.mxfp4"), offBlock));
        Assert.Contains("block", plain.SliceRefusal(Op("tp.nvfp4"), offBlock));
        Assert.Null(plain.SliceRefusal(Op("tp.bf16"), offBlock));
        Assert.Throws<UnsupportedOperatorException>(() =>
            plain.WithSlices(new Dictionary<OperandRef, TensorSlice> { [Op("tp.nvfp4")] = offBlock }).ReadAsDevice(Op("tp.nvfp4"), rows, offBlock.Count));

        // Block-scaled FP8 (widened on the managed path), several row and column ranges.
        string fp8Dir = QuantisedCheckpointTests.Encode(dir);
        using var fp8Container = Vindex3Container.Open(fp8Dir);
        using var fp8Store = fp8Container.CreateOperandStore();
        var q = new OperandRef("target.decoder_stack", "3.self_attn.q_proj.weight");
        Assert.Equal(Amql.Safetensors.Dtype.F8_E4M3, fp8Store.DtypeOf(q.ObjectId, q.TensorName));
        var shape = fp8Store.ShapeOf(q.ObjectId, q.TensorName);
        int fr = (int)shape[0], fc = (int)shape[1];
        var fp8Whole = new WeightLoader(fp8Store).ReadAsDevice(q, fr, fc).Values;
        foreach (var slice in new[]
        {
            new TensorSlice(false, [new(0, 2), new(5, 3), new(fr - 1, 1)]),
            new TensorSlice(true, [new(0, fc / 4), new(fc / 2, fc / 4)]),
        })
        {
            var cut = new WeightLoader(fp8Store).WithSlices(new Dictionary<OperandRef, TensorSlice> { [q] = slice });
            int sr = slice.Columns ? fr : slice.Count, sc = slice.Columns ? slice.Count : fc;
            Assert.Equal(Bits(Cut(fp8Whole, fr, fc, slice)), Bits(cut.ReadAsDevice(q, sr, sc).Values));
        }
    }

    [Fact]
    public void A_Patch_Is_Sliced_With_Its_Tensor()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, "target", store);
        var attn = full.Layers[0].Attention!;
        var ffn = full.Layers[0].Ffn!.Dense!;
        var entries = new List<WeightPatchEntry>();
        foreach (var operand in new[] { attn.QProj, attn.OProj, ffn.Down })
        {
            var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
            var delta = Enumerable.Range(0, (int)(shape[0] * shape[1])).Select(i => (float)Math.Sin(i)).ToArray();
            entries.Add(new WeightPatchEntry(operand.ObjectId, operand.TensorName, shape, delta));
        }
        var patch = WeightPatch.FromEntries(entries);
        var plan = Split(full, store, 2);
        var patched = new WeightLoader(store, patch);
        var shard = ShardSlicer.Slice(full, plan, 1);
        var loader = patched.WithSlices(shard.Slices);
        foreach (var operand in new[] { attn.QProj, attn.OProj, ffn.Down })
        {
            if (!shard.Slices.TryGetValue(operand, out var slice))
            {
                continue;
            }
            var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
            int rows = (int)shape[0], cols = (int)shape[1];
            var expected = new WeightLoader(store, patch).ReadAsDevice(operand, rows, cols).Values;
            int sr = slice.Columns ? rows : slice.Count, sc = slice.Columns ? slice.Count : cols;
            Assert.Equal(Cut(expected, rows, cols, slice), loader.ReadAsDevice(operand, sr, sc).Values);
        }
    }

    // The element-wise loop ApplySlicedPatch had before it worked by row spans: the reference.
    private static void AddSlicedDeltaElementwise(float[] values, float[] delta, int fullRows, int fullCols, TensorSlice slice)
    {
        int rows = slice.Columns ? fullRows : slice.Count, cols = slice.Columns ? slice.Count : fullCols;
        for (int r = 0; r < rows; r++)
        {
            long from = slice.Columns ? (long)r * fullCols + slice.Start : (long)(slice.Start + r) * fullCols;
            long to = (long)r * cols;
            for (int c = 0; c < cols; c++)
            {
                values[to + c] += delta[from + c];
            }
        }
    }

    [Fact]
    public void A_Sliced_Patch_By_Rows_Is_Bit_Identical_To_The_Element_Loop()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, "target", store);
        var attn = full.Layers[0].Attention!;
        var ffn = full.Layers[0].Ffn!.Dense!;
        var operands = new[] { attn.QProj, attn.OProj, ffn.Up, ffn.Down };
        var entries = new List<WeightPatchEntry>();
        foreach (var operand in operands)
        {
            var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
            // Magnitudes that make every add round.
            var delta = Enumerable.Range(0, (int)(shape[0] * shape[1])).Select(i => (float)(Math.Sin(i * 0.37) * Math.Pow(10, i % 7 - 3))).ToArray();
            entries.Add(new WeightPatchEntry(operand.ObjectId, operand.TensorName, shape, delta));
        }
        var patch = WeightPatch.FromEntries(entries);
        var unpatched = new WeightLoader(store);
        int checkedRows = 0, checkedColumns = 0;
        foreach (var operand in operands)
        {
            var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
            int rows = (int)shape[0], cols = (int)shape[1];
            var whole = unpatched.ReadAsDevice(operand, rows, cols).Values;
            var delta = entries.Single(e => e.TensorName == operand.TensorName && e.ObjectId == operand.ObjectId).Delta;
            // At offset 0 and past it, whole and partial vector widths, a single row or column.
            var slices = new[]
            {
                new TensorSlice(false, 0, rows / 2), new TensorSlice(false, 3, rows - 5), new TensorSlice(false, rows - 1, 1),
                new TensorSlice(true, 0, cols / 2), new TensorSlice(true, 7, cols - 20), new TensorSlice(true, cols - 1, 1),
            };
            foreach (var slice in slices)
            {
                var loader = new WeightLoader(store, patch).WithSlices(new Dictionary<OperandRef, TensorSlice> { [operand] = slice });
                int sr = slice.Columns ? rows : slice.Count, sc = slice.Columns ? slice.Count : cols;
                var expected = Cut(whole, rows, cols, slice);
                AddSlicedDeltaElementwise(expected, delta, rows, cols, slice);
                var actual = loader.ReadAsDevice(operand, sr, sc).Values;
                Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
                if (slice.Columns) { checkedColumns++; } else { checkedRows++; }
            }
        }
        Assert.Equal(12, checkedRows);
        Assert.Equal(12, checkedColumns);
    }

    // ── the handshake ────────────────────────────────────────────────────────

    private static TpNode Node(string? key, Func<string, string, string?>? resolve = null) =>
        TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
        {
            Key = key, DefaultCapacityBytes = 1L << 30, Link = Tcp, ResolveContainer = resolve,
        });

    private static TpPeer Peer(TpNode node) => new() { EndPoint = node.EndPoint };

    private static TpClusterOptions PlanOptions => new() { CoordinatorCapacityBytes = 1L << 30, Link = Tcp, KvFormat = "f32" };

    [Fact]
    public async Task Nodes_That_Share_The_Key_Agree_A_Plan()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        await using var a = Node("sesame");
        await using var b = Node("sesame");
        var plan = await TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(a), Peer(b)], "sesame", 512);
        Assert.Equal(3, plan.Nodes);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var local = ShardPlanner.Build(Planner.Plan(container, "target", store), [1L << 30, 1L << 30, 1L << 30],
            new ShardOptions { PlannedContext = 512, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store), ExchangeBytes = Exchange(container, store) });
        Assert.Equal(local.Fingerprint, plan.Fingerprint);
    }

    [Fact]
    public async Task A_Plan_Or_A_Probe_Ends_Politely_And_The_Node_Says_Nothing()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
        {
            Key = "sesame", DefaultCapacityBytes = 1L << 30, Link = Tcp, Log = log.Enqueue,
        });
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(2, (await TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "sesame", 512)).Nodes);
            var probe = await TpProbe.ProbeAsync("node", node.EndPoint, "sesame", containerDir, TimeSpan.FromSeconds(10), Tcp);
            Assert.True(probe.KeyOk == true && probe.HasContainer == true, probe.Error);
        }
        await Task.Delay(500);
        // A coordinator that only asks says it is done before it closes (TpMessage.Done): nothing to report.
        Assert.Empty(log);
        Assert.Empty(node.Memberships);
    }

    [Fact]
    public async Task Nvfp4_Plans_Request_Native_Prefill()
    {
        if (Environment.GetEnvironmentVariable("AMQL_GPU_PREFILL") is { Length: > 0 })
        {
            return;   // set by whoever runs the tests: no default then
        }
        using var dir = new TempDir();
        string source = Encode(dir, "qwen3");
        string quantised = Path.Combine(dir.Path, "q");
        QuantiseContainer.Transform(source, quantised, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        await using var node = Node("sesame");
        var plain = await TpCluster.PlanAsync(source, PlanOptions, [Peer(node)], "sesame", 512);
        Assert.Empty(plain.Defaults);
        Assert.DoesNotContain("default:", plain.Describe());
        var plan = await TpCluster.PlanAsync(quantised, PlanOptions, [Peer(node)], "sesame", 512);
        Assert.Equal([TpCluster.NativePrefill], plan.Defaults);
        Assert.Contains("default: NVFP4", plan.Describe());
        string mx = Path.Combine(dir.Path, "mx");
        QuantiseContainer.Transform(source, mx, new QuantiseOptions(Fp4Format.Mxfp4) { Rounding = Fp4Rounding.Nearest });
        var other = await TpCluster.PlanAsync(mx, PlanOptions, [Peer(node)], "sesame", 512);
        Assert.Equal([TpCluster.QuantisedExactPrefill], other.Defaults);
        // The JSON (the server's cluster GET) carries it, and it does not change the fingerprint.
        var back = ShardPlan.FromJson(plan.ToJson());
        Assert.Equal(plan.Defaults, back.Defaults);
        Assert.Equal(plan.Fingerprint, back.Fingerprint);
    }

    [Fact]
    public async Task A_Wrong_Key_Is_Refused_Both_Ways()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        await using var node = Node("sesame");
        var e = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "open-barley", 512));
        Assert.Contains("prove", e.Message);
        Assert.Empty(node.Memberships);
    }

    [Fact]
    public async Task A_Node_Without_A_Key_Refuses_Every_Join()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        await using var node = Node(null);
        var e = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "sesame", 512));
        Assert.Contains("no cluster key", e.Message);
        // A key set later lets it join.
        node.Key = "sesame";
        var plan = await TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "sesame", 512);
        Assert.Equal(2, plan.Nodes);
    }

    [Fact]
    public async Task A_Node_With_Another_Container_Refuses()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        string other = Encode(dir, "llama", "other");
        await using var node = Node("sesame", (_, _) => other);
        var e = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "sesame", 512));
        Assert.Contains("not the coordinator's", e.Message);
        await using var missing = Node("sesame", (_, _) => Path.Combine(dir.Path, "nowhere"));
        var gone = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(missing)], "sesame", 512));
        Assert.Contains("no container", gone.Message);
    }

    [Fact]
    public async Task A_Node_Holding_Several_Named_Keys_Takes_Any_And_Reads_Them_At_Each_Join()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        var ring = new List<KeyValuePair<string, string>> { new("lab", "lab-secret"), new("ops", "ops-secret") };
        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
        {
            Keys = () => ring.ToList(), DefaultCapacityBytes = 1L << 30, Link = Tcp,
        });
        Assert.Equal(2, (await TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "ops-secret", 512)).Nodes);
        Assert.Equal(2, (await TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "lab-secret", 512)).Nodes);
        var wrong = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "dev-secret", 512));
        Assert.Contains("prove", wrong.Message);
        // A key cleared at run time no longer joins; one added does.
        ring.RemoveAt(1);
        ring.Add(new("dev", "dev-secret"));
        await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "ops-secret", 512));
        Assert.Equal(2, (await TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "dev-secret", 512)).Nodes);
        ring.Clear();
        var none = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "dev-secret", 512));
        Assert.Contains("no cluster key", none.Message);
    }

    [Fact]
    public async Task A_Node_Of_Another_Build_Refuses_With_Both_Versions()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
        {
            Key = "sesame", DefaultCapacityBytes = 1L << 30, Link = Tcp, Build = "0.0.1+an-older-commit",
        });
        var e = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "sesame", 512));
        Assert.Contains("0.0.1+an-older-commit", e.Message);
        Assert.Contains(TpComputation.Build, e.Message);
        Assert.Contains("same build", e.Message);
    }

    [Fact]
    public void Settings_That_Change_The_Arithmetic_Must_Agree()
    {
        Assert.Null(TpComputation.SettingsDiffer(TpComputation.Settings));
        string other = TpComputation.Settings.Contains("AMQE_GEMM_FROM=") ? "" : "AMQE_GEMM_FROM=4";
        var why = TpComputation.SettingsDiffer(other);
        Assert.NotNull(why);
        Assert.Contains("AMQE_GEMM_FROM", why);
        Assert.Contains("--batch-bf16", why);
    }

    [Fact]
    public void The_Planner_Counts_The_Bytes_A_Tensor_Takes_On_The_Device()
    {
        // FP8 projections are widened to f32 on the device: four bytes an element, not one.
        using var dir = new TempDir();
        using (var container = Vindex3Container.Open(QuantisedCheckpointTests.Encode(dir)))
        using (var store = container.CreateOperandStore())
        {
            var q = new OperandRef("target.decoder_stack", "3.self_attn.q_proj.weight");
            Assert.Equal(Amql.Safetensors.Dtype.F8_E4M3, store.DtypeOf(q.ObjectId, q.TensorName));
            long elements = store.ShapeOf(q.ObjectId, q.TensorName).Aggregate(1L, (a, b) => a * b);
            Assert.Equal(4 * elements, TpCluster.DeviceBytes(store)(q));
            Assert.True(TpCluster.StoredBytes(store)(q) < 2 * elements, "an FP8 tensor is stored at a byte an element");
        }

        // BF16 stays BF16 unless a patch widens it; the plan's bytes follow.
        string containerDir = Encode(dir, "qwen3", "b");
        using var bf16 = Vindex3Container.Open(containerDir);
        using var bf16Store = bf16.CreateOperandStore();
        var full = Planner.Plan(bf16, "target", bf16Store);
        var o = full.Layers[0].Attention!.OProj;
        long count = bf16Store.ShapeOf(o.ObjectId, o.TensorName).Aggregate(1L, (a, b) => a * b);
        long bytesEach = bf16Store.DtypeOf(o.ObjectId, o.TensorName) == Amql.Safetensors.Dtype.BF16 ? 2 : 4;
        Assert.Equal(bytesEach * count, TpCluster.DeviceBytes(bf16Store)(o));
        var shape = bf16Store.ShapeOf(o.ObjectId, o.TensorName);
        var patch = WeightPatch.FromEntries([new WeightPatchEntry(o.ObjectId, o.TensorName, shape, new float[count])]);
        Assert.Equal(4 * count, TpCluster.DeviceBytes(bf16Store, patch)(o));
        // A LoRA's patch keeps the stored precision: no wider than unpatched.
        var keep = WeightPatch.FromEntries(patch.Entries, keepStoredPrecision: true);
        Assert.Equal(bytesEach * count, TpCluster.DeviceBytes(bf16Store, keep)(o));
        var options = new ShardOptions { PlannedContext = 256, BytesOf = TpCluster.DeviceBytes(bf16Store) };
        var patchedOptions = new ShardOptions { PlannedContext = 256, BytesOf = TpCluster.DeviceBytes(bf16Store, patch) };
        long plain = ShardPlanner.Build(full, [long.MaxValue / 4], options).Bytes[0];
        long patched = ShardPlanner.Build(full, [long.MaxValue / 4], patchedOptions).Bytes[0];
        Assert.Equal(plain + (4 - bytesEach) * count, patched);
    }

    /// <summary>One exchange's partial on the device, as inference plans it (ShardOptions.ExchangeBytes).</summary>
    private static long Exchange(Vindex3Container container, OperandStore store)
    {
        var full = Planner.Plan(container, "target", store);
        return (long)GpuEngine.ChunkRowsFor(full) * full.HiddenSize * 4;
    }

    [Theory]
    [InlineData("qwen3", 2, 0)]        // one worker: its partial goes to the scratch
    [InlineData("qwen3", 3, 1)]        // two workers: one staging buffer
    [InlineData("qwen3", 5, 3)]
    [InlineData("gemma4-moe", 2, 1)]   // experts beside a dense FFN: a folded exchange's second scratch
    [InlineData("gemma4-moe", 3, 3)]   // and its staging buffer, beside the first set's
    public void The_Coordinators_Staging_Buffers_Are_Counted_On_Node_0(string family, int nodes, int buffers)
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, family);
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, "target", store);
        var caps = Enumerable.Repeat(1L << 30, nodes).ToArray();
        long exchange = Exchange(container, store);
        // The head whole on node 0, so the fixed bytes differ by the staging alone (with the head divided, a
        // coordinator's embedding goes to its device only when it fits beside its fixed bytes, staging included).
        const ShardDivisions whole = ShardDivisions.All & ~ShardDivisions.Vocabulary;
        var counted = ShardPlanner.Build(full, caps, new ShardOptions { PlannedContext = 512, KvFormat = "f32", ExchangeBytes = exchange, Divisions = whole });
        var none = ShardPlanner.Build(full, caps, new ShardOptions { PlannedContext = 512, KvFormat = "f32", Divisions = whole });
        Assert.Equal(buffers * exchange, ShardPlanner.StagingBytes(full, nodes, new ShardOptions { ExchangeBytes = exchange }));
        Assert.Equal(none.FixedBytes + buffers * exchange, counted.FixedBytes);
        Assert.Equal(none.Bytes.Sum() + buffers * exchange, counted.Bytes.Sum());
        // The same options give the same plan on every node (deterministic).
        Assert.Equal(counted.Fingerprint, ShardPlanner.Build(full, caps, new ShardOptions { PlannedContext = 512, KvFormat = "f32", ExchangeBytes = exchange, Divisions = whole }).Fingerprint);
        // Training's options (no exchange size, no divisions) count none: its plans are as before.
        var training = new ShardOptions { PlannedContext = 512, KvFormat = "f32", Divisions = ShardDivisions.None };
        Assert.Equal(0, ShardPlanner.StagingBytes(full, nodes, training));
    }

    [Fact]
    public void The_Protocol_Is_The_Second_Rounds()
    {
        // AMQLTP05 adds state-only prefill and negotiated packed activation rows.
        Assert.Equal("AMQLTP05", System.Text.Encoding.ASCII.GetString(TpHandshake.Magic));
    }

    [Fact]
    public void A_Refusal_Carries_Its_Code_Beside_Its_Text()
    {
        foreach (var code in Enum.GetValues<TpRefusal>())
        {
            string text = $"refused for {code}: ü";
            var body = TpMessage.EncodeRefusal(code, text);
            Assert.Equal((code, text), TpMessage.DecodeRefusal(TpMessage.Refusal, body));
        }
        // Text alone is a hello refused by a peer of another protocol; an unknown code is Other; anything else is no refusal.
        Assert.Equal((TpRefusal.OtherBuild, "not a tensor-parallel hello"),
            TpMessage.DecodeRefusal(TpMessage.Refuse, System.Text.Encoding.UTF8.GetBytes("not a tensor-parallel hello")));
        Assert.Equal(TpRefusal.Other, TpMessage.DecodeRefusal(TpMessage.Refusal, TpMessage.EncodeRefusal((TpRefusal)99, "x"))!.Value.Code);
        Assert.Null(TpMessage.DecodeRefusal(TpMessage.Offer, [1, 2, 3, 4]));
        // Which codes waiting cannot heal.
        Assert.Equal([TpRefusal.OtherBuild, TpRefusal.ContainerDiffers, TpRefusal.GraphDiffers, TpRefusal.SettingsDiffer, TpRefusal.Key, TpRefusal.PlanDiffers],
            Enum.GetValues<TpRefusal>().Where(TpException.Lasting));
    }

    private static async Task<string> Hello(TpNode node, byte[] magic)
    {
        // A hello of another protocol: the node answers with text alone, which an older peer can read.
        await using var link = await LinkFactory.ConnectAsync(node.EndPoint, Tcp, CancellationToken.None);
        using var control = new TpControl(link);
        await control.SendAsync(TpMessage.Hello, magic.Concat(new byte[TpWire.NonceBytes]).ToArray(), CancellationToken.None);
        var (kind, body) = await control.ReceiveAsync(CancellationToken.None);
        Assert.Equal(TpMessage.Refuse, kind);
        return System.Text.Encoding.UTF8.GetString(body);
    }

    [Fact]
    public async Task Each_Refusal_Reaches_The_Coordinator_With_Its_Code()
    {
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        async Task<TpRefusal?> Refusal(Func<Task> act) => (await Assert.ThrowsAsync<TpException>(act)).Refusal;

        // Key: none on the node; the node's proof not under ours; ours not under the node's.
        await using (var none = Node(null))
        {
            Assert.Equal(TpRefusal.Key, await Refusal(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(none)], "sesame", 512)));
        }
        await using var node = Node("sesame");
        Assert.Equal(TpRefusal.Key, await Refusal(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(node)], "open-barley", 512)));
        // Another build; another container, and none.
        await using (var older = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0),
                         new TpNodeOptions { Key = "sesame", DefaultCapacityBytes = 1L << 30, Link = Tcp, Build = "0.0.1+older" }))
        {
            var e = await Assert.ThrowsAsync<TpException>(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(older)], "sesame", 512));
            Assert.Equal(TpRefusal.OtherBuild, e.Refusal);
            Assert.Contains("same build", e.Message);   // the message is kept
        }
        string other = Encode(dir, "llama", "other");
        await using (var differs = Node("sesame", (_, _) => other))
        {
            Assert.Equal(TpRefusal.ContainerDiffers, await Refusal(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(differs)], "sesame", 512)));
        }
        await using (var missing = Node("sesame", (_, _) => Path.Combine(dir.Path, "nowhere")))
        {
            Assert.Equal(TpRefusal.ContainerDiffers, await Refusal(() => TpCluster.PlanAsync(containerDir, PlanOptions, [Peer(missing)], "sesame", 512)));
        }
        // A hello of another protocol is refused with text alone; read as another build.
        Assert.Contains("not a tensor-parallel hello", await Hello(node, System.Text.Encoding.ASCII.GetBytes("AMQLTP03")));
        Assert.Equal(TpRefusal.OtherBuild, TpMessage.DecodeRefusal(TpMessage.Refuse, [])!.Value.Code);
    }

    [Theory]
    [InlineData(TpRefusal.GraphDiffers)]
    [InlineData(TpRefusal.SettingsDiffer)]
    [InlineData(TpRefusal.PlanDiffers)]
    [InlineData(TpRefusal.NoRoom)]
    [InlineData(TpRefusal.AlreadyMember)]
    [InlineData(TpRefusal.Other)]
    public async Task A_Join_Refusal_Reaches_The_Coordinator_With_Its_Code(TpRefusal expected)
    {
        // A join made by hand (as TpCluster makes one) that the node refuses for the reason under test.
        using var dir = new TempDir();
        string containerDir = Encode(dir, "qwen3");
        bool full = expected == TpRefusal.NoRoom;
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var model = Planner.Plan(container, "target", store);
        var plan = ShardPlanner.Build(model, [1L << 30, 1L << 30], new ShardOptions { PlannedContext = 512, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store) });
        using var training = new HeldTraining(plan);
        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
        {
            Key = "sesame", DefaultCapacityBytes = 1L << 30, Link = Tcp, Training = training,
            MakeRoom = (_, _) => Task.FromResult(full ? "this node has 0.00 GiB free on its device and the shard needs more" : null),
        });
        var cluster = Guid.NewGuid();
        TpJoin Join() => new()
        {
            Cluster = cluster, Node = 1, ContainerPath = Path.GetFullPath(containerDir), ContainerName = Path.GetFileName(containerDir),
            Identity = TpIdentity.Of(containerDir), Capacities = [.. plan.Capacities], PlannedContext = 512, PlannedSequences = 1, KvFormat = "f32",
            FfnUnitRows = plan.FfnUnitRows, Fingerprint = expected == TpRefusal.PlanDiffers ? "not-the-plan" : plan.Fingerprint,
            ChunkRows = GpuEngine.ChunkRowsFor(model), Hidden = model.HiddenSize, Model = "m", Build = TpComputation.Build,
            Graph = expected == TpRefusal.GraphDiffers ? "another graph" : TpComputation.GraphOf(container),
            Settings = expected == TpRefusal.SettingsDiffer ? (TpComputation.Settings.Contains("AMQE_GEMM_FROM=") ? "" : "AMQE_GEMM_FROM=4") : TpComputation.Settings,
            Divisions = (int)plan.Divisions, SideBytes = TpWire.SideBytes(plan, model, GpuEngine.ChunkRowsFor(model)), HeadDivided = plan.Head is not null,
            // Other: a weight patch named and none sent.
            PatchHash = expected == TpRefusal.Other ? "0000" : null,
        };
        async Task<(byte Kind, byte[] Body)> Send(TpControl control, TpJoin join)
        {
            await control.SendAsync(TpMessage.Join, System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(join), CancellationToken.None);
            return await control.ReceiveAsync(CancellationToken.None);
        }
        async Task<TpControl> Connect(Link link)
        {
            var control = new TpControl(link);
            var mine = new byte[TpWire.NonceBytes];
            await control.SendAsync(TpMessage.Hello, TpHandshake.Magic.Concat(mine).ToArray(), CancellationToken.None);
            var (_, proof) = await control.ReceiveAsync(CancellationToken.None);
            var theirs = proof.AsSpan(0, TpWire.NonceBytes).ToArray();
            await control.SendAsync(TpMessage.Proof, TpWire.Proof("sesame", "coordinator", theirs, mine), CancellationToken.None);
            Assert.Equal(TpMessage.Accept, (await control.ReceiveAsync(CancellationToken.None)).Kind);
            return control;
        }
        Link? first = null;
        TpControl? held = null;
        if (expected == TpRefusal.AlreadyMember)
        {
            // The node already holds this cluster: a training membership (a stand-in host, no device) under the same id.
            first = await LinkFactory.ConnectAsync(node.EndPoint, Tcp, CancellationToken.None);
            held = await Connect(first);
            var trainingJoin = Join();
            trainingJoin.Kind = TpJoin.TrainingKind;
            trainingJoin.MessageBytes = 1 << 16;
            var (joined, _) = await Send(held, trainingJoin);
            Assert.Equal(TpMessage.Joined, joined);
            Assert.Single(node.Memberships);
        }
        await using var link = await LinkFactory.ConnectAsync(node.EndPoint, Tcp, CancellationToken.None);
        using var control = await Connect(link);
        var (kind, body) = await Send(control, Join());
        var refusal = TpMessage.DecodeRefusal(kind, body);
        Assert.NotNull(refusal);
        Assert.Equal(expected, refusal.Value.Code);
        Assert.False(string.IsNullOrEmpty(refusal.Value.Text));
        held?.Dispose();
        if (first is not null)
        {
            await first.DisposeAsync();
        }
    }

    /// <summary>A training host whose member holds its membership until stopped (no device).</summary>
    private sealed class HeldTraining(ShardPlan plan) : ITpTrainingHost, IDisposable
    {
        private readonly ManualResetEventSlim _released = new();

        public ITpTrainingMember Join(TpTrainingJoin join) => new Member(plan, _released);

        public void Dispose() => _released.Set();

        private sealed class Member(ShardPlan plan, ManualResetEventSlim released) : ITpTrainingMember
        {
            public ShardPlan Plan => plan;

            public void Run(TpTrainChannel channel, CancellationToken stop) => WaitHandle.WaitAny([released.WaitHandle, stop.WaitHandle]);

            public void Dispose()
            {
            }
        }
    }

    [Fact]
    public void A_Container_Is_Known_By_Its_Index_And_Graph()
    {
        using var dir = new TempDir();
        string a = Encode(dir, "qwen3", "a");
        string b = Encode(dir, "qwen3", "b");
        string c = Encode(dir, "llama", "c");
        Assert.Equal(TpIdentity.Of(a), TpIdentity.Of(b));
        Assert.NotEqual(TpIdentity.Of(a), TpIdentity.Of(c));
    }
}

/// <summary>
/// Clusters of in-process nodes over loopback TCP, on the one GPU, against the single
/// engine: prompts (one chunk and several), greedy steps, a batch, marks and rewinds, a
/// verify and its accept. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public class TensorParallelGpuTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };

    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    // The largest difference seen by AssertClose in this test (printed at its end).
    private double _worst;
    private string _worstWhat = "";

    public TensorParallelGpuTests(Xunit.Abstractions.ITestOutputHelper output)
    {
        _output = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _output.WriteLine($"largest logit difference against the single engine: {_worst:G3} ({_worstWhat})");
        // The bits of every cluster row compared: equal before and after a change that must not move them.
        _output.WriteLine($"cluster logits checksum: {_checksum:x16} over {_rows} rows");
    }

    private ulong _checksum = 14695981039346656037UL;
    private int _rows;

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled && Environment.GetEnvironmentVariable("AMQL_TEST_REQUIRE_GPU") is "1")
        {
            Assert.Fail("AMQL_TEST_REQUIRE_GPU=1 but no CUDA device is enabled");
        }
        return CudaShim.Enabled;
    }

    private void AssertClose(ReadOnlySpan<float> a, ReadOnlySpan<float> b, string what, double tolerance = 2e-3)
    {
        Assert.Equal(a.Length, b.Length);
        _rows++;
        foreach (float v in a)
        {
            _checksum = (_checksum ^ (uint)BitConverter.SingleToInt32Bits(v)) * 1099511628211UL;
        }
        double worst = 0, scale = 1e-6;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs(b[i]));
        }
        if (worst >= _worst)
        {
            (_worst, _worstWhat) = (worst, what);
        }
        Assert.True(worst <= tolerance * Math.Max(1, scale), $"{what}: logits differ by {worst:G3} (largest {scale:G3})");
    }

    /// <summary>
    /// Column slices read into device memory (the whole tensor read straight to the device, its columns placed by
    /// pitched copies there) give the bytes the host gather gives (the stored rows read a block at a time and cut
    /// on the host, what a host destination still takes), bit for bit, for every stored form the direct read
    /// serves: BF16, and raw NVFP4 and MXFP4 elements and block scales; one column range and several.
    /// </summary>
    [Fact]
    public void Column_Slices_Gathered_On_The_Device_Are_The_Host_Gathers_Bytes()
    {
        if (!GpuAvailable() || !Amql.Cluster.Gpu.GpuDevice.Available)
        {
            return;
        }
        using var dir = new TempDir();
        const string stack = "target.decoder_stack";
        const int rows = 300, cols = 256;
        var spec = SyntheticModel.BuildSpec(new Dims());
        var rng = new Random(5);
        byte[] Bytes(long n, byte mask = 0xff)
        {
            var b = new byte[n];
            rng.NextBytes(b);
            for (int i = 0; i < b.Length; i++)
            {
                b[i] &= mask;
            }
            return b;
        }
        var tensors = spec.Representations.Single(r => r.ObjectId == stack).Tensors;
        tensors.Add(new NamedTensorData { Name = "g.bf16", Dtype = Amql.Safetensors.Dtype.BF16, Shape = [rows, cols], Data = Bytes(rows * cols * 2, 0xBF) });
        tensors.Add(new NamedTensorData { Name = "g.nvfp4", Dtype = Amql.Safetensors.Dtype.FP4, Shape = [rows, cols], Data = Bytes(rows * cols / 2) });
        tensors.Add(new NamedTensorData { Name = "g.nvfp4_scale", Dtype = Amql.Safetensors.Dtype.F8_E4M3, Shape = [rows, cols / 16], Data = Bytes(rows * cols / 16, 0x77) });
        tensors.Add(new NamedTensorData { Name = "g.mxfp4", Dtype = Amql.Safetensors.Dtype.FP4, Shape = [rows, cols], Data = Bytes(rows * cols / 2) });
        tensors.Add(new NamedTensorData
        {
            Name = "g.mxfp4_scale", Dtype = Amql.Safetensors.Dtype.U8, Shape = [rows, cols / 32],
            Data = Bytes(rows * cols / 32, 0x07).Select(b => (byte)(b + 120)).ToArray(),
        });
        string root = Path.Combine(dir.Path, "synthetic");
        ContainerEncoder.Encode(root, spec);
        using var container = Vindex3Container.Open(root);
        using var store = container.CreateOperandStore();
        var device = Amql.Cluster.Gpu.GpuDevice.Get(0);
        int compared = 0;
        foreach (var slice in new[] { new TensorSlice(true, 64, 96), new TensorSlice(true, [new(0, 32), new(96, 64), new(224, 32)]) })
        {
            foreach (string name in new[] { "g.bf16", "g.nvfp4", "g.mxfp4" })
            {
                var op = new OperandRef(stack, name);
                Assert.True(store.ReadsDirect(stack, name), "the test container's segment should read directly");
                var loader = new WeightLoader(store).WithSlices(new Dictionary<OperandRef, TensorSlice> { [op] = slice });
                // Reads into a host buffer (the host gather) and into device memory (the device gather), then compared.
                byte[] Host(long bytes, Func<Amql.Cluster.Memory.NativeBuffer, Task> read)
                {
                    using var host = Amql.Cluster.Memory.NativeBuffer.AllocateHost(bytes);
                    read(host).GetAwaiter().GetResult();
                    return host.AsSpan(0, (int)bytes).ToArray();
                }
                byte[] Device(long bytes, Func<Amql.Cluster.Memory.NativeBuffer, Task> read)
                {
                    using var on = Amql.Cluster.Memory.NativeBuffer.AllocateDevice(device, bytes);
                    read(on).GetAwaiter().GetResult();
                    var back = new byte[bytes];
                    on.Read(0, back);
                    return back;
                }
                if (name == "g.bf16")
                {
                    long bytes = (long)rows * slice.Count * 2;
                    Assert.Equal(bytes, loader.DeviceBf16Bytes(op, rows, slice.Count));
                    Assert.Equal(Host(bytes, b => loader.ReadStoredToAsync(op, b, 0)), Device(bytes, b => loader.ReadStoredToAsync(op, b, 0)));
                    compared++;
                    continue;
                }
                var layout = loader.DeviceRawFp4(op)!.Value;
                Assert.Equal(slice.Count, layout.Cols);
                using var hostScales = Amql.Cluster.Memory.NativeBuffer.AllocateHost(layout.ScaleBytes);
                using var deviceScales = Amql.Cluster.Memory.NativeBuffer.AllocateDevice(device, layout.ScaleBytes);
                var hostElements = Host(layout.ElementBytes, b => loader.ReadRawFp4ToAsync(op, b, 0, hostScales, 0));
                var deviceElements = Device(layout.ElementBytes, b => loader.ReadRawFp4ToAsync(op, b, 0, deviceScales, 0));
                Assert.Equal(hostElements, deviceElements);
                var scalesBack = new byte[layout.ScaleBytes];
                deviceScales.Read(0, scalesBack);
                Assert.Equal(hostScales.AsSpan(0, (int)layout.ScaleBytes).ToArray(), scalesBack);
                compared++;
            }
        }
        Assert.Equal(6, compared);
    }

    /// <summary>The shapes: (family, capacities of the coordinator then each worker, 4-bit).</summary>
    public static TheoryData<string, double[], string?> Shapes() => new()
    {
        { "qwen3", new[] { 1.0, 1.0 }, null },             // every operator split in two
        { "qwen3", new[] { 1.0, 1.0, 1.0 }, null },        // two KV heads over three nodes: one holds none
        { "qwen3", new[] { 3.0, 1.0 }, null },             // uneven
        { "qwen3_5-gdn", new[] { 1.0, 1.0 }, null },       // linear attention by key head (one each), output gate split per head
        { "qwen3_5-gdn", new[] { 0.6, 1.0, 1.0 }, null },  // two key heads over three nodes: one holds none of a layer
        { "qwen3_5-gdn", new[] { 3.0, 1.0 }, null },       // uneven
        { "qwen3_5-gdn", new[] { 1.0, 1.0 }, "nvfp4" },    // a linear attention's 4-bit row ranges and columns
        { "llama-bias", new[] { 1.0, 1.0 }, null },        // biases added once
        { "gemma4-moe", new[] { 1.0, 1.0, 1.0 }, null },   // routed experts beside a dense FFN, divided by expert
        { "qwen3", new[] { 1.0, 1.0 }, "nvfp4" },          // 4-bit slices with their block scales
    };

    /// <summary>Routed experts: whole (the first version) and divided by expert.</summary>
    public static TheoryData<string, double[], string?, ShardDivisions> ExpertShapes() => new()
    {
        { "gemma4-moe", new[] { 1.0, 1.0, 1.0 }, null, ShardDivisions.None },  // whole on a node, as before
        { "gemma4-moe", new[] { 1.0, 1.0 }, null, ShardDivisions.All },        // experts and the dense FFN beside them in two
        { "gemma4-moe", new[] { 3.0, 1.0 }, null, ShardDivisions.All },        // uneven
        { "gemma4-moe", new[] { 0.4, 1.0, 1.0 }, null, ShardDivisions.All },   // a coordinator holding few or none
        { "gemma4-moe", new[] { 1.0, 1.0, 0.1 }, null, ShardDivisions.All },   // a small node holding no experts (0.15 before the staging buffers were counted on node 0)
        { "gemma4-moe", new[] { 1.0, 1.0 }, "nvfp4", ShardDivisions.All },     // 4-bit experts
        { "qwen3_moe", new[] { 1.0, 1.0 }, null, ShardDivisions.All },         // experts alone, normalised over the picks
        { "qwen3_moe", new[] { 1.0, 1.0, 1.0 }, null, ShardDivisions.All },
        { "mixtral", new[] { 1.0, 1.0, 1.0 }, null, ShardDivisions.All },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    [MemberData(nameof(ExpertShapes))]
    public async Task A_Cluster_Gives_The_Single_Engines_Logits(string family, double[] shape, string? fp4, ShardDivisions divisions = ShardDivisions.All)
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, family), containerDir, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        if (fp4 is not null)
        {
            string q = Path.Combine(dir.Path, "q");
            QuantiseContainer.Transform(containerDir, q, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
            containerDir = q;
        }
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.Null(GpuEngine.Unsupported(plan));

        long total = ShardPlanner.Build(plan, [long.MaxValue / 4],
            new ShardOptions { PlannedContext = 2048, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store), Divisions = divisions }).Bytes[0];
        var capacities = shape.Select(s => (long)(total * 1.3 * s / shape.Sum())).ToArray();
        // The coordinator's staging buffers (counted on node 0, ShardPlanner.StagingBytes) on top of its share: they are
        // large beside these tiny models' weights.
        capacities[0] += ShardPlanner.StagingBytes(plan, shape.Length,
            new ShardOptions { Divisions = divisions, ExchangeBytes = (long)GpuEngine.ChunkRowsFor(plan) * plan.HiddenSize * 4 });
        var nodes = new List<TpNode>();
        try
        {
            for (int i = 1; i < shape.Length; i++)
            {
                nodes.Add(TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp }));
            }
            var peers = nodes.Select((n, i) => new TpPeer { EndPoint = n.EndPoint, CapacityBytes = capacities[i + 1] }).ToList();
            using var cluster = await TpCluster.FormAsync(containerDir,
                new TpClusterOptions { CoordinatorCapacityBytes = capacities[0], Link = Tcp, KvFormat = "f32", Divisions = divisions }, peers, "sesame", 2048);
            Assert.Equal(shape.Length - 1, nodes.Sum(n => n.Memberships.Count));
            var divided = Enumerable.Range(0, cluster.Plan.Layers).Where(cluster.Plan.ExpertsDivided).ToList();
            var folded = divided.Where(cluster.Plan.ExpertsFolded).ToList();
            _output.WriteLine($"experts divided in {divided.Count} layers, folded with their dense FFN's exchange in {folded.Count}");
            if (plan.Layers.Any(l => l.Ffn?.Routed is not null))
            {
                // Divided by expert when allowed: every layer's experts over more than one node
                // (all of them on one node only if the plan put them there).
                Assert.Equal(divisions.HasFlag(ShardDivisions.Experts), divided.Count == plan.Layers.Count(l => l.Ffn?.Routed is not null));
                if (divided.Count > 0)
                {
                    Assert.Contains(divided, l => Enumerable.Range(0, shape.Length).Count(n => cluster.Plan.Experts(l, n).Holds) > 1);
                }
                if (shape.Length == 3 && shape[2] < 0.2 && divided.Count > 0)
                {
                    Assert.Contains(divided, l => !cluster.Plan.Experts(l, 2).Holds);   // the small node holds none of some layer's experts
                }
            }
            var tp = cluster.Engine;
            Assert.True(tp.IsDistributed);
            if (Environment.GetEnvironmentVariable("AMQL_GPU_PREFILL") is not { Length: > 0 })
            {
                bool exact = fp4 is not null && !cluster.Plan.Defaults.Contains(TpCluster.NativePrefill);
                Assert.Equal(exact, tp.ExactPrefill);
                Assert.Equal(fp4 is not null, cluster.Plan.Defaults.Count > 0);
                using var defaulted = cluster.OpenSession();
                Assert.Equal(exact, defaulted.ExactGpuPrefill);
            }
            using var session = new DecodeSession(plan, store);
            var local = session.DeviceEngine()!;
            Assert.False(local.IsDistributed);
            var (ids, _) = ArchZooTests.Golden(family);
            // Exercise the negotiated format before forcing the exact reference path.
            foreach (var engine in new[] { local, tp })
            {
                var scored = engine.NewSequence();
                var state = engine.NewSequence();
                var prefix = Enumerable.Range(0, 17).Select(i => ids[i % ids.Length]).ToArray();
                engine.Prefill(scored, prefix);
                Assert.Empty(engine.PrefillSlice(state, prefix, produceLogits: false));
                Assert.Equal(scored.Position, state.Position);
                var expected = engine.Prefill(scored, [ids[0]]);
                var actual = engine.Prefill(state, [ids[0]]);
                Assert.All(actual, f => Assert.True(float.IsFinite(f)));
                AssertClose(expected, actual, $"{family}: state-only prefix");
                engine.Release(scored);
                engine.Release(state);
            }
            tp.ExactPrefill = local.ExactPrefill = true;

            foreach (int length in new[] { 5, 700 })
            {
                var prompt = Enumerable.Range(0, length).Select(i => ids[i % ids.Length]).ToArray();
                var a = tp.NewSequence();
                var b = local.NewSequence();
                var la = tp.Prefill(a, prompt);
                var lb = local.Prefill(b, prompt);
                AssertClose(la, lb, $"{family} {string.Join(":", shape)}: {length}-token prompt");
                if (length == 5)
                {
                    tp.Mark(a);
                    local.Mark(b);
                }
                int token = Sampler.ArgMax(lb);
                for (int step = 0; step < 4; step++)
                {
                    la = tp.Step(new[] { a }, [token])[0];
                    lb = local.Step(new[] { b }, [token])[0];
                    AssertClose(la, lb, $"{family}: step {step} after {length}");
                    Assert.Equal(Sampler.ArgMax(lb), Sampler.ArgMax(la));
                    token = Sampler.ArgMax(lb);
                }
                if (length == 700)
                {
                    // A fork carries every node's state (KV, recurrent state, conv history): the
                    // fork and its source then go their own ways.
                    var fa = tp.Fork(a);
                    var fb = local.Fork(b);
                    for (int step = 0; step < 2; step++)
                    {
                        AssertClose(tp.Step(new[] { fa }, [ids[step]])[0], local.Step(new[] { fb }, [ids[step]])[0], $"{family}: fork, step {step}");
                        AssertClose(tp.Step(new[] { a }, [ids[step + 3]])[0], local.Step(new[] { b }, [ids[step + 3]])[0], $"{family}: fork's source, step {step}");
                    }
                    tp.Release(fa);
                    local.Release(fb);
                }
                if (length == 5)
                {
                    // Back to the mark: the same step again gives the same logits.
                    tp.Rewind(a);
                    local.Rewind(b);
                    var rb = local.Prefill(b, [ids[1]]);
                    var ra = tp.Prefill(a, [ids[1]]);
                    AssertClose(ra, rb, $"{family}: after a rewind");
                    int again = Sampler.ArgMax(rb);
                    // A verify of three rows, then keeping two.
                    tp.Verify(a, [again, ids[2], ids[3]]);
                    local.Verify(b, [again, ids[2], ids[3]]);
                    for (int r = 0; r < 3; r++)
                    {
                        AssertClose(tp.HostLogits(r), local.HostLogits(r), $"{family}: verify row {r}");
                    }
                    tp.Accept(a, 2);
                    local.Accept(b, 2);
                    var after = tp.Step(new[] { a }, [ids[4]])[0];
                    AssertClose(after, local.Step(new[] { b }, [ids[4]])[0], $"{family}: a step after accepting two rows");
                }
                tp.Release(a);
                local.Release(b);
            }

            // A batch of three sequences, each its own prompt.
            var tps = Enumerable.Range(0, 3).Select(_ => tp.NewSequence()).ToList();
            var locals = Enumerable.Range(0, 3).Select(_ => local.NewSequence()).ToList();
            var tokens = new int[3];
            for (int s = 0; s < 3; s++)
            {
                var own = ids.Skip(s).Take(9).ToArray();
                tp.Prefill(tps[s], own);
                tokens[s] = Sampler.ArgMax(local.Prefill(locals[s], own));
            }
            for (int step = 0; step < 4; step++)
            {
                var ta = tp.Step(tps, tokens);
                var tb = local.Step(locals, tokens);
                for (int s = 0; s < 3; s++)
                {
                    AssertClose(ta[s], tb[s], $"{family}: batch row {s}, step {step}");
                    tokens[s] = Sampler.ArgMax(tb[s]);
                }
            }
            tps.ForEach(tp.Release);
            locals.ForEach(local.Release);

            // The workers did take part: every one holds something here, and operators were exchanged.
            Assert.All(Enumerable.Range(1, shape.Length - 1), n => Assert.True(cluster.Plan.HoldsAny(n), $"node {n} holds nothing"));
            Assert.True(cluster.ExchangeStats.Count > 0);
            // Linear attention is divided by key heads, not placed whole.
            Assert.All(cluster.Plan.Operators.Where(o => !o.Ffn && plan.Layers[o.Layer].LinearAttention is not null), o => Assert.True(o.Divisible, o.What));
            _output.WriteLine(cluster.Plan.Describe());

            // What a distributed engine cannot do, it refuses by name.
            var probe = tp.NewSequence();
            Assert.Throws<InvalidOperationException>(() => tp.SaveMark(probe, Stream.Null));   // pages now; but it has no mark
            Assert.Throws<UnsupportedOperatorException>(() => tp.DownloadKv(probe, 0, false, 1));
            Assert.Throws<UnsupportedOperatorException>(() => tp.BeginGrams(0));
            Assert.False(tp.HasDrafter);
            tp.Release(probe);

            // A session over the cluster runs as on any engine.
            using var over = cluster.OpenSession();
            over.ExactGpuPrefill = true;
            var sa = over.Prefill(ids.Take(7).ToArray()).FirstRow().ToArray();
            session.ExactGpuPrefill = true;
            session.Reset();
            var sb = session.Prefill(ids.Take(7).ToArray()).FirstRow().ToArray();
            AssertClose(sa, sb, $"{family}: through a DecodeSession");
            Assert.Equal("gpu", over.Backend);
        }
        finally
        {
            foreach (var n in nodes)
            {
                await n.DisposeAsync();
            }
        }
        // Released: the nodes hold nothing.
        Assert.All(nodes, n => Assert.Empty(n.Memberships));
    }

    /// <summary>A coordinator's links with no worker behind them: every partial is read from
    /// <see cref="Partial"/> (or a node's own buffer in <see cref="ByNode"/>), which the test may
    /// move; partials of several workers come in node order or, with <see cref="Reverse"/>, the other way.</summary>
    private sealed class MovableInboxLinks(int bytes) : ITpCoordinatorLinks
    {
        private int _id;
        public IntPtr Outbox { get; } = GpuEngine.HostAlloc(bytes);
        public IntPtr Partial { get; set; }
        public IntPtr[]? ByNode { get; set; }
        public bool Reverse { get; set; }
        public int NextSequenceId() => ++_id;
        public void Call(in TpCall call) { }
        public IntPtr SendData => Outbox;
        public void Send(int layer, bool ffn, int rows, int[] holders) { }
        public IntPtr Receive(int node, int layer, bool ffn, int rows) => PartialData(node);
        public IntPtr PartialData(int node) => ByNode?[node] ?? Partial;
        public int ReceiveAny(int[] nodes, bool[] received, int layer, bool ffn, int rows)
        {
            int k = Reverse ? Array.LastIndexOf(received, false, nodes.Length - 1) : Array.IndexOf(received, false, 0, nodes.Length);
            received[k] = true;
            return k;
        }
        public void Send(int layer, ShardSlot op, int rows, long sideBytes, int[] holders) { }
        public IntPtr Receive(int node, int layer, ShardSlot op, int rows, long replyExtra = 0) => PartialData(node);
        public int ReceiveAny(int[] nodes, bool[] received, int layer, ShardSlot op, int rows, long replyExtra = 0) =>
            ReceiveAny(nodes, received, layer, op != ShardSlot.Mixer, rows);
        public void Fault(Exception cause) { }
        public void EndPass() { }
    }

    [Fact]
    public void Partials_Of_Several_Workers_Sum_Alike_In_Any_Order_Of_Arrival()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen3"), containerDir, "qwen3",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, "target", store);
        var options = new ShardOptions { PlannedContext = 256, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store) };
        long total = ShardPlanner.Build(full, [long.MaxValue / 4], options).Bytes[0];
        var plan = ShardPlanner.Build(full, [total, total, total], options);
        Assert.Contains(Enumerable.Range(0, plan.Layers), l => plan.Holders(l, ffn: true).Count() == 2);
        int count = GpuEngine.ChunkRowsFor(full) * full.HiddenSize;
        var links = new MovableInboxLinks(count * 4);
        // Each worker's partial its own values, of magnitudes whose sums round differently by order.
        var buffers = new IntPtr[3];
        try
        {
            for (int n = 1; n < 3; n++)
            {
                buffers[n] = GpuEngine.HostAlloc(count * 4);
                int node = n;
                Marshal.Copy(Enumerable.Range(0, count).Select(i => (float)(Math.Sin(i * 0.7 + node) * Math.Pow(10, (i + node) % 5 - 3))).ToArray(),
                    0, buffers[n], count);
            }
            links.ByNode = buffers;
            var slice = ShardSlicer.Slice(full, plan, 0);
            using var engine = GpuEngine.CreateShard(new ShardRole { Node = 0, Plan = plan, Full = full, Coordinator = links },
                slice.Plan, new WeightLoader(store).WithSlices(slice.Slices));
            var (ids, _) = ArchZooTests.Golden("qwen3");
            var prompt = ids.Take(9).ToArray();
            float[] Run(bool reverse, out float[] step)
            {
                links.Reverse = reverse;
                var seq = engine.NewSequence();
                var logits = engine.Prefill(seq, prompt);
                step = engine.Step(new[] { seq }, [Sampler.ArgMax(logits)])[0];
                step = engine.Step(new[] { seq }, [Sampler.ArgMax(step)])[0];   // a replay of the captured step
                engine.Release(seq);
                return logits;
            }
            var inOrder = Run(false, out var stepInOrder);
            var reversed = Run(true, out var stepReversed);
            Assert.Equal(inOrder.Select(BitConverter.SingleToInt32Bits), reversed.Select(BitConverter.SingleToInt32Bits));
            Assert.Equal(stepInOrder.Select(BitConverter.SingleToInt32Bits), stepReversed.Select(BitConverter.SingleToInt32Bits));
        }
        finally
        {
            foreach (var b in buffers)
            {
                GpuEngine.HostFree(b);
            }
            GpuEngine.HostFree(links.Outbox);
        }
    }

    [Fact]
    public void Captured_Segments_Are_Captured_Again_When_A_Receive_Buffer_Moves()
    {
        if (!GpuAvailable() || Environment.GetEnvironmentVariable("AMQL_TP_GRAPHS") is "0")
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen3"), containerDir, "qwen3",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var full = Planner.Plan(container, "target", store);
        var options = new ShardOptions { PlannedContext = 256, KvFormat = "f32", BytesOf = TpCluster.DeviceBytes(store) };
        long total = ShardPlanner.Build(full, [long.MaxValue / 4], options).Bytes[0];
        var plan = ShardPlanner.Build(full, [total, total], options);
        Assert.True(plan.HoldsAny(1));
        int count = GpuEngine.ChunkRowsFor(full) * full.HiddenSize;
        var links = new MovableInboxLinks(count * 4);
        IntPtr a = GpuEngine.HostAlloc(count * 4), b = GpuEngine.HostAlloc(count * 4);
        void Fill(IntPtr at, float value) => Marshal.Copy(Enumerable.Repeat(value, count).ToArray(), 0, at, count);
        try
        {
            Fill(a, 0f);
            Fill(b, 0f);
            links.Partial = a;
            var slice = ShardSlicer.Slice(full, plan, 0);
            using var engine = GpuEngine.CreateShard(new ShardRole { Node = 0, Plan = plan, Full = full, Coordinator = links },
                slice.Plan, new WeightLoader(store).WithSlices(slice.Slices));
            var (ids, _) = ArchZooTests.Golden("qwen3");
            var seq = engine.NewSequence();
            engine.Reserve(seq, 64);   // no cache growth (which captures again on its own) in what follows
            int token = Sampler.ArgMax(engine.Prefill(seq, ids.Take(5).ToArray()));
            token = Sampler.ArgMax(engine.Step(new[] { seq }, [token])[0]);
            Assert.Equal(1, engine.TpCaptures);
            token = Sampler.ArgMax(engine.Step(new[] { seq }, [token])[0]);
            Assert.Equal(1, engine.TpCaptures);   // replayed

            // The partial moves; the old buffer would poison a replay that still read it.
            Fill(a, float.NaN);
            links.Partial = b;
            var moved = engine.Step(new[] { seq }, [token])[0];
            Assert.All(moved, v => Assert.True(float.IsFinite(v)));
            Assert.Equal(2, engine.TpCaptures);

            // And the replays do read the partial: poisoned where it now is, the logits are too.
            engine.Step(new[] { seq }, [Sampler.ArgMax(moved)]);
            Assert.Equal(2, engine.TpCaptures);
            Fill(b, float.NaN);
            var poisoned = engine.Step(new[] { seq }, [Sampler.ArgMax(moved)])[0];
            Assert.Equal(2, engine.TpCaptures);
            Assert.Contains(poisoned, float.IsNaN);
            engine.Release(seq);
        }
        finally
        {
            GpuEngine.HostFree(a);
            GpuEngine.HostFree(b);
            GpuEngine.HostFree(links.Outbox);
        }
    }

    [Fact]
    public async Task A_Patch_And_A_Context_Extension_Reach_Every_Node()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen3"), containerDir, "qwen3",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        ContextExtension extension;
        using (var probe = Vindex3Container.Open(containerDir))
        {
            long trained = probe.Graph!.Components.First(c => c.Role == ComponentRole.PrimaryText).Execution!.ContextLength!.Value;
            extension = new ContextExtension(trained * 4, "linear");   // every sequence at the scaled frequencies
        }
        using var container = Vindex3Container.Open(containerDir, extension);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);

        // A patch on a row-sliced, a column-sliced and an FFN tensor of every layer.
        var entries = new List<WeightPatchEntry>();
        foreach (var layer in plan.Layers)
        {
            foreach (var operand in new[] { layer.Attention!.QProj, layer.Attention.OProj, layer.Ffn!.Dense!.Down })
            {
                var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
                var delta = Enumerable.Range(0, (int)(shape[0] * shape[1])).Select(i => 0.02f * MathF.Sin(i * 0.37f)).ToArray();
                entries.Add(new WeightPatchEntry(operand.ObjectId, operand.TensorName, shape, delta));
            }
        }
        string patchFile = Path.Combine(dir.Path, "edit.safetensors");
        WeightPatch.Save(patchFile, entries);
        var patch = WeightPatch.Load(patchFile);

        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp });
        using var cluster = await TpCluster.FormAsync(containerDir,
            new TpClusterOptions { CoordinatorCapacityBytes = 1L << 28, Link = Tcp, KvFormat = "f32", PatchPath = patchFile, Context = extension },
            [new TpPeer { EndPoint = node.EndPoint, CapacityBytes = 1L << 28 }], "sesame", 512);
        Assert.True(cluster.Plan.HoldsAny(1));
        var tp = cluster.Engine;
        using var session = new DecodeSession(plan, store, patch);
        var (ids, _) = ArchZooTests.Golden("qwen3");
        var prompt = ids.Take(9).ToArray();
        session.ExactGpuPrefill = true;
        var expected = session.Prefill(prompt).FirstRow().ToArray();
        Assert.Equal("gpu", session.Backend);
        tp.ExactPrefill = true;
        var seq = tp.NewSequence();
        AssertClose(tp.Prefill(seq, prompt), expected, "patched and extended across two nodes");

        // Without the patch the logits are not these: the nodes did run it.
        using var plain = new DecodeSession(plan, store);
        plain.ExactGpuPrefill = true;
        var unpatched = plain.Prefill(prompt).FirstRow().ToArray();
        Assert.True(unpatched.Zip(expected).Max(p => Math.Abs(p.First - p.Second)) > 1e-2);
    }

    [Fact]
    public async Task A_Node_Leaving_Ends_The_Cluster()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var dir = new TempDir();
        string containerDir = Path.Combine(dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen3"), containerDir, "qwen3",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp });
        using var cluster = await TpCluster.FormAsync(containerDir,
            new TpClusterOptions { CoordinatorCapacityBytes = 1L << 28, Link = Tcp, KvFormat = "f32" },
            [new TpPeer { EndPoint = node.EndPoint, CapacityBytes = 1L << 28 }], "sesame", 512);
        var m = Assert.Single(node.Memberships);
        Assert.True(node.Leave(m.Id));
        for (int i = 0; i < 100 && node.Memberships.Count > 0; i++)
        {
            await Task.Delay(50);
        }
        Assert.Empty(node.Memberships);
        var seq = Record.Exception(() => cluster.Engine.Prefill(cluster.Engine.NewSequence(), [1, 2, 3]));
        Assert.NotNull(seq);
    }
}
