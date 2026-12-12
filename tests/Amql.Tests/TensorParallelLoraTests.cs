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
/// A LoRA on a model spread across nodes (docs/tensor-parallel.md, "Weight patches"): its patch travels to the nodes
/// as the LoRA's factors and every node composes the same patch from them; a slice of a BF16 matrix under it stays
/// BF16 as the whole matrix does. These run anywhere.
/// </summary>
public sealed class TensorParallelLoraWireTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static int[] Bits(float[] values) => values.Select(BitConverter.SingleToInt32Bits).ToArray();

    [Fact]
    public void A_Lora_Patch_Travels_As_Its_Factors_And_Composes_The_Same_Patch_Bit_For_Bit()
    {
        string one = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "one"), [("o", "w", 300, 400), ("o", "v", 200, 200)], 0.5, 1);
        string two = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "two"), [("o", "w", 300, 400)], 2.0, 2);
        var patch = LoraAdapter.Compose([(LoraAdapter.Load(one), 1.0), (LoraAdapter.Load(two), -0.25)])!;
        Assert.True(patch.KeepStoredPrecision);
        Assert.Equal(3, patch.Factors!.Count);

        var bytes = TpPatchWire.Encode(patch)!;
        long dense = patch.Entries.Sum(e => e.ElementCount * 4);
        Assert.True(bytes.Length < dense / 10, $"{bytes.Length} bytes on the wire for {dense} bytes of deltas");
        var back = TpPatchWire.Decode(bytes)!;
        Assert.True(back.KeepStoredPrecision);
        Assert.Empty(WeightPatch.ChangedBetween(patch, back));   // compared bit for bit
        Assert.Equal(patch.Entries.Select(e => e.Key), back.Entries.Select(e => e.Key));
        foreach (var e in patch.Entries)
        {
            Assert.True(back.TryGet(e.ObjectId, e.TensorName, out var b));
            Assert.Equal(Bits(e.Delta), Bits(b.Delta));
        }

        // A patch of dense deltas goes as one, keeping how it is held on the device.
        var plain = WeightPatch.FromEntries(patch.Entries, keepStoredPrecision: true);
        var plainBack = TpPatchWire.Decode(TpPatchWire.Encode(plain))!;
        Assert.True(plainBack.KeepStoredPrecision);
        Assert.Null(plainBack.Factors);
        Assert.Empty(WeightPatch.ChangedBetween(plain, plainBack));
        Assert.False(TpPatchWire.Decode(TpPatchWire.Encode(WeightPatch.FromEntries(patch.Entries)))!.KeepStoredPrecision);

        Assert.Null(TpPatchWire.Encode(null));
        Assert.Null(TpPatchWire.Decode(null));
        Assert.Null(TpPatchWire.Decode([]));
    }
}

/// <summary>
/// A LoRA on a model spread over two in-process nodes (loopback TCP), held to the single engine under the same LoRA:
/// formed with it (each node's shard built under the patch, sent at the join), and put in and taken out while the
/// cluster serves (every node prepares its buffers, then all put them in place between two passes). The logits are
/// compared as the other distributed tests compare them (<see cref="TensorParallelGpuTests"/>: within 2e-3 of the
/// largest logit, or of 1). Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class TensorParallelLoraGpuTests : IDisposable
{
    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");
    private static readonly LinkOptions Tcp = new() { Transport = TransportPreference.TcpOnly, Stripes = 2 };
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly TempDir _dir = new();

    public TensorParallelLoraGpuTests() => GpuEngine.RequestedKvFormat = "f32";

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        _dir.Dispose();
    }

    private static bool GpuAvailable()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled && Environment.GetEnvironmentVariable("AMQL_TEST_REQUIRE_GPU") is "1")
        {
            Assert.Fail("AMQL_TEST_REQUIRE_GPU=1 but no CUDA device is enabled");
        }
        return CudaShim.Enabled;
    }

    private static double Worst(float[] a, float[] b, out double scale)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0;
        scale = 1e-6;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs(b[i]));
        }
        return worst;
    }

    private static bool Close(float[] a, float[] b) => Worst(a, b, out double scale) <= 2e-3 * Math.Max(1, scale);

    private static void AssertClose(float[] a, float[] b, string what)
    {
        double worst = Worst(a, b, out double scale);
        Assert.True(worst <= 2e-3 * Math.Max(1, scale), $"{what}: logits differ by {worst:G3} (largest {scale:G3})");
    }

    private sealed class Model(string dir, Vindex3Container container, OperandStore store, ComponentOpPlan plan, WeightPatch lora) : IDisposable
    {
        public string Dir => dir;
        public OperandStore Store => store;
        public ComponentOpPlan Plan => plan;
        public WeightPatch Lora => lora;

        public void Dispose()
        {
            store.Dispose();
            container.Dispose();
        }
    }

    /// <summary>The arch-zoo qwen3 model and a LoRA over row-divided (q, up), column-divided (o, down) projections of
    /// every layer.</summary>
    private Model Open()
    {
        string containerDir = Path.Combine(_dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Zoo, "qwen3"), containerDir, "qwen3",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        var container = Vindex3Container.Open(containerDir);
        var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        var targets = plan.Layers.SelectMany(l => new[] { l.Attention!.QProj, l.Attention.OProj, l.Ffn!.Dense!.Up, l.Ffn.Dense.Down })
            .Select(r => (r.ObjectId, r.TensorName, store.ShapeOf(r.ObjectId, r.TensorName)))
            .Select(t => (t.ObjectId, t.TensorName, t.Item3[0], t.Item3[1])).ToList();
        var lora = LoraAdapter.Load(AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "lora"), targets, 4.0, 3));
        lora.ValidateAgainst(store);
        lora.ValidateLiveMerge(store);
        return new Model(containerDir, container, store, plan, LoraAdapter.Compose([(lora, 1.0)])!);
    }

    private static readonly int[] Prompt = ArchZooTests.Golden("qwen3").Ids.Take(9).ToArray();

    private static float[] Local(Model m, WeightPatch? patch)
    {
        using var session = new DecodeSession(m.Plan, m.Store, patch);
        session.ExactGpuPrefill = true;
        var logits = session.Prefill(Prompt).FirstRow().ToArray();
        Assert.Equal("gpu", session.Backend);
        return logits;
    }

    private static float[] Prefill(GpuEngine tp)
    {
        var seq = tp.NewSequence();
        try
        {
            return tp.Prefill(seq, Prompt);
        }
        finally
        {
            tp.Release(seq);
        }
    }

    [Fact]
    public async Task A_Cluster_Formed_With_A_Lora_Gives_The_Single_Engines_Logits_Under_It()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var m = Open();
        var expected = Local(m, m.Lora);
        var unpatched = Local(m, null);
        Assert.True(unpatched.Zip(expected).Max(p => Math.Abs(p.First - p.Second)) > 1e-2, "the LoRA should change the logits");

        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp });
        using var cluster = await TpCluster.FormAsync(m.Dir,
            new TpClusterOptions { CoordinatorCapacityBytes = 1L << 28, Link = Tcp, KvFormat = "f32", Patch = m.Lora },
            [new TpPeer { EndPoint = node.EndPoint, CapacityBytes = 1L << 28 }], "sesame", 512);
        Assert.True(cluster.Plan.HoldsAny(1));
        Assert.Same(m.Lora, cluster.Patch);
        cluster.Engine.ExactPrefill = true;
        AssertClose(Prefill(cluster.Engine), expected, "formed with the LoRA, two nodes");
    }

    [Fact]
    public async Task A_Lora_Put_In_And_Taken_Out_While_The_Cluster_Serves_Changes_Every_Node_And_Returns_The_Base_Exactly()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var m = Open();
        var expected = Local(m, m.Lora);
        var unpatched = Local(m, null);

        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions { Key = "sesame", Link = Tcp });
        using var cluster = await TpCluster.FormAsync(m.Dir,
            new TpClusterOptions { CoordinatorCapacityBytes = 1L << 28, Link = Tcp, KvFormat = "f32" },
            [new TpPeer { EndPoint = node.EndPoint, CapacityBytes = 1L << 28 }], "sesame", 512);
        var tp = cluster.Engine;
        tp.ExactPrefill = true;
        Assert.Null(tp.ClusterPatchRefusal);
        var before = Prefill(tp);
        AssertClose(before, unpatched, "the base, two nodes");
        var held = tp.NewSequence();   // a sequence that lives through the change
        var first = tp.Prefill(held, Prompt);

        using (var change = tp.PrepareClusterPatch(new WeightLoader(m.Store, m.Lora)))
        {
            // Only prepared: every node still serves the old weights.
            Assert.Equal(before, Prefill(tp));
            Assert.Equal(2, change.Nodes.Count);
            Assert.Equal("patched", change.Mode);   // only the buffers the LoRA touches, on both nodes
            Assert.All(change.Nodes, n => Assert.True(n.Buffers > 0, $"node {n.Node} rewrites no buffer"));
            tp.ApplyClusterPatch(change);
        }
        AssertClose(Prefill(tp), expected, "the LoRA put in while serving, two nodes");
        var stepped = tp.Step(new[] { held }, [Sampler.ArgMax(first)])[0];
        Assert.All(stepped, v => Assert.True(float.IsFinite(v)));

        // Prepared and let go: nothing changes on any node.
        using (tp.PrepareClusterPatch(new WeightLoader(m.Store, null)))
        {
        }
        AssertClose(Prefill(tp), expected, "a change let go");

        using (var change = tp.PrepareClusterPatch(new WeightLoader(m.Store, null)))
        {
            tp.ApplyClusterPatch(change);
        }
        Assert.Equal(before, Prefill(tp));   // the stored weights again, bit for bit
        tp.Release(held);
    }

    /// <summary>Passes run on one thread while another puts the LoRA in and takes it out (both under one device lock,
    /// as amql-server runs them): every pass's logits are those of the base or of the LoRA, never a mix of a node on
    /// the old weights and a node on the new.</summary>
    [Fact]
    public async Task No_Pass_Mixes_Old_And_New_Weights_Across_The_Nodes()
    {
        if (!GpuAvailable())
        {
            return;
        }
        using var m = Open();
        var gate = new TpDeviceGate(new SemaphoreSlim(1, 1));
        await using var node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0),
            new TpNodeOptions { Key = "sesame", Link = Tcp, DeviceGate = gate });
        using var cluster = await TpCluster.FormAsync(m.Dir,
            new TpClusterOptions { CoordinatorCapacityBytes = 1L << 28, Link = Tcp, KvFormat = "f32", DeviceGate = gate },
            [new TpPeer { EndPoint = node.EndPoint, CapacityBytes = 1L << 28 }], "sesame", 512);
        var tp = cluster.Engine;
        gate.Run(() => tp.ExactPrefill = true);
        var plain = gate.Run(() => Prefill(tp));
        float[] lora;
        using (var change = tp.PrepareClusterPatch(new WeightLoader(m.Store, m.Lora)))
        {
            gate.Run(() => tp.ApplyClusterPatch(change));
        }
        lora = gate.Run(() => Prefill(tp));
        Assert.False(Close(plain, lora));

        using var stop = new CancellationTokenSource();
        var seen = new List<float[]>();
        var passes = Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                var logits = gate.Run(() => Prefill(tp));
                lock (seen)
                {
                    seen.Add(logits);
                }
            }
        });
        for (int i = 0; i < 6; i++)
        {
            using var change = tp.PrepareClusterPatch(new WeightLoader(m.Store, i % 2 == 0 ? null : m.Lora));
            gate.Run(() => tp.ApplyClusterPatch(change));
            await Task.Delay(20);
        }
        stop.Cancel();
        await passes;
        Assert.True(seen.Count > 6, $"only {seen.Count} passes ran");
        int old = 0, @new = 0;
        foreach (var logits in seen)
        {
            if (Close(logits, plain))
            {
                old++;
            }
            else if (Close(logits, lora))
            {
                @new++;
            }
            else
            {
                Assert.Fail($"a pass's logits are neither the base's ({Worst(logits, plain, out _):G3} off) nor the LoRA's ({Worst(logits, lora, out _):G3} off)");
            }
        }
        Assert.True(old > 0 && @new > 0, $"{old} passes on the base and {@new} on the LoRA");
    }
}
