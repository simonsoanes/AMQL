using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Latent experts off the device (GpuEngine.HostExperts.cs, GpuEngine.DiskExperts.cs) on the tiny
/// fixture <c>nemochonk-tiny</c>: in host memory, read from the container each pass, and divided over
/// the three places by what fits. The same kernels run on the same bytes, so no bit may change.
/// Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class LatentExpertPlacementGpuTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly TempDir _dir = new();
    private readonly string _placement = GpuEngine.ExpertPlacement, _kvFormat = GpuEngine.RequestedKvFormat;
    private readonly bool _stage = GpuEngine.StageExperts, _gather = GpuEngine.GatherExperts;
    private readonly long? _cap = ComputeBudget.GpuMemoryBytes;
    private readonly string? _reserve = Environment.GetEnvironmentVariable("AMQL_GPU_RESERVE_GB");

    public LatentExpertPlacementGpuTests(ITestOutputHelper output)
    {
        _output = output;
        GpuEngine.RequestedKvFormat = "f32";
    }

    public void Dispose()
    {
        GpuEngine.RequestedKvFormat = _kvFormat;
        Restore();
        _dir.Dispose();
    }

    private void Restore()
    {
        GpuEngine.DiskBounceLimit = 64L << 20;
        (GpuEngine.ExpertPlacement, GpuEngine.StageExperts, GpuEngine.GatherExperts) = (_placement, _stage, _gather);
        ComputeBudget.GpuMemoryBytes = _cap;
        GpuEngine.ExpertHostLimit = null;
        Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", _reserve);
        DeviceBudget.CountWeightsOnly = false;
    }

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(96)).ToArray();
    }

    private sealed record Placed(List<(string What, float[] Row)> Rows, (int DeviceStacks, long DeviceBytes, int HostStacks, long HostBytes) Memory,
        (int Stacks, long Bytes) Disk, long WeightBytes, long Staging, long Gathered, long Read, long Together, string? Refusal);

    /// <summary>Prompts, steps, a batch and two rewinds on an engine built with the experts placed as asked.</summary>
    private Placed Run(ComponentOpPlan plan, OperandStore store, string placement, bool stage = true, bool gather = true,
        long? cap = null, long? hostLimit = null, bool graphs = true, long bounce = 64L << 20)
    {
        GpuEngine? made;
        string? reason;
        try
        {
            (GpuEngine.ExpertPlacement, GpuEngine.StageExperts, GpuEngine.GatherExperts) = (placement, stage, gather);
            if (cap is not null)
            {
                // A cap of kilobytes: only the engine's own weights are counted, with no reserve (DeviceBudget.CountWeightsOnly).
                Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", "0");
                DeviceBudget.CountWeightsOnly = true;
                ComputeBudget.GpuMemoryBytes = cap;
            }
            GpuEngine.ExpertHostLimit = hostLimit;
            GpuEngine.DiskBounceLimit = bounce;
            made = GpuEngine.TryCreate(plan, new WeightLoader(store), out reason);
        }
        finally
        {
            Restore();
        }
        Assert.True(made is not null, reason);
        using var gpu = made;
        (GpuEngine.StageExperts, GpuEngine.GatherExperts) = (stage, gather);
        try
        {
            gpu.ExactPrefill = true;
            gpu.UseGraphs = graphs;
            var rows = new List<(string, float[])>();
            foreach (int length in new[] { 1, 2, 3, 40, 700 })
            {
                var seq = gpu.NewSequence();
                rows.AddRange(gpu.PrefillAll(seq, Tokens(length, length)).Select((r, t) => ($"{length}-token prompt, position {t}", r)));
                rows.AddRange(Tokens(6, 50 + length).Select((t, i) => ($"step {i} after {length}", gpu.Step([seq], [t])[0].ToArray())));
                gpu.Release(seq);
            }
            var seqs = Enumerable.Range(0, 4).Select(_ => gpu.NewSequence()).ToArray();
            for (int i = 0; i < seqs.Length; i++)
            {
                gpu.Prefill(seqs[i], Tokens(3 + 9 * i, 10 + i));
            }
            var feeds = seqs.Select((_, i) => Tokens(8, 20 + i)).ToArray();
            for (int s = 0; s < 8; s++)
            {
                var batch = gpu.Step(seqs, feeds.Select(f => f[s]).ToArray());
                rows.AddRange(batch.Select((r, i) => ($"batch step {s}, sequence {i}", r.ToArray())));
            }
            var marked = seqs[0];
            gpu.Mark(marked);
            for (int again = 0; again < 2; again++)
            {
                rows.AddRange(Tokens(5, 30).Select((t, i) => ($"step {i} past a mark, round {again}", gpu.Step([marked], [t])[0].ToArray())));
                gpu.Rewind(marked);
            }
            return new Placed(rows, gpu.ExpertPlacementCounts, gpu.ExpertDiskCounts, gpu.WeightBytes, gpu.StagingBytes, gpu.GatheredPasses,
                gpu.DiskExpertBytesRead, gpu.VisitBatchesTogether, gpu.WeightRefreshRefusal);
        }
        finally
        {
            Restore();
        }
    }

    [Fact]
    public void Experts_Off_The_Device_Change_No_Bit()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        string containerDir = Path.Combine(_dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(AppContext.BaseDirectory, "fixtures", "nemochonk-tiny"), containerDir, "tiny",
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int layers = plan.Layers.Count(l => l.StreamResidual?.LatentExperts is not null), stacks = 2 * layers;
        Assert.True(layers >= 2);

        var device = Run(plan, store, "device");
        Assert.Equal((stacks, 0, 0), (device.Memory.DeviceStacks, device.Memory.HostStacks, device.Disk.Stacks));
        Assert.Equal((0L, 0L, 0L), (device.Staging, device.Gathered, device.Read));
        long bytes = device.Memory.DeviceBytes, one = bytes / stacks;
        var auto = Run(plan, store, "auto");   // everything fits
        Assert.Equal(device.Memory, auto.Memory);
        Assert.Equal(device.WeightBytes, auto.WeightBytes);

        var host = Run(plan, store, "host");
        Assert.Equal((0, stacks, bytes, 0), (host.Memory.DeviceStacks, host.Memory.HostStacks, host.Memory.HostBytes, host.Disk.Stacks));
        Assert.True(host.Gathered > 0);
        Assert.True(host.Together > 0);   // its steps are still captured and queued
        Assert.Equal(device.WeightBytes - bytes + host.Staging, host.WeightBytes);
        Assert.True(host.WeightBytes < device.WeightBytes);
        Assert.NotNull(host.Refusal);
        var direct = Run(plan, store, "host", graphs: false);
        var whole = Run(plan, store, "host", gather: false);
        Assert.Equal(0, whole.Gathered);
        var mapped = Run(plan, store, "host", stage: false);
        Assert.Equal(device.WeightBytes - bytes, mapped.WeightBytes);

        var disk = Run(plan, store, "disk");
        Assert.Equal((0, 0, stacks, bytes), (disk.Memory.DeviceStacks, disk.Memory.HostStacks, disk.Disk.Stacks, disk.Disk.Bytes));
        Assert.True(disk.Read > 0);
        Assert.Equal(0, disk.Together);   // its batches step in turn
        Assert.Equal(device.WeightBytes - bytes + disk.Staging, disk.WeightBytes);
        Assert.NotNull(disk.Refusal);
        var unstaged = Run(plan, store, "disk", stage: false);   // the staging is made all the same

        var rounds = Run(plan, store, "disk", bounce: 1000);   // less than one expert at a time through the pinned buffer
        Assert.Equal(disk.Read, rounds.Read);

        // Chosen by what fits: room on the device for one stack beside the staging, on the host for one more.
        long cap = device.WeightBytes - bytes + host.Staging + one + one / 2;
        var divided = Run(plan, store, "auto", cap: cap, hostLimit: one);
        Assert.Equal((1, 1, stacks - 2), (divided.Memory.DeviceStacks, divided.Memory.HostStacks, divided.Disk.Stacks));
        Assert.True(divided.WeightBytes <= cap);
        var noDisk = Run(plan, store, "auto", cap: cap);
        Assert.Equal((1, stacks - 1, 0), (noDisk.Memory.DeviceStacks, noDisk.Memory.HostStacks, noDisk.Disk.Stacks));

        // One layer's two stacks in different places: device and disk, then host and disk.
        var deviceDisk = Run(plan, store, "auto", cap: cap, hostLimit: 0);
        Assert.Equal((1, 0, stacks - 1), (deviceDisk.Memory.DeviceStacks, deviceDisk.Memory.HostStacks, deviceDisk.Disk.Stacks));
        var hostDisk = Run(plan, store, "auto", cap: cap, hostLimit: 2 * one);
        Assert.Equal((1, 2, stacks - 3), (hostDisk.Memory.DeviceStacks, hostDisk.Memory.HostStacks, hostDisk.Disk.Stacks));

        foreach (var (name, other) in new[] { ("auto", auto), ("host", host), ("host without graphs", direct), ("host, whole stacks", whole),
                     ("host, mapped", mapped), ("disk", disk), ("disk, stage off", unstaged), ("disk in rounds", rounds), ("device and disk", deviceDisk), ("host and disk", hostDisk), ("divided", divided), ("device and host", noDisk) })
        {
            Assert.Equal(device.Rows.Count, other.Rows.Count);
            for (int i = 0; i < device.Rows.Count; i++)
            {
                Assert.True(other.Rows[i].Row.AsSpan().SequenceEqual(device.Rows[i].Row), $"{name}: {device.Rows[i].What} differs");
            }
            _output.WriteLine($"{name}: {other.Rows.Count} rows equal; weights on the device {other.WeightBytes:N0} (all there {device.WeightBytes:N0}), " +
                $"staging {other.Staging:N0}, host {other.Memory.HostBytes:N0}, disk {other.Disk.Bytes:N0}, read {other.Read:N0}");
        }
    }
}
