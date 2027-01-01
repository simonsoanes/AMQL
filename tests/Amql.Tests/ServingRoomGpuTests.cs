using Amql.Hf;
using Amql.Inference;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Small mixture-of-experts models under a <c>--gpu-memory</c> with room for what the engine says it needs and no more
/// (GpuEngine.Headroom.cs): the load, then a full batch of replies reading, marking, stepping and verifying together,
/// without an allocation refused. Each sequence is held to its own estimate. The models are too small to fill a cap with
/// expert stacks, so what this checks is the estimate; that placement leaves the room on a large model takes one loaded.
/// Skips without a CUDA device, and where the OS does not count the process's device memory.
/// </summary>
[Collection("gpu")]
public sealed class ServingRoomGpuTests(ITestOutputHelper output)
{
    private static readonly string Zoo = Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    [Theory]
    [InlineData("nvfp4")]
    [InlineData("fp16")]
    public void A_Full_Batch_Runs_In_The_Room_Placement_Keeps(string kvFormat)
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled || !DeviceBudget.ProcessHeld().Measured || GpuEngine.DeviceMemoryIsHost)
        {
            return;
        }
        string wasFormat = GpuEngine.RequestedKvFormat;
        int ran = 0;
        try
        {
            GpuEngine.RequestedKvFormat = kvFormat;
            foreach (string folder in Directory.GetDirectories(Zoo).Order())
            {
                using var dir = new TempDir();
                string path = Path.Combine(dir.Path, "c");
                ModelToContainer.Encode(folder, path, "tiny", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
                using var container = Vindex3Container.Open(path);
                using var store = container.CreateOperandStore();
                var plan = Planner.Plan(container, "target", store);
                if (plan.Layers.Any(l => l.Ffn?.Routed is not null) && GpuEngine.Unsupported(plan) is null)
                {
                    ran += Serve(Path.GetFileName(folder), plan, store) ? 1 : 0;
                }
            }
        }
        finally
        {
            GpuEngine.RequestedKvFormat = wasFormat;
        }
        Assert.True(ran > 0);
    }

    private bool Serve(string name, ComponentOpPlan plan, OperandStore store)
    {
        long? wasCap = ComputeBudget.GpuMemoryBytes;
        string? wasReserve = Environment.GetEnvironmentVariable("AMQL_GPU_RESERVE_GB");
        try
        {
            Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", null);
            // Once under a loose cap: what it estimates, and the library's own modules and workspaces loaded.
            DeviceNeeds needs;
            ComputeBudget.GpuMemoryBytes = DeviceBudget.ProcessHeld().Bytes + (4L << 30);
            using (var loose = GpuEngine.TryCreate(plan, new WeightLoader(store), out string? why))
            {
                Assert.True(loose is not null, why);
                if (loose.ServingRoom.Needs is not { } estimate)
                {
                    return false;   // the visit path: its own scratch and sequences, the fixed reserve
                }
                needs = estimate;
                Replies(name, loose, needs, plan.Output!.VocabSize);
            }
            // Then with the room it asks for and the smallest working reserve, and nothing beside.
            long before = DeviceBudget.ProcessHeld().Bytes, cap = before + needs.Reserve(512L << 20);
            ComputeBudget.GpuMemoryBytes = cap;
            using var tight = GpuEngine.TryCreate(plan, new WeightLoader(store), out string? reason);
            Assert.True(tight is not null, reason);
            long loaded = DeviceBudget.ProcessHeld().Bytes;
            Assert.Null(needs.HeadroomWarning(cap, loaded));
            Replies(name, tight, needs, plan.Output!.VocabSize);
            long after = DeviceBudget.ProcessHeld().Bytes;
            output.WriteLine($"{name}: held {before >> 20} MiB before, {loaded >> 20} loaded, {after >> 20} after a full batch, cap {cap >> 20}; " +
                             $"estimated scratch {needs.Scratch >> 20}, grown {needs.Grown >> 20}, a sequence {needs.PerSequence >> 10} KiB");
            Assert.True(after <= cap, $"{name}: {after:N0} held past a cap of {cap:N0}");
            return true;
        }
        finally
        {
            ComputeBudget.GpuMemoryBytes = wasCap;
            Environment.SetEnvironmentVariable("AMQL_GPU_RESERVE_GB", wasReserve);
        }
    }

    private static void Replies(string name, GpuEngine gpu, DeviceNeeds needs, int vocab)
    {
        int[] Tokens(int count, int seed)
        {
            var rng = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => rng.Next(vocab)).ToArray();
        }
        var seqs = Enumerable.Range(0, GpuEngine.MaxBatch).Select(_ => gpu.NewSequence()).ToArray();
        foreach (var (seq, i) in seqs.Select((s, i) => (s, i)))
        {
            gpu.Reserve(seq, GpuEngine.PlannedPositions);
            gpu.Prefill(seq, Tokens(1500 + 40 * i, i));
            gpu.Mark(seq);
        }
        for (int step = 0; step < 4; step++)
        {
            gpu.Step(seqs, Tokens(seqs.Length, 100 + step));
        }
        if (gpu.CanVerify)
        {
            // Without a drafter a pass scores MaxBatch rows at most: one reply at a time.
            foreach (var group in seqs.Chunk(gpu.HasDrafter ? seqs.Length : 1))
            {
                gpu.VerifyMany(group, group.Select((_, i) => Tokens(GpuEngine.MaxDrafts + 1, 200 + i)).ToArray());
            }
        }
        foreach (var seq in seqs)
        {
            Assert.True(gpu.DeviceBytes(seq) <= needs.PerSequence, $"{name}: a sequence holds {gpu.DeviceBytes(seq):N0}, estimated {needs.PerSequence:N0}");
            gpu.Release(seq);
        }
    }
}
