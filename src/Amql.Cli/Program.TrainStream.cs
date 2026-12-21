using System.Globalization;
using Amql.Inference;
using Amql.Train;

namespace Amql.Cli;

// train --stream (docs/training.md, "Streaming"): weights, gradients and optimiser state in tiers (the container, a
// disk store, host RAM, the device), each layer and each routed expert read in when the walk needs it.
internal static partial class Program
{
    private static readonly string[] StreamValueOptions = ["--stream-vram", "--stream-ram", "--stream-disk"];

    private static bool StreamRequested(string[] args) =>
        args.Skip(1).Any(a => a is "--stream" or "--stream-plan" || StreamValueOptions.Contains(a));

    /// <summary>
    /// The stream's budgets: <c>--stream-vram GB</c>, <c>--stream-ram GB</c>, <c>--stream-disk DIR [GB]</c>, or by
    /// default half of <c>--gpu-memory</c> (8 GiB without it), a third of the RAM free now (at most 64 GiB), and the
    /// run's <c>stream/</c> directory with nine tenths of its drive's free space.
    /// </summary>
    private static StreamOptions StreamOptionsFrom(string[] args, string outDir, IBackend backend)
    {
        static long Gib(double gb) => (long)(gb * (1L << 30));
        double? Gb(string name)
        {
            if (OptionValue(args, name) is not { } s)
            {
                return null;
            }
            if (!double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double gb) || gb <= 0)
            {
                throw new CliException($"{name} needs a size in GiB, e.g. {name} 8");
            }
            return gb;
        }
        var memory = GC.GetGCMemoryInfo();
        long freeRam = Math.Max(1L << 30, memory.TotalAvailableMemoryBytes - memory.MemoryLoadBytes);
        var o = new StreamOptions
        {
            DeviceBytes = Gb("--stream-vram") is { } v ? Gib(v)
                : ComputeBudget.GpuMemoryBytes is > 0 and long cap ? cap / 2
                : backend.Kind == DeviceKind.Cuda ? 8L << 30 : Math.Max(1L << 30, freeRam / 4),
            HostBytes = Gb("--stream-ram") is { } r ? Gib(r) : Math.Clamp(freeRam / 3, 1L << 30, 64L << 30),
            Fuse = !HasOption(args, "--stream-no-fuse"),
        };
        // --stream-disk DIR [GB]: the size is optional (a number after the directory).
        int at = Array.IndexOf(args, "--stream-disk");
        string dir = at >= 0 && at + 1 < args.Length ? args[at + 1] : Path.Combine(outDir, "stream");
        o.DiskDirectory = Path.GetFullPath(dir);
        if (at >= 0 && at + 2 < args.Length && double.TryParse(args[at + 2], NumberStyles.Float, CultureInfo.InvariantCulture, out double disk) && disk > 0)
        {
            o.DiskBytes = Gib(disk);
        }
        else
        {
            Directory.CreateDirectory(o.DiskDirectory);
            var drive = new DriveInfo(Path.GetPathRoot(o.DiskDirectory)!);
            o.DiskBytes = drive.AvailableFreeSpace / 10 * 9;
        }
        return o;
    }

    /// <summary>What streamed training does not combine with, said before anything loads.</summary>
    private static void StreamRefusals(string[] args, TrainOptions o)
    {
        if (TensorParallelRequested(args))
        {
            throw new CliException("--stream trains on one node (its network tier is not built yet); not with --tp / --tp-local");
        }
        if (o.Teacher is not null)
        {
            throw new CliException("--stream does not take --teacher");
        }
        if (o.Optimizer is not (Optimizer.AdamW or Optimizer.Rowan))
        {
            throw new CliException($"--stream steps AdamW and Rowan, not {o.Optimizer.ToString().ToLowerInvariant()}");
        }
        if (o.TrainRows is not null)
        {
            throw new CliException("--stream does not take --train-rows");
        }
        if (!o.Recompute)
        {
            throw new CliException("--stream recomputes each layer in the backward pass; not with --no-recompute");
        }
    }

    private static void PrintStreamPlan(ParameterStream stream, bool full)
    {
        var plan = stream.Plan();
        var so = stream.Options;
        Console.WriteLine($"stream:    device {StreamOptions.Gb(so.DeviceBytes)}, host {StreamOptions.Gb(so.HostBytes)}, " +
                          $"disk {StreamOptions.Gb(so.DiskBytes)} in {so.DiskDirectory}{(so.Fuse ? "" : ", step not fused")}");
        Console.WriteLine($"           {plan.Units} units ({plan.Layers} layers, {plan.Experts} experts); weights {StreamOptions.Gb(plan.WeightBytes)}, " +
                          $"optimiser state {StreamOptions.Gb(plan.StateBytes)}, gradients up to {StreamOptions.Gb(plan.GradBytes)}; " +
                          $"largest layer at once {StreamOptions.Gb(plan.LargestWorkingSet)}");
        Console.WriteLine($"           resident: device {plan.DeviceTier}; predicted per step: device in {StreamOptions.Gb(plan.HostToDevicePerStep)}, " +
                          $"out {StreamOptions.Gb(plan.DeviceToHostPerStep)}; disk read {StreamOptions.Gb(plan.DiskReadPerStep)}, " +
                          $"write {StreamOptions.Gb(plan.DiskWritePerStep)}");
        if (plan.LargestWorkingSet > so.DeviceBytes)
        {
            Console.WriteLine($"note:      the largest layer's weights and gradients ({StreamOptions.Gb(plan.LargestWorkingSet)}) exceed --stream-vram: " +
                              "the device holds it anyway while it computes");
        }
        if (!full)
        {
            return;
        }
        Console.WriteLine();
        Console.WriteLine($"{"unit",-12} {"params",6} {"weights",12} {"state",12} {"grads",12}  tier");
        foreach (var u in plan.Rows)
        {
            Console.WriteLine($"{u.Name,-12} {u.Parameters,6} {u.WeightBytes,12:N0} {u.StateBytes,12:N0} {u.GradBytes,12:N0}  {u.Tier}");
        }
    }
}
