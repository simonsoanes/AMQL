using System.Globalization;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Cli;

// train --stream (docs/training.md, "Streaming"): weights, gradients and optimiser state in tiers (the container, a
// disk store, host RAM, the device), each layer and each routed expert read in when the walk needs it.
internal static partial class Program
{
    private static readonly string[] StreamValueOptions = ["--stream-vram", "--stream-ram", "--stream-disk", "--stream-head"];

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
        // --stream-head HOST:PORT: a worker of a head's store (train serve-stream there); no disk store here.
        if (OptionValue(args, "--stream-head") is { } head)
        {
            // The run's id, kept in its directory: a fresh run needs a fresh head store, a resumed one the same run's.
            bool resume = HasOption(args, "--resume");
            string idFile = Path.Combine(outDir, StreamStoreServer.RunFile);
            string runId;
            if (resume && File.Exists(idFile))
            {
                runId = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(idFile))!["run"]!.GetValue<string>();
            }
            else if (resume)
            {
                throw new CliException($"--resume --stream-head: {outDir} has no {StreamStoreServer.RunFile} naming the head's run");
            }
            else
            {
                runId = Guid.NewGuid().ToString("N");
                Directory.CreateDirectory(outDir);
                File.WriteAllText(idFile, new System.Text.Json.Nodes.JsonObject { ["run"] = runId }.ToJsonString());
            }
            o.Remote = StreamRemoteClient.Connect(ParseEndPoint(head), StreamKey(args), runId, fresh: !resume);
            o.DiskDirectory = OptionValue(args, "--stream-disk") is { } spill ? Path.GetFullPath(spill) : null;
            return o;
        }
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
        if (DataParallelRequested(args) && o.DataParallel is { LocalSteps: > 0 })
        {
            throw new CliException("--stream is data-parallel in step mode only (--dp-sync step), not under local SGD (every:K)");
        }
        if (DataParallelRequested(args) && OptionValue(args, "--stream-head") is not null)
        {
            throw new CliException("--stream-head is one worker of a head's store; a data-parallel run's head holds the store itself (not with --dp)");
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

    /// <summary>The network tier's key: the cluster key (--tp-key or AMQL_CLUSTER_KEY), hashed.</summary>
    private static byte[] StreamKey(string[] args) =>
        SHA256.HashData(Encoding.UTF8.GetBytes(ClusterKey(args, "--tp-key")
                                               ?? throw new CliException("the stream's network tier needs the cluster key: --tp-key K or AMQL_CLUSTER_KEY")));

    /// <summary>
    /// train serve-stream CONTAINER --out DIR --listen PORT [--tp-key K] [the run's --optimizer, --freeze, --train-only,
    /// --no-nvfp4-aware, --nvfp4 native, --nvfp4-residual, --optimizer-state] [--stream-ram GB] [--stream-disk DIR [GB]]: the head of a streamed run. Its store is the canonical
    /// copy (read from the container, changed parts in DIR/stream), its checkpoints the run's (DIR/checkpoints);
    /// workers (train ... --stream-head HOST:PORT) read every part from it and write every change back. Until Ctrl+C.
    /// </summary>
    private static int TrainServeStream(string[] args)
    {
        string containerDir = Arg(args, 0) ?? throw new CliException("train serve-stream requires a container directory");
        string outDir = OptionValue(args, "--out") ?? throw new CliException("train serve-stream requires '--out <dir>' (the store and checkpoints)");
        int port = int.TryParse(OptionValue(args, "--listen"), out int p) && p > 0 ? p
            : throw new CliException("train serve-stream requires '--listen <port>'");
        var key = StreamKey(args);
        var o = TrainOptionsFrom(args, null);
        if (HasOption(args, "--reset") && Directory.Exists(outDir))
        {
            // A fresh store: the last run's checkpoints, changed parts and identity deleted.
            foreach (var d in new[] { Path.Combine(outDir, Trainer.CheckpointDir), Path.Combine(outDir, "stream") })
            {
                if (Directory.Exists(d)) Directory.Delete(d, recursive: true);
            }
            foreach (var file in new[] { StreamStoreServer.RunFile, Trainer.LatestFile })
            {
                File.Delete(Path.Combine(outDir, file));
            }
            Console.WriteLine($"reset:     {outDir}");
        }
        Directory.CreateDirectory(outDir);
        File.WriteAllText(Path.Combine(outDir, "run.json"),
            new System.Text.Json.Nodes.JsonObject { ["container"] = Path.GetFullPath(containerDir), ["head"] = true }.ToJsonString());
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var startPatch = OptionValue(args, "--patch") is { } pp ? WeightPatch.Load(pp) : null;
        var backend = new CpuBackend(1);
        using var model = new TrainableModel(plan, store, backend, TrainSelection.From(o.TrainPatterns, o.FreezePatterns), 1, startPatch,
            o.Nvfp4Aware, o.Nvfp4Native ? new Nvfp4NativeSettings(o.Nvfp4Residual, o.Nvfp4Rounding) : null, streamed: true);
        var so = StreamOptionsFrom(args.Where(a => a != "--stream-head").ToArray(), outDir, backend);
        so.DeviceBytes = 0;
        using var stream = new ParameterStream(model, so, o);
        var server = new StreamStoreServer(stream, Path.Combine(outDir, Trainer.CheckpointDir), key, new IPEndPoint(IPAddress.IPv6Any, port),
            note: n => Console.WriteLine($"note:      {n}"));
        var plan2 = stream.Plan();
        Console.WriteLine($"head:      {containerDir} ({container.Index.Model}); {plan2.Units} units, weights {StreamOptions.Gb(plan2.WeightBytes)}, " +
                          $"optimiser state {StreamOptions.Gb(plan2.StateBytes)}; listening on {server.LocalEndPoint}");
        Console.WriteLine($"           store {so.DiskDirectory} (up to {StreamOptions.Gb(so.DiskBytes)}), host cache {StreamOptions.Gb(so.HostBytes)}; Ctrl+C stops");
        using var stop = new ManualResetEventSlim();
        ConsoleCancelEventHandler onCancel = (_, e) =>
        {
            e.Cancel = true;
            stop.Set();
        };
        Console.CancelKeyPress += onCancel;
        try
        {
            while (!stop.Wait(TimeSpan.FromSeconds(30)))
            {
                var t = stream.ResetTraffic();
                if (t.NetSent + t.NetReceived > 0)
                {
                    Console.WriteLine($"  served  {t.NetSent / 1048576.0:F1} MiB, received {t.NetReceived / 1048576.0:F1} MiB, store {StreamOptions.Gb(stream.DiskBytes)}");
                }
                if (server.Fault is { } fault)
                {
                    Console.Error.WriteLine($"warning: a worker's session failed: {fault.Message}");
                }
            }
        }
        finally
        {
            Console.CancelKeyPress -= onCancel;
            server.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        return 0;
    }
}
