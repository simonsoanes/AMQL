using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using Amql.Inference;
using Amql.Inference.Distributed;

namespace Amql.Cli;

// ── tensor parallelism on the command line (docs/tensor-parallel.md) ──────────
//
//   amql-cli tp-worker --listen ip:port --cluster-key K [--capacity GB] [--device N] [--page-dir DIR]
//   amql-cli generate|bench <container> … --tp host:port[,…] --tp-local d[,…]
//            [--tp-key K] [--tp-capacity GB[,…]] [--tp-context N] [--tp-plan] [--tp-divide all|none|experts,…]
//
// The cluster lives for the command: formed before it runs, released after.

internal static partial class Program
{
    /// <summary>The distributed engine a <c>--tp</c> command runs on (null otherwise).</summary>
    internal static GpuEngine? DistributedEngine { get; private set; }

    /// <summary>The patch file the distributed engine's nodes run under (null: none).</summary>
    internal static string? DistributedPatch { get; private set; }

    private static readonly string[] TpValueOptions = ["--tp", "--tp-local", "--tp-key", "--tp-capacity", "--tp-context", "--tp-divide"];

    /// <summary><c>--tp-divide all|none|experts,indexed-attention,linear-attention,vocabulary</c>:
    /// which divisions the planner may make (default all; none is the first version's plan).</summary>
    private static ShardDivisions TpDivisions(string? text)
    {
        if (text is null or "all")
        {
            return ShardDivisions.All;
        }
        var divisions = ShardDivisions.None;
        foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            divisions |= part switch
            {
                "none" => ShardDivisions.None,
                "experts" => ShardDivisions.Experts,
                "indexed-attention" => ShardDivisions.IndexedAttention,
                "linear-attention" => ShardDivisions.LinearAttention,
                "vocabulary" => ShardDivisions.Vocabulary,
                _ => throw new CliException($"--tp-divide takes all, none or experts, indexed-attention, linear-attention, vocabulary; not '{part}'"),
            };
        }
        return divisions;
    }

    private static bool TensorParallelRequested(string[] args) =>
        args.Skip(1).Any(a => a is "--tp" or "--tp-local" or "--tp-plan");

    private static string? ClusterKey(string[] args, string option) =>
        OptionValue(args, option) ?? (Environment.GetEnvironmentVariable("AMQL_CLUSTER_KEY") is { Length: > 0 } k ? k : null);

    private static IPEndPoint ParseEndPoint(string text)
    {
        if (IPEndPoint.TryParse(text, out var ip) && ip.Port != 0)
        {
            return ip;
        }
        int colon = text.LastIndexOf(':');
        if (colon > 0 && int.TryParse(text[(colon + 1)..], out int port))
        {
            var host = text[..colon];
            var address = Dns.GetHostAddresses(host).FirstOrDefault(a => a.AddressFamily == AddressFamily.InterNetwork)
                ?? throw new CliException($"'{host}' has no IPv4 address");
            return new IPEndPoint(address, port);
        }
        throw new CliException($"'{text}' is not host:port");
    }

    private static long? Gigabytes(string? text) =>
        text is null or "" or "-" ? null
        : double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double gb) && gb >= 0 ? (long)(gb * 1e9)
        : throw new CliException($"'{text}' is not a capacity in GB");

    /// <summary>Forms the cluster, runs the command on it, releases it (and any local workers).</summary>
    private static int WithTensorParallel(string[] args)
    {
        string command = args[0];
        var rest = args[1..];
        string container = Arg(rest, 0) ?? throw new CliException($"{command} requires a container directory");
        var remote = (OptionValue(rest, "--tp") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(ParseEndPoint).ToList();
        var devices = (OptionValue(rest, "--tp-local") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(d => int.TryParse(d, out int v) && v >= 0 ? v : throw new CliException($"--tp-local takes device ordinals, not '{d}'")).ToList();
        if (remote.Count + devices.Count == 0)
        {
            throw new CliException("--tp-plan needs --tp host:port[,…] or --tp-local <device>[,…]");
        }
        string? key = ClusterKey(rest, "--tp-key");
        if (key is null && remote.Count > 0)
        {
            throw new CliException("--tp needs the cluster key: --tp-key K or AMQL_CLUSTER_KEY");
        }
        key ??= Convert.ToHexString(System.Security.Cryptography.RandomNumberGenerator.GetBytes(24));   // local workers only: a one-off key
        var capacities = (OptionValue(rest, "--tp-capacity") ?? "").Split(',', StringSplitOptions.TrimEntries).Select(Gigabytes).ToList();
        long context = IntOptionOrNull(rest, "--tp-context")
            ?? (command == "bench" ? IntOption(rest, "--prompt-tokens", 32) + IntOption(rest, "--steps", 64) + 64 : 8192);

        // The command itself sees none of the --tp options.
        var stripped = new List<string> { command };
        for (int i = 0; i < rest.Length; i++)
        {
            if (TpValueOptions.Contains(rest[i]))
            {
                i++;
                continue;
            }
            if (rest[i] == "--tp-plan")
            {
                continue;
            }
            stripped.Add(rest[i]);
        }

        var workers = new List<Process>();
        try
        {
            remote.AddRange(StartLocalWorkers(devices, key, workers));
            var peers = remote.Select((endpoint, i) => new TpPeer { EndPoint = endpoint, CapacityBytes = i + 1 < capacities.Count ? capacities[i + 1] : null }).ToList();
            var options = new TpClusterOptions
            {
                // A patch goes to every node at the join; the command's own session reads it too.
                PatchPath = OptionValue(rest, "--patch"),
                CoordinatorCapacityBytes = capacities.Count > 0 ? capacities[0] : null,
                Divisions = TpDivisions(OptionValue(rest, "--tp-divide")),
                Log = CliProgress.Verbose ? line => Console.Error.WriteLine(line.TrimEnd()) : null,   // the plan, with --verbose
            };
            if (HasOption(rest, "--tp-plan"))
            {
                var plan = TpCluster.PlanAsync(container, options, peers, key, context).GetAwaiter().GetResult();
                Console.WriteLine(plan.Describe());
                return ExitOk;
            }
            var clock = Stopwatch.StartNew();
            using var cluster = TpCluster.FormAsync(container, options, peers, key, context).GetAwaiter().GetResult();
            Console.Error.WriteLine($"tp: {cluster.Plan.Nodes} nodes formed in {clock.Elapsed.TotalSeconds:F1} s (plan {cluster.Plan.Fingerprint}): " +
                string.Join(", ", cluster.Nodes.Select(n => $"node {n.Node} {n.Address} {ShardPlanGb(n.Bytes)}{(n.Link.Length > 0 ? " " + n.Link : "")}")));
            foreach (string line in cluster.Plan.Defaults)
            {
                Console.Error.WriteLine($"tp: default: {line}");
            }
            DistributedEngine = cluster.Engine;
            DistributedPatch = options.PatchPath;
            try
            {
                int result = command == "bench" ? Bench(stripped.Skip(1).ToArray()) : Generate(stripped.Skip(1).ToArray());
                var (count, mean) = cluster.ExchangeStats;
                Console.Error.WriteLine($"tp: {count:N0} operator exchanges, {mean:F0} us each from input out to the last partial in");
                return result;
            }
            finally
            {
                DistributedEngine = null;
                DistributedPatch = null;
            }
        }
        finally
        {
            foreach (var w in workers)
            {
                try
                {
                    if (!w.HasExited)
                    {
                        w.Kill(entireProcessTree: true);
                    }
                    w.WaitForExit(10_000);
                }
                catch (Exception)
                {
                    // It is going anyway.
                }
                w.Dispose();
            }
        }
    }

    private static string ShardPlanGb(long bytes) => (bytes / 1e9).ToString("F2", CultureInfo.InvariantCulture) + " GB";

    /// <summary>Starts a tp-worker process per device ordinal on loopback (CUDA_VISIBLE_DEVICES
    /// set to the ordinal, the key in its environment) and waits until each listens.</summary>
    private static List<IPEndPoint> StartLocalWorkers(IReadOnlyList<int> devices, string key, List<Process> started,
        IReadOnlyList<string>? extraArgs = null)
    {
        var endpoints = new List<IPEndPoint>();
        string exe = Environment.ProcessPath ?? throw new CliException("cannot find this executable to start local workers");
        foreach (int device in devices)
        {
            int port = FreeLoopbackPort();
            var info = new ProcessStartInfo(exe)
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
            };
            foreach (var a in new[] { "tp-worker", "--listen", $"127.0.0.1:{port}", "--device", device.ToString(CultureInfo.InvariantCulture),
                         "--exit-with", Environment.ProcessId.ToString(CultureInfo.InvariantCulture) }.Concat(extraArgs ?? []))
            {
                info.ArgumentList.Add(a);
            }
            info.Environment["AMQL_CLUSTER_KEY"] = key;
            info.Environment["CUDA_VISIBLE_DEVICES"] = device.ToString(CultureInfo.InvariantCulture);
            var process = Process.Start(info) ?? throw new CliException($"could not start a worker for device {device}");
            started.Add(process);
            var ready = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            int index = started.Count;
            process.OutputDataReceived += (_, e) =>
            {
                if (e.Data is null)
                {
                    ready.TrySetException(new CliException($"local worker {index} (device {device}) exited before it listened"));
                    return;
                }
                if (e.Data.StartsWith("tp-worker: listening", StringComparison.Ordinal))
                {
                    ready.TrySetResult();
                }
                if (CliProgress.Verbose || !e.Data.StartsWith("tp-worker: listening", StringComparison.Ordinal))
                {
                    Console.Error.WriteLine($"[worker {index}] {e.Data}");
                }
            };
            process.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is { Length: > 0 } line && !line.StartsWith("amql-cli —", StringComparison.Ordinal))
                {
                    Console.Error.WriteLine($"[worker {index}] {line}");
                }
            };
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            if (!ready.Task.Wait(TimeSpan.FromSeconds(60)))
            {
                throw new CliException($"local worker {index} (device {device}) did not start listening in 60 s");
            }
            endpoints.Add(new IPEndPoint(IPAddress.Loopback, port));
        }
        return endpoints;
    }

    private static int FreeLoopbackPort()
    {
        var probe = new TcpListener(IPAddress.Loopback, 0);
        probe.Start();
        int port = ((IPEndPoint)probe.LocalEndpoint).Port;
        probe.Stop();
        return port;
    }

    /// <summary><c>tp-worker</c>: a node that waits to be joined, until it is stopped.</summary>
    private static int TpWorker(string[] args)
    {
        if (OptionValue(args, "--device") is { } device)
        {
            // Before anything touches CUDA: this process sees that device alone, as device 0.
            Environment.SetEnvironmentVariable("CUDA_VISIBLE_DEVICES", device);
        }
        var listen = ParseEndPoint(OptionValue(args, "--listen") ?? throw new CliException("tp-worker needs --listen ip:port"));
        string? key = ClusterKey(args, "--cluster-key");
        if (key is null)
        {
            throw new CliException("tp-worker needs a cluster key (--cluster-key K or AMQL_CLUSTER_KEY): a node without one refuses every join");
        }
        var options = new TpNodeOptions
        {
            Key = key,
            DefaultCapacityBytes = Gigabytes(OptionValue(args, "--capacity")) ?? TrainWorkerCapacity(args),
            ContainerRoots = (OptionValue(args, "--containers") ?? "").Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
            CoordinatorTimeout = TimeSpan.FromSeconds(IntOption(args, "--timeout", 60)),
            Log = line => Console.WriteLine(line),
            Training = TrainWorkerHost(args),   // training memberships (Program.TrainParallel.cs)
            PageRoot = OptionValue(args, "--page-dir"),   // saved marks' pages, a folder per membership (default: the temp folder's)
        };
        var node = TpNode.Start(listen, options);
        Console.WriteLine($"tp-worker: listening on {node.EndPoint}");
        using var stop = new ManualResetEventSlim();
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            stop.Set();
        };
        AppDomain.CurrentDomain.ProcessExit += (_, _) => stop.Set();
        // A worker started for one command (--tp-local) goes when that command does, however it ends.
        System.Threading.Timer? watch = null;
        if (IntOptionOrNull(args, "--exit-with") is { } parent)
        {
            watch = new System.Threading.Timer(_ =>
            {
                try
                {
                    using var p = Process.GetProcessById(parent);
                    if (p.HasExited)
                    {
                        stop.Set();
                    }
                }
                catch (ArgumentException)
                {
                    stop.Set();
                }
            }, null, TimeSpan.FromSeconds(2), TimeSpan.FromSeconds(2));
        }
        stop.Wait();
        watch?.Dispose();
        node.DisposeAsync().AsTask().Wait(TimeSpan.FromSeconds(30));
        return ExitOk;
    }
}
