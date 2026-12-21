using System.Diagnostics;
using System.Globalization;
using Amql.Inference.Distributed;
using Amql.Train;

namespace Amql.Cli;

// ── train across replicas (docs/training.md, "Data-parallel") ───────────────
//
//   amql-cli train <container> … --dp host:port[,…] | --dp-local d|cpu[,…]
//            [--dp-key K] [--dp-capacity w0,w1,…] [--dp-sync step|every:K]
//            [--dp-outer avg|nesterov] [--dp-outer-lr 0.7] [--dp-outer-momentum 0.9]
//            [--dp-wire f32|bf16] [--dp-data head|local --dp-shard <file> …] [--dp-plan]
//
// Workers are tp-worker processes (the same handshake, key and transport); each holds a whole replica.

internal static partial class Program
{
    /// <summary>The replicas of a training command and any local workers.</summary>
    private sealed class DataParallelNodes : IDisposable
    {
        public required DataParallelRun Run { get; init; }
        public required List<Process> Workers { get; init; }

        public void Dispose()
        {
            try
            {
                Run.Dispose();
            }
            finally
            {
                StopWorkers(Workers);
            }
        }
    }

    private static bool DataParallelRequested(string[] args) =>
        args.Skip(1).Any(a => a is "--dp" or "--dp-local" or "--dp-plan");

    private static readonly string[] DataParallelOptions =
        ["--dp-key", "--dp-capacity", "--dp-sync", "--dp-outer", "--dp-outer-lr", "--dp-outer-momentum", "--dp-wire", "--dp-data", "--dp-shard"];

    /// <summary>
    /// The data-parallel settings of a training command into <paramref name="o"/>. A resumed step-mode run may name
    /// any replicas or none (its checkpoints are one node's); a resumed local-SGD run keeps its K and outer optimiser
    /// and needs its workers again.
    /// </summary>
    private static void DataParallelOptionsFrom(string[] args, TrainOptions o, TrainOptions? saved)
    {
        bool requested = DataParallelRequested(args);
        if (!requested)
        {
            if (DataParallelOptions.FirstOrDefault(x => HasOption(args, x)) is { } stray)
            {
                throw new CliException($"{stray} is for a data-parallel run (--dp or --dp-local)");
            }
            if (saved?.DataParallel is { LocalSteps: > 0 } local)
            {
                throw new CliException($"this run was started with --dp-sync every:{local.LocalSteps}: each worker keeps its own optimiser state, " +
                                       "so it resumes on the same number of workers (--dp or --dp-local)");
            }
            o.DataParallel = null;
            return;
        }
        if (TensorParallelRequested(args))
        {
            throw new CliException("--dp/--dp-local with --tp/--tp-local is not implemented: a run is data-parallel or tensor-parallel");
        }
        var s = new DataParallelSettings();
        string sync = OptionValue(args, "--dp-sync") ?? (saved?.DataParallel is { LocalSteps: > 0 } k ? $"every:{k.LocalSteps}" : "step");
        if (sync == "step")
        {
            s.LocalSteps = 0;
        }
        else if (sync.StartsWith("every:", StringComparison.Ordinal) && int.TryParse(sync[6..], out int steps) && steps >= 1)
        {
            s.LocalSteps = steps;
        }
        else
        {
            throw new CliException($"--dp-sync {sync}: step or every:K (K ≥ 1)");
        }
        s.Outer = OptionValue(args, "--dp-outer") ?? saved?.DataParallel?.Outer ?? "avg";
        if (s.Outer is not ("avg" or "nesterov"))
        {
            throw new CliException($"--dp-outer {s.Outer}: avg or nesterov");
        }
        double Number(string option, double fallback) =>
            OptionValue(args, option) is { } text ? double.Parse(text, CultureInfo.InvariantCulture) : fallback;
        // DiLoCo's outer rate and momentum (Douillard et al. 2023) for Nesterov; avg defaults to the plain mean.
        s.OuterLearningRate = Number("--dp-outer-lr", saved?.DataParallel?.OuterLearningRate ?? (s.Outer == "nesterov" ? 0.7 : 1.0));
        s.OuterMomentum = Number("--dp-outer-momentum", saved?.DataParallel?.OuterMomentum ?? 0.9);
        if (s.LocalSteps == 0 && (HasOption(args, "--dp-outer") || HasOption(args, "--dp-outer-lr") || HasOption(args, "--dp-outer-momentum")))
        {
            throw new CliException("--dp-outer, --dp-outer-lr and --dp-outer-momentum are for --dp-sync every:K");
        }
        if (s.Outer == "avg" && HasOption(args, "--dp-outer-momentum"))
        {
            throw new CliException("--dp-outer-momentum is for --dp-outer nesterov");
        }
        if (saved?.DataParallel is { LocalSteps: > 0 } before &&
            (before.LocalSteps != s.LocalSteps || before.Outer != s.Outer))
        {
            throw new CliException($"--dp-sync and --dp-outer cannot change on a resumed local-SGD run (it was started with every:{before.LocalSteps}, {before.Outer}). Start a new run instead.");
        }
        if (saved is not null && saved.DataParallel is not { LocalSteps: > 0 } && s.LocalSteps > 0)
        {
            throw new CliException("a run started on one node or in step mode resumes in step mode (--dp-sync step): local SGD needs every worker's optimiser state from the start");
        }
        s.Wire = OptionValue(args, "--dp-wire") ?? "f32";
        if (s.Wire is not ("f32" or "bf16"))
        {
            throw new CliException($"--dp-wire {s.Wire}: f32 or bf16");
        }
        string data = OptionValue(args, "--dp-data") ?? "head";
        if (data is not ("head" or "local"))
        {
            throw new CliException($"--dp-data {data}: head (the head sends each worker its sequences) or local (each worker reads its --dp-shard file)");
        }
        s.LocalData = data == "local";
        s.Shards = OptionValues(args, "--dp-shard");
        if (!s.LocalData && s.Shards.Count > 0)
        {
            throw new CliException("--dp-shard is for --dp-data local");
        }
        if (OptionValue(args, "--dp-capacity") is { } capacity)
        {
            s.Capacities = capacity.Split(',', StringSplitOptions.TrimEntries)
                .Select(c => double.TryParse(c, NumberStyles.Float, CultureInfo.InvariantCulture, out double w) && w >= 0 ? w
                    : throw new CliException($"--dp-capacity takes non-negative weights, the head first; not '{c}'")).ToList();
            if (s.Capacities.Sum() <= 0)
            {
                throw new CliException("--dp-capacity: some replica must train");
            }
        }
        if (s.LocalSteps > 0 && o.ClipNorm > 0 && o.Optimizer != Optimizer.Sven)
        {
            // Not refused: each replica clips its own gradient. Said so, since step mode clips the whole step's.
            Console.Error.WriteLine("note: under local SGD each replica clips its own gradient (--clip), not the step's");
        }
        o.DataParallel = s;
    }

    /// <summary>The replicas a training command names: <c>--dp</c> endpoints and <c>--dp-local</c> entries started here
    /// (a device ordinal trains on that device, <c>cpu</c> on the managed backend).</summary>
    private static (List<TpPeer> Peers, List<string> Names, string Key) DataParallelPeers(string[] args, List<Process> workers)
    {
        var remote = (OptionValue(args, "--dp") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(ParseEndPoint).ToList();
        var names = remote.Select(r => r.ToString()).ToList();
        var local = (OptionValue(args, "--dp-local") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
        if (remote.Count + local.Count == 0)
        {
            throw new CliException("a data-parallel run needs --dp host:port[,…] or --dp-local <device|cpu>[,…]");
        }
        string? key = OptionValue(args, "--dp-key") ?? ClusterKey(args, "--tp-key");
        if (key is null && remote.Count > 0)
        {
            throw new CliException("--dp needs the cluster key: --dp-key K or AMQL_CLUSTER_KEY");
        }
        key ??= Convert.ToHexString(System.Security.Cryptography.RandomNumberGenerator.GetBytes(24));   // local workers only: a one-off key
        string? threads = OptionValue(args, "--threads");
        foreach (var entry in local)
        {
            bool cpu = entry.Equals("cpu", StringComparison.OrdinalIgnoreCase);
            int device = cpu ? 0 : int.TryParse(entry, out int d) && d >= 0 ? d
                : throw new CliException($"--dp-local takes device ordinals or 'cpu', not '{entry}'");
            var extra = new List<string> { "--train-device", cpu ? "cpu" : "cuda" };
            if (threads is not null)
            {
                extra.AddRange(["--threads", threads]);
            }
            remote.AddRange(StartLocalWorkers([device], key, workers, extra));
            names.Add(cpu ? "local cpu" : $"local device {device}");
        }
        return (remote.Select(e => new TpPeer { EndPoint = e }).ToList(), names, key);
    }

    /// <summary>The replicas' names for <c>--dp-plan</c> (nothing started).</summary>
    private static List<string> DataParallelNames(string[] args) =>
        ["head (here)",
         .. (OptionValue(args, "--dp") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
         .. (OptionValue(args, "--dp-local") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
             .Select(e => e.Equals("cpu", StringComparison.OrdinalIgnoreCase) ? "local cpu" : $"local device {e}")];

    /// <summary>Forms the replicas of a training command (each worker loads the whole model from its own copy of the
    /// container); null when the command names none.</summary>
    private static DataParallelNodes? FormDataParallel(string[] args, string containerDir, TrainSelection selection, int maxSeq, TrainOptions o,
        bool eos, string? resumeCheckpoint, StreamReplicaSettings? stream = null)
    {
        if (o.DataParallel is null)
        {
            return null;
        }
        if (OptionValue(args, "--patch") is not null)
        {
            throw new CliException("--patch cannot start a data-parallel run: every worker would need the patch file (bake it into a container first)");
        }
        var workers = new List<Process>();
        try
        {
            var (peers, names, key) = DataParallelPeers(args, workers);
            var clock = Stopwatch.StartNew();
            var run = DataParallelRun.FormAsync(containerDir, selection, maxSeq, new DataParallelFormOptions
            {
                Options = o,
                Component = OptionValue(args, "--component") ?? "target",
                Nvfp4Aware = o.Nvfp4Aware,
                Eos = eos,
                Stream = stream,
                Log = CliProgress.Verbose ? line => Console.Error.WriteLine(line.TrimEnd()) : null,
            }, peers, key).GetAwaiter().GetResult();
            if (o.DataParallel.LocalSteps > 0 && resumeCheckpoint is not null)
            {
                run.ResumeFrom = resumeCheckpoint;
            }
            var s = o.DataParallel;
            Console.WriteLine($"replicas:  {run.Replicas} formed in {clock.Elapsed.TotalSeconds:F1} s: the head here, " + string.Join(", ", run.Describe()));
            Console.WriteLine($"           {(s.LocalSteps > 0 ? $"local SGD every {s.LocalSteps} steps, outer {s.Outer} lr {s.OuterLearningRate:G3}" + (s.Outer == "nesterov" ? $" momentum {s.OuterMomentum:G3}" : "") : "gradients summed on the head every step")}" +
                              $", capacities {string.Join(", ", DataParallelRun.Weights(s, run.Replicas).Select(w => w.ToString("G4", CultureInfo.InvariantCulture)))}" +
                              $", {s.Wire} on the wire, {(s.LocalData ? "each worker reads its own data" : "data from the head")}");
            return new DataParallelNodes { Run = run, Workers = workers };
        }
        catch
        {
            StopWorkers(workers);
            throw;
        }
    }

    /// <summary>A <c>tp-worker</c>'s reader of its own data (<c>--dp-data local</c>): the container's tokenizer, the
    /// head's sequence length and end-of-sequence choice.</summary>
    private static List<TrainSequence> ReplicaData(string containerPath, string dataPath, int seqLen, bool eos)
    {
        string tokenizerDir = ResolveTokenizerDir(containerPath, []);
        int? eosToken = eos ? EosToken(tokenizerDir) ?? throw new CliException("--eos: generation_config.json names no eos_token_id") : null;
        return ReadTrainSequences(dataPath, Tokenizer(tokenizerDir), seqLen, eosToken, out _);
    }

    /// <summary>A <c>dp</c> line on the console: each replica's sequences and seconds, the time to collate and send
    /// back, and the megabytes moved.</summary>
    private static void PrintDataParallel(System.Text.Json.Nodes.JsonObject node)
    {
        var parts = new List<string>();
        double moved = 0;
        foreach (var r in node["replicas"]!.AsArray())
        {
            double? seconds = r!["seconds"]?.GetValue<double>();
            parts.Add($"{r["replica"]}: {r["sequences"]} seq" + (seconds is { } sec ? $" {sec:F2} s" : ""));
            moved += r["bytesToHead"]!.GetValue<double>() + r["bytesFromHead"]!.GetValue<double>();
        }
        string timing = node["gatherSeconds"] is { } g
            ? $"gather {g.GetValue<double>():F2} s, broadcast {node["broadcastSeconds"]!.GetValue<double>():F2} s"
            : $"outer {node["outerSeconds"]!.GetValue<double>():F2} s, broadcast {node["broadcastSeconds"]!.GetValue<double>():F2} s";
        Console.WriteLine($"  dp      {string.Join(", ", parts)}; {timing}; {moved / 1e6:F1} MB moved ({node["wire"]})");
    }
}
