using System.Net;
using System.Reflection;
using System.Text.Json.Nodes;
using Amql.Cluster.Transport;
using Amql.Hf;
using Amql.Inference.Distributed;
using Amql.Train;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// <c>amql-cli train … --dp</c> (docs/training.md, "Data-parallel"): the options, what they refuse, and whole runs on the
/// tiny Qwen fixture with a worker in this process (the CLI's own tp-worker host on loopback) against one node's run.
/// </summary>
public class TrainDataParallelCliTests
{
    private readonly ITestOutputHelper _output;

    public TrainDataParallelCliTests(ITestOutputHelper output) => _output = output;

    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");

    private static TrainOptions FromCli(TrainOptions? saved, params string[] args) =>
        (TrainOptions)ClassifyCli.Call("TrainOptionsFrom", [typeof(string[]), typeof(TrainOptions)], [(string[])["container", .. args], saved])!;

    private static string Refused(TrainOptions? saved, params string[] args)
    {
        var e = Assert.ThrowsAny<Exception>(() => FromCli(saved, args));
        Assert.Equal("CliException", e.GetType().Name);
        return e.Message;
    }

    [Fact]
    public void The_Cli_Reads_And_Refuses_Data_Parallel_Options()
    {
        var step = FromCli(null, "--steps", "3", "--dp", "a:1,b:2", "--dp-capacity", "1,2,1", "--dp-wire", "bf16").DataParallel!;
        Assert.Equal((0, "bf16", false), (step.LocalSteps, step.Wire, step.LocalData));
        Assert.Equal([1.0, 2.0, 1.0], step.Capacities);
        var local = FromCli(null, "--dp-local", "cpu", "--dp-sync", "every:8", "--dp-outer", "nesterov", "--dp-data", "local", "--dp-shard", "a.jsonl").DataParallel!;
        Assert.Equal((8, "nesterov", 0.7, 0.9, true), (local.LocalSteps, local.Outer, local.OuterLearningRate, local.OuterMomentum, local.LocalData));
        Assert.Equal(["a.jsonl"], local.Shards);
        Assert.Equal(1.0, FromCli(null, "--dp-local", "cpu", "--dp-sync", "every:2").DataParallel!.OuterLearningRate);
        Assert.Null(FromCli(null, "--steps", "3").DataParallel);
        Assert.Equal(Optimizer.Sgd, FromCli(null, "--optimizer", "sgd").Optimizer);

        Assert.Contains("--dp or --dp-local", Refused(null, "--dp-sync", "every:2"));
        Assert.Contains("tensor-parallel", Refused(null, "--dp-local", "cpu", "--tp-local", "cpu"));
        Assert.Contains("every:K", Refused(null, "--dp-local", "cpu", "--dp-sync", "every:0"));
        Assert.Contains("every:K", Refused(null, "--dp-local", "cpu", "--dp-outer", "nesterov"));
        Assert.Contains("nesterov", Refused(null, "--dp-local", "cpu", "--dp-sync", "every:2", "--dp-outer-momentum", "0.5"));
        Assert.Contains("f32 or bf16", Refused(null, "--dp-local", "cpu", "--dp-wire", "fp8"));
        Assert.Contains("--dp-data local", Refused(null, "--dp-local", "cpu", "--dp-shard", "a"));
        Assert.Contains("non-negative", Refused(null, "--dp-local", "cpu", "--dp-capacity", "1,-1"));
        Assert.Contains("every:K", Refused(null, "--dp-local", "cpu", "--optimizer", "sven"));
        Assert.Equal(1, FromCli(null, "--dp-local", "cpu", "--optimizer", "sven", "--dp-sync", "every:1", "--accumulate", "2").DataParallel!.LocalSteps);
        Assert.Contains("--teacher", Refused(null, "--dp-local", "cpu", "--teacher", "t"));

        // Resumes: step mode may go anywhere; local SGD keeps K, its outer optimiser and its workers.
        var started = FromCli(null, "--dp-local", "cpu");
        Assert.Null(FromCli(started).DataParallel);
        Assert.NotNull(FromCli(started, "--dp-local", "cpu,cpu,cpu").DataParallel);
        var names = (List<string>)ClassifyCli.Call("DataParallelNames", [typeof(string[])], [(string[])["train", "container", "--dp", "h:1", "--dp-local", "cpu,cpu,0"]])!;
        Assert.Equal(["head (here)", "h:1", "local cpu", "local cpu", "local device 0"], names);
        // Capacities and the wire are the resuming command's, not the saved run's.
        var weighted = FromCli(null, "--dp-local", "cpu", "--dp-capacity", "1,3", "--dp-wire", "bf16");
        var again = FromCli(weighted, "--dp-local", "cpu").DataParallel!;
        Assert.Empty(again.Capacities);
        Assert.Equal("f32", again.Wire);
        Assert.Contains("step mode", Refused(started, "--dp-local", "cpu", "--dp-sync", "every:2"));
        var sgd = FromCli(null, "--dp-local", "cpu", "--dp-sync", "every:4");
        Assert.Contains("same number of workers", Refused(sgd));
        Assert.Contains("cannot change", Refused(sgd, "--dp-local", "cpu", "--dp-sync", "every:2"));
        Assert.Equal(4, FromCli(sgd, "--dp-local", "cpu").DataParallel!.LocalSteps);
    }

    private sealed class Worker : IAsyncDisposable
    {
        public TpNode Node { get; }

        public Worker()
        {
            var host = (TrainShardHost)ClassifyCli.Call("TrainWorkerHost", [typeof(string[])], [(string[])["tp-worker", "--train-device", "cpu", "--threads", "2"]])!;
            Node = TpNode.Start(new IPEndPoint(IPAddress.Loopback, 0), new TpNodeOptions
            {
                Key = "sesame", Link = new LinkOptions { Transport = TransportPreference.TcpOnly }, Training = host,
            });
        }

        public string Address => Node.EndPoint.ToString();

        public ValueTask DisposeAsync() => Node.DisposeAsync();
    }

    private static string Data(string dir, string name, int rows, int seed)
    {
        var rng = new Random(seed);
        string[] words = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "off", "to", "see", "dog", "who", "was", "asleep"];
        string path = Path.Combine(dir, name);
        File.WriteAllLines(path, Enumerable.Range(0, rows).Select(_ =>
            new JsonObject { ["text"] = string.Join(' ', Enumerable.Range(0, 6 + rng.Next(10)).Select(_ => words[rng.Next(words.Length)])) }.ToJsonString()));
        return path;
    }

    private static string[] Args(string container, string data, string run, params string[] extra) =>
        [container, "--data", data, "--out", run, "--steps", "6", "--batch", "2", "--accumulate", "2", "--seq-len", "32", "--lr", "3e-3",
         "--warmup", "0", "--save-every", "3", "--device", "cpu", "--threads", "2", "--tokenizer", Fixture, "--patch-only", .. extra];

    private static int Train(params string[] args) => (int)ClassifyCli.Call("TrainRun", [typeof(string[])], [args])!;

    private static List<JsonObject> Log(string run, string kind) =>
        File.ReadAllLines(Path.Combine(run, "train.log.jsonl")).Select(l => JsonNode.Parse(l)!.AsObject()).Where(l => (string?)l["kind"] == kind).ToList();

    private static List<double> Losses(string run) => Log(run, "step").Select(l => (double)l["loss"]!).ToList();

    /// <summary>A run through the command line with <c>--dp</c> and <c>--stream</c> (tiny budgets, the store on disk): the
    /// head and the worker stream, and the losses are one node's resident run's within the step-mode bound. Also with
    /// native NVFP4 (an E4M3 residual) and 8-bit optimiser state, on the fixture quantised to NVFP4.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_Streamed_Cli_Run_Across_Replicas_Matches_One_Node(bool native)
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string[] nvfp4 = [];
        if (native)
        {
            string f32 = container + "-f32";
            Directory.Move(container, f32);
            Amql.Merge.QuantiseContainer.Transform(f32, container,
                new Amql.Merge.QuantiseOptions(Amql.Merge.Fp4Format.Nvfp4) { Rounding = Amql.Merge.Fp4Rounding.Nearest });
            nvfp4 = ["--nvfp4-native", "--nvfp4-residual", "e4m3", "--optimizer-state", "8bit"];
        }
        string data = Data(dir.Path, "train.jsonl", 40, 1);
        string one = Path.Combine(dir.Path, "one");
        Assert.Equal(0, Train(Args(container, data, one, nvfp4)));
        var expected = Losses(one);
        string across = Path.Combine(dir.Path, "across");
        await using (var worker = new Worker())
        {
            Assert.Equal(0, Train(Args(container, data, across, [.. nvfp4, "--dp", worker.Address, "--dp-key", "sesame",
                "--stream", "--stream-vram", "0.0001", "--stream-ram", "0.0001", "--stream-disk", Path.Combine(dir.Path, "store")])));
        }
        if (native)
        {
            // The run held weights as their codes, and kept 8-bit moments.
            var held = Log(across, "nvfp4").Single();
            _output.WriteLine(held.ToJsonString());
            Assert.True((int)held["trained"]! > 0);
            Assert.Contains(Log(across, "optimiser"), l => (string?)l["state"] == "blockwise8");
        }
        var got = Losses(across);
        _output.WriteLine($"one node: {string.Join(", ", expected.Select(x => x.ToString("F6")))}");
        _output.WriteLine($"streamed replicas: {string.Join(", ", got.Select(x => x.ToString("F6")))}");
        Assert.Equal(expected.Count, got.Count);
        for (int i = 0; i < got.Count; i++)
        {
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-5 * Math.Abs(expected[i]), $"step {i + 1}: {got[i]:R} against {expected[i]:R}");
        }
        Assert.Equal(6, Log(across, "dp").Count);
        Assert.NotEmpty(Log(across, "stream"));
    }

    /// <summary>
    /// A whole run with one worker (the CLI's own tp-worker host), step mode, against one node: the same losses within
    /// the step-mode tolerance, a <c>dp</c> line a step, and a run paused at step 3 resumed on one node alone; and with
    /// the worker reading its own data (<c>--dp-data local</c>), a run that trains.
    /// </summary>
    [Fact]
    public async Task A_Cli_Run_Across_Replicas_Matches_One_Node()
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string data = Data(dir.Path, "train.jsonl", 40, 1);

        string one = Path.Combine(dir.Path, "one");
        Assert.Equal(0, Train(Args(container, data, one)));
        var expected = Losses(one);

        string across = Path.Combine(dir.Path, "across");
        await using (var worker = new Worker())
        {
            Assert.Equal(0, Train(Args(container, data, across, "--dp", worker.Address, "--dp-key", "sesame")));
        }
        var got = Losses(across);
        _output.WriteLine($"one node: {string.Join(", ", expected.Select(x => x.ToString("F6")))}");
        _output.WriteLine($"replicas: {string.Join(", ", got.Select(x => x.ToString("F6")))}");
        Assert.Equal(expected.Count, got.Count);
        for (int i = 0; i < got.Count; i++)
        {
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-5 * Math.Abs(expected[i]), $"step {i + 1}: {got[i]:R} against {expected[i]:R}");
        }
        var dp = Log(across, "dp");
        Assert.Equal(6, dp.Count);
        _output.WriteLine(dp[0].ToJsonString());
        Assert.Equal(2, dp[0]["replicas"]!.AsArray().Count);

        // The run's step-3 checkpoint (one node's format) resumed on one node: steps 4-6 as before.
        var checkpoints = Directory.GetDirectories(Path.Combine(across, "checkpoints")).Order().ToList();
        Assert.Equal(2, checkpoints.Count);
        Directory.Delete(checkpoints[1], recursive: true);
        File.WriteAllText(Path.Combine(across, Trainer.LatestFile),
            new JsonObject { ["checkpoint"] = Path.Combine("checkpoints", Path.GetFileName(checkpoints[0])) }.ToJsonString());
        var resume = (string[])[container, "--out", across, "--resume", "--device", "cpu", "--threads", "2", "--tokenizer", Fixture];
        Assert.Equal(0, Train(resume));
        var resumed = Losses(across).Skip(6).ToList();
        Assert.Equal(3, resumed.Count);
        for (int i = 0; i < 3; i++)
        {
            Assert.True(Math.Abs(resumed[i] - expected[i + 3]) <= 1e-5 * Math.Abs(expected[i + 3]), $"resumed step {i + 4}: {resumed[i]:R} against {expected[i + 3]:R}");
        }

        // The worker reads its own file; local SGD every 2 steps.
        string shard = Data(dir.Path, "shard-1.jsonl", 30, 2);
        string own = Path.Combine(dir.Path, "own");
        await using (var worker = new Worker())
        {
            Assert.Equal(0, Train(Args(container, data, own, "--dp", worker.Address, "--dp-key", "sesame", "--dp-data", "local", "--dp-shard", shard,
                "--dp-sync", "every:2")));
        }
        var ownLosses = Losses(own);
        _output.WriteLine($"own data, every:2: {string.Join(", ", ownLosses.Select(x => x.ToString("F4")))}");
        Assert.Equal(6, ownLosses.Count);
        Assert.Equal(3, Log(own, "dp").Count);
        Assert.NotNull(Trainer.ReadState(Trainer.LatestCheckpoint(own)!).DataParallelCursors);
    }

    [Fact]
    public void Dp_Plan_Prints_The_Allocation_And_Writes_Nothing()
    {
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        ModelToContainer.Encode(Fixture, container, "qwen-lm-tiny");
        string data = Data(dir.Path, "train.jsonl", 10, 1);
        string run = Path.Combine(dir.Path, "run");
        var stdout = Console.Out;
        var text = new StringWriter();
        Console.SetOut(text);
        try
        {
            Assert.Equal(0, Train(Args(container, data, run, "--dp", "10.0.0.2:5000,10.0.0.3:5000", "--dp-capacity", "1,2,1", "--dp-plan")));
        }
        finally
        {
            Console.SetOut(stdout);
        }
        _output.WriteLine(text.ToString());
        Assert.Contains("3 replicas, 4 sequences a step", text.ToString());
        Assert.Contains("10.0.0.3:5000", text.ToString());
        Assert.False(Directory.Exists(run));
    }
}
