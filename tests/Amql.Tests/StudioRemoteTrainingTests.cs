using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Gui.Training;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio training on a remote server (docs/remote-training.md, "Studio"): the local command line is unchanged
/// for default settings, the Nodes settings become --tp-local or a tp block, and a run's local mirror (remote.json,
/// its log appended from the server's, fetched results, run.json pointed at the local container).
/// </summary>
public sealed class StudioRemoteTrainingTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-remote-train-" + Guid.NewGuid().ToString("N"));

    public StudioRemoteTrainingTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    // ── command lines ───────────────────────────────────────────────────────

    /// <summary>The golden: what default settings ran before remote training existed, byte for byte.</summary>
    [Fact]
    public void Local_default_command_line_is_unchanged()
    {
        var s = new TrainingSettings { Container = @"D:\containers\qwen", DataFile = @"D:\data\my train.jsonl", RunDirectory = @"D:\runs\qwen-train" };
        Assert.True(s.IsLocal);
        Assert.Equal("amql-cli train D:\\containers\\qwen --data \"D:\\data\\my train.jsonl\" --out D:\\runs\\qwen-train --epochs 3",
            TrainingArguments.CommandLine(TrainingArguments.Start(s)));
        // Partners and capacities alone (left over from a remote choice) add nothing to a local run.
        s.TpNodes = "10.0.0.3:9000";
        s.TpCapacities = "20";
        Assert.Equal(new[] { @"D:\containers\qwen", "--data", @"D:\data\my train.jsonl", "--out", @"D:\runs\qwen-train", "--epochs", "3" },
            TrainingArguments.Start(s));
    }

    [Fact]
    public void Several_data_files_repeat_data_in_order_and_mix_is_a_flag()
    {
        var s = new TrainingSettings { Container = "c", DataFiles = ["a.jsonl", " ", "b.txt"], RunDirectory = "r" };
        Assert.Equal(new[] { "c", "--data", "a.jsonl", "--data", "b.txt", "--out", "r", "--epochs", "3" }, TrainingArguments.Start(s));
        s.MixData = true;
        Assert.Equal(new[] { "c", "--data", "a.jsonl", "--data", "b.txt", "--out", "r", "--data-mix", "--epochs", "3" }, TrainingArguments.Start(s));
        Assert.Equal(new[] { "--data-mix", "--epochs", "3" }, TrainingArguments.RemoteArguments(s));
        // The copy has its own list.
        var copy = s.Clone();
        copy.DataFiles.Add("c.jsonl");
        Assert.Equal(2, s.DataList.Count);
        // Settings saved with one file still load.
        var old = System.Text.Json.JsonSerializer.Deserialize<TrainingSettings>("""{"DataFile":"x.jsonl"}""")!;
        Assert.Equal(new[] { "x.jsonl" }, old.DataFiles);
        var both = System.Text.Json.JsonSerializer.Deserialize<TrainingSettings>(System.Text.Json.JsonSerializer.Serialize(s))!;
        Assert.Equal(new[] { "a.jsonl", " ", "b.txt" }, both.DataFiles);
        // Every missing file is named.
        var problems = TrainingArguments.Problems(new TrainingSettings { DataFiles = ["missing-1.jsonl", "missing-2.jsonl"] });
        Assert.Contains(problems, p => p.Contains("missing-1"));
        Assert.Contains(problems, p => p.Contains("missing-2"));
    }

    [Fact]
    public void Run_json_data_is_read_as_a_string_or_a_list()
    {
        string old = Path.Combine(_dir, "old"), list = Path.Combine(_dir, "list");
        Directory.CreateDirectory(old);
        Directory.CreateDirectory(list);
        File.WriteAllText(Path.Combine(old, TrainingRuns.RunFile), """{"container":"c","data":"a.jsonl"}""");
        File.WriteAllText(Path.Combine(list, TrainingRuns.RunFile), """{"container":"c","data":["a.jsonl","b.txt"]}""");
        var o = TrainingRuns.Describe(old, _ => false);
        Assert.Equal("a.jsonl", o.DataFile);
        Assert.Equal(new[] { "a.jsonl" }, o.DataFiles);
        var l = TrainingRuns.Describe(list, _ => false);
        Assert.Equal("a.jsonl", l.DataFile);
        Assert.Equal(new[] { "a.jsonl", "b.txt" }, l.DataFiles);
    }

    [Fact]
    public void Local_devices_become_tp_local_before_extra_arguments()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "r", TpLocal = " 0, 1 ,cpu", TpCapacities = "20,8", ExtraArguments = "--beta2 0.99" };
        Assert.Equal(new[] { "c", "--data", "d.jsonl", "--out", "r", "--epochs", "3", "--tp-local", "0,1,cpu", "--tp-capacity", "20,8", "--beta2", "0.99" },
            TrainingArguments.Start(s));
        Assert.Empty(TrainingArguments.NodeProblems(s));
        Assert.NotEmpty(TrainingArguments.NodeProblems(new TrainingSettings { TpLocal = "gpu0" }));
        Assert.NotEmpty(TrainingArguments.NodeProblems(new TrainingSettings { TpCapacities = "-1" }));
    }

    [Fact]
    public void Copies_of_the_model_become_dp_local_and_read_back()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.jsonl", RunDirectory = "r", TpLocal = " 1, 2", TpCapacities = "2,1,1", DataParallel = true,
            ExtraArguments = "--beta2 0.99",
        };
        // Every step, f32: amql-cli's defaults add nothing.
        Assert.Equal(new[] { "c", "--data", "d.jsonl", "--out", "r", "--epochs", "3", "--dp-local", "1,2", "--dp-capacity", "2,1,1", "--beta2", "0.99" },
            TrainingArguments.Start(s));
        Assert.Empty(TrainingArguments.NodeProblems(s));

        s.DpLocalSteps = 16;
        s.DpOuter = "nesterov";
        s.DpOuterLearningRate = 0.5;
        s.DpOuterMomentum = 0.8;
        s.DpWire = "bf16";
        var args = TrainingArguments.Start(s);
        Assert.Equal(new[] { "--dp-local", "1,2", "--dp-capacity", "2,1,1", "--dp-sync", "every:16", "--dp-outer", "nesterov", "--dp-outer-lr", "0.5",
                             "--dp-outer-momentum", "0.8", "--dp-wire", "bf16" }, args.Skip(7).Take(14));
        var back = TrainingArguments.Parse(args);
        Assert.True(back.DataParallel);
        Assert.Equal(("1,2", "2,1,1", 16, "nesterov", 0.5, 0.8, "bf16"),
            (back.TpLocal, back.TpCapacities, back.DpLocalSteps, back.DpOuter, back.DpOuterLearningRate, back.DpOuterMomentum, back.DpWire));
        Assert.Equal(args, TrainingArguments.Start(back));

        // amql-cli takes a momentum with nesterov alone, and no outer optimiser when the copies meet every step.
        s.DpOuter = "avg";
        Assert.DoesNotContain("--dp-outer-momentum", TrainingArguments.Start(s));
        Assert.DoesNotContain("--dp-outer", TrainingArguments.Start(s));
        s.DpLocalSteps = 0;
        Assert.DoesNotContain("--dp-sync", TrainingArguments.Start(s));
        Assert.DoesNotContain("--dp-outer-lr", TrainingArguments.Start(s));

        // What a resume is given again: the devices, their shares and the wire, not how they are averaged (the run saves that).
        Assert.Equal(new[] { "--dp-local", "1,2", "--dp-capacity", "2,1,1", "--dp-wire", "bf16" }, TrainingArguments.ResumeNodes(s));
        Assert.Empty(TrainingArguments.ResumeNodes(new TrainingSettings { TpLocal = "0,1" }));
        Assert.Equal(new[] { "c", "--out", "r", "--resume", "--dp-local", "1" }, TrainingArguments.Resume("c", "r", ["--dp-local", "1"]));
        Assert.Equal(new[] { "c", "--out", "r", "--resume" }, TrainingArguments.Resume("c", "r"));
    }

    [Fact]
    public void Copies_of_the_model_are_checked()
    {
        TrainingSettings Copies(Action<TrainingSettings>? change = null)
        {
            var s = new TrainingSettings { DataParallel = true, TpLocal = "1" };
            change?.Invoke(s);
            return s;
        }
        Assert.Empty(TrainingArguments.NodeProblems(Copies()));
        Assert.Empty(TrainingArguments.NodeProblems(Copies(s => s.TpCapacities = "0,1")));        // a share of 0 is allowed
        Assert.Contains(TrainingArguments.NodeProblems(Copies(s => s.TpLocal = "")), p => p.Contains("Devices"));
        Assert.Contains(TrainingArguments.NodeProblems(Copies(s => s.TpCapacities = "1,1,1")), p => p.Contains("2 here"));
        Assert.NotEmpty(TrainingArguments.NodeProblems(Copies(s => s.TpCapacities = "0,0")));
        Assert.NotEmpty(TrainingArguments.NodeProblems(Copies(s => s.TpCapacities = "-1,1")));
        Assert.NotEmpty(TrainingArguments.NodeProblems(Copies(s => s.DpOuter = "adam")));
        Assert.NotEmpty(TrainingArguments.NodeProblems(Copies(s => s.DpOuterLearningRate = 0)));
        Assert.NotEmpty(TrainingArguments.NodeProblems(Copies(s => s.DpOuterMomentum = 1)));
        Assert.NotEmpty(TrainingArguments.NodeProblems(Copies(s => s.DpWire = "f16")));
        Assert.Contains(TrainingArguments.NodeProblems(Copies(s => s.StartPatch = "p.safetensors")), p => p.Contains("patch"));
        // On a server, cluster partners count as copies.
        Assert.Empty(TrainingArguments.NodeProblems(Copies(s => { s.Target = "abc"; s.TpLocal = ""; s.TpNodes = "10.0.0.3:9000"; })));
    }

    [Fact]
    public void A_remote_run_of_copies_sends_a_dp_block_and_no_tp_block()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x", Target = "abc", Length = TrainingLength.Steps, Steps = 50,
            TpLocal = "1", TpNodes = "10.0.0.3:9000", TpCapacities = "2,1,1", DataParallel = true,
        };
        Assert.Equal(new[] { "--steps", "50" }, TrainingArguments.RemoteArguments(s));
        Assert.Null(TrainingArguments.RemoteTp(s));
        Assert.Equal("""{"local":["1"],"nodes":["10.0.0.3:9000"],"capacities":[2,1,1]}""", TrainingArguments.RemoteDp(s)!.ToJsonString());
        s.DpLocalSteps = 8;
        s.DpOuter = "nesterov";
        s.DpOuterMomentum = 0.8;
        s.DpWire = "bf16";
        Assert.Equal("""{"local":["1"],"nodes":["10.0.0.3:9000"],"capacities":[2,1,1],"sync":"every:8","outer":"nesterov","outerMomentum":0.8,"wire":"bf16"}""",
            TrainingArguments.RemoteDp(s)!.ToJsonString());
        s.DataParallel = false;
        Assert.Null(TrainingArguments.RemoteDp(s));
        Assert.NotNull(TrainingArguments.RemoteTp(s));
        Assert.Null(TrainingArguments.RemoteDp(new TrainingSettings { DataParallel = true }));
    }

    [Fact]
    public void The_copies_of_a_local_run_are_kept_for_its_resume()
    {
        string run = Path.Combine(_dir, "runs", "copies");
        Assert.Empty(TrainingRuns.ReadNodes(run));
        TrainingRuns.WriteNodes(run, []);
        Assert.False(File.Exists(Path.Combine(run, TrainingRuns.NodesFile)));
        TrainingRuns.WriteNodes(run, ["--dp-local", "1,cpu", "--dp-capacity", "2,1.5,1", "--dp-wire", "bf16"]);
        Assert.Equal(new[] { "--dp-local", "1,cpu", "--dp-capacity", "2,1.5,1", "--dp-wire", "bf16" }, TrainingRuns.ReadNodes(run));
        // Anything but those options and plain values is not passed on.
        foreach (string bad in new[] { """{"resume":["--patch","x"]}""", """{"resume":["--dp-local","--bake"]}""", """{"resume":["--dp-local","1 --bake x"]}""", "not json" })
        {
            File.WriteAllText(Path.Combine(run, TrainingRuns.NodesFile), bad);
            Assert.Empty(TrainingRuns.ReadNodes(run));
        }
        var dp = new JsonObject { ["local"] = new JsonArray("1"), ["nodes"] = new JsonArray(), ["sync"] = "every:8" };
        TrainingRuns.WriteRemote(run, new RemoteRunLink("srv1", "copies") { Dp = dp });
        var back = TrainingRuns.ReadRemote(run)!;
        Assert.Null(back.Tp);
        Assert.Equal(dp.ToJsonString(), back.Dp!.ToJsonString());
    }

    [Fact]
    public void Remote_arguments_leave_out_paths_and_nodes()
    {
        var s = new TrainingSettings
        {
            Container = "c", DataFile = "d.jsonl", EvalFile = "e.jsonl", RunDirectory = "runs/x", Target = "abc", Length = TrainingLength.Steps, Steps = 50,
            LearningRate = 2e-5, Eos = true, TpLocal = "0,1", TpNodes = "10.0.0.3:9000", TpCapacities = "24,24,16",
        };
        Assert.False(s.IsLocal);
        Assert.Equal(new[] { "--steps", "50", "--lr", "2e-5", "--eos" }, TrainingArguments.RemoteArguments(s));
        Assert.All(TrainingArguments.RemoteArguments(s).Where(a => a.StartsWith("--")), a => Assert.Contains(a, TrainingArguments.RemoteOptions));
        var tp = TrainingArguments.RemoteTp(s)!;
        Assert.Equal("""{"local":["0","1"],"nodes":["10.0.0.3:9000"],"capacities":[24,24,16]}""", tp.ToJsonString());
        Assert.Null(TrainingArguments.RemoteTp(new TrainingSettings()));
        Assert.Empty(TrainingArguments.RemoteProblems(s));
    }

    [Fact]
    public void Remote_problems_name_what_a_server_refuses()
    {
        var s = new TrainingSettings { RunDirectory = "runs/has space", StartPatch = "p.safetensors", ExtraArguments = "--data x.jsonl --beta2 0.9", TpNodes = "nohost" };
        var problems = TrainingArguments.RemoteProblems(s);
        Assert.Contains(problems, p => p.Contains("has space"));
        Assert.Contains(problems, p => p.Contains("patch"));
        Assert.Contains(problems, p => p.Contains("--data"));
        Assert.Contains(problems, p => p.Contains("--beta2"));
        Assert.Contains(problems, p => p.Contains("nohost"));
        Assert.False(TrainingArguments.IsRemoteRunName("a..b"));
        Assert.True(TrainingArguments.IsRemoteRunName("qwen-data_2.1"));
    }

    // ── the mirror ──────────────────────────────────────────────────────────

    [Fact]
    public void Remote_json_round_trips_and_marks_the_run()
    {
        string run = Path.Combine(_dir, "runs", "one");
        var tp = new JsonObject { ["local"] = new JsonArray("0", "1"), ["nodes"] = new JsonArray() };
        TrainingRuns.WriteRemote(run, new RemoteRunLink("srv1", "one") { ServerName = "Big box", Container = "qwen", Tp = tp });
        var back = TrainingRuns.ReadRemote(run)!;
        Assert.Equal("srv1", back.Server);
        Assert.Equal("one", back.Run);
        Assert.Equal("Big box", back.ServerName);
        Assert.Equal("qwen", back.Container);
        Assert.Equal(tp.ToJsonString(), back.Tp!.ToJsonString());
        Assert.True(TrainingRuns.IsRun(run));
        var info = TrainingRuns.Describe(run, _ => false);
        Assert.NotNull(info.Remote);
        Assert.Contains("on Big box", info.Summary);
        Assert.Null(TrainingRuns.ReadRemote(_dir));
    }

    /// <summary>A server's /amql/training routes for one run, over a stub handler: a log, a result file listing and files with Range.</summary>
    private sealed class FakeServer : HttpMessageHandler
    {
        public byte[] Log = [];
        public Dictionary<string, byte[]> Files = new();
        public List<string> Requests = new();
        public List<long> RangesAsked = new();

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string path = request.RequestUri!.AbsolutePath;
            string query = request.RequestUri.Query;
            Requests.Add(path + query);
            const string prefix = "/amql/training/runs/one";
            HttpResponseMessage response;
            if (path == prefix + "/log")
            {
                long from = long.Parse(query.Split("from=")[1]);
                response = new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(Log[(int)Math.Min(from, Log.Length)..]) };
                response.Headers.Add("X-Log-Length", Log.Length.ToString());
            }
            else if (path == prefix + "/files")
            {
                var list = new JsonArray(Files.Select(f => (JsonNode?)new JsonObject { ["path"] = f.Key, ["bytes"] = f.Value.Length }).ToArray());
                response = new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(list.ToJsonString(), Encoding.UTF8, "application/json") };
            }
            else if (path.StartsWith(prefix + "/files/", StringComparison.Ordinal))
            {
                string file = Uri.UnescapeDataString(path[(prefix.Length + 7)..]);
                var bytes = Files[file];
                long from = request.Headers.Range?.Ranges.First().From ?? 0;
                if (request.Headers.Range is not null)
                {
                    RangesAsked.Add(from);
                }
                response = new HttpResponseMessage(from > 0 ? HttpStatusCode.PartialContent : HttpStatusCode.OK) { Content = new ByteArrayContent(bytes[(int)from..]) };
            }
            else
            {
                response = new HttpResponseMessage(HttpStatusCode.NotFound)
                {
                    Content = new StringContent("""{"error":{"message":"no such run","code":"not_found"}}""", Encoding.UTF8, "application/json"),
                };
            }
            return Task.FromResult(response);
        }
    }

    private static ServerClient Client(FakeServer server) => new("http://test", "key", new HttpClient(server));

    [Fact]
    public async Task Log_is_appended_from_the_local_length_across_restarts()
    {
        string run = Path.Combine(_dir, "one");
        var server = new FakeServer();
        string first = "{\"kind\":\"start\",\"step\":0,\"steps\":4}\n{\"kind\":\"step\",\"step\":1,\"loss\":2.5}\n";
        server.Log = Encoding.UTF8.GetBytes(first);
        var r = await RemoteTraining.AppendLogAsync(Client(server), "one", run);
        Assert.True(r.Ok, r.Error);
        Assert.Equal(server.Log.Length, r.Value);

        // Studio closes; the server's log grows; a new session (a new reader) asks from the local length only.
        string more = "{\"kind\":\"step\",\"step\":2,\"loss\":2.25}\n";
        server.Log = Encoding.UTF8.GetBytes(first + more);
        r = await RemoteTraining.AppendLogAsync(Client(server), "one", run);
        Assert.True(r.Ok, r.Error);
        Assert.Contains($"/log?from={Encoding.UTF8.GetByteCount(first)}", server.Requests.Last());
        Assert.Equal(first + more, File.ReadAllText(Path.Combine(run, TrainLog.FileName)));
        var progress = TrainingProgress.FromLog(Path.Combine(run, TrainLog.FileName));
        Assert.Equal(2, progress.Step);

        // Nothing new: nothing written.
        r = await RemoteTraining.AppendLogAsync(Client(server), "one", run);
        Assert.Equal(0, r.Value);

        // A shorter server log (the run started again under the name) replaces the mirror's.
        server.Log = Encoding.UTF8.GetBytes(more);
        r = await RemoteTraining.AppendLogAsync(Client(server), "one", run);
        Assert.True(r.Ok, r.Error);
        Assert.Equal(more, File.ReadAllText(Path.Combine(run, TrainLog.FileName)));
    }

    [Fact]
    public void Run_json_is_pointed_at_the_local_container_of_the_same_name()
    {
        string run = Path.Combine(_dir, "one");
        Directory.CreateDirectory(run);
        string containers = Path.Combine(_dir, "containers");
        Directory.CreateDirectory(Path.Combine(containers, "qwen"));
        File.WriteAllText(Path.Combine(containers, "qwen", "index.json"), "{}");
        File.WriteAllText(Path.Combine(run, TrainingRuns.RunFile), """{"container":"/srv/store/qwen/","data":"/srv/runs/one/input/data.jsonl","steps":4}""");

        var (rewritten, container) = RemoteTraining.RewriteRunJson(run, name => RemoteTraining.LocalContainer(name, [Path.Combine(_dir, "nowhere"), containers]));
        Assert.True(rewritten);
        Assert.Equal(Path.GetFullPath(Path.Combine(containers, "qwen")), container);
        var o = JsonNode.Parse(File.ReadAllText(Path.Combine(run, TrainingRuns.RunFile)))!.AsObject();
        Assert.Equal(container, o["container"]!.GetValue<string>());
        Assert.Equal("/srv/store/qwen/", o["remoteContainer"]!.GetValue<string>());
        Assert.Equal(4, o["steps"]!.GetValue<int>());
        Assert.Equal(container, TrainingRuns.Describe(run, _ => false).Container);

        // Done twice, it keeps the server's path it had.
        Assert.False(RemoteTraining.RewriteRunJson(run, _ => container).Rewritten);
        Assert.Equal("qwen", RemoteTraining.ContainerName(@"C:\store\qwen"));
        // No local container of that name: left as it is.
        File.WriteAllText(Path.Combine(run, TrainingRuns.RunFile), """{"container":"/srv/store/other"}""");
        Assert.False(RemoteTraining.RewriteRunJson(run, name => RemoteTraining.LocalContainer(name, [containers])).Rewritten);
    }

    [Fact]
    public async Task Fetch_resumes_a_partial_file_by_range_and_writes_latest_last()
    {
        string run = Path.Combine(_dir, "one");
        var server = new FakeServer { Log = Encoding.UTF8.GetBytes("{\"kind\":\"start\",\"step\":0,\"steps\":2}\n") };
        var weights = new byte[100_000];
        new Random(5).NextBytes(weights);
        server.Files["run.json"] = Encoding.UTF8.GetBytes("""{"container":"/srv/store/qwen"}""");
        server.Files["latest.json"] = Encoding.UTF8.GetBytes("""{"checkpoint":"step-2","step":2}""");
        server.Files["step-2/state.json"] = Encoding.UTF8.GetBytes("""{"step":2,"finished":true}""");
        server.Files["step-2/weights.safetensors"] = weights;
        server.Files["train.log.jsonl"] = server.Log;

        // An earlier fetch stopped part-way through the weights.
        Directory.CreateDirectory(Path.Combine(run, "step-2"));
        File.WriteAllBytes(Path.Combine(run, "step-2", "weights.safetensors.part"), weights[..30_000]);

        var r = await RemoteTraining.FetchResultsAsync(Client(server), "one", run, _ => null);
        Assert.True(r.Ok, r.Error);
        Assert.Equal(new long[] { 30_000 }, server.RangesAsked);
        Assert.Equal(weights, File.ReadAllBytes(Path.Combine(run, "step-2", "weights.safetensors")));
        Assert.False(File.Exists(Path.Combine(run, "step-2", "weights.safetensors.part")));
        Assert.Equal(4, r.Value!.Fetched);       // the log is mirrored, not fetched
        var files = server.Requests.Where(q => q.Contains("/files/")).ToList();
        Assert.EndsWith("latest.json", files.Last());
        var info = TrainingRuns.Describe(run, _ => false);
        Assert.Equal(2, info.CheckpointStep);

        // Again: the weights are kept, the small JSON files fetched afresh.
        server.Requests.Clear();
        r = await RemoteTraining.FetchResultsAsync(Client(server), "one", run, _ => null);
        Assert.True(r.Ok, r.Error);
        Assert.DoesNotContain(server.Requests, q => q.EndsWith("weights.safetensors"));
        Assert.Equal(3, r.Value!.Fetched);
    }

    [Fact]
    public async Task Server_errors_carry_its_message()
    {
        var server = new FakeServer();
        var r = await Client(server).GetTrainingRunAsync("missing");
        Assert.False(r.Ok);
        Assert.Equal("no such run", r.Error);
        Assert.Equal("not_found", r.Code);
    }

    [Fact]
    public void Run_info_reads_the_documented_fields()
    {
        var run = TrainingJson.Run(JsonNode.Parse("""{"name":"one","state":"new","container":"qwen","step":0,"totalSteps":0,"checkpointStep":null,"started":"2026-12-09T10:00:00Z","nodes":["local:0"]}""")!.AsObject());
        Assert.Equal("new", run.State);
        Assert.False(run.Going);
        Assert.Null(run.CheckpointStep);
        var going = TrainingJson.Run(JsonNode.Parse("""{"name":"one","state":"running","step":3,"totalSteps":9,"checkpointStep":2}""")!.AsObject());
        Assert.True(going.Going);
        Assert.Equal(2, going.CheckpointStep);
        Assert.Equal(9, going.TotalSteps);
    }
}
