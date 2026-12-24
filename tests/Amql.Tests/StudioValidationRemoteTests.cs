using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Gui.Training;

namespace Amql.Tests;

/// <summary>
/// AMQL Studio's corpus validation on a remote server (docs/corpus-validation.md, "On a remote server"): the start body
/// and its allow-listed arguments, what is sent (each file's ext, datasets named), the folder that mirrors the run
/// (remote.json, the log appended from the server's, the report and rows fetched), the Validation card of a remote
/// training run, and the unchanged local command line. The server is a stub handler.
/// </summary>
public sealed class StudioValidationRemoteTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "amql-studio-validate-remote-" + Guid.NewGuid().ToString("N"));

    public StudioValidationRemoteTests() => Directory.CreateDirectory(_dir);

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

    private string File_(string name, string text)
    {
        string path = Path.Combine(_dir, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
        return path;
    }

    private const string Dataset = "hf://datasets/owner/support-tickets?split=test";

    private const string RulesJson = """
        {
          "version": 1,
          "name": "topics",
          "input": { "format": "auto" },
          "classifier": { "kind": "classify", "server": "http://127.0.0.1:9", "model": "file-model", "text": "{text}" },
          "rules": [],
          "otherwise": { "output": "keep" },
          "outputs": { "keep": { "format": "jsonl", "record": null } }
        }
        """;

    private const string Report =
        """{"rows":2,"seconds":1.5,"all":{"rows":2,"tokens":40,"bytes":160,"loss":2.0,"bitsPerByte":0.7}""" +
        ""","classes":[{"name":"billing","rows":2,"tokens":40,"bytes":160,"loss":2.0}],"files":[{"name":"data-0.jsonl","rows":2,"tokens":40,"bytes":160,"loss":2.0}]}""";

    // ── the local command line ──────────────────────────────────────────────

    /// <summary>The golden: default settings on this computer run what they ran before servers could validate.</summary>
    [Fact]
    public void Local_default_command_line_is_unchanged()
    {
        var s = new ValidateSettings { Container = @"D:\containers\qwen", DataFiles = [@"D:\data\my corpus.jsonl"], OutDirectory = @"D:\validations\qwen-1" };
        Assert.True(s.IsLocal);
        Assert.Equal("amql-cli validate D:\\containers\\qwen --data \"D:\\data\\my corpus.jsonl\" --out D:\\validations\\qwen-1",
            ValidationArguments.CommandLine(ValidationArguments.Start(s)));
        // What is chosen for a server stays out of a run here.
        s.RemoteContainer = "qwen";
        s.RemoteRun = "docs-run";
        s.RemoteBaseline = "earlier";
        Assert.Equal(new[] { @"D:\containers\qwen", "--data", @"D:\data\my corpus.jsonl", "--out", @"D:\validations\qwen-1" }, ValidationArguments.Start(s));
        // Settings saved before Run on existed load on this computer.
        var old = System.Text.Json.JsonSerializer.Deserialize<ValidateSettings>("""{"Container":"c"}""")!;
        Assert.True(old.IsLocal);
        Assert.Equal("", old.RemoteContainer);
    }

    // ── the start ───────────────────────────────────────────────────────────

    private ValidateSettings Remote()
    {
        var s = new ValidateSettings
        {
            Target = "srv1", RemoteContainer = "qwen-small", Weights = ValidationWeights.RunBest, RemoteRun = "docs-run", RemoteBaseline = "earlier-validation",
            DataFiles = [File_("corpus/a.jsonl", "{\"text\":\"x\"}\n"), Dataset], TextField = "body", ClassField = "topic", ClassByLabel = true,
            FailAbove = 3, SeqLen = 1024, Batch = 4, Eos = true, Device = "cuda", GpuMemory = 12, Limit = 500, ExtraArguments = "--threads 8",
            OutDirectory = Path.Combine(_dir, "validations", "qwen-small-1"),
            // Left over from this computer: never sent.
            Container = @"D:\containers\qwen", RunDirectory = @"D:\runs\docs", Baseline = @"D:\validations\base\report.json",
        };
        s.Classify.Enabled = true;
        s.Classify.RulesFile = File_("rules/t.classify.json", RulesJson);
        s.Classify.Server = "http://10.0.0.5:8080";
        s.Classify.Model = "jev-1";
        return s;
    }

    [Fact]
    public void Start_body_has_the_allowed_options_and_no_path_or_key_in_its_arguments()
    {
        var s = Remote();
        Assert.False(s.IsLocal);
        var arguments = RemoteValidation.Arguments(s);
        Assert.Equal(new[]
        {
            "--text-field", "body", "--class-field", "topic", "--classify-model", "jev-1", "--class-by", "label", "--fail-above", "3",
            "--seq-len", "1024", "--batch", "4", "--eos", "--device", "cuda", "--gpu-memory", "12", "--limit", "500", "--threads", "8",
        }, arguments);
        Assert.All(arguments.Where(a => a.StartsWith("--", StringComparison.Ordinal)), a => Assert.Contains(a, RemoteValidation.Options));
        Assert.DoesNotContain(arguments, a => a.Contains('/') || a.Contains('\\'));

        var body = RemoteValidation.StartBody(s, classifyKey: "secret-key", hfToken: "hf_token");
        Assert.Equal("qwen-small", (string?)body["container"]);
        Assert.Equal("docs-run", (string?)body["run"]);
        Assert.Equal("best", (string?)body["weights"]);
        Assert.Equal("earlier-validation", (string?)body["baseline"]);
        Assert.Equal("http://10.0.0.5:8080", (string?)body["classifyServer"]);
        Assert.Equal("secret-key", (string?)body["classifyKey"]);
        Assert.Equal("hf_token", (string?)body["hfToken"]);
        Assert.Equal(arguments, body["arguments"]!.AsArray().Select(a => (string)a!));
        Assert.DoesNotContain("secret-key", body["arguments"]!.ToJsonString());
        Assert.DoesNotContain("hf_token", body["arguments"]!.ToJsonString());
        Assert.Empty(ValidationArguments.Problems(s));

        // The weights: latest, a checkpoint's name, or the container's own (no run).
        s.Weights = ValidationWeights.RunLatest;
        Assert.Equal("latest", (string?)RemoteValidation.StartBody(s, null, null)["weights"]);
        s.Weights = ValidationWeights.RunCheckpoint;
        s.Checkpoint = "step-0000200";
        Assert.Equal("step-0000200", (string?)RemoteValidation.StartBody(s, null, null)["weights"]);
        s.Weights = ValidationWeights.Model;
        var own = RemoteValidation.StartBody(s, null, null);
        Assert.Null(own["run"]);
        Assert.Null(own["weights"]);
        // No dataset: no token; no rules: no classifier server nor key.
        s.DataFiles = [s.DataFiles[0]];
        s.Classify.Enabled = false;
        var plain = RemoteValidation.StartBody(s, "secret-key", "hf_token");
        Assert.Null(plain["hfToken"]);
        Assert.Null(plain["classifyKey"]);
        Assert.Null(plain["classifyServer"]);
        Assert.DoesNotContain("--classify-model", RemoteValidation.Arguments(s));
        // A run's own container: the container may be left out.
        s.RemoteContainer = "";
        s.Weights = ValidationWeights.RunLatest;
        Assert.Null(RemoteValidation.StartBody(s, null, null)["container"]);
        Assert.Empty(ValidationArguments.Problems(s));
    }

    [Fact]
    public void Remote_problems_name_what_a_server_refuses()
    {
        var s = Remote();
        s.Patch = File_("p.safetensors", "x");
        s.ExtraArguments = "--seed 7 --threads ../x";
        s.Weights = ValidationWeights.RunCheckpoint;
        s.Checkpoint = "latest";
        s.OutDirectory = Path.Combine(_dir, "has space");
        var problems = ValidationArguments.Problems(s);
        Assert.Contains(problems, p => p.Contains("weight patch"));
        Assert.Contains(problems, p => p.Contains("--seed"));
        Assert.Contains(problems, p => p.Contains("../x"));
        Assert.Contains(problems, p => p.Contains("step-NNNNNNN"));
        Assert.Contains(problems, p => p.Contains("has space"));
        // The model's own weights need a container of the store; a run needs its name.
        var t = new ValidateSettings { Target = "srv1", DataFiles = [Dataset], OutDirectory = Path.Combine(_dir, "v") };
        Assert.Contains(ValidationArguments.Problems(t), p => p.Contains("model of the server's store"));
        t.Weights = ValidationWeights.RunLatest;
        Assert.Contains(ValidationArguments.Problems(t), p => p.Contains("training run"));
        // Nothing about this computer's container or runs is asked of a validation on a server.
        t.RemoteRun = "docs-run";
        Assert.Empty(ValidationArguments.Problems(t));
    }

    // ── what is sent ────────────────────────────────────────────────────────

    [Theory]
    [InlineData("a.jsonl", "jsonl")]
    [InlineData("a.JSONL.GZ", "jsonl.gz")]
    [InlineData("a.ndjson", "ndjson")]
    [InlineData("a.ndjson.gz", "jsonl.gz")]
    [InlineData("a.json", "json")]
    [InlineData("a.parquet", "parquet")]
    [InlineData("a.csv", "csv")]
    [InlineData("a.csv.gz", "csv.gz")]
    [InlineData("a.tsv", "tsv")]
    [InlineData("a.tsv.gz", "tsv.gz")]
    [InlineData("notes.txt", "txt")]
    [InlineData("readme.md", "txt")]
    [InlineData("no-extension", "txt")]
    [InlineData("a.json.gz", null)]
    [InlineData("a.tar.gz", null)]
    public void Each_file_is_sent_with_the_ext_it_is_read_by(string file, string? ext)
    {
        Assert.Equal(ext, RemoteValidation.Ext(file));
        if (ext is not null)
        {
            Assert.Contains(ext, RemoteValidation.Extensions);
        }
    }

    [Fact]
    public void Uploads_keep_report_order_and_name_datasets()
    {
        var uploads = RemoteValidation.Uploads(["corpus/a.jsonl", Dataset, "corpus/b.csv.gz", "https://huggingface.co/datasets/owner/other"]);
        Assert.Equal(new[] { 0, 1, 2, 3 }, uploads.Select(u => u.Index));
        Assert.Equal(new[] { false, true, false, true }, uploads.Select(u => u.Dataset));
        Assert.Equal(new[] { "jsonl", null, "csv.gz", null }, uploads.Select(u => u.Ext));
        Assert.Equal(Dataset, uploads[1].Source);
    }

    [Fact]
    public void A_dataset_is_never_a_missing_file()
    {
        var local = new ValidateSettings { Container = "c", DataFiles = [Dataset], OutDirectory = Path.Combine(_dir, "v") };
        Assert.DoesNotContain(ValidationArguments.Problems(local), p => p.Contains("does not exist"));
        local.Target = "srv1";
        local.RemoteContainer = "qwen";
        Assert.Empty(ValidationArguments.Problems(local));
        var train = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x" };
        train.Validation.Files = [Dataset];
        Assert.Empty(ValidationArguments.TrainProblems(train));
        train.Target = "srv1";
        Assert.Empty(ValidationArguments.TrainProblems(train));
        // A file the server cannot read is named.
        train.Validation.Files = [File_("odd.tar.gz", "x")];
        Assert.Contains(ValidationArguments.TrainProblems(train), p => p.Contains("odd.tar.gz"));
    }

    // ── the mirror ──────────────────────────────────────────────────────────

    [Fact]
    public void Remote_json_round_trips_and_marks_the_folder()
    {
        string dir = Path.Combine(_dir, "validations", "one");
        Assert.Null(RemoteValidation.ReadLink(dir));
        RemoteValidation.WriteLink(dir, new RemoteValidationLink("srv1", "one") { ServerName = "Big box", Datasets = true });
        var back = RemoteValidation.ReadLink(dir)!;
        Assert.Equal("srv1", back.Server);
        Assert.Equal("one", back.Run);
        Assert.Equal("Big box", back.ServerName);
        Assert.True(back.Datasets);
        var o = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, ValidationFolders.RemoteFile)))!;
        Assert.Equal("srv1", (string?)o["server"]);
        Assert.Equal("one", (string?)o["run"]);
        // Listed before its log arrives, and shown as on the server until the log says it ended.
        Assert.True(ValidationFolders.IsValidation(dir));
        var info = ValidationFolders.List(Path.Combine(_dir, "validations")).Single();
        Assert.Equal(ValidationState.Running, info.State);
        Assert.Contains("Big box", info.Summary);
        File.WriteAllText(Path.Combine(dir, ValidationLog.FileName), "{\"kind\":\"start\"}\n{\"kind\":\"finished\"}\n");
        info = ValidationFolders.Describe(dir);
        Assert.Equal(ValidationState.Finished, info.State);
        Assert.Contains("on Big box", info.Summary);
        File.WriteAllText(Path.Combine(dir, ValidationFolders.RemoteFile), "not json");
        Assert.Null(RemoteValidation.ReadLink(dir));
    }

    /// <summary>A server's /amql/validation-runs and /amql/training routes, over a stub handler.</summary>
    private sealed class FakeServer : HttpMessageHandler
    {
        public byte[] Log = [];
        public Dictionary<string, byte[]> Files = new();
        public List<(string Method, string Path, string Body)> Requests = new();

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string path = request.RequestUri!.AbsolutePath;
            string query = request.RequestUri.Query;
            string body = request.Content is null ? "" : request.Content.Headers.ContentType?.MediaType == "application/octet-stream"
                ? $"<{(await request.Content.ReadAsByteArrayAsync(cancellationToken)).Length} bytes>"
                : await request.Content.ReadAsStringAsync(cancellationToken);
            Requests.Add((request.Method.Method, path + query, body));
            HttpResponseMessage Json(string text, HttpStatusCode status = HttpStatusCode.OK) =>
                new(status) { Content = new StringContent(text, Encoding.UTF8, "application/json") };
            int files = path.IndexOf("/files/", StringComparison.Ordinal);
            if (path.EndsWith("/log", StringComparison.Ordinal))
            {
                long from = long.Parse(query.Split("from=")[1]);
                var response = new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(Log[(int)Math.Min(from, Log.Length)..]) };
                response.Headers.Add("X-Log-Length", Log.Length.ToString());
                return response;
            }
            if (path.EndsWith("/files", StringComparison.Ordinal))
            {
                return Json(new JsonArray(Files.Select(f => (JsonNode?)new JsonObject { ["path"] = f.Key, ["bytes"] = f.Value.Length }).ToArray()).ToJsonString());
            }
            if (files >= 0)
            {
                var bytes = Files[Uri.UnescapeDataString(path[(files + 7)..])];
                long from = request.Headers.Range?.Ranges.First().From ?? 0;
                return new HttpResponseMessage(from > 0 ? HttpStatusCode.PartialContent : HttpStatusCode.OK) { Content = new ByteArrayContent(bytes[(int)from..]) };
            }
            if (path.Contains("/dataset", StringComparison.Ordinal))
            {
                return Json("""{"dataset":"hf://datasets/owner/support-tickets","commit":"0123456789abcdef","files":2,"bytes":2048,"config":"default","splits":["test"]}""");
            }
            if (request.Method == HttpMethod.Put)
            {
                return Json("""{"bytes":12,"sha256":"ab"}""");
            }
            if (request.Method == HttpMethod.Post && path == "/amql/validation-runs/v1")
            {
                return Json("""{"name":"v1","container":"qwen","run":"docs-run","weights":"best","state":"running","rowsDone":0,"rowsOf":0}""", HttpStatusCode.Created);
            }
            if (request.Method == HttpMethod.Get && path == "/amql/validation-runs")
            {
                return Json("""{"object":"list","data":[{"name":"v0","state":"finished","rowsDone":2,"rowsOf":2,"exitCode":0}]}""");
            }
            return Json("""{"error":{"message":"no such run","code":"not_found"}}""", HttpStatusCode.NotFound);
        }
    }

    private static ServerClient Client(FakeServer server) => new("http://test", "key", new HttpClient(server));

    [Fact]
    public async Task Each_route_is_called_with_its_index_ext_and_body()
    {
        var server = new FakeServer();
        var client = Client(server);
        string file = File_("corpus/a.csv.gz", "x");
        var sent = await client.PutValidationDataAsync("v1", 0, file, RemoteValidation.Ext(file)!);
        Assert.True(sent.Ok, sent.Error);
        var named = await client.PutValidationDatasetAsync("v1", 1, Dataset, "hf_token");
        Assert.True(named.Ok, named.Error);
        Assert.Equal("0123456789abcdef", named.Value!.Commit);
        Assert.True((await client.PutValidationRulesAsync("v1", File_("rules/t.classify.json", "{}"))).Ok);
        var started = await client.StartValidationAsync("v1", RemoteValidation.StartBody(Remote(), "secret-key", null));
        Assert.True(started.Ok, started.Error);
        Assert.Equal("running", started.Value!.State);
        Assert.True(started.Value.Going);
        Assert.Equal("best", started.Value.Weights);
        var list = await client.GetValidationRunsAsync();
        Assert.True(list.Ok, list.Error);
        Assert.Equal("v0", list.Value!.Single().Name);
        Assert.Equal(2, list.Value![0].RowsOf);

        Assert.Equal(("PUT", "/amql/validation-runs/v1/data?index=0&ext=csv.gz"), (server.Requests[0].Method, server.Requests[0].Path));
        Assert.Equal(("PUT", "/amql/validation-runs/v1/dataset?index=1"), (server.Requests[1].Method, server.Requests[1].Path));
        var datasetBody = JsonNode.Parse(server.Requests[1].Body)!;
        Assert.Equal(Dataset, (string?)datasetBody["dataset"]);
        Assert.Equal("hf_token", (string?)datasetBody["hfToken"]);
        Assert.Equal(("PUT", "/amql/validation-runs/v1/rules"), (server.Requests[2].Method, server.Requests[2].Path));
        Assert.Equal(("POST", "/amql/validation-runs/v1"), (server.Requests[3].Method, server.Requests[3].Path));
        var start = JsonNode.Parse(server.Requests[3].Body)!;
        Assert.Equal("secret-key", (string?)start["classifyKey"]);
        Assert.DoesNotContain("secret-key", start["arguments"]!.ToJsonString());

        // A remote training run's Validation card: its files beside the data, and its rules.
        server.Requests.Clear();
        Assert.True((await client.PutTrainingValidateDataAsync("run1", 0, file, "csv.gz")).Ok);
        Assert.True((await client.PutTrainingValidateDatasetAsync("run1", 1, Dataset, null)).Ok);
        Assert.True((await client.PutTrainingValidateRulesAsync("run1", File_("rules/u.classify.json", "{}"))).Ok);
        Assert.Equal(new[]
        {
            "/amql/training/runs/run1/data/validate?index=0&ext=csv.gz", "/amql/training/runs/run1/dataset/validate?index=1",
            "/amql/training/runs/run1/validate-rules",
        }, server.Requests.Select(r => r.Path));
        Assert.Null(JsonNode.Parse(server.Requests[1].Body)!["hfToken"]);
    }

    [Fact]
    public async Task Log_is_appended_from_the_local_length_and_read_as_a_validation_here()
    {
        string dir = Path.Combine(_dir, "validations", "v1");
        var server = new FakeServer();
        string first = "{\"kind\":\"start\",\"container\":\"/srv/store/qwen\",\"of\":4}\n{\"kind\":\"progress\",\"rows\":2,\"of\":4,\"tokens\":40,\"seconds\":1}\n";
        server.Log = Encoding.UTF8.GetBytes(first);
        var r = await RemoteValidation.AppendLogAsync(Client(server), "v1", dir);
        Assert.True(r.Ok, r.Error);
        Assert.Equal(server.Log.Length, r.Value);
        Assert.Equal(2, ValidationProgress.FromLog(Path.Combine(dir, ValidationLog.FileName)).RowsDone);

        // Studio closes; the server's log grows; the next follow asks from the local length only and appends.
        string more = "{\"kind\":\"progress\",\"rows\":4,\"of\":4,\"tokens\":80,\"seconds\":2}\n{\"kind\":\"finished\"}\n";
        server.Log = Encoding.UTF8.GetBytes(first + more);
        r = await RemoteValidation.AppendLogAsync(Client(server), "v1", dir);
        Assert.True(r.Ok, r.Error);
        Assert.Contains($"/amql/validation-runs/v1/log?from={Encoding.UTF8.GetByteCount(first)}", server.Requests.Last().Path);
        Assert.Equal(first + more, File.ReadAllText(Path.Combine(dir, ValidationLog.FileName)));
        var progress = ValidationProgress.FromLog(Path.Combine(dir, ValidationLog.FileName));
        Assert.Equal(4, progress.RowsDone);
        Assert.Equal(ValidationEnd.Finished, progress.End);

        // Nothing new: nothing written. A shorter log on the server (the name used again) replaces the mirror's.
        r = await RemoteValidation.AppendLogAsync(Client(server), "v1", dir);
        Assert.Equal(0, r.Value);
        server.Log = Encoding.UTF8.GetBytes("{\"kind\":\"start\"}\n");
        r = await RemoteValidation.AppendLogAsync(Client(server), "v1", dir);
        Assert.True(r.Ok, r.Error);
        Assert.Equal("{\"kind\":\"start\"}\n", File.ReadAllText(Path.Combine(dir, ValidationLog.FileName)));
    }

    [Fact]
    public async Task Results_are_fetched_into_the_folder_so_the_page_reads_them_unchanged()
    {
        string dir = Path.Combine(_dir, "validations", "v1");
        var server = new FakeServer
        {
            Log = Encoding.UTF8.GetBytes("{\"kind\":\"start\"}\n{\"kind\":\"finished\"}\n"),
        };
        string rows = "{\"id\":\"1\",\"file\":\"data-0.jsonl\",\"ordinal\":0,\"class\":\"billing\",\"tokens\":20,\"loss\":3.5}\n" +
                      "{\"id\":\"2\",\"file\":\"data-0.jsonl\",\"ordinal\":1,\"class\":\"billing\",\"tokens\":20,\"loss\":0.5}\n";
        server.Files[ValidationFolders.ReportFile] = Encoding.UTF8.GetBytes(Report);
        server.Files[ValidationFolders.RowsFile] = Encoding.UTF8.GetBytes(rows);
        server.Files[ValidationFolders.SetFile] = Encoding.UTF8.GetBytes("{}");
        server.Files[ValidationLog.FileName] = server.Log;
        RemoteValidation.WriteLink(dir, new RemoteValidationLink("srv1", "v1"));
        var got = await RemoteValidation.FetchResultsAsync(Client(server), "v1", dir);
        Assert.True(got.Ok, got.Error);
        Assert.Equal(3, got.Value);
        Assert.Equal(2, ValidationReportView.Load(Path.Combine(dir, ValidationFolders.ReportFile))!.Rows);
        Assert.Equal(3.5, ValidationRowView.Worst(Path.Combine(dir, ValidationFolders.RowsFile), 1).Single().Loss);
        Assert.True(File.Exists(Path.Combine(dir, ValidationFolders.SetFile)));
        Assert.False(Directory.EnumerateFiles(dir, "*.part").Any());
        var info = ValidationFolders.Describe(dir);
        Assert.Equal(ValidationState.Finished, info.State);
        Assert.True(info.HasReport);

        // Again: the JSON files are fetched again, rows.jsonl at its size is kept.
        got = await RemoteValidation.FetchResultsAsync(Client(server), "v1", dir);
        Assert.Equal(2, got.Value);

        // A file listed outside the folder is refused.
        server.Files["../outside.json"] = [1];
        got = await RemoteValidation.FetchResultsAsync(Client(server), "v1", dir);
        Assert.False(got.Ok);
        Assert.False(File.Exists(Path.Combine(_dir, "validations", "outside.json")));
    }

    // ── a remote training run's validation ──────────────────────────────────

    [Fact]
    public void A_remote_training_run_sends_its_validation_and_puts_the_classifier_in_the_body()
    {
        var s = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x", Target = "srv1", Length = TrainingLength.Steps, Steps = 50 };
        var v = s.Validation;
        v.Files = [File_("corpus/a.jsonl", "{}"), Dataset];
        v.Every = 25;
        v.ClassField = "topic";
        v.ClassifyRules = File_("rules/t.classify.json", "{}");
        v.ClassifyServer = "http://10.0.0.5:8080";
        v.ClassifyModel = "jev-1";
        v.FailAbove = 3;
        v.Limit = 100;
        // Locally every option is on the command line, the server's address too (never its key).
        var local = s.Clone();
        local.Target = "";
        Assert.Equal(new[]
        {
            "--validate", v.Files[0], "--validate", Dataset, "--validate-every", "25", "--validate-class-field", "topic",
            "--validate-classify", v.ClassifyRules, "--validate-classify-server", "http://10.0.0.5:8080", "--validate-classify-model", "jev-1",
            "--validate-fail-above", "3", "--validate-limit", "100",
        }, ValidationArguments.Train(local));
        // On a server: the allowed options only.
        Assert.Equal(new[] { "--steps", "50", "--validate-every", "25", "--validate-class-field", "topic", "--validate-classify-model", "jev-1",
            "--validate-fail-above", "3", "--validate-limit", "100" }, TrainingArguments.RemoteArguments(s));
        Assert.Empty(TrainingArguments.RemoteProblems(s));
        Assert.Empty(ValidationArguments.TrainProblems(s));
        var block = RemoteValidation.TrainingBlock(v, "secret-key")!;
        Assert.Equal("""{"classifyServer":"http://10.0.0.5:8080","classifyKey":"secret-key"}""", block.ToJsonString());
        Assert.Null(RemoteValidation.TrainingBlock(new ValidationTrainingSettings { Files = ["a.jsonl"] }, "secret-key"));
        // The card's new fields round-trip through a command line.
        var back = TrainingArguments.Parse(TrainingArguments.Start(local));
        Assert.Equal("http://10.0.0.5:8080", back.Validation.ClassifyServer);
        Assert.Equal("jev-1", back.Validation.ClassifyModel);
        // Over a loaded model there are field classes only.
        s.TrainLoaded = true;
        Assert.Contains(ValidationArguments.TrainProblems(s), p => p.Contains("field classes"));
        // A server or model without rules is named.
        var none = new TrainingSettings { Container = "c", DataFile = "d.jsonl", RunDirectory = "runs/x" };
        none.Validation.Files = [Dataset];
        none.Validation.ClassifyModel = "jev-1";
        Assert.Contains(ValidationArguments.TrainProblems(none), p => p.Contains("no rules file"));
    }

    [Fact]
    public async Task A_mirrored_training_run_fetches_its_validation_reports()
    {
        string run = Path.Combine(_dir, "runs", "run1");
        var server = new FakeServer { Log = Encoding.UTF8.GetBytes("{\"kind\":\"start\",\"step\":0,\"steps\":4}\n") };
        server.Files["validation/step-0000000.json"] = Encoding.UTF8.GetBytes(Report.Replace("\"rows\":2,", "\"step\":0,\"rows\":2,"));
        server.Files["validation/step-0000004.json"] = Encoding.UTF8.GetBytes(Report.Replace("\"rows\":2,", "\"step\":4,\"rows\":2,").Replace("2.0", "1.5"));
        server.Files["validation/step-0000004.rows.jsonl"] = Encoding.UTF8.GetBytes("{\"id\":\"1\",\"tokens\":20,\"loss\":1.5}\n");
        var fetched = await RemoteTraining.FetchResultsAsync(Client(server), "run1", run, _ => null);
        Assert.True(fetched.Ok, fetched.Error);
        var reports = ValidationFolders.RunReports(run);
        Assert.Equal(new int?[] { 0, 4 }, reports.Select(r => r.Step));
        Assert.True(File.Exists(ValidationFolders.RunRowsFile(run, 4)));
    }

    [Fact]
    public void Checkpoints_of_a_remote_run_come_from_its_files()
    {
        var files = new[]
        {
            new RemoteRunFile("checkpoints/step-0000200/patch.safetensors", 10), new RemoteRunFile("checkpoints/step-0000100/patch.safetensors", 10),
            new RemoteRunFile("checkpoints/step-0000100/state.json", 1), new RemoteRunFile("best/patch.safetensors", 10), new RemoteRunFile("checkpoints/junk/x", 1),
        };
        Assert.Equal(new[] { "step-0000100", "step-0000200" }, RemoteValidation.Checkpoints(files));
    }
}
