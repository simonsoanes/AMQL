using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Classify;
using Amql.Gui.Services;
using Amql.Hf;
using Amql.Hf.Datasets;
using Amql.Hf.Parquet;
using Amql.Hf.TokenizerBuild;

namespace Amql.Tests;

/// <summary>
/// A stand-in for the Hugging Face Hub: the revision API (a commit, the repository's files with their sizes, the card's
/// configs), the Parquet export's listing, and the files themselves served by byte range, counting what was sent.
/// </summary>
internal sealed class StubHub : HttpMessageHandler
{
    public const string Commit = "0123456789abcdef0123456789abcdef01234567";
    public const string ExportCommit = "fedcba9876543210fedcba9876543210fedcba98";

    private readonly Dictionary<string, byte[]> _files = new(StringComparer.Ordinal);
    private readonly Dictionary<string, byte[]> _export = new(StringComparer.Ordinal);
    private long _bytesSent;
    private int _revisionCalls, _fileCalls;

    public string Repo { get; init; } = "someone/data";

    /// <summary>The card's <c>configs</c>, as JSON; null for a card that names none.</summary>
    public string? Configs { get; set; }

    public bool Gated { get; set; }

    /// <summary>When set, a request without this token (Authorization: Bearer) is answered 401, as a gated or private
    /// dataset is for a token that cannot read it.</summary>
    public string? RequiredToken { get; set; }

    /// <summary>The tokens requests carried, in order (null for none).</summary>
    public System.Collections.Concurrent.ConcurrentQueue<string?> TokensSeen { get; } = new();

    public long BytesSent => Interlocked.Read(ref _bytesSent);
    public int RevisionCalls => _revisionCalls;
    public int FileCalls => _fileCalls;

    public StubHub Add(string path, byte[] bytes)
    {
        _files[path] = bytes;
        return this;
    }

    public StubHub Add(string path, string text) => Add(path, Encoding.UTF8.GetBytes(text));

    public StubHub AddExport(string path, byte[] bytes)
    {
        _export[path] = bytes;
        return this;
    }

    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
        Task.FromResult(Send(request, cancellationToken));

    protected override HttpResponseMessage Send(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        var uri = request.RequestUri!;
        string? bearer = request.Headers.Authorization is { Scheme: "Bearer" } auth ? auth.Parameter : null;
        TokensSeen.Enqueue(bearer);
        if (RequiredToken is not null && bearer != RequiredToken)
        {
            return new HttpResponseMessage(System.Net.HttpStatusCode.Unauthorized) { Content = new StringContent("{\"error\":\"gated\"}") };
        }
        string path = Uri.UnescapeDataString(uri.AbsolutePath);
        if (path.StartsWith($"/api/datasets/{Repo}/revision/", StringComparison.Ordinal))
        {
            Interlocked.Increment(ref _revisionCalls);
            string rev = path[$"/api/datasets/{Repo}/revision/".Length..];
            bool export = rev == "refs/convert/parquet";
            var files = export ? _export : _files;
            var root = new JsonObject
            {
                ["sha"] = export ? ExportCommit : Commit,
                ["siblings"] = new JsonArray(files.Select(f => (JsonNode)new JsonObject { ["rfilename"] = f.Key, ["size"] = f.Value.Length }).ToArray()),
            };
            if (Gated) root["gated"] = "manual";
            if (Configs is { } configs && !export) root["cardData"] = new JsonObject { ["configs"] = JsonNode.Parse(configs) };
            return Json(root);
        }
        if (uri.Host == "viewer.stub" && path == "/parquet")
        {
            return Json(new JsonObject
            {
                ["parquet_files"] = new JsonArray(_export.Select(f => (JsonNode)new JsonObject
                {
                    ["config"] = f.Key.Split('/')[0],
                    ["split"] = f.Key.Split('/')[1],
                    ["url"] = $"https://huggingface.co/datasets/{Repo}/resolve/refs%2Fconvert%2Fparquet/{f.Key}",
                    ["size"] = f.Value.Length,
                }).ToArray()),
                ["partial"] = false,
            });
        }
        var match = Regex.Match(path, $"^/datasets/{Regex.Escape(Repo)}/resolve/([^/]+)/(.+)$");
        if (match.Success)
        {
            Interlocked.Increment(ref _fileCalls);
            var files = match.Groups[1].Value == ExportCommit ? _export : _files;
            if (match.Groups[1].Value is not (Commit or ExportCommit) || !files.TryGetValue(match.Groups[2].Value, out var bytes))
            {
                return new HttpResponseMessage(HttpStatusCode.NotFound) { RequestMessage = request };
            }
            long from = 0, to = bytes.Length - 1;
            bool ranged = request.Headers.Range?.Ranges.FirstOrDefault() is { } range;
            if (ranged)
            {
                var r = request.Headers.Range!.Ranges.First();
                from = r.From ?? 0;
                to = Math.Min(r.To ?? bytes.Length - 1, bytes.Length - 1);
                if (from >= bytes.Length)
                {
                    return new HttpResponseMessage(HttpStatusCode.RequestedRangeNotSatisfiable) { RequestMessage = request };
                }
            }
            // Counted as the client reads it, as a socket would carry it: a response read in part is sent in part.
            var body = new Counted(new MemoryStream(bytes, (int)from, (int)(to - from + 1), writable: false), n => Interlocked.Add(ref _bytesSent, n));
            var response = new HttpResponseMessage(ranged ? HttpStatusCode.PartialContent : HttpStatusCode.OK)
            {
                Content = new StreamContent(body),
                RequestMessage = request,
            };
            response.Content.Headers.ContentLength = to - from + 1;
            if (ranged)
            {
                response.Content.Headers.ContentRange = new ContentRangeHeaderValue(from, to, bytes.Length);
            }
            return response;
        }
        return new HttpResponseMessage(HttpStatusCode.NotFound) { RequestMessage = request };
    }

    private sealed class Counted(Stream inner, Action<int> read) : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => inner.Length;
        public override long Position { get => inner.Position; set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count)
        {
            int n = inner.Read(buffer, offset, count);
            read(n);
            return n;
        }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private static HttpResponseMessage Json(JsonNode node) => new(HttpStatusCode.OK)
    {
        Content = new StringContent(node.ToJsonString(), Encoding.UTF8, "application/json"),
    };
}

[CollectionDefinition("hf-datasets", DisableParallelization = true)]
public sealed class HfDatasetsCollection;

/// <summary>
/// Data from Hugging Face datasets, streamed: the <c>hf://datasets/…</c> names, resolving them to files pinned to a
/// commit (card configs, splits inferred from names, globs, the Parquet export), reading those files by byte range
/// without saving them, the Parquet reader, and the tools that take such data (classify, tokenizer corpus, train).
/// </summary>
[Collection("hf-datasets")]
public sealed class HfDatasetTests : IDisposable
{
    private static string ParquetDir => Path.Combine(AppContext.BaseDirectory, "fixtures", "parquet");

    public HfDatasetTests() => HfDatasets.ViewerEndpoint = "https://viewer.stub";

    public void Dispose()
    {
        HfDatasets.UseHandler(null);
        HfDatasets.ViewerEndpoint = "https://datasets-server.huggingface.co";
    }

    private static StubHub Hub(StubHub hub)
    {
        HfDatasets.UseHandler(hub);
        return hub;
    }

    /// <summary>A record as text with what may be written differently made the same: numbers as doubles, ISO times as
    /// ticks (pyarrow pads a fraction of a second to six digits, the reader trims it).</summary>
    private static string Canonical(string json)
    {
        static JsonNode? Norm(JsonNode? n) => n switch
        {
            JsonObject o => new JsonObject(o.Select(p => KeyValuePair.Create(p.Key, Norm(p.Value)))),
            JsonArray a => new JsonArray(a.Select(Norm).ToArray()),
            JsonValue v when v.GetValueKind() == JsonValueKind.Number => JsonValue.Create(Math.Round(v.GetValue<double>(), 9)),
            JsonValue v when v.GetValueKind() == JsonValueKind.String && Regex.IsMatch(v.GetValue<string>(), @"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d") =>
                JsonValue.Create(DateTime.Parse(v.GetValue<string>(), CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind).Ticks),
            _ => n?.DeepClone(),
        };
        return Norm(JsonNode.Parse(json))!.ToJsonString();
    }

    private static List<string> Expected() => File.ReadLines(Path.Combine(ParquetDir, "expected.jsonl")).Select(Canonical).ToList();

    private static List<string> ReadAll(ParquetReader reader, long start = 0, int every = 1) =>
        reader.Records(start, every).Select(r => Canonical(Encoding.UTF8.GetString(r.Json.Span))).ToList();

    // ── Parquet ──────────────────────────────────────────────────────────

    [Theory]
    [InlineData("none")]
    [InlineData("snappy")]
    [InlineData("gzip")]
    [InlineData("zstd")]
    [InlineData("brotli")]
    [InlineData("lz4")]
    [InlineData("v2")]
    [InlineData("plain")]
    [InlineData("delta")]
    public void Parquet_ReadsEveryCodecAndEncoding_AsPyarrowDoes(string name)
    {
        using var stream = File.OpenRead(Path.Combine(ParquetDir, name + ".parquet"));
        using var reader = ParquetReader.Open(stream, name);
        Assert.Equal(240, reader.RowCount);
        var expected = Expected();
        var got = ReadAll(reader);
        Assert.Equal(expected.Count, got.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.True(expected[i] == got[i], $"row {i}:\n{expected[i]}\n{got[i]}");
        }
    }

    [Fact]
    public void Parquet_StartsAtARow_AndSamplesRowGroups()
    {
        using var stream = File.OpenRead(Path.Combine(ParquetDir, "snappy.parquet"));
        using var reader = ParquetReader.Open(stream, "snappy");
        Assert.Equal(4, reader.RowGroups);     // 60 rows each
        var expected = Expected();
        Assert.Equal(expected.Skip(150), ReadAll(reader, start: 150));
        var ordinals = reader.Records(0, 2).Select(r => r.Ordinal).ToList();
        Assert.Equal(Enumerable.Range(0, 60).Concat(Enumerable.Range(120, 60)).Select(i => (long)i), ordinals);
    }

    // ── names ────────────────────────────────────────────────────────────

    [Theory]
    [InlineData("hf://datasets/stanfordnlp/imdb", "stanfordnlp/imdb", "main", null, null, null)]
    [InlineData("hf://datasets/a/b@v1.0/data/*.parquet?config=en&split=test", "a/b", "v1.0", "data/*.parquet", "en", "test")]
    [InlineData("https://huggingface.co/datasets/a/b", "a/b", "main", null, null, null)]
    [InlineData("https://huggingface.co/datasets/a/b/tree/dev/sub", "a/b", "dev", "sub", null, null)]
    [InlineData("https://huggingface.co/datasets/a/b/blob/main/x/train.jsonl", "a/b", "main", "x/train.jsonl", null, null)]
    [InlineData("https://huggingface.co/datasets/a/b/viewer/fr/validation", "a/b", "main", null, "fr", "validation")]
    public void Names_AreRead(string text, string repo, string revision, string? path, string? config, string? split)
    {
        var r = HfDatasetRef.TryParse(text)!;
        Assert.Equal(new HfDatasetRef(repo, revision, path, config, split), r);
        Assert.Equal(r, HfDatasetRef.TryParse(r.Spec));
        Assert.True(DataFiles.IsRemote(text));
    }

    [Theory]
    [InlineData("data/train.jsonl")]
    [InlineData("owner/name")]
    [InlineData(@"C:\data\train.csv")]
    [InlineData("/home/me/hf/datasets/a/b.parquet")]
    [InlineData("hf://datasets/only-one")]
    public void Names_LocalPathsAreNotDatasets(string text)
    {
        Assert.Null(HfDatasetRef.TryParse(text));
        Assert.False(DataFiles.IsRemote(text));
    }

    // ── resolving ────────────────────────────────────────────────────────

    [Fact]
    public void Resolve_FollowsTheCardsConfigs_TrainByDefault_PinnedToTheCommit()
    {
        var hub = Hub(new StubHub
        {
            Configs = """
                [ { "config_name": "en", "default": true, "data_files": [ { "split": "train", "path": "en/train-*.parquet" }, { "split": "test", "path": "en/test.parquet" } ] },
                  { "config_name": "fr", "data_files": { "train": "fr/*.jsonl" } } ]
                """,
        }.Add("README.md", "# card").Add("en/train-00001.parquet", new byte[20]).Add("en/train-00000.parquet", new byte[10])
         .Add("en/test.parquet", new byte[5]).Add("fr/a.jsonl", "{}\n"));

        var r = HfDatasets.Resolve("hf://datasets/someone/data");
        Assert.Equal("en", r.Config);
        Assert.Equal(["train"], r.Splits);
        Assert.Equal(["en/train-00000.parquet", "en/train-00001.parquet"], r.Files.Select(f => f.Path));
        Assert.All(r.Files, f => Assert.Equal(StubHub.Commit, f.Commit));
        Assert.Equal($"hf://datasets/someone/data@{StubHub.Commit}/en/train-00000.parquet", r.Files[0].Id);

        Assert.Equal(["fr/a.jsonl"], HfDatasets.Resolve("hf://datasets/someone/data?config=fr").Files.Select(f => f.Path));
        Assert.Equal(3, HfDatasets.Resolve("hf://datasets/someone/data?split=train,test").Files.Count);
        var e = Assert.Throws<HfDatasetException>(() => HfDatasets.Resolve("hf://datasets/someone/data?split=dev"));
        Assert.Contains("has no split 'dev'", e.Message);

        // A pinned file is its own answer: nothing is asked of the Hub again.
        int calls = hub.RevisionCalls;
        var pinned = HfDatasets.Resolve(r.Files[1].Id);
        Assert.Equal(r.Files[1], Assert.Single(pinned.Files));
        Assert.Equal(calls, hub.RevisionCalls);

        var info = HfDatasets.Describe("hf://datasets/someone/data");
        Assert.Equal(["en", "fr"], info.Configs.Select(c => c.Name));
        Assert.Equal(30, info.Configs[0].Splits.Single(s => s.Name == "train").Bytes);
    }

    [Fact]
    public void Resolve_InfersSplitsFromNames_TakesGlobsAndFolders()
    {
        Hub(new StubHub().Add("data/train-0.jsonl", "{}\n").Add("data/train-1.jsonl", "{}\n").Add("data/validation.jsonl", "{}\n")
            .Add(".gitattributes", "x").Add("dataset_infos.json", "{}"));

        var r = HfDatasets.Resolve("hf://datasets/someone/data");
        Assert.Equal(["train"], r.Splits);
        Assert.Equal(["data/train-0.jsonl", "data/train-1.jsonl"], r.Files.Select(f => f.Path));
        Assert.Equal(["data/validation.jsonl"], HfDatasets.Resolve("hf://datasets/someone/data?split=validation").Files.Select(f => f.Path));
        Assert.Equal(3, HfDatasets.Resolve("hf://datasets/someone/data/data/*.jsonl").Files.Count);
        Assert.Equal(3, HfDatasets.Resolve("hf://datasets/someone/data/data").Files.Count);
        Assert.Throws<HfDatasetException>(() => HfDatasets.Resolve("hf://datasets/someone/data/missing.parquet"));

        // Expanding the inputs keeps local paths and puts each dataset's files in its place, in order.
        var notes = new List<string>();
        var files = DataFiles.Expand(["local.csv", "hf://datasets/someone/data", "b.jsonl"], notes.Add);
        Assert.Equal(4, files.Count);
        Assert.Equal("local.csv", files[0]);
        Assert.Equal("b.jsonl", files[3]);
        Assert.StartsWith($"hf://datasets/someone/data@{StubHub.Commit}/data/train-0.jsonl", files[1]);
        Assert.Contains(notes, n => n.Contains("2 file(s)", StringComparison.Ordinal));
    }

    [Fact]
    public void Resolve_FallsBackToTheParquetExport_ForADatasetWithNoReadableFiles()
    {
        var bytes = File.ReadAllBytes(Path.Combine(ParquetDir, "snappy.parquet"));
        Hub(new StubHub().Add("data.zip", new byte[3]).Add("loader.py", "x")
            .AddExport("default/train/0000.parquet", bytes).AddExport("default/test/0000.parquet", bytes));

        var r = HfDatasets.Resolve("hf://datasets/someone/data");
        var f = Assert.Single(r.Files);
        Assert.Equal(StubHub.ExportCommit, f.Commit);
        Assert.Equal("default/train/0000.parquet", f.Path);
        Assert.Contains(r.Notes, n => n.Contains("Parquet export", StringComparison.Ordinal));
        // The exported file is read like any other.
        Assert.Equal(240, DataFiles.Records(f.Id).Count());
    }

    [Fact]
    public void Gated_SaysWhatToDo()
    {
        Hub(new StubHub { Gated = true }.Add("train.jsonl", "{}\n"));
        Assert.True(HfDatasets.Describe("hf://datasets/someone/data").Gated);
    }

    // ── streaming ────────────────────────────────────────────────────────

    [Fact]
    public void RangeStream_ReadsWhereItIsAsked_NotTheWholeFile()
    {
        var big = new byte[5 << 20];
        new Random(3).NextBytes(big);
        var hub = Hub(new StubHub().Add("big.bin", big));
        var file = new HfDataFile("someone/data", StubHub.Commit, "big.bin", big.Length);
        using var stream = new HttpRangeStream(file, big.Length);
        stream.Position = 4_000_000;
        var buffer = new byte[100];
        stream.ReadExactly(buffer);
        Assert.Equal(big.AsSpan(4_000_000, 100).ToArray(), buffer);
        stream.Position = 10;
        Assert.Equal(big[10], stream.ReadByte());
        Assert.True(hub.BytesSent < 3 << 20, $"{hub.BytesSent:N0} bytes sent for two small reads of a 5 MB file");
    }

    [Fact]
    public void DataFiles_ReadRemoteFiles_AsLocalOnes()
    {
        var gz = new MemoryStream();
        using (var z = new System.IO.Compression.GZipStream(gz, System.IO.Compression.CompressionLevel.Fastest, leaveOpen: true))
        {
            z.Write("a\nb\n"u8);
        }
        Hub(new StubHub().Add("x/train.jsonl", "{\"text\":\"one\"}\n\n{\"text\":\"two\"}\n").Add("x/notes.txt.gz", gz.ToArray())
            .Add("x/rows.parquet", File.ReadAllBytes(Path.Combine(ParquetDir, "zstd.parquet"))));
        string jsonl = HfDatasets.Resolve("hf://datasets/someone/data/x/train.jsonl").Files[0].Id;
        string text = HfDatasets.Resolve("hf://datasets/someone/data/x/notes.txt.gz").Files[0].Id;
        string parquet = HfDatasets.Resolve("hf://datasets/someone/data/x/rows.parquet").Files[0].Id;

        Assert.True(DataFiles.Exists(jsonl));
        Assert.Equal("train.jsonl", DataFiles.Name(jsonl));
        Assert.Equal(["{\"text\":\"one\"}", "", "{\"text\":\"two\"}"], DataFiles.ReadLines(jsonl));
        Assert.Equal("a\nb\n", DataFiles.ReadAllText(text));
        Assert.True(DataFiles.IsRecords(jsonl));
        Assert.False(DataFiles.IsRecords(text));
        Assert.True(DataFiles.IsParquet(parquet));
        Assert.Equal(Expected(), DataFiles.Records(parquet).Select(Canonical));
        Assert.Equal("data", DataFiles.Stem("hf://datasets/someone/data"));
        Assert.Equal("data-test", DataFiles.Stem("hf://datasets/someone/data?split=test"));
        Assert.Equal("hf: someone/data?split=test", DataFiles.Display("hf://datasets/someone/data?split=test"));
    }

    [Fact]
    public void Hash_OfLocalFiles_IsTheirContent_AndOfARemoteOne_ItsPinnedName()
    {
        using var dir = new TempDir();
        string a = Path.Combine(dir.Path, "a.txt"), b = Path.Combine(dir.Path, "b.txt");
        File.WriteAllText(a, "first");
        File.WriteAllText(b, "second");
        // What train recorded before datasets: SHA-256 of the files' bytes one after the other.
        string legacy = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes("firstsecond")))[..16].ToLowerInvariant();
        Assert.Equal(legacy, DataFiles.Hash([a, b]));

        var hub = Hub(new StubHub().Add("t.jsonl", "{}\n"));
        string id = HfDatasets.Resolve("hf://datasets/someone/data/t.jsonl").Files[0].Id;
        Assert.Equal(DataFiles.Hash([id]), DataFiles.Hash([id]));
        Assert.Equal(0, hub.FileCalls);      // hashed without downloading
    }

    // ── the tools ────────────────────────────────────────────────────────

    private static string Answer(int i) => i % 3 == 0 ? $"I refuse {i}" : $"Sure {i}";

    private static string Rows(int from, int count)
    {
        var sb = new StringBuilder();
        for (int i = from; i < from + count; i++)
        {
            sb.Append(new JsonObject { ["id"] = i, ["question"] = $"Q{i}", ["answer"] = Answer(i) }.ToJsonString()).Append('\n');
        }
        return sb.ToString();
    }

    private static ClassifyRules NoClassifierRules() => ClassifyRules.Parse("""
        {
          "version": 1, "name": "hf",
          "input": { "format": "auto", "columns": ["id", "question", "answer"] },
          "classifier": { "kind": "none" },
          "rules": [ { "name": "refusal", "when": { "all": [ { "field": "answer", "op": "matches", "value": "refuse" } ] }, "then": { "output": "refusals" } } ],
          "otherwise": { "output": "answers" },
          "outputs": {
            "refusals": { "format": "jsonl", "record": { "id": "{id}", "prompt": "{question}", "completion": "{answer}" }, "train": true },
            "answers": { "format": "jsonl", "record": { "id": "{id}" } }
          },
          "block": { "rows": 10, "megabytes": 256 }
        }
        """);

    private static List<int> Ids(string folder, string output) =>
        Directory.GetFiles(Path.Combine(folder, output), "part-*").Where(f => !f.EndsWith(".tmp", StringComparison.Ordinal)).Order(StringComparer.Ordinal)
            .SelectMany(File.ReadLines).Select(l => int.Parse((string)JsonNode.Parse(l)!["id"]!, CultureInfo.InvariantCulture)).ToList();

    [Fact]
    public async Task Classify_StreamsADataset_WritesOnlyItsOutput_AndResumesOnTheSameCommit()
    {
        var hub = Hub(new StubHub().Add("data/train-0.jsonl", Rows(0, 60)).Add("data/train-1.jsonl", Rows(60, 40)));
        using var dir = new TempDir();
        string folder = Path.Combine(dir.Path, "out");
        var rules = NoClassifierRules();
        Assert.Empty(ClassifyPipeline.Problems(rules, ["hf://datasets/someone/data"]));

        using var http = new HttpClient();
        var first = new ClassifyPipeline(rules, ["hf://datasets/someone/data"], folder, http, null, new ClassifyRunOptions { Limit = 70 });
        var paused = await first.RunAsync();
        Assert.Equal(ClassifyRunState.Paused, paused.State);
        var manifest = ClassifyManifest.TryLoad(folder)!;
        Assert.All(manifest.Inputs, i => Assert.StartsWith($"hf://datasets/someone/data@{StubHub.Commit}/", i.Path));
        Assert.Equal(2, manifest.Inputs.Count);

        var rest = await new ClassifyPipeline(rules, ["hf://datasets/someone/data"], folder, http, null, new ClassifyRunOptions { Resume = true }).RunAsync();
        Assert.Equal(ClassifyRunState.Finished, rest.State);
        var refusals = Ids(folder, "refusals");
        var answers = Ids(folder, "answers");
        Assert.Equal(Enumerable.Range(0, 100).Where(i => i % 3 == 0), refusals);
        Assert.Equal(Enumerable.Range(0, 100).Where(i => i % 3 != 0), answers);
        // Nothing of the input was kept: the folder holds the outputs and the run's own records only.
        Assert.DoesNotContain(Directory.GetFiles(folder, "*", SearchOption.AllDirectories), f => f.Contains("train-0", StringComparison.Ordinal));
    }

    [Fact]
    public void Classify_DetectsAndReadsParquetFromTheHub()
    {
        Hub(new StubHub().Add("rows.parquet", File.ReadAllBytes(Path.Combine(ParquetDir, "gzip.parquet"))));
        var d = DataFormat.Detect("hf://datasets/someone/data/rows.parquet");
        Assert.Equal("parquet", d.Format);
        Assert.Contains("messages", d.Columns.Select(c => c.Name));
        string id = HfDatasets.Resolve("hf://datasets/someone/data/rows.parquet").Files[0].Id;
        using var reader = RowReader.Open(id, new InputOptions { Format = "parquet" });
        var rows = reader.ToList();
        Assert.Equal(240, rows.Count);
        Assert.Equal("row 1 é✓", rows[1]["text"]);
        // Carrying on from a saved position starts at that row.
        using var again = RowReader.Open(id, new InputOptions { Format = "parquet" }, new RowPosition(rows[200].Ordinal, rows[200].Offset));
        Assert.Equal("200", again.First()["id"]);
    }

    [Fact]
    public void TokenizerCorpus_ExpandsDatasets_AndReadsParquetRowsAsTrainDoes()
    {
        var bytes = File.ReadAllBytes(Path.Combine(ParquetDir, "snappy.parquet"));
        Hub(new StubHub().Add("train.parquet", bytes).Add("more.txt", "plain words here\n"));
        using var dir = new TempDir();
        string local = Path.Combine(dir.Path, "local.parquet");
        File.WriteAllBytes(local, bytes);

        Assert.Equal(3, TokenizerCorpus.Files(["hf://datasets/someone/data/*", local]).Count);
        Assert.Equal(["plain words here\n"], TokenizerCorpus.Documents(["hf://datasets/someone/data/more.txt"], null, ["\n"]));
        // Each row is a record, as train reads it: the fixture's first row has a null "text", which is refused the same way.
        foreach (var input in new[] { "hf://datasets/someone/data/train.parquet", local })
        {
            var e = Assert.Throws<TokenizerException>(() => TokenizerCorpus.Documents([input], null, ["\n"]).ToList());
            Assert.Contains("needs \"text\"", e.Message);
        }
    }

    [Fact]
    public void TokenizerCorpus_ReadsARemoteFile_AsALocalOne()
    {
        using var dir = new TempDir();
        var lines = Expected().Select(e => JsonNode.Parse(e)!).Where(n => n["text"] is not null)
            .Select(n => new JsonObject { ["text"] = (string)n["text"]! }.ToJsonString()).ToList();
        string jsonl = Path.Combine(dir.Path, "t.jsonl");
        File.WriteAllLines(jsonl, lines);
        Hub(new StubHub().Add("t.jsonl", string.Join('\n', lines) + "\n"));
        var local = TokenizerCorpus.Documents([jsonl], null, ["\n"]).ToList();
        var remote = TokenizerCorpus.Documents(["hf://datasets/someone/data/t.jsonl"], null, ["\n"]).ToList();
        Assert.Equal(local, remote);
        Assert.Equal(lines.Count, remote.Count);
    }

    [Fact]
    public void Train_ReadsParquetAndRemoteJsonl_AsItReadsLocalJsonl()
    {
        string fixture = Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");
        var tokenizer = HfTokenizer.FromModelDir(fixture);
        using var dir = new TempDir();
        string data = Rows(0, 30).Replace("\"question\"", "\"prompt\"", StringComparison.Ordinal).Replace("\"answer\"", "\"completion\"", StringComparison.Ordinal);
        string local = Path.Combine(dir.Path, "pairs.jsonl");
        File.WriteAllText(local, data);
        Hub(new StubHub().Add("pairs.jsonl", data));
        string remote = HfDatasets.Resolve("hf://datasets/someone/data/pairs.jsonl").Files[0].Id;

        object?[] Read(string path)
        {
            var args = new object?[] { path, tokenizer, 64, null, null };
            var sequences = ClassifyCli.Call("ReadTrainSequences", [typeof(string), typeof(HfTokenizer), typeof(int), typeof(int?), typeof(string).MakeByRefType()], args);
            return [sequences, args[4]];
        }
        var a = Read(local);
        var b = Read(remote);
        Assert.Equal(a[1], b[1]);
        Assert.Contains("30 examples", (string)a[1]!);
    }

    [Fact]
    public void Validate_Streams_A_Dataset_As_It_Reads_Local_Files_And_Freezes_It()
    {
        string fixture = Path.Combine(AppContext.BaseDirectory, "fixtures", "qwen-lm-tiny");
        using var dir = new TempDir();
        string container = Path.Combine(dir.Path, "container");
        Amql.Hf.ModelToContainer.Encode(fixture, container, "qwen-lm-tiny");
        string a = string.Join("\n", Enumerable.Range(0, 7).Select(i => $"{{\"text\":\"row {i} of the first file\",\"topic\":\"{(i % 2 == 0 ? "x" : "y")}\"}}")) + "\n";
        string b = "text,topic\n" + string.Join("\n", Enumerable.Range(0, 5).Select(i => $"\"second file row {i}\",z")) + "\n";
        File.WriteAllText(Path.Combine(dir.Path, "a.jsonl"), a);
        File.WriteAllText(Path.Combine(dir.Path, "b.csv"), b);
        var hub = Hub(new StubHub().Add("data/a.jsonl", a).Add("data/b.csv", b));
        string[] common = ["--class-field", "topic", "--seq-len", "32", "--device", "cpu", "--threads", "2", "--tokenizer", fixture];
        int Validate(params string[] args) => (int)ClassifyCli.Call("Validate", [typeof(string[])], [args])!;

        string local = Path.Combine(dir.Path, "local");
        Assert.Equal(0, Validate([container, "--data", Path.Combine(dir.Path, "a.jsonl"), "--data", Path.Combine(dir.Path, "b.csv"), "--out", local, .. common]));
        string remote = Path.Combine(dir.Path, "remote");
        Assert.Equal(0, Validate([container, "--data", "hf://datasets/someone/data", "--out", remote, .. common]));
        var l = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(local, "report.json")))!;
        var r = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(remote, "report.json")))!;
        Assert.Equal((double)l["all"]!["loss"]!, (double)r["all"]!["loss"]!, 9);
        Assert.Equal(12, (int)r["all"]!["rows"]!);
        Assert.Equal(["a.jsonl", "b.csv"], r["files"]!.AsArray().Select(f => (string)f!["name"]!));
        Assert.Equal(["x", "y", "z"], r["classes"]!.AsArray().Select(f => (string)f!["name"]!));
        // The frozen set holds the tokens: validating it again reads nothing from the Hub.
        int calls = hub.FileCalls, revisions = hub.RevisionCalls;
        Assert.True(calls > 0);
        Assert.Equal(0, Validate([container, "--out", remote, .. common]));
        Assert.Equal((calls, revisions), (hub.FileCalls, hub.RevisionCalls));
    }

    // ── Studio ───────────────────────────────────────────────────────────

    [Fact]
    public void StudioForm_BuildsTheSpec_FromANameOrAnAddress()
    {
        var form = new HfDatasetForm { Dataset = "stanfordnlp/imdb", Split = "test" };
        Assert.Equal("hf://datasets/stanfordnlp/imdb?split=test", form.Build(out _)!.Spec);
        form = new HfDatasetForm { Dataset = "https://huggingface.co/datasets/a/b/viewer/fr/train", Revision = "v2", Files = "" };
        Assert.Equal("hf://datasets/a/b@v2?config=fr&split=train", form.Build(out _)!.Spec);
        form = new HfDatasetForm { Dataset = "a/b", Files = "/data/*.parquet/" };
        Assert.Equal("hf://datasets/a/b/data/*.parquet", form.Build(out _)!.Spec);
        Assert.Null(new HfDatasetForm { Dataset = "not a name" }.Build(out var error));
        Assert.Contains("owner/name", error);
        var back = HfDatasetForm.From("hf://datasets/a/b@v2/x.jsonl?config=c");
        Assert.Equal(("a/b", "v2", "c", "x.jsonl"), (back.Dataset, back.Revision, back.Config, back.Files));
    }

    [Fact]
    public void StudioForm_LooksUpWhatADatasetOffers()
    {
        Hub(new StubHub().Add("train.parquet", new byte[2048]).Add("test.parquet", new byte[1024]));
        string text = HfDatasetForm.LookUp(new HfDatasetForm { Dataset = "someone/data" }.Build(out _)!);
        Assert.Contains("train 1 file(s)", text);
        Assert.Contains("Reads 1 file(s)", text);
        Assert.Contains("nothing is saved", text);
    }
}
