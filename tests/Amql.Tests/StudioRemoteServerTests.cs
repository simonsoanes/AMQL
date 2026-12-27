using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Gui.Services;
using Amql.Hf;
using Amql.Inference;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Managing a server on another machine (docs/amql-studio.md, "Remote servers"; docs/server.md, "The model store"):
/// AMQL Studio's transfer (<see cref="ContainerTransfer"/> over <see cref="ServerClient"/>) against an in-process
/// amql-server with a model store: a container sent whole, in pieces, resumed after a break, refused when damaged,
/// replaced only when asked; the store's path checks; a container in use kept; the machine's report. On the CPU,
/// with the tiny fixture; no GPU and no other process.
/// </summary>
public sealed class StudioRemoteServerTests : IClassFixture<StudioRemoteServerTests.Fixture>, IDisposable
{
    public sealed class Fixture : IDisposable
    {
        private readonly TempDir _dir = new();

        /// <summary>A real container, so a model can be added from the store.</summary>
        public string Lm => Path.Combine(_dir.Path, "lm");

        public Fixture() => ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), Lm, "qwen-lm-tiny");

        public void Dispose() => _dir.Dispose();
    }

    private readonly Fixture _f;
    private readonly TempDir _work = new();
    private readonly long _pieceBefore = ContainerTransfer.PieceBytes;

    public StudioRemoteServerTests(Fixture f) => _f = f;

    public void Dispose()
    {
        ContainerTransfer.PieceBytes = _pieceBefore;
        _work.Dispose();
    }

    private sealed class Server : IAsyncDisposable
    {
        public required WebApplication App { get; init; }
        public required string Url { get; init; }
        public required string? Store { get; init; }
        public required ModelRegistry Registry { get; init; }

        public ServerClient Client(string key = "") => new(Url, key);

        public async ValueTask DisposeAsync()
        {
            await App.DisposeAsync();
            await Registry.DisposeAsync();   // a model still loaded lets go of its files
        }
    }

    private async Task<Server> Start(bool store = true, string? apiKey = null)
    {
        string? folder = store ? Path.Combine(_work.Path, "store-" + Guid.NewGuid().ToString("N")[..6]) : null;
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(ApiKey: apiKey, DefaultMaxTokens: 2) { ModelStore = folder });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        return new Server { App = app, Url = url, Store = folder, Registry = registry };
    }

    /// <summary>A container-shaped folder: an index, a nested file, an empty file, and a kv-cache that must stay behind.</summary>
    private string MakeContainer(string name, int bigBytes = 300_000)
    {
        string dir = Path.Combine(_work.Path, name);
        Directory.CreateDirectory(Path.Combine(dir, "tensors"));
        Directory.CreateDirectory(Path.Combine(dir, "kv-cache"));
        File.WriteAllText(Path.Combine(dir, "index.json"), """{"format":"test"}""");
        var big = new byte[bigBytes];
        new Random(7).NextBytes(big);
        File.WriteAllBytes(Path.Combine(dir, "tensors", "weights.bin"), big);
        File.WriteAllBytes(Path.Combine(dir, "empty.bin"), []);
        File.WriteAllText(Path.Combine(dir, "kv-cache", "page.bin"), "not the model");
        return dir;
    }

    private static async Task<TransferOutcome> Send(string dir, string name, ServerClient client, bool replace = false)
    {
        var files = ContainerTransfer.Files(dir);
        return await ContainerTransfer.SendAsync(files, new TransferHashes(), name, new TransferTarget("test", client), replace, null, CancellationToken.None);
    }

    /// <summary>Times a 2 GB send over loopback, the send and the server's check apart
    /// (AMQL_TRANSFER_BENCH=1; it writes 2 GB to the temp folder).</summary>
    [Fact]
    public async Task Transfer_speed()
    {
        if (Environment.GetEnvironmentVariable("AMQL_TRANSFER_BENCH") != "1")
        {
            return;
        }
        await using var s = await Start();
        string dir = MakeContainer("speed", 1000);
        var chunk = new byte[64 << 20];
        new Random(3).NextBytes(chunk);
        await using (var big = File.Create(Path.Combine(dir, "tensors", "big.bin")))
        {
            for (int i = 0; i < 32; i++)
            {
                await big.WriteAsync(chunk);
            }
        }
        var files = ContainerTransfer.Files(dir);
        var phases = new System.Collections.Concurrent.ConcurrentDictionary<string, DateTime>();
        var progress = new SyncProgress(p => phases.TryAdd(p.Phase, DateTime.UtcNow));
        var started = DateTime.UtcNow;
        var outcome = await ContainerTransfer.SendAsync(files, new TransferHashes(), "speed", new TransferTarget("test", s.Client()), false, progress, CancellationToken.None);
        var ended = DateTime.UtcNow;
        Assert.True(outcome.Ok, outcome.Message);
        double sending = (phases["checking"] - started).TotalSeconds, checking = (ended - phases["checking"]).TotalSeconds;
        Console.WriteLine($"TRANSFER 2 GiB: send {sending:F1} s ({2048 / sending:F0} MiB/s), server check {checking:F1} s ({2048 / checking:F0} MiB/s)");
    }

    private sealed class SyncProgress(Action<TransferProgress> report) : IProgress<TransferProgress>
    {
        public void Report(TransferProgress value) => report(value);
    }

    private static void AssertSameFiles(string source, string received)
    {
        var expected = ContainerTransfer.Files(source).Select(f => f.Path).ToList();
        var actual = Directory.EnumerateFiles(received, "*", SearchOption.AllDirectories)
            .Select(f => Path.GetRelativePath(received, f).Replace('\\', '/')).Where(p => p != ContainerHashes.FileName)   // the store's own record of them
            .OrderBy(p => p, StringComparer.Ordinal).ToList();
        Assert.Equal(expected, actual);
        foreach (var p in expected)
        {
            Assert.Equal(File.ReadAllBytes(Path.Combine(source, p)), File.ReadAllBytes(Path.Combine(received, p)));
        }
    }

    [Fact]
    public void Files_leave_the_kv_cache_out_and_names_are_store_safe()
    {
        string dir = MakeContainer("Qwen 3 (tiny)");
        var files = ContainerTransfer.Files(dir).Select(f => f.Path).ToList();
        Assert.Equal(new[] { "empty.bin", "index.json", "tensors/weights.bin" }, files);
        Assert.Equal("Qwen-3--tiny-", ContainerTransfer.StoreName(dir));
        Assert.Null(ContainerTransfer.ValidateName("qwen3-4b_nvfp4.v2"));
        Assert.NotNull(ContainerTransfer.ValidateName(".hidden"));
        Assert.NotNull(ContainerTransfer.ValidateName("a/b"));
    }

    [Fact]
    public async Task A_container_arrives_in_pieces_whole_and_is_listed()
    {
        ContainerTransfer.PieceBytes = 64 << 10;   // weights.bin goes in five pieces
        await using var s = await Start();
        string dir = MakeContainer("model-a");
        var outcome = await Send(dir, "model-a", s.Client());
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Equal(Path.Combine(s.Store!, "model-a"), outcome.Stored!.Path);
        AssertSameFiles(dir, outcome.Stored.Path);
        Assert.False(Directory.Exists(Path.Combine(s.Store!, "model-a", "kv-cache")));

        var listing = await s.Client().GetStoreAsync();
        Assert.True(listing.Ok, listing.Error);
        var c = Assert.Single(listing.Value!.Containers);
        Assert.Equal("model-a", c.Name);
        Assert.Equal(3, c.Files);
        Assert.Empty(c.Models);
        Assert.Empty(listing.Value.Incoming);
    }

    [Fact]
    public async Task A_broken_off_upload_resumes_where_it_stopped()
    {
        await using var s = await Start();
        string dir = MakeContainer("model-b");
        var files = ContainerTransfer.Files(dir);
        var client = s.Client();
        // The first 100,000 bytes of the weights arrive, then the connection "drops".
        var begun = await client.BeginUploadAsync("model-b", files.Select(f => (f.Path, f.Bytes)), replace: false);
        Assert.True(begun.Ok, begun.Error);
        await using (var part = new MemoryStream(File.ReadAllBytes(Path.Combine(dir, "tensors", "weights.bin"))[..100_000]))
        {
            var put = await client.PutPieceAsync("model-b", "tensors/weights.bin", 0, part, part.Length);
            Assert.True(put.Ok, put.Error);
            Assert.Equal(100_000, put.Value);
        }
        var again = await client.BeginUploadAsync("model-b", files.Select(f => (f.Path, f.Bytes)), replace: false);
        Assert.Equal(100_000, again.Value!.Files.Single(f => f.Path == "tensors/weights.bin").Received);
        var listed = await client.GetStoreAsync();
        Assert.Equal(100_000, Assert.Single(listed.Value!.Incoming).Received);

        var outcome = await Send(dir, "model-b", client);
        Assert.True(outcome.Ok, outcome.Message);
        AssertSameFiles(dir, outcome.Stored!.Path);
    }

    [Fact]
    public async Task A_damaged_file_is_refused_and_sent_again()
    {
        await using var s = await Start();
        string dir = MakeContainer("model-c");
        var files = ContainerTransfer.Files(dir);
        var hashes = files.ToDictionary(f => f.Path, f => Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(f.FullPath))));
        var client = s.Client();

        // A commit whose hash does not match: refused, the file discarded, nothing in the store.
        await client.BeginUploadAsync("model-c", files.Select(f => (f.Path, f.Bytes)), replace: false);
        foreach (var f in files)
        {
            await using var stream = File.OpenRead(f.FullPath);
            Assert.True((await client.PutPieceAsync("model-c", f.Path, 0, stream, f.Bytes)).Ok);
        }
        var wrong = new Dictionary<string, string>(hashes) { ["tensors/weights.bin"] = new string('0', 64) };
        var commit = await client.CommitUploadAsync("model-c", wrong.Select(h => (h.Key, h.Value)), replace: false);
        Assert.False(commit.Ok);
        Assert.Equal(422, commit.Status);
        Assert.Equal("upload_corrupt", commit.Code);
        Assert.False(Directory.Exists(Path.Combine(s.Store!, "model-c")));
        var state = await client.BeginUploadAsync("model-c", files.Select(f => (f.Path, f.Bytes)), replace: false);
        Assert.Equal(0, state.Value!.Files.Single(f => f.Path == "tensors/weights.bin").Received);

        // The transfer sends the discarded file again and the commit passes.
        var outcome = await ContainerTransfer.SendAsync(files, new TransferHashes(), "model-c", new TransferTarget("test", client), false, null, CancellationToken.None);
        Assert.True(outcome.Ok, outcome.Message);
        AssertSameFiles(dir, outcome.Stored!.Path);
    }

    [Fact]
    public async Task A_container_of_the_same_name_is_replaced_only_when_asked()
    {
        await using var s = await Start();
        string first = MakeContainer("first", 1000);
        string second = MakeContainer("second", 2000);
        Assert.True((await Send(first, "same", s.Client())).Ok);

        var refused = await Send(second, "same", s.Client());
        Assert.False(refused.Ok);
        Assert.Contains("already holds", refused.Message);

        var replaced = await Send(second, "same", s.Client(), replace: true);
        Assert.True(replaced.Ok, replaced.Message);
        AssertSameFiles(second, replaced.Stored!.Path);
    }

    [Theory]
    [InlineData("../escape.bin")]
    [InlineData("/rooted.bin")]
    [InlineData("C:/drive.bin")]
    [InlineData("a/../../b.bin")]
    [InlineData("a\\b.bin")]
    [InlineData(".manifest.json")]
    public async Task Paths_outside_the_container_are_refused(string path)
    {
        await using var s = await Start();
        var r = await s.Client().BeginUploadAsync("model-d", new[] { ("index.json", 2L), (path, 1L) }, replace: false);
        Assert.False(r.Ok);
        Assert.Equal(400, r.Status);
        Assert.False(Directory.Exists(Path.Combine(s.Store!, ".incoming", "model-d")));
    }

    [Theory]
    [InlineData("..")]
    [InlineData(".incoming")]
    [InlineData("a b")]
    public async Task Names_that_are_not_one_folder_are_refused(string name)
    {
        await using var s = await Start();
        var r = await s.Client().BeginUploadAsync(name, new[] { ("index.json", 2L) }, replace: false);
        Assert.False(r.Ok);
        Assert.True(r.Status is 400 or 404 or 405, $"{r.Status} {r.Error}");
    }

    [Fact]
    public async Task More_than_the_manifest_says_is_refused()
    {
        await using var s = await Start();
        var client = s.Client();
        await client.BeginUploadAsync("model-e", new[] { ("index.json", 4L) }, replace: false);
        await using var body = new MemoryStream(Encoding.UTF8.GetBytes("12345678"));
        var put = await client.PutPieceAsync("model-e", "index.json", 0, body, body.Length);
        Assert.False(put.Ok);
        Assert.Equal(400, put.Status);
    }

    [Fact]
    public async Task A_server_without_a_store_says_so()
    {
        await using var s = await Start(store: false);
        var r = await s.Client().GetStoreAsync();
        Assert.Equal(501, r.Status);
        Assert.Equal("no_model_store", r.Code);
        var check = await RemoteServer.CheckAsync(s.Client());
        Assert.True(check.Manageable);
        Assert.False(check.HasStore);
        Assert.Contains("--model-store", check.Message);
    }

    [Fact]
    public async Task A_sent_model_is_added_with_its_settings_and_its_container_kept_while_served()
    {
        await using var s = await Start(apiKey: "sk-remote");
        var client = s.Client("sk-remote");
        var check = await RemoteServer.CheckAsync(client);
        Assert.True(check.Manageable, check.Message);
        Assert.True(check.HasStore);
        Assert.False((await RemoteServer.CheckAsync(s.Client("wrong"))).Manageable);

        var outcome = await Send(_f.Lm, "tiny", client);
        Assert.True(outcome.Ok, outcome.Message);
        var local = new JsonObject { ["id"] = "here", ["path"] = _f.Lm, ["adapters"] = new JsonArray("C:/x"), ["max_tokens"] = 3 };
        var entry = ContainerTransfer.RemoteEntry(local, outcome.Stored!.Path, load: false);
        Assert.Null(entry["id"]);
        Assert.Null(entry["adapters"]);
        Assert.Equal(3, entry["max_tokens"]!.GetValue<int>());
        var put = await client.PutModelAsync("tiny-remote", entry);
        Assert.True(put.Ok, put.Error);

        var listing = await client.GetStoreAsync();
        Assert.Equal(new[] { "tiny-remote" }, Assert.Single(listing.Value!.Containers).Models);
        var refused = await client.DeleteContainerAsync("tiny");
        Assert.Equal(409, refused.Status);
        Assert.Equal("container_in_use", refused.Code);

        var models = await client.GetRemoteModelsAsync();
        Assert.Contains(models.Value!, m => m.Id == "tiny-remote");
        Assert.True((await client.RemoveModelAsync("tiny-remote")).Ok);
        Assert.True((await client.DeleteContainerAsync("tiny")).Ok);
        Assert.False(Directory.Exists(Path.Combine(s.Store!, "tiny")));
    }

    [Fact]
    public async Task An_update_sends_only_the_blocks_that_changed()
    {
        await using var s = await Start();
        var client = s.Client();
        int block = ModelStoreRoutes.BaseBlock;
        string dir = MakeContainer("upd", bigBytes: 2 * block + 1000);
        Assert.True((await Send(dir, "upd", client)).Ok);

        string weights = Path.Combine(dir, "tensors", "weights.bin");
        var bytes = File.ReadAllBytes(weights);
        bytes[block + 5] ^= 0xff;                     // one byte of the middle block
        File.WriteAllBytes(weights, bytes.Concat(new byte[300]).ToArray());   // and the file grows into a new tail
        File.WriteAllText(Path.Combine(dir, "added.txt"), "new file");

        var files = ContainerTransfer.Files(dir);
        var outcome = await ContainerTransfer.SendAsync(files, new TransferHashes(), "upd", new TransferTarget("test", client), false, null,
            CancellationToken.None, update: true);
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Contains($"({(block + 1300) / 1048576.0:0.0} MiB of changed blocks sent)", outcome.Message);
        string stored = Path.Combine(s.Store!, "upd");
        Assert.Equal(File.ReadAllBytes(weights), File.ReadAllBytes(Path.Combine(stored, "tensors", "weights.bin")));
        Assert.Equal("new file", File.ReadAllText(Path.Combine(stored, "added.txt")));
        Assert.Empty(Directory.EnumerateFiles(stored, "*.amql-seeded", SearchOption.AllDirectories));
        Assert.False(Directory.Exists(Path.Combine(s.Store!, ModelStoreRoutes.PreviousFolder, "upd")));
    }

    /// <summary>Changes a byte but not the size or modified time: only a reader of the file could tell.</summary>
    private static void ChangeUnseen(string file, int at)
    {
        var modified = File.GetLastWriteTimeUtc(file);
        var bytes = File.ReadAllBytes(file);
        bytes[at] ^= 0xff;
        File.WriteAllBytes(file, bytes);
        File.SetLastWriteTimeUtc(file, modified);
    }

    private static Task<TransferOutcome> Update(string dir, string name, ServerClient client, bool update = true) =>
        ContainerTransfer.SendAsync(ContainerTransfer.Files(dir), new TransferHashes(), name, new TransferTarget("test", client),
            replace: true, null, CancellationToken.None, update);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]   // Replace, of a container nothing serves
    public async Task Files_that_did_not_change_are_neither_sent_nor_hashed_again(bool update)
    {
        await using var s = await Start();
        string dir = MakeContainer("kept"), stored = Path.Combine(s.Store!, "kept"), weights = Path.Combine("tensors", "weights.bin");
        Assert.True((await Send(dir, "kept", s.Client())).Ok);
        // The first send left the hashes at both ends, and they agree.
        var here = ContainerHashes.Load(ContainerHashes.PathIn(dir)).Of("tensors/weights.bin", Path.Combine(dir, weights));
        var there = ContainerHashes.Load(ContainerHashes.PathIn(stored)).Of("tensors/weights.bin", Path.Combine(stored, weights));
        Assert.NotNull(here);
        Assert.Equal(here.Sha256, there?.Sha256);

        // Reading either copy again would find it differs: no one does, so the update has nothing of it to send.
        ChangeUnseen(Path.Combine(dir, weights), 10);
        ChangeUnseen(Path.Combine(stored, weights), 20);
        var theirs = File.ReadAllBytes(Path.Combine(stored, weights));
        File.WriteAllText(Path.Combine(dir, "index.json"), """{"format":"test","changed":true}""");
        var outcome = await Update(dir, "kept", s.Client(), update);
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Contains("(0.0 MiB of changed blocks sent)", outcome.Message);
        Assert.Equal(theirs, File.ReadAllBytes(Path.Combine(outcome.Stored!.Path, weights)));
        Assert.Equal(File.ReadAllText(Path.Combine(dir, "index.json")), File.ReadAllText(Path.Combine(outcome.Stored.Path, "index.json")));

        // Both ends recorded the replaced file's new hash, and kept the other's.
        var after = ContainerHashes.Load(ContainerHashes.PathIn(outcome.Stored.Path));
        string index = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(Path.Combine(dir, "index.json"))));
        Assert.Equal(index, after.Of("index.json", Path.Combine(outcome.Stored.Path, "index.json"))?.Sha256);
        Assert.Equal(index, ContainerHashes.Load(ContainerHashes.PathIn(dir)).Of("index.json", Path.Combine(dir, "index.json"))?.Sha256);
        Assert.Equal(here.Sha256, after.Of("tensors/weights.bin", Path.Combine(outcome.Stored.Path, weights))?.Sha256);
        Assert.Equal(3, Assert.Single((await s.Client().GetStoreAsync()).Value!.Containers).Files);   // the record is not one of its files
    }

    [Fact]
    public async Task Missing_hashes_are_taken_and_kept()
    {
        await using var s = await Start();
        string dir = MakeContainer("old"), stored = Path.Combine(s.Store!, "old"), weights = Path.Combine("tensors", "weights.bin");
        Assert.True((await Send(dir, "old", s.Client())).Ok);
        File.Delete(ContainerHashes.PathIn(dir));       // a container from before hashes were kept, at both ends
        File.Delete(ContainerHashes.PathIn(stored));
        var outcome = await Update(dir, "old", s.Client());
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Contains("(0.0 MiB of changed blocks sent)", outcome.Message);
        AssertSameFiles(dir, outcome.Stored!.Path);
        Assert.NotNull(ContainerHashes.Load(ContainerHashes.PathIn(dir)).Of("tensors/weights.bin", Path.Combine(dir, weights)));
        Assert.NotNull(ContainerHashes.Load(ContainerHashes.PathIn(outcome.Stored.Path)).Of("tensors/weights.bin", Path.Combine(outcome.Stored.Path, weights)));
    }

    [Fact]
    public async Task A_kept_hash_that_is_wrong_is_taken_again_when_the_server_refuses_the_file()
    {
        await using var s = await Start();
        string dir = MakeContainer("wrong");
        Assert.True((await Send(dir, "first", s.Client())).Ok);
        ChangeUnseen(Path.Combine(dir, "tensors", "weights.bin"), 10);   // the hash kept here is now of other bytes
        var outcome = await Send(dir, "second", s.Client());
        Assert.True(outcome.Ok, outcome.Message);
        AssertSameFiles(dir, outcome.Stored!.Path);
    }

    [Fact]
    public async Task An_update_broken_off_part_way_carries_on()
    {
        await using var s = await Start();
        var client = s.Client();
        int block = ModelStoreRoutes.BaseBlock;
        string dir = MakeContainer("part", bigBytes: 2 * block + 1000), weights = Path.Combine(dir, "tensors", "weights.bin");
        Assert.True((await Send(dir, "part", client)).Ok);
        var bytes = File.ReadAllBytes(weights);
        bytes[5] ^= 0xff;
        bytes[block + 5] ^= 0xff;
        File.WriteAllBytes(weights, bytes);

        // The first changed block arrives, then the connection "drops".
        var files = ContainerTransfer.Files(dir);
        Assert.True((await client.BeginUploadAsync("part", files.Select(f => (f.Path, f.Bytes)), true, update: true)).Ok);
        Assert.True((await client.SeedFileAsync("part", "tensors/weights.bin")).Value!.Seeded);
        Assert.True((await client.PutPieceAsync("part", "tensors/weights.bin", 0, new MemoryStream(bytes, 0, block), block, patch: true)).Ok);

        var outcome = await Update(dir, "part", client);
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Contains($"({block / 1048576.0:0.0} MiB of changed blocks sent)", outcome.Message);   // only the other one
        AssertSameFiles(dir, outcome.Stored!.Path);
    }

    private static async Task<HttpStatusCode> Chat(Server s, string model)
    {
        using var http = new HttpClient { BaseAddress = new Uri(s.Url) };
        using var r = await http.PostAsync("/v1/chat/completions", new StringContent(
            $$"""{"model":"{{model}}","messages":[{"role":"user","content":"hi"}],"max_tokens":2}""", Encoding.UTF8, "application/json"));
        return r.StatusCode;
    }

    private async Task<(Server S, string Copy)> ServeTiny()
    {
        var s = await Start();
        Assert.True((await Send(_f.Lm, "tiny", s.Client())).Ok);
        var put = await s.Client().PutModelAsync("tiny-remote",
            ContainerTransfer.RemoteEntry(null, Path.Combine(s.Store!, "tiny"), load: true));
        Assert.True(put.Ok, put.Error);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "tiny-remote"));
        string copy = Path.Combine(_work.Path, "tiny-" + Guid.NewGuid().ToString("N")[..6]);
        foreach (var f in ContainerTransfer.Files(_f.Lm))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(copy, f.Path))!);
            File.Copy(f.FullPath, Path.Combine(copy, f.Path));
        }
        return (s, copy);
    }

    [Fact]
    public async Task A_served_model_is_updated_and_reloaded_on_the_new_files()
    {
        var (s, copy) = await ServeTiny();
        await using var _ = s;
        File.AppendAllText(Path.Combine(copy, "index.json"), " ");   // a changed container that still loads

        var plain = await Send(copy, "tiny", s.Client(), replace: true);
        Assert.False(plain.Ok);
        Assert.Contains("send it as an update", plain.Message);

        var outcome = await ContainerTransfer.SendAsync(ContainerTransfer.Files(copy), new TransferHashes(), "tiny",
            new TransferTarget("test", s.Client()), false, null, CancellationToken.None, update: true);
        Assert.True(outcome.Ok, outcome.Message);
        Assert.Equal(new[] { "tiny-remote" }, outcome.Stored!.Reloaded);
        Assert.NotNull(outcome.Stored.OutageMs);
        Assert.Equal(File.ReadAllText(Path.Combine(copy, "index.json")), File.ReadAllText(Path.Combine(outcome.Stored.Path, "index.json")));
        Assert.Equal(outcome.Stored.Path, s.Registry.Find("tiny-remote")!.Spec.Path);
        var listed = Assert.Single((await s.Client().GetStoreAsync()).Value!.Containers);
        Assert.Equal(("tiny", outcome.Stored.Path), (listed.Name, listed.Path));
        Assert.False(Directory.Exists(Path.Combine(s.Store!, "tiny")));   // the version it replaced, unloaded and swept
        Assert.Equal(ModelState.Loaded, s.Registry.Find("tiny-remote")!.State);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "tiny-remote"));
    }

    [Fact]
    public async Task An_update_that_does_not_load_puts_the_old_files_back()
    {
        var (s, copy) = await ServeTiny();
        await using var _ = s;
        string before = File.ReadAllText(Path.Combine(s.Store!, "tiny", "index.json"));
        File.WriteAllText(Path.Combine(copy, "index.json"), "{}");   // not a container any longer

        var outcome = await ContainerTransfer.SendAsync(ContainerTransfer.Files(copy), new TransferHashes(), "tiny",
            new TransferTarget("test", s.Client()), false, null, CancellationToken.None, update: true);
        Assert.False(outcome.Ok);
        Assert.Contains("previous files were put back", outcome.Message);
        Assert.Equal(before, File.ReadAllText(Path.Combine(s.Store!, "tiny", "index.json")));
        Assert.Equal(ModelState.Loaded, s.Registry.Find("tiny-remote")!.State);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "tiny-remote"));
    }

    /// <summary>On the GPU: a model the batch scheduler serves keeps serving while new weights of the same shapes
    /// are put in place under it; nothing is reloaded.</summary>
    [Fact]
    public async Task A_served_models_weights_are_swapped_in_place_on_the_gpu()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            return;
        }
        await using var s = await Start();
        string lm = Path.Combine(_work.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        Assert.True((await Send(lm, "eng", s.Client())).Ok);
        var put = await s.Client().PutModelAsync("eng-remote", ContainerTransfer.RemoteEntry(null, Path.Combine(s.Store!, "eng"), load: true));
        Assert.True(put.Ok, put.Error);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng-remote"));
        var host = s.Registry.Find("eng-remote")!.Host!;
        Assert.Null(host.WeightSwapRefusal);

        WeightSwapTests.Perturb(lm);
        var outcome = await ContainerTransfer.SendAsync(ContainerTransfer.Files(lm), new TransferHashes(), "eng",
            new TransferTarget("test", s.Client()), false, null, CancellationToken.None, update: true);
        Assert.True(outcome.Ok, outcome.Message);
        var swapped = Assert.Single(outcome.Stored!.Swapped);
        Assert.Equal("eng-remote", swapped.Model);
        Assert.Empty(outcome.Stored.Reloaded);
        Assert.Same(host, s.Registry.Find("eng-remote")!.Host);   // the same engine, not a reload
        Assert.EndsWith("eng@2", outcome.Stored.Path);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng-remote"));
    }

    [Fact]
    public async Task The_machine_is_reported()
    {
        await using var s = await Start();
        var first = await s.Client().GetSystemAsync();
        Assert.True(first.Ok, first.Error);
        var h = first.Value!;
        Assert.Equal(Environment.MachineName, h.Host);
        Assert.Equal(Environment.ProcessorCount, h.Processors);
        Assert.Equal(Environment.ProcessId, h.ProcessId);
        Assert.True(h.MemoryTotalBytes > 0);
        Assert.Equal(s.Store, h.StorePath);
        await Task.Delay(600);
        var second = await s.Client().GetSystemAsync();
        Assert.NotNull(second.Value!.CpuPercent);   // measured between two calls
        Assert.InRange(second.Value.CpuPercent!.Value, 0, 100);
    }

    [Theory]
    [InlineData("10.0.0.2:8000", "http://10.0.0.2:8000")]
    [InlineData("http://box:8000/v1/", "http://box:8000")]
    [InlineData("https://gpu.lan/amql/v1", "https://gpu.lan/amql")]
    [InlineData("  http://box:8000/  ", "http://box:8000")]
    public void Urls_are_normalised(string text, string expected) =>
        Assert.Equal(expected, RemoteServer.NormalizeUrl(text, out _));

    [Theory]
    [InlineData("")]
    [InlineData("ftp://box/")]
    public void Bad_urls_are_refused(string text)
    {
        Assert.Null(RemoteServer.NormalizeUrl(text, out var problem));
        Assert.NotNull(problem);
    }
}
