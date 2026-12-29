using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Server;
using Amql.Train;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// Training a loaded model in the server's process on the GPU (docs/remote-training.md, "Training the loaded model"),
/// with fixtures/qwen-lm-engine served by the device engine and trained with <c>--device cuda</c>: the result goes
/// into a model stored as BF16 by a swap and comes out again; a LoRA beside it stays; a model whose weights cannot be
/// swapped in the form training leaves them is loaded again only when the request allowed it; and requests to the model go on while the run
/// trains, with the engine recording new passes meanwhile. Skips without a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class ServerInSituTrainingGpuTests : IDisposable
{
    private readonly TempDir _dir = new();
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public ServerInSituTrainingGpuTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    public void Dispose() => _dir.Dispose();

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    /// <summary>fixtures/qwen-lm-engine as a container in the store, with every matrix stored as BF16 when asked (the
    /// fixture stores f32).</summary>
    private string Container(string name, bool bf16)
    {
        string source = Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine");
        if (bf16)
        {
            string copy = Path.Combine(_dir.Path, name + "-checkpoint");
            Directory.CreateDirectory(copy);
            foreach (var file in Directory.EnumerateFiles(source).Where(f => Path.GetFileName(f) != "model.safetensors"))
            {
                File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
            }
            using var st = SafetensorsFile.Open(Path.Combine(source, "model.safetensors"));
            var tensors = st.TensorNames.Order(StringComparer.Ordinal).Select(n =>
            {
                var info = st.GetTensor(n);
                if (info.Shape.Length != 2)
                {
                    return new TensorPayload { Name = n, Dtype = info.Dtype, Shape = info.Shape, Data = st.ReadBytes(info) };
                }
                var values = st.DecodeF32(info);
                var bytes = new byte[values.Length * 2];
                for (int i = 0; i < values.Length; i++)
                {
                    BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), BitPattern.EncodeBf16(values[i]));
                }
                return new TensorPayload { Name = n, Dtype = Dtype.BF16, Shape = info.Shape, Data = bytes };
            }).ToList();
            SafetensorsWriter.Write(Path.Combine(copy, "model.safetensors"), tensors);
            source = copy;
        }
        string container = Path.Combine(_dir.Path, "store", name);
        ModelToContainer.Encode(source, container, "qwen-lm-engine");
        return container;
    }

    private string Data(int rows = 16, int words = 12)
    {
        var rng = new Random(5);
        string[] vocabulary = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "off"];
        return string.Join('\n', Enumerable.Range(0, rows).Select(_ =>
            new JsonObject { ["text"] = string.Join(' ', Enumerable.Range(0, words).Select(_ => vocabulary[rng.Next(vocabulary.Length)])) }.ToJsonString()));
    }

    private static JsonArray Arguments(int steps, params string[] extra) =>
        new([.. new[] { "--steps", steps.ToString(System.Globalization.CultureInfo.InvariantCulture), "--batch", "2", "--seq-len", "32", "--lr", "3e-2",
            "--warmup", "0", "--schedule", "constant", "--device", "cuda", "--seed", "1" }.Concat(extra).Select(o => (JsonNode?)o)]);

    private sealed class Served : IAsyncDisposable
    {
        public required WebApplication App { get; init; }
        public required HttpClient Http { get; init; }
        public required ModelRegistry Registry { get; init; }

        public ModelHost Host => Registry.Find("m")!.Host!;

        public async ValueTask DisposeAsync()
        {
            Http.Dispose();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private async Task<Served> Serve(string container)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 8)
        {
            ModelStore = Path.Combine(_dir.Path, "store"), TrainRuns = Path.Combine(_dir.Path, "runs"),
        });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var http = new HttpClient { BaseAddress = new Uri(url), Timeout = TimeSpan.FromMinutes(5) };
        using var put = await http.PutAsync("/v1/models/m", Body(new JsonObject { ["path"] = container, ["adapters"] = new JsonArray(), ["load"] = true }));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        var served = new Served { App = app, Http = http, Registry = registry };
        Assert.NotNull(served.Host.Generator?.Batch);   // the device engine serves it, under the batch scheduler
        return served;
    }

    private static StringContent Body(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static async Task<(HttpStatusCode Status, JsonObject Body)> Send(Served s, HttpMethod method, string route, JsonObject? body = null)
    {
        using var request = new HttpRequestMessage(method, route) { Content = body is null ? null : Body(body) };
        using var response = await s.Http.SendAsync(request);
        string text = await response.Content.ReadAsStringAsync();
        return (response.StatusCode, text.Length > 0 ? JsonNode.Parse(text)!.AsObject() : new JsonObject());
    }

    private static async Task<JsonObject> Ended(Served s, string run)
    {
        for (int i = 0; i < 1500; i++)
        {
            var (_, info) = await Send(s, HttpMethod.Get, $"/amql/training/runs/{run}");
            if ((string?)info["state"] is "finished" or "failed" or "stopped" or "interrupted" or "paused")
            {
                return info;
            }
            await Task.Delay(100);
        }
        throw new TimeoutException($"run '{run}' did not end");
    }

    private static async Task<(HttpStatusCode Status, string Text)> Chat(Served s, string content, int maxTokens)
    {
        var (status, body) = await Send(s, HttpMethod.Post, "/v1/chat/completions", new JsonObject
        {
            ["model"] = "m", ["max_tokens"] = maxTokens, ["temperature"] = 0,
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = content }),
        });
        return (status, status == HttpStatusCode.OK ? (string)body["choices"]![0]!["message"]!["content"]! : body.ToJsonString());
    }

    /// <summary>What the model answers to a few prompts, greedily, as one string to compare.</summary>
    private static async Task<string> Replies(Served s)
    {
        var all = new List<string>();
        foreach (string prompt in new[] { "the cat", "12+34=", "then ran off and" })
        {
            var (status, text) = await Chat(s, prompt, 12);
            Assert.True(status == HttpStatusCode.OK, text);
            all.Add(text);
        }
        return string.Join("\u241E", all);
    }

    private static async Task<string> Fingerprint(Served s) =>
        (string)JsonNode.Parse(await s.Http.GetStringAsync("/v1/models/m/adapters"))!["fingerprint"]!;

    private async Task<JsonObject> Train(Served s, string run, JsonArray arguments, string? eval = null, bool? reload = null)
    {
        using (var put = await s.Http.PutAsync($"/amql/training/runs/{run}/data/data", new StringContent(Data())))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        if (eval is not null)
        {
            using var put = await s.Http.PutAsync($"/amql/training/runs/{run}/data/eval", new StringContent(eval));
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        }
        var start = new JsonObject { ["over"] = "m", ["arguments"] = arguments };
        if (reload is { } allowed)
        {
            start["reload"] = allowed;
        }
        var (status, started) = await Send(s, HttpMethod.Post, $"/amql/training/runs/{run}", start);
        Assert.True(status == HttpStatusCode.OK, started.ToJsonString());
        var info = await Ended(s, run);
        if ((string?)info["state"] != "finished")
        {
            var (_, output) = await Send(s, HttpMethod.Get, $"/amql/training/runs/{run}/output?from=0");
            Assert.Fail($"run '{run}' ended {info["state"]}: {info["message"]}\n{string.Join('\n', output["lines"]!.AsArray().Select(l => (string?)l))}");
        }
        return info;
    }

    // ── the result goes into a BF16 model's weights on the device ─────────────

    /// <summary>
    /// A model stored as BF16 and served by the device engine is trained in the server: the result is put in place by a
    /// swap (its matrices rounded to BF16, so each device buffer keeps its size), the model answers as one loaded
    /// afresh with the same trained weights does, a second run goes over the first, and taking the trained weights out
    /// gives back the fingerprint and the replies it had. With the embedding frozen too (the first buffer is then not
    /// one of those changed).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Trained_weights_are_swapped_into_a_bf16_model_on_the_gpu_and_taken_out_again(bool freezeEmbedding)
    {
        if (!Gpu())
        {
            return;
        }
        string[] freeze = freezeEmbedding ? ["--freeze", "embedding"] : [];
        await using var s = await Serve(Container("base", bf16: true));
        string before = await Replies(s), print = await Fingerprint(s);
        long weightBytes = s.Host.Generator!.Batch!.Engine.WeightBytes;

        var info = await Train(s, "r1", Arguments(6, freeze));
        var applied = info["applied"]!.AsObject();
        Assert.True((bool)applied["applied"]!, applied.ToJsonString());
        Assert.Contains((string?)applied["mode"], new[] { "patched", "staged", "overwritten" });   // a swap, not a reload
        Assert.Equal(weightBytes, s.Host.Generator!.Batch!.Engine.WeightBytes);                      // every buffer its size
        Assert.NotEqual(print, await Fingerprint(s));
        string after = await Replies(s);
        Assert.NotEqual(before, after);   // six steps at this rate change what this model says

        var (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Equal("r1", (string?)trained["trained"]!["run"]);
        var tensors = trained["trained"]!["tensors"]!.AsArray().Select(t => (string)t!).ToList();
        Assert.NotEmpty(tensors);
        Assert.Equal(!freezeEmbedding, tensors.Contains("target.embedding/weight"));

        // Loaded afresh with the same trained weights (as after an idle unload): the same replies as the swap gave.
        Assert.Equal(HttpStatusCode.OK, (await Send(s, HttpMethod.Post, "/v1/models/m/unload")).Status);
        Assert.Equal(HttpStatusCode.OK, (await Send(s, HttpMethod.Post, "/v1/models/m/load")).Status);
        Assert.Equal(after, await Replies(s));

        // A second run starts from the trained weights and its result replaces them, by a swap again.
        info = await Train(s, "r2", Arguments(3, freeze));
        applied = info["applied"]!.AsObject();
        Assert.True((bool)applied["applied"]!, applied.ToJsonString());
        Assert.NotEqual("reloaded", (string?)applied["mode"]);
        (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Equal("r2", (string?)trained["trained"]!["run"]);

        // Taken out: the container's weights again, bit for bit as they were built before.
        var (status, discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained");
        Assert.True(status == HttpStatusCode.OK, discarded.ToJsonString());
        Assert.NotEqual("reloaded", (string?)discarded["mode"]);
        Assert.Equal(print, await Fingerprint(s));
        Assert.Equal(before, await Replies(s));
        Assert.Equal(weightBytes, s.Host.Generator!.Batch!.Engine.WeightBytes);
    }

    /// <summary>
    /// The trained weights of a BF16 model, saved into its container by a fold and served from its files after the
    /// commit, answer as they did from memory: the fold writes what the device held.
    /// </summary>
    [Fact]
    public async Task Trained_weights_of_a_bf16_model_on_the_gpu_are_saved_as_they_are_served()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Container("base", bf16: true));
        var info = await Train(s, "r1", Arguments(6));
        Assert.True((bool)info["applied"]!["applied"]!, info["applied"]!.ToJsonString());
        string after = await Replies(s);

        var (status, fold) = await Send(s, HttpMethod.Post, "/amql/containers/base/fold", new JsonObject { ["model"] = "m", ["trained"] = true });
        Assert.True(status == HttpStatusCode.Created, fold.ToJsonString());
        (status, var commit) = await Send(s, HttpMethod.Post, "/amql/containers/base/commit",
            new JsonObject { ["update"] = true, ["files"] = fold["files"]!.DeepClone() });
        Assert.True(status == HttpStatusCode.OK || status == HttpStatusCode.Created, commit.ToJsonString());
        var (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Null(trained["trained"]);
        Assert.Equal(after, await Replies(s));
    }

    /// <summary>
    /// A LoRA served beside the training: the run starts from the weights with it, its result is kept without the LoRA's
    /// part, and taking the LoRA out afterwards, then the trained weights, are swaps that end at the container's weights.
    /// </summary>
    [Fact]
    public async Task Trained_weights_go_in_beside_a_lora_on_the_gpu_and_each_comes_out_on_its_own()
    {
        if (!Gpu())
        {
            return;
        }
        string container = Container("base", bf16: true);
        List<(string, string, long, long)> targets;
        using (var c = Vindex3Container.Open(container))
        using (var store = c.CreateOperandStore())
        {
            targets = AdapterHotSwapTests.Targets(Planner.Plan(c, c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string lora = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "facts"), targets, 1.0, 5);
        await using var s = await Serve(container);
        string before = await Replies(s), print = await Fingerprint(s);
        var (status, added) = await Send(s, HttpMethod.Put, "/v1/models/m/adapters/facts", new JsonObject { ["path"] = lora, ["kind"] = "lora" });
        Assert.True(status == HttpStatusCode.Created, added.ToJsonString());
        string withLora = await Replies(s), printWithLora = await Fingerprint(s);

        var info = await Train(s, "r1", Arguments(6));
        var applied = info["applied"]!.AsObject();
        Assert.True((bool)applied["applied"]!, applied.ToJsonString());
        Assert.NotEqual("reloaded", (string?)applied["mode"]);
        string both = await Replies(s);
        Assert.NotEqual(withLora, both);

        // The trained weights out, the LoRA still in: what it served before the run.
        (status, var discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained");
        Assert.True(status == HttpStatusCode.OK, discarded.ToJsonString());
        Assert.Equal(printWithLora, await Fingerprint(s));
        Assert.Equal(withLora, await Replies(s));

        // Trained again, then the LoRA out first: the trained weights stay, and go out after it.
        info = await Train(s, "r2", Arguments(6));
        Assert.True((bool)info["applied"]!["applied"]!, info["applied"]!.ToJsonString());
        Assert.Equal(both, await Replies(s));   // the same data, seed and start: the same weights
        (status, var removed) = await Send(s, HttpMethod.Delete, "/v1/models/m/adapters/facts");
        Assert.True(status == HttpStatusCode.OK, removed.ToJsonString());
        var (_, trained) = await Send(s, HttpMethod.Get, "/amql/models/m/trained");
        Assert.Equal("r2", (string?)trained["trained"]?["run"]);
        (status, discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained");
        Assert.True(status == HttpStatusCode.OK, discarded.ToJsonString());
        Assert.Equal(print, await Fingerprint(s));
        Assert.Equal(before, await Replies(s));
    }

    private string Nvfp4Container()
    {
        string container = Path.Combine(_dir.Path, "store", "base");
        QuantiseContainer.Transform(Container("wide", bf16: true), container, new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        return container;
    }

    /// <summary>
    /// A model with matrices stored in a form the device cannot keep once they are changed (NVFP4 here: a trained
    /// matrix is no longer its 4-bit codes and block scales, and is held wide): the swap is not possible. Loading
    /// the model again is an outage and takes more device memory, so it is not done unless the request asked for it:
    /// the run finishes with its patch kept, says why it was not applied, and the model serves what it served.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]   // no room to build the new weights beside the old: they are not built over them either
    public async Task Trained_weights_that_change_the_device_layout_are_not_applied_unless_a_reload_was_asked_for(bool stageBeside)
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Nvfp4Container());
        var host = s.Host;
        host.Generator!.Batch!.StageBeside = stageBeside;
        string before = await Replies(s), print = await Fingerprint(s);

        var info = await Train(s, "r1", Arguments(6));
        var applied = info["applied"]!.AsObject();
        Assert.False((bool)applied["applied"]!, applied.ToJsonString());
        Assert.Equal("reload_needed", (string?)applied["code"]);
        Assert.Contains("\"reload\": true", (string?)applied["reason"]);
        Assert.True(((string?)applied["reason"])?.Contains("FP4", StringComparison.OrdinalIgnoreCase) == true, applied.ToJsonString());   // the stored form that widens
        Assert.Same(host, s.Host);                       // not loaded again
        Assert.Null(host.TrainedRun);
        Assert.Equal(print, await Fingerprint(s));
        Assert.Equal(before, await Replies(s));          // and its weights are whole: the old ones
        Assert.True((int)applied["tensors"]! > 0, applied.ToJsonString());   // the run has its patch
    }

    /// <summary>
    /// The same with <c>"reload": true</c>: the model is loaded again with the trained weights. Taking them out needs
    /// the same leave (<c>?reload=true</c>), and without it is refused with the model serving them still.
    /// </summary>
    [Fact]
    public async Task Trained_weights_that_change_the_device_layout_go_in_by_a_reload_that_was_asked_for()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Nvfp4Container());
        string before = await Replies(s), print = await Fingerprint(s);
        var first = s.Host;

        var info = await Train(s, "r1", Arguments(6), reload: true);
        var applied = info["applied"]!.AsObject();
        Assert.True((bool)applied["applied"]!, applied.ToJsonString());
        Assert.Equal("reloaded", (string?)applied["mode"]);
        Assert.True(((string?)applied["not_swapped"])?.Contains("device buffers", StringComparison.Ordinal) == true, applied.ToJsonString());   // the layout that differed
        Assert.NotSame(first, s.Host);
        string trainedPrint = await Fingerprint(s), trained = await Replies(s);
        Assert.NotEqual(print, trainedPrint);
        Assert.NotEqual(before, trained);

        var second = s.Host;
        var (status, discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained");
        Assert.True(status == HttpStatusCode.Conflict, discarded.ToJsonString());
        Assert.Equal("reload_needed", (string?)discarded["error"]!["code"]);
        Assert.Contains("?reload=true", (string?)discarded["error"]!["message"]);
        Assert.Same(second, s.Host);
        Assert.Equal(trainedPrint, await Fingerprint(s));
        Assert.Equal(trained, await Replies(s));

        (status, discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained?reload=true");
        Assert.True(status == HttpStatusCode.OK, discarded.ToJsonString());
        Assert.Equal("reloaded", (string?)discarded["mode"]);
        Assert.Equal(print, await Fingerprint(s));
        Assert.Equal(before, await Replies(s));
    }

    /// <summary>
    /// A reload that was asked for is still refused when the model would not fit afterwards (its changed matrices
    /// are held wide): here the server's limit on device memory is what it holds now.
    /// </summary>
    [Fact]
    public async Task A_reload_that_would_not_fit_is_refused_and_the_model_serves_on()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Nvfp4Container());
        var host = s.Host;
        string before = await Replies(s), print = await Fingerprint(s);
        // A run's result, made by hand (a run itself would not start under the limit below): one matrix changed.
        using var cancel = new CancellationTokenSource();
        using var claim = host.BeginInSitu("hand", cancel);
        var start = host.InSituSource();
        var operand = host.Generator!.Plan.Layers.Select(l => l.Ffn?.Dense?.Down).OfType<OperandRef>().First();
        long[] shape = start.Store.TensorInfo(operand.ObjectId, operand.TensorName).Shape;
        var delta = new float[shape[0] * shape[1]];
        Array.Fill(delta, 0.01f);
        var trained = WeightPatch.FromEntries([new WeightPatchEntry(operand.ObjectId, operand.TensorName, shape, delta)]);

        long? cap = ComputeBudget.GpuMemoryBytes;
        ComputeBudget.GpuMemoryBytes = host.Generator.Batch!.Engine.WeightBytes + 1024;
        try
        {
            var refused = Assert.Throws<ApiException>(() => host.ApplyTrained("hand", trained, start, allowReload: true));
            Assert.True(refused.Status == 409 && refused.Code == "reload_would_not_fit" && refused.Message.Contains("limit", StringComparison.Ordinal), refused.Message);
            refused = Assert.Throws<ApiException>(() => host.ApplyTrained("hand", trained, start));
            Assert.True(refused.Code == "reload_needed", refused.Message);
        }
        finally
        {
            ComputeBudget.GpuMemoryBytes = cap;
        }
        Assert.Null(host.TrainedRun);
        Assert.Equal(print, await Fingerprint(s));
        Assert.Equal(before, await Replies(s));
        // Without the limit the same request is allowed its reload (not carried out here).
        var change = host.ApplyTrained("hand", trained, start, allowReload: true);
        Assert.True(change.Reload && !change.Restored && change.Next is not null);
    }

    /// <summary>
    /// With no room to build new weights beside the old, weights that keep their form (BF16) are still built over the
    /// old ones, as before.
    /// </summary>
    [Fact]
    public async Task Trained_weights_that_keep_their_form_are_built_over_the_old_ones_when_there_is_no_room_beside()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Container("base", bf16: true));
        var host = s.Host;
        host.Generator!.Batch!.StageBeside = false;
        string before = await Replies(s), print = await Fingerprint(s);
        var info = await Train(s, "r1", Arguments(6, "--freeze", "embedding"));   // a matrix patch alone could go in as a patch; this cannot
        var applied = info["applied"]!.AsObject();
        Assert.True((bool)applied["applied"]!, applied.ToJsonString());
        Assert.Same(host, s.Host);
        Assert.NotEqual(before, await Replies(s));
        var (status, discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained");
        Assert.True(status == HttpStatusCode.OK, discarded.ToJsonString());
        Assert.Same(host, s.Host);
        Assert.Equal(print, await Fingerprint(s));
        Assert.Equal(before, await Replies(s));
    }

    // ── a reply under way when the weights change ─────────────────────────────

    /// <summary>
    /// An open lease pins the old generation through publication. Its readers
    /// finish while new requests can immediately use the restored base.
    /// </summary>
    [Fact]
    public async Task A_reply_under_way_when_the_weights_change_is_not_kept_for_the_next_request()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Container("base", bf16: true));
        const string prompt = "the cat";
        var (_, before) = await Chat(s, prompt, 12);
        int underWay = 0, differed = 0;
        for (int round = 0; round < 6; round++)
        {
            var info = await Train(s, "r" + round, Arguments(12, "--train-only", @"_stack/3\."));
            Assert.True((bool)info["applied"]!["applied"]!, info["applied"]!.ToJsonString());
            await Task.Delay(1200);   // idle: what the old weights left has gone
            differed += (await Chat(s, "12+34=", 12)).Text is var _ && (await Chat(s, prompt, 12)).Text != before ? 1 : 0;
            await Task.Delay(1200);   // and what those two left

            var model = s.Registry.Find("m")!;
            using var lease = await s.Registry.AcquireAsync(model, CancellationToken.None);
            string original = lease.Host.Fingerprint;
            // Several long replies to the prompt, streamed; the trained weights are taken out while they are written.
            var replies = Enumerable.Range(0, 4).Select(async _ =>
            {
                using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
                {
                    Content = Body(new JsonObject
                    {
                        ["model"] = "m", ["max_tokens"] = 400, ["temperature"] = 0, ["stream"] = true,
                        ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = prompt }),
                    }),
                };
                using var reply = await s.Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
                Assert.Equal(HttpStatusCode.OK, reply.StatusCode);
                using var reader = new StreamReader(await reply.Content.ReadAsStreamAsync());
                string rest = await reader.ReadToEndAsync();
                Assert.Contains("[DONE]", rest);
            }).ToList();
            await Task.Delay(3);
            Assert.Same(lease.Host, s.Host);
            var (status, discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained").WaitAsync(TimeSpan.FromSeconds(10));
            Assert.True(status == HttpStatusCode.OK, discarded.ToJsonString());
            Assert.Equal("generation", (string?)discarded["mode"]);
            Assert.NotSame(lease.Host, s.Host);
            Assert.Equal(original, lease.Host.Fingerprint);
            Assert.NotEqual(original, s.Host.Fingerprint);
            Assert.True(s.Host.Generator!.Batch!.Engine.SharesLiveWeights);
            await Task.WhenAll(replies);
            var (_, after) = await Chat(s, prompt, 12);
            Assert.Equal(before, after);
            lease.Dispose();
            Assert.False(s.Host.Generator.Batch.Engine.SharesLiveWeights);
            underWay++;
        }
        Assert.True(differed > 0, "training never changed the reply: the test showed nothing");
        Assert.True(underWay > 0, "no reply was under way when the weights changed: the test showed nothing");
    }

    /// <summary>A limit of the request's, the default where it uploads a corpus and names none (NaN here), and no
    /// check where it says null (negative infinity here).</summary>
    [Theory]
    [InlineData(0.0)]
    [InlineData(100.0)]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public async Task Retention_checks_the_selected_weights_and_rollback_restores_the_base(double limit)
    {
        if (!Gpu()) return;
        await using var s = await Serve(Container("base", bf16: true));
        string original = s.Host.Fingerprint;
        const string url = "/amql/training/runs/retention";
        using var train = await s.Http.PutAsync(url + "/data/data", new StringContent(Data()));
        train.EnsureSuccessStatusCode();
        using var validation = await s.Http.PutAsync(url + "/data/validate?ext=txt",
            new StringContent(string.Join('\n', Enumerable.Repeat("9753168420975316842097531684209753168420", 12))));
        validation.EnsureSuccessStatusCode();
        var request = new JsonObject { ["over"] = "m", ["arguments"] = Arguments(40) };
        bool unchecked_ = double.IsNegativeInfinity(limit);
        if (unchecked_) request["max_validation_loss_increase"] = null;
        else if (double.IsNaN(limit)) limit = TrainingRoutes.DefaultMaxValidationLossIncrease;
        else request["max_validation_loss_increase"] = limit;
        var (status, response) = await Send(s, HttpMethod.Post, url, request);
        Assert.True(status == HttpStatusCode.OK, response.ToJsonString());
        var info = await Ended(s, "retention");
        if (unchecked_)
        {
            Assert.True((bool)info["applied"]!["applied"]!, info.ToJsonString());
            Assert.Null(info["applied"]!["max_validation_loss_increase"]);
            Assert.Null(info["applied"]!["worst_validation_loss_increase"]);
            Assert.NotEqual(original, s.Host.Fingerprint);
            return;
        }
        Assert.True(info["applied"]?["worst_validation_loss_increase"] is not null, info.ToJsonString());
        var record = info["applied"]!;
        Assert.Equal(limit, (double)record["max_validation_loss_increase"]!);
        double increase = (double)record["worst_validation_loss_increase"]!;
        _output.WriteLine(record.ToJsonString());
        Assert.True(increase > 0, "The unrelated validation corpus did not regress.");
        Assert.Equal(increase <= limit, (bool)record["applied"]!);
        if (increase <= limit)
        {
            Assert.NotEqual(original, s.Host.Fingerprint);
            var (code, result) = await Send(s, HttpMethod.Post, "/amql/models/m/trained/rollback");
            Assert.True(code == HttpStatusCode.OK, result.ToJsonString());
        }
        Assert.Equal(original, s.Host.Fingerprint);
    }

    // ── frozen lower layers ───────────────────────────────────────────────────

    /// <summary>
    /// A run that trains the top layer alone reads the layers below without a tape and keeps their output per batch
    /// (on by default for a run over a loaded model; <c>AMQL_FROZEN_CACHE_MB=0</c> turns it off). The same run with
    /// it off and on trains the same weights: the two patches are compared, and the replies of the model with each.
    /// (<see cref="TrainFrozenReuseTests"/> compares single steps across architectures.)
    /// </summary>
    [Fact]
    public async Task A_run_over_frozen_lower_layers_trains_the_same_with_and_without_their_reuse()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Container("base", bf16: true));
        string before = await Replies(s);
        string? env = Environment.GetEnvironmentVariable("AMQL_FROZEN_CACHE_MB");
        var patches = new List<WeightPatch>();
        var replies = new List<string>();
        var frozen = new List<string?>();
        try
        {
            foreach (string? setting in new[] { "0", null })
            {
                Environment.SetEnvironmentVariable("AMQL_FROZEN_CACHE_MB", setting);
                string run = setting is null ? "reuse" : "plain";
                // 16 rows in batches of 2: 24 steps go over the data three times, and the eval rows are read 4 times.
                var info = await Train(s, run, Arguments(24, "--train-only", @"_stack/3\.", "--eval-every", "6", "--save-every", "1000"), eval: Data(rows: 4, words: 10));
                Assert.True((bool)info["applied"]!["applied"]!, info["applied"]!.ToJsonString());
                replies.Add(await Replies(s));
                patches.Add(WeightPatch.Load(Path.Combine(_dir.Path, "runs", run, "patch.safetensors")));
                var (_, output) = await Send(s, HttpMethod.Get, $"/amql/training/runs/{run}/output?from=0");
                frozen.Add(output["lines"]!.AsArray().Select(l => (string?)l).FirstOrDefault(l => l?.StartsWith("frozen:", StringComparison.Ordinal) == true && l.Contains("lower layers", StringComparison.Ordinal)));
                var (status, discarded) = await Send(s, HttpMethod.Delete, "/amql/models/m/trained");
                Assert.True(status == HttpStatusCode.OK, discarded.ToJsonString());
                Assert.Equal(before, await Replies(s));
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("AMQL_FROZEN_CACHE_MB", env);
        }
        Assert.Null(frozen[0]);                                             // off: no layer read that way
        Assert.StartsWith("frozen:    3 lower layers, ", frozen[1]);        // on: the three layers below the trained one
        long hits = long.Parse(frozen[1]!.Split(' ', StringSplitOptions.RemoveEmptyEntries)[4], System.Globalization.CultureInfo.InvariantCulture);
        Assert.True(hits > 0, frozen[1]);                                   // and batches were found kept
        Assert.NotEqual(before, replies[0]);                                // the run trained something
        var plain = patches[0].Entries.ToDictionary(e => e.Key);
        Assert.Equal(plain.Keys.Order(), patches[1].Entries.Select(e => e.Key).Order());
        Assert.All(plain.Keys, k => Assert.Contains("_stack/3.", k));
        double worst = 0, largest = 0;
        foreach (var entry in patches[1].Entries)
        {
            float[] a = plain[entry.Key].Delta, b = entry.Delta;
            Assert.Equal(a.Length, b.Length);
            for (int i = 0; i < a.Length; i++)
            {
                largest = Math.Max(largest, Math.Abs(a[i]));
                worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            }
        }
        Assert.True(largest > 0);
        // Equal value for value: two runs without the reuse are, and a sequence is reused only where it was read
        // (TrainableModel.Frozen.cs). A limit above 0 let 3.6e-7 through from rows reused at another place.
        Assert.True(worst == 0, $"the trained change differs by {worst:G4} with the reuse, where the largest change is {largest:G4} ({frozen[1]})");
        Assert.Equal(replies[0], replies[1]);
        _output.WriteLine($"{frozen[1]}; worst difference in the trained change {worst:G4} of a largest {largest:G4}");
    }

    // ── an unload under a run that does not pause ─────────────────────────────

    /// <summary>
    /// A model unloaded under a run that does not pause in time: the unload returns, but the engine stays, since the
    /// run reads its weight buffers (the frozen rows it borrowed), and is freed when the run lets go of the model.
    /// It used to be freed after the wait, under the run.
    /// </summary>
    [Fact]
    public async Task An_unload_leaves_the_engine_to_a_run_that_has_not_paused_and_frees_it_when_the_run_ends()
    {
        if (!Gpu())
        {
            return;
        }
        var s = await Serve(Container("base", bf16: true));
        var patience = ModelHost.InSituPatience;
        ModelHost.InSituPatience = TimeSpan.FromMilliseconds(300);
        try
        {
            var host = s.Host;
            var batch = host.Generator!.Batch!;
            var engine = batch.Engine;
            using var cancel = new CancellationTokenSource();
            var claim = host.BeginInSitu("slow", cancel);   // a run that does not look at its stop token
            var start = host.InSituSource();
            // It borrows the frozen matrices it can, as a run on the device does.
            int loans = 0;
            foreach (var operand in host.Generator.Plan.Layers.Select(l => l.Ffn?.Dense?.Down).OfType<OperandRef>())
            {
                long[] shape = start.Store.TensorInfo(operand.ObjectId, operand.TensorName).Shape;
                loans += start.Borrow!(operand, (int)shape[0], (int)shape[1], false, null) is { } lent && lent.Data != IntPtr.Zero ? 1 : 0;
            }
            Assert.True(loans > 0, "the run borrowed nothing: the test showed nothing");
            Assert.True(batch.FrozenBorrowed);

            var unload = Task.Run(host.Dispose);
            Assert.True(await Task.WhenAny(unload, Task.Delay(TimeSpan.FromSeconds(20))) == unload, "the unload did not return");
            await unload;
            Assert.True(cancel.IsCancellationRequested);   // the run was asked to pause
            Assert.True(host.Disposed);
            Assert.Null(engine.WeightRefreshRefusal);      // the engine is not disposed: its buffers are the run's to read still

            claim.Dispose();                               // the run ends
            Assert.Equal("the engine is disposed", engine.WeightRefreshRefusal);
        }
        finally
        {
            ModelHost.InSituPatience = patience;
            await s.DisposeAsync();
        }
    }

    // ── serving goes on while the trainer runs ────────────────────────────────

    /// <summary>Requests of varied lengths to the model, several at once, until <paramref name="stop"/>: how many
    /// were answered and what the others said.</summary>
    private static async Task<(int Ok, List<string> Failed)> Traffic(Served s, int clients, CancellationToken stop)
    {
        int ok = 0;
        var failed = new List<string>();
        await Task.WhenAll(Enumerable.Range(0, clients).Select(async client =>
        {
            for (int i = 0; !stop.IsCancellationRequested; i++)
            {
                // Lengths that keep changing: each new shape of batch is a pass the engine records.
                string prompt = string.Join(' ', Enumerable.Repeat("the cat sat", 1 + (i * 7 + client * 3) % 9));
                try
                {
                    var (status, text) = await Chat(s, prompt, 2 + (i * 5 + client) % 11);
                    if (status == HttpStatusCode.OK)
                    {
                        Interlocked.Increment(ref ok);
                    }
                    else
                    {
                        lock (failed)
                        {
                            failed.Add($"{(int)status}: {text}");
                        }
                    }
                }
                catch (Exception e) when (e is HttpRequestException or TaskCanceledException)
                {
                    lock (failed)
                    {
                        failed.Add(e.Message);
                    }
                }
            }
        }));
        return (ok, failed);
    }

    /// <summary>
    /// The trainer's wait for its own work (<c>amqt_sync</c>, at the end of every step and before it frees memory)
    /// beside an engine that keeps recording passes: neither fails. A device-wide wait there is refused by CUDA while
    /// a stream is being captured (status 900 for the trainer) and makes the capture invalid (901: the request fails).
    /// </summary>
    [Fact]
    public async Task The_trainers_wait_leaves_the_engines_captures_alone()
    {
        if (!Gpu())
        {
            return;
        }
        var backend = CudaBackend.TryCreate(out string? why);
        Assert.True(backend is not null, why);
        await using var s = await Serve(Container("base", bf16: true));
        long captures = GpuEngine.CapturesBegun;
        using var stop = new CancellationTokenSource();
        var traffic = Traffic(s, 3, stop.Token);
        int waits = 0;
        var trainerFailures = new List<string>();
        var trainer = Task.Run(() =>
        {
            // What a training step does to the device between waits, in small: memory taken, kernels and copies on
            // the trainer's stream, the wait, memory handed back.
            var values = new float[256 * 256];
            while (!stop.IsCancellationRequested)
            {
                try
                {
                    var x = backend!.Zeros(256, 256);
                    var y = backend.Alloc(256, 256);
                    backend.Upload(y, values);
                    backend.Axpby(1f, x, 0.5f, y);
                    backend.Synchronize();
                    backend.Download(y, values);
                    backend.Release(x);
                    backend.Release(y);
                    if (++waits % 64 == 0)
                    {
                        backend.Trim();   // frees every kept block, after a wait
                    }
                }
                catch (InvalidOperationException e)
                {
                    lock (trainerFailures)
                    {
                        trainerFailures.Add(e.Message);
                    }
                }
            }
        });
        await Task.Delay(TimeSpan.FromSeconds(6));
        stop.Cancel();
        var (ok, failed) = await traffic;
        await trainer;
        backend!.Trim();
        long recorded = GpuEngine.CapturesBegun - captures;
        Assert.True(failed.Count == 0, $"{failed.Count} of {ok + failed.Count} requests failed beside {waits} trainer waits: {string.Join(" | ", failed.Take(3))}");
        Assert.True(trainerFailures.Count == 0, $"{trainerFailures.Count} of {waits} trainer waits failed: {string.Join(" | ", trainerFailures.Take(3))}");
        // The test is of captures and waits that overlap: it must have had plenty of both.
        Assert.True(recorded >= 50 && waits >= 200 && ok >= 50, $"too little happened to tell: {recorded} captures, {waits} waits, {ok} requests");
    }

    /// <summary>
    /// A wait for the whole device (what frees a cached weight copy under memory pressure) beside an engine that keeps
    /// recording passes: it waits for the capture under way to end and holds the next off, so neither fails.
    /// </summary>
    [Fact]
    public async Task A_device_wide_wait_takes_turns_with_the_engines_captures()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Container("base", bf16: true));
        long captures = GpuEngine.CapturesBegun;
        using var stop = new CancellationTokenSource();
        var traffic = Traffic(s, 3, stop.Token);
        int waits = 0;
        var waitFailures = new List<string>();
        var waiter = Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                try
                {
                    GpuEngine.WaitForDevice();
                    waits++;
                }
                catch (InvalidOperationException e)
                {
                    lock (waitFailures)
                    {
                        waitFailures.Add(e.Message);
                    }
                }
            }
        });
        await Task.Delay(TimeSpan.FromSeconds(6));
        stop.Cancel();
        var (ok, failed) = await traffic;
        await waiter;
        long recorded = GpuEngine.CapturesBegun - captures;
        Assert.True(failed.Count == 0, $"{failed.Count} of {ok + failed.Count} requests failed beside {waits} device-wide waits: {string.Join(" | ", failed.Take(3))}");
        Assert.True(waitFailures.Count == 0, $"{waitFailures.Count} device-wide waits failed: {string.Join(" | ", waitFailures.Take(3))}");
        Assert.True(recorded >= 50 && waits >= 200 && ok >= 50, $"too little happened to tell: {recorded} captures, {waits} waits, {ok} requests");
    }

    /// <summary>
    /// A second model loaded and unloaded over and over beside one that keeps recording passes: no request to the
    /// first fails. Destroying an engine's cuBLAS handle waits for the whole device, as do some other library calls
    /// made at a load, and that wait took a capture under way on any other engine with it (901).
    /// </summary>
    [Fact]
    public async Task Loading_and_unloading_a_second_model_leaves_the_firsts_captures_alone()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Container("base", bf16: true));
        string other = Container("other", bf16: true);
        long captures = GpuEngine.CapturesBegun;
        using var stop = new CancellationTokenSource();
        var traffic = Traffic(s, 3, stop.Token);
        int loads = 0;
        var until = DateTime.UtcNow.AddSeconds(6);
        while (DateTime.UtcNow < until)
        {
            await using var second = await Serve(other);
            Assert.Equal(HttpStatusCode.OK, (await Chat(second, "the cat", 2)).Status);
            loads++;
        }
        stop.Cancel();
        var (ok, failed) = await traffic;
        long recorded = GpuEngine.CapturesBegun - captures;
        Assert.True(failed.Count == 0, $"{failed.Count} of {ok + failed.Count} requests failed beside {loads} loads and unloads of a second model: {string.Join(" | ", failed.Take(3))}");
        Assert.True(recorded >= 50 && loads >= 5 && ok >= 50, $"too little happened to tell: {recorded} captures, {loads} loads, {ok} requests");
    }

    /// <summary>
    /// A run over the loaded model with requests to that model throughout, several at once and of varied lengths: no
    /// request fails, the run finishes and its result is swapped in, with the engine recording passes all the while.
    /// </summary>
    [Fact]
    public async Task Requests_to_the_model_go_on_while_it_is_trained_on_the_gpu()
    {
        if (!Gpu())
        {
            return;
        }
        await using var s = await Serve(Container("base", bf16: true));
        long captures = GpuEngine.CapturesBegun;
        using var stop = new CancellationTokenSource();
        var traffic = Traffic(s, 3, stop.Token);
        JsonObject info;
        // By default the run would wait for the requests, which never stop here: ungoverned, it trains beside them
        // throughout, which is what this asks of the engine and the trainer.
        TrainingRoutes.Ungoverned = true;
        try
        {
            // An eval row longer than every training row, evaluated as the run goes.
            info = await Train(s, "busy", Arguments(400, "--eval-every", "50", "--save-every", "1000"), eval: Data(rows: 2, words: 20));
        }
        finally
        {
            TrainingRoutes.Ungoverned = false;
            stop.Cancel();
        }
        var (ok, failed) = await traffic;
        long recorded = GpuEngine.CapturesBegun - captures;
        Assert.True(failed.Count == 0, $"{failed.Count} of {ok + failed.Count} requests failed while the run trained: {string.Join(" | ", failed.Take(3))}");
        var applied = info["applied"]!.AsObject();
        Assert.True((bool)applied["applied"]!, applied.ToJsonString());
        Assert.NotEqual("reloaded", (string?)applied["mode"]);
        Assert.True(recorded >= 20 && ok >= 20, $"too little happened to tell: {recorded} captures and {ok} requests while the run trained");
        Assert.Equal(HttpStatusCode.OK, (await Chat(s, "the cat", 4)).Status);
    }
}
