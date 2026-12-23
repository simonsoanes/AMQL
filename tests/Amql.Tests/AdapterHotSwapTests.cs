using System.IO.Compression;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Server;
using Amql.Vindex3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace Amql.Tests;

/// <summary>
/// Adapters added and removed while a model serves (docs/server.md, "Adapters at run time"): the live Entail set
/// and its counting, a LoRA's update and the patch of several, LoRAs in a model's settings, a LoRA put into and
/// taken out of a serving engine's weights (exactly the stored weights again), and the routes end to end. The
/// engine and route tests run on the GPU with the engine fixture and are skipped without one; the rest run anywhere.
/// </summary>
public sealed class AdapterHotSwapTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private static bool Gpu()
    {
        CudaShim.Reset();
        return CudaShim.Enabled;
    }

    // ── the live Entail set ───────────────────────────────────────────

    private sealed class Counted : IEntailAdapter
    {
        public int Disposed;
        public EntailAdapterManifest Manifest => throw new NotSupportedException();
        public IEntailAdapter Sibling() => throw new NotSupportedException();
        public void Reset() { }
        public EntailVerdict Prefill(int[] partnerTokens) => throw new NotSupportedException();
        public EntailVerdict Step(int partnerToken) => throw new NotSupportedException();
        public void Dispose() => Disposed++;
    }

    [Fact]
    public void A_removed_adapter_is_freed_only_when_the_last_reply_running_it_ends()
    {
        var a = new Counted();
        var b = new Counted();
        var live = new LiveAdapters([new SharedAdapter("a", "/a", a)]);
        var reply = live.Take();                       // a reply admitted with {a}
        Assert.False(live.Put(new SharedAdapter("b", "/b", b)));
        Assert.Equal(new[] { "a", "b" }, live.Current.Select(x => x.Name));
        Assert.True(live.Remove("a"));
        Assert.Equal(new[] { "b" }, live.Current.Select(x => x.Name));
        Assert.Equal(0, a.Disposed);                   // the reply still runs it
        Assert.Single(reply);
        var fork = LiveAdapters.Again(reply);          // a vote's answer runs the reply's set, not the new one
        LiveAdapters.Release(reply);
        Assert.Equal(0, a.Disposed);
        LiveAdapters.Release(fork);
        Assert.Equal(1, a.Disposed);
        Assert.False(live.Remove("a"));
        live.Clear();
        Assert.Equal(1, b.Disposed);
    }

    [Fact]
    public void An_adapter_put_under_a_name_in_the_set_replaces_it()
    {
        var old = new Counted();
        var live = new LiveAdapters([new SharedAdapter("x", "/x@1", old), new SharedAdapter("y", "/y", new Counted())]);
        Assert.True(live.Put(new SharedAdapter("x", "/x@2", new Counted())));
        Assert.Equal(new[] { "/x@2", "/y" }, live.Current.Select(x => x.Dir));   // its place in the order kept
        Assert.Equal(1, old.Disposed);
    }

    [Theory]
    [InlineData("/store/.adapters/m/facts@20261209101500123", "facts")]
    [InlineData("/models/stop-circling", "stop-circling")]
    [InlineData("/models/stop-circling/", "stop-circling")]
    public void An_adapter_is_named_by_its_folder_without_an_uploads_version(string dir, string name) =>
        Assert.Equal(name, TextGenerator.LiveAdapterName(dir));

    // ── LoRA ──────────────────────────────────────────────────────────

    /// <summary>An amql-lora-v1 folder updating <paramref name="targets"/> (object, tensor, rows, cols) at rank 2.</summary>
    internal static string WriteLora(string dir, IReadOnlyList<(string ObjectId, string Tensor, long Rows, long Cols)> targets, double scale, int seed)
    {
        Directory.CreateDirectory(dir);
        var random = new Random(seed);
        const int rank = 2;
        var tensors = new List<TensorPayload>();
        var listed = new JsonArray();
        for (int i = 0; i < targets.Count; i++)
        {
            var (objectId, tensor, rows, cols) = targets[i];
            float[] Values(long n) => Enumerable.Range(0, (int)n).Select(_ => (float)(random.NextDouble() - 0.5) * 0.2f).ToArray();
            tensors.Add(new TensorPayload { Name = $"lora_A.{i}", Dtype = Dtype.F32, Shape = [rank, cols], Data = Bytes(Values(rank * cols)) });
            tensors.Add(new TensorPayload { Name = $"lora_B.{i}", Dtype = Dtype.F32, Shape = [rows, rank], Data = Bytes(Values(rows * rank)) });
            listed.Add(new JsonObject
            {
                ["object_id"] = objectId,
                ["tensor_name"] = tensor,
                ["shape"] = new JsonArray(rows, cols),
                ["rank"] = rank,
                ["scale"] = scale,
                ["lora_a"] = $"lora_A.{i}",
                ["lora_b"] = $"lora_B.{i}",
            });
        }
        SafetensorsWriter.Write(Path.Combine(dir, LoraAdapter.TensorsFile), tensors, new Dictionary<string, string> { ["format"] = "amql-lora-v1" });
        File.WriteAllText(Path.Combine(dir, LoraAdapter.ConfigFile), new JsonObject { ["format"] = "amql-lora-v1", ["targets"] = listed }.ToJsonString());
        return dir;
    }

    private static byte[] Bytes(float[] values)
    {
        var bytes = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    [Fact]
    public void Loras_compose_into_the_sum_of_their_weighted_updates()
    {
        string one = WriteLora(Path.Combine(_dir.Path, "one"), [("o", "w", 3, 4), ("o", "v", 2, 2)], 0.5, 1);
        string two = WriteLora(Path.Combine(_dir.Path, "two"), [("o", "w", 3, 4)], 2.0, 2);
        var a = LoraAdapter.Load(one);
        var b = LoraAdapter.Load(two);
        Assert.Equal("one", a.Name);
        var patch = LoraAdapter.Compose([(a, 1.0), (b, -0.25)])!;
        Assert.True(patch.TryGet("o", "w", out var w));
        Assert.Equal(new long[] { 3, 4 }, w.Shape);
        static double Update(LoraTargetWeights t, int r, int c) =>
            t.Scale * Enumerable.Range(0, t.Rank).Sum(k => (double)t.B[r * t.Rank + k] * t.A[k * t.Cols + c]);
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 4; c++)
            {
                double expected = Update(a.Targets[0], r, c) - 0.25 * Update(b.Targets[0], r, c);
                Assert.Equal(expected, w.Delta[r * 4 + c], 5);
            }
        }
        Assert.True(patch.TryGet("o", "v", out _));
        Assert.Null(LoraAdapter.Compose([]));
    }

    [Fact]
    public void A_lora_whose_shapes_are_not_the_models_is_refused()
    {
        string bad = WriteLora(Path.Combine(_dir.Path, "bad"), [("o", "w", 3, 4)], 1, 1);
        File.WriteAllText(Path.Combine(bad, LoraAdapter.ConfigFile),
            File.ReadAllText(Path.Combine(bad, LoraAdapter.ConfigFile)).Replace("\"rank\":2", "\"rank\":3"));
        Assert.Throws<InvalidDataException>(() => LoraAdapter.Load(bad));
    }

    [Fact]
    public void Loras_and_an_exact_adapter_list_go_through_a_models_settings()
    {
        var spec = new ConfiguredModel("m", "/models/m", ["/a/facts"], new ModelDefaults())
        {
            Loras = [new LoraSpec("/l/one"), new LoraSpec("/l/two", 0.5)],
            ExactAdapters = true,
        };
        var json = ServerConfig.ToJson(spec, out _);
        using var doc = JsonDocument.Parse(json.ToJsonString());
        var back = ServerConfig.ParseModel(doc.RootElement, "test", "/", null);
        Assert.True(back.ExactAdapters);
        Assert.Equal(spec.Loras.Select(l => (Path.GetFullPath(l.Path), l.Weight)), back.Loras!.Select(l => (l.Path, l.Weight)));
    }

    // ── on the GPU ────────────────────────────────────────────────────

    private static readonly int[] Prompt = [1, 5, 9, 2, 7, 3, 11, 4];

    private static float MaxDiff(float[] a, float[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    private static float[] Logits(GpuEngine engine) => engine.Prefill(engine.NewSequence(), Prompt);

    /// <summary>A Hugging Face PEFT LoRA folder for the given stored tensors: module names as a checkpoint would
    /// spell them (<c>base_model.model.model.layers.{tensor}</c>), BF16 pairs, <c>lora_alpha</c> and an
    /// <c>alpha_pattern</c> for the first module.</summary>
    internal static string WritePeft(string dir, IReadOnlyList<(string ObjectId, string Tensor, long Rows, long Cols)> targets, int seed,
        JsonObject? extra = null, string? stray = null)
    {
        Directory.CreateDirectory(dir);
        var random = new Random(seed);
        const int rank = 4;
        var tensors = new List<TensorPayload>();
        var modules = new List<string>();
        foreach (var (_, tensor, rows, cols) in targets)
        {
            string module = "model.layers." + tensor[..^".weight".Length];
            modules.Add(module);
            byte[] Bf16(long n) => Enumerable.Range(0, (int)n)
                .SelectMany(_ => BitConverter.GetBytes((ushort)(BitConverter.SingleToUInt32Bits((float)(random.NextDouble() - 0.5) * 0.2f) >> 16))).ToArray();
            tensors.Add(new TensorPayload { Name = $"base_model.model.{module}.lora_A.weight", Dtype = Dtype.BF16, Shape = [rank, cols], Data = Bf16(rank * cols) });
            tensors.Add(new TensorPayload { Name = $"base_model.model.{module}.lora_B.weight", Dtype = Dtype.BF16, Shape = [rows, rank], Data = Bf16(rows * rank) });
        }
        if (stray is not null)
        {
            tensors.Add(new TensorPayload { Name = stray, Dtype = Dtype.F32, Shape = [2], Data = new byte[8] });
        }
        SafetensorsWriter.Write(Path.Combine(dir, LoraAdapter.TensorsFile), tensors);
        var config = new JsonObject
        {
            ["peft_type"] = "LORA",
            ["r"] = rank,
            ["lora_alpha"] = 8,
            ["alpha_pattern"] = new JsonObject { [modules[0]] = 16 },
            ["target_modules"] = new JsonArray("down_proj"),
        };
        foreach (var (k, v) in extra ?? [])
        {
            config[k] = v?.DeepClone();
        }
        File.WriteAllText(Path.Combine(dir, LoraAdapter.ConfigFile), config.ToJsonString());
        return dir;
    }

    [Fact]
    public void A_peft_lora_converts_to_the_stored_tensors_it_updates_with_peft_scales()
    {
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        using var container = Vindex3Container.Open(lm);
        using var store = container.CreateOperandStore();
        var targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        Assert.True(targets.Count >= 2);
        string peft = WritePeft(Path.Combine(_dir.Path, "peft"), targets, 7);
        Assert.True(PeftLora.IsPeft(peft));
        Assert.True(LoraAdapter.IsLora(peft));
        Assert.Contains("peft-lora", Assert.Throws<InvalidDataException>(() => LoraAdapter.Load(peft)).Message);

        var report = PeftLora.Convert(peft, Path.Combine(_dir.Path, "amql"), store);
        Assert.Equal(targets.Count, report.Targets.Count);
        var lora = LoraAdapter.Load(report.OutDir);
        lora.ValidateAgainst(store);
        Assert.False(PeftLora.IsPeft(report.OutDir));
        // Matched to the same tensors, scale alpha/r (16/4 for the patterned first module, 8/4 for the rest).
        Assert.Equal(targets.Select(t => (t.Item1, t.Item2)).OrderBy(x => x), lora.Targets.Select(t => (t.ObjectId, t.TensorName)).OrderBy(x => x));
        var first = lora.Targets.Single(t => t.TensorName == targets[0].Item2);
        Assert.Equal(4.0, first.Scale);
        Assert.All(lora.Targets.Where(t => t != first), t => Assert.Equal(2.0, t.Scale));

        // The values are PEFT's (BF16 widened exactly).
        using var src = SafetensorsFile.Open(Path.Combine(peft, LoraAdapter.TensorsFile));
        string module = "model.layers." + first.TensorName[..^".weight".Length];
        Assert.Equal(src.DecodeF32($"base_model.model.{module}.lora_A.weight"), first.A);
        Assert.Equal(src.DecodeF32($"base_model.model.{module}.lora_B.weight"), first.B);

        // rsLoRA: alpha / sqrt(r).
        string rs = WritePeft(Path.Combine(_dir.Path, "rs"), targets, 7, new JsonObject { ["use_rslora"] = true, ["alpha_pattern"] = new JsonObject() });
        Assert.All(PeftLora.Convert(rs, rs, store).Targets, t => Assert.Equal(4.0, t.Scale, 9));
        Assert.False(PeftLora.IsPeft(rs));   // converted in place
    }

    [Fact]
    public void A_peft_lora_that_is_not_a_plain_update_of_this_models_weights_is_refused()
    {
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        using var container = Vindex3Container.Open(lm);
        using var store = container.CreateOperandStore();
        var targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        string Out() => Path.Combine(_dir.Path, "out" + Guid.NewGuid().ToString("N"));
        var dora = WritePeft(Path.Combine(_dir.Path, "dora"), targets, 1, new JsonObject { ["use_dora"] = true });
        Assert.Contains("DoRA", Assert.Throws<InvalidDataException>(() => PeftLora.Convert(dora, Out(), store)).Message);
        var saved = WritePeft(Path.Combine(_dir.Path, "saved"), targets, 1, stray: "base_model.model.lm_head.modules_to_save.default.weight");
        Assert.Contains("modules_to_save", Assert.Throws<InvalidDataException>(() => PeftLora.Convert(saved, Out(), store)).Message);
        var wrong = WritePeft(Path.Combine(_dir.Path, "wrong"), [("o", "0.mlp.nothing_here.weight", 3, 4)], 1);
        Assert.Contains("not a weight of this model", Assert.Throws<InvalidDataException>(() => PeftLora.Convert(wrong, Out(), store)).Message);
        var (o, t, rows, cols) = targets[0];
        var shape = WritePeft(Path.Combine(_dir.Path, "shape"), [(o, t, cols, rows + 1)], 1);
        Assert.Contains("another shape", Assert.Throws<InvalidDataException>(() => PeftLora.Convert(shape, Out(), store)).Message);
    }

    /// <summary>Every dense FFN down-projection and the first layer's attention output projection, if there is one.</summary>
    internal static List<(string, string, long, long)> Targets(ComponentOpPlan plan, OperandStore store)
    {
        var refs = plan.Layers.Select(l => l.Ffn?.Dense?.Down).OfType<OperandRef>().ToList();
        return refs.Select(r => (r.ObjectId, r.TensorName, store.TensorInfo(r.ObjectId, r.TensorName).Shape))
            .Where(t => t.Shape.Length == 2)
            .Select(t => (t.ObjectId, t.TensorName, t.Shape[0], t.Shape[1])).ToList();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_lora_put_into_a_serving_engine_serves_as_a_fresh_patched_load_and_taking_it_out_restores_the_base(bool staged)
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        using var container = Vindex3Container.Open(lm);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store);
        var targets = Targets(plan, store);
        Assert.NotEmpty(targets);
        var lora = LoraAdapter.Load(WriteLora(Path.Combine(_dir.Path, "lora"), targets, 4.0, 3));
        lora.ValidateAgainst(store);
        var patch = LoraAdapter.Compose([(lora, 1.0)]);

        float[] expected;
        using (var fresh = GpuEngine.TryCreate(plan, new WeightLoader(store, patch), out var why) ?? throw new InvalidOperationException(why))
        {
            fresh.ExactPrefill = true;
            expected = Logits(fresh);
        }
        var base_ = new WeightLoader(store);
        using var live = GpuEngine.TryCreate(plan, base_, out var reason) ?? throw new InvalidOperationException(reason);
        live.ExactPrefill = true;
        float[] before = Logits(live);
        Assert.True(MaxDiff(before, expected) > 1e-4, "the LoRA should change the logits");

        void Put(WeightLoader weights)
        {
            if (staged)
            {
                using var stage = live.StageWeights(weights);
                live.ApplyWeights(stage);
            }
            else
            {
                live.OverwriteWeights(weights);
            }
        }
        Put(base_.Over(store, patch));
        float[] with = Logits(live);
        Assert.True(MaxDiff(with, expected) < 1e-5, $"with the LoRA the logits differ from a fresh patched load by {MaxDiff(with, expected)}");
        Put(base_.Over(store, null));
        float[] without = Logits(live);
        Assert.True(MaxDiff(without, before) < 1e-6, $"without the LoRA the logits differ from the base by {MaxDiff(without, before)}");
    }

    // ── the routes ────────────────────────────────────────────────────

    private sealed class Served : IAsyncDisposable
    {
        public required WebApplication App { get; init; }
        public required HttpClient Http { get; init; }
        public required ModelRegistry Registry { get; init; }

        public async ValueTask DisposeAsync()
        {
            Http.Dispose();
            await App.DisposeAsync();
            await Registry.DisposeAsync();
        }
    }

    private async Task<Served> Start(string model, string path)
    {
        var registry = new ModelRegistry(new LocalModelLoader(warm: false));
        var app = ServerApp.Build(registry, new ServerSettings(DefaultMaxTokens: 2) { ModelStore = Path.Combine(_dir.Path, "store") });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        string url = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        var http = new HttpClient { BaseAddress = new Uri(url) };
        using var put = await http.PutAsync($"/v1/models/{model}", Json(new JsonObject { ["path"] = path, ["adapters"] = new JsonArray(), ["load"] = true }));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        return new Served { App = app, Http = http, Registry = registry };
    }

    private static StringContent Json(JsonObject o) => new(o.ToJsonString(), Encoding.UTF8, "application/json");

    private static async Task<HttpStatusCode> Chat(Served s, string model)
    {
        using var r = await s.Http.PostAsync("/v1/chat/completions", new StringContent(
            $$"""{"model":"{{model}}","messages":[{"role":"user","content":"12+34="}],"max_tokens":2}""", Encoding.UTF8, "application/json"));
        return r.StatusCode;
    }

    private static async Task<JsonObject> Listed(Served s, string model) =>
        JsonNode.Parse(await s.Http.GetStringAsync($"/v1/models/{model}/adapters"))!.AsObject();

    private static async Task<string> Fingerprint(Served s, string model) =>
        (string?)JsonNode.Parse(await s.Http.GetStringAsync($"/v1/models/{model}"))!["fingerprint"]
        ?? throw new InvalidOperationException("no fingerprint on " + model);

    [Fact]
    public async Task Adapters_are_added_and_taken_away_over_http_while_the_model_serves_on_the_gpu()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        await using var s = await Start("eng", lm);
        var host = s.Registry.Find("eng")!.Host!;
        Assert.Null(host.EntailChangeRefusal);
        Assert.Null(host.LoraChangeRefusal);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng"));
        string f0 = await Fingerprint(s, "eng");

        // A LoRA, sent as a zip of its folder.
        List<(string, string, long, long)> targets;
        using (var container = Vindex3Container.Open(lm))
        using (var store = container.CreateOperandStore())
        {
            targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string loraDir = WriteLora(Path.Combine(_dir.Path, "src", "facts"), targets, 1.0, 5);
        File.WriteAllText(Path.Combine(loraDir, "revision.json"), """{"id":"r-facts"}""");
        string zip = Path.Combine(_dir.Path, "facts.zip");
        ZipFile.CreateFromDirectory(loraDir, zip, CompressionLevel.Fastest, includeBaseDirectory: true);
        using (var body = new ByteArrayContent(File.ReadAllBytes(zip)))
        {
            body.Headers.ContentType = new("application/zip");
            using var put = await s.Http.PutAsync("/v1/models/eng/adapters/facts?weight=0.5", body);
            string text = await put.Content.ReadAsStringAsync();
            Assert.True(put.StatusCode == HttpStatusCode.Created, text);
            var changed = JsonNode.Parse(text)!["changed"]!;
            Assert.Equal("lora", (string?)changed["kind"]);
            Assert.NotNull(changed["weights"]);
            // The uploaded zip's adapter hash equals the hash listed; revision.json is returned, not hashed.
            var entry = JsonNode.Parse(text)!["lora"]![0]!;
            Assert.Equal(AdapterFiles.Sha256Of(loraDir), (string?)entry["sha256"]);
            Assert.Equal("r-facts", (string?)entry["revision"]!["id"]);
        }
        Assert.Same(host, s.Registry.Find("eng")!.Host);   // not reloaded
        var lora = Assert.Single(host.Loras);
        Assert.Equal(("facts", 0.5), (lora.Name, lora.Weight));
        Assert.True(File.Exists(Path.Combine(lora.Dir, "revision.json")));   // unknown files survive the upload
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng"));
        Assert.Equal(lora.Dir, Assert.Single(s.Registry.Find("eng")!.Spec.Loras!).Path);   // a reload adds it again
        string f1 = await Fingerprint(s, "eng");
        Assert.NotEqual(f0, f1);

        // It is in the container, which says so: a server given the container alone runs it, under this id only.
        Assert.StartsWith(ModelAdapters.Root(lm, "eng"), lora.Dir);
        var carried = ModelAdapters.With(new ConfiguredModel("eng", lm, null, new ModelDefaults()));
        Assert.Equal(new LoraSpec(lora.Dir, 0.5), Assert.Single(carried.Loras!));
        Assert.Null(ModelAdapters.With(new ConfiguredModel("other", lm, null, new ModelDefaults())).Loras);

        // An Entail adapter, named by its folder on this host.
        string entail = Path.Combine(_dir.Path, "src", "maths");
        EntailSparseAdapter.Write(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt")), lm, entail);
        using (var put = await s.Http.PutAsync("/v1/models/eng/adapters/maths", Json(new JsonObject { ["path"] = entail })))
        {
            Assert.True(put.StatusCode == HttpStatusCode.Created, await put.Content.ReadAsStringAsync());
        }
        var listed = await Listed(s, "eng");
        Assert.Equal("maths", (string?)Assert.Single(listed["entail"]!.AsArray())!["name"]);
        Assert.Equal("facts", (string?)Assert.Single(listed["lora"]!.AsArray())!["name"]);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng"));
        Assert.NotEqual(f1, await Fingerprint(s, "eng"));
        Assert.True(s.Registry.Find("eng")!.Spec.ExactAdapters);

        // A Hugging Face PEFT LoRA named by its folder: converted into the container, then added.
        string peftDir = WritePeft(Path.Combine(_dir.Path, "src", "peft"), targets, 9);
        File.WriteAllText(Path.Combine(peftDir, "revision.json"), """{"id":"r-peft"}""");
        using (var put = await s.Http.PutAsync("/v1/models/eng/adapters/peft", Json(new JsonObject { ["path"] = peftDir })))
        {
            Assert.True(put.StatusCode == HttpStatusCode.Created, await put.Content.ReadAsStringAsync());
        }
        var peftLora = host.Loras.Single(l => l.Name == "peft");
        Assert.StartsWith(ModelAdapters.Root(lm, "eng"), peftLora.Dir);
        Assert.False(PeftLora.IsPeft(peftLora.Dir));
        Assert.True(PeftLora.IsPeft(peftDir));   // the source is left as it was
        Assert.Equal("""{"id":"r-peft"}""", File.ReadAllText(Path.Combine(peftLora.Dir, "revision.json")));   // kept through conversion
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng"));
        using (var del = await s.Http.DeleteAsync("/v1/models/eng/adapters/peft"))
        {
            Assert.Equal(HttpStatusCode.OK, del.StatusCode);
        }

        // Named by a folder that is not called so: refused.
        using (var put = await s.Http.PutAsync("/v1/models/eng/adapters/other", Json(new JsonObject { ["path"] = entail })))
        {
            Assert.Equal(HttpStatusCode.BadRequest, put.StatusCode);
        }

        // Taken away: the LoRA's upload is swept, the weights are the stored ones again.
        using (var del = await s.Http.DeleteAsync("/v1/models/eng/adapters/facts"))
        {
            Assert.Equal(HttpStatusCode.OK, del.StatusCode);
        }
        Assert.Empty(host.Loras);
        Assert.Empty(Directory.EnumerateDirectories(ModelAdapters.Root(lm, "eng")));
        using (var del = await s.Http.DeleteAsync("/v1/models/eng/adapters/maths?kind=entail"))
        {
            Assert.Equal(HttpStatusCode.OK, del.StatusCode);
        }
        Assert.Empty(host.AdapterNames);
        using (var del = await s.Http.DeleteAsync("/v1/models/eng/adapters/maths"))
        {
            Assert.Equal(HttpStatusCode.NotFound, del.StatusCode);
        }
        Assert.Same(host, s.Registry.Find("eng")!.Host);
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng"));
        Assert.Equal(f0, await Fingerprint(s, "eng"));   // adding then removing returns to the first value
    }

    /// <summary>A model whose requests run one at a time (here, on the CPU) has its adapters fixed at load: a
    /// change is refused and says why.</summary>
    [Fact]
    public async Task A_model_that_cannot_change_its_adapters_while_serving_refuses()
    {
        bool before = TextGenerator.BatchingEnabled;
        TextGenerator.BatchingEnabled = false;
        try
        {
            string lm = Path.Combine(_dir.Path, "tiny");
            ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
            await using var s = await Start("tiny", lm);
            string entail = Path.Combine(_dir.Path, "src", "maths");
            EntailSparseAdapter.Write(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt")), lm, entail);
            using var put = await s.Http.PutAsync("/v1/models/tiny/adapters/maths", Json(new JsonObject { ["path"] = entail, ["kind"] = "entail" }));
            Assert.Equal(HttpStatusCode.Conflict, put.StatusCode);
            Assert.Contains("adapters_fixed", await put.Content.ReadAsStringAsync());
            var listed = await Listed(s, "tiny");
            Assert.NotNull((string?)listed["entail_fixed"]);
            Assert.NotNull((string?)listed["lora_fixed"]);
        }
        finally
        {
            TextGenerator.BatchingEnabled = before;
        }
    }

    // ── adapter identity (S3) and the state fingerprint (S2), on the CPU ──

    [Fact]
    public void Adapter_files_hash_frames_sorted_paths_and_leaves_out_revision()
    {
        string dir = Path.Combine(_dir.Path, "hash");
        Directory.CreateDirectory(Path.Combine(dir, "sub"));
        File.WriteAllBytes(Path.Combine(dir, LoraAdapter.ConfigFile), [1, 2, 3]);
        File.WriteAllBytes(Path.Combine(dir, LoraAdapter.TensorsFile), [4, 5]);
        File.WriteAllBytes(Path.Combine(dir, "sub", "x.bin"), [6, 7, 8, 9]);
        File.WriteAllText(Path.Combine(dir, AdapterFiles.RevisionFile), """{"id":"r-abc"}""");

        // The framing by hand: one concatenated byte stream hashed once (the helper hashes incrementally).
        static string Expected(string root)
        {
            var bytes = new List<byte>();
            foreach (string rel in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
                .Select(f => Path.GetRelativePath(root, f).Replace('\\', '/'))
                .Where(p => p != AdapterFiles.RevisionFile)
                .OrderBy(p => p, StringComparer.Ordinal))
            {
                byte[] data = File.ReadAllBytes(Path.Combine(root, rel));
                bytes.AddRange(Encoding.UTF8.GetBytes(rel));
                bytes.Add(0);
                byte[] len = new byte[8];
                System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(len, data.LongLength);
                bytes.AddRange(len);
                bytes.AddRange(data);
            }
            return Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes.ToArray()));
        }

        string hash = AdapterFiles.Sha256Of(dir)!;
        Assert.Matches("^[0-9a-f]{64}$", hash);
        Assert.Equal(Expected(dir), hash);
        File.WriteAllText(Path.Combine(dir, AdapterFiles.RevisionFile), """{"id":"r-other","note":"changed"}""");
        Assert.Equal(hash, AdapterFiles.Sha256Of(dir));   // revision.json is metadata, not what runs
        File.WriteAllBytes(Path.Combine(dir, LoraAdapter.ConfigFile), [1, 2, 3, 4]);
        Assert.NotEqual(hash, AdapterFiles.Sha256Of(dir));
        Assert.Null(AdapterFiles.Sha256Of(Path.Combine(_dir.Path, "not-there")));
    }

    [Fact]
    public void Peft_conversion_keeps_unknown_files()
    {
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        using var container = Vindex3Container.Open(lm);
        using var store = container.CreateOperandStore();
        var targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        string peft = WritePeft(Path.Combine(_dir.Path, "peft"), targets, 7);
        File.WriteAllText(Path.Combine(peft, "revision.json"), """{"id":"r-abc"}""");
        File.WriteAllText(Path.Combine(peft, "notes.txt"), "kept through conversion");

        string outDir = Path.Combine(_dir.Path, "converted");
        PeftLora.Convert(peft, outDir, store);
        Assert.True(LoraAdapter.IsLora(outDir));
        Assert.Equal("""{"id":"r-abc"}""", File.ReadAllText(Path.Combine(outDir, "revision.json")));
        Assert.Equal("kept through conversion", File.ReadAllText(Path.Combine(outDir, "notes.txt")));

        PeftLora.Convert(peft, peft, store);   // in place: nothing to copy, the unknown files stay
        Assert.Equal("""{"id":"r-abc"}""", File.ReadAllText(Path.Combine(peft, "revision.json")));
        Assert.Equal("kept through conversion", File.ReadAllText(Path.Combine(peft, "notes.txt")));
    }

    [Fact]
    public void State_fingerprint_helper_order_and_roundtrip()
    {
        var a = (Name: "a", Sha256: (string?)new string('a', 64));
        var b = (Name: "b", Sha256: (string?)new string('b', 64));
        string baseF = StateFingerprint.Of("id", [], []);
        Assert.Matches("^amql-[0-9a-f]{24}$", baseF);
        string withA = StateFingerprint.Of("id", [a], []);
        Assert.NotEqual(baseF, withA);
        Assert.Equal(baseF, StateFingerprint.Of("id", [], []));   // adding then removing returns to base
        Assert.Equal(withA, StateFingerprint.Of("id", [a], []));   // deterministic
        Assert.NotEqual(baseF, StateFingerprint.Of("other", [], []));
        Assert.Equal(
            StateFingerprint.Of("id", [], [(a.Name, a.Sha256, 1.0), (b.Name, b.Sha256, 0.5)]),
            StateFingerprint.Of("id", [], [(b.Name, b.Sha256, 0.5), (a.Name, a.Sha256, 1.0)]));   // LoRA order irrelevant
        Assert.NotEqual(StateFingerprint.Of("id", [a, b], []), StateFingerprint.Of("id", [b, a], []));   // Entail order matters
        Assert.NotEqual(
            StateFingerprint.Of("id", [], [(a.Name, a.Sha256, 1.0)]),
            StateFingerprint.Of("id", [], [(a.Name, a.Sha256, 0.5)]));   // weight changes it
    }

    [Fact]
    public async Task Fingerprint_is_reported_on_models_adapters_and_replies()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        await using var s = await Start("tiny", lm);
        string f = await Fingerprint(s, "tiny");   // a model with no adapters has one too
        Assert.Matches("^amql-[0-9a-f]{24}$", f);
        Assert.Equal(f, (string?)(await Listed(s, "tiny"))["fingerprint"]);

        using var plain = await s.Http.PostAsync("/v1/chat/completions", Json(new JsonObject
        {
            ["model"] = "tiny",
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "12+34=" }),
            ["max_tokens"] = 2,
        }));
        Assert.True(plain.IsSuccessStatusCode, await plain.Content.ReadAsStringAsync());
        Assert.Equal(f, (string?)JsonNode.Parse(await plain.Content.ReadAsStringAsync())!["system_fingerprint"]);

        using var streamed = await s.Http.PostAsync("/v1/chat/completions", Json(new JsonObject
        {
            ["model"] = "tiny",
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "12+34=" }),
            ["max_tokens"] = 2,
            ["stream"] = true,
        }));
        Assert.True(streamed.IsSuccessStatusCode);
        string sse = await streamed.Content.ReadAsStringAsync();
        var chunks = sse.Split('\n')
            .Where(l => l.StartsWith("data: ") && !l.Contains("[DONE]"))
            .Select(l => JsonNode.Parse(l["data: ".Length..])!.AsObject())
            .Where(o => (string?)o["object"] == "chat.completion.chunk")
            .ToList();
        Assert.NotEmpty(chunks);
        Assert.All(chunks, c => Assert.Equal(f, (string?)c["system_fingerprint"]));
    }

    [Fact]
    public async Task Adding_then_removing_an_adapter_by_reload_returns_the_fingerprint()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        List<(string, string, long, long)> targets;
        using (var container = Vindex3Container.Open(lm))
        using (var store = container.CreateOperandStore())
        {
            targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        Assert.NotEmpty(targets);
        string loraDir = WriteLora(Path.Combine(_dir.Path, "lora"), targets, 1.0, 5);
        await using var s = await Start("tiny", lm);
        string f0 = await Fingerprint(s, "tiny");

        async Task<string> Put(string id, JsonArray loras)
        {
            using var put = await s.Http.PutAsync($"/v1/models/{id}", Json(new JsonObject { ["path"] = lm, ["loras"] = loras, ["load"] = true }));
            Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
            return await Fingerprint(s, id);
        }
        JsonArray WithLora() => new(new JsonObject { ["path"] = loraDir });

        string f1 = await Put("tiny", WithLora());
        string f0b = await Put("tiny", new JsonArray());
        string f1b = await Put("tiny", WithLora());
        Assert.NotEqual(f0, f1);
        Assert.Equal(f0, f0b);
        Assert.Equal(f1, f1b);
        Assert.Equal(f1, await Put("tiny2", WithLora()));   // same container + adapters, another id: same value
    }

    [Fact]
    public async Task Entail_adapter_order_and_revision_in_the_list()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        string program = File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "mathematics.entail.txt"));
        string a = Path.Combine(_dir.Path, "maths-a"), b = Path.Combine(_dir.Path, "maths-b");
        EntailSparseAdapter.Write(program, lm, a);
        EntailSparseAdapter.Write(program, lm, b);
        File.WriteAllText(Path.Combine(a, "revision.json"), """{"id":"r-abc"}""");
        await using var s = await Start("tiny", lm);
        string f0 = await Fingerprint(s, "tiny");
        using var put = await s.Http.PutAsync("/v1/models/tiny", Json(new JsonObject
        {
            ["path"] = lm,
            ["adapters"] = new JsonArray(a, b),
            ["load"] = true,
        }));
        Assert.True(put.IsSuccessStatusCode, await put.Content.ReadAsStringAsync());
        var listed = await Listed(s, "tiny");
        var entail = listed["entail"]!.AsArray();
        Assert.Equal(new[] { "maths-a", "maths-b" }, entail.Select(e => (string?)e!["name"]));
        Assert.Equal("r-abc", (string?)entail[0]!["revision"]!["id"]);
        Assert.Null(entail[1]!["revision"]);
        Assert.All(entail, e => Assert.Matches("^[0-9a-f]{64}$", (string?)e!["sha256"]));
        string f1 = await Fingerprint(s, "tiny");
        Assert.NotEqual(f0, f1);
        Assert.Equal(f1, (string?)listed["fingerprint"]);
    }

    // ── a change between replies (S7, when=idle), on the CPU ──
    // A reply in flight is a held lease (what a request holds for its whole generation); the idle change waits
    // for it to end. The change itself is faked here, since a real adapter change needs the batch scheduler
    // (GPU); the wait, the hold on new requests and the timeout are the registry mechanism the route uses.

    [Fact]
    public async Task When_other_than_idle_is_refused()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        await using var s = await Start("tiny", lm);
        using var del = await s.Http.DeleteAsync("/v1/models/tiny/adapters/anything?when=soon");
        Assert.Equal(HttpStatusCode.BadRequest, del.StatusCode);
        Assert.Contains("when is idle", await del.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task An_idle_change_waits_for_the_reply_in_flight_and_holds_new_ones()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        await using var s = await Start("tiny", lm);
        var model = s.Registry.Find("tiny")!;
        var first = await s.Registry.AcquireAsync(model, CancellationToken.None);   // a reply in flight
        var ran = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var change = s.Registry.ChangeWhenIdleAsync(model, TimeSpan.FromSeconds(10),
            _ => { ran.SetResult(); return Task.FromResult(0); }, CancellationToken.None);
        await Task.Delay(50);
        Assert.False(ran.Task.IsCompleted);   // the change waits for the reply to end
        var second = s.Registry.AcquireAsync(model, CancellationToken.None);   // a request arriving meanwhile
        await Task.Delay(50);
        Assert.False(second.IsCompleted);     // held behind the change
        Assert.False(ran.Task.IsCompleted);
        first.Dispose();                      // the reply ends
        await change;                         // the change then runs
        Assert.True(ran.Task.IsCompleted);
        var lease = await second;             // the held request is answered after the change
        lease.Dispose();
    }

    [Fact]
    public async Task An_idle_change_that_catches_no_idle_window_is_model_busy_and_changes_nothing()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        List<(string, string, long, long)> targets;
        using (var container = Vindex3Container.Open(lm))
        using (var store = container.CreateOperandStore())
        {
            targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string loraDir = WriteLora(Path.Combine(_dir.Path, "facts"), targets, 1.0, 5);
        await using var s = await Start("tiny", lm);
        var model = s.Registry.Find("tiny")!;
        string f0 = await Fingerprint(s, "tiny");
        using var lease = await s.Registry.AcquireAsync(model, CancellationToken.None);   // a reply in flight throughout
        using var put = await s.Http.PutAsync("/v1/models/tiny/adapters/facts?when=idle&within_s=0.2",
            Json(new JsonObject { ["path"] = loraDir }));
        Assert.Equal(HttpStatusCode.Conflict, put.StatusCode);
        Assert.Contains("model_busy", await put.Content.ReadAsStringAsync());
        Assert.Equal(f0, await Fingerprint(s, "tiny"));   // the change never ran: state as it was
        Assert.Empty((await Listed(s, "tiny"))["lora"]!.AsArray());
    }

    /// <summary>A container update swaps the weights in place and the fingerprint follows the new index. Needs
    /// the batch scheduler (an in-place weight swap is refused on the CPU), so it runs only on a CUDA build.</summary>
    [Fact]
    public async Task A_container_update_changes_the_fingerprint_on_the_gpu()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        await using var s = await Start("eng", lm);
        var host = s.Registry.Find("eng")!.Host!;
        Assert.Null(host.WeightSwapRefusal);
        string f0 = await Fingerprint(s, "eng");
        string copy = Path.Combine(_dir.Path, "engine-copy");
        foreach (string f in Directory.GetFiles(lm, "*", SearchOption.AllDirectories))
        {
            string dest = Path.Combine(copy, Path.GetRelativePath(lm, f));
            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            File.Copy(f, dest);
        }
        File.AppendAllText(Path.Combine(copy, "index.json"), " ");   // a new identity, the same weights, still loads
        host.SwapWeights(copy);
        Assert.NotEqual(f0, await Fingerprint(s, "eng"));
    }

    /// <summary>On the GPU a real LoRA change with when=idle waits for the reply in flight, then applies.</summary>
    [Fact]
    public async Task An_idle_adapter_change_waits_for_the_reply_in_flight_on_the_gpu()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        List<(string, string, long, long)> targets;
        using (var container = Vindex3Container.Open(lm))
        using (var store = container.CreateOperandStore())
        {
            targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string loraDir = WriteLora(Path.Combine(_dir.Path, "facts"), targets, 1.0, 5);
        await using var s = await Start("eng", lm);
        var model = s.Registry.Find("eng")!;
        var lease = await s.Registry.AcquireAsync(model, CancellationToken.None);   // a reply in flight
        var put = s.Http.PutAsync("/v1/models/eng/adapters/facts?when=idle&within_s=30",
            Json(new JsonObject { ["path"] = loraDir }));
        await Task.Delay(100);
        Assert.Empty((await Listed(s, "eng"))["lora"]!.AsArray());   // the change waits
        lease.Dispose();                                            // the reply ends
        using var done = await put;
        Assert.Equal(HttpStatusCode.Created, done.StatusCode);
        Assert.Equal("facts", (string?)Assert.Single((await Listed(s, "eng"))["lora"]!.AsArray())!["name"]);
    }

    /// <summary>
    /// A LoRA added and taken away over HTTP while a streamed reply is being
    /// generated: the change takes the targeted path ("patched": only the buffers of the tensors it updates written,
    /// each target its own buffer), the reply goes on to its end, and the fingerprint changes and comes back.
    /// </summary>
    [Fact]
    public async Task A_lora_change_rewrites_only_its_buffers_while_a_reply_streams_on_the_gpu()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        List<(string, string, long, long)> targets;
        using (var container = Vindex3Container.Open(lm))
        using (var store = container.CreateOperandStore())
        {
            targets = Targets(Planner.Plan(container, container.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string loraDir = WriteLora(Path.Combine(_dir.Path, "facts"), targets, 1.0, 5);
        await using var s = await Start("eng", lm);
        string f0 = await Fingerprint(s, "eng");

        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
        {
            Content = new StringContent("""{"model":"eng","messages":[{"role":"user","content":"count"}],"max_tokens":64,"temperature":0,"stream":true}""",
                Encoding.UTF8, "application/json"),
        };
        using var reply = await s.Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        Assert.Equal(HttpStatusCode.OK, reply.StatusCode);
        using var reader = new StreamReader(await reply.Content.ReadAsStreamAsync());
        while (await reader.ReadLineAsync() is { } line && !line.StartsWith("data:", StringComparison.Ordinal))
        {
        }   // the reply has started

        JsonNode weights;
        using (var put = await s.Http.PutAsync("/v1/models/eng/adapters/facts", Json(new JsonObject { ["path"] = loraDir, ["kind"] = "lora" })))
        {
            string text = await put.Content.ReadAsStringAsync();
            Assert.True(put.StatusCode == HttpStatusCode.Created, text);
            weights = JsonNode.Parse(text)!["changed"]!["weights"]!;
        }
        Assert.Equal("patched", (string?)weights["mode"]);
        Assert.Equal(targets.Count, (int)weights["tensors"]!);
        Assert.InRange((int)weights["buffers"]!, 1, targets.Count);   // a target stacked with others (q/k/v) shares one
        Assert.Null((string?)weights["not_patched"]);

        string rest = await reader.ReadToEndAsync();
        Assert.True(rest.Contains("[DONE]"), "the reply in flight did not go on to its end: " + rest[^Math.Min(rest.Length, 600)..]);
        Assert.NotEqual(f0, await Fingerprint(s, "eng"));

        using (var del = await s.Http.DeleteAsync("/v1/models/eng/adapters/facts"))
        {
            string text = await del.Content.ReadAsStringAsync();
            Assert.Equal(HttpStatusCode.OK, del.StatusCode);
            Assert.Contains("patched", text);
        }
        Assert.Equal(f0, await Fingerprint(s, "eng"));
        Assert.Equal(HttpStatusCode.OK, await Chat(s, "eng"));
    }

    // ── a LoRA the live merge cannot take is refused up front (review A) ──

    /// <summary>A copy of a container with every down-projection re-stored as F16 (a form the live merge refuses).</summary>
    internal static void CopyDownProjAsF16(string from, string to)
    {
        foreach (var file in Directory.EnumerateFiles(from, "*", SearchOption.AllDirectories))
        {
            string target = Path.Combine(to, Path.GetRelativePath(from, file));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(file, target);
        }
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(to, "index.json")))!.AsObject();
        foreach (var (_, rep) in index["representations"]!.AsObject())
        {
            string path = Path.Combine(to, (string)rep!["segment"]!);
            SegmentWriteResult result;
            using (var old = SegmentFile.Open(path))
            {
                var tensors = old.Header.Tensors.Select(t =>
                {
                    var stored = DtypeExtensions.FromLabel(t.Dtype);
                    if (!t.Name.EndsWith("down_proj.weight", StringComparison.Ordinal))
                        return new NamedTensorData { Name = t.Name, Dtype = stored, Shape = t.Shape, Data = old.ReadBytes(t.Name) };
                    var values = BitPattern.WidenToF32(stored, old.ReadBytes(t.Name));
                    var bytes = new byte[values.Length * 2];
                    for (int i = 0; i < values.Length; i++)
                        BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), (Half)values[i]);
                    return new NamedTensorData { Name = t.Name, Dtype = Dtype.F16, Shape = t.Shape, Data = bytes };
                }).ToList();
                result = SegmentWriter.Write(path + ".new", old.Header.Representation, tensors);
            }
            File.Move(path + ".new", path, overwrite: true);
            rep["payload_bytes"] = result.PayloadBytes;
            rep["payload_sha256"] = result.PayloadSha256Hex;
            rep["segment_sha256"] = result.SegmentSha256Hex;
        }
        File.WriteAllText(Path.Combine(to, "index.json"), index.ToJsonString());
    }

    private static (string Object, string Tensor) FirstDown(ComponentOpPlan plan, OperandStore store)
    {
        var t = Targets(plan, store)[0];
        return (t.Item1, t.Item2);
    }

    [Fact]
    public void CanMergeLive_accepts_plain_f32_and_bf16_matrices_only()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        using var c = Vindex3Container.Open(lm);
        using var store = c.CreateOperandStore();
        var plan = Planner.Plan(c, c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store);
        var (obj, tensor) = FirstDown(plan, store);
        Assert.True(WeightLoader.CanMergeLive(store, obj, tensor, out _));   // the fixture stores it F32

        var norm = store.ObjectIds.SelectMany(o => store.TensorNames(o).Select(t => (o, t, store.TensorInfo(o, t).Shape)))
            .First(x => x.Item3.Length == 1);
        Assert.False(WeightLoader.CanMergeLive(store, norm.o, norm.t, out string why1));
        Assert.Contains("2-D", why1);
        Assert.False(WeightLoader.CanMergeLive(store, "nope", "w", out _));

        string f16 = Path.Combine(_dir.Path, "f16");
        CopyDownProjAsF16(lm, f16);
        using var c16 = Vindex3Container.Open(f16);
        using var s16 = c16.CreateOperandStore();
        Assert.False(WeightLoader.CanMergeLive(s16, obj, tensor, out string why3));
        Assert.Contains("F16", why3);
        Assert.Contains(tensor, why3);
    }

    [Fact]
    public void ValidateLiveMerge_refuses_a_quantised_target()
    {
        string lm = Path.Combine(_dir.Path, "tiny");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny"), lm, "qwen-lm-tiny");
        List<(string, string, long, long)> targets;
        using (var c = Vindex3Container.Open(lm))
        using (var store = c.CreateOperandStore())
        {
            targets = Targets(Planner.Plan(c, c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string loraDir = WriteLora(Path.Combine(_dir.Path, "facts"), targets, 1.0, 5);
        var lora = LoraAdapter.Load(loraDir);
        using (var c = Vindex3Container.Open(lm))
        using (var store = c.CreateOperandStore())
        {
            lora.ValidateLiveMerge(store);   // F32: the live merge takes it
        }
        string f16 = Path.Combine(_dir.Path, "f16");
        CopyDownProjAsF16(lm, f16);
        using var c16 = Vindex3Container.Open(f16);
        using var s16 = c16.CreateOperandStore();
        var e = Assert.Throws<LoraMergeException>(() => lora.ValidateLiveMerge(s16));
        Assert.Contains("F16", e.Message);
    }

    /// <summary>The hot add path answers 409 lora_target_format for a quantised target. Needs the batch scheduler
    /// (a CPU model refuses any live LoRA with adapters_fixed first), so it runs only on a CUDA build.</summary>
    [Fact]
    public async Task A_lora_on_a_quantised_target_is_refused_while_serving_on_the_gpu()
    {
        if (!Gpu())
        {
            return;
        }
        string lm = Path.Combine(_dir.Path, "engine");
        ModelToContainer.Encode(Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-engine"), lm, "qwen-lm-engine");
        List<(string, string, long, long)> targets;
        using (var c = Vindex3Container.Open(lm))
        using (var store = c.CreateOperandStore())
        {
            targets = Targets(Planner.Plan(c, c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store), store);
        }
        string f16 = Path.Combine(_dir.Path, "f16");
        CopyDownProjAsF16(lm, f16);
        string loraDir = WriteLora(Path.Combine(_dir.Path, "facts"), targets, 1.0, 5);
        await using var s = await Start("eng", f16);
        using var put = await s.Http.PutAsync("/v1/models/eng/adapters/facts", Json(new JsonObject { ["path"] = loraDir }));
        Assert.Equal(HttpStatusCode.Conflict, put.StatusCode);
        Assert.Contains("lora_target_format", await put.Content.ReadAsStringAsync());
    }
}
