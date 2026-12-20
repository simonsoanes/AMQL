using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Server;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Tests;

public class ImageGenerationTests
{
    // A tiny pipeline built from the generic shapes the planner judges: a decoder-only text stack,
    // a joint modulated denoiser and a residual convolutional decoder. The names are test data
    // in the spellings image-roles.json lists; the denoiser class keys its conventions entry.
    private static string Import(string root, string denoiser = "QwenImage21Transformer2DModel", bool quantise = true,
        bool alternate = false, bool rename = false, Action<string, JsonObject, List<TensorPayload>>? mutate = null)
    {
        var random = new Random(4);
        var aliases = new Dictionary<string, string>();
        string Alias(string name) => string.Join(".", name.Split('.').Select(part =>
        {
            if (part is "" or "weight" or "bias" || part.Contains('{') || int.TryParse(part, out _)) return part;
            if (!aliases.ContainsKey(part)) aliases[part] = $"alias{aliases.Count}";
            return aliases[part];
        }));
        TensorPayload T(string name, params long[] shape)
        {
            long count = shape.Aggregate(1L, (a, b) => a * b);
            var values = Enumerable.Range(0, (int)count).Select(_ => random.NextSingle() * 0.5f - 0.25f).ToArray();
            return new TensorPayload { Name = name, Dtype = Dtype.F32, Shape = shape,
                Data = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray() };
        }
        void Component(string dir, JsonObject config, IEnumerable<TensorPayload> tensors)
        {
            string folder = Directory.CreateDirectory(Path.Combine(root, dir)).FullName;
            var items = tensors.ToList();
            if (alternate && dir != "vae")
            {
                string prefix = dir == "transformer" ? "transformer_blocks." : "model.language_model.layers.";
                if (dir == "transformer")
                {
                    config["num_layers"] = 2;
                    config["num_attention_heads"] = 1;
                    config["attention_head_dim"] = 16;
                    config["axes_dims_rope"] = new JsonArray(4, 6, 6);
                    for (int i = 0; i < items.Count; i++)
                        if (items[i].Name.Contains(".attn.norm_")) items[i] = T(items[i].Name, 16);
                }
                else config["text_config"]!["num_hidden_layers"] = 2;
                items.AddRange(items.Where(t => t.Name.StartsWith(prefix)).Select(t =>
                    t with { Name = t.Name.Replace(prefix + "0.", prefix + "1.") }).ToArray());
            }
            mutate?.Invoke(dir, config, items);
            if (rename) items = items.Select(t => t with { Name = Alias(t.Name) }).ToList();
            File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString());
            SafetensorsWriter.Write(Path.Combine(folder, "model.safetensors"), items.ToArray());
        }
        File.WriteAllText(Path.Combine(root, "model_index.json"), """
            {"_class_name":"TestPipeline","sample_sigmas":[1,0.75,0.25],
             "transformer":["test","flow"],"text_encoder":["test","encoder"],"vae":["test","codec"],
             "scheduler":["diffusers","FlowMatchEulerDiscreteScheduler"]}
            """);
        Directory.CreateDirectory(Path.Combine(root, "scheduler"));
        File.WriteAllText(Path.Combine(root, "scheduler", "scheduler_config.json"),
            """{"_class_name":"FlowMatchEulerDiscreteScheduler","shift":1}""");
        WriteTokenizer(Directory.CreateDirectory(Path.Combine(root, "tokenizer")).FullName);

        const string p = "model.language_model.", l = p + "layers.0.";
        Component("text_encoder", new JsonObject { ["text_config"] = new JsonObject
        {
            ["model_type"] = "test_text", ["hidden_size"] = 16, ["num_attention_heads"] = 2, ["num_key_value_heads"] = 1,
            ["head_dim"] = 8, ["rms_norm_eps"] = 1e-6, ["rope_theta"] = 10000, ["vocab_size"] = 258, ["num_hidden_layers"] = 1,
        } }, [T(p + "embed_tokens.weight", 258, 16), T(l + "input_layernorm.weight", 16),
            T(l + "self_attn.q_proj.weight", 16, 16), T(l + "self_attn.k_proj.weight", 8, 16),
            T(l + "self_attn.v_proj.weight", 8, 16), T(l + "self_attn.o_proj.weight", 16, 16),
            T(l + "self_attn.q_norm.weight", 8), T(l + "self_attn.k_norm.weight", 8),
            T(l + "post_attention_layernorm.weight", 16), T(l + "mlp.gate_proj.weight", 32, 16),
            T(l + "mlp.up_proj.weight", 32, 16), T(l + "mlp.down_proj.weight", 16, 32), T(p + "norm.weight", 16)]);

        const string b = "transformer_blocks.0.";
        Component("transformer", new JsonObject
        {
            ["_class_name"] = denoiser, ["num_layers"] = 1, ["num_attention_heads"] = 2, ["attention_head_dim"] = 8,
            ["in_channels"] = 4, ["out_channels"] = 4, ["patch_size"] = 1, ["axes_dims_rope"] = new JsonArray(2, 2, 4),
            ["eps"] = 1e-6, ["context_in_dim"] = 16,
        }, [T("img_in.weight", 16, 4), T("img_in.bias", 16), T("proj_out.weight", 4, 16), T("txt_in.text_norm.weight", 16),
            T("txt_in.in_layer.weight", 16, 16), T("txt_in.out_layer.weight", 16, 16),
            T("time_text_embed.timestep_embedder.linear_1.weight", 16, 256),
            T("time_text_embed.timestep_embedder.linear_2.weight", 16, 16), T("modulation.1.weight", 128, 32),
            T("norm_out.linear.weight", 16, 16), T(b + "attn.to_q.weight", 16, 16), T(b + "attn.to_k.weight", 16, 16),
            T(b + "attn.to_v.weight", 16, 16), T(b + "attn.to_out.0.weight", 16, 16), T(b + "attn.norm_q.weight", 8),
            T(b + "attn.norm_k.weight", 8), T(b + "img_mlp.gate_layer.weight", 32, 16), T(b + "img_mlp.proj.weight", 32, 16),
            T(b + "img_mlp.out.weight", 16, 32)]);

        var codec = new List<TensorPayload> { T("post_quant_conv.weight", 4, 4, 1, 1), T("post_quant_conv.bias", 4),
            T("decoder.conv_in.weight", 8, 4, 3, 3), T("decoder.conv_in.bias", 8) };
        void Resnet(string stem)
        {
            codec.AddRange([T(stem + ".norm1.gamma", 8), T(stem + ".conv1.weight", 8, 8, 3, 3), T(stem + ".conv1.bias", 8),
                T(stem + ".norm2.gamma", 8), T(stem + ".conv2.weight", 8, 8, 3, 3), T(stem + ".conv2.bias", 8)]);
        }
        Resnet("decoder.mid_block.resnets.0");
        Resnet("decoder.mid_block.resnets.1");
        const string a = "decoder.mid_block.attentions.0";
        codec.AddRange([T(a + ".norm.gamma", 8), T(a + ".to_qkv.weight", 24, 8, 1, 1), T(a + ".to_qkv.bias", 24),
            T(a + ".proj.weight", 8, 8, 1, 1), T(a + ".proj.bias", 8)]);
        Resnet("decoder.up_blocks.0.resnets.0");
        codec.AddRange([T("decoder.up_blocks.0.upsampler.resample.1.weight", 8, 8, 3, 3),
            T("decoder.up_blocks.0.upsampler.resample.1.bias", 8)]);
        Resnet("decoder.up_blocks.1.resnets.0");
        codec.AddRange([T("decoder.norm_out.gamma", 8), T("decoder.conv_out.weight", 3, 8, 3, 3), T("decoder.conv_out.bias", 3)]);
        Component("vae", new JsonObject
        {
            ["_class_name"] = "TestDecoder", ["z_dim"] = 4, ["scale_factor_spatial"] = 2, ["is_residual"] = true,
            ["latents_mean"] = new JsonArray(0, 0, 0, 0), ["latents_std"] = new JsonArray(1, 1, 1, 1),
            ["temperal_downsample"] = new JsonArray(false),
        }, codec);

        string source = Path.Combine(root, "source"), packed = Path.Combine(root, "nvfp4");
        ArchMapper.EncodeOptions? options = null;
        if (alternate)
        {
            using var stream = typeof(ImagePlanner).Assembly.GetManifestResourceStream("Amql.Hf.image-roles.json")!;
            var roles = JsonNode.Parse(stream)!.AsObject();
            roles.Remove("_comment");
            roles["conditioner_layer"] = JsonNode.Parse("""
                {"attn_in_norm":["input_layernorm"],"ffn_in_norm":["post_attention_layernorm"],
                 "q":["self_attn.q_proj"],"k":["self_attn.k_proj"],"v":["self_attn.v_proj"],"o":["self_attn.o_proj"],
                 "q_norm":["self_attn.q_norm"],"k_norm":["self_attn.k_norm"],
                 "ffn_gate":["mlp.gate_proj"],"ffn_up":["mlp.up_proj"],"ffn_down":["mlp.down_proj"]}
                """);
            foreach (var group in roles.Select(pair => pair.Value).OfType<JsonObject>())
                foreach (var (key, list) in group.ToArray())
                    group[key] = new JsonArray(list!.AsArray().Select(x =>
                        (JsonNode?)JsonValue.Create(Alias(x!.GetValue<string>().Replace("{p}", "")).Insert(0,
                            x.GetValue<string>().StartsWith("{p}") ? "{p}" : ""))).ToArray());
            roles["norm_gain"] = new JsonArray(Alias("gamma"));
            options = new ArchMapper.EncodeOptions
            {
                ImageRoles = rename ? roles.Deserialize<JsonElement>() : null,
                ImageConventions = JsonSerializer.SerializeToElement(new Dictionary<string, object>
                {
                    [denoiser] = new { image_generation = new { kind = "joint_modulated", prompt_template = "{prompt}",
                        condition_before_final_norm = true, modulation_reads_zero_time = true, gate_tanh = true } }
                })
            };
        }
        ModelToContainer.Encode(root, source, options: options);
        if (!quantise) return source;
        var report = QuantiseContainer.Transform(source, packed,
            new QuantiseOptions(Fp4Format.Nvfp4) { Rounding = Fp4Rounding.Nearest });
        Assert.True(report.Quantised > 0);
        return packed;
    }

    private static void WriteTokenizer(string dir)
    {
        // GPT-2's byte-to-character map, so any text encodes, plus the template's two specials.
        var vocab = new JsonObject();
        int next = 0;
        for (int c = 0; c < 256; c++)
        {
            bool printable = c is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE;
            vocab[(printable ? (char)c : (char)(256 + next++)).ToString()] = c;
        }
        var added = new JsonArray();
        string[] specials = ["<|im_start|>", "<|im_end|>"];
        for (int i = 0; i < specials.Length; i++)
        {
            vocab[specials[i]] = 256 + i;
            added.Add(new JsonObject { ["id"] = 256 + i, ["content"] = specials[i], ["special"] = true, ["single_word"] = false,
                ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false });
        }
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), new JsonObject
        {
            ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new JsonArray() },
            ["added_tokens"] = added,
            ["pre_tokenizer"] = new JsonObject { ["type"] = "ByteLevel" },
            ["decoder"] = new JsonObject { ["type"] = "ByteLevel" },
        }.ToJsonString());
    }

    [Fact]
    public void AlternateFamilyWithUnrelatedSpellingsProducesIdenticalPixels()
    {
        using var conventional = new TempDir();
        using var renamed = new TempDir();
        string a = Import(conventional.Path, "Orchid", alternate: true);
        string b = Import(renamed.Path, "Orchid", alternate: true, rename: true);
        using var container = Vindex3Container.Open(b);
        var plan = container.Graph!.Image!.Plan!;
        Assert.Equal(2, plan.Conditioner.Layers);
        Assert.Equal(2, plan.Denoiser.Layers);
        Assert.Equal(16, plan.Denoiser.HeadDim);
        Assert.StartsWith("alias", plan.Conditioner.Embedding);
        Assert.StartsWith("alias", plan.Denoiser.Block["q"]);
        Assert.StartsWith("alias", plan.Decoder.Stem("conv_in"));
        using var left = NativeImageModel.Load(a);
        using var right = NativeImageModel.Load(b);
        Assert.Equal(left.Generate("sun", 8, 8, 19).Pixels, right.Generate("sun", 8, 8, 19).Pixels);
    }

    [Theory]
    [InlineData("denoiser_block", "q", "fixed")]
    [InlineData("conditioner", "layers", "fixed.")]
    [InlineData("decoder", "stage_resnet", "up.{i}.block")]
    [InlineData("decoder", "stage_resnet", "up.block.{j}")]
    [InlineData("decoder", "stage_resnet", "{i}.{i}.{j}")]
    public void InvalidIndexPatternIsRejectedBeforeInventoryLookup(string group, string role, string pattern)
    {
        var roles = new JsonObject { [group] = new JsonObject { [role] = new JsonArray(pattern) } };
        Assert.Throws<ImagePlanException>(() => ImagePlanner.Judge(null!, _ => throw new Exception(), roles.Deserialize<JsonElement>()));
    }

    [Theory]
    [InlineData("gap")]
    [InlineData("count")]
    [InlineData("projection")]
    [InlineData("attention")]
    [InlineData("axes")]
    [InlineData("activation")]
    [InlineData("modulation")]
    [InlineData("decoder")]
    public void InvalidCheckpointRejectedAtImport(string problem)
    {
        using var temp = new TempDir();
        Assert.Throws<ImagePlanException>(() => Import(temp.Path, quantise: false, mutate: (dir, config, items) =>
        {
            if (problem == "decoder" && dir == "vae") items.RemoveAll(t => t.Name.EndsWith("1.resnets.0.conv2.bias"));
            if (dir != "transformer") return;
            switch (problem)
            {
                case "gap":
                    var q = items.Single(t => t.Name.EndsWith("to_q.weight"));
                    items.Add(q with { Name = q.Name.Replace(".0.", ".2.") });
                    break;
                case "count": config["num_layers"] = 2; break;
                case "attention": config["causal_condition"] = false; break;
                case "axes": config["axes_dims_rope"] = new JsonArray(4, 4); break;
                case "activation": config["hidden_act"] = "gelu"; break;
                case "projection": items.Single(t => t.Name.EndsWith("to_k.weight")).Shape[0] = 8;
                    items.Single(t => t.Name.EndsWith("to_k.weight")).Shape[1] = 32; break;
                case "modulation": items.Single(t => t.Name == "modulation.1.weight").Shape[0] = 32;
                    items.Single(t => t.Name == "modulation.1.weight").Shape[1] = 128; break;
            }
        }));
    }

    [Fact]
    public void PersistedPlanIsCheckedAgainstInventory()
    {
        using var temp = new TempDir();
        string path = Import(temp.Path);
        string file = Path.Combine(path, "system_graph.json");
        var graph = JsonNode.Parse(File.ReadAllText(file))!;
        graph["image"]!["plan"]!["denoiser"]!["layers"] = 2;
        File.WriteAllText(file, graph.ToJsonString());
        Assert.Throws<ImageException>(() => NativeImageModel.Load(path));
    }

    [Fact]
    public async Task NativeNvfp4RoundTrip()
    {
        using var temp = new TempDir();
        string path = Import(temp.Path);
        using var container = Vindex3Container.Open(path);
        Assert.True(container.VerifyIntegrity().Ok);
        var pipeline = container.Graph!.Image!;
        Assert.Equal(new float[] { 1, .75f, .25f, 0 }, ImageFlow.Schedule(pipeline));
        Assert.NotNull(pipeline.Plan);
        using var store = container.CreateOperandStore();
        Assert.Contains(store.TensorNames(ImagePipeline.Flow), n => store.RawFp4LayoutOf(ImagePipeline.Flow, n) is { Mxfp4: false });
        using var engine = NativeImageModel.Load(path);
        Assert.Contains("NVFP4", engine.Quantization);
        var image = engine.Generate("sun", 8, 8, 19);
        Assert.Equal((8, 8), (image.Width, image.Height));
        Assert.NotEqual(image.Pixels, engine.Generate("rain", 8, 8, 19).Pixels);
        Assert.NotEqual(image.Pixels, engine.Generate("sun", 8, 8, 20).Pixels);
        Assert.Throws<ImageException>(() => engine.Generate("sun", 6, 8, 19));
        Assert.Throws<OperationCanceledException>(() => engine.Generate("sun", 8, 8, 19, new CancellationToken(true)));

        await using var app = ServerApp.Build(Array.Empty<ModelHost>(),
            new ServerSettings { Images = new NativeImageBackend("native=" + path) });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        using var http = new HttpClient { BaseAddress = new Uri(app.Urls.First()) };
        using var response = await http.PostAsJsonAsync("/v1/images/generations",
            new { model = "native", prompt = "sun", size = "8x8", seed = 19 });
        response.EnsureSuccessStatusCode();
        var json = await response.Content.ReadFromJsonAsync<JsonObject>();
        var png = Convert.FromBase64String(json!["data"]![0]!["b64_json"]!.ToString());
        var rgb = ImageFile.Read(png);
        Assert.Equal((8, 8), (rgb.Width, rgb.Height));
        Assert.Equal(image.Pixels, rgb.Pixels);
        await app.StopAsync();
    }

    [Fact]
    public void PlanHoldsResolvedNamesAndConventionProvenance()
    {
        using var temp = new TempDir();
        using var container = Vindex3Container.Open(Import(temp.Path, quantise: false));
        var plan = container.Graph!.Image!.Plan!;
        Assert.Equal("model.language_model.embed_tokens", plan.Conditioner.Embedding);
        Assert.Equal("model.language_model.layers.{i}.self_attn.q_proj", plan.Conditioner.Roles[TensorRoles.Q]);
        Assert.Equal("transformer_blocks.{i}.img_mlp.gate_layer", plan.Denoiser.Block["ffn_gate"]);
        Assert.Equal(1, plan.Denoiser.Layers);
        Assert.Equal((2, 1, 2, "gamma"), (plan.Decoder.Stages, plan.Decoder.Resnets, plan.Decoder.Scale, plan.Decoder.NormGain));
        Assert.StartsWith("family-conventions.json[", plan.Provenance["prompt_template"]);
        // A container judged on load (no stored plan) reaches the same plan.
        using var store = container.CreateOperandStore();
        var judged = ImagePlanner.Judge(container.Graph.Image with { Plan = null }, id => store.TensorNames(id));
        Assert.Equal(plan.Denoiser.Block, judged.Denoiser.Block);
        Assert.Equal(plan.Decoder.Tensors, judged.Decoder.Tensors);
    }

    [Fact]
    public void DefaultQuantiseRoundsAnImagePipelineWithoutCalibration()
    {
        using var temp = new TempDir();
        string source = Import(temp.Path, quantise: false), packed = Path.Combine(temp.Path, "default");
        // The default rounding is GPTQ, which needs a text run; an image pipeline takes the scale search.
        var report = QuantiseContainer.Transform(source, packed, new QuantiseOptions(Fp4Format.Nvfp4));
        Assert.True(report.Quantised > 0);
        using (var container = Vindex3Container.Open(packed))
        {
            Assert.NotNull(container.Graph!.Image!.Plan);
            using var store = container.CreateOperandStore();
            // Convolutions are 4-D and stay as stored.
            Assert.Null(store.RawFp4LayoutOf(ImagePipeline.Codec, "decoder.conv_in.weight"));
        }
        using var engine = NativeImageModel.Load(packed);
        var image = engine.Generate("sun", 8, 8, 3);
        Assert.Equal(8 * 8 * 3, image.Pixels.Length);
    }

    [Fact]
    public void UnknownDenoiserImportsButCannotGenerate()
    {
        using var temp = new TempDir();
        string path = Import(temp.Path, "OtherTransformer", quantise: false);
        using (var c = Vindex3Container.Open(path)) Assert.Null(c.Graph!.Image!.Plan);
        Assert.Contains("OtherTransformer", Assert.Throws<ImageException>(() => NativeImageModel.Load(path)).Message);
    }

    [Fact]
    public void EulerUsesSignedSigmaDifference()
    {
        float[] sample = [1, 2];
        ImageFlow.Step(sample, [2, -4], .75f, .25f);
        Assert.Equal(new float[] { 0, 4 }, sample);
    }

    [Fact]
    public void JointAttentionUsesCausalTextAndBidirectionalImage()
    {
        using var temp = new TempDir();
        string path = Import(temp.Path, quantise: false);
        Assert.True(NativeImageBackend.IsImageContainer(path));
        using var container = Vindex3Container.Open(path);
        using var store = container.CreateOperandStore();
        using var ops = new ImageOps(store, ImagePipeline.Flow, action => action(), default);
        // All scores are zero, hence each row averages exactly its visible keys.
        float[] q = new float[4 * 32], v = new float[q.Length];
        for (int i = 0; i < v.Length; i++) v[i] = 2 * (i / 32) + 1;
        var output = ops.Attention(q, q, v, 1, 1, 32, 2);
        Assert.Equal(1f, output[0], 4);
        Assert.Equal(2f, output[32], 4);
        Assert.Equal(4f, output[64], 4);
        Assert.Equal(4f, output[96], 4);
    }

    [Fact]
    public void AttentionMatchesHostReferenceWithGroupedHeadsAndMask()
    {
        using var temp = new TempDir();
        using var container = Vindex3Container.Open(Import(temp.Path, quantise: false));
        using var store = container.CreateOperandStore();
        using var ops = new ImageOps(store, ImagePipeline.Flow, action => action(), default);
        const int n = 700, heads = 4, kv = 2, dim = 32, prefix = 120;
        var random = new Random(9);
        float[] Fill(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        float[] q = Fill(n * heads * dim), k = Fill(n * kv * dim), v = Fill(n * kv * dim);
        int before = ImageOps.DeviceAttentionCalls;
        var output = ops.Attention(q, k, v, heads, kv, dim, prefix);
        if (CudaShim.Enabled) Assert.True(ImageOps.DeviceAttentionCalls > before, "expected the device attention entry");
        float scale = 1 / MathF.Sqrt(dim), worst = 0;
        for (int row = 0; row < n; row++)
        for (int h = 0; h < heads; h++)
        {
            int g = h / (heads / kv), visible = row < prefix ? row + 1 : n;
            var p = new double[visible];
            double max = double.NegativeInfinity, sum = 0;
            for (int j = 0; j < visible; j++)
            {
                double dot = 0;
                for (int d = 0; d < dim; d++) dot += q[(row * heads + h) * dim + d] * k[(j * kv + g) * dim + d];
                max = Math.Max(max, p[j] = dot * scale);
            }
            for (int j = 0; j < visible; j++) sum += p[j] = Math.Exp(p[j] - max);
            for (int d = 0; d < dim; d++)
            {
                double want = 0;
                for (int j = 0; j < visible; j++) want += p[j] / sum * v[(j * kv + g) * dim + d];
                worst = Math.Max(worst, MathF.Abs((float)want - output[(row * heads + h) * dim + d]));
            }
        }
        // The device path computes scores and probabilities in FP16.
        Assert.True(worst < 5e-3f, $"max error {worst}");
    }

    [Fact]
    public void JointInputSupportsZeroCenteredWeights()
    {
        var output = ImageOps.Norm([3, 4], 2, 0, [0, 1], offset: 1);
        Assert.Equal(3 / MathF.Sqrt(12.5f), output[0], 5);
        Assert.Equal(8 / MathF.Sqrt(12.5f), output[1], 5);
    }

    private sealed class Fixture : IImageBackend
    {
        public string Id => "fixture";
        public string Quantization => "NVFP4";
        public ImageRequest? Last { get; private set; }
        public static readonly byte[] Png = Convert.FromBase64String(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=");

        public Task<byte[]> GeneratePngAsync(ImageRequest request, CancellationToken cancel)
        {
            Last = request;
            return Task.FromResult(Png);
        }
    }

    [Fact]
    public void ImageWeightsAreScopedToComponentAndEvictedUnderPressure()
    {
        int frees = 0;
        bool available = true;
        // Count device turns without dereferencing synthetic handles.
        using var cache = new ImageWeightCache(_ => frees++, () => available);
        var weights = cache.Rent("encoder", default);
        weights.Packed["projection"] = (1, 32, 32, 1);
        cache.Return("encoder", weights);
        Assert.NotSame(weights, cache.Rent("decoder", default));
        Assert.Same(weights, cache.Rent("encoder", default));
        cache.Return("encoder", weights);
        Assert.Equal(0, frees);
        available = false;
        Assert.NotSame(weights, cache.Rent("encoder", default));
        Assert.Equal(1, frees);
        cache.Dispose();
        Assert.Throws<ObjectDisposedException>(() => cache.Rent("encoder", default));
    }

    [Fact]
    public async Task ForegroundReleasesIdleWeightsAndActiveOwnerYieldsSafely()
    {
        int frees = 0;
        using var cache = new ImageWeightCache(_ => Interlocked.Increment(ref frees), () => true);
        var active = cache.Rent("flow", default);
        active.Dense["projection"] = (1, 32, 32);
        var idle = cache.Rent("encoder", default);
        idle.Packed["projection"] = (2, 32, 32, 1);
        cache.Return("encoder", idle);
        using var chat = cache.Suspend();
        using var speech = cache.Suspend();
        Assert.Equal(1, frees);
        Assert.Equal(1, active.Count);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        var resume = Task.Run(() => cache.Yield(active, timeout.Token));
        while (Volatile.Read(ref frees) < 2) await Task.Delay(1, timeout.Token);
        speech.Dispose();
        Assert.False(resume.IsCompleted);
        Assert.ThrowsAny<OperationCanceledException>(() => cache.Rent("flow", new CancellationToken(true)));
        chat.Dispose();
        await resume;
        Assert.Equal(0, active.Count);
        Assert.Equal(2, frees);
    }

    [Fact]
    public async Task ForegroundCanStartBeforeDeviceCleanupFinishes()
    {
        using var finish = new ManualResetEventSlim(false);
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var cache = new ImageWeightCache(_ =>
        {
            started.TrySetResult();
            Assert.True(finish.Wait(TimeSpan.FromSeconds(5)));
        }, () => true);
        var idle = cache.Rent("flow", default);
        idle.Dense["projection"] = (1, 32, 32);
        cache.Return("flow", idle);
        try
        {
            using (cache.Suspend(background: true))
                await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
            using var cancel = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));
            Assert.ThrowsAny<OperationCanceledException>(() => cache.Rent("flow", cancel.Token));
        }
        finally { finish.Set(); }
        Assert.NotSame(idle, cache.Rent("flow", default));
        Assert.Equal(0, idle.Count);
    }

    [Fact]
    public async Task ImagesWaitForForegroundAndRespectCancellation()
    {
        var queue = new ImageQueue();
        var backend = new Fixture();
        var request = new ImageRequest("test", "1x1", null);
        using var cancel = new CancellationTokenSource();
        Task<byte[]> pending;
        using (queue.Foreground())
        {
            var first = queue.Run(backend, request, cancel.Token);
            cancel.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => first);
            pending = queue.Run(backend, request, default);
            Assert.False(pending.IsCompleted);
            Assert.Null(backend.Last);
        }
        Assert.Equal(Fixture.Png, await pending.WaitAsync(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public async Task DiscoverValidateAndGenerate()
    {
        var backend = new Fixture();
        await using var app = ServerApp.Build(Array.Empty<ModelHost>(), new ServerSettings("key") { Images = backend });
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();
        using var http = new HttpClient { BaseAddress = new Uri(app.Urls.First()) };
        const string path = "/v1/images/generations";
        Assert.Equal(HttpStatusCode.Unauthorized, (await http.PostAsJsonAsync(path, new { })).StatusCode);
        http.DefaultRequestHeaders.Authorization = new("Bearer", "key");
        var list = await http.GetFromJsonAsync<JsonObject>("/v1/models");
        Assert.Equal("images.generations", list!["data"]![0]!["capabilities"]![0]!.ToString());
        var model = await http.GetFromJsonAsync<JsonObject>("/v1/models/fixture");
        Assert.Equal("NVFP4", model!["quantization"]!.ToString());
        Assert.Equal(HttpStatusCode.BadRequest, (await http.PostAsJsonAsync(path, new { prompt = " " })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await http.PostAsJsonAsync(path, new { prompt = "x", size = "0x1" })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await http.PostAsJsonAsync(path, new { prompt = "x", model = "missing" })).StatusCode);
        Assert.Null(backend.Last);
        using var reply = await http.PostAsJsonAsync(path, new { model = "fixture", prompt = "sun", size = "1x1", seed = 7 });
        reply.EnsureSuccessStatusCode();
        var result = await reply.Content.ReadFromJsonAsync<JsonObject>();
        Assert.Equal(Fixture.Png, Convert.FromBase64String(result!["data"]![0]!["b64_json"]!.ToString()));
        Assert.Equal(new ImageRequest("sun", "1x1", 7), backend.Last);
        await app.StopAsync();
    }
}
