using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>What <see cref="Attach"/> added to a container.</summary>
public sealed record AttachReport(string Container, IReadOnlyList<string> Objects, int Tensors, long PayloadBytes, IReadOnlyList<string> Notes);

/// <summary>
/// Adds a part to a container that is there already, beside what it holds: a drafter that reads
/// the model's caches. Only new segments are written; the model's own are not touched, and the
/// index and graph are replaced once the segments are whole.
/// </summary>
public static partial class Attach
{
    private const string DrafterComponent = "drafter";

    /// <summary>The drafter's matrices that a 4-bit copy rounds.</summary>
    internal static bool DrafterMatrix(string name) =>
        name is "pre_projection.weight" or "post_projection.weight" or "embed_tokens.weight" ||
        (name.StartsWith("layers.", StringComparison.Ordinal) && name.EndsWith("_proj.weight", StringComparison.Ordinal));

    /// <summary>
    /// Adds an assistant checkpoint (Gemma 4's) as the container's drafter, replacing one it
    /// has. <paramref name="format"/> rounds its matrices to 4 bits; null keeps them as stored.
    /// </summary>
    public static AttachReport Drafter(string containerDir, string checkpointDir, Fp4Format? format)
    {
        using var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(checkpointDir, "config.json")));
        var root = config.RootElement;
        string type = Str(root, "model_type") ?? "";
        if (!type.StartsWith("gemma4", StringComparison.Ordinal) || !type.EndsWith("assistant", StringComparison.Ordinal))
        {
            throw new MergeException($"'{checkpointDir}' is a '{type}' checkpoint, not a drafter this build attaches (gemma4_assistant)");
        }
        var text = root.GetProperty("text_config");
        if (root.TryGetProperty("use_ordered_embeddings", out var ordered) && ordered.ValueKind == JsonValueKind.True)
        {
            throw new MergeException("the drafter's head is clustered (use_ordered_embeddings), which this build does not run");
        }
        int layers = text.GetProperty("num_hidden_layers").GetInt32();
        if (Int(text, "num_kv_shared_layers") != layers)
        {
            throw new MergeException("the drafter has layers with caches of their own, which this build does not run");
        }
        if (Int(text, "hidden_size_per_layer_input") is > 0 || (text.TryGetProperty("enable_moe_block", out var moe) && moe.ValueKind == JsonValueKind.True) ||
            (text.TryGetProperty("final_logit_softcapping", out var cap) && cap.ValueKind == JsonValueKind.Number))
        {
            throw new MergeException("the drafter has per-layer inputs, experts or a logit softcap, which this build does not run");
        }
        var spans = text.GetProperty("layer_types").EnumerateArray().Select(t => t.GetString()!).ToList();
        long window = Int(text, "sliding_window") ?? 0;

        using var container = Vindex3Container.Open(containerDir);
        var graph = container.Graph ?? throw new MergeException("the container records no system graph");
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        if (Int(root, "backbone_hidden_size") != plan.HiddenSize || Int(text, "vocab_size") != plan.Output?.VocabSize)
        {
            throw new MergeException($"the drafter is for a model {Int(root, "backbone_hidden_size")} wide with {Int(text, "vocab_size")} tokens; " +
                                     $"this one is {plan.HiddenSize} wide with {plan.Output?.VocabSize}");
        }
        SameAsTarget(container, text);

        var policies = new List<AttentionLayerPolicy>();
        for (int i = 0; i < layers; i++)
        {
            bool sliding = spans[i] == "sliding_attention";
            int source = plan.Layers.FindLastIndex(l => l.Attention is { } a && (a.Window is not null) == sliding);
            if (source < 0)
            {
                throw new MergeException($"the drafter's layer {i} ({spans[i]}) reads a cache the model has no layer for");
            }
            var attn = plan.Layers[source].Attention!;
            if (sliding && attn.Window != window)
            {
                throw new MergeException($"the drafter's window is {window}, the model's {attn.Window}");
            }
            policies.Add(new AttentionLayerPolicy
            {
                Operator = LayerOperators.Softmax,
                Span = sliding ? AttentionSpan.Sliding : AttentionSpan.Full,
                Window = sliding ? window : null,
                Position = attn.Position,
                Geometry = new HeadGeometry { HeadDim = attn.HeadDim, NumKvHeads = attn.NumKvHeads },
            });
        }

        using var inventory = HfInventory.Open(checkpointDir);
        int hidden = text.GetProperty("hidden_size").GetInt32();
        var tensors = new List<NamedTensorData>();
        int rounded = 0;
        foreach (string name in inventory.TensorNames.OrderBy(n => n, StringComparer.Ordinal))
        {
            var info = inventory.Get(name);
            string relative = name.StartsWith("model.", StringComparison.Ordinal) ? name["model.".Length..] : name;
            if (format is { } fp4 && DrafterMatrix(relative) && info.Shape.Length == 2 && info.Shape[1] % 32 == 0)
            {
                var values = BitPattern.WidenToF32(info.Dtype, inventory.ReadBytes(name));
                tensors.AddRange(QuantiseContainer.Quantise(relative, values, (int)info.Shape[0], (int)info.Shape[1], fp4));
                rounded++;
                continue;
            }
            tensors.Add(new NamedTensorData
            {
                Name = relative, Dtype = info.Dtype, Shape = info.Shape,
                Source = (offset, count) => inventory.ReadBytes(name, offset, count), SourceLength = info.DataLength,
            });
        }
        var component = new Component
        {
            Id = DrafterComponent, Role = ComponentRole.Drafter, SourceArtifact = "model", NumLayers = layers, HiddenSize = hidden, Attention = policies,
        };
        var obj = new LogicalObject
        {
            Id = DrafterPlan.Stack, Component = DrafterComponent, Kind = ObjectKind.DecoderStack,
            SourceBindings = [new SourceBinding { Artifact = "model", TensorPrefix = "model", Tensors = tensors.Count, Bytes = tensors.Sum(t => t.PayloadLength) }],
            Representations = [new Representation { Encoding = Encoding(container), Fidelity = format is null ? Fidelity.Canonical : Fidelity.Approximate }],
        };
        store.Dispose();
        return Write(containerDir, container, [component], [(obj, tensors)],
            [$"{layers}-layer drafter, {hidden} wide: {tensors.Count} tensors" + (format is null ? "" : $", {rounded} matrices to {format}")]);
    }

    private const string BlockDrafterComponent = "block_drafter";

    /// <summary>The block drafter's matrices that a 4-bit copy rounds (its pair table stays as stored).</summary>
    internal static bool BlockDrafterMatrix(string name) =>
        name is "fc.weight" or "candidate_selector.hidden_projection.weight" ||
        (name.StartsWith("layers.", StringComparison.Ordinal) && name.EndsWith(".weight", StringComparison.Ordinal) &&
         (name.Contains("_proj.", StringComparison.Ordinal) || name.Contains(".kernel_projection.", StringComparison.Ordinal)));

    /// <summary>Whether a checkpoint is a block drafter's (a DFlash 2 draft model's config).</summary>
    public static bool IsBlockDrafter(string checkpointDir)
    {
        string path = Path.Combine(checkpointDir, "config.json");
        if (!File.Exists(path))
        {
            return false;
        }
        using var config = JsonDocument.Parse(File.ReadAllBytes(path));
        return config.RootElement.TryGetProperty("dflash_config", out var d) && d.ValueKind == JsonValueKind.Object;
    }

    /// <summary>
    /// Adds a block drafter (a DFlash 2 draft model) as the container's, replacing one it has: it
    /// taps the mixer input of the layer after each of its target layers, keeps caches of its own
    /// and reads the model's embedding and head. <paramref name="format"/> rounds its projections
    /// to 4 bits; null keeps them as stored.
    /// </summary>
    public static AttachReport BlockDrafter(string containerDir, string checkpointDir, Fp4Format? format)
    {
        using var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(checkpointDir, "config.json")));
        var root = config.RootElement;
        var dc = root.TryGetProperty("dflash_config", out var dcv) && dcv.ValueKind == JsonValueKind.Object
            ? dcv : throw new MergeException($"'{checkpointDir}' is not a block drafter's checkpoint (no dflash_config)");
        void Refuse(bool bad, string what)
        {
            if (bad)
            {
                throw new MergeException($"the drafter {what}, which this build does not run");
            }
        }
        double Num(JsonElement e, string name, double fallback) => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : fallback;
        bool Set(JsonElement e, string name) => e.TryGetProperty(name, out var v) && v.ValueKind is not (JsonValueKind.Null or JsonValueKind.False);
        Refuse(Num(dc, "output_multiplier", 1.0) != 1.0, "scales its output");
        Refuse(Set(dc, "final_logit_softcapping") || Set(dc, "projector_type") || Set(dc, "attention_value_scale"), "caps its logits, projects its taps another way or scales its values");
        Refuse(Set(dc, "attention_sink_bias") || Set(root, "attention_sink_bias") || Set(root, "attention_bias"), "has attention biases or sinks");
        Refuse((Str(dc, "attention_mode") ?? "gqa") != "gqa" || (Str(root, "hidden_act") ?? "silu") != "silu", "is not GQA attention and a SiLU MLP");
        Refuse(Int(dc, "conv_kernel_size") != 2, "has convolutions of other than two taps");
        Refuse(Set(root, "use_gemma_norm"), "scales its norms by one more than their weights");
        Refuse(root.TryGetProperty("is_causal", out var causal) && causal.ValueKind == JsonValueKind.False, "attends both ways within a block");
        Refuse(Num(root, "partial_rotary_factor", 1.0) != 1.0, "turns only part of each head");
        if (root.TryGetProperty("rope_scaling", out var rs) && rs.ValueKind == JsonValueKind.Object)
        {
            Refuse((Str(rs, "rope_type") ?? "default") != "default", "scales its rotary positions");
        }
        Refuse(root.TryGetProperty("is_neox_style", out var neox) && neox.ValueKind == JsonValueKind.False, "turns interleaved pairs");
        int layers = root.GetProperty("num_hidden_layers").GetInt32();
        if (root.TryGetProperty("layer_types", out var types))
        {
            Refuse(types.EnumerateArray().Any(t => t.GetString() != "sliding_attention"), "has layers that are not windowed");
        }
        double theta = Num(root, "rope_theta", 0);
        if (theta <= 0 && root.TryGetProperty("rope_parameters", out var rp))
        {
            theta = Num(rp, "rope_theta", 0);
        }
        Refuse(theta <= 0, "gives no rotary base");

        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        int hidden = root.GetProperty("hidden_size").GetInt32();
        if (hidden != plan.HiddenSize || Int(root, "vocab_size") != plan.Output?.VocabSize)
        {
            throw new MergeException($"the drafter is for a model {hidden} wide with {Int(root, "vocab_size")} tokens; " +
                                     $"this one is {plan.HiddenSize} wide with {plan.Output?.VocabSize}");
        }
        var targets = dc.GetProperty("target_layer_ids").EnumerateArray().Select(t => t.GetInt32()).ToList();
        if (targets.Count == 0 || targets.Any(t => t < 0 || t + 1 >= plan.Layers.Count))
        {
            throw new MergeException($"the drafter's target layers {string.Join(", ", targets)} do not fit a model of {plan.Layers.Count}");
        }
        int headDim = Int(root, "head_dim") ?? hidden / root.GetProperty("num_attention_heads").GetInt32();
        var policy = new BlockDraftPolicy
        {
            Block = Int(dc, "block_size") ?? root.GetProperty("block_size").GetInt32(),
            MaskToken = dc.GetProperty("mask_token_id").GetInt32(),
            // A target layer's completed output is what the layer after it reads.
            TapLayers = targets.Select(t => t + 1).ToList(),
            Window = root.GetProperty("sliding_window").GetInt32(),
            Heads = root.GetProperty("num_attention_heads").GetInt32(),
            KvHeads = root.GetProperty("num_key_value_heads").GetInt32(),
            HeadDim = headDim,
            Intermediate = root.GetProperty("intermediate_size").GetInt32(),
            RopeTheta = theta,
            NormEps = Num(root, "rms_norm_eps", 1e-6),
            ConvGroup = dc.GetProperty("conv_group_size").GetInt32(),
            TopK = dc.GetProperty("selector_top_k").GetInt32(),
            Rank = dc.GetProperty("selector_rank").GetInt32(),
        };

        using var inventory = HfInventory.Open(checkpointDir);
        var tensors = new List<NamedTensorData>();
        int rounded = 0;
        foreach (string name in inventory.TensorNames.OrderBy(n => n, StringComparer.Ordinal))
        {
            var info = inventory.Get(name);
            string relative = name.StartsWith("model.", StringComparison.Ordinal) ? name["model.".Length..] : name;
            if (format is { } fp4 && BlockDrafterMatrix(relative) && info.Shape.Length == 2 && info.Shape[1] % 32 == 0)
            {
                var values = BitPattern.WidenToF32(info.Dtype, inventory.ReadBytes(name));
                tensors.AddRange(QuantiseContainer.Quantise(relative, values, (int)info.Shape[0], (int)info.Shape[1], fp4));
                rounded++;
                continue;
            }
            tensors.Add(new NamedTensorData
            {
                Name = relative, Dtype = info.Dtype, Shape = info.Shape,
                Source = (offset, count) => inventory.ReadBytes(name, offset, count), SourceLength = info.DataLength,
            });
        }
        var component = new Component
        {
            Id = BlockDrafterComponent, Role = ComponentRole.Drafter, SourceArtifact = "model", NumLayers = layers, HiddenSize = hidden, BlockDraft = policy,
        };
        var obj = new LogicalObject
        {
            Id = BlockDrafterPlan.Stack, Component = BlockDrafterComponent, Kind = ObjectKind.DecoderStack,
            SourceBindings = [new SourceBinding { Artifact = "model", TensorPrefix = "model", Tensors = tensors.Count, Bytes = tensors.Sum(t => t.PayloadLength) }],
            Representations = [new Representation { Encoding = Encoding(container), Fidelity = format is null ? Fidelity.Canonical : Fidelity.Approximate }],
        };
        store.Dispose();
        return Write(containerDir, container, [component], [(obj, tensors)],
            [$"{layers}-layer block drafter, blocks of {policy.Block}, tapping layers {string.Join(", ", policy.TapLayers)}: {tensors.Count} tensors" +
             (format is null ? "" : $", {rounded} matrices to {format}")]);
    }

    /// <summary>The object and component a model's own drafter is kept in.</summary>
    public const string MtpStack = "mtp.stack", MtpComponent = "mtp";

    /// <summary>
    /// Adds a drafter that is a projector alone, fitted for this model: it reads the final-normed
    /// hidden state at one position beside the embedding of the next token, and its output goes
    /// through a copy of the final norm to the model's head. <paramref name="projector"/> is
    /// [hidden, 2 × hidden], the embedding's columns first. It has no layer and keeps no cache.
    /// <paramref name="normScale"/> scales the gain of the drafter's own last norm, which scales its
    /// logits and so how sure it is of a choice, not the choice.
    /// A drafter the container has already is replaced only when <paramref name="replace"/> says so.
    /// </summary>
    public static AttachReport LinearDrafter(string containerDir, float[] projector, float normScale, bool replace)
    {
        var container = Vindex3Container.Open(containerDir);
        var store = container.CreateOperandStore();
        try
        {
            var plan = Planner.Plan(container, "target", store);
            int hidden = plan.HiddenSize;
            if (projector.Length != 2L * hidden * hidden)
            {
                throw new MergeException($"the projector holds {projector.Length} values; a model {hidden} wide takes {2L * hidden * hidden}");
            }
            bool has = store.ContainsTensor(MtpStack, "fc.weight") || store.ContainsTensor(DrafterPlan.Stack, "embed_tokens.weight");
            if (has && !replace)
            {
                throw new MergeException("the container has a drafter already; --replace puts this one in its place");
            }
            var finalNorm = plan.RequireFinalNorm("a fitted drafter");
            var normRef = finalNorm.Weight;
            var norm = store.Resolve(normRef.ObjectId, normRef.TensorName);
            // The gain the norm applies is its weight plus an offset; it is the sum that is scaled.
            var scaledGain = BitPattern.WidenToF32(norm.Dtype, norm.Payload);
            for (int i = 0; i < scaledGain.Length; i++)
            {
                scaledGain[i] = normScale * (scaledGain[i] + finalNorm.WeightOffset) - finalNorm.WeightOffset;
            }
            var scaledBytes = new byte[scaledGain.Length * 4];
            Buffer.BlockCopy(scaledGain, 0, scaledBytes, 0, scaledBytes.Length);
            var bytes = new byte[projector.Length * 4L];
            Buffer.BlockCopy(projector, 0, bytes, 0, bytes.Length);
            var tensors = new List<NamedTensorData>
            {
                new() { Name = "fc.weight", Dtype = Dtype.F32, Shape = [hidden, 2L * hidden], Data = bytes },
            };
            tensors.Add(new NamedTensorData { Name = "norm.weight", Dtype = Dtype.F32, Shape = norm.Shape, Data = scaledBytes });
            foreach (string name in new[] { "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight" })
            {
                tensors.Add(new NamedTensorData { Name = name, Dtype = norm.Dtype, Shape = norm.Shape, Data = norm.Payload });
            }
            var component = new Component { Id = MtpComponent, Role = ComponentRole.Drafter, SourceArtifact = "mtp", NumLayers = 0, HiddenSize = hidden };
            var obj = new LogicalObject
            {
                Id = MtpStack, Component = MtpComponent, Kind = ObjectKind.DecoderStack,
                SourceBindings = [new SourceBinding { Artifact = "mtp", TensorPrefix = "mtp", Tensors = tensors.Count, Bytes = tensors.Sum(t => t.PayloadLength) }],
                Representations = [new Representation { Encoding = Encoding(container), Fidelity = Fidelity.Canonical }],
            };
            store.Dispose();
            return Write(containerDir, container, [component], [(obj, tensors)], [$"a projector drafter, {hidden} wide, with no layer: {tensors.Count} tensors"]);
        }
        finally
        {
            store.Dispose();
            container.Dispose();
        }
    }

    /// <summary>
    /// Replaces the weights of the drafter a model ships with (its checkpoint's <c>mtp.*</c>
    /// tensors) by those of <paramref name="checkpointDir"/>, a later revision of the same
    /// checkpoint or only the shards of it that hold them. The new segment mirrors the one in
    /// place: the same tensors in the same order, and what is held there at 4 bits is rounded
    /// again the way the container's quantising rounded it (a drafter's weights read no
    /// calibration). Nothing else in the container is read or written.
    /// </summary>
    public static AttachReport Mtp(string containerDir, string checkpointDir)
    {
        const string prefix = "mtp.";
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(containerDir, "index.json")))!.AsObject();
        var reps = index["representations"]!.AsObject();
        var (repId, rep) = reps.FirstOrDefault(r => r.Value?["object"]?.GetValue<string>() == MtpStack);
        if (rep is null)
        {
            throw new MergeException($"'{containerDir}' holds no drafter of its own ({MtpStack}) to replace");
        }
        var quantisation = index["quantisation"] as JsonObject;
        Fp4Format? format = quantisation?["format"]?.GetValue<string>() switch
        {
            "nvfp4" => Fp4Format.Nvfp4,
            "mxfp4" => Fp4Format.Mxfp4,
            _ => null,
        };
        bool nearest = quantisation?["rounding"]?.GetValue<string>() == "nearest";
        string final = Path.Combine(containerDir, rep["segment"]!.GetValue<string>());

        using var inventory = HfInventory.Open(checkpointDir);
        var offered = inventory.TensorNames.Where(n => n.StartsWith(prefix, StringComparison.Ordinal)).ToHashSet(StringComparer.Ordinal);
        if (offered.Count == 0)
        {
            throw new MergeException($"'{checkpointDir}' holds no '{prefix}*' tensors");
        }
        GpuEngine? engine = null;
        SegmentWriteResult result;
        int count, weights = 0, rounded = 0, changed = 0;
        try
        {
            using var old = SegmentFile.Open(final);
            bool Companion(string name) =>
                (name.EndsWith("_scale", StringComparison.Ordinal) && old.Contains(name[..^"_scale".Length])) ||
                (name.EndsWith("_scale_2", StringComparison.Ordinal) && old.Contains(name[..^"_scale_2".Length]));
            var tensors = new List<NamedTensorData>();
            foreach (var t in old.Header.Tensors)
            {
                if (Companion(t.Name))
                {
                    continue;
                }
                string full = prefix + t.Name;
                weights++;
                if (!offered.Remove(full))
                {
                    throw new MergeException($"the checkpoint has no '{full}': its drafter is not the one this container holds");
                }
                var info = inventory.Get(full);
                if (!info.Shape.SequenceEqual(t.Shape))
                {
                    throw new MergeException($"'{full}' is [{string.Join(", ", info.Shape)}] in the checkpoint, [{string.Join(", ", t.Shape)}] in the container");
                }
                if (old.Contains(t.Name + "_scale"))
                {
                    if (format is not { } fp4)
                    {
                        throw new MergeException($"'{t.Name}' is held with block scales, but the container records no 4-bit format");
                    }
                    int rows = checked((int)t.Shape[0]), cols = checked((int)t.Shape[1]);
                    var values = BitPattern.WidenToF32(info.Dtype, inventory.ReadBytes(full));
                    if (!nearest)
                    {
                        engine ??= GpuEngine.ForRounding()
                            ?? throw new MergeException("the container's weights were rounded on the GPU, which is not available");
                    }
                    var written = nearest
                        ? QuantiseContainer.Quantise(t.Name, values, rows, cols, fp4)
                        : QuantiseContainer.Searched(engine!, t.Name, values, rows, cols, fp4, damp: quantisation?["damp"]?.GetValue<double>() ?? 0.01);
                    if (written.Any(w => !old.Contains(w.Name) || !w.Data!.AsSpan().SequenceEqual(old.ReadBytes(w.Name))))
                    {
                        changed++;
                    }
                    tensors.AddRange(written);
                    rounded++;
                    continue;
                }
                if (info.Dtype != DtypeExtensions.FromLabel(t.Dtype))
                {
                    throw new MergeException($"'{full}' is {info.Dtype} in the checkpoint, {t.Dtype} in the container");
                }
                var bytes = inventory.ReadBytes(full);
                if (!bytes.AsSpan().SequenceEqual(old.ReadBytes(t.Name)))
                {
                    changed++;
                }
                tensors.Add(new NamedTensorData { Name = t.Name, Dtype = info.Dtype, Shape = info.Shape, Data = bytes });
            }
            if (offered.Count > 0)
            {
                throw new MergeException($"the checkpoint's drafter has tensors this container's does not ({offered.Order(StringComparer.Ordinal).First()}, …): encode it again");
            }
            count = tensors.Count;
            result = SegmentWriter.Write(final + ".new", old.Header.Representation, tensors);
        }
        finally
        {
            engine?.Dispose();
        }
        File.Move(final + ".new", final, overwrite: true);
        rep["tensor_count"] = count;
        rep["payload_bytes"] = result.PayloadBytes;
        rep["payload_sha256"] = result.PayloadSha256Hex;
        rep["segment_sha256"] = result.SegmentSha256Hex;
        Replace(Path.Combine(containerDir, "index.json"), index.ToJsonString());
        return new AttachReport(containerDir, [MtpStack], count, result.PayloadBytes,
            [$"the model's own drafter: {changed} of {weights} weights differ from those in place" +
             (rounded > 0 ? $", {rounded} rounded to {format} ({(nearest ? "nearest" : "searched scales")})" : "")]);
    }

    /// <summary>Adds a checkpoint's vision tower and projector, as encoding it with them would have.</summary>
    public static AttachReport Vision(string containerDir, string checkpointDir)
    {
        string configPath = Path.Combine(checkpointDir, "config.json");
        var facts = ModelConfig.ReadTextFacts(configPath);
        using var inventory = HfInventory.Open(checkpointDir);
        var spec = ArchMapper.MapToContainerSpec(Path.GetFileName(Path.TrimEndingDirectorySeparator(checkpointDir)), facts, inventory,
            new ArchMapper.EncodeOptions { IncludeVision = true, IncludeMtp = false }, null);
        var objects = spec.SystemGraph.Objects.Where(o => o.Component == "vision" && o.Representations.Count > 0)
            .Select(o => (Object: o, spec.Representations.First(r => r.ObjectId == o.Id).Tensors)).ToList();
        if (objects.Count == 0)
        {
            throw new MergeException($"'{checkpointDir}' has no vision tower");
        }
        using var container = Vindex3Container.Open(containerDir);
        if (container.Index.HiddenSize != facts.HiddenSize)
        {
            throw new MergeException($"the tower is for a model {facts.HiddenSize} wide; this one is {container.Index.HiddenSize} wide");
        }
        var report = Write(containerDir, container, spec.SystemGraph.Components.Where(c => c.Id == "vision").ToList(), objects,
            [$"vision tower and projector: {objects.Sum(o => o.Tensors.Count)} tensors"]);
        foreach (string file in new[] { "processor_config.json", "preprocessor_config.json" })
        {
            string from = Path.Combine(checkpointDir, file), to = Path.Combine(containerDir, file);
            if (File.Exists(from) && !File.Exists(to))
            {
                File.Copy(from, to);
            }
        }
        return report;
    }

    /// <summary>What the drafter shares with the model rather than states: its rotary
    /// embeddings, norm epsilon and activation.</summary>
    private static void SameAsTarget(Vindex3Container container, JsonElement drafter)
    {
        string path = Path.Combine(container.Root, ModelToContainer.SourceConfigFile);
        if (!File.Exists(path))
        {
            return;
        }
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var target = doc.RootElement.TryGetProperty("text_config", out var t) ? t : doc.RootElement;
        foreach (string key in new[] { "rope_parameters", "rms_norm_eps", "hidden_activation" })
        {
            string? a = target.TryGetProperty(key, out var x) ? Canonical(x) : null, b = drafter.TryGetProperty(key, out var y) ? Canonical(y) : null;
            if (a is not null && b is not null && a != b)
            {
                throw new MergeException($"the drafter's {key} is {b}, the model's {a}");
            }
        }
    }

    private static string Canonical(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.Object => "{" + string.Join(",", e.EnumerateObject().OrderBy(p => p.Name, StringComparer.Ordinal).Select(p => p.Name + ":" + Canonical(p.Value))) + "}",
        JsonValueKind.Number => e.GetDouble().ToString("R", System.Globalization.CultureInfo.InvariantCulture),
        _ => e.GetRawText(),
    };

    private static string Encoding(Vindex3Container container) =>
        container.Index.Representations[container.CanonicalRepresentationId("target.decoder_stack")].Encoding;

    /// <summary>Writes the objects' segments, then the index and the graph with them in it.</summary>
    internal static AttachReport Write(string containerDir, Vindex3Container container, IReadOnlyList<Component> components,
        IReadOnlyList<(LogicalObject Object, List<NamedTensorData> Tensors)> objects, IReadOnlyList<string> notes)
    {
        string encoding = Encoding(container);
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(containerDir, "index.json")))!.AsObject();
        string graphFile = Path.Combine(containerDir, container.Index.SystemGraph ?? "system_graph.json");
        var graph = JsonNode.Parse(File.ReadAllText(graphFile))!.AsObject();
        var segments = new List<(string Temporary, string Final)>();
        long bytes = 0;
        int tensorCount = 0;
        void Put(JsonArray list, string id, object value)
        {
            var node = JsonSerializer.SerializeToNode(value, ViJson.Options);
            for (int i = 0; i < list.Count; i++)
            {
                if (list[i]!["id"]!.GetValue<string>() == id)
                {
                    list[i] = node;
                    return;
                }
            }
            list.Add(node);
        }
        foreach (var component in components)
        {
            Put(graph["components"]!.AsArray(), component.Id, component);
        }
        foreach (var (obj, tensors) in objects)
        {
            Put(graph["objects"]!.AsArray(), obj.Id, obj);
            string relative = $"segments/{obj.Id}.bin", final = Path.Combine(containerDir, relative);
            var result = SegmentWriter.Write(final + ".new", $"{obj.Id}@{encoding}", tensors);
            segments.Add((final + ".new", final));
            index["representations"]!.AsObject()[$"{obj.Id}@{encoding}"] = JsonSerializer.SerializeToNode(new RepresentationEntry
            {
                Object = obj.Id, Encoding = encoding, Segment = relative, TensorCount = tensors.Count,
                PayloadBytes = result.PayloadBytes, PayloadSha256 = result.PayloadSha256Hex, SegmentSha256 = result.SegmentSha256Hex,
            }, ViJson.Options);
            index["segments"]!.AsObject()[$"segments/{obj.Id}"] = 1;
            bytes += result.PayloadBytes;
            tensorCount += tensors.Count;
        }
        container.Dispose();
        foreach (var (temporary, final) in segments)
        {
            File.Move(temporary, final, overwrite: true);
        }
        Replace(graphFile, graph.ToJsonString());
        Replace(Path.Combine(containerDir, "index.json"), index.ToJsonString());
        return new AttachReport(containerDir, objects.Select(o => o.Object.Id).ToList(), tensorCount, bytes, notes);
    }

    private static void Replace(string path, string text)
    {
        File.WriteAllText(path + ".new", text);
        File.Move(path + ".new", path, overwrite: true);
    }

    private static string? Str(JsonElement e, string name) => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int? Int(JsonElement e, string name) => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;
}
