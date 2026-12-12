using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Server;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// <c>amql-cli fold</c> (<see cref="ContainerFold"/>): LoRAs added into a container's stored weights as the live merge
/// holds them, Entail adapters attached, everything else byte for byte. On the CPU, with fixtures/qwen-lm-tiny
/// (F32) and a BF16 copy of it.
/// </summary>
[Collection("gpu")]
public sealed class ContainerFoldTests : IDisposable
{
    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string Encode(string name, bool bf16 = false)
    {
        string source = Path.Combine(ServerTests.Hosts.Fixtures, "qwen-lm-tiny");
        if (bf16)
        {
            // The same checkpoint with every matrix stored as BF16.
            string copy = Path.Combine(_dir.Path, name + "-checkpoint");
            Directory.CreateDirectory(copy);
            foreach (var file in Directory.EnumerateFiles(source).Where(f => Path.GetFileName(f) != "model.safetensors"))
                File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
            using var st = SafetensorsFile.Open(Path.Combine(source, "model.safetensors"));
            var tensors = st.TensorNames.Order(StringComparer.Ordinal).Select(n =>
            {
                var info = st.GetTensor(n);
                if (info.Shape.Length != 2)
                    return new TensorPayload { Name = n, Dtype = info.Dtype, Shape = info.Shape, Data = st.ReadBytes(info) };
                var values = st.DecodeF32(info);
                var bytes = new byte[values.Length * 2];
                for (int i = 0; i < values.Length; i++)
                    BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), BitPattern.EncodeBf16(values[i]));
                return new TensorPayload { Name = n, Dtype = Dtype.BF16, Shape = info.Shape, Data = bytes };
            }).ToList();
            SafetensorsWriter.Write(Path.Combine(copy, "model.safetensors"), tensors);
            source = copy;
        }
        string container = Path.Combine(_dir.Path, name);
        ModelToContainer.Encode(source, container, "qwen-lm-tiny");
        return container;
    }

    /// <summary>A LoRA on every down-projection and output projection of the model, large enough to change replies.</summary>
    private string Lora(string container, string name, int seed)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        var targets = store.ObjectIds.SelectMany(o => store.TensorNames(o).Select(t => (Object: o, Tensor: t)))
            .Where(x => x.Tensor.EndsWith("down_proj.weight", StringComparison.Ordinal) || x.Tensor.EndsWith("out_proj.weight", StringComparison.Ordinal) ||
                        x.Tensor.EndsWith("o_proj.weight", StringComparison.Ordinal))
            .Select(x => (x.Object, x.Tensor, Shape: store.TensorInfo(x.Object, x.Tensor).Shape))
            .Select(x => (x.Object, x.Tensor, x.Shape[0], x.Shape[1])).ToList();
        Assert.NotEmpty(targets);
        return AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", name), targets, 4.0, seed);
    }

    /// <summary>An Entail adapter that says "b" once the partner has read a newline: it fires in every chat reply.</summary>
    private string Entail(string container, string name)
    {
        string dir = Path.Combine(_dir.Path, "src", name);
        EntailSparseAdapter.Write("program say_b\nstate x\ntoken \"\\n\" means x = 1\nemit \"b\" when x\n", container, dir);
        return dir;
    }

    private static ComponentOpPlan Plan(Vindex3Container c, OperandStore store) =>
        Planner.Plan(c, c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText).Id, store);

    /// <summary>Every position's logits for a fixed token run, on the managed path.</summary>
    private static float[] Logits(string container, WeightPatch? patch)
    {
        using var c = Vindex3Container.Open(container);
        using var store = c.CreateOperandStore();
        using var session = new DecodeSession(Plan(c, store), store, patch) { AllowGpuEngine = false };
        return session.PrefillLogits([3, 17, 5, 40, 9, 22, 1, 11]).Data.ToArray();
    }

    private static List<int[]> Replies(string container, IReadOnlyList<string>? adapters, IReadOnlyList<LoraSpec>? loras)
    {
        // Given none, a server runs the adapters the container carries (ModelRegistry's loader).
        using var host = ModelHost.Load("m", container, adapters ?? ShippedAdapters.List(container), loras: loras);
        var g = host.Generator!;
        return new[] { "12+34=", "a cat sat", "hello a" }.Select(text =>
            g.Generate(g.EncodePrompt([new ChatMessage("user", text)], enableThinking: false),
                new GenerationParams(8, 0f, 1f, 0, Array.Empty<string>()), null, CancellationToken.None).Tokens.ToArray()).ToList();
    }

    private static Dictionary<string, string> Files(string dir) =>
        Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
            .ToDictionary(f => Path.GetRelativePath(dir, f).Replace('\\', '/'), f => f, StringComparer.Ordinal);

    [Fact]
    public void A_Folded_Lora_And_Entail_Adapter_Serve_As_The_Original_With_Both_Loaded()
    {
        string container = Encode("base");
        string lora = Lora(container, "facts", 3), maths = Entail(container, "maths");
        string folded = Path.Combine(_dir.Path, "folded");
        var report = ContainerFold.Fold(container, [new FoldLora("facts", lora)], [new FoldEntail("maths", maths)], folded);
        Assert.All(report.Tensors, t => Assert.Equal("f32", t.Stored));
        Assert.Equal(["maths"], report.Adapters);

        // Logits: F32 storage holds W + ΔW exactly as the live merge adds it, so they are the same bits.
        var patch = LoraAdapter.Compose([(LoraAdapter.Load(lora, "facts"), 1.0)]);
        float[] live = Logits(container, patch), served = Logits(folded, null), bare = Logits(container, null);
        Assert.Equal(live, served);
        Assert.NotEqual(bare, served);

        // Greedy replies: the folded container with nothing loaded, as the original with both loaded.
        var withBoth = Replies(container, [maths], [new LoraSpec(lora)]);
        Assert.Equal(withBoth, Replies(folded, null, null));
        // Each part counts: without the LoRA, or without the adapter (which says "b" after a newline), replies differ.
        Assert.NotEqual(Replies(container, [maths], null), withBoth);
        Assert.NotEqual(Replies(container, [], [new LoraSpec(lora)]), withBoth);

        using var check = Vindex3Container.Open(folded);
        Assert.True(check.VerifyIntegrity().Ok);
    }

    [Fact]
    public void Everything_But_The_Folded_Tensors_Is_Byte_Identical_And_The_Fold_Is_Recorded()
    {
        string container = Encode("base");
        string lora = Lora(container, "facts", 4), maths = Entail(container, "maths");
        string folded = Path.Combine(_dir.Path, "folded");
        var report = ContainerFold.Fold(container, [new FoldLora("facts", lora, 0.5)], [new FoldEntail("maths", maths)], folded);
        var targets = LoraAdapter.Load(lora).Targets.Select(t => t.Key).ToHashSet();
        Assert.Equal(targets.Order(), report.Tensors.Select(t => t.Key).Order());

        var before = Files(container);
        var after = Files(folded);
        var segments = report.Segments.ToHashSet();
        foreach (var (relative, path) in before)
        {
            if (relative == "index.json" || segments.Contains(relative))
                continue;
            Assert.True(File.ReadAllBytes(path).AsSpan().SequenceEqual(File.ReadAllBytes(after[relative])), $"{relative} differs");
        }
        // The new files are the attached adapter's, byte for byte.
        foreach (var relative in after.Keys.Except(before.Keys))
        {
            Assert.StartsWith("adapters/maths/", relative);
            Assert.Equal(File.ReadAllBytes(Path.Combine(maths, Path.GetFileName(relative))), File.ReadAllBytes(after[relative]));
        }

        // In a rewritten segment, each tensor not folded keeps its bytes; each folded one changed.
        Assert.NotEmpty(segments);
        foreach (var segment in segments)
        {
            using var old = SegmentFile.Open(Path.Combine(container, segment));
            using var now = SegmentFile.Open(Path.Combine(folded, segment));
            Assert.Equal(old.Header.Tensors.Select(t => (t.Name, t.Dtype, string.Join(",", t.Shape))), now.Header.Tensors.Select(t => (t.Name, t.Dtype, string.Join(",", t.Shape))));
            string obj = old.Header.Representation[..old.Header.Representation.IndexOf('@')];
            foreach (var t in old.Header.Tensors)
            {
                bool same = old.ReadBytes(t.Name).AsSpan().SequenceEqual(now.ReadBytes(t.Name));
                Assert.True(same != targets.Contains(obj + "/" + t.Name), $"{obj}/{t.Name}");
            }
        }

        // index.json: as it was but for the rewritten segments' hashes, the adapters list and the record.
        var oldIndex = JsonNode.Parse(File.ReadAllText(Path.Combine(container, "index.json")))!.AsObject();
        var newIndex = JsonNode.Parse(File.ReadAllText(Path.Combine(folded, "index.json")))!.AsObject();
        var fold = Assert.Single(newIndex[ContainerFold.RecordKey]!.AsArray())!;
        var recorded = Assert.Single(fold["loras"]!.AsArray())!;
        Assert.Equal("facts", (string?)recorded["name"]);
        Assert.Equal(0.5, (double)recorded["weight"]!);
        Assert.Equal(LoraFiles.Sha256(lora).ToJsonString(), recorded["sha256"]!.ToJsonString());
        Assert.Equal(AdapterFiles.Sha256Of(lora), (string?)recorded["adapter_sha256"]);
        Assert.Equal(AdapterFiles.Sha256Of(maths), (string?)fold["entail"]![0]!["adapter_sha256"]);
        Assert.Equal("maths", (string?)Assert.Single(fold["entail"]!.AsArray())!["name"]);
        Assert.Equal(targets.Count, fold["tensors"]!.AsObject().Count);
        Assert.Equal("maths", (string?)Assert.Single(newIndex["adapters"]!.AsArray()));
        foreach (var key in new[] { ContainerFold.RecordKey, "adapters" })
            newIndex.Remove(key);
        foreach (var rep in newIndex["representations"]!.AsObject().Concat(oldIndex["representations"]!.AsObject()))
            foreach (var hash in new[] { "payload_bytes", "payload_sha256", "segment_sha256" })
                Assert.NotNull(rep.Value![hash]);
        foreach (var (repId, rep) in oldIndex["representations"]!.AsObject())
        {
            var other = newIndex["representations"]![repId]!;
            bool rewritten = segments.Contains((string)rep!["segment"]!);
            Assert.Equal(rewritten, (string?)rep["segment_sha256"] != (string?)other["segment_sha256"]);
            foreach (var hash in new[] { "payload_bytes", "payload_sha256", "segment_sha256" })
            {
                rep.AsObject()[hash] = null;
                other.AsObject()[hash] = null;
            }
        }
        Assert.True(JsonNode.DeepEquals(oldIndex, newIndex), "index.json differs beyond the fold");
    }

    /// <summary>A BF16-stored matrix is rounded to BF16 after the update is added, exactly as the device engine holds a
    /// live merge; the fold says so, since the managed path holds a live merge unrounded and a near tie can flip there.</summary>
    [Fact]
    public void A_Bf16_Matrix_Is_Rounded_As_The_Device_Holds_The_Live_Merge_And_That_Is_Reported()
    {
        string container = Encode("bf16", bf16: true);
        string lora = Lora(container, "facts", 5);
        string folded = Path.Combine(_dir.Path, "folded");
        var report = ContainerFold.Fold(container, [new FoldLora("facts", lora)], [], folded);
        Assert.All(report.Tensors, t => Assert.Equal("bf16", t.Stored));
        Assert.Contains(report.Notes, n => n.Contains("rounded to BF16") && n.Contains("near tie"));
        var fold = Assert.Single(JsonNode.Parse(File.ReadAllText(Path.Combine(folded, "index.json")))![ContainerFold.RecordKey]!.AsArray())!;
        Assert.All(fold["tensors"]!.AsObject(), t => Assert.Equal("bf16", (string?)t.Value));

        // The stored bits are the device engine's form of the live merge, bit for bit.
        var patch = LoraAdapter.Compose([(LoraAdapter.Load(lora, "facts"), 1.0)])!;
        using (var c = Vindex3Container.Open(container))
        using (var store = c.CreateOperandStore())
        using (var f = Vindex3Container.Open(folded))
        using (var foldedStore = f.CreateOperandStore())
        {
            var live = new WeightLoader(store, patch);
            foreach (var entry in patch.Entries)
            {
                var operand = new OperandRef(entry.ObjectId, entry.TensorName);
                var (bits, f32) = live.DeviceValues(operand, (int)entry.Shape[0], (int)entry.Shape[1]);
                Assert.Null(f32);
                Assert.Equal(bits, foldedStore.ResolveBf16(entry.ObjectId, entry.TensorName).Bits);
            }
        }

        // On the managed path the live merge is unrounded: the logits differ by the rounding alone.
        float[] liveLogits = Logits(container, patch), served = Logits(folded, null);
        double worst = liveLogits.Zip(served, (a, b) => Math.Abs(a - b)).Max();
        double scale = liveLogits.Max(Math.Abs);
        Assert.True(worst > 0, "BF16 rounding should show in the managed path's logits");
        Assert.True(worst <= 2e-2 * scale, $"logits differ by {worst} of {scale}");
    }

    /// <summary>What a commit reports as <c>effective_weights_unchanged</c>: an F32 fold with its LoRA dropped is the
    /// same on both paths; a BF16 fold is the same on the device and not on the managed path, so not unchanged; a LoRA
    /// left on over its own fold, or a container changed, differs on both.</summary>
    [Fact]
    public void Effective_Weights_Are_Compared_On_Both_Paths()
    {
        string f32 = Encode("base"), bf16 = Encode("bf16", bf16: true);
        string lora = Lora(f32, "facts", 8), lora16 = Lora(bf16, "facts16", 8);
        string folded = Path.Combine(_dir.Path, "folded"), folded16 = Path.Combine(_dir.Path, "folded16");
        ContainerFold.Fold(f32, [new FoldLora("facts", lora, 0.5)], [], folded);
        ContainerFold.Fold(bf16, [new FoldLora("facts16", lora16)], [], folded16);

        var same = EffectiveWeights.Compare(f32, [(lora, 0.5)], folded, []);
        Assert.True(same.Unchanged, same.FirstDifference);
        Assert.True(EffectiveWeights.Compare(f32, [], f32, []).Unchanged);

        var rounded = EffectiveWeights.Compare(bf16, [(lora16, 1.0)], folded16, []);
        Assert.True(rounded.Device);
        Assert.False(rounded.Managed);
        Assert.False(rounded.Unchanged);
        Assert.Contains("managed", rounded.FirstDifference);

        var twice = EffectiveWeights.Compare(f32, [(lora, 0.5)], folded, [(lora, 0.5)]);
        Assert.False(twice.Device || twice.Managed);
        var other = EffectiveWeights.Compare(f32, [], folded, []);
        Assert.False(other.Device || other.Managed);
        Assert.Contains("stored bytes", other.FirstDifference);
    }

    [Fact]
    public void What_Cannot_Be_Folded_Is_Refused_And_Nothing_Is_Written()
    {
        string container = Encode("base");
        string lora = Lora(container, "facts", 6), maths = Entail(container, "maths");
        string Out(string name) => Path.Combine(_dir.Path, name);
        string Refusal(IReadOnlyList<FoldLora> l, IReadOnlyList<FoldEntail> e, string to) =>
            Assert.Throws<MergeException>(() => ContainerFold.Fold(container, l, e, to)).Message;

        Assert.Contains("at least one", Refusal([], [], Out("a")));
        Assert.Contains("already exists", Refusal([new FoldLora("facts", lora)], [], container));
        Assert.Contains("inside the container", Refusal([new FoldLora("facts", lora)], [], Path.Combine(container, "x")));
        Assert.Contains("named twice", Refusal([new FoldLora("x", lora)], [new FoldEntail("x", maths)], Out("b")));
        string wrong = AdapterHotSwapTests.WriteLora(Path.Combine(_dir.Path, "src", "wrong"), [("nope", "w", 3, 4)], 1, 1);
        Assert.Contains("LoRA 'wrong'", Refusal([new FoldLora("wrong", wrong)], [], Out("c")));
        Assert.Contains("Entail adapter 'nope'", Refusal([], [new FoldEntail("nope", Path.Combine(_dir.Path, "missing"))], Out("d")));

        // A name the container already carries.
        string carried = Path.Combine(_dir.Path, "carried");
        ContainerFold.Fold(container, [], [new FoldEntail("maths", maths)], carried);
        Assert.Contains("already carries", Assert.Throws<MergeException>(() =>
            ContainerFold.Fold(carried, [], [new FoldEntail("maths", maths)], Out("e"))).Message);

        // A matrix stored in another format (here F16, which no live merge rounds into).
        string f16 = Path.Combine(_dir.Path, "f16");
        CopyWithDtype(container, f16, Dtype.F16);
        string onF16 = Lora(f16, "f16lora", 7);
        Assert.Contains("stored as F16", Assert.Throws<MergeException>(() =>
            ContainerFold.Fold(f16, [new FoldLora("f16lora", onF16)], [], Out("g"))).Message);

        foreach (var name in new[] { "a", "b", "c", "d", "e", "g" })
        {
            Assert.False(Directory.Exists(Out(name)));
            Assert.False(Directory.Exists(Out(name) + ".folding"));
        }
    }

    /// <summary>A copy of a container with every down-projection re-stored in <paramref name="dtype"/>.</summary>
    private static void CopyWithDtype(string from, string to, Dtype dtype)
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
                    return new NamedTensorData { Name = t.Name, Dtype = dtype, Shape = t.Shape, Data = bytes };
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
}
