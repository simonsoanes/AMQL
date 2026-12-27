using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Safetensors;
using Microsoft.Win32.SafeHandles;

namespace Amql.Hf;

/// <summary>
/// Import of <c>FermionResearch/Neutrino-2</c>: the looped architecture of
/// <see cref="Inkling2"/> with its weights compressed into Fermion's own files.
/// This unpacks those files into an ordinary checkpoint directory (safetensors
/// under the looped checkpoint's own <c>model.llm.</c> names, with its config),
/// which <see cref="ModelToContainer.Encode"/> then reads like any other. Nothing
/// after this file knows the model: the runtimes see a looped stack described by
/// the generic surfaces.
/// <para>
/// Two files are read. The server file (<c>FERMV510</c>) holds the tensors:
/// trellis-coded experts, attention matrices as 4- or 5-bit codes, tiered
/// vocabulary tables, and small tensors plain or at 8 bits. Its matrices are
/// stored rotated, and the rotations are not in it. The Apple file
/// (<c>FV51MAC1</c>) lists them as tensors (<c>sg.*</c>, <c>Q.*</c>) beside the
/// model's config, so it supplies both; none of its weights are read.
/// </para>
/// <para>
/// The layout is the two files' own manifests plus the description of the
/// server format in danslo/neutrino2-vulkan (FORMAT.md, MIT), whose converter
/// was compared with Fermion's loader. What that leaves unproven here is listed
/// in docs/neutrino-2.md; <see cref="Options.TransposeQ"/> is the one of them
/// with a switch.
/// </para>
/// </summary>
public static class Neutrino2Import
{
    public const string ServerMagic = "FERMV510";
    public const string RotationMagic = "FV51MAC1";
    public const string ServerFormat = "fermion_v51_wire_v1";

    private const int TileWeights = 576;        // weights in a trellis tile: 144 steps of 4
    private const int TileSteps = 144;
    private const float CodebookScale = 36f;    // table entries are integers over 36

    public sealed record Options
    {
        /// <summary>The dtype decoded matrices are written in (BF16, F16 or F32). Tensors the file
        /// holds plain keep their own.</summary>
        public Dtype MatrixDtype { get; init; } = Dtype.BF16;

        /// <summary>Reads each small orthogonal factor transposed. The rotation file states the factor
        /// but not which way it is applied; the documented way is the default.</summary>
        public bool TransposeQ { get; init; }

        /// <summary>Checks every entry against the SHA-256 its manifest states before decoding.</summary>
        public bool VerifyHashes { get; init; } = true;

        public int Threads { get; init; } = Math.Max(1, Environment.ProcessorCount / 2);

        public Action<string>? Log { get; init; }
    }

    public sealed record Report(string Directory, int Tensors, long PayloadBytes, IReadOnlyList<string> Files, IReadOnlyList<string> Copied);

    /// <summary>Whether <paramref name="path"/> starts with the server file's magic.</summary>
    public static bool IsServerFile(string path) => HasMagic(path, ServerMagic);

    public static bool IsRotationFile(string path) => HasMagic(path, RotationMagic);

    private static bool HasMagic(string path, string magic)
    {
        if (!File.Exists(path))
        {
            return false;
        }
        Span<byte> head = stackalloc byte[8];
        using var f = File.OpenRead(path);
        return f.Read(head) == 8 && head.SequenceEqual(System.Text.Encoding.ASCII.GetBytes(magic));
    }

    // ── unpack ───────────────────────────────────────────────────────────────

    /// <summary>Decodes <paramref name="serverFile"/> with the rotations and config of
    /// <paramref name="rotationFile"/> into <paramref name="outDir"/>: <c>config.json</c> and
    /// safetensors shards in the looped checkpoint's names. The tokenizer, chat template and
    /// licence files beside the server file are copied when they are there.</summary>
    public static Report Unpack(string serverFile, string rotationFile, string outDir, Options? options = null)
    {
        options ??= new Options();
        if (options.MatrixDtype is not (Dtype.BF16 or Dtype.F16 or Dtype.F32))
        {
            throw new ModelConfigException($"matrices are written as BF16, F16 or F32, not {options.MatrixDtype.Label()}");
        }
        using var server = ServerFile.Open(serverFile);
        using var rotations = RotationFile.Open(rotationFile);
        if (options.VerifyHashes)
        {
            options.Log?.Invoke($"checking {server.Entries.Count} entries against the manifest's hashes");
            server.VerifyHashes();
        }
        var shape = ModelShape.Read(rotations.Config);
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = options.Threads };
        var plan = new SortedDictionary<int, List<Planned>>();     // -1: not a layer's
        void Add(int layer, Planned t)
        {
            if (!plan.TryGetValue(layer, out var list))
            {
                plan[layer] = list = new List<Planned>();
            }
            list.Add(t);
        }

        const string p = Inkling2.Prefix;
        float[] expertBook = Codebook(server.Bytes("lut", "exp_lut_i8", 1024 * 4));
        float[] vocabBook = Codebook(server.Bytes("lut", "vocab_lut_i8", 1024 * 4));

        // The vocabulary tables, padded back to the checkpoint's row count.
        foreach (var (scope, name) in new[] { ("embed", "embed.weight"), ("head", "unembed.weight") })
        {
            var table = VocabTable.Read(server, scope, rotations.Rotation(scope, options.TransposeQ));
            if (table.Tokens != shape.UnpaddedVocab || table.Columns != shape.Hidden)
            {
                throw new ModelConfigException(
                    $"'{scope}' is {table.Tokens} x {table.Columns}, the config states {shape.UnpaddedVocab} x {shape.Hidden}");
            }
            Add(-1, new Planned(p + name, options.MatrixDtype, new long[] { shape.PaddedVocab, shape.Hidden },
                stream => table.Write(stream, vocabBook, shape.PaddedVocab, options.MatrixDtype, parallel)));
        }

        // The router's selection bias: one row a layer.
        float[] bias = MemoryMarshal.Cast<byte, float>(server.Array("bias", "e_score_correction_bias", "<f4", out long[] biasShape)).ToArray();
        if (biasShape.Length != 2 || biasShape[0] != shape.Layers || biasShape[1] != shape.Experts)
        {
            throw new ModelConfigException($"the router bias is [{string.Join(", ", biasShape)}], not [{shape.Layers}, {shape.Experts}]");
        }

        for (int l = 0; l < shape.Layers; l++)
        {
            string lp = $"{p}layers.{l}.";
            Add(l, Planned.F32(lp + "mlp.gate.bias", bias.AsSpan(l * shape.Experts, shape.Experts).ToArray(), shape.Experts));

            // Attention: codes, a scale per group of columns, the rotation of the input, a low-rank correction.
            foreach (var (source, target, rotation) in AttentionMatrices)
            {
                string scope = $"L{l}.{source}";
                var dims = server.ConstLongs(scope, "shape");
                var rot = rotations.Rotation($"L{l:00}", rotation, options.TransposeQ);
                Add(l, new Planned(lp + target, options.MatrixDtype, dims,
                    stream => WriteFloats(stream, DecodeAttention(server, scope, rot, parallel), options.MatrixDtype)));
            }

            // Experts: gate rows then up rows as stored; the checkpoint interleaves them.
            foreach (var (side, target, interleave) in new[] { ("gu", "mlp.experts.w13_weight", true), ("dn", "mlp.experts.w2_weight", false) })
            {
                string scope = $"L{l:00}";
                var dims = server.ConstLongs(scope, $"{side}::shape");
                long[] expected = side == "gu"
                    ? new long[] { shape.Experts, 2L * shape.ExpertWidth, shape.Hidden }
                    : new long[] { shape.Experts, shape.Hidden, shape.ExpertWidth };
                if (!dims.SequenceEqual(expected))
                {
                    throw new ModelConfigException($"{scope} {side} is [{string.Join(", ", dims)}], the config gives [{string.Join(", ", expected)}]");
                }
                var rot = rotations.Rotation(scope, side, options.TransposeQ);
                Add(l, new Planned(lp + target, options.MatrixDtype, dims,
                    stream => WriteExperts(stream, server, scope, side, dims, rot, expertBook, interleave, options.MatrixDtype, parallel)));
            }
        }

        // Small tensors: under transformers' names in the file, the checkpoint's own here.
        foreach (var entry in server.Entries.Where(e => e.Scope == "side"))
        {
            var (data, dtype, dims) = DecodeSide(server, entry);
            foreach (var (layer, name, payload, payloadShape) in ToCheckpoint(entry.Name, data, dtype, dims))
            {
                Add(layer, new Planned(p + name, dtype, payloadShape, stream => stream.Write(payload)));
            }
        }

        var known = new HashSet<string>(StringComparer.Ordinal) { "embed", "head", "side", "bias", "lut" };
        var unread = server.Entries.Where(e => !known.Contains(e.Scope) && !e.Scope.StartsWith('L')).Select(e => e.Scope).Distinct().ToList();
        if (unread.Count > 0)
        {
            throw new ModelConfigException($"the weight file has entries this import does not read: {string.Join(", ", unread)}");
        }

        Directory.CreateDirectory(outDir);
        var files = new List<string>();
        int tensors = 0;
        long payloadBytes = 0;
        foreach (var (layer, list) in plan)
        {
            string file = layer < 0 ? "model-base.safetensors" : $"model-layer-{layer:000}.safetensors";
            options.Log?.Invoke($"writing {file} ({list.Count} tensors)");
            using var writer = new SafetensorsStreamWriter(Path.Combine(outDir, file), 256L * list.Count + 4096);
            foreach (var t in list)
            {
                writer.Write(t.Name, t.Dtype, t.Shape, t.Write);
            }
            writer.Complete(new Dictionary<string, string> { ["format"] = "pt" });
            tensors += list.Count;
            payloadBytes += writer.PayloadBytes;
            files.Add(file);
        }

        // The config the Apple file carries is the base model's. The vision tower, the drafter and the
        // base checkpoint's quantisation are not in these files, so their sections do not come along.
        var config = (JsonObject)rotations.Config.DeepClone();
        foreach (string absent in new[] { "vision_config", "mtp_config", "quantization_config" })
        {
            config.Remove(absent);
        }
        File.WriteAllText(Path.Combine(outDir, "config.json"), config.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

        var copied = new List<string>();
        string? beside = Path.GetDirectoryName(Path.GetFullPath(serverFile));
        foreach (string name in new[] { "tokenizer.json", "chat_template.jinja", "LICENSE.md", "NOTICE", "LICENSE-APACHE-2.0.txt" })
        {
            if (beside is not null && File.Exists(Path.Combine(beside, name)))
            {
                File.Copy(Path.Combine(beside, name), Path.Combine(outDir, name), overwrite: true);
                copied.Add(name);
            }
        }
        return new Report(outDir, tensors, payloadBytes, files, copied);
    }

    /// <summary>How alike an unpacked checkpoint and the checkpoint it was compressed from are: the
    /// cosine between each attention matrix of the listed layers and the base model's, for the
    /// tensors both hold as plain floats. A compression of the base model scores near 1; a
    /// rotation read the wrong way scores near 0, which nothing else short of running the model shows.</summary>
    public static IReadOnlyList<(string Tensor, double Cosine)> CompareWithBase(string unpackedDir, string baseDir, IEnumerable<int> layers)
    {
        using var mine = HfInventory.Open(unpackedDir);
        using var theirs = HfInventory.Open(baseDir);
        var result = new List<(string, double)>();
        foreach (int l in layers)
        {
            foreach (var (_, target, _) in AttentionMatrices)
            {
                string name = $"{Inkling2.Prefix}layers.{l}.{target}";
                if (!mine.TryGet(name, out var a) || !theirs.TryGet(name, out var b) || !a.Shape.SequenceEqual(b.Shape) ||
                    !a.Dtype.IsWidenableToF32() || !b.Dtype.IsWidenableToF32() || a.DataLength > int.MaxValue || b.DataLength > int.MaxValue)
                {
                    continue;
                }
                float[] x = BitPattern.WidenToF32(a.Dtype, mine.ReadBytes(name)), y = BitPattern.WidenToF32(b.Dtype, theirs.ReadBytes(name));
                if (x.Length != y.Length)
                {
                    continue;
                }
                double dot = 0, xx = 0, yy = 0;
                for (int i = 0; i < x.Length; i++)
                {
                    dot += (double)x[i] * y[i];
                    xx += (double)x[i] * x[i];
                    yy += (double)y[i] * y[i];
                }
                result.Add((name, dot / Math.Sqrt(Math.Max(xx * yy, double.Epsilon))));
            }
        }
        return result;
    }

    private sealed record Planned(string Name, Dtype Dtype, long[] Shape, Action<Stream> Write)
    {
        public static Planned F32(string name, float[] values, params long[] shape) =>
            new(name, Dtype.F32, shape, stream => stream.Write(MemoryMarshal.AsBytes(values.AsSpan())));
    }

    /// <summary>The sizes the import checks the files against, from the config the rotation file carries.</summary>
    private sealed record ModelShape(int Hidden, int Layers, int Experts, int ExpertWidth, int PaddedVocab, int UnpaddedVocab)
    {
        public static ModelShape Read(JsonObject config)
        {
            var text = config["text_config"] as JsonObject ?? config;
            int Int(string key) => text[key] is JsonValue v && v.TryGetValue(out int i)
                ? i
                : throw new ModelConfigException($"the rotation file's config has no '{key}'");
            int vocab = Int("vocab_size");
            return new ModelShape(Int("hidden_size"), Int("num_hidden_layers"), Int("n_routed_experts"),
                Int("intermediate_size"), vocab, text["unpadded_vocab_size"] is null ? vocab : Int("unpadded_vocab_size"));
        }
    }

    // ── names ────────────────────────────────────────────────────────────────

    /// <summary>The attention matrices: the scope's name in the file, the checkpoint's tensor, and
    /// which of a layer's rotations its input has (the projections read the hidden state; the
    /// output projection reads the heads' outputs).</summary>
    private static readonly (string Source, string Target, string Rotation)[] AttentionMatrices =
    {
        ("self_attn.q_proj.linear", "attn.wq_du.weight", "attn_in"),
        ("self_attn.k_proj.linear", "attn.wk_dv.weight", "attn_in"),
        ("self_attn.v_proj.linear", "attn.wv_dv.weight", "attn_in"),
        ("self_attn.o_proj.linear", "attn.wo_ud.weight", "o_in"),
        ("self_attn.o_proj.gate_proj", "attn.gate_attn.weight", "attn_in"),
        ("self_attn.relative_position_bias.linear", "attn.wr_du.weight", "attn_in"),
    };

    /// <summary>A layer's small tensors: transformers' name → the checkpoint's (the reverse of
    /// transformers' conversion mapping for this architecture).</summary>
    private static readonly Dictionary<string, string> LayerSide = BuildLayerSide();

    private static Dictionary<string, string> BuildLayerSide()
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["input_layernorm.weight"] = "attn_norm.weight",
            ["q_input_layernorm.weight"] = "q_input_norm.weight",
            ["k_input_layernorm.weight"] = "k_input_norm.weight",
            ["v_input_layernorm.weight"] = "v_input_norm.weight",
            ["post_attention_layernorm.weight"] = "mlp_norm.weight",
            ["mlp.gate.weight"] = "mlp.gate.weight",
            ["post_attention_convolution.conv1d.weight"] = "attn_sconv.weight",
            ["post_mlp_convolution.conv1d.weight"] = "mlp_sconv.weight",
            ["self_attn.q_proj.norm.scale"] = "attn.q_l2_clip.scale",
            ["self_attn.relative_position_bias.norm.scale"] = "attn.rel_l2_clip.scale",
            ["self_attn.relative_position_bias.proj"] = "attn.rel_logits_proj.proj",
            ["self_attn.sink_proj.weight"] = "attn.attn_sink_proj.weight",
        };
        foreach (string x in new[] { "k", "v" })
        {
            map[$"self_attn.{x}_proj.sconv.conv1d.weight"] = $"attn.{x}_sconv.weight";
            map[$"self_attn.{x}_proj.sconv.static_weight"] = $"attn.{x}_sconv.static_w";
            map[$"self_attn.{x}_proj.sconv.weight_proj.weight"] = $"attn.{x}_sconv.weight_proj";
        }
        foreach (var (gate, controller) in new[] { ("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp") })
        {
            map[$"{gate}_message_gate.down_proj.weight"] = $"controllers.{controller}.down_weight";
            map[$"{gate}_message_gate.message_gate_proj.weight"] = $"controllers.{controller}.gain_weight";
            map[$"{gate}_message_gate.forget_gate_proj.weight"] = $"controllers.{controller}.forget_weight";
        }
        return map;
    }

    /// <summary>One small tensor under the checkpoint's name(s), with the layer whose shard it goes
    /// to (-1: none). The loop's message queries are one tensor in the file and two in the checkpoint.</summary>
    internal static IEnumerable<(int Layer, string Name, byte[] Data, long[] Shape)> ToCheckpoint(string name, byte[] data, Dtype dtype, long[] shape)
    {
        switch (name)
        {
            case "embed_tokens.embed_norm.weight":
                yield return (-1, "embed_norm.weight", data, shape);
                yield break;
            case "final_input.query":
                yield return (-1, "attn_res.output_query", data, shape);
                yield break;
            case "norm.weight":
                yield return (-1, "norm.weight", data, shape);
                yield break;
            case "message_input.query":
            {
                // [looped layers, (q, k, v, ffn), hidden] → [q, ffn] rows and [k, v] rows per looped layer.
                if (shape.Length != 3 || shape[1] != 4)
                {
                    throw new ModelConfigException($"message_input.query is [{string.Join(", ", shape)}], not [layers, 4, hidden]");
                }
                int row = checked((int)shape[2]) * dtype.ElementSize(), layers = (int)shape[0];
                byte[] queries = new byte[2 * layers * row], kv = new byte[2 * layers * row];
                for (int l = 0; l < layers; l++)
                {
                    data.AsSpan((4 * l + 0) * row, row).CopyTo(queries.AsSpan(2 * l * row));
                    data.AsSpan((4 * l + 3) * row, row).CopyTo(queries.AsSpan((2 * l + 1) * row));
                    data.AsSpan((4 * l + 1) * row, 2 * row).CopyTo(kv.AsSpan(2 * l * row));
                }
                yield return (-1, "middle_cycle_cross_pass_queries", queries, new[] { 2L * layers, shape[2] });
                yield return (-1, "middle_cycle_cross_pass_kv_queries", kv, new[] { 2L * layers, shape[2] });
                yield break;
            }
        }
        string[] parts = name.Split('.', 3);
        if (parts.Length != 3 || parts[0] != "layers" || !int.TryParse(parts[1], out int layer))
        {
            throw new ModelConfigException($"the weight file has a tensor this import has no name for: '{name}'");
        }
        // The residual's queries live outside the layers in the checkpoint; the mixer's is counted from layer 1.
        if (parts[2] == "mlp_input.query")
        {
            yield return (-1, $"attn_res.mlp_queries.{layer}", data, shape);
        }
        else if (parts[2] == "attention_input.query")
        {
            yield return (-1, $"attn_res.attn_queries.{layer - 1}", data, shape);
        }
        else if (LayerSide.TryGetValue(parts[2], out string? target))
        {
            yield return (layer, $"layers.{layer}.{target}", data, shape);
        }
        else
        {
            throw new ModelConfigException($"the weight file has a tensor this import has no name for: '{name}'");
        }
    }

    // ── the trellis code ─────────────────────────────────────────────────────

    /// <summary>[65536 x 4]: the four weights each 16-bit trellis state selects, from the file's table
    /// of 1024 entries of four signed bytes. The state is scrambled in 16-bit arithmetic; bits 0-9
    /// of the result pick the entry, bits 14-15 rotate its four values left, bits 10-13 then flip
    /// the sign of outputs 0 to 3.</summary>
    internal static float[] Codebook(ReadOnlySpan<byte> table)
    {
        if (table.Length != 1024 * 4)
        {
            throw new ModelConfigException($"a trellis table is {table.Length} bytes, not 4096");
        }
        var book = new float[65536 * 4];
        for (int state = 0; state < 65536; state++)
        {
            uint m = (uint)state;
            m ^= m >> 8;
            m = m * 0x88B5 & 0xFFFF;
            m ^= m >> 7;
            m = m * 0xDB2D & 0xFFFF;
            m ^= m >> 9;
            int entry = (int)(m & 1023) * 4, turn = (int)(m >> 14);
            for (int i = 0; i < 4; i++)
            {
                float v = (sbyte)table[entry + ((i + turn) & 3)] / CodebookScale;
                book[4 * state + i] = ((m >> (10 + i)) & 1) != 0 ? -v : v;
            }
        }
        return book;
    }

    /// <summary>Decodes one tile: 18 x rate bytes, a circular bit string read most significant bit
    /// first, 144 steps of <paramref name="rate"/> bits. The state of step t is the 16 bits ending
    /// at bit (t + 1) x rate, so the first steps reach back round the end of the tile.</summary>
    internal static void DecodeTile(ReadOnlySpan<byte> tile, int rate, float[] book, Span<float> weights)
    {
        int n = 18 * rate;
        if (tile.Length != n || weights.Length != TileWeights)
        {
            throw new ArgumentException("a tile is 18 x rate bytes and 576 weights");
        }
        // The tile with its last two bytes in front (the wrap) and a zero behind (never read into a state).
        Span<byte> ext = stackalloc byte[n + 3];
        ext[0] = tile[n - 2];
        ext[1] = tile[n - 1];
        tile.CopyTo(ext[2..]);
        ext[n + 2] = 0;
        for (int t = 0; t < TileSteps; t++)
        {
            int end = (t + 1) * rate;       // in ext, the 16 bits start here
            int b = end >> 3, shift = 8 - (end & 7);
            int window = (ext[b] << 16) | (ext[b + 1] << 8) | ext[b + 2];
            int state = (window >> shift) & 0xFFFF;
            book.AsSpan(4 * state, 4).CopyTo(weights[(4 * t)..]);
        }
    }

    // ── codes of a few bits ──────────────────────────────────────────────────

    /// <summary>The levels a code of <paramref name="bits"/> bits stands for, ascending: the
    /// Lloyd-Max levels of a unit normal. The 4-bit levels are the published ones (the table
    /// the third-party converter gives for the draft head, which <see cref="LloydMaxNormal"/>
    /// reproduces to 3e-8); the 3- and 5-bit levels are that construction, computed.</summary>
    internal static float[] Levels(int bits)
    {
        ReadOnlySpan<double> half = bits switch
        {
            3 => [0.24509417894440064, 0.7560052812063653, 1.343909278505665, 2.1519457045376438],
            4 => [0.12839500606060028, 0.38804829120635986, 0.6567590832710266, 0.9423404932022095,
                  1.2562311887741089, 1.6180464029312134, 2.069017171859741, 2.7325894832611084],
            5 => [0.06588965977015918, 0.198051829667454, 0.3313783057568562, 0.4666995229722124, 0.6049336240038292,
                  0.747135703681195, 0.8945651173808488, 1.048783319914924, 1.2118043806003818, 1.3863403395773182,
                  1.576228078602637, 1.7872332176936603, 2.0287283993860195, 2.3177394041856276, 2.691119577368097,
                  3.260732493393991],
            _ => throw new ModelConfigException($"codes of {bits} bits are not read (3, 4 and 5 are)"),
        };
        var levels = new float[2 * half.Length];
        for (int i = 0; i < half.Length; i++)
        {
            levels[half.Length + i] = (float)half[i];
            levels[half.Length - 1 - i] = -(float)half[i];
        }
        return levels;
    }

    /// <summary>The Lloyd-Max levels of a unit normal for 2^bits levels (the positive half),
    /// by fixed-point iteration: each level is the mean of the normal over its cell.</summary>
    internal static double[] LloydMaxNormal(int bits)
    {
        int n = 1 << bits;
        var c = new double[n];
        for (int i = 0; i < n; i++)
        {
            c[i] = -2 + 4.0 * i / (n - 1);
        }
        static double Density(double x) => double.IsInfinity(x) ? 0 : Math.Exp(-x * x / 2) / Math.Sqrt(2 * Math.PI);
        static double Below(double x) => double.IsNegativeInfinity(x) ? 0 : double.IsPositiveInfinity(x) ? 1 : 0.5 * Erfc(-x / Math.Sqrt(2));
        var next = new double[n];
        for (int iteration = 0; iteration < 400_000; iteration++)
        {
            double moved = 0;
            for (int i = 0; i < n; i++)
            {
                double lo = i == 0 ? double.NegativeInfinity : (c[i - 1] + c[i]) / 2;
                double hi = i == n - 1 ? double.PositiveInfinity : (c[i] + c[i + 1]) / 2;
                next[i] = (Density(lo) - Density(hi)) / (Below(hi) - Below(lo));
                moved = Math.Max(moved, Math.Abs(next[i] - c[i]));
            }
            (c, next) = (next, c);
            if (moved < 1e-13)
            {
                break;
            }
        }
        return c[(n / 2)..];
    }

    // erfc by its continued fraction / series, to double precision.
    private static double Erfc(double x)
    {
        if (x < 0)
        {
            return 2 - Erfc(-x);
        }
        if (x < 2.5)
        {
            // erf's Maclaurin series converges quickly here.
            double sum = x, term = x;
            for (int k = 1; k < 200; k++)
            {
                term *= -x * x / k;
                double add = term / (2 * k + 1);
                sum += add;
                if (Math.Abs(add) < 1e-17 * Math.Abs(sum))
                {
                    break;
                }
            }
            return 1 - 2 / Math.Sqrt(Math.PI) * sum;
        }
        // Lentz's evaluation of the continued fraction x + 1/2 / (x + 1 / (x + 3/2 / (x + …))).
        double f = x, cc = x, d = 0;
        for (int k = 1; k < 500; k++)
        {
            double a = k / 2.0;
            d = x + a * d;
            d = d == 0 ? 1e-300 : 1 / d;
            cc = x + a / cc;
            double delta = cc * d;
            f *= delta;
            if (Math.Abs(delta - 1) < 1e-16)
            {
                break;
            }
        }
        return Math.Exp(-x * x) / (Math.Sqrt(Math.PI) * f);
    }

    /// <summary>Decodes a row of codes: <paramref name="bits"/> wide, packed least significant bit
    /// first from <paramref name="firstBit"/>, each times its level and its group's scale.</summary>
    internal static void DecodeCodes(ReadOnlySpan<byte> packed, long firstBit, int bits, float[] levels, ReadOnlySpan<Half> scales, int group,
        Span<float> row)
    {
        int mask = (1 << bits) - 1;
        long bit = firstBit;
        for (int c = 0; c < row.Length; c++, bit += bits)
        {
            int b = (int)(bit >> 3);
            int window = packed[b] | (b + 1 < packed.Length ? packed[b + 1] << 8 : 0);
            row[c] = levels[(window >> (int)(bit & 7)) & mask] * (float)scales[c / group];
        }
    }

    // ── rotations ────────────────────────────────────────────────────────────

    /// <summary>A stored matrix is W R with R = diag(signs) (Qᵀ ⊗ H), H the normalised
    /// Sylvester-Hadamard matrix: this is one R, to take off a row.</summary>
    internal sealed class Rotation
    {
        private readonly float[] _signs;
        private readonly float[] _q;        // [i, j], as applied
        private readonly int _blocks, _size;

        public Rotation(float[] signs, float[] q, bool transposeQ, string what)
        {
            _blocks = (int)Math.Round(Math.Sqrt(q.Length));
            if (_blocks * _blocks != q.Length || _blocks == 0 || signs.Length % _blocks != 0)
            {
                throw new ModelConfigException($"rotation {what}: {signs.Length} signs with a factor of {q.Length} values");
            }
            _size = signs.Length / _blocks;
            if ((_size & (_size - 1)) != 0)
            {
                throw new ModelConfigException($"rotation {what}: {signs.Length} / {_blocks} = {_size} is not a power of two");
            }
            if (signs.Any(s => s != 1f && s != -1f))
            {
                throw new ModelConfigException($"rotation {what}: its signs are not all +1 or -1");
            }
            for (int i = 0; i < _blocks; i++)
            {
                for (int j = 0; j < _blocks; j++)
                {
                    double dot = 0;
                    for (int k = 0; k < _blocks; k++)
                    {
                        dot += (double)q[i * _blocks + k] * q[j * _blocks + k];
                    }
                    if (Math.Abs(dot - (i == j ? 1 : 0)) > 1e-3)
                    {
                        throw new ModelConfigException($"rotation {what}: its factor is not orthogonal (rows {i}, {j}: {dot:G4})");
                    }
                }
            }
            _signs = signs;
            _q = transposeQ ? Transposed(q, _blocks) : q;
        }

        public int Length => _signs.Length;

        private static float[] Transposed(float[] q, int n)
        {
            var t = new float[q.Length];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    t[j * n + i] = q[i * n + j];
                }
            }
            return t;
        }

        /// <summary>row ← row Rᵀ. <paramref name="scratch"/> is as long as the row.</summary>
        public void Undo(Span<float> row, Span<float> scratch)
        {
            if (row.Length != _signs.Length || scratch.Length < row.Length)
            {
                throw new ModelConfigException($"a row of {row.Length} under a rotation of {_signs.Length}");
            }
            scratch = scratch[..row.Length];
            // y[j, b] = Σ_i x[i, b] Q[i, j]
            scratch.Clear();
            for (int i = 0; i < _blocks; i++)
            {
                var x = row.Slice(i * _size, _size);
                for (int j = 0; j < _blocks; j++)
                {
                    float q = _q[i * _blocks + j];
                    var y = scratch.Slice(j * _size, _size);
                    for (int b = 0; b < _size; b++)
                    {
                        y[b] += x[b] * q;
                    }
                }
            }
            // Each block through H (symmetric, so y H is the transform of y), then the signs.
            float norm = 1f / MathF.Sqrt(_size);
            for (int j = 0; j < _blocks; j++)
            {
                var y = scratch.Slice(j * _size, _size);
                for (int half = 1; half < _size; half <<= 1)
                {
                    for (int start = 0; start < _size; start += half << 1)
                    {
                        for (int k = start; k < start + half; k++)
                        {
                            float a = y[k], c = y[k + half];
                            y[k] = a + c;
                            y[k + half] = a - c;
                        }
                    }
                }
            }
            for (int k = 0; k < row.Length; k++)
            {
                row[k] = scratch[k] * norm * _signs[k];
            }
        }
    }

    // ── decoding the tensors ─────────────────────────────────────────────────

    private static float[] DecodeAttention(ServerFile server, string scope, Rotation rotation, ParallelOptions parallel)
    {
        Require(server.ConstString(scope, "kind"), "v51_nf", scope, "kind");
        Require(server.ConstString(scope, "quant_kind"), "nf", scope, "quant_kind");
        Require(server.ConstString(scope, "rot_mode"), "r51", scope, "rot_mode");
        var shape = server.ConstLongs(scope, "shape");
        int rows = checked((int)shape[0]), cols = checked((int)shape[1]);
        int bits = (int)server.ConstLong(scope, "bits"), group = (int)server.ConstLong(scope, "gsize");
        if (cols % group != 0 || rotation.Length != cols)
        {
            throw new ModelConfigException($"{scope}: {cols} columns in groups of {group} under a rotation of {rotation.Length}");
        }
        byte[] codes = server.Bytes(scope, "q", ((long)rows * cols * bits + 7) / 8);
        var scales = MemoryMarshal.Cast<byte, Half>(server.Array(scope, "sc", "<f2", out long[] scaleShape)).ToArray();
        if (scaleShape.Length != 2 || scaleShape[0] != rows || scaleShape[1] != cols / group)
        {
            throw new ModelConfigException($"{scope}: scales [{string.Join(", ", scaleShape)}] for {rows} rows of {cols / group} groups");
        }
        float[] levels = Levels(bits);
        var matrix = new float[(long)rows * cols];
        Parallel.For(0, rows, parallel, () => new float[cols], (r, _, scratch) =>
        {
            var row = matrix.AsSpan(r * cols, cols);
            DecodeCodes(codes, (long)r * cols * bits, bits, levels, scales.AsSpan(r * (cols / group), cols / group), group, row);
            rotation.Undo(row, scratch);
            return scratch;
        }, _ => { });

        // A low-rank correction, added outside the rotation.
        if (server.Has(scope, "eora_A"))
        {
            var a = MemoryMarshal.Cast<byte, Half>(server.Array(scope, "eora_A", "<f2", out long[] aShape)).ToArray();
            var b = MemoryMarshal.Cast<byte, Half>(server.Array(scope, "eora_B", "<f2", out long[] bShape)).ToArray();
            if (aShape.Length != 2 || bShape.Length != 2 || aShape[0] != rows || bShape[1] != cols || aShape[1] != bShape[0])
            {
                throw new ModelConfigException($"{scope}: a correction of [{string.Join(", ", aShape)}] x [{string.Join(", ", bShape)}]");
            }
            int rank = (int)aShape[1];
            var bf = new float[b.Length];
            for (int i = 0; i < b.Length; i++)
            {
                bf[i] = (float)b[i];
            }
            Parallel.For(0, rows, parallel, r =>
            {
                var row = matrix.AsSpan(r * cols, cols);
                for (int k = 0; k < rank; k++)
                {
                    float ak = (float)a[r * rank + k];
                    var bk = bf.AsSpan(k * cols, cols);
                    for (int c = 0; c < cols; c++)
                    {
                        row[c] += ak * bk[c];
                    }
                }
            });
        }
        return matrix;
    }

    /// <summary>An expert stack, an expert at a time. An expert's tiles are with those of its rate
    /// (<c>p_r4</c> … <c>p_r8</c>), in expert order, row-major; each row has a scale.</summary>
    private static void WriteExperts(Stream stream, ServerFile server, string scope, string side, long[] shape, Rotation rotation,
        float[] book, bool interleave, Dtype dtype, ParallelOptions parallel)
    {
        Require(server.ConstString(scope, $"{side}::kind"), "v51_hyb_l16_tb", scope, $"{side}::kind");
        Require(server.ConstString(scope, $"{side}::cb_kind"), "hyb_l16_tb", scope, $"{side}::cb_kind");
        Require(server.ConstString(scope, $"{side}::rot_mode"), "r51", scope, $"{side}::rot_mode");
        int experts = checked((int)shape[0]), rows = checked((int)shape[1]), cols = checked((int)shape[2]);
        if (cols % TileWeights != 0 || rotation.Length != cols || (interleave && rows % 2 != 0))
        {
            throw new ModelConfigException($"{scope} {side}: rows of {cols} are not whole tiles under a rotation of {rotation.Length}");
        }
        var rates = server.Array(scope, $"{side}::rates", "|i1", out long[] rateShape);
        var alpha = MemoryMarshal.Cast<byte, Half>(server.Array(scope, $"{side}::alpha", "<f2", out long[] alphaShape)).ToArray();
        if (rateShape.Length != 1 || rateShape[0] != experts || alphaShape.Length != 2 || alphaShape[0] != experts || alphaShape[1] != rows)
        {
            throw new ModelConfigException($"{scope} {side}: rates [{string.Join(", ", rateShape)}] and scales [{string.Join(", ", alphaShape)}] for {experts} experts of {rows} rows");
        }
        int tilesPerRow = cols / TileWeights;
        long tilesPerExpert = (long)rows * tilesPerRow;
        var before = new int[experts];      // experts of the same rate before this one
        var count = new Dictionary<int, int>();
        for (int e = 0; e < experts; e++)
        {
            int rate = (sbyte)rates[e];
            if (rate is < 1 or > 16)
            {
                throw new ModelConfigException($"{scope} {side}: expert {e} has rate {rate}");
            }
            before[e] = count.GetValueOrDefault(rate);
            count[rate] = before[e] + 1;
        }
        foreach (var (rate, n) in count)
        {
            long want = n * tilesPerExpert * 18 * rate;
            if (server.Size(scope, $"{side}::p_r{rate}") != want)
            {
                throw new ModelConfigException($"{scope} {side}: {n} experts at rate {rate} need {want} bytes of tiles, the file has {server.Size(scope, $"{side}::p_r{rate}")}");
            }
        }

        int width = dtype.ElementSize();
        long expertBytes = (long)rows * cols * width;
        int batch = Math.Max(1, parallel.MaxDegreeOfParallelism);
        var done = new byte[batch][];
        for (int first = 0; first < experts; first += batch)
        {
            int start = first, n = Math.Min(batch, experts - first);
            Parallel.For(0, n, parallel, i =>
            {
                int e = start + i, rate = (sbyte)rates[e], tileBytes = 18 * rate;
                byte[] tiles = server.Bytes(scope, $"{side}::p_r{rate}", before[e] * tilesPerExpert * tileBytes, tilesPerExpert * tileBytes);
                byte[] output = done[i] ??= new byte[expertBytes];
                var row = new float[cols];
                var scratch = new float[cols];
                for (int r = 0; r < rows; r++)
                {
                    for (int t = 0; t < tilesPerRow; t++)
                    {
                        DecodeTile(tiles.AsSpan((int)(((long)r * tilesPerRow + t) * tileBytes), tileBytes), rate, book,
                            row.AsSpan(t * TileWeights, TileWeights));
                    }
                    float scale = (float)alpha[e * rows + r];
                    for (int c = 0; c < cols; c++)
                    {
                        row[c] *= scale;
                    }
                    rotation.Undo(row, scratch);
                    // Stored gate rows then up rows; the checkpoint has gate j at row 2j and up j at 2j + 1.
                    int target = !interleave ? r : r < rows / 2 ? 2 * r : 2 * (r - rows / 2) + 1;
                    Encode(row, output.AsSpan(target * cols * width, cols * width), dtype);
                }
            });
            for (int i = 0; i < n; i++)
            {
                stream.Write(done[i]);
            }
        }
    }

    /// <summary>A vocabulary table: a 2-bit tier per token, then the 4-bit rows, the 3-bit rows, the
    /// trellis rows and, for the last tokens, plain BF16 rows. A token's row is its rank among the
    /// tokens of its tier.</summary>
    private sealed class VocabTable
    {
        private readonly ServerFile _server;
        private readonly ServerFile.Entry _entry;
        private readonly Rotation _rotation;
        private readonly int _start, _rate, _g4, _g3;
        private readonly long _q4, _s4, _q3, _s3, _tiles, _alpha, _plain;
        private readonly byte[] _tier;      // per token below _start
        private readonly int[] _rank;       // its row within its tier

        public int Tokens { get; }

        public int Columns { get; }

        private VocabTable(ServerFile server, ServerFile.Entry entry, Rotation rotation)
        {
            _server = server;
            _entry = entry;
            _rotation = rotation;
            var m = entry.Meta[3];
            int Int(string key) => m.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number
                ? v.GetInt32()
                : throw new ModelConfigException($"{entry.Scope}: the vocabulary table states no '{key}'");
            string Str(string key) => m.TryGetProperty(key, out var v) ? v.GetString() ?? string.Empty : string.Empty;
            Require(Str("cb_kind"), "hyb_l16_tb", entry.Scope, "cb_kind");
            Require(Str("quant_kind"), "nf", entry.Scope, "quant_kind");
            Require(Str("rot_mode"), "r51", entry.Scope, "rot_mode");
            Tokens = Int("NV");
            Columns = Int("C");
            _start = Int("vb_start");
            _rate = Int("tail_r");
            _g4 = Int("q4_g");
            _g3 = Int("q3_g");
            int n4 = Int("n_q4"), n3 = Int("n_q3"), nTail = Int("n_tail");
            if (_start % 4 != 0 || n4 + n3 + nTail != _start || _start > Tokens || Columns % TileWeights != 0 ||
                Columns % _g4 != 0 || Columns % _g3 != 0 || rotation.Length != Columns || (Columns * 3) % 8 != 0)
            {
                throw new ModelConfigException($"{entry.Scope}: a vocabulary table of {n4} + {n3} + {nTail} rows for {_start} of {Tokens} tokens, {Columns} wide, is not one this import reads");
            }
            long pos = _start / 4;
            _q4 = pos;
            pos += (long)n4 * Columns * 4 / 8;
            _s4 = pos;
            pos += (long)n4 * (Columns / _g4) * 2;
            _q3 = pos;
            pos += (long)n3 * Columns * 3 / 8;
            _s3 = pos;
            pos += (long)n3 * (Columns / _g3) * 2;
            _tiles = pos;
            pos += (long)nTail * (Columns / TileWeights) * 18 * _rate;
            _alpha = pos;
            pos += (long)nTail * 2;
            _plain = pos;
            pos += (long)(Tokens - _start) * Columns * 2;
            if (pos != entry.Size)
            {
                throw new ModelConfigException($"{entry.Scope}: the vocabulary table is {entry.Size} bytes, its parts come to {pos}");
            }
            byte[] packed = server.Bytes(entry, 0, _start / 4);
            _tier = new byte[_start];
            _rank = new int[_start];
            var seen = new int[4];
            for (int t = 0; t < _start; t++)
            {
                int tier = (packed[t >> 2] >> (2 * (t & 3))) & 3;
                _tier[t] = (byte)tier;
                _rank[t] = seen[tier]++;
            }
            if (seen[0] != n4 || seen[1] != n3 || seen[2] != nTail || seen[3] != 0)
            {
                throw new ModelConfigException($"{entry.Scope}: the tiers hold {seen[0]}, {seen[1]}, {seen[2]} and {seen[3]} tokens, the table states {n4}, {n3}, {nTail} and none");
            }
        }

        public static VocabTable Read(ServerFile server, string scope, Rotation rotation)
        {
            var entry = server.Entries.FirstOrDefault(e => e.Scope == scope && e.Kind == "vocab")
                ?? throw new ModelConfigException($"the weight file has no vocabulary table '{scope}'");
            return new VocabTable(server, entry, rotation);
        }

        /// <summary>The table in token order, then zero rows up to <paramref name="paddedRows"/>.</summary>
        public void Write(Stream stream, float[] book, int paddedRows, Dtype dtype, ParallelOptions parallel)
        {
            int cols = Columns, width = dtype.ElementSize(), tilesPerRow = cols / TileWeights, tileBytes = 18 * _rate;
            float[] levels4 = Levels(4), levels3 = Levels(3);
            const int chunk = 2048;
            var output = new byte[(long)chunk * cols * width];
            for (int first = 0; first < Tokens; first += chunk)
            {
                int start = first, n = Math.Min(chunk, Tokens - first);
                Parallel.For(0, n, parallel, () => (Row: new float[cols], Scratch: new float[cols]), (i, _, local) =>
                {
                    int token = start + i;
                    var row = local.Row.AsSpan();
                    if (token >= _start)
                    {
                        byte[] plain = _server.Bytes(_entry, _plain + (long)(token - _start) * cols * 2, cols * 2);
                        for (int c = 0; c < cols; c++)
                        {
                            row[c] = BitPattern.DecodeBf16(BinaryPrimitives.ReadUInt16LittleEndian(plain.AsSpan(2 * c)));
                        }
                    }
                    else
                    {
                        int rank = _rank[token];
                        switch (_tier[token])
                        {
                            case 0:
                                Coded(rank, 4, _q4, _s4, _g4, levels4, row);
                                break;
                            case 1:
                                Coded(rank, 3, _q3, _s3, _g3, levels3, row);
                                break;
                            default:
                            {
                                byte[] tiles = _server.Bytes(_entry, _tiles + (long)rank * tilesPerRow * tileBytes, tilesPerRow * tileBytes);
                                for (int t = 0; t < tilesPerRow; t++)
                                {
                                    DecodeTile(tiles.AsSpan(t * tileBytes, tileBytes), _rate, book, row.Slice(t * TileWeights, TileWeights));
                                }
                                float scale = (float)BinaryPrimitives.ReadHalfLittleEndian(_server.Bytes(_entry, _alpha + 2L * rank, 2));
                                for (int c = 0; c < cols; c++)
                                {
                                    row[c] *= scale;
                                }
                                break;
                            }
                        }
                        _rotation.Undo(row, local.Scratch);
                    }
                    Encode(row, output.AsSpan(i * cols * width, cols * width), dtype);
                    return local;
                }, _ => { });
                stream.Write(output.AsSpan(0, n * cols * width));
            }
            Array.Clear(output);
            for (long left = (long)(paddedRows - Tokens) * cols * width; left > 0;)
            {
                int n = (int)Math.Min(left, output.Length);
                stream.Write(output.AsSpan(0, n));
                left -= n;
            }
        }

        private void Coded(int rank, int bits, long codesAt, long scalesAt, int group, float[] levels, Span<float> row)
        {
            int cols = Columns, groups = cols / group;
            long firstBit = (long)rank * cols * bits;
            byte[] codes = _server.Bytes(_entry, codesAt + (firstBit >> 3), (cols * bits + (int)(firstBit & 7) + 7) / 8);
            var scales = MemoryMarshal.Cast<byte, Half>(_server.Bytes(_entry, scalesAt + (long)rank * groups * 2, groups * 2));
            DecodeCodes(codes, firstBit & 7, bits, levels, scales, group, row);
        }
    }

    /// <summary>A small tensor as the checkpoint stores it: plain (BF16 or F32 bytes as they are), or
    /// 8 bits a value (the byte less 127) with an F16 scale per 64 consecutive values, decoded to F32.</summary>
    private static (byte[] Data, Dtype Dtype, long[] Shape) DecodeSide(ServerFile server, ServerFile.Entry entry)
    {
        if (entry.Kind != "side_v51")
        {
            throw new ModelConfigException($"side tensor '{entry.Name}' is of kind '{entry.Kind}', which is not read");
        }
        var m = entry.Meta[3];
        long[] shape = m.GetProperty("shape").EnumerateArray().Select(v => v.GetInt64()).ToArray();
        long count = shape.Aggregate(1L, (a, b) => a * b);
        string mode = m.GetProperty("mode").GetString() ?? string.Empty;
        if (mode == "native")
        {
            Dtype dtype = m.GetProperty("dtype").GetString() switch
            {
                "torch.bfloat16" => Dtype.BF16,
                "torch.float32" => Dtype.F32,
                "torch.float16" => Dtype.F16,
                var other => throw new ModelConfigException($"side tensor '{entry.Name}' is stored as {other}, which is not read"),
            };
            if (entry.Size != count * dtype.ElementSize())
            {
                throw new ModelConfigException($"side tensor '{entry.Name}': {entry.Size} bytes for [{string.Join(", ", shape)}] {dtype.Label()}");
            }
            return (server.Bytes(entry, 0, entry.Size), dtype, shape);
        }
        if (mode == "q8_g64")
        {
            int group = m.GetProperty("gsize").GetInt32();
            if (m.GetProperty("bits").GetInt32() != 8 || group <= 0 || shape.Length != 2 || shape[1] % group != 0 ||
                entry.Size != count + count / group * 2 || m.GetProperty("q_len").GetInt64() != count)
            {
                throw new ModelConfigException($"side tensor '{entry.Name}': an 8-bit layout this import does not read");
            }
            byte[] raw = server.Bytes(entry, 0, entry.Size);
            var scales = MemoryMarshal.Cast<byte, Half>(raw.AsSpan((int)count));
            var values = new float[count];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = (raw[i] - 127) * (float)scales[i / group];
            }
            return (MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), Dtype.F32, shape);
        }
        throw new ModelConfigException($"side tensor '{entry.Name}' is stored as '{mode}', which is not read");
    }

    private static void WriteFloats(Stream stream, float[] values, Dtype dtype)
    {
        if (dtype == Dtype.F32)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            return;
        }
        const int chunk = 1 << 20;
        var buffer = new byte[chunk * 2];
        for (int at = 0; at < values.Length; at += chunk)
        {
            int n = Math.Min(chunk, values.Length - at);
            Encode(values.AsSpan(at, n), buffer.AsSpan(0, 2 * n), dtype);
            stream.Write(buffer.AsSpan(0, 2 * n));
        }
    }

    private static void Encode(ReadOnlySpan<float> values, Span<byte> bytes, Dtype dtype)
    {
        switch (dtype)
        {
            case Dtype.F32:
                MemoryMarshal.AsBytes(values).CopyTo(bytes);
                break;
            case Dtype.BF16:
                for (int i = 0; i < values.Length; i++)
                {
                    BinaryPrimitives.WriteUInt16LittleEndian(bytes[(2 * i)..], BitPattern.EncodeBf16(values[i]));
                }
                break;
            default:
                for (int i = 0; i < values.Length; i++)
                {
                    BinaryPrimitives.WriteHalfLittleEndian(bytes[(2 * i)..], (Half)values[i]);
                }
                break;
        }
    }

    private static void Require(string actual, string expected, string scope, string what)
    {
        if (actual != expected)
        {
            throw new ModelConfigException($"{scope}: {what} is '{actual}'; this import reads '{expected}'");
        }
    }

    // ── the files ────────────────────────────────────────────────────────────

    /// <summary>The server file: magic, a u32 length, the SHA-256 and the zlib stream of a JSON
    /// manifest, then (from the manifest's <c>header_bytes</c>) the entries back to back in manifest
    /// order. An entry is <c>[[scope, name, kind, …], bytes, sha256]</c>; a <c>const</c> holds its
    /// value in the manifest and takes no bytes.</summary>
    internal sealed class ServerFile : IDisposable
    {
        public sealed record Entry(string Scope, string Name, string Kind, JsonElement[] Meta, long Offset, long Size, string? Sha256);

        private readonly SafeFileHandle _file;
        private readonly Dictionary<(string, string), Entry> _byName = new();

        public IReadOnlyList<Entry> Entries { get; }

        public string Path { get; }

        private ServerFile(string path, SafeFileHandle file, List<Entry> entries)
        {
            Path = path;
            _file = file;
            Entries = entries;
            foreach (var e in entries)
            {
                if (!_byName.TryAdd((e.Scope, e.Name), e))
                {
                    throw new ModelConfigException($"the weight file lists '{e.Scope}' '{e.Name}' twice");
                }
            }
        }

        public static ServerFile Open(string path)
        {
            var file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess);
            try
            {
                long length = RandomAccess.GetLength(file);
                var head = new byte[44];
                if (length < 44 || RandomAccess.Read(file, head, 0) != 44 || !head.AsSpan(0, 8).SequenceEqual(System.Text.Encoding.ASCII.GetBytes(ServerMagic)))
                {
                    throw new ModelConfigException($"'{path}' is not a {ServerMagic} weight file");
                }
                uint n = BinaryPrimitives.ReadUInt32LittleEndian(head.AsSpan(8));
                if (n == 0 || 44L + n > length || n > 64 << 20)
                {
                    throw new ModelConfigException($"'{path}': a manifest of {n} bytes in a file of {length}");
                }
                var compressed = new byte[n];
                ReadFully(file, compressed, 44);
                if (!SHA256.HashData(compressed).AsSpan().SequenceEqual(head.AsSpan(12, 32)))
                {
                    throw new ModelConfigException($"'{path}': the manifest does not match its checksum; the file is damaged");
                }
                using var inflated = new MemoryStream();
                using (var z = new ZLibStream(new MemoryStream(compressed), CompressionMode.Decompress))
                {
                    z.CopyTo(inflated);
                }
                using var doc = JsonDocument.Parse(inflated.ToArray());
                var root = doc.RootElement;
                string format = root.TryGetProperty("format", out var f) ? f.GetString() ?? string.Empty : string.Empty;
                if (format != ServerFormat)
                {
                    throw new ModelConfigException($"'{path}' is in format '{format}'; this import reads '{ServerFormat}'");
                }
                long pos = root.GetProperty("header_bytes").GetInt64();
                if (pos < 44L + n)
                {
                    throw new ModelConfigException($"'{path}': the tensors start at {pos}, inside the manifest");
                }
                var entries = new List<Entry>();
                foreach (var e in root.GetProperty("entries").EnumerateArray())
                {
                    var meta = e[0].EnumerateArray().Select(v => v.Clone()).ToArray();
                    if (meta.Length < 4)
                    {
                        throw new ModelConfigException($"'{path}': a manifest entry of {meta.Length} fields");
                    }
                    long size = e[1].GetInt64();
                    if (size < 0)
                    {
                        throw new ModelConfigException($"'{path}': an entry of {size} bytes");
                    }
                    entries.Add(new Entry(meta[0].GetString()!, meta[1].GetString()!, meta[2].GetString()!, meta, pos, size,
                        e[2].ValueKind == JsonValueKind.String ? e[2].GetString() : null));
                    pos += size;
                }
                if (pos != root.GetProperty("total_bytes").GetInt64() || pos != length)
                {
                    throw new ModelConfigException($"'{path}' is {length} bytes; its manifest accounts for {pos}");
                }
                return new ServerFile(path, file, entries);
            }
            catch
            {
                file.Dispose();
                throw;
            }
        }

        public bool Has(string scope, string name) => _byName.ContainsKey((scope, name));

        private Entry Get(string scope, string name) => _byName.TryGetValue((scope, name), out var e)
            ? e
            : throw new ModelConfigException($"the weight file has no '{name}' under '{scope}'");

        public long Size(string scope, string name) => Get(scope, name).Size;

        private Entry Const(string scope, string name)
        {
            var e = Get(scope, name);
            return e.Kind == "const" && e.Meta.Length == 5 ? e : throw new ModelConfigException($"'{scope}' '{name}' is not a constant");
        }

        public string ConstString(string scope, string name) => Const(scope, name).Meta[4].GetString() ?? string.Empty;

        public long ConstLong(string scope, string name) => Const(scope, name).Meta[4].GetInt64();

        public long[] ConstLongs(string scope, string name) => Const(scope, name).Meta[4].EnumerateArray().Select(v => v.GetInt64()).ToArray();

        /// <summary>An array entry's bytes, checked against the dtype it must have and its shape.</summary>
        public byte[] Array(string scope, string name, string dtype, out long[] shape)
        {
            var e = Get(scope, name);
            if (e.Kind != "array" || e.Meta.Length != 5 || e.Meta[3].GetString() != dtype)
            {
                throw new ModelConfigException($"'{scope}' '{name}' is not an array of {dtype}");
            }
            shape = e.Meta[4].EnumerateArray().Select(v => v.GetInt64()).ToArray();
            int width = dtype[^1] - '0';
            if (shape.Aggregate(1L, (a, b) => a * b) * width != e.Size)
            {
                throw new ModelConfigException($"'{scope}' '{name}': {e.Size} bytes for [{string.Join(", ", shape)}] of {dtype}");
            }
            return Bytes(e, 0, e.Size);
        }

        /// <summary>An entry that must be exactly <paramref name="size"/> bytes.</summary>
        public byte[] Bytes(string scope, string name, long size)
        {
            var e = Get(scope, name);
            return e.Size == size ? Bytes(e, 0, size) : throw new ModelConfigException($"'{scope}' '{name}' is {e.Size} bytes, not {size}");
        }

        public byte[] Bytes(string scope, string name, long offset, long count) => Bytes(Get(scope, name), offset, count);

        public byte[] Bytes(Entry entry, long offset, long count)
        {
            if (offset < 0 || count < 0 || offset + count > entry.Size)
            {
                throw new ModelConfigException($"'{entry.Scope}' '{entry.Name}': bytes {offset}..{offset + count} of {entry.Size}");
            }
            var bytes = new byte[count];
            ReadFully(_file, bytes, entry.Offset + offset);
            return bytes;
        }

        public void VerifyHashes()
        {
            var failures = new System.Collections.Concurrent.ConcurrentBag<string>();
            Parallel.ForEach(Entries.Where(e => e.Sha256 is not null && e.Size > 0), new ParallelOptions { MaxDegreeOfParallelism = 4 }, e =>
            {
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                var buffer = new byte[(int)Math.Min(e.Size, 8 << 20)];
                for (long at = 0; at < e.Size;)
                {
                    int n = (int)Math.Min(buffer.Length, e.Size - at);
                    ReadFully(_file, buffer.AsSpan(0, n), e.Offset + at);
                    hash.AppendData(buffer, 0, n);
                    at += n;
                }
                if (!Convert.ToHexString(hash.GetHashAndReset()).Equals(e.Sha256, StringComparison.OrdinalIgnoreCase))
                {
                    failures.Add($"'{e.Scope}' '{e.Name}'");
                }
            });
            if (!failures.IsEmpty)
            {
                throw new ModelConfigException($"'{Path}': {failures.Count} entries do not match the manifest's hashes; the file is damaged ({string.Join(", ", failures.Order().Take(4))})");
            }
        }

        public void Dispose() => _file.Dispose();
    }

    /// <summary>The Apple file: magic, a u64 length, a JSON header with the model's config and an
    /// entry (name, offset in the file, bytes, dtype, shape) per tensor. Only the rotations are
    /// read: <c>&lt;scope&gt;.sg.&lt;input&gt;</c> are the signs and <c>&lt;scope&gt;.Q.&lt;input&gt;</c> the small
    /// orthogonal factor (<c>embed.sg</c> and <c>embed.Q</c> for a vocabulary table).</summary>
    internal sealed class RotationFile : IDisposable
    {
        private readonly SafeFileHandle _file;
        private readonly Dictionary<string, (long Offset, long Bytes, string Dtype, long[] Shape)> _entries = new(StringComparer.Ordinal);
        private readonly long _length;

        public JsonObject Config { get; }

        private RotationFile(SafeFileHandle file, long length, JsonObject config)
        {
            _file = file;
            _length = length;
            Config = config;
        }

        public static RotationFile Open(string path)
        {
            var file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess);
            try
            {
                long length = RandomAccess.GetLength(file);
                var head = new byte[16];
                if (length < 16 || RandomAccess.Read(file, head, 0) != 16 || !head.AsSpan(0, 8).SequenceEqual(System.Text.Encoding.ASCII.GetBytes(RotationMagic)))
                {
                    throw new ModelConfigException($"'{path}' is not a {RotationMagic} weight file (the rotations are read from the Apple file)");
                }
                ulong n = BinaryPrimitives.ReadUInt64LittleEndian(head.AsSpan(8));
                if (n == 0 || n > 64 << 20 || 16 + (long)n > length)
                {
                    throw new ModelConfigException($"'{path}': a header of {n} bytes in a file of {length}");
                }
                var json = new byte[n];
                ReadFully(file, json, 16);
                var root = JsonNode.Parse(json) as JsonObject ?? throw new ModelConfigException($"'{path}': the header is not a JSON object");
                var config = root["config"] as JsonObject ?? throw new ModelConfigException($"'{path}': the header has no config");
                var result = new RotationFile(file, length, config);
                foreach (var e in root["entries"] as JsonArray ?? throw new ModelConfigException($"'{path}': the header lists no entries"))
                {
                    var o = e as JsonObject ?? throw new ModelConfigException($"'{path}': an entry that is not an object");
                    result._entries[(string)o["name"]!] = ((long)o["offset"]!, (long)o["nbytes"]!, (string)o["dtype"]!,
                        (o["shape"] as JsonArray)!.Select(v => (long)v!).ToArray());
                }
                return result;
            }
            catch
            {
                file.Dispose();
                throw;
            }
        }

        private float[] Floats(string name)
        {
            if (!_entries.TryGetValue(name, out var e))
            {
                throw new ModelConfigException($"the rotation file has no '{name}'");
            }
            long count = e.Shape.Aggregate(1L, (a, b) => a * b);
            if (e.Dtype != "<f4" || e.Bytes != 4 * count || e.Offset < 0 || e.Offset + e.Bytes > _length)
            {
                throw new ModelConfigException($"rotation '{name}': {e.Bytes} bytes of {e.Dtype} at {e.Offset} for [{string.Join(", ", e.Shape)}]");
            }
            var bytes = new byte[e.Bytes];
            ReadFully(_file, bytes, e.Offset);
            return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        }

        /// <summary>A layer's rotation for one input (<c>attn_in</c>, <c>o_in</c>, <c>gu</c>, <c>dn</c>).</summary>
        public Rotation Rotation(string scope, string input, bool transposeQ) =>
            new(Floats($"{scope}.sg.{input}"), Floats($"{scope}.Q.{input}"), transposeQ, $"{scope} {input}");

        /// <summary>A vocabulary table's rotation (<c>embed</c>, <c>head</c>).</summary>
        public Rotation Rotation(string table, bool transposeQ) =>
            new(Floats($"{table}.sg"), Floats($"{table}.Q"), transposeQ, table);

        public void Dispose() => _file.Dispose();
    }

    private static void ReadFully(SafeFileHandle file, Span<byte> buffer, long offset)
    {
        while (buffer.Length > 0)
        {
            int n = RandomAccess.Read(file, buffer, offset);
            if (n <= 0)
            {
                throw new EndOfStreamException("the weight file ended inside an entry");
            }
            buffer = buffer[n..];
            offset += n;
        }
    }
}
