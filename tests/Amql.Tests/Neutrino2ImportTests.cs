using System.Text.Json;
using Amql.Hf;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// The import of Fermion's compressed weight files (<see cref="Neutrino2Import"/>)
/// on fixtures/neutrino2-tiny: a random model written in the released files'
/// layout by make_neutrino2_tiny.py, with the logits transformers gives for the
/// tensors that script's own decoder reads out of it. The released weights are
/// not involved: these tests show that the importer and that script read the
/// written format alike and that the result runs as the looped architecture,
/// not that the format is the one Fermion's runtime reads.
/// </summary>
public sealed class Neutrino2ImportTests
{
    private readonly ITestOutputHelper _output;

    public Neutrino2ImportTests(ITestOutputHelper output) => _output = output;

    private static string Tiny => Path.Combine(AppContext.BaseDirectory, "fixtures", "neutrino2-tiny");
    private static string Server => Path.Combine(Tiny, "server.weights");
    private static string Rotations => Path.Combine(Tiny, "rotations.weights");
    private static readonly ArchMapper.EncodeOptions NoVision = new() { IncludeVision = false, IncludeMtp = false };

    internal static (int[] Ids, float[][] Logits) Golden()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Tiny, "golden.json")));
        return (doc.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray(),
            doc.RootElement.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray());
    }

    /// <summary>Unpacks the fixture and encodes it; returns the container.</summary>
    internal static string Container(string dir, Dtype dtype = Dtype.F32, bool transposeQ = false)
    {
        string checkpoint = Path.Combine(dir, "hf"), container = Path.Combine(dir, "c");
        Neutrino2Import.Unpack(Server, Rotations, checkpoint, new Neutrino2Import.Options { MatrixDtype = dtype, TransposeQ = transposeQ, Threads = 2 });
        ModelToContainer.Encode(checkpoint, container, "tiny", NoVision);
        return container;
    }

    [Fact]
    public void Unpacked_Model_Matches_Transformers_Logits()
    {
        using var dir = new TempDir();
        var (ids, golden) = Golden();
        double worst = ArchZooTests.WorstDiff(ArchZooTests.RunPrefill(Container(dir.Path), ids), golden);
        _output.WriteLine($"f32 matrices: worst logit diff {worst:G4}");
        Assert.True(worst < 2e-3, $"worst logit diff {worst:G4}");
    }

    /// <summary>At 16 bits every decoded value is the F32 one rounded (BF16 keeps 8 bits of mantissa,
    /// F16 11). The logits of this random model move far more than a trained one's would (0.45 at
    /// F16, 5.4 at BF16, of a largest logit of 12), so the values are what is held, not the logits.</summary>
    [Theory]
    [InlineData(Dtype.BF16, 1.0 / 256)]
    [InlineData(Dtype.F16, 1.0 / 2048)]
    public void Sixteen_Bit_Matrices_Are_The_F32_Ones_Rounded(Dtype dtype, double relative)
    {
        using var dir = new TempDir();
        string wide = Path.Combine(dir.Path, "wide"), narrow = Path.Combine(dir.Path, "narrow");
        Neutrino2Import.Unpack(Server, Rotations, wide, new Neutrino2Import.Options { MatrixDtype = Dtype.F32, Threads = 2 });
        Neutrino2Import.Unpack(Server, Rotations, narrow, new Neutrino2Import.Options { MatrixDtype = dtype, Threads = 2 });
        using var a = ModelDirectory.Open(wide);
        using var b = ModelDirectory.Open(narrow);
        foreach (string name in new[]
                 {
                     "model.llm.embed.weight", "model.llm.unembed.weight", "model.llm.layers.2.mlp.experts.w13_weight",
                     "model.llm.layers.2.mlp.experts.w2_weight", "model.llm.layers.2.attn.wk_dv.weight", "model.llm.layers.5.attn.wo_ud.weight",
                 })
        {
            Assert.Equal(dtype, b.Get(name).Info.Dtype);
            float[] x = BitPattern.WidenToF32(Dtype.F32, a.ReadRawBytes(name)), y = BitPattern.WidenToF32(dtype, b.ReadRawBytes(name));
            Assert.Equal(x.Length, y.Length);
            for (int i = 0; i < x.Length; i++)
            {
                if (Math.Abs(x[i] - y[i]) > relative * Math.Abs(x[i]) + 6e-8)
                {
                    Assert.Fail($"{name}[{i}]: {y[i]:G9} as {dtype.Label()}, {x[i]:G9} as F32");
                }
            }
        }
        var (ids, golden) = Golden();
        ModelToContainer.Encode(narrow, Path.Combine(dir.Path, "c"), "tiny", NoVision);
        double worst = ArchZooTests.WorstDiff(ArchZooTests.RunPrefill(Path.Combine(dir.Path, "c"), ids), golden);
        _output.WriteLine($"{dtype.Label()} matrices: worst logit diff {worst:G4}");
        Assert.True(worst < 8, $"worst logit diff {worst:G4}");
    }

    /// <summary>The decoded values the fixture's script recorded, for the tensors whose place in the
    /// checkpoint is plain to state: a wrong decode shows here by tensor, before any logit.</summary>
    [Fact]
    public void Decoded_Tensors_Have_The_Recorded_Values()
    {
        using var dir = new TempDir();
        string checkpoint = Path.Combine(dir.Path, "hf");
        var report = Neutrino2Import.Unpack(Server, Rotations, checkpoint, new Neutrino2Import.Options { MatrixDtype = Dtype.F32, Threads = 2 });
        Assert.Equal(7, report.Files.Count);        // six layers and the rest
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Tiny, "decoded-probe.json")));
        using var model = ModelDirectory.Open(checkpoint);
        var same = new (string Theirs, string Mine)[]
        {
            ("model.norm.weight", "model.llm.norm.weight"),
            ("model.embed_tokens.embed_norm.weight", "model.llm.embed_norm.weight"),
            ("model.final_input.query", "model.llm.attn_res.output_query"),
            ("lm_head.weight", "model.llm.unembed.weight"),
            ("model.embed_tokens.weight", "model.llm.embed.weight"),
            ("model.layers.3.mlp.experts.down_proj", "model.llm.layers.3.mlp.experts.w2_weight"),
            ("model.layers.3.self_attn.q_proj.linear.weight", "model.llm.layers.3.attn.wq_du.weight"),
            ("model.layers.3.self_attn.o_proj.linear.weight", "model.llm.layers.3.attn.wo_ud.weight"),
            ("model.layers.3.self_attn.k_proj.linear.weight", "model.llm.layers.3.attn.wk_dv.weight"),
            ("model.layers.3.mlp.gate.weight", "model.llm.layers.3.mlp.gate.weight"),
            ("model.layers.3.q_message_gate.down_proj.weight", "model.llm.layers.3.controllers.attn.down_weight"),
            ("model.layers.3.mlp_input.query", "model.llm.attn_res.mlp_queries.3"),
            ("model.layers.3.attention_input.query", "model.llm.attn_res.attn_queries.2"),
        };
        foreach (var (theirs, mine) in same)
        {
            var info = model.Get(mine).Info;
            float[] values = BitPattern.WidenToF32(info.Dtype, model.ReadRawBytes(mine));
            float[] expected = doc.RootElement.GetProperty(theirs).EnumerateArray().Select(v => v.GetSingle()).ToArray();
            // The script recorded the first two values, the middle one and the last. The head has no
            // padded rows in transformers and the embedding has them, so only the head's are offset.
            int n = theirs == "lm_head.weight" ? 136 * 576 : values.Length;
            int[] at = { 0, 1, n / 2, n - 1 };
            for (int i = 0; i < at.Length; i++)
            {
                Assert.True(Math.Abs(values[at[i]] - expected[i]) <= 1e-5 * Math.Max(1, Math.Abs(expected[i])),
                    $"{mine}[{at[i]}] is {values[at[i]]:G9}, the script decoded {expected[i]:G9}");
            }
        }
        // Rows past the unpadded vocabulary are zero in both tables.
        foreach (string table in new[] { "model.llm.embed.weight", "model.llm.unembed.weight" })
        {
            var info = model.Get(table).Info;
            Assert.Equal(new long[] { 144, 576 }, info.Shape);
            Assert.All(BitPattern.WidenToF32(info.Dtype, model.ReadRawBytes(table)).AsSpan(136 * 576).ToArray(), v => Assert.Equal(0f, v));
        }
        // The gate and up rows are interleaved the way the checkpoint keeps them.
        Assert.Equal(new long[] { 3, 1152, 576 }, model.Get("model.llm.layers.0.mlp.experts.w13_weight").Info.Shape);
        // What the files do not hold is not claimed by the config.
        using var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(checkpoint, "config.json")));
        Assert.False(config.RootElement.TryGetProperty("vision_config", out _));
        Assert.False(config.RootElement.TryGetProperty("mtp_config", out _));
        Assert.False(config.RootElement.TryGetProperty("quantization_config", out _));
        Assert.Equal("inkling2_loop", config.RootElement.GetProperty("model_type").GetString());
    }

    /// <summary>A tile's states, read here from the bit string itself: the 16 bits ending at bit
    /// (t + 1) x rate of a circular, most-significant-bit-first string.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(8)]
    public void A_Tile_Is_A_Circular_Bit_String_Of_Overlapping_States(int rate)
    {
        var random = new Random(rate);
        var table = new byte[4096];
        random.NextBytes(table);
        float[] book = Neutrino2Import.Codebook(table);
        var tile = new byte[18 * rate];
        random.NextBytes(tile);
        var weights = new float[576];
        Neutrino2Import.DecodeTile(tile, rate, book, weights);

        string bits = string.Concat(tile.Select(b => Convert.ToString(b, 2).PadLeft(8, '0')));
        for (int t = 0; t < 144; t++)
        {
            int end = (t + 1) * rate;
            string window = end >= 16 ? bits.Substring(end - 16, 16) : bits[^(16 - end)..] + bits[..end];
            int state = Convert.ToInt32(window, 2);
            // The scramble, written out apart from the importer's.
            int m = state;
            m ^= m >> 8;
            m = (m * 0x88B5) & 0xFFFF;
            m ^= m >> 7;
            m = (m * 0xDB2D) & 0xFFFF;
            m ^= m >> 9;
            for (int i = 0; i < 4; i++)
            {
                float v = (sbyte)table[4 * (m & 1023) + ((i + (m >> 14)) & 3)] / 36f;
                if (((m >> (10 + i)) & 1) != 0)
                {
                    v = -v;
                }
                Assert.Equal(v, weights[4 * t + i]);
            }
        }
    }

    [Fact]
    public void Codes_Are_Packed_Least_Significant_Bit_First()
    {
        // 5-bit codes 1, 2, 3, 31, 0, 17 → bits 10000 01000 11000 11111 00000 10001, low bit first.
        int[] codes = { 1, 2, 3, 31, 0, 17 };
        var packed = new byte[4];
        for (int i = 0; i < codes.Length; i++)
        {
            for (int b = 0; b < 5; b++)
            {
                if (((codes[i] >> b) & 1) != 0)
                {
                    packed[(5 * i + b) / 8] |= (byte)(1 << ((5 * i + b) % 8));
                }
            }
        }
        float[] levels = Neutrino2Import.Levels(5);
        var row = new float[6];
        Neutrino2Import.DecodeCodes(packed, 0, 5, levels, new[] { (Half)2f, (Half)0.5f }, 3, row);
        for (int i = 0; i < codes.Length; i++)
        {
            Assert.Equal(levels[codes[i]] * (i < 3 ? 2f : 0.5f), row[i]);
        }
        Assert.True(levels.Zip(levels.Skip(1)).All(p => p.First < p.Second));
        Assert.Equal(32, levels.Length);
    }

    /// <summary>The published 4-bit levels are the Lloyd-Max levels of a unit normal, which is the
    /// ground for computing the 3- and 5-bit ones that way.</summary>
    [Fact]
    public void The_Levels_Are_The_Lloyd_Max_Levels_Of_A_Unit_Normal()
    {
        foreach (int bits in new[] { 3, 4, 5 })
        {
            double[] computed = Neutrino2Import.LloydMaxNormal(bits);
            float[] levels = Neutrino2Import.Levels(bits);
            for (int i = 0; i < computed.Length; i++)
            {
                double used = levels[computed.Length + i];
                Assert.True(Math.Abs(computed[i] - used) < 1e-6 * Math.Max(1, used), $"{bits} bits, level {i}: computed {computed[i]:G12}, used {used:G12}");
                Assert.Equal(-levels[computed.Length + i], levels[computed.Length - 1 - i]);
            }
        }
    }

    [Fact]
    public void A_Rotation_Is_Signs_Times_A_Small_Factor_Kronecker_Hadamard()
    {
        // R = diag(s) (Qᵀ ⊗ H) built densely; Undo must give x Rᵀ.
        var random = new Random(7);
        int blocks = 3, size = 8, n = blocks * size;
        double angle = 0.7;
        float[] q =
        {
            (float)Math.Cos(angle), (float)-Math.Sin(angle), 0,
            (float)Math.Sin(angle), (float)Math.Cos(angle), 0,
            0, 0, 1,
        };
        float[] signs = Enumerable.Range(0, n).Select(_ => random.Next(2) == 0 ? -1f : 1f).ToArray();
        var h = new double[size, size];
        for (int a = 0; a < size; a++)
        {
            for (int b = 0; b < size; b++)
            {
                h[a, b] = (System.Numerics.BitOperations.PopCount((uint)(a & b)) % 2 == 0 ? 1 : -1) / Math.Sqrt(size);
            }
        }
        var r = new double[n, n];
        for (int i = 0; i < blocks; i++)
        {
            for (int j = 0; j < blocks; j++)
            {
                for (int a = 0; a < size; a++)
                {
                    for (int b = 0; b < size; b++)
                    {
                        r[i * size + a, j * size + b] = signs[i * size + a] * q[j * blocks + i] * h[a, b];
                    }
                }
            }
        }
        float[] x = Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() - 0.5)).ToArray();
        var expected = new double[n];
        for (int k = 0; k < n; k++)
        {
            for (int c = 0; c < n; c++)
            {
                expected[k] += x[c] * r[k, c];      // (x Rᵀ)[k] = Σ_c x[c] R[k, c]
            }
        }
        var row = (float[])x.Clone();
        new Neutrino2Import.Rotation(signs, q, transposeQ: false, "test").Undo(row, new float[n]);
        for (int k = 0; k < n; k++)
        {
            Assert.True(Math.Abs(row[k] - expected[k]) < 1e-5, $"element {k}: {row[k]} against {expected[k]}");
        }
        // Orthogonal: the length is kept. The other reading of the factor gives another vector.
        Assert.Equal(x.Sum(v => (double)v * v), row.Sum(v => (double)v * v), 5);
        var other = (float[])x.Clone();
        new Neutrino2Import.Rotation(signs, q, transposeQ: true, "test").Undo(other, new float[n]);
        Assert.Contains(Enumerable.Range(0, n), k => Math.Abs(other[k] - row[k]) > 1e-3);

        var skewed = (float[])q.Clone();
        skewed[0] += 0.1f;
        Assert.Throws<ModelConfigException>(() => new Neutrino2Import.Rotation(signs, skewed, false, "test"));
        var notSigns = (float[])signs.Clone();
        notSigns[3] = 0.5f;
        Assert.Throws<ModelConfigException>(() => new Neutrino2Import.Rotation(notSigns, q, false, "test"));
    }

    [Fact]
    public void Message_Queries_Split_Into_The_Checkpoints_Two_Tensors()
    {
        // [2 layers, (q, k, v, ffn), 1] as F32 0..7 → queries rows (q, ffn) per layer, kv rows (k, v) per layer.
        float[] values = { 0, 1, 2, 3, 4, 5, 6, 7 };
        byte[] data = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        var parts = Neutrino2Import.ToCheckpoint("message_input.query", data, Dtype.F32, new long[] { 2, 4, 1 }).ToList();
        float[] Floats(byte[] b) => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(b).ToArray();
        Assert.Equal("middle_cycle_cross_pass_queries", parts[0].Name);
        Assert.Equal(new float[] { 0, 3, 4, 7 }, Floats(parts[0].Data));
        Assert.Equal("middle_cycle_cross_pass_kv_queries", parts[1].Name);
        Assert.Equal(new float[] { 1, 2, 5, 6 }, Floats(parts[1].Data));
        Assert.Equal(new long[] { 4, 1 }, parts[0].Shape);
        Assert.Throws<ModelConfigException>(() => Neutrino2Import.ToCheckpoint("layers.0.something.new", data, Dtype.F32, new long[] { 8 }).ToList());
    }

    [Fact]
    public void A_Damaged_File_And_A_Wrong_Companion_Are_Refused()
    {
        using var dir = new TempDir();
        // One byte of a tensor changed: its hash no longer matches.
        string damaged = Path.Combine(dir.Path, "damaged.weights");
        byte[] bytes = File.ReadAllBytes(Server);
        bytes[^5000] ^= 0x40;
        File.WriteAllBytes(damaged, bytes);
        var ex = Assert.Throws<ModelConfigException>(() => Neutrino2Import.Unpack(damaged, Rotations, Path.Combine(dir.Path, "a")));
        Assert.Contains("hashes", ex.Message);
        // A truncated file does not match its manifest.
        string cut = Path.Combine(dir.Path, "cut.weights");
        File.WriteAllBytes(cut, bytes.AsSpan(0, bytes.Length - 1000).ToArray());
        Assert.Throws<ModelConfigException>(() => Neutrino2Import.Unpack(cut, Rotations, Path.Combine(dir.Path, "b")));
        // The two files the other way round.
        Assert.Throws<ModelConfigException>(() => Neutrino2Import.Unpack(Rotations, Server, Path.Combine(dir.Path, "c")));
        Assert.True(Neutrino2Import.IsServerFile(Server));
        Assert.False(Neutrino2Import.IsServerFile(Rotations));
        Assert.True(Neutrino2Import.IsRotationFile(Rotations));
    }

    /// <summary>The switch for the factor's other reading changes the model, and the comparison with
    /// a base checkpoint tells the two apart: a model compared with itself scores 1, with the other
    /// reading far less.</summary>
    [Fact]
    public void The_Comparison_With_A_Base_Checkpoint_Shows_A_Rotation_Read_Wrongly()
    {
        using var dir = new TempDir();
        string right = Path.Combine(dir.Path, "right"), wrong = Path.Combine(dir.Path, "wrong");
        Neutrino2Import.Unpack(Server, Rotations, right, new Neutrino2Import.Options { MatrixDtype = Dtype.F32, Threads = 2 });
        Neutrino2Import.Unpack(Server, Rotations, wrong, new Neutrino2Import.Options { MatrixDtype = Dtype.F32, TransposeQ = true, Threads = 2 });
        var same = Neutrino2Import.CompareWithBase(right, right, new[] { 0, 3 });
        Assert.Equal(12, same.Count);
        Assert.All(same, s => Assert.True(s.Cosine > 0.9999, $"{s.Tensor}: {s.Cosine}"));
        var other = Neutrino2Import.CompareWithBase(wrong, right, new[] { 0, 3 });
        _output.WriteLine(string.Join(", ", other.Select(s => s.Cosine.ToString("F3"))));
        // A factor of 3 x 3 (the output projection's input) is little changed by its transpose; the 9 x 9 ones are.
        Assert.True(other.Average(s => s.Cosine) < 0.5);
        Assert.True(other.Count(s => Math.Abs(s.Cosine) < 0.2) >= 9);
    }
}

/// <summary>
/// The unpacked tiny model on the device engine: every position of a prompt and
/// greedy steps after it, against the planned CPU path, as DepthGpuTests holds
/// the looped fixture. A looped stack runs by visit, one sequence at a time
/// (the engine says so in <see cref="GpuEngine.BatchRefusal"/>). Skips without
/// a CUDA device.
/// </summary>
[Collection("gpu")]
public sealed class Neutrino2GpuTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _kvFormat = GpuEngine.RequestedKvFormat;

    public Neutrino2GpuTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => GpuEngine.RequestedKvFormat = _kvFormat;

    [Fact]
    public void Unpacked_Model_On_The_Gpu_Matches_The_Planned_Cpu_Path()
    {
        CudaShim.Reset();
        if (!CudaShim.Enabled)
        {
            _output.WriteLine("skipped: no CUDA device");
            return;
        }
        using var dir = new TempDir();
        using var container = Vindex3Container.Open(Neutrino2ImportTests.Container(dir.Path));
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, "target", store);
        Assert.True(plan.RunsByVisit);
        Assert.Null(GpuEngine.Unsupported(plan));
        using var gpu = GpuEngine.TryCreate(plan, new WeightLoader(store), out var reason);
        Assert.True(gpu is not null, reason);
        _output.WriteLine($"batched steps: {gpu.BatchRefusal ?? "available"}");
        gpu.ExactPrefill = true;
        var (ids, golden) = Neutrino2ImportTests.Golden();
        foreach (int length in new[] { 3, 12, 40 })
        {
            var prompt = Enumerable.Range(0, length).Select(i => ids[i % ids.Length]).ToArray();
            var all = prompt.ToList();
            var reference = new List<float[]>();
            using (var cpu = new DecodeSession(plan, store) { AllowGpuEngine = false })
            {
                foreach (int t in prompt)
                {
                    reference.Add((cpu.Position == 0 ? cpu.Prefill([t]) : cpu.Step(t)).FirstRow().ToArray());
                }
                for (int s = 0; s < 4; s++)
                {
                    all.Add(Sampler.ArgMax(reference[^1]));
                    reference.Add(cpu.Step(all[^1]).FirstRow().ToArray());
                }
            }
            foreach (var (format, tolerance) in new[] { ("f32", 1e-3), ("fp16", 2e-2) })
            {
                GpuEngine.RequestedKvFormat = format;
                var seq = gpu.NewSequence();
                try
                {
                    var mine = gpu.PrefillAll(seq, prompt).ToList();
                    for (int s = 0; s < 4; s++)
                    {
                        mine.Add(gpu.Step([seq], [all[length + s]])[0]);
                    }
                    double worst = 0;
                    for (int t = 0; t < mine.Count; t++)
                    {
                        double scale = Math.Max(1.0, reference[t].Max(Math.Abs));
                        double diff = Enumerable.Range(0, reference[t].Length).Max(i => Math.Abs((double)mine[t][i] - reference[t][i]));
                        Assert.True(diff <= tolerance * scale, $"{length}-token prompt, {format} rows, position {t}: worst logit diff {diff:G4} (largest logit {scale:G4})");
                        worst = Math.Max(worst, diff);
                    }
                    _output.WriteLine($"{length}-token prompt, {format} rows: worst logit diff against the CPU {worst:G3}");
                    if (length == 12 && format == "f32")
                    {
                        // The same positions transformers computed.
                        double against = ArchZooTests.WorstDiff(mine.Take(12).ToArray(), golden);
                        _output.WriteLine($"GPU against transformers: worst logit diff {against:G3}");
                        Assert.True(against < 2e-2, $"GPU against transformers: {against:G4}");
                    }
                }
                finally
                {
                    gpu.Release(seq);
                }
            }
        }
    }
}
