using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Train;
using Amql.Vindex3;
using Xunit;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Attention-to-recurrent conversion (<c>amql-cli convert-mixer</c>, the optimiser's <c>convert</c> axis): a softmax
/// layer becomes a gated-delta layer initialised from its projections, loads in the runtime, matches a host reference
/// of the gated delta rule, and is trained by attention transfer, whose gradient is checked against central differences.
/// </summary>
public class MixerConversionTests
{
    private readonly ITestOutputHelper _output;

    public MixerConversionTests(ITestOutputHelper output) => _output = output;

    private static string Zoo => Path.Combine(AppContext.BaseDirectory, "fixtures", "arch-zoo");

    /// <summary>A char-level tokenizer over the zoo models' 128 ids.</summary>
    internal static void WriteCharTokenizer(string dir)
    {
        var vocab = new JsonObject();
        string chars = "abcdefghijklmnopqrstuvwxyz .,";
        for (int i = 0; i < 128; i++)
            vocab[i < 3 ? $"<s{i}>" : i - 3 < chars.Length ? chars[i - 3].ToString() : $"<t{i}>"] = i;
        var root = new JsonObject { ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new JsonArray() } };
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), root.ToJsonString());
    }

    internal const string Calibration =
        "the quick brown fox jumps over the lazy dog. a stitch in time saves nine, and the early bird catches the worm. " +
        "all that glitters is not gold. the pen is mightier than the sword, and actions speak louder than words. " +
        "when in rome, do as the romans do. two heads are better than one. better late than never, they say. ";

    internal static string Encode(TempDir dir, string family, string name = "c")
    {
        string path = Path.Combine(dir.Path, name);
        ModelToContainer.Encode(Path.Combine(Zoo, family), path, family,
            new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        WriteCharTokenizer(path);
        return path;
    }

    private static (Vindex3Container Container, OperandStore Store, ComponentOpPlan Plan) Open(string path)
    {
        var c = Vindex3Container.Open(path);
        var s = c.CreateOperandStore();
        return (c, s, Planner.Plan(c, "target", s));
    }

    private static List<int[]> Windows(int count, int seq, int seed = 7)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, seq).Select(_ => 3 + rng.Next(29)).ToArray()).ToList();
    }

    private static GdnGeometry ConvertLayer(string source, string dest, int layer)
    {
        var (c, s, plan) = Open(source);
        using (c)
        using (s)
        {
            var g = MixerConversion.GeometryFor(Primary(c).Execution!, plan.Layers[layer].Attention!);
            var mixer = MixerConversion.Initialise(s, plan.Layers[layer].Attention!, g, layer, plan.HiddenSize);
            MixerConversion.Write(source, dest, [mixer], g);
            return g;
        }
    }

    private static Component Primary(Vindex3Container c) => c.Graph!.Components.First(x => x.Role == ComponentRole.PrimaryText);

    /// <summary>The gated delta rule written out plainly (one sequence, zero initial state), from the weights a
    /// container stores: the reference the trainer's and the runtime's operators are held to.</summary>
    private static float[] HostGatedDelta(OperandStore store, string stack, int layer, GdnGeometry g, double eps, float[] h, int seq, int hidden)
    {
        float[] W(string name) => store.ResolveWidened(stack, $"{layer}.linear_attn.{name}").Values;
        var wqkv = W("in_proj_qkv.weight");
        var wz = W("in_proj_z.weight");
        var wa = W("in_proj_a.weight");
        var wb = W("in_proj_b.weight");
        var conv = W("conv1d.weight");
        var aLog = W("A_log");
        var dtBias = W("dt_bias");
        var norm = W("norm.weight");
        var wo = W("out_proj.weight");
        double[] Mat(float[] w, int rows, int t)
        {
            var r = new double[rows];
            for (int i = 0; i < rows; i++)
                for (int c = 0; c < hidden; c++) r[i] += (double)w[i * hidden + c] * h[t * hidden + c];
            return r;
        }
        static double Silu(double x) => x / (1 + Math.Exp(-x));
        var stream = Enumerable.Range(0, seq).Select(t => Mat(wqkv, g.ConvDim, t)).ToArray();
        int dk = g.KeyHeadDim, dv = g.ValueHeadDim, ratio = g.ValueHeads / g.KeyHeads;
        var state = new double[g.ValueHeads, dk, dv];
        var output = new float[seq * hidden];
        for (int t = 0; t < seq; t++)
        {
            var mixed = new double[g.ConvDim];
            for (int c = 0; c < g.ConvDim; c++)
            {
                double acc = 0;
                for (int k = 0; k < g.ConvKernel; k++)
                {
                    int at = t - (g.ConvKernel - 1) + k;
                    if (at >= 0) acc += conv[c * g.ConvKernel + k] * stream[at][c];
                }
                mixed[c] = Silu(acc);
            }
            var z = Mat(wz, g.ValueDim, t);
            var a = Mat(wa, g.ValueHeads, t);
            var b = Mat(wb, g.ValueHeads, t);
            var core = new double[g.ValueDim];
            for (int vh = 0; vh < g.ValueHeads; vh++)
            {
                int kh = vh / ratio;
                double[] Unit(int offset)
                {
                    var x = Enumerable.Range(0, dk).Select(i => mixed[offset + kh * dk + i]).ToArray();
                    double n = Math.Sqrt(x.Sum(v => v * v) + GatedDeltaKernel.QkL2NormEps);
                    return x.Select(v => v / n).ToArray();
                }
                var q = Unit(0);
                var k = Unit(g.KeyDim);
                double softplus = Math.Log(1 + Math.Exp(a[vh] + dtBias[vh]));
                double decay = Math.Exp(-Math.Exp(aLog[vh]) * softplus);
                double beta = 1 / (1 + Math.Exp(-b[vh]));
                for (int i = 0; i < dk; i++)
                    for (int j = 0; j < dv; j++) state[vh, i, j] *= decay;
                for (int j = 0; j < dv; j++)
                {
                    double kv = 0;
                    for (int i = 0; i < dk; i++) kv += state[vh, i, j] * k[i];
                    double delta = (mixed[2 * g.KeyDim + vh * dv + j] - kv) * beta;
                    for (int i = 0; i < dk; i++) state[vh, i, j] += k[i] * delta;
                }
                for (int j = 0; j < dv; j++)
                {
                    double o = 0;
                    for (int i = 0; i < dk; i++) o += state[vh, i, j] * q[i];
                    core[vh * dv + j] = o / Math.Sqrt(dk);
                }
                double ms = Enumerable.Range(0, dv).Sum(j => core[vh * dv + j] * core[vh * dv + j]) / dv;
                for (int j = 0; j < dv; j++)
                {
                    double zi = z[vh * dv + j];
                    double gate = g.SigmoidGate ? 1 / (1 + Math.Exp(-zi)) : Silu(zi);
                    core[vh * dv + j] = core[vh * dv + j] / Math.Sqrt(ms + eps) * norm[j] * gate;
                }
            }
            for (int o = 0; o < hidden; o++)
            {
                double acc = 0;
                for (int i = 0; i < g.ValueDim; i++) acc += (double)wo[o * g.ValueDim + i] * core[i];
                output[t * hidden + o] = (float)acc;
            }
        }
        return output;
    }

    [Fact]
    public void Converted_layer_loads_and_matches_a_host_gated_delta_reference()
    {
        using var dir = new TempDir();
        string source = Encode(dir, "llama");
        string dest = Path.Combine(dir.Path, "converted");
        var g = ConvertLayer(source, dest, 1);
        // GQA 4 query / 2 KV heads of 16: one key and one value head per query head, a sigmoid gate on z = 0.
        Assert.Equal(new GdnGeometry(4, 16, 4, 16, 4, true), g);

        var (c, s, plan) = Open(dest);
        using (c)
        using (s)
        {
            Assert.True(c.VerifyIntegrity().Ok);
            Assert.NotNull(plan.Layers[1].LinearAttention);
            Assert.All(new[] { 0, 2, 3 }, l => Assert.NotNull(plan.Layers[l].Attention));
            Assert.Equal(LayerOperators.LinearAttention, Primary(c).Attention![1].Operator);
            string stack = plan.Layers[1].LinearAttention!.InProjQkv.ObjectId;
            Assert.DoesNotContain(s.TensorNames(stack), n => n.StartsWith("1.self_attn.", StringComparison.Ordinal));

            // The trainer's mixer on the input the original model gives layer 1 (layers before it are unchanged).
            var (oc, os, original) = Open(source);
            using (oc)
            using (os)
            {
                var windows = Windows(1, 6);
                var act = AttentionTransfer.Capture(original, os, new CpuBackend(), windows, [1])[1];
                using var model = new TrainableModel(plan, s, new CpuBackend(), TrainSelection.From(["^$"], []), 6);
                using var tape = new Tape(model.Backend) { Recording = false };
                var input = model.Backend.Alloc(6, plan.HiddenSize);
                model.Backend.Upload(input, act.Input);
                var mine = model.MixerOf(tape, tape.Leaf(input, false), 1, 1, 6).Value.ToArray();
                var host = HostGatedDelta(s, stack, 1, g, plan.Layers[1].LinearAttention!.NormEps, act.Input, 6, plan.HiddenSize);
                double worst = mine.Zip(host, (x, y) => Math.Abs(x - y)).Max();
                double scale = host.Max(Math.Abs);
                _output.WriteLine($"mixer vs host: worst {worst:G3} of {scale:G3}");
                Assert.True(worst < 1e-4 * Math.Max(1, scale), $"worst {worst}");
                Assert.True(scale > 1e-3, "the initialised mixer is not silent");
            }

            // The runtime and the trainer agree on the whole converted model, and a prefill equals stepping.
            var ids = windows6();
            var runtime = ArchZooTests.RunPrefill(dest, ids);
            using (var model = new TrainableModel(plan, s, new CpuBackend(), TrainSelection.From(["^$"], []), ids.Length))
            {
                var logits = model.Logits(new TokenBatch { Ids = ids, Targets = new int[ids.Length], Batch = 1, Seq = ids.Length });
                int vocab = runtime[0].Length;
                double worst = 0;
                for (int t = 0; t < ids.Length; t++)
                    for (int v = 0; v < vocab; v++) worst = Math.Max(worst, Math.Abs(runtime[t][v] - logits[t * vocab + v]));
                Assert.True(worst < 1e-3, $"runtime vs trainer {worst}");
            }
            using var session = new DecodeSession(plan, s) { AllowGpuEngine = false };
            var last = session.Prefill(ids[..3]).FirstRow().ToArray();
            for (int t = 3; t < ids.Length; t++) last = session.Step(ids[t]).FirstRow().ToArray();
            double stepDiff = last.Zip(runtime[^1], (x, y) => Math.Abs(x - y)).Max();
            Assert.True(stepDiff < 1e-3, $"prefill vs steps {stepDiff}");
        }

        static int[] windows6() => [5, 9, 12, 3, 30, 7, 11];
    }

    /// <summary>The initial mapping, tensor by tensor, on GQA attention (4 query heads over 2 KV heads of 16).</summary>
    [Fact]
    public void Initialisation_maps_attention_weights_exactly()
    {
        using var dir = new TempDir();
        string source = Encode(dir, "llama");
        var (c, s, plan) = Open(source);
        using (c)
        using (s)
        {
            var a = plan.Layers[1].Attention!;
            var g = MixerConversion.GeometryFor(Primary(c).Execution!, a);
            var m = MixerConversion.Initialise(s, a, g, 1, plan.HiddenSize);
            int hidden = plan.HiddenSize, d = a.HeadDim, qGroup = a.NumQHeads / a.NumKvHeads;
            Assert.Equal(2, qGroup);
            var wq = s.ResolveWidened(a.QProj).Values;
            var wk = s.ResolveWidened(a.KProj).Values;
            var wv = s.ResolveWidened(a.VProj).Values;
            var wo = s.ResolveWidened(a.OProj).Values;
            var qkv = m.Tensors["in_proj_qkv.weight"].Values;
            Assert.Equal(new long[] { g.ConvDim, hidden }, m.Tensors["in_proj_qkv.weight"].Shape);
            float[] Row(float[] w, int r) => w.AsSpan(r * hidden, hidden).ToArray();
            for (int h = 0; h < a.NumQHeads; h++)
                for (int i = 0; i < d; i++)
                {
                    Assert.Equal(Row(wq, h * d + i), Row(qkv, h * d + i));
                    Assert.Equal(Row(wk, (h / qGroup) * d + i), Row(qkv, g.KeyDim + h * d + i));
                    Assert.Equal(Row(wv, (h / qGroup) * d + i), Row(qkv, 2 * g.KeyDim + h * d + i));
                }
            var conv = m.Tensors["conv1d.weight"];
            Assert.Equal(new long[] { g.ConvDim, 1, g.ConvKernel }, conv.Shape);
            for (int ch = 0; ch < g.ConvDim; ch++)
                for (int k = 0; k < g.ConvKernel; k++)
                    Assert.Equal(k == g.ConvKernel - 1 ? 1f : 0f, conv.Values[ch * g.ConvKernel + k]);
            // No output gate: z = 0 under a sigmoid gate (½), compensated by a norm weight of 2.
            Assert.All(m.Tensors["in_proj_z.weight"].Values, v => Assert.Equal(0f, v));
            Assert.All(m.Tensors["norm.weight"].Values, v => Assert.Equal(2f, v));
            Assert.All(m.Tensors["in_proj_a.weight"].Values, v => Assert.Equal(0f, v));
            Assert.All(m.Tensors["in_proj_b.weight"].Values, v => Assert.Equal(0f, v));
            Assert.Equal(wo, m.Tensors["out_proj.weight"].Values);
            var aLog = m.Tensors["A_log"].Values;
            var dt = m.Tensors["dt_bias"].Values.Select(b => Math.Log(1 + Math.Exp(b))).ToArray();
            Assert.Equal(0, aLog[0], 1e-6);
            Assert.Equal(Math.Log(16), aLog[^1], 1e-5);
            Assert.Equal(1e-3, dt[0], 1e-6);
            Assert.Equal(1e-1, dt[^1], 1e-5);
        }
    }

    [Fact]
    public void Output_gate_becomes_z_and_hybrid_layout_is_kept()
    {
        using var dir = new TempDir();
        // A gated query projection: its gate half is z under a sigmoid, the norm weight 1.
        var gated = SyntheticModel.BuildSpec(new Dims(Layers: 3, OutputGate: true, Hidden: 8, HeadDim: 4));
        string source = Path.Combine(dir.Path, "gated");
        ContainerEncoder.Encode(source, gated);
        var (c, s, plan) = Open(source);
        using (c)
        using (s)
        {
            var a = plan.Layers[1].Attention!;
            var g = MixerConversion.GeometryFor(Primary(c).Execution!, a);
            var m = MixerConversion.Initialise(s, a, g, 1, plan.HiddenSize);
            var wq = s.ResolveWidened(a.QProj).Values;
            var z = m.Tensors["in_proj_z.weight"].Values;
            int hidden = plan.HiddenSize, d = a.HeadDim;
            for (int h = 0; h < a.NumQHeads; h++)
                for (int i = 0; i < d; i++)
                    for (int col = 0; col < hidden; col++)
                        Assert.Equal(wq[((h * 2 * d) + d + i) * hidden + col], z[(h * d + i) * hidden + col]);
            Assert.All(m.Tensors["norm.weight"].Values, w => Assert.Equal(1f, w));
        }

        // A hybrid stack keeps its own linear layout (SiLU gate here): the converted layer takes it.
        string hybrid = Path.Combine(dir.Path, "hybrid");
        ContainerEncoder.Encode(hybrid, SyntheticModel.BuildSpec(new Dims(Layers: 3, LinearLayer0: true)));
        string dest = Path.Combine(dir.Path, "hybrid-converted");
        var layout = ConvertLayer(hybrid, dest, 1);
        Assert.False(layout.SigmoidGate);
        var (hc, hs, hp) = Open(dest);
        using (hc)
        using (hs)
        {
            Assert.NotNull(hp.Layers[0].LinearAttention);
            Assert.NotNull(hp.Layers[1].LinearAttention);
            Assert.NotNull(hp.Layers[2].Attention);
            Assert.Contains("already recurrent", MixerConversion.LayerRefusal(hp, 0));
        }

        // An output-gated attention cannot take a SiLU layout: its gate half is a sigmoid's input.
        var gatedAttention = Open(source);
        using (gatedAttention.Container) using (gatedAttention.Store)
        {
            var attention = gatedAttention.Plan.Layers[1].Attention!;
            var silu = MixerConversion.GeometryFor(Primary(gatedAttention.Container).Execution!, attention) with { SigmoidGate = false };
            Assert.Contains("SiLU", MixerConversion.GeometryRefusal(silu, attention, 1));
        }

        // A depth prune of a converted container renumbers its conversion record.
        string pruned = Path.Combine(dir.Path, "pruned");
        LayerPruner.Prune(dest, pruned, new PruneOptions(long.MaxValue, Reduction: Amql.Cli.Optimiser.Empty with { Drop = [0] }));
        using var prunedContainer = Vindex3Container.Open(pruned);
        Assert.Equal([0], prunedContainer.Index.Extra!["convert"].GetProperty("layers").EnumerateArray().Select(e => e.GetInt32()));
    }

    [Fact]
    public void Attention_transfer_lowers_the_loss()
    {
        using var dir = new TempDir();
        string source = Encode(dir, "llama");
        string dest = Path.Combine(dir.Path, "converted");
        ConvertLayer(source, dest, 2);
        var (oc, os, original) = Open(source);
        var (c, s, plan) = Open(dest);
        using (oc) using (os) using (c) using (s)
        {
            var act = AttentionTransfer.Capture(original, os, new CpuBackend(), Windows(64, 32), [2])[2];
            var (weights, result) = AttentionTransfer.Train(plan, s, new CpuBackend(), 2, act, new TransferOptions(Steps: 200, Batch: 4, LearningRate: 3e-3));
            _output.WriteLine($"relative residual {result.InitialRelative:F4} -> {result.FinalRelative:F4}, loss {result.InitialLoss:G4} " +
                              $"-> {result.FittedLoss:G4} (output scale fitted) -> {result.FinalLoss:G4} (trained)");
            // The output-scale fit alone is not training: AdamW must take the held-out loss well below where it starts.
            Assert.True(result.FittedLoss <= result.InitialLoss, $"{result.InitialLoss} -> {result.FittedLoss}");
            Assert.True(result.FinalLoss < 0.8 * result.FittedLoss, $"{result.FittedLoss} -> {result.FinalLoss}");
            Assert.Equal(MixerConversion.TensorNames.Order(StringComparer.Ordinal), weights.Keys.Order(StringComparer.Ordinal));

            // A silent target is a capture that did not happen, not a perfect fit.
            var silent = act with { Output = new float[act.Output.Length] };
            Assert.Contains("zero", Assert.Throws<InvalidOperationException>(() =>
                AttentionTransfer.Train(plan, s, new CpuBackend(), 2, silent, new TransferOptions(Steps: 1))).Message);
        }
    }

    /// <summary>The transfer gradient (the MSE's 2d/n seeding the trainer's backward through the gated delta rule,
    /// its gates, conv and gated norm) against central differences of the loss, on the managed backend.</summary>
    [Fact]
    public void Transfer_gradient_matches_central_differences()
    {
        using var dir = new TempDir();
        string source = Encode(dir, "llama");
        string dest = Path.Combine(dir.Path, "converted");
        ConvertLayer(source, dest, 1);
        var (oc, os, original) = Open(source);
        var (c, s, plan) = Open(dest);
        using (oc) using (os) using (c) using (s)
        {
            var b = new CpuBackend();
            var act = AttentionTransfer.Capture(original, os, b, Windows(2, 5), [1])[1];
            using var model = new TrainableModel(AttentionTransfer.LayerAlone(plan, 1), s, b, AttentionTransfer.MixerSelection(1), 5);
            // Move off the initialisation (zero a/b projections) so every parameter has a gradient.
            var rng = new Random(3);
            foreach (var p in model.Parameters.Trainable)
            {
                var v = p.Value.ToArray();
                for (int i = 0; i < v.Length; i++) v[i] += (float)(0.05 * (rng.NextDouble() - 0.5));
                b.Upload(p.Value, v);
            }
            int[] pick = [0, 1];
            model.Parameters.ZeroGrads();
            AttentionTransfer.Loss(model, 0, act, pick, backward: true);
            int checkedCount = 0;
            foreach (var p in model.Parameters.Trainable)
            {
                var grad = p.Grad!.ToArray();
                var values = p.Value.ToArray();
                foreach (int i in Enumerable.Range(0, grad.Length).OrderByDescending(i => Math.Abs(grad[i])).Take(3))
                {
                    double eps = 1e-2 * Math.Max(1e-2, Math.Abs(values[i]));
                    double Probe(double delta)
                    {
                        var moved = (float[])values.Clone();
                        moved[i] = (float)(values[i] + delta);
                        b.Upload(p.Value, moved);
                        double l = AttentionTransfer.Loss(model, 0, act, pick, backward: false);
                        b.Upload(p.Value, values);
                        return l;
                    }
                    double numeric = (Probe(eps) - Probe(-eps)) / (2 * eps);
                    double tolerance = 2e-2 * Math.Max(Math.Abs(numeric), Math.Abs(grad[i])) + 1e-6;
                    _output.WriteLine($"{p.Ref.TensorName}[{i}]: analytic {grad[i]:G5} numeric {numeric:G5}");
                    Assert.True(Math.Abs(numeric - grad[i]) <= tolerance, $"{p.Ref.TensorName}[{i}]: {grad[i]} vs {numeric}");
                    checkedCount++;
                }
            }
            Assert.Equal(MixerConversion.TensorNames.Length * 3, checkedCount);
        }
    }

    /// <summary>The same transfer step on CUDA as on the managed backend (value heads 32 wide: the device delta rule
    /// takes a multiple of 32). Returns early without a GPU.</summary>
    [Fact]
    public void Transfer_gradient_cuda_matches_cpu()
    {
        var gpu = CudaBackend.TryCreate(out var why);
        if (gpu is null)
        {
            _output.WriteLine($"skipped: {why}");
            return;
        }
        using (gpu)
        {
            using var dir = new TempDir();
            string source = Path.Combine(dir.Path, "wide");
            ContainerEncoder.Encode(source, SyntheticModel.BuildSpec(new Dims(Layers: 3, Hidden: 16, HeadDim: 32, NumQHeads: 2, NumKvHeads: 1)));
            string dest = Path.Combine(dir.Path, "converted");
            ConvertLayer(source, dest, 1);
            var (oc, os, original) = Open(source);
            var (c, s, plan) = Open(dest);
            using (oc) using (os) using (c) using (s)
            {
                var act = AttentionTransfer.Capture(original, os, new CpuBackend(), Windows(2, 8, 5).Select(w => w.Select(t => t % 9).ToArray()).ToList(), [1])[1];
                float[][] Grads(IBackend b, out double loss)
                {
                    using var model = new TrainableModel(AttentionTransfer.LayerAlone(plan, 1), s, b, AttentionTransfer.MixerSelection(1), 8);
                    model.Parameters.ZeroGrads();
                    loss = AttentionTransfer.Loss(model, 0, act, [0, 1], backward: true);
                    return model.Parameters.Trainable.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => p.Grad!.ToArray()).ToArray();
                }
                var cpu = Grads(new CpuBackend(), out double cpuLoss);
                var dev = Grads(gpu, out double devLoss);
                _output.WriteLine($"loss cpu {cpuLoss:G6} cuda {devLoss:G6}");
                Assert.True(Math.Abs(cpuLoss - devLoss) <= 1e-4 * Math.Max(1, Math.Abs(cpuLoss)), $"loss {cpuLoss} vs {devLoss}");
                for (int k = 0; k < cpu.Length; k++)
                {
                    double scale = cpu[k].Max(Math.Abs);
                    double worst = cpu[k].Zip(dev[k], (x, y) => Math.Abs(x - y)).Max();
                    Assert.True(worst <= 1e-3 * Math.Max(1e-6, scale) + 1e-7, $"gradient {k}: worst {worst} of {scale}");
                }
            }
        }
    }

    [Fact]
    public void Refuses_loops_recurrent_layers_layout_mismatch_and_missing_calibration()
    {
        using var dir = new TempDir();
        // A looped, block-residual stack: its layers run out of order.
        string looped = Encode(dir, "inkling2_loop", "loop");
        var (lc, ls, lp) = Open(looped);
        using (lc) using (ls)
            Assert.Contains("looped", MixerConversion.StackRefusal(lp));

        // The same MoE stack without its loop and depth mixes (plain pre-norm layers keeping its attention and its
        // selection-biased, packed router) still runs by visit, whose path never fires the mixer probe and has no
        // gated-delta layer: refused, and capture throws rather than recording zeros.
        var unlooped = new ComponentOpPlan
        {
            ComponentId = lp.ComponentId, Embedding = lp.Embedding, FinalNorm = lp.FinalNorm,
            Output = lp.Output, ResidualScale = lp.ResidualScale,
            Layers = lp.Layers.Select(l => new LayerPlan
            {
                Attention = l.Attention, PreAttentionNorm = l.PreAttentionNorm, PostAttentionNorm = l.PostAttentionNorm,
                PreFfnNorm = l.PreFfnNorm, PostFfnNorm = l.PostFfnNorm, Ffn = l.Ffn,
            }).ToList(),
        };
        Assert.All(unlooped.Layers, l => Assert.NotNull(l.Ffn?.Routed?.SelectionBias));
        Assert.True(unlooped.RunsByVisit);
        Assert.Contains("runs by visit", MixerConversion.StackRefusal(unlooped));
        var (uc, us, _) = Open(looped);
        using (uc) using (us)
            Assert.Contains("by visit", Assert.Throws<InvalidOperationException>(() =>
                AttentionTransfer.Capture(unlooped, us, new CpuBackend(), Windows(2, 4), [1])).Message);

        // A layer the forward pass never reaches is an error, not a silent zero target.
        string llama = Encode(dir, "llama", "llama");
        var (mc, ms, mp) = Open(llama);
        using (mc) using (ms)
            Assert.Contains("ran 0 times", Assert.Throws<InvalidOperationException>(() =>
                AttentionTransfer.Capture(mp, ms, new CpuBackend(), Windows(2, 4), [1, 7])).Message);

        // A hybrid whose linear layout differs from its attention heads (64-wide linear heads, 16-wide attention):
        // its linear layers are already recurrent and its attention layers do not fit the layout.
        string hybrid = Encode(dir, "qwen3_5-gdn", "hybrid");
        var (hc, hs, hp) = Open(hybrid);
        using (hc) using (hs)
        {
            Assert.Contains("already recurrent", MixerConversion.LayerRefusal(hp, 0));
            var g = MixerConversion.GeometryFor(Primary(hc).Execution!, hp.Layers[1].Attention!);
            Assert.Contains("head dim", MixerConversion.GeometryRefusal(g, hp.Layers[1].Attention!, 1));
        }

        Assert.Contains("calibration", new Amql.Cli.ConvertSettings().Refusal());
        Assert.Contains("does not exist", new Amql.Cli.ConvertSettings(Calibration: Path.Combine(dir.Path, "missing.txt")).Refusal());
    }
}
