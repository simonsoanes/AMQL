using System.Text.Json;
using Amql.Cli;
using Amql.Hf;
using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// The loop adapter's trainer forward (src/Amql.Train/Loop/LoopForward.cs) over the loop-adapter-tiny fixture, on the CPU:
/// with the imported checkpoint it gives the logits the PyTorch reference wrote (make_loop_adapter_tiny.py); with zero
/// gates every pass count gives the model; what it writes is read back by the inference runtime to the same logits; and
/// its gradient through the passes matches central differences.
/// </summary>
public sealed class LoopForwardTests : IDisposable
{
    private static string Fixture => Path.Combine(AppContext.BaseDirectory, "fixtures", "loop-adapter-tiny");

    private readonly TempDir _dir = new();
    private readonly Vindex3Container _container;
    private readonly OperandStore _store;
    private readonly ComponentOpPlan _plan;
    private readonly LoopAdapter _adapter;
    private readonly int[] _ids;
    private readonly string _folder;

    public LoopForwardTests()
    {
        _folder = Path.Combine(_dir.Path, "c");
        ModelToContainer.Encode(Path.Combine(Fixture, "model"), _folder, "loop-tiny", new ArchMapper.EncodeOptions { IncludeVision = false, IncludeMtp = false });
        _adapter = LoopedCheckpointImport.Read(Path.Combine(Fixture, "ckpt.safetensors"));
        _container = Vindex3Container.Open(_folder);
        _store = _container.CreateOperandStore();
        _plan = Planner.Plan(_container, "target", _store);
        _ids = Golden(1).Ids;
    }

    public void Dispose()
    {
        _store.Dispose();
        _container.Dispose();
        _dir.Dispose();
    }

    private static (int[] Ids, float[][] Logits) Golden(int passes)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Fixture, "golden.json")));
        return (doc.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray(),
            doc.RootElement.GetProperty("logits").GetProperty(passes.ToString()).EnumerateArray()
                .Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray());
    }

    private TrainableModel Model(IBackend b) => new(_plan, _store, b, TrainSelection.From(["^$"], []), _ids.Length);

    private TokenBatch Batch() => new() { Ids = _ids, Targets = _ids.Skip(1).Append(-1).ToArray(), Batch = 1, Seq = _ids.Length };

    /// <summary>The anchor and pass 0's exit of the batch; the caller disposes both.</summary>
    private static (Tensor Anchor, Tensor First) Boundary(TrainableModel model, LoopBridgeShape shape, TokenBatch batch)
    {
        var b = model.Backend;
        Tensor anchor;
        using (var tape = new Tape(b) { Recording = false })
        {
            var x = model.LoopPrelude(tape, batch, shape.Start);
            anchor = b.Alloc(x.Rows, x.Cols);
            b.Copy(x.Value, anchor);
        }
        return (anchor, LoopForward.FirstPass(model, shape, anchor, batch));
    }

    private static float[] Logits(TrainableModel model, LoopBridge bridge, TokenBatch batch, Tensor anchor, Tensor first, int passes, int trained)
    {
        using var tape = new Tape(model.Backend) { Recording = false };
        var hidden = LoopForward.Hidden(tape, model, bridge, batch, anchor, first, passes, trained);
        var (head, multiplier, softcap) = model.LoopHead();
        var logits = Ops.Scale(tape, Ops.Linear(tape, hidden, head), multiplier);
        Assert.Null(softcap);
        return logits.Value.ToArray();
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]   // past the trained count: the last trained slots
    public void The_Imported_Checkpoint_Gives_The_References_Logits(int passes)
    {
        var b = new CpuBackend();
        using var model = Model(b);
        using var bridge = LoopAdapterFile.Bridge(b, _adapter);
        Assert.Null(LoopForward.Refusal(model, bridge.Shape));
        var batch = Batch();
        var (anchor, first) = Boundary(model, bridge.Shape, batch);
        using (anchor)
        using (first)
        {
            var logits = Logits(model, bridge, batch, anchor, first, passes, _adapter.TrainedPasses);
            var golden = Golden(passes).Logits;
            int vocab = golden[0].Length;
            double worst = 0;
            for (int t = 0; t < golden.Length; t++)
            {
                for (int v = 0; v < vocab; v++)
                {
                    worst = Math.Max(worst, Math.Abs(logits[t * vocab + v] - golden[t][v]));
                }
            }
            Assert.True(worst < 2e-3, $"{passes} passes: worst logit {worst}");
        }
    }

    [Fact]
    public void Zero_Gates_Give_The_Model_At_Every_Pass_Count_Bit_For_Bit()
    {
        var b = new CpuBackend();
        using var model = Model(b);
        using var bridge = LoopBridge.Create(b, LoopAdapterFile.ShapeOf(_adapter), seed: 4);
        var batch = Batch();
        var stock = model.Logits(batch);
        var (anchor, first) = Boundary(model, bridge.Shape, batch);
        using (anchor)
        using (first)
        {
            foreach (int passes in new[] { 1, 2, 3, 4 })
            {
                Assert.Equal(stock, Logits(model, bridge, batch, anchor, first, passes, 3));
            }
        }
    }

    [Fact]
    public void What_Is_Written_Is_Read_Back_By_The_Runtime_To_The_Same_Logits()
    {
        var b = new CpuBackend();
        using var model = Model(b);
        using var bridge = LoopAdapterFile.Bridge(b, _adapter);
        // Moved off the checkpoint, so the file cannot be the one imported.
        var moved = bridge.Values().ToDictionary(kv => kv.Key, kv => kv.Value.Select((v, i) => v + 0.01f * MathF.Sin(i + kv.Key.Length)).ToArray());
        bridge.Load(moved);
        string at = Path.Combine(LoopAdapter.FolderOf(_folder), "trained");
        LoopAdapterFile.Adapter(bridge, "trained", "test", defaultPasses: 3, trainedPasses: 3).Save(at);
        var read = LoopAdapter.Load(at);
        Assert.Equal(moved.Keys.Order(), LoopAdapterFile.ValuesOf(read).Keys.Order());
        foreach (var (name, values) in moved)
        {
            Assert.Equal(values, LoopAdapterFile.ValuesOf(read)[name]);
        }
        var batch = Batch();
        var (anchor, first) = Boundary(model, bridge.Shape, batch);
        using (anchor)
        using (first)
        {
            foreach (int passes in new[] { 2, 3 })
            {
                var trainer = Logits(model, bridge, batch, anchor, first, passes, 3);
                var plan = read.Unroll(_plan, passes);
                var runtime = new GenericRuntime(plan, _store);
                var hidden = runtime.Embed(_ids);
                var positions = Enumerable.Range(0, _ids.Length).ToArray();
                for (int l = 0; l < plan.Layers.Count; l++)
                {
                    hidden = runtime.RunLayerInternal(hidden, l, positions, positions, appendKv: true);
                }
                var served = runtime.FinalNormAndHead(hidden);
                int vocab = served.Cols;
                double worst = 0;
                for (int t = 0; t < _ids.Length; t++)
                {
                    for (int v = 0; v < vocab; v++)
                    {
                        worst = Math.Max(worst, Math.Abs(served.Row(t)[v] - trainer[t * vocab + v]));
                    }
                }
                Assert.True(worst < 2e-3, $"{passes} passes: worst logit {worst}");
            }
        }
    }

    /// <summary>
    /// The loss through three passes and the coda against central differences, on the entries with the largest
    /// gradients of each bridge tensor that has one. The mixers' gains are zero here: a mixer matches its read to the
    /// running residual held constant (the reference trainer's <c>x.detach()</c>), which central differences cannot
    /// do, and at zero gain that term is exactly zero. A step that switches an expert choice (a kink: the two step sizes
    /// disagree) is passed by.
    /// </summary>
    [Fact]
    public void The_Gradient_Through_The_Passes_Matches_Central_Differences()
    {
        var b = new CpuBackend();
        using var model = Model(b);
        using var bridge = LoopAdapterFile.Bridge(b, _adapter);
        bridge.Load(bridge.Values().Where(kv => kv.Key.Contains(".gain.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key, kv => new float[kv.Value.Length]));
        var batch = Batch();
        var (head, multiplier, softcap) = model.LoopHead();
        var (anchor, first) = Boundary(model, bridge.Shape, batch);
        using (anchor)
        using (first)
        {
            int n = batch.Ids.Length;
            var ones = Enumerable.Repeat(1f, n).ToArray();
            var opts = new LoopLossOptions { KlWeight = 0, StopWeight = 0 };
            double Loss(bool backward)
            {
                using var tape = new Tape(b) { Recording = backward };
                var hidden = LoopForward.Hidden(tape, model, bridge, batch, anchor, first, 3, 3);
                var (loss, dHidden) = LoopLoss.Head(b, hidden.Value, head, multiplier, softcap, batch.Targets, new LoopTeacherRow?[n],
                    ones, ones, ones, opts, backward);
                if (backward)
                {
                    tape.Backward(hidden, rootGrad: dHidden!);
                    dHidden!.Dispose();
                }
                return loss.Total;
            }
            bridge.ZeroGrad();
            Loss(backward: true);
            var grads = bridge.Parameters.ToDictionary(p => p.Name, p => p.Var.Grad!.ToArray());
            var values = bridge.Values();
            int compared = 0, kinks = 0;
            foreach (var name in new[] { "entry.carry.base", "entry.inject.base", "entry.carry.by_pass", "entry.inject.by_left",
                         "entry.down", "entry.up", "entry.previous_norm", "entry.anchor_norm", "mixer.3.gain.base", "mixer.4.gain.by_pass",
                         "mixer.3.scale.base", "mixer.4.scale.by_left" })
            {
                var g = grads[name];
                foreach (int i in Enumerable.Range(0, g.Length).OrderByDescending(k => Math.Abs(g[k])).Take(2))
                {
                    double Numeric(float h)
                    {
                        double Shifted(float by)
                        {
                            var v = values[name].ToArray();
                            v[i] += by;
                            bridge.Load(new Dictionary<string, float[]> { [name] = v });
                            double l = Loss(backward: false);
                            bridge.Load(new Dictionary<string, float[]> { [name] = values[name] });
                            return l;
                        }
                        return (Shifted(h) - Shifted(-h)) / (2 * h);
                    }
                    double coarse = Numeric(2e-3f), fine = Numeric(1e-3f);
                    if (Math.Abs(coarse - fine) > 0.05 * Math.Max(Math.Abs(coarse), Math.Abs(fine)))
                    {
                        kinks++;
                        continue;
                    }
                    double err = Math.Abs(fine - g[i]) / Math.Max(Math.Max(Math.Abs(fine), Math.Abs(g[i])), 1e-4);
                    Assert.True(err < 5e-2, $"{name}[{i}]: analytic {g[i]}, numeric {fine} (h 2e-3: {coarse})");
                    compared++;
                }
            }
            Assert.True(compared >= 16, $"{compared} entries compared, {kinks} passed by at a kink");
        }
    }
}
