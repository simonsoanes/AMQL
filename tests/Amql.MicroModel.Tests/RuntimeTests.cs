using Amql.MicroModel;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Tests;

/// <summary>Ported from Ariadne.Onnx.Tests/RuleTableTests.</summary>
public class RuleTableTests
{
    private static MicroModelDescriptor Descriptor(string schemaHash = "abc123", int inputDimension = 3, double? threshold = 0.5) =>
        new("shortcut.test", 1, MicroModelRuntime.RuleTable, "test-schema", schemaHash, inputDimension, 1,
            MicroModelOutputKind.BinaryGate, null, null, 0, 24, threshold);

    [Fact]
    public void ExactHit_ReturnsMappedOutput_AndFires()
    {
        var hit = new float[] { 1f, 2f, 3f };
        var table = new RuleTable(Descriptor(), (hit, new RuleTable.RuleEntry(0.9f, null, null, null)));
        var r = table.Predict(hit);
        Assert.Equal(0.9f, r.Score);
        Assert.True(r.Fired);
        Assert.Equal(1f, r.Confidence);
    }

    [Fact]
    public void Miss_IsZeroed()
    {
        var table = new RuleTable(Descriptor(), (new float[] { 1f, 2f, 3f }, new RuleTable.RuleEntry(0.9f, null, null, null)));
        var r = table.Predict(new float[] { 9f, 9f, 9f });
        Assert.Equal(0f, r.Score);
        Assert.False(r.Fired);
        Assert.Equal(0f, r.Confidence);
        Assert.Null(r.Scores);
    }

    [Fact]
    public void ThresholdBoundary_AtBoundary_Fires_BelowBoundary_Refuses()
    {
        var canonical = new float[] { 0.5f, 0.5f, 0.5f };
        var at = new RuleTable(Descriptor(), (canonical, new RuleTable.RuleEntry(0.9f, null, null, [0.5f, 0.5f, 0.5f])));
        Assert.True(at.Predict(canonical).Fired);
        var below = new RuleTable(Descriptor(), (canonical, new RuleTable.RuleEntry(0.9f, null, null, [0.5f, 0.5f, 0.6f])));
        var r = below.Predict(canonical);
        Assert.False(r.Fired);
        Assert.Equal(0f, r.Score);
        Assert.Equal(0f, r.Confidence);
    }

    [Fact]
    public void SchemaHash_Mismatch_Refuses_Match_Accepts()
    {
        var table = new RuleTable(Descriptor(schemaHash: "abc123"), (new float[] { 1f, 2f, 3f }, new RuleTable.RuleEntry(0.9f, null, null, null)));
        Assert.True(table.SchemaHashMatches("abc123"));
        Assert.False(table.SchemaHashMatches("deadbeef"));
        Assert.False(table.SchemaHashMatches("ABC123"));
    }

    [Fact]
    public void WrongDimension_Throws()
    {
        var table = new RuleTable(Descriptor(), (new float[] { 1f, 2f, 3f }, new RuleTable.RuleEntry(0.9f, null, null, null)));
        Assert.Throws<ArgumentException>(() => table.Predict(new float[] { 1f, 2f }));
    }

    [Fact]
    public void WrongRuntime_IsRejected()
    {
        var bad = Descriptor() with { Runtime = MicroModelRuntime.AdaptiveMlp };
        Assert.Throws<ArgumentException>(() => new RuleTable(bad, (new float[] { 1f, 2f, 3f }, new RuleTable.RuleEntry(0.9f, null, null, null))));
    }

    [Fact]
    public void Artifact_RoundTrips_TheRules()
    {
        var hit = new float[] { 1f, 2f, 3f };
        var table = new RuleTable(Descriptor(), (hit, new RuleTable.RuleEntry(0.9f, null, 0.8, [0f, 1f, 2f])));
        var artifact = new MicroModelArtifact(table.Descriptor, ["a", "b", "c"], ["gate"], null, table.Rules.ToList());
        var back = MicroModelArtifact.Read(artifact.Write()).Materialize();
        var r = back.Predict(hit);
        Assert.Equal(0.9f, r.Score);
        Assert.True(r.Fired);
    }
}

public class MlpNetworkTests
{
    private static MlpNetwork Net(Activation hidden = Activation.Relu, Activation output = Activation.Linear, ulong seed = 7, int[]? h = null) =>
        MlpNetwork.CreateRandom(5, h ?? [12, 9], 3, hidden, output, seed);

    private static float[] Rand(int n, ulong seed, float scale = 1f)
    {
        var rng = new DeterministicRandom(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        }
        return a;
    }

    /// <summary>A plain double-precision forward pass, independent of the implementation.</summary>
    internal static double[] ForwardDouble(MlpNetwork net, ReadOnlySpan<float> x, ReadOnlySpan<float> parameters)
    {
        double[] a = new double[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            a[i] = x[i];
        }
        for (int q = 0; q < net.Layers; q++)
        {
            int inW = net.Widths[q], outW = net.Widths[q + 1];
            var b = new double[outW];
            for (int j = 0; j < outW; j++)
            {
                double s = parameters[net.BiasOffset(q) + j];
                for (int k = 0; k < inW; k++)
                {
                    s += a[k] * parameters[net.WeightOffset(q) + k * outW + j];
                }
                b[j] = net.Activations[q] switch
                {
                    Activation.Relu => Math.Max(0, s),
                    Activation.Tanh => Math.Tanh(s),
                    Activation.Sigmoid => 1 / (1 + Math.Exp(-s)),
                    _ => s,
                };
            }
            a = b;
        }
        return a;
    }

    internal static double LossDouble(MlpNetwork net, float[] x, float[] t, float[]? w, int rows, ReadOnlySpan<float> parameters)
    {
        double loss = 0;
        int I = net.InputCount, O = net.OutputCount;
        for (int r = 0; r < rows; r++)
        {
            var y = ForwardDouble(net, x.AsSpan(r * I, I), parameters);
            double sq = 0;
            for (int j = 0; j < O; j++)
            {
                double e = y[j] - t[r * O + j];
                sq += e * e;
            }
            loss += (w is null ? 1.0 : w[r]) / rows * 0.5 * sq;
        }
        return loss;
    }

    [Theory]
    [InlineData(Activation.Relu, Activation.Linear)]
    [InlineData(Activation.Tanh, Activation.Sigmoid)]
    [InlineData(Activation.Relu, Activation.Tanh)]
    public void Forward_MatchesAPlainDoublePass(Activation hidden, Activation output)
    {
        var net = Net(hidden, output, h: [16, 24, 7]);
        for (int s = 0; s < 20; s++)
        {
            var x = Rand(5, 100 + (ulong)s, 2f);
            var y = net.Forward(x);
            var want = ForwardDouble(net, x, net.Parameters);
            for (int j = 0; j < y.Length; j++)
            {
                Assert.True(Math.Abs(y[j] - want[j]) <= 1e-5 * (1 + Math.Abs(want[j])), $"output {j}: {y[j]} vs {want[j]}");
            }
        }
    }

    [Fact]
    public void ForwardBatch_IsRowByRowForward()
    {
        var net = Net();
        var x = Rand(5 * 9, 3);
        var y = new float[3 * 9];
        net.ForwardBatch(x, 9, y);
        for (int r = 0; r < 9; r++)
        {
            Assert.Equal(net.Forward(x.AsSpan(r * 5, 5)), y.AsSpan(r * 3, 3).ToArray());
        }
    }

    /// <summary>
    /// The analytic gradient against central differences of the loss computed in double precision
    /// (the float network supplies only the parameters), for every parameter of a weighted minibatch.
    /// Smooth activations are used so the differences are well defined everywhere.
    /// </summary>
    [Theory]
    [InlineData(Activation.Tanh, Activation.Linear, false)]
    [InlineData(Activation.Tanh, Activation.Sigmoid, true)]
    [InlineData(Activation.Sigmoid, Activation.Tanh, true)]
    public void Gradient_MatchesCentralDifferences(Activation hidden, Activation output, bool weighted)
    {
        var net = Net(hidden, output, h: [6, 4]);
        const int rows = 5;
        var x = Rand(rows * 5, 11);
        var t = Rand(rows * 3, 12, 0.8f);
        float[]? w = weighted ? [0.5f, 2f, 1f, 0f, 1.5f] : null;
        var grad = new float[net.ParameterCount];
        float loss = net.Gradient(x, t, w, rows, grad, new float[net.GradientWorkLength(rows)]);

        var p = net.Parameters.ToArray();
        double lossD = LossDouble(net, x, t, w, rows, p);
        Assert.True(Math.Abs(loss - lossD) <= 1e-5 * (1 + lossD), $"loss {loss} vs {lossD}");

        var pd = p.Select(v => v).ToArray();
        for (int i = 0; i < p.Length; i++)
        {
            const double h = 1e-3;
            double num = CentralDifference(net, x, t, w, rows, p, i, h);
            double tol = 2e-4 + 2e-3 * Math.Abs(num);
            Assert.True(Math.Abs(grad[i] - num) <= tol, $"param {i}: analytic {grad[i]} vs numeric {num}");
        }
    }

    private static double CentralDifference(MlpNetwork net, float[] x, float[] t, float[]? w, int rows, float[] p, int i, double h)
    {
        // Parameters perturbed in double: run the double pass over a double copy.
        var plus = p.Select(v => (double)v).ToArray();
        var minus = (double[])plus.Clone();
        plus[i] += h;
        minus[i] -= h;
        return (LossDoubleP(net, x, t, w, rows, plus) - LossDoubleP(net, x, t, w, rows, minus)) / (2 * h);
    }

    private static double LossDoubleP(MlpNetwork net, float[] x, float[] t, float[]? w, int rows, double[] p)
    {
        double loss = 0;
        int I = net.InputCount, O = net.OutputCount;
        for (int r = 0; r < rows; r++)
        {
            double[] a = new double[I];
            for (int k = 0; k < I; k++)
            {
                a[k] = x[r * I + k];
            }
            for (int q = 0; q < net.Layers; q++)
            {
                int inW = net.Widths[q], outW = net.Widths[q + 1];
                var b = new double[outW];
                for (int j = 0; j < outW; j++)
                {
                    double s = p[net.BiasOffset(q) + j];
                    for (int k = 0; k < inW; k++)
                    {
                        s += a[k] * p[net.WeightOffset(q) + k * outW + j];
                    }
                    b[j] = net.Activations[q] switch
                    {
                        Activation.Relu => Math.Max(0, s),
                        Activation.Tanh => Math.Tanh(s),
                        Activation.Sigmoid => 1 / (1 + Math.Exp(-s)),
                        _ => s,
                    };
                }
                a = b;
            }
            double sq = 0;
            for (int j = 0; j < O; j++)
            {
                double e = a[j] - t[r * O + j];
                sq += e * e;
            }
            loss += (w is null ? 1.0 : w[r]) / rows * 0.5 * sq;
        }
        return loss;
    }

    [Fact]
    public void Gradient_OfOneSample_IsAriadnesPerSampleDelta()
    {
        // One unweighted sample through a linear output: the output-bias gradient is (y − t), Ariadne's delta.
        var net = Net();
        var x = Rand(5, 4);
        var t = Rand(3, 5);
        var grad = new float[net.ParameterCount];
        net.Gradient(x, t, default, 1, grad, new float[net.GradientWorkLength(1)]);
        var y = net.Forward(x);
        int bOut = net.BiasOffset(net.Layers - 1);
        for (int j = 0; j < 3; j++)
        {
            Assert.Equal(y[j] - t[j], grad[bOut + j], 6);
        }
    }

    [Fact]
    public void Growth_Preserve_KeepsTheFunctionExactly()
    {
        var net = Net(h: [8]);
        var grown = net.WithHiddenLayer(10, GrowthMode.Preserve, 99);
        Assert.Equal(net.HiddenLayerCount + 1, grown.HiddenLayerCount);
        Assert.Equal(10, grown.Widths[2]);
        for (int s = 0; s < 30; s++)
        {
            var x = Rand(5, 200 + (ulong)s, 3f);
            Assert.Equal(net.Forward(x), grown.Forward(x));
        }
    }

    [Fact]
    public void Growth_Preserve_ExtraNeuronsCanLearn()
    {
        var net = Net(h: [4]).WithHiddenLayer(8, GrowthMode.Preserve, 1);
        var x = Rand(5 * 8, 6);
        var t = Rand(3 * 8, 7);
        var grad = new float[net.ParameterCount];
        net.Gradient(x, t, default, 8, grad, new float[net.GradientWorkLength(8)]);
        // the output weights of the four new neurons (rows 4..7 of the last layer) get a gradient
        int wOut = net.WeightOffset(net.Layers - 1);
        Assert.Contains(Enumerable.Range(4 * 3, 4 * 3), i => grad[wOut + i] != 0f);
    }

    [Fact]
    public void Growth_Reinitialise_IsAriadnesRule()
    {
        var net = Net(h: [8]);
        var grown = net.WithHiddenLayer(6, GrowthMode.Reinitialise, 5);
        Assert.Equal([5, 8, 6, 3], grown.Widths);
        // layers below the insertion point unchanged, output biases kept
        Assert.Equal(net.Parameters[..(5 * 8 + 8)].ToArray(), grown.Parameters[..(5 * 8 + 8)].ToArray());
        int bOld = net.BiasOffset(net.Layers - 1), bNew = grown.BiasOffset(grown.Layers - 1);
        Assert.Equal(net.Parameters.Slice(bOld, 3).ToArray(), grown.Parameters.Slice(bNew, 3).ToArray());
    }

    [Fact]
    public void Initialisation_IsDeterministic_BySeed()
    {
        Assert.Equal(Net(seed: 3).Parameters.ToArray(), Net(seed: 3).Parameters.ToArray());
        Assert.NotEqual(Net(seed: 3).Parameters.ToArray(), Net(seed: 4).Parameters.ToArray());
    }

    [Fact]
    public void Artifact_RoundTrips_BitExactly_AndIsDeterministic()
    {
        var net = Net(Activation.Tanh, Activation.Sigmoid);
        var d = new MicroModelDescriptor("ctl", 3, MicroModelRuntime.AdaptiveMlp, "s.v1", "0123456789abcdef", 5, 3,
            MicroModelOutputKind.Scores, null, null, 0, 168, null);
        var a = new MicroModelArtifact(d, ["a", "b", "c", "d", "e"], ["x", "y", "z"], net, null);
        var bytes = a.Write();
        Assert.Equal(bytes, new MicroModelArtifact(d, ["a", "b", "c", "d", "e"], ["x", "y", "z"], net.Clone(), null).Write());
        var back = MicroModelArtifact.Read(bytes);
        Assert.Equal(d, back.Descriptor);
        Assert.Equal(net.Parameters.ToArray(), back.Network!.Parameters.ToArray());
        Assert.Equal(net.Widths, back.Network.Widths);
        Assert.Equal(net.Activations, back.Network.Activations);
        Assert.Equal(["x", "y", "z"], back.OutputNames);
    }

    [Fact]
    public void Artifact_Corrupt_IsRefused()
    {
        var net = Net();
        var d = new MicroModelDescriptor("ctl", 1, MicroModelRuntime.AdaptiveMlp, "s", "h", 5, 3, MicroModelOutputKind.Continuous, null, null, 0, 0, null);
        var bytes = new MicroModelArtifact(d, ["a", "b", "c", "d", "e"], ["x", "y", "z"], net, null).Write();
        Assert.Throws<InvalidDataException>(() => MicroModelArtifact.Read(bytes.AsSpan(0, bytes.Length - 4)));
        var bad = (byte[])bytes.Clone();
        bad[4] = 9;   // a newer format
        Assert.Throws<InvalidDataException>(() => MicroModelArtifact.Read(bad));
    }

    [Fact]
    public void Materializer_RefusesAnArtifactThatIsNotTheDescriptors()
    {
        var net = Net();
        var d = new MicroModelDescriptor("ctl", 1, MicroModelRuntime.AdaptiveMlp, "s", "h", 5, 3, MicroModelOutputKind.Continuous, null, null, 0, 0, null);
        var bytes = new MicroModelArtifact(d, ["a", "b", "c", "d", "e"], ["x", "y", "z"], net, null).Write();
        var m = new ArtifactMaterializer();
        Assert.IsType<AdaptiveMlp>(m.Materialize(d, bytes));
        Assert.Throws<InvalidDataException>(() => m.Materialize(d with { FeatureSchemaHash = "other" }, bytes));
        Assert.Throws<InvalidDataException>(() => m.Materialize(d with { ModelKey = "other" }, bytes));
    }
}

/// <summary>Ported from Research/Self-Learning-AI/AdaptivePredictor.Tests (the essential cases).</summary>
public class AdaptivePredictorTests
{
    [Fact]
    public void TrainWithCorrections_LearnsASimpleSequence()
    {
        var config = new PredictorConfig
        {
            InputCount = 3, OutputCount = 2, HiddenNeuronCount = 8, MaxTrainingEpochs = 1500,
            ErrorThreshold = 0.01, LearningRate = 0.05, MaxHiddenLayers = 10,
        };
        var p = new AdaptivePredictor(config);
        var inputs = new List<float[]>();
        var targets = new List<float[]>();
        for (int t = 0; t < 50; t++)
        {
            inputs.Add([t / 50f, MathF.Sin(t * 0.3f), MathF.Cos(t * 0.2f)]);
            targets.Add([(t + 1) / 50f, MathF.Tanh((t + 1) * 0.15f)]);
        }
        var result = p.TrainWithCorrections(inputs, targets);
        Assert.Equal(2, result.PredictedValues.Length);
        Assert.True(p.HiddenLayerCount >= 1);
        for (int t = 40; t < 50; t++)
        {
            var y = p.Predict(inputs[t]).PredictedValues;
            for (int i = 0; i < 2; i++)
            {
                Assert.True(MathF.Abs(y[i] - targets[t][i]) < 0.1f, $"t={t} out {i}: {y[i]} vs {targets[t][i]}");
            }
        }
    }

    [Fact]
    public void Train_AddsLayers_WhenTheErrorStaysHigh()
    {
        // XOR-like with a tiny hidden layer and few epochs: training runs out and grows.
        var config = new PredictorConfig
        {
            InputCount = 2, OutputCount = 1, HiddenNeuronCount = 2, MaxTrainingEpochs = 20,
            ErrorThreshold = 1e-6, LearningRate = 0.05, MaxHiddenLayers = 3,
        };
        var p = new AdaptivePredictor(config);
        float[][] x = [[0, 0], [0, 1], [1, 0], [1, 1]];
        float[][] y = [[0], [1], [1], [0]];
        p.Train(x, y);
        Assert.Equal(3, p.HiddenLayerCount);
    }

    [Fact]
    public void PredictAndTrain_FollowsTheThresholds()
    {
        var config = new PredictorConfig { InputCount = 2, OutputCount = 1, HighErrorThreshold = 0.5, MediumErrorThreshold = 0.1, MaxHiddenLayers = 2 };
        var p = new AdaptivePredictor(config);
        // a target far away: grows and trains
        var r = p.PredictAndTrain([1f, 1f], [50f]);
        Assert.True(r.Adapted);
        Assert.Equal(2, p.HiddenLayerCount);
        // the prediction itself as target: below medium, nothing happens
        var y = p.Predict([0.3f, 0.2f]).PredictedValues;
        var before = p.Network.Parameters.ToArray();
        Assert.False(p.PredictAndTrain([0.3f, 0.2f], y).Adapted);
        Assert.Equal(before, p.Network.Parameters.ToArray());
    }

    [Fact]
    public void Predict_RefusesTheWrongFeatureCount() =>
        Assert.Throws<ArgumentException>(() => new AdaptivePredictor(new PredictorConfig { InputCount = 3 }).Predict([1f]));
}
