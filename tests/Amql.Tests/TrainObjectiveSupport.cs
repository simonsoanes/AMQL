using Amql.Inference;
using Amql.Train;
using Amql.Vindex3;

namespace Amql.Tests;

/// <summary>What the preference and reward training tests share: the small hybrid model on the CPU, log-probabilities
/// worked out from its logits with no loss code involved, and the gradient checks.</summary>
internal sealed class HybridModel : IDisposable
{
    public const int Vocab = 40;

    public TempDir Dir { get; } = new();
    public Vindex3Container Container { get; }
    public OperandStore Store { get; }
    public ComponentOpPlan Plan { get; }
    public CpuBackend Cpu { get; } = new(4);
    public TrainableModel Model { get; }

    public HybridModel(int maxSeq = 24, bool recompute = true)
    {
        Container = Vindex3Container.Open(TrainModelTests.WriteHybrid(Dir.Path));
        Store = Container.CreateOperandStore();
        Plan = Planner.Plan(Container, "target", Store);
        Model = new TrainableModel(Plan, Store, Cpu, new TrainSelection(), maxSeq) { RecomputeLayers = recompute };
    }

    /// <summary>log π(completion[j] | prompt, completion before j) of one sequence alone, in double, from the logits.</summary>
    public double[] Logprobs(int[] prompt, int[] completion)
    {
        int[] all = [.. prompt, .. completion];
        var logits = Model.Logits(new TokenBatch { Ids = all[..^1], Targets = new int[all.Length - 1], Batch = 1, Seq = all.Length - 1 });
        return completion.Select((token, j) =>
        {
            var row = logits.Skip((prompt.Length - 1 + j) * Vocab).Take(Vocab).Select(x => (double)x).ToArray();
            double max = row.Max();
            return row[token] - max - Math.Log(row.Sum(x => Math.Exp(x - max)));
        }).ToArray();
    }

    public Dictionary<string, float[]> Gradients(params (TokenBatch Batch, float Weight)[] batches)
    {
        Model.Parameters.ZeroGrads();
        foreach (var (batch, weight) in batches)
        {
            Model.Step(batch, weight, backward: true);
        }
        return Model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Grad!.ToArray());
    }

    /// <summary>The largest difference between two sets of gradients, relative to each weight's largest value.</summary>
    public static double Difference(Dictionary<string, float[]> expected, Dictionary<string, float[]> got)
    {
        double worst = 0;
        foreach (var (key, e) in expected)
        {
            double scale = Math.Max(1e-8, e.Max(v => Math.Abs((double)v)));
            worst = Math.Max(worst, e.Zip(got[key], (a, b) => Math.Abs((double)a - b)).Max() / scale);
        }
        return worst;
    }

    private static readonly string[] Probed =
    [
        "target.embedding/weight",
        "target.decoder_stack/0.linear_attn.in_proj_qkv.weight",
        "target.decoder_stack/1.self_attn.q_proj.weight",
        "target.decoder_stack/2.mlp.down_proj.weight",
        "target.final_norm/weight",
    ];

    /// <summary>The batch's gradient against central differences of its loss: of five weights, the element with the
    /// largest gradient and two others. Tolerances as <c>TrainOnPolicyTests</c>'. Returns the worst relative error of the
    /// largest elements.</summary>
    public double CheckAgainstDifferences(TokenBatch batch)
    {
        var grads = Gradients((batch, 1f));
        var rng = new Random(3);
        double worst = 0;
        foreach (string key in Probed)
        {
            var p = Model.Parameters.Find(key) ?? throw new InvalidOperationException($"no parameter '{key}'");
            var values = p.Value.ToArray();
            var grad = grads[key];
            int largest = Enumerable.Range(0, grad.Length).MaxBy(j => Math.Abs(grad[j]));
            Assert.NotEqual(0f, grad[largest]);
            double tolerance = Math.Max(5e-5, 1e-2 * Math.Abs(grad[largest]));
            foreach (int j in new[] { largest, rng.Next(values.Length), rng.Next(values.Length) })
            {
                float keep = values[j];
                double At(double h)
                {
                    values[j] = (float)(keep + h);
                    Cpu.Upload(p.Value, values);
                    return Model.Step(batch, 1f, backward: false);
                }
                const double step = 2e-3;
                double numeric = (At(step) - At(-step)) / (2 * step);
                At(0);
                Assert.True(Math.Abs(numeric - grad[j]) <= tolerance + 3e-2 * Math.Abs(numeric), $"{key}[{j}]: analytic {grad[j]:G6}, numeric {numeric:G6}");
                if (j == largest)
                {
                    worst = Math.Max(worst, Math.Abs(numeric - grad[j]) / Math.Abs(grad[j]));
                }
            }
        }
        return worst;
    }

    /// <summary>Another model of the same shape: every weight moved at random by up to <paramref name="scale"/> of itself.</summary>
    public WeightPatch Perturbation(double scale, int seed)
    {
        var rng = new Random(seed);
        return WeightPatch.FromEntries(Model.Parameters.Trainable.Select(p => new WeightPatchEntry(p.Ref.ObjectId, p.Ref.TensorName, p.Shape,
            Store.ResolveWidened(p.Ref, SegmentRead.Once).Values.Select(v => (float)((rng.NextDouble() * 2 - 1) * scale * (Math.Abs(v) + 0.05))).ToArray())).ToList());
    }

    public void Dispose()
    {
        Model.Dispose();
        Store.Dispose();
        Container.Dispose();
        Dir.Dispose();
    }
}
