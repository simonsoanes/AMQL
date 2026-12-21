using System.Collections.Concurrent;
using Amql.MicroModel.Learning;
using Amql.MicroModel.Runtimes;

namespace Amql.MicroModel.Tests;

public class OnlineLearnerTests
{
    private static float Target(float a, float b) => MathF.Sin(2 * a) + 0.5f * b;

    private static OnlineLearner Learner(ulong seed = 5, LearnerOptions? o = null, int[]? hidden = null)
    {
        o ??= new LearnerOptions { Seed = seed, LearningRate = 3e-3f, BatchSize = 32, ReplayCapacity = 2048 };
        return new OnlineLearner(MlpNetwork.CreateRandom(2, hidden ?? [32, 32], 1, Activation.Relu, Activation.Linear, o.Seed), o);
    }

    /// <summary>Streams (state, target) pairs one at a time, training one step after each, as a control loop would.</summary>
    private static void Stream(OnlineLearner l, int n, ulong seed)
    {
        var rng = new DeterministicRandom(seed);
        for (int i = 0; i < n; i++)
        {
            float a = (float)(rng.NextDouble() * 2 - 1), b = (float)(rng.NextDouble() * 2 - 1);
            l.Observe([a, b], [Target(a, b)]);
            l.Train(1);
        }
    }

    private static double Error(OnlineLearner l)
    {
        double sum = 0;
        int n = 0;
        var y = new float[1];
        for (float a = -0.95f; a < 1f; a += 0.1f)
        {
            for (float b = -0.95f; b < 1f; b += 0.1f)
            {
                l.Predict([a, b], y);
                double e = y[0] - Target(a, b);
                sum += e * e;
                n++;
            }
        }
        return sum / n;
    }

    [Fact]
    public void LearnsAFunction_FromAStream()
    {
        var l = Learner();
        double before = Error(l);
        Stream(l, 3000, 1);
        double after = Error(l);
        Assert.True(after < 0.01 && after < before / 10, $"mse {before:F4} -> {after:F4}");
        Assert.Equal(3000, l.Book.Steps);
        Assert.Equal(3000, l.Book.Observed);
        Assert.Equal(2048, l.Book.Count);
    }

    [Fact]
    public void Sgd_AlsoLearns()
    {
        var l = Learner(o: new LearnerOptions { Optimizer = Optimizer.Sgd, LearningRate = 0.05f, Seed = 2 });
        Stream(l, 4000, 2);
        Assert.True(Error(l) < 0.03, $"mse {Error(l):F4}");
    }

    [Fact]
    public void IsDeterministic_GivenTheSeed()
    {
        var a = Learner(seed: 9);
        var b = Learner(seed: 9);
        var c = Learner(seed: 10);
        Stream(a, 500, 3);
        Stream(b, 500, 3);
        Stream(c, 500, 3);
        Assert.Equal(a.Network.Parameters.ToArray(), b.Network.Parameters.ToArray());
        Assert.NotEqual(a.Network.Parameters.ToArray(), c.Network.Parameters.ToArray());
    }

    [Fact]
    public void Train_WithNothingObserved_DoesNothing()
    {
        var l = Learner();
        var before = l.Network.Parameters.ToArray();
        Assert.True(float.IsNaN(l.Train(5)));
        Assert.Equal(before, l.Network.Parameters.ToArray());
        Assert.Equal(0, l.Book.Steps);
    }

    [Fact]
    public void Grows_WhenTheErrorStaysHigh_AndKeepsWhatItKnew()
    {
        var o = new LearnerOptions
        {
            Seed = 3, LearningRate = 1e-3f,
            Growth = new GrowthOptions { HighErrorThreshold = 1e-9, MaxHiddenLayers = 3, NeuronsPerNewLayer = 16, CheckEvery = 50, MinStepsBetween = 100 },
        };
        var l = Learner(o: o, hidden: [8]);
        var probe = new float[] { 0.3f, -0.2f };
        var y0 = new float[1];
        var y1 = new float[1];
        int grewAt = -1;
        var rng = new DeterministicRandom(4);
        for (int i = 0; i < 1000; i++)
        {
            float a = (float)rng.NextDouble(), b = (float)rng.NextDouble();
            l.Observe([a, b], [Target(a, b)]);
            int before = l.Network.HiddenLayerCount;
            l.Predict(probe, y0);
            var plans = l.Book.PlanTick(1);
            var loss = new float[] { l.Step(plans[0]) };
            l.Predict(probe, y0);
            if (l.Book.Complete(plans, loss, 1) && l.Book.MayGrow(l.Network.HiddenLayerCount))
            {
                l.Grow();
                l.Predict(probe, y1);
                Assert.Equal(y0[0], y1[0]);   // Preserve: the same function right after growing
                grewAt = grewAt < 0 ? i : grewAt;
            }
        }
        Assert.Equal(3, l.Network.HiddenLayerCount);
        Assert.Equal(2, l.Book.Growths);
        Assert.True(grewAt >= 49);
    }

    [Fact]
    public void MediumThreshold_LeavesAGoodNetworkAlone()
    {
        var o = new LearnerOptions
        {
            Seed = 3, LearningRate = 1e-2f,
            Growth = new GrowthOptions { HighErrorThreshold = 100, MediumErrorThreshold = 50, MaxHiddenLayers = 2 },
        };
        var l = Learner(o: o);
        l.Observe([0.1f, 0.2f], [0.5f]);
        l.Train(1);                               // first step: no error known yet, trains
        var before = l.Network.Parameters.ToArray();
        l.Train(10);                              // error (≪ 50) at or below medium: measured, not changed
        Assert.Equal(before, l.Network.Parameters.ToArray());
        Assert.Equal(11, l.Book.Steps);
    }

    [Fact]
    public void Rewards_PreferTheBetterAction()
    {
        // The same state, two actions: +1 is rewarded, −1 is not. Imitation weighted by reward leans to +1.
        var o = new LearnerOptions { Seed = 1, LearningRate = 3e-3f, RewardTemperature = 2f };
        var l = new OnlineLearner(MlpNetwork.CreateRandom(1, [8], 1, Activation.Relu, Activation.Linear, 1), o);
        var rng = new DeterministicRandom(8);
        for (int i = 0; i < 3000; i++)
        {
            bool good = rng.NextDouble() < 0.5;
            l.ObserveReward([0.5f], [good ? 1f : -1f], good ? 1f : 0f);
            l.Train(1);
        }
        var y = new float[1];
        l.Predict([0.5f], y);
        Assert.True(y[0] > 0.5f, $"action {y[0]}");
    }

    [Fact]
    public void Reset_ReplacesTheWeights_KeepsTheReplay()
    {
        var l = Learner();
        Stream(l, 100, 1);
        var fresh = MlpNetwork.CreateRandom(2, [32, 32], 1, Activation.Relu, Activation.Linear, 77);
        l.Reset(fresh);
        Assert.Equal(fresh.Parameters.ToArray(), l.Network.Parameters.ToArray());
        Assert.Equal(100, l.Book.Count);
        Assert.Equal(0, l.Book.AdamT);
        Assert.Throws<ArgumentException>(() => l.Reset(MlpNetwork.CreateRandom(3, [4], 1, Activation.Relu, Activation.Linear, 1)));
    }

    [Fact]
    public void Observe_RefusesTheWrongShape()
    {
        var l = Learner();
        Assert.Throws<ArgumentException>(() => l.Observe([1f], [1f]));
        Assert.Throws<ArgumentException>(() => l.Observe([1f, 2f], [1f, 2f]));
    }
}

public class TeacherQueueTests
{
    /// <summary>A slow "larger model": answers after a delay with the true function.</summary>
    private sealed class SlowTeacher(TimeSpan delay) : IMicroModelTeacher
    {
        public int Calls;

        public async ValueTask<float[]?> LabelAsync(ReadOnlyMemory<float> features, CancellationToken ct)
        {
            Interlocked.Increment(ref Calls);
            await Task.Delay(delay, ct);
            var f = features.Span;
            return [f[0] > f[1] ? 1f : -1f];
        }
    }

    [Fact]
    public async Task TheStudentLearnsToImitateTheTeacher_WithoutWaitingForIt()
    {
        var teacher = new SlowTeacher(TimeSpan.FromMilliseconds(5));
        var labels = new ConcurrentQueue<(float[] X, float[] Y)>();
        await using var queue = new TeacherQueue(teacher, (x, y, _) => labels.Enqueue((x, y)),
            new TeacherOptions { MaxPerSecond = 2000, MaxInFlight = 4, QueueCapacity = 64 });
        var learner = new OnlineLearner(MlpNetwork.CreateRandom(2, [16], 1, Activation.Relu, Activation.Tanh, 1),
            new LearnerOptions { Seed = 1, LearningRate = 5e-3f });

        var rng = new DeterministicRandom(12);
        var y = new float[1];
        var clock = System.Diagnostics.Stopwatch.StartNew();
        long slowest = 0;
        while (clock.Elapsed < TimeSpan.FromSeconds(1.5))
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            float a = (float)rng.NextDouble(), b = (float)rng.NextDouble();
            learner.Predict([a, b], y);        // the fast loop acts at once…
            queue.Offer([a, b]);               // …and asks the teacher about this state, without waiting
            while (labels.TryDequeue(out var l))
            {
                learner.Observe(l.X, l.Y);
            }
            learner.Train(1);
            slowest = Math.Max(slowest, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
            await Task.Yield();
        }
        var stats = queue.Stats;
        Assert.True(stats.Labelled > 100, $"labelled {stats.Labelled}");
        int right = 0;
        for (int i = 0; i < 200; i++)
        {
            float a = (float)rng.NextDouble(), b = (float)rng.NextDouble();
            learner.Predict([a, b], y);
            right += (y[0] > 0) == (a > b) ? 1 : 0;
        }
        Assert.True(right >= 180, $"agrees with the teacher on {right}/200");
        // the loop never waited for a 5 ms teacher
        Assert.True(TimeSpan.FromTicks(slowest * TimeSpan.TicksPerSecond / System.Diagnostics.Stopwatch.Frequency) < TimeSpan.FromMilliseconds(50));
    }

    [Fact]
    public async Task Offer_IsRateLimited()
    {
        var teacher = new SlowTeacher(TimeSpan.Zero);
        await using var queue = new TeacherQueue(teacher, (_, _, _) => { }, new TeacherOptions { MaxPerSecond = 2 });
        int accepted = 0;
        for (int i = 0; i < 50; i++)
        {
            accepted += queue.Offer([1f, 2f]) ? 1 : 0;
        }
        Assert.InRange(accepted, 1, 3);
        Assert.Equal(50, queue.Stats.Offered);
    }

    [Fact]
    public async Task AFailingTeacher_CostsSamples_NotTheLoop()
    {
        var labels = 0;
        await using var queue = new TeacherQueue(new ThrowingTeacher(), (_, _, _) => Interlocked.Increment(ref labels),
            new TeacherOptions { MaxPerSecond = 1000 });
        for (int i = 0; i < 5; i++)
        {
            queue.Offer([1f]);
        }
        for (int i = 0; i < 100 && queue.Stats.Failed < 5; i++)
        {
            await Task.Delay(10);
        }
        Assert.Equal(5, queue.Stats.Failed);
        Assert.Equal(0, labels);
    }

    private sealed class ThrowingTeacher : IMicroModelTeacher
    {
        public ValueTask<float[]?> LabelAsync(ReadOnlyMemory<float> features, CancellationToken ct) => throw new InvalidOperationException("no");
    }
}
