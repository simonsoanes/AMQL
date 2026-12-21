// Cart-poles balanced by a micromodel that learns while it plays.
//
// A slow teacher (a hand-written controller behind an artificial delay, standing in for a larger model;
// or a real chat model with --teacher-url) labels some of the states the carts visit. The micromodel
// acts on every cart every tick, at once, and learns from each label as it arrives (DAgger: the
// student's own states, the teacher's actions). Early episodes fall in a few dozen steps; within a few
// hundred labels the carts balance for the whole episode.
//
//   micromodel-cartpole                                in this process (the same library a server runs)
//   micromodel-cartpole --server http://host:port --api-key K     on a server, over the binary stream
//   options: --carts N (64)  --ticks N (6000)  --device auto|cpu|gpu  --teacher-delay-ms N (20)
//            --teacher-url URL --teacher-model ID       ask a chat model instead of the built-in controller

using System.Collections.Concurrent;
using System.Diagnostics;
using Amql.MicroModel;
using Amql.MicroModel.Client;
using Amql.MicroModel.Engine;
using Amql.MicroModel.Hosting;
using Amql.MicroModel.Learning;

string? server = null, apiKey = null, teacherUrl = null, teacherModel = null;
int carts = 64, ticks = 6000, teacherDelayMs = 20;
var device = MicroDevice.Auto;
for (int i = 0; i < args.Length; i++)
{
    string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value");
    switch (args[i])
    {
        case "--server": server = Next(); break;
        case "--api-key": apiKey = Next(); break;
        case "--carts": carts = int.Parse(Next()); break;
        case "--ticks": ticks = int.Parse(Next()); break;
        case "--device": device = Enum.Parse<MicroDevice>(Next(), ignoreCase: true); break;
        case "--teacher-delay-ms": teacherDelayMs = int.Parse(Next()); break;
        case "--teacher-url": teacherUrl = Next(); break;
        case "--teacher-model": teacherModel = Next(); break;
        default: Console.Error.WriteLine($"unknown option {args[i]}"); return 2;
    }
}

string[] features = ["x", "x_dot", "theta", "theta_dot"];
var spec = new MicroModelSpec
{
    Key = "sample.cartpole.push-right",
    Features = features,
    Outputs = ["push_right"],
    Kind = MicroModelOutputKind.BinaryGate,
    Hidden = [32, 32],
    Device = device,
    Learning = new LearnerOptions { LearningRate = 3e-3f, BatchSize = 64, ReplayCapacity = 8192, StepsPerTick = 1, Seed = 7 },
};

// ── where the micromodel runs ─────────────────────────────────────────────────────────────────
IMicroRunner runner;
MicroModelHost? local = null;
string? tempStore = null;
if (server is null)
{
    tempStore = Path.Combine(Path.GetTempPath(), "micromodel-cartpole-" + Guid.NewGuid().ToString("N"));
    local = new MicroModelHost();
    await new FolderMicroModelCatalog(tempStore, local).CreateAsync(spec, CancellationToken.None);
    runner = new LocalMicroRunner(local);
    Console.WriteLine($"placement: in process ({(local.Engine.GpuAvailable ? "GPU available" : "CPU only")})");
}
else
{
    using var control = new MicroModelClient(new Uri(server), apiKey);
    try
    {
        await control.DeleteAsync(spec.Key);
    }
    catch (MicroModelApiException e) when (e.Status == 404)
    {
    }
    await control.CreateAsync(spec);
    runner = await control.OpenStreamAsync();
    Console.WriteLine($"placement: server {server}, binary stream");
}
var channel = await runner.BindAsync(spec.Key, spec.Schema.Hash);
Console.WriteLine($"model {spec.Key}: {channel.Inputs} inputs, {channel.Outputs} output, live, {(channel.Gpu ? "GPU" : "CPU")}");

// ── the teacher ───────────────────────────────────────────────────────────────────────────────
IMicroModelTeacher teacher = teacherUrl is null
    ? new SlowController(TimeSpan.FromMilliseconds(teacherDelayMs))
    : new ChatCompletionsTeacher(new Uri(teacherUrl), teacherModel ?? "default",
        "You balance a pole on a cart. Decide whether to push the cart right (1) or left (0) so the pole stays upright. " +
        "x is the cart position, theta the pole angle in radians (positive leans right).", features, ["push_right"]);
var labels = new ConcurrentQueue<(float[] X, float[] Y)>();
await using var queue = new TeacherQueue(teacher, (x, y, _) => labels.Enqueue((x, y)),
    new TeacherOptions { MaxPerSecond = 200, MaxInFlight = 8, QueueCapacity = 256 });

// ── the simulation ────────────────────────────────────────────────────────────────────────────
var rng = new Random(1);
var state = new float[carts * 4];
var steps = new int[carts];
for (int c = 0; c < carts; c++)
{
    CartPole.Reset(state.AsSpan(c * 4, 4), rng);
}
var push = new float[carts];
var obsX = new List<float>();
var obsY = new List<float>();
var finished = new List<int>();
var latencies = new List<double>();
var clock = Stopwatch.StartNew();
for (int t = 1; t <= ticks; t++)
{
    // the labels that arrived since the last tick, then this tick's predictions for every cart
    obsX.Clear();
    obsY.Clear();
    while (labels.TryDequeue(out var l))
    {
        obsX.AddRange(l.X);
        obsY.AddRange(l.Y);
    }
    long t0 = Stopwatch.GetTimestamp();
    if (obsY.Count > 0)
    {
        await runner.ObserveAsync(channel, obsX.ToArray(), obsY.ToArray(), obsY.Count);
    }
    await runner.PredictAsync(channel, state, carts, push);
    latencies.Add(Stopwatch.GetElapsedTime(t0).TotalMicroseconds);

    for (int c = 0; c < carts; c++)
    {
        var s = state.AsSpan(c * 4, 4);
        if (rng.Next(8) == 0)
        {
            queue.Offer(s);   // some states go to the teacher; most ticks never wait for it
        }
        CartPole.Step(s, push[c] >= 0.5f);
        steps[c]++;
        if (CartPole.Failed(s) || steps[c] >= CartPole.MaxSteps)
        {
            finished.Add(steps[c]);
            steps[c] = 0;
            CartPole.Reset(s, rng);
        }
    }
    if (t % 500 == 0)
    {
        var recent = finished.Count > 0 ? finished.TakeLast(Math.Min(finished.Count, 200)).Average() : steps.Average();
        latencies.Sort();
        Console.WriteLine($"tick {t,5}: mean episode {recent,6:F1} steps (max {CartPole.MaxSteps}), labels {queue.Stats.Labelled,5}, " +
                          $"tick p50 {latencies[latencies.Count / 2],7:F1} µs p99 {latencies[(int)(latencies.Count * 0.99)],7:F1} µs");
        finished.Clear();
        latencies.Clear();
    }
}
Console.WriteLine($"{ticks} ticks × {carts} carts in {clock.Elapsed.TotalSeconds:F1} s");

await runner.DisposeAsync();
local?.Dispose();
if (tempStore is not null)
{
    Directory.Delete(tempStore, recursive: true);
}
return 0;

/// <summary>Barto, Sutton and Anderson's cart-pole (the classic constants), Euler at 50 Hz.</summary>
static class CartPole
{
    public const int MaxSteps = 500;
    private const float Gravity = 9.8f, CartMass = 1f, PoleMass = 0.1f, Total = CartMass + PoleMass, HalfLength = 0.5f;
    private const float PoleMoment = PoleMass * HalfLength, Force = 10f, Dt = 0.02f;

    public static void Reset(Span<float> s, Random rng)
    {
        for (int i = 0; i < 4; i++)
        {
            s[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        }
    }

    public static void Step(Span<float> s, bool right)
    {
        float x = s[0], xd = s[1], th = s[2], thd = s[3];
        float f = right ? Force : -Force;
        float cos = MathF.Cos(th), sin = MathF.Sin(th);
        float temp = (f + PoleMoment * thd * thd * sin) / Total;
        float thAcc = (Gravity * sin - cos * temp) / (HalfLength * (4f / 3f - PoleMass * cos * cos / Total));
        float xAcc = temp - PoleMoment * thAcc * cos / Total;
        s[0] = x + Dt * xd;
        s[1] = xd + Dt * xAcc;
        s[2] = th + Dt * thd;
        s[3] = thd + Dt * thAcc;
    }

    public static bool Failed(ReadOnlySpan<float> s) => MathF.Abs(s[0]) > 2.4f || MathF.Abs(s[2]) > 0.2095f;
}

/// <summary>The stand-in for a larger model: a good controller that takes its time answering.</summary>
sealed class SlowController(TimeSpan delay) : IMicroModelTeacher
{
    public async ValueTask<float[]?> LabelAsync(ReadOnlyMemory<float> features, CancellationToken ct)
    {
        await Task.Delay(delay, ct);
        var s = features.Span;
        float u = s[2] + 0.5f * s[3] + 0.05f * s[0] + 0.1f * s[1];
        return [u > 0 ? 1f : 0f];
    }
}
