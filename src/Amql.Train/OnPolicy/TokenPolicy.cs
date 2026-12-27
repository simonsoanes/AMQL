using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>One sampled continuation: its tokens, the log-probability the sampler gave each when it drew it, and
/// whether it ended on a stop token (otherwise it ran out of room).</summary>
public sealed record PolicySample(int[] Tokens, float[] Logprobs, bool Stopped);

/// <summary>
/// A model that continues and scores token sequences through the inference runtime: the student's sampler and the
/// teacher in on-policy distillation (<see cref="OnPolicyDistiller"/>). On the device engine when it runs the plan,
/// sequences in batches of up to <see cref="GpuEngine.MaxBatch"/>; otherwise on the managed runtime, one at a time
/// (slow: for CPU training and tests; the command refuses it when the trainer is on CUDA).
/// <para>Sampling is at temperature 1 from the whole distribution (no top-k or top-p): on-policy training needs the
/// policy's own samples and the probability it gave them. Log-probabilities are computed in double from the logits
/// over the plan's <see cref="OutputOp.VocabSize"/> (padded rows are not part of the distribution).</para>
/// </summary>
public sealed class TokenPolicy : IDisposable
{
    private readonly ComponentOpPlan _plan;
    private readonly OperandStore _store;
    private readonly bool _wantGpu;
    private WeightPatch? _patch;
    private GpuEngine? _engine;
    private DecodeSession? _session;   // the managed runtime: one session, reset between sequences, rebuilt on Update

    private TokenPolicy(ComponentOpPlan plan, OperandStore store, WeightPatch? patch, bool gpu, ResidualSteering? steering)
    {
        _plan = plan;
        _store = store;
        _patch = patch;
        _wantGpu = gpu;
        Vocab = plan.Output?.VocabSize ?? throw new ArgumentException("the plan has no output head");
        if (steering?.Refusal(plan) is { } refused)
        {
            throw new UnsupportedOperatorException($"residual steering: {refused}");
        }
        Steering = steering;
        if (gpu)
        {
            _engine = GpuEngine.TryCreate(plan, new WeightLoader(store, patch), out string? why);
            if (_engine is not null && steering is not null && _engine.SteeringRefusal(steering) is { } notHere)
            {
                _engine.Dispose();
                _engine = null;
                why = $"residual steering: {notHere}";
            }
            Refusal = _engine is null ? why ?? "the device engine is unavailable" : null;
            if (_engine is not null)
            {
                _engine.ExactPrefill = true;   // f32 prompt projections: closer to what the trainer computes
                _engine.Steering = steering;
            }
        }
    }

    /// <summary>The policy over <paramref name="plan"/>'s weights in <paramref name="store"/> with
    /// <paramref name="patch"/> added. <paramref name="gpu"/> asks for the device engine; it falls back to the
    /// managed runtime when the engine cannot run the plan (<see cref="Refusal"/> says why).
    /// <paramref name="steering"/> runs the model with residual changes (an addend, a clamp; docs/persona-vectors.md,
    /// section 4 B): a steered teacher or sampler. Its response-only ops act on the sampled or scored tokens' rows,
    /// not the prompt's.</summary>
    public static TokenPolicy Open(ComponentOpPlan plan, OperandStore store, WeightPatch? patch, bool gpu, ResidualSteering? steering = null) =>
        new(plan, store, patch, gpu, steering);

    /// <summary>The residual steering the policy runs under, or null.</summary>
    public ResidualSteering? Steering { get; }

    public int Vocab { get; }

    /// <summary>"gpu" or "cpu": where sequences run.</summary>
    public string Device => _engine is not null ? "gpu" : "cpu";

    /// <summary>Why the device engine was not used, when it was asked for and is not.</summary>
    public string? Refusal { get; }

    /// <summary>Puts new weights in place: the store's with <paramref name="patch"/> added. On the device engine they
    /// are built into its own buffers (the patch must change the same tensors as the one it was opened with, so the
    /// device layout is the same).</summary>
    public TimeSpan Update(WeightPatch patch)
    {
        _patch = patch;
        if (_engine is null)
        {
            _session?.Dispose();
            _session = null;   // the managed runtime reads the patch when the next sequence opens it
            return TimeSpan.Zero;
        }
        return _engine.OverwriteWeights(new WeightLoader(_store, patch));
    }

    /// <summary>A continuation of each prompt, drawn at temperature 1 until a token of <paramref name="stop"/> (kept,
    /// as the last token) or <paramref name="maxNew"/>[i] tokens.</summary>
    public List<PolicySample> Sample(IReadOnlyList<int[]> prompts, IReadOnlyList<int> maxNew, IReadOnlySet<int> stop, Random random)
    {
        if (maxNew.Count != prompts.Count)
        {
            throw new ArgumentException("one length limit per prompt");
        }
        // Each sequence draws from its own generator, seeded in prompt order: the draws do not depend on how
        // sequences are grouped into passes.
        var randoms = prompts.Select(_ => new Random(random.Next())).ToArray();
        var result = new PolicySample[prompts.Count];
        Run(prompts.Count, i => prompts[i], (i, step, logits) =>
        {
            int token = Draw(logits, randoms[i], out float logprob);
            return (token, logprob, stop.Contains(token) || step + 1 >= maxNew[i]);
        }, (i, tokens, logprobs) => result[i] = new PolicySample(tokens, logprobs, tokens.Length > 0 && stop.Contains(tokens[^1])));
        return result.ToList();
    }

    /// <summary>The log-probability of each completion token after its prompt and the completion tokens before it.</summary>
    public float[][] Score(IReadOnlyList<(int[] Prompt, int[] Completion)> items)
    {
        var result = new float[items.Count][];
        Run(items.Count, i => items[i].Prompt, (i, step, logits) =>
        {
            var completion = items[i].Completion;
            int token = completion[step];
            if ((uint)token >= (uint)Vocab)
            {
                throw new ArgumentException($"token {token} is outside this model's {Vocab}-token vocabulary");
            }
            return (token, LogSoftmaxAt(logits, token), step + 1 >= completion.Length);
        }, (i, _, logprobs) => result[i] = logprobs);
        return result;
    }

    /// <summary>
    /// Drives sequences token by token: each starts from its prompt; <paramref name="next"/> is given the logits after
    /// the prompt and each chosen token so far and returns the next token, its log-probability and whether it is the
    /// last; <paramref name="done"/> is told each sequence's tokens and log-probabilities.
    /// </summary>
    private void Run(int count, Func<int, int[]> prompt, Func<int, int, ReadOnlySpan<float>, (int Token, float Logprob, bool Last)> next,
        Action<int, int[], float[]> done)
    {
        if (_engine is { } engine)
        {
            // An engine that refuses batches (a looped plan with an op whose state is not the sequence's) steps one at a time.
            int group = engine.BatchRefusal is null ? GpuEngine.MaxBatch : 1;
            for (int g0 = 0; g0 < count; g0 += group)
            {
                RunOnEngine(engine, Enumerable.Range(g0, Math.Min(group, count - g0)).ToArray(), prompt, next, done);
            }
            return;
        }
        for (int i = 0; i < count; i++)
        {
            var session = _session ??= new DecodeSession(_plan, _store, _patch) { AllowGpuEngine = false, Steering = Steering };
            session.Reset();
            var start = prompt(i);
            session.ResponseStart = start.Length;   // response-only steering: the continuation's rows
            var logits = session.Prefill(start).Data;
            var tokens = new List<int>();
            var logprobs = new List<float>();
            for (int step = 0; ; step++)
            {
                var (token, lp, last) = next(i, step, logits.AsSpan(0, Vocab));
                tokens.Add(token);
                logprobs.Add(lp);
                if (last)
                {
                    break;
                }
                logits = session.Step(token).Data;
            }
            done(i, tokens.ToArray(), logprobs.ToArray());
        }
    }

    private void RunOnEngine(GpuEngine engine, int[] group, Func<int, int[]> prompt,
        Func<int, int, ReadOnlySpan<float>, (int Token, float Logprob, bool Last)> next, Action<int, int[], float[]> done)
    {
        var seqs = new GpuSequence[group.Length];
        var tokens = group.Select(_ => new List<int>()).ToArray();
        var logprobs = group.Select(_ => new List<float>()).ToArray();
        var finished = new bool[group.Length];
        var feed = new int[group.Length];
        try
        {
            for (int j = 0; j < group.Length; j++)
            {
                seqs[j] = engine.NewSequence();
                var start = prompt(group[j]);
                seqs[j].ResponseStart = start.Length;   // response-only steering: the continuation's rows
                var logits = engine.Prefill(seqs[j], start);
                Take(j, logits);
            }
            // Every sequence steps until all are finished, so the batch (and its captured graph) stays the same;
            // a finished one is fed its last token again and its logits are not read.
            while (!finished.All(f => f))
            {
                engine.StepInPlace(seqs, feed);
                for (int j = 0; j < group.Length; j++)
                {
                    if (!finished[j])
                    {
                        Take(j, engine.HostLogits(j));
                    }
                }
            }
        }
        finally
        {
            foreach (var seq in seqs)
            {
                if (seq is not null)
                {
                    engine.Release(seq);
                }
            }
        }
        for (int j = 0; j < group.Length; j++)
        {
            done(group[j], tokens[j].ToArray(), logprobs[j].ToArray());
        }

        void Take(int j, ReadOnlySpan<float> logits)
        {
            var (token, lp, last) = next(group[j], tokens[j].Count, logits[..Vocab]);
            tokens[j].Add(token);
            logprobs[j].Add(lp);
            feed[j] = token;
            finished[j] = last;
        }
    }

    /// <summary>log softmax(<paramref name="logits"/>)[<paramref name="token"/>], in double.</summary>
    internal static float LogSoftmaxAt(ReadOnlySpan<float> logits, int token) => (float)(logits[token] - LogSumExp(logits));

    private static double LogSumExp(ReadOnlySpan<float> logits)
    {
        float max = float.NegativeInfinity;
        foreach (float x in logits)
        {
            max = Math.Max(max, x);
        }
        double sum = 0;
        foreach (float x in logits)
        {
            sum += Math.Exp(x - max);
        }
        return max + Math.Log(sum);
    }

    /// <summary>A token drawn from softmax(<paramref name="logits"/>), and its log-probability.</summary>
    internal static int Draw(ReadOnlySpan<float> logits, Random random, out float logprob)
    {
        double lse = LogSumExp(logits);
        double u = random.NextDouble();
        double cumulative = 0;
        int last = -1;
        for (int i = 0; i < logits.Length; i++)
        {
            double p = Math.Exp(logits[i] - lse);
            if (p <= 0)
            {
                continue;
            }
            last = i;
            cumulative += p;
            if (u < cumulative)
            {
                logprob = (float)(logits[i] - lse);
                return i;
            }
        }
        if (last < 0 || !double.IsFinite(lse))
        {
            throw new InvalidOperationException("the sampler's logits are not finite: no token can be drawn");
        }
        // Rounding left u past the last sum: the last token with any probability.
        logprob = (float)(logits[last] - lse);
        return last;
    }

    public void Dispose()
    {
        _engine?.Dispose();
        _session?.Dispose();
    }
}
