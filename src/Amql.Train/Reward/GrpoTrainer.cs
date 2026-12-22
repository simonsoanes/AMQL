using System.Diagnostics;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>What one step's sampling came to: a <c>rollout</c> line as on-policy distillation's, without its reverse KL.
/// <paramref name="ScoreSeconds"/>: the rewards, and the reference's log-probabilities with a KL weight.</summary>
public sealed record SampleRecord(int Step, int Sequences, int Tokens, double MeanLength, double Stopped,
    double SampleSeconds, double ScoreSeconds, double SyncSeconds);

/// <summary>A step's <c>grpo</c> line. <paramref name="ZeroGroups"/> of the <paramref name="Groups"/> had equal rewards
/// throughout and gave no advantage. <paramref name="Kl"/>: the mean per-token KL estimate to the reference, null
/// without a KL weight.</summary>
public sealed record GrpoRecord(int Step, double MeanReward, double MinReward, double MaxReward, int Groups, int ZeroGroups, double ZeroShare,
    double ClippedShare, double? Kl);

/// <summary>
/// Reward training: group relative policy optimisation (Shao et al. 2024, §4.1; <see cref="GrpoObjective"/> for the
/// loss). For each prompt the student samples a group of continuations with its current weights, each is scored, and a
/// continuation's advantage, shared by all its tokens, is its reward's distance from the group's mean in standard
/// deviations. The sampler is on-policy distillation's (<see cref="PolicySampler"/>). With a KL weight, a second model at
/// the run's starting weights gives the log-probability of every sampled token.
/// </summary>
public sealed class GrpoTrainer : IDisposable
{
    private readonly PolicySampler _sampler;
    private readonly TokenPolicy? _reference;
    private readonly IRewardSource _reward;
    private readonly Func<int[], string> _decode;
    private readonly IReadOnlyList<RewardPrompt> _prompts;
    private readonly int _seed;
    private readonly PauseControl _pause;
    private readonly Action<string, object> _log;
    private readonly GrpoOptions _options;
    private (double[] Rewards, int Groups, int ZeroGroups, GrpoStats Stats)? _last;

    /// <summary>
    /// <paramref name="reference"/> is the model at the run's starting weights, needed when <see cref="GrpoOptions.Kl"/> is
    /// above 0 and not read otherwise; the caller owns it. <paramref name="decode"/> turns a completion's tokens (its stop
    /// token left out) into the text that is scored. When <paramref name="reward"/> fails, <paramref name="pause"/> is asked
    /// for with the reason.
    /// </summary>
    public GrpoTrainer(TrainableModel student, ComponentOpPlan plan, OperandStore store, WeightPatch? startPatch, TokenPolicy? reference,
        IRewardSource reward, Func<int[], string> decode, IReadOnlyList<RewardPrompt> prompts, IReadOnlySet<int> stop, int seqLen, int seed, bool gpu,
        GrpoOptions options, PauseControl pause, Action<string, object> log)
    {
        if (options.Sampling.Samples < 2)
        {
            throw new ArgumentException($"--samples {options.Sampling.Samples}: a group needs at least 2 continuations to compare");
        }
        if (!(options.Clip > 0) || !double.IsFinite(options.Clip))
        {
            throw new ArgumentException($"--grpo-clip {options.Clip}: above 0");
        }
        if (!(options.Kl >= 0) || !double.IsFinite(options.Kl))
        {
            throw new ArgumentException($"--grpo-kl {options.Kl}: 0 or more");
        }
        if (options.Kl > 0 && reference is null)
        {
            throw new ArgumentException("--grpo-kl above 0 needs the reference model");
        }
        _reference = options.Kl > 0 ? reference : null;
        _reward = reward;
        _decode = decode;
        _prompts = prompts;
        _seed = seed;
        _pause = pause;
        _log = log;
        _options = options;
        _sampler = new PolicySampler(student, plan, store, startPatch, stop, seqLen, gpu, options.Sampling, "reward training");
    }

    public string SamplerDevice => _sampler.Policy.Device;
    public string? SamplerRefusal => _sampler.Policy.Refusal;

    /// <summary>Why the last reward could not be computed; null when none failed.</summary>
    public string? Failure { get; private set; }

    private sealed record Drawn(List<int[]> Prompts, List<PolicySample> Samples);

    private double[]? Rewards(IReadOnlyList<RewardPrompt> prompts, int each, List<PolicySample> samples)
    {
        var items = samples.Select((s, i) => new RewardItem(prompts[i / each], _decode(s.Stopped ? s.Tokens[..^1] : s.Tokens), s.Tokens.Length)).ToList();
        try
        {
            var rewards = _reward.Score(items);
            if (rewards.Length != items.Count || rewards.Any(r => !double.IsFinite(r)))
            {
                throw new RewardException($"the reward gave {rewards.Length} values, {rewards.Count(double.IsFinite)} of them finite, for {items.Count} completions");
            }
            return rewards;
        }
        catch (RewardException e)
        {
            Failure = e.Message;
            _pause.Request(e.Message);
            return null;
        }
    }

    /// <summary>One step's micro-batches (<see cref="Trainer.Batches"/>): each prompt's group in one of them. Null when the
    /// rewards could not be computed; the pause has then been asked for, and nothing of the step is kept.</summary>
    public List<TokenBatch>? Rollout(int step, IReadOnlyList<List<int>> micro)
    {
        _last = null;
        double syncSeconds = _sampler.SyncFor(step), sampleSeconds = 0;
        int each = _options.Sampling.Samples;
        var random = new Random(unchecked(_seed * 1_000_003 + step));
        var drawn = new List<Drawn>();
        foreach (var indices in micro)
        {
            var (inputs, samples, seconds) = _sampler.Draw(indices.Select(i => _prompts[i].Tokens).ToList(), each, random);
            drawn.Add(new Drawn(inputs, samples));
            sampleSeconds += seconds;
        }
        // The whole step's completions in one call.
        var sw = Stopwatch.StartNew();
        var all = drawn.SelectMany(d => d.Samples).ToList();
        if (Rewards(micro.SelectMany(m => m).Select(i => _prompts[i]).ToList(), each, all) is not { } rewards)
        {
            return null;
        }
        var reference = _reference?.Score(drawn.SelectMany(d => d.Prompts).Zip(all, (p, s) => (p, s.Tokens)).ToList());
        double scoreSeconds = sw.Elapsed.TotalSeconds;

        int groups = all.Count / each, zero = 0;
        var advantages = new double[all.Count];
        for (int g = 0; g < groups; g++)
        {
            GrpoObjective.Advantages(rewards.AsSpan(g * each, each), out bool same).CopyTo(advantages, g * each);
            zero += same ? 1 : 0;
        }
        var stats = new GrpoStats();
        var batches = new List<TokenBatch>();
        int first = 0;
        foreach (var d in drawn)
        {
            int n = d.Samples.Count;
            batches.Add(BatchOf(d.Prompts, d.Samples, advantages.AsSpan(first, n), reference is null ? default : reference.AsSpan(first, n), 1.0 / all.Count,
                _options.Clip, _options.Kl, stats));
            first += n;
        }
        int tokens = all.Sum(s => s.Tokens.Length);
        _log("rollout", new SampleRecord(step, all.Count, tokens, tokens / (double)all.Count, all.Count(s => s.Stopped) / (double)all.Count,
            sampleSeconds, scoreSeconds, syncSeconds));
        _last = (rewards, groups, zero, stats);
        return batches;
    }

    /// <summary>Sampled continuations as a batch with their loss: a completion's tokens share <paramref name="scale"/>
    /// equally (scale = 1/(prompts·group), so each token's coefficient is that over its completion's length).</summary>
    internal static TokenBatch BatchOf(IReadOnlyList<int[]> prompts, IReadOnlyList<PolicySample> samples, ReadOnlySpan<double> advantages,
        ReadOnlySpan<float[]> reference, double scale, double clip, double kl, GrpoStats stats)
    {
        int n = samples.Count;
        int seq = 1;
        for (int b = 0; b < n; b++)
        {
            seq = Math.Max(seq, prompts[b].Length + samples[b].Tokens.Length - 1);
        }
        var ids = new int[n * seq];
        var targets = new int[n * seq];
        Array.Fill(targets, -1);
        var rows = new List<GrpoObjective.Row>();
        for (int b = 0; b < n; b++)
        {
            int[] all = [.. prompts[b], .. samples[b].Tokens];
            int p = prompts[b].Length, length = samples[b].Tokens.Length;
            for (int t = 0; t < seq; t++)
            {
                ids[b * seq + t] = all[Math.Min(t, all.Length - 1)];     // padding after the end: causal, so it changes nothing before it
            }
            for (int j = 0; j < length; j++)
            {
                targets[b * seq + p - 1 + j] = samples[b].Tokens[j];
                rows.Add(new GrpoObjective.Row(advantages[b], scale / length, samples[b].Logprobs[j], reference.IsEmpty ? 0f : reference[b][j]));
            }
        }
        return new TokenBatch { Ids = ids, Targets = targets, Batch = n, Seq = seq, Objective = new GrpoObjective(rows.ToArray(), clip, kl, stats) };
    }

    /// <summary>The step's <c>grpo</c> and <c>ratios</c> lines (<see cref="Trainer.StepDone"/>).</summary>
    public void StepDone(int step)
    {
        if (_last is not var (rewards, groups, zero, stats))
        {
            return;
        }
        int tokens = Math.Max(1, stats.Tokens);
        _log("ratios", new { step, meanAbsLogRatio = stats.AbsLogRatioSum / tokens, maxAbsLogRatio = stats.AbsLogRatioMax, tokens = stats.Tokens });
        _log("grpo", new GrpoRecord(step, rewards.Average(), rewards.Min(), rewards.Max(), groups, zero, zero / (double)groups,
            stats.Clipped / (double)tokens, _reference is null ? null : stats.KlSum / tokens));
    }

    /// <summary>The mean reward over continuations of <paramref name="prompts"/> drawn with the trainer's current weights
    /// and a fixed seed, and its <c>grpo-eval</c> line; null when the rewards could not be computed (a pause has been
    /// asked for). <paramref name="samples"/> a prompt, by default the group's size.</summary>
    public double? Evaluate(int step, IReadOnlyList<RewardPrompt> prompts, int? samples = null)
    {
        _sampler.SyncNow();
        int each = samples ?? _options.Sampling.Samples;
        var (_, drawn, _) = _sampler.Draw(prompts.Select(p => p.Tokens).ToList(), each, new Random(unchecked(_seed * 7_919 + 17)));
        if (Rewards(prompts, each, drawn) is not { } rewards)
        {
            return null;
        }
        _log("grpo-eval", new { step, meanReward = rewards.Average(), sequences = rewards.Length, meanLength = drawn.Average(s => (double)s.Tokens.Length) });
        return rewards.Average();
    }

    public void Dispose() => _sampler.Dispose();
}
