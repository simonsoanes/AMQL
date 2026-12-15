using System.Diagnostics;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>How on-policy distillation samples and grades (docs/training.md, "On-policy distillation").</summary>
public sealed class OnPolicyOptions
{
    /// <summary>Continuations drawn from each prompt.</summary>
    public int Samples { get; set; } = 4;

    /// <summary>Most tokens a continuation may have (and the sequence length still bounds it).</summary>
    public int MaxNewTokens { get; set; } = 256;

    /// <summary>Put the trained weights into the sampler before every this many steps' rollouts (1: always on
    /// policy; more: the samples lag behind, and the importance ratio corrects for it).</summary>
    public int SyncEvery { get; set; } = 1;
}

/// <summary>What one step's rollouts came to.</summary>
public sealed record RolloutRecord(int Step, int Sequences, int Tokens, double ReverseKl, double MeanLength, double Stopped,
    double SampleSeconds, double ScoreSeconds, double SyncSeconds);

/// <summary>
/// On-policy distillation (Lu et al., "On-Policy Distillation", Thinking Machines Lab, 2025; after Agarwal et al. 2024
/// and Gu et al. 2024): the student samples continuations of the training prompts with its current weights, the
/// teacher gives the log-probability of every token the student drew, and each token's advantage is the negative
/// per-token reverse KL estimate, A_t = log π_teacher(x_t) − log π_sampler(x_t), held fixed. The trainer then takes
/// the importance-weighted policy gradient (<see cref="TrainableModel.PolicyRowWeights"/>) with no discount: each token
/// is pushed toward what the teacher would have said at that point of the student's own text.
/// <para>The student's sampler is the inference runtime over the container with the trainer's weights as a patch,
/// refreshed every <see cref="OnPolicyOptions.SyncEvery"/> steps. The sampler and trainer compute in different
/// precision, so their log-probabilities differ slightly; the importance ratio uses the sampler's, as the method's
/// does. The teacher must use the same token ids as the student (the caller checks the tokenizers).</para>
/// </summary>
public sealed class OnPolicyDistiller : IDisposable
{
    private readonly TrainableModel _student;
    private readonly TokenPolicy _sampler;
    private readonly TokenPolicy _teacher;
    private readonly IReadOnlyList<TrainSequence> _prompts;
    private readonly IReadOnlySet<int> _stop;
    private readonly int _seqLen;
    private readonly int _seed;
    private readonly Action<string, object> _log;
    private readonly List<(Parameter Param, float[] Base, float[] Delta)> _trained = new();
    private readonly List<WeightPatchEntry> _fixed = new();
    // The step whose rollouts last had the trainer's weights put into the sampler; null: the sampler holds the
    // trainer's current weights already (just built, or just evaluated).
    private int? _syncedAt;

    /// <summary>
    /// The distiller for <paramref name="student"/> (built over <paramref name="studentPlan"/> and
    /// <paramref name="studentStore"/>, from the container with <paramref name="startPatch"/> added) and
    /// <paramref name="teacher"/>. <paramref name="prompts"/> are the training prompts as sequences (their tokens
    /// are the prompt; what they learn is ignored).
    /// </summary>
    public OnPolicyDistiller(TrainableModel student, ComponentOpPlan studentPlan, OperandStore studentStore, WeightPatch? startPatch,
        TokenPolicy teacher, IReadOnlyList<TrainSequence> prompts, IReadOnlySet<int> stop, int seqLen, int seed, bool gpu,
        OnPolicyOptions options, Action<string, object> log)
    {
        if (student.Cluster is not null)
        {
            throw new NotSupportedException("on-policy distillation trains on one node");
        }
        if (options.Samples < 1 || options.MaxNewTokens < 1 || options.SyncEvery < 1)
        {
            throw new ArgumentException("samples, new tokens and the sync interval must each be at least 1");
        }
        if (teacher.Vocab < studentPlan.Output!.VocabSize)
        {
            throw new ArgumentException($"the teacher scores {teacher.Vocab} tokens, fewer than the student's {studentPlan.Output.VocabSize}: " +
                                        "it cannot grade every token the student can draw");
        }
        _student = student;
        _teacher = teacher;
        _prompts = prompts;
        _stop = stop;
        _seqLen = seqLen;
        _seed = seed;
        _log = log;
        Options = options;
        var trainedKeys = new HashSet<string>(StringComparer.Ordinal);
        foreach (var p in student.Parameters.Trainable)
        {
            if (p.Slice is not null)
            {
                throw new NotSupportedException("on-policy distillation trains on one node");
            }
            var baseValues = studentStore.ResolveWidened(p.Ref, SegmentRead.Once).Values;
            _trained.Add((p, baseValues, new float[baseValues.Length]));
            trainedKeys.Add(p.Key);
        }
        // A starting patch on a weight that is not trained stays as it is.
        foreach (var entry in startPatch?.Entries ?? [])
        {
            if (!trainedKeys.Contains(entry.Key))
            {
                _fixed.Add(entry);
            }
        }
        _sampler = TokenPolicy.Open(studentPlan, studentStore, CurrentPatch(), gpu);
    }

    public OnPolicyOptions Options { get; }

    /// <summary>Where the student's samples are drawn ("gpu" or "cpu").</summary>
    public string SamplerDevice => _sampler.Device;

    public string? SamplerRefusal => _sampler.Refusal;

    /// <summary>The student's sampler (for tests: that it holds the trainer's weights).</summary>
    internal TokenPolicy Sampler => _sampler;

    /// <summary>The trainer's weights as a patch over the container: what the forward pass reads, minus the stored
    /// values (and any starting patch on weights not trained).</summary>
    private WeightPatch CurrentPatch()
    {
        var entries = new List<WeightPatchEntry>(_fixed);
        foreach (var (p, baseValues, delta) in _trained)
        {
            _student.Backend.Download(p.Value, delta);
            for (long i = 0; i < delta.LongLength; i++)
            {
                delta[i] -= baseValues[i];
            }
            entries.Add(new WeightPatchEntry(p.Ref.ObjectId, p.Ref.TensorName, p.Shape, delta));
        }
        return WeightPatch.FromEntries(entries);
    }

    /// <summary>
    /// One step's micro-batches: for each prompt of each micro-batch, <see cref="OnPolicyOptions.Samples"/>
    /// continuations drawn by the student, graded by the teacher. Targets are the drawn tokens (the stop token
    /// included), with their advantages and the sampler's log-probabilities.
    /// </summary>
    public List<TokenBatch> Rollout(int step, IReadOnlyList<List<int>> micro)
    {
        double syncSeconds = 0;
        if (_syncedAt is null)
        {
            _syncedAt = step;
        }
        else if (step - _syncedAt >= Options.SyncEvery)
        {
            var sw = Stopwatch.StartNew();
            _sampler.Update(CurrentPatch());
            _syncedAt = step;
            syncSeconds = sw.Elapsed.TotalSeconds;
        }
        var random = new Random(unchecked(_seed * 1_000_003 + step));
        var batches = new List<TokenBatch>();
        double kl = 0, sampleSeconds = 0, scoreSeconds = 0;
        int tokens = 0, sequences = 0, stopped = 0;
        foreach (var indices in micro)
        {
            var (batch, stats) = Graded(indices.Select(i => _prompts[i].Tokens).ToList(), random, Options.Samples);
            batches.Add(batch);
            kl += stats.KlSum;
            tokens += stats.Tokens;
            sequences += stats.Sequences;
            stopped += stats.Stopped;
            sampleSeconds += stats.SampleSeconds;
            scoreSeconds += stats.ScoreSeconds;
        }
        _log("rollout", new RolloutRecord(step, sequences, tokens, tokens == 0 ? double.NaN : kl / tokens,
            sequences == 0 ? 0 : tokens / (double)sequences, sequences == 0 ? 0 : stopped / (double)sequences,
            sampleSeconds, scoreSeconds, syncSeconds));
        return batches;
    }

    /// <summary>Mean per-token reverse KL estimate (sampler minus teacher log-probability) over continuations of
    /// <paramref name="prompts"/> drawn with the trainer's current weights and a fixed seed: no gradients.
    /// <paramref name="samples"/> per prompt, by default <see cref="OnPolicyOptions.Samples"/>.</summary>
    public double Evaluate(IReadOnlyList<TrainSequence> prompts, int? samples = null)
    {
        _sampler.Update(CurrentPatch());
        _syncedAt = null;   // the weights do not change before the next rollout
        var (_, stats) = Graded(prompts.Select(p => p.Tokens).ToList(), new Random(unchecked(_seed * 7_919 + 17)), samples ?? Options.Samples);
        return stats.Tokens == 0 ? double.NaN : stats.KlSum / stats.Tokens;
    }

    private readonly record struct GradeStats(double KlSum, int Tokens, int Sequences, int Stopped, double SampleSeconds, double ScoreSeconds);

    private (TokenBatch Batch, GradeStats Stats) Graded(List<int[]> prompts, Random random, int samplesEach)
    {
        var inputs = new List<int[]>();
        var limits = new List<int>();
        foreach (var prompt in prompts)
        {
            // The prompt and its continuation fit one training sequence (seqLen inputs, so seqLen + 1 tokens).
            int room = _seqLen + 1 - prompt.Length;
            if (room < 1)
            {
                throw new ArgumentException($"a prompt of {prompt.Length} tokens leaves no room in a {_seqLen}-token sequence");
            }
            for (int s = 0; s < samplesEach; s++)
            {
                inputs.Add(prompt);
                limits.Add(Math.Min(Options.MaxNewTokens, room));
            }
        }
        var sw = Stopwatch.StartNew();
        var samples = _sampler.Sample(inputs, limits, _stop, random);
        double sampleSeconds = sw.Elapsed.TotalSeconds;
        sw.Restart();
        var teacher = _teacher.Score(inputs.Zip(samples, (p, s) => (p, s.Tokens)).ToList());
        double scoreSeconds = sw.Elapsed.TotalSeconds;

        int seq = Math.Max(1, inputs.Zip(samples, (p, s) => p.Length + s.Tokens.Length - 1).Max());
        int n = inputs.Count;
        var ids = new int[n * seq];
        var targets = new int[n * seq];
        var advantages = new float[n * seq];
        var sampled = new float[n * seq];
        Array.Fill(targets, -1);
        double kl = 0;
        int count = 0;
        for (int b = 0; b < n; b++)
        {
            var all = inputs[b].Concat(samples[b].Tokens).ToArray();
            int p = inputs[b].Length;
            for (int t = 0; t < all.Length - 1; t++)
            {
                ids[b * seq + t] = all[t];
            }
            for (int t = all.Length - 1; t < seq; t++)
            {
                ids[b * seq + t] = all[^1];   // padding after the end: causal, so it changes nothing before it
            }
            for (int j = 0; j < samples[b].Tokens.Length; j++)
            {
                int row = b * seq + p - 1 + j;   // the row that predicts completion token j
                float lpSample = samples[b].Logprobs[j];
                float lpTeacher = teacher[b][j];
                targets[row] = samples[b].Tokens[j];
                sampled[row] = lpSample;
                advantages[row] = lpTeacher - lpSample;
                kl += lpSample - lpTeacher;
                count++;
            }
        }
        var batch = new TokenBatch { Ids = ids, Targets = targets, Batch = n, Seq = seq, Advantages = advantages, SampleLogprobs = sampled };
        return (batch, new GradeStats(kl, count, n, samples.Count(s => s.Stopped), sampleSeconds, scoreSeconds));
    }

    public void Dispose() => _sampler.Dispose();
}
