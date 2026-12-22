using System.Diagnostics;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>
/// The model being trained as a sampler: the inference runtime over the container, with the trainer's current weights
/// as a patch put in place every so many steps. What on-policy distillation (<see cref="OnPolicyDistiller"/>) and
/// reward training (<see cref="GrpoTrainer"/>) draw their continuations from.
/// </summary>
internal sealed class PolicySampler : IDisposable
{
    private readonly TrainableModel _student;
    private readonly TokenPolicy _policy;
    private readonly IReadOnlySet<int> _stop;
    private readonly int _seqLen;
    private readonly OnPolicyOptions _options;
    private readonly List<(Parameter Param, float[] Base, float[] Delta)> _trained = new();
    private readonly List<WeightPatchEntry> _fixed = new();
    // The step whose rollouts last had the trainer's weights put into the sampler; null: the sampler holds the
    // trainer's current weights already (just built, or just evaluated).
    private int? _syncedAt;

    /// <summary>The sampler of <paramref name="student"/>, built over <paramref name="plan"/> and
    /// <paramref name="store"/> from the container with <paramref name="startPatch"/> added. <paramref name="what"/>
    /// names the method in a refusal.</summary>
    public PolicySampler(TrainableModel student, ComponentOpPlan plan, OperandStore store, WeightPatch? startPatch,
        IReadOnlySet<int> stop, int seqLen, bool gpu, OnPolicyOptions options, string what)
    {
        if (student.Cluster is not null)
        {
            throw new NotSupportedException($"{what} trains on one node");
        }
        if (options.Samples < 1 || options.MaxNewTokens < 1 || options.SyncEvery < 1)
        {
            throw new ArgumentException("samples, new tokens and the sync interval must each be at least 1");
        }
        _student = student;
        _stop = stop;
        _seqLen = seqLen;
        _options = options;
        var trainedKeys = new HashSet<string>(StringComparer.Ordinal);
        foreach (var p in student.Parameters.Trainable)
        {
            if (p.Slice is not null)
            {
                throw new NotSupportedException($"{what} trains on one node");
            }
            var baseValues = store.ResolveWidened(p.Ref, SegmentRead.Once).Values;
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
        _policy = TokenPolicy.Open(plan, store, CurrentPatch(), gpu);
    }

    /// <summary>The runtime the continuations are drawn from.</summary>
    public TokenPolicy Policy => _policy;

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

    /// <summary>Before a step's rollouts: the trainer's weights put into the sampler when
    /// <see cref="OnPolicyOptions.SyncEvery"/> says so. The seconds it took (0: not due).</summary>
    public double SyncFor(int step)
    {
        if (_syncedAt is null)
        {
            _syncedAt = step;
            return 0;
        }
        if (step - _syncedAt < _options.SyncEvery)
        {
            return 0;
        }
        var sw = Stopwatch.StartNew();
        _policy.Update(CurrentPatch());
        _syncedAt = step;
        return sw.Elapsed.TotalSeconds;
    }

    /// <summary>Before an evaluation: the trainer's current weights, whatever the interval. They do not change before
    /// the next rollout, so the interval starts again there.</summary>
    public void SyncNow()
    {
        _policy.Update(CurrentPatch());
        _syncedAt = null;
    }

    /// <summary><paramref name="each"/> continuations of each prompt, in prompt order (all of a prompt's together): the
    /// prompt of each beside it, and the seconds the sampling took. The prompt and its continuation fit one training
    /// sequence (seqLen inputs, so seqLen + 1 tokens).</summary>
    public (List<int[]> Prompts, List<PolicySample> Samples, double Seconds) Draw(IReadOnlyList<int[]> prompts, int each, Random random)
    {
        var inputs = new List<int[]>();
        var limits = new List<int>();
        foreach (var prompt in prompts)
        {
            int room = _seqLen + 1 - prompt.Length;
            if (room < 1)
            {
                throw new ArgumentException($"a prompt of {prompt.Length} tokens leaves no room in a {_seqLen}-token sequence");
            }
            for (int s = 0; s < each; s++)
            {
                inputs.Add(prompt);
                limits.Add(Math.Min(_options.MaxNewTokens, room));
            }
        }
        var sw = Stopwatch.StartNew();
        var samples = _policy.Sample(inputs, limits, _stop, random);
        return (inputs, samples, sw.Elapsed.TotalSeconds);
    }

    public void Dispose() => _policy.Dispose();
}
