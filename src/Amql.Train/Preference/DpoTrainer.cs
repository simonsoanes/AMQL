using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;

namespace Amql.Train;

/// <summary>A prompt with a better and a worse completion, as tokens. The prompt has at least one (the first completion
/// token is predicted from it).</summary>
public sealed record PreferencePair(int[] Prompt, int[] Chosen, int[] Rejected);

/// <summary>What a step's pairs came to (the <c>dpo</c> line), or an evaluation's (<c>dpo-eval</c>).</summary>
public sealed record DpoRecord(int Step, int Pairs, double Loss, double Margin, double Accuracy, double ChosenShift, double RejectedShift);

/// <summary>
/// Preference training: direct preference optimisation (Rafailov et al. 2023; <see cref="DpoObjective"/> for the loss).
/// <para><b>The reference</b> is the model at the weights the run starts from. Only its log-probability of each whole
/// completion enters the loss, and those numbers never change, so they are computed once, before the first step, by the
/// training forward pass over every pair, and kept in the run folder (<see cref="ReferenceFile"/>): no second model is
/// held. A resumed run reads them back, because its weights are no longer the reference's.</para>
/// <para><b>A step</b> takes its pairs as micro-batches of whole pairs, 2 sequences each. The scalar that couples the
/// two sequences is computed inside the micro-batch: the forward pass, the head once for every row's log-probability,
/// the pairs' margins, then the head again and the backward pass at the rows' weights. The cost over supervised training
/// on the same 2 sequences is that extra pass of the head, not of the layers.</para>
/// </summary>
public sealed class DpoTrainer
{
    public const string ReferenceFile = "dpo-reference.json";

    private readonly TrainableModel _model;
    private readonly IReadOnlyList<PreferencePair> _train;
    private readonly IReadOnlyList<PreferencePair> _eval;
    private readonly DpoOptions _options;
    private readonly int _batch;
    private readonly Action<string, object> _log;
    private double[][]? _trainReference;    // [pair] (chosen, rejected)
    private double[][]? _evalReference;
    private DpoStats _step = new();

    /// <summary><paramref name="batch"/>: pairs in one forward pass (<see cref="TrainOptions.Batch"/>).</summary>
    public DpoTrainer(TrainableModel model, IReadOnlyList<PreferencePair> train, IReadOnlyList<PreferencePair> eval, DpoOptions options, int batch,
        Action<string, object> log)
    {
        if (!(options.Beta > 0) || !double.IsFinite(options.Beta))
        {
            throw new ArgumentException($"--dpo-beta {options.Beta}: above 0");
        }
        foreach (var pair in train.Concat(eval))
        {
            if (pair.Prompt.Length == 0 || pair.Chosen.Length == 0 || pair.Rejected.Length == 0)
            {
                throw new ArgumentException("a preference pair needs a prompt and two completions, none of them empty");
            }
        }
        _model = model;
        _train = train;
        _eval = eval;
        _options = options;
        _batch = Math.Max(1, batch);
        _log = log;
    }

    // ── the reference ────────────────────────────────────────────────────

    private sealed class Saved
    {
        public string Version { get; set; } = FileVersion;
        public string Train { get; set; } = "";
        public string Eval { get; set; } = "";
        public double[][] TrainLogprobs { get; set; } = [];
        public double[][] EvalLogprobs { get; set; } = [];
    }

    private const string FileVersion = "amql-dpo-reference-v1";

    /// <summary>
    /// The reference's log-probabilities of every pair. A new run (<paramref name="resumed"/> false) computes them from the
    /// model as it stands, which must be at its starting weights, and writes them; a resumed one reads them, and is
    /// refused when they are missing or belong to other pairs, since the trained weights cannot give them. False: a pause
    /// was asked for first, and nothing was written.
    /// </summary>
    public bool PrepareReference(string runDir, bool resumed, PauseControl pause)
    {
        string path = Path.Combine(runDir, ReferenceFile);
        string trainKey = KeyOf(_train), evalKey = KeyOf(_eval);
        if (resumed)
        {
            var saved = File.Exists(path) ? JsonSerializer.Deserialize<Saved>(File.ReadAllText(path)) : null;
            string? why = saved is null ? "is missing"
                : saved.Version != FileVersion ? $"has version {saved.Version}, not {FileVersion}"
                : saved.Train != trainKey || saved.TrainLogprobs.Length != _train.Count ? "belongs to other training pairs"
                : saved.Eval != evalKey || saved.EvalLogprobs.Length != _eval.Count ? "belongs to other evaluation pairs"
                : null;
            if (why is not null)
            {
                throw new InvalidDataException($"{path} {why}: it holds what the starting weights gave each pair, which the trained weights " +
                                               "cannot give again. A resumed --dpo run needs that file and the same pairs; start a new run instead");
            }
            _trainReference = saved!.TrainLogprobs;
            _evalReference = saved.EvalLogprobs;
            _log("dpo-reference", new { pairs = _train.Count, evalPairs = _eval.Count, seconds = 0.0, computed = false });
            return true;
        }
        var sw = Stopwatch.StartNew();
        if (Score(_train, pause) is not { } train || Score(_eval, pause) is not { } eval)
        {
            return false;
        }
        (_trainReference, _evalReference) = (train, eval);
        Directory.CreateDirectory(runDir);
        File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(new Saved { Train = trainKey, Eval = evalKey, TrainLogprobs = train, EvalLogprobs = eval }));
        Durable.MoveFile(path + ".tmp", path);
        _log("dpo-reference", new { pairs = _train.Count, evalPairs = _eval.Count, seconds = sw.Elapsed.TotalSeconds, computed = true });
        return true;
    }

    /// <summary>A hash of the pairs' tokens: the data as this run's tokenizer and sequence length give it.</summary>
    private static string KeyOf(IReadOnlyList<PreferencePair> pairs)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var pair in pairs)
        {
            foreach (int[] part in new[] { pair.Prompt, pair.Chosen, pair.Rejected })
            {
                hash.AppendData(BitConverter.GetBytes(part.Length));
                hash.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(part.AsSpan()));
            }
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <summary>log π(chosen|prompt) and log π(rejected|prompt) of each pair at the model's current weights; null when a
    /// pause was asked for first.</summary>
    private double[][]? Score(IReadOnlyList<PreferencePair> pairs, PauseControl pause)
    {
        var result = new double[pairs.Count][];
        for (int i = 0; i < pairs.Count; i += _batch)
        {
            if (pause.Requested)
            {
                return null;
            }
            var some = pairs.Skip(i).Take(_batch).ToList();
            var (ids, targets, seq, sequence) = Layout(some);
            var logprobs = _model.TargetLogprobs(new TokenBatch { Ids = ids, Targets = targets, Batch = 2 * some.Count, Seq = seq });
            var sums = new double[2 * some.Count];
            for (int row = 0; row < logprobs.Length; row++)
            {
                sums[sequence[row]] += logprobs[row];
            }
            for (int k = 0; k < some.Count; k++)
            {
                if (!double.IsFinite(sums[2 * k]) || !double.IsFinite(sums[2 * k + 1]))
                {
                    throw new InvalidOperationException($"the starting model gives pair {i + k + 1} no finite log-probability " +
                                                        $"({sums[2 * k]}, {sums[2 * k + 1]})");
                }
                result[i + k] = [sums[2 * k], sums[2 * k + 1]];
            }
        }
        return result;
    }

    // ── batches ──────────────────────────────────────────────────────────

    /// <summary>The pairs as sequences, chosen then rejected of each, padded at the end; every completion token is a
    /// target. Also the sequence of each target row.</summary>
    private static (int[] Ids, int[] Targets, int Seq, int[] Sequence) Layout(IReadOnlyList<PreferencePair> pairs)
    {
        int seq = pairs.Max(p => p.Prompt.Length + Math.Max(p.Chosen.Length, p.Rejected.Length) - 1);
        var ids = new int[2 * pairs.Count * seq];
        var targets = new int[ids.Length];
        Array.Fill(targets, -1);
        var sequence = new List<int>();
        for (int s = 0; s < 2 * pairs.Count; s++)
        {
            var pair = pairs[s / 2];
            int[] all = [.. pair.Prompt, .. s % 2 == 0 ? pair.Chosen : pair.Rejected];
            for (int t = 0; t < seq; t++)
            {
                ids[s * seq + t] = all[Math.Min(t, all.Length - 1)];     // padding after the end: causal, so it changes nothing before it
                if (t + 1 >= pair.Prompt.Length && t + 1 < all.Length)
                {
                    targets[s * seq + t] = all[t + 1];
                    sequence.Add(s);
                }
            }
        }
        return (ids, targets, seq, sequence.ToArray());
    }

    /// <summary>A batch of pairs with their loss: <paramref name="scale"/> times the sum of the pairs' losses.</summary>
    internal static TokenBatch BatchOf(IReadOnlyList<PreferencePair> pairs, IReadOnlyList<double[]> reference, double beta, double scale, DpoStats stats)
    {
        var (ids, targets, seq, sequence) = Layout(pairs);
        return new TokenBatch
        {
            Ids = ids, Targets = targets, Batch = 2 * pairs.Count, Seq = seq,
            Objective = new DpoObjective(sequence, reference.SelectMany(r => r).ToArray(), beta, scale, stats),
        };
    }

    /// <summary>One step's micro-batches (<see cref="Trainer.Batches"/>): the loss is the mean over all of the step's pairs.</summary>
    public List<TokenBatch> Batches(int step, IReadOnlyList<List<int>> micro)
    {
        var reference = _trainReference ?? throw new InvalidOperationException("the reference has not been prepared");
        _step = new DpoStats();
        double scale = 1.0 / micro.Sum(m => m.Count);
        return micro.Select(m => BatchOf(m.Select(i => _train[i]).ToList(), m.Select(i => reference[i]).ToList(), _options.Beta, scale, _step)).ToList();
    }

    /// <summary>The step's <c>dpo</c> line (<see cref="Trainer.StepDone"/>).</summary>
    public void StepDone(int step) => _log("dpo", Record(step, _step));

    /// <summary>The evaluation pairs' mean loss at the current weights, and their <c>dpo-eval</c> line.</summary>
    public double Evaluate(int step)
    {
        var reference = _evalReference ?? throw new InvalidOperationException("the reference has not been prepared");
        var stats = new DpoStats();
        for (int i = 0; i < _eval.Count; i += _batch)
        {
            var ix = Enumerable.Range(i, Math.Min(_batch, _eval.Count - i)).ToList();
            _model.Step(BatchOf(ix.Select(j => _eval[j]).ToList(), ix.Select(j => reference[j]).ToList(), _options.Beta, 1, stats), 1f, backward: false);
        }
        _log("dpo-eval", Record(step, stats));
        return stats.Loss;
    }

    private static DpoRecord Record(int step, DpoStats s) => new(step, s.Pairs, s.Loss, s.Margin, s.Accuracy, s.Chosen, s.Rejected);
}
