using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using Amql.Inference;
using Amql.Safetensors;
using Amql.Vindex3;

namespace Amql.Train;

/// <summary>Asks a run to stop at its next safe point. Thread-safe; set from a Ctrl+C handler.</summary>
public sealed class PauseControl
{
    private volatile string? _reason;

    public bool Requested => _reason is not null;
    public string? Reason => _reason;

    public void Request(string reason) => _reason ??= reason;
}

/// <summary>
/// Full-parameter training: micro-batches through the trainable model, gradients
/// accumulated, clipped and applied with AdamW, the learning rate on a warm-up and
/// a schedule, checkpoints written atomically. Or, with <see cref="Optimizer.Sven"/>, each
/// micro-batch a condition of a Sven step (<see cref="Sven"/>), with no moments. Or, with
/// <see cref="Optimizer.SoapMuon"/>, the same gradients, clip and schedule, applied by <see cref="SoapMuon"/>.
/// Or, with <see cref="Optimizer.Rowan"/>, the same gradients, clip and schedule, applied by <see cref="Rowan"/>.
///
/// <para><b>Safe points.</b> The state is consistent only between optimiser steps:
/// the weights, both moments and the data cursor all describe the same step. A
/// checkpoint is only ever taken there. A pause asked for mid-step either finishes
/// the step (when that is quick) or drops the partial step's gradients and rewinds
/// the cursor to the step's start, so a resumed run computes exactly what an
/// uninterrupted one would have.</para>
/// </summary>
public sealed partial class Trainer
{
    public const string LatestFile = "latest.json";
    public const string CheckpointDir = "checkpoints";
    public const string WeightsFile = "weights.safetensors";
    public const string OptimizerFile = "optimizer.safetensors";
    public const string StateFile = "state.json";

    /// <summary>The shard plan of a tensor-parallel run, in each of its checkpoints.</summary>
    public const string ShardPlanFile = "shard-plan.json";

    internal static readonly JsonSerializerOptions Json = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    private readonly TrainableModel _model;
    private readonly IReadOnlyList<TrainSequence> _train;
    private readonly IReadOnlyList<TrainSequence> _eval;
    private readonly string _outDir;
    private readonly Action<string, object> _log;
    private readonly IBackend _b;
    private DateTime _lastSave = DateTime.UtcNow;

    public Trainer(TrainableModel model, TrainState state, IReadOnlyList<TrainSequence> train, IReadOnlyList<TrainSequence> eval,
        string outDir, Action<string, object> log)
        : this(model, state, train, eval, outDir, log, replica: false)
    {
    }

    /// <summary>
    /// A data-parallel worker's trainer (<see cref="ReplicaWorker"/>, <c>--dp-sync every:K</c>): the optimiser and its
    /// state over the replica's model, stepped by <see cref="ReplicaStep"/> on the sequences the head sends. It reads no
    /// data of its own, evaluates nothing and writes no checkpoint (the head asks for its state instead).
    /// </summary>
    internal Trainer(TrainableModel model, TrainState state, Action<string, object> log)
        : this(model, state, [], [], "", log, replica: true)
    {
    }

    private Trainer(TrainableModel model, TrainState state, IReadOnlyList<TrainSequence> train, IReadOnlyList<TrainSequence> eval,
        string outDir, Action<string, object> log, bool replica)
    {
        if (!replica && train.Count == 0 && train is not StreamSequences)
        {
            throw new ArgumentException("no training sequences");
        }
        _model = model;
        _b = model.Backend;
        State = state;
        _train = train;
        _eval = eval;
        _outDir = outDir;
        _log = log;
        if (O.Optimizer == Optimizer.Sven)
        {
            CheckSven(O, model.Cluster is not null);
        }
        if (O.Optimizer == Optimizer.SoapMuon)
        {
            CheckSoapMuon(O, model.Cluster is not null);
        }
        if (O.Optimizer == Optimizer.Rowan)
        {
            CheckRowan(O, model.Cluster is not null);
        }
        CheckNative(O, model);
        if (replica && (model.Parameters.NativeSettings is not null || O.OptimizerState != StateFormat.F32))
        {
            // A replica's own optimiser is local SGD's: step mode keeps every moment and residual on the head.
            throw new NotSupportedException("--nvfp4 native and a compact --optimizer-state are data-parallel in step mode only (--dp-sync step)");
        }
        if (O.Optimizer == Optimizer.Sgd && model.Cluster is not null)
        {
            throw new NotSupportedException("--optimizer sgd is not implemented for tensor-parallel training (--tp, --tp-local)");
        }
        if (!replica)
        {
            Directory.CreateDirectory(outDir);
        }
        // SOAP-Muon keeps the same two moments a weight (M, and V in the rotated space for a matrix weight).
        if (O.Optimizer is Optimizer.AdamW or Optimizer.SoapMuon)
        {
            // Sven keeps no moments: its state between steps is the weights alone. Rowan's state (one moment a
            // weight, a second for the AdamW ones, two rows a matrix weight) is made by its own constructor.
            if (O.OptimizerState == StateFormat.F32)
            {
                model.Parameters.AllocateMoments();
            }
            else
            {
                model.Parameters.AllocateMoments(O.OptimizerState);
            }
        }
    }

    /// <summary>Refuses what native NVFP4 training and compact optimiser states do not cover, by name, and checks the
    /// model was built as the options say.</summary>
    public static void CheckNative(TrainOptions o, TrainableModel model)
    {
        bool native = model.Parameters.NativeSettings is not null;
        if (native != o.Nvfp4Native)
        {
            throw new ArgumentException(o.Nvfp4Native
                ? "the run is --nvfp4 native but the model was built without it"
                : "the model holds NVFP4 weights natively but the run is not --nvfp4 native");
        }
        if (model.Parameters.NativeSettings is { } settings && (settings.Residual != o.Nvfp4Residual || settings.Rounding != o.Nvfp4Rounding))
        {
            throw new ArgumentException("the model's native NVFP4 settings are not the run's");
        }
        if (o.Nvfp4Native && o.Optimizer != Optimizer.AdamW)
        {
            throw new NotSupportedException($"--nvfp4 native is built for AdamW, not --optimizer {o.Optimizer.ToString().ToLowerInvariant()}");
        }
        if (o.Optimizer == Optimizer.Rowan && o.OptimizerState == StateFormat.Blockwise8)
        {
            // BF16 rides the existing compact machinery; 8-bit blockwise needs its absmax reduction of 256-element
            // blocks, which do not align with a matrix's rows — the next rung, not built (docs/rowan.md).
            throw new NotSupportedException("--optimizer rowan keeps a compact moment as bf16 (--optimizer-state bf16); " +
                                            "8-bit blockwise is not built for it");
        }
        if (o.OptimizerState != StateFormat.F32 && o.Optimizer is not (Optimizer.AdamW or Optimizer.Rowan))
        {
            throw new NotSupportedException($"--optimizer-state {o.OptimizerState.ToString().ToLowerInvariant()} is built " +
                                            $"for AdamW and Rowan, not --optimizer {o.Optimizer.ToString().ToLowerInvariant()}");
        }
        if (o.Nvfp4Native && o.Teacher is not null)
        {
            throw new NotSupportedException("--nvfp4 native does not run on-policy distillation (--teacher): its sampler reads the " +
                                            "trained weights as an f32 patch");
        }
        if (o.OptimizerState == StateFormat.Bf16 && 1 - o.Beta2 < Bf16StateMinimumDecay)
        {
            // BF16 keeps 8 significant bits: v·β2 rounds back to v once 1 − β2 is below half a unit in the last place
            // (2⁻⁹), so the second moment stops decaying and small gradients stop reaching it.
            throw new NotSupportedException($"--optimizer-state bf16 needs 1 - beta2 of at least {Bf16StateMinimumDecay} (beta2 {o.Beta2}): " +
                                            "below that BF16 cannot hold v's decay; use f32 or 8bit");
        }
        if (o.Optimizer == Optimizer.Rowan && o.OptimizerState == StateFormat.Bf16 && 1 - o.Beta1 < Bf16StateMinimumDecay)
        {
            // The same floor for Rowan's M (the only per-element state of a matrix weight): an idle row's M·β₁ must
            // still move in BF16, or the momentum tail stops decaying.
            throw new NotSupportedException($"--optimizer rowan --optimizer-state bf16 needs 1 - beta1 of at least {Bf16StateMinimumDecay} " +
                                            $"(beta1 {o.Beta1}): below that BF16 cannot hold M's decay; use f32");
        }
        if ((o.Nvfp4Native || o.OptimizerState != StateFormat.F32) && o.RowMasked)
        {
            throw new NotSupportedException("--train-rows and --train-expert-routes are built for f32 moments and widened weights, not --nvfp4 native or a compact --optimizer-state");
        }
    }

    /// <summary>The smallest 1 − β2 BF16 moments are taken with (<see cref="CheckNative"/>).</summary>
    public const double Bf16StateMinimumDecay = 0.01;

    /// <summary>The dynamic maps of 8-bit moments (<see cref="Nvfp4Codec.Maps"/>), on the backend, for a run with compact
    /// moments (BF16 moments do not read them).</summary>
    private Tensor? Maps()
    {
        if (O.OptimizerState == StateFormat.F32)
        {
            return null;
        }
        var maps = _b.Alloc(1, 512);
        _b.Upload(maps, Nvfp4Codec.Maps());
        return maps;
    }

    /// <summary>
    /// A run that trains on sequences as they arrive (<c>train --classify</c>). The first pass takes them in arrival
    /// order, waiting for the stream when it catches up; once the stream's total is known, later passes take the usual
    /// per-epoch shuffle (<see cref="EpochOrder"/>, one group) over every position. <see cref="TrainState.Epoch"/> and
    /// <see cref="TrainState.Cursor"/> keep their meaning: in epoch 0 the cursor is the next position. Nothing else of
    /// the run differs; with the other constructor none of the stream's members is reached.
    /// </summary>
    public Trainer(TrainableModel model, TrainState state, ISequenceStream stream, IReadOnlyList<TrainSequence> eval,
        string outDir, Action<string, object> log)
        : this(model, state, new StreamSequences(stream), eval, outDir, log)
    {
        _stream = stream;
    }

    /// <summary>The source of a run made with the stream constructor; null otherwise.</summary>
    private readonly ISequenceStream? _stream;

    /// <summary>Refuses Sven options it cannot run: across nodes, with on-policy distillation, or out of range.</summary>
    public static void CheckSven(TrainOptions o, bool tensorParallel)
    {
        if (tensorParallel)
        {
            throw new NotSupportedException("--optimizer sven is not implemented for tensor-parallel training (--tp, --tp-local)");
        }
        if (o.Teacher is not null)
        {
            throw new NotSupportedException("--optimizer sven does not train on-policy distillation (--teacher): its loss is a " +
                                            "policy-gradient surrogate, not the non-negative residual Sven solves for");
        }
        if (o.SvenRank < 0)
        {
            throw new ArgumentException($"--sven-rank {o.SvenRank}: 0 (every condition) or more");
        }
        if (!(o.SvenRtol >= 0 && o.SvenRtol < 1))
        {
            throw new ArgumentException($"--sven-rtol {o.SvenRtol}: at least 0 and below 1");
        }
        if (!(o.SvenKappa > 0) || !double.IsFinite(o.SvenKappa))
        {
            throw new ArgumentException($"--sven-kappa {o.SvenKappa}: above 0");
        }
    }

    /// <summary>Refuses SOAP-Muon options it cannot run: across nodes, or out of range.</summary>
    public static void CheckSoapMuon(TrainOptions o, bool tensorParallel)
    {
        if (tensorParallel)
        {
            throw new NotSupportedException("--optimizer soap-muon is not implemented for tensor-parallel training (--tp, --tp-local)");
        }
        if (o.SoapFrequency < 1)
        {
            throw new ArgumentException($"--soap-frequency {o.SoapFrequency}: 1 or more");
        }
        if (o.SoapNewtonSchulzSteps < 0)
        {
            throw new ArgumentException($"--soap-ns-steps {o.SoapNewtonSchulzSteps}: 0 or more");
        }
        if (o.SoapMaxDim < 2)
        {
            throw new ArgumentException($"--soap-max-dim {o.SoapMaxDim}: 2 or more");
        }
        if (!(o.SoapEpsilon >= 0) || !double.IsFinite(o.SoapEpsilon))
        {
            throw new ArgumentException($"SOAP-Muon epsilon {o.SoapEpsilon}: 0 or more");
        }
    }

    /// <summary>Refuses Rowan options it cannot run: across nodes, or out of range.</summary>
    public static void CheckRowan(TrainOptions o, bool tensorParallel)
    {
        if (tensorParallel)
        {
            throw new NotSupportedException("--optimizer rowan is not implemented for tensor-parallel training (--tp, --tp-local)");
        }
        if (!(o.RowanTrust >= 0) || !double.IsFinite(o.RowanTrust))
        {
            throw new ArgumentException($"--rowan-trust {o.RowanTrust}: 0 (no cap) or more");
        }
    }

    public TrainState State { get; }
    private TrainOptions O => State.Options;

    // ── schedule and data ────────────────────────────────────────────────

    public double LearningRateAt(int step)
    {
        if (O.WarmupSteps > 0 && step <= O.WarmupSteps)
        {
            return O.LearningRate * step / O.WarmupSteps;
        }
        int decay = Math.Max(1, O.Steps - O.WarmupSteps);
        double progress = Math.Clamp((step - O.WarmupSteps) / (double)decay, 0, 1);
        return O.Schedule switch
        {
            LrSchedule.Constant => O.LearningRate,
            LrSchedule.Linear => O.LearningRate + (O.MinLearningRate - O.LearningRate) * progress,
            _ => O.MinLearningRate + (O.LearningRate - O.MinLearningRate) * 0.5 * (1 + Math.Cos(Math.PI * progress)),
        };
    }

    /// <summary>The order of the sequences in an epoch: a function of the seed and the epoch alone,
    /// so a resumed run sees the same order.</summary>
    private int[] Order(int epoch) => EpochOrder(_train.Count, O.Seed, epoch, DataGroups);

    /// <summary>The order of <paramref name="count"/> sequences in an epoch. One group (or none): all
    /// shuffled together, as before groups existed. Several: each group (one training file) in the
    /// order given, shuffled within itself.</summary>
    internal static int[] EpochOrder(int count, int seed, int epoch, IReadOnlyList<int>? groups)
    {
        var order = Enumerable.Range(0, count).ToArray();
        var random = new Random(unchecked(seed * 7919 + epoch));
        if (groups is not { Count: > 1 })
        {
            random.Shuffle(order);
            return order;
        }
        int start = 0;
        foreach (int length in groups)
        {
            random.Shuffle(order.AsSpan(start, length));
            start += length;
        }
        return order;
    }

    /// <summary>
    /// The training sequences as consecutive groups (one per data file, their lengths, summing to the
    /// number of sequences), each epoch taking the groups in order and shuffling only within each.
    /// Null or one group: the whole set is shuffled together, as before groups existed.
    /// </summary>
    public IReadOnlyList<int>? DataGroups
    {
        get => _dataGroups;
        init
        {
            if (value is not null && (value.Any(n => n < 0) || value.Sum() != _train.Count))
            {
                throw new ArgumentException($"data groups must be non-negative and sum to the {_train.Count} training sequences");
            }
            _dataGroups = value;
        }
    }

    private readonly IReadOnlyList<int>? _dataGroups;

    /// <summary>
    /// Makes each step's micro-batches from the sequence indices the step picked (one list per micro-batch), in
    /// place of <see cref="BatchOf"/>: on-policy distillation (<see cref="OnPolicyDistiller.Rollout"/>), where the
    /// sequences are prompts and the batches are the student's graded continuations of them. Given the step number.
    /// Null: the sequences are trained as they are. A maker that returns null could not make them and has asked for a
    /// pause (reward training, whose scorer failed): the run stops at the last finished step, with a checkpoint.
    /// </summary>
    public Func<int, IReadOnlyList<List<int>>, List<TokenBatch>?>? Batches { get; init; }

    /// <summary>The evaluation score in place of the mean cross-entropy over the evaluation sequences (lower is
    /// better, unless <see cref="EvalHigherIsBetter"/>; on-policy distillation: the reverse KL to the teacher on
    /// continuations of the evaluation prompts). Null: it could not be measured, and a pause was asked for.</summary>
    public Func<double?>? Evaluation { get; init; }

    /// <summary><c>train --persona</c> (docs/persona-vectors.md, section 5): its micro-batches in every step, its
    /// offsets on the run's chat-shaped data, its measurement and gate. Null: none, and nothing of it runs.</summary>
    public PersonaTrainer? Persona { get; init; }

    /// <summary><c>train --validate</c> (docs/corpus-validation.md): a frozen corpus scored by class and file before the
    /// first step, every few steps and at the last. Null: none. It picks no weights; <c>--eval</c> does that.</summary>
    public ValidationRun? Validation { get; init; }

    private int[]? _orderCache;
    private int _orderEpoch = -1;

    /// <summary>The next <paramref name="count"/> sequence indices, advancing epoch and cursor.</summary>
    private List<int> Take(int count, ref int epoch, ref int cursor)
    {
        if (_stream is not null) return TakeStream(count, ref epoch, ref cursor);
        var picked = new List<int>(count);
        while (picked.Count < count)
        {
            if (_orderEpoch != epoch)
            {
                _orderCache = Order(epoch);
                _orderEpoch = epoch;
            }
            if (cursor >= _orderCache!.Length)
            {
                epoch++;
                cursor = 0;
                continue;
            }
            picked.Add(_orderCache[cursor++]);
        }
        return picked;
    }

    // ── a stream of sequences (the stream constructor only) ─────────────

    /// <summary><see cref="Take"/> for a stream: epoch 0 is the positions in arrival order, until the cursor reaches
    /// the total (known by then: <see cref="WaitForStream"/> waited for the positions or the total); every later epoch
    /// is <see cref="EpochOrder"/> over the total, one group.</summary>
    private List<int> TakeStream(int count, ref int epoch, ref int cursor)
    {
        var picked = new List<int>(count);
        while (picked.Count < count)
        {
            long? total = _stream!.Total;
            if (epoch == 0)
            {
                if (total is { } t && cursor >= t)
                {
                    epoch++;
                    cursor = 0;
                    continue;
                }
                picked.Add(cursor++);
                continue;
            }
            if (_orderEpoch != epoch)
            {
                _orderCache = EpochOrder((int)total!.Value, O.Seed, epoch, null);
                _orderEpoch = epoch;
            }
            if (cursor >= _orderCache!.Length)
            {
                epoch++;
                cursor = 0;
                continue;
            }
            picked.Add(_orderCache[cursor++]);
        }
        return picked;
    }

    /// <summary>Waits until the stream holds every position the next step reads (or its total is known, so the epoch
    /// can wrap). False, with a pause asked for, when the stream stopped first or has no sequence at all; false when a
    /// pause was asked for while waiting. Nothing of the state moves.</summary>
    private bool WaitForStream(PauseControl pause)
    {
        var stream = _stream!;
        long end = State.Epoch > 0 ? 0 : (long)State.Cursor + (long)O.Batch * O.Accumulate;
        while (true)
        {
            if (stream.WaitFor(end, TimeSpan.FromMilliseconds(250)))
            {
                if (stream.Total == 0)
                {
                    pause.Request("there is nothing to train on: the data gave no training sequence");
                    return false;
                }
                return true;
            }
            if (stream.Stopped is { } why)
            {
                pause.Request(why);
                return false;
            }
            if (pause.Requested)
            {
                return false;
            }
        }
    }

    public static TokenBatch BatchOf(IReadOnlyList<TrainSequence> sequences, IEnumerable<int> indices, int seqLen)
    {
        var seqs = indices.Select(i => sequences[i]).ToList();
        int seq = Math.Min(seqLen, seqs.Max(s => s.Tokens.Length - 1));
        seq = Math.Max(1, seq);
        var ids = new int[seqs.Count * seq];
        var targets = new int[seqs.Count * seq];
        Array.Fill(targets, -1);
        for (int b = 0; b < seqs.Count; b++)
        {
            var s = seqs[b];
            int n = Math.Min(seq, s.Tokens.Length - 1);
            for (int t = 0; t < n; t++)
            {
                ids[b * seq + t] = s.Tokens[t];
                if (s.Learn[t + 1])
                {
                    targets[b * seq + t] = s.Tokens[t + 1];
                }
            }
            // Padding after the end: causal, so it changes nothing before it, and learns nothing.
            for (int t = n; t < seq; t++)
            {
                ids[b * seq + t] = s.Tokens[^1];
            }
        }
        return new TokenBatch { Ids = ids, Targets = targets, Batch = seqs.Count, Seq = seq, Chat = seqs.All(s => s.Chat) };
    }

    // ── the loop ─────────────────────────────────────────────────────────

    /// <summary>What the optimiser holds for a run beside the weights' own state, made once and released when the run
    /// returns: Sven's Jacobian rows, SOAP-Muon's split and scratch, Rowan's split and state.</summary>
    internal sealed class StepParts : IDisposable
    {
        public SvenRows? Sven { get; init; }
        public SoapMuon? Soap { get; init; }
        public Rowan? Rowan { get; init; }
        /// <summary>The 8-bit state's code maps (<c>--optimizer-state</c> other than f32), else null.</summary>
        public Tensor? Maps { get; init; }
        /// <summary>Native NVFP4: the step's code counts (changed, saturated), else null.</summary>
        public Tensor? Nvfp4Stats { get; init; }

        public void Dispose()
        {
            Nvfp4Stats?.Dispose();
            Maps?.Dispose();
            Rowan?.Dispose();
            Soap?.Dispose();
            Sven?.Dispose();
        }
    }

    /// <summary>Makes the run's <see cref="StepParts"/> and logs the optimiser's line.</summary>
    internal StepParts MakeParts(List<Parameter> trainable)
    {
        // Sven's Jacobian rows: one gradient-sized tensor a trained weight for each condition (micro-batch).
        var sven = O.Optimizer == Optimizer.Sven ? new SvenRows(_b, trainable, O.Accumulate) : null;
        // SOAP-Muon's split of the trained weights and its scratch.
        var soap = O.Optimizer == Optimizer.SoapMuon ? new SoapMuon(_b, trainable, O) : null;
        if (soap is not null)
        {
            var (kMin, kMax) = soap.SideRange;
            _log("optimiser", new { optimizer = "soap-muon", matrices = soap.Matrices, adamw = soap.AdamWWeights, kMin, kMax, extraBytes = soap.ExtraBytes });
        }
        // Rowan's split and state (docs/rowan.md).
        // Streamed: the stream holds Rowan's state and steps it unit by unit (Trainer.Stream.cs).
        var rowan = O.Optimizer == Optimizer.Rowan && _model.Stream is null ? new Rowan(_b, trainable, O) : null;
        if (rowan is not null)
        {
            _log("optimiser", new { optimizer = "rowan", matrices = rowan.Matrices, adamw = rowan.AdamWWeights, trust = O.RowanTrust, unitGain = O.RowanUnitGain, state = O.OptimizerState.ToString().ToLowerInvariant(), stateBytes = rowan.StateBytes });
        }
        var maps = Maps();
        var nvfp4Stats = _model.Parameters.NativeSettings is not null ? _b.Zeros(1, 4) : null;
        if (_model.Parameters.NativeSettings is { } nativeSettings)
        {
            var natives = _model.Parameters.Native.ToList();
            _log("nvfp4", new
            {
                mode = "native", residual = nativeSettings.Residual.ToString().ToLowerInvariant(),
                rounding = nativeSettings.Rounding.ToString().ToLowerInvariant(),
                weights = natives.Count, trained = natives.Count(p => p.Trainable), units = natives.Sum(p => p.Native!.Units.Count),
                values = natives.Sum(p => p.Native!.Elements), bytes = natives.Sum(p => p.Native!.DeviceBytes),
            });
        }
        if (O.OptimizerState != StateFormat.F32 && O.Optimizer != Optimizer.Rowan)
        {
            // Rowan's own line above carries its state.
            _log("optimiser", new { optimizer = "adamw", state = O.OptimizerState.ToString().ToLowerInvariant() });
        }
        return new StepParts { Sven = sven, Soap = soap, Rowan = rowan, Maps = maps, Nvfp4Stats = nvfp4Stats };
    }

    public TrainState Run(PauseControl pause)
    {
        try { return RunSteps(pause); }
        finally
        {
            try { FinishCheckpoint(); }
            finally { if (_recycle is { } dir) Durable.DeleteDirectory(dir); }
        }
    }

    private TrainState RunSteps(PauseControl pause)
    {
        CheckObjective();   // --dpo, --reward (Trainer.Objective.cs)
        if (DataParallel is { LocalSteps: > 0 } && _model.Stream is not null)
        {
            // Each replica would keep (and stream) its own optimiser state, and the outer step a base of every weight.
            throw new NotSupportedException("streamed training is data-parallel in step mode only (--dp-sync step), not under local SGD (every:K)");
        }
        if (DataParallel is { LocalSteps: > 0 })
        {
            return RunLocalSgd(pause);   // --dp-sync every:K (Trainer.DataParallel.cs)
        }
        var session = Stopwatch.StartNew();
        double startSeconds = State.Seconds;
        var trainable = _model.Parameters.Trainable.ToList();
        var cluster = _model.Cluster;
        if (O.Optimizer == Optimizer.Sven && Batches is not null)
        {
            throw new NotSupportedException("--optimizer sven does not train on-policy distillation: its loss is a policy-gradient " +
                                            "surrogate, not the non-negative residual Sven solves for");
        }
        if (_stream is not null && Batches is not null)
        {
            throw new NotSupportedException("a stream of sequences is trained as it is, not through on-policy distillation");
        }
        var dp = DataParallel;
        if (dp is not null)
        {
            CheckDataParallel(dp);
        }
        if (Persona is not null)
        {
            if (O.Persona is null)
            {
                throw new ArgumentException("a persona run needs its options in the run's state (TrainOptions.Persona)");
            }
            if (PersonaTrainer.Refusal(O, _model, Batches is not null, _stream is not null, dp is not null) is { } refused)
            {
                throw new NotSupportedException($"--persona: {refused}");
            }
        }
        using var parts = MakeParts(trainable);
        _log("start", new
        {
            device = _b.Describe(),
            step = State.Step,
            steps = O.Steps,
            parameters = _model.Parameters.TotalElements,
            trained = _model.Parameters.TrainableElements,
            sequences = _train.Count,
            evalSequences = _eval.Count,
        });
        if (cluster is not null)
        {
            _log("cluster", new { nodes = cluster.Nodes, plan = cluster.Plan.Fingerprint, workers = cluster.Describe(), replicated = cluster.Replicated.Count });
        }
        dp?.Begin(_model, State);   // the replicas given the head's weights (and, with --dp-data local, their data positions)
        // The persona's base projections (taken at the weights the run starts from, or read back on a resume).
        Persona?.Begin(_model, State, _log);
        if (State.Step == 0 && _eval.Count > 0 && Measure() is { } e0)
        {
            if (double.IsFinite(e0)) State.InitialEval = e0;
            // --persona-gate: the base is the best so far only when it is itself inside every trait's band.
            bool gated = false;
            if (O.Persona is { Gate: true } && Persona is not null)
            {
                Persona.Measure(0, control: false);
                gated = !Persona.Inside;
            }
            if (gated)
            {
                _log("persona-gate", new { step = 0, eval = e0, note = "the base is not eligible as best: a trait is outside its accepted band" });
            }
            else
            {
                State.BestEval = e0;
                State.BestStep = 0;
            }
            _log("eval", new { step = 0, loss = e0 });
        }
        if (State.Step == 0 && Validation is { } v0)
        {
            ValidateAt(v0, 0);
        }

        while (State.Step < O.Steps)
        {
            if (pause.Requested)
            {
                break;
            }
            if (_stream is not null && !WaitForStream(pause)) break;
            var t0 = Stopwatch.GetTimestamp();
            int step = State.Step + 1;
            int epoch = State.Epoch;
            int cursor = State.Cursor;
            // The whole step's sequences first: the loss is the mean over all of their targets.
            var micro = new List<List<int>>();
            DataParallelStep? shares = null;
            List<TokenBatch> batches;
            int targets;
            if (dp is not null)
            {
                // Across replicas (Trainer.DataParallel.cs): the step's sequences split by capacity, this node's share
                // as its micro-batches, and the targets of the whole step.
                shares = dp.Allocate(step, Take(dp.SequencesTaken(O), ref epoch, ref cursor), _train, O);
                batches = shares.Own;
                targets = shares.Targets;
            }
            else
            {
                for (int m = 0; m < O.Accumulate; m++)
                {
                    micro.Add(Take(O.Batch, ref epoch, ref cursor));
                }
                var made = Batches is { } make ? make(step, micro) : micro.Select(ix => BatchOf(_train, ix, O.SeqLen)).ToList();
                if (made is null)
                {
                    pause.Request("the step's batches could not be made");   // the maker gave its own reason first
                    break;
                }
                batches = made;
                targets = batches.Sum(b => b.TargetCount);
            }
            if (targets == 0 && Persona is null)
            {
                State.Epoch = epoch;
                State.Cursor = cursor;
                State.Step = step;
                dp?.Commit(State);
                _log("skip", new { step, reason = "no learned tokens in this step's sequences" });
                continue;
            }
            double loss;
            double norm;
            double lr;
            if (O.Optimizer == Optimizer.Sven)
            {
                var sven = SvenStep(step, batches, trainable, parts.Sven!, pause);
                if (sven.Dropped)
                {
                    break;
                }
                if (sven.Skip is { } why)
                {
                    _log("skip", new { step, reason = why });
                    State.Epoch = epoch;
                    State.Cursor = cursor;
                    State.Step = step;
                    continue;
                }
                (loss, norm, lr) = (sven.Loss, sven.Norm, sven.Lr);
            }
            else if (_model.Stream is { } stream)
            {
                // Streamed (Trainer.Stream.cs): the same step through the tiered store; across replicas, each starts on
                // its share first, and the head's stream adds their gradients and steps.
                dp?.Compute(shares!, 1f / targets);
                var streamed = StreamStep(stream, step, batches, targets, pause, dp);
                if (streamed.Dropped)
                {
                    dp?.Abandon();
                    break;
                }
                if (streamed.Skip is { } why)
                {
                    _log("skip", new { step, reason = why });
                    State.Epoch = epoch;
                    State.Cursor = cursor;
                    State.Step = step;
                    dp?.Commit(State);
                    continue;
                }
                (loss, norm, lr) = (streamed.Loss, streamed.Norm, streamed.Lr);
                // The weights the step changed, to every replica.
                dp?.BroadcastStreamed();
            }
            else
            {
                // A persona step may have no data targets: its own passes carry it.
                float weight = targets > 0 ? 1f / targets : 0f;
                // Across replicas: each starts on its share of the step, with the same weight a target.
                dp?.Compute(shares!, weight);
                var grads = Gradients(step, batches, weight, pause);
                if (grads.Dropped)
                {
                    dp?.Abandon();
                    break;
                }
                loss = grads.Loss;
                if (dp is not null)
                {
                    // Their losses, and their gradients added into this node's, node by node.
                    loss += dp.Collect(_model);
                }
                var update = Update(step, loss, trainable, parts);
                if (update.Skip is { } why)
                {
                    _log("skip", new { step, reason = why });
                    State.Epoch = epoch;
                    State.Cursor = cursor;
                    State.Step = step;
                    dp?.Commit(State);
                    continue;
                }
                (norm, lr) = (update.Norm, update.Lr);
                // The new weights back to every replica.
                dp?.Broadcast(_model);
            }

            State.Step = step;
            State.Epoch = epoch;
            State.Cursor = cursor;
            if (dp is not null)
            {
                dp.Commit(State);
                _log("dp", dp.StepRecord(step));
            }
            State.TokensSeen += targets;
            State.LastLoss = loss;
            double seconds = Stopwatch.GetElapsedTime(t0).TotalSeconds;
            State.Seconds = startSeconds + session.Elapsed.TotalSeconds;
            double? eval = null;
            bool evalDue = _eval.Count > 0 && O.EvalEvery > 0 && (step % O.EvalEvery == 0 || step == O.Steps);
            if (Persona is not null)
            {
                // The chat micro-batches the holds' offsets went into, counted once the step is committed.
                Persona.LogStep(step, _lastDataLoss, batches.Count(b => b.Chat));
                // The held-out measurement: at its own interval and at every evaluation (the gate reads it).
                if (evalDue || Persona.MeasureDue(step, O.Steps))
                {
                    Persona.Measure(step);
                }
            }
            if (evalDue)
            {
                eval = Measure();
                // --persona-gate: only a checkpoint inside every trait's accepted band may become best/.
                bool gated = O.Persona is { Gate: true } && Persona is not null && !Persona.Inside;
                if (gated)
                {
                    _log("persona-gate", new { step, eval, note = "not eligible for best/: a trait is outside its accepted band" });
                }
                if (!gated && eval is not null && (State.BestEval is null || (EvalHigherIsBetter ? eval > State.BestEval : eval < State.BestEval)))
                {
                    State.BestEval = eval;
                    State.BestStep = step;
                    if (Validation is { GuardPromotion: true } guard) ValidateAt(guard, step);
                    SaveWeightsOnly(Path.Combine(_outDir, "best"));
                }
            }
            if (Validation is { } validation && validation.Due(step, O.Steps))
            {
                ValidateAt(validation, step);
            }
            if (_model.PolicyLogRatios is { Count: > 0 } ratios)
            {
                // On-policy: how far the sampler's log-probabilities were from the trainer's, token by token.
                _log("ratios", new { step, meanAbsLogRatio = ratios.SumAbs / ratios.Count, maxAbsLogRatio = ratios.MaxAbs, tokens = ratios.Count });
            }
            StepDone?.Invoke(step);   // --dpo, --reward: what the step measured
            var record = new StepRecord(step, loss, lr, norm, seconds, targets, eval);
            State.History.Add(record);
            if (State.History.Count > 10000)
            {
                State.History.RemoveRange(0, State.History.Count - 10000);
            }
            _log("step", record);
            if (_b is CudaBackend cuda && (step <= 3 || step % 10 == 0 || eval is not null || step == O.Steps))
            {
                // The most the tensors held at once so far (blocks kept for reuse aside).
                var (deviceUsed, cached) = cuda.DeviceMemory();
                _log("memory", new { step, peakMiB = cuda.PeakBytes >> 20, inUseMiB = cuda.AllocatedBytes >> 20, cachedMiB = cached >> 20,
                    deviceUsedMiB = deviceUsed >> 20 });
            }
            if (_model.Stream is { } streamedRun)
            {
                LogStream(streamedRun, step);
            }

            if (O.MaxMinutes > 0 && session.Elapsed.TotalMinutes >= O.MaxMinutes)
            {
                pause.Request($"the session's {O.MaxMinutes} minutes are up");
            }
            if (File.Exists(Path.Combine(_outDir, "PAUSE")))
            {
                pause.Request("PAUSE file");
            }
            bool due = (O.SaveEvery > 0 && step % O.SaveEvery == 0) ||
                       (O.SaveMinutes > 0 && (DateTime.UtcNow - _lastSave).TotalMinutes >= O.SaveMinutes);
            if (_pendingSave?.IsCompleted == true) FinishCheckpoint();
            if (due && !pause.Requested && step < O.Steps)
            {
                if (!QueueCheckpoint()) Save();
            }
        }

        State.Seconds = startSeconds + session.Elapsed.TotalSeconds;
        State.Finished = State.Step >= O.Steps;
        State.StoppedBecause = State.Finished ? "finished" : pause.Reason;
        if (QueueCheckpoint()) FinishCheckpoint();
        else Save();
        _log(State.Finished ? "finished" : "paused", new { step = State.Step, reason = State.StoppedBecause, checkpoint = LatestCheckpoint(_outDir) });
        return State;
    }

    // ── a step: the gradients, then the update ──────────────────────────

    /// <summary>
    /// The step's gradients: every weight's zeroed (every node's, across nodes), then each micro-batch forward and back
    /// with <paramref name="weight"/> a target, adding into them. A pause asked for (<paramref name="pause"/> non-null)
    /// with more than the grace left drops the partial step: its gradients are zeroed and nothing of it is applied.
    /// </summary>
    private (double Loss, bool Dropped) Gradients(int step, List<TokenBatch> batches, float weight, PauseControl? pause)
    {
        var cluster = _model.Cluster;
        _model.ResetPolicyLogRatios();
        _model.Parameters.ZeroGrads();
        cluster?.ZeroGrads();
        double loss = 0;
        bool dropped = false;
        for (int m = 0; m < batches.Count; m++)
        {
            var mt = Stopwatch.GetTimestamp();
            if (Persona?.DataHooks(batches[m]) is { } hooks)
            {
                // The holds' offsets (C) on a chat-shaped data micro-batch; never on plain text.
                loss += _model.StepWith(batches[m], hooks, weight, backward: true);
            }
            else
            {
                loss += _model.Step(batches[m], weight, backward: true);
            }
            if (pause is { Requested: true } && m + 1 < batches.Count)
            {
                double perMicro = Stopwatch.GetElapsedTime(mt).TotalSeconds;
                double remaining = perMicro * (batches.Count - m - 1);
                if (remaining > O.PauseGraceSeconds)
                {
                    dropped = true;
                    _log("pause", new { step, note = $"dropped a partial step ({m + 1} of {batches.Count} micro-batches); {remaining:F0} s were left" });
                    break;
                }
            }
        }
        if (dropped)
        {
            _model.Parameters.ZeroGrads();
            cluster?.ZeroGrads();
            return (0, true);
        }
        if (Persona is not null)
        {
            // The persona's micro-batches after the data's: their own normalisers, so the sum is L_data + L_persona.
            _lastDataLoss = loss;
            loss += Persona.Gradients(step);
        }
        return (loss, false);
    }

    /// <summary>The data's part of the last step's loss (the persona line reports the parts).</summary>
    private double _lastDataLoss;

    /// <summary>What <see cref="Update"/> did: skipped (and why), or applied with the gradient's norm and the rate.</summary>
    private readonly record struct UpdateOutcome(string? Skip, double Norm, double Lr);

    /// <summary>
    /// The update from the gradients in place: <c>--train-rows</c>' mask, the norm (across nodes: replicated weights'
    /// gradients summed first, and the norm over every node's), the clip, and the optimiser's step (AdamW, SOAP-Muon,
    /// Rowan or SGD; Sven has its own, <see cref="SvenStep"/>). A non-finite loss or norm applies nothing.
    /// </summary>
    private UpdateOutcome Update(int step, double loss, List<Parameter> trainable, StepParts parts)
    {
        var cluster = _model.Cluster;
        // --train-rows: unlisted rows' gradients zeroed before the norm and the step (Trainer.Rows.cs).
        RowMask?.MaskGradients();

        // Clip, step. Across nodes: replicated weights' gradients summed first, and the
        // norm over every node's gradients (a replicated weight counted once).
        cluster?.ReduceReplicated();
        // A native NVFP4 weight's gradient is its units' (those a backward reached), not one tensor.
        var gradients = trainable.SelectMany(p =>
            p.Native is { } held ? held.Units.Where(u => u.Grad is not null).Select(u => u.Grad!) : [p.Grad!]).ToList();
        double squares = gradients.Sum(g => _b.SumSquares(g));
        double norm = Math.Sqrt(cluster is null ? squares : squares + cluster.SumSquares());
        if (!double.IsFinite(norm) || !double.IsFinite(loss))
        {
            _model.Parameters.ZeroGrads();
            cluster?.ZeroGrads();
            return new UpdateOutcome($"non-finite loss or gradient (loss {loss}, |g| {norm}); the step is not applied", norm, 0);
        }
        bool clip = false;
        float clipScale = 1f;
        if (O.ClipNorm > 0 && norm > O.ClipNorm)
        {
            float s = (float)(O.ClipNorm / norm);
            (clip, clipScale) = (true, s);
            foreach (var g in gradients)
            {
                _b.Axpby(0f, g, s, g);
            }
        }
        double lr = LearningRateAt(step);
        float bias1 = (float)(1 - Math.Pow(O.Beta1, step));
        float bias2 = (float)(1 - Math.Pow(O.Beta2, step));
        if (parts.Soap is { } soap)
        {
            // AdamW on the weights that are not matrices; SOAP-Muon on the rest (docs/training.md, "SOAP-Muon").
            if (soap.Step(O, State, lr, bias1, bias2) is { Refreshed: true } refresh)
            {
                _log("soap", new { step, matrices = soap.Matrices, adamw = soap.AdamWWeights, seconds = refresh.RefreshSeconds });
            }
        }
        else if (parts.Rowan is { } rowan)
        {
            // AdamW on the weights that are not matrices; Rowan on the rest (docs/rowan.md).
            rowan.Step(O, step, lr, bias1, bias2, parts.Maps, RowMask);
            // --rowan-diag: how concentrated each matrix weight's gradients are within rows, the evidence for or
            // against the factored column moment (docs/rowan.md, "Within-row outliers"). Read-only, after the step.
            if (O.RowanDiag && step % Math.Max(1, O.RowanDiagEvery) == 0)
            {
                _log("rowan-diag", new { step, weights = rowan.Diagnose() });
            }
        }
        else if (O.Optimizer == Optimizer.Sgd)
        {
            // Plain SGD (docs/training.md, "Data-parallel"): decoupled decay, then θ ← θ − lr·g.
            foreach (var p in trainable)
            {
                if (O.WeightDecay > 0)
                {
                    _b.Axpby(0f, p.Updated, (float)(1 - lr * O.WeightDecay), p.Updated);
                }
                _b.Axpby((float)-lr, p.Grad!, 1f, p.Updated);
                p.Round(_b);
            }
        }
        else
        {
            int unitsStepped = 0;
            foreach (var p in trainable)
            {
                if (p.Native is { } native)
                {
                    // Native NVFP4: each unit a backward reached decoded, stepped and rounded into its codes.
                    var hyper = new Nvfp4Step.Hyper((float)lr, (float)O.Beta1, (float)O.Beta2, (float)O.Epsilon, (float)O.WeightDecay, bias1, bias2);
                    foreach (var unit in native.Units.Where(u => u.Grad is not null))
                    {
                        Nvfp4Step.AdamW(_b, unit, native.Id, _model.Parameters.NativeSettings!, O.OptimizerState, parts.Maps, hyper, O.Seed, step,
                            parts.Nvfp4Stats!);
                        unit.ReleaseGrad();     // nothing reads it again: free it now, not at the next step
                        unitsStepped++;
                    }
                    continue;
                }
                if (p.MomentFormat != StateFormat.F32)
                {
                    _b.AdamWCompact(p.Updated, p.Grad!, p.M!, p.V!, p.MomentFormat, parts.Maps!, (float)lr, (float)O.Beta1, (float)O.Beta2,
                        (float)O.Epsilon, DecayFor(p, lr), bias1, bias2);
                    p.Round(_b);
                    continue;
                }
                // NVFP4-aware: the gradient against the rounded weight moves the master (straight through),
                // and the forward pass gets the master rounded again.
                _b.AdamW(p.Updated, p.Grad!, p.M!, p.V!, (float)lr, (float)O.Beta1, (float)O.Beta2, (float)O.Epsilon,
                    DecayFor(p, lr), bias1, bias2);   // --train-rows: decay on the listed rows only (Trainer.Rows.cs)
                p.Round(_b);
            }
            if (parts.Nvfp4Stats is { } stats)
            {
                var (changed, saturated) = PackedBytes.Counts(stats);
                _log("nvfp4-step", new { step, unitsStepped, codesChanged = changed, saturated });
                _b.Fill(stats, 0f);
            }
        }
        // Every worker the same step with the same numbers.
        cluster?.Apply(clip, clipScale, (float)lr, (float)O.Beta1, (float)O.Beta2, (float)O.Epsilon, (float)O.WeightDecay, bias1, bias2,
            O.Seed, step);
        _b.Synchronize();
        return new UpdateOutcome(null, norm, lr);
    }

    /// <summary>What one optimiser step of a replica did (<see cref="ReplicaStep"/>).</summary>
    internal readonly record struct ReplicaOutcome(double Loss, int Targets, double Norm, double Lr, string? Skip);

    /// <summary>
    /// One whole optimiser step on these batches, as <see cref="Run"/> takes it but with no pause and no data of its
    /// own: a data-parallel replica's local step (<c>--dp-sync every:K</c>), the loss the mean over its own targets.
    /// <see cref="TrainState.Step"/> is not moved (the caller numbers the steps).
    /// </summary>
    internal ReplicaOutcome ReplicaStep(int step, List<TokenBatch> batches, StepParts parts)
    {
        var trainable = _model.Parameters.Trainable.ToList();
        int targets = batches.Sum(b => b.TargetCount);
        if (targets == 0)
        {
            return new ReplicaOutcome(0, 0, 0, LearningRateAt(step), "no learned tokens in this replica's share of the step");
        }
        if (O.Optimizer == Optimizer.Sven)
        {
            var sven = SvenStep(step, batches, trainable, parts.Sven!, new PauseControl());
            return new ReplicaOutcome(sven.Loss, targets, sven.Norm, sven.Lr, sven.Skip);
        }
        var grads = Gradients(step, batches, 1f / targets, pause: null);
        var update = Update(step, grads.Loss, trainable, parts);
        return new ReplicaOutcome(grads.Loss, targets, update.Norm, update.Lr, update.Skip);
    }

    // ── Sven ─────────────────────────────────────────────────────────────

    /// <summary>The Jacobian rows Sven holds: for each condition (at most --accumulate a step) a gradient-sized tensor
    /// for every trained weight, in the order of the trained weights given.</summary>
    internal sealed class SvenRows : IDisposable
    {
        public SvenRows(IBackend b, IReadOnlyList<Parameter> trainable, int conditions)
        {
            Rows = new Tensor[conditions][];
            for (int a = 0; a < conditions; a++)
            {
                Rows[a] = trainable.Select(p => b.Zeros(p.Grad!.Rows, p.Grad.Cols)).ToArray();
            }
        }

        /// <summary>[condition][trained weight].</summary>
        public Tensor[][] Rows { get; }

        public void Dispose()
        {
            foreach (var row in Rows)
            {
                foreach (var t in row)
                {
                    t.Dispose();
                }
            }
        }
    }

    /// <summary>What a Sven step did: dropped by a pause, skipped (and why), or applied with the step's loss (the mean
    /// over every learned token, as under AdamW), the update's norm before the learning rate, and the learning rate.</summary>
    private readonly record struct SvenOutcome(bool Dropped, string? Skip, double Loss, double Norm, double Lr);

    /// <summary>
    /// One Sven step (docs/training.md, "Sven"; <see cref="Sven"/> for the formulas). Each micro-batch with learned
    /// tokens is a condition α: its mean cross-entropy ℓ_α (the micro-batching of the paper's Eq. 52), its residual
    /// R_α = ℓ_α^(κ/2) and its Jacobian row (κ/2)·ℓ_α^(κ/2−1)·∇ℓ_α (Eq. 8), held whole. Then the Gram matrix
    /// G = M Mᵀ in double, w on the host, and δθ = −η Σ_α w_α·row_α (Appendix E). Optional decoupled weight decay
    /// first, as AdamW's (the paper has none). No clipping.
    /// </summary>
    private SvenOutcome SvenStep(int step, List<TokenBatch> batches, List<Parameter> trainable, SvenRows held, PauseControl pause)
    {
        _model.ResetPolicyLogRatios();
        var residuals = new List<double>(batches.Count);
        double lossTokens = 0;
        int targets = 0;
        for (int m = 0; m < batches.Count; m++)
        {
            int count = batches[m].TargetCount;
            if (count == 0)
            {
                continue;       // learns nothing: not a condition
            }
            var mt = Stopwatch.GetTimestamp();
            _model.Parameters.ZeroGrads();
            // Σ (1/count)·loss over the micro-batch's targets: its mean, with ∇(mean) left in each p.Grad.
            double loss = _model.Step(batches[m], 1f / count, backward: true);
            var (residual, scale) = Sven.Condition(loss, O.SvenKappa);
            var rows = held.Rows[residuals.Count];
            for (int i = 0; i < trainable.Count; i++)
            {
                _b.Copy(trainable[i].Grad!, rows[i]);
                if (scale != 1)
                {
                    _b.Axpby(0f, rows[i], (float)scale, rows[i]);
                }
            }
            residuals.Add(residual);
            lossTokens += loss * count;
            targets += count;
            if (pause.Requested && m + 1 < batches.Count)
            {
                double perMicro = Stopwatch.GetElapsedTime(mt).TotalSeconds;
                double remaining = perMicro * (batches.Count - m - 1);
                if (remaining > O.PauseGraceSeconds)
                {
                    _log("pause", new { step, note = $"dropped a partial step ({m + 1} of {batches.Count} micro-batches); {remaining:F0} s were left" });
                    _model.Parameters.ZeroGrads();
                    return new SvenOutcome(true, null, 0, 0, 0);
                }
            }
        }
        double stepLoss = lossTokens / targets;
        int n = residuals.Count;
        if (!double.IsFinite(stepLoss))
        {
            _model.Parameters.ZeroGrads();
            return new SvenOutcome(false, $"non-finite loss ({stepLoss}); the step is not applied", 0, 0, 0);
        }

        // G[a,b] = Σ over trained weights of row_a · row_b: the product into the weight's gradient (free now, and of its
        // shape), then its sum in double.
        var gram = new double[n, n];
        for (int i = 0; i < trainable.Count; i++)
        {
            var scratch = trainable[i].Grad!;
            for (int a = 0; a < n; a++)
            {
                gram[a, a] += _b.SumSquares(held.Rows[a][i]);
                for (int c = a + 1; c < n; c++)
                {
                    _b.Mul(held.Rows[a][i], held.Rows[c][i], scratch, accumulate: false);
                    gram[a, c] += _b.Sum(scratch);
                }
            }
        }
        for (int a = 0; a < n; a++)
        {
            for (int c = a + 1; c < n; c++)
            {
                gram[c, a] = gram[a, c];
            }
        }
        _model.Parameters.ZeroGrads();
        var solution = Sven.Solve(gram, residuals, O.SvenRank, O.SvenRtol);
        if (solution.Weights is not { } w)
        {
            return new SvenOutcome(false, $"Sven: {solution.Failure} (loss {stepLoss}, {n} conditions); the step is not applied", 0, 0, 0);
        }

        double lr = LearningRateAt(step);
        foreach (var (p, i) in trainable.Select((p, i) => (p, i)))
        {
            if (O.WeightDecay > 0)
            {
                _b.Axpby(0f, p.Updated, (float)(1 - lr * O.WeightDecay), p.Updated);
            }
            for (int a = 0; a < n; a++)
            {
                // NVFP4-aware: the master moves (straight through) and is rounded again below.
                _b.Axpby((float)(-lr * w[a]), held.Rows[a][i], 1f, p.Updated);
            }
            p.Round(_b);
        }
        _b.Synchronize();
        _log("sven", new
        {
            step,
            conditions = n,
            rank = solution.Rank,
            sigma1 = solution.Sigma1,
            sigmaMinKept = solution.SigmaMin,
            updateNorm = solution.UpdateNorm,
        });
        return new SvenOutcome(false, null, stepLoss, solution.UpdateNorm, lr);
    }

    /// <summary>Mean loss over the evaluation sequences, no gradients.</summary>
    public double Evaluate()
    {
        if (_eval.Count == 0)
        {
            return double.NaN;
        }
        if (Evaluation is { } score)
        {
            return score() ?? double.NaN;
        }
        double loss = 0;
        int counted = 0;
        for (int i = 0; i < _eval.Count; i += O.Batch)
        {
            var ix = Enumerable.Range(i, Math.Min(O.Batch, _eval.Count - i));
            var batch = BatchOf(_eval, ix, O.SeqLen);
            loss += _model.Step(batch, 1f, backward: false);
            counted += batch.TargetCount;
        }
        return counted == 0 ? double.NaN : loss / counted;
    }

    // ── checkpoints ──────────────────────────────────────────────────────

    public static string? LatestCheckpoint(string outDir)
    {
        string latest = Path.Combine(outDir, LatestFile);
        if (!File.Exists(latest))
        {
            return null;
        }
        var node = JsonDocument.Parse(File.ReadAllText(latest)).RootElement;
        string dir = Path.Combine(outDir, node.GetProperty("checkpoint").GetString()!);
        return Directory.Exists(dir) ? dir : null;
    }

    /// <summary>Writes a full checkpoint (weights, moments, state) for the current step, atomically:
    /// into a <c>.partial</c> directory, renamed when complete, then pointed at by latest.json.</summary>
    public string Save()
    {
        FinishCheckpoint();
        if (_model.Stream is { } stream)
        {
            return SaveStreamed(stream);
        }
        string name = $"step-{State.Step:D7}";
        string root = Path.Combine(_outDir, CheckpointDir);
        Directory.CreateDirectory(root);
        string final = Path.Combine(root, name);
        string partial = final + ".partial";
        if (Directory.Exists(partial))
        {
            Durable.DeleteDirectory(partial);
        }
        Directory.CreateDirectory(partial);
        var sw = Stopwatch.StartNew();
        var trainable = _model.Parameters.Trainable.ToList();
        var cluster = _model.Cluster;
        // Across nodes: every weight and moment whole (assembled from the nodes' slices), the
        // same files as one node writes, and the shard plan beside them.
        TensorFileWriter.Write(Path.Combine(partial, WeightsFile),
            cluster is not null ? cluster.Entries("master", "") : WeightEntries(trainable),
            WeightsMetadata());
        // Sven and SGD keep nothing between steps but the weights: no optimizer file.
        if (O.Optimizer == Optimizer.AdamW && cluster is not null)
        {
            TensorFileWriter.Write(Path.Combine(partial, OptimizerFile),
                cluster.StateEntries(),
                AdamWMetadata());
        }
        else if (O.Optimizer == Optimizer.AdamW)
        {
            // Native NVFP4 units and compact moments as their packed bytes (Trainer.Nvfp4.cs); f32 as before.
            TensorFileWriter.Write(Path.Combine(partial, OptimizerFile), AdamWEntries(trainable), AdamWMetadata());
        }
        else if (OptimizerEntries(O.Optimizer, trainable) is { } optimizer)
        {
            TensorFileWriter.Write(Path.Combine(partial, OptimizerFile), optimizer.Entries, optimizer.Metadata);
        }
        if (cluster is not null)
        {
            File.WriteAllText(Path.Combine(partial, ShardPlanFile), cluster.Plan.ToJson());
        }
        // Local SGD across replicas: the outer optimiser's state and each worker's own (Trainer.DataParallel.cs).
        DataParallel?.SaveState(partial);
        File.WriteAllText(Path.Combine(partial, StateFile), JsonSerializer.Serialize(State, Json));
        if (Directory.Exists(final))
        {
            Durable.DeleteDirectory(final);
        }
        Durable.MoveDirectory(partial, final);
        string latestTmp = Path.Combine(_outDir, LatestFile + ".tmp");
        File.WriteAllText(latestTmp, JsonSerializer.Serialize(new { checkpoint = Path.Combine(CheckpointDir, name), step = State.Step }, Json));
        Durable.MoveFile(latestTmp, Path.Combine(_outDir, LatestFile));
        _lastSave = DateTime.UtcNow;
        Prune(root, name);
        _log("checkpoint", new { step = State.Step, path = final, seconds = sw.Elapsed.TotalSeconds });
        return final;
    }

    /// <summary>
    /// The optimizer file of one node's trained weights and its metadata; null when the optimiser keeps nothing between
    /// steps (Sven, SGD). AdamW: both moments. SOAP-Muon: both moments of every trained weight, and GG and Q (once
    /// made) of each matrix weight. Rowan: the one moment of every trained weight, the second of the AdamW-stepped ones,
    /// and r and h of each matrix weight (docs/rowan.md); a packed moment is saved as its packed bytes under the same
    /// <see cref="StateFormatKey"/> AdamW's file uses.
    /// </summary>
    internal static (List<TensorFileWriter.Entry> Entries, Dictionary<string, string> Metadata, string Format)? OptimizerEntries(
        Optimizer optimizer, List<Parameter> trainable)
    {
        static TensorFileWriter.Entry Of(string key, Tensor t) => new(key, new long[] { t.Rows, t.Cols }, t.ToArray);
        return optimizer switch
        {
            Optimizer.AdamW => (trainable.SelectMany(p => new[]
            {
                new TensorFileWriter.Entry("m:" + p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => p.M!.ToArray()),
                new TensorFileWriter.Entry("v:" + p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => p.V!.ToArray()),
            }).ToList(), new Dictionary<string, string> { ["format"] = "amql-train-adamw-v1" }, "amql-train-adamw-v1"),
            Optimizer.SoapMuon => (trainable.SelectMany(p => new[] { Of("m:" + p.Key, p.M!), Of("v:" + p.Key, p.V!) }
                .Concat(p.Gram is { } gg ? [Of("gg:" + p.Key, gg)] : [])
                .Concat(p.Basis is { } q ? [Of("q:" + p.Key, q)] : [])).ToList(),
                new Dictionary<string, string> { ["format"] = SoapMuon.Format }, SoapMuon.Format),
            Optimizer.Rowan => RowanEntries(trainable),
            _ => null,
        };
    }

    private static (List<TensorFileWriter.Entry> Entries, Dictionary<string, string> Metadata, string Format) RowanEntries(
        List<Parameter> trainable)
    {
        var entries = new List<TensorFileWriter.Entry>();
        StateFormat packed = trainable.FirstOrDefault(p => p.MomentFormat != StateFormat.F32)?.MomentFormat ?? StateFormat.F32;
        foreach (var p in trainable)
        {
            if (p.MomentFormat != StateFormat.F32)
            {
                // As AdamW's compact entries: the packed bytes as U8, the format in the file's metadata.
                long bytes = 4 * Nvfp4Codec.PackedFloats(p.MomentFormat, p.Elements);
                entries.Add(TensorFileWriter.Entry.U8("m:" + p.Key, bytes, () => PackedBytes.Download(p.M!, bytes)));
                if (p.V is { })
                {
                    entries.Add(TensorFileWriter.Entry.U8("v:" + p.Key, bytes, () => PackedBytes.Download(p.V!, bytes)));
                }
            }
            else
            {
                entries.Add(new TensorFileWriter.Entry("m:" + p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => p.M!.ToArray()));
                if (p.V is { } v)
                {
                    entries.Add(new TensorFileWriter.Entry("v:" + p.Key, new long[] { p.Value.Rows, p.Value.Cols }, () => v.ToArray()));
                }
            }
            if (p.RowV is { } rv)
            {
                entries.Add(new TensorFileWriter.Entry("rv:" + p.Key, new long[] { rv.Rows, rv.Cols }, rv.ToArray));
            }
            if (p.RowW is { } wn)
            {
                entries.Add(new TensorFileWriter.Entry("wn:" + p.Key, new long[] { wn.Rows, wn.Cols }, wn.ToArray));
            }
        }
        var meta = new Dictionary<string, string> { ["format"] = Rowan.Format };
        if (packed != StateFormat.F32)
        {
            meta[StateFormatKey] = packed.ToString();
        }
        return (entries, meta, Rowan.Format);
    }

    private void Prune(string root, string keep)
    {
        var all = Directory.GetDirectories(root, "step-*")
            .Where(d => !d.EndsWith(".partial", StringComparison.Ordinal))
            .OrderBy(d => d, StringComparer.Ordinal).ToList();
        int excess = all.Count - Math.Max(1, O.Keep);
        foreach (var dir in all.Take(Math.Max(0, excess)))
        {
            if (!dir.EndsWith(keep, StringComparison.Ordinal))
            {
                if (_recycle is not null && _writtenHere.Remove(dir)) RecycleCheckpoint(dir);
                Durable.DeleteDirectory(dir);
            }
        }
    }

    private void SaveWeightsOnly(string dir)
    {
        string partial = dir + ".partial";
        if (Directory.Exists(partial))
        {
            Durable.DeleteDirectory(partial);
        }
        Directory.CreateDirectory(partial);
        TensorFileWriter.Write(Path.Combine(partial, WeightsFile),
            _model.Cluster is { } cluster ? cluster.Entries("master", "") :
            _model.Stream is { } stream ? stream.WeightEntries() :
            WeightEntries(_model.Parameters.Trainable.ToList()),
            WeightsMetadata());
        if (_model.Cluster is { } run)
        {
            File.WriteAllText(Path.Combine(partial, ShardPlanFile), run.Plan.ToJson());
        }
        File.WriteAllText(Path.Combine(partial, StateFile), JsonSerializer.Serialize(State, Json));
        if (Directory.Exists(dir))
        {
            Durable.DeleteDirectory(dir);
        }
        Durable.MoveDirectory(partial, dir);
    }

    /// <summary>A checkpoint's weights file metadata. With NVFP4-aware training the file holds the masters, and
    /// <see cref="Nvfp4AwareKey"/> says so: a patch made from it rounds each NVFP4 weight to the container's codes,
    /// as the forward pass did.</summary>
    private Dictionary<string, string> WeightsMetadata()
    {
        var meta = new Dictionary<string, string> { ["format"] = "amql-train-weights-v1", ["model"] = State.Model ?? "" };
        if (_model.Cluster?.Nvfp4Counts().Weights > 0 || _model.Parameters.Nvfp4.Any())
        {
            meta[Nvfp4AwareKey] = "true";
        }
        if (_model.Parameters.NativeSettings is not null)
        {
            meta[Nvfp4NativeKey] = "true";
        }
        return meta;
    }

    public const string Nvfp4AwareKey = "nvfp4_aware";

    public static TrainState ReadState(string checkpointDir) =>
        JsonSerializer.Deserialize<TrainState>(File.ReadAllText(Path.Combine(checkpointDir, StateFile)), Json)
        ?? throw new InvalidDataException($"{checkpointDir}: unreadable state");

    /// <summary>Loads a checkpoint's weights (and moments, when it has them) into the model.</summary>
    public static void Restore(TrainableModel model, string checkpointDir, bool moments)
    {
        if (model.Stream is { } stream)
        {
            // Streamed: the checkpoint names where each part is in the store; nothing is read until it is needed.
            if (!IsStreamed(checkpointDir))
            {
                throw new InvalidDataException($"{checkpointDir} was written by resident training; it resumes without --stream");
            }
            // The run directory: <out>/checkpoints/<name>, whatever separators the path ends with.
            string checkpoint = Path.GetFullPath(checkpointDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            string outDir = Path.GetDirectoryName(Path.GetDirectoryName(checkpoint)!)!;
            checkpointDir = checkpoint;
            stream.Restore(checkpointDir, ReadState(checkpointDir).Step, KeptCheckpoints(outDir));
            return;
        }
        if (IsStreamed(checkpointDir))
        {
            throw new InvalidDataException($"{checkpointDir} was written by streamed training; it resumes with --stream");
        }
        string planFile = Path.Combine(checkpointDir, ShardPlanFile);
        if (model.Cluster is { } cluster)
        {
            // Across nodes: the same plan only (each node is given its part of every weight).
            if (!File.Exists(planFile))
            {
                throw new InvalidDataException($"{checkpointDir} was written by single-node training; it resumes on one node only");
            }
            var saved = Inference.Distributed.ShardPlan.FromJson(File.ReadAllText(planFile));
            if (saved.Fingerprint != cluster.Plan.Fingerprint)
            {
                static string Of(Inference.Distributed.ShardPlan p) =>
                    $"{p.Nodes} nodes, capacities {string.Join(", ", p.Capacities.Select(TrainCluster.Gb))}";
                throw new InvalidDataException($"{checkpointDir} was written under shard plan {saved.Fingerprint} ({Of(saved)}); " +
                                               $"these nodes plan {cluster.Plan.Fingerprint} ({Of(cluster.Plan)}). A resume needs the same " +
                                               "number of nodes; without --tp-capacity it plans on the checkpoint's capacities.");
            }
            using var weightFile = SafetensorsFile.Open(Path.Combine(checkpointDir, WeightsFile));
            string optPath = Path.Combine(checkpointDir, OptimizerFile);
            using var optFile = moments && File.Exists(optPath) ? SafetensorsFile.Open(optPath) : null;
            if (optFile is not null)
            {
                model.Parameters.AllocateMoments(StateFormatOf(optFile));   // the workers allocated theirs when they joined
            }
            cluster.Restore(
                key => weightFile.Tensors.TryGetValue(key, out var info) ? weightFile.DecodeF32(info)
                    : throw new InvalidDataException($"the checkpoint has no '{key}': it was trained with other weights selected"),
                optFile is null ? null : key => optFile.DecodeF32(optFile.Tensors[key]),
                optFile is null ? null : key => optFile.ReadBytes(optFile.Tensors.TryGetValue(key, out var info) ? info
                    : throw new InvalidDataException($"the checkpoint has no '{key}': it was saved on other nodes")));
            return;
        }
        if (File.Exists(planFile))
        {
            throw new InvalidDataException($"{checkpointDir} was written by tensor-parallel training; it resumes on the same nodes (--tp) only");
        }
        var b = model.Backend;
        string opt = Path.Combine(checkpointDir, OptimizerFile);
        using (var weights = SafetensorsFile.Open(Path.Combine(checkpointDir, WeightsFile)))
        {
            bool savedNative = weights.Metadata?.TryGetValue(Nvfp4NativeKey, out var n) == true && n == "true";
            if (savedNative != (model.Parameters.NativeSettings is not null))
            {
                throw new InvalidDataException(savedNative
                    ? $"{checkpointDir} holds NVFP4 weights as codes (--nvfp4 native); it resumes as a native run only"
                    : $"{checkpointDir} holds f32 weights; it does not resume as a native NVFP4 run");
            }
            using var optNative = savedNative && moments && File.Exists(opt) ? SafetensorsFile.Open(opt) : null;
            foreach (var p in model.Parameters.Trainable)
            {
                if (!weights.Tensors.TryGetValue(p.Key, out var info))
                {
                    throw new InvalidDataException($"the checkpoint has no '{p.Key}': it was trained with other weights selected");
                }
                if (p.Native is not null)
                {
                    RestoreNative(model, p, weights, optNative);
                    continue;
                }
                b.Upload(p.Updated, weights.DecodeF32(info));
                p.Round(b);
            }
        }
        if (!moments || !File.Exists(opt))
        {
            return;
        }
        RestoreOptimizer(model, opt);
    }

    /// <summary>One node's optimizer file (<see cref="OptimizerEntries"/>) into its trained weights' state.</summary>
    internal static void RestoreOptimizer(TrainableModel model, string opt)
    {
        var b = model.Backend;
        using var file = SafetensorsFile.Open(opt);
        // Rowan: one moment a weight, a second only for the AdamW-stepped ones, r and h of each matrix weight.
        if (file.Metadata is { } meta && meta.TryGetValue("format", out var format) && format == Rowan.Format)
        {
            // A compact state keeps the format it was saved with (StateFormatKey, as AdamW's file): the run's
            // --optimizer-state shaped a fresh run's allocation only.
            var savedFormat = StateFormatOf(file);
            foreach (var p in model.Parameters.Trainable)
            {
                bool packed = savedFormat != StateFormat.F32 && p.Elements >= ParameterSet.CompactMinimum && !p.FullMoments;
                if (packed)
                {
                    p.MomentFormat = savedFormat;
                    p.M ??= b.Zeros(1, checked((int)Nvfp4Codec.PackedFloats(savedFormat, p.Elements)));
                    PackedBytes.Upload(p.M, file.ReadBytes(file.Tensors["m:" + p.Key]));
                }
                else
                {
                    p.M ??= b.Zeros(p.Value.Rows, p.Value.Cols);
                    b.Upload(p.M, file.DecodeF32(file.Tensors["m:" + p.Key]));
                }
                if (file.Tensors.TryGetValue("v:" + p.Key, out var vi))
                {
                    if (packed)
                    {
                        p.V ??= b.Zeros(1, checked((int)Nvfp4Codec.PackedFloats(savedFormat, p.Elements)));
                        PackedBytes.Upload(p.V, file.ReadBytes(vi));
                    }
                    else
                    {
                        p.V ??= b.Zeros(p.Value.Rows, p.Value.Cols);
                        b.Upload(p.V, file.DecodeF32(vi));
                    }
                }
                foreach (var (prefix, assign) in new (string, Action<Tensor>)[] {
                             ("rv:", t => { p.RowV?.Dispose(); p.RowV = t; }), ("wn:", t => { p.RowW?.Dispose(); p.RowW = t; }) })
                {
                    if (file.Tensors.TryGetValue(prefix + p.Key, out var info))
                    {
                        var values = file.DecodeF32(info);
                        if (p.Shape is not [var m, _] || values.Length != m)
                        {
                            throw new InvalidDataException($"{opt}: '{prefix}{p.Key}' holds {values.Length} values, not one a row of [{string.Join(", ", p.Shape)}]");
                        }
                        var t = b.Alloc(1, values.Length);
                        b.Upload(t, values);
                        assign(t);
                    }
                }
            }
            return;
        }
        var stateFormat = StateFormatOf(file);
        if (stateFormat == StateFormat.F32)
        {
            model.Parameters.AllocateMoments();
        }
        else
        {
            model.Parameters.AllocateMoments(stateFormat);
        }
        foreach (var p in model.Parameters.Trainable)
        {
            if (p.Native is not null)
            {
                continue;     // restored with its weights
            }
            if (p.MomentFormat != StateFormat.F32)
            {
                PackedBytes.Upload(p.M!, file.ReadBytes(file.Tensors["m:" + p.Key]));
                PackedBytes.Upload(p.V!, file.ReadBytes(file.Tensors["v:" + p.Key]));
                continue;
            }
            b.Upload(p.M!, file.DecodeF32(file.Tensors["m:" + p.Key]));
            b.Upload(p.V!, file.DecodeF32(file.Tensors["v:" + p.Key]));
            // SOAP-Muon: GG and Q of a matrix weight (k × k), when the checkpoint has them.
            foreach (var (prefix, assign) in new (string, Action<Tensor>)[] {
                         ("gg:", t => { p.Gram?.Dispose(); p.Gram = t; }), ("q:", t => { p.Basis?.Dispose(); p.Basis = t; }) })
            {
                if (file.Tensors.TryGetValue(prefix + p.Key, out var info))
                {
                    var values = file.DecodeF32(info);
                    int k = (int)Math.Round(Math.Sqrt(values.Length));
                    if ((long)k * k != values.LongLength)
                    {
                        throw new InvalidDataException($"{opt}: '{prefix}{p.Key}' holds {values.LongLength} values, not a square");
                    }
                    var t = b.Alloc(k, k);
                    b.Upload(t, values);
                    assign(t);
                }
            }
        }
    }

    /// <summary>
    /// Writes a checkpoint's weights as an <c>amql-patch-v1</c> weight patch against the
    /// container, reading one tensor at a time (no model, no device needed).
    /// </summary>
    public static int ExportPatch(string checkpointDir, OperandStore store, string path, string? modelId)
    {
        if (IsStreamed(checkpointDir))
        {
            return ParameterStream.ExportPatch(checkpointDir, store, path, modelId);
        }
        using var weights = SafetensorsFile.Open(Path.Combine(checkpointDir, WeightsFile));
        bool aware = weights.Metadata is { } m && m.TryGetValue(Nvfp4AwareKey, out var a) && a == "true";
        var entries = new List<TensorFileWriter.Entry>();
        foreach (var name in weights.TensorNames.Where(n => !n.StartsWith(Nvfp4ScalesPrefix, StringComparison.Ordinal) &&
                     !n.StartsWith(Nvfp4GlobalPrefix, StringComparison.Ordinal)).OrderBy(n => n, StringComparer.Ordinal))
        {
            int slash = name.IndexOf('/');
            var operand = new OperandRef(name[..slash], name[(slash + 1)..]);
            var shape = store.ShapeOf(operand.ObjectId, operand.TensorName);
            string key = name;
            entries.Add(new TensorFileWriter.Entry(key, shape, () =>
            {
                // A native NVFP4 weight: its codes decoded under the scales and globals saved beside them.
                float[] trained, baseValues;
                if (weights.Tensors[key].Dtype == Dtype.U8)
                {
                    var scales = weights.ReadBytes(weights.Tensors[Nvfp4ScalesPrefix + key]);
                    var globals = weights.DecodeF32(weights.Tensors[Nvfp4GlobalPrefix + key]);
                    trained = DecodeHost(weights.ReadBytes(weights.Tensors[key]), scales, globals);
                    baseValues = ContainerValues(store, operand, scales, globals);
                }
                else
                {
                    trained = weights.DecodeF32(weights.Tensors[key]);
                    baseValues = store.ResolveWidened(operand, SegmentRead.Once).Values;
                }
                if (baseValues.LongLength != trained.LongLength)
                {
                    throw new InvalidDataException($"'{key}': the checkpoint holds {trained.LongLength} values, the container {baseValues.LongLength}");
                }
                if (aware && RoundedAsTrained(store, operand, trained) is { } rounded)
                {
                    trained = rounded;
                }
                for (long i = 0; i < trained.LongLength; i++)
                {
                    trained[i] -= baseValues[i];
                }
                return trained;
            }));
        }
        var meta = new Dictionary<string, string> { ["format"] = WeightPatch.PatchFormat };
        if (modelId is not null)
        {
            meta["model"] = modelId;
        }
        TensorFileWriter.Write(path, entries, meta);
        return entries.Count;
    }

    /// <summary>An NVFP4-aware master rounded to the container's codes, as the forward pass read it (the same
    /// rounding, on the host); null when the container does not store this weight as NVFP4.</summary>
    internal static float[]? RoundedAsTrained(OperandStore store, OperandRef operand, float[] master)
    {
        if (store.RawFp4LayoutOf(operand.ObjectId, operand.TensorName, SegmentRead.Once) is not { Mxfp4: false } layout ||
            (long)layout.Rows * layout.Cols != master.LongLength)
        {
            return null;
        }
        var raw = store.ResolveRawFp4(operand.ObjectId, operand.TensorName, SegmentRead.Once)!.Value;
        var scales = raw.Scales.Select(BitPattern.DecodeF8E4M3).ToArray();
        var value = new float[master.Length];
        Nvfp4.RoundMaster((float[])master.Clone(), scales, raw.Global, value);
        return value;
    }

    /// <summary>
    /// Writes the trained weights as an <c>amql-patch-v1</c> weight patch (trained minus the
    /// container's own values), the format <c>--patch</c> and <c>bake-patch</c> read.
    /// </summary>
    public static int ExportPatch(TrainableModel model, OperandStore store, WeightPatch? startPatch, string path, string? modelId)
    {
        if (model.Cluster is { } cluster)
        {
            return cluster.ExportPatch(path, modelId);
        }
        var entries = new List<TensorFileWriter.Entry>();
        foreach (var p in model.Parameters.Trainable)
        {
            var param = p;
            entries.Add(new TensorFileWriter.Entry(param.Key, param.Shape, () =>
            {
                float[] trained, baseValues;
                if (param.Native is { } native)
                {
                    var (codes, scales, globals) = NativeBytes(native);
                    trained = DecodeHost(codes, scales, globals);
                    baseValues = ContainerValues(store, param.Ref, scales, globals);
                }
                else
                {
                    trained = param.Value.ToArray();
                    baseValues = store.ResolveWidened(param.Ref, SegmentRead.Once).Values;
                }
                // The delta is against the container as stored; a starting patch is part of what was trained.
                for (long i = 0; i < trained.LongLength; i++)
                {
                    trained[i] -= baseValues[i];
                }
                return trained;
            }));
        }
        var meta = new Dictionary<string, string> { ["format"] = WeightPatch.PatchFormat };
        if (modelId is not null)
        {
            meta["model"] = modelId;
        }
        TensorFileWriter.Write(path, entries, meta);
        return entries.Count;
    }
}
