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
    {
        if (train.Count == 0 && train is not StreamSequences)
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
        Directory.CreateDirectory(outDir);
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
        if ((o.Nvfp4Native || o.OptimizerState != StateFormat.F32) && o.Optimizer != Optimizer.AdamW)
        {
            throw new NotSupportedException($"--nvfp4 native and --optimizer-state {o.OptimizerState.ToString().ToLowerInvariant()} are built " +
                                            $"for AdamW, not --optimizer {o.Optimizer.ToString().ToLowerInvariant()}");
        }
        if (o.Nvfp4Native && o.Teacher is not null)
        {
            throw new NotSupportedException("--nvfp4 native does not run on-policy distillation (--teacher): its sampler reads the " +
                                            "trained weights as an f32 patch");
        }
        if ((o.Nvfp4Native || o.OptimizerState != StateFormat.F32) && o.TrainRows is not null)
        {
            throw new NotSupportedException("--train-rows is built for f32 moments and widened weights, not --nvfp4 native or a compact --optimizer-state");
        }
    }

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
    /// Null: the sequences are trained as they are.
    /// </summary>
    public Func<int, IReadOnlyList<List<int>>, List<TokenBatch>>? Batches { get; init; }

    /// <summary>The evaluation score in place of the mean cross-entropy over the evaluation sequences (lower is
    /// better; on-policy distillation: the reverse KL to the teacher on continuations of the evaluation prompts).</summary>
    public Func<double>? Evaluation { get; init; }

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
        return new TokenBatch { Ids = ids, Targets = targets, Batch = seqs.Count, Seq = seq };
    }

    // ── the loop ─────────────────────────────────────────────────────────

    public TrainState Run(PauseControl pause)
    {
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
        // Sven's Jacobian rows: one gradient-sized tensor a trained weight for each condition (micro-batch), made once
        // for the run and released when it returns.
        using var svenRows = O.Optimizer == Optimizer.Sven ? new SvenRows(_b, trainable, O.Accumulate) : null;
        // SOAP-Muon's split of the trained weights and its scratch, made once for the run.
        using var soap = O.Optimizer == Optimizer.SoapMuon ? new SoapMuon(_b, trainable, O) : null;
        if (soap is not null)
        {
            var (kMin, kMax) = soap.SideRange;
            _log("optimiser", new { optimizer = "soap-muon", matrices = soap.Matrices, adamw = soap.AdamWWeights, kMin, kMax, extraBytes = soap.ExtraBytes });
        }
        // Rowan's split and state, made once for the run (docs/rowan.md).
        using var rowan = O.Optimizer == Optimizer.Rowan ? new Rowan(_b, trainable, O) : null;
        using var maps = Maps();
        using var nvfp4Stats = _model.Parameters.NativeSettings is not null ? _b.Zeros(1, 4) : null;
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
        if (O.OptimizerState != StateFormat.F32)
        {
            _log("optimiser", new { optimizer = "adamw", state = O.OptimizerState.ToString().ToLowerInvariant() });
        }
        if (rowan is not null)
        {
            _log("optimiser", new { optimizer = "rowan", matrices = rowan.Matrices, adamw = rowan.AdamWWeights, trust = O.RowanTrust, unitGain = O.RowanUnitGain, stateBytes = rowan.StateBytes });
        }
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
        if (State.Step == 0 && _eval.Count > 0)
        {
            double e0 = Evaluate();
            State.BestEval = e0;
            State.BestStep = 0;
            _log("eval", new { step = 0, loss = e0 });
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
            for (int m = 0; m < O.Accumulate; m++)
            {
                micro.Add(Take(O.Batch, ref epoch, ref cursor));
            }
            var batches = Batches is { } make ? make(step, micro) : micro.Select(ix => BatchOf(_train, ix, O.SeqLen)).ToList();
            int targets = batches.Sum(b => b.TargetCount);
            if (targets == 0)
            {
                State.Epoch = epoch;
                State.Cursor = cursor;
                State.Step = step;
                _log("skip", new { step, reason = "no learned tokens in this step's sequences" });
                continue;
            }
            double loss;
            double norm;
            double lr;
            if (O.Optimizer == Optimizer.Sven)
            {
                var sven = SvenStep(step, batches, trainable, svenRows!, pause);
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
            else
            {
                float weight = 1f / targets;
                _model.ResetPolicyLogRatios();
                _model.Parameters.ZeroGrads();
                cluster?.ZeroGrads();
                loss = 0;
                bool dropped = false;
                for (int m = 0; m < batches.Count; m++)
                {
                    var mt = Stopwatch.GetTimestamp();
                    loss += _model.Step(batches[m], weight, backward: true);
                    if (pause.Requested && m + 1 < batches.Count)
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
                    break;
                }

                // --train-rows: unlisted rows' gradients zeroed before the norm and the step (Trainer.Rows.cs).
                RowMask?.MaskGradients();

                // Clip, step. Across nodes: replicated weights' gradients summed first, and the
                // norm over every node's gradients (a replicated weight counted once).
                cluster?.ReduceReplicated();
                double squares = _model.Parameters.Gradients.Sum(g => _b.SumSquares(g));
                norm = Math.Sqrt(cluster is null ? squares : squares + cluster.SumSquares());
                if (!double.IsFinite(norm) || !double.IsFinite(loss))
                {
                    _log("skip", new { step, reason = $"non-finite loss or gradient (loss {loss}, |g| {norm}); the step is not applied" });
                    _model.Parameters.ZeroGrads();
                    cluster?.ZeroGrads();
                    State.Epoch = epoch;
                    State.Cursor = cursor;
                    State.Step = step;
                    continue;
                }
                bool clip = false;
                float clipScale = 1f;
                if (O.ClipNorm > 0 && norm > O.ClipNorm)
                {
                    float s = (float)(O.ClipNorm / norm);
                    (clip, clipScale) = (true, s);
                    foreach (var g in _model.Parameters.Gradients)
                    {
                        _b.Axpby(0f, g, s, g);
                    }
                }
                lr = LearningRateAt(step);
                float bias1 = (float)(1 - Math.Pow(O.Beta1, step));
                float bias2 = (float)(1 - Math.Pow(O.Beta2, step));
                if (soap is not null)
                {
                    // AdamW on the weights that are not matrices; SOAP-Muon on the rest (docs/training.md, "SOAP-Muon").
                    if (soap.Step(O, State, lr, bias1, bias2) is { Refreshed: true } refresh)
                    {
                        _log("soap", new { step, matrices = soap.Matrices, adamw = soap.AdamWWeights, seconds = refresh.RefreshSeconds });
                    }
                }
                else if (rowan is not null)
                {
                    // AdamW on the weights that are not matrices; Rowan on the rest (docs/rowan.md).
                    rowan.Step(O, step, lr, bias1, bias2);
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
                                Nvfp4Step.AdamW(_b, unit, native.Id, _model.Parameters.NativeSettings!, O.OptimizerState, maps, hyper, O.Seed, step, nvfp4Stats!);
                                unit.ReleaseGrad();     // nothing reads it again: free it now, not at the next step
                                unitsStepped++;
                            }
                            continue;
                        }
                        if (p.MomentFormat != StateFormat.F32)
                        {
                            _b.AdamWCompact(p.Updated, p.Grad!, p.M!, p.V!, p.MomentFormat, maps!, (float)lr, (float)O.Beta1, (float)O.Beta2,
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
                    if (nvfp4Stats is not null)
                    {
                        var (changed, saturated) = PackedBytes.Counts(nvfp4Stats);
                        _log("nvfp4-step", new { step, unitsStepped, codesChanged = changed, saturated });
                        _b.Fill(nvfp4Stats, 0f);
                    }
                }
                // Every worker the same step with the same numbers.
                cluster?.Apply(clip, clipScale, (float)lr, (float)O.Beta1, (float)O.Beta2, (float)O.Epsilon, (float)O.WeightDecay, bias1, bias2,
                    O.Seed, step);
                _b.Synchronize();
            }

            State.Step = step;
            State.Epoch = epoch;
            State.Cursor = cursor;
            State.TokensSeen += targets;
            State.LastLoss = loss;
            double seconds = Stopwatch.GetElapsedTime(t0).TotalSeconds;
            State.Seconds = startSeconds + session.Elapsed.TotalSeconds;
            double? eval = null;
            if (_eval.Count > 0 && O.EvalEvery > 0 && (step % O.EvalEvery == 0 || step == O.Steps))
            {
                eval = Evaluate();
                if (State.BestEval is null || eval < State.BestEval)
                {
                    State.BestEval = eval;
                    State.BestStep = step;
                    SaveWeightsOnly(Path.Combine(_outDir, "best"));
                }
            }
            if (_model.PolicyLogRatios is { Count: > 0 } ratios)
            {
                // On-policy: how far the sampler's log-probabilities were from the trainer's, token by token.
                _log("ratios", new { step, meanAbsLogRatio = ratios.SumAbs / ratios.Count, maxAbsLogRatio = ratios.MaxAbs, tokens = ratios.Count });
            }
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
            if (due && !pause.Requested && step < O.Steps)
            {
                Save();
            }
        }

        State.Seconds = startSeconds + session.Elapsed.TotalSeconds;
        State.Finished = State.Step >= O.Steps;
        State.StoppedBecause = State.Finished ? "finished" : pause.Reason;
        Save();
        _log(State.Finished ? "finished" : "paused", new { step = State.Step, reason = State.StoppedBecause, checkpoint = LatestCheckpoint(_outDir) });
        return State;
    }

    // ── Sven ─────────────────────────────────────────────────────────────

    /// <summary>The Jacobian rows Sven holds: for each condition (at most --accumulate a step) a gradient-sized tensor
    /// for every trained weight, in the order of the trained weights given.</summary>
    private sealed class SvenRows : IDisposable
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
            return score();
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
        // Sven keeps nothing between steps but the weights: no optimizer file.
        if (O.Optimizer == Optimizer.AdamW)
        {
            TensorFileWriter.Write(Path.Combine(partial, OptimizerFile),
                cluster is not null ? cluster.StateEntries() : AdamWEntries(trainable),
                AdamWMetadata());
        }
        // SOAP-Muon: both moments of every trained weight, and GG and Q (once made) of each matrix weight.
        if (O.Optimizer == Optimizer.SoapMuon)
        {
            static TensorFileWriter.Entry Of(string key, Tensor t) => new(key, new long[] { t.Rows, t.Cols }, t.ToArray);
            TensorFileWriter.Write(Path.Combine(partial, OptimizerFile),
                trainable.SelectMany(p => new[] { Of("m:" + p.Key, p.M!), Of("v:" + p.Key, p.V!) }
                    .Concat(p.Gram is { } gg ? [Of("gg:" + p.Key, gg)] : [])
                    .Concat(p.Basis is { } q ? [Of("q:" + p.Key, q)] : [])).ToList(),
                new Dictionary<string, string> { ["format"] = SoapMuon.Format });
        }
        // Rowan: the one moment of every trained weight, the second of the AdamW-stepped ones, and r and h of each
        // matrix weight (docs/rowan.md).
        if (O.Optimizer == Optimizer.Rowan)
        {
            static TensorFileWriter.Entry Of(string key, Tensor t) => new(key, new long[] { t.Rows, t.Cols }, t.ToArray);
            TensorFileWriter.Write(Path.Combine(partial, OptimizerFile),
                trainable.SelectMany(p => new[] { Of("m:" + p.Key, p.M!) }
                    .Concat(p.V is { } v ? [Of("v:" + p.Key, v)] : [])
                    .Concat(p.RowV is { } rv ? [Of("rv:" + p.Key, rv)] : [])
                    .Concat(p.RowW is { } wn ? [Of("wn:" + p.Key, wn)] : [])).ToList(),
                new Dictionary<string, string> { ["format"] = Rowan.Format });
        }
        if (cluster is not null)
        {
            File.WriteAllText(Path.Combine(partial, ShardPlanFile), cluster.Plan.ToJson());
        }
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
            _model.Cluster is { } cluster ? cluster.Entries("master", "") : WeightEntries(_model.Parameters.Trainable.ToList()),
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
        using var file = SafetensorsFile.Open(opt);
        // Rowan: one moment a weight, a second only for the AdamW-stepped ones, r and h of each matrix weight.
        if (file.Metadata is { } meta && meta.TryGetValue("format", out var format) && format == Rowan.Format)
        {
            foreach (var p in model.Parameters.Trainable)
            {
                p.M ??= b.Zeros(p.Value.Rows, p.Value.Cols);
                b.Upload(p.M, file.DecodeF32(file.Tensors["m:" + p.Key]));
                if (file.Tensors.TryGetValue("v:" + p.Key, out var vi))
                {
                    p.V ??= b.Zeros(p.Value.Rows, p.Value.Cols);
                    b.Upload(p.V, file.DecodeF32(vi));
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
    private static float[]? RoundedAsTrained(OperandStore store, OperandRef operand, float[] master)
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
