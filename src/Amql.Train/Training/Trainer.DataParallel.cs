using System.Diagnostics;

namespace Amql.Train;

// Data-parallel training (docs/training.md, "Data-parallel"): the head's side of Trainer.Run in step mode, and the whole
// loop of local SGD (--dp-sync every:K). DataParallelRun is the head's link to the replicas.
public sealed partial class Trainer
{
    /// <summary>Across replicas (<c>--dp</c>, <c>--dp-local</c>): this node is the head. Null: one node.</summary>
    public DataParallelRun? DataParallel { get; init; }

    /// <summary>
    /// Refuses what data-parallel training does not do, by name: across tensor-parallel nodes as well; Sven in step mode
    /// (its conditions are micro-batches whose Jacobian rows it holds whole, not a summed gradient); on-policy distillation
    /// (the sampler and the teacher, most of a step, run on the head); a classified stream under local SGD or with the
    /// workers' own data; <c>--train-rows</c> under local SGD (the workers would need the mask).
    /// </summary>
    private void CheckDataParallel(DataParallelRun dp)
    {
        if (_model.Cluster is not null)
        {
            throw new NotSupportedException("data-parallel training (--dp, --dp-local) across tensor-parallel nodes (--tp, --tp-local) is not implemented");
        }
        if (O.Optimizer == Optimizer.Sven && dp.LocalSteps == 0)
        {
            throw new NotSupportedException("--optimizer sven with --dp-sync step: Sven's conditions are its micro-batches, held whole on one node, " +
                                            "not a gradient summed across replicas; use --dp-sync every:K (each replica runs Sven on its own share)");
        }
        if (Batches is not null)
        {
            throw new NotSupportedException("on-policy distillation (--teacher) is not data-parallel: sampling and grading, most of its step, run on the head");
        }
        if (_stream is not null && (dp.LocalSteps > 0 || dp.Settings.LocalData))
        {
            throw new NotSupportedException("a classified stream (--classify) is data-parallel only in step mode with the head's data (--dp-sync step, --dp-data head)");
        }
        if (RowMask is not null && dp.LocalSteps > 0)
        {
            throw new NotSupportedException("--train-rows under local SGD (--dp-sync every:K) is not implemented: each replica would need the mask");
        }
    }

    /// <summary>The model this trainer trains (the data-parallel head's base).</summary>
    internal TrainableModel Model => _model;

    /// <summary>
    /// Local SGD across replicas (<c>--dp-sync every:K</c>; DiLoCo, Douillard et al. 2023, arXiv:2311.08105). A round is
    /// K steps (fewer at the end of the run): each step's sequences are taken and split as in step mode, every replica,
    /// this one included, takes each step on its own share with its own optimiser state (the loss the mean over its own
    /// targets), and at the round's end the head moves the base by the outer optimiser and every replica starts the next
    /// round from it. Checkpoints, evaluations, pauses and the time limit are taken at round ends only; a pause asked for
    /// mid-round waits for the round. Each step gets its step record (the loss and norm over every replica's targets),
    /// and the round a <c>dp</c> line.
    /// </summary>
    private TrainState RunLocalSgd(PauseControl pause)
    {
        var dp = DataParallel!;
        CheckDataParallel(dp);
        var session = Stopwatch.StartNew();
        double startSeconds = State.Seconds;
        var trainable = _model.Parameters.Trainable.ToList();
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
        dp.Begin(_model, State);
        if (State.Step == 0 && _eval.Count > 0)
        {
            double e0 = Evaluate();
            State.BestEval = e0;
            State.BestStep = 0;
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
            var t0 = Stopwatch.GetTimestamp();
            int first = State.Step + 1;
            int k = Math.Min(dp.LocalSteps, O.Steps - State.Step);
            int epoch = State.Epoch, cursor = State.Cursor;
            var takes = new List<List<int>>(k);
            for (int j = 0; j < k; j++)
            {
                takes.Add(Take(dp.SequencesTaken(O), ref epoch, ref cursor));
            }
            var own = dp.BeginRound(first, takes, _train, O);
            var mine = new List<ReplicaOutcome>(k);
            var ownClock = Stopwatch.StartNew();
            for (int j = 0; j < k; j++)
            {
                mine.Add(own[j].Count == 0 ? new ReplicaOutcome(0, 0, 0, LearningRateAt(first + j), null) : ReplicaStep(first + j, own[j], parts));
            }
            double ownSeconds = ownClock.Elapsed.TotalSeconds;
            var round = dp.EndRound(_model, mine, ownSeconds);
            double seconds = Stopwatch.GetElapsedTime(t0).TotalSeconds;
            int last = first + k - 1;
            State.Step = last;
            State.Epoch = epoch;
            State.Cursor = cursor;
            dp.Commit(State);
            State.Seconds = startSeconds + session.Elapsed.TotalSeconds;
            double? eval = null;
            bool evalDue = _eval.Count > 0 && O.EvalEvery > 0 && (CrossesMultiple(first, last, O.EvalEvery) || last == O.Steps);
            if (evalDue)
            {
                eval = Evaluate();
                if (State.BestEval is null || eval < State.BestEval)
                {
                    State.BestEval = eval;
                    State.BestStep = last;
                    if (Validation is { GuardPromotion: true } guard) ValidateAt(guard, last);
                    SaveWeightsOnly(Path.Combine(_outDir, "best"));
                }
            }
            if (Validation is { } validation && validation.DueIn(first, last, O.Steps))
            {
                ValidateAt(validation, last);
            }
            for (int j = 0; j < k; j++)
            {
                int step = first + j;
                if (round.Skips[j] is { } why)
                {
                    _log("skip", new { step, reason = why });
                }
                if (round.Targets[j] == 0)
                {
                    continue;
                }
                State.TokensSeen += round.Targets[j];
                State.LastLoss = round.Losses[j];
                var record = new StepRecord(step, round.Losses[j], round.Rates[j], round.Norms[j], seconds / k, round.Targets[j], step == last ? eval : null);
                State.History.Add(record);
                _log("step", record);
            }
            if (State.History.Count > 10000)
            {
                State.History.RemoveRange(0, State.History.Count - 10000);
            }
            if (round.OuterSkip is { } outerSkip)
            {
                _log("skip", new { step = last, reason = outerSkip });
            }
            _log("dp", round.Record(last));
            if (O.MaxMinutes > 0 && session.Elapsed.TotalMinutes >= O.MaxMinutes)
            {
                pause.Request($"the session's {O.MaxMinutes} minutes are up");
            }
            if (File.Exists(Path.Combine(_outDir, "PAUSE")))
            {
                pause.Request("PAUSE file");
            }
            bool due = (O.SaveEvery > 0 && CrossesMultiple(first, last, O.SaveEvery)) ||
                       (O.SaveMinutes > 0 && (DateTime.UtcNow - _lastSave).TotalMinutes >= O.SaveMinutes);
            if (due && !pause.Requested && last < O.Steps)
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

    /// <summary>Whether a multiple of <paramref name="every"/> lies in [<paramref name="first"/>, <paramref name="last"/>].</summary>
    private static bool CrossesMultiple(int first, int last, int every) => last / every > (first - 1) / every;
}
