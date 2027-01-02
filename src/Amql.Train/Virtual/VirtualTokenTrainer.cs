using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Safetensors;

namespace Amql.Train;

/// <summary>
/// Prompt tuning and prefix tuning (docs/prompt-prefix-tuning.md): the base model frozen, the virtual tokens
/// (<see cref="VirtualTokens"/>) the only parameters. Each step: <see cref="TrainOptions.Accumulate"/> micro-batches of
/// <see cref="TrainOptions.Batch"/> sequences through <see cref="TrainableModel.Step"/> with the vectors in the pass, the
/// mean next-token loss over the step's learned tokens, the gradient's global norm clipped to
/// <see cref="TrainOptions.ClipNorm"/>, and one optimiser step at the learning rate of the trainer's schedule.
///
/// <para><b>Optimiser.</b> Rowan by default (<see cref="Rowan"/>, unchanged): a [P, width] matrix of virtual rows is a
/// matrix weight to it, each row one virtual position, with its own second moment and trust region. With one virtual
/// token the matrix has one row, and Rowan steps it with the AdamW kernel as it steps every weight that is not a
/// matrix (Rowan's own rule, not a swap made here). <see cref="Optimizer.AdamW"/> when asked.</para>
///
/// <para><b>Checkpoints.</b> <c>step-NNNNNNN/</c> in the run folder: the adapter as it stands
/// (<see cref="VirtualTokenAdapter.Save"/>), <c>optimizer.safetensors</c> (every moment, and Rowan's row state),
/// <c>state.json</c> (step, data cursor); written into a <c>.partial</c> folder and renamed, then named by
/// <c>latest.json</c> as the trainer's are. Only the newest is kept. A resume reads all three, so it continues the
/// same run exactly (the data order is a function of the seed and the epoch).</para>
/// </summary>
public sealed class VirtualTokenTrainer
{
    public const string CheckpointFormat = "amql-virtual-train-v1";

    private readonly TrainableModel _model;
    private readonly VirtualTokens _v;
    private readonly TrainOptions _o;
    private readonly IReadOnlyList<TrainSequence> _train;
    private readonly IReadOnlyList<TrainSequence> _eval;
    private readonly string _outDir;
    private readonly Func<JsonObject?, VirtualTokenAdapter> _adapter;
    private readonly Action<string, JsonObject> _log;
    private readonly IBackend _b;
    private Rowan? _rowan;
    private int[]? _order;

    /// <param name="adapter">The vectors as an adapter, with what the run records (called for checkpoints and the end).</param>
    /// <param name="log">A record of the run (kind, payload): <c>start</c>, <c>step</c>, <c>skip</c>, <c>eval</c>,
    /// <c>checkpoint</c>, <c>paused</c>, <c>finished</c>.</param>
    public VirtualTokenTrainer(TrainableModel model, VirtualTokens virtualTokens, TrainOptions options, IReadOnlyList<TrainSequence> train,
        IReadOnlyList<TrainSequence> eval, string outDir, Func<JsonObject?, VirtualTokenAdapter> adapter, Action<string, JsonObject> log)
    {
        if (train.Count == 0)
        {
            throw new ArgumentException("no training sequences");
        }
        if (options.Optimizer is not (Optimizer.Rowan or Optimizer.AdamW))
        {
            throw new ArgumentException($"virtual tokens train with rowan or adamw, not {options.Optimizer}");
        }
        if (model.Parameters.Trainable.Any())
        {
            throw new ArgumentException("virtual tokens train with the model frozen: no weight of it may be trainable");
        }
        _model = model;
        _v = virtualTokens;
        _o = options;
        _train = train;
        _eval = eval;
        _outDir = outDir;
        _adapter = adapter;
        _log = log;
        _b = model.Backend;
        _model.Virtual = virtualTokens;
    }

    /// <summary>Steps taken (the next step is Step + 1).</summary>
    public int Step { get; private set; }

    /// <summary>The epoch the data cursor is in, and the next sequence's place in that epoch's order.</summary>
    public int Epoch { get; private set; }
    public int Cursor { get; private set; }

    public double? LastLoss { get; private set; }
    public double? LastEval { get; private set; }

    public double LearningRateAt(int step)
    {
        if (_o.WarmupSteps > 0 && step <= _o.WarmupSteps)
        {
            return _o.LearningRate * step / _o.WarmupSteps;
        }
        int decay = Math.Max(1, _o.Steps - _o.WarmupSteps);
        double progress = Math.Clamp((step - _o.WarmupSteps) / (double)decay, 0, 1);
        return _o.Schedule switch
        {
            LrSchedule.Constant => _o.LearningRate,
            LrSchedule.Linear => _o.LearningRate + (_o.MinLearningRate - _o.LearningRate) * progress,
            _ => _o.MinLearningRate + (_o.LearningRate - _o.MinLearningRate) * 0.5 * (1 + Math.Cos(Math.PI * progress)),
        };
    }

    /// <summary>
    /// Trains from <see cref="Step"/> to <see cref="TrainOptions.Steps"/>, or until <paramref name="pause"/> is asked for
    /// or <paramref name="stopAt"/> passes (either saves a checkpoint at the end of the step). Returns "finished" or
    /// "paused".
    /// </summary>
    public string Run(PauseControl pause, DateTime? stopAt = null)
    {
        _rowan ??= _o.Optimizer == Optimizer.Rowan ? new Rowan(_b, _v.Parameters, _o) : null;
        if (_o.Optimizer == Optimizer.AdamW)
        {
            foreach (var p in _v.Parameters)
            {
                p.M ??= _b.Zeros(p.Value.Rows, p.Value.Cols);
                p.V ??= _b.Zeros(p.Value.Rows, p.Value.Cols);
            }
        }
        _log("start", new JsonObject
        {
            ["step"] = Step, ["steps"] = _o.Steps, ["tuning"] = _v.Tuning.ToString().ToLowerInvariant(), ["virtualTokens"] = _v.Tokens,
            ["trained"] = _v.Elements, ["optimizer"] = _o.Optimizer.ToString().ToLowerInvariant(),
        });
        var lastSave = Stopwatch.StartNew();
        while (Step < _o.Steps)
        {
            int step = Step + 1;
            var clock = Stopwatch.StartNew();
            var (loss, norm, tokens, skip) = TrainStep(step);
            Step = step;
            if (skip is not null)
            {
                _log("skip", new JsonObject { ["step"] = step, ["reason"] = skip });
            }
            else
            {
                LastLoss = loss;
                _log("step", new JsonObject
                {
                    ["step"] = step, ["loss"] = loss, ["lr"] = LearningRateAt(step), ["gradNorm"] = norm,
                    ["seconds"] = clock.Elapsed.TotalSeconds, ["tokens"] = tokens,
                });
            }
            if (_o.EvalEvery > 0 && _eval.Count > 0 && (step % _o.EvalEvery == 0 || step == _o.Steps))
            {
                LastEval = Evaluate();
                _log("eval", new JsonObject { ["step"] = step, ["loss"] = LastEval });
            }
            bool end = step == _o.Steps;
            if (File.Exists(Path.Combine(_outDir, "PAUSE")))
            {
                pause.Request("a PAUSE file in the run folder");   // how a server pauses a run in another process
            }
            bool stop = pause.Requested || (stopAt is { } at && DateTime.UtcNow >= at);
            if (end || stop || (_o.SaveEvery > 0 && step % _o.SaveEvery == 0) ||
                (_o.SaveMinutes > 0 && lastSave.Elapsed.TotalMinutes >= _o.SaveMinutes))
            {
                string dir = Save();
                lastSave.Restart();
                _log("checkpoint", new JsonObject { ["step"] = step, ["path"] = Path.GetFileName(dir) });
            }
            if (stop && !end)
            {
                _log("paused", new JsonObject { ["step"] = step, ["reason"] = pause.Reason ?? "the time limit" });
                return "paused";
            }
        }
        _log("finished", new JsonObject { ["step"] = Step, ["loss"] = LastLoss, ["eval"] = LastEval });
        return "finished";
    }

    /// <summary>The sequences of the next step, advancing the cursor (epochs wrap; each epoch's order is the seed's).</summary>
    private List<int> NextIndices(int count)
    {
        var picked = new List<int>(count);
        while (picked.Count < count)
        {
            _order ??= Trainer.EpochOrder(_train.Count, _o.Seed, Epoch, null);
            if (Cursor >= _order.Length)
            {
                Epoch++;
                Cursor = 0;
                _order = null;
                continue;
            }
            picked.Add(_order[Cursor++]);
        }
        return picked;
    }

    private (double Loss, double Norm, int Tokens, string? Skip) TrainStep(int step)
    {
        var micro = new List<TokenBatch>();
        for (int a = 0; a < Math.Max(1, _o.Accumulate); a++)
        {
            micro.Add(Trainer.BatchOf(_train, NextIndices(Math.Max(1, _o.Batch)), _o.SeqLen));
        }
        int targets = micro.Sum(m => m.TargetCount);
        if (targets == 0)
        {
            return (0, 0, 0, "no learned tokens in this step's sequences");
        }
        _v.ZeroGrads();
        double loss = 0;
        foreach (var batch in micro)
        {
            loss += _model.Step(batch, 1f / targets, backward: true);
        }
        var grads = _v.Parameters.Select(p => p.Grad!).ToList();
        double norm = Math.Sqrt(grads.Sum(g => _b.SumSquares(g)));
        if (!double.IsFinite(norm) || !double.IsFinite(loss))
        {
            _v.ZeroGrads();
            return (loss, norm, targets, $"non-finite loss or gradient (loss {loss}, |g| {norm}); the step is not applied");
        }
        if (_o.ClipNorm > 0 && norm > _o.ClipNorm)
        {
            float s = (float)(_o.ClipNorm / norm);
            foreach (var g in grads)
            {
                _b.Axpby(0f, g, s, g);
            }
        }
        double lr = LearningRateAt(step);
        float bias1 = (float)(1 - Math.Pow(_o.Beta1, step));
        float bias2 = (float)(1 - Math.Pow(_o.Beta2, step));
        if (_rowan is not null)
        {
            _rowan.Step(_o, step, lr, bias1, bias2, maps: null);
        }
        else
        {
            foreach (var p in _v.Parameters)
            {
                _b.AdamW(p.Updated, p.Grad!, p.M!, p.V!, (float)lr, (float)_o.Beta1, (float)_o.Beta2, (float)_o.Epsilon,
                    (float)_o.WeightDecay, bias1, bias2);
            }
        }
        return (loss, norm, targets, null);
    }

    /// <summary>The mean next-token loss over the evaluation sequences' learned tokens, with the vectors as they stand.</summary>
    public double Evaluate()
    {
        double sum = 0;
        int count = 0;
        int batch = Math.Max(1, _o.Batch);
        for (int i = 0; i < _eval.Count; i += batch)
        {
            var b = Trainer.BatchOf(_eval, Enumerable.Range(i, Math.Min(batch, _eval.Count - i)), _o.SeqLen);
            int n = b.TargetCount;
            if (n == 0)
            {
                continue;
            }
            sum += _model.Step(b, 1f, backward: false);
            count += n;
        }
        return count == 0 ? double.NaN : sum / count;
    }

    // ── checkpoints ──────────────────────────────────────────────────────

    private JsonObject Record() => new()
    {
        ["steps"] = Step,
        ["of"] = _o.Steps,
        ["loss"] = LastLoss,
        ["eval_loss"] = LastEval,
        ["optimizer"] = _o.Optimizer.ToString().ToLowerInvariant(),
        ["lr"] = _o.LearningRate,
        ["seq_len"] = _o.SeqLen,
    };

    /// <summary>The adapter as it stands, with what the run records.</summary>
    public VirtualTokenAdapter Adapter() => _adapter(Record());

    /// <summary>Writes a checkpoint of the current step (atomically) and names it in latest.json; older ones go.</summary>
    public string Save()
    {
        string name = $"step-{Step:D7}";
        string dir = Path.Combine(_outDir, name), partial = dir + ".partial";
        if (Directory.Exists(partial))
        {
            Directory.Delete(partial, recursive: true);
        }
        Directory.CreateDirectory(partial);
        Adapter().Save(partial);
        var tensors = new List<TensorPayload>();
        void Add(string key, Tensor? t)
        {
            if (t is not null)
            {
                var values = t.ToArray();
                tensors.Add(new TensorPayload { Name = key, Dtype = Dtype.F32, Shape = [t.Rows, t.Cols], Data = MemoryMarshal.AsBytes(values.AsSpan()).ToArray() });
            }
        }
        foreach (var p in _v.Parameters)
        {
            if (p.MomentFormat != StateFormat.F32)
            {
                throw new InvalidOperationException($"'{p.Key}': packed moments are not saved by this trainer");
            }
            Add(p.Key + ".m", p.M);
            Add(p.Key + ".v", p.V);
            Add(p.Key + ".row_v", p.RowV);
            Add(p.Key + ".row_w", p.RowW);
        }
        SafetensorsWriter.Write(Path.Combine(partial, "optimizer.safetensors"), tensors, new Dictionary<string, string> { ["format"] = CheckpointFormat });
        var state = new JsonObject
        {
            ["format"] = CheckpointFormat,
            ["step"] = Step,
            ["epoch"] = Epoch,
            ["cursor"] = Cursor,
            ["tuning"] = _v.Tuning.ToString().ToLowerInvariant(),
            ["virtual_tokens"] = _v.Tokens,
            ["optimizer"] = _o.Optimizer.ToString().ToLowerInvariant(),
            ["loss"] = LastLoss,
            ["eval_loss"] = LastEval,
        };
        File.WriteAllText(Path.Combine(partial, "state.json"), state.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        if (Directory.Exists(dir))
        {
            Directory.Delete(dir, recursive: true);
        }
        Directory.Move(partial, dir);
        string latest = Path.Combine(_outDir, Trainer.LatestFile);
        File.WriteAllText(latest + ".tmp", new JsonObject { ["checkpoint"] = name, ["step"] = Step }.ToJsonString());
        File.Move(latest + ".tmp", latest, overwrite: true);
        foreach (string old in Directory.EnumerateDirectories(_outDir, "step-*"))
        {
            string n = Path.GetFileName(old);
            if (n != name && !n.EndsWith(".partial", StringComparison.Ordinal) && File.Exists(Path.Combine(old, "state.json")) &&
                IsOwnCheckpoint(old))
            {
                Directory.Delete(old, recursive: true);
            }
        }
        return dir;
    }

    private static bool IsOwnCheckpoint(string dir)
    {
        try
        {
            return JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "state.json")))?["format"]?.GetValue<string>() == CheckpointFormat;
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException or IOException)
        {
            return false;
        }
    }

    /// <summary>Whether <paramref name="checkpoint"/> is a virtual-token run's checkpoint.</summary>
    public static bool IsCheckpoint(string checkpoint) => IsOwnCheckpoint(checkpoint);

    /// <summary>The vectors saved in a checkpoint, to build the trainer of a resumed run over.</summary>
    public static VirtualTokenAdapter SavedAdapter(string checkpoint) => VirtualTokenAdapter.Load(checkpoint);

    /// <summary>Puts a checkpoint's optimiser state and data cursor back (the vectors came with <see cref="SavedAdapter"/>).
    /// Called before <see cref="Run"/>.</summary>
    public void Restore(string checkpoint)
    {
        var state = JsonNode.Parse(File.ReadAllText(Path.Combine(checkpoint, "state.json")))!.AsObject();
        if ((string?)state["format"] != CheckpointFormat)
        {
            throw new InvalidDataException($"{checkpoint} is not a virtual-token run's checkpoint");
        }
        if ((string?)state["tuning"] != _v.Tuning.ToString().ToLowerInvariant() || (int?)state["virtual_tokens"] != _v.Tokens)
        {
            throw new InvalidDataException($"{checkpoint} holds {(string?)state["tuning"]} tuning of {(int?)state["virtual_tokens"]} tokens, not this run's");
        }
        if ((string?)state["optimizer"] != _o.Optimizer.ToString().ToLowerInvariant())
        {
            throw new InvalidDataException($"{checkpoint} was trained with {(string?)state["optimizer"]}, not {_o.Optimizer.ToString().ToLowerInvariant()}");
        }
        Step = (int)state["step"]!;
        Epoch = (int)state["epoch"]!;
        Cursor = (int)state["cursor"]!;
        LastLoss = (double?)state["loss"];
        LastEval = (double?)state["eval_loss"];
        _order = null;
        using var file = SafetensorsFile.Open(Path.Combine(checkpoint, "optimizer.safetensors"));
        Tensor? Read(string key, int rows, int cols)
        {
            if (!file.Contains(key))
            {
                return null;
            }
            var values = file.DecodeF32(key);
            if (values.LongLength != (long)rows * cols)
            {
                throw new InvalidDataException($"{checkpoint}: '{key}' holds {values.LongLength} values, not {rows}×{cols}");
            }
            var t = _b.Alloc(rows, cols);
            _b.Upload(t, values);
            return t;
        }
        foreach (var p in _v.Parameters)
        {
            int m = p.Value.Rows, n = p.Value.Cols;
            p.M?.Dispose();
            p.V?.Dispose();
            p.RowV?.Dispose();
            p.RowW?.Dispose();
            p.M = Read(p.Key + ".m", m, n) ?? throw new InvalidDataException($"{checkpoint}: no first moment for '{p.Key}'");
            p.V = Read(p.Key + ".v", m, n);
            p.RowV = Read(p.Key + ".row_v", 1, m);
            p.RowW = Read(p.Key + ".row_w", 1, m);
        }
        _rowan = null;   // made again in Run, over the restored state
    }
}
