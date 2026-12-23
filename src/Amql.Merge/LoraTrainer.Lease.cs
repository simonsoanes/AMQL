using Amql.Inference;

namespace Amql.Merge;

// ── Training on a device engine, the trainer's own or one lent by its owner (docs/dynamic-prefix-learning-adapters.md,
// "GPU training") ───────────────────────────────────────────────────────────────────────────────────────────────
//
// The LoRAs being trained are loaded beside the engine's weights under a private name and run by a sequence of the
// trainer's own. Each example is one capturing pass on that sequence (GpuEngine.LoraPass): the forward pass, the
// head at f32, the loss and each row's argmax, and with a gradient asked for, the backward pass into the LoRA's
// device gradient buffers. Only each row's loss and argmax come back per pass, and the summed gradients once a
// step; Adam runs on the host (the factors are small) and UpdateLora writes the factors back before the next pass.
//
// An evaluation reads the same pass: a greedy decode reproduces the completion exactly when each row's argmax is
// its target (the decode's first steps are those rows' picks), and the first row where it is not is where the
// decode would go wrong. The decode itself runs only for a case that is not exact, and only where its output is
// wanted (LoraTrainOptions.DecodeMisses).
//
// Every piece of device work goes through the lease's Turn: one example's pass, one decode step, one read of the
// gradients. Between turns the engine is its owner's; nothing of the owner's is touched but the graphs SetLora drops.

/// <summary>An engine its owner serves from, lent to the trainer: every piece of device work goes through
/// <see cref="Turn"/>, one short piece at a time (one example's pass, one batch of evaluation rows), so the
/// owner's own work runs between them.</summary>
public sealed record LoraEngineLease(GpuEngine Engine, ComponentOpPlan Plan, Action<Action> Turn);

public static partial class LoraTrainer
{
    /// <summary>Train on a lent engine: no weights are loaded, nothing of the engine's is changed but the
    /// LoRA being trained (loaded beside the weights under a private name, on the trainer's own sequence,
    /// freed at the end) and that sequence.</summary>
    /// <remarks>What it trains over is whatever the engine's weights hold, LoRAs merged into them included.
    /// <paramref name="anchors"/> are prompts whose own reply, as the engine writes it now, is held. Cancellation is
    /// checked before each turn and throws <see cref="OperationCanceledException"/>; the LoRA and the sequence are
    /// freed on every way out.</remarks>
    public static LoraTrainReport Train(LoraEngineLease lease, IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval,
        LoraTrainOptions options, Action<object> log, CancellationToken cancel = default, IReadOnlyList<LoraExample>? anchors = null)
    {
        if (train.Count == 0)
            throw new MergeException("LoRA training needs at least one example");
        var layerIds = CheckPlan(lease.Plan, options, device: true);
        return TrainOnEngine(lease, layerIds, train, eval, options, log, anchors, new List<string>(), cancel);
    }

    private static LoraTrainReport TrainOnEngine(LoraEngineLease lease, List<int> layerIds, IReadOnlyList<LoraExample> train,
        IReadOnlyList<LoraExample> eval, LoraTrainOptions options, Action<object> log, IReadOnlyList<LoraExample>? anchors,
        List<string> notes, CancellationToken cancel)
    {
        if (lease.Engine.LoraTrainingRefusal is { } refusal)
            throw new MergeException($"the device engine cannot train a LoRA beside this model's weights: {refusal}");
        var rng = new Random(options.Seed);
        var loras = NewLoras(lease.Plan, layerIds, options, rng);
        notes.Add("the forward pass ran on the device engine, the LoRAs beside its weights as a server runs them, and the head, the loss and " +
                  "the backward pass on the device after it; losses are the engine's own, with the head at f32");
        log(new { kind = "device", gpu = true, engine = true,
            note = "forward and backward passes on the device engine, the LoRAs beside its weights; the optimiser on the host" });
        using var passes = new DevicePasses(lease, loras, options, cancel);
        return RunTraining(passes, loras, train, eval, anchors, options, log, rng, notes, cancel);
    }

    internal static List<LoraTargetWeights> DeviceTargets(IReadOnlyList<LoraLayer> loras) =>
        loras.Select(l => new LoraTargetWeights(l.Down.ObjectId, l.Down.TensorName, l.Hidden, l.Inter, l.Rank, l.Scale, l.A, l.B)).ToList();

    /// <summary>The passes on a device engine, each through the lease's turn.</summary>
    private sealed partial class DevicePasses : Passes, IDisposable
    {
        private readonly LoraEngineLease _lease;
        private readonly GpuEngine _engine;
        private readonly List<LoraLayer> _loras;
        private readonly LoraTrainOptions _options;
        private readonly CancellationToken _cancel;
        private DeviceLora? _lora;
        private GpuSequence? _seq;
        private LoraTraining? _work;
        private bool _pending;

        // ── The layers below the lowest LoRA layer, read once (GpuEngine.LoraLower.cs) ──
        //
        // Nothing below the lowest LoRA layer L depends on the factors, so the residual entering L is kept: for each
        // example's rows as one of its passes reads them (after its shared prefix, or whole), and for each shared
        // prefix. A pass that finds its rows kept starts at L; the first one runs every layer and keeps them. The
        // prefix's KV and state below L stay on the sequence under its mark: read again for new factors, the prefix
        // runs from its kept residual through layers L and up only (a rewind, then ResetFrom(L)), and the remainders
        // after it, from theirs, attend to the prefix's KV of layers L and up as just read. A greedy decode runs every
        // layer (its steps read the lower layers' KV of its own rows), from the mark or whole.
        private readonly int _lowerLayer = -1;   // L, or -1: every pass runs every layer
        private readonly string? _lowerWhy;
        private readonly Dictionary<(LoraExample, int), LoraLowerRows?> _rows = new();
        private readonly List<(int[] Tokens, LoraLowerRows? Rows)> _prefixRows = new();
        private long _lowerBytes, _lowerDevice;
        private int _lowerOver;
        private int[]? _lowerOf;   // the prefix whose KV and state below L the sequence holds under its mark

        public DevicePasses(LoraEngineLease lease, List<LoraLayer> loras, LoraTrainOptions options, CancellationToken cancel)
        {
            _lease = lease;
            _engine = lease.Engine;
            _loras = loras;
            _options = options;
            _cancel = cancel;
            int lowest = loras.Min(l => l.Layer);
            _lowerWhy = !options.KeepLowerLayers ? "not asked (KeepLowerLayers)" : _engine.LowerLayersRefusal(lowest);
            if (_lowerWhy is null)
                _lowerLayer = lowest;
            try
            {
                Turn(() =>
                {
                    _lora = _engine.LoadLora("lora-training-" + Guid.NewGuid().ToString("N"), DeviceTargets(loras));
                    _seq = _engine.NewSequence();
                    _engine.SetLora(_seq, _lora);
                    _work = _engine.BeginLoraTraining(_lora);
                    return 0;
                });
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private T Turn<T>(Func<T> work)
        {
            _cancel.ThrowIfCancellationRequested();
            T result = default!;
            _lease.Turn(() => result = work());
            return result;
        }

        // The factors as they are now: a step, a spike's undo, a gradient check and the best's restore all write
        // them in place on the host. A few hundred KiB at most; written to the device only when they changed since.
        private float[] Factors()
        {
            var all = new float[_loras.Sum(l => l.A.Length + l.B.Length)];
            int at = 0;
            foreach (var l in _loras)
            {
                l.A.CopyTo(all, at);
                at += l.A.Length;
                l.B.CopyTo(all, at);
                at += l.B.Length;
            }
            return all;
        }

        private void Sync(float[] now)
        {
            if (_uploaded is not null && _uploaded.AsSpan().SequenceEqual(now))
                return;
            _engine.UpdateLora(_lora!, DeviceTargets(_loras));
            _uploaded = now;
        }

        // ── The shared prefix ──
        //
        // The examples about to be read (Share) may begin with the same tokens: the system prompt and tools of one
        // static prefix, say. That prefix is read once on the trainer's sequence, in a turn of its own, with the
        // factors as they are, and marked (GpuEngine.Mark: the recurrent state copied aside; the KV rows before the
        // mark stay as they are while the sequence runs past it). Each sharer's pass is then a rewind to the mark
        // and a capturing pass over its remainder only, which reads the prefix's KV rows as the whole pass would
        // have written them. The KV of every layer above the lowest LoRA layer depends on the factors, so the prefix
        // is read again whenever they change (each step, a gradient check's probes): never reused across factors.
        // A rewind costs the recurrent state's copy; a fork of a prefix sequence would cost the prefix's KV copy and
        // a sequence per example, so the mark is the cheaper of the two.
        private int[]? _share;          // the prefix the examples being read share, or null
        private int[]? _marked;         // the prefix the sequence holds at its mark, or null
        private float[]? _markedWith;   // the factors that prefix was read with
        private float[]? _uploaded;     // the factors on the device

        public override int[] Share(IReadOnlyList<LoraExample> examples)
        {
            _share = _engine.BatchRefusal is null ? SharedPrefix(examples, _options.SharedPrefixMin) : null;
            var all = Enumerable.Range(0, examples.Count);
            return _share is { } s
                ? all.Where(i => SharesPrefix(examples[i].Prompt, s)).Concat(all.Where(i => !SharesPrefix(examples[i].Prompt, s))).ToArray()
                : all.ToArray();
        }

        // The tokens of the shared prefix the prompt begins with (read and marked with the factors as they are now,
        // if the sequence does not hold it already), or 0 to read the prompt whole.
        private int Prefix(int[] prompt, float[] now)
        {
            if (_share is not { } s || !SharesPrefix(prompt, s))
                return 0;
            if (_marked is null || !_marked.AsSpan().SequenceEqual(s) || !_markedWith.AsSpan().SequenceEqual(now))
            {
                _marked = null;
                int slot = _prefixRows.FindIndex(x => x.Tokens.AsSpan().SequenceEqual(s));
                var kept = slot >= 0 ? _prefixRows[slot].Rows : null;
                // Layers L and up only: the residual entering L kept, and the layers below held under the mark.
                bool upper = kept is { Filled: true } && _lowerOf is not null && _lowerOf.AsSpan().SequenceEqual(s);
                Turn(() =>
                {
                    Sync(now);
                    if (upper)
                    {
                        _engine.Rewind(_seq!);
                        _engine.ResetFrom(_seq!, _lowerLayer);
                        _engine.PrefillLower(_seq!, _work!, s, kept!, start: true);
                    }
                    else
                    {
                        ResetSeq();
                        if (slot < 0 && _lowerLayer >= 0)
                        {
                            kept = NewRows(s.Length);
                            _prefixRows.Add((s, kept));
                        }
                        if (kept is { Filled: false })
                            _engine.PrefillLower(_seq!, _work!, s, kept, start: false);
                        else
                            _engine.Prefill(_seq!, s);
                        _lowerOf = s;
                    }
                    _engine.Mark(_seq!);
                    return 0;
                });
                (_marked, _markedWith) = (s, now);
                PrefixReads++;
                if (upper)
                    UpperPrefixReads++;
            }
            SharedTokens += s.Length;
            return s.Length;
        }

        private LoraPassResult Pass(LoraExample e, double weight, bool grad)
        {
            var now = Factors();
            int p = Prefix(e.Prompt, now);
            var tokens = Tokens(e);
            return Turn(() =>
            {
                Sync(now);
                if (!_rows.TryGetValue((e, p), out var kept) && _lowerLayer >= 0)
                    _rows[(e, p)] = kept = NewRows(tokens.Length - p);
                bool start = kept is { Filled: true };
                if (start)
                    LowerStarts++;
                if (p > 0)
                {
                    _engine.Rewind(_seq!);
                }
                else
                {
                    _marked = null;   // the layers from L are written from row 0
                    if (start && _lowerOf is not null)
                        _engine.ResetFrom(_seq!, _lowerLayer);   // the layers below, and the mark, kept
                    else
                        ResetSeq();
                }
                return _engine.LoraPass(_seq!, _work!, tokens.AsSpan(p), e.Prompt.Length - 1 - p, e.Completion, weight, grad,
                    kept, start);
            });
        }

        private void ResetSeq()
        {
            _marked = null;
            _lowerOf = null;
            _engine.Reset(_seq!);
        }

        // Room for an example's or a prefix's rows, on the device while the device budget lasts, else in host memory;
        // none past the cap (that one is read through every layer, as without the cache).
        private LoraLowerRows? NewRows(int rows)
        {
            long bytes = (long)rows * _engine.ResidualWidth * 4;
            if (_lowerBytes + bytes > _options.LowerCacheBytes)
            {
                _lowerOver++;
                return null;
            }
            bool device = _lowerDevice + bytes <= _options.LowerCacheDeviceBytes;
            var r = _engine.NewLowerRows(_lowerLayer, rows, device);
            _lowerBytes += bytes;
            if (device)
                _lowerDevice += bytes;
            return r;
        }

        public override void Prepare(IReadOnlyList<LoraExample> train, IReadOnlyList<LoraExample> eval, Action<object> log, System.Diagnostics.Stopwatch sw)
        {
            log(new { kind = "prefix", layers = 0, examples = train.Count + eval.Count, seconds = sw.Elapsed.TotalSeconds });
            log(_lowerLayer >= 0
                ? new { kind = "lower", kept = true, layer = _lowerLayer, reason = (string?)null }
                : new { kind = "lower", kept = false, layer = _loras.Min(l => l.Layer), reason = _lowerWhy });
        }

        public override object? Lower => _lowerLayer < 0 ? null : new
        {
            layer = _lowerLayer, rows = _rows.Values.Count(r => r is not null) + _prefixRows.Count(x => x.Rows is not null),
            bytes = _lowerBytes, deviceBytes = _lowerDevice, over = _lowerOver, starts = LowerStarts, upperPrefixReads = UpperPrefixReads,
        };

        public override (double Loss, int Rows) LossAndGrad(bool evalSet, int index, LoraExample e, List<(float[] A, float[] B)>? grads, double weight)
        {
            var result = Pass(e, weight, grads is not null);
            _pending |= grads is not null;
            return (result.Loss, e.Completion.Length);
        }

        public override void EndGrads(List<(float[] A, float[] B)> grads)
        {
            if (!_pending)
                return;
            var device = Turn(() =>
            {
                var read = _engine.ReadLoraGrads(_work!);
                _engine.ClearLoraGrads(_work!);
                return read;
            });
            _pending = false;
            for (int i = 0; i < _loras.Count; i++)
            {
                var (a, b) = device[_loras[i].Layer];
                for (int j = 0; j < a.Length; j++)
                    grads[i].A[j] += a[j];
                for (int j = 0; j < b.Length; j++)
                    grads[i].B[j] += b[j];
            }
        }

        public override List<LoraEvalCase> Evaluate(IReadOnlyList<LoraExample> examples, bool evalSet, bool decodeMisses)
        {
            var cases = new LoraEvalCase[examples.Count];
            foreach (int i in Share(examples))
            {
                var e = examples[i];
                var result = Pass(e, 1.0, false);
                Evaluations++;
                double loss = result.Loss / e.Completion.Length;
                if (!_options.Decode)
                {
                    cases[i] = new LoraEvalCase(e.Id, false, loss, 0, []);   // the loss alone, as managed mode reports it
                    continue;
                }
                int firstWrong = result.FirstWrong(e.Completion);
                var output = firstWrong < 0 ? e.Completion.ToArray()
                    : decodeMisses && _options.DecodeMisses ? Greedy(e.Prompt, e.Completion.Length + _options.ExtraDecodeTokens, _options.StopTokens)
                    : [];
                cases[i] = new LoraEvalCase(e.Id, firstWrong < 0, loss, firstWrong, output);
            }
            return cases.ToList();
        }

        public override bool DecodesMissesLater => true;

        public override List<LoraEvalCase> DecodeMisses(IReadOnlyList<LoraExample> examples, List<LoraEvalCase> cases)
        {
            if (!_options.Decode || !_options.DecodeMisses)
                return cases;
            return cases.Select((c, i) => c.Exact || c.Output.Length > 0 ? c
                : c with { Output = Greedy(examples[i].Prompt, examples[i].Completion.Length + _options.ExtraDecodeTokens, _options.StopTokens) }).ToList();
        }

        /// <summary>A greedy decode on the trainer's sequence with the LoRAs as they are now: the prompt in one
        /// turn, each token after in one.</summary>
        public override int[] Greedy(int[] prompt, int max, IReadOnlySet<int>? stop)
        {
            Decodes++;
            var output = new List<int>(max);
            // From the shared prefix's mark where the prompt begins with it: the decode's prefill reads the rest.
            var now = Factors();
            int p = Prefix(prompt, now);
            var logits = Turn(() =>
            {
                Sync(now);
                if (p > 0)
                {
                    _engine.Rewind(_seq!);
                    return _engine.Prefill(_seq!, prompt.AsSpan(p));   // every layer: the steps read the lower layers' KV of these rows
                }
                ResetSeq();
                return _engine.Prefill(_seq!, prompt);
            });
            while (output.Count < max)
            {
                int next = ArgMax(logits);
                output.Add(next);
                if (stop is not null && stop.Contains(next))
                    break;
                if (output.Count < max)
                    logits = Turn(() => _engine.Step(new[] { _seq! }, new[] { next })[0]);
            }
            return output.ToArray();
        }

        /// <summary>Leaves the engine as it was found: the sequence released, the training scratch and the LoRA
        /// freed. Not cancellable.</summary>
        public void Dispose()
        {
            if (_lora is null && _seq is null && _work is null)
                return;
            var errors = new List<Exception>();
            _lease.Turn(() =>
            {
                void Try(Action a)
                {
                    try
                    {
                        a();
                    }
                    catch (Exception e)
                    {
                        errors.Add(e);
                    }
                }
                foreach (var r in _rows.Values.Concat(_prefixRows.Select(x => x.Rows)))
                {
                    if (r is not null)
                        Try(() => _engine.FreeLowerRows(r));
                }
                if (_seq is { } seq)
                {
                    Try(() => _engine.SetLora(seq, null));
                    Try(() => _engine.Release(seq));
                }
                if (_work is { } work)
                    Try(() => _engine.EndLoraTraining(work));
                if (_lora is { } lora)
                    Try(() => _engine.FreeLora(lora));
            });
            _seq = null;
            _work = null;
            _lora = null;
            _rows.Clear();
            _prefixRows.Clear();
            if (errors.Count > 0)
                throw new AggregateException("freeing the trainer's LoRA and sequence on the engine", errors);
        }
    }
}
