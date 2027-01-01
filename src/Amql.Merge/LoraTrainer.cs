using System.Diagnostics;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Merge;

/// <summary>One supervised example: the prompt the model reads and the
/// completion it should write. Loss is taken on the completion only.</summary>
public sealed record LoraExample(string Id, int[] Prompt, int[] Completion);

public sealed record LoraTrainOptions
{
    /// <summary>Decoder layers whose FFN down-projection gets a LoRA (a dense FFN's, or a
    /// routed FFN's shared expert's: <see cref="LoraTrainer.SiteOf"/>). Null means the last
    /// layer only, whose gradient is exact.</summary>
    public IReadOnlyList<int>? Layers { get; init; }
    public int Rank { get; init; } = 8;
    public double Alpha { get; init; } = 16;
    public double LearningRate { get; init; } = 2e-3;
    public int Steps { get; init; } = 60;
    public int EvalEvery { get; init; } = 10;

    /// <summary>Once the training loss is under <see cref="TargetLoss"/>, an evaluation (which can stop the run)
    /// happens at most every this many steps, besides those every <see cref="EvalEvery"/> and at the last step. 1,
    /// the default, evaluates after every step under the target; a large set wants more, since each evaluation reads
    /// every example again.</summary>
    public int TargetEvalGap { get; init; } = 1;
    public double ClipNorm { get; init; } = 1.0;
    public double WeightDecay { get; init; }

    /// <summary>What steps the factors: Rowan by default (2027-01-01; it ended below Adam at each of four rates on a small
    /// model, docs/server.md), Adam when asked for. A LoRA run keeps no optimiser state to resume.</summary>
    public LoraOptimizer Optimizer { get; init; } = LoraOptimizer.Rowan;

    /// <summary>Rowan's per-row trust cap, 0 for none (the default here). The full trainer's 0.01 holds a row's change to
    /// 1% of its norm over a floor of 0.01: a LoRA's B starts at zero, so the cap would hold its first steps to 1e-4 an
    /// element whatever the rate.</summary>
    public double RowanTrust { get; init; }
    public int Seed { get; init; } = 1234;

    /// <summary>Stop once the mean training loss is below this, every training
    /// example decodes exactly, and an evaluation has confirmed it.</summary>
    public double TargetLoss { get; init; } = 0.02;

    /// <summary>Undo a step that raised the loss by more than this factor and
    /// halve the learning rate: a cheap trust region for tiny datasets.</summary>
    public double SpikeFactor { get; init; } = 1.5;

    /// <summary>Directional finite-difference checks of the gradient, per
    /// layer, at the first step. 0 turns them off.</summary>
    public int GradChecks { get; init; } = 2;

    /// <summary>Examples per step, drawn without replacement and reshuffled each
    /// epoch. 0 takes the whole set every step (the default, for tiny sets).</summary>
    public int BatchSize { get; init; }

    /// <summary>Return the adapter as it was at the evaluation with the lowest eval
    /// loss, not as it ends: early stopping without having to guess the step.</summary>
    public bool KeepBest { get; init; }

    /// <summary>Greedy-decode each example at every evaluation, to check exact
    /// reproduction. Off, evaluations report the loss alone, which is far cheaper
    /// on long general-text completions where exactness is not the aim.</summary>
    public bool Decode { get; init; } = true;

    /// <summary>Device mode (<see cref="DeviceForward"/>, or a lent engine): exactness and the first wrong token come
    /// from the teacher-forced pass that gives the loss (each row's argmax is what a greedy decode would pick there,
    /// so the decode reproduces the completion exactly when every row's is its target), with no decode at all. A case
    /// that is exact reports the completion as its output. With this on (the default), a case that is not exact is
    /// greedy-decoded for its output at the evaluations a report keeps (before training, and the last one, or the
    /// kept best); the evaluations between decode nothing and report an empty output. Off, nothing is decoded.
    /// With <see cref="Decode"/> off nothing is checked, as in managed mode. Managed mode ignores it: there
    /// <see cref="Decode"/> decodes every case at every evaluation.</summary>
    public bool DecodeMisses { get; init; } = true;

    /// <summary>How many training examples (the first ones) an evaluation reads besides the held-out set; null reads
    /// them all, or the first 64 with minibatches. 0 reads none: the run then stops on <see cref="StopWhen"/> or at
    /// the last step only, and <see cref="LoraTrainReport.FinalLoss"/> is the last step's training loss.</summary>
    public int? TrainView { get; init; }

    /// <summary>Asked at each evaluation after a step, with the held-out cases as that evaluation found them: true
    /// ends the run there. The evaluation it stopped at is the one the report keeps and the factors it returns, with
    /// <see cref="KeepBest"/> or without (it was judged good enough; an earlier best is not gone back to).</summary>
    public Func<LoraStopCheck, bool>? StopWhen { get; init; }

    /// <summary>Device mode: the examples a step or an evaluation reads, when the tokens they begin with are the same
    /// for at least this many (and at least two examples share them), read that prefix once with the factors as they
    /// are and each example's remainder after it, instead of every example whole. <c>int.MaxValue</c> reads every
    /// example whole. The default, 64, is well below where the remainder's own cost dominates; a shorter shared
    /// prefix saves too little to be worth the extra pass.</summary>
    public int SharedPrefixMin { get; init; } = 64;

    /// <summary>Device mode: keep the residual entering the lowest LoRA layer for each example's rows and each shared
    /// prefix, read once, so later passes run only the layers from there up (GpuEngine.LoraLower.cs). Refused, with
    /// the reason logged, where the engine's plan does not allow it.</summary>
    public bool KeepLowerLayers { get; init; } = true;

    /// <summary>The most bytes of kept residual rows (rows × hidden × streams × 4): an example or prefix past it is
    /// read through every layer, as without the cache.</summary>
    public long LowerCacheBytes { get; init; } = 4L << 30;

    /// <summary>Of <see cref="LowerCacheBytes"/>, how much is kept on the device; the rest is in host memory and
    /// uploaded for each pass that starts from it.</summary>
    public long LowerCacheDeviceBytes { get; init; } = 512L << 20;

    public IReadOnlySet<int>? StopTokens { get; init; }
    public int ExtraDecodeTokens { get; init; } = 8;

    /// <summary>Tokens of its own reply the base model writes for each anchor
    /// prompt. Anchors hold the model to what it already did there.</summary>
    public int AnchorTokens { get; init; } = 40;

    /// <summary>Weight of an anchor row against a training row in the loss.</summary>
    public double AnchorWeight { get; init; } = 1.0;

    /// <summary>How the frozen weights are held (<see cref="LoraTrainer.ChooseWorkingSet"/>): null chooses
    /// resident f32 when it fits the memory budget, else the lean set (weights as stored); a value asks for one,
    /// refused when it does not fit.</summary>
    public WeightWorkingSet? WorkingSet { get; init; }

    /// <summary>Train on the device engine, with the LoRAs beside its weights as a server runs them
    /// (LoraTrainer.Lease.cs): the forward pass at the engine's precision, then the head at f32, the loss, and the
    /// backward pass to each LoRA's gradient on the device too (GpuEngine.LoraGrad.cs), far faster on a large model.
    /// The managed runtime is not opened. Off, the managed runtime runs it all (exact, cached below the first LoRA
    /// layer).</summary>
    public bool DeviceForward { get; init; }

    /// <summary>EXPERIMENT (LoraTrainer.Solve.cs), device mode only: before the first step, the factors are solved in
    /// closed form against a teacher (ridge regression per site, truncated to the rank), and the steps start from
    /// there. Null, the default, starts from the usual zero update.</summary>
    public LoraSolveOptions? Solve { get; init; }
}

/// <summary>A rank-r update ΔW = scale · B · A on one down-projection.</summary>
public sealed class LoraLayer
{
    public required int Layer { get; init; }
    public required OperandRef Down { get; init; }
    public required int Hidden { get; init; }
    public required int Inter { get; init; }
    public required int Rank { get; init; }
    public required double Scale { get; init; }
    /// <summary>r × inter, row-major.</summary>
    public required float[] A { get; init; }
    /// <summary>hidden × r, row-major.</summary>
    public required float[] B { get; init; }

    public float[] Delta()
    {
        var delta = new float[Hidden * Inter];
        for (int h = 0; h < Hidden; h++)
        {
            var row = delta.AsSpan(h * Inter, Inter);
            for (int k = 0; k < Rank; k++)
            {
                float b = (float)(Scale * B[h * Rank + k]);
                if (b == 0f)
                    continue;
                var a = A.AsSpan(k * Inter, Inter);
                for (int i = 0; i < Inter; i++)
                    row[i] += b * a[i];
            }
        }
        return delta;
    }
}

public sealed record LoraEvalCase(string Id, bool Exact, double Loss, int FirstWrong, int[] Output);

/// <summary>What <see cref="LoraTrainOptions.StopWhen"/> is asked about: an evaluation after <see cref="Step"/>, its
/// held-out cases (<see cref="Cases"/>, in the order of <see cref="Examples"/>), and <see cref="Output"/>, which gives a
/// case's greedy decode (the completion for an exact case; for a miss, decoded on first asking with the factors the
/// evaluation read, then kept: the report reuses it).</summary>
public sealed class LoraStopCheck(int step, double trainLoss, IReadOnlyList<LoraExample> examples, IReadOnlyList<LoraEvalCase> cases,
    Func<int, int[]> output)
{
    public int Step { get; } = step;
    public double TrainLoss { get; } = trainLoss;
    public IReadOnlyList<LoraExample> Examples { get; } = examples;
    public IReadOnlyList<LoraEvalCase> Cases { get; } = cases;
    public int[] Output(int index) => output(index);

    /// <summary>Set by the check when it returns true: why, for the log and the report.</summary>
    public string? Reason { get; set; }
}

public sealed record LoraTrainReport(
    IReadOnlyList<LoraLayer> Layers,
    int StepsRun,
    double InitialLoss,
    double FinalLoss,
    IReadOnlyList<LoraEvalCase> TrainBefore,
    IReadOnlyList<LoraEvalCase> TrainAfter,
    IReadOnlyList<LoraEvalCase> EvalBefore,
    IReadOnlyList<LoraEvalCase> EvalAfter,
    IReadOnlyList<string> Notes)
{
    /// <summary>Why <see cref="LoraTrainOptions.StopWhen"/> ended the run (at <see cref="StepsRun"/>), or null.</summary>
    public string? StopReason { get; init; }
}

/// <summary>
/// LoRA training on FFN down-projections, without an autograd engine: a dense
/// FFN's, or a routed FFN's shared expert's (<see cref="SiteOf"/>).
/// <para>
/// The forward pass is the runtime's own and exact. The backward pass runs
/// through the output head and the final norm (or a multi-stream residual's
/// final read) exactly, giving the loss gradient on the last residual, and from
/// it the gradient on the layer's FFN output: through a multi-stream residual's
/// write gates, and times the shared expert's gate where the LoRA sits on one. For the LAST layer's down-projection that is
/// the whole chain, so its gradient is exact. For an earlier layer it is the
/// direct residual path: the update's effect on the layers above is ignored.
/// The trainer measures how good that is (a directional finite-difference
/// check per layer, logged) rather than assuming it, and the loss it reports
/// and acts on is always the exact forward loss.
/// </para>
/// <para>
/// Layers below the first LoRA layer never change, so their output is computed
/// once per example and cached; each step runs only the layers from there up,
/// and the head only on the rows that predict the completion.
/// </para>
/// <para>
/// LoRAs to train over (<c>over</c>) are frozen and enter the forward pass as
/// serving puts them in: <see cref="LoraAdapter.Compose"/> at weight 1, added
/// to the stored weights as the runtime loads them. Every weight the trainer
/// reads comes from that runtime, so the backward pass is the same formula
/// over those weights, and nothing is ever written back to them.
/// </para>
/// </summary>
public static partial class LoraTrainer
{
    public static LoraTrainReport Train(
        Vindex3Container container,
        string componentId,
        IReadOnlyList<LoraExample> train,
        IReadOnlyList<LoraExample> eval,
        LoraTrainOptions options,
        Action<object> log,
        IReadOnlyList<LoraExample>? anchors = null,
        IReadOnlyList<LoraAdapter>? over = null)
    {
        if (train.Count == 0)
            throw new MergeException("LoRA training needs at least one example");

        using var store = container.CreateOperandStore();
        var overPatch = OverPatch(over, store);
        var plan = Planner.Plan(container, componentId, store);
        var layerIds = CheckPlan(plan, options, options.DeviceForward);
        var notes = new List<string>();
        if (over is { Count: > 0 })
        {
            log(new { kind = "over", loras = over.Select(o => new { o.Name, o.Dir, targets = o.Targets.Select(t => t.Key).ToArray() }).ToArray() });
            notes.Add($"trained over {string.Join(", ", over.Select(o => o.Name))}, each at weight 1, merged into the weights as serving merges them");
        }

        if (options.DeviceForward)
        {
            // The engine alone: the stored weights with the over-LoRAs merged as serving merges them, and no managed
            // runtime beside it.
            using var engine = GpuEngine.TryCreate(plan, new WeightLoader(store, overPatch), out var why)
                ?? throw new MergeException($"the device engine does not run this model here ({why}): train without --device");
            if (over is { Count: > 0 })
                notes.Add("device mode: the engine loads every weight at its start, so whether the forward pass reads each over-LoRA target is not checked");
            return TrainOnEngine(new LoraEngineLease(engine, plan, a => a()), layerIds, train, eval, options, log, anchors, notes, CancellationToken.None);
        }

        var workingSet = ChooseWorkingSet(container, plan, train.Concat(eval), anchors, options, ComputeBudget.MemoryBudgetBytes, log);
        var rng = new Random(options.Seed);
        var loras = NewLoras(plan, layerIds, options, rng);
        var session = OpenSession(plan, store, overPatch, loras, workingSet);
        var rt = session.Runtime;
        log(new { kind = "device", gpu = CudaShim.Enabled, engine = false, note = CudaShim.Enabled
            ? "managed path, GEMMs on the GPU; the LoRA path in f32"
            : "managed path on the CPU" });
        // Every tensor an over-LoRA updates must be one the forward pass reads; one it never
        // reads would be left out of training without a word. Decided at the end over the whole run.
        var read = new HashSet<string>(StringComparer.Ordinal);
        if (overPatch is not null)
            rt.Weights.LoadTrace = (objectId, tensor, _, _) =>
            {
                lock (read)
                    read.Add(objectId + "/" + tensor);
            };
        try
        {
            var passes = new ManagedPasses(session, plan, layerIds[0], loras, options);
            var report = RunTraining(passes, loras, train, eval, anchors, options, log, rng, notes, CancellationToken.None);
            if (overPatch is not null)
            {
                // Over everything the run read (prefix, every step, every evaluation): an over-LoRA target the forward
                // pass never reads is refused, never silently left out.
                var unread = overPatch.Entries.Select(e => e.Key).Where(k => !read.Contains(k)).ToList();
                if (unread.Count > 0)
                    throw new MergeException("--over: the forward pass never reads " + string.Join(", ", unread) +
                        ", so training cannot include that update (" + string.Join(", ", over!.Where(o => o.Targets.Any(t => unread.Contains(t.Key))).Select(o => o.Name)) + ")");
            }
            return report;
        }
        finally
        {
            rt.FfnAdapter = null;
            rt.Weights.LoadTrace = null;
            session.Dispose();
        }
    }

    /// <summary>The LoRA layers <paramref name="options"/> asks for, checked against the plan: an output head
    /// without softcapping, an RMSNorm final norm (or a multi-stream final read), a site at each layer, and for the
    /// managed pass, which restarts from a cached residual without the token ids, no n-gram embedding at or above
    /// the first LoRA layer.</summary>
    internal static List<int> CheckPlan(ComponentOpPlan plan, LoraTrainOptions options, bool device)
    {
        if (plan.Output is not { } output)
            throw new MergeException("the model has no output head");
        if (output.LogitSoftcapping is not null)
            throw new MergeException("logit softcapping is not supported by the LoRA trainer's backward pass");
        if (plan.FinalMixer is null && plan.RequireFinalNorm("LoRA training").Kind != NormType.RmsNorm)
            throw new MergeException("the LoRA trainer's backward pass needs an RMSNorm final norm");

        int n = plan.Layers.Count;
        var layerIds = (options.Layers ?? new[] { n - 1 }).Distinct().OrderBy(l => l).ToList();
        foreach (var l in layerIds)
        {
            if (l < 0 || l >= n)
                throw new MergeException($"layer {l} is outside [0, {n})");
            if (SiteOf(plan, l, out var why) is null)
                throw new MergeException($"layer {l} has no dense FFN or shared expert reaching the residual directly: {why}");
        }
        // The layers from the first LoRA layer up run again on each step from the cached residual, without the
        // token ids an n-gram embedding reads. (The device engine reads every example whole, ids and all.)
        for (int l = layerIds[0]; l < n && !device; l++)
            if (plan.Layers[l].Ngram is not null)
                throw new MergeException($"layer {l} reads token ids (an n-gram embedding), which the trainer does not give the " +
                    $"layers it runs again from layer {layerIds[0]}: put every LoRA above layer {l}");
        return layerIds;
    }

    /// <summary>The LoRAs as training starts them: Kaiming-uniform A from <paramref name="rng"/>, zero B, so each
    /// adapter starts as the identity.</summary>
    internal static List<LoraLayer> NewLoras(ComponentOpPlan plan, IReadOnlyList<int> layerIds, LoraTrainOptions options, Random rng)
    {
        int hidden = plan.HiddenSize;
        return layerIds.Select(l =>
        {
            var dense = Site(plan, l).Ffn;
            int inter = dense.IntermediateSize;
            var a = new float[options.Rank * inter];
            double bound = Math.Sqrt(3.0 / inter);
            for (int i = 0; i < a.Length; i++)
                a[i] = (float)((rng.NextDouble() * 2 - 1) * bound);
            return new LoraLayer
            {
                Layer = l, Down = dense.Down, Hidden = hidden, Inter = inter, Rank = options.Rank,
                Scale = options.Alpha / options.Rank, A = a, B = new float[hidden * options.Rank],
            };
        }).ToList();
    }

    /// <summary>
    /// The training run itself, over whichever passes run it (managed or on a device engine): anchors, the
    /// evaluations before, the steps (minibatches, the spike guard, the gradient check at step 1, Adam), the
    /// evaluations between and the stop, and the adapter kept at its best evaluation where asked.
    /// </summary>
    private static LoraTrainReport RunTraining(Passes passes, List<LoraLayer> loras, IReadOnlyList<LoraExample> train,
        IReadOnlyList<LoraExample> eval, IReadOnlyList<LoraExample>? anchors, LoraTrainOptions options, Action<object> log,
        Random rng, List<string> notes, CancellationToken cancel)
    {
        var sw = Stopwatch.StartNew();
        // Anchors: the base model's own replies become targets, so the
        // adapter learns the new behaviour without unlearning the old.
        var weights = Enumerable.Repeat(1.0, train.Count).ToList();
        if (anchors is { Count: > 0 })
        {
            var own = anchors.Select(a => new LoraExample("anchor:" + a.Id, a.Prompt,
                passes.Greedy(a.Prompt, options.AnchorTokens, options.StopTokens))).ToList();
            foreach (var a in own)
                log(new { kind = "anchor", id = a.Id, tokens = a.Completion.Length });
            train = train.Concat(own).ToList();
            weights.AddRange(own.Select(_ => options.AnchorWeight));
            log(new { kind = "anchors", count = own.Count, seconds = sw.Elapsed.TotalSeconds });
        }
        passes.Prepare(train, eval, log, sw);

        // With minibatches the train set can be large; the train-side evaluation then
        // reads its first 64 examples only, unless TrainView says how many.
        var trainView = options.TrainView is int view ? train.Take(Math.Max(0, view)).ToList()
            : options.BatchSize > 0 ? train.Take(64).ToList() : train.ToList();
        bool decodeKept = options.DecodeMisses;
        var trainBefore = passes.Evaluate(trainView, false, decodeKept);
        var evalBefore = passes.Evaluate(eval, true, decodeKept);
        // LoadTrace stays on across the whole run: an over-LoRA's target may be read only by some steps (a routed
        // expert, say), so the "never reads" decision is made at the end over everything training read, not here.
        LogEval(log, 0, "train", trainBefore);
        LogEval(log, 0, "eval", evalBefore);

        double bestEval = double.PositiveInfinity;
        (int Step, List<(float[] A, float[] B)> Weights, List<LoraEvalCase> Train, List<LoraEvalCase> Eval)? best = null;
        var order = Enumerable.Range(0, train.Count).ToArray();
        int cursor = order.Length;
        IEnumerable<int> NextBatch()
        {
            if (options.BatchSize <= 0 || options.BatchSize >= train.Count)
                return order.OrderBy(i => i).ToArray();
            var batch = new int[options.BatchSize];
            for (int b = 0; b < batch.Length; b++)
            {
                if (cursor >= order.Length)
                {
                    rng.Shuffle(order);
                    cursor = 0;
                }
                batch[b] = order[cursor++];
            }
            return batch;
        }
        var adamM = loras.Select(l => (A: new float[l.A.Length], B: new float[l.B.Length])).ToList();
        // The second moment: Adam's an element, Rowan's a row (A has a row a rank, B a row an output), with the rows' norms.
        bool rowan = options.Optimizer == LoraOptimizer.Rowan;
        var adamV = loras.Select(l => rowan ? (A: new float[l.Rank], B: new float[l.Hidden]) : (A: new float[l.A.Length], B: new float[l.B.Length])).ToList();
        var rowW2 = rowan ? loras.Select(l => (A: RowSquares(l.A, l.Rank), B: RowSquares(l.B, l.Hidden))).ToList() : null;
        double lr = options.LearningRate;
        double initialLoss = double.NaN, lastLoss = double.NaN;
        var stepLoss = new Dictionary<int, double>();
        string? stopReason = null;
        int step = 0, adamT = 0, lastEval = 0;
        // Whether trainAfter and evalAfter were taken with the factors as they are now.
        bool evaluatedNow = true;
        List<(float[] A, float[] B)>? snapshot = null;
        List<LoraEvalCase> trainAfter = trainBefore, evalAfter = evalBefore;

        // An evaluation after step `at` (0: after a closed-form solve) with the training loss `loss`: the best kept,
        // the stop check asked. True when the run stops there.
        bool EvaluateAt(int at, double loss)
        {
            trainAfter = passes.Evaluate(trainView, false, false);
            evalAfter = passes.Evaluate(eval, true, false);
            lastEval = at;
            evaluatedNow = true;
            LogEval(log, at, "train", trainAfter);
            LogEval(log, at, "eval", evalAfter);
            if (options.KeepBest && evalAfter.Count > 0 && evalAfter.Average(c => c.Loss) < bestEval)
            {
                bestEval = evalAfter.Average(c => c.Loss);
                best = (at, loras.Select(l => (A: (float[])l.A.Clone(), B: (float[])l.B.Clone())).ToList(), trainAfter, evalAfter);
            }
            if (options.StopWhen is { } stopWhen && eval.Count > 0)
            {
                // Misses decoded on the check's asking, with the factors this evaluation read, are kept.
                var decoded = new Dictionary<int, int[]>();
                var cases = evalAfter;
                int[] Output(int i)
                {
                    if (cases[i].Exact || cases[i].Output.Length > 0 || !passes.DecodesMissesLater || !options.Decode || !options.DecodeMisses)
                        return cases[i].Output;
                    if (!decoded.TryGetValue(i, out var o))
                        decoded[i] = o = passes.Greedy(eval[i].Prompt, eval[i].Completion.Length + options.ExtraDecodeTokens, options.StopTokens);
                    return o;
                }
                var check = new LoraStopCheck(at, loss, eval, cases, Output);
                bool stop = stopWhen(check);
                if (decoded.Count > 0)
                {
                    evalAfter = cases.Select((c, i) => decoded.TryGetValue(i, out var o) ? c with { Output = o } : c).ToList();
                    if (best is { } b && b.Step == at)
                        best = b with { Eval = evalAfter };
                }
                if (stop)
                {
                    stopReason = check.Reason ?? "the stop check was met";
                    log(new { kind = "stop", step = at, reason = stopReason, decodes = decoded.Count });
                    return true;
                }
            }
            if (loss < options.TargetLoss && trainAfter.Count > 0 && trainAfter.All(c => c.Exact))
            {
                log(new { kind = "stop", step = at, reason = "target loss reached and every training example decodes exactly" });
                return true;
            }
            return false;
        }

        // EXPERIMENT: the factors solved in closed form first (LoraTrainer.Solve.cs), evaluated as step 0.
        bool stopped = false;
        if (options.Solve is { } solve)
        {
            var t0 = Stopwatch.GetTimestamp();
            passes.Solve(train, loras, solve, log);
            log(new { kind = "solved", seconds = Stopwatch.GetElapsedTime(t0).TotalSeconds });
            stopped = EvaluateAt(0, double.NaN);
        }
        for (step = stopped ? 0 : 1; !stopped && step <= options.Steps; step++)
        {
            cancel.ThrowIfCancellationRequested();
            var t0 = Stopwatch.GetTimestamp();
            var grads = loras.Select(l => (A: new float[l.A.Length], B: new float[l.B.Length])).ToList();
            double loss = 0;
            double rowsTotal = 0;
            var batch = NextBatch().ToArray();
            var perExample = new double[batch.Length];
            // Read in the order the passes ask (a shared prefix's sharers first); logged in the batch's order.
            foreach (int b in passes.Share(batch.Select(e => train[e]).ToList()))
            {
                int e = batch[b];
                var (exLoss, rows) = passes.LossAndGrad(false, e, train[e], grads, weights[e]);
                loss += exLoss * weights[e];
                rowsTotal += rows * weights[e];
                perExample[b] = exLoss / rows;
            }
            passes.EndGrads(grads);
            loss /= rowsTotal;
            foreach (var g in grads)
            {
                Scale(g.A, 1.0 / rowsTotal);
                Scale(g.B, 1.0 / rowsTotal);
            }
            if (step == 1)
                initialLoss = loss;

            // A step that made things much worse is undone, and the rate halved.
            // Minibatch losses vary batch to batch, so the spike guard is for full batches only.
            if (options.BatchSize <= 0 && !double.IsNaN(lastLoss) && loss > lastLoss * options.SpikeFactor && snapshot is not null)
            {
                lr /= 2;
                for (int i = 0; i < loras.Count; i++)
                {
                    Array.Copy(snapshot[i].A, loras[i].A, loras[i].A.Length);
                    Array.Copy(snapshot[i].B, loras[i].B, loras[i].B.Length);
                }
                evaluatedNow = false;
                snapshot = null;
                log(new { kind = "spike", step, loss, previous = lastLoss, lr, action = "undone, rate halved" });
                continue;
            }
            snapshot = loras.Select(l => (A: (float[])l.A.Clone(), B: (float[])l.B.Clone())).ToList();

            if (step == 1 && options.GradChecks > 0)
                GradCheck(passes, train, loras, grads, options.GradChecks, rng, log);

            double gradNorm = Math.Sqrt(grads.Sum(g => SumSq(g.A) + SumSq(g.B)));
            double clip = gradNorm > options.ClipNorm ? options.ClipNorm / gradNorm : 1.0;
            adamT++;
            double b1 = 0.9, b2 = rowan ? 0.95 : 0.999, eps = 1e-8;   // each as its own defaults
            double c1 = 1 - Math.Pow(b1, adamT), c2 = 1 - Math.Pow(b2, adamT);
            for (int i = 0; i < loras.Count; i++)
            {
                if (rowW2 is not null)
                {
                    RowanStep(loras[i].A, grads[i].A, adamM[i].A, adamV[i].A, rowW2[i].A, loras[i].Rank, lr, clip, b1, b2, c1, c2, eps, options.RowanTrust, options.WeightDecay);
                    RowanStep(loras[i].B, grads[i].B, adamM[i].B, adamV[i].B, rowW2[i].B, loras[i].Hidden, lr, clip, b1, b2, c1, c2, eps, options.RowanTrust, options.WeightDecay);
                    continue;
                }
                AdamStep(loras[i].A, grads[i].A, adamM[i].A, adamV[i].A, lr, clip, b1, b2, eps, c1, c2, options.WeightDecay);
                AdamStep(loras[i].B, grads[i].B, adamM[i].B, adamV[i].B, lr, clip, b1, b2, eps, c1, c2, options.WeightDecay);
            }
            evaluatedNow = false;
            lastLoss = loss;
            stepLoss[step] = loss;
            double seconds = Stopwatch.GetElapsedTime(t0).TotalSeconds;
            log(new
            {
                kind = "step", step, loss, lr, gradNorm, clipped = clip < 1,
                deltaNorm = loras.Select(l => Math.Sqrt(SumSq(l.Delta()))).ToArray(),
                perExample, seconds,
            });

            // Under the target, at most every TargetEvalGap steps: each evaluation reads every example again.
            bool evalNow = step % options.EvalEvery == 0 || step == options.Steps
                || (loss < options.TargetLoss && step - lastEval >= Math.Max(1, options.TargetEvalGap));
            if (evalNow && EvaluateAt(step, loss))
                break;
        }
        int stepsRun = Math.Min(step, options.Steps);
        // A run the stop check ended keeps what it judged good enough, not an earlier best.
        int keptStep = stepsRun;
        if (stopReason is null && best is { } kept && kept.Step != stepsRun)
        {
            for (int i = 0; i < loras.Count; i++)
            {
                Array.Copy(kept.Weights[i].A, loras[i].A, loras[i].A.Length);
                Array.Copy(kept.Weights[i].B, loras[i].B, loras[i].B.Length);
            }
            (trainAfter, evalAfter) = (kept.Train, kept.Eval);
            evaluatedNow = true;
            log(new { kind = "best", step = kept.Step, evalLoss = bestEval, note = "the adapter is returned as it was at this step" });
            keptStep = kept.Step;
        }
        if (decodeKept && passes.DecodesMissesLater)
        {
            // What the kept evaluation's misses say instead, decoded with the factors that evaluation read (evaluated
            // again first when a spike's undo left them otherwise).
            if (!evaluatedNow)
            {
                trainAfter = passes.Evaluate(trainView, false, false);
                evalAfter = passes.Evaluate(eval, true, false);
            }
            trainAfter = passes.DecodeMisses(trainView, trainAfter);
            evalAfter = passes.DecodeMisses(eval, evalAfter);
        }
        // With no training example evaluated, the training loss of the step the adapter is returned at.
        double finalLoss = trainAfter.Count > 0 ? trainAfter.Average(c => c.Loss) : stepLoss.GetValueOrDefault(keptStep, lastLoss);
        log(new
        {
            kind = "evaluations", passes = passes.Evaluations, decodes = passes.Decodes,
            prefixReads = passes.PrefixReads, sharedTokens = passes.SharedTokens, upperPrefixReads = passes.UpperPrefixReads,
            lowerStarts = passes.LowerStarts, lower = passes.Lower, seconds = sw.Elapsed.TotalSeconds,
        });
        return new LoraTrainReport(loras, stepsRun, initialLoss, finalLoss, trainBefore, trainAfter, evalBefore, evalAfter, notes)
        {
            StopReason = stopReason,
        };
    }

    /// <summary>The frozen LoRAs as serving composes them (<see cref="LoraAdapter.Compose"/>, each at weight 1,
    /// summed where they update the same tensor); null when there are none.</summary>
    internal static WeightPatch? OverPatch(IReadOnlyList<LoraAdapter>? over, OperandStore store)
    {
        if (over is not { Count: > 0 })
            return null;
        foreach (var o in over)
        {
            try
            {
                o.ValidateAgainst(store);
            }
            catch (InvalidDataException e)
            {
                throw new MergeException($"--over {o.Dir}: {e.Message}");
            }
        }
        return LoraAdapter.Compose(over.Select(o => (o, 1.0)).ToList());
    }

    /// <summary>The managed session the trainer runs: the stored weights with <paramref name="over"/> added as
    /// the runtime loads them, and each trained LoRA as its own f32 path beside its down-projection.</summary>
    internal static DecodeSession OpenSession(ComponentOpPlan plan, OperandStore store, WeightPatch? over, IReadOnlyList<LoraLayer> loras,
        WeightWorkingSet workingSet = WeightWorkingSet.ResidentF32)
    {
        // The device engine has no seams to add a LoRA through, so the session runs the
        // managed path. That path's GEMMs go to the GPU whenever CUDA is on (no --cpu):
        // the base weights stay frozen and the LoRA runs beside them as its own f32
        // low-rank path, so their device copies, f16 or not, never go stale.
        var session = new DecodeSession(plan, store, over, workingSet) { AllowGpuEngine = false };
        var rt = session.Runtime;
        var byLayer = loras.ToDictionary(l => l.Layer);
        rt.FfnAdapter = (layer, hf) =>
            byLayer.TryGetValue(layer, out var l) ? LoraPath(rt, Site(plan, layer), l, hf) : null;
        return session;
    }

    private static void LogEval(Action<object> log, int step, string set, List<LoraEvalCase> cases) =>
        log(new
        {
            kind = "eval", step, set,
            exact = cases.Count(c => c.Exact), of = cases.Count,
            loss = cases.Count == 0 ? 0 : cases.Average(c => c.Loss),
            cases = cases.Select(c => new { c.Id, c.Exact, c.Loss, c.FirstWrong }).ToArray(),
        });

    // ── forward pieces ──────────────────────────────────────────────────

    /// <summary>The residual entering <paramref name="first"/> for every
    /// position of prompt + completion[..^1].</summary>
    internal static Tensor2D Prefix(GenericRuntime rt, LoraExample e, int first)
    {
        var tokens = Tokens(e);
        rt.ResetKvCache();
        var positions = Enumerable.Range(0, tokens.Length).ToArray();
        var x = rt.Embed(tokens);
        for (int l = 0; l < first; l++)
            x = rt.RunLayerInternal(x, l, positions, positions, appendKv: true);
        rt.ResetKvCache();
        return x;
    }

    internal static int[] Tokens(LoraExample e) => e.Prompt.Concat(e.Completion.Take(e.Completion.Length - 1)).ToArray();

    /// <param name="Acts">Each layer's down-projection input where the pass kept it (the device engine's);
    /// null where it is computed again from the FFN input.</param>
    internal sealed record Upper(Tensor2D Final, Dictionary<int, Tensor2D> FfnInputs, Dictionary<int, Tensor2D> WriteGates,
        Dictionary<int, Tensor2D>? Acts = null);

    /// <summary>Runs the layers from <paramref name="first"/> up and keeps, for
    /// the completion rows, the final residual and each LoRA layer's FFN input
    /// (and, in a multi-stream residual, its FFN's write gates).</summary>
    internal static Upper RunUpper(GenericRuntime rt, LoraExample e, Tensor2D prefix, int first, ISet<int> capture)
    {
        int rowStart = e.Prompt.Length - 1, rows = e.Completion.Length;
        var inputs = new Dictionary<int, Tensor2D>();
        var gates = new Dictionary<int, Tensor2D>();
        rt.ResetKvCache();
        rt.FfnInputCapture = (layer, hf) =>
        {
            if (capture.Contains(layer))
                inputs[layer] = Slice(hf, rowStart, rows);
        };
        rt.FfnWriteGateCapture = (layer, g) =>
        {
            if (capture.Contains(layer))
                gates[layer] = Slice(g, rowStart, rows);
        };
        try
        {
            var x = prefix.Clone();
            int t = x.Rows;
            var positions = Enumerable.Range(0, t).ToArray();
            for (int l = first; l < rt.Plan.Layers.Count; l++)
                x = rt.RunLayerInternal(x, l, positions, positions, appendKv: true);
            return new Upper(Slice(x, rowStart, rows), inputs, gates);
        }
        finally
        {
            rt.FfnInputCapture = null;
            rt.FfnWriteGateCapture = null;
            rt.ResetKvCache();
        }
    }

    /// <summary>Summed cross-entropy over the completion, and (when
    /// <paramref name="grads"/> is given) the LoRA gradients added into it.</summary>
    internal static (double Loss, int Rows) LossAndGrad(GenericRuntime rt, ComponentOpPlan plan, LoraExample e, Tensor2D prefix,
        int first, List<LoraLayer> loras, List<(float[] A, float[] B)>? grads, double weight = 1.0, DeviceForward? device = null)
    {
        var capture = loras.Select(l => l.Layer).ToHashSet();
        var upper = device is null ? RunUpper(rt, e, prefix, first, capture) : device.Run(e, capture);
        var (loss, dx) = HeadLossGrad(rt, plan, upper.Final, e.Completion, weight, grads is not null);
        int rows = upper.Final.Rows, hidden = plan.HiddenSize;
        if (dx is null)
            return (loss, rows);
        LoraGrads(rt, plan, upper, dx, rows, hidden, loras, grads!);
        return (loss, rows);
    }

    /// <summary>Summed cross-entropy of <paramref name="targets"/> given the final
    /// pre-norm residual rows, and (when <paramref name="wantGrad"/>) its gradient
    /// on those rows, back through the head and the final RMSNorm (or a
    /// multi-stream residual's final read) exactly.</summary>
    internal static (double Loss, float[]? Dx) HeadLossGrad(GenericRuntime rt, ComponentOpPlan plan, Tensor2D x,
        int[] targets, double weight, bool wantGrad)
    {
        int rows = x.Rows, hidden = plan.FinalMixer?.HiddenSize ?? x.Cols;
        var normed = x.Clone();
        var logits = rt.FinalNormAndHead(normed);
        int vocab = logits.Cols;
        double mult = plan.Output!.Multiplier ?? 1.0;
        double loss = 0;
        var dNormed = new float[rows * hidden];
        var head = rt.Weights.Matrix(plan.Output.Projection, plan.Output.VocabSize, plan.Output.HiddenSize);
        // A row at a time, as stored (BF16 or block-scaled): a large head is never widened whole.
        var headRow = new float[hidden];
        for (int r = 0; r < rows; r++)
        {
            var row = logits.Row(r);
            float max = float.NegativeInfinity;
            foreach (var v in row)
                max = Math.Max(max, v);
            double sum = 0;
            foreach (var v in row)
                sum += Math.Exp(v - max);
            double logZ = max + Math.Log(sum);
            int target = targets[r];
            loss += logZ - row[target];
            if (!wantGrad)
                continue;
            // dL/dlogit = p - onehot; probabilities below 1e-9 are dropped,
            // which keeps the head backward sparse at no measurable cost.
            var d = dNormed.AsSpan(r * hidden, hidden);
            for (int v = 0; v < vocab; v++)
            {
                double p = Math.Exp(row[v] - logZ) - (v == target ? 1 : 0);
                if (Math.Abs(p) < 1e-9)
                    continue;
                float g = (float)(p * mult * weight);
                head.CopyRowTo(v, headRow);
                var w = headRow.AsSpan();
                for (int h = 0; h < hidden; h++)
                    d[h] += g * w[h];
            }
        }
        if (!wantGrad)
            return (loss, null);
        if (plan.FinalMixer is { } mixer)
            return (loss, MixerReadBackward(rt, mixer, x, dNormed));

        // Back through the final RMSNorm: y = x·inv·w', inv = (mean x² + eps)^-½.
        var norm = plan.RequireFinalNorm("LoRA training");
        var nw = rt.Weights.Vector(norm.Weight, hidden);
        var dx = new float[rows * hidden];
        for (int r = 0; r < rows; r++)
        {
            var xr = x.Row(r);
            double ss = 0;
            for (int h = 0; h < hidden; h++)
                ss += (double)xr[h] * xr[h];
            double inv = 1.0 / Math.Sqrt(ss / hidden + norm.Eps);
            double dot = 0;
            for (int h = 0; h < hidden; h++)
                dot += dNormed[r * hidden + h] * (nw[h] + norm.WeightOffset) * xr[h];
            for (int h = 0; h < hidden; h++)
            {
                double gy = dNormed[r * hidden + h] * (nw[h] + norm.WeightOffset);
                dx[r * hidden + h] = (float)(gy * inv - xr[h] * dot * inv * inv * inv / hidden);
            }
        }

        return (loss, dx);
    }

    private static void LoraGrads(GenericRuntime rt, ComponentOpPlan plan, Upper upper, float[] dx, int rows, int hidden,
        List<LoraLayer> loras, List<(float[] A, float[] B)> grads)
    {
        // Each LoRA layer reads the gradient on the residual it writes to: exact
        // for the last layer, the direct path for the rest.
        int width = dx.Length / rows;
        for (int i = 0; i < loras.Count; i++)
        {
            var l = loras[i];
            var site = Site(plan, l.Layer);
            // The FFN input: what the activation is computed from where the pass did not keep it, and what a
            // shared expert's gate reads.
            var input = upper.FfnInputs.GetValueOrDefault(l.Layer);
            var act = upper.Acts?.GetValueOrDefault(l.Layer) ?? Intermediate(rt, site.Ffn, input!, hidden); // rows × inter
            var writeGates = upper.WriteGates.GetValueOrDefault(l.Layer);
            float[]? gate = site.Gate is { } gateRef ? rt.Weights.Vector(gateRef, hidden) : null;
            var (gA, gB) = grads[i];
            int rank = l.Rank, inter = l.Inter;
            for (int r = 0; r < rows; r++)
            {
                var a = act.Row(r);
                var residualGrad = dx.AsSpan(r * width, width);
                ReadOnlySpan<float> g = OutputGrad(residualGrad, hidden, writeGates is null ? default : writeGates.Row(r),
                    gate is null ? 1f : GenericRuntime.SharedExpertScale(input!.Row(r), gate), gate is not null) ?? residualGrad;
                Span<double> u = stackalloc double[rank];  // A·act
                Span<double> gu = stackalloc double[rank]; // Bᵀ·g
                for (int k = 0; k < rank; k++)
                {
                    var ak = l.A.AsSpan(k * inter, inter);
                    double s = 0;
                    for (int j = 0; j < inter; j++)
                        s += ak[j] * a[j];
                    u[k] = s;
                    double t = 0;
                    for (int h = 0; h < hidden; h++)
                        t += l.B[h * rank + k] * g[h];
                    gu[k] = t;
                }
                for (int h = 0; h < hidden; h++)
                    for (int k = 0; k < rank; k++)
                        gB[h * rank + k] += (float)(l.Scale * g[h] * u[k]);
                for (int k = 0; k < rank; k++)
                {
                    float c = (float)(l.Scale * gu[k]);
                    if (c == 0f)
                        continue;
                    var gak = gA.AsSpan(k * inter, inter);
                    for (int j = 0; j < inter; j++)
                        gak[j] += c * a[j];
                }
            }
        }
    }

    /// <summary>For each LoRA layer, compares the gradient's prediction along a
    /// random direction with the exact central difference of the loss.</summary>
    /// <remarks>On a device engine the loss is the engine's own pass with the head at f32, so the central
    /// difference is not rounded to a 16-bit head's precision.</remarks>
    private static void GradCheck(Passes passes, IReadOnlyList<LoraExample> train, List<LoraLayer> loras,
        List<(float[] A, float[] B)> grads, int checks, Random rng, Action<object> log)
    {
        int rowsTotal = train.Sum(e => e.Completion.Length);
        double TotalLoss()
        {
            double s = 0;
            foreach (int e in passes.Share(train))
                s += passes.LossAndGrad(false, e, train[e], null, 1.0).Loss;
            return s / rowsTotal;
        }
        for (int i = 0; i < loras.Count; i++)
        {
            var l = loras[i];
            for (int c = 0; c < checks; c++)
            {
                // B starts at zero, so only B's direction moves the loss at step 1.
                var dirB = new float[l.B.Length];
                for (int j = 0; j < dirB.Length; j++)
                    dirB[j] = (float)(rng.NextDouble() * 2 - 1);
                double dn = Math.Sqrt(SumSq(dirB));
                for (int j = 0; j < dirB.Length; j++)
                    dirB[j] /= (float)dn;
                double predicted = 0;
                for (int j = 0; j < dirB.Length; j++)
                    predicted += grads[i].B[j] * dirB[j];
                // Align the direction with the gradient half the time, so the
                // check also sees the component that matters.
                if (c % 2 == 1)
                {
                    double gn = Math.Sqrt(SumSq(grads[i].B));
                    for (int j = 0; j < dirB.Length; j++)
                        dirB[j] = (float)(grads[i].B[j] / gn);
                    predicted = gn;
                }
                double h = 1e-2;
                var saved = (float[])l.B.Clone();
                for (int j = 0; j < l.B.Length; j++)
                    l.B[j] = saved[j] + (float)(h * dirB[j]);
                double plus = TotalLoss();
                for (int j = 0; j < l.B.Length; j++)
                    l.B[j] = saved[j] - (float)(h * dirB[j]);
                double minus = TotalLoss();
                Array.Copy(saved, l.B, saved.Length);
                double measured = (plus - minus) / (2 * h);
                log(new
                {
                    kind = "gradcheck", layer = l.Layer, direction = c % 2 == 1 ? "gradient" : "random",
                    predicted, measured, ratio = measured == 0 ? double.NaN : predicted / measured,
                });
            }
        }
    }

    // ── evaluation ──────────────────────────────────────────────────────

    private static List<LoraEvalCase> Evaluate(DecodeSession session, DeviceForward? device, IReadOnlyList<LoraExample> examples,
        List<Tensor2D> cache, int first, LoraTrainOptions options)
    {
        var rt = session.Runtime;
        var result = new List<LoraEvalCase>();
        for (int i = 0; i < examples.Count; i++)
        {
            var e = examples[i];
            var (loss, rows) = LossAndGrad(rt, rt.Plan, e, cache[i], first, new List<LoraLayer>(), null, 1.0, device);
            var output = options.Decode
                ? device?.Greedy(e.Prompt, e.Completion.Length + options.ExtraDecodeTokens, options.StopTokens)
                  ?? Greedy(session, e.Prompt, e.Completion.Length + options.ExtraDecodeTokens, options.StopTokens)
                : Array.Empty<int>();
            int firstWrong = options.Decode ? -1 : 0;
            for (int t = 0; options.Decode && t < e.Completion.Length; t++)
            {
                if (t >= output.Length || output[t] != e.Completion[t])
                {
                    firstWrong = t;
                    break;
                }
            }
            result.Add(new LoraEvalCase(e.Id, firstWrong < 0, loss / rows, firstWrong, output));
        }
        return result;
    }

    public static int[] Greedy(DecodeSession session, int[] prompt, int max, IReadOnlySet<int>? stop)
    {
        session.Reset();
        var output = new List<int>(max);
        var logits = session.Prefill(prompt);
        while (output.Count < max)
        {
            int next = ArgMax(logits.Row(0));
            output.Add(next);
            if (stop is not null && stop.Contains(next))
                break;
            if (output.Count < max)
                logits = session.Step(next);
        }
        session.Reset();
        return output.ToArray();
    }

    // ── small helpers ───────────────────────────────────────────────────

    /// <summary>A LoRA's own contribution to its layer's FFN output: scale · B · (A · act),
    /// with act the down-projection's input, rows × hidden; times the row's shared-expert
    /// scale <c>sigmoid(gate·hf)</c> when the LoRA sits on a shared expert, as the merged
    /// down-projection's output is scaled in the runtime.</summary>
    private static Tensor2D? LoraPath(GenericRuntime rt, LoraSite site, LoraLayer l, Tensor2D hf)
    {
        // B starts at zero, and then the path adds nothing.
        if (Array.TrueForAll(l.B, b => b == 0f))
            return null;
        int rows = hf.Rows, rank = l.Rank, inter = l.Inter, hidden = l.Hidden;
        var act = Intermediate(rt, site.Ffn, hf, hidden);
        float[]? gate = site.Gate is { } gateRef ? rt.Weights.Vector(gateRef, hidden) : null;
        var u = new double[rank];
        var output = new float[rows * hidden];
        for (int r = 0; r < rows; r++)
        {
            var a = act.Row(r);
            double rowScale = gate is null ? 1.0 : GenericRuntime.SharedExpertScale(hf.Row(r), gate);
            for (int k = 0; k < rank; k++)
            {
                var ak = l.A.AsSpan(k * inter, inter);
                double s = 0;
                for (int j = 0; j < inter; j++)
                    s += ak[j] * a[j];
                u[k] = gate is null ? s * l.Scale : s * l.Scale * rowScale;
            }
            var o = output.AsSpan(r * hidden, hidden);
            for (int h = 0; h < hidden; h++)
            {
                double s = 0;
                for (int k = 0; k < rank; k++)
                    s += l.B[h * rank + k] * u[k];
                o[h] = (float)s;
            }
        }
        return new Tensor2D(output, rows, hidden);
    }

    public static Tensor2D Intermediate(GenericRuntime rt, DenseFfnOp dense, Tensor2D h, int hidden) =>
        RowLoraPath.Intermediate(rt, dense, h, hidden);

    internal static void AdamStep(float[] p, float[] g, float[] m, float[] v, double lr, double clip,
        double b1, double b2, double eps, double c1, double c2, double wd)
    {
        for (int i = 0; i < p.Length; i++)
        {
            double gi = g[i] * clip;
            m[i] = (float)(b1 * m[i] + (1 - b1) * gi);
            v[i] = (float)(b2 * v[i] + (1 - b2) * gi * gi);
            double update = (m[i] / c1) / (Math.Sqrt(v[i] / c2) + eps) + wd * p[i];
            p[i] -= (float)(lr * update);
        }
    }

    internal static double SumSq(float[] a)
    {
        double s = 0;
        foreach (var v in a)
            s += (double)v * v;
        return s;
    }

    private static void Scale(float[] a, double s)
    {
        for (int i = 0; i < a.Length; i++)
            a[i] = (float)(a[i] * s);
    }

    internal static Tensor2D Slice(Tensor2D source, int firstRow, int rows)
    {
        var data = new float[rows * source.Cols];
        Array.Copy(source.Data, firstRow * source.Cols, data, 0, data.Length);
        return new Tensor2D(data, rows, source.Cols);
    }

    private static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best])
                best = i;
        return best;
    }
}
