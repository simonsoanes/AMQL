using System.Diagnostics;
using System.Text.Json;
using Amql.Inference;
using Amql.Merge;
using Amql.Safetensors;
using Amql.Train;
using Amql.Train.Block;
using Amql.Vindex3;

namespace Amql.Cli;

// ── train-block: a block drafter trained on the model's own replies ──────────
//
// Reads what block-data wrote (the model's greedy replies and the taps at every position) and
// trains the container's block drafter (attach --block-from-mtp makes one to start from) to
// draft those replies: at anchors in each reply, the block's rows are scored against the model's
// own next tokens. The model's embedding and head are read and kept as they are. The trained
// drafter is written over the container's at the end (and with --save-every as it goes).

internal static partial class Program
{
    // train-block <container> --data <dir> [--steps 2000] [--lr 3e-4] [--warmup 100] [--anchors 32] [--decay 7]
    //   [--eval-every 250] [--eval 24] [--save-every 0] [--format nvfp4|none] [--seed 1] [--cpu]
    //   (the global --kv-format f32|fp16|nvfp4 sets the model's KV format, which the drafter's keys and values are rounded to)
    private static int TrainBlock(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("train-block requires a container directory");
        string dataDir = OptionValue(args, "--data") ?? throw new CliException("train-block requires --data <dir> (from block-data)");
        int steps = IntOption(args, "--steps", 2000), warmup = IntOption(args, "--warmup", 100), anchors = IntOption(args, "--anchors", 32);
        int evalEvery = IntOption(args, "--eval-every", 250), evalSequences = IntOption(args, "--eval", 24), saveEvery = IntOption(args, "--save-every", 0);
        double lr = DoubleOption(args, "--lr", 3e-4), decay = DoubleOption(args, "--decay", 7.0);
        var rng = new Random(IntOption(args, "--seed", 1));
        Fp4Format? format = (OptionValue(args, "--format") ?? "none").ToLowerInvariant() switch
        {
            "none" or "bf16" => null,
            "nvfp4" => Fp4Format.Nvfp4,
            "mxfp4" => Fp4Format.Mxfp4,
            var other => throw new CliException($"unknown format '{other}': use nvfp4, mxfp4 or none"),
        };

        var index = JsonSerializer.Deserialize<BlockDataIndex>(File.ReadAllText(Path.Combine(dataDir, "index.json")), BlockDataIndex.Json)
            ?? throw new CliException($"'{dataDir}' has no block-data index");
        string dataPath = Path.Combine(dataDir, "data.bin");

        Dictionary<string, float[]> weights;
        float[] head, embedTable;
        BlockDraftPolicy policy;
        int hidden, vocab, layers;
        double? multiplier, embedScale;
        float? softcap;
        KvRounding kvFormat;
        {
            using var container = Vindex3Container.Open(dir);
            using var store = container.CreateOperandStore();
            var plan = Planner.Plan(container, "target", store);
            var drafter = BlockDrafterPlan.Build(container.Graph ?? throw new CliException("the container has no graph"), store, plan)
                ?? throw new CliException("the container has no block drafter to train (amql-cli attach --block-from-mtp)");
            policy = drafter.Policy;
            // The drafter's keys and values as the engine will store them (the global --kv-format sets the model's format).
            kvFormat = KvRound.Parse(GpuEngine.BlockKvFormatFor(plan, policy.HeadDim));
            if (!policy.TapLayers.SequenceEqual(index.TapLayers))
            {
                throw new CliException($"the data taps layers {string.Join(", ", index.TapLayers)}; the drafter taps {string.Join(", ", policy.TapLayers)}");
            }
            hidden = plan.HiddenSize;
            layers = drafter.Layers.Count;
            var output = plan.Output ?? throw new CliException("the model has no output head");
            var embedding = plan.Embedding ?? throw new CliException("the model has no embedding");
            if (embedding.Norm is not null)
            {
                throw new CliException("the model norms its embedding, which a block draft does not");
            }
            vocab = output.VocabSize;
            multiplier = output.Multiplier;
            softcap = output.LogitSoftcapping;
            embedScale = embedding.Scale;
            head = store.ResolveWidened(output.Projection).Values.AsSpan(0, checked(vocab * hidden)).ToArray();
            embedTable = store.ResolveWidened(embedding.Table).Values;
            weights = store.TensorNames(BlockDrafterPlan.Stack)
                .Where(n => !n.EndsWith("_scale", StringComparison.Ordinal) && !n.EndsWith("_scale_2", StringComparison.Ordinal))
                .ToDictionary(n => n, n => store.ResolveWidened(BlockDrafterPlan.Stack, n).Values, StringComparer.Ordinal);
        }
        float scaleE = (float)(embedScale ?? 1.0);
        float[] EmbedRows(int[] ids)
        {
            var rows = new float[(long)ids.Length * hidden];
            for (int i = 0; i < ids.Length; i++)
            {
                for (int c = 0; c < hidden; c++)
                {
                    rows[(long)i * hidden + c] = embedTable[(long)ids[i] * hidden + c] * scaleE;
                }
            }
            return rows;
        }

        // Sequences with room for a block after the prompt; the last few held out.
        var usable = index.Sequences.Where(s => s.Length - s.Prompt > policy.Block).ToList();
        if (usable.Count < evalSequences + 1)
        {
            throw new CliException($"{usable.Count} sequences have a reply longer than a block; more data is needed");
        }
        var held = usable.TakeLast(evalSequences).ToList();
        var train = usable.Take(usable.Count - evalSequences).ToList();
        int longest = index.Sequences.Max(s => s.Length) + policy.Block;
        using var data = new FileStream(dataPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        BlockExample Example(BlockDataSequence s, int count, Random r)
        {
            int n = s.Length;
            var bytes = new byte[n * 4L + (long)n * index.TapWidth * 2];
            data.Position = s.Offset;
            data.ReadExactly(bytes);
            var tokens = new int[n];
            Buffer.BlockCopy(bytes, 0, tokens, 0, n * 4);
            var taps = BitPattern.WidenToF32(Dtype.BF16, bytes.AsSpan(n * 4));
            // Anchors in the reply: the first is the reply's first token, the last has a block's tokens after it.
            int first = Math.Max(1, s.Prompt), last = n - policy.Block;
            var picks = Enumerable.Range(first, last - first + 1).OrderBy(_ => r.Next()).Take(count).OrderBy(x => x).ToArray();
            return new BlockExample { Tokens = tokens, Taps = taps, Anchors = picks };
        }

        if (OptionValue(args, "--check") is not null)
        {
            return CheckBlockDrafter(args, dir, policy, hidden, layers, weights, head, vocab, multiplier, softcap, EmbedRows, longest,
                held.Take(IntOption(args, "--check", 8)).Select((s, i) => Example(s, 4, new Random(i))).ToList());
        }

        IBackend backend = HasOption(args, "--cpu")
            ? new CpuBackend(ComputeBudget.Cores)
            : CudaBackend.TryCreate(out string? why) ?? throw new CliException($"train-block runs on the GPU ({why}); --cpu runs it on the CPU");
        using var _b = backend;
        using var trainer = new BlockDrafterTrainer(backend, policy, hidden, policy.TapLayers.Count, weights, head, vocab, multiplier, softcap,
            EmbedRows, layers, longest) { Decay = decay, KvFormat = kvFormat };
        weights.Clear();
        head = [];
        Console.WriteLine($"training:   {layers}-layer block drafter, {trainer.Parameters.Sum(p => p.Var.Value.Length):N0} weights, " +
                          $"{train.Count} sequences ({held.Count} held out), {anchors} anchors a step, {steps} steps on {backend.Describe()}, keys and values as {kvFormat}");

        // The held-out anchors are the same every time.
        var evalRng = new Random(12345);
        var evalSet = held.Select(s => (Seq: s, Rng: evalRng.Next())).ToList();
        void Eval(int step)
        {
            double loss = 0;
            long kept = 0, blocks = 0;
            var hist = new long[policy.Block];
            foreach (var (seq, seed) in evalSet)
            {
                var ex = Example(seq, anchors, new Random(seed));
                var (l, _, k) = trainer.Evaluate(ex);
                loss += l;
                kept += k.Sum();
                blocks += k.Length;
                foreach (int x in k)
                {
                    hist[x]++;
                }
            }
            Console.WriteLine($"eval {step,6}: loss {loss / evalSet.Count:F3}, {(double)kept / blocks:F2} drafts kept a block " +
                              $"[{string.Join(" ", Enumerable.Range(1, policy.Block - 1).Select(j => $"{100.0 * hist.Skip(j).Sum() / blocks:F0}"))}]");
        }
        void Save(string why)
        {
            var report = Attach.BlockDrafterWeights(dir, trainer.Weights(), format);
            Console.WriteLine($"saved:      {why}: {string.Join("; ", report.Notes)}");
        }

        Eval(0);
        long totalWeight = train.Sum(s => (long)(s.Length - s.Prompt));
        var watch = Stopwatch.StartNew();
        double running = 0;
        for (int step = 1; step <= steps; step++)
        {
            // A sequence in proportion to its reply's length.
            long pick = (long)(rng.NextDouble() * totalWeight);
            var seq = train[^1];
            foreach (var s in train)
            {
                pick -= s.Length - s.Prompt;
                if (pick < 0)
                {
                    seq = s;
                    break;
                }
            }
            double loss = trainer.Run(Example(seq, anchors, rng), backward: true);
            double rate = step <= warmup ? lr * step / warmup
                : lr * (0.1 + 0.9 * 0.5 * (1 + Math.Cos(Math.PI * (step - warmup) / Math.Max(1, steps - warmup))));
            trainer.Update((float)rate);
            running = step == 1 ? loss : 0.98 * running + 0.02 * loss;
            if (step % 25 == 0)
            {
                Console.WriteLine($"step {step,6}: loss {running:F3}, lr {rate:E2}, {watch.Elapsed.TotalSeconds / step:F2} s a step");
            }
            if (evalEvery > 0 && step % evalEvery == 0 && step < steps)
            {
                Eval(step);
            }
            if (saveEvery > 0 && step % saveEvery == 0 && step < steps)
            {
                Save($"step {step}");
            }
        }
        Eval(steps);
        Save("final");
        return 0;
    }

    /// <summary>
    /// <c>train-block --check N</c>: the trainer's drafts at a few anchors of N held-out sequences
    /// against the engine's (prefill to the anchor, then a draft from its token), with the
    /// container's drafter in both. They differ only where rounding parts two near-equal tokens.
    /// One of them is on the GPU at a time.
    /// </summary>
    private static int CheckBlockDrafter(string[] args, string dir, BlockDraftPolicy policy, int hidden, int layers,
        Dictionary<string, float[]> weights, float[] head, int vocab, double? multiplier, float? softcap, Func<int[], float[]> embedRows,
        int longest, List<BlockExample> examples)
    {
        int drafts = policy.Block - 1, width = policy.TapLayers.Count * hidden;
        // The engine first: its drafts, and the taps it read (f32, as it read them), for the trainer.
        var engineDrafts = new List<int[]>();
        var fed = new List<BlockExample>();
        KvRounding kvFormat;
        {
            using var container = Vindex3Container.Open(dir);
            using var store = container.CreateOperandStore();
            var (session, engine, _) = DistilEngine(store, container, args);
            using var _s = session;
            kvFormat = KvRound.Parse(engine.BlockKvFormat);
            Console.WriteLine($"engine:     KV {engine.KvFormat}, the drafter's {engine.BlockKvFormat}");
            foreach (var ex in examples)
            {
                foreach (int s in ex.Anchors)
                {
                    var taps = new float[(long)s * width];
                    engine.BlockTapProbe = (position, rows, values) => Array.Copy(values, 0, taps, (long)position * width, (long)rows * width);
                    var seq = engine.NewSequence();
                    try
                    {
                        engine.Prefill(seq, ex.Tokens[..s]);
                        engine.BlockTapProbe = null;
                        engineDrafts.Add(engine.Draft(seq, ex.Tokens[s], drafts));
                    }
                    finally
                    {
                        engine.BlockTapProbe = null;
                        engine.Release(seq);
                    }
                    // The trainer's example: the sequence to the block's end, the engine's taps before the anchor.
                    var all = new float[(long)(s + policy.Block) * width];
                    Array.Copy(taps, all, taps.LongLength);
                    fed.Add(new BlockExample { Tokens = ex.Tokens[..(s + policy.Block)], Taps = all, Anchors = [s] });
                    long differ = 0;
                    for (long i = 0; i < taps.LongLength; i++)
                    {
                        float stored = ex.Taps[i];
                        if (Math.Abs(stored - taps[i]) > 0.01f * Math.Max(1f, Math.Abs(taps[i]))) differ++;
                    }
                    // The model's prefill rounds a little differently with its chunks, so some differ.
                    Console.WriteLine($"anchor {s,5}: {differ} of {taps.LongLength} taps differ from the data's by over 1%");
                }
            }
        }
        var trained = new List<int[]>();
        {
            using var backend = CudaBackend.TryCreate(out string? why) ?? throw new CliException($"--check runs on the GPU ({why})");
            using var trainer = new BlockDrafterTrainer(backend, policy, hidden, policy.TapLayers.Count, weights, head, vocab, multiplier, softcap,
                embedRows, layers, longest) { KvFormat = kvFormat };
            trained.AddRange(fed.Select(trainer.Drafts));
        }
        int rows = 0, same = 0, whole = 0;
        for (int i = 0; i < fed.Count; i++)
        {
            var got = engineDrafts[i];
            var want = trained[i];
            int match = Enumerable.Range(0, drafts).Count(j => j < got.Length && got[j] == want[j]);
            rows += drafts;
            same += match;
            whole += match == drafts ? 1 : 0;
            Console.WriteLine($"anchor {fed[i].Anchors[0],5}: engine [{string.Join(" ", got)}]  trainer [{string.Join(" ", want)}]");
        }
        Console.WriteLine($"check:      {same} of {rows} drafts the same, {whole} of {fed.Count} blocks whole");
        return same == rows ? 0 : 1;
    }
}
